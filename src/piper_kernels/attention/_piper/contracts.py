"""Leaf Triton-free contracts, operand bundles, and backend protocol for dense Piper Attention."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

if TYPE_CHECKING:
    import torch

type WindowMode = Literal["none", "causal", "windowed"]
type QKGranularity = Literal["per_token"]
type NvidiaKernelVariant = Literal["sync", "ws"]

WINDOW_MODES: tuple[WindowMode, ...] = ("none", "causal", "windowed")
BLOCK_M_VALUES: tuple[int, ...] = (64, 128)
KERNEL_VARIANTS: tuple[NvidiaKernelVariant, ...] = ("sync", "ws")
SHARED_STAGES: frozenset[str] = frozenset({"attention"})


def resolve_window_mode(is_causal: bool, window_mode: WindowMode | None) -> WindowMode:
    """Return explicit ``window_mode`` or infer ``'causal'``/``'none'`` from ``is_causal``."""
    return ("causal" if is_causal else "none") if window_mode is None else window_mode


@dataclass(frozen=True, slots=True)
class PiperAttentionInputs:
    """Pure shape and mode facts describing one dense Piper Attention plan request."""

    head_dim: int
    window_mode: WindowMode = "none"
    quantized_query: bool = False


@dataclass(frozen=True, slots=True)
class PiperAttentionExecutionPlan:
    """Host-side launch choices for NVIDIA dense Piper Attention."""

    block_m: int
    kernel: NvidiaKernelVariant = "sync"
    num_stages: int = 2
    max_registers: int | None = None
    output_ctas_per_sm: int = 0

    def __post_init__(self) -> None:
        if self.block_m not in BLOCK_M_VALUES:
            raise ValueError("Piper Attention block_m must be 64 or 128")
        if self.kernel not in KERNEL_VARIANTS:
            raise ValueError("Piper Attention kernel must be 'sync' or 'ws'")
        if self.kernel == "ws" and self.block_m != 128:
            raise ValueError("Piper Attention kernel='ws' requires block_m=128")
        if (
            isinstance(self.num_stages, bool)
            or not isinstance(self.num_stages, int)
            or not 2 <= self.num_stages <= 4
        ):
            raise ValueError("Piper Attention num_stages must be an integer in 2..4")
        if self.max_registers is not None and (
            isinstance(self.max_registers, bool)
            or not isinstance(self.max_registers, int)
            or not 64 <= self.max_registers <= 255
        ):
            raise ValueError("Piper Attention max_registers must be None or an integer in 64..255")
        if (
            isinstance(self.output_ctas_per_sm, bool)
            or not isinstance(self.output_ctas_per_sm, int)
            or self.output_ctas_per_sm < 0
        ):
            raise ValueError("Piper Attention output_ctas_per_sm must be a nonnegative integer")

    def as_dict(self) -> dict[str, object]:
        """Return execution choices as serializable benchmark metadata."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PiperAttentionOperands:
    """Validated runtime BHSD tensors and launch options for one dense Piper Attention call."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    scale: float
    is_causal: bool
    window_left: int | None = None
    window_right: int | None = None
    sinks: torch.Tensor | None = None
    return_lse: bool = False
    output: torch.Tensor | None = None
    lse: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class KeyPrepOperands:
    """Validated runtime tensors and strides for vendor K1024 key preparation."""

    key: torch.Tensor
    key_int8: torch.Tensor
    key_scale: torch.Tensor
    key_center: torch.Tensor
    storage_key_length: int
    key_strides: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ValuePrepOperands:
    """Validated runtime tensors and strides for vendor V1024 value preparation."""

    value: torch.Tensor
    value_int8: torch.Tensor
    value_scale_multiplier: torch.Tensor
    value_mean: torch.Tensor
    meta_storage_length: int
    value_strides: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PreparedContextOperands:
    """Reusable K/V operands shared by NVIDIA and AMD dense Piper backends.

    ``execution_plan`` is set for NVIDIA contexts and ``None`` for AMD RDNA4
    contexts. ``peel_boundary`` and ``wgp_mode`` carry AMD launch choices when
    set.
    """

    key: torch.Tensor
    value: torch.Tensor
    key_scale: torch.Tensor
    key_center: torch.Tensor
    value_scale_multiplier: torch.Tensor
    value_mean: torch.Tensor
    key_length: int
    is_causal: bool
    execution_plan: PiperAttentionExecutionPlan | None = None
    window_left: int | None = None
    window_right: int | None = None
    peel_boundary: bool | None = None
    wgp_mode: bool = True


@dataclass(frozen=True, slots=True)
class PreparedQueryOperands:
    """Prepared INT8 Q with its unpadded logical shape and original floating dtype."""

    data: torch.Tensor
    scale: torch.Tensor
    shape: tuple[int, int, int, int]
    dtype: torch.dtype
    global_row_offset: int = 0


@dataclass(frozen=True, slots=True)
class PreparedAttentionOperands:
    """Prepared K/V and Q paired with one reusable output for full attention."""

    context: PreparedContextOperands
    query: PreparedQueryOperands
    output: torch.Tensor


@dataclass(frozen=True, slots=True)
class PiperAttentionPlan:
    """Complete 1-shot vendor backend plan for one dense Piper Attention call."""

    accel_backend: Literal["cuda", "hip"]
    block_m: int
    qk_granularity: QKGranularity
    supports_quantized_query: bool
    execution_plan: PiperAttentionExecutionPlan | None
    output_ctas_per_sm: int
    run_attention: Callable[
        [PiperAttentionOperands], torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ]
    peel_boundary: bool = False
    wgp_mode: bool = True


class PiperAttentionBackend(Protocol):
    """Single vendor front-door contract consumed by shared dense Piper dispatch."""

    def plan_attention(
        self,
        target: AcceleratorTarget,
        inputs: PiperAttentionInputs,
    ) -> PiperAttentionPlan: ...

    def prepare_quantized_context(
        self,
        target: AcceleratorTarget,
        context: PreparedContextOperands,
    ) -> PreparedContextOperands: ...

    def launch_quantized_into(
        self,
        context: PreparedContextOperands,
        query: PreparedQueryOperands,
        output: torch.Tensor,
        *,
        sinks: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


class KeyValuePrepBackend(PiperAttentionBackend, Protocol):
    """Vendor backend extending ``PiperAttentionBackend`` with Gluon K1024/V1024 prep."""

    def launch_prepare_key_k1024(self, operands: KeyPrepOperands) -> None: ...

    def launch_prepare_value_k1024(self, operands: ValuePrepOperands) -> None: ...


__all__ = [
    "BLOCK_M_VALUES",
    "KERNEL_VARIANTS",
    "SHARED_STAGES",
    "WINDOW_MODES",
    "KeyPrepOperands",
    "KeyValuePrepBackend",
    "NvidiaKernelVariant",
    "PiperAttentionBackend",
    "PiperAttentionExecutionPlan",
    "PiperAttentionInputs",
    "PiperAttentionOperands",
    "PiperAttentionPlan",
    "PreparedAttentionOperands",
    "PreparedContextOperands",
    "PreparedQueryOperands",
    "QKGranularity",
    "ValuePrepOperands",
    "WindowMode",
    "resolve_window_mode",
]
