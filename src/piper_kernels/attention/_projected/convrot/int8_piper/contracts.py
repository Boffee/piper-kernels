"""Triton-free contracts, operand bundles, and backend protocol for dense ConvRot projections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

from .._launch import ProjectionExecutionPlan, ProjectionOperation

if TYPE_CHECKING:
    import torch

SHARED_STAGES: frozenset[str] = frozenset({"query", "key", "value"})
HEAD_DIM_VALUES: tuple[int, ...] = (64, 128)

type QueryOutput = tuple[torch.Tensor, torch.Tensor]
type KeyOutput = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
type ValueOutput = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True)
class DenseProjectionInputs:
    """Pure shape and alignment facts describing one dense projection plan request."""

    operation: ProjectionOperation
    head_dim: int
    input_features: int
    heads: int
    rotary_dim: int = 0
    operands_aligned: bool = False
    per_thread_scales: bool = False


@dataclass(frozen=True, slots=True)
class DenseQueryOperands:
    """Runtime GPU tensors and window bounds for one dense Piper Q projection."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    norm_weight: torch.Tensor | None
    cos: torch.Tensor
    sin: torch.Tensor
    norm_epsilon: float
    softmax_scale: float
    out: QueryOutput
    bias: torch.Tensor | None = None
    chunk_start: int = 0
    chunk_rows: int | None = None


@dataclass(frozen=True, slots=True)
class DenseKeyOperands:
    """Runtime GPU tensors for one dense Piper K projection."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    norm_weight: torch.Tensor | None
    cos: torch.Tensor
    sin: torch.Tensor
    norm_epsilon: float
    out: KeyOutput
    bias: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class DenseValueOperands:
    """Runtime GPU tensors for one dense Piper V projection."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    is_causal: bool
    out: ValueOutput
    bias: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class DenseOutputOperands:
    """Shared operands for bounded dense ConvRot INT8 attention-output execution."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    query_weight: torch.Tensor
    query_weight_scale: torch.Tensor
    norm_weight: torch.Tensor | None
    cos: torch.Tensor
    sin: torch.Tensor
    norm_epsilon: float
    softmax_scale: float
    query_bias: torch.Tensor | None
    key: torch.Tensor
    key_scale: torch.Tensor
    key_center: torch.Tensor
    value: torch.Tensor
    multiplier: torch.Tensor
    value_mean: torch.Tensor
    key_length: int
    is_causal: bool
    output_dtype: torch.dtype
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    bias: torch.Tensor | None
    group_size: int
    output_input_scale: torch.Tensor | None
    head_dim: int
    query_chunk_rows: int | None = None
    sinks: torch.Tensor | None = None
    attn_gate: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class DenseProjectionPlan:
    """Complete 1-shot vendor backend plan for one dense Piper Q/K/V projection."""

    accel_backend: Literal["cuda", "hip"]
    kernel: str
    block_m: int
    block_k: int
    heads_per_program: int
    num_warps: int
    num_stages: int
    group_m: int = 0
    round_rsqrt_to_nearest: bool = False
    value_mean_block_n: int | None = None
    lds_only_fences: bool = False
    waves_per_eu: str | None = None
    packed_value: bool = False

    @property
    def uses_gluon(self) -> bool:
        """Return whether this plan dispatches to a vendor Gluon kernel."""
        return self.kernel != "triton"

    def resolve_value_mean_block_n(self, head_dim: int) -> int:
        """Return explicit chunk-mean N tiling or fall back to one CTA per head group."""
        if self.value_mean_block_n is not None:
            return self.value_mean_block_n
        return head_dim * self.heads_per_program

    def to_execution_plan(self) -> ProjectionExecutionPlan:
        """Convert shared Triton tiling knobs into ``ProjectionExecutionPlan``."""
        return ProjectionExecutionPlan(
            block_k=self.block_k,
            heads_per_program=self.heads_per_program,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            block_m=self.block_m,
            group_m=self.group_m,
            round_rsqrt_to_nearest=self.round_rsqrt_to_nearest,
            value_mean_block_n=self.value_mean_block_n,
            lds_only_fences=self.lds_only_fences,
        )


class DenseProjectionBackend(Protocol):
    """Single vendor front-door contract consumed by shared dense Piper dispatch.

    All storage is contiguous on one device. Q is local to its aligned global
    input window; K/V cover the complete sequence. Q/K storage is padded to 64
    rows, with FP32 scales per Q32/K64 group or per row as ``out`` is sized.
    K also emits FP32 K1024 rotated chunk centers ``[B, H, C, D]``. V uses
    target-native codes and per-token FP32 multipliers, plus FP32 V1024 chunk
    means ``[B, H, C, D]``.
    """

    def plan_projection(
        self,
        target: AcceleratorTarget,
        inputs: DenseProjectionInputs,
    ) -> DenseProjectionPlan: ...

    def project_query(
        self,
        operands: DenseQueryOperands,
        *,
        target: AcceleratorTarget | None = None,
        plan: DenseProjectionPlan | None = None,
    ) -> None: ...

    def project_key(
        self,
        operands: DenseKeyOperands,
        *,
        target: AcceleratorTarget | None = None,
        plan: DenseProjectionPlan | None = None,
    ) -> None: ...

    def project_value(
        self,
        operands: DenseValueOperands,
        *,
        target: AcceleratorTarget | None = None,
        plan: DenseProjectionPlan | None = None,
    ) -> None: ...


__all__ = [
    "HEAD_DIM_VALUES",
    "SHARED_STAGES",
    "DenseKeyOperands",
    "DenseOutputOperands",
    "DenseProjectionBackend",
    "DenseProjectionInputs",
    "DenseProjectionPlan",
    "DenseQueryOperands",
    "DenseValueOperands",
    "KeyOutput",
    "ProjectionOperation",
    "QueryOutput",
    "ValueOutput",
]
