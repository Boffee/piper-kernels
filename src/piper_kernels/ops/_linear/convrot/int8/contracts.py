"""Shared Triton-free launch contracts and operand bundles for ConvRot INT8 linear."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from typing import TYPE_CHECKING, Protocol

from piper_kernels._input_activations import ActivationSpec
from piper_kernels._residual import ResidualAdd
from piper_kernels._triton.targets import AcceleratorTarget

if TYPE_CHECKING:
    import torch

SHARED_STAGES: frozenset[str] = frozenset({"gemm", "multi_gemm"})
MAX_INT8_MULTI_PROJS = 4
MAX_INT8_MULTI_GEMV_ROWS = 2
MAX_INT8_MULTI_GEMM_ROWS = 16


@dataclass(frozen=True, slots=True)
class MultiGemmPlan:
    """Resolved tile knobs, seed, and compiler attrs for 2..4-projection INT8 multi-GEMV/GEMM."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    explicit_bias_fma: bool = False
    accumulator_seed: int = 0
    gemm_llvm_fn_attrs: tuple[tuple[str, str], ...] = ()
    gemv_llvm_fn_attrs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class LinearExecutionPlan:
    """Host-side preparation and GEMM choices for one ConvRot INT8 invocation."""

    fuse_rotation_quantization: bool
    fused_num_warps: int
    rotation_num_warps: int
    quantization_num_warps: int
    gemm_block_m: int
    gemm_block_n: int
    gemm_block_k: int
    gemm_num_warps: int = 4
    gemm_num_stages: int = 3
    gemm_group_m: int = 0
    gemm_kernel: str = "triton"
    triton_specialize_m: bool = True
    triton_explicit_bias_fma: bool = False
    allow_dp4a_gemv: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.fuse_rotation_quantization, bool):
            raise ValueError("ConvRot preparation fusion choice must be boolean")
        for name in ("triton_specialize_m", "triton_explicit_bias_fma", "allow_dp4a_gemv"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"ConvRot {name} must be boolean")
        if isinstance(self.gemm_group_m, bool) or not isinstance(self.gemm_group_m, int):
            raise ValueError("ConvRot gemm_group_m must be an integer")
        if self.gemm_group_m < 0:
            raise ValueError("ConvRot gemm_group_m must be non-negative")
        if self.gemm_kernel not in ("triton", "gluon_async_copy", "gluon_tma"):
            raise ValueError("ConvRot gemm kernel must be triton, gluon_async_copy, or gluon_tma")
        for field_info in fields(LinearExecutionPlan):
            name = field_info.name
            if name in (
                "fuse_rotation_quantization",
                "gemm_group_m",
                "gemm_kernel",
                "triton_specialize_m",
                "triton_explicit_bias_fma",
                "allow_dp4a_gemv",
            ):
                continue
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"ConvRot launch dimension {name} must be a positive integer")

    @property
    def gemm_specialize_m(self) -> bool:
        """Return whether the selected implementation specializes on the row count."""
        return self.gemm_kernel == "triton" and self.triton_specialize_m

    @property
    def gemm_explicit_bias_fma(self) -> bool:
        """Return whether the selected implementation uses explicit bias FMAs."""
        return (
            self.gemm_kernel in ("gluon_async_copy", "gluon_tma") or self.triton_explicit_bias_fma
        )

    def as_dict(self) -> dict[str, int | bool | str]:
        """Report effective execution choices, omitting inactive Triton options."""
        choices = asdict(self)
        del choices["triton_specialize_m"], choices["triton_explicit_bias_fma"]
        return choices | {
            "gemm_specialize_m": self.gemm_specialize_m,
            "gemm_explicit_bias_fma": self.gemm_explicit_bias_fma,
        }


@dataclass(frozen=True, slots=True)
class GemmOperands:
    """Validated 2-D runtime tensor operands for single or paired ConvRot INT8 GEMM/GEMV."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    bias: torch.Tensor | None
    output: torch.Tensor
    second_weight: torch.Tensor
    second_scale: torch.Tensor
    second_bias: torch.Tensor | None
    paired: bool = False


@dataclass(frozen=True, slots=True)
class MultiGemmOperands:
    """Validated 2-D runtime tensor operands for 2..4-projection INT8 decode GEMV."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    packed: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], ...]
    ns: tuple[int, ...]
    num_projs: int
    bias_mask: int


@dataclass(frozen=True, slots=True)
class SwigluOperands:
    """Validated 2-D runtime tensor operands for fused paired INT8 SwiGLU GEMM."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    bias: torch.Tensor | None
    output: torch.Tensor
    second_weight: torch.Tensor
    second_scale: torch.Tensor
    second_bias: torch.Tensor | None
    activation_spec: ActivationSpec | None = None


@dataclass(frozen=True, slots=True)
class ResidualOperands:
    """Validated 2-D runtime tensor operands for fused residual INT8 GEMM."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    bias: torch.Tensor | None
    output: torch.Tensor
    residual_add: ResidualAdd
    row_offset: int


class Int8LinearBackend(Protocol):
    """Vendor-neutral planner + launcher protocol bridged by ``LinearBackend``."""

    def select_execution_plan(
        self,
        target: AcceleratorTarget,
        *,
        in_features: int,
        rows: int | None = None,
        out_features: int | None = None,
    ) -> LinearExecutionPlan: ...

    def launch_prepared_linear(
        self,
        operands: GemmOperands,
        *,
        logical_dtype: torch.dtype,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget | None = None,
    ) -> None: ...

    def supports_prepared_swiglu(
        self,
        weight_qdata: torch.Tensor,
        second_weight: torch.Tensor,
        logical_dtype: torch.dtype,
        *,
        rows: int | None = None,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget,
    ) -> bool: ...

    def try_launch_prepared_swiglu(
        self,
        operands: SwigluOperands,
        *,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget,
    ) -> bool: ...

    def try_launch_prepared_residual(
        self,
        operands: ResidualOperands,
        *,
        execution_plan: LinearExecutionPlan,
        target: AcceleratorTarget,
    ) -> bool: ...

    def try_launch_prepared_multi(
        self,
        operands: MultiGemmOperands,
        *,
        weight_qdata: Sequence[torch.Tensor],
        target: AcceleratorTarget,
    ) -> bool: ...

    def multi_gemm_plan(
        self,
        target: AcceleratorTarget,
        *,
        in_features: int = 0,
        output_tiles: int = 0,
    ) -> MultiGemmPlan | None: ...


__all__ = [
    "MAX_INT8_MULTI_GEMM_ROWS",
    "MAX_INT8_MULTI_GEMV_ROWS",
    "MAX_INT8_MULTI_PROJS",
    "SHARED_STAGES",
    "GemmOperands",
    "Int8LinearBackend",
    "LinearExecutionPlan",
    "MultiGemmOperands",
    "MultiGemmPlan",
    "ResidualOperands",
    "SwigluOperands",
]
