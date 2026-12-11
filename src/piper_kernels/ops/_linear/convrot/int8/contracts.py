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

SHARED_STAGES: frozenset[str] = frozenset({"gemm"})


@dataclass(frozen=True, slots=True)
class LinearExecutionPlan:
    """Host-side preparation and GEMM choices for one ConvRot INT8 invocation."""

    fuse_rotation_quantization: bool
    fused_num_warps: int
    rotation_num_warps: int
    quantization_num_warps: int
    matmul_block_m: int
    matmul_block_n: int
    matmul_block_k: int
    matmul_num_warps: int = 4
    matmul_num_stages: int = 3
    matmul_group_m: int = 0
    matmul_kernel: str = "triton"
    triton_specialize_m: bool = True
    triton_explicit_bias_fma: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.fuse_rotation_quantization, bool):
            raise ValueError("ConvRot preparation fusion choice must be boolean")
        for name in ("triton_specialize_m", "triton_explicit_bias_fma"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"ConvRot {name} must be boolean")
        if isinstance(self.matmul_group_m, bool) or not isinstance(self.matmul_group_m, int):
            raise ValueError("ConvRot matmul_group_m must be an integer")
        if self.matmul_group_m < 0:
            raise ValueError("ConvRot matmul_group_m must be non-negative")
        if self.matmul_kernel not in ("triton", "gluon_async_copy", "gluon_tma"):
            raise ValueError("ConvRot matmul kernel must be triton, gluon_async_copy, or gluon_tma")
        for field_info in fields(LinearExecutionPlan):
            name = field_info.name
            if name in (
                "fuse_rotation_quantization",
                "matmul_group_m",
                "matmul_kernel",
                "triton_specialize_m",
                "triton_explicit_bias_fma",
            ):
                continue
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"ConvRot launch dimension {name} must be a positive integer")

    @property
    def matmul_specialize_m(self) -> bool:
        """Return whether the selected implementation specializes on the row count."""
        return self.matmul_kernel == "triton" and self.triton_specialize_m

    @property
    def matmul_explicit_bias_fma(self) -> bool:
        """Return whether the selected implementation uses explicit bias FMAs."""
        return (
            self.matmul_kernel in ("gluon_async_copy", "gluon_tma") or self.triton_explicit_bias_fma
        )

    def as_dict(self) -> dict[str, int | bool | str]:
        """Report effective execution choices, omitting inactive Triton options."""
        choices = asdict(self)
        del choices["triton_specialize_m"], choices["triton_explicit_bias_fma"]
        return choices | {
            "matmul_specialize_m": self.matmul_specialize_m,
            "matmul_explicit_bias_fma": self.matmul_explicit_bias_fma,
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


class Int8VendorBackend(Protocol):
    """Vendor-neutral planner + launcher protocol bridged by ``LinearBackend``."""

    def supports_target(self, target: AcceleratorTarget) -> bool: ...

    def select_execution_plan(
        self,
        target: AcceleratorTarget,
        *,
        in_features: int,
        rows: int | None = None,
        out_features: int | None = None,
    ) -> LinearExecutionPlan: ...

    def fused_rotate_quantize_input(  # noqa: PLR0913
        self,
        input: torch.Tensor,  # noqa: A002
        input_qdata: torch.Tensor,
        row_scales: torch.Tensor,
        group_size: int,
        *,
        activation_fn: str | None = None,
        input_scale: torch.Tensor | None = None,
        up_first: bool = False,
        gate_bound: float | None = None,
        up_bound: float | None = None,
        gate_alpha: float | None = None,
        up_bias: float | None = None,
        num_warps: int,
        target: AcceleratorTarget | None = None,
    ) -> None: ...

    def quantize_input(
        self,
        rotated: torch.Tensor,
        input_qdata: torch.Tensor,
        row_scales: torch.Tensor,
        *,
        input_scale: torch.Tensor | None = None,
        num_warps: int,
        target: AcceleratorTarget | None = None,
    ) -> None: ...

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

    def try_launch_multi_gemv(
        self,
        target: AcceleratorTarget,
        weight_qdata: Sequence[torch.Tensor],
        operands: MultiGemmOperands,
    ) -> bool: ...


__all__ = [
    "SHARED_STAGES",
    "GemmOperands",
    "Int8VendorBackend",
    "LinearExecutionPlan",
    "MultiGemmOperands",
    "ResidualOperands",
    "SwigluOperands",
]
