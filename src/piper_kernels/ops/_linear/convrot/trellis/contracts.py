"""Leaf Triton-free launch contracts and scratch-budget helpers for ConvRot Trellis linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

if TYPE_CHECKING:
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

MAX_MULTI_GEMV_PROJS = 4
SHARED_STAGES: frozenset[str] = frozenset({"gemv", "gemm", "scratch"})
TRELLIS_GEMV_MAX_SPLITK_ROWS = 8
TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES = 32 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES = 64 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_MIN_ROWS = 1024
TRELLIS_SPLITK_MIN_WEIGHT_BYTES = 2 * 1024 * 1024


def align16(value: int) -> int:
    """Return the largest alignment in ``{16, 8, 4, 1}`` dividing ``value``."""
    if value % 16 == 0:
        return 16
    if value % 8 == 0:
        return 8
    if value % 4 == 0:
        return 4
    return 1


def default_w8a8_scratch_budget(rows: int) -> int:
    """Return default bounded INT8 scratch decode budget for ``rows``."""
    return (
        TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
        if rows >= TRELLIS_LARGE_SCRATCH_MIN_ROWS
        else TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES
    )


def w8a8_chunk_rows(budget: int, out_features: int, in_features: int) -> int:
    """Resolve aligned W8A8 output-row chunk height for ``budget``."""
    raw = max(1, budget // in_features)
    align = 256 if raw >= 256 else 128
    if raw < out_features and raw >= align:
        return (raw // align) * align
    return min(out_features, raw)


@dataclass(frozen=True, slots=True)
class TrellisMultiGemvOperands:
    """Validated and 4-slot-padded operands for fused vendor multi-projection W8A8 GEMV."""

    num_projs: int
    m: int
    in_features: int
    blocks_per_row: int
    block_size: int
    total_n: int
    total_stream_bytes: int
    bias_mask: int
    has_row_offsets: bool
    bitstreams: tuple[torch.Tensor, ...]
    block_scales: tuple[torch.Tensor, ...]
    scales: tuple[torch.Tensor, ...]
    row_offsets: tuple[torch.Tensor | None, ...]
    biases: tuple[torch.Tensor, ...]
    outputs: tuple[torch.Tensor, ...]
    ns: tuple[int, ...]
    bs_bytes: tuple[int, ...]
    uniform_bpbs: tuple[int, ...]


type UnpreparedLaunchFn = Callable[
    [
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor | None",
        "torch.Tensor | None",
        "torch.Tensor",
    ],
    None,
]
type PreparedLaunchFn = Callable[
    [
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor | None",
        "torch.Tensor | None",
        "torch.Tensor",
    ],
    None,
]
type MultiLaunchFn = Callable[
    ["torch.Tensor", "torch.Tensor", TrellisMultiGemvOperands],
    None,
]
type CompileCallback = Callable[
    ["ASTSource", "GPUTarget", dict[str, object]],
    "triton.compiler.CompiledKernel",
]
type OfflineCompileFn = Callable[
    ["GPUTarget", "torch.dtype", "torch.dtype | None", CompileCallback],
    "triton.compiler.CompiledKernel",
]


@dataclass(frozen=True, slots=True)
class LinearPlanInputs:
    """Pure-Python workload geometry and alignment facts for 1-shot backend planning."""

    target: AcceleratorTarget
    rows: int
    out_features: int
    in_features: int
    block_size: int
    num_sms: int
    group_size: int = 0
    num_projs: int = 1
    stream_bytes: int | None = None
    min_stream_bytes: int | None = None
    x_ptr_align: int = 16
    bs_ptr_align: int = 16
    bs_len_align: int = 16
    bscale_ptr_align: int = 16
    has_bias: bool = False
    bias_mask: int = 0
    has_row_offsets: bool = True


@dataclass(frozen=True, slots=True)
class KernelPlan[LaunchFn]:
    """1-shot runtime launch plan resolved by a vendor backend."""

    name: str
    launch: LaunchFn
    config: object


@dataclass(frozen=True, slots=True)
class PreparedLinearPlan:
    """1-shot runtime plan for prepared single-projection Trellis linear."""

    kernel: KernelPlan[PreparedLaunchFn] | None
    scratch_budget: int


@dataclass(frozen=True, slots=True)
class CompileCandidate:
    """Offline ISA compile candidate resolved by a vendor backend."""

    name: str
    compile: OfflineCompileFn
    config: object


class TrellisLinearBackend(Protocol):
    """1-shot vendor planner protocol for ConvRot Trellis linear."""

    def plan_unprepared(self, inp: LinearPlanInputs) -> KernelPlan[UnpreparedLaunchFn] | None: ...

    def plan_prepared(self, inp: LinearPlanInputs) -> PreparedLinearPlan: ...

    def plan_multi(self, inp: LinearPlanInputs) -> KernelPlan[MultiLaunchFn] | None: ...

    def plan_compile_candidates(self, inp: LinearPlanInputs) -> tuple[CompileCandidate, ...]: ...


__all__ = [
    "MAX_MULTI_GEMV_PROJS",
    "SHARED_STAGES",
    "TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES",
    "TRELLIS_GEMV_MAX_SPLITK_ROWS",
    "TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES",
    "TRELLIS_LARGE_SCRATCH_MIN_ROWS",
    "TRELLIS_SPLITK_MIN_WEIGHT_BYTES",
    "CompileCallback",
    "CompileCandidate",
    "KernelPlan",
    "LinearPlanInputs",
    "MultiLaunchFn",
    "OfflineCompileFn",
    "PreparedLaunchFn",
    "PreparedLinearPlan",
    "TrellisLinearBackend",
    "TrellisMultiGemvOperands",
    "UnpreparedLaunchFn",
    "align16",
    "default_w8a8_scratch_budget",
    "w8a8_chunk_rows",
]
