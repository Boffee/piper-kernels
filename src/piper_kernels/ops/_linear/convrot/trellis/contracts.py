"""Leaf Triton-free launch contracts and scratch-budget helpers for ConvRot Trellis linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear._splitk import select_split_k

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
_TRELLIS_SPLITK_MAX = 8


def select_generic_split_k(
    num_sms: int,
    rows: int,
    out_features: int,
    blocks_per_row: int,
    weight_bytes: int,
    block_m: int,
    *,
    block_n: int = 1,
) -> int:
    """Compute generic Split-K factor for bounded small-batch Trellis GEMV."""
    if rows > TRELLIS_GEMV_MAX_SPLITK_ROWS:
        return 1
    output_tiles = ((out_features + block_n - 1) // block_n) * ((rows + block_m - 1) // block_m)
    return select_split_k(
        num_sms,
        output_tiles=output_tiles,
        k_tiles=blocks_per_row,
        weight_bytes=weight_bytes,
        min_weight_bytes=TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
        max_split_k=_TRELLIS_SPLITK_MAX,
        cta_multiplier=4,
        min_k_tiles=4,
        min_tiles_per_split=2,
    )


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
class TrellisMultiGemvSlots:
    """Validated and 4-slot-padded operands for fused vendor multi-projection W8A8 GEMV."""

    num_projs: int
    m: int
    in_features: int
    blocks_per_row: int
    block_size: int
    total_n: int
    total_stream_bytes: int
    bias_mask: int
    bitstreams: tuple[torch.Tensor, ...]
    block_scales: tuple[torch.Tensor, ...]
    scales: tuple[torch.Tensor, ...]
    row_offsets: tuple[torch.Tensor, ...]
    biases: tuple[torch.Tensor, ...]
    outputs: tuple[torch.Tensor, ...]
    ns: tuple[int, ...]
    bs_bytes: tuple[int, ...]


type UnpreparedLaunchFn = Callable[
    [
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor",
        "torch.Tensor",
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
        "torch.Tensor",
        "torch.Tensor | None",
        "torch.Tensor",
    ],
    None,
]
type MultiLaunchFn = Callable[
    ["torch.Tensor", "torch.Tensor", TrellisMultiGemvSlots],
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
    reduce_key: str | None = None
    explicit_bias_fma: bool = False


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
    "TrellisMultiGemvSlots",
    "UnpreparedLaunchFn",
    "default_w8a8_scratch_budget",
    "select_generic_split_k",
    "w8a8_chunk_rows",
]
