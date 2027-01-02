"""Leaf Triton-free launch contracts and scratch-budget helpers for ConvRot Trellis linear."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from piper_kernels._triton.targets import AcceleratorTarget, resolve_last_level_cache_bytes
from piper_kernels.weights.trellis._layout import stored_bytes_bounds

if TYPE_CHECKING:
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

MAX_MULTI_GEMV_PROJS = 4
SHARED_STAGES: frozenset[str] = frozenset({"gemv", "gemm", "gemv_max_rows", "gemm_max_rows"})
TRELLIS_GEMV_MAX_SPLITK_ROWS = 8
TRELLIS_GEMV_MAX_PART_BYTES = 32 * 1024 * 1024
TRELLIS_GEMM_SPLITK_MAX = 8
TRELLIS_GEMM_SPLITK_MAX_PART_BYTES = 16 * 1024 * 1024
TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES = 32 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES = 64 * 1024 * 1024
TRELLIS_LARGE_SCRATCH_MIN_ROWS = 1024
TRELLIS_LARGE_LLC_MIN_BYTES = 96 * 1024 * 1024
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


def default_w8a8_scratch_budget(
    rows: int = 0,
    *,
    target: AcceleratorTarget | None = None,
    last_level_cache_bytes: int = 0,
) -> int:
    """Return bounded INT8 scratch decode budget sized to hardware LLC or large-batch rows."""
    llc = (
        resolve_last_level_cache_bytes(target, last_level_cache_bytes)
        if target is not None
        else max(0, last_level_cache_bytes)
    )
    if rows >= TRELLIS_LARGE_SCRATCH_MIN_ROWS or llc >= TRELLIS_LARGE_LLC_MIN_BYTES:
        return TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
    return TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES


def w8a8_chunk_rows(budget: int, out_features: int, in_features: int) -> int:
    """Resolve aligned W8A8 output-row chunk height for ``budget``."""
    raw = max(1, budget // in_features)
    align = 256 if raw >= 256 else 128
    if raw < out_features and raw >= align:
        return (raw // align) * align
    return min(out_features, raw)


@dataclass(frozen=True, slots=True)
class TrellisMultiGemvOperands:
    """Validated and 4-slot-padded operands for fused vendor multi-projection W8A8 GEMV/GEMM."""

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
    num_projs: int = 1
    stream_bytes: int | None = None
    min_stream_bytes: int | None = None
    x_ptr_align: int = 16
    bs_ptr_align: int = 16
    bs_len_align: int = 16
    has_bias: bool = False
    has_row_offsets: bool = True


def resolve_stream_bytes(
    inp: LinearPlanInputs, blocks_per_row: int, *, check_min: bool
) -> int | None:
    """Validate 32-bit row-offset and 8 GiB bitstream bounds; return effective stream bytes."""
    min_stored, max_stored = stored_bytes_bounds(inp.block_size)
    if inp.has_row_offsets and inp.out_features * max_stored >= 2**31:
        return None
    if inp.stream_bytes is None:
        if inp.out_features * blocks_per_row * max_stored >= 2**33:
            return None
        return inp.out_features * blocks_per_row * (inp.block_size // 2)
    if inp.stream_bytes < 4 or inp.stream_bytes % 4 != 0 or inp.stream_bytes >= 2**33:
        return None
    if check_min and inp.stream_bytes < inp.out_features * blocks_per_row * min_stored:
        return None
    return inp.stream_bytes


def gemm_max_split_k(
    inp: LinearPlanInputs,
    *,
    blocks_per_row: int,
    weight_bytes: int,
    calibrated: bool,
    min_weight_bytes: int = 0,
    min_k_per_split: int = 1,
) -> int:
    """Compute safe GEMM Split-K ceiling from partial-buffer memory budget and K depth."""
    if blocks_per_row < 2:
        return 1
    max_sk_part = TRELLIS_GEMM_SPLITK_MAX_PART_BYTES // max(1, inp.rows * inp.out_features * 4)
    if calibrated:
        return max(1, min(TRELLIS_GEMM_SPLITK_MAX, max_sk_part, blocks_per_row))
    if weight_bytes < min_weight_bytes:
        return 1
    min_blocks_per_split = max(2, (min_k_per_split + inp.block_size - 1) // inp.block_size)
    return max(
        1,
        min(TRELLIS_GEMM_SPLITK_MAX, max_sk_part, blocks_per_row // min_blocks_per_split),
    )


@dataclass(frozen=True, slots=True)
class KernelPlan[LaunchFn]:
    """1-shot runtime launch plan resolved by a vendor backend."""

    name: str
    launch: LaunchFn
    config: object


@dataclass(frozen=True, slots=True)
class CompileCandidate:
    """Offline ISA compile candidate resolved by a vendor backend."""

    name: str
    compile: OfflineCompileFn
    config: object


class TrellisLinearBackend(Protocol):
    """1-shot vendor planner protocol for ConvRot Trellis linear."""

    def plan_prepared(self, inp: LinearPlanInputs) -> KernelPlan[PreparedLaunchFn] | None: ...

    def plan_multi(self, inp: LinearPlanInputs) -> KernelPlan[MultiLaunchFn] | None: ...

    def plan_compile_candidates(self, inp: LinearPlanInputs) -> tuple[CompileCandidate, ...]: ...


__all__ = [
    "MAX_MULTI_GEMV_PROJS",
    "SHARED_STAGES",
    "TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES",
    "TRELLIS_GEMM_SPLITK_MAX",
    "TRELLIS_GEMM_SPLITK_MAX_PART_BYTES",
    "TRELLIS_GEMV_MAX_PART_BYTES",
    "TRELLIS_GEMV_MAX_SPLITK_ROWS",
    "TRELLIS_LARGE_LLC_MIN_BYTES",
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
    "TrellisLinearBackend",
    "TrellisMultiGemvOperands",
    "align16",
    "default_w8a8_scratch_budget",
    "gemm_max_split_k",
    "resolve_stream_bytes",
    "w8a8_chunk_rows",
]
