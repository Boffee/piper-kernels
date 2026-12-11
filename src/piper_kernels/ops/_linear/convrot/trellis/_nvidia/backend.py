"""NVIDIA SM80+ 1-shot planner backend bridging ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from piper_kernels.ops._linear._splitk import select_split_k
from piper_kernels.weights.trellis._layout import stored_bytes_bounds

from ..contracts import (
    TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES,
    TRELLIS_LARGE_SCRATCH_MIN_ROWS,
    TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
    CompileCandidate,
    KernelPlan,
    LinearPlanInputs,
    MultiLaunchFn,
    PreparedLinearPlan,
    UnpreparedLaunchFn,
    default_w8a8_scratch_budget,
    w8a8_chunk_rows,
)
from .launch import (
    NvidiaGemmLaunch,
    NvidiaGemvLaunch,
    compile_gemm,
    compile_gemv,
    compile_gemv_multi,
    launch_gemm,
    launch_gemv,
    launch_gemv_multi,
)
from .tuning import (
    NvidiaArchTuning,
    gemm_max_rows,
    resolve_arch_tuning,
)

# Fixed NVIDIA kernel ABI and scheduling invariants (shared across SM80..SM121).
_GEMV_BLOCK_K = 128
_GEMV_MIN_CTAS_PER_SM = 12
_GEMV_WARPS_K_MAX_ROWS_PER_SM = 16
_GEMV_WARPS_K_TARGET_WARPS_PER_SM = 24
_GEMV_WARPS_N2_MAX_ROWS_PER_SM = 32
_GEMV_WARPS_N2_WIDE_MIN_BLOCKS = 32
_GEMV_TINY_N_SPLITK_MIN_WEIGHT_BYTES = 512 * 1024
_GEMM_MIN_K_PER_SPLIT = 1024
_GEMM_HIGH_TILE_SPLITK_MIN_WEIGHT_BYTES = 4 * 1024 * 1024


def _chunk_uses_gluon_tma(rows: int, chunk_rows: int, *, min_row_tile_product: int) -> bool:
    return (
        rows > 32 and chunk_rows > 64 and rows * ((chunk_rows + 255) // 256) >= min_row_tile_product
    )


def _scratch_budget(arch: NvidiaArchTuning | None, inp: LinearPlanInputs) -> int:
    if arch is None or inp.rows >= TRELLIS_LARGE_SCRATCH_MIN_ROWS:
        return default_w8a8_scratch_budget(inp.rows)
    sc = arch.scratch
    tma_threshold = sc.tma_large_weight_decoded_bytes
    if (
        tma_threshold is None
        or sc.tma_large_weight_max_small_batch is None
        or sc.tma_min_row_tile_product is None
        or inp.in_features <= 0
        or inp.out_features <= 0
    ):
        return TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES
    decoded_bytes = inp.out_features * inp.in_features
    if decoded_bytes > tma_threshold and inp.rows <= sc.tma_large_weight_max_small_batch:
        return TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
    if decoded_bytes <= TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES or decoded_bytes > tma_threshold:
        chunk_default = w8a8_chunk_rows(
            TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES, inp.out_features, inp.in_features
        )
        chunk_large = w8a8_chunk_rows(
            TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES, inp.out_features, inp.in_features
        )
        if not _chunk_uses_gluon_tma(
            inp.rows, chunk_default, min_row_tile_product=sc.tma_min_row_tile_product
        ) and _chunk_uses_gluon_tma(
            inp.rows, chunk_large, min_row_tile_product=sc.tma_min_row_tile_product
        ):
            return TRELLIS_LARGE_SCRATCH_DECODE_MAX_BYTES
    return TRELLIS_DEFAULT_SCRATCH_DECODE_MAX_BYTES


def _select_gemv_warps_k(
    arch: NvidiaArchTuning,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    blocks_per_row: int,
) -> int:
    sms = max(1, num_sms)
    low_n_cap = sms * (_GEMV_WARPS_K_MAX_ROWS_PER_SM if rows <= 4 else _GEMV_MIN_CTAS_PER_SM)
    if out_features >= low_n_cap:
        return 1
    target_warps = sms * (_GEMV_WARPS_K_TARGET_WARPS_PER_SM if rows <= 4 else _GEMV_MIN_CTAS_PER_SM)
    wk_cap = (
        16
        if (out_features < sms and rows <= 4)
        else (8 if rows <= 4 else arch.gemv.warps_k_cap_large_m)
    )
    max_wk = min(wk_cap, blocks_per_row // 2, blocks_per_row & -blocks_per_row)
    warps_k = 1
    while warps_k * 2 <= max_wk and out_features * warps_k < target_warps:
        warps_k *= 2
    return warps_k


def _select_gemv_rpw_and_split_k(
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    blocks_per_row: int,
    block_size: int,
    max_rpw: int,
    warps_k: int,
) -> tuple[int, int]:
    sms = max(1, num_sms)
    if warps_k > 1:
        rows_per_warp = 1
        n_tiles = out_features * warps_k
        k_tiles = blocks_per_row // warps_k
        if n_tiles >= sms * 8 or k_tiles < 16:
            return 1, 1
    else:
        min_ctas = sms * _GEMV_MIN_CTAS_PER_SM
        if (out_features + max_rpw - 1) // max_rpw >= min_ctas:
            return max_rpw, 1
        if max_rpw >= 4 and (out_features + 1) // 2 >= min_ctas:
            return 2, 1
        if block_size == 256:
            rows_per_warp = 1
            if out_features >= min_ctas:
                return 1, 1
        else:
            rows_per_warp = max_rpw
        n_tiles = (out_features + rows_per_warp - 1) // rows_per_warp
        k_tiles = blocks_per_row

    max_sk = min(
        4 if rows == 1 else 8,
        max(1, (32 * 1024 * 1024) // max(1, rows * out_features * 4)),
        max(1, (2**31 - 1) // max(1, rows * out_features)),
    )
    if max_sk <= 1:
        raw_sk = 1
    elif warps_k > 1 or block_size == 256:
        very_low_n = warps_k > 1 or n_tiles < sms * 4
        raw_sk = select_split_k(
            num_sms,
            output_tiles=n_tiles,
            k_tiles=k_tiles,
            weight_bytes=out_features * blocks_per_row * (block_size // 2),
            min_weight_bytes=(
                _GEMV_TINY_N_SPLITK_MIN_WEIGHT_BYTES
                if (warps_k > 1 or n_tiles < sms * 2)
                else TRELLIS_SPLITK_MIN_WEIGHT_BYTES
            ),
            max_split_k=max_sk,
            cta_multiplier=16,
            min_k_tiles=16 if very_low_n else 32,
            min_tiles_per_split=4 if very_low_n else 16,
            round_up=False,
        )
    else:
        raw_sk = select_split_k(
            num_sms,
            output_tiles=n_tiles,
            k_tiles=k_tiles,
            weight_bytes=out_features * blocks_per_row * (block_size // 2),
            min_weight_bytes=TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
            max_split_k=max_sk,
            cta_multiplier=32,
            min_k_tiles=8,
            min_tiles_per_split=2,
            round_up=False,
        )
    split_k = 1 << (max(1, raw_sk).bit_length() - 1)
    if warps_k == 1 and block_size != 256 and split_k == 1 and n_tiles < sms * 2:
        rows_per_warp = 1
    return rows_per_warp, split_k


def _max_rpw(arch: NvidiaArchTuning, *, rows: int, block_size: int) -> int:
    gv = arch.gemv
    if block_size == 256:
        return gv.max_rpw_bs256_small_m if rows <= 4 else gv.max_rpw_bs256_large_m
    if block_size == 128:
        return gv.max_rpw_bs128
    return 4 if rows <= 4 else 2


def _select_gemv_launch(
    arch: NvidiaArchTuning,
    inp: LinearPlanInputs,
) -> NvidiaGemvLaunch | None:
    gv = arch.gemv
    if (
        not 1 <= inp.rows <= gv.max_rows
        or inp.num_sms <= 0
        or inp.out_features <= 0
        or inp.in_features <= 0
        or inp.block_size not in (64, 128, 256)
        or inp.in_features % inp.block_size != 0
        or inp.rows * inp.out_features >= 2**31
        or inp.rows * inp.in_features >= 2**31
    ):
        return None
    blocks_per_row = inp.in_features // inp.block_size
    _, max_width = stored_bytes_bounds(inp.block_size)
    if (
        inp.out_features * max_width >= 2**31
        or inp.out_features * blocks_per_row * max_width >= 2**33
    ):
        return None

    warps_k = _select_gemv_warps_k(
        arch,
        inp.num_sms,
        inp.rows,
        out_features=inp.out_features,
        blocks_per_row=blocks_per_row,
    )
    sms = max(1, inp.num_sms)
    if warps_k == 1 and gv.enable_warps_n2_bs256 and inp.block_size == 256:
        if inp.rows <= 2 and (
            sms * _GEMV_WARPS_K_MAX_ROWS_PER_SM
            <= inp.out_features
            <= sms * _GEMV_WARPS_N2_MAX_ROWS_PER_SM
        ):
            return NvidiaGemvLaunch(
                block_m=inp.rows,
                block_k=_GEMV_BLOCK_K,
                num_warps=2,
                rows_per_warp=1,
                split_k=1,
                warps_k=1,
                maxnreg=gv.warps_n2_maxnreg_m12,
                use_pdl=arch.use_pdl,
            )
        if inp.out_features > sms * _GEMV_WARPS_N2_MAX_ROWS_PER_SM and (
            (inp.rows <= 2 and blocks_per_row >= _GEMV_WARPS_N2_WIDE_MIN_BLOCKS)
            or inp.rows in (3, 4)
        ):
            return NvidiaGemvLaunch(
                block_m=inp.rows,
                block_k=_GEMV_BLOCK_K,
                num_warps=2,
                rows_per_warp=2,
                split_k=1,
                warps_k=1,
                maxnreg=gv.warps_n2_maxnreg_m12 if inp.rows <= 2 else gv.warps_n2_maxnreg_m34,
                use_pdl=arch.use_pdl,
            )

    rows_per_warp, split_k = _select_gemv_rpw_and_split_k(
        inp.num_sms,
        inp.rows,
        out_features=inp.out_features,
        blocks_per_row=blocks_per_row,
        block_size=inp.block_size,
        max_rpw=_max_rpw(arch, rows=inp.rows, block_size=inp.block_size),
        warps_k=warps_k,
    )
    maxnreg: int | None = None
    if inp.block_size == 256:
        if warps_k > 1:
            maxnreg = gv.maxnreg_bs256_wk_m1 if inp.rows == 1 else gv.maxnreg_bs256_wk_m2p
    elif inp.block_size == 128:
        maxnreg = gv.maxnreg_bs128_small_m if inp.rows <= 4 else gv.maxnreg_bs128_large_m

    return NvidiaGemvLaunch(
        block_m=inp.rows,
        block_k=_GEMV_BLOCK_K,
        num_warps=warps_k,
        rows_per_warp=rows_per_warp,
        split_k=split_k,
        warps_k=warps_k,
        maxnreg=maxnreg,
        use_pdl=arch.use_pdl,
    )


def _gemv_aligned(inp: LinearPlanInputs, spec: NvidiaGemvLaunch) -> bool:
    if inp.block_size <= 0:
        return False
    align = 8 if inp.block_size == 256 else 4
    blocks_per_row = inp.in_features // inp.block_size
    return (
        inp.x_ptr_align >= align
        and inp.bs_ptr_align >= align
        and inp.bs_len_align >= align
        and (inp.min_stream_bytes is None or inp.min_stream_bytes >= align)
        and (spec.warps_k == 1 or blocks_per_row % spec.warps_k == 0)
    )


def _select_gemm_launch(
    arch: NvidiaArchTuning,
    inp: LinearPlanInputs,
) -> NvidiaGemmLaunch | None:
    gm = arch.gemm
    max_rows = gemm_max_rows(
        arch,
        out_features=inp.out_features,
        in_features=inp.in_features,
    )
    if (
        not arch.gemv.max_rows < inp.rows <= max_rows
        or inp.block_size not in (64, 128, 256)
        or inp.out_features <= 0
        or inp.in_features <= 0
        or inp.in_features % inp.block_size != 0
    ):
        return None

    block_k = 128 if inp.block_size in (128, 256) else 64
    regime = next(r.cfg for r in gm.rules if inp.rows <= r.max_rows)
    blocks_per_row = inp.in_features // inp.block_size
    min_stored, max_stored = stored_bytes_bounds(inp.block_size)
    min_bytes = inp.out_features * blocks_per_row * min_stored
    if (
        inp.out_features * max_stored >= 2**31
        or (
            inp.stream_bytes is not None
            and (inp.stream_bytes < min_bytes or inp.stream_bytes >= 2**33)
        )
        or (inp.stream_bytes is None and inp.out_features * blocks_per_row * max_stored >= 2**33)
    ):
        return None
    weight_bytes = (
        inp.stream_bytes
        if inp.stream_bytes is not None
        else inp.out_features * blocks_per_row * (inp.block_size // 2)
    )
    padded_rows = ((inp.rows + regime.block_m - 1) // regime.block_m) * regime.block_m
    if padded_rows * inp.in_features >= 2**31 or padded_rows * inp.out_features >= 2**31:
        return None

    output_tiles = ((inp.out_features + regime.block_n - 1) // regime.block_n) * (
        (inp.rows + regime.block_m - 1) // regime.block_m
    )
    max_sk_i32 = 1 + max(
        0,
        (2**31 - 1 - padded_rows * inp.out_features) // max(1, inp.rows * inp.out_features),
    )
    max_sk_l2 = min(
        regime.max_split_k,
        regime.max_part_bytes // max(1, inp.rows * inp.out_features * 4),
        max_sk_i32,
    )
    min_blocks_per_split = max(2, (_GEMM_MIN_K_PER_SPLIT + inp.block_size - 1) // inp.block_size)
    min_weight_bytes = (
        TRELLIS_SPLITK_MIN_WEIGHT_BYTES
        if output_tiles <= max(1, inp.num_sms)
        else _GEMM_HIGH_TILE_SPLITK_MIN_WEIGHT_BYTES
    )
    raw_sk = (
        select_split_k(
            inp.num_sms,
            output_tiles=output_tiles,
            k_tiles=blocks_per_row,
            weight_bytes=weight_bytes,
            min_weight_bytes=min_weight_bytes,
            max_split_k=max_sk_l2,
            cta_multiplier=regime.cta_mult,
            min_k_tiles=min_blocks_per_split * 2,
            min_tiles_per_split=min_blocks_per_split,
            round_up=False,
        )
        if max_sk_l2 > 1
        else 1
    )
    return NvidiaGemmLaunch(
        block_m=regime.block_m,
        block_n=regime.block_n,
        block_k=block_k,
        warps_m=regime.warps_m,
        warps_n=regime.warps_n,
        split_k=1 << (raw_sk.bit_length() - 1),
        maxnreg=gm.bs256_maxnreg if inp.block_size == 256 else None,
    )


def _with_maxnreg(spec: NvidiaGemvLaunch, maxnreg: int | None) -> NvidiaGemvLaunch:
    return spec if spec.maxnreg == maxnreg else replace(spec, maxnreg=maxnreg)


def _gemv_effective_spec(spec: NvidiaGemvLaunch, *, has_bias: bool) -> NvidiaGemvLaunch:
    return _with_maxnreg(spec, spec.maxnreg if (spec.split_k > 1 or not has_bias) else None)


def _multi_gemv_effective_spec(
    arch: NvidiaArchTuning,
    spec: NvidiaGemvLaunch,
    *,
    block_size: int,
    bias_mask: int,
) -> NvidiaGemvLaunch:
    uncap = bias_mask != 0 or (
        arch.gemv.uncap_multi_bs128_m1 and block_size == 128 and spec.block_m == 1
    )
    return _with_maxnreg(spec, None if uncap else spec.maxnreg)


class NvidiaBackend:
    """1-shot planner backend for NVIDIA SM80+ ConvRot Trellis linear."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, inp: LinearPlanInputs) -> NvidiaArchTuning | None:
        return self._arch if self._arch is not None else resolve_arch_tuning(inp.target)

    def plan_unprepared(self, inp: LinearPlanInputs) -> KernelPlan[UnpreparedLaunchFn] | None:
        del inp
        return None

    def plan_prepared(self, inp: LinearPlanInputs) -> PreparedLinearPlan:
        arch = self._resolve_arch(inp)
        budget = _scratch_budget(arch, inp)
        if arch is None:
            return PreparedLinearPlan(kernel=None, scratch_budget=budget)

        gemv = _select_gemv_launch(arch, inp)
        if gemv is not None and _gemv_aligned(inp, gemv):
            spec = _gemv_effective_spec(gemv, has_bias=inp.has_bias)
            return PreparedLinearPlan(
                KernelPlan("gemv", partial(launch_gemv, spec=spec), spec),
                budget,
            )

        gemm = _select_gemm_launch(arch, inp)
        if (
            gemm is not None
            and inp.x_ptr_align >= 16
            and inp.bs_ptr_align >= 4
            and inp.bs_len_align >= 4
            and (inp.min_stream_bytes is None or inp.min_stream_bytes >= 4)
        ):
            return PreparedLinearPlan(
                KernelPlan("gemm", partial(launch_gemm, spec=gemm), gemm),
                budget,
            )

        return PreparedLinearPlan(kernel=None, scratch_budget=budget)

    def plan_multi(self, inp: LinearPlanInputs) -> KernelPlan[MultiLaunchFn] | None:
        arch = self._resolve_arch(inp)
        if arch is None:
            return None
        gemv = _select_gemv_launch(arch, inp)
        if gemv is None or gemv.split_k != 1 or not _gemv_aligned(inp, gemv):
            return None
        spec = _multi_gemv_effective_spec(
            arch, gemv, block_size=inp.block_size, bias_mask=inp.bias_mask
        )
        return KernelPlan("gemv_multi", partial(launch_gemv_multi, spec=spec), spec)

    def plan_compile_candidates(self, inp: LinearPlanInputs) -> tuple[CompileCandidate, ...]:
        arch = self._resolve_arch(inp)
        if arch is None:
            return ()
        candidates: list[CompileCandidate] = []

        if inp.num_projs > 1:
            gemv = _select_gemv_launch(arch, inp)
            if gemv is not None and gemv.split_k == 1:
                spec = _multi_gemv_effective_spec(
                    arch, gemv, block_size=inp.block_size, bias_mask=inp.bias_mask
                )
                candidates.append(
                    CompileCandidate(
                        "gemv_multi",
                        partial(
                            compile_gemv_multi,
                            spec=spec,
                            num_projs=inp.num_projs,
                            block_size=inp.block_size,
                        ),
                        spec,
                        explicit_bias_fma=True,
                    )
                )
            return tuple(candidates)

        gemv = _select_gemv_launch(arch, inp)
        if gemv is not None:
            spec = _gemv_effective_spec(gemv, has_bias=inp.has_bias)
            candidates.append(
                CompileCandidate(
                    "gemv",
                    partial(compile_gemv, spec=spec, block_size=inp.block_size),
                    spec,
                    reduce_key="gemv_reduce" if spec.split_k > 1 else None,
                    explicit_bias_fma=True,
                )
            )

        gemm = _select_gemm_launch(arch, inp)
        if gemm is not None:
            candidates.append(
                CompileCandidate(
                    "gemm",
                    partial(compile_gemm, spec=gemm, block_size=inp.block_size),
                    gemm,
                    reduce_key="gemm_reduce" if gemm.split_k > 1 else None,
                    explicit_bias_fma=True,
                )
            )

        return tuple(candidates)


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Build an NVIDIA backend, either resolving tuning per-target or pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "LinearPlanInputs",
    "NvidiaBackend",
    "NvidiaGemmLaunch",
    "NvidiaGemvLaunch",
    "make_backend",
]
