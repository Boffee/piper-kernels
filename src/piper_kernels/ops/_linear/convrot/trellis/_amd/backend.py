"""AMD gfx1200/gfx1201 1-shot planner backend bridging ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from functools import partial

from piper_kernels._triton._amd_gluon_wave32 import dodge_rdna4_wave_cliff
from piper_kernels._triton.targets import (
    RDNA4_INT8_ACCUMULATOR_SEED,
    RDNA4_INT8_ACCUMULATOR_SEED_MIN_REDUCTION,
    RDNA4_MIN_FULL_GRID_TILES,
)
from piper_kernels.ops._linear._splitk import INT8_MIN_SPLITK_WEIGHT_BYTES, select_split_k
from piper_kernels.weights.trellis._layout import VALID_BLOCK_SIZES, stored_bytes_bounds

from ..contracts import (
    CompileCandidate,
    KernelPlan,
    LinearPlanInputs,
    MultiLaunchFn,
    PreparedLinearPlan,
    UnpreparedLaunchFn,
    default_w8a8_scratch_budget,
    select_generic_split_k,
)
from .launch import (
    AmdFusedRotQuantLaunch,
    AmdGluonW8A8Launch,
    AmdInt8GemvLaunch,
    AmdMultiWarpLaunch,
    AmdMultiWarpLdsLaunch,
    AmdMultiWarpSplitkLaunch,
    compile_fused_rotquant_gemv,
    compile_gluon_w8a8,
    compile_int8_gemv,
    compile_int8_multi_gemv,
    compile_int8_multi_lds_gemv,
    compile_int8_multiwarp_lds_gemv,
    compile_int8_multiwarp_splitk_gemv,
    launch_fused_rotquant_gemv,
    launch_w8a8,
    launch_w8a8_gemv,
    launch_w8a8_multi_gemv,
    launch_w8a8_multi_lds_gemv,
    launch_w8a8_multiwarp_lds_gemv,
    launch_w8a8_multiwarp_splitk_gemv,
)
from .tuning import (
    AmdArchTuning,
    match_gemv_max_rows,
    match_gluon_tile,
    resolve_arch_tuning,
)

# Fixed RDNA4 kernel ABI and wave-slot geometry constraints (not per-SKU tuning knobs).
_MULTIWARP_MAX_ROWS = 4
_MULTIWARP_MAX_OUT_FEATURES = 16384
_WAVES_PER_WGP = 64
_MULTIWARP_SPLITK_MAX_ROWS_PER_WGP = 16
_MULTIWARP_SPLITK_BPW = (2, 3, 4)
_MULTIWARP_SPLITK_WARPS = (2, 4, 8, 16)
_MULTIWARP_LDS_BPR = (4, 8, 12, 16, 24, 32)
_FUSED_ROTQUANT_MAX_ROWS = 4
_FUSED_ROTQUANT_IN_FEATURES = (1024, 2048, 4096)
_FUSED_ROTQUANT_MAX_OUT_FEATURES = 16384


def _select_multiwarp_splitk_warps(out_features: int, blocks_per_row: int, num_sms: int) -> int:
    if out_features > _MULTIWARP_SPLITK_MAX_ROWS_PER_WGP * num_sms:
        return 0
    target_waves = _WAVES_PER_WGP * num_sms
    chosen_wk = 0
    for wk in _MULTIWARP_SPLITK_WARPS:
        if blocks_per_row % wk == 0 and (blocks_per_row // wk) in _MULTIWARP_SPLITK_BPW:
            chosen_wk = wk
            if out_features * wk >= target_waves:
                break
    return chosen_wk


def _select_multiwarp_launch(
    inp: LinearPlanInputs,
    *,
    is_multi: bool,
) -> AmdMultiWarpLaunch | None:
    if (
        inp.num_sms <= 0
        or not 1 <= inp.rows <= _MULTIWARP_MAX_ROWS
        or not 1 <= inp.out_features <= _MULTIWARP_MAX_OUT_FEATURES
        or inp.block_size != 256
        or inp.in_features <= 0
        or inp.in_features % inp.block_size != 0
        or inp.rows * (inp.in_features // 4) >= 2**31
        or inp.rows * inp.out_features >= 2**31
        or (
            inp.stream_bytes is not None
            and (
                inp.stream_bytes < 8
                or inp.stream_bytes % 4 != 0
                or (inp.stream_bytes >> 2) >= 2**31
            )
        )
    ):
        return None

    blocks_per_row = inp.in_features // inp.block_size
    block_m = 1 if inp.rows == 1 else (2 if inp.rows == 2 else 4)

    splitk_wk = (
        0
        if is_multi
        else _select_multiwarp_splitk_warps(inp.out_features, blocks_per_row, inp.num_sms)
    )
    if splitk_wk > 0:
        return AmdMultiWarpSplitkLaunch(
            block_m=block_m,
            num_warps=splitk_wk,
            bpw_k=blocks_per_row // splitk_wk,
        )

    if blocks_per_row not in _MULTIWARP_LDS_BPR or (blocks_per_row > 16 and block_m > 1):
        return None

    num_warps = 4 if blocks_per_row == 4 else 8
    use_rpw2 = (
        block_m == 1
        and blocks_per_row >= 8
        and (
            (
                (blocks_per_row >= 16 and inp.out_features >= 128 * inp.num_sms)
                or inp.out_features >= 256 * inp.num_sms
            )
            if is_multi
            else (
                inp.out_features >= 128 * inp.num_sms
                or (blocks_per_row >= 24 and inp.out_features >= 64 * inp.num_sms)
            )
        )
    )
    return AmdMultiWarpLdsLaunch(
        block_m=block_m,
        num_warps=num_warps,
        rows_per_warp=2 if use_rpw2 else 1,
    )


def _multiwarp_aligned(inp: LinearPlanInputs, spec: AmdMultiWarpLaunch) -> bool:
    need_bscale_u32 = isinstance(spec, AmdMultiWarpLdsLaunch) or spec.bpw_k == 4
    return (
        inp.x_ptr_align >= 8
        and inp.bs_ptr_align >= 8
        and inp.bs_len_align >= 8
        and (inp.min_stream_bytes is None or inp.min_stream_bytes >= 8)
        and (not need_bscale_u32 or inp.bscale_ptr_align >= 4)
    )


def _resolve_int8_gemv_grid_n(
    arch: AmdArchTuning,
    out_features: int,
    *,
    block_m: int,
    num_warps: int,
    is_splitk: bool,
) -> int:
    ig = arch.int8_gemv
    if num_warps != 1 or is_splitk or (block_m > 4 and out_features > ig.wide_m_max_pad_n):
        return out_features
    return dodge_rdna4_wave_cliff(out_features, 1, pad_ctas=ig.wave_grid_pad_offset)


def _select_int8_gemv_launch(
    arch: AmdArchTuning,
    inp: LinearPlanInputs,
) -> AmdInt8GemvLaunch | None:
    max_rows = match_gemv_max_rows(
        arch,
        out_features=inp.out_features,
        in_features=inp.in_features,
        block_size=inp.block_size,
    )
    if (
        inp.num_sms <= 0
        or not 1 <= inp.rows <= max_rows
        or inp.out_features <= 0
        or inp.in_features <= 0
        or inp.block_size not in VALID_BLOCK_SIZES
        or inp.in_features % inp.block_size != 0
        or inp.rows * (inp.in_features // 4) >= 2**31
        or inp.rows * inp.out_features >= 2**31
    ):
        return None
    blocks_per_row = inp.in_features // inp.block_size
    if inp.stream_bytes is not None:
        if inp.stream_bytes < 4 or inp.stream_bytes % 4 != 0 or (inp.stream_bytes >> 2) >= 2**31:
            return None
        weight_bytes = inp.stream_bytes
    else:
        weight_bytes = inp.out_features * blocks_per_row * (inp.block_size // 2)
        if weight_bytes < 4 or (weight_bytes >> 2) >= 2**31:
            return None

    block_m = 1 if inp.rows == 1 else (2 if inp.rows == 2 else (4 if inp.rows <= 4 else 8))
    split_k = select_generic_split_k(
        inp.num_sms,
        inp.rows,
        inp.out_features,
        blocks_per_row,
        weight_bytes,
        block_m,
        block_n=1,
    )
    grid_n = _resolve_int8_gemv_grid_n(
        arch, inp.out_features, block_m=block_m, num_warps=1, is_splitk=split_k > 1
    )
    return AmdInt8GemvLaunch(
        block_m=block_m,
        grid_n=grid_n,
        split_k=split_k,
        unroll_k=arch.int8_gemv.unroll_k,
    )


def _int8_gemv_aligned(inp: LinearPlanInputs, *, is_multi: bool) -> bool:
    x_align = 8 if inp.block_size == 256 else 4
    if inp.x_ptr_align < x_align or inp.bs_ptr_align < 4:
        return False
    if inp.min_stream_bytes is not None and inp.min_stream_bytes < 4:
        return False
    return is_multi or inp.bs_len_align >= 4


def _select_fused_rotquant_launch(
    inp: LinearPlanInputs,
    *,
    group_size: int,
) -> AmdFusedRotQuantLaunch | None:
    if (
        inp.num_sms <= 0
        or not 1 <= inp.rows <= _FUSED_ROTQUANT_MAX_ROWS
        or not 1 <= inp.out_features <= _FUSED_ROTQUANT_MAX_OUT_FEATURES
        or inp.block_size != 256
        or group_size != 256
        or inp.in_features not in _FUSED_ROTQUANT_IN_FEATURES
        or inp.rows * inp.in_features >= 2**31
        or inp.rows * inp.out_features >= 2**31
    ):
        return None
    if inp.stream_bytes is not None and (
        inp.stream_bytes < 4 or inp.stream_bytes % 4 != 0 or (inp.stream_bytes >> 2) >= 2**31
    ):
        return None

    block_m = 1 if inp.rows == 1 else (2 if inp.rows == 2 else 4)
    num_wgps = max(1, inp.num_sms // 2)
    num_warps = (
        16 if (inp.in_features == 1024 or (inp.in_features == 4096 and block_m == 1)) else 32
    )
    if inp.in_features == 4096 and block_m == 1:
        rows_per_warp = 1
    else:
        target_ctas = (
            num_wgps
            if (inp.in_features == 4096 and inp.out_features <= 2 * num_warps * num_wgps)
            else 2 * num_wgps
        )
        rows_per_warp = max(
            1, (inp.out_features + num_warps * target_ctas - 1) // (num_warps * target_ctas)
        )
    ctas = (inp.out_features + num_warps * rows_per_warp - 1) // (num_warps * rows_per_warp)
    return AmdFusedRotQuantLaunch(
        block_m=block_m,
        num_warps=num_warps,
        rows_per_warp=rows_per_warp,
        grid_n=dodge_rdna4_wave_cliff(ctas, num_warps),
    )


def _select_gluon_launch(
    arch: AmdArchTuning,
    inp: LinearPlanInputs,
) -> AmdGluonW8A8Launch | None:
    g = arch.gluon
    gemv_max_rows = match_gemv_max_rows(
        arch,
        out_features=inp.out_features,
        in_features=inp.in_features,
        block_size=inp.block_size,
    )
    if (
        not gemv_max_rows < inp.rows <= g.max_rows
        or inp.block_size not in (64, 128, 256)
        or inp.out_features <= 0
        or inp.in_features <= 0
        or inp.in_features % inp.block_size != 0
        or inp.rows * inp.in_features >= 2**31
        or inp.rows * inp.out_features >= 2**31
    ):
        return None
    blocks_per_row = inp.in_features // inp.block_size
    min_stored, _ = stored_bytes_bounds(inp.block_size)
    min_bytes = inp.out_features * blocks_per_row * min_stored
    if inp.stream_bytes is not None:
        if inp.stream_bytes < min_bytes or inp.stream_bytes % 4 != 0 or inp.stream_bytes >= 2**31:
            return None
        weight_bytes = inp.stream_bytes
    else:
        weight_bytes = inp.out_features * blocks_per_row * (inp.block_size // 2)
    if weight_bytes >= 2**31:
        return None

    tile = match_gluon_tile(
        arch,
        rows=inp.rows,
        block_size=inp.block_size,
        out_features=inp.out_features,
    )
    output_tiles = ((inp.rows + tile.block_m - 1) // tile.block_m) * (
        (inp.out_features + tile.block_n - 1) // tile.block_n
    )
    split_k = (
        select_split_k(
            inp.num_sms,
            output_tiles=output_tiles,
            k_tiles=blocks_per_row,
            weight_bytes=weight_bytes,
            min_weight_bytes=INT8_MIN_SPLITK_WEIGHT_BYTES,
            max_split_k=g.splitk_max,
            cta_multiplier=g.splitk_target_warps_per_sm // tile.num_warps,
            min_k_tiles=g.splitk_min_blocks_per_row,
            min_tiles_per_split=4,
            round_up=True,
        )
        if (
            inp.rows <= g.splitk_max_rows
            and inp.num_sms > 0
            and inp.in_features >= g.splitk_min_in_features
        )
        else 1
    )

    accumulator_seed = 0
    if g.use_int8_accumulator_seed:
        blks_per_split = (blocks_per_row + split_k - 1) // split_k
        split_reduction = (
            inp.in_features
            if split_k <= 1
            else min(inp.in_features, blks_per_split * inp.block_size)
        )
        max_reduction = (2**31 - 1 - RDNA4_INT8_ACCUMULATOR_SEED) // (128 * 128)
        if (
            output_tiles * split_k >= RDNA4_MIN_FULL_GRID_TILES
            and RDNA4_INT8_ACCUMULATOR_SEED_MIN_REDUCTION <= split_reduction <= max_reduction
        ):
            accumulator_seed = RDNA4_INT8_ACCUMULATOR_SEED

    return AmdGluonW8A8Launch(
        block_m=tile.block_m,
        block_n=tile.block_n,
        warps_m=tile.warps_m,
        num_warps=tile.num_warps,
        block_k=tile.block_k,
        split_k=split_k,
        group_m=0 if split_k > 1 else tile.group_m,
        num_stages=tile.num_stages,
        evict_b=tile.evict_b,
        accumulator_seed=accumulator_seed,
    )


def _scratch_budget(arch: AmdArchTuning | None, inp: LinearPlanInputs) -> int:
    if arch is None:
        return default_w8a8_scratch_budget(inp.rows)
    sc = arch.scratch
    if (
        sc.large_min_rows is not None
        and inp.rows >= sc.large_min_rows
        and inp.in_features > sc.large_min_in_features
    ):
        return sc.large_bytes
    return sc.default_bytes


class AmdBackend:
    """1-shot planner backend for AMD gfx1200/gfx1201 ConvRot Trellis linear."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, inp: LinearPlanInputs) -> AmdArchTuning | None:
        return self._arch if self._arch is not None else resolve_arch_tuning(inp.target)

    def plan_unprepared(self, inp: LinearPlanInputs) -> KernelPlan[UnpreparedLaunchFn] | None:
        if self._resolve_arch(inp) is None:
            return None
        spec = _select_fused_rotquant_launch(inp, group_size=inp.group_size)
        if (
            spec is None
            or inp.bs_ptr_align < 8
            or inp.bscale_ptr_align < 4
            or (inp.min_stream_bytes is not None and inp.min_stream_bytes < 8)
        ):
            return None
        return KernelPlan(
            "fused_rotquant_gemv", partial(launch_fused_rotquant_gemv, spec=spec), spec
        )

    def plan_prepared(self, inp: LinearPlanInputs) -> PreparedLinearPlan:
        arch = self._resolve_arch(inp)
        budget = _scratch_budget(arch, inp)
        if arch is None:
            return PreparedLinearPlan(kernel=None, scratch_budget=budget)

        mw = _select_multiwarp_launch(inp, is_multi=False)
        if mw is not None and _multiwarp_aligned(inp, mw):
            fn = (
                partial(launch_w8a8_multiwarp_splitk_gemv, spec=mw)
                if isinstance(mw, AmdMultiWarpSplitkLaunch)
                else partial(launch_w8a8_multiwarp_lds_gemv, spec=mw)
            )
            return PreparedLinearPlan(KernelPlan("gemv_int8_multiwarp", fn, mw), budget)

        gemv = _select_int8_gemv_launch(arch, inp)
        if gemv is not None and _int8_gemv_aligned(inp, is_multi=False):
            return PreparedLinearPlan(
                KernelPlan("gemv_int8", partial(launch_w8a8_gemv, spec=gemv), gemv),
                budget,
            )

        gluon = _select_gluon_launch(arch, inp)
        if (
            gluon is not None
            and inp.x_ptr_align >= 16
            and inp.bs_ptr_align >= 4
            and inp.bs_len_align >= 4
        ):
            return PreparedLinearPlan(
                KernelPlan("gluon_w8a8", partial(launch_w8a8, spec=gluon), gluon),
                budget,
            )

        return PreparedLinearPlan(kernel=None, scratch_budget=budget)

    def plan_multi(self, inp: LinearPlanInputs) -> KernelPlan[MultiLaunchFn] | None:
        arch = self._resolve_arch(inp)
        if arch is None or inp.block_size <= 0:
            return None

        mw = _select_multiwarp_launch(inp, is_multi=True)
        if isinstance(mw, AmdMultiWarpLdsLaunch) and _multiwarp_aligned(inp, mw):
            return KernelPlan(
                "gemv_int8_multi_lds", partial(launch_w8a8_multi_lds_gemv, spec=mw), mw
            )

        gemv = _select_int8_gemv_launch(arch, inp)
        if gemv is not None and gemv.split_k == 1 and _int8_gemv_aligned(inp, is_multi=True):
            return KernelPlan("gemv_int8_multi", partial(launch_w8a8_multi_gemv, spec=gemv), gemv)
        return None

    def plan_compile_candidates(self, inp: LinearPlanInputs) -> tuple[CompileCandidate, ...]:
        arch = self._resolve_arch(inp)
        if arch is None or inp.block_size <= 0:
            return ()
        blocks_per_row = inp.in_features // inp.block_size
        candidates: list[CompileCandidate] = []

        if inp.num_projs > 1:
            mw = _select_multiwarp_launch(inp, is_multi=True)
            if isinstance(mw, AmdMultiWarpLdsLaunch):
                candidates.append(
                    CompileCandidate(
                        "gemv_int8_multi_lds",
                        partial(
                            compile_int8_multi_lds_gemv,
                            spec=mw,
                            num_projs=inp.num_projs,
                            blocks_per_row=blocks_per_row,
                        ),
                        mw,
                    )
                )
            gemv = _select_int8_gemv_launch(arch, inp)
            if gemv is not None and gemv.split_k == 1:
                candidates.append(
                    CompileCandidate(
                        "gemv_int8_multi",
                        partial(
                            compile_int8_multi_gemv,
                            spec=gemv,
                            num_projs=inp.num_projs,
                            block_size=inp.block_size,
                            fast_bpr2=blocks_per_row == 2,
                        ),
                        gemv,
                    )
                )
            return tuple(candidates)

        mw = _select_multiwarp_launch(inp, is_multi=False)
        if mw is not None:
            compile_mw = (
                partial(compile_int8_multiwarp_splitk_gemv, spec=mw)
                if isinstance(mw, AmdMultiWarpSplitkLaunch)
                else partial(
                    compile_int8_multiwarp_lds_gemv, spec=mw, blocks_per_row=blocks_per_row
                )
            )
            candidates.append(CompileCandidate("gemv_int8_multiwarp", compile_mw, mw))

        gemv = _select_int8_gemv_launch(arch, inp)
        if gemv is not None:
            candidates.append(
                CompileCandidate(
                    "gemv_int8",
                    partial(
                        compile_int8_gemv,
                        spec=gemv,
                        block_size=inp.block_size,
                        fast_bpr2=blocks_per_row == 2,
                    ),
                    gemv,
                    reduce_key="gemv_int8_reduce" if gemv.split_k > 1 else None,
                )
            )

        rq = _select_fused_rotquant_launch(inp, group_size=inp.group_size or inp.block_size)
        if rq is not None:
            candidates.append(
                CompileCandidate(
                    "fused_rotquant_gemv",
                    partial(compile_fused_rotquant_gemv, spec=rq, in_features=inp.in_features),
                    rq,
                )
            )

        gluon = _select_gluon_launch(arch, inp)
        if gluon is not None:
            candidates.append(
                CompileCandidate(
                    "gluon_w8a8",
                    partial(compile_gluon_w8a8, spec=gluon, block_size=inp.block_size),
                    gluon,
                    reduce_key="gluon_w8a8_reduce" if gluon.split_k > 1 else None,
                )
            )

        return tuple(candidates)


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Build an AMD backend, either resolving tuning per-target or pinned to ``arch``."""
    return AmdBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "AmdBackend",
    "AmdFusedRotQuantLaunch",
    "AmdGluonW8A8Launch",
    "AmdInt8GemvLaunch",
    "AmdMultiWarpLaunch",
    "AmdMultiWarpLdsLaunch",
    "AmdMultiWarpSplitkLaunch",
    "LinearPlanInputs",
    "make_backend",
]
