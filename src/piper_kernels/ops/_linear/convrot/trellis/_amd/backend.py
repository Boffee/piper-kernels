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
    TRELLIS_GEMV_MAX_SPLITK_ROWS,
    TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
    CompileCandidate,
    KernelPlan,
    LinearPlanInputs,
    MultiLaunchFn,
    PreparedLinearPlan,
    UnpreparedLaunchFn,
    default_w8a8_scratch_budget,
)
from .launch import (
    AmdGemmLaunch,
    AmdGemvFusedLaunch,
    AmdGemvLaunch,
    AmdGemvLdsLaunch,
    AmdGemvMultiWarpLaunch,
    AmdGemvSplitkLaunch,
    compile_gemm,
    compile_gemv,
    compile_gemv_fused,
    compile_gemv_multi,
    compile_gemv_multi_lds,
    compile_gemv_multiwarp_lds,
    compile_gemv_multiwarp_splitk,
    launch_gemm,
    launch_gemv,
    launch_gemv_fused,
    launch_gemv_multi,
    launch_gemv_multi_lds,
    launch_gemv_multiwarp_lds,
    launch_gemv_multiwarp_splitk,
)
from .tuning import (
    GEMV_FUSED_IN_FEATURES,
    GEMV_FUSED_MAX_OUT_FEATURES,
    GEMV_FUSED_MAX_ROWS,
    AmdArchTuning,
    AmdGemvLdsConfig,
    AmdGemvSplitkConfig,
    AmdGemvWaveConfig,
    clamp_lds_warps,
    gemv_block_m,
    match_gemm_tile,
    match_gemv_config,
    match_gemv_fused_config,
    match_gemv_max_rows,
    resolve_arch_tuning,
    resolve_splitk_warps,
)

# Single-warp wave32 GEMV Split-K occupancy target (4 x 64 wave-slots/WGP; capped by rule).
_WAVE_GEMV_SPLITK_CTA_MULT = 256
_WAVE_GEMV_MAX_PART_BYTES = 32 * 1024 * 1024


def _multiwarp_base_aligned(inp: LinearPlanInputs) -> bool:
    return (
        inp.x_ptr_align >= 8
        and inp.bs_ptr_align >= 8
        and inp.bs_len_align >= 8
        and (inp.min_stream_bytes is None or inp.min_stream_bytes >= 8)
    )


def _multiwarp_bscale_aligned(inp: LinearPlanInputs, spec: AmdGemvMultiWarpLaunch) -> bool:
    need_bscale_u32 = isinstance(spec, AmdGemvLdsLaunch) or spec.bpw_k == 4
    return not need_bscale_u32 or inp.bscale_ptr_align >= 4


def _gemv_aligned(inp: LinearPlanInputs, *, is_multi: bool) -> bool:
    x_align = 8 if inp.block_size == 256 else 4
    if inp.x_ptr_align < x_align or inp.bs_ptr_align < 4:
        return False
    if inp.min_stream_bytes is not None and inp.min_stream_bytes < 4:
        return False
    return is_multi or inp.bs_len_align >= 4


def _resolve_gemv_grid_n(
    arch: AmdArchTuning,
    out_features: int,
    *,
    block_m: int,
    num_warps: int,
    is_splitk: bool,
) -> int:
    gv = arch.gemv
    if num_warps != 1 or is_splitk or (block_m > 4 and out_features > gv.wide_m_max_pad_n):
        return out_features
    return dodge_rdna4_wave_cliff(out_features, 1, pad_ctas=gv.wave_grid_pad_offset)


def _gemv_common_valid(arch: AmdArchTuning, inp: LinearPlanInputs) -> tuple[int, int] | None:
    """Validate shared AMD prepared GEMV bounds; return ``(blocks_per_row, weight_bytes)``."""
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
    return blocks_per_row, weight_bytes


def _build_wave_launch(
    arch: AmdArchTuning,
    inp: LinearPlanInputs,
    cfg: AmdGemvWaveConfig,
    *,
    blocks_per_row: int,
    weight_bytes: int,
    allow_splitk: bool,
) -> AmdGemvLaunch:
    block_m = gemv_block_m(inp.rows)
    max_sk_safe = min(
        cfg.max_split_k,
        max(1, _WAVE_GEMV_MAX_PART_BYTES // max(1, inp.rows * inp.out_features * 4)),
        max(1, (2**31 - 1) // max(1, inp.rows * inp.out_features)),
    )
    if not allow_splitk or inp.rows > TRELLIS_GEMV_MAX_SPLITK_ROWS or max_sk_safe <= 1:
        split_k = 1
    else:
        output_tiles = inp.out_features * ((inp.rows + block_m - 1) // block_m)
        split_k = select_split_k(
            inp.num_sms,
            output_tiles=output_tiles,
            k_tiles=blocks_per_row,
            weight_bytes=weight_bytes,
            min_weight_bytes=TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
            max_split_k=max_sk_safe,
            cta_multiplier=_WAVE_GEMV_SPLITK_CTA_MULT,
            min_k_tiles=4,
            min_tiles_per_split=2,
            round_up=False,
        )
    grid_n = _resolve_gemv_grid_n(
        arch, inp.out_features, block_m=block_m, num_warps=1, is_splitk=split_k > 1
    )
    return AmdGemvLaunch(
        block_m=block_m,
        grid_n=grid_n,
        split_k=split_k,
        unroll_k=cfg.unroll_k,
    )


def _resolve_gemv_spec(
    arch: AmdArchTuning,
    inp: LinearPlanInputs,
    bounds: tuple[int, int],
    *,
    is_multi: bool,
    allow_multiwarp: bool,
) -> AmdGemvMultiWarpLaunch | AmdGemvLaunch:
    """Resolve AMD prepared GEMV launch spec mechanically from pre-validated ``bounds``."""
    blocks_per_row, weight_bytes = bounds
    allow_mw = allow_multiwarp and (inp.stream_bytes is None or inp.stream_bytes >= 8)
    cfg = match_gemv_config(
        arch,
        block_size=inp.block_size,
        rows=inp.rows,
        out_features=inp.out_features,
        in_features=inp.in_features,
        num_sms=inp.num_sms,
        allow_splitk=allow_mw and not is_multi,
        allow_lds=allow_mw,
    )
    if isinstance(cfg, AmdGemvSplitkConfig):
        wk = resolve_splitk_warps(blocks_per_row, cfg.warps_k)
        return AmdGemvSplitkLaunch(
            block_m=gemv_block_m(inp.rows),
            num_warps=wk,
            bpw_k=blocks_per_row // wk,
        )
    if isinstance(cfg, AmdGemvLdsConfig):
        return AmdGemvLdsLaunch(
            block_m=gemv_block_m(inp.rows),
            num_warps=clamp_lds_warps(blocks_per_row, cfg.num_warps),
            rows_per_warp=cfg.rows_per_warp,
        )
    return _build_wave_launch(
        arch,
        inp,
        cfg,
        blocks_per_row=blocks_per_row,
        weight_bytes=weight_bytes,
        allow_splitk=not is_multi,
    )


def _select_gemv_launch(
    arch: AmdArchTuning,
    inp: LinearPlanInputs,
    *,
    is_multi: bool,
) -> AmdGemvMultiWarpLaunch | AmdGemvLaunch | None:
    """Validate bounds once and resolve an alignment-legal AMD prepared GEMV launch spec."""
    bounds = _gemv_common_valid(arch, inp)
    if bounds is None:
        return None
    spec = _resolve_gemv_spec(
        arch, inp, bounds, is_multi=is_multi, allow_multiwarp=_multiwarp_base_aligned(inp)
    )
    if isinstance(spec, (AmdGemvSplitkLaunch, AmdGemvLdsLaunch)):
        if _multiwarp_bscale_aligned(inp, spec):
            return spec
        spec = _resolve_gemv_spec(arch, inp, bounds, is_multi=is_multi, allow_multiwarp=False)
    return (
        spec if isinstance(spec, AmdGemvLaunch) and _gemv_aligned(inp, is_multi=is_multi) else None
    )


def _select_gemv_fused_launch(
    arch: AmdArchTuning,
    inp: LinearPlanInputs,
    *,
    group_size: int,
) -> AmdGemvFusedLaunch | None:
    if (
        inp.num_sms <= 0
        or not 1 <= inp.rows <= GEMV_FUSED_MAX_ROWS
        or not 1 <= inp.out_features <= GEMV_FUSED_MAX_OUT_FEATURES
        or inp.block_size != 256
        or group_size != 256
        or inp.in_features not in GEMV_FUSED_IN_FEATURES
        or inp.rows * inp.in_features >= 2**31
        or inp.rows * inp.out_features >= 2**31
    ):
        return None
    if inp.stream_bytes is not None and (
        inp.stream_bytes < 4 or inp.stream_bytes % 4 != 0 or (inp.stream_bytes >> 2) >= 2**31
    ):
        return None

    cfg = match_gemv_fused_config(
        arch,
        in_features=inp.in_features,
        rows=inp.rows,
        out_features=inp.out_features,
        num_sms=inp.num_sms,
    )
    cta_n = cfg.num_warps * cfg.rows_per_warp
    ctas = (inp.out_features + cta_n - 1) // cta_n
    return AmdGemvFusedLaunch(
        block_m=gemv_block_m(inp.rows),
        num_warps=cfg.num_warps,
        rows_per_warp=cfg.rows_per_warp,
        grid_n=dodge_rdna4_wave_cliff(ctas, cfg.num_warps),
    )


def _select_gemm_launch(
    arch: AmdArchTuning,
    inp: LinearPlanInputs,
) -> AmdGemmLaunch | None:
    gm = arch.gemm
    gemv_max_rows = match_gemv_max_rows(
        arch,
        out_features=inp.out_features,
        in_features=inp.in_features,
        block_size=inp.block_size,
    )
    if (
        not gemv_max_rows < inp.rows <= gm.max_rows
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

    tile = match_gemm_tile(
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
            max_split_k=gm.splitk_max,
            cta_multiplier=gm.splitk_target_warps_per_sm // tile.num_warps,
            min_k_tiles=gm.splitk_min_blocks_per_row,
            min_tiles_per_split=4,
            round_up=True,
        )
        if (
            inp.rows <= gm.splitk_max_rows
            and inp.num_sms > 0
            and inp.in_features >= gm.splitk_min_in_features
        )
        else 1
    )

    accumulator_seed = 0
    if gm.use_int8_accumulator_seed:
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

    return AmdGemmLaunch(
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
        arch = self._resolve_arch(inp)
        if arch is None:
            return None
        spec = _select_gemv_fused_launch(arch, inp, group_size=inp.group_size)
        if (
            spec is None
            or inp.bs_ptr_align < 8
            or inp.bscale_ptr_align < 4
            or (inp.min_stream_bytes is not None and inp.min_stream_bytes < 8)
        ):
            return None
        return KernelPlan("gemv_fused", partial(launch_gemv_fused, spec=spec), spec)

    def plan_prepared(self, inp: LinearPlanInputs) -> PreparedLinearPlan:
        arch = self._resolve_arch(inp)
        budget = _scratch_budget(arch, inp)
        if arch is None:
            return PreparedLinearPlan(kernel=None, scratch_budget=budget)

        spec = _select_gemv_launch(arch, inp, is_multi=False)
        if isinstance(spec, AmdGemvSplitkLaunch):
            return PreparedLinearPlan(
                KernelPlan(
                    "gemv_multiwarp", partial(launch_gemv_multiwarp_splitk, spec=spec), spec
                ),
                budget,
            )
        if isinstance(spec, AmdGemvLdsLaunch):
            return PreparedLinearPlan(
                KernelPlan("gemv_multiwarp", partial(launch_gemv_multiwarp_lds, spec=spec), spec),
                budget,
            )
        if isinstance(spec, AmdGemvLaunch):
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
        ):
            return PreparedLinearPlan(
                KernelPlan("gemm", partial(launch_gemm, spec=gemm), gemm),
                budget,
            )

        return PreparedLinearPlan(kernel=None, scratch_budget=budget)

    def plan_multi(self, inp: LinearPlanInputs) -> KernelPlan[MultiLaunchFn] | None:
        arch = self._resolve_arch(inp)
        if arch is None or inp.block_size <= 0:
            return None

        spec = _select_gemv_launch(arch, inp, is_multi=True)
        if isinstance(spec, AmdGemvLdsLaunch):
            return KernelPlan("gemv_multi_lds", partial(launch_gemv_multi_lds, spec=spec), spec)
        if isinstance(spec, AmdGemvLaunch):
            return KernelPlan("gemv_multi", partial(launch_gemv_multi, spec=spec), spec)
        return None

    def plan_compile_candidates(self, inp: LinearPlanInputs) -> tuple[CompileCandidate, ...]:
        arch = self._resolve_arch(inp)
        if arch is None or inp.block_size <= 0:
            return ()
        blocks_per_row = inp.in_features // inp.block_size
        candidates: list[CompileCandidate] = []
        bounds = _gemv_common_valid(arch, inp)

        if inp.num_projs > 1:
            if bounds is not None:
                spec = _resolve_gemv_spec(arch, inp, bounds, is_multi=True, allow_multiwarp=True)
                if isinstance(spec, AmdGemvLdsLaunch):
                    candidates.append(
                        CompileCandidate(
                            "gemv_multi_lds",
                            partial(
                                compile_gemv_multi_lds,
                                spec=spec,
                                num_projs=inp.num_projs,
                                blocks_per_row=blocks_per_row,
                            ),
                            spec,
                        )
                    )
                wave = (
                    spec
                    if isinstance(spec, AmdGemvLaunch)
                    else _resolve_gemv_spec(arch, inp, bounds, is_multi=True, allow_multiwarp=False)
                )
                if isinstance(wave, AmdGemvLaunch):
                    candidates.append(
                        CompileCandidate(
                            "gemv_multi",
                            partial(
                                compile_gemv_multi,
                                spec=wave,
                                num_projs=inp.num_projs,
                                block_size=inp.block_size,
                                blocks_per_row=blocks_per_row,
                            ),
                            wave,
                        )
                    )
            return tuple(candidates)

        if bounds is not None:
            spec = _resolve_gemv_spec(arch, inp, bounds, is_multi=False, allow_multiwarp=True)
            if isinstance(spec, (AmdGemvSplitkLaunch, AmdGemvLdsLaunch)):
                compile_mw = (
                    partial(compile_gemv_multiwarp_splitk, spec=spec)
                    if isinstance(spec, AmdGemvSplitkLaunch)
                    else partial(
                        compile_gemv_multiwarp_lds, spec=spec, blocks_per_row=blocks_per_row
                    )
                )
                candidates.append(CompileCandidate("gemv_multiwarp", compile_mw, spec))
            wave = (
                spec
                if isinstance(spec, AmdGemvLaunch)
                else _resolve_gemv_spec(arch, inp, bounds, is_multi=False, allow_multiwarp=False)
            )
            if isinstance(wave, AmdGemvLaunch):
                candidates.append(
                    CompileCandidate(
                        "gemv",
                        partial(
                            compile_gemv,
                            spec=wave,
                            block_size=inp.block_size,
                            blocks_per_row=blocks_per_row,
                        ),
                        wave,
                        reduce_key="gemv_reduce" if wave.split_k > 1 else None,
                    )
                )

        rq = _select_gemv_fused_launch(arch, inp, group_size=inp.group_size or inp.block_size)
        if rq is not None:
            candidates.append(
                CompileCandidate(
                    "gemv_fused",
                    partial(compile_gemv_fused, spec=rq, in_features=inp.in_features),
                    rq,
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
    "AmdGemmLaunch",
    "AmdGemvFusedLaunch",
    "AmdGemvLaunch",
    "AmdGemvLdsLaunch",
    "AmdGemvMultiWarpLaunch",
    "AmdGemvSplitkLaunch",
    "LinearPlanInputs",
    "make_backend",
]
