"""AMD gfx1200/gfx1201 1-shot planner backend bridging V2 ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from functools import partial

from piper_kernels._triton._amd.accumulator_seed import gfx1201_int8_accumulator_seed
from piper_kernels._triton._amd.grid import dodge_rdna4_wave_cliff
from piper_kernels._triton.targets import (
    resolve_max_warps_per_mp,
    resolve_multiprocessor_count,
)
from piper_kernels._tuning import WarpTileConfig, plan_split_k, select_splitk_tile
from piper_kernels.weights.trellis._layout import VALID_BLOCK_SIZES, stored_bytes_bounds

from ..contracts import (
    TRELLIS_GEMV_MAX_SPLITK_ROWS,
    TRELLIS_SPLITK_MIN_WEIGHT_BYTES,
    CompileCandidate,
    KernelPlan,
    LinearPlanInputs,
    MultiLaunchFn,
    PreparedLaunchFn,
)
from .launch import (
    AmdGemmLaunch,
    AmdGemvLaunch,
    AmdGemvLdsLaunch,
    AmdGemvMultiWarpLaunch,
    AmdGemvSplitkLaunch,
    AmdLaunchSpec,
    compile_spec,
    launch_gemm,
    launch_gemm_multi,
    launch_gemv,
    launch_gemv_multi,
    launch_gemv_multi_lds,
    launch_gemv_multiwarp_lds,
    launch_gemv_multiwarp_splitk,
)
from .tuning import (
    GEMV_MULTIWARP_MAX_ROWS,
    MULTIWARP_SPLITK_MAX_WARPS,
    AmdArchTuning,
    clamp_lds_warps,
    gemm_tile_block_k,
    lds_gemv_supported,
    resolve_arch_tuning,
    resolve_lds_tile_b,
    resolve_splitk_bpw,
    resolve_splitk_warps,
)

# Fixed AMD kernel ABI and mechanical occupancy bounds (shared across gfx1200/gfx1201).
_WAVE_GEMV_SPLITK_MAX = 8
_WAVE_GEMV_MAX_PART_BYTES = 32 * 1024 * 1024
_GEMM_SPLITK_MAX = 8
_GEMM_SPLITK_MAX_PART_BYTES = 16 * 1024 * 1024
# Legacy 1-term Split-K safety guards for uncalibrated schedules (e.g. manual gfx1200).
_LEGACY_GEMM_MIN_K_PER_SPLIT = 512
_LEGACY_GEMM_SPLITK_MIN_WEIGHT_BYTES = 128 * 1024
_LEGACY_GEMM_SPLITK_MAX_BLOCK_M = 32


def _multiwarp_base_aligned(inp: LinearPlanInputs) -> bool:
    return (
        inp.x_ptr_align >= 8
        and inp.bs_ptr_align >= 8
        and inp.bs_len_align >= 8
        and (inp.min_stream_bytes is None or inp.min_stream_bytes >= 8)
    )


def _gemv_aligned(inp: LinearPlanInputs, *, is_multi: bool) -> bool:
    x_align = 8 if inp.block_size == 256 else 4
    if inp.x_ptr_align < x_align or inp.bs_ptr_align < 4:
        return False
    if inp.min_stream_bytes is not None and inp.min_stream_bytes < 4:
        return False
    return is_multi or inp.bs_len_align >= 4


def _gemv_common_valid(
    arch: AmdArchTuning, inp: LinearPlanInputs, *, is_multi: bool = False
) -> tuple[int, int] | None:
    """Validate shared AMD prepared GEMV bounds; return ``(blocks_per_row, weight_bytes)``."""
    if (
        inp.out_features <= 0
        or inp.in_features <= 0
        or inp.block_size not in VALID_BLOCK_SIZES
        or inp.in_features % inp.block_size != 0
        or inp.rows * (inp.in_features // 4) >= 2**31
        or inp.rows * inp.out_features >= 2**31
    ):
        return None
    blocks_per_row = inp.in_features // inp.block_size
    # Single-projection GEMV yields to WMMA GEMM above gemv_max_rows; multi-projection LDS GEMV
    # keeps x_q in LDS across 2-4 projections up to GEMV_MULTIWARP_MAX_ROWS, while non-LDS
    # multi-GEMV yields to fused WMMA multi-GEMM above gemv_max_rows.
    max_rows = (
        GEMV_MULTIWARP_MAX_ROWS
        if (
            is_multi
            and arch.gemv_max_rows.limit > 0
            and inp.block_size == 256
            and lds_gemv_supported(blocks_per_row, inp.rows)
        )
        else arch.gemv_max_rows.limit
    )
    if not 1 <= inp.rows <= max_rows:
        return None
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
    inp: LinearPlanInputs,
    cfg: WarpTileConfig,
    *,
    blocks_per_row: int,
    weight_bytes: int,
    allow_splitk: bool,
) -> AmdGemvLaunch:
    sms = resolve_multiprocessor_count(inp.target, inp.num_sms)
    max_warps_per_wgp = resolve_max_warps_per_mp(inp.target)
    max_sk_safe = min(
        _WAVE_GEMV_SPLITK_MAX,
        max(1, _WAVE_GEMV_MAX_PART_BYTES // max(1, inp.rows * inp.out_features * 4)),
        max(1, (2**31 - 1) // max(1, inp.rows * inp.out_features)),
    )
    if (
        not allow_splitk
        or inp.rows > TRELLIS_GEMV_MAX_SPLITK_ROWS
        or max_sk_safe <= 1
        or weight_bytes < TRELLIS_SPLITK_MIN_WEIGHT_BYTES
        or blocks_per_row < 4
    ):
        split_k = 1
    else:
        split_k = plan_split_k(
            (inp.rows, 1, 1),
            rows=inp.rows,
            cols=inp.out_features,
            k=blocks_per_row,
            num_multiprocessors=sms,
            target_waves=max_warps_per_wgp // 2,
            min_k_per_split=2,
            max_splits=max_sk_safe,
            pow2=False,
        )
    grid_n = (
        inp.out_features
        if split_k > 1
        else dodge_rdna4_wave_cliff(
            inp.out_features,
            1,
            pad_ctas=(max_warps_per_wgp // 8) * sms,
            target=inp.target,
            num_wgps=sms,
        )
    )
    return AmdGemvLaunch(
        block_m=inp.rows,
        grid_n=grid_n,
        split_k=split_k,
        unroll_k=cfg.num_stages,
    )


def _resolve_gemv_spec(
    arch: AmdArchTuning,
    inp: LinearPlanInputs,
    bounds: tuple[int, int],
    *,
    is_multi: bool,
    allow_multiwarp: bool,
) -> AmdGemvMultiWarpLaunch | AmdGemvLaunch | None:
    """Resolve AMD prepared GEMV launch spec mechanically from pre-validated ``bounds``."""
    blocks_per_row, weight_bytes = bounds
    sms = resolve_multiprocessor_count(inp.target, inp.num_sms)
    allow_mw = (
        allow_multiwarp
        and inp.block_size == 256
        and (inp.stream_bytes is None or inp.stream_bytes >= 8)
    )

    if allow_mw:
        lds = arch.gemv_lds
        lds_can = lds_gemv_supported(blocks_per_row, inp.rows)
        splitk_can = (not is_multi) and resolve_splitk_warps(
            blocks_per_row, MULTIWARP_SPLITK_MAX_WARPS
        ) > 0
        max_warps_per_wgp = resolve_max_warps_per_mp(inp.target)
        # RDNA4 LDS latency-hiding knee (25% of WGP wave slots = 8 wave32s/CU).
        latency_warps = sms * (max_warps_per_wgp // 4)

        # 1. Multi-warp LDS when legal and wide enough to fill >= 75% of RDNA4's latency knee
        #    (or unconditionally for multi-proj, which has no Split-K kernel). Step rows_per_warp
        #    down toward 1 until CTAs fill 100% of the latency knee (mirrors NVIDIA GEMV).
        if lds_can:
            lds_nw = clamp_lds_warps(blocks_per_row, lds.warps_n)
            lds_ctas_r1 = (inp.out_features + lds_nw - 1) // lds_nw
            if (not splitk_can) or lds_ctas_r1 * lds_nw * 4 >= latency_warps * 3:
                tile_b = resolve_lds_tile_b(blocks_per_row, inp.rows)
                rpw = 1 if tile_b > 0 else (lds.block_n // lds.warps_n)
                while rpw > 1:
                    cta_n = lds_nw * rpw
                    if ((inp.out_features + cta_n - 1) // cta_n) * lds_nw >= latency_warps:
                        break
                    rpw //= 2
                return AmdGemvLdsLaunch(
                    block_m=inp.rows,
                    num_warps=lds_nw,
                    rows_per_warp=rpw,
                    tile_b=tile_b,
                    num_wgps=sms,
                )

        # 2. Narrow-N intra-CTA Split-K: only when 1 warp/row cannot saturate target_warps.
        #    Scale warps_k up until out_features * warps_k fills the WGP warp target (floor at 4
        #    avoids under-occupied wk=2 on general bpr while resolve_splitk_warps still falls
        #    back to wk=2 for bpr in (4, 6)).
        target_warps = sms * (max_warps_per_wgp // 2)
        if splitk_can and inp.out_features < target_warps:
            target_wk = 4
            while (
                target_wk << 1
            ) <= MULTIWARP_SPLITK_MAX_WARPS and inp.out_features * target_wk < target_warps:
                target_wk <<= 1
            wk = resolve_splitk_warps(blocks_per_row, target_wk)
            return AmdGemvSplitkLaunch(
                block_m=inp.rows,
                num_warps=wk,
                bpw_k=resolve_splitk_bpw(blocks_per_row, wk),
                num_wgps=sms,
            )

    # 3. 1-warp wave fallback (bs != 256, bpr < 3, rows > 4 & bpr > 16, or 4B-aligned bitstreams).
    #    Rows above gemv_max_rows (e.g. 4B-aligned bs=256 multi-proj M=7..8) yield to WMMA GEMM.
    if inp.rows > arch.gemv_max_rows.limit:
        return None
    return _build_wave_launch(
        inp,
        arch.gemv.select(block_size=inp.block_size),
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
    bounds = _gemv_common_valid(arch, inp, is_multi=is_multi)
    if bounds is None:
        return None
    spec = _resolve_gemv_spec(
        arch, inp, bounds, is_multi=is_multi, allow_multiwarp=_multiwarp_base_aligned(inp)
    )
    if isinstance(spec, (AmdGemvSplitkLaunch, AmdGemvLdsLaunch)):
        return spec
    return (
        spec if isinstance(spec, AmdGemvLaunch) and _gemv_aligned(inp, is_multi=is_multi) else None
    )


def _gemm_max_split_k(
    inp: LinearPlanInputs,
    *,
    blocks_per_row: int,
    weight_bytes: int,
    calibrated: bool,
) -> int:
    """Compute safe Split-K ceiling from partial-buffer memory budget and K depth."""
    if blocks_per_row < 2:
        return 1
    max_sk_part = _GEMM_SPLITK_MAX_PART_BYTES // max(1, inp.rows * inp.out_features * 4)
    if calibrated:
        return max(1, min(_GEMM_SPLITK_MAX, max_sk_part, blocks_per_row))
    if weight_bytes < _LEGACY_GEMM_SPLITK_MIN_WEIGHT_BYTES:
        return 1
    min_blocks_per_split = max(
        2, (_LEGACY_GEMM_MIN_K_PER_SPLIT + inp.block_size - 1) // inp.block_size
    )
    if blocks_per_row < 2 * min_blocks_per_split:
        return 1
    return max(1, min(_GEMM_SPLITK_MAX, max_sk_part, blocks_per_row // min_blocks_per_split))


def _select_gemm_launch(
    arch: AmdArchTuning,
    inp: LinearPlanInputs,
) -> AmdGemmLaunch | None:
    if (
        not arch.gemv_max_rows.limit < inp.rows <= arch.gemm_max_rows.limit
        or inp.block_size not in (64, 128, 256)
        or inp.out_features <= 0
        or inp.in_features <= 0
        or inp.in_features % inp.block_size != 0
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

    def _tile_fits_i32(tile: WarpTileConfig) -> bool:
        padded_rows = ((inp.rows + tile.block_m - 1) // tile.block_m) * tile.block_m
        return padded_rows * inp.in_features < 2**31 and padded_rows * inp.out_features < 2**31

    if not any(_tile_fits_i32(entry.config) for entry in arch.gemm.tiles):
        return None

    sms = resolve_multiprocessor_count(inp.target, inp.num_sms)
    calibrated = arch.gemm.k_ref is not None
    max_sk = _gemm_max_split_k(
        inp, blocks_per_row=blocks_per_row, weight_bytes=weight_bytes, calibrated=calibrated
    )
    chosen, split_k = select_splitk_tile(
        arch.gemm,
        rows=inp.rows,
        cols=inp.out_features,
        k=inp.in_features,
        num_multiprocessors=sms,
        target_warps_per_mp=resolve_max_warps_per_mp(inp.target) // 4,
        max_splits=(
            max_sk
            if calibrated
            else (lambda t: max_sk if t.block_m <= _LEGACY_GEMM_SPLITK_MAX_BLOCK_M else 1)
        ),
        pow2=True,
        predicate=_tile_fits_i32,
    )

    output_tiles = ((inp.rows + chosen.block_m - 1) // chosen.block_m) * (
        (inp.out_features + chosen.block_n - 1) // chosen.block_n
    )
    blks_per_split = (blocks_per_row + split_k - 1) // split_k
    split_reduction = (
        inp.in_features if split_k <= 1 else min(inp.in_features, blks_per_split * inp.block_size)
    )
    accumulator_seed = gfx1201_int8_accumulator_seed(
        inp.target, split_reduction, output_tiles * split_k
    )

    return AmdGemmLaunch(
        block_m=chosen.block_m,
        block_n=chosen.block_n,
        warps_m=chosen.warps_m,
        num_warps=chosen.num_warps,
        block_k=gemm_tile_block_k(chosen, inp.block_size, arch=inp.target.architecture),
        split_k=split_k,
        num_stages=chosen.num_stages,
        accumulator_seed=accumulator_seed,
    )


def _gemm_aligned(inp: LinearPlanInputs) -> bool:
    return (
        inp.x_ptr_align >= 16
        and inp.bs_ptr_align >= 4
        and inp.bs_len_align >= 4
        and (inp.min_stream_bytes is None or inp.min_stream_bytes >= 4)
    )


class AmdBackend:
    """1-shot planner backend for AMD gfx1200/gfx1201 ConvRot Trellis linear."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, inp: LinearPlanInputs) -> AmdArchTuning | None:
        return self._arch if self._arch is not None else resolve_arch_tuning(inp.target)

    def plan_prepared(self, inp: LinearPlanInputs) -> KernelPlan[PreparedLaunchFn] | None:
        arch = self._resolve_arch(inp)
        if arch is None:
            return None

        spec = _select_gemv_launch(arch, inp, is_multi=False)
        if isinstance(spec, AmdGemvSplitkLaunch):
            return KernelPlan(
                "gemv_multiwarp", partial(launch_gemv_multiwarp_splitk, spec=spec), spec
            )
        if isinstance(spec, AmdGemvLdsLaunch):
            return KernelPlan("gemv_multiwarp", partial(launch_gemv_multiwarp_lds, spec=spec), spec)
        if isinstance(spec, AmdGemvLaunch):
            return KernelPlan("gemv", partial(launch_gemv, spec=spec), spec)

        gemm = _select_gemm_launch(arch, inp)
        if gemm is not None and _gemm_aligned(inp):
            return KernelPlan("gemm", partial(launch_gemm, spec=gemm), gemm)

        return None

    def plan_multi(self, inp: LinearPlanInputs) -> KernelPlan[MultiLaunchFn] | None:
        arch = self._resolve_arch(inp)
        if arch is None or inp.block_size <= 0:
            return None

        spec = _select_gemv_launch(arch, inp, is_multi=True)
        if isinstance(spec, AmdGemvLdsLaunch):
            return KernelPlan("gemv_multi_lds", partial(launch_gemv_multi_lds, spec=spec), spec)
        if isinstance(spec, AmdGemvLaunch):
            return KernelPlan("gemv_multi", partial(launch_gemv_multi, spec=spec), spec)
        gemm = _select_gemm_launch(arch, inp)
        if gemm is not None and _gemm_aligned(inp):
            return KernelPlan("gemm_multi", partial(launch_gemm_multi, spec=gemm), gemm)
        return None

    def plan_compile_candidates(self, inp: LinearPlanInputs) -> tuple[CompileCandidate, ...]:
        arch = self._resolve_arch(inp)
        if arch is None or inp.block_size <= 0:
            return ()
        candidates: list[CompileCandidate] = []
        bounds = _gemv_common_valid(arch, inp, is_multi=inp.num_projs > 1)

        def _cand(name: str, spec: AmdLaunchSpec) -> CompileCandidate:
            return CompileCandidate(
                name,
                partial(
                    compile_spec,
                    spec=spec,
                    block_size=inp.block_size,
                    in_features=inp.in_features,
                    num_projs=inp.num_projs,
                    has_row_offsets=inp.has_row_offsets,
                ),
                spec,
            )

        if inp.num_projs > 1:
            if bounds is not None:
                spec = _resolve_gemv_spec(arch, inp, bounds, is_multi=True, allow_multiwarp=True)
                if isinstance(spec, AmdGemvLdsLaunch):
                    candidates.append(_cand("gemv_multi_lds", spec))
                wave = (
                    spec
                    if isinstance(spec, AmdGemvLaunch)
                    else _resolve_gemv_spec(arch, inp, bounds, is_multi=True, allow_multiwarp=False)
                )
                if isinstance(wave, AmdGemvLaunch):
                    candidates.append(_cand("gemv_multi", wave))
            gemm = _select_gemm_launch(arch, inp)
            if gemm is not None:
                candidates.append(_cand("gemm_multi", gemm))
            return tuple(candidates)

        if bounds is not None:
            spec = _resolve_gemv_spec(arch, inp, bounds, is_multi=False, allow_multiwarp=True)
            if isinstance(spec, (AmdGemvSplitkLaunch, AmdGemvLdsLaunch)):
                candidates.append(_cand("gemv_multiwarp", spec))
            wave = (
                spec
                if isinstance(spec, AmdGemvLaunch)
                else _resolve_gemv_spec(arch, inp, bounds, is_multi=False, allow_multiwarp=False)
            )
            if isinstance(wave, AmdGemvLaunch):
                candidates.append(_cand("gemv", wave))

        gemm = _select_gemm_launch(arch, inp)
        if gemm is not None:
            candidates.append(_cand("gemm", gemm))

        return tuple(candidates)


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Build an AMD backend, either resolving tuning per-target or pinned to ``arch``."""
    return AmdBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "AmdBackend",
    "make_backend",
]
