"""AMD RDNA4 1-shot planner backend bridging V2 ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from piper_kernels._triton._amd.accumulator_seed import gfx1201_int8_accumulator_seed
from piper_kernels._triton.targets import (
    MAX_GRID_DIM_Y,
    AcceleratorTarget,
    hip_max_grid_x,
    resolve_max_warps_per_mp,
    resolve_multiprocessor_count,
)
from piper_kernels._tuning import DispatchThreshold, WarpTileConfig
from piper_kernels.weights.trellis._layout import VALID_BLOCK_SIZES

from .._planning import (
    build_trellis_gluon_prefill_plan,
    plan_trellis_gemm_tiles,
    resolve_int8_moe_plan,
    resolve_int8_prefill_plan,
)
from ..contracts import (
    BATCH_BLOCK_M,
    Int8MoEPlan,
    Int8MoEPlanInputs,
    Int8PrefillInputs,
    Int8PrefillPlan,
    MoECompileCandidate,
    MoECompileInputs,
    TrellisDecodePlan,
    TrellisGluonPrefillInputs,
    TrellisGluonPrefillPlan,
    TrellisMoEPlan,
    TrellisMoEPlanInputs,
    cdiv,
    clamp_batched_gemv_block_m,
    expected_bucket_tiles,
    max_bucket_tiles,
    resolve_quantized_moe_regime,
)
from .kernels import (
    BATCHED_GENERAL_WARPS,
    BATCHED_SHORT_ROWS_PER_WARP,
    BATCHED_SHORT_WARPS,
    FUSED_DOWN_COOP_WARPS_K,
    M1_UP_LDS_WARPS,
)
from .launch import (
    AmdTrellisDownFusedLaunch,
    AmdTrellisGemvLaunch,
    AmdTrellisGluonLaunch,
    AmdTrellisUpSwigluLaunch,
    batched_launch_dims,
    compile_trellis_down_fused,
    compile_trellis_gemv,
    compile_trellis_gluon,
    compile_trellis_up_swiglu,
    launch_trellis_down_fused,
    launch_trellis_gluon,
    launch_trellis_proj,
    launch_trellis_up_swiglu,
    resolve_trellis_batched_grid_n,
    resolve_trellis_up_swiglu_grid_n,
)
from .tuning import (
    FUSED_DOWN_COOP_MAX_BPR,
    M1_UP_LDS_MAX_BPR,
    M1_UP_LDS_MIN_BPR,
    AmdArchTuning,
    clamp_batched_lds_warps,
    resolve_arch_tuning,
)

_RDNA4_COOP_GRID_PAD_CTAS = 4
_BATCHED_SHORT_MAX_BPR = 3
_BATCHED_LDS_MAX_BPR = 16
_DEFAULT_WEIGHTED_REDUCE_WARPS = 2

type _AmdDecodeSpecs = tuple[
    bool,
    AmdTrellisGemvLaunch,
    AmdTrellisGemvLaunch,
    AmdTrellisUpSwigluLaunch | None,
    AmdTrellisDownFusedLaunch | None,
]


def _resolve_amd_trellis_gemv_mode(
    arch: AmdArchTuning,
    inp: TrellisMoEPlanInputs,
    *,
    batched: bool,
    is_down: bool,
    block_size: int,
    bpr: int,
    out_features: int,
    num_pairs: int,
    allow_m1_up_lds: bool,
) -> tuple[str, int, int, int]:
    """Return ``(kind, num_warps, rows_per_warp, unroll_k)`` from hardware ABI and V2 stages."""
    if batched:
        if block_size == 256 and 1 <= bpr <= _BATCHED_SHORT_MAX_BPR:
            return "batched_short", BATCHED_SHORT_WARPS, BATCHED_SHORT_ROWS_PER_WARP, 1
        if block_size == 256 and _BATCHED_SHORT_MAX_BPR < bpr <= _BATCHED_LDS_MAX_BPR:
            return (
                "batched_lds",
                clamp_batched_lds_warps(bpr, arch.trellis_gemv_batched.warps_n),
                1,
                1,
            )
        if block_size in (64, 128, 256):
            return "batched_general", BATCHED_GENERAL_WARPS, 1, 1
        w_cfg = arch.trellis_gemv.select(block_size=block_size)
        return "1w", 1, 1, w_cfg.num_stages

    if (
        allow_m1_up_lds
        and not is_down
        and block_size == 256
        and M1_UP_LDS_MIN_BPR <= bpr <= M1_UP_LDS_MAX_BPR
    ):
        lds_cfg = arch.trellis_up_lds
        nw = lds_cfg.warps_n
        sms = resolve_multiprocessor_count(inp.target, inp.num_sms)
        target_warps = sms * (resolve_max_warps_per_mp(inp.target) // 2)
        # At bpr == 16 (4096 B LDS), cap rpw=1 to stay within gfx1201's <=84-VGPR occupancy tier.
        rpw = 1 if bpr >= M1_UP_LDS_MAX_BPR else (lds_cfg.block_n // nw)
        while rpw > 1 and cdiv(out_features, nw * rpw) * max(1, num_pairs) * nw < target_warps:
            rpw //= 2
        return "m1_up_lds", nw, rpw, 1

    w_cfg = arch.trellis_gemv.select(block_size=block_size)
    return "1w", 1, 1, w_cfg.num_stages


def _select_trellis_gemv_launch(
    arch: AmdArchTuning,
    inp: TrellisMoEPlanInputs,
    *,
    batched: bool,
    chunk_rows: int,
    expected_slots: int,
    is_down: bool,
    allow_m1_up_lds: bool = True,
) -> AmdTrellisGemvLaunch | None:
    out_features = inp.hidden_size if is_down else inp.gate_up_out
    in_features = inp.intermediate_size if is_down else inp.hidden_size
    block_size = inp.down_block_size if is_down else inp.up_block_size
    num_pairs = chunk_rows * inp.top_k
    if (
        not inp.logical_dtype_supported
        or out_features <= 0
        or in_features <= 0
        or block_size not in VALID_BLOCK_SIZES
        or in_features % block_size != 0
    ):
        return None
    if batched and not arch.trellis_gemv_max_avg_m.allows(cdiv(num_pairs, max(1, expected_slots))):
        return None
    bpr = in_features // block_size
    kind, num_warps, rpw, unroll_k = _resolve_amd_trellis_gemv_mode(
        arch,
        inp,
        batched=batched,
        is_down=is_down,
        block_size=block_size,
        bpr=bpr,
        out_features=out_features,
        num_pairs=num_pairs,
        allow_m1_up_lds=allow_m1_up_lds,
    )
    bm = clamp_batched_gemv_block_m(arch.trellis_gemv_batched.block_m, chunk_rows) if batched else 1
    block_n = num_warps * rpw
    pad_ctas = _RDNA4_COOP_GRID_PAD_CTAS
    wgps = resolve_multiprocessor_count(inp.target, inp.num_sms)
    if batched and kind != "1w" and num_pairs > 0 and inp.num_slots > 0:
        grid_tiles = max_bucket_tiles(num_pairs, inp.num_slots, bm)
        _, eff_nw, eff_bn = batched_launch_dims(kind, num_warps, block_n)
        grid_n = resolve_trellis_batched_grid_n(
            out_features,
            eff_bn,
            grid_tiles,
            eff_nw,
            pad_ctas=pad_ctas,
            target=inp.target,
            num_wgps=wgps,
        )
    elif not batched and kind == "m1_up_lds" and num_pairs > 0:
        grid_y = min(num_pairs, MAX_GRID_DIM_Y)
        grid_z = cdiv(num_pairs, grid_y)
        grid_n = resolve_trellis_up_swiglu_grid_n(
            out_features,
            grid_y * grid_z,
            cta_n=block_n,
            pad_ctas=pad_ctas,
            target=inp.target,
            num_wgps=wgps,
        )
    else:
        grid_n = 0
    return AmdTrellisGemvLaunch(
        block_m=bm,
        block_n=block_n,
        num_warps=num_warps,
        unroll_k=unroll_k,
        kind=kind,
        coop_grid_pad_ctas=pad_ctas,
        is_down=is_down,
        batched=batched,
        grid_n=grid_n,
        num_wgps=wgps,
    )


def _resolve_trellis_decode_specs(
    arch: AmdArchTuning | None,
    inp: TrellisMoEPlanInputs,
    *,
    regime: str,
    chunk_rows: int,
    expected_slots: int,
) -> _AmdDecodeSpecs | None:
    if arch is None or regime == "prefill" or not (inp.up_aligned and inp.down_aligned):
        return None
    eff_batched = regime == "batched"

    use_fused_up = (
        not eff_batched
        and inp.up_qdata_align8
        and inp.activation_fn == "swiglu"
        and inp.gate_up_out == 2 * inp.intermediate_size
        and inp.intermediate_size > 0
        and inp.up_block_size == 256
        and inp.hidden_size % 256 == 0
        and M1_UP_LDS_MIN_BPR <= (inp.hidden_size // 256) <= M1_UP_LDS_MAX_BPR
    )

    up_spec = _select_trellis_gemv_launch(
        arch,
        inp,
        batched=eff_batched,
        chunk_rows=chunk_rows,
        expected_slots=expected_slots,
        is_down=False,
        allow_m1_up_lds=(not use_fused_up) and inp.up_qdata_align8,
    )
    down_spec = _select_trellis_gemv_launch(
        arch,
        inp,
        batched=eff_batched,
        chunk_rows=chunk_rows,
        expected_slots=expected_slots,
        is_down=True,
    )
    if up_spec is None or down_spec is None:
        return None
    pad_ctas = _RDNA4_COOP_GRID_PAD_CTAS
    wgps = resolve_multiprocessor_count(inp.target, inp.num_sms)
    use_coop = (
        down_spec.num_warps == 1
        and inp.down_block_size == 256
        and inp.top_k >= FUSED_DOWN_COOP_WARPS_K
        and 1 <= (inp.intermediate_size // inp.down_block_size) <= FUSED_DOWN_COOP_MAX_BPR
    )
    if use_fused_up:
        num_pairs = chunk_rows * inp.top_k
        grid_y = min(num_pairs, MAX_GRID_DIM_Y)
        fused_up_grid_n = (
            resolve_trellis_up_swiglu_grid_n(
                inp.intermediate_size,
                grid_y * cdiv(num_pairs, grid_y),
                cta_n=M1_UP_LDS_WARPS,
                pad_ctas=pad_ctas,
                target=inp.target,
                num_wgps=wgps,
            )
            if grid_y > 0
            else 0
        )
        fused_up: AmdTrellisUpSwigluLaunch | None = AmdTrellisUpSwigluLaunch(
            pad_ctas, fused_up_grid_n, wgps
        )
    else:
        fused_up = None
    fused_dn = (
        None
        if eff_batched
        else AmdTrellisDownFusedLaunch(
            down_spec.num_warps, down_spec.unroll_k, use_coop, pad_ctas, wgps
        )
    )
    return eff_batched, up_spec, down_spec, fused_up, fused_dn


def _build_gluon_launch(
    tile: WarpTileConfig | None, block_size: int
) -> AmdTrellisGluonLaunch | None:
    if tile is None:
        return None
    return AmdTrellisGluonLaunch(
        tile.block_m,
        tile.block_n,
        tile.warps_m,
        tile.num_warps,
        min(tile.block_k, block_size),
        tile.num_stages,
        block_size,
    )


def _plan_trellis_gluon_specs(
    arch: AmdArchTuning, inp: TrellisGluonPrefillInputs
) -> tuple[int, AmdTrellisGluonLaunch | None, AmdTrellisGluonLaunch | None]:
    bm, up_t, dn_t = plan_trellis_gemm_tiles(
        arch.trellis_gemm, inp, max_avg_m=arch.trellis_gemm_max_avg_m
    )
    return (
        bm,
        _build_gluon_launch(up_t, inp.up_block_size),
        _build_gluon_launch(dn_t, inp.down_block_size),
    )


class AmdMoEBackend:
    """1-shot planner backend for AMD RDNA4 (gfx1200/gfx1201) MoE FFN operators."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning | None:
        return self._arch if self._arch is not None else resolve_arch_tuning(target)

    def max_grid_x(self, num_warps: int) -> int:
        return hip_max_grid_x(num_warps)

    def use_pdl(self, target: AcceleratorTarget) -> bool:
        del target
        return False

    def lds_only_fences(self, target: AcceleratorTarget) -> bool:
        return self._resolve_arch(target) is not None

    def weighted_reduce_warps(self, target: AcceleratorTarget) -> int:
        arch = self._resolve_arch(target)
        return _DEFAULT_WEIGHTED_REDUCE_WARPS if arch is None else arch.weighted_reduce.num_warps

    def int8_accumulator_seed(
        self, target: AcceleratorTarget, reduction_width: int, output_tiles: int
    ) -> int:
        if self._resolve_arch(target) is None:
            return 0
        return gfx1201_int8_accumulator_seed(target, reduction_width, output_tiles)

    def trellis_qdata_alignment(self, block_size: int) -> tuple[int, int, bool]:
        del block_size
        return 4, 8, False

    def plan_int8_prefill(self, inp: Int8PrefillInputs) -> Int8PrefillPlan:
        arch = self._resolve_arch(inp.target)
        use_amd_opts = arch is not None
        return resolve_int8_prefill_plan(
            inp,
            None if arch is None else arch.int8_gemm,
            lds_only_fences=use_amd_opts,
            use_iterative_ilp=use_amd_opts,
        )

    def plan_int8_moe(self, inp: Int8MoEPlanInputs) -> Int8MoEPlan:
        arch = self._resolve_arch(inp.target)
        return resolve_int8_moe_plan(
            inp,
            int8_gemv=None if arch is None else arch.int8_gemv,
            int8_down_fused=None if arch is None else arch.int8_down_fused,
            max_avg_m=DispatchThreshold(0) if arch is None else arch.int8_gemv_max_avg_m,
            batch_x_loads=True,
        )

    def _decode_specs(self, inp: TrellisMoEPlanInputs) -> tuple[int, int, _AmdDecodeSpecs | None]:
        regime, chunk_rows, prefill_rows, expected_slots = resolve_quantized_moe_regime(inp)
        resolved = _resolve_trellis_decode_specs(
            self._resolve_arch(inp.target),
            inp,
            regime=regime,
            chunk_rows=chunk_rows,
            expected_slots=expected_slots,
        )
        return chunk_rows, prefill_rows, resolved

    def plan_trellis_moe(self, inp: TrellisMoEPlanInputs) -> TrellisMoEPlan:
        chunk_rows, prefill_rows, resolved = self._decode_specs(inp)
        if resolved is None:
            return TrellisMoEPlan("prefill", prefill_rows)
        batched, up_spec, dn_spec, fused_up, fused_dn = resolved
        if fused_up is not None:
            up_n_tiles = cdiv(inp.intermediate_size, M1_UP_LDS_WARPS) * M1_UP_LDS_WARPS
        elif up_spec.kind == "m1_up_lds":
            up_n_tiles = cdiv(inp.gate_up_out, up_spec.block_n) * up_spec.num_warps
        else:
            up_n_tiles = cdiv(inp.gate_up_out, up_spec.block_n)
        return TrellisMoEPlan(
            "w8a8_decode",
            chunk_rows,
            TrellisDecodePlan(
                batched=batched,
                bucket_block_m=(
                    max(up_spec.block_m, dn_spec.block_m) if batched else BATCH_BLOCK_M
                ),
                use_fused_up_swiglu=fused_up is not None,
                use_fused_down=fused_dn is not None,
                up_n_tiles=up_n_tiles,
                down_cta_n=dn_spec.block_n,
                launch_up=partial(launch_trellis_proj, spec=up_spec),
                launch_down=partial(launch_trellis_proj, spec=dn_spec),
                launch_fused_up=(
                    None if fused_up is None else partial(launch_trellis_up_swiglu, spec=fused_up)
                ),
                launch_fused_down=(
                    None if fused_dn is None else partial(launch_trellis_down_fused, spec=fused_dn)
                ),
            ),
        )

    def plan_trellis_gluon_prefill(
        self, inp: TrellisGluonPrefillInputs
    ) -> TrellisGluonPrefillPlan | None:
        arch = self._resolve_arch(inp.target)
        if arch is None:
            return None
        bucket_bm, up_spec, dn_spec = _plan_trellis_gluon_specs(arch, inp)
        return build_trellis_gluon_prefill_plan(
            bucket_bm,
            up_spec,
            dn_spec,
            shape_of=lambda s: (s.block_m, s.block_n),
            launch_fn=launch_trellis_gluon,
        )

    def plan_trellis_decode_compile(self, inp: MoECompileInputs) -> tuple[MoECompileCandidate, ...]:
        _, _, resolved = self._decode_specs(inp.to_trellis_plan_inputs())
        if resolved is None:
            return ()
        _, up_spec, dn_spec, fused_up, fused_dn = resolved
        up_cand = (
            MoECompileCandidate(
                "trellis_int8_gemv_up_swiglu",
                partial(compile_trellis_up_swiglu, spec=fused_up, inp=inp),
            )
            if fused_up is not None and not inp.is_splitk
            else MoECompileCandidate(
                "trellis_int8_gemv_up", partial(compile_trellis_gemv, spec=up_spec, inp=inp)
            )
        )
        dn_cand = (
            MoECompileCandidate(
                "trellis_int8_gemv_down_fused",
                partial(compile_trellis_down_fused, spec=fused_dn, inp=inp),
            )
            if fused_dn is not None and not inp.is_splitk
            else MoECompileCandidate(
                "trellis_int8_gemv_down", partial(compile_trellis_gemv, spec=dn_spec, inp=inp)
            )
        )
        return (up_cand, dn_cand)

    def plan_trellis_gluon_compile(
        self, inp: MoECompileInputs, *, chunk_rows: int
    ) -> tuple[MoECompileCandidate, ...]:
        arch = self._resolve_arch(inp.target)
        if arch is None:
            return ()
        fb = self.plan_int8_prefill(inp.to_int8_prefill_inputs(chunk_rows)).block_m
        bucket_bm, up_spec, dn_spec = _plan_trellis_gluon_specs(
            arch, inp.to_trellis_gluon_inputs(chunk_rows, fallback_block_m=fb)
        )
        tiles = expected_bucket_tiles(
            chunk_rows * inp.top_k,
            inp.num_slots,
            inp.active_slots_hint,
            block_m=bucket_bm,
            batched=True,
        )
        cands: list[MoECompileCandidate] = []
        for name, spec, out_f, in_f, gather_free in (
            ("trellis_gluon_w8a8_up", up_spec, inp.gate_up_out, inp.hidden_size, True),
            ("trellis_gluon_w8a8_down", dn_spec, inp.hidden_size, inp.intermediate_size, False),
        ):
            if spec is not None:
                seeded = replace(
                    spec,
                    accumulator_seed=self.int8_accumulator_seed(
                        inp.target, in_f, tiles * cdiv(out_f, spec.block_n)
                    ),
                )
                cands.append(
                    MoECompileCandidate(
                        name,
                        partial(
                            compile_trellis_gluon,
                            spec=seeded,
                            gather_free=gather_free,
                            has_row_offsets=inp.has_row_offsets,
                        ),
                    )
                )
        return tuple(cands)


def make_backend(arch: AmdArchTuning | None = None) -> AmdMoEBackend:
    """Build an AMD RDNA4 MoE backend, resolving tuning per-target or pinned to ``arch``."""
    return AmdMoEBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdMoEBackend", "make_backend"]
