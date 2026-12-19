"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from piper_kernels._triton.targets import AcceleratorTarget, int8_accumulator_seed_for_width
from piper_kernels.weights.trellis._layout import VALID_BLOCK_SIZES

from .._planning import (
    resolve_epilogue_plan,
    resolve_int8_gemv_routing,
    resolve_int8_gemv_rows_per_warp,
    resolve_int8_prefill_plan,
)
from ..contracts import (
    BATCH_BLOCK_M,
    TRELLIS_GEMV_BATCH_BLOCK_M,
    TRELLIS_GEMV_SPARSE_BLOCK_M,
    TRELLIS_GLUON_W8A8_MAX_AVG_M,
    TRELLIS_SCRATCH_BYTES,
    EpiloguePlan,
    Int8GemvPlan,
    Int8GemvTilePlan,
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
    expected_bucket_tiles,
    plan_paired_trellis_gluon_prefill,
    plan_paired_trellis_gluon_specs,
    resolve_quantized_moe_regime,
)
from .kernels import M1_UP_LDS_WARPS
from .launch import (
    AmdTrellisDownFusedLaunch,
    AmdTrellisGemvLaunch,
    AmdTrellisGluonLaunch,
    AmdTrellisUpSwigluLaunch,
    compile_trellis_down_fused,
    compile_trellis_gemv,
    compile_trellis_gluon,
    compile_trellis_up_swiglu,
    launch_trellis_down_fused,
    launch_trellis_gluon,
    launch_trellis_proj,
    launch_trellis_up_swiglu,
    resolve_trellis_batched_grid_n,
    resolve_trellis_down_fused_coop_grid_n,
    resolve_trellis_up_swiglu_grid_n,
)
from .tuning import (
    AmdArchTuning,
    match_trellis_gemv_config,
    match_trellis_gluon_config,
    resolve_arch_tuning,
)

_M1_UP_LDS_MIN_BPR = 3
_M1_UP_LDS_MAX_BPR = 16
_TRELLIS_GEMV_WIDE_BLOCK_M = 8
_DEFAULT_EPILOGUE = EpiloguePlan(2, 2)


def _select_m1_up_lds_rpw(
    out_features: int, num_pairs: int, *, rpw2_min_rows: int, rpw4_min_rows: int
) -> int:
    """Pick 1/2/4 rows per warp for M=1 4-warp LDS ``up_proj`` from per-arch row thresholds."""
    total_rows = out_features * num_pairs
    if total_rows >= rpw4_min_rows:
        return 4
    if total_rows >= rpw2_min_rows:
        return 2
    return 1


type _AmdDecodeSpecs = tuple[
    bool,
    AmdTrellisGemvLaunch,
    AmdTrellisGemvLaunch,
    AmdTrellisUpSwigluLaunch | None,
    AmdTrellisDownFusedLaunch | None,
]


def _select_int8_gemv_tile(
    arch: AmdArchTuning,
    *,
    batched: bool,
    chunk_rows: int,
    logical_dtype_supported: bool,
    out_features: int,
    in_features: int,
    is_down: bool,
    use_fused_down: bool,
) -> Int8GemvTilePlan | None:
    gv = arch.int8_gemv
    if (
        not logical_dtype_supported
        or out_features <= 0
        or in_features <= 0
        or in_features % 4 != 0
        or (batched and chunk_rows > gv.max_batched_rows)
    ):
        return None
    rpw = resolve_int8_gemv_rows_per_warp(
        is_down=is_down,
        use_fused_down=use_fused_down,
        out_features=out_features,
        warps_n=gv.warps_n,
        fused_down_rows_per_warp=gv.fused_down_rows_per_warp,
    )
    return Int8GemvTilePlan(gv.batched_block_m if batched else 1, gv.warps_n, rpw)


def _select_trellis_gemv_launch(
    arch: AmdArchTuning,
    *,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
    logical_dtype_supported: bool,
    out_features: int,
    in_features: int,
    block_size: int,
    chunk_rows: int = 1,
    is_down: bool = False,
) -> AmdTrellisGemvLaunch | None:
    if (
        not logical_dtype_supported
        or out_features <= 0
        or in_features <= 0
        or block_size not in VALID_BLOCK_SIZES
        or in_features % block_size != 0
    ):
        return None
    if batched and cdiv(num_pairs, max(1, expected_slots)) > arch.coop_decode.max_avg_m:
        return None
    cfg = match_trellis_gemv_config(
        arch.trellis_gemv,
        batched=batched,
        block_size=block_size,
        blocks_per_row=in_features // block_size,
    )
    if not batched:
        bm = 1
    elif chunk_rows <= TRELLIS_GEMV_SPARSE_BLOCK_M:
        bm = TRELLIS_GEMV_SPARSE_BLOCK_M
    elif chunk_rows <= TRELLIS_GEMV_BATCH_BLOCK_M:
        bm = TRELLIS_GEMV_BATCH_BLOCK_M
    else:
        bm = _TRELLIS_GEMV_WIDE_BLOCK_M
    return AmdTrellisGemvLaunch(
        block_m=bm,
        block_n=cfg.num_warps * cfg.rows_per_warp,
        num_warps=cfg.num_warps,
        unroll_k=cfg.unroll_k,
        kind=cfg.kind,
        coop_grid_pad_ctas=arch.coop_decode.coop_grid_pad_ctas,
        is_down=is_down,
        batched=batched,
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
    num_pairs = chunk_rows * inp.top_k

    def _sel(out_f: int, in_f: int, bs: int, is_down: bool) -> AmdTrellisGemvLaunch | None:
        return _select_trellis_gemv_launch(
            arch,
            batched=eff_batched,
            num_pairs=num_pairs,
            expected_slots=expected_slots,
            logical_dtype_supported=inp.logical_dtype_supported,
            out_features=out_f,
            in_features=in_f,
            block_size=bs,
            chunk_rows=chunk_rows,
            is_down=is_down,
        )

    up_spec = _sel(inp.gate_up_out, inp.hidden_size, inp.up_block_size, False)
    down_spec = _sel(inp.hidden_size, inp.intermediate_size, inp.down_block_size, True)
    if up_spec is None or down_spec is None:
        return None
    cd = arch.coop_decode
    up_lds_eligible = (
        not eff_batched
        and inp.up_qdata_align8
        and inp.gate_up_out > 0
        and inp.up_block_size == 256
        and inp.hidden_size % 256 == 0
        and _M1_UP_LDS_MIN_BPR <= (inp.hidden_size // 256) <= _M1_UP_LDS_MAX_BPR
    )
    use_fused_up = (
        up_lds_eligible
        and inp.activation_fn == "swiglu"
        and inp.gate_up_out == 2 * inp.intermediate_size
        and inp.intermediate_size > 0
    )
    if up_lds_eligible and not use_fused_up:
        rpw = _select_m1_up_lds_rpw(
            inp.gate_up_out,
            num_pairs,
            rpw2_min_rows=cd.m1_up_lds_rpw2_min_rows,
            rpw4_min_rows=cd.m1_up_lds_rpw4_min_rows,
        )
        up_spec = replace(
            up_spec,
            kind="m1_up_lds",
            num_warps=M1_UP_LDS_WARPS,
            block_n=M1_UP_LDS_WARPS * rpw,
        )
    use_coop = (
        down_spec.num_warps == 1
        and inp.down_block_size == 256
        and inp.top_k >= cd.fused_down_coop_min_top_k
        and 1 <= (inp.intermediate_size // inp.down_block_size) <= cd.fused_down_coop_max_bpr
    )
    fused_up = AmdTrellisUpSwigluLaunch(cd.coop_grid_pad_ctas) if use_fused_up else None
    fused_dn = (
        None
        if eff_batched
        else AmdTrellisDownFusedLaunch(
            down_spec.num_warps, down_spec.unroll_k, use_coop, cd.coop_grid_pad_ctas
        )
    )
    return eff_batched, up_spec, down_spec, fused_up, fused_dn


def _resolve_trellis_gluon_launch(
    arch: AmdArchTuning,
    *,
    avg_m: int,
    block_size: int,
    bucket_block_m: int | None = None,
) -> AmdTrellisGluonLaunch | None:
    if avg_m > TRELLIS_GLUON_W8A8_MAX_AVG_M:
        return None
    cfg = match_trellis_gluon_config(
        arch.trellis_gluon, avg_m=avg_m, block_size=block_size, bucket_block_m=bucket_block_m
    )
    if cfg is None:
        return None
    return AmdTrellisGluonLaunch(
        cfg.block_m,
        cfg.block_n,
        cfg.warps_m,
        cfg.num_warps,
        cfg.block_k,
        cfg.num_stages,
        block_size,
    )


class AmdMoEBackend:
    """1-shot planner backend for AMD RDNA4 (gfx1200/gfx1201) MoE FFN operators."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    @property
    def is_amd_hip(self) -> bool:
        return True

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning | None:
        return self._arch if self._arch is not None else resolve_arch_tuning(target)

    def _pad_ctas(self, target: AcceleratorTarget) -> int:
        arch = self._resolve_arch(target)
        return 4 if arch is None else arch.coop_decode.coop_grid_pad_ctas

    def use_pdl(self, target: AcceleratorTarget) -> bool:
        del target
        return False

    def lds_only_fences(self, target: AcceleratorTarget) -> bool:
        return self._resolve_arch(target) is not None

    def epilogue_config(self, target: AcceleratorTarget) -> EpiloguePlan:
        arch = self._resolve_arch(target)
        return resolve_epilogue_plan(
            None if arch is None else arch.epilogue, default=_DEFAULT_EPILOGUE
        )

    def trellis_scratch_bytes(self, target: AcceleratorTarget) -> int:
        arch = self._resolve_arch(target)
        return TRELLIS_SCRATCH_BYTES if arch is None else arch.trellis_scratch_bytes

    def int8_accumulator_seed(
        self, target: AcceleratorTarget, reduction_width: int, output_tiles: int
    ) -> int:
        arch = self._resolve_arch(target)
        if arch is None or not arch.use_int8_accumulator_seed:
            return 0
        return int8_accumulator_seed_for_width(reduction_width, output_tiles)

    def trellis_qdata_alignment(self, block_size: int) -> tuple[int, int, bool]:
        del block_size
        return 4, 8, False

    def use_trellis_down_fused_coop(
        self, target: AcceleratorTarget, *, top_k: int, block_size: int, blocks_per_row: int
    ) -> bool:
        """Return True when cooperative 4-warp x 4-row ``down_fused`` beats the 1-warp kernel."""
        arch = self._resolve_arch(target)
        if arch is None:
            return False
        cd = arch.coop_decode
        return (
            block_size == 256
            and top_k >= cd.fused_down_coop_min_top_k
            and 1 <= blocks_per_row <= cd.fused_down_coop_max_bpr
        )

    def resolve_trellis_up_swiglu_grid_n(
        self,
        target: AcceleratorTarget,
        inter_size: int,
        num_pairs: int,
        *,
        cta_n: int = M1_UP_LDS_WARPS,
    ) -> int:
        """Resolve 4-warp LDS ``up_proj`` ``grid_x`` dodging gfx1201's 2048-wave cliffs."""
        return resolve_trellis_up_swiglu_grid_n(
            inter_size, num_pairs, cta_n=cta_n, pad_ctas=self._pad_ctas(target)
        )

    def resolve_trellis_batched_grid_n(
        self,
        target: AcceleratorTarget,
        out_features: int,
        block_n: int,
        grid_tiles: int,
        num_warps: int,
    ) -> int:
        """Resolve batched multi-warp ``grid_x`` dodging gfx1201's 2048-wave cliffs."""
        return resolve_trellis_batched_grid_n(
            out_features, block_n, grid_tiles, num_warps, pad_ctas=self._pad_ctas(target)
        )

    def resolve_trellis_down_fused_coop_grid_n(
        self, target: AcceleratorTarget, out_features: int
    ) -> int:
        """Resolve cooperative 4-warp x 4-row ``down_fused`` ``grid_x``."""
        return resolve_trellis_down_fused_coop_grid_n(out_features, pad_ctas=self._pad_ctas(target))

    def resolve_trellis_gluon_launch(
        self,
        target: AcceleratorTarget,
        *,
        avg_m: int,
        block_size: int,
        bucket_block_m: int | None = None,
    ) -> AmdTrellisGluonLaunch | None:
        """Resolve RDNA4 Gluon LDS W8A8 MoE tile launch spec for ``(avg_m, block_size)``."""
        arch = self._resolve_arch(target)
        return (
            None
            if arch is None
            else _resolve_trellis_gluon_launch(
                arch, avg_m=avg_m, block_size=block_size, bucket_block_m=bucket_block_m
            )
        )

    def plan_int8_prefill(self, inp: Int8PrefillInputs) -> Int8PrefillPlan:
        arch = self._resolve_arch(inp.target)
        return resolve_int8_prefill_plan(inp, None if arch is None else arch.int8_prefill)

    def plan_int8_moe(self, inp: Int8MoEPlanInputs) -> Int8MoEPlan:
        regime, chunk_rows, prefill_rows, expected_slots = resolve_quantized_moe_regime(inp)
        arch = self._resolve_arch(inp.target)
        if arch is not None and inp.weights_aligned and regime != "prefill":
            gv = arch.int8_gemv
            eff_chunk = min(inp.rows, chunk_rows)
            eff_batched, use_fused_down = resolve_int8_gemv_routing(
                is_batched_regime=regime == "batched",
                eff_chunk=eff_chunk,
                top_k=inp.top_k,
                expected_slots=expected_slots,
                unbatched_max_rows=gv.unbatched_max_rows,
                fused_down_max_pair_ratio_denom=gv.fused_down_max_pair_ratio_denom,
            )

            def _tile(out_f: int, in_f: int, is_down: bool) -> Int8GemvTilePlan | None:
                return _select_int8_gemv_tile(
                    arch,
                    batched=eff_batched,
                    chunk_rows=eff_chunk,
                    logical_dtype_supported=inp.logical_dtype_supported,
                    out_features=out_f,
                    in_features=in_f,
                    is_down=is_down,
                    use_fused_down=use_fused_down and is_down,
                )

            up, dn = (
                _tile(inp.gate_up_out, inp.hidden_size, False),
                _tile(inp.hidden_size, inp.intermediate_size, True),
            )
            if up is not None and dn is not None:
                return Int8MoEPlan(
                    "gemv", chunk_rows, Int8GemvPlan(eff_batched, up, dn, use_fused_down)
                )
        return Int8MoEPlan("prefill", prefill_rows)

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
        return plan_paired_trellis_gluon_prefill(
            inp,
            lambda avg_m, bs, bm: _resolve_trellis_gluon_launch(
                arch, avg_m=avg_m, block_size=bs, bucket_block_m=bm
            ),
            lambda spec: partial(launch_trellis_gluon, spec=spec),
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
        bucket_bm, up_spec, dn_spec = plan_paired_trellis_gluon_specs(
            inp.to_trellis_gluon_inputs(chunk_rows, fallback_block_m=fb),
            lambda avg_m, bs, bm: _resolve_trellis_gluon_launch(
                arch, avg_m=avg_m, block_size=bs, bucket_block_m=bm
            ),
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
