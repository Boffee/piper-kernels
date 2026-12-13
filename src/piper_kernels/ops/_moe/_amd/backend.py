"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from piper_kernels._triton.targets import AcceleratorTarget, int8_accumulator_seed_for_width
from piper_kernels.weights.trellis._layout import VALID_BLOCK_SIZES, stored_bytes_bounds

from .._tuning import EpilogueConfig, Int8PrefillConfig, match_int8_prefill_config
from ..contracts import (
    BATCH_BLOCK_M,
    TRELLIS_GEMV_BATCH_BLOCK_M,
    TRELLIS_GEMV_SPARSE_BLOCK_M,
    TRELLIS_GLUON_BLOCK_SIZES,
    TRELLIS_GLUON_W8A8_MAX_AVG_M,
    TRELLIS_SCRATCH_BYTES,
    Int8GemvPlan,
    Int8GemvTilePlan,
    Int8MoEPlan,
    Int8MoEPlanInputs,
    Int8PrefillInputs,
    MoECompileCandidate,
    MoECompileInputs,
    TrellisDecodePlan,
    TrellisGluonPrefillInputs,
    TrellisGluonPrefillPlan,
    TrellisGluonProjPlan,
    TrellisMoEPlan,
    TrellisMoEPlanInputs,
    cdiv,
    default_int8_prefill_config,
    expected_bucket_tiles,
    prefill_bytes_per_pair,
    select_moe_execution_regime,
    select_prefill_chunk_rows,
)
from .kernels import FUSED_UP_SWIGLU_WARPS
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

_FUSED_UP_SWIGLU_SUPPORTED_BPR = (4, 8, 12, 16)
_DEFAULT_EPILOGUE = EpilogueConfig(
    weighted_reduce_prefill_warps=2,
    activate_prefill_narrow_warps=2,
    trellis_prefill_scratch_bytes=TRELLIS_SCRATCH_BYTES,
)


def _use_trellis_up_swiglu(
    *,
    activation_fn: str,
    gate_up_out: int,
    intermediate_size: int,
    block_size: int,
    hidden_size: int,
) -> bool:
    return (
        activation_fn == "swiglu"
        and gate_up_out == 2 * intermediate_size
        and intermediate_size > 0
        and block_size == 256
        and hidden_size % 256 == 0
        and (hidden_size // 256) in _FUSED_UP_SWIGLU_SUPPORTED_BPR
    )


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
    block_m = gv.batched_block_m if batched else 1
    warps_n = gv.warps_n
    rows_per_warp = (
        gv.fused_down_rows_per_warp
        if (is_down and use_fused_down and out_features >= gv.fused_down_rows_per_warp * warps_n)
        else 1
    )
    return Int8GemvTilePlan(block_m=block_m, warps_n=warps_n, rows_per_warp=rows_per_warp)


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
    eff_slots = max(1, expected_slots)
    avg_m = cdiv(num_pairs, eff_slots)
    if batched and avg_m > arch.coop_decode.max_avg_m:
        return None
    bpr = in_features // block_size
    cfg = match_trellis_gemv_config(
        arch.trellis_gemv,
        batched=batched,
        block_size=block_size,
        blocks_per_row=bpr,
    )
    block_m = (
        1
        if not batched
        else (
            TRELLIS_GEMV_SPARSE_BLOCK_M
            if chunk_rows <= TRELLIS_GEMV_SPARSE_BLOCK_M
            else TRELLIS_GEMV_BATCH_BLOCK_M
        )
    )
    return AmdTrellisGemvLaunch(
        block_m=block_m,
        block_n=cfg.num_warps * cfg.rows_per_warp,
        num_warps=cfg.num_warps,
        unroll_k=cfg.unroll_k,
        kind=cfg.kind,
        coop_grid_pad_ctas=arch.coop_decode.coop_grid_pad_ctas,
        is_down=is_down,
        batched=batched,
    )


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
        arch.trellis_gluon,
        avg_m=avg_m,
        block_size=block_size,
        bucket_block_m=bucket_block_m,
    )
    if cfg is None:
        return None
    return AmdTrellisGluonLaunch(
        block_m=cfg.block_m,
        block_n=cfg.block_n,
        warps_m=cfg.warps_m,
        num_warps=cfg.num_warps,
        block_k=cfg.block_k,
        num_stages=cfg.num_stages,
        block_size=block_size,
        accumulator_seed=0,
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

    def use_pdl(self, target: AcceleratorTarget) -> bool:
        del target
        return False

    def lds_only_fences(self, target: AcceleratorTarget) -> bool:
        return self._resolve_arch(target) is not None

    def epilogue_config(self, target: AcceleratorTarget) -> EpilogueConfig:
        arch = self._resolve_arch(target)
        return _DEFAULT_EPILOGUE if arch is None else arch.epilogue

    def int8_accumulator_seed(
        self, target: AcceleratorTarget, reduction_width: int, output_tiles: int
    ) -> int:
        arch = self._resolve_arch(target)
        if arch is None or not arch.use_accumulator_seed:
            return 0
        return int8_accumulator_seed_for_width(reduction_width, output_tiles)

    def trellis_qdata_alignment(self, block_size: int) -> tuple[int, int, bool]:
        del block_size
        return 4, 8, False

    def use_trellis_down_fused_coop(
        self,
        target: AcceleratorTarget,
        *,
        top_k: int,
        block_size: int,
        blocks_per_row: int,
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
    ) -> int:
        """Resolve fused 4-warp ``up_proj`` ``grid_x`` dodging gfx1201's 2048-wave cliffs."""
        arch = self._resolve_arch(target)
        pad = 4 if arch is None else arch.coop_decode.coop_grid_pad_ctas
        return resolve_trellis_up_swiglu_grid_n(inter_size, num_pairs, pad_ctas=pad)

    def resolve_trellis_batched_grid_n(
        self,
        target: AcceleratorTarget,
        out_features: int,
        block_n: int,
        grid_tiles: int,
        num_warps: int,
    ) -> int:
        """Resolve batched multi-warp ``grid_x`` dodging gfx1201's 2048-wave cliffs."""
        arch = self._resolve_arch(target)
        pad = 4 if arch is None else arch.coop_decode.coop_grid_pad_ctas
        return resolve_trellis_batched_grid_n(
            out_features, block_n, grid_tiles, num_warps, pad_ctas=pad
        )

    def resolve_trellis_down_fused_coop_grid_n(
        self,
        target: AcceleratorTarget,
        out_features: int,
    ) -> int:
        """Resolve cooperative 4-warp x 4-row ``down_fused`` ``grid_x``."""
        arch = self._resolve_arch(target)
        pad = 4 if arch is None else arch.coop_decode.coop_grid_pad_ctas
        return resolve_trellis_down_fused_coop_grid_n(out_features, pad_ctas=pad)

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
        if arch is None:
            return None
        return _resolve_trellis_gluon_launch(
            arch, avg_m=avg_m, block_size=block_size, bucket_block_m=bucket_block_m
        )

    def plan_int8_prefill(self, inp: Int8PrefillInputs) -> Int8PrefillConfig:
        arch = self._resolve_arch(inp.target)
        if arch is None:
            return default_int8_prefill_config(
                chunk_rows=inp.chunk_rows,
                top_k=inp.top_k,
                num_slots=inp.num_slots,
                active_slots_hint=inp.active_slots_hint,
            )
        eff_slots = (
            min(inp.num_slots, inp.active_slots_hint)
            if inp.active_slots_hint > 0
            else inp.num_slots
        )
        avg_m = cdiv(inp.chunk_rows * inp.top_k, max(1, eff_slots))
        return match_int8_prefill_config(arch.int8_prefill, avg_m=avg_m)

    def plan_int8_moe(self, inp: Int8MoEPlanInputs) -> Int8MoEPlan:
        bytes_per_pair = prefill_bytes_per_pair(
            is_int8=True,
            hidden_size=inp.hidden_size,
            intermediate_size=inp.intermediate_size,
            gate_up_out=inp.gate_up_out,
            logical_elem_bytes=inp.logical_elem_bytes,
        )
        regime, chunk_rows = select_moe_execution_regime(inp.rows, inp.top_k, bytes_per_pair)
        arch = self._resolve_arch(inp.target)
        gemv_plan: Int8GemvPlan | None = None
        if arch is not None and inp.weights_aligned and regime != "prefill":
            gv = arch.int8_gemv
            eff_chunk = min(inp.rows, chunk_rows)
            num_pairs = eff_chunk * inp.top_k
            expected_slots = (
                min(inp.num_slots, inp.active_slots_hint)
                if inp.active_slots_hint > 0
                else inp.num_slots
            )
            use_unbatched = (regime != "batched") or (
                eff_chunk <= gv.unbatched_max_rows and num_pairs <= max(1, expected_slots)
            )
            eff_batched = not use_unbatched
            use_fused_down = (eff_chunk == 1) or (
                num_pairs * gv.fused_down_max_pair_ratio_denom <= max(1, expected_slots)
            )
            up = _select_int8_gemv_tile(
                arch,
                batched=eff_batched,
                chunk_rows=eff_chunk,
                logical_dtype_supported=inp.logical_dtype_supported,
                out_features=inp.gate_up_out,
                in_features=inp.hidden_size,
                is_down=False,
                use_fused_down=False,
            )
            dn = _select_int8_gemv_tile(
                arch,
                batched=eff_batched,
                chunk_rows=eff_chunk,
                logical_dtype_supported=inp.logical_dtype_supported,
                out_features=inp.hidden_size,
                in_features=inp.intermediate_size,
                is_down=True,
                use_fused_down=use_fused_down,
            )
            if up is not None and dn is not None:
                gemv_plan = Int8GemvPlan(
                    batched=eff_batched,
                    up_schedule=up,
                    down_schedule=dn,
                    use_fused_down=use_fused_down,
                )
        if gemv_plan is not None:
            return Int8MoEPlan(kind="gemv", chunk_rows=chunk_rows, gemv_plan=gemv_plan)
        prefill_chunk_rows = (
            chunk_rows
            if regime == "prefill"
            else select_prefill_chunk_rows(inp.rows, inp.top_k, bytes_per_pair)
        )
        return Int8MoEPlan(kind="prefill", chunk_rows=prefill_chunk_rows)

    def plan_trellis_moe(self, inp: TrellisMoEPlanInputs) -> TrellisMoEPlan:
        bytes_per_pair = prefill_bytes_per_pair(
            is_int8=True,
            hidden_size=inp.hidden_size,
            intermediate_size=inp.intermediate_size,
            gate_up_out=inp.gate_up_out,
            logical_elem_bytes=inp.logical_elem_bytes,
        )
        regime, chunk_rows = select_moe_execution_regime(inp.rows, inp.top_k, bytes_per_pair)
        expected_slots = (
            min(inp.num_slots, inp.active_slots_hint)
            if inp.active_slots_hint > 0
            else inp.num_slots
        )
        arch = self._resolve_arch(inp.target)
        decode_plan: TrellisDecodePlan | None = None
        if arch is not None and regime != "prefill" and inp.up_aligned and inp.down_aligned:
            eff_batched = regime == "batched"
            num_pairs = chunk_rows * inp.top_k
            up_spec = _select_trellis_gemv_launch(
                arch,
                batched=eff_batched,
                num_pairs=num_pairs,
                expected_slots=expected_slots,
                logical_dtype_supported=inp.logical_dtype_supported,
                out_features=inp.gate_up_out,
                in_features=inp.hidden_size,
                block_size=inp.up_block_size,
                chunk_rows=chunk_rows,
                is_down=False,
            )
            down_spec = _select_trellis_gemv_launch(
                arch,
                batched=eff_batched,
                num_pairs=num_pairs,
                expected_slots=expected_slots,
                logical_dtype_supported=inp.logical_dtype_supported,
                out_features=inp.hidden_size,
                in_features=inp.intermediate_size,
                block_size=inp.down_block_size,
                chunk_rows=chunk_rows,
                is_down=True,
            )
            if up_spec is not None and down_spec is not None:
                use_fused_down = not eff_batched
                use_fused_up_swiglu = (
                    (not eff_batched)
                    and inp.up_qdata_align8
                    and _use_trellis_up_swiglu(
                        activation_fn=inp.activation_fn,
                        gate_up_out=inp.gate_up_out,
                        intermediate_size=inp.intermediate_size,
                        block_size=inp.up_block_size,
                        hidden_size=inp.hidden_size,
                    )
                )
                cd = arch.coop_decode
                down_bpr = inp.intermediate_size // inp.down_block_size
                use_coop = (
                    down_spec.num_warps == 1
                    and inp.down_block_size == 256
                    and inp.top_k >= cd.fused_down_coop_min_top_k
                    and 1 <= down_bpr <= cd.fused_down_coop_max_bpr
                )
                fused_up_spec = AmdTrellisUpSwigluLaunch(coop_grid_pad_ctas=cd.coop_grid_pad_ctas)
                fused_down_spec = AmdTrellisDownFusedLaunch(
                    num_warps=down_spec.num_warps,
                    unroll_k=down_spec.unroll_k,
                    use_coop=use_coop,
                    coop_grid_pad_ctas=cd.coop_grid_pad_ctas,
                )
                up_n_tiles = (
                    cdiv(inp.intermediate_size, FUSED_UP_SWIGLU_WARPS) * FUSED_UP_SWIGLU_WARPS
                    if use_fused_up_swiglu
                    else cdiv(inp.gate_up_out, up_spec.block_n)
                )
                bucket_block_m = (
                    max(up_spec.block_m, down_spec.block_m) if eff_batched else BATCH_BLOCK_M
                )
                decode_plan = TrellisDecodePlan(
                    batched=eff_batched,
                    bucket_block_m=bucket_block_m,
                    use_fused_up_swiglu=use_fused_up_swiglu,
                    use_fused_down=use_fused_down,
                    up_n_tiles=up_n_tiles,
                    down_cta_n=down_spec.block_n,
                    launch_up=partial(launch_trellis_proj, spec=up_spec),
                    launch_down=partial(launch_trellis_proj, spec=down_spec),
                    launch_fused_up=(
                        partial(launch_trellis_up_swiglu, spec=fused_up_spec)
                        if use_fused_up_swiglu
                        else None
                    ),
                    launch_fused_down=(
                        partial(launch_trellis_down_fused, spec=fused_down_spec)
                        if use_fused_down
                        else None
                    ),
                    up_spec=up_spec,
                    down_spec=down_spec,
                    use_pdl=False,
                    fused_down_spec=fused_down_spec if use_fused_down else None,
                )
        if decode_plan is not None:
            return TrellisMoEPlan(
                kind="w8a8_decode", chunk_rows=chunk_rows, decode_plan=decode_plan
            )
        prefill_chunk_rows = (
            chunk_rows
            if regime == "prefill"
            else select_prefill_chunk_rows(inp.rows, inp.top_k, bytes_per_pair)
        )
        return TrellisMoEPlan(kind="prefill", chunk_rows=prefill_chunk_rows)

    def plan_trellis_gluon_prefill(
        self, inp: TrellisGluonPrefillInputs
    ) -> TrellisGluonPrefillPlan | None:
        arch = self._resolve_arch(inp.target)
        if arch is None:
            return None
        num_pairs = inp.chunk_rows * inp.top_k
        eff_slots = (
            min(inp.num_slots, inp.active_slots_hint)
            if inp.active_slots_hint > 0
            else inp.num_slots
        )
        avg_m = cdiv(num_pairs, max(1, eff_slots))

        def _select_proj(
            out_features: int,
            in_features: int,
            block_size: int,
            *,
            eligible: bool,
            bucket_block_m: int | None = None,
        ) -> TrellisGluonProjPlan | None:
            if (
                not eligible
                or block_size not in TRELLIS_GLUON_BLOCK_SIZES
                or out_features <= 0
                or in_features <= 0
                or in_features % block_size != 0
                or inp.num_slots <= 0
                or inp.chunk_rows <= 0
                or inp.top_k <= 0
                or num_pairs * in_features >= 2**31
                or num_pairs * out_features >= 2**31
            ):
                return None
            blocks_per_row = in_features // block_size
            _, max_stored = stored_bytes_bounds(block_size)
            if (
                out_features * max_stored >= 2**31
                or out_features * blocks_per_row * max_stored >= 2**33
            ):
                return None
            spec = _resolve_trellis_gluon_launch(
                arch, avg_m=avg_m, block_size=block_size, bucket_block_m=bucket_block_m
            )
            if spec is None:
                return None
            return TrellisGluonProjPlan(
                block_m=spec.block_m,
                block_n=spec.block_n,
                launch=partial(launch_trellis_gluon, spec=spec),
                spec=spec,
            )

        up_proj = _select_proj(
            inp.gate_up_out, inp.hidden_size, inp.up_block_size, eligible=inp.up_eligible
        )
        dn_proj = _select_proj(
            inp.hidden_size, inp.intermediate_size, inp.down_block_size, eligible=inp.down_eligible
        )
        if up_proj is not None and dn_proj is not None:
            if up_proj.block_m != dn_proj.block_m:
                dn_proj = _select_proj(
                    inp.hidden_size,
                    inp.intermediate_size,
                    inp.down_block_size,
                    eligible=inp.down_eligible,
                    bucket_block_m=up_proj.block_m,
                )
            if dn_proj is not None:
                return TrellisGluonPrefillPlan(
                    bucket_block_m=up_proj.block_m,
                    up_plan=up_proj,
                    down_plan=dn_proj,
                )
        return TrellisGluonPrefillPlan(
            bucket_block_m=inp.fallback_block_m,
            up_plan=_select_proj(
                inp.gate_up_out,
                inp.hidden_size,
                inp.up_block_size,
                eligible=up_proj is not None,
                bucket_block_m=inp.fallback_block_m,
            ),
            down_plan=_select_proj(
                inp.hidden_size,
                inp.intermediate_size,
                inp.down_block_size,
                eligible=dn_proj is not None,
                bucket_block_m=inp.fallback_block_m,
            ),
        )

    def plan_trellis_decode_compile(
        self, inp: MoECompileInputs, decode_plan: TrellisDecodePlan
    ) -> tuple[MoECompileCandidate, ...]:
        arch = self._resolve_arch(inp.target)
        pad_ctas = 4 if arch is None else arch.coop_decode.coop_grid_pad_ctas
        up_spec = decode_plan.up_spec
        down_spec = decode_plan.down_spec
        assert isinstance(up_spec, AmdTrellisGemvLaunch)
        assert isinstance(down_spec, AmdTrellisGemvLaunch)
        candidates: list[MoECompileCandidate] = []
        if decode_plan.use_fused_up_swiglu and (not inp.is_splitk):
            fused_up_spec = AmdTrellisUpSwigluLaunch(coop_grid_pad_ctas=pad_ctas)
            candidates.append(
                MoECompileCandidate(
                    "trellis_int8_gemv_up_swiglu",
                    partial(compile_trellis_up_swiglu, spec=fused_up_spec, inp=inp),
                    fused_up_spec,
                )
            )
        else:
            candidates.append(
                MoECompileCandidate(
                    "trellis_int8_gemv_up",
                    partial(compile_trellis_gemv, spec=up_spec, inp=inp),
                    up_spec,
                )
            )
        if decode_plan.use_fused_down and (not inp.is_splitk):
            blocks_per_row = inp.intermediate_size // inp.block_size
            use_coop = self.use_trellis_down_fused_coop(
                inp.target,
                top_k=inp.top_k,
                block_size=inp.block_size,
                blocks_per_row=blocks_per_row,
            )
            fused_down_spec = AmdTrellisDownFusedLaunch(
                num_warps=down_spec.num_warps,
                unroll_k=down_spec.unroll_k,
                use_coop=use_coop,
                coop_grid_pad_ctas=pad_ctas,
            )
            candidates.append(
                MoECompileCandidate(
                    "trellis_int8_gemv_down_fused",
                    partial(compile_trellis_down_fused, spec=fused_down_spec, inp=inp),
                    fused_down_spec,
                )
            )
        else:
            candidates.append(
                MoECompileCandidate(
                    "trellis_int8_gemv_down",
                    partial(compile_trellis_gemv, spec=down_spec, inp=inp),
                    down_spec,
                )
            )
        return tuple(candidates)

    def plan_trellis_gluon_compile(
        self,
        inp: MoECompileInputs,
        gluon_plan: TrellisGluonPrefillPlan,
        *,
        chunk_rows: int,
    ) -> tuple[MoECompileCandidate, ...]:
        expected_tiles = expected_bucket_tiles(
            chunk_rows * inp.top_k,
            inp.num_slots,
            inp.active_slots_hint,
            block_m=gluon_plan.bucket_block_m,
            batched=True,
        )
        candidates: list[MoECompileCandidate] = []
        if gluon_plan.up_plan is not None:
            up_spec = gluon_plan.up_plan.spec
            assert isinstance(up_spec, AmdTrellisGluonLaunch)
            up_tiles = expected_tiles * cdiv(inp.gate_up_out, up_spec.block_n)
            up_seeded = replace(
                up_spec,
                accumulator_seed=self.int8_accumulator_seed(inp.target, inp.hidden_size, up_tiles),
            )
            candidates.append(
                MoECompileCandidate(
                    "trellis_gluon_w8a8_up",
                    partial(compile_trellis_gluon, spec=up_seeded, gather_free=True),
                    up_seeded,
                )
            )
        if gluon_plan.down_plan is not None:
            dn_spec = gluon_plan.down_plan.spec
            assert isinstance(dn_spec, AmdTrellisGluonLaunch)
            dn_tiles = expected_tiles * cdiv(inp.hidden_size, dn_spec.block_n)
            dn_seeded = replace(
                dn_spec,
                accumulator_seed=self.int8_accumulator_seed(
                    inp.target, inp.intermediate_size, dn_tiles
                ),
            )
            candidates.append(
                MoECompileCandidate(
                    "trellis_gluon_w8a8_down",
                    partial(compile_trellis_gluon, spec=dn_seeded, gather_free=False),
                    dn_seeded,
                )
            )
        return tuple(candidates)


def make_backend(arch: AmdArchTuning | None = None) -> AmdMoEBackend:
    """Build an AMD RDNA4 MoE backend, resolving tuning per-target or pinned to ``arch``."""
    return AmdMoEBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "AmdMoEBackend",
    "make_backend",
]
