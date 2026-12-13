"""NVIDIA SM80+ 1-shot planner backend bridging ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from functools import partial

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights.trellis._layout import stored_bytes_bounds

from .._tuning import EpilogueConfig, Int8PrefillConfig, match_int8_prefill_config
from ..contracts import (
    BATCH_BLOCK_M,
    BATCH_MAX_ROWS,
    BUCKET_MAX_PAIRS,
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
    prefill_bytes_per_pair,
    select_moe_execution_regime,
    select_prefill_chunk_rows,
)
from .kernels import FUSED_DOWN_ROWS_PER_WARP, FUSED_DOWN_WARPS_K, FUSED_UP_SWIGLU_WARPS
from .launch import (
    NvidiaTrellisDownFusedLaunch,
    NvidiaTrellisGemvLaunch,
    NvidiaTrellisGluonLaunch,
    NvidiaTrellisUpSwigluLaunch,
    compile_trellis_down_fused,
    compile_trellis_gemv,
    compile_trellis_gluon,
    compile_trellis_up_swiglu,
    launch_trellis_down_fused,
    launch_trellis_gluon,
    launch_trellis_proj,
    launch_trellis_up_swiglu,
)
from .tuning import (
    NvidiaArchTuning,
    match_trellis_gemv_config,
    match_trellis_gluon_config,
    resolve_arch_tuning,
)

_W8A8_GEMV_BLOCK_SIZES = (64, 128, 256)
_W8A8_GEMV_BLOCK_K = 128
_DEFAULT_EPILOGUE = EpilogueConfig(
    weighted_reduce_prefill_warps=4,
    activate_prefill_narrow_warps=4,
    trellis_prefill_scratch_bytes=TRELLIS_SCRATCH_BYTES,
)


def _resolve_fused_down_plan(
    *,
    top_k: int,
    block_size: int,
    fused_maxnreg: int | None,
) -> tuple[bool, int, int | None]:
    if top_k < 2:
        return True, 0, fused_maxnreg
    rem = top_k % FUSED_DOWN_WARPS_K
    if block_size == 64:
        if top_k == 2:
            return False, 2, None
        return True, 0, None
    if rem in (1, 2):
        has_full = top_k >= FUSED_DOWN_WARPS_K
        return has_full, rem, fused_maxnreg if has_full else None
    return True, 0, fused_maxnreg


def _select_int8_gemv_tile(
    arch: NvidiaArchTuning,
    *,
    regime: str,
    rows: int,
    chunk_rows: int,
    top_k: int,
    expected_slots: int,
    logical_dtype_supported: bool,
    out_features: int,
    in_features: int,
) -> Int8GemvTilePlan | None:
    if (
        not logical_dtype_supported
        or out_features <= 0
        or in_features <= 0
        or in_features % 4 != 0
        or rows <= 0
        or chunk_rows <= 0
        or top_k <= 0
    ):
        return None
    gv = arch.int8_gemv
    if regime == "m1":
        return Int8GemvTilePlan(block_m=1, warps_n=gv.m1_warps_n)
    if regime == "prefill" and chunk_rows != rows:
        return None
    num_pairs = chunk_rows * top_k
    if num_pairs > BUCKET_MAX_PAIRS:
        return None
    if cdiv(num_pairs, max(1, expected_slots)) > gv.batched_max_avg_m:
        return None
    return Int8GemvTilePlan(block_m=gv.batched_block_m, warps_n=gv.batched_warps_n)


def _use_trellis_batched_decode(
    *,
    rows: int,
    top_k: int,
    expected_slots: int,
    up_block_size: int,
    down_block_size: int,
) -> bool:
    num_pairs = rows * top_k
    if rows <= 1 or num_pairs > BUCKET_MAX_PAIRS:
        return False
    slots = max(1, expected_slots)
    if rows <= BATCH_MAX_ROWS:
        if (
            up_block_size in _W8A8_GEMV_BLOCK_SIZES
            and down_block_size in _W8A8_GEMV_BLOCK_SIZES
            and num_pairs <= slots * TRELLIS_GLUON_W8A8_MAX_AVG_M
        ):
            return num_pairs <= 2 * slots
        return True
    return num_pairs <= slots


def _select_trellis_gemv_launch(
    arch: NvidiaArchTuning,
    *,
    batched: bool,
    num_pairs: int,
    expected_slots: int,
    logical_dtype_supported: bool,
    out_features: int,
    in_features: int,
    block_size: int,
    rows: int | None = None,
    is_down: bool = False,
) -> NvidiaTrellisGemvLaunch | None:
    if (
        not logical_dtype_supported
        or out_features <= 0
        or in_features <= 0
        or block_size not in _W8A8_GEMV_BLOCK_SIZES
        or in_features % block_size != 0
    ):
        return None
    blocks_per_row = in_features // block_size
    _, max_width = stored_bytes_bounds(block_size)
    if out_features * max_width >= 2**31 or out_features * blocks_per_row * max_width >= 2**33:
        return None

    cfg = match_trellis_gemv_config(
        arch.trellis_gemv,
        batched=batched,
        is_down=is_down,
        block_size=block_size,
    )
    fused_up_maxnreg: int | None = None
    fused_down_has_full = True
    fused_down_tail_mode = 0
    fused_down_maxnreg: int | None = None
    if not batched:
        block_m = 1
        if is_down:
            fused_down_has_full, fused_down_tail_mode, fused_down_maxnreg = (
                _resolve_fused_down_plan(
                    top_k=num_pairs,
                    block_size=block_size,
                    fused_maxnreg=cfg.fused_maxnreg,
                )
            )
        else:
            fused_up_maxnreg = cfg.fused_maxnreg
    else:
        use_sparse_bm2 = (
            rows <= TRELLIS_GEMV_SPARSE_BLOCK_M
            if rows is not None
            else num_pairs <= max(1, expected_slots)
        )
        block_m = TRELLIS_GEMV_SPARSE_BLOCK_M if use_sparse_bm2 else TRELLIS_GEMV_BATCH_BLOCK_M

    return NvidiaTrellisGemvLaunch(
        block_m=block_m,
        block_k=_W8A8_GEMV_BLOCK_K,
        num_warps=cfg.num_warps,
        rows_per_warp=cfg.rows_per_warp,
        maxnreg=cfg.maxnreg,
        fused_up_maxnreg=fused_up_maxnreg,
        fused_down_maxnreg=fused_down_maxnreg,
        fused_down_has_full=fused_down_has_full,
        fused_down_tail_mode=fused_down_tail_mode,
        is_down=is_down,
        batched=batched,
        use_pdl=arch.use_pdl,
    )


def _resolve_trellis_gluon_launch(
    arch: NvidiaArchTuning,
    *,
    avg_m: int,
    block_size: int,
    bucket_block_m: int | None = None,
) -> NvidiaTrellisGluonLaunch | None:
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
    return NvidiaTrellisGluonLaunch(
        block_m=cfg.block_m,
        block_n=cfg.block_n,
        block_k=128 if block_size in (128, 256) else 64,
        warps_m=cfg.warps_m,
        warps_n=cfg.warps_n,
        block_size=block_size,
        maxnreg=cfg.maxnreg,
    )


class NvidiaMoEBackend:
    """1-shot planner backend for NVIDIA SM80+ MoE FFN operators."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    @property
    def is_amd_hip(self) -> bool:
        return False

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        return self._arch if self._arch is not None else resolve_arch_tuning(target)

    def use_pdl(self, target: AcceleratorTarget) -> bool:
        arch = self._resolve_arch(target)
        return False if arch is None else arch.use_pdl

    def lds_only_fences(self, target: AcceleratorTarget) -> bool:
        del target
        return False

    def epilogue_config(self, target: AcceleratorTarget) -> EpilogueConfig:
        arch = self._resolve_arch(target)
        return _DEFAULT_EPILOGUE if arch is None else arch.epilogue

    def int8_accumulator_seed(
        self, target: AcceleratorTarget, reduction_width: int, output_tiles: int
    ) -> int:
        del target, reduction_width, output_tiles
        return 0

    def trellis_qdata_alignment(self, block_size: int) -> tuple[int, int, bool]:
        if block_size == 256:
            return 8, 8, True
        return 4, 4, False

    def use_trellis_w8a8_batched_decode(
        self,
        *,
        rows: int,
        top_k: int,
        expected_slots: int,
        up_block_size: int,
        down_block_size: int,
    ) -> bool:
        """Return True when NVIDIA Trellis should use bucketed W8A8 GEMV over Gluon prefill."""
        return _use_trellis_batched_decode(
            rows=rows,
            top_k=top_k,
            expected_slots=expected_slots,
            up_block_size=up_block_size,
            down_block_size=down_block_size,
        )

    def select_trellis_w8a8_gemv_launch(
        self,
        target: AcceleratorTarget,
        *,
        batched: bool,
        num_pairs: int,
        expected_slots: int,
        out_features: int,
        in_features: int,
        block_size: int,
        rows: int | None = None,
        is_down: bool = False,
        logical_dtype_supported: bool = True,
    ) -> NvidiaTrellisGemvLaunch | None:
        """Select NVIDIA zero-SMEM Gluon ``dp4a`` W8A8 MoE GEMV launch spec when eligible."""
        arch = self._resolve_arch(target)
        if arch is None:
            return None
        return _select_trellis_gemv_launch(
            arch,
            batched=batched,
            num_pairs=num_pairs,
            expected_slots=expected_slots,
            logical_dtype_supported=logical_dtype_supported,
            out_features=out_features,
            in_features=in_features,
            block_size=block_size,
            rows=rows,
            is_down=is_down,
        )

    def resolve_trellis_gluon_launch(
        self,
        target: AcceleratorTarget,
        *,
        avg_m: int,
        block_size: int,
        bucket_block_m: int | None = None,
    ) -> NvidiaTrellisGluonLaunch | None:
        """Resolve NVIDIA Gluon SMEM W8A8 grouped prefill launch spec for ``(avg_m, bs)``."""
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
        if arch is not None and inp.weights_aligned:
            expected_slots = (
                min(inp.num_slots, inp.active_slots_hint)
                if inp.active_slots_hint > 0
                else inp.num_slots
            )
            eff_chunk = min(inp.rows, chunk_rows)
            up = _select_int8_gemv_tile(
                arch,
                regime=regime,
                rows=inp.rows,
                chunk_rows=eff_chunk,
                top_k=inp.top_k,
                expected_slots=expected_slots,
                logical_dtype_supported=inp.logical_dtype_supported,
                out_features=inp.gate_up_out,
                in_features=inp.hidden_size,
            )
            dn = _select_int8_gemv_tile(
                arch,
                regime=regime,
                rows=inp.rows,
                chunk_rows=eff_chunk,
                top_k=inp.top_k,
                expected_slots=expected_slots,
                logical_dtype_supported=inp.logical_dtype_supported,
                out_features=inp.hidden_size,
                in_features=inp.intermediate_size,
            )
            if up is not None and dn is not None:
                gemv_plan = Int8GemvPlan(
                    batched=(regime != "m1"),
                    up_schedule=up,
                    down_schedule=dn,
                    use_fused_down=(regime == "m1"),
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
        if arch is not None and inp.up_aligned and inp.down_aligned:
            use_w8a8_decode = regime == "m1" or (
                chunk_rows == inp.rows
                and _use_trellis_batched_decode(
                    rows=inp.rows,
                    top_k=inp.top_k,
                    expected_slots=expected_slots,
                    up_block_size=inp.up_block_size,
                    down_block_size=inp.down_block_size,
                )
            )
            if use_w8a8_decode:
                batched = regime != "m1"
                num_pairs = chunk_rows * inp.top_k
                up_spec = _select_trellis_gemv_launch(
                    arch,
                    batched=batched,
                    num_pairs=num_pairs,
                    expected_slots=expected_slots,
                    logical_dtype_supported=inp.logical_dtype_supported,
                    out_features=inp.gate_up_out,
                    in_features=inp.hidden_size,
                    block_size=inp.up_block_size,
                    rows=chunk_rows,
                    is_down=False,
                )
                down_spec = _select_trellis_gemv_launch(
                    arch,
                    batched=batched,
                    num_pairs=num_pairs,
                    expected_slots=expected_slots,
                    logical_dtype_supported=inp.logical_dtype_supported,
                    out_features=inp.hidden_size,
                    in_features=inp.intermediate_size,
                    block_size=inp.down_block_size,
                    rows=chunk_rows,
                    is_down=True,
                )
                if up_spec is not None and down_spec is not None:
                    use_fused_down = (regime == "m1") and (inp.top_k >= 2)
                    use_fused_up_swiglu = (
                        (regime == "m1")
                        and (inp.activation_fn == "swiglu")
                        and (inp.gate_up_out == 2 * inp.intermediate_size)
                    )
                    fused_up_spec = NvidiaTrellisUpSwigluLaunch(
                        maxnreg=up_spec.fused_up_maxnreg,
                        use_pdl=arch.use_pdl,
                    )
                    fused_down_spec = NvidiaTrellisDownFusedLaunch(
                        maxnreg=down_spec.fused_down_maxnreg,
                        has_full=down_spec.fused_down_has_full,
                        tail_mode=down_spec.fused_down_tail_mode,
                        use_pdl=arch.use_pdl,
                    )
                    up_n_tiles = (
                        cdiv(inp.intermediate_size, FUSED_UP_SWIGLU_WARPS) * FUSED_UP_SWIGLU_WARPS
                        if use_fused_up_swiglu
                        else cdiv(inp.gate_up_out, up_spec.block_n)
                    )
                    down_cta_n = FUSED_DOWN_ROWS_PER_WARP if use_fused_down else down_spec.block_n
                    bucket_block_m = (
                        max(up_spec.block_m, down_spec.block_m) if batched else BATCH_BLOCK_M
                    )
                    decode_plan = TrellisDecodePlan(
                        batched=batched,
                        bucket_block_m=bucket_block_m,
                        use_fused_up_swiglu=use_fused_up_swiglu,
                        use_fused_down=use_fused_down,
                        up_n_tiles=up_n_tiles,
                        down_cta_n=down_cta_n,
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
                        use_pdl=arch.use_pdl,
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
        up_spec = decode_plan.up_spec
        down_spec = decode_plan.down_spec
        assert isinstance(up_spec, NvidiaTrellisGemvLaunch)
        assert isinstance(down_spec, NvidiaTrellisGemvLaunch)
        candidates: list[MoECompileCandidate] = []
        if decode_plan.use_fused_up_swiglu and (not inp.is_splitk):
            fused_up_spec = NvidiaTrellisUpSwigluLaunch(
                maxnreg=up_spec.fused_up_maxnreg,
                use_pdl=up_spec.use_pdl,
            )
            candidates.append(
                MoECompileCandidate(
                    "trellis_w8a8_gemv_up_swiglu",
                    partial(compile_trellis_up_swiglu, spec=fused_up_spec, inp=inp),
                    fused_up_spec,
                )
            )
        else:
            candidates.append(
                MoECompileCandidate(
                    "trellis_w8a8_gemv_up",
                    partial(compile_trellis_gemv, spec=up_spec, inp=inp),
                    up_spec,
                )
            )
        if decode_plan.use_fused_down and (not inp.is_splitk):
            fused_down_spec = NvidiaTrellisDownFusedLaunch(
                maxnreg=down_spec.fused_down_maxnreg,
                has_full=down_spec.fused_down_has_full,
                tail_mode=down_spec.fused_down_tail_mode,
                use_pdl=down_spec.use_pdl,
            )
            candidates.append(
                MoECompileCandidate(
                    "trellis_w8a8_gemv_down_fused",
                    partial(compile_trellis_down_fused, spec=fused_down_spec, inp=inp),
                    fused_down_spec,
                )
            )
        else:
            candidates.append(
                MoECompileCandidate(
                    "trellis_w8a8_gemv_down",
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
        del inp, chunk_rows
        candidates: list[MoECompileCandidate] = []
        if gluon_plan.up_plan is not None:
            up_spec = gluon_plan.up_plan.spec
            assert isinstance(up_spec, NvidiaTrellisGluonLaunch)
            candidates.append(
                MoECompileCandidate(
                    "trellis_gluon_w8a8_up",
                    partial(compile_trellis_gluon, spec=up_spec, gather_free=True),
                    up_spec,
                )
            )
        if gluon_plan.down_plan is not None:
            dn_spec = gluon_plan.down_plan.spec
            assert isinstance(dn_spec, NvidiaTrellisGluonLaunch)
            candidates.append(
                MoECompileCandidate(
                    "trellis_gluon_w8a8_down",
                    partial(compile_trellis_gluon, spec=dn_spec, gather_free=False),
                    dn_spec,
                )
            )
        return tuple(candidates)


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaMoEBackend:
    """Build an NVIDIA MoE backend, either resolving tuning per-target or pinned to ``arch``."""
    return NvidiaMoEBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "NvidiaMoEBackend",
    "make_backend",
]
