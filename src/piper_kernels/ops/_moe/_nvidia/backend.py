"""NVIDIA SM80+ 1-shot planner backend bridging ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from functools import partial

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights.trellis._layout import stored_bytes_bounds

from .._planning import (
    resolve_epilogue_plan,
    resolve_int8_gemv_routing,
    resolve_int8_gemv_rows_per_warp,
    resolve_int8_prefill_plan,
)
from ..contracts import (
    BATCH_BLOCK_M,
    BATCH_MAX_ROWS,
    BUCKET_MAX_PAIRS,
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
    plan_paired_trellis_gluon_prefill,
    plan_paired_trellis_gluon_specs,
    resolve_quantized_moe_regime,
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
_DEFAULT_EPILOGUE = EpiloguePlan(4, 4)

type _NvDecodeSpecs = tuple[
    bool,
    NvidiaTrellisGemvLaunch,
    NvidiaTrellisGemvLaunch,
    NvidiaTrellisUpSwigluLaunch | None,
    NvidiaTrellisDownFusedLaunch | None,
]


def _resolve_fused_down_plan(
    *, top_k: int, block_size: int, fused_maxnreg: int | None
) -> tuple[bool, int, int | None]:
    if top_k < 2:
        return True, 0, fused_maxnreg
    if block_size == 64:
        return (False, 2, None) if top_k == 2 else (True, 0, None)
    rem = top_k % FUSED_DOWN_WARPS_K
    if rem in (1, 2):
        has_full = top_k >= FUSED_DOWN_WARPS_K
        return has_full, rem, fused_maxnreg if has_full else None
    return True, 0, fused_maxnreg


def _select_int8_gemv_tile(  # noqa: PLR0913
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
    eff_batched: bool,
    is_down: bool,
    use_fused_down: bool,
) -> Int8GemvTilePlan | None:
    if (
        not logical_dtype_supported
        or min(out_features, in_features, rows, chunk_rows, top_k) <= 0
        or in_features % 4 != 0
    ):
        return None
    gv = arch.int8_gemv
    if regime == "m1":
        rpw = resolve_int8_gemv_rows_per_warp(
            is_down=is_down,
            use_fused_down=use_fused_down,
            out_features=out_features,
            warps_n=gv.m1_warps_n,
            fused_down_rows_per_warp=gv.fused_down_rows_per_warp,
        )
        return Int8GemvTilePlan(1, gv.m1_warps_n, rpw)
    if regime == "prefill" and chunk_rows != rows:
        return None
    num_pairs = chunk_rows * top_k
    if (
        num_pairs > BUCKET_MAX_PAIRS
        or cdiv(num_pairs, max(1, expected_slots)) > gv.batched_max_avg_m
    ):
        return None
    warps_n = gv.batched_warps_n if eff_batched else gv.m1_warps_n
    rpw = resolve_int8_gemv_rows_per_warp(
        is_down=is_down,
        use_fused_down=use_fused_down,
        out_features=out_features,
        warps_n=warps_n,
        fused_down_rows_per_warp=gv.fused_down_rows_per_warp,
    )
    return Int8GemvTilePlan(gv.batched_block_m if eff_batched else 1, warps_n, rpw)


def _use_trellis_batched_decode(
    *, rows: int, top_k: int, expected_slots: int, up_block_size: int, down_block_size: int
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
    if (
        rows <= 32
        and up_block_size in _W8A8_GEMV_BLOCK_SIZES
        and down_block_size in _W8A8_GEMV_BLOCK_SIZES
    ):
        return num_pairs <= 2 * slots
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
    _, max_w = stored_bytes_bounds(block_size)
    if out_features * max_w >= 2**31 or out_features * (in_features // block_size) * max_w >= 2**33:
        return None

    cfg = match_trellis_gemv_config(
        arch.trellis_gemv, batched=batched, is_down=is_down, block_size=block_size
    )
    fused_up_reg: int | None = None
    has_full, tail_mode, fused_dn_reg = True, 0, None
    if not batched:
        bm = 1
        if is_down:
            has_full, tail_mode, fused_dn_reg = _resolve_fused_down_plan(
                top_k=num_pairs, block_size=block_size, fused_maxnreg=cfg.fused_maxnreg
            )
        else:
            fused_up_reg = cfg.fused_maxnreg
    else:
        sparse_bm2 = (
            rows <= TRELLIS_GEMV_SPARSE_BLOCK_M
            if rows is not None
            else num_pairs <= max(1, expected_slots)
        )
        bm = TRELLIS_GEMV_SPARSE_BLOCK_M if sparse_bm2 else TRELLIS_GEMV_BATCH_BLOCK_M
    return NvidiaTrellisGemvLaunch(
        block_m=bm,
        block_k=_W8A8_GEMV_BLOCK_K,
        num_warps=cfg.num_warps,
        rows_per_warp=cfg.rows_per_warp,
        maxnreg=cfg.maxnreg,
        fused_up_maxnreg=fused_up_reg,
        fused_down_maxnreg=fused_dn_reg,
        fused_down_has_full=has_full,
        fused_down_tail_mode=tail_mode,
        is_down=is_down,
        batched=batched,
        use_pdl=arch.use_pdl,
    )


def _resolve_trellis_decode_specs(
    arch: NvidiaArchTuning | None,
    inp: TrellisMoEPlanInputs,
    *,
    regime: str,
    chunk_rows: int,
    expected_slots: int,
) -> _NvDecodeSpecs | None:
    if arch is None or not (inp.up_aligned and inp.down_aligned):
        return None
    use_w8a8 = regime == "m1" or (
        chunk_rows == inp.rows
        and _use_trellis_batched_decode(
            rows=inp.rows,
            top_k=inp.top_k,
            expected_slots=expected_slots,
            up_block_size=inp.up_block_size,
            down_block_size=inp.down_block_size,
        )
    )
    if not use_w8a8:
        return None
    batched = regime != "m1"
    num_pairs = chunk_rows * inp.top_k

    def _sel(out_f: int, in_f: int, bs: int, is_down: bool) -> NvidiaTrellisGemvLaunch | None:
        return _select_trellis_gemv_launch(
            arch,
            batched=batched,
            num_pairs=num_pairs,
            expected_slots=expected_slots,
            logical_dtype_supported=inp.logical_dtype_supported,
            out_features=out_f,
            in_features=in_f,
            block_size=bs,
            rows=chunk_rows,
            is_down=is_down,
        )

    up_spec = _sel(inp.gate_up_out, inp.hidden_size, inp.up_block_size, False)
    dn_spec = _sel(inp.hidden_size, inp.intermediate_size, inp.down_block_size, True)
    if up_spec is None or dn_spec is None:
        return None
    use_fused_up = (
        regime == "m1"
        and inp.activation_fn == "swiglu"
        and inp.gate_up_out == 2 * inp.intermediate_size
    )
    fused_up = (
        NvidiaTrellisUpSwigluLaunch(up_spec.fused_up_maxnreg, arch.use_pdl)
        if use_fused_up
        else None
    )
    fused_dn = (
        NvidiaTrellisDownFusedLaunch(
            dn_spec.fused_down_maxnreg,
            dn_spec.fused_down_has_full,
            dn_spec.fused_down_tail_mode,
            arch.use_pdl,
        )
        if regime == "m1" and inp.top_k >= 2
        else None
    )
    return batched, up_spec, dn_spec, fused_up, fused_dn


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
        arch.trellis_gluon, avg_m=avg_m, block_size=block_size, bucket_block_m=bucket_block_m
    )
    if cfg is None:
        return None
    return NvidiaTrellisGluonLaunch(
        cfg.block_m,
        cfg.block_n,
        128 if block_size in (128, 256) else 64,
        cfg.warps_m,
        cfg.warps_n,
        block_size,
        cfg.maxnreg,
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
        del target, reduction_width, output_tiles
        return 0

    def trellis_qdata_alignment(self, block_size: int) -> tuple[int, int, bool]:
        return (8, 8, True) if block_size == 256 else (4, 4, False)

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
        if arch is not None and inp.weights_aligned:
            gv = arch.int8_gemv
            eff_chunk = min(inp.rows, chunk_rows)
            eff_batched, use_fused_down = resolve_int8_gemv_routing(
                is_batched_regime=regime != "m1",
                eff_chunk=eff_chunk,
                top_k=inp.top_k,
                expected_slots=expected_slots,
                unbatched_max_rows=gv.unbatched_max_rows,
                fused_down_max_pair_ratio_denom=gv.fused_down_max_pair_ratio_denom,
            )

            def _tile(out_f: int, in_f: int, is_down: bool) -> Int8GemvTilePlan | None:
                return _select_int8_gemv_tile(
                    arch,
                    regime=regime,
                    rows=inp.rows,
                    chunk_rows=eff_chunk,
                    top_k=inp.top_k,
                    expected_slots=expected_slots,
                    logical_dtype_supported=inp.logical_dtype_supported,
                    out_features=out_f,
                    in_features=in_f,
                    eff_batched=eff_batched,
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

    def _decode_specs(self, inp: TrellisMoEPlanInputs) -> tuple[int, int, _NvDecodeSpecs | None]:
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
        up_n_tiles = (
            cdiv(inp.intermediate_size, FUSED_UP_SWIGLU_WARPS) * FUSED_UP_SWIGLU_WARPS
            if fused_up is not None
            else cdiv(inp.gate_up_out, up_spec.block_n)
        )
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
                down_cta_n=FUSED_DOWN_ROWS_PER_WARP if fused_dn is not None else dn_spec.block_n,
                launch_up=partial(launch_trellis_proj, spec=up_spec),
                launch_down=partial(launch_trellis_proj, spec=dn_spec),
                launch_fused_up=(
                    None if fused_up is None else partial(launch_trellis_up_swiglu, spec=fused_up)
                ),
                launch_fused_down=(
                    None if fused_dn is None else partial(launch_trellis_down_fused, spec=fused_dn)
                ),
                use_pdl=up_spec.use_pdl,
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
                "trellis_w8a8_gemv_up_swiglu",
                partial(compile_trellis_up_swiglu, spec=fused_up, inp=inp),
            )
            if fused_up is not None and not inp.is_splitk
            else MoECompileCandidate(
                "trellis_w8a8_gemv_up", partial(compile_trellis_gemv, spec=up_spec, inp=inp)
            )
        )
        dn_cand = (
            MoECompileCandidate(
                "trellis_w8a8_gemv_down_fused",
                partial(compile_trellis_down_fused, spec=fused_dn, inp=inp),
            )
            if fused_dn is not None and not inp.is_splitk
            else MoECompileCandidate(
                "trellis_w8a8_gemv_down", partial(compile_trellis_gemv, spec=dn_spec, inp=inp)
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
        _, up_spec, dn_spec = plan_paired_trellis_gluon_specs(
            inp.to_trellis_gluon_inputs(chunk_rows, fallback_block_m=fb),
            lambda avg_m, bs, bm: _resolve_trellis_gluon_launch(
                arch, avg_m=avg_m, block_size=bs, bucket_block_m=bm
            ),
        )
        return tuple(
            MoECompileCandidate(
                name,
                partial(
                    compile_trellis_gluon,
                    spec=spec,
                    gather_free=gather_free,
                    has_row_offsets=inp.has_row_offsets,
                ),
            )
            for name, spec, gather_free in (
                ("trellis_gluon_w8a8_up", up_spec, True),
                ("trellis_gluon_w8a8_down", dn_spec, False),
            )
            if spec is not None
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaMoEBackend:
    """Build an NVIDIA MoE backend, either resolving tuning per-target or pinned to ``arch``."""
    return NvidiaMoEBackend(arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaMoEBackend", "make_backend"]
