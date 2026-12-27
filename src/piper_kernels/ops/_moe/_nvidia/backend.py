"""NVIDIA SM80+ 1-shot planner backend bridging V2 ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from functools import partial

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import WarpTileConfig
from piper_kernels.weights.trellis._layout import stored_bytes_bounds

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
    resolve_quantized_moe_regime,
)
from .kernels import FUSED_DOWN_ROWS_PER_WARP, FUSED_DOWN_WARPS_K, FUSED_UP_SWIGLU_WARPS
from .launch import (
    CUDA_MAX_GRID_X,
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
from .tuning import NvidiaArchTuning, resolve_arch_tuning, target_supports_pdl

_W8A8_GEMV_BLOCK_SIZES = (64, 128, 256)
_DEFAULT_WEIGHTED_REDUCE_WARPS = 4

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


def _select_trellis_gemv_launch(
    arch: NvidiaArchTuning,
    *,
    batched: bool,
    logical_dtype_supported: bool,
    out_features: int,
    in_features: int,
    block_size: int,
    chunk_rows: int,
    use_pdl: bool,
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

    cfg = (
        arch.trellis_gemv_batched.select(
            block_size=block_size, epilogue="raw_int32" if is_down else "scaled"
        )
        if batched
        else arch.trellis_gemv.select(block_size=block_size)
    )
    bm = clamp_batched_gemv_block_m(cfg.block_m, chunk_rows) if batched else 1
    return NvidiaTrellisGemvLaunch(
        block_m=bm,
        block_k=cfg.block_k,
        num_warps=cfg.warps_n,
        rows_per_warp=cfg.block_n // cfg.warps_n,
        maxnreg=cfg.maxnreg,
        is_down=is_down,
        batched=batched,
        use_pdl=use_pdl,
    )


def _resolve_trellis_decode_specs(
    arch: NvidiaArchTuning | None,
    inp: TrellisMoEPlanInputs,
    *,
    regime: str,
    chunk_rows: int,
    expected_slots: int,
) -> _NvDecodeSpecs | None:
    if arch is None or regime == "prefill" or not (inp.up_aligned and inp.down_aligned):
        return None
    batched = regime == "batched"
    num_pairs = chunk_rows * inp.top_k
    if batched and cdiv(num_pairs, max(1, expected_slots)) > arch.trellis_gemv_max_avg_m.limit:
        return None
    use_pdl = target_supports_pdl(inp.target)

    def _sel(out_f: int, in_f: int, bs: int, is_down: bool) -> NvidiaTrellisGemvLaunch | None:
        return _select_trellis_gemv_launch(
            arch,
            batched=batched,
            logical_dtype_supported=inp.logical_dtype_supported,
            out_features=out_f,
            in_features=in_f,
            block_size=bs,
            chunk_rows=chunk_rows,
            use_pdl=use_pdl,
            is_down=is_down,
        )

    up_spec = _sel(inp.gate_up_out, inp.hidden_size, inp.up_block_size, False)
    dn_spec = _sel(inp.hidden_size, inp.intermediate_size, inp.down_block_size, True)
    if up_spec is None or dn_spec is None:
        return None
    use_fused_up = (
        not batched
        and inp.activation_fn == "swiglu"
        and inp.gate_up_out == 2 * inp.intermediate_size
    )
    fused_up = (
        NvidiaTrellisUpSwigluLaunch(arch.trellis_up_swiglu.maxnreg, use_pdl)
        if use_fused_up
        else None
    )
    if not batched and inp.top_k >= 2:
        dn_maxnreg = (
            None
            if inp.down_block_size == 64
            else arch.trellis_down_fused.select(block_size=inp.down_block_size).maxnreg
        )
        has_full, tail_mode, fused_dn_reg = _resolve_fused_down_plan(
            top_k=num_pairs, block_size=inp.down_block_size, fused_maxnreg=dn_maxnreg
        )
        fused_dn: NvidiaTrellisDownFusedLaunch | None = NvidiaTrellisDownFusedLaunch(
            fused_dn_reg, has_full, tail_mode, use_pdl
        )
    else:
        fused_dn = None
    return batched, up_spec, dn_spec, fused_up, fused_dn


def _build_gluon_launch(
    tile: WarpTileConfig | None, block_size: int
) -> NvidiaTrellisGluonLaunch | None:
    if tile is None:
        return None
    return NvidiaTrellisGluonLaunch(
        tile.block_m,
        tile.block_n,
        min(tile.block_k, block_size),
        tile.warps_m,
        tile.warps_n,
        block_size,
        tile.maxnreg if block_size == 256 else None,
    )


def _plan_trellis_gluon_specs(
    arch: NvidiaArchTuning, inp: TrellisGluonPrefillInputs
) -> tuple[int, NvidiaTrellisGluonLaunch | None, NvidiaTrellisGluonLaunch | None]:
    bm, up_t, dn_t = plan_trellis_gemm_tiles(
        arch.trellis_gemm, inp, max_avg_m=arch.trellis_gemm_max_avg_m.limit
    )
    return (
        bm,
        _build_gluon_launch(up_t, inp.up_block_size),
        _build_gluon_launch(dn_t, inp.down_block_size),
    )


class NvidiaMoEBackend:
    """1-shot planner backend for NVIDIA SM80+ MoE FFN operators."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        return self._arch if self._arch is not None else resolve_arch_tuning(target)

    def max_grid_x(self, num_warps: int) -> int:
        del num_warps
        return CUDA_MAX_GRID_X

    def use_pdl(self, target: AcceleratorTarget) -> bool:
        return False if self._resolve_arch(target) is None else target_supports_pdl(target)

    def lds_only_fences(self, target: AcceleratorTarget) -> bool:
        del target
        return False

    def weighted_reduce_warps(self, target: AcceleratorTarget) -> int:
        arch = self._resolve_arch(target)
        return _DEFAULT_WEIGHTED_REDUCE_WARPS if arch is None else arch.weighted_reduce.num_warps

    def int8_accumulator_seed(
        self, target: AcceleratorTarget, reduction_width: int, output_tiles: int
    ) -> int:
        del target, reduction_width, output_tiles
        return 0

    def trellis_qdata_alignment(self, block_size: int) -> tuple[int, int, bool]:
        return (8, 8, True) if block_size == 256 else (4, 4, False)

    def plan_int8_prefill(self, inp: Int8PrefillInputs) -> Int8PrefillPlan:
        arch = self._resolve_arch(inp.target)
        return resolve_int8_prefill_plan(inp, None if arch is None else arch.int8_gemm)

    def plan_int8_moe(self, inp: Int8MoEPlanInputs) -> Int8MoEPlan:
        arch = self._resolve_arch(inp.target)
        return resolve_int8_moe_plan(
            inp,
            int8_gemv=None if arch is None else arch.int8_gemv,
            int8_down_fused=None if arch is None else arch.int8_down_fused,
            max_avg_m=0 if arch is None else arch.int8_gemv_max_avg_m.limit,
        )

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
        _, up_spec, dn_spec = _plan_trellis_gluon_specs(
            arch, inp.to_trellis_gluon_inputs(chunk_rows, fallback_block_m=fb)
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
