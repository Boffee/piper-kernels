"""NVIDIA SM80+ 1-shot planner backend bridging V2 ``tuning.json`` to ``launch.py``."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from piper_kernels._triton.targets import resolve_max_warps_per_cu, resolve_multiprocessor_count
from piper_kernels._tuning import WarpTileConfig, plan_split_k, select_splitk_tile
from piper_kernels.weights.trellis._layout import stored_bytes_bounds

from ..contracts import (
    CompileCandidate,
    KernelPlan,
    LinearPlanInputs,
    MultiLaunchFn,
    PreparedLaunchFn,
)
from .launch import (
    NvidiaGemmLaunch,
    NvidiaGemvLaunch,
    NvidiaLaunchSpec,
    compile_spec,
    launch_gemm,
    launch_gemm_multi,
    launch_gemv,
    launch_gemv_multi,
)
from .tuning import (
    GEMM_SPLITK_MAX_BLOCK_M,
    NvidiaArchTuning,
    resolve_arch_tuning,
)

# Fixed NVIDIA kernel ABI and mechanical Split-K safety bounds (shared across SM80..SM121).
_GEMV_MAX_WARPS_K = 16
_GEMV_SPLITK_MAX = 4
_GEMV_MAX_PART_BYTES = 32 * 1024 * 1024
_GEMV_MIN_K_GROUPS_PER_SPLIT = 4
_GEMM_SPLITK_MAX = 8
_GEMM_SPLITK_MAX_PART_BYTES = 16 * 1024 * 1024
_GEMM_MIN_K_PER_SPLIT = 1024
_GEMM_SPLITK_MIN_WEIGHT_BYTES = 256 * 1024


def _stream_bounds_ok(inp: LinearPlanInputs, blocks_per_row: int, *, check_min: bool) -> bool:
    min_stored, max_stored = stored_bytes_bounds(inp.block_size)
    if inp.has_row_offsets and inp.out_features * max_stored >= 2**31:
        return False
    if inp.stream_bytes is None:
        return inp.out_features * blocks_per_row * max_stored < 2**33
    if inp.stream_bytes >= 2**33:
        return False
    return not (check_min and inp.stream_bytes < inp.out_features * blocks_per_row * min_stored)


def _select_gemv_launch(
    arch: NvidiaArchTuning,
    inp: LinearPlanInputs,
) -> NvidiaGemvLaunch | None:
    if (
        not 1 <= inp.rows <= arch.gemv_max_rows.limit
        or inp.out_features <= 0
        or inp.in_features <= 0
        or inp.block_size not in (64, 128, 256)
        or inp.in_features % inp.block_size != 0
        or inp.rows * inp.out_features >= 2**31
        or inp.rows * inp.in_features >= 2**31
    ):
        return None
    blocks_per_row = inp.in_features // inp.block_size
    if not _stream_bounds_ok(inp, blocks_per_row, check_min=False):
        return None

    cfg = arch.gemv.select(block_size=inp.block_size)
    sms = resolve_multiprocessor_count(inp.target, inp.num_sms)
    gemv_target_warps_per_sm = resolve_max_warps_per_cu(inp.target) // 2
    target_warps = sms * gemv_target_warps_per_sm

    # Keep rows_per_warp=4 only when 1-warp CTAs fill >= 2/3 of the SM warp target (rpw=4 with
    # warps_k>1 spills on 4-proj multi-GEMV); rpw=2 holds down to 1/2 target and pairs cleanly
    # with warps_k=2 before stepping down to rpw=1 for narrow-N warps_k=4..16.
    rows_per_warp = cfg.block_n // cfg.warps_n
    while rows_per_warp > 1:
        ctas = (inp.out_features + rows_per_warp - 1) // rows_per_warp
        need = target_warps * 2 if rows_per_warp > 2 else target_warps
        scale = 3 if rows_per_warp > 2 else 2
        if ctas * scale >= need:
            break
        rows_per_warp //= 2
    ctas = (inp.out_features + rows_per_warp - 1) // rows_per_warp
    max_wk = min(_GEMV_MAX_WARPS_K, blocks_per_row & -blocks_per_row)
    warps_k = 1
    while (warps_k << 1) <= max_wk and ctas * warps_k * 3 < target_warps * 2:
        warps_k <<= 1
    num_warps = warps_k

    # Global Split-K activates only after intra-CTA warps_k has hit its hardware/divisor ceiling.
    k_groups = blocks_per_row // warps_k
    max_sk_safe = min(
        _GEMV_SPLITK_MAX,
        max(1, _GEMV_MAX_PART_BYTES // max(1, inp.rows * inp.out_features * 4)),
        max(1, (2**31 - 1) // max(1, inp.rows * inp.out_features)),
    )
    split_k = 1
    if (
        warps_k == max_wk
        and ctas * num_warps < target_warps
        and max_sk_safe > 1
        and k_groups >= 2 * _GEMV_MIN_K_GROUPS_PER_SPLIT
    ):
        split_k = plan_split_k(
            (inp.rows, rows_per_warp, 1),
            rows=inp.rows,
            cols=inp.out_features,
            k=k_groups,
            num_multiprocessors=sms,
            target_waves=max(1, gemv_target_warps_per_sm // num_warps),
            min_k_per_split=_GEMV_MIN_K_GROUPS_PER_SPLIT,
            max_splits=max_sk_safe,
            pow2=True,
        )

    return NvidiaGemvLaunch(
        block_m=inp.rows,
        block_k=cfg.block_k,
        num_warps=num_warps,
        rows_per_warp=rows_per_warp,
        split_k=split_k,
        warps_k=warps_k,
        maxnreg=cfg.maxnreg,
        use_pdl=inp.target.supports_pdl,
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


def _gemm_max_split_k(
    inp: LinearPlanInputs,
    *,
    blocks_per_row: int,
    weight_bytes: int,
    calibrated: bool,
) -> int:
    """Compute safe Split-K ceiling from partial-buffer budget and K depth."""
    if blocks_per_row < 2:
        return 1
    max_sk_part = _GEMM_SPLITK_MAX_PART_BYTES // max(1, inp.rows * inp.out_features * 4)
    if calibrated:
        return max(1, min(_GEMM_SPLITK_MAX, max_sk_part, blocks_per_row))
    if weight_bytes < _GEMM_SPLITK_MIN_WEIGHT_BYTES:
        return 1
    min_blocks_per_split = max(2, (_GEMM_MIN_K_PER_SPLIT + inp.block_size - 1) // inp.block_size)
    if blocks_per_row < 2 * min_blocks_per_split:
        return 1
    return max(1, min(_GEMM_SPLITK_MAX, max_sk_part, blocks_per_row // min_blocks_per_split))


def _select_gemm_launch(
    arch: NvidiaArchTuning,
    inp: LinearPlanInputs,
) -> NvidiaGemmLaunch | None:
    if (
        not arch.gemv_max_rows.limit < inp.rows <= arch.gemm_max_rows.limit
        or inp.block_size not in (64, 128, 256)
        or inp.out_features <= 0
        or inp.in_features <= 0
        or inp.in_features % inp.block_size != 0
    ):
        return None

    blocks_per_row = inp.in_features // inp.block_size
    if not _stream_bounds_ok(inp, blocks_per_row, check_min=True):
        return None
    weight_bytes = (
        inp.stream_bytes
        if inp.stream_bytes is not None
        else inp.out_features * blocks_per_row * (inp.block_size // 2)
    )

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
        target_warps_per_mp=resolve_max_warps_per_cu(inp.target) // 3,
        max_splits=lambda t: max_sk if t.block_m <= GEMM_SPLITK_MAX_BLOCK_M else 1,
        pow2=True,
        predicate=_tile_fits_i32,
    )

    return NvidiaGemmLaunch(
        block_m=chosen.block_m,
        block_n=chosen.block_n,
        block_k=min(chosen.block_k, inp.block_size),
        warps_m=chosen.warps_m,
        warps_n=chosen.warps_n,
        split_k=split_k,
        maxnreg=chosen.maxnreg if inp.block_size == 256 else None,
    )


def _with_maxnreg[SpecT: (NvidiaGemvLaunch, NvidiaGemmLaunch)](
    spec: SpecT, maxnreg: int | None
) -> SpecT:
    return spec if spec.maxnreg == maxnreg else replace(spec, maxnreg=maxnreg)


def _gemv_effective_spec(spec: NvidiaGemvLaunch, *, has_bias: bool) -> NvidiaGemvLaunch:
    # Preserve tuned maxnreg only on the single-warp unsplit bias-free fast path; bias, warps_k>1,
    # and Split-K add SMEM/partial/bias pointers where an aggressive register cap causes spills.
    keep_maxnreg = spec.split_k == 1 and spec.warps_k == 1 and not has_bias
    return _with_maxnreg(spec, spec.maxnreg if keep_maxnreg else None)


def _multi_effective_spec[SpecT: (NvidiaGemvLaunch, NvidiaGemmLaunch)](spec: SpecT) -> SpecT:
    # Multi-projection GEMV/GEMM carry 2-4x pointer sets; drop single-projection maxnreg caps.
    return _with_maxnreg(spec, None)


def _gemm_aligned(inp: LinearPlanInputs) -> bool:
    align = 8 if inp.block_size == 256 else 4
    return (
        inp.x_ptr_align >= 16
        and inp.bs_ptr_align >= align
        and inp.bs_len_align >= align
        and (inp.min_stream_bytes is None or inp.min_stream_bytes >= align)
    )


class NvidiaBackend:
    """1-shot planner backend for NVIDIA SM80+ ConvRot Trellis linear."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, inp: LinearPlanInputs) -> NvidiaArchTuning | None:
        return self._arch if self._arch is not None else resolve_arch_tuning(inp.target)

    def plan_prepared(self, inp: LinearPlanInputs) -> KernelPlan[PreparedLaunchFn] | None:
        arch = self._resolve_arch(inp)
        if arch is None:
            return None

        gemv = _select_gemv_launch(arch, inp)
        if gemv is not None and _gemv_aligned(inp, gemv):
            spec = _gemv_effective_spec(gemv, has_bias=inp.has_bias)
            return KernelPlan("gemv", partial(launch_gemv, spec=spec), spec)

        gemm = _select_gemm_launch(arch, inp)
        if gemm is not None and _gemm_aligned(inp):
            return KernelPlan("gemm", partial(launch_gemm, spec=gemm), gemm)

        return None

    def plan_multi(self, inp: LinearPlanInputs) -> KernelPlan[MultiLaunchFn] | None:
        arch = self._resolve_arch(inp)
        if arch is None:
            return None
        gemv = _select_gemv_launch(arch, inp)
        if gemv is not None and gemv.split_k == 1 and _gemv_aligned(inp, gemv):
            spec = _multi_effective_spec(gemv)
            return KernelPlan("gemv_multi", partial(launch_gemv_multi, spec=spec), spec)
        gemm = _select_gemm_launch(arch, inp)
        if gemm is not None and _gemm_aligned(inp):
            spec = _multi_effective_spec(gemm)
            return KernelPlan("gemm_multi", partial(launch_gemm_multi, spec=spec), spec)
        return None

    def plan_compile_candidates(self, inp: LinearPlanInputs) -> tuple[CompileCandidate, ...]:
        arch = self._resolve_arch(inp)
        if arch is None:
            return ()
        candidates: list[CompileCandidate] = []

        def _cand(name: str, spec: NvidiaLaunchSpec) -> CompileCandidate:
            return CompileCandidate(
                name,
                partial(
                    compile_spec,
                    spec=spec,
                    block_size=inp.block_size,
                    num_projs=inp.num_projs,
                    has_row_offsets=inp.has_row_offsets,
                ),
                spec,
            )

        if inp.num_projs > 1:
            gemv = _select_gemv_launch(arch, inp)
            if gemv is not None and gemv.split_k == 1:
                candidates.append(_cand("gemv_multi", _multi_effective_spec(gemv)))
            gemm = _select_gemm_launch(arch, inp)
            if gemm is not None:
                candidates.append(_cand("gemm_multi", _multi_effective_spec(gemm)))
            return tuple(candidates)

        gemv = _select_gemv_launch(arch, inp)
        if gemv is not None:
            candidates.append(_cand("gemv", _gemv_effective_spec(gemv, has_bias=inp.has_bias)))

        gemm = _select_gemm_launch(arch, inp)
        if gemm is not None:
            candidates.append(_cand("gemm", gemm))

        return tuple(candidates)


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Build an NVIDIA backend, either resolving tuning per-target or pinned to ``arch``."""
    return NvidiaBackend(arch)


BACKEND = make_backend()

__all__ = [
    "BACKEND",
    "NvidiaBackend",
    "make_backend",
]
