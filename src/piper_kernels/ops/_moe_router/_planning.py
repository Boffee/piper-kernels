"""Shared Triton-free V2 planner bridging ``WaveSchedule``/``BlockConfig`` tables to plans."""

from __future__ import annotations

from typing import Protocol

from piper_kernels._triton.targets import (
    AcceleratorTarget,
    resolve_compute_unit_count,
    resolve_multiprocessor_count,
    resolve_warp_size,
)
from piper_kernels._tuning import (
    BlockConfig,
    DispatchThreshold,
    TileConfig,
    WaveSchedule,
    plan_split_k,
    select_splitk_tile,
)

from .contracts import (
    FUSED_TOPK_MAX_EXPERTS,
    SIMT_MAX_BLOCK_M,
    SIMT_MAX_SPLIT_K,
    SIMT_MIN_BLOCK_K,
    TC_MAX_SPLIT_K,
    TC_MIN_BLOCK_K,
    TRITON_MAX_EXPERTS,
    TRITON_MAX_SHARED,
    TRITON_MAX_TOP_K,
    MoERouterInputs,
    MoERouterPlan,
    MoERouterSplitKPlan,
    MoERouterTopKPlan,
    router_target_warps_per_cu,
)

# One 128-bit coalesced vector load (ld.global.v4 / global_load_b128) per thread on single-row
# SIMT decode: e.g. 4 warps x 32 lanes x 16 B = 2048 B -> 1024 bf16/fp16 or 512 fp32 elements.
_VECTOR_LOAD_BYTES = 16


class _MoERouterArchTable(Protocol):
    @property
    def tc(self) -> WaveSchedule[TileConfig]: ...
    @property
    def simt(self) -> BlockConfig: ...
    @property
    def topk(self) -> BlockConfig: ...
    @property
    def tc_max_rows(self) -> DispatchThreshold: ...
    @property
    def simt_max_rows(self) -> DispatchThreshold: ...
    @property
    def fused_simt_max_rows(self) -> DispatchThreshold: ...


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 1 else 1


def fits_triton_topk(num_experts: int, top_k: int, num_shared_experts: int) -> bool:
    """Return whether ``(num_experts, top_k, num_shared_experts)`` fits register-resident top-k."""
    return (
        num_experts <= TRITON_MAX_EXPERTS
        and top_k <= TRITON_MAX_TOP_K
        and num_shared_experts <= TRITON_MAX_SHARED
    )


def _simt_block_m(rows: int, *, force_single_row: bool) -> int:
    if force_single_row or rows <= 1:
        return 1
    return min(SIMT_MAX_BLOCK_M, _next_pow2(rows))


def _simt_max_block_k(
    simt_cfg: BlockConfig,
    target: AcceleratorTarget,
    *,
    single_row: bool,
    is_fp32_weight: bool,
) -> int:
    if not single_row:
        return simt_cfg.block_size
    elem_bytes = 4 if is_fp32_weight else 2
    warp_size = resolve_warp_size(target)
    return (simt_cfg.num_warps * warp_size * _VECTOR_LOAD_BYTES) // elem_bytes


def build_router_plan(
    arch: _MoERouterArchTable,
    target: AcceleratorTarget,
    inputs: MoERouterInputs,
    *,
    num_multiprocessors: int = 0,
    use_pdl: bool = False,
    lds_only_fences: bool = False,
    wave32_prep_grid: bool = False,
) -> MoERouterPlan:
    """Resolve Stage-1 Split-K TC/SIMT, Stage-2 top-k, and compiler flags from a V2 arch table."""
    if not fits_triton_topk(inputs.num_experts, inputs.top_k, inputs.num_shared_experts):
        return MoERouterPlan(
            splitk=None,
            topk=None,
            use_pdl=False,
            lds_only_fences=lds_only_fences,
            wave32_prep_grid=wave32_prep_grid,
        )

    block_e = max(16, _next_pow2(inputs.num_experts))
    block_sg_k = (
        min(arch.topk.block_size, max(SIMT_MIN_BLOCK_K, _next_pow2(inputs.hidden_size)))
        if inputs.num_shared_gates > 0
        else SIMT_MIN_BLOCK_K
    )
    # Minimum block_k/block_s=2 avoids size-1 arange/vector edge cases when k == 1.
    topk_plan = MoERouterTopKPlan(
        block_e=block_e,
        block_k=max(2, _next_pow2(inputs.top_k)),
        block_s=max(2, _next_pow2(max(1, inputs.num_shared_experts))),
        num_warps=arch.topk.num_warps,
        block_sg_k=block_sg_k,
    )

    # Fused SIMT runs Stage-2 top-k inside Stage-1's warp schedule (arch.simt.num_warps),
    # independent of standalone Stage-2 arch.topk.num_warps; gate on E <= 1024 (block_e) and
    # keep it orthogonal to simt_max_rows (which governs multi-row FP32 SIMT vs BLAS).
    can_fuse_topk = topk_plan.block_e <= FUSED_TOPK_MAX_EXPERTS
    use_fused_simt = can_fuse_topk and inputs.rows <= arch.fused_simt_max_rows.limit
    use_tc = (not use_fused_simt) and inputs.rows > 1 and inputs.is_same_16bit
    if not use_fused_simt:
        splitk_limit = arch.tc_max_rows.limit if use_tc else arch.simt_max_rows.limit
        if inputs.rows > splitk_limit:
            return MoERouterPlan(
                splitk=None,
                topk=topk_plan,
                use_pdl=False,
                lds_only_fences=lds_only_fences,
                wave32_prep_grid=wave32_prep_grid,
            )

    eff_mps = resolve_multiprocessor_count(target, num_multiprocessors)
    eff_cus = resolve_compute_unit_count(target, num_multiprocessors)
    target_warps_per_cu = router_target_warps_per_cu(target)
    if use_tc:
        tile, split_k = select_splitk_tile(
            arch.tc,
            rows=inputs.rows,
            cols=inputs.num_experts,
            k=inputs.hidden_size,
            num_multiprocessors=eff_mps if arch.tc.k_ref is not None else eff_cus,
            target_warps_per_mp=target_warps_per_cu,
            max_splits=TC_MAX_SPLIT_K,
            pow2=True,
        )
        tc_bk = min(tile.block_k, max(TC_MIN_BLOCK_K, _next_pow2(inputs.hidden_size)))
        total_k_tiles = max(1, (inputs.hidden_size + tc_bk - 1) // tc_bk)
        k_tiles_per_cta = (total_k_tiles + split_k - 1) // split_k
        # Under PDL, the first K-tile is peeled outside the pipelined loop body; cap stages to
        # the actual pipelined loop trip count so single-iteration loops never double-buffer SMEM.
        pipelined_iters = max(1, k_tiles_per_cta - (1 if use_pdl else 0))
        splitk_plan = MoERouterSplitKPlan(
            mode="tc",
            block_m=tile.block_m,
            block_n=tile.block_n,
            block_k=tc_bk,
            split_k=split_k,
            num_warps=tile.num_warps,
            num_stages=min(tile.num_stages, pipelined_iters),
        )
        fuse_topk = False
    else:
        is_fp32_weight = inputs.has_fp32_routed_weight or inputs.has_fp32_shared_gate
        simt_bm = _simt_block_m(inputs.rows, force_single_row=use_fused_simt)
        max_bk = _simt_max_block_k(
            arch.simt, target, single_row=(simt_bm == 1), is_fp32_weight=is_fp32_weight
        )
        simt_bk = min(max_bk, max(SIMT_MIN_BLOCK_K, _next_pow2(inputs.hidden_size)))
        simt_target_waves = max(1, target_warps_per_cu // arch.simt.num_warps)
        split_k = plan_split_k(
            (simt_bm, 1, simt_bk),
            rows=inputs.rows,
            cols=inputs.num_experts + inputs.num_shared_gates,
            k=inputs.hidden_size,
            num_multiprocessors=eff_cus,
            target_waves=simt_target_waves,
            max_splits=SIMT_MAX_SPLIT_K,
            pow2=True,
        )
        fuse_topk = simt_bm == 1 and can_fuse_topk
        splitk_plan = MoERouterSplitKPlan(
            mode="simt",
            block_m=simt_bm,
            block_n=1,
            block_k=simt_bk,
            split_k=split_k,
            num_warps=arch.simt.num_warps,
            num_stages=1,
        )

    return MoERouterPlan(
        splitk=splitk_plan,
        topk=topk_plan,
        use_pdl=use_pdl,
        lds_only_fences=lds_only_fences,
        wave32_prep_grid=wave32_prep_grid,
        fuse_topk=fuse_topk,
    )


class MoERouterPlannerBase[ArchT: _MoERouterArchTable]:
    """Shared 1-shot CPU planner base for vendor ``moe_router`` backends."""

    _lds_only_fences: bool = False
    _wave32_prep_grid: bool = False

    def __init__(self, arch: ArchT | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> ArchT:
        raise NotImplementedError

    def _target_use_pdl(self, target: AcceleratorTarget) -> bool:
        del target
        return False

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: MoERouterInputs,
        *,
        num_multiprocessors: int = 0,
    ) -> MoERouterPlan:
        """Resolve complete ``MoERouterPlan`` for ``target`` and ``inputs``."""
        arch = self._resolve_arch(target)
        return build_router_plan(
            arch,
            target,
            inputs,
            num_multiprocessors=num_multiprocessors,
            use_pdl=self._target_use_pdl(target),
            lds_only_fences=self._lds_only_fences,
            wave32_prep_grid=self._wave32_prep_grid,
        )


__all__ = [
    "MoERouterPlannerBase",
    "build_router_plan",
    "fits_triton_topk",
]
