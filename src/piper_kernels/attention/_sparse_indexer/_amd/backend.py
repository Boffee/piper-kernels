"""AMD RDNA4 1-shot V2 planner backend bridging ``tuning.json`` to sparse indexer launch plans."""

from __future__ import annotations

from piper_kernels._triton.targets import (
    AcceleratorTarget,
    resolve_compute_unit_count,
    resolve_last_level_cache_bytes,
    resolve_max_warps_per_cu,
)

from .._planning import (
    RadixVendorPolicy,
    build_radix_plan,
    next_power_of_2,
    resolve_int8_q_subs,
    resolve_qh_tiling,
    resolve_score_block_d,
    resolve_score_block_k,
)
from ..contracts import (
    SparseIndexerRadixInputs,
    SparseIndexerRadixPlan,
    SparseIndexerScoreInputs,
    SparseIndexerScorePlan,
)
from .tuning import AmdArchTuning, resolve_arch_tuning

# 32-warp single-tile ceiling (0 spills on RDNA4); parallel radix targets 50% CU wave32 occupancy.
_AMD_RADIX_POLICY = RadixVendorPolicy(
    single_tile_max_warps=32,
    cand_topk_mult=8,
    fused_score_hist_max_h=16,
    fuse_hist_in_score=False,
    lds_only_fences=True,
)
# Maximum K-reuse Q sub-tiles per workgroup on RDNA4 single-D-tile INT8 score.
_AMD_INT8_MAX_Q_SUBS = 4
# Swap (K, Q) -> (Q, K) grid order once pooled keys exceed per-SE L2 budget (~LLC / 16).
_AMD_SWAP_GRID_LLC_DIVISOR = 16


class AmdSparseIndexerBackend:
    """1-shot AMD RDNA4 ``sparse_indexer`` planner bound to ``tuning.json`` or an override."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning | None:
        resolved = resolve_arch_tuning(target)
        return None if resolved is None else (resolved if self._arch is None else self._arch)

    def plan_score(
        self,
        target: AcceleratorTarget,
        inputs: SparseIndexerScoreInputs,
        *,
        num_sms: int = 0,
    ) -> SparseIndexerScorePlan:
        """Resolve zero-spill AMD RDNA4 score tiling, INT8 K-reuse, and L2 grid order."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"sparse_indexer has no AMD RDNA4 tuning for {target}")
        cfg = arch.score.select(dtype=inputs.dtype_key)

        q_chunk = inputs.q_chunk
        k_blocks = inputs.k_blocks
        h_idx = inputs.h_idx
        d_idx = inputs.d_idx
        is_int8 = inputs.is_int8

        block_q, block_h = resolve_qh_tiling(q_chunk, h_idx)
        single_h_chunk = h_idx <= block_h
        block_k = resolve_score_block_k(
            cfg.block_n, k_blocks=k_blocks, single_h_chunk=single_h_chunk
        )
        key_bytes = k_blocks * d_idx * inputs.key_element_size
        l2_threshold = resolve_last_level_cache_bytes(target) // _AMD_SWAP_GRID_LLC_DIVISOR
        swap_grid = key_bytes > l2_threshold

        # Single-D-tile INT8 K-reuse on aligned D <= 128: any M=64 tile (block_q * block_h == 64)
        # loads one [BLOCK_D, <=64] key tile once and sweeps q_subs consecutive BLOCK_Q sub-tiles
        # (clamped for CU occupancy and capped at 4; pinned at block_k <= 64, <=4w, <=2s for 0
        # VGPR/SGPR spills on RDNA4).
        single_d_int8 = is_int8 and single_h_chunk and d_idx <= 128 and (d_idx % 16) == 0
        k_reuse_block_k = min(block_k, 64)
        if single_d_int8 and block_q * block_h == 64:
            eff_cus = resolve_compute_unit_count(target, num_sms)
            q_subs = resolve_int8_q_subs(
                batch=inputs.batch,
                q_chunk=q_chunk,
                block_q=block_q,
                k_blocks=k_blocks,
                block_k=k_reuse_block_k,
                eff_cus=eff_cus,
                max_q_subs=_AMD_INT8_MAX_Q_SUBS,
            )
            if q_subs > 1:
                return SparseIndexerScorePlan(
                    block_q=block_q,
                    block_h=block_h,
                    block_k=k_reuse_block_k,
                    block_d=max(32, next_power_of_2(d_idx)),
                    num_warps=min(cfg.num_warps, 4),
                    num_stages=min(cfg.num_stages, 2),
                    swap_grid=swap_grid,
                    q_subs=q_subs,
                )

        block_d = (
            max(32, next_power_of_2(d_idx))
            if (single_d_int8 and (block_q * block_h) <= 16)
            else resolve_score_block_d(d_idx, is_int8=is_int8, max_block_d=cfg.block_k)
        )
        return SparseIndexerScorePlan(
            block_q=block_q,
            block_h=block_h,
            block_k=block_k,
            block_d=block_d,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            swap_grid=swap_grid,
        )

    def plan_radix(
        self,
        target: AcceleratorTarget,
        inputs: SparseIndexerRadixInputs,
        *,
        num_sms: int = 0,
    ) -> SparseIndexerRadixPlan:
        """Resolve zero-spill AMD RDNA4 LDS-atomic radix and CU-scaled decode score plans."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"sparse_indexer has no AMD RDNA4 tuning for {target}")
        return build_radix_plan(
            arch.score_hist,
            arch.radix_scan,
            arch.radix_finalize,
            inputs,
            _AMD_RADIX_POLICY,
            eff_cus=max(32, resolve_compute_unit_count(target, num_sms)),
            target_warps_per_cu=resolve_max_warps_per_cu(target) // 2,
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdSparseIndexerBackend:
    """Construct an AMD RDNA4 ``sparse_indexer`` planner bound to ``arch`` or ``tuning.json``."""
    return AmdSparseIndexerBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdSparseIndexerBackend", "make_backend"]
