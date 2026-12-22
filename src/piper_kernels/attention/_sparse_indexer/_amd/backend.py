"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to sparse indexer launch plans."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    PARALLEL_HIST_MAX_TOP_K,
    SparseIndexerRadixInputs,
    SparseIndexerRadixPlan,
    SparseIndexerScoreInputs,
    SparseIndexerScorePlan,
)
from .tuning import (
    AmdArchTuning,
    floor_power_of_2,
    next_power_of_2,
    resolve_arch_tuning,
    resolve_parallel_cand_cap,
    resolve_qh_tiling,
    resolve_score_block_d,
    resolve_single_cta_block_n,
    resolve_single_cta_cand_cap,
    resolve_single_cta_warps,
)

# Cap transient candidate workspace (cand_u + cand_ids = 8 bytes/entry) to 32 MiB so
# large-batch prefill (e.g. Q_chunk=64..128, top_k=2048) stays in-workspace without overflow.
_CAND_WORKSPACE_MAX_BYTES = 32 * 1024 * 1024
# Single-tile 4x8-bit LDS radix covers all rows up to K_blocks=8192 with 1 KiB LDS and 0 workspace.
_AMD_SINGLE_TILE_MAX_K = 8192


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
    ) -> SparseIndexerScorePlan:
        """Resolve zero-spill AMD RDNA4 score tiling, INT8 K-reuse, and L2 grid order."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"sparse_indexer has no AMD RDNA4 tuning for {target}")
        cfg = arch.score

        q_chunk = inputs.q_chunk
        k_blocks = inputs.k_blocks
        h_idx = inputs.h_idx
        d_idx = inputs.d_idx
        is_int8 = inputs.is_int8
        is_fp32 = not is_int8 and inputs.is_fp32

        block_q, block_h = resolve_qh_tiling(q_chunk, h_idx)
        single_h_chunk = h_idx <= block_h
        key_bytes = k_blocks * d_idx * inputs.key_element_size
        swap_grid = key_bytes > cfg.swap_grid_key_bytes_threshold

        # Single-D-tile INT8 path on aligned D <= 128: H=4 prefill (Q >= 32) loads one
        # [BLOCK_D, 64] key tile once and sweeps floor_pow2(Q // 16) sub-tiles (capped at 4;
        # pinned at block_k=64, 4w, 2s for 0 VGPR spills); small-M (<= 16) uses single D-tile.
        single_d_int8 = is_int8 and single_h_chunk and d_idx <= 128 and (d_idx % 16) == 0
        if single_d_int8 and block_h == 4 and block_q == 16 and k_blocks > 64 and q_chunk >= 32:
            return SparseIndexerScorePlan(
                block_q=16,
                block_h=4,
                block_k=64,
                block_d=max(32, next_power_of_2(d_idx)),
                num_warps=4,
                num_stages=2,
                swap_grid=swap_grid,
                q_subs=min(4, floor_power_of_2(q_chunk // 16)),
            )

        block_d = (
            max(32, next_power_of_2(d_idx))
            if (single_d_int8 and (block_q * block_h) <= 16)
            else resolve_score_block_d(
                d_idx,
                is_int8=is_int8,
                is_fp32=is_fp32,
                float_max_block_d=32 if is_fp32 else 64,
            )
        )

        return SparseIndexerScorePlan(
            block_q=block_q,
            block_h=block_h,
            block_k=cfg.block_k,
            block_d=block_d,
            num_warps=cfg.fp32_num_warps if is_fp32 else cfg.num_warps,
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
        cfg = arch.radix

        max_chunk_rows = inputs.max_chunk_rows
        k_blocks = inputs.k_blocks
        top_k = inputs.top_k
        q_chunk = inputs.q_chunk

        # ROCm reports WGP count in multi_processor_count on RDNA4 (2 CUs per WGP; e.g., 32 WGPs
        # = 64 CUs on gfx1201). Scale by 2x so single-row decode saturates all CUs.
        eff_cus = max(32, num_sms * 2)
        rows = max(1, max_chunk_rows)
        single_cta_bn = resolve_single_cta_block_n(
            k_blocks, max_single_tile_k=_AMD_SINGLE_TILE_MAX_K
        )
        single_tile = k_blocks <= single_cta_bn
        single_cta_warps = resolve_single_cta_warps(k_blocks, single_cta_bn)

        # Single-tile 8-bit covers K <= 8192 for all rows; LDS-atomic 11-bit parallel radix covers
        # all K > 8192 with top_k <= 2048 across decode, MTP, and prefill without a row cliff.
        use_parallel = top_k <= PARALLEL_HIST_MAX_TOP_K and not single_tile
        block_n = cfg.block_n
        num_splits = 1
        if use_parallel:
            split_cap = 128 if rows <= 1 else (64 if rows <= 4 else (32 if rows <= 16 else 16))
            target_ctas = eff_cus * cfg.split_ctas_per_cu
            by_cus = max(2, (target_ctas + rows - 1) // rows)
            num_splits = min(split_cap, k_blocks // block_n, by_cus)

        is_parallel = num_splits >= 2
        can_fuse_q1 = q_chunk == 1
        fused_bk = cfg.fused_score_block_k
        num_k_tiles = (k_blocks + fused_bk - 1) // fused_bk
        per_row_cu_cap = max(1, eff_cus // rows)
        fused_splits = min(per_row_cu_cap, max(1, num_k_tiles)) if can_fuse_q1 else 0

        if is_parallel:
            cand_cap = resolve_parallel_cand_cap(
                rows,
                k_blocks,
                top_k,
                topk_mult=8,
                max_bytes=_CAND_WORKSPACE_MAX_BYTES,
            )
        else:
            cand_cap = resolve_single_cta_cand_cap(
                max_chunk_rows,
                k_blocks,
                top_k,
                max_bytes=_CAND_WORKSPACE_MAX_BYTES,
                max_single_tile_k=_AMD_SINGLE_TILE_MAX_K,
            )

        # Large top_k (> 512, e.g. DSA top_k=2048) widens finalize_reg_cap to 4096 with 16 warps
        # and keeps finalize_block_n=1024 so finalize stays 0 VGPR / 0 SGPR spill on RDNA4 even
        # under specialized scalar arguments. With LDS-atomic radix_hist, hist_bits=11 is faster
        # than 10-bit and halves candidate counts; AMD runs score_hist with compute_hist=False
        # followed by the standalone LDS-atomic radix_hist launch.
        large_topk = top_k > 512

        return SparseIndexerRadixPlan(
            use_parallel_hist=is_parallel,
            num_splits=num_splits if is_parallel else 1,
            cand_cap=cand_cap,
            block_n=block_n,
            finalize_block_n=1024,
            finalize_reg_cap=4096 if large_topk else 2048,
            hist_warps=cfg.hist_warps,
            filter_warps=cfg.filter_warps,
            finalize_warps=16 if large_topk else cfg.finalize_warps,
            single_cta_block_n=single_cta_bn,
            single_cta_reg_cap=2048,
            single_cta_warps=single_cta_warps,
            hist_bits=11 if is_parallel else 10,
            fused_score_hist_splits=fused_splits,
            fused_score_hist_max_h=16 if fused_splits > 0 else 0,
            fused_score_hist_block_k=fused_bk,
            fuse_hist_in_score=False,
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdSparseIndexerBackend:
    """Construct an AMD RDNA4 ``sparse_indexer`` planner bound to ``arch`` or ``tuning.json``."""
    return AmdSparseIndexerBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdSparseIndexerBackend", "make_backend"]
