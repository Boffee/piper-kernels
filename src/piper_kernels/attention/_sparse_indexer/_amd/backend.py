"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to sparse indexer launch plans."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    PARALLEL_HIST_MAX_TOP_K,
    SINGLE_TILE_MAX_K,
    SparseIndexerRadixInputs,
    SparseIndexerRadixPlan,
    SparseIndexerScoreInputs,
    SparseIndexerScorePlan,
)
from .tuning import (
    AmdArchTuning,
    resolve_arch_tuning,
    resolve_parallel_cand_cap,
    resolve_qh_tiling,
    resolve_score_block_d,
    resolve_single_cta_block_n,
    resolve_single_cta_cand_cap,
)

# Cap transient candidate workspace (cand_u + cand_ids = 8 bytes/entry) to 16 MiB on RDNA4.
_CAND_WORKSPACE_MAX_BYTES = 16 * 1024 * 1024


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
        """Resolve zero-spill AMD RDNA4 score tiling and L2/Infinity-Cache grid order."""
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
        key_bytes = k_blocks * d_idx * inputs.key_element_size
        swap_grid = key_bytes > cfg.swap_grid_key_bytes_threshold
        # Pre-quantized and 16-bit WMMA tiles stay <=256 VGPRs (0 spills) at BLOCK_D<=64; FP32<=32.
        block_d = resolve_score_block_d(
            d_idx,
            is_int8=is_int8,
            is_fp32=is_fp32,
            float_max_block_d=32 if is_fp32 else 64,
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
        """Resolve zero-spill AMD RDNA4 radix and CU-scaled fused decode score plans."""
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
        single_tile = k_blocks <= SINGLE_TILE_MAX_K
        single_cta_bn = resolve_single_cta_block_n(k_blocks)

        use_parallel = (
            top_k <= PARALLEL_HIST_MAX_TOP_K
            and max_chunk_rows <= cfg.parallel_max_rows
            and k_blocks >= 8192
        )
        block_n = cfg.block_n
        num_splits = 1
        if use_parallel:
            if max_chunk_rows <= 1:
                split_cap = min(cfg.row1_max_splits, eff_cus)
            elif max_chunk_rows <= 4:
                split_cap = min(32, max(8, eff_cus // rows))
            else:
                split_cap = min(16, max(4, eff_cus // rows))
            num_splits = min(split_cap, k_blocks // block_n)

        is_parallel = num_splits >= 2
        can_fuse_q1 = q_chunk == 1 and max_chunk_rows <= cfg.parallel_max_rows
        per_row_cu_cap = min(cfg.fused_max_cu_splits, max(1, eff_cus // rows))

        if is_parallel:
            cand_cap = resolve_parallel_cand_cap(
                rows,
                k_blocks,
                top_k,
                topk_mult=8,
                max_bytes=_CAND_WORKSPACE_MAX_BYTES,
            )
            fused_bk = cfg.fused_long_block_k
            long_cap = (
                min(cfg.fused_med_max_splits, per_row_cu_cap)
                if (max_chunk_rows == 1 and k_blocks <= 32768)
                else per_row_cu_cap
            )
            fused_splits = (
                min(long_cap, max(1, ((k_blocks + fused_bk - 1) // fused_bk) // 2))
                if can_fuse_q1
                else 0
            )
        else:
            cand_cap = resolve_single_cta_cand_cap(
                max_chunk_rows, k_blocks, top_k, max_bytes=_CAND_WORKSPACE_MAX_BYTES
            )
            fused_bk = 64 if single_tile else cfg.fused_long_block_k
            fused_splits = (
                min(per_row_cu_cap, max(1, (k_blocks + fused_bk - 1) // fused_bk))
                if can_fuse_q1
                else 0
            )

        # Large top_k (> 512, e.g. DSA top_k=2048) exceeds reg_cap=2048 on virtually every
        # row; widening finalize_reg_cap to 4096 with 16 warps and block_n=2048 enables the
        # single-load in-register path at 0 VGPR/SGPR spills while keeping hist_bits=10 so
        # score_hist / radix_hist stay 0-spill on RDNA4.
        large_topk = top_k > 512

        return SparseIndexerRadixPlan(
            use_parallel_hist=is_parallel,
            num_splits=num_splits if is_parallel else 1,
            cand_cap=cand_cap,
            block_n=block_n,
            finalize_block_n=2048 if large_topk else 1024,
            finalize_reg_cap=4096 if large_topk else 2048,
            hist_warps=cfg.hist_warps,
            filter_warps=cfg.filter_warps,
            finalize_warps=16 if large_topk else cfg.finalize_warps,
            single_cta_block_n=single_cta_bn,
            single_cta_reg_cap=2048,
            single_cta_warps=cfg.single_cta_warps,
            hist_bits=10,
            fused_score_hist_splits=fused_splits,
            fused_score_hist_max_h=16 if fused_splits > 0 else 0,
            fused_score_hist_block_k=fused_bk,
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdSparseIndexerBackend:
    """Construct an AMD RDNA4 ``sparse_indexer`` planner bound to ``arch`` or ``tuning.json``."""
    return AmdSparseIndexerBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdSparseIndexerBackend", "make_backend"]
