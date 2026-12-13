"""NVIDIA 1-shot planner backend bridging ``tuning.json`` to sparse indexer launch plans."""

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
    NvidiaArchTuning,
    floor_power_of_2,
    next_power_of_2,
    resolve_arch_tuning,
    resolve_parallel_cand_cap,
    resolve_qh_tiling,
    resolve_score_block_d,
    resolve_single_cta_block_n,
    resolve_single_cta_cand_cap,
)

# Cap transient candidate workspace (cand_u + cand_ids = 8 bytes/entry) to 32 MiB so
# signed and positive-weight DSA (top_k=2048, Q_chunk=128 -> 32K cap/row) avoid overflow.
_CAND_WORKSPACE_MAX_BYTES = 32 * 1024 * 1024


class NvidiaSparseIndexerBackend:
    """1-shot NVIDIA ``sparse_indexer`` planner bound to ``tuning.json`` or an override."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        resolved = resolve_arch_tuning(target)
        return None if resolved is None else (resolved if self._arch is None else self._arch)

    def plan_score(
        self,
        target: AcceleratorTarget,
        inputs: SparseIndexerScoreInputs,
    ) -> SparseIndexerScorePlan:
        """Resolve zero-spill NVIDIA score tiling, pipelining, K-reuse, and L2 grid order.

        ``swap_grid=True`` maps ``pid_q`` to ``program_id(0)`` and ``pid_k`` to
        ``program_id(1)`` so concurrent CTAs share each K tile in L2 across all query
        tiles in the chunk instead of re-streaming long-context K from DRAM.
        """
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"sparse_indexer has no NVIDIA tuning for {target}")
        cfg = arch.score

        q_chunk = inputs.q_chunk
        k_blocks = inputs.k_blocks
        h_idx = inputs.h_idx
        d_idx = inputs.d_idx
        is_int8 = inputs.is_int8
        is_fp32 = not is_int8 and inputs.is_fp32

        block_q, block_h = resolve_qh_tiling(q_chunk, h_idx)
        single_h_chunk = h_idx <= block_h
        # INT8 MMA (m16n8k32) requires BLOCK_D >= 32 (64 when d_idx >= 64); float caps at 32.
        block_d = resolve_score_block_d(
            d_idx,
            is_int8=is_int8,
            is_fp32=is_fp32,
            float_max_block_d=32,
        )

        if is_fp32 or not single_h_chunk:
            # FP32 and multi-H reduction (which keeps row_score live across the h0 loop)
            # stay zero-spill across sm80/sm86/sm89/sm120/sm121 at K=64, 4 warps, 2 stages.
            return SparseIndexerScorePlan(
                block_q=block_q,
                block_h=block_h,
                block_k=64,
                block_d=block_d,
                num_warps=4,
                num_stages=2,
                swap_grid=True,
            )

        # Keep K=64 for tiny K_blocks <= 64 to avoid half-masked tiles.
        block_k = 64 if k_blocks <= 64 else cfg.single_h_block_k

        # Single-D-tile INT8 K-reuse (Q_SUBS > 1): load one [BLOCK_D, BLOCK_K] int8 K tile
        # once and sweep Q_SUBS consecutive BLOCK_Q sub-tiles, eliminating redundant K reads.
        if is_int8 and k_blocks > 64 and d_idx <= 128:
            if block_h == 64 and q_chunk >= 2 and cfg.int8_h64_max_q_subs > 1:
                q_subs = min(cfg.int8_h64_max_q_subs, floor_power_of_2(q_chunk))
                return SparseIndexerScorePlan(
                    block_q=1,
                    block_h=64,
                    block_k=block_k,
                    block_d=max(32, next_power_of_2(d_idx)),
                    num_warps=4,
                    num_stages=2,
                    swap_grid=True,
                    q_subs=q_subs,
                )
            if block_h == 4 and block_q == 16 and q_chunk >= 32 and cfg.int8_h4_q_subs > 1:
                return SparseIndexerScorePlan(
                    block_q=16,
                    block_h=4,
                    block_k=block_k,
                    block_d=max(32, next_power_of_2(d_idx)),
                    num_warps=4,
                    num_stages=2,
                    swap_grid=True,
                    q_subs=cfg.int8_h4_q_subs,
                )

        if is_int8 and block_h == 16 and q_chunk >= 8:
            block_q = cfg.int8_h16_prefill_block_q

        if block_h == 32 and block_q >= 2:
            num_warps = cfg.h32_prefill_warps
        elif is_int8:
            num_warps = 8 if (block_q * block_h) > 64 else 4
        else:
            num_warps = 8 if block_q >= 8 else 4

        return SparseIndexerScorePlan(
            block_q=block_q,
            block_h=block_h,
            block_k=block_k,
            block_d=block_d,
            num_warps=num_warps,
            num_stages=cfg.single_h_num_stages,
            swap_grid=True,
        )

    def plan_radix(
        self,
        target: AcceleratorTarget,
        inputs: SparseIndexerRadixInputs,
        *,
        num_sms: int = 0,
    ) -> SparseIndexerRadixPlan:
        """Resolve zero-spill NVIDIA radix, fused decode score+hist, and PDL plans."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"sparse_indexer has no NVIDIA tuning for {target}")
        cfg = arch.radix

        max_chunk_rows = inputs.max_chunk_rows
        k_blocks = inputs.k_blocks
        top_k = inputs.top_k
        q_chunk = inputs.q_chunk

        small_rows = max_chunk_rows <= 8
        rows = max(1, max_chunk_rows)
        single_tile_max_k = cfg.small_rows_single_tile_max_k if small_rows else SINGLE_TILE_MAX_K
        single_cta_bn = resolve_single_cta_block_n(k_blocks, max_single_tile_k=single_tile_max_k)
        single_tile_8bit = k_blocks <= single_cta_bn
        single_cta_warps = (
            16
            if (single_tile_8bit and single_cta_bn >= 8192)
            else (8 if (single_tile_8bit and single_cta_bn > 2048) else 4)
        )
        eff_sms = max(32, num_sms)

        use_parallel = top_k <= PARALLEL_HIST_MAX_TOP_K and (
            (small_rows and k_blocks >= 16384)
            or (max_chunk_rows < eff_sms and k_blocks >= 32768)
            or k_blocks >= 131072
        )
        block_n = cfg.small_rows_block_n if (small_rows and k_blocks <= 65536) else 2048
        num_splits = 1
        if use_parallel:
            split_cap = 128 if max_chunk_rows <= 1 else (64 if small_rows else 16)
            target_ctas = max(128, eff_sms * cfg.split_ctas_per_sm)
            by_sms = max(2, (target_ctas + rows - 1) // rows)
            num_splits = min(split_cap, k_blocks // block_n, by_sms)

        is_parallel = num_splits >= 2
        can_fuse_q1 = q_chunk == 1 and small_rows
        fused_bk = cfg.fused_score_hist_block_k
        num_k_tiles = (k_blocks + fused_bk - 1) // fused_bk

        if is_parallel:
            cand_cap = resolve_parallel_cand_cap(
                rows,
                k_blocks,
                top_k,
                topk_mult=16,
                max_bytes=_CAND_WORKSPACE_MAX_BYTES,
            )
            total_target = eff_sms * cfg.fused_wave_mult
            tiles_per_cta = max(1, (num_k_tiles * rows + total_target - 1) // total_target)
            fused_splits = (
                min(512, max(1, (num_k_tiles + tiles_per_cta - 1) // tiles_per_cta))
                if can_fuse_q1
                else 0
            )
        else:
            cand_cap = resolve_single_cta_cand_cap(
                max_chunk_rows,
                k_blocks,
                top_k,
                max_bytes=_CAND_WORKSPACE_MAX_BYTES,
                max_single_tile_k=single_tile_max_k,
            )
            per_row_cap = min(128, max(1, eff_sms // rows))
            fused_splits = min(per_row_cap, max(1, num_k_tiles)) if can_fuse_q1 else 0

        return SparseIndexerRadixPlan(
            use_parallel_hist=is_parallel,
            num_splits=num_splits if is_parallel else 1,
            cand_cap=cand_cap,
            block_n=block_n,
            finalize_block_n=2048,
            finalize_reg_cap=4096 if (top_k > 512 or (small_rows and k_blocks >= 32768)) else 2048,
            hist_warps=cfg.hist_warps,
            filter_warps=cfg.small_rows_filter_warps if small_rows else 4,
            finalize_warps=cfg.finalize_warps_large if (top_k > 512 or small_rows) else 4,
            single_cta_block_n=single_cta_bn,
            single_cta_reg_cap=2048,
            single_cta_warps=single_cta_warps,
            hist_bits=cfg.hist_bits_large_topk if (is_parallel and top_k > 512) else 10,
            fused_score_hist_splits=fused_splits,
            fused_score_hist_max_h=64 if fused_splits > 0 else 0,
            fused_score_hist_block_k=fused_bk,
            use_pdl=arch.use_pdl and small_rows,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaSparseIndexerBackend:
    """Construct an NVIDIA ``sparse_indexer`` planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaSparseIndexerBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaSparseIndexerBackend", "make_backend"]
