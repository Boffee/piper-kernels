"""NVIDIA 1-shot V2 planner backend bridging ``tuning.json`` to sparse indexer launch plans."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget, resolve_compute_unit_count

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
from .tuning import NvidiaArchTuning, resolve_arch_tuning, target_supports_pdl

# Hardware warp budget (48 warps/SM) and 16-warp single-tile ceiling (32w spills on sm120).
_NVIDIA_RADIX_POLICY = RadixVendorPolicy(
    target_warps_per_cu=48,
    single_tile_max_warps=16,
    cand_topk_mult=16,
    fused_score_hist_max_h=64,
    fuse_hist_in_score=True,
)
# Maximum K-reuse Q sub-tiles per CTA on NVIDIA single-D-tile INT8 score.
_NVIDIA_INT8_MAX_Q_SUBS = 16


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
        *,
        num_sms: int = 0,
    ) -> SparseIndexerScorePlan:
        """Resolve zero-spill NVIDIA score tiling, pipelining, K-reuse, and L2 grid order.

        ``swap_grid=True`` maps ``pid_q`` to ``program_id(0)`` and ``pid_k`` to
        ``program_id(1)`` so concurrent CTAs share each K tile in L2 across all query
        tiles in the chunk instead of re-streaming long-context K from DRAM.
        """
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"sparse_indexer has no NVIDIA tuning for {target}")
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

        # Single-D-tile INT8 K-reuse (q_subs > 1): load one [BLOCK_D, BLOCK_K] int8 K tile
        # once and sweep q_subs consecutive BLOCK_Q sub-tiles while keeping >= 2 CTAs/SM.
        eff_sms = resolve_compute_unit_count(target, num_sms)
        if (
            is_int8
            and single_h_chunk
            and k_blocks > 64
            and d_idx <= 128
            and block_q * block_h == 64
        ):
            q_subs = resolve_int8_q_subs(
                batch=inputs.batch,
                q_chunk=q_chunk,
                block_q=block_q,
                k_blocks=k_blocks,
                block_k=block_k,
                eff_cus=eff_sms,
                max_q_subs=_NVIDIA_INT8_MAX_Q_SUBS,
            )
            if q_subs > 1:
                return SparseIndexerScorePlan(
                    block_q=block_q,
                    block_h=block_h,
                    block_k=block_k,
                    block_d=max(32, next_power_of_2(d_idx)),
                    num_warps=cfg.num_warps,
                    num_stages=min(cfg.num_stages, 2),
                    swap_grid=True,
                    q_subs=q_subs,
                )

        block_d = resolve_score_block_d(d_idx, is_int8=is_int8, max_block_d=cfg.block_k)
        return SparseIndexerScorePlan(
            block_q=block_q,
            block_h=block_h,
            block_k=block_k,
            block_d=block_d,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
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
        return build_radix_plan(
            arch.score_hist,
            arch.radix_scan,
            arch.radix_finalize,
            inputs,
            _NVIDIA_RADIX_POLICY,
            eff_cus=max(32, resolve_compute_unit_count(target, num_sms)),
            use_pdl=target_supports_pdl(target),
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaSparseIndexerBackend:
    """Construct an NVIDIA ``sparse_indexer`` planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaSparseIndexerBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaSparseIndexerBackend", "make_backend"]
