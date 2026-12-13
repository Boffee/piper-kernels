"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to recurrent launch plans."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    CausalConv1dInputs,
    CausalConv1dPlan,
    GdnChunkInputs,
    GdnChunkPlan,
    GdnRecurrentInputs,
    GdnRecurrentPlan,
)
from .tuning import (
    AmdArchTuning,
    match_conv1d_config,
    match_gdn_chunk_config,
    match_gdn_recurrent_config,
    next_pow2,
    resolve_arch_tuning,
)


class AmdRecurrentBackend:
    """1-shot AMD RDNA4 recurrent planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning:
        resolved = resolve_arch_tuning(target)
        if resolved is None:
            raise ValueError(f"recurrent ops have no AMD tuning for {target}")
        return resolved if self._arch is None else self._arch

    def plan_conv1d(
        self,
        target: AcceleratorTarget,
        inputs: CausalConv1dInputs,
    ) -> CausalConv1dPlan:
        """Resolve ``causal_conv1d`` channel tile and warp schedule for ``target``."""
        arch = self._resolve_arch(target)
        cfg = match_conv1d_config(arch.conv1d.rules, channels=inputs.channels)
        return CausalConv1dPlan(
            block_c=cfg.block_c,
            step_warps=cfg.step_warps,
            prefill_block_t=cfg.prefill_block_t,
            prefill_warps=cfg.prefill_warps,
        )

    def plan_gdn_recurrent(
        self,
        target: AcceleratorTarget,
        inputs: GdnRecurrentInputs,
    ) -> GdnRecurrentPlan:
        """Resolve zero-spill RDNA4 recurrent GDN decode schedule for ``target``."""
        arch = self._resolve_arch(target)
        cfg = match_gdn_recurrent_config(
            arch.gdn_recurrent.rules,
            block_k=inputs.block_k,
            seq_len=inputs.seq_len,
        )
        rms_max = arch.gdn_recurrent.rms_norm_max_d_v
        if inputs.block_k <= 64:
            if cfg.prefer_full_rms_norm and inputs.has_rms_norm and 0 < inputs.d_v <= rms_max:
                full_v = max(16, next_pow2(inputs.d_v))
                num_warps = 8 if full_v > 64 else (4 if full_v > 32 else 2)
                return GdnRecurrentPlan(block_v=full_v, num_warps=num_warps, lds_only_fences=True)
            return GdnRecurrentPlan(
                block_v=cfg.block_v, num_warps=cfg.num_warps, lds_only_fences=True
            )
        if inputs.block_k <= 128:
            if inputs.has_rms_norm and (
                0 < inputs.d_v <= 32 or (cfg.prefer_full_rms_norm and 0 < inputs.d_v <= rms_max)
            ):
                full_v = max(16, next_pow2(inputs.d_v))
                return GdnRecurrentPlan(
                    block_v=full_v,
                    num_warps=16 if full_v > 64 else 8,
                    lds_only_fences=True,
                )
            return GdnRecurrentPlan(
                block_v=cfg.block_v, num_warps=cfg.num_warps, lds_only_fences=True
            )
        return GdnRecurrentPlan(block_v=cfg.block_v, num_warps=cfg.num_warps, lds_only_fences=True)

    def plan_gdn_chunk(
        self,
        target: AcceleratorTarget,
        inputs: GdnChunkInputs,
    ) -> GdnChunkPlan:
        """Resolve zero-spill RDNA4 chunked GDN prefill schedule for ``target``."""
        arch = self._resolve_arch(target)
        cfg = match_gdn_chunk_config(
            arch.gdn_chunk.rules,
            dtype=inputs.dtype,
            block_k=inputs.block_k,
            d_v=inputs.d_v,
        )
        return GdnChunkPlan(
            prep_block_t=cfg.prep_block_t,
            tril_warps=cfg.tril_warps,
            wy_block_d=cfg.wy_block_d,
            wy_warps=cfg.wy_warps,
            scan_block_v=cfg.scan_block_v,
            scan_warps=cfg.scan_warps,
            scan_stages=cfg.scan_stages,
            out_pre_decay_q=cfg.out_pre_decay_q,
            out_block_k=cfg.out_block_k,
            out_block_v=cfg.out_block_v,
            out_warps=cfg.out_warps,
            out_stages=cfg.out_stages,
            lds_only_fences=True,
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdRecurrentBackend:
    """Construct an AMD RDNA4 recurrent planner bound to ``arch`` or ``tuning.json``."""
    return AmdRecurrentBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdRecurrentBackend", "make_backend"]
