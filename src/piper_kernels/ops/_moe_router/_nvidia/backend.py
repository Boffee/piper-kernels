"""NVIDIA 1-shot planner backend bridging ``tuning.json`` to ``MoERouterPlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    MoERouterInputs,
    MoERouterPlan,
    MoERouterSplitKPlan,
    MoERouterTopKPlan,
)
from .tuning import (
    NvidiaArchTuning,
    compute_split_k,
    fits_triton_topk,
    next_pow2,
    resolve_arch_tuning,
    resolve_simt_dims,
    resolve_topk_dims,
)


class NvidiaBackend:
    """1-shot NVIDIA ``moe_router`` planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        resolved = resolve_arch_tuning(target)
        return None if resolved is None else (resolved if self._arch is None else self._arch)

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: MoERouterInputs,
        *,
        num_sms: int = 0,
    ) -> MoERouterPlan:
        """Resolve Stage-1 Split-K mode/tiles, Stage-2 top-k dims, and PDL flag for ``target``."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"moe_router has no NVIDIA tuning for {target}")
        if not fits_triton_topk(inputs.num_experts, inputs.top_k, inputs.num_shared_experts):
            return MoERouterPlan(splitk=None, topk=None, use_pdl=False)

        block_e, block_k_out, block_s, topk_warps = resolve_topk_dims(
            arch.topk,
            num_experts=inputs.num_experts,
            top_k=inputs.top_k,
            num_shared_experts=inputs.num_shared_experts,
        )
        topk_plan = MoERouterTopKPlan(
            block_e=block_e,
            block_k=block_k_out,
            block_s=block_s,
            num_warps=topk_warps,
        )

        tc = arch.tc
        simt = arch.simt
        # Fused SIMT runs Stage-2 top-k inside Stage-1's own warp schedule (simt.num_warps),
        # independent of standalone Stage-2 topk.small_e_warps; gate on E <= 1024 (block_e).
        can_fuse_topk = topk_plan.block_e <= 1024 and simt.num_warps >= 4
        use_fused_simt = can_fuse_topk and inputs.rows <= simt.fused_max_rows
        tc_min_rows = tc.min_rows_shared_gate if inputs.num_shared_gates > 0 else tc.min_rows_routed
        use_tc = (not use_fused_simt) and inputs.rows >= tc_min_rows and inputs.is_same_16bit
        splitk_limit = tc.max_rows if use_tc else simt.max_rows
        if inputs.rows > splitk_limit:
            return MoERouterPlan(splitk=None, topk=topk_plan, use_pdl=False)

        eff_sms = num_sms if num_sms > 0 else (170 if arch.use_pdl else 80)
        if use_tc:
            block_m = (
                min(tc.large_block_m, next_pow2(inputs.rows)) if inputs.rows > 16 else tc.block_m
            )
            block_k = 64 if inputs.hidden_size < 512 else 128
            # Keep E=256, H<=2048 at 1 wave while giving wide-H (4096/7168) and smaller E finer N.
            block_n = (
                32
                if (
                    inputs.num_experts >= 256
                    and (inputs.hidden_size <= 2048 or inputs.num_experts >= 512)
                )
                else 16
            )
            num_n_tiles = (inputs.num_experts + block_n - 1) // block_n
            max_sk = 8 if inputs.rows > 32 else 16
            split_k, total_k_tiles = compute_split_k(
                hidden_size=inputs.hidden_size,
                rows=inputs.rows,
                block_m=block_m,
                block_k=block_k,
                num_n_tiles=num_n_tiles,
                target_ctas=eff_sms * tc.ctas_per_sm,
                max_sk=max_sk,
            )
            num_stages = tc.max_stages if total_k_tiles > split_k else 1
            splitk_plan = MoERouterSplitKPlan(
                mode="tc",
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
                split_k=split_k,
                num_warps=tc.num_warps,
                num_stages=num_stages,
            )
            fuse_topk = False
        else:
            is_fp32_weight = inputs.has_fp32_routed_weight or inputs.has_fp32_shared_gate
            block_m_preview = 1 if inputs.rows == 1 else min(16, next_pow2(inputs.rows))
            multi_row_max_bk = (
                512
                if (block_m_preview <= simt.multi_row_512_max_bm and not is_fp32_weight)
                else 256
            )
            force_bm1 = use_fused_simt and inputs.rows > 1
            block_m, block_k, split_k = resolve_simt_dims(
                rows=inputs.rows,
                num_experts=inputs.num_experts,
                num_shared_gates=inputs.num_shared_gates,
                hidden_size=inputs.hidden_size,
                is_fp32_weight=is_fp32_weight,
                multi_row_max_block_k=multi_row_max_bk,
                target_ctas=eff_sms * simt.ctas_per_sm,
                force_block_m_one=force_bm1,
            )
            # Only fuse top-k when Stage 2 fits in Stage 1's warp schedule (E <= 1024); E > 1024
            # needs 8 warps and 2048+ CTAs, where single-counter atomic contention and halved CTA
            # occupancy lose to 2-stage (4-warp Stage 1 + 8-warp Stage 2).
            fuse_topk = block_m == 1 and can_fuse_topk
            splitk_plan = MoERouterSplitKPlan(
                mode="simt",
                block_m=block_m,
                block_n=1,
                block_k=block_k,
                split_k=split_k,
                num_warps=simt.num_warps,
                num_stages=1,
            )

        return MoERouterPlan(
            splitk=splitk_plan,
            topk=topk_plan,
            use_pdl=arch.use_pdl,
            lds_only_fences=False,
            wave32_prep_grid=False,
            fuse_topk=fuse_topk,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Construct an NVIDIA ``moe_router`` planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
