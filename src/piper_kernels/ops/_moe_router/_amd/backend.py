"""AMD RDNA4 1-shot planner backend bridging ``tuning.json`` to ``MoERouterPlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    MoERouterInputs,
    MoERouterPlan,
    MoERouterSplitKPlan,
    MoERouterTopKPlan,
)
from .tuning import (
    AmdArchTuning,
    compute_split_k,
    fits_triton_topk,
    resolve_arch_tuning,
    resolve_simt_dims,
    resolve_topk_dims,
)

# Small-batch 1-launch fused SIMT (block_m=1) keeps every token's top-k parallel across WGPs
# while avoiding a Stage-2 launch; cap total row-weight element reads so weights stay L2-resident
# before larger batches cross over to 2-stage Split-K WMMA or multi-row SIMT.
_FUSED_SIMT_MAX_ROWS = 8
_FUSED_SIMT_MAX_ELEMS = 3_200_000


class AmdBackend:
    """1-shot AMD RDNA4 ``moe_router`` planner bound to ``tuning.json`` or an override."""

    def __init__(self, arch: AmdArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> AmdArchTuning | None:
        resolved = resolve_arch_tuning(target)
        return None if resolved is None else (resolved if self._arch is None else self._arch)

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: MoERouterInputs,
        *,
        num_sms: int = 0,
    ) -> MoERouterPlan:
        """Resolve Stage-1 Split-K WMMA/SIMT tiles, Stage-2 top-k dims, and RDNA4 launch flags."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"moe_router has no AMD RDNA4 tuning for {target}")
        if not fits_triton_topk(inputs.num_experts, inputs.top_k, inputs.num_shared_experts):
            return MoERouterPlan(
                splitk=None,
                topk=None,
                use_pdl=False,
                lds_only_fences=True,
                wave32_prep_grid=True,
            )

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
        # Only fuse top-k when Stage 2 fits in Stage 1's warp schedule (E <= 1024) so Stage 1
        # never bumps 2048+ CTAs from 4 to 8 warps for a single top-k CTA.
        can_fuse_topk = topk_plan.num_warps <= simt.num_warps
        row_weight_elems = (
            inputs.rows * (inputs.num_experts + inputs.num_shared_gates) * inputs.hidden_size
        )
        use_fused_simt = can_fuse_topk and (
            inputs.rows == 1
            or (inputs.rows <= _FUSED_SIMT_MAX_ROWS and row_weight_elems <= _FUSED_SIMT_MAX_ELEMS)
        )
        use_tc = (not use_fused_simt) and inputs.rows >= 2 and inputs.is_same_16bit
        splitk_limit = tc.max_rows if use_tc else simt.max_rows
        if inputs.rows > splitk_limit:
            return MoERouterPlan(
                splitk=None,
                topk=topk_plan,
                use_pdl=False,
                lds_only_fences=True,
                wave32_prep_grid=True,
            )

        eff_wgps = num_sms if num_sms > 0 else 32
        if use_tc:
            num_n_tiles = (inputs.num_experts + tc.block_n - 1) // tc.block_n
            max_sk = (
                8
                if (
                    inputs.rows > 32
                    or inputs.num_experts >= 512
                    or (inputs.num_experts >= 256 and inputs.hidden_size <= 2048)
                )
                else 16
            )
            split_k, total_k_tiles = compute_split_k(
                hidden_size=inputs.hidden_size,
                rows=inputs.rows,
                block_m=tc.block_m,
                block_k=tc.block_k,
                num_n_tiles=num_n_tiles,
                target_ctas=eff_wgps * tc.ctas_per_wgp,
                max_sk=max_sk,
            )
            num_stages = tc.max_stages if total_k_tiles > split_k else 1
            splitk_plan = MoERouterSplitKPlan(
                mode="tc",
                block_m=tc.block_m,
                block_n=tc.block_n,
                block_k=tc.block_k,
                split_k=split_k,
                num_warps=tc.num_warps,
                num_stages=num_stages,
            )
            fuse_topk = False
        else:
            is_fp32_weight = inputs.has_fp32_routed_weight or inputs.has_fp32_shared_gate
            block_m, block_k, split_k = resolve_simt_dims(
                rows=inputs.rows,
                num_experts=inputs.num_experts,
                num_shared_gates=inputs.num_shared_gates,
                hidden_size=inputs.hidden_size,
                is_fp32_weight=is_fp32_weight,
                multi_row_max_block_k=simt.multi_row_max_block_k,
                target_ctas=eff_wgps * simt.ctas_per_wgp,
                force_block_m_one=use_fused_simt,
            )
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
            use_pdl=False,
            lds_only_fences=True,
            wave32_prep_grid=True,
            fuse_topk=fuse_topk,
        )


def make_backend(arch: AmdArchTuning | None = None) -> AmdBackend:
    """Construct an AMD RDNA4 ``moe_router`` planner bound to ``arch`` or ``tuning.json``."""
    return AmdBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "AmdBackend", "make_backend"]
