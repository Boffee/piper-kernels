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
        tc_min_rows = tc.min_rows_shared_gate if inputs.num_shared_gates > 0 else tc.min_rows_routed
        use_tc = inputs.rows >= tc_min_rows and inputs.is_same_16bit
        splitk_limit = tc.max_rows if use_tc else simt.max_rows
        if inputs.rows > splitk_limit:
            return MoERouterPlan(splitk=None, topk=topk_plan, use_pdl=False)

        eff_sms = num_sms if num_sms > 0 else (170 if arch.use_pdl else 80)
        if use_tc:
            block_m = tc.block_m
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
        else:
            is_fp32_weight = inputs.has_fp32_routed_weight or inputs.has_fp32_shared_gate
            block_m = 1 if inputs.rows == 1 else min(16, next_pow2(inputs.rows))
            max_block_k = (
                (512 if is_fp32_weight else 1024)
                if inputs.rows == 1
                else (512 if (block_m <= simt.multi_row_512_max_bm and not is_fp32_weight) else 256)
            )
            block_k = min(max_block_k, max(64, next_pow2(inputs.hidden_size)))
            num_n_tiles = inputs.num_experts + inputs.num_shared_gates
            max_sk = (
                8
                if (inputs.hidden_size >= 4096 and inputs.rows <= 16)
                else (4 if inputs.rows <= 16 else 2)
            )
            split_k, _ = compute_split_k(
                hidden_size=inputs.hidden_size,
                rows=inputs.rows,
                block_m=block_m,
                block_k=block_k,
                num_n_tiles=num_n_tiles,
                target_ctas=eff_sms * simt.ctas_per_sm,
                max_sk=max_sk,
            )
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
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaBackend:
    """Construct an NVIDIA ``moe_router`` planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaBackend", "make_backend"]
