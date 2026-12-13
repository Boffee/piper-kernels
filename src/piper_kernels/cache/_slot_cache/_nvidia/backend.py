"""NVIDIA 1-shot CPU planner backend bridging ``tuning.json`` to ``SlotCachePlan``."""

from __future__ import annotations

from piper_kernels._triton.targets import AcceleratorTarget

from ..contracts import (
    SlotCacheEwmaPlan,
    SlotCacheInputs,
    SlotCachePlan,
    SlotCacheS3FifoPlan,
    SlotCacheTransferPlan,
    SlotCacheWavesPlan,
)
from .tuning import (
    NvidiaArchTuning,
    resolve_arch_tuning,
    resolve_query_tile_dims,
    select_transfer_geometry,
)


class NvidiaSlotCacheBackend:
    """1-shot NVIDIA ``SlotCache`` planner bound to ``tuning.json`` (or an explicit override)."""

    def __init__(self, arch: NvidiaArchTuning | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> NvidiaArchTuning | None:
        resolved = resolve_arch_tuning(target)
        return None if resolved is None else (resolved if self._arch is None else self._arch)

    def plan(
        self,
        target: AcceleratorTarget,
        inputs: SlotCacheInputs,
    ) -> SlotCachePlan:
        """Resolve EWMA, S3-FIFO, UVA transfer, and wave stage plans for ``target``."""
        arch = self._resolve_arch(target)
        if arch is None:
            raise ValueError(f"SlotCache has no NVIDIA tuning for {target}")

        eff_pdl = bool(arch.use_pdl and inputs.use_pdl and inputs.max_copies > 0)

        ewma_cfg = arch.ewma
        fetch_bq, fetch_bscan, fetch_mt, fetch_warps = resolve_query_tile_dims(
            inputs.num_requested,
            small_block_scan=ewma_cfg.small_block_scan,
            small_warps=ewma_cfg.small_warps,
            large_block_scan=ewma_cfg.large_block_scan,
            large_warps=ewma_cfg.large_warps,
        )
        ewma_plan = SlotCacheEwmaPlan(
            fetch_block_q=fetch_bq,
            fetch_block_scan=fetch_bscan,
            fetch_multi_tile=fetch_mt,
            fetch_num_warps=fetch_warps,
            fetch_cache_modifier="",
            rebalance_block=ewma_cfg.rebalance_block,
            rebalance_num_warps=ewma_cfg.rebalance_warps,
            rebalance_cache_modifier="",
            use_pdl=eff_pdl,
        )

        s3_cfg = arch.s3_fifo
        s3_plan = SlotCacheS3FifoPlan(
            block=s3_cfg.block,
            batch_w=s3_cfg.batch_w,
            scan_w=s3_cfg.scan_w,
            num_warps=s3_cfg.num_warps,
            cache_modifier="",
            use_pdl=eff_pdl,
        )

        tr_cfg = arch.transfer
        block_w, tiles_per_item, tr_warps = select_transfer_geometry(inputs.max_slot_bytes, tr_cfg)
        transfer_plan = SlotCacheTransferPlan(
            block_words=block_w,
            tiles_per_item=tiles_per_item,
            num_warps=tr_warps,
            max_grid=tr_cfg.max_grid,
            use_pdl=eff_pdl,
        )

        wv_cfg = arch.waves
        plan_bq, plan_bscan, plan_mt, plan_warps = resolve_query_tile_dims(
            inputs.num_requested,
            small_block_scan=wv_cfg.plan_small_block_scan,
            small_warps=wv_cfg.plan_small_warps,
            large_block_scan=wv_cfg.plan_large_block_scan,
            large_warps=wv_cfg.plan_large_warps,
        )
        waves_plan = SlotCacheWavesPlan(
            plan_block_q=plan_bq,
            plan_block_scan=plan_bscan,
            plan_multi_tile=plan_mt,
            plan_num_warps=plan_warps,
            plan_cache_modifier="",
            stage_block=wv_cfg.stage_block,
            stage_num_warps=wv_cfg.stage_warps,
            stage_cache_modifier="",
        )

        return SlotCachePlan(
            ewma=ewma_plan,
            s3_fifo=s3_plan,
            transfer=transfer_plan,
            waves=waves_plan,
            use_pdl=arch.use_pdl,
        )


def make_backend(arch: NvidiaArchTuning | None = None) -> NvidiaSlotCacheBackend:
    """Construct an NVIDIA ``SlotCache`` planner bound to ``arch`` or ``tuning.json``."""
    return NvidiaSlotCacheBackend(arch=arch)


BACKEND = make_backend()

__all__ = ["BACKEND", "NvidiaSlotCacheBackend", "make_backend"]
