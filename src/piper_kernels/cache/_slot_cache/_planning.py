"""Shared Triton-free stage-plan builders bridging ``SlotCache`` tuning tables to launch plans."""

from __future__ import annotations

from typing import Protocol

from piper_kernels._triton.targets import AcceleratorTarget

from ._tuning import (
    EwmaConfig,
    S3FifoConfig,
    TransferConfig,
    WavesConfig,
    resolve_query_tile_dims,
    select_transfer_geometry,
)
from .contracts import (
    SlotCacheEwmaPlan,
    SlotCacheInputs,
    SlotCachePlan,
    SlotCacheS3FifoPlan,
    SlotCacheTransferPlan,
    SlotCacheWavesPlan,
)


class _SlotCacheArchTable(Protocol):
    @property
    def ewma(self) -> EwmaConfig: ...
    @property
    def s3_fifo(self) -> S3FifoConfig: ...
    @property
    def transfer(self) -> TransferConfig: ...
    @property
    def waves(self) -> WavesConfig: ...


def _cache_modifier(num_warps: int, multi_warp_cm: str) -> str:
    return multi_warp_cm if num_warps > 1 else ""


def _effective_pdl(arch_use_pdl: bool, inputs: SlotCacheInputs) -> bool:
    return bool(arch_use_pdl and inputs.use_pdl and inputs.max_copies > 0)


def build_ewma_plan(
    ewma_cfg: EwmaConfig,
    inputs: SlotCacheInputs,
    *,
    use_pdl: bool = False,
    multi_warp_cm: str = "",
) -> SlotCacheEwmaPlan:
    """Resolve an EWMA fetch and rebalance directory planner launch configuration."""
    fetch_bq, fetch_bscan, fetch_mt, fetch_warps = resolve_query_tile_dims(
        inputs.num_requested,
        small_block_scan=ewma_cfg.small_block_scan,
        small_warps=ewma_cfg.small_warps,
        large_block_scan=ewma_cfg.large_block_scan,
        large_warps=ewma_cfg.large_warps,
    )
    return SlotCacheEwmaPlan(
        fetch_block_q=fetch_bq,
        fetch_block_scan=fetch_bscan,
        fetch_multi_tile=fetch_mt,
        fetch_num_warps=fetch_warps,
        fetch_cache_modifier=_cache_modifier(fetch_warps, multi_warp_cm),
        rebalance_block=ewma_cfg.rebalance_block,
        rebalance_num_warps=ewma_cfg.rebalance_warps,
        rebalance_cache_modifier=_cache_modifier(ewma_cfg.rebalance_warps, multi_warp_cm),
        use_pdl=_effective_pdl(use_pdl, inputs),
    )


def build_s3_fifo_plan(
    s3_cfg: S3FifoConfig,
    inputs: SlotCacheInputs,
    *,
    use_pdl: bool = False,
    multi_warp_cm: str = "",
) -> SlotCacheS3FifoPlan:
    """Resolve an S3-FIFO fetch and put directory planner launch configuration."""
    return SlotCacheS3FifoPlan(
        block_w=s3_cfg.block_w,
        num_warps=s3_cfg.num_warps,
        cache_modifier=_cache_modifier(s3_cfg.num_warps, multi_warp_cm),
        use_pdl=_effective_pdl(use_pdl, inputs),
    )


def build_transfer_plan(
    tr_cfg: TransferConfig,
    inputs: SlotCacheInputs,
    *,
    use_pdl: bool = False,
) -> SlotCacheTransferPlan:
    """Resolve a UVA byte-slab transfer and write-through launch configuration."""
    block_w, tiles_per_item, tr_warps = select_transfer_geometry(inputs.max_slot_bytes, tr_cfg)
    return SlotCacheTransferPlan(
        block_words=block_w,
        tiles_per_item=tiles_per_item,
        num_warps=tr_warps,
        max_grid=tr_cfg.max_grid,
        use_pdl=_effective_pdl(use_pdl, inputs),
    )


def build_waves_plan(
    ewma_cfg: EwmaConfig,
    waves_cfg: WavesConfig,
    inputs: SlotCacheInputs,
    *,
    multi_warp_cm: str = "",
) -> SlotCacheWavesPlan:
    """Resolve wave planning (reusing ``ewma_cfg`` scan tiles) and staging launch config."""
    plan_bq, plan_bscan, plan_mt, plan_warps = resolve_query_tile_dims(
        inputs.num_requested,
        small_block_scan=ewma_cfg.small_block_scan,
        small_warps=ewma_cfg.small_warps,
        large_block_scan=ewma_cfg.large_block_scan,
        large_warps=ewma_cfg.large_warps,
    )
    return SlotCacheWavesPlan(
        plan_block_q=plan_bq,
        plan_block_scan=plan_bscan,
        plan_multi_tile=plan_mt,
        plan_num_warps=plan_warps,
        plan_cache_modifier=_cache_modifier(plan_warps, multi_warp_cm),
        stage_block=waves_cfg.stage_block,
        stage_num_warps=waves_cfg.stage_warps,
        stage_cache_modifier=_cache_modifier(waves_cfg.stage_warps, multi_warp_cm),
    )


def build_slot_cache_plan(
    ewma_cfg: EwmaConfig,
    s3_cfg: S3FifoConfig,
    tr_cfg: TransferConfig,
    waves_cfg: WavesConfig,
    inputs: SlotCacheInputs,
    *,
    use_pdl: bool = False,
    multi_warp_cm: str = "",
) -> SlotCachePlan:
    """Resolve the complete multi-stage ``SlotCachePlan`` for a target GPU."""
    return SlotCachePlan(
        ewma=build_ewma_plan(ewma_cfg, inputs, use_pdl=use_pdl, multi_warp_cm=multi_warp_cm),
        s3_fifo=build_s3_fifo_plan(s3_cfg, inputs, use_pdl=use_pdl, multi_warp_cm=multi_warp_cm),
        transfer=build_transfer_plan(tr_cfg, inputs, use_pdl=use_pdl),
        waves=build_waves_plan(ewma_cfg, waves_cfg, inputs, multi_warp_cm=multi_warp_cm),
        use_pdl=use_pdl,
    )


class SlotCachePlannerBase[ArchT: _SlotCacheArchTable]:
    """Shared per-stage and full-bundle planner mixin for vendor ``SlotCache`` backends."""

    _multi_warp_cm: str = ""

    def __init__(self, arch: ArchT | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> ArchT:
        raise NotImplementedError

    def _arch_use_pdl(self, arch: ArchT) -> bool:
        del arch
        return False

    def plan_ewma(self, target: AcceleratorTarget, inputs: SlotCacheInputs) -> SlotCacheEwmaPlan:
        """Resolve EWMA fetch and rebalance directory planner config for ``target``."""
        arch = self._resolve_arch(target)
        return build_ewma_plan(
            arch.ewma,
            inputs,
            use_pdl=self._arch_use_pdl(arch),
            multi_warp_cm=self._multi_warp_cm,
        )

    def plan_s3_fifo(
        self, target: AcceleratorTarget, inputs: SlotCacheInputs
    ) -> SlotCacheS3FifoPlan:
        """Resolve S3-FIFO fetch and put directory planner config for ``target``."""
        arch = self._resolve_arch(target)
        return build_s3_fifo_plan(
            arch.s3_fifo,
            inputs,
            use_pdl=self._arch_use_pdl(arch),
            multi_warp_cm=self._multi_warp_cm,
        )

    def plan_transfer(
        self, target: AcceleratorTarget, inputs: SlotCacheInputs
    ) -> SlotCacheTransferPlan:
        """Resolve UVA byte-slab transfer and write-through config for ``target``."""
        arch = self._resolve_arch(target)
        return build_transfer_plan(arch.transfer, inputs, use_pdl=self._arch_use_pdl(arch))

    def plan_waves(self, target: AcceleratorTarget, inputs: SlotCacheInputs) -> SlotCacheWavesPlan:
        """Resolve wave planning and transient scratch staging config for ``target``."""
        arch = self._resolve_arch(target)
        return build_waves_plan(arch.ewma, arch.waves, inputs, multi_warp_cm=self._multi_warp_cm)

    def plan(self, target: AcceleratorTarget, inputs: SlotCacheInputs) -> SlotCachePlan:
        """Resolve EWMA, S3-FIFO, UVA transfer, and wave stage plans for ``target``."""
        arch = self._resolve_arch(target)
        return build_slot_cache_plan(
            arch.ewma,
            arch.s3_fifo,
            arch.transfer,
            arch.waves,
            inputs,
            use_pdl=self._arch_use_pdl(arch),
            multi_warp_cm=self._multi_warp_cm,
        )


__all__ = [
    "SlotCachePlannerBase",
    "build_ewma_plan",
    "build_s3_fifo_plan",
    "build_slot_cache_plan",
    "build_transfer_plan",
    "build_waves_plan",
]
