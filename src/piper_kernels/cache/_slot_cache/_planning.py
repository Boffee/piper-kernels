"""Shared Triton-free stage-plan builders bridging V2 ``BlockConfig``s to launch plans."""

from __future__ import annotations

from typing import Protocol

from piper_kernels._triton.targets import (
    WARP_SIZE,
    AcceleratorTarget,
    resolve_multiprocessor_count,
)
from piper_kernels._tuning import BlockConfig

from .contracts import (
    EWMA_QUERY_BUCKETS,
    TRANSFER_EXCHANGE_MAX_GRID,
    TRANSFER_MIN_BLOCK_WORDS,
    SlotCacheEwmaPlan,
    SlotCacheInputs,
    SlotCacheS3FifoPlan,
    SlotCacheTransferPlan,
)


class _SlotCacheArchTable(Protocol):
    @property
    def ewma(self) -> BlockConfig: ...
    @property
    def s3_fifo(self) -> BlockConfig: ...
    @property
    def transfer(self) -> BlockConfig: ...


def _cache_modifier(num_warps: int, multi_warp_cm: str) -> str:
    return multi_warp_cm if num_warps > 1 else ""


def _effective_pdl(use_pdl: bool, inputs: SlotCacheInputs) -> bool:
    return bool(use_pdl and inputs.use_pdl and inputs.max_copies > 0)


def _resolve_query_tile(num_requested: int) -> tuple[int, bool]:
    for bucket in EWMA_QUERY_BUCKETS:
        if num_requested <= bucket:
            return bucket, False
    return EWMA_QUERY_BUCKETS[-1], True


_SM_REGFILE_WORDS = 65_536
# Target ~64 KiB of in-flight PCIe transfers (Little's Law at ~1-1.5 us RTT across PCIe 4.0/5.0)
# while leaving 75% of SMs/WGPs free for concurrent compute on large slabs (up to 50% for
# sub-16 KiB pages until small items batch within a CTA).
_TRANSFER_HOST_TARGET_INFLIGHT_BYTES = 64 * 1024
_TRANSFER_MIN_GRID = 4


def _transfer_max_grid(
    num_mps: int,
    *,
    has_host: bool,
    eff_tile_bytes: int,
) -> int:
    if has_host:
        inflight_need = (
            _TRANSFER_HOST_TARGET_INFLIGHT_BYTES + eff_tile_bytes - 1
        ) // eff_tile_bytes
        target_grid = max(num_mps // 4, min(inflight_need, num_mps // 2))
    else:
        target_grid = num_mps
    return min(TRANSFER_EXCHANGE_MAX_GRID, max(_TRANSFER_MIN_GRID, target_grid))


def _single_cta_maxnreg(num_warps: int, cap: int | None) -> int | None:
    if cap is None:
        return None
    return min(cap, _SM_REGFILE_WORDS // (num_warps * WARP_SIZE))


def build_ewma_plan(
    ewma_cfg: BlockConfig,
    inputs: SlotCacheInputs,
    *,
    use_pdl: bool = False,
    multi_warp_cm: str = "",
    single_cta_maxnreg: int | None = None,
) -> SlotCacheEwmaPlan:
    """Resolve an EWMA ``SlotDirectory`` fetch, wave-plan, and wave-map launch configuration."""
    block_q, multi_tile = _resolve_query_tile(inputs.num_requested)
    return SlotCacheEwmaPlan(
        block_q=block_q,
        block_scan=ewma_cfg.block_size,
        multi_tile=multi_tile,
        num_warps=ewma_cfg.num_warps,
        cache_modifier=_cache_modifier(ewma_cfg.num_warps, multi_warp_cm),
        use_pdl=use_pdl,
        maxnreg=_single_cta_maxnreg(ewma_cfg.num_warps, single_cta_maxnreg),
    )


def build_s3_fifo_plan(
    s3_cfg: BlockConfig,
    inputs: SlotCacheInputs,
    *,
    use_pdl: bool = False,
    multi_warp_cm: str = "",
    single_cta_maxnreg: int | None = None,
) -> SlotCacheS3FifoPlan:
    """Resolve an S3-FIFO ``SlotDirectory`` fetch and put planner launch configuration."""
    return SlotCacheS3FifoPlan(
        block_w=s3_cfg.block_size,
        num_warps=s3_cfg.num_warps,
        cache_modifier=_cache_modifier(s3_cfg.num_warps, multi_warp_cm),
        use_pdl=_effective_pdl(use_pdl, inputs),
        maxnreg=_single_cta_maxnreg(s3_cfg.num_warps, single_cta_maxnreg),
    )


def build_transfer_plan(
    tr_cfg: BlockConfig,
    target: AcceleratorTarget,
    inputs: SlotCacheInputs,
    *,
    use_pdl: bool = False,
) -> SlotCacheTransferPlan:
    """Resolve a bidirectional ``HostMailbox`` byte-slab exchange launch configuration."""
    words = max(1, inputs.max_slot_bytes // 4)
    pow2_words = 1 << (words - 1).bit_length() if words > 1 else 1
    block_w = min(tr_cfg.block_size, max(TRANSFER_MIN_BLOCK_WORDS, pow2_words))
    eff_tile_bytes = min(max(4, inputs.max_slot_bytes), block_w * 4)
    num_mps = resolve_multiprocessor_count(target, inputs.num_multiprocessors)
    return SlotCacheTransferPlan(
        block_words=block_w,
        num_warps=tr_cfg.num_warps,
        max_grid=_transfer_max_grid(
            num_mps, has_host=inputs.has_host, eff_tile_bytes=eff_tile_bytes
        ),
        use_pdl=_effective_pdl(use_pdl, inputs),
    )


class SlotCachePlannerBase[ArchT: _SlotCacheArchTable]:
    """Shared per-stage planner mixin for vendor cache backends."""

    _multi_warp_cm: str = ""
    _single_cta_maxnreg: int | None = None

    def __init__(self, arch: ArchT | None = None) -> None:
        self._arch = arch

    def _resolve_arch(self, target: AcceleratorTarget) -> ArchT:
        raise NotImplementedError

    def _target_use_pdl(self, target: AcceleratorTarget) -> bool:
        del target
        return False

    def plan_ewma(self, target: AcceleratorTarget, inputs: SlotCacheInputs) -> SlotCacheEwmaPlan:
        """Resolve EWMA ``SlotDirectory`` planner config for ``target``."""
        arch = self._resolve_arch(target)
        return build_ewma_plan(
            arch.ewma,
            inputs,
            use_pdl=self._target_use_pdl(target),
            multi_warp_cm=self._multi_warp_cm,
            single_cta_maxnreg=self._single_cta_maxnreg,
        )

    def plan_s3_fifo(
        self, target: AcceleratorTarget, inputs: SlotCacheInputs
    ) -> SlotCacheS3FifoPlan:
        """Resolve S3-FIFO ``SlotDirectory`` fetch and put planner config for ``target``."""
        arch = self._resolve_arch(target)
        return build_s3_fifo_plan(
            arch.s3_fifo,
            inputs,
            use_pdl=self._target_use_pdl(target),
            multi_warp_cm=self._multi_warp_cm,
            single_cta_maxnreg=self._single_cta_maxnreg,
        )

    def plan_transfer(
        self, target: AcceleratorTarget, inputs: SlotCacheInputs
    ) -> SlotCacheTransferPlan:
        """Resolve bidirectional ``HostMailbox`` slab-exchange config for ``target``."""
        arch = self._resolve_arch(target)
        return build_transfer_plan(
            arch.transfer, target, inputs, use_pdl=self._target_use_pdl(target)
        )


__all__ = [
    "SlotCachePlannerBase",
    "build_ewma_plan",
    "build_s3_fifo_plan",
    "build_transfer_plan",
]
