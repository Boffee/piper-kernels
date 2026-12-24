"""Shared GPU workload harnesses, exact parity checks, and spill probes for ``cache``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from types import ModuleType
from typing import Any

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig
from piper_kernels.cache._slot_cache.contracts import (
    HOST_MAILBOX_STATE_ELEMENTS,
    S3_FIFO_META_LEN,
    ExchangeSlabOperands,
    SlotCacheBackend,
)
from piper_kernels.cache._slot_cache.dispatch import (
    launch_build_wave_map,
    launch_directory_plan_fetch,
    launch_directory_plan_waves,
    launch_exchange_slabs,
    launch_s3_fifo_plan_fetch,
    launch_s3_fifo_plan_put,
)
from piper_kernels.cache._slot_cache.validation import ewma_state_len, s3_fifo_state_len

from .._v2 import prepare_fixed_field, register_fixed_stage
from ..engine import (
    StageDefinition,
    StageHarness,
    all_launched_spills,
    is_benchmarking,
    unaligned_spills,
)


def exact_tensor_parity(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Verify bit-exact directory/slot/byte equality for cache outputs."""
    return out.dtype == ref.dtype and out.shape == ref.shape and bool(torch.equal(ref, out))


def _snapshots(*tensors: torch.Tensor) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple((t, t.clone()) for t in tensors)


def _restore(snapshots: tuple[tuple[torch.Tensor, torch.Tensor], ...]) -> None:
    for dst, src in snapshots:
        dst.copy_(src)


@dataclass(frozen=True, slots=True)
class EwmaFixture:
    """Resettable synthetic GPU directory tensors for ``SlotDirectory`` EWMA planners."""

    requested_ids: torch.Tensor
    item_to_slot: torch.Tensor
    slot_to_item: torch.Tensor
    scratch_items: torch.Tensor
    ewma: torch.Tensor
    ewma_state: torch.Tensor
    out_miss_items: torch.Tensor
    out_dst_slots: torch.Tensor
    out_evicted_items: torch.Tensor
    out_num_misses: torch.Tensor
    wave_to_slot: torch.Tensor
    wave_miss_items: torch.Tensor
    wave_num_misses: torch.Tensor
    snapshots: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    max_promote: int

    def reset(self) -> None:
        _restore(self.snapshots)


@dataclass(frozen=True, slots=True)
class S3FifoFixture:
    """Resettable synthetic GPU directory tensors for host-less S3-FIFO planners."""

    ids: torch.Tensor
    item_to_slot: torch.Tensor
    slot_to_item: torch.Tensor
    scratch_items: torch.Tensor
    step: torch.Tensor
    s3_state: torch.Tensor
    s3_flags: torch.Tensor
    s3_stamp: torch.Tensor
    out_miss_items: torch.Tensor
    out_dst_slots: torch.Tensor
    out_evicted_items: torch.Tensor
    out_num_misses: torch.Tensor
    snapshots: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    max_promote: int

    def reset(self) -> None:
        _restore(self.snapshots)


@dataclass(frozen=True, slots=True)
class TransferFixture:
    """Deterministic ``cache_exchange_slabs_`` GPU byte-slab copy fixture."""

    slab: ExchangeSlabOperands
    ring_ptr: torch.Tensor
    mailbox_state: torch.Tensor
    scratch_ptrs: torch.Tensor
    slots: torch.Tensor
    num_ops: torch.Tensor
    max_items: int


def make_ewma_fixture(
    dev: torch.device,
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int,
    num_requested: int,
    seed: int,
) -> EwmaFixture:
    """Build a deterministic resettable ``SlotDirectory`` EWMA fixture."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    item_to_slot = torch.full((num_items,), -1, dtype=torch.int32, device=dev)
    item_to_slot[:num_resident] = torch.arange(num_resident, dtype=torch.int32, device=dev)
    slot_to_item = torch.arange(num_resident, dtype=torch.int32, device=dev)
    scratch_items = torch.full((num_scratch,), -1, dtype=torch.int32, device=dev)
    ewma_cpu = torch.rand((num_items,), generator=gen, dtype=torch.float32)
    ewma_cpu[num_resident:] += 2.0
    ewma = ewma_cpu.to(dev)
    ewma_state = torch.zeros(
        (ewma_state_len(num_resident, num_scratch),), dtype=torch.int64, device=dev
    )
    ewma_state[2] = num_resident
    req = torch.randint(0, num_items, (num_requested,), generator=gen, dtype=torch.int32).to(dev)
    miss_cap = min(num_requested, num_items)
    wave_cnt = min(num_items - num_resident, num_scratch * 2)
    return EwmaFixture(
        requested_ids=req,
        item_to_slot=item_to_slot,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        ewma=ewma,
        ewma_state=ewma_state,
        out_miss_items=torch.empty((miss_cap,), dtype=torch.int32, device=dev),
        out_dst_slots=torch.empty((miss_cap,), dtype=torch.int32, device=dev),
        out_evicted_items=torch.empty((miss_cap,), dtype=torch.int32, device=dev),
        out_num_misses=torch.empty((1,), dtype=torch.int32, device=dev),
        wave_to_slot=torch.full((num_items,), -1, dtype=torch.int32, device=dev),
        wave_miss_items=torch.arange(
            num_resident, num_resident + wave_cnt, dtype=torch.int32, device=dev
        ),
        wave_num_misses=torch.tensor([wave_cnt], dtype=torch.int32, device=dev),
        snapshots=_snapshots(item_to_slot, slot_to_item, scratch_items, ewma, ewma_state),
        max_promote=min(num_requested, max(1, num_resident // 2)),
    )


def make_s3_fifo_fixture(
    dev: torch.device,
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int,
    num_ids: int,
    seed: int,
) -> S3FifoFixture:
    """Build a deterministic resettable host-less S3-FIFO fixture."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    item_to_slot = torch.full((num_items,), -1, dtype=torch.int32, device=dev)
    slot_to_item = torch.full((num_resident,), -1, dtype=torch.int32, device=dev)
    scratch_items = torch.full((num_scratch,), -1, dtype=torch.int32, device=dev)
    step = torch.zeros((1,), dtype=torch.int64, device=dev)
    s3_state = torch.full(
        (s3_fifo_state_len(num_items, num_resident),), -1, dtype=torch.int32, device=dev
    )
    s3_state[:S3_FIFO_META_LEN].zero_()
    if num_resident > 0:
        s3_state[S3_FIFO_META_LEN : S3_FIFO_META_LEN + num_resident].copy_(
            torch.arange(num_resident - 1, -1, -1, dtype=torch.int32, device=dev)
        )
        s3_state[9] = num_resident
    s3_flags = torch.zeros((num_items,), dtype=torch.uint8, device=dev)
    s3_stamp = torch.zeros((num_resident,), dtype=torch.int64, device=dev)
    ids = torch.randint(0, num_items, (num_ids,), generator=gen, dtype=torch.int32).to(dev)
    plan_cap = min(num_ids, num_items)
    return S3FifoFixture(
        ids=ids,
        item_to_slot=item_to_slot,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        step=step,
        s3_state=s3_state,
        s3_flags=s3_flags,
        s3_stamp=s3_stamp,
        out_miss_items=torch.empty((plan_cap,), dtype=torch.int32, device=dev),
        out_dst_slots=torch.empty((plan_cap,), dtype=torch.int32, device=dev),
        out_evicted_items=torch.empty((plan_cap,), dtype=torch.int32, device=dev),
        out_num_misses=torch.empty((1,), dtype=torch.int32, device=dev),
        snapshots=_snapshots(
            item_to_slot,
            slot_to_item,
            scratch_items,
            step,
            s3_state,
            s3_flags,
            s3_stamp,
        ),
        max_promote=num_ids,
    )


def make_transfer_fixture(
    dev: torch.device,
    *,
    num_slots: int,
    slot_bytes: int,
    seed: int,
) -> TransferFixture:
    """Build a deterministic GPU slab-exchange fixture (VRAM put_sources path)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    device_slab = torch.zeros((num_slots, slot_bytes), dtype=torch.uint8, device=dev)
    put_src = torch.randint(1, 256, (num_slots, slot_bytes), generator=gen, dtype=torch.uint8).to(
        dev
    )
    slab = ExchangeSlabOperands(
        slab=device_slab,
        slot_offsets=None,
        slot_bytes=slot_bytes,
        slab_stride=slot_bytes,
        put_source=put_src,
        put_stride=slot_bytes,
    )
    max_items = 64
    return TransferFixture(
        slab=slab,
        ring_ptr=torch.zeros((1,), dtype=torch.int64, device=dev),
        mailbox_state=torch.zeros((HOST_MAILBOX_STATE_ELEMENTS,), dtype=torch.int64, device=dev),
        scratch_ptrs=torch.zeros((6, max_items), dtype=torch.int64, device=dev),
        slots=torch.arange(num_slots, dtype=torch.int32, device=dev),
        num_ops=torch.tensor([num_slots], dtype=torch.int32, device=dev),
        max_items=max_items,
    )


def run_directory_plan_fetch(
    fix: EwmaFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    with_evict_out: bool = True,
    item_tier: torch.Tensor | None = None,
    tier_ranges: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_directory_plan_fetch`` with ``backend``."""
    fix.reset()
    return launch_directory_plan_fetch(
        requested_ids_flat=fix.requested_ids,
        item_to_slot=fix.item_to_slot,
        slot_to_item=fix.slot_to_item,
        scratch_items=fix.scratch_items,
        ewma=fix.ewma,
        ewma_state=fix.ewma_state,
        item_tier=item_tier,
        tier_ranges=tier_ranges,
        out_miss_items=fix.out_miss_items,
        out_dst_slots=fix.out_dst_slots,
        out_evicted_items=fix.out_evicted_items if with_evict_out else None,
        out_num_misses=fix.out_num_misses,
        slot_base=0,
        item_offset=0,
        item_count=int(fix.item_to_slot.shape[0]),
        promote=True,
        max_promote=fix.max_promote,
        decay=0.99,
        hysteresis=1.05,
        target=target,
        backend=backend,
    )


def run_directory_plan_waves(
    fix: EwmaFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    item_tier: torch.Tensor | None = None,
    num_tiers: int = 1,
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_directory_plan_waves`` with ``backend``."""
    fix.reset()
    launch_directory_plan_waves(
        requested_ids_flat=fix.requested_ids,
        item_to_slot=fix.item_to_slot,
        scratch_items=fix.scratch_items,
        ewma=fix.ewma,
        ewma_state=fix.ewma_state,
        item_tier=item_tier,
        out_miss_items=fix.out_miss_items,
        out_num_misses=fix.out_num_misses,
        num_resident=int(fix.slot_to_item.shape[0]),
        slot_base=0,
        num_tiers=num_tiers,
        item_offset=0,
        item_count=int(fix.item_to_slot.shape[0]),
        update_stats=True,
        decay=0.99,
        target=target,
        backend=backend,
    )
    return fix.out_miss_items


def run_build_wave_map(
    fix: EwmaFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
) -> torch.Tensor:
    """Execute ``launch_build_wave_map`` with ``backend``."""
    launch_build_wave_map(
        miss_items=fix.wave_miss_items,
        num_misses=fix.wave_num_misses,
        wave_to_slot=fix.wave_to_slot,
        num_resident=int(fix.slot_to_item.shape[0]),
        num_scratch=int(fix.scratch_items.shape[0]),
        slot_base=0,
        wave=0,
        double_buffer=False,
        target=target,
        backend=backend,
    )
    return fix.wave_to_slot


def run_s3_fifo_fetch(
    fix: S3FifoFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
    with_evict_out: bool = True,
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_s3_fifo_plan_fetch`` with ``backend``."""
    fix.reset()
    return launch_s3_fifo_plan_fetch(
        requested_ids_flat=fix.ids,
        item_to_slot=fix.item_to_slot,
        slot_to_item=fix.slot_to_item,
        scratch_items=fix.scratch_items,
        step=fix.step,
        s3_state=fix.s3_state,
        s3_flags=fix.s3_flags,
        s3_stamp=fix.s3_stamp,
        out_miss_items=fix.out_miss_items,
        out_dst_slots=fix.out_dst_slots,
        out_evicted_items=fix.out_evicted_items if with_evict_out else None,
        out_num_misses=fix.out_num_misses,
        slot_base=0,
        item_offset=0,
        item_count=int(fix.item_to_slot.shape[0]),
        promote=True,
        max_promote=fix.max_promote,
        use_pdl=use_pdl,
        target=target,
        backend=backend,
    )


def run_s3_fifo_put(
    fix: S3FifoFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_s3_fifo_plan_put`` with ``backend``."""
    fix.reset()
    return launch_s3_fifo_plan_put(
        item_ids_flat=fix.ids,
        item_to_slot=fix.item_to_slot,
        slot_to_item=fix.slot_to_item,
        scratch_items=fix.scratch_items,
        step=fix.step,
        s3_state=fix.s3_state,
        s3_flags=fix.s3_flags,
        s3_stamp=fix.s3_stamp,
        out_src_indices=fix.out_miss_items,
        out_dst_slots=fix.out_dst_slots,
        out_evict_items=fix.out_evicted_items,
        out_num_ops=fix.out_num_misses,
        slot_base=0,
        item_offset=0,
        item_count=int(fix.item_to_slot.shape[0]),
        admit=True,
        use_pdl=use_pdl,
        target=target,
        backend=backend,
    )


def run_exchange_slabs(
    fix: TransferFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    slabs_override: tuple[ExchangeSlabOperands, ...] | None = None,
    with_host_swap: bool = False,
) -> torch.Tensor:
    """Reset device slab on-stream, run ``launch_exchange_slabs``, and return device slab."""
    slabs = (fix.slab,) if slabs_override is None else slabs_override
    if not is_benchmarking():
        for s in slabs:
            s.slab.zero_()
    n_slots = int(fix.slots.shape[0])
    host_items = fix.slots if with_host_swap else None
    launch_exchange_slabs(
        slabs,
        ring_ptr=fix.ring_ptr,
        mailbox_state=fix.mailbox_state,
        scratch_ptrs=fix.scratch_ptrs,
        fetch_items=host_items,
        evict_items=host_items,
        slots=fix.slots,
        src_indices=None,
        num_ops=fix.num_ops,
        num_vram_slots=n_slots,
        plan_cap=n_slots,
        num_item_bytes=n_slots if any(s.item_bytes is not None for s in slabs) else 0,
        num_put_rows=n_slots,
        num_ring_slots=2,
        max_items=fix.max_items,
        max_slabs=3,
        slot_start=0,
        slice_start=0,
        slice_len=min(n_slots, fix.max_items),
        tag=0,
        flags=0,
        timeout_ns=1_000_000_000,
        target=target,
        backend=backend,
    )
    return slabs[0].slab


def build_ewma_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[BlockConfig], SlotCacheBackend],
) -> StageHarness[str, BlockConfig]:
    """Build a V2 harness covering small/mid/large/multi-tile ``SlotDirectory`` EWMA planners."""
    fix_small = make_ewma_fixture(
        dev, num_items=256, num_resident=64, num_scratch=8, num_requested=16, seed=101
    )
    fix_mid = make_ewma_fixture(
        dev, num_items=301, num_resident=97, num_scratch=13, num_requested=33, seed=104
    )
    # Non-div16 single-tile (block_q=512) and multi-tile fixtures prevent div16 spill masking.
    fix_large = make_ewma_fixture(
        dev, num_items=513, num_resident=129, num_scratch=17, num_requested=100, seed=102
    )
    fix_multi = make_ewma_fixture(
        dev, num_items=1025, num_resident=257, num_scratch=33, num_requested=601, seed=103
    )
    multi_item_tier = (torch.arange(1025, dtype=torch.int32, device=dev) & 1).contiguous()
    multi_tier_ranges = torch.tensor([[0, 128], [128, 257]], dtype=torch.int32, device=dev)

    def spills(_shape: str, cfg: BlockConfig) -> int:
        be = make_be(cfg)
        # CI offline compile contract allows zero-scratch SGPR-to-VGPR spills on RDNA4.
        live = all_launched_spills(
            target,
            [
                lambda: run_directory_plan_fetch(fix_small, target, be),
                lambda: run_directory_plan_fetch(fix_mid, target, be),
                lambda: run_directory_plan_fetch(fix_large, target, be),
                lambda: run_directory_plan_fetch(fix_large, target, be, with_evict_out=False),
                lambda: run_directory_plan_fetch(fix_multi, target, be),
                lambda: run_directory_plan_fetch(
                    fix_multi,
                    target,
                    be,
                    with_evict_out=False,
                    item_tier=multi_item_tier,
                    tier_ranges=multi_tier_ranges,
                ),
                lambda: run_directory_plan_fetch(
                    fix_multi,
                    target,
                    be,
                    with_evict_out=True,
                    item_tier=multi_item_tier,
                    tier_ranges=multi_tier_ranges,
                ),
                lambda: run_directory_plan_waves(fix_small, target, be),
                lambda: run_directory_plan_waves(fix_large, target, be),
                lambda: run_directory_plan_waves(fix_multi, target, be),
                lambda: run_directory_plan_waves(
                    fix_multi, target, be, item_tier=multi_item_tier, num_tiers=2
                ),
                lambda: run_build_wave_map(fix_large, target, be),
            ],
            include_amd_sgpr=False,
        )

        # Match offline worst-case zero-spill contract (unaligned sliced views / attrs={})
        # across both single-tile (block_q=512) and multi-tile/multi-tier planners.
        def _run_unaligned() -> None:
            run_directory_plan_fetch(fix_large, target, be, with_evict_out=False)
            run_directory_plan_fetch(fix_multi, target, be, with_evict_out=False)
            run_directory_plan_fetch(
                fix_multi,
                target,
                be,
                with_evict_out=True,
                item_tier=multi_item_tier,
                tier_ranges=multi_tier_ranges,
            )

        stripped = unaligned_spills(
            target,
            _run_unaligned,
            widen_i64=None,
            include_amd_sgpr=False,
        )
        return max(live, stripped)

    def runners(_shape: str) -> list[Callable[[BlockConfig], torch.Tensor]]:
        return [
            lambda cfg: run_directory_plan_fetch(fix_small, target, make_be(cfg)),
            lambda cfg: run_directory_plan_fetch(fix_large, target, make_be(cfg)),
            lambda cfg: run_directory_plan_fetch(fix_multi, target, make_be(cfg)),
            lambda cfg: run_directory_plan_waves(fix_small, target, make_be(cfg)),
            lambda cfg: run_directory_plan_waves(fix_large, target, make_be(cfg)),
            lambda cfg: run_build_wave_map(fix_large, target, make_be(cfg)),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def build_s3_fifo_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[BlockConfig], SlotCacheBackend],
) -> StageHarness[str, BlockConfig]:
    """Build a V2 harness covering host-less S3-FIFO fetch and put planners."""
    fix_fetch = make_s3_fifo_fixture(
        dev, num_items=512, num_resident=128, num_scratch=16, num_ids=128, seed=201
    )
    fix_put = make_s3_fifo_fixture(
        dev, num_items=512, num_resident=128, num_scratch=16, num_ids=64, seed=202
    )
    pdl = target.supports_pdl

    def spills(_shape: str, cfg: BlockConfig) -> int:
        be = make_be(cfg)
        probes: list[Callable[[], object]] = [
            lambda: run_s3_fifo_fetch(fix_fetch, target, be, use_pdl=False),
            lambda: run_s3_fifo_fetch(fix_fetch, target, be, use_pdl=False, with_evict_out=False),
            lambda: run_s3_fifo_put(fix_put, target, be, use_pdl=False),
        ]
        if pdl:
            probes.extend(
                (
                    lambda: run_s3_fifo_fetch(fix_fetch, target, be, use_pdl=True),
                    lambda: run_s3_fifo_put(fix_put, target, be, use_pdl=True),
                )
            )
        # CI offline compile contract allows zero-scratch SGPR-to-VGPR spills on RDNA4.
        return all_launched_spills(target, probes, include_amd_sgpr=False)

    def runners(_shape: str) -> list[Callable[[BlockConfig], torch.Tensor]]:
        return [
            lambda cfg: run_s3_fifo_fetch(fix_fetch, target, make_be(cfg), use_pdl=pdl),
            lambda cfg: run_s3_fifo_put(fix_put, target, make_be(cfg), use_pdl=pdl),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def build_transfer_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[BlockConfig], SlotCacheBackend],
) -> StageHarness[str, BlockConfig]:
    """Build a V2 harness covering ``cache_exchange_slabs_`` slab geometry."""
    fix_small = make_transfer_fixture(dev, num_slots=16, slot_bytes=2048, seed=301)
    fix_med = make_transfer_fixture(dev, num_slots=32, slot_bytes=16384, seed=302)
    fix_large = make_transfer_fixture(dev, num_slots=32, slot_bytes=65536, seed=303)
    # 3-slab mixed probe (vec16 + offset/item_bytes + 4B unaligned) catches n_slabs=3 spills.
    n_s3 = int(fix_med.slots.shape[0])
    s3_offsets = torch.arange(n_s3, dtype=torch.int64, device=dev) * 16384
    s3_item_bytes = torch.full((n_s3,), 16384, dtype=torch.int32, device=dev)
    s3_unaligned_dst = torch.zeros((n_s3, 1020), dtype=torch.uint8, device=dev)
    s3_unaligned_src = torch.ones((n_s3, 1020), dtype=torch.uint8, device=dev)
    s3_unaligned_off = torch.arange(n_s3, dtype=torch.int64, device=dev) * 1020
    mixed_3slabs: tuple[ExchangeSlabOperands, ...] = (
        fix_med.slab,
        replace(fix_med.slab, slot_offsets=s3_offsets, item_bytes=s3_item_bytes),
        ExchangeSlabOperands(
            slab=s3_unaligned_dst,
            slot_offsets=s3_unaligned_off,
            slot_bytes=1020,
            slab_stride=1020,
            item_bytes=torch.full((n_s3,), 1020, dtype=torch.int32, device=dev),
            put_source=s3_unaligned_src,
            put_stride=1020,
        ),
    )

    def spills(_shape: str, cfg: BlockConfig) -> int:
        be = make_be(cfg)
        # CI offline compile contract allows zero-scratch SGPR-to-VGPR spills on RDNA4.
        # Host-swap probe uses warmup-only compilation (zero GPU launch, no host thread needed).
        return all_launched_spills(
            target,
            [
                lambda: run_exchange_slabs(fix_small, target, be),
                lambda: run_exchange_slabs(fix_med, target, be),
                lambda: run_exchange_slabs(fix_large, target, be),
                lambda: run_exchange_slabs(fix_med, target, be, slabs_override=mixed_3slabs),
                lambda: run_exchange_slabs(
                    fix_med, target, be, slabs_override=mixed_3slabs, with_host_swap=True
                ),
            ],
            include_amd_sgpr=False,
        )

    def runners(_shape: str) -> list[Callable[[BlockConfig], torch.Tensor]]:
        return [
            lambda cfg: run_exchange_slabs(fix_small, target, make_be(cfg)),
            lambda cfg: run_exchange_slabs(fix_med, target, make_be(cfg)),
            lambda cfg: run_exchange_slabs(fix_large, target, make_be(cfg)),
            lambda cfg: run_exchange_slabs(
                fix_med, target, make_be(cfg), slabs_override=mixed_3slabs
            ),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def register_shared_stages(
    *,
    backends: tuple[str, ...],
    tuning: ModuleType,
    make_backend: Callable[[Any], SlotCacheBackend],
    vendor_label: str,
) -> tuple[
    StageDefinition[str, BlockConfig],
    StageDefinition[str, BlockConfig],
    StageDefinition[str, BlockConfig],
]:
    """Register the 3 cross-vendor V2 ``BlockConfig`` cache stages for one backend."""
    return (
        register_fixed_stage(
            stage_id="slot_cache.ewma",
            backends=backends,
            description=(
                f"Tune {vendor_label} SlotDirectory EWMA fetch, wave-plan, and wave-map "
                "BlockConfig."
            ),
            tuning=tuning,
            stage_field="ewma",
            prepare=prepare_fixed_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="ewma",
                build_harness=build_ewma_harness,
            ),
            use_cuda_graph=False,
        ),
        register_fixed_stage(
            stage_id="slot_cache.s3_fifo",
            backends=backends,
            description=(
                f"Tune {vendor_label} S3-FIFO fetch and put directory planner BlockConfig."
            ),
            tuning=tuning,
            stage_field="s3_fifo",
            prepare=prepare_fixed_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="s3_fifo",
                build_harness=build_s3_fifo_harness,
            ),
            use_cuda_graph=False,
        ),
        register_fixed_stage(
            stage_id="slot_cache.transfer",
            backends=backends,
            description=(
                f"Tune {vendor_label} bidirectional HostMailbox byte-slab exchange BlockConfig."
            ),
            tuning=tuning,
            stage_field="transfer",
            prepare=prepare_fixed_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="transfer",
                build_harness=build_transfer_harness,
            ),
            use_cuda_graph=False,
        ),
    )


__all__ = [
    "EwmaFixture",
    "S3FifoFixture",
    "TransferFixture",
    "build_ewma_harness",
    "build_s3_fifo_harness",
    "build_transfer_harness",
    "exact_tensor_parity",
    "make_ewma_fixture",
    "make_s3_fifo_fixture",
    "make_transfer_fixture",
    "register_shared_stages",
    "run_build_wave_map",
    "run_directory_plan_fetch",
    "run_directory_plan_waves",
    "run_exchange_slabs",
    "run_s3_fifo_fetch",
    "run_s3_fifo_put",
]
