"""Shared GPU workload harnesses, exact parity checks, and spill probes for ``cache``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.cache._slot_cache._tuning import EwmaConfig, S3FifoConfig, TransferConfig
from piper_kernels.cache._slot_cache.contracts import (
    S3_FIFO_META_LEN,
    ScatterSlabOperands,
    SlotCacheBackend,
    UvaSlabOperands,
)
from piper_kernels.cache._slot_cache.dispatch import (
    launch_build_wave_map,
    launch_directory_plan_fetch,
    launch_directory_plan_waves,
    launch_s3_fifo_fetch_plan,
    launch_s3_fifo_put_plan,
    launch_scatter_slabs,
    launch_uva_put,
    launch_uva_transfer_slabs,
)
from piper_kernels.cache._slot_cache.kernels import (
    slot_cache_build_wave_map_kernel,
    slot_cache_directory_plan_fetch_kernel,
    slot_cache_directory_plan_waves_kernel,
    slot_cache_s3_fifo_fetch_kernel,
    slot_cache_s3_fifo_put_kernel,
    slot_cache_scatter_slabs_u32_kernel,
    slot_cache_uva_put_u32_kernel,
    slot_cache_uva_transfer_u32_kernel,
)
from piper_kernels.cache._slot_cache.validation import ewma_state_len, s3_fifo_state_len

from ..engine import (
    CandidateFamily,
    Refine,
    StageDefinition,
    StageHarness,
    VendorPlugin,
    is_benchmarking,
    max_kernel_spills,
)

EWMA_SPACE: tuple[CandidateFamily[EwmaConfig], ...] = (
    CandidateFamily(
        EwmaConfig,
        axes={
            "small_block_scan": (64, 128, 256),
            "small_warps": (1, 2),
            "large_block_scan": (256, 512),
            "large_warps": Refine((4, 8), coarse=4),
        },
    ),
)

S3_FIFO_SPACE: tuple[CandidateFamily[S3FifoConfig], ...] = (
    CandidateFamily(
        S3FifoConfig,
        axes={
            "block_w": (256, 512),
            "num_warps": (4, 8),
        },
    ),
)

TRANSFER_SPACE: tuple[CandidateFamily[TransferConfig], ...] = (
    CandidateFamily(
        TransferConfig,
        axes={
            "small_warps": (2, 4),
            "medium_block_words": (512, 1024),
            "large_block_words": (2048, 4096),
            "large_warps": (4, 8),
            "max_grid": Refine((256, 512, 1024), coarse=512),
            "scatter_max_grid": Refine((8, 16, 32), coarse=16),
        },
    ),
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
    """Resettable synthetic GPU directory tensors for inclusive S3-FIFO fetch/put."""

    ids: torch.Tensor
    item_to_slot: torch.Tensor
    item_to_host: torch.Tensor
    slot_to_item: torch.Tensor
    scratch_items: torch.Tensor
    step: torch.Tensor
    s3_state: torch.Tensor
    s3_flags: torch.Tensor
    s3_stamp: torch.Tensor
    snapshots: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    num_host_slots: int
    max_promote: int

    def reset(self) -> None:
        _restore(self.snapshots)


@dataclass(frozen=True, slots=True)
class TransferFixture:
    """Deterministic UVA transfer, write-through put, or scatter fixture."""

    slab: UvaSlabOperands
    copy_host_ids: torch.Tensor
    copy_dev_slots: torch.Tensor
    num_copies: torch.Tensor
    max_copies: int
    dev_zeros: torch.Tensor
    src: torch.Tensor | None = None
    copy_src_ids: torch.Tensor | None = None
    host_verify: torch.Tensor | None = None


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
    """Build a deterministic resettable inclusive S3-FIFO fixture."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    item_to_slot = torch.full((num_items,), -1, dtype=torch.int32, device=dev)
    item_to_host = torch.arange(num_items, dtype=torch.int32, device=dev)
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
    return S3FifoFixture(
        ids=ids,
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        step=step,
        s3_state=s3_state,
        s3_flags=s3_flags,
        s3_stamp=s3_stamp,
        snapshots=_snapshots(
            item_to_slot,
            item_to_host,
            slot_to_item,
            scratch_items,
            step,
            s3_state,
            s3_flags,
            s3_stamp,
        ),
        num_host_slots=num_items,
        max_promote=num_ids,
    )


def make_transfer_fixture(
    dev: torch.device,
    *,
    num_slots: int,
    slot_bytes: int,
    with_src: bool,
    seed: int,
) -> TransferFixture:
    """Build a deterministic UVA gather, write-through put, or scatter slab fixture."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pin = dev.type == "cuda"
    host = torch.randint(1, 256, (num_slots, slot_bytes), generator=gen, dtype=torch.uint8)
    if pin:
        host = host.pin_memory()
    device_slab = torch.zeros((num_slots, slot_bytes), dtype=torch.uint8, device=dev)
    dev_zeros = torch.zeros_like(device_slab)
    slab = UvaSlabOperands(
        host=host,
        device=device_slab,
        host_offsets=None,
        device_offsets=None,
        slot_bytes=slot_bytes,
        host_stride=slot_bytes,
        dev_stride=slot_bytes,
    )
    copy_ids = torch.arange(num_slots, dtype=torch.int32, device=dev)
    num_copies = torch.tensor([num_slots], dtype=torch.int32, device=dev)
    src: torch.Tensor | None = None
    copy_src_ids: torch.Tensor | None = None
    host_verify: torch.Tensor | None = None
    if with_src:
        src = torch.randint(1, 256, (num_slots, slot_bytes), generator=gen, dtype=torch.uint8).to(
            dev
        )
        copy_src_ids = copy_ids
        host_verify = torch.empty_like(device_slab)
    return TransferFixture(
        slab=slab,
        copy_host_ids=copy_ids,
        copy_dev_slots=copy_ids,
        num_copies=num_copies,
        max_copies=num_slots,
        dev_zeros=dev_zeros,
        src=src,
        copy_src_ids=copy_src_ids,
        host_verify=host_verify,
    )


def _s3_fifo_fetch(
    fix: S3FifoFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    fix.reset()
    return launch_s3_fifo_fetch_plan(
        requested_ids_flat=fix.ids,
        item_to_slot=fix.item_to_slot,
        item_to_host=fix.item_to_host,
        slot_to_item=fix.slot_to_item,
        scratch_items=fix.scratch_items,
        step=fix.step,
        s3_state=fix.s3_state,
        s3_flags=fix.s3_flags,
        s3_stamp=fix.s3_stamp,
        num_host_slots=fix.num_host_slots,
        slot_base=0,
        promote=True,
        max_promote=fix.max_promote,
        use_pdl=use_pdl,
        target=target,
        backend=backend,
    )


def run_directory_plan_fetch(
    fix: EwmaFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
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
        item_tier=None,
        tier_ranges=None,
        out_miss_items=fix.out_miss_items,
        out_dst_slots=fix.out_dst_slots,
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
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_directory_plan_waves`` with ``backend``."""
    fix.reset()
    launch_directory_plan_waves(
        requested_ids_flat=fix.requested_ids,
        item_to_slot=fix.item_to_slot,
        scratch_items=fix.scratch_items,
        ewma=fix.ewma,
        ewma_state=fix.ewma_state,
        item_tier=None,
        out_miss_items=fix.out_miss_items,
        out_num_misses=fix.out_num_misses,
        num_resident=int(fix.slot_to_item.shape[0]),
        slot_base=0,
        num_tiers=1,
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
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_s3_fifo_fetch_plan`` with ``backend``."""
    return _s3_fifo_fetch(fix, target, backend, use_pdl=use_pdl)[3]


def run_s3_fifo_put(
    fix: S3FifoFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_s3_fifo_put_plan`` with ``backend``."""
    fix.reset()
    _, _, _, _, out_slots, _ = launch_s3_fifo_put_plan(
        item_ids_flat=fix.ids,
        item_to_slot=fix.item_to_slot,
        item_to_host=fix.item_to_host,
        slot_to_item=fix.slot_to_item,
        scratch_items=fix.scratch_items,
        step=fix.step,
        s3_state=fix.s3_state,
        s3_flags=fix.s3_flags,
        s3_stamp=fix.s3_stamp,
        num_host_slots=fix.num_host_slots,
        slot_base=0,
        admit=True,
        use_pdl=use_pdl,
        target=target,
        backend=backend,
    )
    return out_slots


def run_uva_transfer(
    fix: TransferFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Reset device slab on-stream, run ``launch_uva_transfer_slabs``, and return device slab."""
    if not is_benchmarking():
        fix.slab.device.zero_()
    launch_uva_transfer_slabs(
        (fix.slab,),
        copy_host_ids=fix.copy_host_ids,
        copy_dev_slots=fix.copy_dev_slots,
        num_copies=fix.num_copies,
        max_copies=fix.max_copies,
        use_pdl=use_pdl,
        target=target,
        backend=backend,
    )
    return fix.slab.device


def run_uva_put(
    fix: TransferFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Reset device and host slabs on-stream, run ``launch_uva_put``, and return both slabs."""
    assert fix.src is not None
    assert fix.copy_src_ids is not None
    assert fix.host_verify is not None
    verifying = not is_benchmarking()
    if verifying:
        fix.slab.device.zero_()
        fix.slab.host.copy_(fix.dev_zeros, non_blocking=True)
    launch_uva_put(
        src=fix.src,
        host=fix.slab.host,
        device=fix.slab.device,
        host_offsets=fix.slab.host_offsets,
        device_offsets=fix.slab.device_offsets,
        slot_bytes=fix.slab.slot_bytes,
        src_row_stride_bytes=int(fix.slab.slot_bytes),
        host_row_stride_bytes=fix.slab.host_stride,
        device_row_stride_bytes=fix.slab.dev_stride,
        copy_src_ids=fix.copy_src_ids,
        copy_host_ids=fix.copy_host_ids,
        copy_dev_slots=fix.copy_dev_slots,
        num_copies=fix.num_copies,
        max_copies=fix.max_copies,
        use_pdl=use_pdl,
        target=target,
        backend=backend,
    )
    if verifying:
        fix.host_verify.copy_(fix.slab.host, non_blocking=True)
        return torch.stack((fix.slab.device, fix.host_verify))
    return fix.slab.device


def run_scatter_slabs(
    fix: TransferFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
) -> torch.Tensor:
    """Reset device slab on-stream, run ``launch_scatter_slabs``, and return device slab."""
    if not is_benchmarking():
        fix.slab.device.zero_()
    scatter_op = ScatterSlabOperands(
        src=fix.slab.host,
        dst=fix.slab.device,
        dst_offsets=None,
        slot_bytes=fix.slab.slot_bytes,
        src_stride=fix.slab.host_stride,
        dst_stride=fix.slab.dev_stride,
    )
    launch_scatter_slabs(
        (scatter_op,),
        item_ids=None,
        dst_slots=fix.copy_dev_slots,
        num_items=fix.num_copies,
        num_dst_slots=fix.max_copies,
        plan_cap=fix.max_copies,
        num_item_bytes=0,
        dst_slot_start=0,
        slice_start=0,
        slice_len=fix.max_copies,
        target=target,
        backend=backend,
    )
    return fix.slab.device


def build_ewma_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[EwmaConfig], SlotCacheBackend],
) -> StageHarness[str, EwmaConfig]:
    """Build a Model C harness covering small/large ``SlotDirectory`` EWMA planners."""
    fix_small = make_ewma_fixture(
        dev, num_items=256, num_resident=64, num_scratch=8, num_requested=16, seed=101
    )
    fix_large = make_ewma_fixture(
        dev, num_items=512, num_resident=128, num_scratch=16, num_requested=256, seed=102
    )

    def spills(_shape: str, cfg: EwmaConfig) -> int:
        be = make_be(cfg)
        return max_kernel_spills(
            target,
            [
                (
                    slot_cache_directory_plan_fetch_kernel,
                    [
                        lambda: run_directory_plan_fetch(fix_small, target, be),
                        lambda: run_directory_plan_fetch(fix_large, target, be),
                    ],
                ),
                (
                    slot_cache_directory_plan_waves_kernel,
                    [
                        lambda: run_directory_plan_waves(fix_small, target, be),
                        lambda: run_directory_plan_waves(fix_large, target, be),
                    ],
                ),
                (
                    slot_cache_build_wave_map_kernel,
                    lambda: run_build_wave_map(fix_large, target, be),
                ),
            ],
        )

    def runners(_shape: str) -> list[Callable[[EwmaConfig], torch.Tensor]]:
        return [
            lambda cfg: run_directory_plan_fetch(fix_small, target, make_be(cfg)),
            lambda cfg: run_directory_plan_fetch(fix_large, target, make_be(cfg)),
            lambda cfg: run_directory_plan_waves(fix_small, target, make_be(cfg)),
            lambda cfg: run_directory_plan_waves(fix_large, target, make_be(cfg)),
            lambda cfg: run_build_wave_map(fix_large, target, make_be(cfg)),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def build_s3_fifo_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[S3FifoConfig], SlotCacheBackend],
) -> StageHarness[str, S3FifoConfig]:
    """Build a Model C harness covering inclusive S3-FIFO fetch and write-through put."""
    fix_fetch = make_s3_fifo_fixture(
        dev, num_items=512, num_resident=128, num_scratch=16, num_ids=128, seed=201
    )
    fix_put = make_s3_fifo_fixture(
        dev, num_items=512, num_resident=128, num_scratch=16, num_ids=64, seed=202
    )

    def spills(_shape: str, cfg: S3FifoConfig) -> int:
        be = make_be(cfg)
        return max_kernel_spills(
            target,
            [
                (slot_cache_s3_fifo_fetch_kernel, lambda: run_s3_fifo_fetch(fix_fetch, target, be)),
                (slot_cache_s3_fifo_put_kernel, lambda: run_s3_fifo_put(fix_put, target, be)),
            ],
        )

    def runners(_shape: str) -> list[Callable[[S3FifoConfig], torch.Tensor]]:
        return [
            lambda cfg: run_s3_fifo_fetch(fix_fetch, target, make_be(cfg)),
            lambda cfg: run_s3_fifo_put(fix_put, target, make_be(cfg)),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def build_transfer_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[TransferConfig], SlotCacheBackend],
) -> StageHarness[str, TransferConfig]:
    """Build a Model C harness covering UVA gather, write-through put, and slab scatter."""
    fix_small = make_transfer_fixture(dev, num_slots=16, slot_bytes=2048, with_src=False, seed=301)
    fix_med = make_transfer_fixture(dev, num_slots=32, slot_bytes=16384, with_src=False, seed=302)
    fix_large = make_transfer_fixture(
        dev, num_slots=260, slot_bytes=65536, with_src=False, seed=303
    )
    fix_put = make_transfer_fixture(dev, num_slots=32, slot_bytes=16384, with_src=True, seed=304)
    # 16 slots * 4 tiles (at block_words=4096) = 64 tiles > 32 so scatter_max_grid 8/16/32 differ.
    fix_scatter = make_transfer_fixture(
        dev, num_slots=16, slot_bytes=65536, with_src=False, seed=305
    )

    def spills(_shape: str, cfg: TransferConfig) -> int:
        be = make_be(cfg)
        return max_kernel_spills(
            target,
            [
                (
                    slot_cache_uva_transfer_u32_kernel,
                    [
                        lambda: run_uva_transfer(fix_small, target, be),
                        lambda: run_uva_transfer(fix_med, target, be),
                        lambda: run_uva_transfer(fix_large, target, be),
                    ],
                ),
                (slot_cache_uva_put_u32_kernel, lambda: run_uva_put(fix_put, target, be)),
                (
                    slot_cache_scatter_slabs_u32_kernel,
                    lambda: run_scatter_slabs(fix_scatter, target, be),
                ),
            ],
        )

    def runners(_shape: str) -> list[Callable[[TransferConfig], torch.Tensor]]:
        return [
            lambda cfg: run_uva_transfer(fix_small, target, make_be(cfg)),
            lambda cfg: run_uva_transfer(fix_med, target, make_be(cfg)),
            lambda cfg: run_uva_transfer(fix_large, target, make_be(cfg)),
            lambda cfg: run_uva_put(fix_put, target, make_be(cfg)),
            lambda cfg: run_scatter_slabs(fix_scatter, target, make_be(cfg)),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def build_pdl_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[bool], SlotCacheBackend],
) -> StageHarness[str, bool]:
    """Build a Model C harness covering S3-FIFO -> UVA transfer and wave-plan -> wave-map PDL."""
    fix_s3 = make_s3_fifo_fixture(
        dev, num_items=256, num_resident=64, num_scratch=16, num_ids=64, seed=502
    )
    fix_tr = make_transfer_fixture(dev, num_slots=256, slot_bytes=16384, with_src=False, seed=503)
    fix_ewma = make_ewma_fixture(
        dev, num_items=512, num_resident=128, num_scratch=16, num_requested=128, seed=504
    )

    def _run_s3_pair(be: SlotCacheBackend) -> torch.Tensor:
        copy_h, copy_v, num_copies, out_slots, max_copies = _s3_fifo_fetch(
            fix_s3, target, be, use_pdl=True
        )
        launch_uva_transfer_slabs(
            (fix_tr.slab,),
            copy_host_ids=copy_h,
            copy_dev_slots=copy_v,
            num_copies=num_copies,
            max_copies=max_copies,
            use_pdl=True,
            target=target,
            backend=be,
        )
        return out_slots

    def _run_waves_pair(be: SlotCacheBackend) -> torch.Tensor:
        run_directory_plan_waves(fix_ewma, target, be)
        launch_build_wave_map(
            miss_items=fix_ewma.out_miss_items,
            num_misses=fix_ewma.out_num_misses,
            wave_to_slot=fix_ewma.wave_to_slot,
            num_resident=int(fix_ewma.slot_to_item.shape[0]),
            num_scratch=int(fix_ewma.scratch_items.shape[0]),
            slot_base=0,
            wave=0,
            double_buffer=False,
            target=target,
            backend=be,
        )
        return fix_ewma.wave_to_slot

    def spills(_shape: str, on: bool) -> int:
        be = make_be(on)
        return max_kernel_spills(
            target,
            [
                (
                    slot_cache_s3_fifo_fetch_kernel,
                    lambda: run_s3_fifo_fetch(fix_s3, target, be, use_pdl=True),
                ),
                (
                    slot_cache_uva_transfer_u32_kernel,
                    lambda: run_uva_transfer(fix_tr, target, be, use_pdl=True),
                ),
                (
                    slot_cache_directory_plan_waves_kernel,
                    lambda: run_directory_plan_waves(fix_ewma, target, be),
                ),
                (
                    slot_cache_build_wave_map_kernel,
                    lambda: run_build_wave_map(fix_ewma, target, be),
                ),
            ],
        )

    def runners(_shape: str) -> list[Callable[[bool], torch.Tensor]]:
        return [
            lambda on: _run_s3_pair(make_be(on)),
            lambda on: _run_waves_pair(make_be(on)),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def register_shared_stages[ArchT, BackendT: SlotCacheBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    vendor_label: str,
) -> tuple[
    StageDefinition[str, EwmaConfig],
    StageDefinition[str, S3FifoConfig],
    StageDefinition[str, TransferConfig],
]:
    """Register the 3 cross-vendor cache Model C stages for one accelerator backend."""
    return (
        vendor.register_field_stage(
            stage_id="slot_cache.ewma",
            description=(
                f"Tune {vendor_label} SlotDirectory EWMA fetch, wave-plan, and wave-map scan "
                "blocks and warps."
            ),
            patch_field="ewma",
            space=EWMA_SPACE,
            prepare=vendor.prepare_field("ewma", build_ewma_harness),
        ),
        vendor.register_field_stage(
            stage_id="slot_cache.s3_fifo",
            description=(
                f"Tune {vendor_label} S3-FIFO fetch and put directory planner width and warps."
            ),
            patch_field="s3_fifo",
            space=S3_FIFO_SPACE,
            prepare=vendor.prepare_field("s3_fifo", build_s3_fifo_harness),
        ),
        vendor.register_field_stage(
            stage_id="slot_cache.transfer",
            description=(
                f"Tune {vendor_label} UVA byte-slab transfer, write-through, and scatter block "
                "widths, warps, and grid caps."
            ),
            patch_field="transfer",
            space=TRANSFER_SPACE,
            spill_key=lambda _s, c: (
                c.small_warps,
                c.medium_block_words,
                c.large_block_words,
                c.large_warps,
            ),
            prepare=vendor.prepare_field("transfer", build_transfer_harness),
        ),
    )


__all__ = [
    "EWMA_SPACE",
    "S3_FIFO_SPACE",
    "TRANSFER_SPACE",
    "EwmaFixture",
    "S3FifoFixture",
    "TransferFixture",
    "build_ewma_harness",
    "build_pdl_harness",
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
    "run_s3_fifo_fetch",
    "run_s3_fifo_put",
    "run_scatter_slabs",
    "run_uva_put",
    "run_uva_transfer",
]
