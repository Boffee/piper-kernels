"""Shared GPU workload harnesses, exact parity checks, and spill probes for ``SlotCache``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.cache._slot_cache._tuning import (
    EwmaConfig,
    S3FifoConfig,
    TransferConfig,
    WavesConfig,
)
from piper_kernels.cache._slot_cache.contracts import (
    S3_FIFO_META_LEN,
    SlotCacheBackend,
    UvaSlabOperands,
)
from piper_kernels.cache._slot_cache.dispatch import (
    launch_ewma_fetch_plan,
    launch_ewma_rebalance_plan,
    launch_plan_waves,
    launch_s3_fifo_fetch_plan,
    launch_s3_fifo_put_plan,
    launch_stage_wave_plan,
    launch_uva_put,
    launch_uva_transfer_slabs,
)
from piper_kernels.cache._slot_cache.kernels import (
    ewma_fetch_kernel,
    ewma_rebalance_kernel,
    plan_waves_kernel,
    s3_fifo_fetch_kernel,
    s3_fifo_put_kernel,
    stage_wave_plan_kernel,
    uva_put_u32_kernel,
    uva_transfer_u32_kernel,
)
from piper_kernels.cache._slot_cache.validation import ewma_state_len, s3_fifo_state_len

from ..engine import CandidateFamily, Refine, StageHarness, triton_spills

EWMA_SPACE: tuple[CandidateFamily[EwmaConfig], ...] = (
    CandidateFamily(
        EwmaConfig,
        axes={
            "small_block_scan": (64, 128, 256),
            "small_warps": (1, 2),
            "large_block_scan": (256, 512),
            "large_warps": Refine((4, 8), coarse=4),
            "rebalance_block": (256, 512),
            "rebalance_warps": Refine((4, 8), coarse=8),
        },
    ),
)

S3_FIFO_SPACE: tuple[CandidateFamily[S3FifoConfig], ...] = (
    CandidateFamily(
        S3FifoConfig,
        axes={
            "block": (256, 512),
            "batch_w": (256, 512),
            "scan_w": (256, 512),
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
        },
    ),
)

WAVES_SPACE: tuple[CandidateFamily[WavesConfig], ...] = (
    CandidateFamily(
        WavesConfig,
        axes={
            "plan_small_block_scan": (64, 128),
            "plan_small_warps": (1, 2),
            "plan_large_block_scan": (256, 512),
            "plan_large_warps": Refine((4, 8), coarse=4),
            "stage_block": (256, 512),
            "stage_warps": Refine((1, 2), coarse=1),
        },
    ),
)


def exact_tensor_parity(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Verify bit-exact directory/slot/byte equality for ``SlotCache`` outputs."""
    return out.dtype == ref.dtype and out.shape == ref.shape and bool(torch.equal(ref, out))


@dataclass(frozen=True, slots=True)
class EwmaFixture:
    """Resettable synthetic GPU directory tensors for EWMA fetch/rebalance benchmarking."""

    requested_ids: torch.Tensor
    item_to_slot: torch.Tensor
    item_to_host: torch.Tensor
    slot_to_item: torch.Tensor
    scratch_items: torch.Tensor
    ewma: torch.Tensor
    hit_count: torch.Tensor
    step: torch.Tensor
    ewma_state: torch.Tensor
    init_item_to_slot: torch.Tensor
    init_item_to_host: torch.Tensor
    init_slot_to_item: torch.Tensor
    init_scratch_items: torch.Tensor
    init_ewma: torch.Tensor
    init_hit_count: torch.Tensor
    init_step: torch.Tensor
    init_ewma_state: torch.Tensor
    num_host_slots: int
    max_promote: int

    def reset(self) -> None:
        self.item_to_slot.copy_(self.init_item_to_slot)
        self.item_to_host.copy_(self.init_item_to_host)
        self.slot_to_item.copy_(self.init_slot_to_item)
        self.scratch_items.copy_(self.init_scratch_items)
        self.ewma.copy_(self.init_ewma)
        self.hit_count.copy_(self.init_hit_count)
        self.step.copy_(self.init_step)
        self.ewma_state.copy_(self.init_ewma_state)


@dataclass(frozen=True, slots=True)
class S3FifoFixture:
    """Resettable synthetic GPU directory tensors for S3-FIFO fetch/put benchmarking."""

    ids: torch.Tensor
    item_to_slot: torch.Tensor
    item_to_host: torch.Tensor
    slot_to_item: torch.Tensor
    scratch_items: torch.Tensor
    step: torch.Tensor
    s3_state: torch.Tensor
    s3_flags: torch.Tensor
    s3_stamp: torch.Tensor
    init_item_to_slot: torch.Tensor
    init_item_to_host: torch.Tensor
    init_slot_to_item: torch.Tensor
    init_scratch_items: torch.Tensor
    init_step: torch.Tensor
    init_s3_state: torch.Tensor
    init_s3_flags: torch.Tensor
    init_s3_stamp: torch.Tensor
    num_host_slots: int
    max_promote: int

    def reset(self) -> None:
        self.item_to_slot.copy_(self.init_item_to_slot)
        self.item_to_host.copy_(self.init_item_to_host)
        self.slot_to_item.copy_(self.init_slot_to_item)
        self.scratch_items.copy_(self.init_scratch_items)
        self.step.copy_(self.init_step)
        self.s3_state.copy_(self.init_s3_state)
        self.s3_flags.copy_(self.init_s3_flags)
        self.s3_stamp.copy_(self.init_s3_stamp)


@dataclass(frozen=True, slots=True)
class TransferFixture:
    """Deterministic UVA transfer or write-through fixture."""

    slab: UvaSlabOperands
    copy_host_ids: torch.Tensor
    copy_dev_slots: torch.Tensor
    num_copies: torch.Tensor
    max_copies: int
    src: torch.Tensor | None = None
    copy_src_ids: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class WavesFixture:
    """Resettable synthetic GPU tensors for ``plan_waves`` and ``stage_wave_plan``."""

    requested_ids: torch.Tensor
    item_to_slot: torch.Tensor
    item_to_host: torch.Tensor
    scratch_items: torch.Tensor
    ewma: torch.Tensor
    hit_count: torch.Tensor
    step: torch.Tensor
    ewma_state: torch.Tensor
    miss_items: torch.Tensor
    num_misses: torch.Tensor
    wave_to_slot: torch.Tensor
    init_item_to_slot: torch.Tensor
    init_scratch_items: torch.Tensor
    init_ewma: torch.Tensor
    init_hit_count: torch.Tensor
    init_step: torch.Tensor
    init_ewma_state: torch.Tensor
    num_resident: int
    num_scratch: int
    num_host_slots: int

    def reset(self) -> None:
        self.item_to_slot.copy_(self.init_item_to_slot)
        self.scratch_items.copy_(self.init_scratch_items)
        self.ewma.copy_(self.init_ewma)
        self.hit_count.copy_(self.init_hit_count)
        self.step.copy_(self.init_step)
        self.ewma_state.copy_(self.init_ewma_state)


def make_ewma_fixture(
    dev: torch.device,
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int,
    num_requested: int,
    seed: int,
) -> EwmaFixture:
    """Build a deterministic resettable EWMA fixture with hot offloaded challengers."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    item_to_slot = torch.full((num_items,), -1, dtype=torch.int32, device=dev)
    item_to_slot[:num_resident] = torch.arange(num_resident, dtype=torch.int32, device=dev)
    item_to_host = torch.arange(num_items, dtype=torch.int32, device=dev)
    slot_to_item = torch.arange(num_resident, dtype=torch.int32, device=dev)
    scratch_items = torch.full((num_scratch,), -1, dtype=torch.int32, device=dev)
    ewma_cpu = torch.rand((num_items,), generator=gen, dtype=torch.float32)
    # Ensure offloaded items have higher scores than some resident victims so rebalance/fetch work.
    ewma_cpu[num_resident:] += 2.0
    ewma = ewma_cpu.to(dev)
    hit_count = torch.zeros((num_items,), dtype=torch.int64, device=dev)
    step = torch.zeros((1,), dtype=torch.int64, device=dev)
    ewma_state = torch.zeros(
        (ewma_state_len(num_resident, num_scratch),), dtype=torch.int64, device=dev
    )
    ewma_state[1] = num_resident
    req = torch.randint(0, num_items, (num_requested,), generator=gen, dtype=torch.int32).to(dev)
    return EwmaFixture(
        requested_ids=req,
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        slot_to_item=slot_to_item,
        scratch_items=scratch_items,
        ewma=ewma,
        hit_count=hit_count,
        step=step,
        ewma_state=ewma_state,
        init_item_to_slot=item_to_slot.clone(),
        init_item_to_host=item_to_host.clone(),
        init_slot_to_item=slot_to_item.clone(),
        init_scratch_items=scratch_items.clone(),
        init_ewma=ewma.clone(),
        init_hit_count=hit_count.clone(),
        init_step=step.clone(),
        init_ewma_state=ewma_state.clone(),
        num_host_slots=num_items,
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
    """Build a deterministic resettable S3-FIFO fixture with an initialized free stack."""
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
        init_item_to_slot=item_to_slot.clone(),
        init_item_to_host=item_to_host.clone(),
        init_slot_to_item=slot_to_item.clone(),
        init_scratch_items=scratch_items.clone(),
        init_step=step.clone(),
        init_s3_state=s3_state.clone(),
        init_s3_flags=s3_flags.clone(),
        init_s3_stamp=s3_stamp.clone(),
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
    """Build a deterministic UVA gather or write-through slab fixture."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pin = dev.type == "cuda"
    host = torch.randint(0, 256, (num_slots, slot_bytes), generator=gen, dtype=torch.uint8)
    if pin:
        host = host.pin_memory()
    device_slab = torch.zeros((num_slots, slot_bytes), dtype=torch.uint8, device=dev)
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
    if with_src:
        src = torch.randint(0, 256, (num_slots, slot_bytes), generator=gen, dtype=torch.uint8).to(
            dev
        )
        copy_src_ids = copy_ids
    return TransferFixture(
        slab=slab,
        copy_host_ids=copy_ids,
        copy_dev_slots=copy_ids,
        num_copies=num_copies,
        max_copies=num_slots,
        src=src,
        copy_src_ids=copy_src_ids,
    )


def make_waves_fixture(
    dev: torch.device,
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int,
    num_requested: int,
    seed: int,
) -> WavesFixture:
    """Build a deterministic resettable wave-planning and staging fixture."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    item_to_slot = torch.full((num_items,), -1, dtype=torch.int32, device=dev)
    item_to_slot[:num_resident] = torch.arange(num_resident, dtype=torch.int32, device=dev)
    item_to_host = torch.arange(num_items, dtype=torch.int32, device=dev)
    scratch_items = torch.full((num_scratch,), -1, dtype=torch.int32, device=dev)
    ewma = torch.rand((num_items,), generator=gen, dtype=torch.float32).to(dev)
    hit_count = torch.zeros((num_items,), dtype=torch.int64, device=dev)
    step = torch.zeros((1,), dtype=torch.int64, device=dev)
    ewma_state = torch.zeros(
        (ewma_state_len(num_resident, num_scratch),), dtype=torch.int64, device=dev
    )
    req = torch.randint(0, num_items, (num_requested,), generator=gen, dtype=torch.int32).to(dev)
    miss_count = min(num_items - num_resident, num_scratch * 2)
    miss_items = torch.arange(
        num_resident, num_resident + miss_count, dtype=torch.int32, device=dev
    )
    num_misses = torch.tensor([miss_count], dtype=torch.int32, device=dev)
    wave_to_slot = torch.full((num_items,), -1, dtype=torch.int32, device=dev)
    return WavesFixture(
        requested_ids=req,
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        scratch_items=scratch_items,
        ewma=ewma,
        hit_count=hit_count,
        step=step,
        ewma_state=ewma_state,
        miss_items=miss_items,
        num_misses=num_misses,
        wave_to_slot=wave_to_slot,
        init_item_to_slot=item_to_slot.clone(),
        init_scratch_items=scratch_items.clone(),
        init_ewma=ewma.clone(),
        init_hit_count=hit_count.clone(),
        init_step=step.clone(),
        init_ewma_state=ewma_state.clone(),
        num_resident=num_resident,
        num_scratch=num_scratch,
        num_host_slots=num_items,
    )


def run_ewma_fetch(
    fix: EwmaFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_ewma_fetch_plan`` with ``backend``."""
    fix.reset()
    _, _, _, _, _, out_slots, _ = launch_ewma_fetch_plan(
        requested_ids_flat=fix.requested_ids,
        item_to_slot=fix.item_to_slot,
        item_to_host=fix.item_to_host,
        slot_to_item=fix.slot_to_item,
        scratch_items=fix.scratch_items,
        ewma=fix.ewma,
        hit_count=fix.hit_count,
        step=fix.step,
        ewma_state=fix.ewma_state,
        num_host_slots=fix.num_host_slots,
        slot_base=0,
        promote=True,
        max_promote=fix.max_promote,
        decay=0.99,
        hysteresis=1.05,
        is_exclusive=False,
        use_pdl=use_pdl,
        target=target,
        backend=backend,
    )
    return out_slots


def run_ewma_rebalance(
    fix: EwmaFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_ewma_rebalance_plan`` with ``backend``."""
    fix.reset()
    _, _, _, _, num_copies, _ = launch_ewma_rebalance_plan(
        item_to_slot=fix.item_to_slot,
        item_to_host=fix.item_to_host,
        slot_to_item=fix.slot_to_item,
        scratch_items=fix.scratch_items,
        ewma=fix.ewma,
        num_host_slots=fix.num_host_slots,
        slot_base=0,
        max_swaps=fix.max_promote,
        hysteresis=1.0,
        is_exclusive=False,
        use_pdl=use_pdl,
        target=target,
        backend=backend,
    )
    return num_copies


def run_s3_fifo_fetch(
    fix: S3FifoFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_s3_fifo_fetch_plan`` with ``backend``."""
    fix.reset()
    _, _, _, _, out_slots, _ = launch_s3_fifo_fetch_plan(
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
        is_exclusive=False,
        use_pdl=use_pdl,
        target=target,
        backend=backend,
    )
    return out_slots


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
    """Execute ``launch_uva_transfer_slabs`` with ``backend`` and return the device slab."""
    launch_uva_transfer_slabs(
        (fix.slab,),
        copy_host_ids=fix.copy_host_ids,
        copy_dev_slots=fix.copy_dev_slots,
        copy_is_swap=None,
        num_copies=fix.num_copies,
        max_copies=fix.max_copies,
        allow_swap=False,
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
    """Execute ``launch_uva_put`` with ``backend`` and return the device slab."""
    assert fix.src is not None
    assert fix.copy_src_ids is not None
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
    return fix.slab.device


def run_plan_waves(
    fix: WavesFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_plan_waves`` with ``backend``."""
    fix.reset()
    miss_items, _ = launch_plan_waves(
        requested_ids_flat=fix.requested_ids,
        item_to_slot=fix.item_to_slot,
        item_to_host=fix.item_to_host,
        ewma=fix.ewma,
        hit_count=fix.hit_count,
        step=fix.step,
        ewma_state=fix.ewma_state,
        num_resident=fix.num_resident,
        num_scratch=fix.num_scratch,
        num_host_slots=fix.num_host_slots,
        slot_base=0,
        update_stats=True,
        decay=0.99,
        target=target,
        backend=backend,
    )
    return miss_items


def run_stage_wave(
    fix: WavesFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_stage_wave_plan`` with ``backend``."""
    fix.reset()
    launch_stage_wave_plan(
        miss_items=fix.miss_items,
        num_misses=fix.num_misses,
        item_to_slot=fix.item_to_slot,
        item_to_host=fix.item_to_host,
        scratch_items=fix.scratch_items,
        tier_table=None,
        wave_to_slot=fix.wave_to_slot,
        num_resident=fix.num_resident,
        num_host_slots=fix.num_host_slots,
        slot_base=0,
        wave=0,
        double_buffer=False,
        target=target,
        backend=backend,
    )
    return fix.wave_to_slot


def build_ewma_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[EwmaConfig], SlotCacheBackend],
) -> StageHarness[str, EwmaConfig]:
    """Build a Model C harness covering small/large EWMA fetch and rebalance."""
    is_amd = target.is_amd_hip
    fix_small = make_ewma_fixture(
        dev, num_items=256, num_resident=64, num_scratch=8, num_requested=16, seed=101
    )
    fix_large = make_ewma_fixture(
        dev, num_items=512, num_resident=128, num_scratch=16, num_requested=256, seed=102
    )
    fix_rebal = make_ewma_fixture(
        dev, num_items=512, num_resident=128, num_scratch=16, num_requested=64, seed=103
    )

    def spills(_shape: str, cfg: EwmaConfig) -> int:
        be = make_be(cfg)
        s_fetch = triton_spills(
            ewma_fetch_kernel,
            [
                lambda: run_ewma_fetch(fix_small, target, be),
                lambda: run_ewma_fetch(fix_large, target, be),
            ],
            include_amd_sgpr=is_amd,
        )
        s_rebal = triton_spills(
            ewma_rebalance_kernel,
            lambda: run_ewma_rebalance(fix_rebal, target, be),
            include_amd_sgpr=is_amd,
        )
        return max(s_fetch, s_rebal)

    def runners(_shape: str) -> list[Callable[[EwmaConfig], torch.Tensor]]:
        return [
            lambda cfg: run_ewma_fetch(fix_small, target, make_be(cfg)),
            lambda cfg: run_ewma_fetch(fix_large, target, make_be(cfg)),
            lambda cfg: run_ewma_rebalance(fix_rebal, target, make_be(cfg)),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def build_s3_fifo_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[S3FifoConfig], SlotCacheBackend],
) -> StageHarness[str, S3FifoConfig]:
    """Build a Model C harness covering S3-FIFO fetch and write-through put."""
    is_amd = target.is_amd_hip
    fix_fetch = make_s3_fifo_fixture(
        dev, num_items=512, num_resident=128, num_scratch=16, num_ids=128, seed=201
    )
    fix_put = make_s3_fifo_fixture(
        dev, num_items=512, num_resident=128, num_scratch=16, num_ids=64, seed=202
    )

    def spills(_shape: str, cfg: S3FifoConfig) -> int:
        be = make_be(cfg)
        s_fetch = triton_spills(
            s3_fifo_fetch_kernel,
            lambda: run_s3_fifo_fetch(fix_fetch, target, be),
            include_amd_sgpr=is_amd,
        )
        s_put = triton_spills(
            s3_fifo_put_kernel,
            lambda: run_s3_fifo_put(fix_put, target, be),
            include_amd_sgpr=is_amd,
        )
        return max(s_fetch, s_put)

    def runners(_shape: str) -> list[Callable[[S3FifoConfig], torch.Tensor]]:
        return [
            lambda cfg: run_s3_fifo_fetch(fix_fetch, target, make_be(cfg)),
            lambda cfg: run_s3_fifo_put(fix_put, target, make_be(cfg)),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def build_transfer_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[TransferConfig], SlotCacheBackend],
) -> StageHarness[str, TransferConfig]:
    """Build a Model C harness covering small, medium, large UVA gather and write-through put."""
    is_amd = target.is_amd_hip
    fix_small = make_transfer_fixture(dev, num_slots=16, slot_bytes=2048, with_src=False, seed=301)
    fix_med = make_transfer_fixture(dev, num_slots=32, slot_bytes=16384, with_src=False, seed=302)
    # 260 slots * 4 tiles (at block_words=4096) = 1040 tiles > 1024 so max_grid 256/512/1024 differ.
    fix_large = make_transfer_fixture(
        dev, num_slots=260, slot_bytes=65536, with_src=False, seed=303
    )
    fix_put = make_transfer_fixture(dev, num_slots=32, slot_bytes=16384, with_src=True, seed=304)

    def spills(_shape: str, cfg: TransferConfig) -> int:
        be = make_be(cfg)
        s_tr = triton_spills(
            uva_transfer_u32_kernel,
            [
                lambda: run_uva_transfer(fix_small, target, be),
                lambda: run_uva_transfer(fix_med, target, be),
                lambda: run_uva_transfer(fix_large, target, be),
            ],
            include_amd_sgpr=is_amd,
        )
        s_put = triton_spills(
            uva_put_u32_kernel,
            lambda: run_uva_put(fix_put, target, be),
            include_amd_sgpr=is_amd,
        )
        return max(s_tr, s_put)

    def runners(_shape: str) -> list[Callable[[TransferConfig], torch.Tensor]]:
        return [
            lambda cfg: run_uva_transfer(fix_small, target, make_be(cfg)),
            lambda cfg: run_uva_transfer(fix_med, target, make_be(cfg)),
            lambda cfg: run_uva_transfer(fix_large, target, make_be(cfg)),
            lambda cfg: run_uva_put(fix_put, target, make_be(cfg)),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def build_waves_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[WavesConfig], SlotCacheBackend],
) -> StageHarness[str, WavesConfig]:
    """Build a Model C harness covering small/large wave planning and transient wave staging."""
    is_amd = target.is_amd_hip
    fix_small = make_waves_fixture(
        dev, num_items=256, num_resident=64, num_scratch=16, num_requested=16, seed=401
    )
    fix_large = make_waves_fixture(
        dev, num_items=512, num_resident=128, num_scratch=32, num_requested=256, seed=402
    )
    fix_stage = make_waves_fixture(
        dev, num_items=512, num_resident=128, num_scratch=32, num_requested=64, seed=403
    )

    def spills(_shape: str, cfg: WavesConfig) -> int:
        be = make_be(cfg)
        s_plan = triton_spills(
            plan_waves_kernel,
            [
                lambda: run_plan_waves(fix_small, target, be),
                lambda: run_plan_waves(fix_large, target, be),
            ],
            include_amd_sgpr=is_amd,
        )
        s_stage = triton_spills(
            stage_wave_plan_kernel,
            lambda: run_stage_wave(fix_stage, target, be),
            include_amd_sgpr=is_amd,
        )
        return max(s_plan, s_stage)

    def runners(_shape: str) -> list[Callable[[WavesConfig], torch.Tensor]]:
        return [
            lambda cfg: run_plan_waves(fix_small, target, make_be(cfg)),
            lambda cfg: run_plan_waves(fix_large, target, make_be(cfg)),
            lambda cfg: run_stage_wave(fix_stage, target, make_be(cfg)),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def build_pdl_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[bool], SlotCacheBackend],
) -> StageHarness[str, bool]:
    """Build a Model C harness covering coupled planner -> transfer PDL launch overlap."""
    is_amd = target.is_amd_hip
    fix_ewma = make_ewma_fixture(
        dev, num_items=256, num_resident=64, num_scratch=16, num_requested=64, seed=501
    )
    fix_s3 = make_s3_fifo_fixture(
        dev, num_items=256, num_resident=64, num_scratch=16, num_ids=64, seed=502
    )
    fix_tr = make_transfer_fixture(dev, num_slots=256, slot_bytes=16384, with_src=False, seed=503)

    def _run_ewma_pair(be: SlotCacheBackend) -> torch.Tensor:
        fix_ewma.reset()
        copy_h, copy_v, copy_swap, copy_tier, num_copies, out_slots, max_copies = (
            launch_ewma_fetch_plan(
                requested_ids_flat=fix_ewma.requested_ids,
                item_to_slot=fix_ewma.item_to_slot,
                item_to_host=fix_ewma.item_to_host,
                slot_to_item=fix_ewma.slot_to_item,
                scratch_items=fix_ewma.scratch_items,
                ewma=fix_ewma.ewma,
                hit_count=fix_ewma.hit_count,
                step=fix_ewma.step,
                ewma_state=fix_ewma.ewma_state,
                num_host_slots=fix_ewma.num_host_slots,
                slot_base=0,
                promote=True,
                max_promote=fix_ewma.max_promote,
                decay=0.99,
                hysteresis=1.05,
                is_exclusive=False,
                use_pdl=True,
                target=target,
                backend=be,
            )
        )
        launch_uva_transfer_slabs(
            (fix_tr.slab,),
            copy_host_ids=copy_h,
            copy_dev_slots=copy_v,
            copy_is_swap=copy_swap,
            num_copies=num_copies,
            max_copies=max_copies,
            allow_swap=False,
            copy_tier_ids=copy_tier,
            use_pdl=True,
            target=target,
            backend=be,
        )
        return out_slots

    def _run_s3_pair(be: SlotCacheBackend) -> torch.Tensor:
        fix_s3.reset()
        copy_h, copy_v, copy_swap, num_copies, out_slots, max_copies = launch_s3_fifo_fetch_plan(
            requested_ids_flat=fix_s3.ids,
            item_to_slot=fix_s3.item_to_slot,
            item_to_host=fix_s3.item_to_host,
            slot_to_item=fix_s3.slot_to_item,
            scratch_items=fix_s3.scratch_items,
            step=fix_s3.step,
            s3_state=fix_s3.s3_state,
            s3_flags=fix_s3.s3_flags,
            s3_stamp=fix_s3.s3_stamp,
            num_host_slots=fix_s3.num_host_slots,
            slot_base=0,
            promote=True,
            max_promote=fix_s3.max_promote,
            is_exclusive=False,
            use_pdl=True,
            target=target,
            backend=be,
        )
        launch_uva_transfer_slabs(
            (fix_tr.slab,),
            copy_host_ids=copy_h,
            copy_dev_slots=copy_v,
            copy_is_swap=copy_swap,
            num_copies=num_copies,
            max_copies=max_copies,
            allow_swap=False,
            use_pdl=True,
            target=target,
            backend=be,
        )
        return out_slots

    def spills(_shape: str, on: bool) -> int:
        be = make_be(on)
        s_ewma = triton_spills(
            ewma_fetch_kernel,
            lambda: run_ewma_fetch(fix_ewma, target, be, use_pdl=True),
            include_amd_sgpr=is_amd,
        )
        s_s3 = triton_spills(
            s3_fifo_fetch_kernel,
            lambda: run_s3_fifo_fetch(fix_s3, target, be, use_pdl=True),
            include_amd_sgpr=is_amd,
        )
        s_tr = triton_spills(
            uva_transfer_u32_kernel,
            lambda: run_uva_transfer(fix_tr, target, be, use_pdl=True),
            include_amd_sgpr=is_amd,
        )
        return max(s_ewma, s_s3, s_tr)

    def runners(_shape: str) -> list[Callable[[bool], torch.Tensor]]:
        return [
            lambda on: _run_ewma_pair(make_be(on)),
            lambda on: _run_s3_pair(make_be(on)),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


__all__ = [
    "EWMA_SPACE",
    "S3_FIFO_SPACE",
    "TRANSFER_SPACE",
    "WAVES_SPACE",
    "EwmaFixture",
    "S3FifoFixture",
    "TransferFixture",
    "WavesFixture",
    "build_ewma_harness",
    "build_pdl_harness",
    "build_s3_fifo_harness",
    "build_transfer_harness",
    "build_waves_harness",
    "exact_tensor_parity",
    "make_ewma_fixture",
    "make_s3_fifo_fixture",
    "make_transfer_fixture",
    "make_waves_fixture",
    "run_ewma_fetch",
    "run_ewma_rebalance",
    "run_plan_waves",
    "run_s3_fifo_fetch",
    "run_s3_fifo_put",
    "run_stage_wave",
    "run_uva_put",
    "run_uva_transfer",
]
