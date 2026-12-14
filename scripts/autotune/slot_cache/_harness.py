"""Shared GPU workload harnesses, exact parity checks, and spill probes for ``SlotCache``."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import asdict, dataclass
from functools import cache
from types import ModuleType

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
    slot_cache_ewma_fetch_kernel,
    slot_cache_ewma_rebalance_kernel,
    slot_cache_plan_waves_kernel,
    slot_cache_s3_fifo_fetch_kernel,
    slot_cache_s3_fifo_put_kernel,
    slot_cache_stage_wave_plan_kernel,
    slot_cache_uva_put_u32_kernel,
    slot_cache_uva_transfer_u32_kernel,
)
from piper_kernels.cache._slot_cache.validation import ewma_state_len, s3_fifo_state_len

from ..engine import (
    CandidateFamily,
    Refine,
    StageDefinition,
    StageHarness,
    register_stage,
    triton_spills,
)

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
        },
    ),
)

WAVES_SPACE: tuple[CandidateFamily[WavesConfig], ...] = (
    CandidateFamily(
        WavesConfig,
        axes={
            "stage_block": (256, 512),
            "stage_warps": (1, 2),
        },
    ),
)


def exact_tensor_parity(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Verify bit-exact directory/slot/byte equality for ``SlotCache`` outputs."""
    return out.dtype == ref.dtype and out.shape == ref.shape and bool(torch.equal(ref, out))


def _snapshots(*tensors: torch.Tensor) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple((t, t.clone()) for t in tensors)


def _restore(snapshots: tuple[tuple[torch.Tensor, torch.Tensor], ...]) -> None:
    for dst, src in snapshots:
        dst.copy_(src)


@dataclass(frozen=True, slots=True)
class EwmaFixture:
    """Resettable synthetic GPU directory tensors for EWMA fetch, rebalance, and wave planning."""

    requested_ids: torch.Tensor
    item_to_slot: torch.Tensor
    item_to_host: torch.Tensor
    slot_to_item: torch.Tensor
    scratch_items: torch.Tensor
    ewma: torch.Tensor
    hit_count: torch.Tensor
    step: torch.Tensor
    ewma_state: torch.Tensor
    snapshots: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    num_host_slots: int
    max_promote: int

    def reset(self) -> None:
        _restore(self.snapshots)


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
    snapshots: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    num_host_slots: int
    max_promote: int

    def reset(self) -> None:
        _restore(self.snapshots)


@dataclass(frozen=True, slots=True)
class TransferFixture:
    """Deterministic UVA transfer or write-through fixture."""

    slab: UvaSlabOperands
    copy_host_ids: torch.Tensor
    copy_dev_slots: torch.Tensor
    num_copies: torch.Tensor
    max_copies: int
    dev_zeros: torch.Tensor
    src: torch.Tensor | None = None
    copy_src_ids: torch.Tensor | None = None
    host_verify: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class WavesFixture:
    """Resettable synthetic GPU tensors for ``stage_wave_plan``."""

    item_to_slot: torch.Tensor
    item_to_host: torch.Tensor
    scratch_items: torch.Tensor
    miss_items: torch.Tensor
    num_misses: torch.Tensor
    wave_to_slot: torch.Tensor
    snapshots: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    num_resident: int
    num_host_slots: int

    def reset(self) -> None:
        _restore(self.snapshots)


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
        snapshots=_snapshots(
            item_to_slot,
            item_to_host,
            slot_to_item,
            scratch_items,
            ewma,
            hit_count,
            step,
            ewma_state,
        ),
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
    """Build a deterministic UVA gather or write-through slab fixture."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pin = dev.type == "cuda"
    # Non-zero payload bytes ensure any tile skipped after zero-reset always fails parity.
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


def make_waves_fixture(
    dev: torch.device,
    *,
    num_items: int,
    num_resident: int,
    num_scratch: int,
) -> WavesFixture:
    """Build a deterministic resettable transient wave-staging fixture."""
    item_to_slot = torch.full((num_items,), -1, dtype=torch.int32, device=dev)
    item_to_slot[:num_resident] = torch.arange(num_resident, dtype=torch.int32, device=dev)
    item_to_host = torch.arange(num_items, dtype=torch.int32, device=dev)
    scratch_items = torch.full((num_scratch,), -1, dtype=torch.int32, device=dev)
    miss_count = min(num_items - num_resident, num_scratch * 2)
    miss_items = torch.arange(
        num_resident, num_resident + miss_count, dtype=torch.int32, device=dev
    )
    num_misses = torch.tensor([miss_count], dtype=torch.int32, device=dev)
    wave_to_slot = torch.full((num_items,), -1, dtype=torch.int32, device=dev)
    return WavesFixture(
        item_to_slot=item_to_slot,
        item_to_host=item_to_host,
        scratch_items=scratch_items,
        miss_items=miss_items,
        num_misses=num_misses,
        wave_to_slot=wave_to_slot,
        snapshots=_snapshots(item_to_slot, scratch_items),
        num_resident=num_resident,
        num_host_slots=num_items,
    )


def _ewma_fetch(
    fix: EwmaFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    int,
]:
    fix.reset()
    return launch_ewma_fetch_plan(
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


def _s3_fifo_fetch(
    fix: S3FifoFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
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
        is_exclusive=False,
        use_pdl=use_pdl,
        target=target,
        backend=backend,
    )


def run_ewma_fetch(
    fix: EwmaFixture,
    target: AcceleratorTarget,
    backend: SlotCacheBackend,
    *,
    use_pdl: bool = False,
) -> torch.Tensor:
    """Reset ``fix`` and execute ``launch_ewma_fetch_plan`` with ``backend``."""
    return _ewma_fetch(fix, target, backend, use_pdl=use_pdl)[5]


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
    return _s3_fifo_fetch(fix, target, backend, use_pdl=use_pdl)[4]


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
    fix.slab.device.zero_()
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
    """Reset device and host slabs on-stream, run ``launch_uva_put``, and return both slabs."""
    assert fix.src is not None
    assert fix.copy_src_ids is not None
    assert fix.host_verify is not None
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
    fix.host_verify.copy_(fix.slab.host, non_blocking=True)
    return torch.stack((fix.slab.device, fix.host_verify))


def run_plan_waves(
    fix: EwmaFixture,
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
        num_resident=int(fix.slot_to_item.shape[0]),
        num_scratch=int(fix.scratch_items.shape[0]),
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


def _max_spills(
    is_amd: bool,
    *probes: tuple[object, Callable[[], object] | list[Callable[[], object]]],
) -> int:
    return max(triton_spills(kernel, fn, include_amd_sgpr=is_amd) for kernel, fn in probes)


def build_ewma_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[EwmaConfig], SlotCacheBackend],
) -> StageHarness[str, EwmaConfig]:
    """Build a Model C harness covering small/large EWMA fetch, rebalance, and wave planning."""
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
        return _max_spills(
            is_amd,
            (
                slot_cache_ewma_fetch_kernel,
                [
                    lambda: run_ewma_fetch(fix_small, target, be),
                    lambda: run_ewma_fetch(fix_large, target, be),
                ],
            ),
            (slot_cache_ewma_rebalance_kernel, lambda: run_ewma_rebalance(fix_rebal, target, be)),
            (
                slot_cache_plan_waves_kernel,
                [
                    lambda: run_plan_waves(fix_small, target, be),
                    lambda: run_plan_waves(fix_large, target, be),
                ],
            ),
        )

    def runners(_shape: str) -> list[Callable[[EwmaConfig], torch.Tensor]]:
        return [
            lambda cfg: run_ewma_fetch(fix_small, target, make_be(cfg)),
            lambda cfg: run_ewma_fetch(fix_large, target, make_be(cfg)),
            lambda cfg: run_ewma_rebalance(fix_rebal, target, make_be(cfg)),
            lambda cfg: run_plan_waves(fix_small, target, make_be(cfg)),
            lambda cfg: run_plan_waves(fix_large, target, make_be(cfg)),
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
        return _max_spills(
            is_amd,
            (slot_cache_s3_fifo_fetch_kernel, lambda: run_s3_fifo_fetch(fix_fetch, target, be)),
            (slot_cache_s3_fifo_put_kernel, lambda: run_s3_fifo_put(fix_put, target, be)),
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
        return _max_spills(
            is_amd,
            (
                slot_cache_uva_transfer_u32_kernel,
                [
                    lambda: run_uva_transfer(fix_small, target, be),
                    lambda: run_uva_transfer(fix_med, target, be),
                    lambda: run_uva_transfer(fix_large, target, be),
                ],
            ),
            (slot_cache_uva_put_u32_kernel, lambda: run_uva_put(fix_put, target, be)),
        )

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
    """Build a Model C harness covering transient scratch wave staging."""
    is_amd = target.is_amd_hip
    fix_stage = make_waves_fixture(dev, num_items=512, num_resident=128, num_scratch=32)

    def spills(_shape: str, cfg: WavesConfig) -> int:
        be = make_be(cfg)
        return _max_spills(
            is_amd,
            (slot_cache_stage_wave_plan_kernel, lambda: run_stage_wave(fix_stage, target, be)),
        )

    def runners(_shape: str) -> list[Callable[[WavesConfig], torch.Tensor]]:
        return [lambda cfg: run_stage_wave(fix_stage, target, make_be(cfg))]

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

    def _transfer_pdl(
        copy_h: torch.Tensor,
        copy_v: torch.Tensor,
        copy_swap: torch.Tensor | None,
        num_copies: torch.Tensor,
        max_copies: int,
        be: SlotCacheBackend,
        *,
        copy_tier: torch.Tensor | None = None,
    ) -> None:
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

    def _run_ewma_pair(be: SlotCacheBackend) -> torch.Tensor:
        copy_h, copy_v, copy_swap, copy_tier, num_copies, out_slots, max_copies = _ewma_fetch(
            fix_ewma, target, be, use_pdl=True
        )
        _transfer_pdl(copy_h, copy_v, copy_swap, num_copies, max_copies, be, copy_tier=copy_tier)
        return out_slots

    def _run_s3_pair(be: SlotCacheBackend) -> torch.Tensor:
        copy_h, copy_v, copy_swap, num_copies, out_slots, max_copies = _s3_fifo_fetch(
            fix_s3, target, be, use_pdl=True
        )
        _transfer_pdl(copy_h, copy_v, copy_swap, num_copies, max_copies, be)
        return out_slots

    def spills(_shape: str, on: bool) -> int:
        be = make_be(on)
        return _max_spills(
            is_amd,
            (
                slot_cache_ewma_fetch_kernel,
                lambda: run_ewma_fetch(fix_ewma, target, be, use_pdl=True),
            ),
            (
                slot_cache_s3_fifo_fetch_kernel,
                lambda: run_s3_fifo_fetch(fix_s3, target, be, use_pdl=True),
            ),
            (
                slot_cache_uva_transfer_u32_kernel,
                lambda: run_uva_transfer(fix_tr, target, be, use_pdl=True),
            ),
        )

    def runners(_shape: str) -> list[Callable[[bool], torch.Tensor]]:
        return [
            lambda on: _run_ewma_pair(make_be(on)),
            lambda on: _run_s3_pair(make_be(on)),
        ]

    return StageHarness(runners=runners, spills=spills, check=exact_tensor_parity)


def make_stage_prepare[CfgT](
    *,
    field: str,
    bind_target: Callable[[AcceleratorTarget], Callable[[str, object], SlotCacheBackend]],
    build_harness: Callable[
        [torch.device, AcceleratorTarget, Callable[[CfgT], SlotCacheBackend]],
        StageHarness[str, CfgT],
    ],
) -> Callable[[torch.device, AcceleratorTarget], StageHarness[str, CfgT]]:
    """Create a lazy Model C ``prepare`` callback overriding ``field`` on a vendor tuning table."""

    def _prepare(dev: torch.device, target: AcceleratorTarget) -> StageHarness[str, CfgT]:
        override = bind_target(target)
        make_be: Callable[[CfgT], SlotCacheBackend] = cache(lambda cfg: override(field, cfg))
        return build_harness(dev, target, make_be)

    return _prepare


def _register_dataclass_stage[CfgT: EwmaConfig | S3FifoConfig | TransferConfig | WavesConfig](
    *,
    field: str,
    backends: tuple[str, ...],
    description: str,
    tuning: ModuleType,
    space: tuple[CandidateFamily[CfgT], ...],
    bind_target: Callable[[AcceleratorTarget], Callable[[str, object], SlotCacheBackend]],
    build_harness: Callable[
        [torch.device, AcceleratorTarget, Callable[[CfgT], SlotCacheBackend]],
        StageHarness[str, CfgT],
    ],
    spill_key: Callable[[str, CfgT], Hashable] = lambda _s, c: c,
) -> StageDefinition[str, CfgT]:
    return register_stage(
        StageDefinition[str, CfgT](
            stage_id=f"slot_cache.{field}",
            backends=backends,
            description=description,
            tuning=tuning,
            patch_field=field,
            shapes=(field,),
            space=space,
            spill_key=spill_key,
            prod_cfg=lambda arch, _s: getattr(arch, field),
            build_patch=lambda rep: asdict(rep.results[0].winner),
            candidate_patch=lambda _s, cfg: asdict(cfg),
            prepare=make_stage_prepare(
                field=field, bind_target=bind_target, build_harness=build_harness
            ),
            coarse_anchor_only=False,
        )
    )


def register_shared_stages(
    *,
    backends: tuple[str, ...],
    vendor_label: str,
    tuning: ModuleType,
    bind_target: Callable[[AcceleratorTarget], Callable[[str, object], SlotCacheBackend]],
) -> tuple[
    StageDefinition[str, EwmaConfig],
    StageDefinition[str, S3FifoConfig],
    StageDefinition[str, TransferConfig],
    StageDefinition[str, WavesConfig],
]:
    """Register the 4 cross-vendor ``SlotCache`` Model C stages for one accelerator backend."""
    return (
        _register_dataclass_stage(
            field="ewma",
            backends=backends,
            description=(
                f"Tune {vendor_label} EWMA fetch, rebalance, and wave planner scan blocks and "
                "warps."
            ),
            tuning=tuning,
            space=EWMA_SPACE,
            bind_target=bind_target,
            build_harness=lambda dev, tgt, be: build_ewma_harness(dev, tgt, make_be=be),
        ),
        _register_dataclass_stage(
            field="s3_fifo",
            backends=backends,
            description=(
                f"Tune {vendor_label} S3-FIFO fetch and put directory planner width and warps."
            ),
            tuning=tuning,
            space=S3_FIFO_SPACE,
            bind_target=bind_target,
            build_harness=lambda dev, tgt, be: build_s3_fifo_harness(dev, tgt, make_be=be),
        ),
        _register_dataclass_stage(
            field="transfer",
            backends=backends,
            description=(
                f"Tune {vendor_label} UVA byte-slab transfer and write-through block widths, "
                "warps, and grid."
            ),
            tuning=tuning,
            space=TRANSFER_SPACE,
            bind_target=bind_target,
            build_harness=lambda dev, tgt, be: build_transfer_harness(dev, tgt, make_be=be),
            spill_key=lambda _s, c: (
                c.small_warps,
                c.medium_block_words,
                c.large_block_words,
                c.large_warps,
            ),
        ),
        _register_dataclass_stage(
            field="waves",
            backends=backends,
            description=(
                f"Tune {vendor_label} transient scratch wave staging block size and warps."
            ),
            tuning=tuning,
            space=WAVES_SPACE,
            bind_target=bind_target,
            build_harness=lambda dev, tgt, be: build_waves_harness(dev, tgt, make_be=be),
        ),
    )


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
    "make_stage_prepare",
    "make_transfer_fixture",
    "make_waves_fixture",
    "register_shared_stages",
    "run_ewma_fetch",
    "run_ewma_rebalance",
    "run_plan_waves",
    "run_s3_fifo_fetch",
    "run_s3_fifo_put",
    "run_stage_wave",
    "run_uva_put",
    "run_uva_transfer",
]
