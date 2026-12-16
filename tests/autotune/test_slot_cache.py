"""CPU unit tests for Model C cache autotune stages, coverage, and candidate harnesses."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from piper_kernels._triton.targets import (
    SUPPORTED_AMD_ARCHITECTURES,
    SUPPORTED_NVIDIA_ARCHITECTURES,
    AcceleratorTarget,
)
from piper_kernels.cache._slot_cache._nvidia import backend as nv_backend
from piper_kernels.cache._slot_cache.contracts import SlotCacheInputs
from scripts.autotune import engine
from scripts.autotune.slot_cache import _harness as cache_harness
from scripts.autotune.slot_cache import amd as amd_cache_stages
from scripts.autotune.slot_cache import nvidia as nv_cache_stages

from ._helpers import assert_stage_distinguishes_all_candidates, make_fake_triton_spills


def _install_plan_capture(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    captured: list[Any] = []

    def _cap_dir_fetch(
        *,
        requested_ids_flat: torch.Tensor,
        max_promote: int,
        scratch_items: torch.Tensor,
        target: AcceleratorTarget,
        backend: Any,
        **_kwargs: Any,
    ) -> torch.Tensor:
        num_req = int(requested_ids_flat.shape[0])
        max_copies = min(num_req, max_promote + int(scratch_items.shape[0]))
        plan = backend.plan_ewma(
            target, SlotCacheInputs(num_requested=num_req, max_copies=max_copies)
        )
        captured.append(
            (
                "dir_fetch",
                plan.fetch_block_q,
                plan.fetch_block_scan,
                plan.fetch_multi_tile,
                plan.fetch_num_warps,
                plan.fetch_cache_modifier,
            )
        )
        return torch.zeros((num_req,), dtype=torch.int32)

    def _cap_dir_waves(
        *,
        requested_ids_flat: torch.Tensor,
        target: AcceleratorTarget,
        backend: Any,
        **_kwargs: Any,
    ) -> None:
        num_req = int(requested_ids_flat.shape[0])
        plan = backend.plan_ewma(target, SlotCacheInputs(num_requested=num_req))
        captured.append(
            (
                "dir_waves",
                plan.fetch_block_q,
                plan.fetch_block_scan,
                plan.fetch_multi_tile,
                plan.fetch_num_warps,
                plan.fetch_cache_modifier,
            )
        )

    def _cap_build_wave_map(
        *,
        num_scratch: int,
        double_buffer: bool = False,
        target: AcceleratorTarget,
        backend: Any,
        **_kwargs: Any,
    ) -> None:
        buf_size = num_scratch // 2 if double_buffer else num_scratch
        plan = backend.plan_ewma(target, SlotCacheInputs(max_copies=buf_size))
        captured.append(
            (
                "build_wave_map",
                plan.wave_map_block,
                plan.wave_map_num_warps,
                plan.wave_map_cache_modifier,
            )
        )

    def _cap_s3_fetch(
        *,
        requested_ids_flat: torch.Tensor,
        max_promote: int,
        scratch_items: torch.Tensor,
        use_pdl: bool = False,
        target: AcceleratorTarget,
        backend: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        num_req = int(requested_ids_flat.shape[0])
        max_copies = min(num_req, max_promote + int(scratch_items.shape[0]))
        plan = backend.plan_s3_fifo(
            target,
            SlotCacheInputs(num_requested=num_req, max_copies=max_copies, use_pdl=use_pdl),
        )
        captured.append(("s3_fetch", plan))
        z = torch.zeros((max(1, max_copies),), dtype=torch.int32)
        return (
            z,
            z,
            torch.ones((1,), dtype=torch.int32),
            torch.zeros((num_req,), dtype=torch.int32),
            max_copies,
        )

    def _cap_s3_put(
        *,
        item_ids_flat: torch.Tensor,
        use_pdl: bool = False,
        target: AcceleratorTarget,
        backend: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        num_put = int(item_ids_flat.shape[0])
        plan = backend.plan_s3_fifo(
            target,
            SlotCacheInputs(num_requested=num_put, max_copies=num_put, use_pdl=use_pdl),
        )
        captured.append(("s3_put", plan))
        z = torch.zeros((max(1, num_put),), dtype=torch.int32)
        return (
            z,
            z,
            z,
            torch.ones((1,), dtype=torch.int32),
            torch.zeros((num_put,), dtype=torch.int32),
            num_put,
        )

    def _cap_transfer(
        slabs: Any,
        *,
        max_copies: int,
        use_pdl: bool = False,
        target: AcceleratorTarget,
        backend: Any,
        **_kwargs: Any,
    ) -> None:
        max_bytes = max(int(s.slot_bytes) for s in slabs)
        plan = backend.plan_transfer(
            target,
            SlotCacheInputs(max_copies=max_copies, max_slot_bytes=max_bytes, use_pdl=use_pdl),
        )
        grid_n = min(max_copies * plan.tiles_per_item, plan.max_grid)
        captured.append(("transfer", plan.block_words, plan.num_warps, grid_n, plan.use_pdl))

    def _cap_put(
        *,
        slot_bytes: int,
        max_copies: int,
        use_pdl: bool = False,
        target: AcceleratorTarget,
        backend: Any,
        **_kwargs: Any,
    ) -> None:
        plan = backend.plan_transfer(
            target,
            SlotCacheInputs(max_copies=max_copies, max_slot_bytes=int(slot_bytes), use_pdl=use_pdl),
        )
        grid_n = min(max_copies * plan.tiles_per_item, plan.max_grid)
        captured.append(("uva_put", plan.block_words, plan.num_warps, grid_n, plan.use_pdl))

    def _cap_scatter(
        slabs: Any,
        *,
        slice_len: int,
        target: AcceleratorTarget,
        backend: Any,
        **_kwargs: Any,
    ) -> None:
        max_bytes = max(int(s.slot_bytes) for s in slabs)
        plan = backend.plan_transfer(
            target, SlotCacheInputs(max_copies=slice_len, max_slot_bytes=max_bytes)
        )
        grid_n = min(slice_len * plan.tiles_per_item, plan.scatter_max_grid)
        captured.append(("scatter", plan.block_words, plan.num_warps, grid_n))

    monkeypatch.setattr(cache_harness, "launch_directory_plan_fetch", _cap_dir_fetch)
    monkeypatch.setattr(cache_harness, "launch_directory_plan_waves", _cap_dir_waves)
    monkeypatch.setattr(cache_harness, "launch_build_wave_map", _cap_build_wave_map)
    monkeypatch.setattr(cache_harness, "launch_s3_fifo_fetch_plan", _cap_s3_fetch)
    monkeypatch.setattr(cache_harness, "launch_s3_fifo_put_plan", _cap_s3_put)
    monkeypatch.setattr(cache_harness, "launch_uva_transfer_slabs", _cap_transfer)
    monkeypatch.setattr(cache_harness, "launch_uva_put", _cap_put)
    monkeypatch.setattr(cache_harness, "launch_scatter_slabs", _cap_scatter)
    return captured


def test_slot_cache_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every active candidate in every slot_cache stage yields a distinct plan on all 7 GPUs."""
    cpu = torch.device("cpu")
    nv_stages = (
        nv_cache_stages.EWMA,
        nv_cache_stages.S3_FIFO,
        nv_cache_stages.TRANSFER,
        nv_cache_stages.USE_PDL,
    )
    amd_stages = (
        amd_cache_stages.EWMA,
        amd_cache_stages.S3_FIFO,
        amd_cache_stages.TRANSFER,
    )
    targets = (
        *[(AcceleratorTarget("cuda", arch), nv_stages) for arch in SUPPORTED_NVIDIA_ARCHITECTURES],
        *[(AcceleratorTarget("hip", arch), amd_stages) for arch in SUPPORTED_AMD_ARCHITECTURES],
    )

    captured = _install_plan_capture(monkeypatch)
    for target, stages in targets:
        for stage_defn in stages:
            assert_stage_distinguishes_all_candidates(stage_defn, target, captured, device=cpu)


def test_slot_cache_spill_probes_invoke_expected_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every stage's spill probe invokes its exact kernels and passes include_amd_sgpr."""
    cpu = torch.device("cpu")
    _install_plan_capture(monkeypatch)

    for target, stage_defn, expected_count in (
        (AcceleratorTarget("cuda", "sm120"), nv_cache_stages.EWMA, 5),
        (AcceleratorTarget("cuda", "sm120"), nv_cache_stages.S3_FIFO, 2),
        (AcceleratorTarget("cuda", "sm120"), nv_cache_stages.TRANSFER, 5),
        (AcceleratorTarget("cuda", "sm120"), nv_cache_stages.USE_PDL, 4),
        (AcceleratorTarget("hip", "gfx1201"), amd_cache_stages.EWMA, 5),
        (AcceleratorTarget("hip", "gfx1201"), amd_cache_stages.S3_FIFO, 2),
        (AcceleratorTarget("hip", "gfx1201"), amd_cache_stages.TRANSFER, 5),
    ):
        probed_kernels: list[tuple[str, bool, int]] = []
        monkeypatch.setattr(
            engine,
            "triton_spills",
            make_fake_triton_spills(
                expected_include_amd_sgpr=target.is_amd_hip, log=probed_kernels
            ),
        )
        harness = stage_defn.prepare(cpu, target)
        assert harness.spills is not None
        assert stage_defn.tuning is not None
        assert stage_defn.prod_cfg is not None
        arch_tbl = stage_defn.tuning.resolve_arch_tuning(target)
        shape = stage_defn.resolve_shapes(target)[0]
        assert harness.spills(shape, stage_defn.prod_cfg(arch_tbl, shape)) == 0
        assert probed_kernels == [("None", target.is_amd_hip, expected_count)]


def test_uva_transfer_harness_resets_device_destination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_uva_transfer zeroes stale device bytes before launch so partial/noop writes fail."""
    cpu = torch.device("cpu")
    target = AcceleratorTarget("cuda", "sm120")
    be = nv_backend.BACKEND
    tr_fix = cache_harness.make_transfer_fixture(
        cpu, num_slots=4, slot_bytes=16, with_src=False, seed=701
    )
    tr_fix.slab.device.fill_(0xAA)

    def _good_transfer(slabs: Any, **_kwargs: Any) -> None:
        slab = slabs[0]
        assert int(slab.device.sum().item()) == 0
        slab.device.copy_(slab.host)

    monkeypatch.setattr(cache_harness, "launch_uva_transfer_slabs", _good_transfer)
    ref_tr = cache_harness.run_uva_transfer(tr_fix, target, be).clone()
    assert torch.equal(ref_tr, tr_fix.slab.host)

    def _partial_transfer(slabs: Any, **_kwargs: Any) -> None:
        slab = slabs[0]
        assert int(slab.device.sum().item()) == 0
        slab.device[:2].copy_(slab.host[:2])

    monkeypatch.setattr(cache_harness, "launch_uva_transfer_slabs", _partial_transfer)
    assert not cache_harness.exact_tensor_parity(
        ref_tr, cache_harness.run_uva_transfer(tr_fix, target, be)
    )

    monkeypatch.setattr(cache_harness, "launch_uva_transfer_slabs", lambda *_a, **_kw: None)
    out_noop = cache_harness.run_uva_transfer(tr_fix, target, be)
    assert int(out_noop.sum().item()) == 0
    assert not cache_harness.exact_tensor_parity(ref_tr, out_noop)


def test_uva_put_harness_resets_and_verifies_host_and_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_uva_put resets stale host and device slabs before launch and verifies both slabs."""
    cpu = torch.device("cpu")
    target = AcceleratorTarget("cuda", "sm120")
    be = nv_backend.BACKEND
    put_fix = cache_harness.make_transfer_fixture(
        cpu, num_slots=4, slot_bytes=16, with_src=True, seed=702
    )
    assert put_fix.src is not None
    put_fix.slab.device.fill_(0xAA)
    put_fix.slab.host.fill_(0xBB)

    def _make_stub(*, write_device: bool, host_rows: int) -> Any:
        def _stub(
            *,
            src: torch.Tensor,
            host: torch.Tensor,
            device: torch.Tensor,
            **_kwargs: Any,
        ) -> None:
            assert int(device.sum().item()) == 0
            assert int(host.sum().item()) == 0
            if write_device:
                device.copy_(src)
            if host_rows > 0:
                host[:host_rows].copy_(src[:host_rows])

        return _stub

    monkeypatch.setattr(cache_harness, "launch_uva_put", _make_stub(write_device=True, host_rows=4))
    ref_put = cache_harness.run_uva_put(put_fix, target, be).clone()
    assert ref_put.shape == (2, 4, 16)
    assert torch.equal(ref_put[0], put_fix.src)
    assert torch.equal(ref_put[1], put_fix.src)

    for write_device, host_rows in ((True, 0), (True, 2), (False, 4)):
        monkeypatch.setattr(
            cache_harness,
            "launch_uva_put",
            _make_stub(write_device=write_device, host_rows=host_rows),
        )
        out = cache_harness.run_uva_put(put_fix, target, be)
        assert not cache_harness.exact_tensor_parity(ref_put, out)

    monkeypatch.setattr(cache_harness, "launch_uva_put", _make_stub(write_device=True, host_rows=4))
    assert cache_harness.exact_tensor_parity(
        ref_put, cache_harness.run_uva_put(put_fix, target, be)
    )
