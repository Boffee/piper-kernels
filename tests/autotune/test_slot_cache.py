"""CPU unit tests for V2 cache autotune stages, coverage, and candidate harnesses."""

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

from ._helpers import (
    assert_stage_distinguishes_all_candidates,
    assert_stage_roundtrip,
    make_fake_triton_spills,
)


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
                plan.block_q,
                plan.block_scan,
                plan.multi_tile,
                plan.num_warps,
                plan.cache_modifier,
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
                plan.block_q,
                plan.block_scan,
                plan.multi_tile,
                plan.num_warps,
                plan.cache_modifier,
                plan.use_pdl,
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
                plan.block_scan,
                plan.num_warps,
                plan.cache_modifier,
                plan.use_pdl,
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
    ) -> torch.Tensor:
        num_req = int(requested_ids_flat.shape[0])
        max_copies = min(num_req, max_promote + int(scratch_items.shape[0]))
        plan = backend.plan_s3_fifo(
            target,
            SlotCacheInputs(num_requested=num_req, max_copies=max_copies, use_pdl=use_pdl),
        )
        captured.append(("s3_fetch", plan))
        return torch.zeros((num_req,), dtype=torch.int32)

    def _cap_s3_put(
        *,
        item_ids_flat: torch.Tensor,
        use_pdl: bool = False,
        target: AcceleratorTarget,
        backend: Any,
        **_kwargs: Any,
    ) -> torch.Tensor:
        num_put = int(item_ids_flat.shape[0])
        plan = backend.plan_s3_fifo(
            target,
            SlotCacheInputs(num_requested=num_put, max_copies=num_put, use_pdl=use_pdl),
        )
        captured.append(("s3_put", plan))
        return torch.zeros((num_put,), dtype=torch.int32)

    def _cap_exchange(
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
        captured.append(("exchange", plan.block_words, plan.num_warps, plan.use_pdl))

    monkeypatch.setattr(cache_harness, "launch_directory_plan_fetch", _cap_dir_fetch)
    monkeypatch.setattr(cache_harness, "launch_directory_plan_waves", _cap_dir_waves)
    monkeypatch.setattr(cache_harness, "launch_build_wave_map", _cap_build_wave_map)
    monkeypatch.setattr(cache_harness, "launch_s3_fifo_plan_fetch", _cap_s3_fetch)
    monkeypatch.setattr(cache_harness, "launch_s3_fifo_plan_put", _cap_s3_put)
    monkeypatch.setattr(cache_harness, "launch_exchange_slabs", _cap_exchange)
    return captured


def test_slot_cache_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every active candidate in every V2 slot_cache stage yields a distinct plan on all 7 GPUs."""
    cpu = torch.device("cpu")
    nv_stages = (
        nv_cache_stages.EWMA,
        nv_cache_stages.S3_FIFO,
        nv_cache_stages.TRANSFER,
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
            assert_stage_roundtrip(stage_defn, target)
            assert_stage_distinguishes_all_candidates(stage_defn, target, captured, device=cpu)


def test_slot_cache_spill_probes_invoke_expected_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every stage's spill probe invokes its exact kernels and passes include_amd_sgpr."""
    cpu = torch.device("cpu")
    captured = _install_plan_capture(monkeypatch)

    for target, stage_defn, expected_count, expected_unaligned_runs in (
        (AcceleratorTarget("cuda", "sm120"), nv_cache_stages.EWMA, 12, 3),
        (AcceleratorTarget("cuda", "sm120"), nv_cache_stages.S3_FIFO, 5, 0),
        (AcceleratorTarget("cuda", "sm120"), nv_cache_stages.TRANSFER, 5, 0),
        (AcceleratorTarget("hip", "gfx1201"), amd_cache_stages.EWMA, 12, 3),
        (AcceleratorTarget("hip", "gfx1201"), amd_cache_stages.S3_FIFO, 3, 0),
        (AcceleratorTarget("hip", "gfx1201"), amd_cache_stages.TRANSFER, 5, 0),
    ):
        probed_kernels: list[tuple[str, bool, int]] = []
        unaligned_calls: list[tuple[bool | None, int]] = []
        monkeypatch.setattr(
            engine,
            "triton_spills",
            make_fake_triton_spills(expected_include_amd_sgpr=False, log=probed_kernels),
        )

        def _fake_unaligned(
            _target: AcceleratorTarget,
            run_fn: Any,
            *,
            include_amd_sgpr: bool | None = None,
            _log: list[tuple[bool | None, int]] = unaligned_calls,
            _cap: list[Any] = captured,
            **_kw: Any,
        ) -> int:
            before = len(_cap)
            run_fn()
            _log.append((include_amd_sgpr, len(_cap) - before))
            return 0

        monkeypatch.setattr(cache_harness, "unaligned_spills", _fake_unaligned)
        harness = stage_defn.prepare(cpu, target)
        assert harness.spills is not None
        assert stage_defn.tuning is not None
        assert stage_defn.prod_cfg is not None
        arch_tbl = stage_defn.tuning.resolve_arch_tuning(target)
        shape = stage_defn.resolve_shapes(target)[0]
        assert harness.spills(shape, stage_defn.prod_cfg(arch_tbl, shape)) == 0
        assert probed_kernels == [("None", False, expected_count)]
        assert unaligned_calls == (
            [(False, expected_unaligned_runs)] if expected_unaligned_runs else []
        )


def test_exchange_harness_resets_device_destination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_exchange_slabs zeroes stale device bytes before launch so partial/noop writes fail."""
    cpu = torch.device("cpu")
    target = AcceleratorTarget("cuda", "sm120")
    be = nv_backend.BACKEND
    tr_fix = cache_harness.make_transfer_fixture(cpu, num_slots=4, slot_bytes=16, seed=701)
    assert tr_fix.slab.put_source is not None
    tr_fix.slab.slab.fill_(0xAA)

    def _good_exchange(slabs: Any, **_kwargs: Any) -> None:
        slab = slabs[0]
        assert int(slab.slab.sum().item()) == 0
        slab.slab.copy_(slab.put_source)

    monkeypatch.setattr(cache_harness, "launch_exchange_slabs", _good_exchange)
    ref_tr = cache_harness.run_exchange_slabs(tr_fix, target, be).clone()
    assert torch.equal(ref_tr, tr_fix.slab.put_source)

    def _partial_exchange(slabs: Any, **_kwargs: Any) -> None:
        slab = slabs[0]
        assert int(slab.slab.sum().item()) == 0
        slab.slab[:2].copy_(slab.put_source[:2])

    monkeypatch.setattr(cache_harness, "launch_exchange_slabs", _partial_exchange)
    assert not cache_harness.exact_tensor_parity(
        ref_tr, cache_harness.run_exchange_slabs(tr_fix, target, be)
    )

    monkeypatch.setattr(cache_harness, "launch_exchange_slabs", lambda *_a, **_kw: None)
    out_noop = cache_harness.run_exchange_slabs(tr_fix, target, be)
    assert int(out_noop.sum().item()) == 0
    assert not cache_harness.exact_tensor_parity(ref_tr, out_noop)
