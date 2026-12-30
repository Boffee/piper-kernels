"""CPU and optional live RDNA4 tests for Conv3D, QKV prepare, and sampling autotune plugins."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from _accelerators import rdna4_available

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig
from piper_kernels.attention._qkv_prepare.contracts import QKVPrepareOperands
from piper_kernels.ops._conv3d.convrot.int8.contracts import Conv3dPlanInputs
from piper_kernels.ops._sampling.contracts import SamplingInputs
from scripts.autotune import engine
from scripts.autotune.convrot_int8_conv3d import amd as amd_conv3d_stages
from scripts.autotune.qkv_prepare import _harness as qkv_harness
from scripts.autotune.qkv_prepare import amd as amd_qkv_stages
from scripts.autotune.qkv_prepare import nvidia as nv_qkv_stages
from scripts.autotune.sampling import _harness as sampling_harness
from scripts.autotune.sampling import amd as amd_sampling_stages
from scripts.autotune.sampling import nvidia as nv_sampling_stages

from ._helpers import (
    assert_stage_distinguishes_all_candidates,
    assert_stage_roundtrip,
    make_fake_triton_spills,
)


def test_convrot_int8_conv3d_amd_boundaries_and_zero_spill() -> None:
    """Verify AMD Conv3D WaveSchedule round-trip contracts and live RDNA4 zero-spill probes."""
    amd_conv_rebuilt, built_sched = assert_stage_roundtrip(
        amd_conv3d_stages.CONVOLUTION, AcceleratorTarget("hip", "gfx1201")
    )
    assert len(built_sched.tiles) == len(
        amd_conv3d_stages.amd_tuning.ARCH_TUNINGS["gfx1201"].convolution.tiles
    )
    assert min(t.wave_cost for t in built_sched.tiles) == 1.0
    assert amd_conv_rebuilt.convolution == built_sched

    # Production analytical prior selects compact tiles on small grids and wide tiles on large ones.
    tgt = AcceleratorTarget("hip", "gfx1201")
    be = amd_conv3d_stages.amd_backend.BACKEND
    assert be.select_execution_plan(tgt, Conv3dPlanInputs(256, 32, 3072)).convolution.block_n == 64
    assert be.select_execution_plan(tgt, Conv3dPlanInputs(256, 384, 18)).convolution.block_n == 64
    assert (
        be.select_execution_plan(tgt, Conv3dPlanInputs(256, 256, 16384)).convolution.block_n == 256
    )

    if rdna4_available():
        dev = torch.device("cuda:0")
        target = AcceleratorTarget.from_device(dev)
        prep_harness = amd_conv3d_stages.PREPARATION.prepare(dev, target)
        conv_harness = amd_conv3d_stages.CONVOLUTION.prepare(dev, target)
        assert prep_harness.spills is not None
        assert conv_harness.spills is not None
        for arch_name in ("gfx1200", "gfx1201"):
            arch_tbl = amd_conv3d_stages.amd_tuning.ARCH_TUNINGS[arch_name]
            assert prep_harness.spills("preparation", arch_tbl.preparation) == 0, (
                arch_name,
                arch_tbl.preparation,
            )
            for entry in arch_tbl.convolution.tiles:
                tile = entry.config
                assert conv_harness.spills((tile.block_m, tile.block_n), tile) == 0, (
                    arch_name,
                    tile,
                )


def test_qkv_prepare_autotune_v2_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify qkv_prepare V2 TraitTable round-trip, candidate coverage, PDL guard, and spills."""
    pdl_sm89 = engine.describe_stage_space(
        nv_qkv_stages.PDL_MAX_TOKENS, AcceleratorTarget("cuda", "sm89")
    )
    assert "Endpoint candidates: @1=[False], @4096=[False]" in pdl_sm89

    assert_stage_roundtrip(nv_qkv_stages.PREPARE, AcceleratorTarget("cuda", "sm120"))
    assert_stage_roundtrip(nv_qkv_stages.PDL_MAX_TOKENS, AcceleratorTarget("cuda", "sm120"))
    assert_stage_roundtrip(amd_qkv_stages.PREPARE, AcceleratorTarget("hip", "gfx1201"))

    cpu = torch.device("cpu")
    with monkeypatch.context() as mp:
        captured: list[tuple[int, int, int, bool]] = []

        def _light_qkv_fixture(
            _dev: torch.device,
            *,
            tokens: int,
            q_heads: int,
            kv_heads: int,
            head_dim: int,
            rope_dim: int | None,
            seed: int,
        ) -> qkv_harness.QkvFixture:
            del rope_dim, seed
            q = torch.empty((1, 1, 1, 1), dtype=torch.bfloat16).expand(1, tokens, q_heads, head_dim)
            k = torch.empty((1, 1, 1, 1), dtype=torch.bfloat16).expand(
                1, tokens, kv_heads, head_dim
            )
            return qkv_harness.QkvFixture(
                operands=QKVPrepareOperands(
                    query=q,
                    key=k,
                    cos=None,
                    sin=None,
                    value=None,
                    q_norm=None,
                    k_norm=None,
                    positions=None,
                    q_out=torch.empty((1,)),
                    k_out=torch.empty((0,)),
                    k_cache=None,
                    v_cache=None,
                    slot_indices=None,
                    paged=True,
                    return_k=False,
                )
            )

        def _capture_launch(operands: QKVPrepareOperands, plan: Any) -> None:
            assert operands.query is not None
            captured.append(
                (int(operands.query.shape[1]), plan.tokens_per_cta, plan.num_warps, plan.use_pdl)
            )

        mp.setattr(qkv_harness, "make_qkv_fixture", _light_qkv_fixture)
        mp.setattr(qkv_harness, "launch_prepare_attention_qkv", _capture_launch)

        def _qkv_sig(
            rows: list[tuple[int, int, int, bool]],
        ) -> tuple[tuple[int, int, int], ...]:
            assert all(not pdl for _, _, _, pdl in rows)
            return tuple((toks, tpc, warps) for toks, tpc, warps, _ in rows)

        for target, stage_defn, exp_pdl_modes in (
            (AcceleratorTarget("cuda", "sm89"), nv_qkv_stages.PREPARE, False),
            (AcceleratorTarget("cuda", "sm120"), nv_qkv_stages.PREPARE, True),
            (AcceleratorTarget("hip", "gfx1201"), amd_qkv_stages.PREPARE, False),
        ):
            assert_stage_distinguishes_all_candidates(
                stage_defn,
                target,
                captured,
                device=cpu,
                expected_count=16,
                transform=_qkv_sig,
            )
            probed: list[tuple[str, bool, int]] = []
            mp.setattr(
                engine,
                "triton_spills",
                make_fake_triton_spills(expected_include_amd_sgpr=target.is_amd_hip, log=probed),
            )
            harness = stage_defn.prepare(cpu, target)
            assert harness.spills is not None
            captured.clear()
            cfg = BlockConfig(block_size=4, num_warps=2)
            assert harness.spills((64,), cfg) == 0
            n_wl = len(qkv_harness.qkv_workloads(64))
            exp_modes = 3 if exp_pdl_modes else 2
            assert probed == [("None", target.is_amd_hip, exp_modes * n_wl)]
            assert any(tpc == 4 and not pdl for _, tpc, _, pdl in captured)
            assert any(
                toks == 1 and tpc == 1 and pdl is exp_pdl_modes for toks, tpc, _, pdl in captured
            )
            assert any(tpc == 4 and pdl for _, tpc, _, pdl in captured) is exp_pdl_modes

    if rdna4_available():
        dev = torch.device("cuda:0")
        target = AcceleratorTarget.from_device(dev)
        harness = amd_qkv_stages.PREPARE.prepare(dev, target)
        assert harness.spills is not None
        for trait_key, cfg in amd_qkv_stages.amd_tuning.ARCH_TUNINGS[
            "gfx1201"
        ].prepare.entries.items():
            assert harness.spills(trait_key, cfg) == 0, (trait_key, cfg)


def test_sampling_make_verify_workload_and_rdna4_fallback_spills() -> None:
    """Verify verify-workload ``draft_probs`` modes and live RDNA4 fallback spill detection."""
    cpu = torch.device("cpu")
    ctrl = sampling_harness.make_controls(temperature=0.8)
    k = sampling_harness.VERIFY_DRAFT_TOKENS

    dirac = sampling_harness.make_verify_workload(
        cpu, batch_size=2, vocab_size=64, controls=ctrl, flat_zeros=False, seed=0
    )
    assert dirac.draft_probs is None
    assert dirac.draft_prob_indices is None

    dense = sampling_harness.make_verify_workload(
        cpu,
        batch_size=2,
        vocab_size=64,
        controls=ctrl,
        flat_zeros=False,
        seed=0,
        draft_probs="dense",
        block_verification=True,
    )
    assert dense.draft_probs is not None
    assert dense.draft_probs.shape == (2, k, 64)
    assert dense.draft_probs.dtype is torch.float32
    assert dense.draft_prob_indices is None

    sparse = sampling_harness.make_verify_workload(
        cpu, batch_size=2, vocab_size=64, controls=ctrl, flat_zeros=False, seed=0, draft_probs=8
    )
    assert sparse.draft_probs is not None
    assert sparse.draft_prob_indices is not None
    assert sparse.draft_probs.shape == (2, k, 8)
    assert sparse.draft_probs.dtype is torch.bfloat16
    assert sparse.draft_prob_indices.shape == (2, k, 8)
    assert sparse.draft_prob_indices.dtype is torch.int64

    for bad in (0, -1, 65, True, False, "sparse"):
        with pytest.raises(ValueError, match="draft_probs must be"):
            sampling_harness.make_verify_workload(
                cpu,
                batch_size=2,
                vocab_size=64,
                controls=ctrl,
                flat_zeros=False,
                seed=0,
                draft_probs=bad,  # type: ignore[arg-type]
            )

    if rdna4_available():
        dev = torch.device("cuda:0")
        live_target = AcceleratorTarget.from_device(dev)
        fb_harness = amd_sampling_stages.FALLBACK.prepare(dev, live_target)
        assert fb_harness.spills is not None
        prod_fb = amd_sampling_stages.amd_tuning.resolve_arch_tuning(live_target).fallback
        assert fb_harness.spills("fallback", prod_fb) == 0
        assert fb_harness.spills("fallback", BlockConfig(4096, 8)) > 0


def _light_sample_workload(
    _dev: torch.device,
    *,
    batch_size: int,
    vocab_size: int,
    controls: Any,
    flat_zeros: bool,
    seed: int,
    with_bitmask: bool = False,
) -> sampling_harness.SampleWorkload:
    del seed, with_bitmask
    val = 0.0 if flat_zeros else 1.0
    logits = torch.full((1, 1), val, dtype=torch.bfloat16).expand(batch_size, vocab_size)
    return sampling_harness.SampleWorkload(logits=logits, controls=controls)


def _light_verify_workload(
    _dev: torch.device,
    *,
    batch_size: int,
    vocab_size: int,
    controls: Any,
    flat_zeros: bool,
    seed: int,
    draft_probs: Any = None,
    block_verification: bool = False,
    **_unused: Any,
) -> sampling_harness.VerifyWorkload:
    del seed, _unused
    num_draft = sampling_harness.VERIFY_DRAFT_TOKENS
    val = 0.0 if flat_zeros else 1.0
    target_logits = torch.full((1, 1, 1), val, dtype=torch.bfloat16).expand(
        batch_size, num_draft + 1, vocab_size
    )
    draft_tokens = torch.empty((batch_size, num_draft), dtype=torch.int64, device="meta")
    draft_probs_t: torch.Tensor | None = None
    draft_prob_indices: torch.Tensor | None = None
    if draft_probs == "dense":
        draft_probs_t = torch.empty(
            (batch_size, num_draft, vocab_size), dtype=torch.float32, device="meta"
        )
    elif isinstance(draft_probs, int) and not isinstance(draft_probs, bool) and draft_probs > 0:
        draft_probs_t = torch.empty(
            (batch_size, num_draft, draft_probs), dtype=torch.bfloat16, device="meta"
        )
        draft_prob_indices = torch.empty(
            (batch_size, num_draft, draft_probs), dtype=torch.int64, device="meta"
        )
    return sampling_harness.VerifyWorkload(
        target_logits=target_logits,
        draft_tokens=draft_tokens,
        controls=controls,
        draft_probs=draft_probs_t,
        draft_prob_indices=draft_prob_indices,
        block_verification=block_verification,
    )


def test_sampling_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all 4 V2 sampling BlockConfig stages distinguish every candidate on all GPUs."""
    cpu = torch.device("cpu")
    targets = (
        (AcceleratorTarget("cuda", "sm80"), 108, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm86"), 82, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm89"), 128, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm120"), 170, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm121"), 48, nv_sampling_stages),
        (AcceleratorTarget("hip", "gfx1200"), 16, amd_sampling_stages),
        (AcceleratorTarget("hip", "gfx1201"), 32, amd_sampling_stages),
    )

    monkeypatch.setattr(sampling_harness, "make_sample_workload", _light_sample_workload)
    monkeypatch.setattr(sampling_harness, "make_verify_workload", _light_verify_workload)

    for target, mp_count, mod in targets:
        captured: list[Any] = []

        def _capture_sample(
            logits: torch.Tensor,
            controls: Any,
            *,
            backend: Any,
            _t: AcceleratorTarget = target,
            _mps: int = mp_count,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            plan = backend.plan(
                _t,
                SamplingInputs(num_rows=int(logits.shape[0]), vocab_size=int(logits.shape[-1])),
                num_multiprocessors=_mps,
            )
            _out.append(
                (
                    "sample",
                    plan,
                    bool(logits[0, 0].item() == 0),
                    controls.top_k,
                    controls.temperature,
                )
            )
            return torch.empty((logits.shape[0],), dtype=torch.int64), torch.empty((1,))

        verify_modes: list[tuple[str, bool, bool]] = []

        def _capture_verify(
            target_logits: torch.Tensor,
            draft_tokens: torch.Tensor,
            draft_probs: torch.Tensor | None,
            controls: Any,
            *,
            draft_prob_indices: torch.Tensor | None = None,
            block_verification: bool = False,
            backend: Any,
            _t: AcceleratorTarget = target,
            _mps: int = mp_count,
            _out: list[Any] = captured,
            _modes: list[tuple[str, bool, bool]] = verify_modes,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            total_steps = int(draft_tokens.shape[0]) * (int(draft_tokens.shape[1]) + 1)
            vocab_size = int(target_logits.shape[-1])
            plan = backend.plan(
                _t,
                SamplingInputs(num_rows=total_steps, vocab_size=vocab_size),
                num_multiprocessors=_mps,
            )
            if draft_probs is not None and draft_prob_indices is None:
                assert draft_probs.shape == (*draft_tokens.shape, vocab_size)
            dp_mode = (
                "dirac"
                if draft_probs is None
                else ("dense" if draft_prob_indices is None else "sparse")
            )
            _modes.append((dp_mode, block_verification, vocab_size % 16 == 0))
            _out.append(
                (
                    "verify",
                    plan,
                    bool(target_logits[0, 0, 0].item() == 0),
                    controls.top_k,
                    controls.temperature,
                )
            )
            return (
                torch.empty((draft_tokens.shape[0], draft_tokens.shape[1] + 1), dtype=torch.int64),
                torch.empty((1,), dtype=torch.int32),
                torch.empty((1,), dtype=torch.int64),
            )

        def _capture_topk(
            logits: torch.Tensor,
            k: int,
            *,
            backend: Any,
            _t: AcceleratorTarget = target,
            _mps: int = mp_count,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            plan = backend.plan(
                _t,
                SamplingInputs(num_rows=int(logits.shape[0]), vocab_size=int(logits.shape[-1])),
                num_multiprocessors=_mps,
            )
            _out.append(("topk", plan, False, k, 0.0))
            return torch.empty((logits.shape[0], k)), torch.empty((logits.shape[0], k))

        monkeypatch.setattr(sampling_harness, "launch_top_k_top_p_sample", _capture_sample)
        monkeypatch.setattr(sampling_harness, "launch_speculative_verify", _capture_verify)
        monkeypatch.setattr(sampling_harness, "launch_vocab_topk", _capture_topk)

        for stage_defn, expected_count, shape_name, extract, forbid_greedy in (
            (mod.STATS, 6, "stats", lambda p: (p.stats_block_v, p.stats_warps), False),
            (mod.COMPACT, 6, "compact", lambda p: (p.compact_block_v, p.compact_warps), True),
            (mod.REDUCE, 2, "reduce", lambda p: (p.reduce_warps,), False),
        ):
            assert_stage_roundtrip(stage_defn, target)

            def _pipe_sig(
                rows: list[Any],
                _ex: Any = extract,
                _no_greedy: bool = forbid_greedy,
            ) -> tuple[Any, ...]:
                if _no_greedy:
                    assert all(temp > 0.0 for _, _, _, _, temp in rows)
                return tuple((kind, plan.num_chunks, _ex(plan)) for kind, plan, _, _, _ in rows)

            assert_stage_distinguishes_all_candidates(
                stage_defn,
                target,
                captured,
                shapes=(shape_name,),
                device=cpu,
                expected_count=expected_count,
                transform=_pipe_sig,
            )

        def _fallback_sig(rows: list[Any]) -> tuple[Any, ...]:
            assert all(is_zero and tk == 0 for _, _, is_zero, tk, _ in rows)
            return tuple(
                (kind, plan.fallback_block_v, plan.fallback_warps) for kind, plan, _, _, _ in rows
            )

        assert_stage_roundtrip(mod.FALLBACK, target)
        assert_stage_distinguishes_all_candidates(
            mod.FALLBACK,
            target,
            captured,
            shapes=("fallback",),
            device=cpu,
            expected_count=6,
            transform=_fallback_sig,
        )

        # Verify AMD SGPR spill policy & kernel scoping: pipeline stages strictly check their
        # own kernels with 0 SGPR spills; fallback permits zero-scratch SGPR-to-VGPR spills.
        for stage_defn, exp_sgpr, exp_probes, exp_kernels in (
            (mod.STATS, target.is_amd_hip, 6, sampling_harness._STATS_KERNELS),
            (mod.COMPACT, target.is_amd_hip, 5, sampling_harness._COMPACT_KERNELS),
            (mod.REDUCE, target.is_amd_hip, 6, sampling_harness._REDUCE_KERNELS),
            (mod.FALLBACK, False, 5, sampling_harness._FALLBACK_KERNELS),
        ):
            probed: list[tuple[str, bool, int]] = []
            verify_modes.clear()
            monkeypatch.setattr(
                engine,
                "triton_spills",
                make_fake_triton_spills(
                    expected_kernel=exp_kernels,
                    expected_require_kernels=exp_kernels,
                    expected_include_amd_sgpr=exp_sgpr,
                    log=probed,
                ),
            )
            harness = stage_defn.prepare(cpu, target)
            assert harness.spills is not None
            assert stage_defn.tuning is not None
            assert stage_defn.prod_cfg is not None
            arch_tbl = stage_defn.tuning.resolve_arch_tuning(target)
            shape = stage_defn.resolve_shapes(target)[0]
            assert harness.spills(shape, stage_defn.prod_cfg(arch_tbl, shape)) == 0
            exp_label = ",".join(getattr(k, "__name__", str(k)) for k in exp_kernels)
            assert probed == [(exp_label, exp_sgpr, exp_probes)]
            assert verify_modes == [
                ("dirac", False, True),
                ("dense", True, False),
                ("sparse", True, True),
            ]
