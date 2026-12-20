"""CPU and optional live RDNA4 tests for Conv3D, QKV prepare, and sampling autotune plugins."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from _accelerators import rdna4_available

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._sampling.contracts import SamplingInputs
from scripts.autotune import engine
from scripts.autotune.convrot_int8_conv3d import amd as amd_conv3d_stages
from scripts.autotune.qkv_prepare import _harness as qkv_harness
from scripts.autotune.qkv_prepare import amd as amd_qkv_stages
from scripts.autotune.qkv_prepare import nvidia as nv_qkv_stages
from scripts.autotune.sampling import _harness as sampling_harness
from scripts.autotune.sampling import amd as amd_sampling_stages
from scripts.autotune.sampling import nvidia as nv_sampling_stages

from ._helpers import assert_stage_distinguishes_all_candidates, assert_stage_roundtrip


def test_convrot_int8_conv3d_amd_boundaries_and_zero_spill() -> None:
    """Verify AMD Conv3D rule-builder boundary contracts and live RDNA4 zero-spill probes."""
    amd_conv_rebuilt, _ = assert_stage_roundtrip(
        amd_conv3d_stages.CONVOLUTION, AcceleratorTarget("hip", "gfx1201")
    )
    # Narrow outputs / tiny rows keep block_n=64; unaligned outputs (384) keep wide 128-col tiles.
    assert (
        amd_conv3d_stages.amd_tuning.match_convolution_config(
            amd_conv_rebuilt, rows=3072, outputs=32
        ).block_n
        == 64
    )
    assert (
        amd_conv3d_stages.amd_tuning.match_convolution_config(
            amd_conv_rebuilt, rows=18, outputs=384
        ).block_n
        == 64
    )
    assert (
        amd_conv3d_stages.amd_tuning.match_convolution_config(
            amd_conv_rebuilt, rows=20160, outputs=384
        ).block_n
        == 128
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
            for prep_rule in arch_tbl.preparation.rules:
                assert prep_harness.spills(prep_rule.max_channels, prep_rule.cfg) == 0, (
                    arch_name,
                    prep_rule,
                )
            for conv_rule in arch_tbl.convolution.rules:
                assert conv_harness.spills((1280, 256), conv_rule.cfg) == 0, (
                    arch_name,
                    conv_rule,
                )


def test_qkv_prepare_autotune_rule_compression() -> None:
    """Verify qkv_prepare PDL hardware skip reason, 2-D compression, and zero-spill probes."""
    pdl_sm89 = engine.describe_stage_space(
        nv_qkv_stages.PREPARE_PDL, AcceleratorTarget("cuda", "sm89")
    )
    assert "requires hardware PDL support" in pdl_sm89

    # Non-identical d tiers keep their sealing catch-all so smaller d never leaks into wider d's
    # max_tokens rules, while identical trailing tiers and 1-point interior ties collapse cleanly.
    c1 = qkv_harness.PrepareConfig(num_warps=1, tokens_per_cta=1)
    c2 = qkv_harness.PrepareConfig(num_warps=2, tokens_per_cta=1)
    c4 = qkv_harness.PrepareConfig(num_warps=4, tokens_per_cta=1)
    c_blip = qkv_harness.PrepareConfig(num_warps=1, tokens_per_cta=8)
    synthetic = engine.StageReport(
        name="qkv_prepare.prepare",
        results=(
            engine.ShapeResult((64, 1), c2, 1.0, 0, c1, 1.0, 4),
            engine.ShapeResult((64, 64), c1, 1.0, 0, c1, 1.0, 16),
            engine.ShapeResult((64, 256), c_blip, 1.0, 0, c1, 1.0, 16),
            engine.ShapeResult((64, 1024), c1, 1.0, 0, c1, 1.0, 16),
            engine.ShapeResult((128, 1), c4, 1.0, 0, c1, 1.0, 4),
            engine.ShapeResult((128, 64), c1, 1.0, 0, c1, 1.0, 16),
            engine.ShapeResult((128, 1024), c1, 1.0, 0, c1, 1.0, 16),
            engine.ShapeResult((256, 1), c1, 1.0, 0, c1, 1.0, 4),
            engine.ShapeResult((256, 1024), c1, 1.0, 0, c1, 1.0, 16),
        ),
        prep_s=0.0,
        coarse_s=0.0,
        fine_s=0.0,
    )
    rules = qkv_harness.build_prepare_rules(synthetic)
    assert rules == (
        qkv_harness.PrepareRule(max_head_dim=64, max_tokens=1, cfg=c2),
        qkv_harness.PrepareRule(max_head_dim=64, cfg=c1),
        qkv_harness.PrepareRule(max_head_dim=128, max_tokens=1, cfg=c4),
        qkv_harness.PrepareRule(cfg=c1),
    )
    assert qkv_harness.match_prepare_config(rules, head_dim=64, total_tokens=1) == c2
    assert qkv_harness.match_prepare_config(rules, head_dim=64, total_tokens=256) == c1
    assert qkv_harness.match_prepare_config(rules, head_dim=128, total_tokens=1) == c4
    assert qkv_harness.match_prepare_config(rules, head_dim=256, total_tokens=1) == c1

    if rdna4_available():
        dev = torch.device("cuda:0")
        target = AcceleratorTarget.from_device(dev)
        harness = amd_qkv_stages.PREPARE.prepare(dev, target)
        assert harness.spills is not None
        for rule in amd_qkv_stages.amd_tuning.ARCH_TUNINGS["gfx1201"].prepare.rules:
            head_dim = 1024 if rule.max_head_dim is None else rule.max_head_dim
            assert harness.spills((head_dim, 16), rule.cfg) == 0, (head_dim, rule.cfg)


def test_sampling_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sampling.pipeline and sampling.fallback distinguish every candidate on all GPUs."""
    cpu = torch.device("cpu")
    targets = (
        (AcceleratorTarget("cuda", "sm80"), 108, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm86"), 80, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm89"), 128, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm120"), 170, nv_sampling_stages),
        (AcceleratorTarget("cuda", "sm121"), 48, nv_sampling_stages),
        (AcceleratorTarget("hip", "gfx1200"), 28, amd_sampling_stages),
        (AcceleratorTarget("hip", "gfx1201"), 32, amd_sampling_stages),
    )

    def _light_sample_workload(
        _dev: torch.device,
        *,
        batch_size: int,
        vocab_size: int,
        controls: Any,
        flat_zeros: bool,
        seed: int,
    ) -> sampling_harness.SampleWorkload:
        del seed
        val = 0.0 if flat_zeros else 1.0
        logits = torch.full((1, 1), val, dtype=torch.bfloat16).expand(batch_size, vocab_size)
        return sampling_harness.SampleWorkload(logits=logits, controls=controls)

    def _light_verify_workload(
        _dev: torch.device,
        *,
        batch_size: int,
        num_draft: int,
        vocab_size: int,
        controls: Any,
        flat_zeros: bool,
        seed: int,
        with_draft_probs: bool = False,
        with_seen_mask: bool = False,
        block_verification: bool = False,
    ) -> sampling_harness.VerifyWorkload:
        del seed, with_draft_probs, with_seen_mask
        val = 0.0 if flat_zeros else 1.0
        target_logits = torch.full((1, 1, 1), val, dtype=torch.bfloat16).expand(
            batch_size, num_draft + 1, vocab_size
        )
        draft_tokens = torch.empty((batch_size, num_draft), dtype=torch.int64, device="meta")
        return sampling_harness.VerifyWorkload(
            target_logits=target_logits,
            draft_tokens=draft_tokens,
            controls=controls,
            block_verification=block_verification,
        )

    monkeypatch.setattr(sampling_harness, "make_sample_workload", _light_sample_workload)
    monkeypatch.setattr(sampling_harness, "make_verify_workload", _light_verify_workload)

    for target, sm_count, mod in targets:
        captured: list[Any] = []

        def _capture_sample(
            logits: torch.Tensor,
            controls: Any,
            *,
            backend: Any,
            _t: AcceleratorTarget = target,
            _sms: int = sm_count,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            plan = backend.plan(
                _t,
                SamplingInputs(num_rows=int(logits.shape[0]), vocab_size=int(logits.shape[-1])),
                sm_count=_sms,
            )
            _out.append(("sample", plan, bool(logits[0, 0].item() == 0), controls.top_k))
            return torch.empty((logits.shape[0],), dtype=torch.int64), torch.empty((1,))

        def _capture_verify(
            target_logits: torch.Tensor,
            draft_tokens: torch.Tensor,
            _draft_probs: Any,
            controls: Any,
            *,
            backend: Any,
            _t: AcceleratorTarget = target,
            _sms: int = sm_count,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            total_steps = int(draft_tokens.shape[0]) * (int(draft_tokens.shape[1]) + 1)
            plan = backend.plan(
                _t,
                SamplingInputs(num_rows=total_steps, vocab_size=int(target_logits.shape[-1])),
                sm_count=_sms,
            )
            _out.append(("verify", plan, bool(target_logits[0, 0, 0].item() == 0), controls.top_k))
            return (
                torch.empty((draft_tokens.shape[0], draft_tokens.shape[1] + 1), dtype=torch.int64),
                torch.empty((1,), dtype=torch.int32),
                torch.empty((1,), dtype=torch.int64),
            )

        monkeypatch.setattr(sampling_harness, "launch_top_k_top_p_sample", _capture_sample)
        monkeypatch.setattr(sampling_harness, "launch_speculative_verify", _capture_verify)

        assert_stage_distinguishes_all_candidates(
            mod.PIPELINE,
            target,
            captured,
            shapes=("pipeline",),
            device=cpu,
            expected_count=72,
            transform=lambda rows: tuple(
                (
                    kind,
                    plan.block_v,
                    plan.num_chunks,
                    plan.stats_warps,
                    plan.compact_warps,
                    plan.reduce_warps,
                )
                for kind, plan, _is_zero, _tk in rows
            ),
        )

        def _fallback_sig(rows: list[Any]) -> tuple[Any, ...]:
            assert all(is_zero and tk == 0 for _, _, is_zero, tk in rows)
            return tuple(
                (kind, plan.fallback_block_v, plan.fallback_warps)
                for kind, plan, _is_zero, _tk in rows
            )

        assert_stage_distinguishes_all_candidates(
            mod.FALLBACK,
            target,
            captured,
            shapes=("fallback",),
            device=cpu,
            expected_count=6,
            transform=_fallback_sig,
        )
