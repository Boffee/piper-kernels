"""Shared GPU workload harnesses and spill probes for ``sampling`` autotuning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._sampling._tuning import FallbackConfig, PipelineConfig
from piper_kernels.ops._sampling.contracts import SamplingBackend
from piper_kernels.ops._sampling.dispatch import (
    launch_speculative_verify,
    launch_top_k_top_p_sample,
)
from piper_kernels.ops._sampling.kernels import (
    sample_stage5_fallback_kernel,
    verify_stage4b_fallback_kernel,
    verify_stage5_accept_and_sample_kernel,
    verify_stage5b_fallback_sample_kernel,
    vocab_stage1_reduce_kernel,
    vocab_stage1_stats_kernel,
    vocab_stage3_compact_kernel,
    vocab_stage4_top64_kernel,
)
from piper_kernels.ops._sampling.validation import ValidatedSamplingControls

from ..engine import CandidateFamily, StageHarness, triton_spills

PIPELINE_VOCAB_SIZE = 128_256
FALLBACK_VOCAB_SIZE = 32_768
PIPELINE_SAMPLE_BATCHES: tuple[int, ...] = (4, 16, 64)
FALLBACK_SAMPLE_BATCHES: tuple[int, ...] = (1, 8, 32)
VERIFY_DRAFT_TOKENS = 4

FALLBACK_SPACE: tuple[CandidateFamily[FallbackConfig], ...] = (
    CandidateFamily(
        FallbackConfig,
        axes={
            "block_v": (1024, 2048, 4096),
            "warps": (4, 8),
        },
    ),
)


def make_controls(
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    seed: int = 42,
    pos: int = 7,
) -> ValidatedSamplingControls:
    """Build scalar-only validated sampling controls for benchmark workloads."""
    return ValidatedSamplingControls(
        temperature=temperature,
        temperature_tensor=None,
        top_k=top_k,
        top_k_tensor=None,
        top_p=top_p,
        top_p_tensor=None,
        min_p=min_p,
        min_p_tensor=None,
        presence_penalty=0.0,
        presence_penalty_tensor=None,
        frequency_penalty=0.0,
        frequency_penalty_tensor=None,
        repetition_penalty=1.0,
        repetition_penalty_tensor=None,
        seed=seed,
        seed_tensor=None,
        pos=pos,
        pos_tensor=None,
    )


def check_sampling_tokens(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Check sampled/verified int64 token IDs while tolerating rare 1-ULP CDF boundary flips."""
    if out.dtype != ref.dtype or out.shape != ref.shape:
        return False
    if torch.equal(ref, out):
        return True
    if not bool((out >= -1).all()):
        return False
    return float((ref == out).float().mean().item()) >= 0.95


@dataclass(frozen=True, slots=True)
class SampleWorkload:
    """Deterministic synthetic workload for ``launch_top_k_top_p_sample``."""

    logits: torch.Tensor
    controls: ValidatedSamplingControls


@dataclass(frozen=True, slots=True)
class VerifyWorkload:
    """Deterministic synthetic workload for ``launch_speculative_verify``."""

    target_logits: torch.Tensor
    draft_tokens: torch.Tensor
    controls: ValidatedSamplingControls


def make_sample_workload(
    dev: torch.device,
    *,
    batch_size: int,
    vocab_size: int,
    controls: ValidatedSamplingControls,
    flat_zeros: bool,
    seed: int,
) -> SampleWorkload:
    """Allocate a synthetic sampling workload on ``dev``."""
    if flat_zeros:
        logits = torch.zeros((batch_size, vocab_size), device=dev, dtype=torch.bfloat16)
    else:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        logits = torch.randn((batch_size, vocab_size), generator=gen, dtype=torch.bfloat16).to(dev)
    return SampleWorkload(logits=logits, controls=controls)


def make_verify_workload(
    dev: torch.device,
    *,
    batch_size: int,
    num_draft: int,
    vocab_size: int,
    controls: ValidatedSamplingControls,
    flat_zeros: bool,
    seed: int,
) -> VerifyWorkload:
    """Allocate a synthetic speculative-verification workload on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if flat_zeros:
        target_logits = torch.zeros(
            (batch_size, num_draft + 1, vocab_size), device=dev, dtype=torch.bfloat16
        )
    else:
        target_logits = torch.randn(
            (batch_size, num_draft + 1, vocab_size), generator=gen, dtype=torch.bfloat16
        ).to(dev)
    draft_tokens = torch.randint(
        0, vocab_size, (batch_size, num_draft), generator=gen, dtype=torch.int64
    ).to(dev)
    return VerifyWorkload(
        target_logits=target_logits,
        draft_tokens=draft_tokens,
        controls=controls,
    )


def _run_sample(wl: SampleWorkload, backend: SamplingBackend) -> torch.Tensor:
    token_ids, _ = launch_top_k_top_p_sample(
        wl.logits,
        wl.controls,
        seen_mask=None,
        token_counts=None,
        state_indices=None,
        token_bitmask=None,
        backend=backend,
    )
    return token_ids


def _run_verify(wl: VerifyWorkload, backend: SamplingBackend) -> torch.Tensor:
    out_tokens, _, _ = launch_speculative_verify(
        wl.target_logits,
        wl.draft_tokens,
        None,
        wl.controls,
        valid_len=None,
        logit_offsets=None,
        seen_mask=None,
        token_counts=None,
        state_indices=None,
        token_bitmask=None,
        backend=backend,
    )
    return out_tokens


def build_pipeline_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[PipelineConfig], SamplingBackend],
) -> StageHarness[str, PipelineConfig]:
    """Build a Model C harness for ``sampling.pipeline`` across greedy, stochastic, and verify."""
    is_amd = target.is_amd_hip
    greedy_ctrl = make_controls(temperature=0.0, seed=11, pos=3)
    stoch_ctrl = make_controls(temperature=0.8, top_k=50, top_p=0.9, min_p=0.02, seed=42, pos=7)
    verify_ctrl = make_controls(temperature=0.8, top_k=32, top_p=0.9, seed=77, pos=5)

    @cache
    def _spill_workloads() -> tuple[SampleWorkload, VerifyWorkload]:
        return (
            make_sample_workload(
                dev,
                batch_size=16,
                vocab_size=PIPELINE_VOCAB_SIZE,
                controls=stoch_ctrl,
                flat_zeros=False,
                seed=701,
            ),
            make_verify_workload(
                dev,
                batch_size=4,
                num_draft=VERIFY_DRAFT_TOKENS,
                vocab_size=PIPELINE_VOCAB_SIZE,
                controls=verify_ctrl,
                flat_zeros=False,
                seed=702,
            ),
        )

    def spills(_shape: str, cfg: PipelineConfig) -> int:
        be = make_be(cfg)
        sample_wl, verify_wl = _spill_workloads()

        def sample_probe() -> object:
            return _run_sample(sample_wl, be)

        def verify_probe() -> object:
            return _run_verify(verify_wl, be)

        both_probes = (sample_probe, verify_probe)
        return max(
            triton_spills(vocab_stage1_stats_kernel, both_probes, include_amd_sgpr=is_amd),
            triton_spills(vocab_stage1_reduce_kernel, both_probes, include_amd_sgpr=is_amd),
            triton_spills(vocab_stage3_compact_kernel, both_probes, include_amd_sgpr=is_amd),
            triton_spills(vocab_stage4_top64_kernel, both_probes, include_amd_sgpr=is_amd),
            triton_spills(
                verify_stage5_accept_and_sample_kernel, verify_probe, include_amd_sgpr=is_amd
            ),
        )

    def runners(_shape: str) -> list[Callable[[PipelineConfig], torch.Tensor]]:
        out: list[Callable[[PipelineConfig], torch.Tensor]] = []
        for idx, batch in enumerate(PIPELINE_SAMPLE_BATCHES):
            wl_g = make_sample_workload(
                dev,
                batch_size=batch,
                vocab_size=PIPELINE_VOCAB_SIZE,
                controls=greedy_ctrl,
                flat_zeros=False,
                seed=100 + idx,
            )
            wl_s = make_sample_workload(
                dev,
                batch_size=batch,
                vocab_size=PIPELINE_VOCAB_SIZE,
                controls=stoch_ctrl,
                flat_zeros=False,
                seed=200 + idx,
            )

            def _make_sample_runner(
                wl: SampleWorkload,
            ) -> Callable[[PipelineConfig], torch.Tensor]:
                return lambda cfg, _wl=wl: _run_sample(_wl, make_be(cfg))

            out.append(_make_sample_runner(wl_g))
            out.append(_make_sample_runner(wl_s))

        wl_v = make_verify_workload(
            dev,
            batch_size=8,
            num_draft=VERIFY_DRAFT_TOKENS,
            vocab_size=PIPELINE_VOCAB_SIZE,
            controls=verify_ctrl,
            flat_zeros=False,
            seed=300,
        )
        out.append(lambda cfg, _wl=wl_v: _run_verify(_wl, make_be(cfg)))
        return out

    return StageHarness(runners=runners, spills=spills, check=check_sampling_tokens)


def build_fallback_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[FallbackConfig], SamplingBackend],
) -> StageHarness[str, FallbackConfig]:
    """Build a Model C harness for ``sampling.fallback`` using flat zero-logit tie workloads."""
    is_amd = target.is_amd_hip
    fb_ctrl = make_controls(temperature=1.0, top_k=0, top_p=0.95, seed=99, pos=13)

    @cache
    def _spill_workloads() -> tuple[SampleWorkload, VerifyWorkload]:
        return (
            make_sample_workload(
                dev,
                batch_size=8,
                vocab_size=FALLBACK_VOCAB_SIZE,
                controls=fb_ctrl,
                flat_zeros=True,
                seed=801,
            ),
            make_verify_workload(
                dev,
                batch_size=4,
                num_draft=VERIFY_DRAFT_TOKENS,
                vocab_size=FALLBACK_VOCAB_SIZE,
                controls=fb_ctrl,
                flat_zeros=True,
                seed=802,
            ),
        )

    def spills(_shape: str, cfg: FallbackConfig) -> int:
        be = make_be(cfg)
        sample_wl, verify_wl = _spill_workloads()

        def sample_probe() -> object:
            return _run_sample(sample_wl, be)

        def verify_probe() -> object:
            return _run_verify(verify_wl, be)

        return max(
            triton_spills(sample_stage5_fallback_kernel, sample_probe, include_amd_sgpr=is_amd),
            triton_spills(verify_stage4b_fallback_kernel, verify_probe, include_amd_sgpr=is_amd),
            triton_spills(
                verify_stage5b_fallback_sample_kernel, verify_probe, include_amd_sgpr=is_amd
            ),
        )

    def runners(_shape: str) -> list[Callable[[FallbackConfig], torch.Tensor]]:
        out: list[Callable[[FallbackConfig], torch.Tensor]] = []
        for idx, batch in enumerate(FALLBACK_SAMPLE_BATCHES):
            wl = make_sample_workload(
                dev,
                batch_size=batch,
                vocab_size=FALLBACK_VOCAB_SIZE,
                controls=fb_ctrl,
                flat_zeros=True,
                seed=400 + idx,
            )

            def _make_sample_runner(
                work: SampleWorkload = wl,
            ) -> Callable[[FallbackConfig], torch.Tensor]:
                return lambda cfg, _wl=work: _run_sample(_wl, make_be(cfg))

            out.append(_make_sample_runner())

        wl_v = make_verify_workload(
            dev,
            batch_size=4,
            num_draft=VERIFY_DRAFT_TOKENS,
            vocab_size=FALLBACK_VOCAB_SIZE,
            controls=fb_ctrl,
            flat_zeros=True,
            seed=500,
        )
        out.append(lambda cfg, _wl=wl_v: _run_verify(_wl, make_be(cfg)))
        return out

    return StageHarness(runners=runners, spills=spills, check=check_sampling_tokens)


__all__ = [
    "FALLBACK_SAMPLE_BATCHES",
    "FALLBACK_SPACE",
    "FALLBACK_VOCAB_SIZE",
    "PIPELINE_SAMPLE_BATCHES",
    "PIPELINE_VOCAB_SIZE",
    "VERIFY_DRAFT_TOKENS",
    "SampleWorkload",
    "VerifyWorkload",
    "build_fallback_harness",
    "build_pipeline_harness",
    "check_sampling_tokens",
    "make_controls",
    "make_sample_workload",
    "make_verify_workload",
]
