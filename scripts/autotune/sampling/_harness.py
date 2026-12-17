"""Shared GPU workload harnesses and spill probes for ``sampling`` autotuning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, partial

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._sampling._tuning import FallbackConfig, PipelineConfig
from piper_kernels.ops._sampling.contracts import SamplingBackend
from piper_kernels.ops._sampling.dispatch import (
    launch_speculative_verify,
    launch_top_k_top_p_sample,
    launch_vocab_topk,
)
from piper_kernels.ops._sampling.validation import ValidatedSamplingControls

from ..engine import (
    CandidateFamily,
    Refine,
    StageDefinition,
    StageHarness,
    VendorPlugin,
    all_launched_spills,
)

PIPELINE_VOCAB_SIZE = 128_256
FALLBACK_VOCAB_SIZE = 32_768
PIPELINE_SAMPLE_BATCHES: tuple[int, ...] = (1, 4, 16, 64)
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
    presence_penalty: float = 0.0,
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
        presence_penalty=presence_penalty,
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
class TopKWorkload:
    """Deterministic synthetic workload for ``launch_vocab_topk``."""

    logits: torch.Tensor
    k: int


@dataclass(frozen=True, slots=True)
class VerifyWorkload:
    """Deterministic synthetic workload for ``launch_speculative_verify``."""

    target_logits: torch.Tensor
    draft_tokens: torch.Tensor
    controls: ValidatedSamplingControls
    draft_probs: torch.Tensor | None = None
    seen_mask: torch.Tensor | None = None
    block_verification: bool = False


type _SamplingWorkload = SampleWorkload | TopKWorkload | VerifyWorkload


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
        logits_cpu = torch.randn((batch_size, vocab_size), generator=gen, dtype=torch.float32)
        # Inject realistic peaked LLM top-token logits so stochastic top-k/top-p/min-p
        # workloads exercise the top-64 fast path instead of overflowing into fallback.
        peak = min(12, vocab_size)
        logits_cpu[:, :peak] += torch.linspace(12.0, 8.5, peak, dtype=torch.float32)
        logits = logits_cpu.to(device=dev, dtype=torch.bfloat16)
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
    with_draft_probs: bool = False,
    with_seen_mask: bool = False,
    block_verification: bool = False,
) -> VerifyWorkload:
    """Allocate a synthetic speculative-verification workload on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if flat_zeros:
        target_logits = torch.zeros(
            (batch_size, num_draft + 1, vocab_size), device=dev, dtype=torch.bfloat16
        )
    else:
        logits_cpu = torch.randn(
            (batch_size, num_draft + 1, vocab_size), generator=gen, dtype=torch.float32
        )
        peak = min(12, vocab_size)
        logits_cpu[..., :peak] += torch.linspace(12.0, 8.5, peak, dtype=torch.float32)
        target_logits = logits_cpu.to(device=dev, dtype=torch.bfloat16)
    draft_tokens = torch.randint(
        0, vocab_size, (batch_size, num_draft), generator=gen, dtype=torch.int64
    ).to(dev)
    draft_probs = (
        torch.softmax(target_logits[:, :num_draft].float(), dim=-1).to(torch.bfloat16)
        if with_draft_probs
        else None
    )
    packed_words = (vocab_size + 31) // 32
    seen_mask = (
        torch.randint(
            -(1 << 31), (1 << 31) - 1, (batch_size, packed_words), generator=gen, dtype=torch.int32
        ).to(dev)
        if with_seen_mask
        else None
    )
    return VerifyWorkload(
        target_logits=target_logits,
        draft_tokens=draft_tokens,
        controls=controls,
        draft_probs=draft_probs,
        seen_mask=seen_mask,
        block_verification=block_verification,
    )


def _run_workload(wl: _SamplingWorkload, backend: SamplingBackend) -> torch.Tensor:
    if isinstance(wl, SampleWorkload):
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
    if isinstance(wl, TopKWorkload):
        _, out_ids = launch_vocab_topk(wl.logits, wl.k, backend=backend)
        return out_ids
    out_tokens, _, _ = launch_speculative_verify(
        wl.target_logits,
        wl.draft_tokens,
        wl.draft_probs,
        wl.controls,
        valid_len=None,
        logit_offsets=None,
        seen_mask=wl.seen_mask,
        token_counts=None,
        state_indices=None,
        token_bitmask=None,
        block_verification=wl.block_verification,
        backend=backend,
    )
    return out_tokens


def _build_sampling_stage_harness[CfgT](
    target: AcceleratorTarget,
    *,
    make_workloads: Callable[[], Sequence[_SamplingWorkload]],
    make_spill_workloads: Callable[[], Sequence[_SamplingWorkload]],
    make_be: Callable[[CfgT], SamplingBackend],
) -> StageHarness[str, CfgT]:
    """Shared Model C harness builder for sampling pipeline and fallback stages."""
    cached_spill_workloads = cache(make_spill_workloads)

    def spills(_shape: str, cfg: CfgT) -> int:
        be = make_be(cfg)
        return all_launched_spills(
            target, [partial(_run_workload, wl, be) for wl in cached_spill_workloads()]
        )

    def _run_one(wl: _SamplingWorkload, cfg: CfgT) -> torch.Tensor:
        return _run_workload(wl, make_be(cfg))

    def runners(_shape: str) -> list[Callable[[CfgT], torch.Tensor]]:
        return [partial(_run_one, wl) for wl in make_workloads()]

    return StageHarness(runners=runners, spills=spills, check=check_sampling_tokens)


def build_pipeline_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[PipelineConfig], SamplingBackend],
) -> StageHarness[str, PipelineConfig]:
    """Build a Model C harness for ``sampling.pipeline`` across greedy, stochastic, and verify."""
    greedy_ctrl = make_controls(temperature=0.0, seed=11, pos=3)
    stoch_ctrl = make_controls(temperature=0.8, top_k=50, top_p=0.9, min_p=0.02, seed=42, pos=7)
    verify_ctrl = make_controls(temperature=0.8, top_k=32, top_p=0.9, seed=77, pos=5)

    def _workloads() -> list[_SamplingWorkload]:
        out: list[_SamplingWorkload] = []
        for idx, batch in enumerate(PIPELINE_SAMPLE_BATCHES):
            out.append(
                make_sample_workload(
                    dev,
                    batch_size=batch,
                    vocab_size=PIPELINE_VOCAB_SIZE,
                    controls=greedy_ctrl,
                    flat_zeros=False,
                    seed=100 + idx,
                )
            )
            out.append(
                make_sample_workload(
                    dev,
                    batch_size=batch,
                    vocab_size=PIPELINE_VOCAB_SIZE,
                    controls=stoch_ctrl,
                    flat_zeros=False,
                    seed=200 + idx,
                )
            )
        out.append(
            make_verify_workload(
                dev,
                batch_size=8,
                num_draft=VERIFY_DRAFT_TOKENS,
                vocab_size=PIPELINE_VOCAB_SIZE,
                controls=verify_ctrl,
                flat_zeros=False,
                seed=300,
            )
        )
        return out

    def _spill_workloads() -> tuple[_SamplingWorkload, ...]:
        sample_wl = make_sample_workload(
            dev,
            batch_size=16,
            vocab_size=PIPELINE_VOCAB_SIZE,
            controls=stoch_ctrl,
            flat_zeros=False,
            seed=701,
        )
        return (
            sample_wl,
            TopKWorkload(logits=sample_wl.logits, k=1),
            TopKWorkload(logits=sample_wl.logits, k=16),
            make_verify_workload(
                dev,
                batch_size=4,
                num_draft=VERIFY_DRAFT_TOKENS,
                vocab_size=PIPELINE_VOCAB_SIZE,
                controls=verify_ctrl,
                flat_zeros=False,
                seed=702,
            ),
            make_verify_workload(
                dev,
                batch_size=4,
                num_draft=VERIFY_DRAFT_TOKENS,
                vocab_size=PIPELINE_VOCAB_SIZE,
                controls=make_controls(
                    temperature=0.8, top_k=32, top_p=0.9, presence_penalty=1.5, seed=77, pos=5
                ),
                flat_zeros=False,
                seed=703,
                with_draft_probs=True,
                with_seen_mask=True,
                block_verification=True,
            ),
        )

    return _build_sampling_stage_harness(
        target,
        make_workloads=_workloads,
        make_spill_workloads=_spill_workloads,
        make_be=make_be,
    )


def build_fallback_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[FallbackConfig], SamplingBackend],
) -> StageHarness[str, FallbackConfig]:
    """Build a Model C harness for ``sampling.fallback`` using flat zero-logit tie workloads."""
    fb_ctrl = make_controls(temperature=1.0, top_k=0, top_p=0.95, seed=99, pos=13)

    def _workloads() -> list[_SamplingWorkload]:
        out: list[_SamplingWorkload] = [
            make_sample_workload(
                dev,
                batch_size=batch,
                vocab_size=FALLBACK_VOCAB_SIZE,
                controls=fb_ctrl,
                flat_zeros=True,
                seed=400 + idx,
            )
            for idx, batch in enumerate(FALLBACK_SAMPLE_BATCHES)
        ]
        out.append(
            make_verify_workload(
                dev,
                batch_size=4,
                num_draft=VERIFY_DRAFT_TOKENS,
                vocab_size=FALLBACK_VOCAB_SIZE,
                controls=fb_ctrl,
                flat_zeros=True,
                seed=500,
            )
        )
        return out

    def _spill_workloads() -> tuple[_SamplingWorkload, ...]:
        fb_sample_wl = make_sample_workload(
            dev,
            batch_size=8,
            vocab_size=FALLBACK_VOCAB_SIZE,
            controls=fb_ctrl,
            flat_zeros=True,
            seed=801,
        )
        return (
            fb_sample_wl,
            TopKWorkload(logits=fb_sample_wl.logits, k=16),
            make_verify_workload(
                dev,
                batch_size=4,
                num_draft=VERIFY_DRAFT_TOKENS,
                vocab_size=FALLBACK_VOCAB_SIZE,
                controls=fb_ctrl,
                flat_zeros=True,
                seed=802,
            ),
            make_verify_workload(
                dev,
                batch_size=4,
                num_draft=VERIFY_DRAFT_TOKENS,
                vocab_size=FALLBACK_VOCAB_SIZE,
                controls=make_controls(
                    temperature=1.0, top_k=0, top_p=0.95, presence_penalty=1.5, seed=99, pos=13
                ),
                flat_zeros=True,
                seed=803,
                with_draft_probs=True,
                with_seen_mask=True,
                block_verification=True,
            ),
        )

    return _build_sampling_stage_harness(
        target,
        make_workloads=_workloads,
        make_spill_workloads=_spill_workloads,
        make_be=make_be,
    )


def register_shared_stages[ArchT, BackendT: SamplingBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    vendor_label: str,
    ctas_per_sm: tuple[int, ...],
) -> tuple[StageDefinition[str, PipelineConfig], StageDefinition[str, FallbackConfig]]:
    """Register ``sampling.pipeline`` and ``sampling.fallback`` for one accelerator backend."""
    return (
        vendor.register_field_stage(
            stage_id="sampling.pipeline",
            description=(
                f"Tune {vendor_label} sampling pipeline (block_v, ctas_per_sm, "
                "stage1/compact/reduce warps) across greedy, stochastic top-k/top-p, and "
                "speculative verify workloads."
            ),
            patch_field="pipeline",
            space=(
                CandidateFamily(
                    PipelineConfig,
                    axes={
                        "block_v": (1024, 2048, 4096),
                        "ctas_per_sm": ctas_per_sm,
                        "stage1_warps": (4, 8),
                        "compact_warps": Refine((4, 8), coarse=4),
                        "reduce_warps": Refine((4, 8), coarse=4),
                    },
                ),
            ),
            spill_key=lambda _s, c: (c.block_v, c.stage1_warps, c.compact_warps, c.reduce_warps),
            prepare=vendor.prepare_field("pipeline", build_pipeline_harness),
            use_cuda_graph=True,
        ),
        vendor.register_field_stage(
            stage_id="sampling.fallback",
            description=(
                f"Tune {vendor_label} exact radix/CDF fallback (block_v, warps) on flat-tie "
                "workloads exercising sample_stage5 and verify_stage4b/5b fallback kernels."
            ),
            patch_field="fallback",
            space=FALLBACK_SPACE,
            prepare=vendor.prepare_field("fallback", build_fallback_harness),
        ),
    )


__all__ = [
    "FALLBACK_SAMPLE_BATCHES",
    "FALLBACK_SPACE",
    "FALLBACK_VOCAB_SIZE",
    "PIPELINE_SAMPLE_BATCHES",
    "PIPELINE_VOCAB_SIZE",
    "VERIFY_DRAFT_TOKENS",
    "SampleWorkload",
    "TopKWorkload",
    "VerifyWorkload",
    "build_fallback_harness",
    "build_pipeline_harness",
    "check_sampling_tokens",
    "make_controls",
    "make_sample_workload",
    "make_verify_workload",
    "register_shared_stages",
]
