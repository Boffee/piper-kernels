"""Shared GPU workload harnesses and spill probes for ``sampling`` autotuning."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, partial
from types import ModuleType
from typing import Any

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig
from piper_kernels.ops._sampling.contracts import SamplingBackend
from piper_kernels.ops._sampling.dispatch import (
    launch_speculative_verify,
    launch_top_k_top_p_sample,
    launch_vocab_topk,
)
from piper_kernels.ops._sampling.validation import SamplingControls

from .._v2 import prepare_fixed_field, register_fixed_stage
from ..engine import (
    StageDefinition,
    StageHarness,
    all_launched_spills,
)

PIPELINE_VOCAB_SIZE = 128_256
FALLBACK_VOCAB_SIZE = 32_768
PIPELINE_SAMPLE_BATCHES: tuple[int, ...] = (1, 4, 16, 64)
FALLBACK_SAMPLE_BATCHES: tuple[int, ...] = (1, 8, 32)
VERIFY_DRAFT_TOKENS = 4


def make_controls(
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    logit_scale: float | None = None,
    logit_softcap: float | None = None,
    seed: int = 42,
    pos: int = 7,
) -> SamplingControls:
    """Build scalar-only validated sampling controls for benchmark workloads."""
    return SamplingControls(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        presence_penalty=presence_penalty,
        logit_scale=logit_scale,
        logit_softcap=logit_softcap,
        seed=seed,
        pos=pos,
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
    controls: SamplingControls
    token_bitmask: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class TopKWorkload:
    """Deterministic synthetic workload for ``launch_vocab_topk``."""

    logits: torch.Tensor
    k: int
    logit_scale: float | None = None
    logit_softcap: float | None = None


@dataclass(frozen=True, slots=True)
class VerifyWorkload:
    """Deterministic synthetic workload for ``launch_speculative_verify``."""

    target_logits: torch.Tensor
    draft_tokens: torch.Tensor
    controls: SamplingControls
    draft_probs: torch.Tensor | None = None
    draft_prob_indices: torch.Tensor | None = None
    seen_mask: torch.Tensor | None = None
    token_bitmask: torch.Tensor | None = None
    block_verification: bool = False


type _SamplingWorkload = SampleWorkload | TopKWorkload | VerifyWorkload


def make_sample_workload(
    dev: torch.device,
    *,
    batch_size: int,
    vocab_size: int,
    controls: SamplingControls,
    flat_zeros: bool,
    seed: int,
    with_bitmask: bool = False,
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
    token_bitmask = (
        torch.full((batch_size, (vocab_size + 31) // 32), -1, device=dev, dtype=torch.int32)
        if with_bitmask
        else None
    )
    return SampleWorkload(logits=logits, controls=controls, token_bitmask=token_bitmask)


def make_verify_workload(
    dev: torch.device,
    *,
    batch_size: int,
    vocab_size: int,
    controls: SamplingControls,
    flat_zeros: bool,
    seed: int,
    sparse_draft_k: int = 0,
    with_seen_mask: bool = False,
    with_bitmask: bool = False,
    block_verification: bool = False,
) -> VerifyWorkload:
    """Allocate a synthetic speculative-verification workload on ``dev``."""
    num_draft = VERIFY_DRAFT_TOKENS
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
    draft_prob_indices: torch.Tensor | None = None
    draft_probs: torch.Tensor | None = None
    if sparse_draft_k > 0:
        draft_prob_indices = (
            torch.arange(sparse_draft_k, dtype=torch.int64, device=dev)
            .view(1, 1, sparse_draft_k)
            .expand(batch_size, num_draft, sparse_draft_k)
            .contiguous()
        )
        draft_probs = torch.full(
            (batch_size, num_draft, sparse_draft_k),
            1.0 / sparse_draft_k,
            device=dev,
            dtype=torch.bfloat16,
        )
    packed_words = (vocab_size + 31) // 32
    seen_mask = (
        torch.randint(
            -(1 << 31), (1 << 31) - 1, (batch_size, packed_words), generator=gen, dtype=torch.int32
        ).to(dev)
        if with_seen_mask
        else None
    )
    token_bitmask = (
        torch.full((batch_size, num_draft + 1, packed_words), -1, device=dev, dtype=torch.int32)
        if with_bitmask
        else None
    )
    return VerifyWorkload(
        target_logits=target_logits,
        draft_tokens=draft_tokens,
        controls=controls,
        draft_probs=draft_probs,
        draft_prob_indices=draft_prob_indices,
        seen_mask=seen_mask,
        token_bitmask=token_bitmask,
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
            token_bitmask=wl.token_bitmask,
            backend=backend,
        )
        return token_ids
    if isinstance(wl, TopKWorkload):
        _, out_ids = launch_vocab_topk(
            wl.logits,
            wl.k,
            logit_scale=wl.logit_scale,
            logit_softcap=wl.logit_softcap,
            backend=backend,
        )
        return out_ids
    out_tokens, _, _ = launch_speculative_verify(
        wl.target_logits,
        wl.draft_tokens,
        wl.draft_probs,
        wl.controls,
        draft_prob_indices=wl.draft_prob_indices,
        valid_len=None,
        logit_offsets=None,
        seen_mask=wl.seen_mask,
        token_counts=None,
        state_indices=None,
        token_bitmask=wl.token_bitmask,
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
    include_amd_sgpr: bool | None = None,
) -> StageHarness[str, CfgT]:
    """Shared V2 harness builder for sampling pipeline and fallback stages."""
    cached_spill_workloads = cache(make_spill_workloads)

    def spills(_shape: str, cfg: CfgT) -> int:
        be = make_be(cfg)
        return all_launched_spills(
            target,
            [partial(_run_workload, wl, be) for wl in cached_spill_workloads()],
            include_amd_sgpr=include_amd_sgpr,
        )

    def _run_one(wl: _SamplingWorkload, cfg: CfgT) -> torch.Tensor:
        return _run_workload(wl, make_be(cfg))

    def runners(_shape: str) -> list[Callable[[CfgT], torch.Tensor]]:
        return [partial(_run_one, wl) for wl in make_workloads()]

    return StageHarness(runners=runners, spills=spills, check=check_sampling_tokens)


def build_pipeline_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[BlockConfig], SamplingBackend],
    *,
    include_greedy: bool = True,
) -> StageHarness[str, BlockConfig]:
    """Build a V2 harness for sampling pipeline stages across greedy, stochastic, and verify."""
    greedy_ctrl = make_controls(temperature=0.0, seed=11, pos=3)
    stoch_ctrl = make_controls(temperature=0.8, top_k=50, top_p=0.9, min_p=0.02, seed=42, pos=7)
    verify_ctrl = make_controls(temperature=0.8, top_k=32, top_p=0.9, seed=77, pos=5)

    def _workloads() -> list[_SamplingWorkload]:
        out: list[_SamplingWorkload] = []
        for idx, batch in enumerate(PIPELINE_SAMPLE_BATCHES):
            if include_greedy:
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
                vocab_size=PIPELINE_VOCAB_SIZE,
                controls=verify_ctrl,
                flat_zeros=False,
                seed=300,
            )
        )
        return out

    def _spill_workloads() -> tuple[_SamplingWorkload, ...]:
        xform_ctrl = make_controls(
            temperature=0.8,
            top_k=50,
            top_p=0.9,
            min_p=0.02,
            logit_scale=0.5,
            logit_softcap=12.0,
            seed=42,
            pos=7,
        )
        sample_wl = make_sample_workload(
            dev,
            batch_size=16,
            vocab_size=PIPELINE_VOCAB_SIZE,
            controls=xform_ctrl,
            flat_zeros=False,
            seed=701,
            with_bitmask=True,
        )
        return (
            sample_wl,
            TopKWorkload(logits=sample_wl.logits, k=1, logit_scale=0.5, logit_softcap=12.0),
            TopKWorkload(logits=sample_wl.logits, k=16, logit_scale=0.5, logit_softcap=12.0),
            make_verify_workload(
                dev,
                batch_size=4,
                vocab_size=PIPELINE_VOCAB_SIZE,
                controls=verify_ctrl,
                flat_zeros=False,
                seed=702,
            ),
            make_verify_workload(
                dev,
                batch_size=4,
                vocab_size=PIPELINE_VOCAB_SIZE,
                controls=make_controls(
                    temperature=0.8,
                    top_k=32,
                    top_p=0.9,
                    presence_penalty=1.5,
                    logit_scale=0.5,
                    logit_softcap=12.0,
                    seed=77,
                    pos=5,
                ),
                flat_zeros=False,
                seed=703,
                sparse_draft_k=16,
                with_seen_mask=True,
                with_bitmask=True,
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
    make_be: Callable[[BlockConfig], SamplingBackend],
) -> StageHarness[str, BlockConfig]:
    """Build a V2 harness for ``sampling.fallback`` using flat zero-logit tie workloads."""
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
                vocab_size=FALLBACK_VOCAB_SIZE,
                controls=fb_ctrl,
                flat_zeros=True,
                seed=500,
            )
        )
        return out

    def _spill_workloads() -> tuple[_SamplingWorkload, ...]:
        xform_fb_ctrl = make_controls(
            temperature=1.0,
            top_k=0,
            top_p=0.95,
            logit_scale=0.5,
            logit_softcap=12.0,
            seed=99,
            pos=13,
        )
        fb_sample_wl = make_sample_workload(
            dev,
            batch_size=8,
            vocab_size=FALLBACK_VOCAB_SIZE,
            controls=xform_fb_ctrl,
            flat_zeros=True,
            seed=801,
            with_bitmask=True,
        )
        return (
            fb_sample_wl,
            TopKWorkload(logits=fb_sample_wl.logits, k=16, logit_scale=0.5, logit_softcap=12.0),
            make_verify_workload(
                dev,
                batch_size=4,
                vocab_size=FALLBACK_VOCAB_SIZE,
                controls=fb_ctrl,
                flat_zeros=True,
                seed=802,
            ),
            make_verify_workload(
                dev,
                batch_size=4,
                vocab_size=FALLBACK_VOCAB_SIZE,
                controls=make_controls(
                    temperature=1.0,
                    top_k=0,
                    top_p=0.95,
                    presence_penalty=1.5,
                    logit_scale=0.5,
                    logit_softcap=12.0,
                    seed=99,
                    pos=13,
                ),
                flat_zeros=True,
                seed=803,
                sparse_draft_k=16,
                with_seen_mask=True,
                with_bitmask=True,
                block_verification=True,
            ),
        )

    # CI offline compile contract allows zero-scratch SGPR-to-VGPR spills on RDNA4 fallback.
    return _build_sampling_stage_harness(
        target,
        make_workloads=_workloads,
        make_spill_workloads=_spill_workloads,
        make_be=make_be,
        include_amd_sgpr=False,
    )


def register_shared_stages(
    *,
    backends: tuple[str, ...],
    tuning: ModuleType,
    make_backend: Callable[[Any], SamplingBackend],
    vendor_label: str,
) -> tuple[
    StageDefinition[str, BlockConfig],
    StageDefinition[str, BlockConfig],
    StageDefinition[str, BlockConfig],
    StageDefinition[str, BlockConfig],
]:
    """Register the 4 V2 ``BlockConfig`` sampling stages for one accelerator backend."""
    return (
        register_fixed_stage(
            stage_id="sampling.stats",
            backends=backends,
            description=(
                f"Tune {vendor_label} sampling vocab/topk stats BlockConfig across greedy, "
                "stochastic top-k/top-p, and speculative verify workloads."
            ),
            tuning=tuning,
            stage_field="stats",
            prepare=prepare_fixed_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="stats",
                build_harness=build_pipeline_harness,
            ),
            use_cuda_graph=True,
        ),
        register_fixed_stage(
            stage_id="sampling.compact",
            backends=backends,
            description=(
                f"Tune {vendor_label} sampling vocab/topk compact BlockConfig across stochastic "
                "top-k/top-p and speculative verify workloads."
            ),
            tuning=tuning,
            stage_field="compact",
            prepare=prepare_fixed_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="compact",
                build_harness=lambda dev, tgt, make_be: build_pipeline_harness(
                    dev, tgt, make_be, include_greedy=False
                ),
            ),
            use_cuda_graph=True,
        ),
        register_fixed_stage(
            stage_id="sampling.reduce",
            backends=backends,
            description=(
                f"Tune {vendor_label} sampling chunk-reduce and top-64 BlockConfig across "
                "greedy, stochastic, and speculative verify workloads."
            ),
            tuning=tuning,
            stage_field="reduce",
            prepare=prepare_fixed_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="reduce",
                build_harness=build_pipeline_harness,
            ),
            use_cuda_graph=True,
        ),
        register_fixed_stage(
            stage_id="sampling.fallback",
            backends=backends,
            description=(
                f"Tune {vendor_label} exact radix/CDF fallback BlockConfig on flat-tie "
                "workloads exercising sample and verify fallback kernels."
            ),
            tuning=tuning,
            stage_field="fallback",
            prepare=prepare_fixed_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="fallback",
                build_harness=build_fallback_harness,
            ),
            use_cuda_graph=False,
        ),
    )


__all__ = [
    "FALLBACK_SAMPLE_BATCHES",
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
