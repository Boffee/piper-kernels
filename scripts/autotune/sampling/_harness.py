"""Shared GPU workload harnesses and spill probes for ``sampling`` autotuning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Literal

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig
from piper_kernels.ops._sampling.contracts import SamplingBackend
from piper_kernels.ops._sampling.dispatch import (
    launch_speculative_verify,
    launch_top_k_top_p_sample,
    launch_vocab_topk,
)
from piper_kernels.ops._sampling.kernels import (
    sampling_sample_fallback_kernel,
    sampling_topk_compact_kernel,
    sampling_topk_fallback_kernel,
    sampling_topk_reduce_kernel,
    sampling_topk_stats_kernel,
    sampling_topk_top64_kernel,
    sampling_verify_block_residual_fallback_kernel,
    sampling_verify_fallback_sample_kernel,
    sampling_verify_fallback_thresholds_kernel,
    sampling_vocab_compact_kernel,
    sampling_vocab_reduce_kernel,
    sampling_vocab_stats_kernel,
    sampling_vocab_top64_kernel,
)
from piper_kernels.ops._sampling.validation import SamplingControls

from .._v2 import prepare_fixed_field, register_fixed_stage
from ..engine import StageDefinition, StageHarness, build_workload_stage_harness

PIPELINE_VOCAB_SIZE = 128_256
FALLBACK_VOCAB_SIZE = 32_768
PIPELINE_SAMPLE_BATCHES: tuple[int, ...] = (1, 4, 16, 64)
FALLBACK_SAMPLE_BATCHES: tuple[int, ...] = (1, 8, 32)
VERIFY_DRAFT_TOKENS = 4

_STATS_KERNELS: tuple[object, ...] = (
    sampling_vocab_stats_kernel,
    sampling_topk_stats_kernel,
)
_COMPACT_KERNELS: tuple[object, ...] = (
    sampling_vocab_compact_kernel,
    sampling_topk_compact_kernel,
)
_REDUCE_KERNELS: tuple[object, ...] = (
    sampling_vocab_reduce_kernel,
    sampling_vocab_top64_kernel,
    sampling_topk_reduce_kernel,
    sampling_topk_top64_kernel,
)
_FALLBACK_KERNELS: tuple[object, ...] = (
    sampling_sample_fallback_kernel,
    sampling_topk_fallback_kernel,
    sampling_verify_fallback_thresholds_kernel,
    sampling_verify_block_residual_fallback_kernel,
    sampling_verify_fallback_sample_kernel,
)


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


@dataclass(frozen=True, slots=True)
class _SampleSpec:
    batch_size: int
    vocab_size: int
    controls: SamplingControls
    flat_zeros: bool = False
    with_bitmask: bool = False


@dataclass(frozen=True, slots=True)
class _TopKSpec:
    batch_size: int
    vocab_size: int
    k: int
    logit_scale: float | None = None
    logit_softcap: float | None = None


@dataclass(frozen=True, slots=True)
class _VerifySpec:
    batch_size: int
    vocab_size: int
    controls: SamplingControls
    flat_zeros: bool = False
    draft_probs: Literal["dense"] | int | None = None
    with_seen_mask: bool = False
    with_bitmask: bool = False
    block_verification: bool = False


type _SamplingSpec = _SampleSpec | _TopKSpec | _VerifySpec

_GREEDY_CTRL = make_controls(temperature=0.0, seed=11, pos=3)
_STOCH_CTRL = make_controls(temperature=0.8, top_k=50, top_p=0.9, min_p=0.02, seed=42, pos=7)
_VERIFY_CTRL = make_controls(temperature=0.8, top_k=32, top_p=0.9, seed=77, pos=5)
_FALLBACK_CTRL = make_controls(temperature=1.0, top_k=0, top_p=0.95, seed=99, pos=13)
_XFORM_CTRL = make_controls(
    temperature=0.8,
    top_k=50,
    top_p=0.9,
    min_p=0.02,
    logit_scale=0.5,
    logit_softcap=12.0,
    seed=42,
    pos=7,
)
_BLOCK_VERIFY_CTRL = make_controls(
    temperature=0.8,
    top_k=32,
    top_p=0.9,
    presence_penalty=1.5,
    logit_scale=0.5,
    logit_softcap=12.0,
    seed=77,
    pos=5,
)


def _make_logits(
    shape: tuple[int, ...],
    *,
    dev: torch.device,
    flat_zeros: bool,
    seed: int,
) -> torch.Tensor:
    if flat_zeros:
        return torch.zeros(shape, device=dev, dtype=torch.bfloat16)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    logits_cpu = torch.randn(shape, generator=gen, dtype=torch.float32)
    # Inject realistic peaked LLM top-token logits so stochastic top-k/top-p/min-p
    # workloads exercise the top-64 fast path instead of overflowing into fallback.
    peak = min(12, shape[-1])
    logits_cpu[..., :peak] += torch.linspace(12.0, 8.5, peak, dtype=torch.float32)
    return logits_cpu.to(device=dev, dtype=torch.bfloat16)


def _make_bitmask(
    prefix_shape: tuple[int, ...], vocab_size: int, dev: torch.device
) -> torch.Tensor:
    return torch.full((*prefix_shape, (vocab_size + 31) // 32), -1, device=dev, dtype=torch.int32)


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
    logits = _make_logits((batch_size, vocab_size), dev=dev, flat_zeros=flat_zeros, seed=seed)
    token_bitmask = _make_bitmask((batch_size,), vocab_size, dev) if with_bitmask else None
    return SampleWorkload(logits=logits, controls=controls, token_bitmask=token_bitmask)


def make_verify_workload(
    dev: torch.device,
    *,
    batch_size: int,
    vocab_size: int,
    controls: SamplingControls,
    flat_zeros: bool,
    seed: int,
    draft_probs: Literal["dense"] | int | None = None,
    with_seen_mask: bool = False,
    with_bitmask: bool = False,
    block_verification: bool = False,
) -> VerifyWorkload:
    """Allocate a synthetic speculative-verification workload on ``dev``.

    ``draft_probs`` selects the draft distribution representation: ``None`` for Dirac,
    ``"dense"`` for full-vocab FP32 probabilities, or a positive ``int`` ``k`` for sparse top-k.
    """
    num_draft = VERIFY_DRAFT_TOKENS
    target_logits = _make_logits(
        (batch_size, num_draft + 1, vocab_size), dev=dev, flat_zeros=flat_zeros, seed=seed
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    draft_tokens = torch.randint(
        0, vocab_size, (batch_size, num_draft), generator=gen, dtype=torch.int64
    ).to(dev)
    draft_prob_indices: torch.Tensor | None = None
    draft_probs_t: torch.Tensor | None = None
    if draft_probs == "dense":
        draft_probs_t = torch.full(
            (batch_size, num_draft, vocab_size),
            1.0 / vocab_size,
            device=dev,
            dtype=torch.float32,
        )
    elif (
        isinstance(draft_probs, int)
        and not isinstance(draft_probs, bool)
        and 0 < draft_probs <= vocab_size
    ):
        draft_prob_indices = (
            torch.arange(draft_probs, dtype=torch.int64, device=dev)
            .view(1, 1, draft_probs)
            .expand(batch_size, num_draft, draft_probs)
            .contiguous()
        )
        draft_probs_t = torch.full(
            (batch_size, num_draft, draft_probs),
            1.0 / draft_probs,
            device=dev,
            dtype=torch.bfloat16,
        )
    elif draft_probs is not None:
        raise ValueError(
            "draft_probs must be None, 'dense', or an int in 1..vocab_size, "
            f"got {draft_probs!r} (vocab_size={vocab_size})"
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
        _make_bitmask((batch_size, num_draft + 1), vocab_size, dev) if with_bitmask else None
    )
    return VerifyWorkload(
        target_logits=target_logits,
        draft_tokens=draft_tokens,
        controls=controls,
        draft_probs=draft_probs_t,
        draft_prob_indices=draft_prob_indices,
        seen_mask=seen_mask,
        token_bitmask=token_bitmask,
        block_verification=block_verification,
    )


def _materialize_spec(dev: torch.device, spec: _SamplingSpec, seed: int) -> _SamplingWorkload:
    if isinstance(spec, _SampleSpec):
        return make_sample_workload(
            dev,
            batch_size=spec.batch_size,
            vocab_size=spec.vocab_size,
            controls=spec.controls,
            flat_zeros=spec.flat_zeros,
            seed=seed,
            with_bitmask=spec.with_bitmask,
        )
    if isinstance(spec, _TopKSpec):
        sample_wl = make_sample_workload(
            dev,
            batch_size=spec.batch_size,
            vocab_size=spec.vocab_size,
            controls=_XFORM_CTRL,
            flat_zeros=False,
            seed=seed,
        )
        return TopKWorkload(
            logits=sample_wl.logits,
            k=spec.k,
            logit_scale=spec.logit_scale,
            logit_softcap=spec.logit_softcap,
        )
    return make_verify_workload(
        dev,
        batch_size=spec.batch_size,
        vocab_size=spec.vocab_size,
        controls=spec.controls,
        flat_zeros=spec.flat_zeros,
        seed=seed,
        draft_probs=spec.draft_probs,
        with_seen_mask=spec.with_seen_mask,
        with_bitmask=spec.with_bitmask,
        block_verification=spec.block_verification,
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


def _spill_specs(*, include_k1: bool) -> tuple[_SamplingSpec, ...]:
    """Return warmup-only compile probes covering sampling, top-k, and block verify."""
    k1 = (
        (_TopKSpec(16, PIPELINE_VOCAB_SIZE, k=1, logit_scale=0.5, logit_softcap=12.0),)
        if include_k1
        else ()
    )
    return (
        # Unaligned vocab (+1) disables divisible_by_16 load vectorization so sample_fallback
        # and dense block-verify fallback match the unspecialized offline compile contract.
        _SampleSpec(16, PIPELINE_VOCAB_SIZE + 1, _XFORM_CTRL, with_bitmask=True),
        *k1,
        _TopKSpec(16, PIPELINE_VOCAB_SIZE, k=16, logit_scale=0.5, logit_softcap=12.0),
        _VerifySpec(4, PIPELINE_VOCAB_SIZE, _VERIFY_CTRL),
        _VerifySpec(
            4,
            PIPELINE_VOCAB_SIZE + 1,
            _BLOCK_VERIFY_CTRL,
            draft_probs="dense",
            block_verification=True,
        ),
        _VerifySpec(
            4,
            PIPELINE_VOCAB_SIZE,
            _BLOCK_VERIFY_CTRL,
            draft_probs=16,
            with_seen_mask=True,
            with_bitmask=True,
            block_verification=True,
        ),
    )


def build_pipeline_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[BlockConfig], SamplingBackend],
    *,
    spill_kernels: tuple[object, ...],
    include_greedy: bool = True,
) -> StageHarness[str, BlockConfig]:
    """Build a V2 harness for sampling pipeline stages across greedy, stochastic, and verify."""
    specs: list[_SamplingSpec] = []
    for batch in PIPELINE_SAMPLE_BATCHES:
        if include_greedy:
            specs.append(_SampleSpec(batch, PIPELINE_VOCAB_SIZE, _GREEDY_CTRL))
        specs.append(_SampleSpec(batch, PIPELINE_VOCAB_SIZE, _STOCH_CTRL))
    specs.append(_VerifySpec(8, PIPELINE_VOCAB_SIZE, _VERIFY_CTRL))
    return build_workload_stage_harness(
        target,
        workloads=specs,
        spill_workloads=_spill_specs(include_k1=include_greedy),
        make_be=make_be,
        make_fixture=lambda spec, seed: _materialize_spec(dev, spec, seed),
        run_fixture=_run_workload,
        seed_base=100,
        check=check_sampling_tokens,
        spill_kernels=spill_kernels,
    )


def build_fallback_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[BlockConfig], SamplingBackend],
) -> StageHarness[str, BlockConfig]:
    """Build a V2 harness for ``sampling.fallback`` using flat zero-logit tie workloads."""
    specs: list[_SamplingSpec] = [
        _SampleSpec(batch, FALLBACK_VOCAB_SIZE, _FALLBACK_CTRL, flat_zeros=True)
        for batch in FALLBACK_SAMPLE_BATCHES
    ]
    specs.append(_VerifySpec(4, FALLBACK_VOCAB_SIZE, _FALLBACK_CTRL, flat_zeros=True))
    # CI offline compile contract allows zero-scratch SGPR-to-VGPR spills on RDNA4 fallback.
    return build_workload_stage_harness(
        target,
        workloads=specs,
        spill_workloads=_spill_specs(include_k1=False),
        make_be=make_be,
        make_fixture=lambda spec, seed: _materialize_spec(dev, spec, seed),
        run_fixture=_run_workload,
        seed_base=400,
        check=check_sampling_tokens,
        spill_kernels=_FALLBACK_KERNELS,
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
                build_harness=lambda dev, tgt, make_be: build_pipeline_harness(
                    dev, tgt, make_be, spill_kernels=_STATS_KERNELS
                ),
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
                    dev, tgt, make_be, spill_kernels=_COMPACT_KERNELS, include_greedy=False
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
                build_harness=lambda dev, tgt, make_be: build_pipeline_harness(
                    dev, tgt, make_be, spill_kernels=_REDUCE_KERNELS
                ),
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
