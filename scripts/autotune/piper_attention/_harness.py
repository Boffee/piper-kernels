"""Shared fixtures, reference parity checks, and LSE merge harness for dense Piper autotuning."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    QKQuantizationGranularity,
)
from piper_kernels.attention._piper._launch import launch_merge_attention_lse_chunk
from piper_kernels.attention._piper._tuning import LSE_MERGE_NUM_WARPS_VALUES, LseMergeConfig
from piper_kernels.attention._piper.contracts import WindowMode
from piper_kernels.attention._piper.kernels import merge_two_attention_waves_kernel
from piper_kernels.attention._piper.reference import reference_piper_attention

from ..engine import CandidateFamily, StageHarness, StageReport, triton_spills

LSE_MERGE_SHAPES: tuple[str, ...] = ("lse_merge",)

LSE_MERGE_SPACE = (
    CandidateFamily(
        LseMergeConfig,
        axes={"num_warps": LSE_MERGE_NUM_WARPS_VALUES},
    ),
)


@dataclass(frozen=True, slots=True)
class AttentionWorkload:
    """One dense Piper Attention benchmark workload."""

    batch: int
    heads: int
    kv_heads: int
    seq_q: int
    seq_k: int
    head_dim: int
    window_mode: WindowMode
    window_left: int | None = None
    window_right: int | None = None
    dtype: torch.dtype = torch.bfloat16

    @property
    def is_causal(self) -> bool:
        """Return whether this workload uses causal masking."""
        return self.window_mode == "causal"


@dataclass(frozen=True, slots=True)
class AttentionFixture:
    """Pre-allocated BHSD/BSHD attention tensors and optional reference output."""

    workload: AttentionWorkload
    query_bhsd: torch.Tensor
    key_bhsd: torch.Tensor
    value_bhsd: torch.Tensor
    scale: float
    sinks: torch.Tensor | None = None
    reference_bhsd: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class LseMergeFixture:
    """Pre-allocated wave outputs, LSEs, optional sinks, and target buffers."""

    outputs: tuple[torch.Tensor, ...]
    lses: tuple[torch.Tensor, ...]
    sinks: torch.Tensor | None
    out_dst: torch.Tensor
    lse_dst: torch.Tensor
    ref_out: torch.Tensor


def attention_workloads(head_dim: int, window_mode: WindowMode) -> tuple[AttentionWorkload, ...]:
    """Return representative GQA workloads spanning short-ref and long-context regimes."""
    if window_mode == "windowed":
        wl, wr = 256, 0
    else:
        wl, wr = None, None
    return (
        AttentionWorkload(
            batch=1,
            heads=8,
            kv_heads=4,
            seq_q=1024,
            seq_k=1024,
            head_dim=head_dim,
            window_mode=window_mode,
            window_left=wl,
            window_right=wr,
        ),
        AttentionWorkload(
            batch=1,
            heads=16,
            kv_heads=4,
            seq_q=4096,
            seq_k=4096,
            head_dim=head_dim,
            window_mode=window_mode,
            window_left=wl,
            window_right=wr,
        ),
    )


def make_attention_fixture(
    dev: torch.device,
    workload: AttentionWorkload,
    *,
    seed: int,
    qk_quantization: QKQuantizationGranularity,
    compute_reference: bool = False,
) -> AttentionFixture:
    """Allocate deterministic dense Piper tensors and optional reference output."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    query_bshd = torch.randn(
        (workload.batch, workload.seq_q, workload.heads, workload.head_dim),
        generator=gen,
        dtype=torch.float32,
    ).to(device=dev, dtype=workload.dtype)
    key_bshd = torch.randn(
        (workload.batch, workload.seq_k, workload.kv_heads, workload.head_dim),
        generator=gen,
        dtype=torch.float32,
    ).to(device=dev, dtype=workload.dtype)
    value_bshd = torch.randn(
        (workload.batch, workload.seq_k, workload.kv_heads, workload.head_dim),
        generator=gen,
        dtype=torch.float32,
    ).to(device=dev, dtype=workload.dtype)
    scale = 1.0 / math.sqrt(workload.head_dim)
    reference_bhsd: torch.Tensor | None = None
    if compute_reference:
        ref_bshd = reference_piper_attention(
            query_bshd,
            key_bshd,
            value_bshd,
            scale,
            workload.is_causal,
            qk_quantization=qk_quantization,
            window_left=workload.window_left,
            window_right=workload.window_right,
        )
        assert isinstance(ref_bshd, torch.Tensor)
        reference_bhsd = ref_bshd.transpose(1, 2).contiguous()
    return AttentionFixture(
        workload=workload,
        query_bhsd=query_bshd.transpose(1, 2).contiguous(),
        key_bhsd=key_bshd.transpose(1, 2).contiguous(),
        value_bhsd=value_bshd.transpose(1, 2).contiguous(),
        scale=scale,
        reference_bhsd=reference_bhsd,
    )


def make_attention_checker(
    reference_by_shape: dict[tuple[int, ...], torch.Tensor],
) -> Callable[[torch.Tensor, torch.Tensor], bool]:
    """Verify candidates against both production baseline and ``reference_piper_attention``."""

    def _check(prod_ref: torch.Tensor, cand_out: torch.Tensor) -> bool:
        if not bool(torch.isfinite(cand_out).all()):
            return False
        if not torch.allclose(prod_ref.float(), cand_out.float(), atol=5e-2, rtol=5e-2):
            return False
        ref_exact = reference_by_shape.get(tuple(cand_out.shape))
        return ref_exact is None or torch.allclose(
            ref_exact.float(), cand_out.float(), atol=0.15, rtol=5e-2
        )

    return _check


def _reference_lse_merge_out(
    outputs: tuple[torch.Tensor, ...],
    lses: tuple[torch.Tensor, ...],
    sinks: torch.Tensor | None,
) -> torch.Tensor:
    out_stack = torch.stack([o.float() for o in outputs], dim=0)
    lse_stack = torch.stack([lse.float() for lse in lses], dim=0)
    lse_all = lse_stack if sinks is None else torch.cat((lse_stack, sinks.float().unsqueeze(0)), 0)
    max_l = lse_all.amax(dim=0, keepdim=True)
    weights = torch.exp(lse_all - max_l)
    denom = weights.sum(dim=0, keepdim=True)
    norm_w = weights[: len(outputs)] / denom
    return (norm_w.unsqueeze(-1) * out_stack).sum(dim=0).to(outputs[0].dtype)


def make_lse_merge_fixture(
    dev: torch.device,
    *,
    num_waves: int,
    rows: int,
    head_dim: int,
    contiguous: bool,
    has_sink: bool,
    seed: int,
) -> LseMergeFixture:
    """Allocate deterministic multi-wave outputs, LSEs, optional sinks, and target buffers."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    shape = (1, 8, rows, head_dim)
    lse_shape = (1, 8, rows)
    outs: list[torch.Tensor] = []
    lses: list[torch.Tensor] = []
    for _ in range(num_waves):
        o = torch.randn(shape, generator=gen, dtype=torch.float32).to(
            device=dev, dtype=torch.bfloat16
        )
        lse = torch.randn(lse_shape, generator=gen, dtype=torch.float32).to(device=dev)
        if not contiguous:
            o = o.transpose(1, 2).contiguous().transpose(1, 2)
            lse = lse.transpose(1, 2).contiguous().transpose(1, 2)
        outs.append(o)
        lses.append(lse)
    sinks: torch.Tensor | None = None
    if has_sink:
        sinks = (
            torch.randn((1, 8, 1), generator=gen, dtype=torch.float32)
            .to(device=dev)
            .expand(lse_shape)
        )
    out_dst = torch.empty(shape, device=dev, dtype=torch.bfloat16)
    lse_dst = torch.empty(lse_shape, device=dev, dtype=torch.float32)
    ref_out = _reference_lse_merge_out(tuple(outs), tuple(lses), sinks)
    return LseMergeFixture(
        outputs=tuple(outs),
        lses=tuple(lses),
        sinks=sinks,
        out_dst=out_dst,
        lse_dst=lse_dst,
        ref_out=ref_out,
    )


def build_lse_merge_patch(report: StageReport[str, LseMergeConfig]) -> dict[str, int]:
    """Convert the ``lse_merge`` stage report into a validated ``LseMergeConfig`` patch."""
    return {"num_warps": report.results[0].winner.num_warps}


def build_lse_merge_harness(
    dev: torch.device,
    *,
    include_amd_sgpr: bool,
) -> StageHarness[str, LseMergeConfig]:
    """Build a shared Model C harness for the fused multi-wave LSE merge kernel."""
    workloads = (
        (2, 2048, 128, True, False, 701),
        (4, 1536, 128, False, False, 702),
        (8, 1024, 128, True, True, 703),
        (2, 2048, 64, True, True, 704),
    )
    spill_fixtures: list[LseMergeFixture] = []
    ref_by_shape: dict[tuple[int, ...], torch.Tensor] = {}

    def _get_spill_fixtures() -> list[LseMergeFixture]:
        if not spill_fixtures:
            spill_fixtures.extend(
                make_lse_merge_fixture(
                    dev,
                    num_waves=w,
                    rows=r,
                    head_dim=d,
                    contiguous=c,
                    has_sink=s,
                    seed=seed,
                )
                for w, r, d, c, s, seed in workloads
            )
        return spill_fixtures

    def spills(_shape: str, cfg: LseMergeConfig) -> int:
        probes: list[Callable[[], object]] = [
            (
                lambda f=fix: launch_merge_attention_lse_chunk(
                    f.outputs,
                    f.lses,
                    f.out_dst,
                    f.lse_dst,
                    sinks=f.sinks,
                    num_warps=cfg.num_warps,
                )
            )
            for fix in _get_spill_fixtures()
        ]
        return triton_spills(
            merge_two_attention_waves_kernel,
            probes,
            include_amd_sgpr=include_amd_sgpr,
        )

    def runners(_shape: str) -> list[Callable[[LseMergeConfig], torch.Tensor]]:
        out_runners: list[Callable[[LseMergeConfig], torch.Tensor]] = []
        for idx, (w, r, d, c, s, seed) in enumerate(workloads):
            fix = make_lse_merge_fixture(
                dev,
                num_waves=w,
                rows=r,
                head_dim=d,
                contiguous=c,
                has_sink=s,
                seed=seed + 100 + idx,
            )
            ref_by_shape[tuple(fix.out_dst.shape)] = fix.ref_out

            def _make_runner(f: LseMergeFixture = fix) -> Callable[[LseMergeConfig], torch.Tensor]:
                def _run(cfg: LseMergeConfig) -> torch.Tensor:
                    launch_merge_attention_lse_chunk(
                        f.outputs,
                        f.lses,
                        f.out_dst,
                        f.lse_dst,
                        sinks=f.sinks,
                        num_warps=cfg.num_warps,
                    )
                    return f.out_dst

                return _run

            out_runners.append(_make_runner())
        return out_runners

    def check(prod_ref: torch.Tensor, cand_out: torch.Tensor) -> bool:
        if not bool(torch.isfinite(cand_out).all()):
            return False
        if not torch.allclose(prod_ref.float(), cand_out.float(), atol=1e-2, rtol=1e-2):
            return False
        ref_exact = ref_by_shape.get(tuple(cand_out.shape))
        return ref_exact is None or torch.allclose(
            ref_exact.float(), cand_out.float(), atol=2e-2, rtol=2e-2
        )

    return StageHarness(runners=runners, spills=spills, check=check)


__all__ = [
    "LSE_MERGE_SHAPES",
    "LSE_MERGE_SPACE",
    "AttentionFixture",
    "AttentionWorkload",
    "LseMergeFixture",
    "attention_workloads",
    "build_lse_merge_harness",
    "build_lse_merge_patch",
    "make_attention_checker",
    "make_attention_fixture",
    "make_lse_merge_fixture",
]
