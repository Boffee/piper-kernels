"""Shared fixtures and reference parity checks for dense Piper autotuning."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.qk_quantization.int8.sage.reference import (
    QKQuantizationGranularity,
)
from piper_kernels.attention._piper.contracts import WINDOW_MODES, WindowMode
from piper_kernels.attention._piper.reference import reference_piper_attention

from ..engine import StageHarness, max_kernel_spills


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


def build_attention_harness[
    ShapeT: (tuple[int, WindowMode], tuple[int, WindowMode, bool]),
    CfgT,
](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    kernel: object,
    qk_quantization: QKQuantizationGranularity,
    seed_base: int,
    make_runner: Callable[[ShapeT, AttentionFixture, torch.Tensor], Callable[[CfgT], torch.Tensor]],
    make_spill_launcher: Callable[
        [ShapeT, CfgT, Callable[[int, WindowMode], AttentionFixture]],
        Callable[[torch.Tensor, torch.Tensor | None], object],
    ],
    make_fixture: Callable[..., AttentionFixture] = make_attention_fixture,
) -> StageHarness[ShapeT, CfgT]:
    """Build a dense Piper Attention Model C harness with spill and reference parity checks."""
    reference_by_shape: dict[tuple[int, ...], torch.Tensor] = {}

    @cache
    def _spill_fixture(head_dim: int, window_mode: WindowMode) -> AttentionFixture:
        wl = attention_workloads(head_dim, window_mode)[0]
        return make_fixture(
            dev,
            wl,
            seed=seed_base + 400 + head_dim + WINDOW_MODES.index(window_mode),
            qk_quantization=qk_quantization,
            compute_reference=False,
        )

    def spills(shape: ShapeT, cfg: CfgT) -> int:
        fix = _spill_fixture(shape[0], shape[1])
        launch = make_spill_launcher(shape, cfg, _spill_fixture)
        out = torch.empty_like(fix.query_bhsd)
        lse = torch.empty(fix.query_bhsd.shape[:3], device=dev, dtype=torch.float32)
        return max_kernel_spills(
            target,
            [(kernel, (lambda: launch(out, None), lambda: launch(out, lse)))],
        )

    def runners(shape: ShapeT) -> list[Callable[[CfgT], torch.Tensor]]:
        head_dim, window_mode = shape[0], shape[1]
        out_runners: list[Callable[[CfgT], torch.Tensor]] = []
        for idx, wl in enumerate(attention_workloads(head_dim, window_mode)):
            fix = make_fixture(
                dev,
                wl,
                seed=seed_base + head_dim + WINDOW_MODES.index(window_mode) * 10 + idx,
                qk_quantization=qk_quantization,
                compute_reference=(idx == 0),
            )
            if fix.reference_bhsd is not None:
                reference_by_shape[tuple(fix.reference_bhsd.shape)] = fix.reference_bhsd
            out_runners.append(make_runner(shape, fix, torch.empty_like(fix.query_bhsd)))
        return out_runners

    return StageHarness(
        runners=runners,
        spills=spills,
        check=make_attention_checker(reference_by_shape),
    )


__all__ = [
    "AttentionFixture",
    "AttentionWorkload",
    "attention_workloads",
    "build_attention_harness",
    "make_attention_checker",
    "make_attention_fixture",
]
