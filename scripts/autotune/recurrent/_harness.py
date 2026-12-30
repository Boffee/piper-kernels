"""Shared V2 GPU harnesses, fixtures, and spill probes for recurrent op autotuning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache, partial
from types import ModuleType
from typing import Any

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, TileConfig, TraitValue
from piper_kernels.ops import Norm
from piper_kernels.ops._recurrent.contracts import RecurrentBackend
from piper_kernels.ops._recurrent.dispatch import launch_causal_conv1d, launch_gated_delta_net
from piper_kernels.ops._recurrent.kernels import (
    causal_conv1d_commit_state_kernel,
    causal_conv1d_prefill_kernel,
    causal_conv1d_step_kernel,
    gdn_chunk_output_kernel,
    gdn_chunk_state_scan_kernel,
    gdn_chunk_wy_kernel,
    gdn_recurrent_kernel,
)

from .._v2 import (
    prepare_fixed_field,
    prepare_trait_field,
    register_fixed_stage,
    register_trait_stage,
)
from ..engine import (
    StageDefinition,
    StageHarness,
    all_launched_spills,
    build_workload_stage_harness,
    is_benchmarking,
    unaligned_spills,
)

_DTYPE_BY_KEY: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


@dataclass(frozen=True, slots=True)
class Conv1dWorkloadSpec:
    """Declarative shape spec for one ``launch_causal_conv1d`` benchmark workload."""

    batch: int
    seq_len: int
    channels: int
    commit: bool = True


@dataclass(frozen=True, slots=True)
class Conv1dFixture:
    """Deterministic synthetic tensors for ``launch_causal_conv1d`` benchmarking."""

    x: torch.Tensor
    weight_2d: torch.Tensor
    bias: torch.Tensor
    conv_state: torch.Tensor
    conv_state_pos: torch.Tensor
    state_indices: torch.Tensor
    commit: bool


@dataclass(frozen=True, slots=True)
class GdnWorkloadSpec:
    """Declarative shape/mode spec for one ``launch_gated_delta_net`` workload."""

    batch: int
    seq_len: int
    h_k: int
    h_v: int
    d_k: int
    d_v: int
    n_h: int = 1
    dtype_key: str = "bfloat16"
    state_dtype_key: str = "float32"
    has_state: bool = False
    commit: bool = False
    has_rms_norm: bool = False
    has_pending: bool = False
    update_pending: bool = False
    has_conv: bool = False


@dataclass(frozen=True, slots=True)
class GdnFixture:
    """Deterministic synthetic tensors for ``launch_gated_delta_net`` benchmarking."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    scale: float
    state: torch.Tensor | None
    commit: bool
    norm: Norm | None
    state_snapshot: torch.Tensor | None = None
    state_indices: torch.Tensor | None = None
    pending_key: torch.Tensor | None = None
    pending_value: torch.Tensor | None = None
    pending_g: torch.Tensor | None = None
    pending_beta: torch.Tensor | None = None
    pending_len: torch.Tensor | None = None
    pending_snapshots: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    update_pending: bool = False
    conv_weight: torch.Tensor | None = None
    conv_bias: torch.Tensor | None = None
    conv_state: torch.Tensor | None = None
    conv_state_pos: torch.Tensor | None = None


CONV1D_STEP_WORKLOADS: tuple[Conv1dWorkloadSpec, ...] = (
    Conv1dWorkloadSpec(batch=1, seq_len=1, channels=1024),
    Conv1dWorkloadSpec(batch=16, seq_len=4, channels=256),
    Conv1dWorkloadSpec(batch=16, seq_len=16, channels=4096),
)

CONV1D_PREFILL_WORKLOADS: tuple[Conv1dWorkloadSpec, ...] = (
    Conv1dWorkloadSpec(batch=4, seq_len=132, channels=256),
    Conv1dWorkloadSpec(batch=4, seq_len=132, channels=1024),
    Conv1dWorkloadSpec(batch=4, seq_len=132, channels=4096),
)


def gdn_parity_check(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Dtype-aware parity check for recurrent and chunked GDN outputs."""
    if not bool(torch.isfinite(out).all()):
        return False
    tol = 1e-3 if ref.dtype is torch.float32 else 2e-2
    return bool(torch.allclose(out.float(), ref.float(), atol=tol, rtol=tol))


def make_conv1d_fixture(
    dev: torch.device,
    *,
    batch: int,
    seq_len: int,
    channels: int,
    commit: bool,
    seed: int,
) -> Conv1dFixture:
    """Allocate a deterministic, idempotent ring-buffer ``causal_conv1d`` fixture on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    kernel_size = 4
    ring_size = 32
    x = (torch.randn((batch, seq_len, channels), generator=gen) * 0.25).to(
        device=dev, dtype=torch.bfloat16
    )
    weight_2d = (torch.randn((channels, kernel_size), generator=gen) * 0.25).to(
        device=dev, dtype=torch.bfloat16
    )
    bias = (torch.randn((channels,), generator=gen) * 0.05).to(device=dev, dtype=torch.bfloat16)
    conv_state = (torch.randn((batch, ring_size, channels), generator=gen) * 0.25).to(
        device=dev, dtype=torch.bfloat16
    )
    conv_state_pos = torch.full((batch,), 3, dtype=torch.int32).to(dev)
    state_indices = torch.arange(batch, dtype=torch.int32).to(dev)
    return Conv1dFixture(
        x=x,
        weight_2d=weight_2d,
        bias=bias,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=state_indices,
        commit=commit,
    )


def run_conv1d_fixture(fix: Conv1dFixture, backend: RecurrentBackend) -> torch.Tensor:
    """Execute ``launch_causal_conv1d`` on ``fix`` using ``backend``."""
    return launch_causal_conv1d(
        fix.x,
        fix.weight_2d,
        fix.bias,
        dilation=1,
        activation="silu",
        conv_state=fix.conv_state,
        conv_state_pos=fix.conv_state_pos,
        state_indices=fix.state_indices,
        commit=fix.commit,
        backend=backend,
    )


def _make_kvb(
    gen: torch.Generator,
    dev: torch.device,
    dtype: torch.dtype,
    *,
    batch: int,
    length: int,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    n_h: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nh_dim = (n_h,) if n_h > 1 else ()
    key = (torch.randn((batch, length, h_k, *nh_dim, d_k), generator=gen) * 0.25).to(
        device=dev, dtype=dtype
    )
    value = (torch.randn((batch, length, h_v, *nh_dim, d_v), generator=gen) * 0.25).to(
        device=dev, dtype=dtype
    )
    beta = (0.1 + 0.6 * torch.rand((batch, length, h_v, *nh_dim), generator=gen)).to(
        device=dev, dtype=torch.float32
    )
    return key, value, beta


def make_gdn_fixture(
    dev: torch.device,
    spec: GdnWorkloadSpec,
    *,
    seed: int,
) -> GdnFixture:
    """Allocate a deterministic synthetic ``gated_delta_net`` fixture on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = _DTYPE_BY_KEY[spec.dtype_key]
    if spec.has_conv:
        c_dim = (1 + spec.n_h) * spec.h_k * spec.d_k + spec.n_h * spec.h_v * spec.d_v
        nh_dim = (spec.n_h,) if spec.n_h > 1 else ()
        qkv = (torch.randn((spec.batch, spec.seq_len, c_dim), generator=gen) * 0.25).to(
            device=dev, dtype=dtype
        )
        q_dim = spec.h_k * spec.d_k
        k_dim = spec.h_k * spec.n_h * spec.d_k
        query = qkv[..., :q_dim].view(spec.batch, spec.seq_len, spec.h_k, spec.d_k)
        key = qkv[..., q_dim : q_dim + k_dim].view(
            spec.batch, spec.seq_len, spec.h_k, *nh_dim, spec.d_k
        )
        value = qkv[..., q_dim + k_dim :].view(
            spec.batch, spec.seq_len, spec.h_v, *nh_dim, spec.d_v
        )
        beta = (
            0.1 + 0.6 * torch.rand((spec.batch, spec.seq_len, spec.h_v, *nh_dim), generator=gen)
        ).to(device=dev, dtype=torch.float32)
        conv_weight: torch.Tensor | None = (torch.randn((c_dim, 4), generator=gen) * 0.25).to(
            device=dev, dtype=dtype
        )
        conv_bias: torch.Tensor | None = (torch.randn((c_dim,), generator=gen) * 0.05).to(
            device=dev, dtype=dtype
        )
        conv_state: torch.Tensor | None = (
            torch.randn((spec.batch, 32, c_dim), generator=gen) * 0.25
        ).to(device=dev, dtype=dtype)
        conv_state_pos: torch.Tensor | None = torch.full((spec.batch,), 3, dtype=torch.int32).to(
            dev
        )
    else:
        query = (
            torch.randn((spec.batch, spec.seq_len, spec.h_k, spec.d_k), generator=gen) * 0.25
        ).to(device=dev, dtype=dtype)
        key, value, beta = _make_kvb(
            gen,
            dev,
            dtype,
            batch=spec.batch,
            length=spec.seq_len,
            h_k=spec.h_k,
            h_v=spec.h_v,
            d_k=spec.d_k,
            d_v=spec.d_v,
            n_h=spec.n_h,
        )
        conv_weight = conv_bias = conv_state = conv_state_pos = None
    g = (torch.randn((spec.batch, spec.seq_len, spec.h_v), generator=gen) * 0.25).to(
        device=dev, dtype=torch.float32
    )
    a_log = (-1.0 + 0.1 * torch.randn((spec.h_v,), generator=gen)).to(
        device=dev, dtype=torch.float32
    )
    dt_bias = (0.1 * torch.randn((spec.h_v,), generator=gen)).to(device=dev, dtype=torch.float32)
    state = (
        (torch.randn((spec.batch, spec.h_v, spec.d_k, spec.d_v), generator=gen) * 0.1).to(
            device=dev, dtype=_DTYPE_BY_KEY[spec.state_dtype_key]
        )
        if spec.has_state
        else None
    )
    norm = (
        Norm.rms(
            (0.5 + torch.rand((spec.d_v,), generator=gen)).to(device=dev, dtype=dtype),
            eps=1e-6,
        ).gated(
            (torch.randn((spec.batch, spec.seq_len, spec.h_v, spec.d_v), generator=gen) * 0.25).to(
                device=dev, dtype=dtype
            )
        )
        if spec.has_rms_norm
        else None
    )
    if spec.has_pending:
        pend_cap = max(8, spec.seq_len + 2)
        state_indices = torch.arange(spec.batch, dtype=torch.int32).to(dev)
        pending_key, pending_value, pending_beta = _make_kvb(
            gen,
            dev,
            dtype,
            batch=spec.batch,
            length=pend_cap,
            h_k=spec.h_k,
            h_v=spec.h_v,
            d_k=spec.d_k,
            d_v=spec.d_v,
            n_h=spec.n_h,
        )
        pending_g = (-0.05 - 0.35 * torch.rand((spec.batch, pend_cap, spec.h_v), generator=gen)).to(
            device=dev, dtype=torch.float32
        )
        pending_len = torch.full((spec.batch,), 2, dtype=torch.int32).to(dev)
    else:
        state_indices = None
        pending_key = pending_value = pending_g = pending_beta = pending_len = None
    return GdnFixture(
        query=query,
        key=key,
        value=value,
        g=g,
        beta=beta,
        a_log=a_log,
        dt_bias=dt_bias,
        scale=spec.d_k**-0.5,
        state=state,
        commit=spec.commit,
        norm=norm,
        state_snapshot=(
            state.clone() if (state is not None and (spec.commit or spec.has_pending)) else None
        ),
        state_indices=state_indices,
        pending_key=pending_key,
        pending_value=pending_value,
        pending_g=pending_g,
        pending_beta=pending_beta,
        pending_len=pending_len,
        pending_snapshots=(
            (
                pending_key.clone(),
                pending_value.clone(),
                pending_g.clone(),
                pending_beta.clone(),
            )
            if (
                spec.update_pending
                and pending_key is not None
                and pending_value is not None
                and pending_g is not None
                and pending_beta is not None
            )
            else None
        ),
        update_pending=spec.update_pending,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
    )


def run_gdn_fixture(fix: GdnFixture, backend: RecurrentBackend) -> torch.Tensor:
    """Execute ``launch_gated_delta_net`` on ``fix`` using ``backend``."""
    if not is_benchmarking():
        if fix.state is not None and fix.state_snapshot is not None:
            fix.state.copy_(fix.state_snapshot)
        if (
            fix.pending_snapshots is not None
            and fix.pending_key is not None
            and fix.pending_value is not None
            and fix.pending_g is not None
            and fix.pending_beta is not None
        ):
            pk0, pv0, pg0, pb0 = fix.pending_snapshots
            fix.pending_key.copy_(pk0)
            fix.pending_value.copy_(pv0)
            fix.pending_g.copy_(pg0)
            fix.pending_beta.copy_(pb0)
    return launch_gated_delta_net(
        fix.query,
        fix.key,
        fix.value,
        fix.g,
        fix.beta,
        a_log=fix.a_log,
        dt_bias=fix.dt_bias,
        scale=fix.scale,
        use_qk_l2norm=True,
        l2norm_eps=1e-6,
        norm=fix.norm,
        state=fix.state,
        state_indices=fix.state_indices,
        pending_key=fix.pending_key,
        pending_value=fix.pending_value,
        pending_g=fix.pending_g,
        pending_beta=fix.pending_beta,
        pending_len=fix.pending_len,
        commit=fix.commit,
        conv_weight=fix.conv_weight,
        conv_bias=fix.conv_bias,
        conv_state=fix.conv_state,
        conv_state_pos=fix.conv_state_pos,
        update_pending=fix.update_pending,
        backend=backend,
    )


def _recurrent_workloads(head_dim: int) -> tuple[GdnWorkloadSpec, ...]:
    if head_dim == 64:
        return (
            GdnWorkloadSpec(
                batch=1,
                seq_len=1,
                h_k=8,
                h_v=24,
                d_k=64,
                d_v=64,
                has_state=True,
                commit=True,
                has_rms_norm=True,
            ),
            GdnWorkloadSpec(
                batch=1,
                seq_len=4,
                h_k=8,
                h_v=24,
                d_k=64,
                d_v=64,
                has_state=True,
                commit=True,
                has_rms_norm=True,
            ),
            GdnWorkloadSpec(
                batch=32,
                seq_len=1,
                h_k=8,
                h_v=24,
                d_k=64,
                d_v=64,
                state_dtype_key="float16",
                has_state=True,
                commit=True,
                has_rms_norm=True,
            ),
            GdnWorkloadSpec(
                batch=32,
                seq_len=4,
                h_k=8,
                h_v=24,
                d_k=64,
                d_v=128,
                state_dtype_key="float16",
                has_state=True,
                commit=False,
                has_rms_norm=True,
                has_pending=True,
                update_pending=True,
            ),
        )
    if head_dim == 128:
        return (
            GdnWorkloadSpec(
                batch=1,
                seq_len=1,
                h_k=16,
                h_v=32,
                d_k=128,
                d_v=128,
                has_state=True,
                commit=True,
                has_rms_norm=True,
            ),
            GdnWorkloadSpec(
                batch=1,
                seq_len=4,
                h_k=16,
                h_v=32,
                d_k=128,
                d_v=128,
                has_state=True,
                commit=True,
                has_rms_norm=True,
            ),
            GdnWorkloadSpec(
                batch=8,
                seq_len=1,
                h_k=16,
                h_v=32,
                d_k=128,
                d_v=128,
                state_dtype_key="float16",
                has_state=True,
                commit=True,
                has_rms_norm=True,
            ),
            GdnWorkloadSpec(
                batch=64,
                seq_len=1,
                h_k=16,
                h_v=32,
                d_k=128,
                d_v=128,
                state_dtype_key="float16",
                has_state=True,
                commit=True,
                has_rms_norm=True,
            ),
            GdnWorkloadSpec(
                batch=64,
                seq_len=4,
                h_k=16,
                h_v=32,
                d_k=128,
                d_v=128,
                state_dtype_key="float16",
                has_state=True,
                commit=False,
                has_rms_norm=True,
                has_pending=True,
                update_pending=True,
            ),
            GdnWorkloadSpec(
                batch=64,
                seq_len=8,
                h_k=16,
                h_v=32,
                d_k=128,
                d_v=128,
                state_dtype_key="float16",
                has_state=True,
                commit=False,
                has_rms_norm=True,
                has_pending=True,
                update_pending=True,
            ),
            GdnWorkloadSpec(
                batch=32,
                seq_len=4,
                h_k=8,
                h_v=24,
                d_k=128,
                d_v=64,
                n_h=3,
                has_state=True,
                commit=False,
                has_rms_norm=True,
                has_pending=True,
                update_pending=True,
            ),
        )
    return (
        GdnWorkloadSpec(
            batch=1,
            seq_len=1,
            h_k=16,
            h_v=32,
            d_k=256,
            d_v=128,
            has_state=True,
            commit=True,
            has_rms_norm=True,
        ),
        GdnWorkloadSpec(
            batch=16,
            seq_len=4,
            h_k=16,
            h_v=32,
            d_k=256,
            d_v=128,
            state_dtype_key="float16",
            has_state=True,
            commit=False,
            has_rms_norm=True,
            has_pending=True,
            update_pending=True,
        ),
    )


def _recurrent_spill_specs(head_dim: int) -> tuple[GdnWorkloadSpec, ...]:
    d_v_low = 64 if head_dim == 64 else 128
    specs: list[GdnWorkloadSpec] = [
        GdnWorkloadSpec(
            batch=16,
            seq_len=1,
            h_k=16,
            h_v=32,
            d_k=head_dim,
            d_v=128,
            n_h=1,
            has_state=True,
            commit=True,
            has_rms_norm=True,
        ),
        GdnWorkloadSpec(
            batch=16,
            seq_len=4,
            h_k=16,
            h_v=32,
            d_k=head_dim,
            d_v=128,
            n_h=3,
            state_dtype_key="float16",
            has_state=True,
            commit=False,
            has_rms_norm=True,
            has_pending=True,
            update_pending=True,
        ),
        GdnWorkloadSpec(
            batch=1,
            seq_len=1,
            h_k=8,
            h_v=24,
            d_k=head_dim,
            d_v=d_v_low,
            n_h=1,
            has_state=True,
            commit=True,
            has_rms_norm=True,
        ),
        GdnWorkloadSpec(
            batch=1,
            seq_len=4,
            h_k=8,
            h_v=24,
            d_k=head_dim,
            d_v=d_v_low,
            n_h=3,
            state_dtype_key="float16",
            has_state=True,
            commit=False,
            has_rms_norm=True,
            has_pending=True,
            update_pending=True,
        ),
    ]
    return tuple(specs)


def _build_recurrent_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[tuple[TraitValue, ...], BlockConfig], RecurrentBackend],
) -> StageHarness[tuple[TraitValue, ...], BlockConfig]:
    @cache
    def _fixture(spec: GdnWorkloadSpec, seed: int) -> GdnFixture:
        return make_gdn_fixture(dev, spec, seed=seed)

    def spills(key: tuple[TraitValue, ...], cfg: BlockConfig) -> int:
        head_dim = int(key[0])
        be = make_be(key, cfg)
        specs = _recurrent_spill_specs(head_dim)
        probes = [
            partial(run_gdn_fixture, _fixture(spec, 500 + head_dim + idx * 31), be)
            for idx, spec in enumerate(specs)
        ]
        runtime_spills = all_launched_spills(
            target, probes, kernels=(gdn_recurrent_kernel,), include_amd_sgpr=False
        )
        variants = (
            ({}, {}),
            ({"state_idx_ptr": "*i32"}, {"has_state_indices": True}),
            ({"state_idx_ptr": "*i32"}, {"has_state_indices": True, "use_qk_l2norm": False}),
            ({}, {"has_decay_lower_bound": True, "norm_before_gate": False}),
        )
        unaligned = max(
            unaligned_spills(
                target,
                probe,
                kernels=(gdn_recurrent_kernel,),
                variants=variants,
                include_amd_sgpr=False,
            )
            for probe in probes
        )
        if target.is_amd_hip and head_dim <= 128:
            m1_sgpr = max(
                (
                    unaligned_spills(
                        target,
                        probe,
                        kernels=(gdn_recurrent_kernel,),
                        widen_i64=None,
                        variants=(
                            ({}, {}),
                            ({"state_idx_ptr": "*i32"}, {"has_state_indices": True}),
                        ),
                        include_amd_sgpr=True,
                    )
                    for spec, probe in zip(specs, probes, strict=True)
                    if spec.seq_len == 1 and not spec.has_pending
                ),
                default=0,
            )
            unaligned = max(unaligned, m1_sgpr)
        return max(runtime_spills, unaligned)

    def runners(key: tuple[TraitValue, ...]) -> list[Callable[[BlockConfig], torch.Tensor]]:
        head_dim = int(key[0])
        fixtures = [
            _fixture(spec, 300 + head_dim + idx * 17)
            for idx, spec in enumerate(_recurrent_workloads(head_dim))
        ]
        return [
            lambda cfg, fix=fix, k=key: run_gdn_fixture(fix, make_be(k, cfg)) for fix in fixtures
        ]

    return StageHarness(runners=runners, spills=spills, check=gdn_parity_check)


def _chunk_workloads_for_key(
    stage: str, key: tuple[TraitValue, ...]
) -> tuple[GdnWorkloadSpec, ...]:
    dtype_key = str(key[0])
    if stage == "gdn_chunk_scan":
        d_k = int(key[1])
        return (
            GdnWorkloadSpec(
                batch=2,
                seq_len=512,
                h_k=8,
                h_v=24,
                d_k=d_k,
                d_v=128,
                n_h=1,
                dtype_key=dtype_key,
                has_state=True,
                commit=True,
                has_rms_norm=True,
            ),
            GdnWorkloadSpec(
                batch=2,
                seq_len=512,
                h_k=8,
                h_v=24,
                d_k=d_k,
                d_v=64,
                n_h=3,
                dtype_key=dtype_key,
                has_state=True,
                commit=True,
                has_rms_norm=True,
            ),
        )
    return (
        GdnWorkloadSpec(
            batch=2,
            seq_len=512,
            h_k=8,
            h_v=24,
            d_k=128,
            d_v=128,
            n_h=1,
            dtype_key=dtype_key,
            has_state=True,
            commit=True,
            has_rms_norm=True,
        ),
        GdnWorkloadSpec(
            batch=2,
            seq_len=512,
            h_k=8,
            h_v=24,
            d_k=128,
            d_v=128,
            n_h=3,
            dtype_key=dtype_key,
            has_state=True,
            commit=True,
            has_rms_norm=True,
        ),
    )


def _build_chunk_trait_harness[CfgT: (BlockConfig, TileConfig)](
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[tuple[TraitValue, ...], CfgT], RecurrentBackend],
    *,
    stage: str,
    kernel: object,
    seed_base: int,
) -> StageHarness[tuple[TraitValue, ...], CfgT]:
    @cache
    def _fixture(spec: GdnWorkloadSpec, seed: int) -> GdnFixture:
        return make_gdn_fixture(dev, spec, seed=seed)

    def spills(key: tuple[TraitValue, ...], cfg: CfgT) -> int | None:
        dtype_key = str(key[0])
        # FP32 64x64 IEEE chunked matmuls unconditionally spill; enforce 0 spills on 16-bit.
        if dtype_key == "float32":
            return None
        be = make_be(key, cfg)
        specs = _chunk_workloads_for_key(stage, key)
        spill_specs = [replace(s, seq_len=128, h_k=4, h_v=16) for s in specs]
        if stage in ("gdn_chunk_wy", "gdn_chunk_scan") and dtype_key == "bfloat16":
            spill_specs.append(replace(spill_specs[0], dtype_key="float16"))
        probes = [
            partial(run_gdn_fixture, _fixture(s, seed_base + 500 + idx * 19), be)
            for idx, s in enumerate(spill_specs)
        ]
        runtime_spills = all_launched_spills(
            target, probes, kernels=(kernel,), include_amd_sgpr=False
        )
        variants: tuple[tuple[dict[str, str], dict[str, object]], ...]
        if stage == "gdn_chunk_scan":
            variants = (({"state_idx_ptr": "*i32"}, {"has_state_indices": True}),)
        elif stage == "gdn_chunk_output":
            variants = (
                ({}, {}),
                ({}, {"has_decay_lower_bound": True, "norm_before_gate": False}),
                (
                    {"o_ptr": "*fp32"},
                    {"fuse_norm": False, "has_norm_weight": False, "has_norm_gate": False},
                ),
            )
        else:
            variants = (({}, {}),)
        unaligned = max(
            unaligned_spills(
                target,
                probe,
                kernels=(kernel,),
                variants=variants,
                include_amd_sgpr=False,
            )
            for probe in probes
        )
        return max(runtime_spills, unaligned)

    def runners(key: tuple[TraitValue, ...]) -> list[Callable[[CfgT], torch.Tensor]]:
        specs = _chunk_workloads_for_key(stage, key)
        fixtures = [_fixture(s, seed_base + idx * 23) for idx, s in enumerate(specs)]
        return [
            lambda cfg, fix=fix, k=key: run_gdn_fixture(fix, make_be(k, cfg)) for fix in fixtures
        ]

    return StageHarness(runners=runners, spills=spills, check=gdn_parity_check)


CONV1D_STEP_GDN_WORKLOADS: tuple[GdnWorkloadSpec, ...] = (
    GdnWorkloadSpec(
        batch=1,
        seq_len=1,
        h_k=16,
        h_v=32,
        d_k=128,
        d_v=128,
        has_state=True,
        commit=True,
        has_rms_norm=True,
        has_conv=True,
    ),
    GdnWorkloadSpec(
        batch=1,
        seq_len=4,
        h_k=16,
        h_v=32,
        d_k=128,
        d_v=128,
        has_state=True,
        commit=True,
        has_rms_norm=True,
        has_conv=True,
    ),
    GdnWorkloadSpec(
        batch=1,
        seq_len=8,
        h_k=16,
        h_v=32,
        d_k=128,
        d_v=128,
        has_state=True,
        commit=True,
        has_rms_norm=True,
        has_conv=True,
    ),
    GdnWorkloadSpec(
        batch=64,
        seq_len=4,
        h_k=16,
        h_v=32,
        d_k=128,
        d_v=128,
        state_dtype_key="float16",
        has_state=True,
        commit=True,
        has_rms_norm=True,
        has_conv=True,
    ),
)


def _build_conv1d_step_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    make_be: Callable[[BlockConfig], RecurrentBackend],
) -> StageHarness[str, BlockConfig]:
    base = build_workload_stage_harness(
        target,
        workloads=CONV1D_STEP_WORKLOADS,
        spill_workloads=(*CONV1D_STEP_WORKLOADS, CONV1D_PREFILL_WORKLOADS[-1]),
        make_be=make_be,
        make_fixture=lambda spec, seed: make_conv1d_fixture(
            dev,
            batch=spec.batch,
            seq_len=spec.seq_len,
            channels=spec.channels,
            commit=spec.commit,
            seed=seed,
        ),
        run_fixture=run_conv1d_fixture,
        seed_base=100,
        spill_kernels=(causal_conv1d_step_kernel, causal_conv1d_commit_state_kernel),
    )

    @cache
    def _gdn_fix(spec: GdnWorkloadSpec, seed: int) -> GdnFixture:
        return make_gdn_fixture(dev, spec, seed=seed)

    def runners(key: str) -> list[Callable[[BlockConfig], torch.Tensor]]:
        # Include paired conv1d + GDN workloads so autotuning captures SM12x PDL overlap
        # (conv1d CTA count vs free SMs for gdn_recurrent) alongside standalone conv1d.
        base_r = base.runners(key)
        base_list = [base_r] if callable(base_r) else list(base_r)
        gdn_fixtures = [
            _gdn_fix(spec, 150 + idx * 17) for idx, spec in enumerate(CONV1D_STEP_GDN_WORKLOADS)
        ]
        return [
            *base_list,
            *[lambda cfg, fix=fix: run_gdn_fixture(fix, make_be(cfg)) for fix in gdn_fixtures],
        ]

    return StageHarness(runners=runners, spills=base.spills, check=gdn_parity_check)


def register_shared_stages(
    *,
    backends: tuple[str, ...],
    tuning: ModuleType,
    make_backend: Callable[[Any], RecurrentBackend],
    vendor_label: str,
) -> tuple[
    StageDefinition[str, BlockConfig],
    StageDefinition[str, TileConfig],
    StageDefinition[tuple[TraitValue, ...], BlockConfig],
    StageDefinition[tuple[TraitValue, ...], BlockConfig],
    StageDefinition[tuple[TraitValue, ...], BlockConfig],
    StageDefinition[tuple[TraitValue, ...], TileConfig],
]:
    """Register all 6 cross-vendor V2 recurrent autotune stages for one backend."""
    return (
        register_fixed_stage(
            stage_id="recurrent.conv1d_step",
            backends=backends,
            description=(
                f"Tune {vendor_label} causal_conv1d step/commit BlockConfig across standalone "
                "and PDL-coupled conv1d + GDN workloads."
            ),
            tuning=tuning,
            stage_field="conv1d_step",
            prepare=prepare_fixed_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="conv1d_step",
                build_harness=_build_conv1d_step_harness,
            ),
            use_cuda_graph=True,
            cold_l2=True,
        ),
        register_fixed_stage(
            stage_id="recurrent.conv1d_prefill",
            backends=backends,
            description=(
                f"Tune {vendor_label} causal_conv1d prefill TileConfig across narrow and wide "
                "channel workloads."
            ),
            tuning=tuning,
            stage_field="conv1d_prefill",
            prepare=prepare_fixed_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="conv1d_prefill",
                build_harness=lambda dev, tgt, make_be: build_workload_stage_harness(
                    tgt,
                    workloads=CONV1D_PREFILL_WORKLOADS,
                    spill_workloads=CONV1D_PREFILL_WORKLOADS,
                    make_be=make_be,
                    make_fixture=lambda spec, seed: make_conv1d_fixture(
                        dev,
                        batch=spec.batch,
                        seq_len=spec.seq_len,
                        channels=spec.channels,
                        commit=spec.commit,
                        seed=seed,
                    ),
                    run_fixture=run_conv1d_fixture,
                    seed_base=200,
                    spill_kernels=(causal_conv1d_prefill_kernel,),
                ),
            ),
        ),
        register_trait_stage(
            stage_id="recurrent.gdn_recurrent",
            backends=backends,
            description=(
                f"Tune {vendor_label} recurrent GDN decode TraitTable[BlockConfig] across "
                "head_dim in (64, 128, 256)."
            ),
            tuning=tuning,
            stage_field="gdn_recurrent",
            prepare=prepare_trait_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="gdn_recurrent",
                build_harness=_build_recurrent_harness,
            ),
            use_cuda_graph=True,
            cold_l2=True,
        ),
        register_trait_stage(
            stage_id="recurrent.gdn_chunk_wy",
            backends=backends,
            description=(
                f"Tune {vendor_label} chunked GDN WY kernel TraitTable[BlockConfig] across "
                "FP32 and 16-bit (BF16/FP16)."
            ),
            tuning=tuning,
            stage_field="gdn_chunk_wy",
            prepare=prepare_trait_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="gdn_chunk_wy",
                build_harness=lambda dev, tgt, make_be: _build_chunk_trait_harness(
                    dev,
                    tgt,
                    make_be,
                    stage="gdn_chunk_wy",
                    kernel=gdn_chunk_wy_kernel,
                    seed_base=700,
                ),
            ),
        ),
        register_trait_stage(
            stage_id="recurrent.gdn_chunk_scan",
            backends=backends,
            description=(
                f"Tune {vendor_label} chunked GDN state-scan TraitTable[BlockConfig] across "
                "(dtype, head_dim)."
            ),
            tuning=tuning,
            stage_field="gdn_chunk_scan",
            prepare=prepare_trait_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="gdn_chunk_scan",
                build_harness=lambda dev, tgt, make_be: _build_chunk_trait_harness(
                    dev,
                    tgt,
                    make_be,
                    stage="gdn_chunk_scan",
                    kernel=gdn_chunk_state_scan_kernel,
                    seed_base=800,
                ),
            ),
        ),
        register_trait_stage(
            stage_id="recurrent.gdn_chunk_output",
            backends=backends,
            description=(
                f"Tune {vendor_label} chunked GDN output TraitTable[TileConfig] across "
                "FP32, BF16, and FP16 (with optional pre_decay_q variant)."
            ),
            tuning=tuning,
            stage_field="gdn_chunk_output",
            prepare=prepare_trait_field(
                tuning=tuning,
                make_backend=make_backend,
                stage_field="gdn_chunk_output",
                build_harness=lambda dev, tgt, make_be: _build_chunk_trait_harness(
                    dev,
                    tgt,
                    make_be,
                    stage="gdn_chunk_output",
                    kernel=gdn_chunk_output_kernel,
                    seed_base=900,
                ),
            ),
        ),
    )


__all__ = [
    "CONV1D_PREFILL_WORKLOADS",
    "CONV1D_STEP_WORKLOADS",
    "Conv1dFixture",
    "Conv1dWorkloadSpec",
    "GdnFixture",
    "GdnWorkloadSpec",
    "gdn_parity_check",
    "make_conv1d_fixture",
    "make_gdn_fixture",
    "register_shared_stages",
    "run_conv1d_fixture",
    "run_gdn_fixture",
]
