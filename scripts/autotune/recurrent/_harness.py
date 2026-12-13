"""Shared GPU workload harnesses, fixtures, spill probes, and rule builders for recurrent ops."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._recurrent._tuning import (
    Conv1dConfig,
    Conv1dRule,
    GdnChunkConfig,
    GdnChunkRule,
)
from piper_kernels.ops._recurrent.contracts import RecurrentBackend
from piper_kernels.ops._recurrent.dispatch import launch_causal_conv1d, launch_gated_delta_net
from piper_kernels.ops._recurrent.kernels import (
    causal_conv1d_commit_state_kernel,
    causal_conv1d_prefill_kernel,
    causal_conv1d_step_kernel,
    gdn_chunk_kkt_cumsum_kernel,
    gdn_chunk_output_kernel,
    gdn_chunk_solve_tril_kernel,
    gdn_chunk_state_scan_kernel,
    gdn_chunk_wy_kernel,
    gdn_prepare_qk_kernel,
    gdn_recurrent_kernel,
)

from ..engine import (
    StageHarness,
    StageReport,
    collapse_runs,
    compress_rules,
    prune_subsumed_rules,
    triton_spills,
)

CONV1D_SHAPES: tuple[int, ...] = (256, 1024)

_DTYPE_BY_KEY: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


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
    dtype_key: str = "bfloat16"
    has_state: bool = False
    commit: bool = False
    has_rms_norm: bool = False


@dataclass(frozen=True, slots=True)
class GdnFixture:
    """Deterministic synthetic tensors for ``launch_gated_delta_net`` benchmarking."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    scale: float
    state: torch.Tensor | None
    commit: bool
    norm_weight: torch.Tensor | None
    norm_eps: float | None
    norm_gate: torch.Tensor | None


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
    """Allocate a deterministic, idempotent ring-buffer ``causal_conv1d`` fixture on ``dev``.

    Uses ``kernel_size=4`` (``state_len=3``), ``ring_size=8``, and ``conv_state_pos=3`` so
    step (``seq_len=4``) and prefill (``seq_len=132``, ``132 % 8 == 4``) read history slots
    ``{0, 1, 2}`` and write disjoint slots ``{3, 4, 5, 6}`` / ``{4, 5, 6}`` across repeats.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    kernel_size = 4
    ring_size = 8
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


def make_gdn_fixture(
    dev: torch.device,
    spec: GdnWorkloadSpec,
    *,
    seed: int,
) -> GdnFixture:
    """Allocate a deterministic synthetic ``gated_delta_net`` fixture on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = _DTYPE_BY_KEY[spec.dtype_key]
    query = (torch.randn((spec.batch, spec.seq_len, spec.h_k, spec.d_k), generator=gen) * 0.25).to(
        device=dev, dtype=dtype
    )
    key = (torch.randn((spec.batch, spec.seq_len, spec.h_k, spec.d_k), generator=gen) * 0.25).to(
        device=dev, dtype=dtype
    )
    value = (torch.randn((spec.batch, spec.seq_len, spec.h_v, spec.d_v), generator=gen) * 0.25).to(
        device=dev, dtype=dtype
    )
    g = (-0.05 - 0.35 * torch.rand((spec.batch, spec.seq_len, spec.h_v), generator=gen)).to(
        device=dev, dtype=torch.float32
    )
    beta = (0.1 + 0.6 * torch.rand((spec.batch, spec.seq_len, spec.h_v), generator=gen)).to(
        device=dev, dtype=torch.float32
    )
    state = (
        (torch.randn((spec.batch, spec.h_v, spec.d_k, spec.d_v), generator=gen) * 0.1).to(
            device=dev, dtype=torch.float32
        )
        if spec.has_state
        else None
    )
    norm_weight = (
        (0.5 + torch.rand((spec.d_v,), generator=gen)).to(device=dev, dtype=dtype)
        if spec.has_rms_norm
        else None
    )
    norm_gate = (
        (torch.randn((spec.batch, spec.seq_len, spec.h_v, spec.d_v), generator=gen) * 0.25).to(
            device=dev, dtype=dtype
        )
        if spec.has_rms_norm
        else None
    )
    return GdnFixture(
        query=query,
        key=key,
        value=value,
        g=g,
        beta=beta,
        scale=spec.d_k**-0.5,
        state=state,
        commit=spec.commit,
        norm_weight=norm_weight,
        norm_eps=1e-6 if spec.has_rms_norm else None,
        norm_gate=norm_gate,
    )


def run_gdn_fixture(fix: GdnFixture, backend: RecurrentBackend) -> torch.Tensor:
    """Execute ``launch_gated_delta_net`` on ``fix`` using ``backend``."""
    return launch_gated_delta_net(
        fix.query,
        fix.key,
        fix.value,
        fix.g,
        fix.beta,
        scale=fix.scale,
        use_qk_l2norm=True,
        l2norm_eps=1e-6,
        norm_weight=fix.norm_weight,
        norm_eps=fix.norm_eps,
        norm_gate=fix.norm_gate,
        state=fix.state,
        state_indices=None,
        pending_key=None,
        pending_value=None,
        pending_g=None,
        pending_beta=None,
        pending_len=None,
        commit=fix.commit,
        backend=backend,
    )


def build_conv1d_rules(report: StageReport[int, Conv1dConfig]) -> tuple[Conv1dRule, ...]:
    """Compress ordered channel-tier winners into minimal ``Conv1dRule`` rows."""
    return tuple(
        Conv1dRule(max_channels=bound, cfg=cfg)
        for _exact, bound, cfg in compress_rules(
            report.results,
            exact_key=lambda _channels: 0,
            range_key=int,
        )
    )


def build_gdn_chunk_rules(
    report: StageReport[tuple[str, int, int], GdnChunkConfig],
    *,
    dtype_order: Sequence[str],
) -> tuple[GdnChunkRule, ...]:
    """Build lossless ``GdnChunkRule`` rows with the final dtype emitted as ``dtype=None``."""
    by_dtype: dict[str, dict[int, list[tuple[int, GdnChunkConfig]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for res in report.results:
        dtype_key, block_k, d_v = res.shape
        by_dtype[dtype_key][block_k].append((d_v, res.winner))

    active_dtypes = [dt for dt in dtype_order if dt in by_dtype]
    rules: list[GdnChunkRule] = []
    for dt_idx, dtype_key in enumerate(active_dtypes):
        rule_dtype = None if dt_idx == len(active_dtypes) - 1 else dtype_key
        bk_map = by_dtype[dtype_key]
        ordered_bks = sorted(bk_map)
        for bk_idx, block_k in enumerate(ordered_bks):
            rule_bk = None if bk_idx == len(ordered_bks) - 1 else block_k
            for dv_bound, cfg in collapse_runs(bk_map[block_k]):
                rules.append(
                    GdnChunkRule(
                        dtype=rule_dtype,
                        max_block_k=rule_bk,
                        max_d_v=dv_bound,
                        cfg=cfg,
                    )
                )

    return tuple(
        prune_subsumed_rules(
            rules,
            exact=lambda r: r.dtype,
            bounds=lambda r: (r.max_block_k, r.max_d_v),
            cfg=lambda r: r.cfg,
        )
    )


def build_conv1d_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[int, Conv1dConfig], RecurrentBackend],
) -> StageHarness[int, Conv1dConfig]:
    """Build a Model C harness covering step, prefill, and commit ``causal_conv1d`` kernels."""
    is_amd = target.is_amd_hip

    @cache
    def _fixtures(channels: int) -> tuple[Conv1dFixture, Conv1dFixture]:
        step_fix = make_conv1d_fixture(
            dev, batch=16, seq_len=4, channels=channels, commit=True, seed=100 + channels
        )
        prefill_fix = make_conv1d_fixture(
            dev, batch=4, seq_len=132, channels=channels, commit=True, seed=200 + channels
        )
        return step_fix, prefill_fix

    def spills(channels: int, cfg: Conv1dConfig) -> int:
        be = make_be(channels, cfg)
        step_fix, prefill_fix = _fixtures(channels)
        return max(
            triton_spills(
                causal_conv1d_step_kernel,
                lambda: run_conv1d_fixture(step_fix, be),
                include_amd_sgpr=is_amd,
            ),
            triton_spills(
                causal_conv1d_prefill_kernel,
                lambda: run_conv1d_fixture(prefill_fix, be),
                include_amd_sgpr=is_amd,
            ),
            triton_spills(
                causal_conv1d_commit_state_kernel,
                lambda: run_conv1d_fixture(prefill_fix, be),
                include_amd_sgpr=is_amd,
            ),
        )

    def runners(channels: int) -> list[Callable[[Conv1dConfig], torch.Tensor]]:
        step_fix, prefill_fix = _fixtures(channels)
        return [
            lambda cfg, _f=step_fix, _c=channels: run_conv1d_fixture(_f, make_be(_c, cfg)),
            lambda cfg, _f=prefill_fix, _c=channels: run_conv1d_fixture(_f, make_be(_c, cfg)),
        ]

    return StageHarness(runners=runners, spills=spills)


def build_gdn_recurrent_harness[ShapeT, CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads_for_shape: Callable[[ShapeT], Sequence[GdnWorkloadSpec]],
    spill_specs_for_shape: Callable[[ShapeT], Sequence[GdnWorkloadSpec]],
    make_be: Callable[[ShapeT, CfgT], RecurrentBackend],
    seed_base: int,
) -> StageHarness[ShapeT, CfgT]:
    """Build a Model C harness for recurrent GDN decode stages."""
    is_amd = target.is_amd_hip

    @cache
    def _spill_fixture(spec: GdnWorkloadSpec) -> GdnFixture:
        return make_gdn_fixture(
            dev,
            spec,
            seed=seed_base + 500 + spec.batch + spec.seq_len + spec.d_k + spec.d_v,
        )

    def spills(shape: ShapeT, cfg: CfgT) -> int:
        be = make_be(shape, cfg)
        probes: list[Callable[[], object]] = []
        for spec in spill_specs_for_shape(shape):
            fix = _spill_fixture(spec)
            probes.append(lambda _f=fix, _be=be: run_gdn_fixture(_f, _be))
        return triton_spills(gdn_recurrent_kernel, probes, include_amd_sgpr=is_amd)

    def runners(shape: ShapeT) -> list[Callable[[CfgT], torch.Tensor]]:
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for idx, spec in enumerate(workloads_for_shape(shape)):
            fix = make_gdn_fixture(dev, spec, seed=seed_base + idx * 17 + spec.d_k + spec.seq_len)

            def _make_runner(
                f: GdnFixture = fix, s: ShapeT = shape
            ) -> Callable[[CfgT], torch.Tensor]:
                return lambda cfg, _f=f, _s=s: run_gdn_fixture(_f, make_be(_s, cfg))

            out.append(_make_runner())
        return out

    return StageHarness(runners=runners, spills=spills, check=gdn_parity_check)


_CHUNK_KERNELS = (
    gdn_prepare_qk_kernel,
    gdn_chunk_kkt_cumsum_kernel,
    gdn_chunk_solve_tril_kernel,
    gdn_chunk_wy_kernel,
    gdn_chunk_state_scan_kernel,
    gdn_chunk_output_kernel,
)


def build_gdn_chunk_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[tuple[str, int, int], GdnChunkConfig], RecurrentBackend],
    probe_fp16_with_bf16: bool = False,
) -> StageHarness[tuple[str, int, int], GdnChunkConfig]:
    """Build a Model C harness covering all 6 chunked GDN prefill kernels."""
    is_amd = target.is_amd_hip

    @cache
    def _spill_fixture(dtype_key: str, block_k: int, d_v: int) -> GdnFixture:
        return make_gdn_fixture(
            dev,
            GdnWorkloadSpec(
                batch=2,
                seq_len=128,
                h_k=4,
                h_v=16,
                d_k=block_k,
                d_v=d_v,
                dtype_key=dtype_key,
                has_state=True,
                commit=True,
            ),
            seed=900 + block_k + d_v + len(dtype_key),
        )

    def spills(shape: tuple[str, int, int], cfg: GdnChunkConfig) -> int:
        dtype_key, block_k, d_v = shape
        be = make_be(shape, cfg)
        probe_dtypes = (
            ("bfloat16", "float16")
            if (probe_fp16_with_bf16 and dtype_key == "bfloat16")
            else (dtype_key,)
        )
        fixtures = [_spill_fixture(dt, block_k, d_v) for dt in probe_dtypes]
        worst = 0
        for kernel in _CHUNK_KERNELS:
            probes: list[Callable[[], object]] = [
                lambda _f=fix, _be=be: run_gdn_fixture(_f, _be) for fix in fixtures
            ]
            worst = max(worst, triton_spills(kernel, probes, include_amd_sgpr=is_amd))
        return worst

    def runners(shape: tuple[str, int, int]) -> list[Callable[[GdnChunkConfig], torch.Tensor]]:
        dtype_key, block_k, d_v = shape
        fix = make_gdn_fixture(
            dev,
            GdnWorkloadSpec(
                batch=2,
                seq_len=128,
                h_k=4,
                h_v=16,
                d_k=block_k,
                d_v=d_v,
                dtype_key=dtype_key,
                has_state=False,
                commit=False,
            ),
            seed=700 + block_k + d_v + len(dtype_key),
        )
        return [lambda cfg, _f=fix, _s=shape: run_gdn_fixture(_f, make_be(_s, cfg))]

    return StageHarness(runners=runners, spills=spills, check=gdn_parity_check)


__all__ = [
    "CONV1D_SHAPES",
    "Conv1dFixture",
    "GdnFixture",
    "GdnWorkloadSpec",
    "build_conv1d_harness",
    "build_conv1d_rules",
    "build_gdn_chunk_harness",
    "build_gdn_chunk_rules",
    "build_gdn_recurrent_harness",
    "gdn_parity_check",
    "make_conv1d_fixture",
    "make_gdn_fixture",
    "run_conv1d_fixture",
    "run_gdn_fixture",
]
