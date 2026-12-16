"""Shared GPU workload harnesses, fixtures, spill probes, and rule builders for recurrent ops."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache, partial

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._recurrent._tuning import (
    Conv1dConfig,
    Conv1dRule,
    GdnChunkConfig,
    GdnChunkRule,
    match_conv1d_config,
    match_gdn_chunk_config,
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
    SpaceEntry,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    collapse_runs,
    compress_rules,
    is_benchmarking,
    max_kernel_spills,
    prune_subsumed_rules,
    register_stage,
    unaligned_spills,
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
    state_snapshot: torch.Tensor | None = None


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
        state_snapshot=state.clone() if (state is not None and spec.commit) else None,
    )


def run_gdn_fixture(fix: GdnFixture, backend: RecurrentBackend) -> torch.Tensor:
    """Execute ``launch_gated_delta_net`` on ``fix`` using ``backend``."""
    if (
        fix.state is not None
        and fix.state_snapshot is not None
        and fix.commit
        and not is_benchmarking()
    ):
        fix.state.copy_(fix.state_snapshot)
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
        step_probe = partial(run_conv1d_fixture, step_fix, be)
        prefill_probe = partial(run_conv1d_fixture, prefill_fix, be)
        return max_kernel_spills(
            target,
            [
                (causal_conv1d_step_kernel, step_probe),
                (causal_conv1d_prefill_kernel, prefill_probe),
                (causal_conv1d_commit_state_kernel, prefill_probe),
            ],
        )

    def _run(fix: Conv1dFixture, channels: int, cfg: Conv1dConfig) -> torch.Tensor:
        return run_conv1d_fixture(fix, make_be(channels, cfg))

    def runners(channels: int) -> list[Callable[[Conv1dConfig], torch.Tensor]]:
        step_fix, prefill_fix = _fixtures(channels)
        return [partial(_run, step_fix, channels), partial(_run, prefill_fix, channels)]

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

    @cache
    def _spill_fixture(spec: GdnWorkloadSpec) -> GdnFixture:
        return make_gdn_fixture(
            dev,
            spec,
            seed=seed_base + 500 + spec.batch + spec.seq_len + spec.d_k + spec.d_v,
        )

    def spills(shape: ShapeT, cfg: CfgT) -> int:
        be = make_be(shape, cfg)
        probes = [
            partial(run_gdn_fixture, _spill_fixture(spec), be)
            for spec in spill_specs_for_shape(shape)
        ]
        return max_kernel_spills(target, [(gdn_recurrent_kernel, probes)])

    def _run(fix: GdnFixture, shape: ShapeT, cfg: CfgT) -> torch.Tensor:
        return run_gdn_fixture(fix, make_be(shape, cfg))

    def runners(shape: ShapeT) -> list[Callable[[CfgT], torch.Tensor]]:
        return [
            partial(
                _run,
                make_gdn_fixture(dev, spec, seed=seed_base + idx * 17 + spec.d_k + spec.seq_len),
                shape,
            )
            for idx, spec in enumerate(workloads_for_shape(shape))
        ]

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

    def spills(shape: tuple[str, int, int], cfg: GdnChunkConfig) -> int | None:
        dtype_key, block_k, d_v = shape
        # FP32 64x64 TF32/IEEE chunked matmuls unconditionally spill on CUDA regardless of
        # GdnChunkConfig; enforce zero spills strictly on 16-bit LLM inference dtypes.
        if dtype_key == "float32" and target.is_nvidia_cuda:
            return None
        be = make_be(shape, cfg)
        probe_dtypes = (
            ("bfloat16", "float16")
            if (probe_fp16_with_bf16 and dtype_key == "bfloat16")
            else (dtype_key,)
        )
        probes = [
            partial(run_gdn_fixture, _spill_fixture(dt, block_k, d_v), be) for dt in probe_dtypes
        ]
        runtime_spills = max_kernel_spills(target, [(kernel, probes) for kernel in _CHUNK_KERNELS])
        if target.is_nvidia_cuda:
            out_variants: tuple[tuple[dict[str, str], dict[str, object]], ...] = (
                (
                    ({}, {}),
                    (
                        {"o_ptr": "*fp32"},
                        {"fuse_norm": False, "has_norm_weight": False, "has_norm_gate": False},
                    ),
                )
                if cfg.out_block_v >= d_v
                else (({}, {}),)
            )
            cuda_unaligned = max(
                max(
                    unaligned_spills(target, probe, kernels=(gdn_chunk_wy_kernel,)),
                    unaligned_spills(
                        target,
                        probe,
                        kernels=(gdn_chunk_state_scan_kernel,),
                        variants=(({"state_idx_ptr": "*i32"}, {"has_state_indices": True}),),
                    ),
                    unaligned_spills(
                        target,
                        probe,
                        kernels=(gdn_chunk_output_kernel,),
                        variants=out_variants,
                    ),
                )
                for probe in probes
            )
            return max(runtime_spills, cuda_unaligned)
        return runtime_spills

    def _run(fix: GdnFixture, shape: tuple[str, int, int], cfg: GdnChunkConfig) -> torch.Tensor:
        return run_gdn_fixture(fix, make_be(shape, cfg))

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
        return [partial(_run, fix, shape)]

    return StageHarness(runners=runners, spills=spills, check=gdn_parity_check)


def register_conv1d_stage[ArchT, BackendT: RecurrentBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    space: tuple[SpaceEntry[Conv1dConfig], ...],
) -> StageDefinition[int, Conv1dConfig]:
    """Register the shared ``recurrent.conv1d`` stage for one vendor backend."""

    def _prepare(dev: torch.device, target: AcceleratorTarget) -> StageHarness[int, Conv1dConfig]:
        make_be = vendor.rules_backend(target, "conv1d", lambda _c, cfg: Conv1dRule(cfg=cfg))
        return build_conv1d_harness(dev, target, make_be=make_be)

    return register_stage(
        StageDefinition[int, Conv1dConfig](
            stage_id="recurrent.conv1d",
            backends=vendor.backends,
            description=description,
            tuning=vendor.tuning,
            rules_field="conv1d",
            shapes=CONV1D_SHAPES,
            space=space,
            spill_key=lambda _channels, cfg: cfg,
            prod_cfg=lambda arch, channels: match_conv1d_config(
                arch.conv1d.rules, channels=channels
            ),
            build_rules=build_conv1d_rules,
            candidate_rule=lambda channels, cfg: Conv1dRule(max_channels=channels, cfg=cfg),
            prepare=_prepare,
            coarse_anchor_only=False,
        )
    )


def register_gdn_chunk_stage[ArchT, BackendT: RecurrentBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    shapes: Sequence[tuple[str, int, int]],
    dtype_order: Sequence[str],
    space: tuple[SpaceEntry[GdnChunkConfig], ...],
    probe_fp16_with_bf16: bool = False,
) -> StageDefinition[tuple[str, int, int], GdnChunkConfig]:
    """Register the shared ``recurrent.gdn_chunk`` stage for one vendor backend."""

    def _prepare(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[tuple[str, int, int], GdnChunkConfig]:
        make_be = vendor.rules_backend(target, "gdn_chunk", lambda _s, cfg: GdnChunkRule(cfg=cfg))
        return build_gdn_chunk_harness(
            dev, target, make_be=make_be, probe_fp16_with_bf16=probe_fp16_with_bf16
        )

    return register_stage(
        StageDefinition[tuple[str, int, int], GdnChunkConfig](
            stage_id="recurrent.gdn_chunk",
            backends=vendor.backends,
            description=description,
            tuning=vendor.tuning,
            rules_field="gdn_chunk",
            shapes=shapes,
            space=space,
            spill_key=lambda s, cfg: (s[0], s[1], s[2], cfg),
            prod_cfg=lambda arch, s: match_gdn_chunk_config(
                arch.gdn_chunk.rules, dtype=s[0], block_k=s[1], d_v=s[2]
            ),
            build_rules=lambda report: build_gdn_chunk_rules(report, dtype_order=dtype_order),
            candidate_rule=lambda s, cfg: GdnChunkRule(
                dtype=s[0], max_block_k=s[1], max_d_v=s[2], cfg=cfg
            ),
            prepare=_prepare,
            coarse_anchor_only=False,
        )
    )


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
    "register_conv1d_stage",
    "register_gdn_chunk_stage",
    "run_conv1d_fixture",
    "run_gdn_fixture",
]
