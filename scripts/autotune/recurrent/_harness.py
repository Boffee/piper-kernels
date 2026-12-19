"""Shared GPU workload harnesses, fixtures, spill probes, and rule builders for recurrent ops."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import Norm
from piper_kernels.ops._recurrent._tuning import (
    Conv1dConfig,
    Conv1dRule,
    GdnChunkConfig,
    GdnChunkRule,
    GdnRecurrentConfig,
    GdnRecurrentRule,
    match_conv1d_config,
    match_gdn_chunk_config,
    match_gdn_recurrent_config,
)
from piper_kernels.ops._recurrent.contracts import RecurrentBackend
from piper_kernels.ops._recurrent.dispatch import launch_causal_conv1d, launch_gated_delta_net
from piper_kernels.ops._recurrent.kernels import (
    gdn_chunk_output_kernel,
    gdn_chunk_state_scan_kernel,
    gdn_chunk_wy_kernel,
    gdn_recurrent_kernel,
)

from ..engine import (
    CandidateFamily,
    Guard,
    Refine,
    SpaceEntry,
    StageDefinition,
    StageHarness,
    StageReport,
    VendorPlugin,
    all_launched_spills,
    bound_sort_key,
    collapse_runs,
    compress_rules,
    is_benchmarking,
    prune_identical_tiers,
    prune_subsumed_rules,
    register_stage,
    unaligned_spills,
)

CONV1D_SHAPES: tuple[int, ...] = (256, 1024)

type GdnRecurrentShape = tuple[int, int, bool, int | None, int | None]
type GdnChunkShape = tuple[str, int, int, int | None]

GDN_RECURRENT_SPACE: tuple[SpaceEntry[GdnRecurrentConfig], ...] = (
    CandidateFamily(
        GdnRecurrentConfig,
        name="GdnRecurrentConfig[split_v_norm]",
        when=Guard(
            "has_rms_norm split-V tiling (block_v < d_v) with optional wait-free split-V norm",
            lambda _t, s: s[2] is True,
        ),
        axes={
            "block_v": lambda _t, s: tuple(bv for bv in (16, 32, 64) if bv < s[1]),
            "num_warps": (2, 4, 8),
            "fuse_norm_split_v": (False, True),
        },
    ),
    CandidateFamily(
        GdnRecurrentConfig,
        name="GdnRecurrentConfig[inline_norm]",
        when=Guard(
            "has_rms_norm full-head inline RMSNorm (block_v == d_v) for block_k <= 128",
            lambda _t, s: s[2] is True and s[0] <= 128 and s[1] in (32, 64, 128),
        ),
        axes={
            "block_v": lambda _t, s: (s[1],),
            "num_warps": lambda _t, s: (2, 4, 8) if s[1] <= 64 else (4, 8, 16),
            "fuse_norm_split_v": False,
        },
    ),
    CandidateFamily(
        GdnRecurrentConfig,
        name="GdnRecurrentConfig[no_norm]",
        when=Guard(
            "no output RMSNorm uses split-V tiling without split-V norm barrier",
            lambda _t, s: s[2] is False,
        ),
        axes={
            "block_v": (16, 32, 64),
            "num_warps": (2, 4, 8),
            "fuse_norm_split_v": False,
        },
    ),
)

GDN_CHUNK_FP32_FAMILY: CandidateFamily[GdnChunkConfig] = CandidateFamily(
    GdnChunkConfig,
    name="GdnChunkConfig[fp32]",
    when=Guard(
        "FP32 chunked prefill uses single-stage FP32-safe scan/output tiles",
        lambda _t, s: s[0] == "float32",
    ),
    axes={
        "prep_block_t": (8, 16),
        "tril_warps": 2,
        "wy_block_d": 64,
        "wy_warps": (4, 8),
        "scan_block_v": (16, 32),
        "scan_warps": Refine((4, 8), coarse=8),
        "scan_stages": 1,
        "out_pre_decay_q": False,
        "out_block_k": (32, 64),
        "out_block_v": (32, 64),
        "out_warps": Refine((4, 8), coarse=8),
        "out_stages": 1,
    },
)

_DTYPE_BY_KEY: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def resolve_max_seq_len(max_seq_len: int | None, *, fallback: int = 4) -> int:
    """Resolve an optional ``max_seq_len`` rule bound into a concrete benchmark ``seq_len``."""
    return max_seq_len if max_seq_len is not None else fallback


def resolve_max_n_h(max_n_h: int | None, *, fallback: int = 3) -> int:
    """Resolve an optional ``max_n_h`` rule bound into a concrete benchmark ``n_h``."""
    return max_n_h if max_n_h is not None else fallback


def default_gdn_recurrent_workloads(shape: GdnRecurrentShape) -> tuple[GdnWorkloadSpec, ...]:
    """Return stateful single- and multi-batch decode workloads for one recurrent GDN shape."""
    block_k, d_v, has_rms_norm, max_seq_len, max_n_h = shape
    seq_len = resolve_max_seq_len(max_seq_len)
    n_h = resolve_max_n_h(max_n_h)
    h_k, h_v = (16, 32) if d_v >= 128 else (8, 24)
    single = GdnWorkloadSpec(
        batch=1,
        seq_len=seq_len,
        h_k=h_k,
        h_v=h_v,
        d_k=block_k,
        d_v=d_v,
        n_h=n_h,
        has_state=True,
        commit=True,
        has_rms_norm=has_rms_norm,
        has_conv=True,
    )
    return (single, replace(single, batch=8 if seq_len == 1 else 4))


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
    has_state: bool = False
    commit: bool = False
    has_rms_norm: bool = False
    has_conv: bool = False
    has_pending: bool = False
    update_pending: bool = False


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
    update_pending: bool = False
    conv_weight: torch.Tensor | None = None
    conv_bias: torch.Tensor | None = None
    conv_state: torch.Tensor | None = None
    conv_state_pos: torch.Tensor | None = None
    conv_state_snapshot: torch.Tensor | None = None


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
    """Allocate 4-D/3-D (``n_h == 1``) or 5-D/4-D (``n_h > 1``) key, value, and beta tensors."""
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
    query = (torch.randn((spec.batch, spec.seq_len, spec.h_k, spec.d_k), generator=gen) * 0.25).to(
        device=dev, dtype=dtype
    )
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
    g = (torch.randn((spec.batch, spec.seq_len, spec.h_v), generator=gen) * 0.25).to(
        device=dev, dtype=torch.float32
    )
    a_log = (-1.0 + 0.1 * torch.randn((spec.h_v,), generator=gen)).to(
        device=dev, dtype=torch.float32
    )
    dt_bias = (0.1 * torch.randn((spec.h_v,), generator=gen)).to(device=dev, dtype=torch.float32)
    state = (
        (torch.randn((spec.batch, spec.h_v, spec.d_k, spec.d_v), generator=gen) * 0.1).to(
            device=dev, dtype=torch.float32
        )
        if spec.has_state
        else None
    )
    norm = (
        Norm.rms(
            (0.5 + torch.rand((spec.d_v,), generator=gen)).to(device=dev, dtype=dtype),
            eps=1e-6,
            gate=(
                torch.randn((spec.batch, spec.seq_len, spec.h_v, spec.d_v), generator=gen) * 0.25
            ).to(device=dev, dtype=dtype),
        )
        if spec.has_rms_norm
        else None
    )
    if spec.has_conv:
        conv_c = (
            spec.h_k * spec.d_k + spec.h_k * spec.n_h * spec.d_k + spec.h_v * spec.n_h * spec.d_v
        )
        ring_size = 8
        conv_weight = (torch.randn((conv_c, 4), generator=gen) * 0.25).to(device=dev, dtype=dtype)
        conv_bias = (torch.randn((conv_c,), generator=gen) * 0.05).to(device=dev, dtype=dtype)
        conv_state = (torch.randn((spec.batch, ring_size, conv_c), generator=gen) * 0.25).to(
            device=dev, dtype=dtype
        )
        conv_state_pos = torch.full((spec.batch,), 3, dtype=torch.int32).to(dev)
        conv_state_snapshot = conv_state.clone() if (spec.commit or spec.update_pending) else None
    else:
        conv_weight = conv_bias = conv_state = conv_state_pos = conv_state_snapshot = None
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
        state_snapshot=state.clone() if (state is not None and spec.commit) else None,
        state_indices=state_indices,
        pending_key=pending_key,
        pending_value=pending_value,
        pending_g=pending_g,
        pending_beta=pending_beta,
        pending_len=pending_len,
        update_pending=spec.update_pending,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        conv_state_snapshot=conv_state_snapshot,
    )


def run_gdn_fixture(fix: GdnFixture, backend: RecurrentBackend) -> torch.Tensor:
    """Execute ``launch_gated_delta_net`` on ``fix`` using ``backend``."""
    if not is_benchmarking():
        if fix.commit and fix.state is not None and fix.state_snapshot is not None:
            fix.state.copy_(fix.state_snapshot)
        if (
            (fix.commit or fix.update_pending)
            and fix.conv_state is not None
            and fix.conv_state_snapshot is not None
        ):
            fix.conv_state.copy_(fix.conv_state_snapshot)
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


def make_gdn_recurrent_spill_specs(
    shapes: Sequence[GdnRecurrentShape],
) -> Callable[[GdnRecurrentShape], tuple[GdnWorkloadSpec, ...]]:
    """Build a spill-probe spec factory covering commit, pending-replay, and ``n_h=1``/``3``."""
    nh1_siblings = frozenset((bk, dv, norm, sl) for bk, dv, norm, sl, nh in shapes if nh == 1)

    def _specs(shape: GdnRecurrentShape) -> tuple[GdnWorkloadSpec, ...]:
        block_k, d_v, has_rms_norm, max_seq_len, max_n_h = shape
        seq_len = resolve_max_seq_len(max_seq_len)
        n_h_values = (
            (1,)
            if max_n_h == 1
            else ((3,) if (block_k, d_v, has_rms_norm, max_seq_len) in nh1_siblings else (3, 1))
        )
        specs: list[GdnWorkloadSpec] = []
        for n_h in n_h_values:
            base = GdnWorkloadSpec(
                batch=1,
                seq_len=seq_len,
                h_k=8,
                h_v=24,
                d_k=block_k,
                d_v=d_v,
                n_h=n_h,
                has_state=True,
                commit=True,
                has_rms_norm=has_rms_norm,
                has_conv=True,
            )
            specs.append(base)
            if max_seq_len is None:
                specs.append(replace(base, commit=False, has_pending=True, update_pending=True))
            else:
                specs.append(replace(base, has_pending=True, has_conv=False))
        return tuple(specs)

    return _specs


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


def build_gdn_recurrent_rules(
    report: StageReport[GdnRecurrentShape, GdnRecurrentConfig],
) -> tuple[GdnRecurrentRule, ...]:
    """Compress recurrent shape winners into minimal lossless ``GdnRecurrentRule`` rows."""
    by_bk: dict[
        int,
        dict[bool, dict[int, dict[int | None, list[tuple[int | None, GdnRecurrentConfig]]]]],
    ] = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for res in report.results:
        block_k, d_v, has_rms_norm, max_seq_len, max_n_h = res.shape
        by_bk[block_k][has_rms_norm][d_v][max_seq_len].append((max_n_h, res.winner))

    ordered_bks = sorted(by_bk)
    rules: list[GdnRecurrentRule] = []
    for bk_idx, block_k in enumerate(ordered_bks):
        rule_bk = None if bk_idx == len(ordered_bks) - 1 else block_k
        norm_map = by_bk[block_k]
        has_fallback = False in norm_map
        for has_norm in (True, False):
            if has_norm not in norm_map:
                continue
            rule_norm: bool | None = True if (has_norm and has_fallback) else None
            dv_map = norm_map[has_norm]
            dv_rows: dict[
                int | None, tuple[tuple[int | None, int | None, GdnRecurrentConfig], ...]
            ] = {}
            for d_v, sl_map in dv_map.items():
                sl_runs = {sl: tuple(collapse_runs(entries)) for sl, entries in sl_map.items()}
                kept_sls = prune_identical_tiers(sl_runs)
                rows: list[tuple[int | None, int | None, GdnRecurrentConfig]] = []
                for sl_idx, sl_key in enumerate(kept_sls):
                    rule_sl = None if sl_idx == len(kept_sls) - 1 else sl_key
                    for nh_bound, cfg in sl_runs[sl_key]:
                        rows.append((rule_sl, nh_bound, cfg))
                dv_rows[d_v] = tuple(rows)
            kept_dvs = prune_identical_tiers(dv_rows)
            for dv_idx, dv_key in enumerate(kept_dvs):
                assert dv_key is not None
                # Keep finite max_d_v on has_rms_norm=True buckets when a fallback bucket exists so
                # oversized d_v (e.g. d_v=160) falls through safely to split-V tiling.
                rule_dv = None if (dv_idx == len(kept_dvs) - 1 and rule_norm is None) else dv_key
                for rule_sl, nh_bound, cfg in dv_rows[dv_key]:
                    rules.append(
                        GdnRecurrentRule(
                            max_block_k=rule_bk,
                            max_d_v=rule_dv,
                            has_rms_norm=rule_norm,
                            max_seq_len=rule_sl,
                            max_n_h=nh_bound,
                            cfg=cfg,
                        )
                    )

    return tuple(
        prune_subsumed_rules(
            rules,
            exact=lambda r: r.has_rms_norm,
            bounds=lambda r: (r.max_block_k, r.max_d_v, r.max_seq_len, r.max_n_h),
            cfg=lambda r: r.cfg,
        )
    )


def build_gdn_chunk_rules(
    report: StageReport[GdnChunkShape, GdnChunkConfig],
    *,
    dtype_order: Sequence[str],
) -> tuple[GdnChunkRule, ...]:
    """Build lossless ``GdnChunkRule`` rows with the final dtype emitted as ``dtype=None``."""
    by_dtype: dict[
        str,
        dict[int, dict[int, list[tuple[int | None, GdnChunkConfig]]]],
    ] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for res in report.results:
        dtype_key, block_k, d_v, max_n_h = res.shape
        by_dtype[dtype_key][block_k][d_v].append((max_n_h, res.winner))

    active_dtypes = [dt for dt in dtype_order if dt in by_dtype]
    rules: list[GdnChunkRule] = []
    for dt_idx, dtype_key in enumerate(active_dtypes):
        rule_dtype = None if dt_idx == len(active_dtypes) - 1 else dtype_key
        bk_map = by_dtype[dtype_key]
        ordered_bks = sorted(bk_map)
        for bk_idx, block_k in enumerate(ordered_bks):
            rule_bk = None if bk_idx == len(ordered_bks) - 1 else block_k
            dv_runs: dict[int | None, tuple[tuple[int | None, GdnChunkConfig], ...]] = {
                d_v: tuple(collapse_runs(entries)) for d_v, entries in bk_map[block_k].items()
            }
            kept_dvs = prune_identical_tiers(dv_runs)
            for dv_idx, dv_key in enumerate(kept_dvs):
                rule_dv = None if dv_idx == len(kept_dvs) - 1 else dv_key
                for nh_bound, cfg in dv_runs[dv_key]:
                    rules.append(
                        GdnChunkRule(
                            dtype=rule_dtype,
                            max_block_k=rule_bk,
                            max_d_v=rule_dv,
                            max_n_h=nh_bound,
                            cfg=cfg,
                        )
                    )

    return tuple(
        prune_subsumed_rules(
            rules,
            exact=lambda r: r.dtype,
            bounds=lambda r: (r.max_block_k, r.max_d_v, r.max_n_h),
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
        return all_launched_spills(
            target,
            [
                partial(run_conv1d_fixture, step_fix, be),
                partial(run_conv1d_fixture, prefill_fix, be),
            ],
        )

    def _run(fix: Conv1dFixture, channels: int, cfg: Conv1dConfig) -> torch.Tensor:
        return run_conv1d_fixture(fix, make_be(channels, cfg))

    def runners(channels: int) -> list[Callable[[Conv1dConfig], torch.Tensor]]:
        step_fix, prefill_fix = _fixtures(channels)
        return [partial(_run, step_fix, channels), partial(_run, prefill_fix, channels)]

    return StageHarness(runners=runners, spills=spills)


def _gdn_recurrent_unaligned_variants(
    shape: GdnRecurrentShape,
    cfg: GdnRecurrentConfig,
) -> tuple[tuple[dict[str, str], dict[str, object]], ...]:
    """Return unaligned/i64 AST variants mirroring Triton's ``equal_to_1`` specialization."""
    _, d_v, has_rms_norm, max_seq_len, max_n_h = shape
    # Rules scoped to max_seq_len == 1 only run with seq_len == 1, which Triton always
    # specializes via equal_to_1; only multi-step (max_seq_len is None) rules see seq_len: i32.
    paged_sig: dict[str, str] = (
        {"seq_len": "i32", "state_idx_ptr": "*i32"}
        if max_seq_len is None
        else {"state_idx_ptr": "*i32"}
    )
    variants: list[tuple[dict[str, str], dict[str, object]]] = [
        ({}, {}),
        (paged_sig, {"has_state_indices": True}),
    ]
    if has_rms_norm:
        variants.append((paged_sig, {"has_state_indices": True, "use_qk_l2norm": False}))
    if max_n_h is None:
        extra_const: dict[str, object] = {"has_decay_lower_bound": True}
        if has_rms_norm and (cfg.block_v >= d_v or cfg.fuse_norm_split_v):
            extra_const["norm_before_gate"] = False
        variants.append(({}, extra_const))
    return tuple(variants)


def build_gdn_recurrent_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    workloads_for_shape: Callable[[GdnRecurrentShape], Sequence[GdnWorkloadSpec]],
    spill_specs_for_shape: Callable[[GdnRecurrentShape], Sequence[GdnWorkloadSpec]],
    make_be: Callable[[GdnRecurrentShape, GdnRecurrentConfig], RecurrentBackend],
    seed_base: int,
) -> StageHarness[GdnRecurrentShape, GdnRecurrentConfig]:
    """Build a Model C harness for recurrent GDN decode with unaligned CUDA/HIP spill probes."""

    @cache
    def _spill_fixture(spec: GdnWorkloadSpec) -> GdnFixture:
        return make_gdn_fixture(
            dev,
            spec,
            seed=(
                seed_base
                + 500
                + spec.batch
                + spec.seq_len
                + spec.d_k
                + spec.d_v
                + spec.n_h * 13
                + int(spec.has_rms_norm) * 7
                + int(spec.has_conv) * 31
                + int(spec.has_pending) * 53
                + int(spec.update_pending) * 71
            ),
        )

    def spills(shape: GdnRecurrentShape, cfg: GdnRecurrentConfig) -> int:
        be = make_be(shape, cfg)
        specs = spill_specs_for_shape(shape)
        probes = [partial(run_gdn_fixture, _spill_fixture(spec), be) for spec in specs]
        max_seq_len = shape[3]
        # Match tests/recurrent/test_compile.py: specialized M=1 conv+norm decode enforces 0 AMDGPU
        # SGPR spills even with unaligned i32 strides (contiguous and paged), while unaligned i64 /
        # multi-step / pending replay enforces 0 VGPR/scratch spills across both CUDA and HIP.
        runtime_spills = all_launched_spills(
            target, probes, include_amd_sgpr=target.is_amd_hip and max_seq_len == 1
        )
        variants = _gdn_recurrent_unaligned_variants(shape, cfg)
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
        if target.is_amd_hip and max_seq_len == 1:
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
                    if not spec.has_pending
                ),
                default=0,
            )
            unaligned = max(unaligned, m1_sgpr)
        return max(runtime_spills, unaligned)

    def _run(fix: GdnFixture, shape: GdnRecurrentShape, cfg: GdnRecurrentConfig) -> torch.Tensor:
        return run_gdn_fixture(fix, make_be(shape, cfg))

    def runners(shape: GdnRecurrentShape) -> list[Callable[[GdnRecurrentConfig], torch.Tensor]]:
        return [
            partial(
                _run,
                make_gdn_fixture(
                    dev,
                    spec,
                    seed=seed_base + idx * 17 + spec.d_k + spec.d_v + spec.seq_len + spec.n_h * 5,
                ),
                shape,
            )
            for idx, spec in enumerate(workloads_for_shape(shape))
        ]

    return StageHarness(runners=runners, spills=spills, check=gdn_parity_check)


def build_gdn_chunk_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[GdnChunkShape, GdnChunkConfig], RecurrentBackend],
    probe_fp16_with_bf16: bool = False,
) -> StageHarness[GdnChunkShape, GdnChunkConfig]:
    """Build a Model C harness covering all 6 chunked GDN prefill kernels."""

    @cache
    def _spill_fixture(dtype_key: str, block_k: int, d_v: int, n_h: int) -> GdnFixture:
        return make_gdn_fixture(
            dev,
            GdnWorkloadSpec(
                batch=2,
                seq_len=128,
                h_k=4,
                h_v=16,
                d_k=block_k,
                d_v=d_v,
                n_h=n_h,
                dtype_key=dtype_key,
                has_state=True,
                commit=True,
                has_rms_norm=True,
            ),
            seed=900 + block_k + d_v + n_h * 19 + len(dtype_key),
        )

    def spills(shape: GdnChunkShape, cfg: GdnChunkConfig) -> int | None:
        dtype_key, block_k, d_v, max_n_h = shape
        # FP32 64x64 TF32/IEEE chunked matmuls unconditionally spill on CUDA regardless of
        # GdnChunkConfig; enforce zero spills strictly on 16-bit LLM inference dtypes.
        if dtype_key == "float32" and target.is_nvidia_cuda:
            return None
        be = make_be(shape, cfg)
        n_h = resolve_max_n_h(max_n_h)
        probe_dtypes = (
            ("bfloat16", "float16")
            if (probe_fp16_with_bf16 and dtype_key == "bfloat16")
            else (dtype_key,)
        )
        probes = [
            partial(run_gdn_fixture, _spill_fixture(dt, block_k, d_v, n_h), be)
            for dt in probe_dtypes
        ]
        runtime_spills = all_launched_spills(target, probes)
        if target.is_nvidia_cuda:
            out_variants: list[tuple[dict[str, str], dict[str, object]]] = [({}, {})]
            if cfg.out_block_v >= d_v:
                out_variants.append(
                    (
                        {"o_ptr": "*fp32"},
                        {"fuse_norm": False, "has_norm_weight": False, "has_norm_gate": False},
                    )
                )
            if max_n_h is None:
                out_variants.append(
                    ({}, {"has_decay_lower_bound": True, "norm_before_gate": False})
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
                        variants=tuple(out_variants),
                    ),
                )
                for probe in probes
            )
            return max(runtime_spills, cuda_unaligned)
        return runtime_spills

    def _run(fix: GdnFixture, shape: GdnChunkShape, cfg: GdnChunkConfig) -> torch.Tensor:
        return run_gdn_fixture(fix, make_be(shape, cfg))

    def runners(shape: GdnChunkShape) -> list[Callable[[GdnChunkConfig], torch.Tensor]]:
        dtype_key, block_k, d_v, max_n_h = shape
        n_h = resolve_max_n_h(max_n_h)
        fix = make_gdn_fixture(
            dev,
            GdnWorkloadSpec(
                batch=2,
                seq_len=512,
                h_k=8,
                h_v=24,
                d_k=block_k,
                d_v=d_v,
                n_h=n_h,
                dtype_key=dtype_key,
                has_state=True,
                commit=True,
                has_rms_norm=True,
            ),
            seed=700 + block_k + d_v + n_h * 11 + len(dtype_key),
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


def register_gdn_recurrent_stage[ArchT, BackendT: RecurrentBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    shapes: Sequence[GdnRecurrentShape],
    seed_base: int,
    workloads_for_shape: Callable[
        [GdnRecurrentShape], Sequence[GdnWorkloadSpec]
    ] = default_gdn_recurrent_workloads,
    space: tuple[SpaceEntry[GdnRecurrentConfig], ...] = GDN_RECURRENT_SPACE,
    spill_specs_for_shape: Callable[[GdnRecurrentShape], Sequence[GdnWorkloadSpec]] | None = None,
    use_cuda_graph: bool = True,
) -> StageDefinition[GdnRecurrentShape, GdnRecurrentConfig]:
    """Register the shared ``recurrent.gdn_recurrent`` stage for one vendor backend."""
    resolved_spill_specs = (
        make_gdn_recurrent_spill_specs(shapes)
        if spill_specs_for_shape is None
        else spill_specs_for_shape
    )

    def _prepare(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[GdnRecurrentShape, GdnRecurrentConfig]:
        make_be = vendor.rules_backend(
            target, "gdn_recurrent", lambda _s, cfg: GdnRecurrentRule(cfg=cfg)
        )
        return build_gdn_recurrent_harness(
            dev,
            target,
            workloads_for_shape=workloads_for_shape,
            spill_specs_for_shape=resolved_spill_specs,
            make_be=make_be,
            seed_base=seed_base,
        )

    return register_stage(
        StageDefinition[GdnRecurrentShape, GdnRecurrentConfig](
            stage_id="recurrent.gdn_recurrent",
            backends=vendor.backends,
            description=description,
            tuning=vendor.tuning,
            rules_field="gdn_recurrent",
            shapes=shapes,
            space=space,
            spill_key=lambda s, cfg: (s[0], s[1], s[2], s[3] is None, s[4] is None, cfg),
            prod_cfg=lambda arch, s: match_gdn_recurrent_config(
                arch.gdn_recurrent.rules,
                block_k=s[0],
                d_v=s[1],
                has_rms_norm=s[2],
                seq_len=resolve_max_seq_len(s[3]),
                n_h=resolve_max_n_h(s[4]),
            ),
            build_rules=build_gdn_recurrent_rules,
            candidate_rule=lambda s, cfg: GdnRecurrentRule(
                max_block_k=s[0],
                max_d_v=s[1],
                has_rms_norm=s[2],
                max_seq_len=s[3],
                max_n_h=s[4],
                cfg=cfg,
            ),
            prepare=_prepare,
            coarse_anchor_only=False,
            use_cuda_graph=use_cuda_graph,
        )
    )


def register_gdn_chunk_stage[ArchT, BackendT: RecurrentBackend](
    vendor: VendorPlugin[ArchT, BackendT],
    *,
    description: str,
    shapes: Sequence[GdnChunkShape],
    dtype_order: Sequence[str],
    space: tuple[SpaceEntry[GdnChunkConfig], ...],
    probe_fp16_with_bf16: bool = False,
) -> StageDefinition[GdnChunkShape, GdnChunkConfig]:
    """Register the shared ``recurrent.gdn_chunk`` stage for one vendor backend."""

    def _prepare(
        dev: torch.device, target: AcceleratorTarget
    ) -> StageHarness[GdnChunkShape, GdnChunkConfig]:
        make_be = vendor.rules_backend(target, "gdn_chunk", lambda _s, cfg: GdnChunkRule(cfg=cfg))
        return build_gdn_chunk_harness(
            dev, target, make_be=make_be, probe_fp16_with_bf16=probe_fp16_with_bf16
        )

    return register_stage(
        StageDefinition[GdnChunkShape, GdnChunkConfig](
            stage_id="recurrent.gdn_chunk",
            backends=vendor.backends,
            description=description,
            tuning=vendor.tuning,
            rules_field="gdn_chunk",
            shapes=shapes,
            space=space,
            spill_key=lambda s, cfg: (s[0], s[1], s[2], s[3] is None, cfg),
            prod_cfg=lambda arch, s: match_gdn_chunk_config(
                arch.gdn_chunk.rules,
                dtype=s[0],
                block_k=s[1],
                d_v=s[2],
                n_h=resolve_max_n_h(s[3]),
            ),
            build_rules=lambda report: build_gdn_chunk_rules(report, dtype_order=dtype_order),
            candidate_rule=lambda s, cfg: GdnChunkRule(
                dtype=s[0], max_block_k=s[1], max_d_v=s[2], max_n_h=s[3], cfg=cfg
            ),
            prepare=_prepare,
            coarse_anchor_only=False,
        )
    )


__all__ = [
    "CONV1D_SHAPES",
    "GDN_CHUNK_FP32_FAMILY",
    "GDN_RECURRENT_SPACE",
    "Conv1dFixture",
    "GdnChunkShape",
    "GdnFixture",
    "GdnRecurrentShape",
    "GdnWorkloadSpec",
    "bound_sort_key",
    "build_conv1d_harness",
    "build_conv1d_rules",
    "build_gdn_chunk_harness",
    "build_gdn_chunk_rules",
    "build_gdn_recurrent_harness",
    "build_gdn_recurrent_rules",
    "default_gdn_recurrent_workloads",
    "gdn_parity_check",
    "make_conv1d_fixture",
    "make_gdn_fixture",
    "make_gdn_recurrent_spill_specs",
    "register_conv1d_stage",
    "register_gdn_chunk_stage",
    "register_gdn_recurrent_stage",
    "resolve_max_n_h",
    "resolve_max_seq_len",
    "run_conv1d_fixture",
    "run_gdn_fixture",
]
