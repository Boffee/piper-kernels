"""Shared GPU workload harnesses, reference parity checks, and spill probes for Piper Attention."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import BlockConfig, TileConfig, TraitValue
from piper_kernels.attention._piper._budget import (
    _normalize_head_keep_ratios,
    _resolve_route_layout,
    _ResolvedRouteLayout,
)
from piper_kernels.attention._piper._routing import (
    packed_routes_from_sequences,
    routing_scores,
)
from piper_kernels.attention._piper.contracts import (
    MINMAX_ROUTING,
    AttentionInputs,
    DenseLaunchInputs,
    PreparedContextOperands,
    PreparedQueryOperands,
    QKPrepInputs,
    SparsePiperBackend,
    WindowMode,
)
from piper_kernels.attention._piper.reference import (
    reference_piper_attention,
    reference_sparse_piper_attention,
)

from .._v2 import make_wave_calibrator
from ..engine import StageHarness, all_launched_spills

_BLOCK_ROWS = 64
_REF_PARITY_MAX_SEQ = 512
_MINMAX_CALIB_QUERY_BLOCKS = 256
_MINMAX_CALIB_KEY_BLOCKS = 128
_MINMAX_CALIB_HEADS = 4
_MINMAX_CALIB_KV_HEADS = 1
_MINMAX_SPILL_UNALIGNED_BLOCKS = 157


@dataclass(frozen=True, slots=True)
class MinmaxScoreFixture:
    """Deterministic FP32 D128 min/max summary tensors for score-kernel benchmarking."""

    query_summary: torch.Tensor
    key_primary: torch.Tensor
    key_aux: torch.Tensor
    score_scale: float | None = None


@dataclass(frozen=True, slots=True)
class AttentionWorkloadSpec:
    """Declarative shape and routing/window spec for one Unified-K64 Piper Attention benchmark."""

    batch: int
    heads: int
    kv_heads: int
    seq: int
    head_dim: int
    keep_ratio: float
    routing_mode: int = MINMAX_ROUTING
    has_coarse_residual: bool = False
    dense_query_suffix_blocks: int = 0
    window_mode: WindowMode | None = None
    return_lse: bool = False

    def attention_inputs(self) -> AttentionInputs:
        """Return the exact planner ``AttentionInputs`` exercised by this workload."""
        return AttentionInputs(head_dim=self.head_dim)


@dataclass(frozen=True, slots=True)
class AttentionFixture:
    """Deterministic BF16 Q/K/V tensors and resolved route layout on target device."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    layout: _ResolvedRouteLayout
    sparse_key_blocks: int
    sparse_query_blocks: int | None
    scale: float
    routing_mode: int
    keep_ratios: tuple[float, ...]
    window_mode: WindowMode | None = None
    return_lse: bool = False


@dataclass(frozen=True, slots=True)
class PreparedAttentionFixture:
    """Pre-quantized Q/K/V operands, routes/window, and reusable output for pure-kernel timing."""

    spec: AttentionWorkloadSpec
    context: PreparedContextOperands
    query: PreparedQueryOperands
    output_bshd: torch.Tensor
    coarse_output: torch.Tensor | None
    coarse_gate: torch.Tensor | None
    attention_inputs: AttentionInputs
    dense: DenseLaunchInputs | None = None
    raw_fixture: AttentionFixture | None = None


@dataclass(frozen=True, slots=True)
class PrepWorkloadFixture:
    """Deterministic BHSD BF16 tensors and optional QK transform for prep benchmarking."""

    query_bhsd: torch.Tensor
    key_bhsd: torch.Tensor
    sparse_key_blocks: int
    scale: float
    emit_summaries: bool = True
    mean_pool_summary: bool = False
    query_transform: QKPrepInputs | None = None
    key_transform: QKPrepInputs | None = None
    block_lengths: torch.Tensor | None = None
    check_key: bool = False


def make_minmax_score_fixture(
    dev: torch.device,
    *,
    batch: int = 1,
    query_blocks: int = _MINMAX_CALIB_QUERY_BLOCKS,
    key_blocks: int = _MINMAX_CALIB_KEY_BLOCKS,
    heads: int = _MINMAX_CALIB_HEADS,
    kv_heads: int = _MINMAX_CALIB_KV_HEADS,
    head_dim: int = 128,
    seed: int = 100,
) -> MinmaxScoreFixture:
    """Allocate deterministic FP32 D128/D256 min/max block summaries on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed + query_blocks + head_dim)
    query_summary = torch.randn(
        (batch, heads, query_blocks, head_dim), generator=gen, dtype=torch.float32
    ).to(dev)
    key_primary = torch.randn(
        (batch, kv_heads, key_blocks, head_dim), generator=gen, dtype=torch.float32
    ).to(dev)
    key_aux = torch.randn(
        (batch, kv_heads, key_blocks, head_dim), generator=gen, dtype=torch.float32
    ).to(dev)
    return MinmaxScoreFixture(
        query_summary=query_summary,
        key_primary=key_primary,
        key_aux=key_aux,
        score_scale=float(head_dim) ** -0.5,
    )


def run_minmax_score_fixture(
    fix: MinmaxScoreFixture,
    backend: SparsePiperBackend,
) -> torch.Tensor:
    """Run min/max routing-score contraction through ``backend``."""
    return routing_scores(
        fix.query_summary,
        fix.key_primary,
        fix.key_aux,
        MINMAX_ROUTING,
        score_scale=fix.score_scale,
        backend=backend,
    )


def minmax_score_parity(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Verify FP32 IEEE score parity across tile configurations."""
    return (
        out.dtype == ref.dtype
        and out.shape == ref.shape
        and bool(torch.isfinite(out).all())
        and bool(torch.allclose(out, ref, atol=1e-5, rtol=1e-5))
    )


def make_attention_fixture(
    dev: torch.device,
    spec: AttentionWorkloadSpec,
    *,
    seed: int = 200,
) -> AttentionFixture:
    """Allocate deterministic BF16 Q/K/V tensors and resolved route layout on target device."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    query = torch.randn(
        (spec.batch, spec.seq, spec.heads, spec.head_dim),
        generator=gen,
        dtype=torch.bfloat16,
    ).to(dev)
    key = torch.randn(
        (spec.batch, spec.seq, spec.kv_heads, spec.head_dim),
        generator=gen,
        dtype=torch.bfloat16,
    ).to(dev)
    value = torch.randn(
        (spec.batch, spec.seq, spec.kv_heads, spec.head_dim),
        generator=gen,
        dtype=torch.bfloat16,
    ).to(dev)
    sparse_key_blocks = spec.seq // _BLOCK_ROWS
    sparse_query_blocks = (
        sparse_key_blocks - spec.dense_query_suffix_blocks
        if spec.dense_query_suffix_blocks > 0
        else None
    )
    ratios = (spec.keep_ratio,) * spec.heads
    layout = _resolve_route_layout(_normalize_head_keep_ratios(ratios), sparse_key_blocks, dev)
    return AttentionFixture(
        query=query,
        key=key,
        value=value,
        layout=layout,
        sparse_key_blocks=sparse_key_blocks,
        sparse_query_blocks=sparse_query_blocks,
        scale=float(spec.head_dim) ** -0.5,
        routing_mode=spec.routing_mode,
        keep_ratios=ratios,
        window_mode=spec.window_mode,
        return_lse=spec.return_lse,
    )


def make_prepared_attention_fixture(
    dev: torch.device,
    spec: AttentionWorkloadSpec,
    *,
    base_backend: SparsePiperBackend,
    seed: int = 200,
) -> PreparedAttentionFixture:
    """Pre-prepare quantized Q/K/V, routes/window, and optional coarse residual outside timing."""
    raw_fix = make_attention_fixture(dev, spec, seed=seed)
    attn_inputs = spec.attention_inputs()
    query_blocks = (spec.seq + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    query_bhsd = raw_fix.query.transpose(1, 2)
    key_bhsd = raw_fix.key.transpose(1, 2)
    value_bhsd = raw_fix.value.transpose(1, 2)

    dense_inputs: DenseLaunchInputs | None = None
    if spec.window_mode is not None:
        operands = base_backend.prepare(
            query_bhsd,
            raw_fix.scale,
            sparse_key_blocks=0,
            combined_key=key_bhsd,
            combined_value=value_bhsd,
            emit_summaries=False,
        )
        prepared = operands.as_dense(backend=base_backend)
        lse_bhsd = (
            torch.empty((spec.batch, spec.heads, spec.seq), dtype=torch.float32, device=dev)
            if spec.return_lse
            else None
        )
        dense_inputs = DenseLaunchInputs(
            lse=lse_bhsd,
            window_mode=spec.window_mode,
            window_left=None,
            window_right=0 if spec.window_mode == "causal" else None,
        )
    else:
        operands = base_backend.prepare(
            query_bhsd,
            raw_fix.scale,
            sparse_key_blocks=raw_fix.sparse_key_blocks,
            combined_key=key_bhsd,
            combined_value=value_bhsd,
            sparse_query_blocks=raw_fix.sparse_query_blocks,
            emit_summaries=False,
        )
        routes_tensor = packed_routes_from_sequences(
            query_bhsd,
            key_bhsd[:, :, : raw_fix.sparse_key_blocks * _BLOCK_ROWS],
            raw_fix.layout,
            spec.routing_mode,
            None,
            validate=False,
            backend=base_backend,
        ).indices
        prepared = operands.with_routes(
            routes_tensor,
            raw_fix.layout.head_keep_blocks,
            raw_fix.layout.route_head_offsets,
        )

    coarse_output: torch.Tensor | None = None
    coarse_gate: torch.Tensor | None = None
    if spec.has_coarse_residual:
        gen = torch.Generator(device="cpu").manual_seed(seed + 77)
        coarse_output = torch.randn(
            (spec.batch, spec.heads, query_blocks, spec.head_dim),
            generator=gen,
            dtype=torch.float32,
        ).to(dev)
        coarse_gate = torch.randn(
            (spec.batch, spec.seq, spec.heads, spec.head_dim),
            generator=gen,
            dtype=torch.bfloat16,
        ).to(dev)

    return PreparedAttentionFixture(
        spec=spec,
        context=prepared.context,
        query=prepared.query,
        output_bshd=torch.empty_like(raw_fix.query),
        coarse_output=coarse_output,
        coarse_gate=coarse_gate,
        attention_inputs=attn_inputs,
        dense=dense_inputs,
        raw_fixture=(
            raw_fix if (spec.seq <= _REF_PARITY_MAX_SEQ and not spec.has_coarse_residual) else None
        ),
    )


def launch_prepared_attention_fixture(
    fix: PreparedAttentionFixture,
    backend: SparsePiperBackend,
    target: AcceleratorTarget,
) -> torch.Tensor:
    """Launch the unified Piper attention kernel directly into ``fix.output_bshd``."""
    backend.launch_attention(
        fix.context,
        fix.query,
        fix.output_bshd.transpose(1, 2),
        coarse_output=fix.coarse_output,
        coarse_gate=fix.coarse_gate,
        dense=fix.dense,
        target=target,
    )
    return fix.output_bshd


def make_prep_workload_fixture(  # noqa: PLR0913
    dev: torch.device,
    *,
    heads: int,
    kv_heads: int,
    seq: int,
    head_dim: int,
    seed: int,
    emit_summaries: bool = True,
    mean_pool_summary: bool = False,
    fused_qk: bool = False,
    partial_rope: bool = False,
    rope_dtype: torch.dtype = torch.bfloat16,
    padded: bool = False,
    check_key: bool = False,
) -> PrepWorkloadFixture:
    """Allocate deterministic sequence-major BHSD BF16 tensors and optional QK transforms."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    query_bhsd = (
        torch.randn((1, seq, heads, head_dim), generator=gen, dtype=torch.bfloat16)
        .to(dev)
        .transpose(1, 2)
    )
    key_bhsd = (
        torch.randn((1, seq, kv_heads, head_dim), generator=gen, dtype=torch.bfloat16)
        .to(dev)
        .transpose(1, 2)
    )
    q_transform: QKPrepInputs | None = None
    k_transform: QKPrepInputs | None = None
    if fused_qk:
        rotary_dim = (head_dim // 4) * 3 if partial_rope else head_dim
        q_nw = (torch.randn(head_dim, generator=gen, dtype=torch.float32) * 0.1 + 1.0).to(dev)
        k_nw = (torch.randn(head_dim, generator=gen, dtype=torch.float32) * 0.1 + 1.0).to(dev)
        angles = torch.randn((seq, rotary_dim), generator=gen, dtype=torch.float32) * 0.7
        cos = torch.cos(angles).to(device=dev, dtype=rope_dtype).contiguous()
        sin = torch.sin(angles).to(device=dev, dtype=rope_dtype).contiguous()
        q_transform = QKPrepInputs(norm_weight=q_nw, norm_eps=1e-6, cos=cos, sin=sin)
        k_transform = QKPrepInputs(norm_weight=k_nw, norm_eps=1e-6, cos=cos, sin=sin)
    block_lengths = (
        torch.full((seq // _BLOCK_ROWS,), _BLOCK_ROWS - 5, dtype=torch.int32, device=dev)
        if padded
        else None
    )
    return PrepWorkloadFixture(
        query_bhsd=query_bhsd,
        key_bhsd=key_bhsd,
        sparse_key_blocks=seq // _BLOCK_ROWS if emit_summaries else 0,
        scale=float(head_dim) ** -0.5,
        emit_summaries=emit_summaries,
        mean_pool_summary=mean_pool_summary,
        query_transform=q_transform,
        key_transform=k_transform,
        block_lengths=block_lengths,
        check_key=check_key,
    )


def run_prep_workload_fixture(
    fix: PrepWorkloadFixture,
    backend: SparsePiperBackend,
) -> torch.Tensor:
    """Execute Q and K preparation (plain or fused RMSNorm+RoPE, dense or sparse) on ``backend``."""
    q_ops = backend.prepare_query(
        fix.query_bhsd,
        fix.scale,
        block_lengths=fix.block_lengths,
        emit_summaries=fix.emit_summaries,
        mean_pool_summary=fix.mean_pool_summary,
        transform=fix.query_transform,
    )
    k_ops = backend.prepare_key(
        fix.key_bhsd,
        sparse_key_blocks=fix.sparse_key_blocks,
        block_lengths=fix.block_lengths,
        emit_summaries=fix.emit_summaries,
        mean_pool_summary=fix.mean_pool_summary,
        transform=fix.key_transform,
    )
    if fix.emit_summaries:
        if fix.check_key:
            assert k_ops.key_summary is not None
            return k_ops.key_summary
        assert q_ops.query_summary is not None
        return q_ops.query_summary
    return k_ops.key_scale if fix.check_key else q_ops.scale


def compute_reference_attention(fix: AttentionFixture) -> torch.Tensor:
    """Evaluate the portable PyTorch reference for ``fix``."""
    if fix.window_mode is not None:
        out = reference_piper_attention(
            fix.query,
            fix.key,
            fix.value,
            scale=fix.scale,
            is_causal=fix.window_mode == "causal",
        )
        assert isinstance(out, torch.Tensor)
        return out
    return reference_sparse_piper_attention(
        fix.query,
        fix.key,
        fix.value,
        sparse_key_blocks=fix.sparse_key_blocks,
        sparse_query_blocks=fix.sparse_query_blocks,
        scale=fix.scale,
        head_keep_ratios=fix.keep_ratios,
        routing="minmax" if fix.routing_mode == MINMAX_ROUTING else "mean",
    )


def attention_output_parity(ref: torch.Tensor, out: torch.Tensor) -> bool:
    """Verify shape, dtype, finiteness, and close numerical parity against ``ref``."""
    if out.dtype != ref.dtype or out.shape != ref.shape or not bool(torch.isfinite(out).all()):
        return False
    ref_f = ref.float()
    out_f = out.float()
    rel = (out_f - ref_f).norm() / ref_f.norm().clamp_min(1e-30)
    return bool(rel <= 0.02 and torch.allclose(out_f, ref_f, atol=5e-2, rtol=5e-2))


def _make_lazy_reference_checker[KeyT](
    raw_by_key: dict[KeyT, AttentionFixture],
    key_fn: Callable[[torch.Tensor], KeyT],
) -> Callable[[torch.Tensor, torch.Tensor], bool]:
    """Verify candidate parity against both production baseline and lazy PyTorch reference."""
    ref_cache: dict[KeyT, torch.Tensor] = {}

    def _check(prod_ref: torch.Tensor, cand_out: torch.Tensor) -> bool:
        if not attention_output_parity(prod_ref, cand_out):
            return False
        key = key_fn(cand_out)
        raw_fix = raw_by_key.get(key)
        if raw_fix is not None:
            ref_out = ref_cache.get(key)
            if ref_out is None:
                ref_out = compute_reference_attention(raw_fix)
                ref_cache[key] = ref_out
            if not attention_output_parity(ref_out, cand_out):
                return False
        return True

    return _check


def build_minmax_wave_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[TileConfig], SparsePiperBackend],
    seed_base: int = 100,
) -> StageHarness[tuple[int, int], TileConfig]:
    """Build an exact-wave 3-D harness for tuning ``minmax_score`` :class:`WaveSchedule`.

    Sizes ``batch = num_mps``, ``heads = 4``, ``query_blocks = 256``, ``key_blocks = 128``
    so every tile dividing ``128x64`` launches an exact multiple of ``16 * num_mps`` CTAs
    (eliminating wave-tail quantization distortion). Spill probes cover non-div16
    ``(157, 157)`` grids across both ``head_dim=128`` and ``head_dim=256``.
    """
    num_mps = max(1, device_multiprocessor_count(dev))
    sat_fix = make_minmax_score_fixture(
        dev,
        batch=num_mps,
        query_blocks=_MINMAX_CALIB_QUERY_BLOCKS,
        key_blocks=_MINMAX_CALIB_KEY_BLOCKS,
        heads=_MINMAX_CALIB_HEADS,
        kv_heads=_MINMAX_CALIB_KV_HEADS,
        head_dim=128,
        seed=seed_base,
    )
    spill_fixes = tuple(
        make_minmax_score_fixture(
            dev,
            batch=1,
            query_blocks=_MINMAX_SPILL_UNALIGNED_BLOCKS,
            key_blocks=_MINMAX_SPILL_UNALIGNED_BLOCKS,
            heads=_MINMAX_CALIB_HEADS,
            kv_heads=_MINMAX_CALIB_KV_HEADS,
            head_dim=head_dim,
            seed=seed_base + 500 + head_dim,
        )
        for head_dim in (128, 256)
    )

    def spills(_shape: tuple[int, int], cfg: TileConfig) -> int:
        be = make_be(cfg)
        probes: list[Callable[[], torch.Tensor]] = [
            (lambda _fix=fix, _be=be: run_minmax_score_fixture(_fix, _be)) for fix in spill_fixes
        ]
        return all_launched_spills(target, probes)

    def runners(_shape: tuple[int, int]) -> Callable[[TileConfig], torch.Tensor]:
        return lambda cfg: run_minmax_score_fixture(sat_fix, make_be(cfg))

    # Balanced exact 2-D tile factorization of num_mps with n_tiles >= m_tiles (K >= Q, matching
    # long-context sparse attention) keeps Q/K summaries L2-resident with realistic 2-D reuse.
    m_tiles = max((d for d in range(math.isqrt(num_mps), 0, -1) if num_mps % d == 0), default=1)
    n_tiles = max(1, num_mps // m_tiles)

    def _cal_probe(
        cfg: TileConfig, base_ctas: int, _split_k: int, _k: int | None
    ) -> tuple[Callable[[], object], int]:
        w_waves = max(1, base_ctas // num_mps)
        fix = make_minmax_score_fixture(
            dev,
            batch=w_waves,
            query_blocks=m_tiles * cfg.block_m,
            key_blocks=n_tiles * cfg.block_n,
            heads=1,
            kv_heads=1,
            head_dim=128,
            seed=seed_base + 700 + w_waves + cfg.block_m + cfg.block_n,
        )
        be = make_be(cfg)
        return (lambda _fix=fix, _be=be: run_minmax_score_fixture(_fix, _be)), 1

    return StageHarness(
        runners=runners,
        spills=spills,
        check=minmax_score_parity,
        calibrate=make_wave_calibrator(num_mps=num_mps, make_probe=_cal_probe),
    )


def build_attention_trait_harness[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    base_backend: SparsePiperBackend,
    workloads_for_head_dim: Callable[[int], Sequence[AttentionWorkloadSpec]],
    make_be: Callable[[tuple[TraitValue, ...], CfgT], SparsePiperBackend],
    seed_base: int = 200,
) -> StageHarness[tuple[TraitValue, ...], CfgT]:
    """Build a V2 TraitTable harness timing pre-prepared dense and sparse attention kernels."""
    raw_by_ptr: dict[int, AttentionFixture] = {}

    @cache
    def _fixture(spec: AttentionWorkloadSpec) -> PreparedAttentionFixture:
        return make_prepared_attention_fixture(
            dev,
            spec,
            base_backend=base_backend,
            seed=seed_base + spec.seq + spec.head_dim + int(spec.keep_ratio * 1000),
        )

    def spills(trait_key: tuple[TraitValue, ...], cfg: CfgT) -> int:
        head_dim = int(trait_key[0])
        be = make_be(trait_key, cfg)
        probes: list[Callable[[], object]] = [
            (lambda _fix=fix, _be=be: launch_prepared_attention_fixture(_fix, _be, target))
            for spec in workloads_for_head_dim(head_dim)
            for fix in (_fixture(spec),)
        ]
        return all_launched_spills(target, probes)

    def runners(trait_key: tuple[TraitValue, ...]) -> list[Callable[[CfgT], torch.Tensor]]:
        head_dim = int(trait_key[0])
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for spec in workloads_for_head_dim(head_dim):
            fix = _fixture(spec)
            if fix.raw_fixture is not None:
                raw_by_ptr[fix.output_bshd.data_ptr()] = fix.raw_fixture

            def _run(
                cfg: CfgT,
                _fix: PreparedAttentionFixture = fix,
                _key: tuple[TraitValue, ...] = trait_key,
            ) -> torch.Tensor:
                return launch_prepared_attention_fixture(_fix, make_be(_key, cfg), target)

            out.append(_run)
        return out

    return StageHarness(
        runners=runners,
        spills=spills,
        check=_make_lazy_reference_checker(raw_by_ptr, lambda t: t.data_ptr()),
    )


def build_prep_trait_harness(
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    make_be: Callable[[tuple[TraitValue, ...], BlockConfig], SparsePiperBackend],
    seed_base: int = 300,
) -> StageHarness[tuple[TraitValue, ...], BlockConfig]:
    """Build a V2 TraitTable harness timing plain & fused Q/K prep (dense & sparse) per head_dim."""
    # Timed matrix covers plain and fused QK-RMSNorm+RoPE across both dense and sparse Q/K.
    timed_specs: tuple[tuple[int, bool, bool, bool], ...] = (
        (4096, False, False, False),  # plain dense Q+K (checks Q scale)
        (8192, True, False, True),  # plain sparse Q+K (checks K summary)
        (8192, False, True, False),  # fused RMSNorm+RoPE dense Q+K (checks Q scale)
        (8192, True, True, False),  # fused RMSNorm+RoPE sparse Q+K (checks Q summary)
    )
    # Spill probes cover dense/sparse (minmax & mean), full/partial FP32 RoPE, and block_lengths.
    spill_specs: tuple[tuple[bool, bool, bool, bool, torch.dtype, bool], ...] = (
        (False, False, False, False, torch.bfloat16, False),
        (True, False, False, False, torch.bfloat16, True),
        (False, False, True, False, torch.float32, False),
        (True, False, True, False, torch.float32, True),
        (False, False, True, True, torch.float32, False),
        (True, False, True, True, torch.float32, True),
        (True, True, True, True, torch.float32, True),
    )

    @cache
    def _fixture(
        head_dim: int,
        seq: int,
        emit_summaries: bool,
        mean_pool_summary: bool,
        fused_qk: bool,
        partial_rope: bool,
        rope_dtype: torch.dtype,
        padded: bool,
        check_key: bool,
    ) -> PrepWorkloadFixture:
        heads = 16 if head_dim == 256 else 32
        kv_heads = 16
        return make_prep_workload_fixture(
            dev,
            heads=heads,
            kv_heads=kv_heads,
            seq=seq,
            head_dim=head_dim,
            emit_summaries=emit_summaries,
            mean_pool_summary=mean_pool_summary,
            fused_qk=fused_qk,
            partial_rope=partial_rope,
            rope_dtype=rope_dtype,
            padded=padded,
            check_key=check_key,
            seed=(
                seed_base
                + head_dim
                + seq
                + int(emit_summaries) * 3
                + int(mean_pool_summary) * 5
                + int(fused_qk) * 7
                + int(partial_rope) * 13
            ),
        )

    def spills(trait_key: tuple[TraitValue, ...], cfg: BlockConfig) -> int:
        head_dim = int(trait_key[0])
        be = make_be(trait_key, cfg)
        probes: list[Callable[[], object]] = [
            (lambda _fix=fix, _be=be: run_prep_workload_fixture(_fix, _be))
            for emit, mean_pool, fused, partial, rdt, pad in spill_specs
            for fix in (_fixture(head_dim, 256, emit, mean_pool, fused, partial, rdt, pad, False),)
        ]
        return all_launched_spills(target, probes)

    def runners(trait_key: tuple[TraitValue, ...]) -> list[Callable[[BlockConfig], torch.Tensor]]:
        head_dim = int(trait_key[0])
        out: list[Callable[[BlockConfig], torch.Tensor]] = []
        for seq, emit, fused, check_key in timed_specs:
            fix = _fixture(
                head_dim, seq, emit, False, fused, False, torch.bfloat16, False, check_key
            )

            def _run(
                cfg: BlockConfig,
                _fix: PrepWorkloadFixture = fix,
                _key: tuple[TraitValue, ...] = trait_key,
            ) -> torch.Tensor:
                return run_prep_workload_fixture(_fix, make_be(_key, cfg))

            out.append(_run)
        return out

    return StageHarness(runners=runners, spills=spills, check=minmax_score_parity)


__all__ = [
    "AttentionFixture",
    "AttentionWorkloadSpec",
    "MinmaxScoreFixture",
    "PrepWorkloadFixture",
    "PreparedAttentionFixture",
    "attention_output_parity",
    "build_attention_trait_harness",
    "build_minmax_wave_harness",
    "build_prep_trait_harness",
    "compute_reference_attention",
    "launch_prepared_attention_fixture",
    "make_attention_fixture",
    "make_minmax_score_fixture",
    "make_prep_workload_fixture",
    "make_prepared_attention_fixture",
    "minmax_score_parity",
    "run_minmax_score_fixture",
    "run_prep_workload_fixture",
]
