"""Shared GPU workload harnesses, reference parity checks, and spill probes for Sparse Piper."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._sparse_piper._budget import (
    _normalize_head_keep_ratios,
    _resolve_route_layout,
    _ResolvedRouteLayout,
)
from piper_kernels.attention._sparse_piper._routing import (
    packed_routes_from_sequences,
    routing_scores,
)
from piper_kernels.attention._sparse_piper.contracts import (
    MINMAX_ROUTING,
    AttentionInputs,
    BoundAttentionBackend,
    PreparedContextOperands,
    PreparedQueryOperands,
    PrepInputs,
    SparsePiperBackend,
)
from piper_kernels.attention._sparse_piper.dispatch import run_sparse_piper_attention
from piper_kernels.attention._sparse_piper.reference import reference_sparse_piper_attention

from ..engine import StageHarness, triton_spills

_BLOCK_ROWS = 64
_QUERY_SCALE_ROWS = 32
_REF_PARITY_MAX_SEQ = 512


@dataclass(frozen=True, slots=True)
class MinmaxScoreFixture:
    """Deterministic FP32 D128 min/max summary tensors for score-kernel benchmarking."""

    query_summary: torch.Tensor
    key_primary: torch.Tensor
    key_aux: torch.Tensor
    score_scale: float | None = None


@dataclass(frozen=True, slots=True)
class AttentionWorkloadSpec:
    """Declarative shape and routing spec for one Sparse Piper attention benchmark."""

    batch: int
    heads: int
    kv_heads: int
    seq: int
    head_dim: int
    keep_ratio: float
    routing_mode: int = MINMAX_ROUTING
    skip_dense_routing: bool | None = None
    has_coarse_residual: bool = False


@dataclass(frozen=True, slots=True)
class AttentionFixture:
    """Deterministic BF16 Q/K/V tensors and resolved route layout on target device."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    layout: _ResolvedRouteLayout
    sparse_key_blocks: int
    scale: float
    routing_mode: int
    keep_ratios: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PreparedAttentionFixture:
    """Pre-quantized Q/K/V operands, routes, and reusable output for pure-kernel timing."""

    spec: AttentionWorkloadSpec
    context: PreparedContextOperands
    query: PreparedQueryOperands
    output_bshd: torch.Tensor
    coarse_output: torch.Tensor | None
    coarse_gate: torch.Tensor | None
    raw_fixture: AttentionFixture | None = None

    @property
    def attention_inputs(self) -> AttentionInputs:
        """Return the exact planner ``AttentionInputs`` exercised by this fixture."""
        storage_seq = self.context.key.shape[2]
        selected_sparse_blocks = self.context.routes_per_query // self.spec.heads
        selected_key_rows = (
            selected_sparse_blocks * _BLOCK_ROWS
            + storage_seq
            - self.context.sparse_key_blocks * _BLOCK_ROWS
        )
        return AttentionInputs(
            head_dim=self.spec.head_dim,
            query_rows=storage_seq,
            key_rows=storage_seq,
            skip_dense_routing=self.context.routes_per_query == 0,
            has_coarse_residual=self.coarse_output is not None,
            selected_key_rows=selected_key_rows,
        )


def make_minmax_score_fixture(
    dev: torch.device,
    query_blocks: int,
    *,
    key_blocks: int = 256,
    heads: int = 4,
    kv_heads: int = 2,
    seed: int = 100,
) -> MinmaxScoreFixture:
    """Allocate deterministic FP32 D128 min/max block summaries on ``dev``."""
    gen = torch.Generator(device="cpu").manual_seed(seed + query_blocks)
    query_summary = torch.randn(
        (1, heads, query_blocks, 128), generator=gen, dtype=torch.float32
    ).to(dev)
    key_primary = torch.randn(
        (1, kv_heads, key_blocks, 128), generator=gen, dtype=torch.float32
    ).to(dev)
    key_aux = torch.randn((1, kv_heads, key_blocks, 128), generator=gen, dtype=torch.float32).to(
        dev
    )
    return MinmaxScoreFixture(
        query_summary=query_summary,
        key_primary=key_primary,
        key_aux=key_aux,
        score_scale=128.0**-0.5,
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
    """Allocate deterministic BF16 Q/K/V tensors and resolved route layout on ``dev``."""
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
    ratios = (spec.keep_ratio,) * spec.heads
    layout = _resolve_route_layout(_normalize_head_keep_ratios(ratios), sparse_key_blocks, dev)
    return AttentionFixture(
        query=query,
        key=key,
        value=value,
        layout=layout,
        sparse_key_blocks=sparse_key_blocks,
        scale=float(spec.head_dim) ** -0.5,
        routing_mode=spec.routing_mode,
        keep_ratios=ratios,
    )


def make_prepared_attention_fixture(
    dev: torch.device,
    target: AcceleratorTarget,
    spec: AttentionWorkloadSpec,
    *,
    base_backend: SparsePiperBackend,
    seed: int = 200,
) -> PreparedAttentionFixture:
    """Pre-prepare quantized Q/K/V, routes, and optional coarse residual once outside timing."""
    sparse_key_blocks = spec.seq // _BLOCK_ROWS
    query_blocks = (spec.seq + _BLOCK_ROWS - 1) // _BLOCK_ROWS
    storage_seq = query_blocks * _BLOCK_ROWS
    ratios = (spec.keep_ratio,) * spec.heads
    layout = _resolve_route_layout(_normalize_head_keep_ratios(ratios), sparse_key_blocks, dev)
    requested_skip = (
        base_backend.plan_prep(
            target,
            PrepInputs(spec.head_dim, spec.seq, spec.routing_mode),
        ).skip_dense_routing
        if spec.skip_dense_routing is None
        else spec.skip_dense_routing
    )
    use_skip_dense = requested_skip and layout.keeps_all_blocks(sparse_key_blocks)
    routes_per_query = 0 if use_skip_dense else layout.routes_per_query

    gen = torch.Generator(device="cpu").manual_seed(seed + 77)
    output_bshd = torch.empty(
        (spec.batch, spec.seq, spec.heads, spec.head_dim),
        dtype=torch.bfloat16,
        device=dev,
    )
    coarse_output: torch.Tensor | None = None
    coarse_gate: torch.Tensor | None = None
    if spec.has_coarse_residual:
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

    if dev.type != "cuda":
        context = PreparedContextOperands(
            key=torch.zeros(
                (spec.batch, spec.kv_heads, storage_seq, spec.head_dim),
                device=dev,
                dtype=torch.int8,
            ),
            value=torch.zeros(
                base_backend.value_format.shape(
                    spec.batch, spec.kv_heads, storage_seq, spec.head_dim
                ),
                device=dev,
                dtype=torch.int8,
            ),
            value_format=base_backend.value_format,
            key_scale=torch.ones(
                (spec.batch, spec.kv_heads, query_blocks), device=dev, dtype=torch.float32
            ),
            key_center=torch.zeros(
                (spec.batch, spec.kv_heads, query_blocks, 2, spec.head_dim),
                device=dev,
                dtype=torch.int8,
            ),
            key_center_scale=torch.ones(
                (spec.batch, spec.kv_heads, query_blocks, 2), device=dev, dtype=torch.float32
            ),
            value_scale_multiplier=torch.ones(
                (spec.batch, spec.kv_heads, query_blocks, 1), device=dev, dtype=torch.float32
            ),
            value_mean=torch.zeros(
                (spec.batch, spec.kv_heads, query_blocks, spec.head_dim),
                device=dev,
                dtype=torch.bfloat16,
            ),
            route_head_offsets=layout.route_head_offsets,
            head_keep_blocks=layout.head_keep_blocks,
            routes_per_query=routes_per_query,
            block_lengths=None,
            sparse_key_blocks=sparse_key_blocks,
            sparse_query_blocks=None,
            logical_sequence_length=spec.seq,
            num_query_heads=spec.heads,
        )
        query_state = PreparedQueryOperands(
            data=torch.zeros(
                (spec.batch, spec.heads, storage_seq, spec.head_dim),
                device=dev,
                dtype=torch.int8,
            ),
            scale=torch.ones(
                (spec.batch, spec.heads, storage_seq // _QUERY_SCALE_ROWS),
                device=dev,
                dtype=torch.float32,
            ),
            routes=torch.zeros(
                (spec.batch, query_blocks, routes_per_query),
                device=dev,
                dtype=torch.uint16,
            ),
        )
        return PreparedAttentionFixture(
            spec=spec,
            context=context,
            query=query_state,
            output_bshd=output_bshd,
            coarse_output=coarse_output,
            coarse_gate=coarse_gate,
            raw_fixture=None,
        )

    raw_fix = make_attention_fixture(dev, spec, seed=seed)
    query_bhsd = raw_fix.query.transpose(1, 2)
    key_bhsd = raw_fix.key.transpose(1, 2)
    value_bhsd = raw_fix.value.transpose(1, 2)
    operands = base_backend.prepare(
        query_bhsd,
        raw_fix.scale,
        sparse_key_blocks=sparse_key_blocks,
        combined_key=key_bhsd,
        combined_value=value_bhsd,
        emit_summaries=False,
    )
    if use_skip_dense:
        routes_tensor = torch.empty((spec.batch, query_blocks, 0), device=dev, dtype=torch.uint16)
    else:
        routes = packed_routes_from_sequences(
            query_bhsd,
            key_bhsd[:, :, : sparse_key_blocks * _BLOCK_ROWS],
            raw_fix.layout,
            spec.routing_mode,
            None,
            skip_dense_routing=False,
            validate=False,
            backend=base_backend,
        )
        routes_tensor = routes.indices
    context = PreparedContextOperands(
        key=operands.key,
        value=operands.value,
        value_format=operands.value_format,
        key_scale=operands.key_scale,
        key_center=operands.key_center,
        key_center_scale=operands.key_center_scale,
        value_scale_multiplier=operands.value_scale_multiplier,
        value_mean=operands.value_mean,
        route_head_offsets=raw_fix.layout.route_head_offsets,
        head_keep_blocks=raw_fix.layout.head_keep_blocks,
        routes_per_query=routes_tensor.shape[-1],
        block_lengths=None,
        sparse_key_blocks=sparse_key_blocks,
        sparse_query_blocks=None,
        logical_sequence_length=spec.seq,
        num_query_heads=spec.heads,
    )
    query_state = PreparedQueryOperands(
        data=operands.query,
        scale=operands.query_scale,
        routes=routes_tensor,
    )
    return PreparedAttentionFixture(
        spec=spec,
        context=context,
        query=query_state,
        output_bshd=output_bshd,
        coarse_output=coarse_output,
        coarse_gate=coarse_gate,
        raw_fixture=raw_fix
        if (spec.seq <= _REF_PARITY_MAX_SEQ and not spec.has_coarse_residual)
        else None,
    )


def run_prepared_attention_fixture(
    fix: PreparedAttentionFixture,
    bound: BoundAttentionBackend,
) -> torch.Tensor:
    """Execute one bound sparse attention kernel launch into ``fix.output_bshd``."""
    bound(
        fix.query,
        fix.output_bshd.transpose(1, 2),
        coarse_output=fix.coarse_output,
        coarse_gate=fix.coarse_gate,
    )
    return fix.output_bshd


def launch_prepared_attention_fixture(
    fix: PreparedAttentionFixture,
    backend: SparsePiperBackend,
    target: AcceleratorTarget,
    bound_cache: dict[tuple[int, int], BoundAttentionBackend],
) -> torch.Tensor:
    """Bind ``fix.context`` once per ``(fix, backend)`` and launch the attention kernel."""
    key = (id(fix), id(backend))
    bound = bound_cache.get(key)
    if bound is None:
        bound = backend.bind_context(fix.context, target=target)
        bound_cache[key] = bound
    return run_prepared_attention_fixture(fix, bound)


def run_attention_fixture(
    fix: AttentionFixture,
    backend: SparsePiperBackend,
) -> torch.Tensor:
    """Execute full end-to-end Sparse Piper attention with an injected ``backend``."""
    return run_sparse_piper_attention(
        fix.query,
        fix.key,
        fix.value,
        fix.layout,
        sparse_key_blocks=fix.sparse_key_blocks,
        sparse_query_blocks=None,
        scale=fix.scale,
        routing_mode=fix.routing_mode,
        block_lengths=None,
        backend=backend,
    )


def compute_reference_attention(fix: AttentionFixture) -> torch.Tensor:
    """Evaluate the portable PyTorch reference for ``fix``."""
    return reference_sparse_piper_attention(
        fix.query,
        fix.key,
        fix.value,
        sparse_key_blocks=fix.sparse_key_blocks,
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


def build_minmax_score_harness[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    kernel: object,
    make_be: Callable[[CfgT], SparsePiperBackend],
    seed_base: int = 100,
) -> StageHarness[int, CfgT]:
    """Build a Model C harness for the ``minmax_score`` stage."""
    is_amd = target.is_amd_hip

    @cache
    def _fixture(query_blocks: int) -> MinmaxScoreFixture:
        return make_minmax_score_fixture(dev, query_blocks, seed=seed_base)

    def spills(query_blocks: int, cfg: CfgT) -> int:
        if cfg is None:
            return 0
        fix = _fixture(query_blocks)
        be = make_be(cfg)
        return triton_spills(
            kernel,
            (lambda _fix=fix, _be=be: run_minmax_score_fixture(_fix, _be),),
            include_amd_sgpr=is_amd,
        )

    def runners(query_blocks: int) -> Callable[[CfgT], torch.Tensor]:
        fix = _fixture(query_blocks)
        return lambda cfg, _fix=fix: run_minmax_score_fixture(_fix, make_be(cfg))

    return StageHarness(runners=runners, spills=spills, check=minmax_score_parity)


def build_attention_harness[ShapeT, CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    base_backend: SparsePiperBackend,
    workloads_for_shape: Callable[[ShapeT], Sequence[AttentionWorkloadSpec]],
    kernel: object,
    make_be: Callable[[CfgT], SparsePiperBackend],
    seed_base: int = 200,
) -> StageHarness[ShapeT, CfgT]:
    """Build a Model C harness timing pre-prepared sparse attention kernel launches only."""
    is_amd = target.is_amd_hip
    bound_cache: dict[tuple[int, int], BoundAttentionBackend] = {}
    raw_by_ptr: dict[int, AttentionFixture] = {}
    ref_cache: dict[int, torch.Tensor] = {}

    @cache
    def _fixture(spec: AttentionWorkloadSpec) -> PreparedAttentionFixture:
        return make_prepared_attention_fixture(
            dev,
            target,
            spec,
            base_backend=base_backend,
            seed=seed_base + spec.seq + spec.head_dim + int(spec.keep_ratio * 1000),
        )

    def spills(shape: ShapeT, cfg: CfgT) -> int:
        be = make_be(cfg)
        probes: list[Callable[[], object]] = []
        for spec in workloads_for_shape(shape):
            fix = _fixture(spec)
            probes.append(
                lambda _fix=fix, _be=be: launch_prepared_attention_fixture(
                    _fix, _be, target, bound_cache
                )
            )
        return triton_spills(kernel, probes, include_amd_sgpr=is_amd)

    def runners(shape: ShapeT) -> list[Callable[[CfgT], torch.Tensor]]:
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for spec in workloads_for_shape(shape):
            fix = _fixture(spec)
            if fix.raw_fixture is not None:
                raw_by_ptr[fix.output_bshd.data_ptr()] = fix.raw_fixture

            def _run(cfg: CfgT, _fix: PreparedAttentionFixture = fix) -> torch.Tensor:
                return launch_prepared_attention_fixture(_fix, make_be(cfg), target, bound_cache)

            out.append(_run)
        return out

    def check(prod_ref: torch.Tensor, cand_out: torch.Tensor) -> bool:
        if not attention_output_parity(prod_ref, cand_out):
            return False
        ptr = cand_out.data_ptr()
        raw_fix = raw_by_ptr.get(ptr)
        if raw_fix is not None:
            ref_out = ref_cache.get(ptr)
            if ref_out is None:
                ref_out = compute_reference_attention(raw_fix)
                ref_cache[ptr] = ref_out
            if not attention_output_parity(ref_out, cand_out):
                return False
        return True

    return StageHarness(runners=runners, spills=spills, check=check)


def build_prep_harness[CfgT](
    dev: torch.device,
    *,
    workloads: Sequence[AttentionWorkloadSpec],
    make_be: Callable[[CfgT], SparsePiperBackend],
    spills_fn: Callable[[str, CfgT, Callable[[AttentionWorkloadSpec], AttentionFixture]], int],
    seed_base: int = 300,
) -> StageHarness[str, CfgT]:
    """Build a Model C harness timing end-to-end preparation + routing + attention."""
    raw_by_shape: dict[tuple[int, ...], AttentionFixture] = {}
    ref_cache: dict[tuple[int, ...], torch.Tensor] = {}

    @cache
    def _fixture(spec: AttentionWorkloadSpec) -> AttentionFixture:
        return make_attention_fixture(
            dev,
            spec,
            seed=seed_base + spec.seq + spec.head_dim + int(spec.keep_ratio * 1000),
        )

    def spills(shape: str, cfg: CfgT) -> int:
        return spills_fn(shape, cfg, _fixture)

    def runners(_shape: str) -> list[Callable[[CfgT], torch.Tensor]]:
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for spec in workloads:
            fix = _fixture(spec)
            if spec.seq <= _REF_PARITY_MAX_SEQ:
                raw_by_shape[tuple(fix.query.shape)] = fix

            def _run(cfg: CfgT, _fix: AttentionFixture = fix) -> torch.Tensor:
                return run_attention_fixture(_fix, make_be(cfg))

            out.append(_run)
        return out

    def check(prod_ref: torch.Tensor, cand_out: torch.Tensor) -> bool:
        if not attention_output_parity(prod_ref, cand_out):
            return False
        shape_key = tuple(cand_out.shape)
        raw_fix = raw_by_shape.get(shape_key)
        if raw_fix is not None:
            ref_out = ref_cache.get(shape_key)
            if ref_out is None:
                ref_out = compute_reference_attention(raw_fix)
                ref_cache[shape_key] = ref_out
            if not attention_output_parity(ref_out, cand_out):
                return False
        return True

    return StageHarness(runners=runners, spills=spills, check=check)


__all__ = [
    "AttentionFixture",
    "AttentionWorkloadSpec",
    "MinmaxScoreFixture",
    "PreparedAttentionFixture",
    "attention_output_parity",
    "build_attention_harness",
    "build_minmax_score_harness",
    "build_prep_harness",
    "compute_reference_attention",
    "launch_prepared_attention_fixture",
    "make_attention_fixture",
    "make_minmax_score_fixture",
    "make_prepared_attention_fixture",
    "minmax_score_parity",
    "run_attention_fixture",
    "run_minmax_score_fixture",
    "run_prepared_attention_fixture",
]
