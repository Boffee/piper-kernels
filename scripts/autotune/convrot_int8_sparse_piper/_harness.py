"""GPU workload harnesses, reference parity checks, and spill probes for sparse projections."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Protocol

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._projected.convrot.int8_sparse_piper.contracts import (
    KeyOutput,
    ProjectionOperation,
    QueryOutput,
    SparseKeyOperands,
    SparseProjectionBackend,
    SparseQueryOperands,
    SparseValueOperands,
    ValueOutput,
)
from piper_kernels.attention._projected.convrot.int8_sparse_piper.reference import (
    reconstruct_key_center,
    reference_project_key,
    reference_project_query,
    reference_project_value,
)
from piper_kernels.attention._projected.convrot.int8_sparse_piper.validation import (
    allocate_key_storage,
    allocate_query_storage,
    allocate_value_storage,
)
from piper_kernels.attention._sparse_piper.contracts import MINMAX_ROUTING

from ..engine import (
    RulesBuilder,
    SpaceEntry,
    StageDefinition,
    StageHarness,
    VendorPlugin,
    all_launched_spills,
    register_stage,
)

type SparseProjectionShape = tuple[int, bool]


class _SparseProjectionConfig(Protocol):
    @property
    def kernel(self) -> str: ...


@dataclass(frozen=True, slots=True)
class SparseProjectionVendor[
    ArchT,
    BackendT: SparseProjectionBackend,
    CfgT: _SparseProjectionConfig,
]:
    """Vendor-specific hooks shared across sparse ConvRot INT8 Q/K/V projection stages."""

    plugin: VendorPlugin[ArchT, BackendT]
    packed_amd: bool
    shapes: tuple[SparseProjectionShape, ...]
    space: Callable[[ProjectionOperation], tuple[SpaceEntry[CfgT], ...]]
    match_rule: Callable[[Any, int, bool], CfgT]
    make_rules: Callable[[CfgT], object]
    build_rules: RulesBuilder
    candidate_rule: Callable[[SparseProjectionShape, CfgT], object]
    description: Callable[[ProjectionOperation], str]


_NORM_EPSILON = 1e-5
_REF_PARITY_MAX_SEQ = 2048
_TILE_ROWS = 64
_P_UINT8_RANGE = 255.0


@dataclass(frozen=True, slots=True)
class ProjectionWorkloadSpec:
    """Declarative shape specification for one sparse/dense Q/K/V projection benchmark."""

    operation: ProjectionOperation
    batch: int
    seq: int
    heads: int
    head_dim: int
    input_features: int
    rotary_dim: int
    packed_amd: bool
    emit_summaries: bool = True


@dataclass(frozen=True, slots=True)
class ProjectionFixture:
    """Preallocated deterministic GPU inputs and reusable output buffers for timing."""

    spec: ProjectionWorkloadSpec
    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    norm_weight: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    out: QueryOutput | KeyOutput | ValueOutput

    @property
    def primary_output(self) -> torch.Tensor:
        """Return the primary INT8 code buffer for parity and tournament hooks."""
        return self.out[0]


def workloads_for_shape(
    operation: ProjectionOperation,
    shape: SparseProjectionShape,
    *,
    packed_amd: bool,
) -> tuple[ProjectionWorkloadSpec, ...]:
    """Return representative aligned or unaligned workloads for ``(head_dim, gluon_eligible)``.

    Mirrors H3/transformer grids so block_m=128 Gluon and block_m=64 Triton
    schedules are compared at realistic GPU occupancy.
    """
    head_dim, gluon_eligible = shape
    rotary_dim = 0 if operation == "value" else (48 if head_dim == 64 else 96)
    if head_dim == 64:
        input_features = 2048 if gluon_eligible else 2080
        base = (
            ProjectionWorkloadSpec(
                operation=operation,
                batch=1,
                seq=2048,
                heads=32,
                head_dim=64,
                input_features=input_features,
                rotary_dim=rotary_dim,
                packed_amd=packed_amd,
            ),
            ProjectionWorkloadSpec(
                operation=operation,
                batch=1,
                seq=4096,
                heads=32,
                head_dim=64,
                input_features=input_features,
                rotary_dim=rotary_dim,
                packed_amd=packed_amd,
            ),
        )
        if operation == "value":
            return base
        return (
            *base,
            ProjectionWorkloadSpec(
                operation=operation,
                batch=1,
                seq=2048,
                heads=32,
                head_dim=64,
                input_features=input_features,
                rotary_dim=rotary_dim,
                packed_amd=packed_amd,
                emit_summaries=False,
            ),
        )
    in_short = 4096 if gluon_eligible else 4128
    in_wide = 5376 if gluon_eligible else 5408
    base = (
        ProjectionWorkloadSpec(
            operation=operation,
            batch=1,
            seq=2048,
            heads=28,
            head_dim=128,
            input_features=in_short,
            rotary_dim=rotary_dim,
            packed_amd=packed_amd,
        ),
        ProjectionWorkloadSpec(
            operation=operation,
            batch=1,
            seq=4096,
            heads=56,
            head_dim=128,
            input_features=in_wide,
            rotary_dim=rotary_dim,
            packed_amd=packed_amd,
        ),
    )
    if operation == "value":
        return base
    return (
        *base,
        ProjectionWorkloadSpec(
            operation=operation,
            batch=1,
            seq=2048,
            heads=56,
            head_dim=128,
            input_features=in_wide,
            rotary_dim=rotary_dim,
            packed_amd=packed_amd,
            emit_summaries=False,
        ),
    )


def make_projection_fixture(
    dev: torch.device,
    spec: ProjectionWorkloadSpec,
    *,
    seed: int = 100,
) -> ProjectionFixture:
    """Allocate deterministic GPU inputs and output storage for ``spec``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    input_qdata = torch.randint(
        -127,
        128,
        (spec.batch, spec.seq, spec.input_features),
        generator=gen,
        dtype=torch.int8,
    ).to(dev)
    input_scale = (
        torch.rand((spec.batch, spec.seq), generator=gen, dtype=torch.float32)
        .mul_(0.01)
        .add_(0.001)
        .to(dev)
    )
    weight_qdata = torch.randint(
        -127,
        128,
        (spec.heads * spec.head_dim, spec.input_features),
        generator=gen,
        dtype=torch.int8,
    ).to(dev)
    weight_scale = (
        torch.rand((spec.heads * spec.head_dim, 1), generator=gen, dtype=torch.float32)
        .mul_(0.01)
        .add_(0.001)
        .to(dev)
    )
    norm_weight = (
        torch.rand((spec.head_dim,), generator=gen, dtype=torch.float32)
        .add_(0.5)
        .to(torch.bfloat16)
        .to(dev)
    )
    rotary_cols = max(spec.rotary_dim, 2)
    angles = torch.rand((spec.seq, rotary_cols), generator=gen, dtype=torch.float32).mul_(
        2.0 * torch.pi
    )
    cos = angles.cos().contiguous().to(dev)
    sin = angles.sin().contiguous().to(dev)

    out: QueryOutput | KeyOutput | ValueOutput
    if spec.operation == "query":
        out = allocate_query_storage(
            input_qdata,
            spec.batch,
            spec.heads,
            spec.seq,
            spec.head_dim,
            emit_summaries=spec.emit_summaries,
        )
    elif spec.operation == "key":
        out = allocate_key_storage(
            input_qdata,
            spec.batch,
            spec.heads,
            spec.seq,
            spec.head_dim,
            MINMAX_ROUTING,
            emit_summaries=spec.emit_summaries,
        )
    else:
        out = allocate_value_storage(input_qdata, spec.batch, spec.heads, spec.seq, spec.head_dim)
    return ProjectionFixture(
        spec=spec,
        input_qdata=input_qdata,
        input_scale=input_scale,
        weight_qdata=weight_qdata,
        weight_scale=weight_scale,
        norm_weight=norm_weight,
        cos=cos,
        sin=sin,
        out=out,
    )


def run_projection_fixture(
    fix: ProjectionFixture,
    backend: SparseProjectionBackend,
    *,
    target: AcceleratorTarget,
) -> torch.Tensor:
    """Execute one sparse projection through ``backend`` and return the primary code tensor."""
    spec = fix.spec
    if spec.operation == "query":
        assert len(fix.out) == 3
        backend.project_query(
            SparseQueryOperands(
                input_qdata=fix.input_qdata,
                input_scale=fix.input_scale,
                weight_qdata=fix.weight_qdata,
                weight_scale=fix.weight_scale,
                norm_weight=fix.norm_weight,
                cos=fix.cos,
                sin=fix.sin,
                norm_epsilon=_NORM_EPSILON,
                softmax_scale=float(spec.head_dim) ** -0.5,
                routing_mode=MINMAX_ROUTING,
                block_lengths=None,
                chunk_start=0,
                chunk_rows=spec.seq,
                out=fix.out,
                emit_summaries=spec.emit_summaries,
            ),
            target=target,
        )
    elif spec.operation == "key":
        assert len(fix.out) == 6
        backend.project_key(
            SparseKeyOperands(
                input_qdata=fix.input_qdata,
                input_scale=fix.input_scale,
                weight_qdata=fix.weight_qdata,
                weight_scale=fix.weight_scale,
                norm_weight=fix.norm_weight,
                cos=fix.cos,
                sin=fix.sin,
                norm_epsilon=_NORM_EPSILON,
                routing_mode=MINMAX_ROUTING,
                block_lengths=None,
                out=fix.out,
                emit_summaries=spec.emit_summaries,
            ),
            target=target,
        )
    else:
        assert len(fix.out) == 3
        backend.project_value(
            SparseValueOperands(
                input_qdata=fix.input_qdata,
                input_scale=fix.input_scale,
                weight_qdata=fix.weight_qdata,
                weight_scale=fix.weight_scale,
                block_lengths=None,
                out=fix.out,
            ),
            target=target,
        )
    return fix.primary_output


def compute_reference_projection(
    fix: ProjectionFixture,
) -> QueryOutput | KeyOutput | ValueOutput:
    """Evaluate the portable FP32 reference for ``fix``."""
    spec = fix.spec
    if spec.operation == "query":
        return reference_project_query(
            fix.input_qdata,
            fix.input_scale,
            fix.weight_qdata,
            fix.weight_scale,
            fix.norm_weight,
            fix.cos,
            fix.sin,
            head_dim=spec.head_dim,
            norm_epsilon=_NORM_EPSILON,
            softmax_scale=float(spec.head_dim) ** -0.5,
            routing_mode=MINMAX_ROUTING,
            emit_summaries=spec.emit_summaries,
        )
    if spec.operation == "key":
        return reference_project_key(
            fix.input_qdata,
            fix.input_scale,
            fix.weight_qdata,
            fix.weight_scale,
            fix.norm_weight,
            fix.cos,
            fix.sin,
            head_dim=spec.head_dim,
            norm_epsilon=_NORM_EPSILON,
            routing_mode=MINMAX_ROUTING,
            emit_summaries=spec.emit_summaries,
        )
    return reference_project_value(
        fix.input_qdata,
        fix.input_scale,
        fix.weight_qdata,
        fix.weight_scale,
        head_dim=spec.head_dim,
        packed_amd=spec.packed_amd,
    )


def _int8_codes_close(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if torch.equal(actual, expected):
        return True
    diff = (actual.to(torch.int16) - expected.to(torch.int16)).abs()
    return int(diff.max().item()) <= 1 and float((diff > 0).float().mean().item()) < 2e-3


def reconstruct_value(
    value: torch.Tensor,
    value_scale_multiplier: torch.Tensor,
    value_mean: torch.Tensor,
    *,
    packed_amd: bool = False,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode tile-packed INT8 values, per-token multipliers, and BF16 means to ``[B, H, S, D]``."""
    batch, heads, tiles, head_dim, _ = value.shape
    unpacked = (
        value.reshape(batch, heads, tiles, head_dim, 2, 2, 2, 8)
        .transpose(-3, -2)
        .reshape(batch, heads, tiles, head_dim, _TILE_ROWS)
        if packed_amd
        else value
    ).transpose(-2, -1)
    row_scale = value_scale_multiplier.to(dtype).unflatten(-1, (tiles, _TILE_ROWS)) / _P_UINT8_RANGE
    decoded = value_mean.to(dtype)[:, :, :, None, :] + unpacked.to(dtype) * row_scale[..., None]
    return decoded.flatten(2, 3)


def _value_outputs_match_reference(
    actual: ValueOutput,
    expected: ValueOutput,
    *,
    packed_amd: bool,
) -> bool:
    """Verify V BF16 means, perturbation-bounded multipliers, and dequantized values."""
    actual_mean = actual[2].float()
    expected_mean = expected[2].float()
    if not bool(torch.allclose(actual_mean, expected_mean, atol=5e-4, rtol=1.6e-2)):
        return False
    # A 1-ULP BF16 mean tie shifts centered magnitudes by |Δmean|, which scales the
    # per-token multiplier by at most (255 / 127) * |Δmean| per tile.
    mean_delta = (
        (actual_mean - expected_mean).abs().amax(dim=-1).repeat_interleave(_TILE_ROWS, dim=-1)
    )
    mult_tol = (_P_UINT8_RANGE / 127.0) * mean_delta + 2e-3 * expected[1].abs() + 5e-4
    if not bool(((actual[1] - expected[1]).abs() <= mult_tol).all()):
        return False
    decoded_actual = reconstruct_value(actual[0], actual[1], actual[2], packed_amd=packed_amd)
    decoded_expected = reconstruct_value(
        expected[0], expected[1], expected[2], packed_amd=packed_amd
    )
    row_scale = (expected[1] / _P_UINT8_RANGE)[..., None]
    tol = torch.clamp(row_scale * 1.15, min=5e-4)
    return bool(((decoded_actual - decoded_expected).abs() <= tol).all())


def projection_outputs_match_reference(
    operation: ProjectionOperation,
    actual: QueryOutput | KeyOutput | ValueOutput,
    expected: QueryOutput | KeyOutput | ValueOutput,
    *,
    packed_amd: bool = False,
    emit_summaries: bool = True,
) -> bool:
    """Verify INT8 codes and all FP32/BF16 metadata tensors against the FP32 reference."""
    if not all(bool(torch.isfinite(t).all()) for t in actual if t.is_floating_point()):
        return False
    if not _int8_codes_close(actual[0], expected[0]):
        return False
    if operation == "key":
        assert len(actual) == 6
        assert len(expected) == 6
        actual_center = reconstruct_key_center(actual[2], actual[3])
        expected_center = reconstruct_key_center(expected[2], expected[3])
        core_ok = bool(torch.allclose(actual[1], expected[1], atol=1e-5, rtol=2e-3)) and bool(
            torch.allclose(actual_center, expected_center, atol=5e-4, rtol=1e-3)
        )
        if not emit_summaries:
            return core_ok and actual[4].shape == (0,) and actual[5].shape == (0,)
        return (
            core_ok
            and bool(torch.allclose(actual[4], expected[4], atol=1e-3, rtol=1e-3))
            and bool(torch.allclose(actual[5], expected[5], atol=1e-3, rtol=1e-3))
        )
    assert len(actual) == 3
    assert len(expected) == 3
    if operation == "value":
        return _value_outputs_match_reference(actual, expected, packed_amd=packed_amd)
    scales_ok = bool(torch.allclose(actual[1], expected[1], atol=5e-4, rtol=2e-3))
    return (
        scales_ok and actual[2].shape == (0,)
        if not emit_summaries
        else scales_ok and bool(torch.allclose(actual[2], expected[2], atol=1e-3, rtol=1e-3))
    )


def build_projection_harness[CfgT](
    dev: torch.device,
    target: AcceleratorTarget,
    *,
    operation: ProjectionOperation,
    packed_amd: bool,
    uses_gluon: Callable[[CfgT], bool],
    make_be: Callable[[CfgT], SparseProjectionBackend],
    seed_base: int = 100,
) -> StageHarness[SparseProjectionShape, CfgT]:
    """Build a Model C harness timing sparse projections with spill and reference parity checks."""
    fixtures_by_ptr: dict[int, ProjectionFixture] = {}
    ref_cache: dict[int, QueryOutput | KeyOutput | ValueOutput] = {}

    @cache
    def _fixture(spec: ProjectionWorkloadSpec) -> ProjectionFixture:
        fix = make_projection_fixture(
            dev,
            spec,
            seed=(
                seed_base
                + spec.seq
                + spec.head_dim * 3
                + spec.input_features
                + (0 if spec.emit_summaries else 17)
            ),
        )
        fixtures_by_ptr[fix.primary_output.data_ptr()] = fix
        return fix

    @cache
    def _unaligned_fixture(spec: ProjectionWorkloadSpec) -> ProjectionFixture:
        fix = _fixture(spec)
        in_raw = torch.empty(fix.input_qdata.numel() + 16, dtype=torch.int8, device=dev)
        in_unaligned = in_raw[1 : 1 + fix.input_qdata.numel()].view_as(fix.input_qdata)
        in_unaligned.copy_(fix.input_qdata)
        w_raw = torch.empty(fix.weight_qdata.numel() + 16, dtype=torch.int8, device=dev)
        w_unaligned = w_raw[1 : 1 + fix.weight_qdata.numel()].view_as(fix.weight_qdata)
        w_unaligned.copy_(fix.weight_qdata)
        return ProjectionFixture(
            spec=fix.spec,
            input_qdata=in_unaligned,
            input_scale=fix.input_scale,
            weight_qdata=w_unaligned,
            weight_scale=fix.weight_scale,
            norm_weight=fix.norm_weight,
            cos=fix.cos,
            sin=fix.sin,
            out=fix.out,
        )

    def _workloads(shape: SparseProjectionShape) -> tuple[ProjectionWorkloadSpec, ...]:
        return workloads_for_shape(operation, shape, packed_amd=packed_amd)

    def spills(shape: SparseProjectionShape, cfg: CfgT) -> int:
        be = make_be(cfg)
        is_gluon = uses_gluon(cfg)
        spill_fixtures = [_fixture(spec) for spec in _workloads(shape)]
        if not is_gluon and not shape[1]:
            # Fallback rules also serve operands_aligned=False with aligned K, which
            # compiles aligned_projection=True without pointer divisibility=16 hints.
            head_dim = shape[0]
            spill_fixtures.append(
                _unaligned_fixture(
                    ProjectionWorkloadSpec(
                        operation=operation,
                        batch=1,
                        seq=256,
                        heads=4,
                        head_dim=head_dim,
                        input_features=256,
                        rotary_dim=0 if operation == "value" else (48 if head_dim == 64 else 96),
                        packed_amd=packed_amd,
                    )
                )
            )
        probes: list[Callable[[], object]] = [
            (lambda _fix=fix, _be=be: run_projection_fixture(_fix, _be, target=target))
            for fix in spill_fixtures
        ]
        return all_launched_spills(target, probes)

    def check(prod_ref: torch.Tensor, cand_out: torch.Tensor) -> bool:
        if not _int8_codes_close(cand_out, prod_ref):
            return False
        ptr = cand_out.data_ptr()
        fix = fixtures_by_ptr.get(ptr)
        if fix is None:
            return True
        if not all(bool(torch.isfinite(t).all()) for t in fix.out if t.is_floating_point()):
            return False
        if fix.spec.seq <= _REF_PARITY_MAX_SEQ:
            expected = ref_cache.get(ptr)
            if expected is None:
                expected = compute_reference_projection(fix)
                ref_cache[ptr] = expected
            if not projection_outputs_match_reference(
                operation,
                fix.out,
                expected,
                packed_amd=fix.spec.packed_amd,
                emit_summaries=fix.spec.emit_summaries,
            ):
                return False
        return True

    def runners(shape: SparseProjectionShape) -> Sequence[Callable[[CfgT], torch.Tensor]]:
        out: list[Callable[[CfgT], torch.Tensor]] = []
        for spec in _workloads(shape):
            fix = _fixture(spec)

            def _run(cfg: CfgT, _fix: ProjectionFixture = fix) -> torch.Tensor:
                return run_projection_fixture(_fix, make_be(cfg), target=target)

            out.append(_run)
        return out

    return StageHarness(runners=runners, spills=spills, check=check)


def register_projection_stage[
    ArchT,
    BackendT: SparseProjectionBackend,
    CfgT: _SparseProjectionConfig,
](
    operation: ProjectionOperation,
    *,
    vendor: SparseProjectionVendor[ArchT, BackendT, CfgT],
    seed_base: int,
    max_spill_bytes: int = 0,
) -> StageDefinition[SparseProjectionShape, CfgT]:
    """Register one sparse ConvRot INT8 projection stage (query, key, or value)."""

    def _prepare(
        dev: torch.device,
        target: AcceleratorTarget,
    ) -> StageHarness[SparseProjectionShape, CfgT]:
        make_be = vendor.plugin.rules_backend(
            target,
            operation,
            vendor.make_rules,
            prepend=True,
        )
        return build_projection_harness(
            dev,
            target,
            operation=operation,
            packed_amd=vendor.packed_amd,
            uses_gluon=lambda cfg: cfg.kernel != "triton",
            make_be=make_be,
            seed_base=seed_base,
        )

    return register_stage(
        StageDefinition[SparseProjectionShape, CfgT](
            stage_id=f"convrot_int8_sparse_piper.{operation}",
            backends=vendor.plugin.backends,
            description=vendor.description(operation),
            tuning=vendor.plugin.tuning,
            rules_field=operation,
            shapes=vendor.shapes,
            space=vendor.space(operation),
            spill_key=lambda s, c: (s, c),
            prod_cfg=lambda arch, s, op=operation: vendor.match_rule(getattr(arch, op), s[0], s[1]),
            build_rules=vendor.build_rules,
            candidate_rule=vendor.candidate_rule,
            prepare=_prepare,
            coarse_anchor_only=False,
            max_spill_bytes=max_spill_bytes,
        )
    )


__all__ = [
    "ProjectionFixture",
    "ProjectionWorkloadSpec",
    "SparseProjectionShape",
    "SparseProjectionVendor",
    "build_projection_harness",
    "compute_reference_projection",
    "make_projection_fixture",
    "projection_outputs_match_reference",
    "reconstruct_value",
    "register_projection_stage",
    "run_projection_fixture",
    "workloads_for_shape",
]
