"""Tests for automatic ConvRot INT8-to-sparse-Piper graph fusion."""

from contextlib import contextmanager
from typing import TypedDict, Unpack

import pytest
import torch
import triton
from _accelerators import ensure_convrot_int8_linear_ops
from _compile_capture import TargetCapturePass
from torch.nn import functional as F  # noqa: N812

from piper_kernels import (
    SparsePiperAttention,
    compile_options,
    sparse_piper_coarse_residual,
)
from piper_kernels.attention.kernels.sparse_piper.layout import TILE_ROWS, ValueFormat
from piper_kernels.fusions.convrot_int8_sparse_piper import key as fused_key
from piper_kernels.fusions.convrot_int8_sparse_piper import output as output_fusion
from piper_kernels.fusions.convrot_int8_sparse_piper import query as fused_query
from piper_kernels.fusions.convrot_int8_sparse_piper import value as fused_value
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

from .._accuracy import assert_fusion_output_close
from ._helpers import output_available, projection_available

_ = (fused_key, fused_query, fused_value, output_fusion)
_POST_GRAD_PRE_PASS = "post_grad_custom_pre_pass"
_TRACKED_KERNELS: dict[str, set[int]] = {}


@contextmanager
def _install_kernel_specialization_tracker(names: tuple[str, ...]):
    _TRACKED_KERNELS.clear()
    for name in names:
        _TRACKED_KERNELS[name] = set()

    def hook(meta) -> None:
        entry = meta.get()
        kernel_name = entry.get("name")
        if kernel_name in _TRACKED_KERNELS:
            handle = entry.get("function")
            if handle is not None:
                _TRACKED_KERNELS[kernel_name].add(handle)

    triton.knobs.runtime.launch_enter_hook.add(hook)
    try:
        yield _TRACKED_KERNELS
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(hook)


@contextmanager
def _reset_attention_kernel_cache():
    """Track distinct attention kernel specializations via Triton launch hooks."""
    with _install_kernel_specialization_tracker(("_sparse_piper_attention_kernel",)) as tracked:
        yield tracked["_sparse_piper_attention_kernel"]


def _compiled_specialization_count(tracked) -> int:
    """Count distinct compiled variants observed across hardware launches."""
    return len(tracked)


def _expected_specialization_count(cases) -> int:
    """Device kernels the active backend compiles for these sequence lengths.

    Neither backend specializes on an exact sequence length. NVIDIA keeps an
    aligned fast path beside a masked-tail variant, so it compiles one kernel
    per alignment class; masking unconditionally instead costs roughly 3% of
    dense attention throughput. AMD masks unconditionally and compiles one.
    """
    if torch.version.hip is not None:
        return 1
    return len({sequence % TILE_ROWS == 0 for sequence, _ in cases})


class _AttentionGeometry(TypedDict, total=False):
    batch: int
    head_dim: int
    sequence_length: int
    sparse_key_blocks: int


class _CoarseAttentionGeometry(_AttentionGeometry, total=False):
    coarse_key_blocks: int


class _SparseProjectionAttention(torch.nn.Module):
    """Small canonical H3 attention region used to exercise the fusion pass."""

    batch = 1
    sequence_length = 192
    sparse_key_blocks = 2
    input_features = 256
    heads = 2
    head_dim = 128
    rotary_dim = 96

    def __init__(
        self,
        *,
        strided_rope: bool = False,
        routing: str = "minmax",
        batch: int | None = None,
        head_dim: int | None = None,
        sequence_length: int | None = None,
        sparse_key_blocks: int | None = None,
    ) -> None:
        super().__init__()
        if batch is not None:
            self.batch = batch
        if head_dim is not None:
            self.head_dim = head_dim
            self.rotary_dim = head_dim * 3 // 4
        if sequence_length is not None:
            self.sequence_length = sequence_length
        if sparse_key_blocks is not None:
            self.sparse_key_blocks = sparse_key_blocks
        projections = []
        for _ in range(3):
            weight = ConvRotInt8Tensor.from_quantized(
                torch.randint(
                    -127,
                    128,
                    (self.heads * self.head_dim, self.input_features),
                    device="cuda",
                    dtype=torch.int8,
                ),
                torch.rand(
                    self.heads * self.head_dim,
                    1,
                    device="cuda",
                    dtype=torch.float32,
                )
                .mul_(0.01)
                .add_(0.001),
                group_size=self.input_features,
            )
            projection = torch.nn.Linear(
                self.input_features,
                self.heads * self.head_dim,
                bias=False,
                device="cuda",
                dtype=torch.bfloat16,
            )
            projection.weight = torch.nn.Parameter(weight, requires_grad=False)
            projections.append(projection)
        self.query, self.key, self.value = projections
        self.query_norm = torch.nn.Parameter(
            torch.rand(self.head_dim, device="cuda", dtype=torch.float32).add_(0.5).bfloat16(),
            requires_grad=False,
        )
        self.key_norm = torch.nn.Parameter(
            torch.rand(self.head_dim, device="cuda", dtype=torch.float32).add_(0.5).bfloat16(),
            requires_grad=False,
        )
        angles = torch.rand(
            self.sequence_length,
            self.rotary_dim,
            device="cuda",
            dtype=torch.float32,
        ).mul_(2 * torch.pi)
        cos = angles.cos()
        sin = angles.sin()
        if strided_rope:
            cos = torch.stack((cos, cos), dim=-1)[..., 0]
            sin = torch.stack((sin, sin), dim=-1)[..., 0]
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self.sparse_attention = SparsePiperAttention((0.5, 1.0), routing=routing)

    def set_activation_dtype(self, dtype: torch.dtype) -> None:
        for projection in self.modules():
            if isinstance(projection, torch.nn.Linear):
                projection.weight = torch.nn.Parameter(
                    projection.weight.to(dtype), requires_grad=False
                )
        for name in ("query_norm", "key_norm"):
            setattr(
                self, name, torch.nn.Parameter(getattr(self, name).to(dtype), requires_grad=False)
            )

    def set_projection_bias(self, dtype: torch.dtype) -> None:
        for projection in (self.query, self.key, self.value):
            projection.bias = torch.nn.Parameter(
                torch.randn(projection.out_features, device="cuda", dtype=dtype),
                requires_grad=False,
            )

    def _norm_rope(self, projected: torch.Tensor, norm: torch.Tensor | None) -> torch.Tensor:
        normalized = F.rms_norm(
            projected.view(
                self.batch,
                self.sequence_length,
                self.heads,
                self.head_dim,
            ),
            (self.head_dim,),
            norm,
            1e-5,
        )
        rotary = normalized[..., : self.rotary_dim]
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        cos = self.cos.to(projected.dtype)[None, :, None, :]
        sin = self.sin.to(projected.dtype)[None, :, None, :]
        rotary = rotary * cos + rotated * sin
        return torch.cat((rotary, normalized[..., self.rotary_dim :]), dim=-1).contiguous()

    def _project_inputs(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query = self._norm_rope(self.query(hidden_states), self.query_norm)
        key = self._norm_rope(self.key(hidden_states), self.key_norm)
        value = self.value(hidden_states).view(
            self.batch,
            self.sequence_length,
            self.heads,
            self.head_dim,
        )
        return query, key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_lengths: torch.Tensor | None = None,
        sparse_query_blocks: int | None = None,
        force_tile_ids: torch.Tensor | None = None,
        force_tile_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query, key, value = self._project_inputs(hidden_states)
        return self.sparse_attention(
            query,
            key,
            value,
            sparse_key_blocks=self.sparse_key_blocks,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            force_tile_ids=force_tile_ids,
            force_tile_counts=force_tile_counts,
        )


class _CoarseSparseProjectionAttention(_SparseProjectionAttention):
    coarse_scale = 0.125
    coarse_key_blocks = 3

    def __init__(
        self,
        *,
        sparse_routing: str,
        coarse_routing: str | None = None,
        coarse_key_blocks: int | None = None,
        **geometry: Unpack[_AttentionGeometry],
    ) -> None:
        super().__init__(routing=sparse_routing, **geometry)
        self.coarse_routing = sparse_routing if coarse_routing is None else coarse_routing
        if coarse_key_blocks is not None:
            self.coarse_key_blocks = coarse_key_blocks

    def forward(
        self,
        hidden_states: torch.Tensor,
        coarse_gate: torch.Tensor,
        block_lengths: torch.Tensor | None = None,
        sparse_query_blocks: int | None = None,
        force_tile_ids: torch.Tensor | None = None,
        force_tile_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query, key, value = self._project_inputs(hidden_states)
        fine_output = self.sparse_attention(
            query,
            key,
            value,
            sparse_key_blocks=self.sparse_key_blocks,
            block_lengths=block_lengths,
            sparse_query_blocks=sparse_query_blocks,
            force_tile_ids=force_tile_ids,
            force_tile_counts=force_tile_counts,
        )
        coarse_output = sparse_piper_coarse_residual(
            query,
            key,
            value,
            coarse_gate,
            routing=self.coarse_routing,
            coarse_key_blocks=self.coarse_key_blocks,
            coarse_scale=self.coarse_scale,
            block_lengths=block_lengths,
        )
        return fine_output + coarse_output


class _DynamicSparseProjectionAttention(_SparseProjectionAttention):
    def _dynamic_norm_rope(
        self,
        projected: torch.Tensor,
        norm: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        batch, sequence, _features = projected.shape
        normalized = F.rms_norm(
            projected.view(batch, sequence, self.heads, self.head_dim),
            (self.head_dim,),
            norm,
            1e-5,
        )
        rotary_dim = cos.shape[1]
        rotary = normalized[..., :rotary_dim]
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        rotary = rotary * cos.to(torch.bfloat16)[None, :, None, :]
        rotary = rotary + rotated * sin.to(torch.bfloat16)[None, :, None, :]
        return torch.cat((rotary, normalized[..., rotary_dim:]), dim=-1).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sparse_key_blocks: int,
        force_tile_ids: torch.Tensor | None = None,
        force_tile_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, sequence, _features = hidden_states.shape
        query = self._dynamic_norm_rope(
            self.query(hidden_states),
            self.query_norm,
            cos,
            sin,
        )
        key = self._dynamic_norm_rope(
            self.key(hidden_states),
            self.key_norm,
            cos,
            sin,
        )
        value = self.value(hidden_states).view(batch, sequence, self.heads, self.head_dim)
        return self.sparse_attention(
            query,
            key,
            value,
            sparse_key_blocks=sparse_key_blocks,
            force_tile_ids=force_tile_ids,
            force_tile_counts=force_tile_counts,
        )


class _DynamicCoarseSparseProjectionAttention(_DynamicSparseProjectionAttention):
    coarse_scale = 0.125

    def __init__(self) -> None:
        super().__init__()
        self.sparse_attention = SparsePiperAttention((0.5, 1.0), routing="mean")

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sparse_key_blocks: int,
        coarse_gate: torch.Tensor,
        coarse_key_blocks: int | None = None,
        force_tile_ids: torch.Tensor | None = None,
        force_tile_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, sequence, _features = hidden_states.shape
        query = self._dynamic_norm_rope(
            self.query(hidden_states),
            self.query_norm,
            cos,
            sin,
        )
        key = self._dynamic_norm_rope(
            self.key(hidden_states),
            self.key_norm,
            cos,
            sin,
        )
        value = self.value(hidden_states).view(batch, sequence, self.heads, self.head_dim)
        fine_output = self.sparse_attention(
            query,
            key,
            value,
            sparse_key_blocks=sparse_key_blocks,
            force_tile_ids=force_tile_ids,
            force_tile_counts=force_tile_counts,
        )
        coarse_output = sparse_piper_coarse_residual(
            query,
            key,
            value,
            coarse_gate,
            routing="mean",
            coarse_key_blocks=(
                (sequence + 63) // 64 if coarse_key_blocks is None else coarse_key_blocks
            ),
            coarse_scale=self.coarse_scale,
        )
        return fine_output + coarse_output


def _make_output_projection(
    input_features: int,
    output_features: int,
    *,
    bias: bool,
    bias_dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Linear:
    projection = torch.nn.Linear(
        input_features,
        output_features,
        bias=bias,
        device="cuda",
        dtype=torch.bfloat16,
    )
    weight = ConvRotInt8Tensor.from_quantized(
        torch.randint(
            -127,
            128,
            (output_features, input_features),
            device="cuda",
            dtype=torch.int8,
        ),
        torch.rand(
            output_features,
            1,
            device="cuda",
            dtype=torch.float32,
        )
        .mul_(0.01)
        .add_(0.001),
        group_size=256 if input_features % 256 == 0 else 64,
    )
    projection.weight = torch.nn.Parameter(weight, requires_grad=False)
    if projection.bias is not None:
        projection.bias = torch.nn.Parameter(
            projection.bias.to(bias_dtype),
            requires_grad=False,
        )
    return projection


class _SparseProjectionAttentionOutput(_SparseProjectionAttention):
    output_features = 320

    def __init__(
        self,
        *,
        escape_attention: bool = False,
        bias_dtype: torch.dtype = torch.bfloat16,
        **geometry: Unpack[_AttentionGeometry],
    ) -> None:
        super().__init__(**geometry)
        self.output = _make_output_projection(
            self.heads * self.head_dim,
            self.output_features,
            bias=True,
            bias_dtype=bias_dtype,
        )
        self.escape_attention = escape_attention

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_lengths: torch.Tensor | None = None,
        sparse_query_blocks: int | None = None,
        force_tile_ids: torch.Tensor | None = None,
        force_tile_counts: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        attention = super().forward(
            hidden_states,
            block_lengths,
            sparse_query_blocks,
            force_tile_ids=force_tile_ids,
            force_tile_counts=force_tile_counts,
        )
        projected = self.output(
            attention.reshape(
                self.batch,
                self.sequence_length,
                self.heads * self.head_dim,
            )
        )
        return (projected, attention) if self.escape_attention else projected


class _MeanPoolSparseProjectionAttentionOutput(_SparseProjectionAttentionOutput):
    def __init__(self) -> None:
        super().__init__()
        self.sparse_attention = SparsePiperAttention((0.5, 1.0), routing="mean")


class _CoarseSparseProjectionAttentionOutput(_CoarseSparseProjectionAttention):
    output_features = 320

    def __init__(self, *, routing: str, **geometry: Unpack[_CoarseAttentionGeometry]) -> None:
        super().__init__(sparse_routing=routing, **geometry)
        self.output = _make_output_projection(
            self.heads * self.head_dim,
            self.output_features,
            bias=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        coarse_gate: torch.Tensor,
        block_lengths: torch.Tensor | None = None,
        sparse_query_blocks: int | None = None,
        force_tile_ids: torch.Tensor | None = None,
        force_tile_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention = super().forward(
            hidden_states,
            coarse_gate,
            block_lengths,
            sparse_query_blocks,
            force_tile_ids=force_tile_ids,
            force_tile_counts=force_tile_counts,
        )
        return self.output(
            attention.reshape(
                self.batch,
                self.sequence_length,
                self.heads * self.head_dim,
            )
        )


class _ProjectedGateCoarseSparseAttentionOutput(_CoarseSparseProjectionAttentionOutput):
    """Canonical VSA region whose coarse gate is another ConvRot INT8 linear."""

    def __init__(self, *, routing: str, **geometry: Unpack[_CoarseAttentionGeometry]) -> None:
        super().__init__(routing=routing, **geometry)
        self.gate = _make_output_projection(
            self.input_features,
            self.heads * self.head_dim,
            bias=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_lengths: torch.Tensor | None = None,
        sparse_query_blocks: int | None = None,
        force_tile_ids: torch.Tensor | None = None,
        force_tile_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        coarse_gate = self.gate(hidden_states).reshape(
            self.batch,
            self.sequence_length,
            self.heads,
            self.head_dim,
        )
        attention = _CoarseSparseProjectionAttention.forward(
            self,
            hidden_states,
            coarse_gate,
            block_lengths,
            sparse_query_blocks,
            force_tile_ids=force_tile_ids,
            force_tile_counts=force_tile_counts,
        )
        return self.output(attention.flatten(2))


class _DynamicSparseProjectionAttentionOutput(_DynamicSparseProjectionAttention):
    output_features = 320

    def __init__(self) -> None:
        super().__init__()
        self.output = _make_output_projection(
            self.heads * self.head_dim,
            self.output_features,
            bias=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sparse_key_blocks: int,
        force_tile_ids: torch.Tensor | None = None,
        force_tile_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention = super().forward(
            hidden_states,
            cos,
            sin,
            sparse_key_blocks,
            force_tile_ids=force_tile_ids,
            force_tile_counts=force_tile_counts,
        )
        return self.output(
            attention.reshape(
                hidden_states.shape[0],
                hidden_states.shape[1],
                self.heads * self.head_dim,
            )
        )


def _run_explicit_fused_projection(  # noqa: PLR0913
    model: _DynamicSparseProjectionAttention | _SparseProjectionAttention,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    sparse_key_blocks: int,
    *,
    coarse_gate: torch.Tensor | None = None,
    coarse_scale: float | None = None,
    coarse_key_blocks: int | None = None,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    force_tile_ids: torch.Tensor | None = None,
    force_tile_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    ensure_convrot_int8_linear_ops()
    query_input, key_input, value_input = (
        torch.ops.piper_kernels.convrot_int8_prepare_input(
            hidden_states,
            projection.weight.group_size,
            input_scale=projection.weight.act_per_tensor_scale,
        )
        for projection in (model.query, model.key, model.value)
    )
    routing_mode = model.sparse_attention._routing_mode
    query = torch.ops.piper_kernels.convrot_int8_sparse_piper_project_query.default(
        *query_input,
        model.query.weight.qdata,
        model.query.weight.scale,
        model.query_norm,
        cos,
        sin,
        1e-5,
        model.head_dim**-0.5,
        routing_mode,
        block_lengths,
        head_dim=model.head_dim,
        bias=model.query.bias,
    )
    key = torch.ops.piper_kernels.convrot_int8_sparse_piper_project_key.default(
        *key_input,
        model.key.weight.qdata,
        model.key.weight.scale,
        model.key_norm,
        cos,
        sin,
        1e-5,
        routing_mode,
        block_lengths,
        head_dim=model.head_dim,
        bias=model.key.bias,
    )
    projection_arguments = (
        *value_input,
        model.value.weight.qdata,
        model.value.weight.scale,
    )
    value_format = int(
        ValueFormat.AMD_WMMA if torch.version.hip is not None else ValueFormat.TRANSPOSED
    )
    value = torch.ops.piper_kernels.convrot_int8_sparse_piper_project_value.default(
        *projection_arguments,
        block_lengths,
        model.head_dim,
        bias=model.value.bias,
        value_format=value_format,
    )
    if coarse_gate is None:
        return torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default(
            *query,
            *key,
            *value,
            model.sparse_attention._ratio_profile,
            sparse_key_blocks,
            hidden_states.shape[1],
            routing_mode,
            block_lengths,
            sparse_query_blocks,
            output_dtype=hidden_states.dtype,
            force_tile_ids=force_tile_ids,
            force_tile_counts=force_tile_counts,
        )
    assert coarse_scale is not None
    assert coarse_key_blocks is not None
    return torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default(
        *query,
        *key,
        *value,
        model.sparse_attention._ratio_profile,
        sparse_key_blocks,
        hidden_states.shape[1],
        routing_mode,
        block_lengths,
        sparse_query_blocks,
        coarse_gate=coarse_gate,
        coarse_scale=coarse_scale,
        coarse_key_blocks=coarse_key_blocks,
        output_dtype=hidden_states.dtype,
        force_tile_ids=force_tile_ids,
        force_tile_counts=force_tile_counts,
    )


def _run_explicit_attention_output(  # noqa: PLR0913
    model: _DynamicSparseProjectionAttentionOutput | _SparseProjectionAttentionOutput,
    hidden_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    sparse_key_blocks: int,
    *,
    coarse_gate: torch.Tensor | None = None,
    coarse_scale: float | None = None,
    coarse_key_blocks: int | None = None,
    block_lengths: torch.Tensor | None = None,
    sparse_query_blocks: int | None = None,
    force_tile_ids: torch.Tensor | None = None,
    force_tile_counts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    attention = _run_explicit_fused_projection(
        model,
        hidden_states,
        cos,
        sin,
        sparse_key_blocks,
        coarse_gate=coarse_gate,
        coarse_scale=coarse_scale,
        coarse_key_blocks=coarse_key_blocks,
        block_lengths=block_lengths,
        sparse_query_blocks=sparse_query_blocks,
        force_tile_ids=force_tile_ids,
        force_tile_counts=force_tile_counts,
    )
    projected = torch.ops.piper_kernels.convrot_int8_linear.default(
        attention.reshape(
            hidden_states.shape[0],
            hidden_states.shape[1],
            model.heads * model.head_dim,
        ),
        model.output.weight.qdata,
        model.output.weight.scale,
        model.output.bias,
        model.output.weight.group_size,
        None,
        model.output.weight.act_per_tensor_scale,
    )
    return projected, attention


def test_compile_options_merge_attention_without_duplication() -> None:
    options = compile_options({"max_autotune": True}, attention=True)
    assert options["max_autotune"] is True
    passes = options[_POST_GRAD_PRE_PASS]
    assert isinstance(passes, tuple)
    assert len(passes) == 1
    assert compile_options(compile_options(), attention=True) == compile_options(attention=True)
    assert compile_options(options, attention=True) == options


def test_compile_options_preserve_unrelated_pass_order() -> None:
    before_convrot = object()
    after_convrot = object()
    residual_pass = compile_options(residual_updates=True)[_POST_GRAD_PRE_PASS][0]  # type: ignore[index]
    options = compile_options(
        {_POST_GRAD_PRE_PASS: (before_convrot, residual_pass, after_convrot)},
        attention=True,
    )
    expected = compile_options(attention=True, residual_updates=True)[_POST_GRAD_PRE_PASS][0]  # type: ignore[index]
    assert options[_POST_GRAD_PRE_PASS] == (before_convrot, expected, after_convrot)
    assert compile_options(options, attention=True) == options


@pytest.mark.gpu
@pytest.mark.skipif(
    not projection_available(),
    reason="requires fused sparse projection support",
)
@pytest.mark.parametrize(
    "head_dim",
    [
        pytest.param(
            64,
            marks=pytest.mark.skipif(
                not projection_available(64), reason="requires D64 fused sparse projection support"
            ),
        ),
        128,
    ],
)
def test_compile_options_fuse_sparse_piper_projection_region(head_dim: int) -> None:
    torch.manual_seed(701)
    model = _SparseProjectionAttention(head_dim=head_dim).eval()
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))
    with torch.no_grad():
        torch._dynamo.reset()
        expected = torch.compile(model, fullgraph=True)(hidden_states)
        torch._dynamo.reset()
        actual = torch.compile(
            model,
            fullgraph=True,
            options=options,
        )(hidden_states)

    difference = actual.float() - expected.float()
    relative_l2 = difference.norm() / expected.float().norm()
    assert relative_l2 < 0.025
    assert capture.targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == 1
    assert (
        capture.targets.count(
            torch.ops.piper_kernels.convrot_int8_sparse_piper_project_query.default
        )
        == 1
    )
    assert (
        capture.targets.count(torch.ops.piper_kernels.convrot_int8_sparse_piper_project_key.default)
        == 1
    )
    assert (
        capture.targets.count(
            torch.ops.piper_kernels.convrot_int8_sparse_piper_project_value.default
        )
        == 1
    )
    assert (
        capture.targets.count(torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default)
        == 1
    )
    assert torch.ops.piper_kernels.convrot_int8_linear.default not in capture.targets
    assert torch.ops.piper_kernels.sparse_piper_attention.default not in capture.targets


@pytest.mark.gpu
@pytest.mark.skipif(
    not projection_available(),
    reason="requires fused sparse projection support",
)
@pytest.mark.parametrize("routing", ["mean", "minmax"])
def test_projection_fusion_respects_internal_block_lengths(routing: str) -> None:
    torch.manual_seed(703)
    model = _SparseProjectionAttention(routing=routing).eval()
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    block_lengths = torch.tensor([64, 17, 51], device="cuda", dtype=torch.int32)
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))

    with torch.no_grad():
        expected = _run_explicit_fused_projection(
            model,
            hidden_states,
            model.cos,
            model.sin,
            model.sparse_key_blocks,
            block_lengths=block_lengths,
        )
        torch._dynamo.reset()
        actual = torch.compile(
            model,
            fullgraph=True,
            options=options,
        )(hidden_states, block_lengths)

    assert_fusion_output_close(actual, expected)
    assert (
        capture.targets.count(torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default)
        == 1
    )
    assert torch.ops.piper_kernels.sparse_piper_attention.default not in capture.targets


@pytest.mark.gpu
@pytest.mark.skipif(
    not projection_available(),
    reason="requires fused sparse projection support",
)
@pytest.mark.parametrize("routing", ["mean", "minmax"])
def test_compile_options_fuse_sparse_piper_coarse_residual(routing: str) -> None:
    torch.manual_seed(713)
    model = _CoarseSparseProjectionAttention(sparse_routing=routing).eval()
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    coarse_gate = torch.randn(
        model.batch,
        model.sequence_length,
        model.heads,
        model.head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))

    with torch.no_grad():
        semantic = model(hidden_states, coarse_gate)
        expected = _run_explicit_fused_projection(
            model,
            hidden_states,
            model.cos,
            model.sin,
            model.sparse_key_blocks,
            coarse_gate=coarse_gate,
            coarse_scale=model.coarse_scale,
            coarse_key_blocks=model.coarse_key_blocks,
        )
        torch._dynamo.reset()
        actual = torch.compile(
            model,
            fullgraph=True,
            options=options,
        )(hidden_states, coarse_gate)

    assert_fusion_output_close(actual, expected)
    relative_l2 = (actual.float() - semantic.float()).norm() / semantic.float().norm()
    assert relative_l2 < 0.025
    assert (
        capture.targets.count(
            torch.ops.piper_kernels.convrot_int8_sparse_piper_project_value.default
        )
        == 1
    )
    assert (
        capture.targets.count(torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default)
        == 1
    )
    absent_targets = (
        torch.ops.piper_kernels.convrot_int8_linear.default,
        torch.ops.piper_kernels.sparse_piper_attention.default,
        torch.ops.piper_kernels.sparse_piper_coarse_residual.default,
    )
    assert all(target not in capture.targets for target in absent_targets)


@pytest.mark.gpu
@pytest.mark.skipif(
    not projection_available(),
    reason="requires fused sparse projection support",
)
@pytest.mark.parametrize("routing", ["mean", "minmax"])
def test_coarse_projection_fusion_respects_internal_block_lengths(routing: str) -> None:
    torch.manual_seed(715)
    model = _CoarseSparseProjectionAttention(sparse_routing=routing).eval()
    block_lengths = torch.tensor([64, 17, 51], device="cuda", dtype=torch.int32)
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    valid_rows = torch.arange(model.sequence_length, device="cuda") % 64
    valid_rows = valid_rows < block_lengths.repeat_interleave(64)
    hidden_states[:, ~valid_rows] = torch.randn_like(hidden_states[:, ~valid_rows]).mul_(100)
    coarse_gate = torch.randn(
        model.batch,
        model.sequence_length,
        model.heads,
        model.head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))

    with torch.no_grad():
        semantic = model(hidden_states, coarse_gate, block_lengths)
        expected = _run_explicit_fused_projection(
            model,
            hidden_states,
            model.cos,
            model.sin,
            model.sparse_key_blocks,
            coarse_gate=coarse_gate,
            coarse_scale=model.coarse_scale,
            coarse_key_blocks=model.coarse_key_blocks,
            block_lengths=block_lengths,
        )
        torch._dynamo.reset()
        actual = torch.compile(
            model,
            fullgraph=True,
            options=options,
        )(hidden_states, coarse_gate, block_lengths)

    assert_fusion_output_close(actual, expected)
    relative_l2 = (
        actual[:, valid_rows].float() - semantic[:, valid_rows].float()
    ).norm() / semantic[:, valid_rows].float().norm()
    assert relative_l2 < 0.025
    assert (
        capture.targets.count(torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default)
        == 1
    )
    assert torch.ops.piper_kernels.sparse_piper_attention.default not in capture.targets
    assert torch.ops.piper_kernels.sparse_piper_coarse_residual.default not in capture.targets


@pytest.mark.gpu
@pytest.mark.skipif(
    not projection_available(),
    reason="requires fused sparse projection support",
)
def test_padded_coarse_fusion_reuses_graph_for_changed_block_lengths() -> None:
    torch.manual_seed(716)
    model = _CoarseSparseProjectionAttention(sparse_routing="mean").eval()
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    coarse_gate = torch.randn(
        model.batch,
        model.sequence_length,
        model.heads,
        model.head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))
    compiled = torch.compile(model, fullgraph=True, options=options)

    with torch.no_grad():
        for lengths in ([64, 17, 51], [33, 64, 11]):
            block_lengths = torch.tensor(lengths, device="cuda", dtype=torch.int32)
            expected = _run_explicit_fused_projection(
                model,
                hidden_states,
                model.cos,
                model.sin,
                model.sparse_key_blocks,
                coarse_gate=coarse_gate,
                coarse_scale=model.coarse_scale,
                coarse_key_blocks=model.coarse_key_blocks,
                block_lengths=block_lengths,
            )
            actual = compiled(hidden_states, coarse_gate, block_lengths)
            assert_fusion_output_close(actual, expected)

    assert capture.calls == 1


@pytest.mark.gpu
@pytest.mark.skipif(
    not projection_available(),
    reason="requires fused sparse projection support",
)
def test_coarse_residual_fusion_fails_closed_for_mismatched_routing() -> None:
    torch.manual_seed(717)
    model = _CoarseSparseProjectionAttention(
        sparse_routing="minmax",
        coarse_routing="mean",
    ).eval()
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    coarse_gate = torch.randn(
        model.batch,
        model.sequence_length,
        model.heads,
        model.head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))

    with torch.no_grad():
        torch._dynamo.reset()
        expected = torch.compile(model, fullgraph=True)(hidden_states, coarse_gate)
        torch._dynamo.reset()
        actual = torch.compile(
            model,
            fullgraph=True,
            options=options,
        )(hidden_states, coarse_gate)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert (
        torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default not in capture.targets
    )
    assert capture.targets.count(torch.ops.piper_kernels.sparse_piper_attention.default) == 1
    assert capture.targets.count(torch.ops.piper_kernels.sparse_piper_coarse_residual.default) == 1


@pytest.mark.gpu
@pytest.mark.skipif(
    not output_available(),
    reason="requires fused sparse output support",
)
@pytest.mark.parametrize(
    "head_dim",
    [
        pytest.param(
            64,
            marks=pytest.mark.skipif(
                not projection_available(64), reason="requires D64 fused sparse projection support"
            ),
        ),
        128,
    ],
)
@pytest.mark.parametrize(
    ("dtype", "affine", "qkv_bias"),
    [
        (torch.float16, True, True),
        (torch.float16, False, False),
        (torch.bfloat16, True, False),
        (torch.bfloat16, False, True),
        (torch.float32, True, True),
        (torch.float32, False, False),
    ],
)
def test_compile_options_fuse_attention_output_boundary(
    qkv_bias: bool, affine: bool, head_dim: int, dtype: torch.dtype
) -> None:
    # Keep every parameter pair; test_query/test_key/test_value cover the full
    # bias/norm numerical matrix without repeating whole-graph compilation.
    torch.manual_seed(719)
    model = _SparseProjectionAttentionOutput(bias_dtype=torch.float32, head_dim=head_dim).eval()
    model.set_activation_dtype(dtype)
    if qkv_bias:
        model.set_projection_bias(dtype)
    if not affine:
        model.query_norm = None
        model.key_norm = None
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=dtype,
    )
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))

    with torch.no_grad():
        expected, _attention = _run_explicit_attention_output(
            model,
            hidden_states,
            model.cos,
            model.sin,
            model.sparse_key_blocks,
        )
        torch._dynamo.reset()
        actual = torch.compile(
            model,
            fullgraph=True,
            options=options,
        )(hidden_states)

    assert actual.dtype is dtype
    assert_fusion_output_close(actual, expected)
    assert (
        capture.targets.count(
            torch.ops.piper_kernels.convrot_int8_sparse_piper_projected_query_attention_output.default
        )
        == 1
    )
    assert (
        torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default not in capture.targets
    )
    assert torch.ops.piper_kernels.convrot_int8_linear.default not in capture.targets


@pytest.mark.gpu
@pytest.mark.skipif(
    not output_available(),
    reason="requires fused sparse output support",
)
def test_compile_fuses_padded_mixed_query_attention_output() -> None:
    torch.manual_seed(722)
    model = _SparseProjectionAttentionOutput().eval()
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    block_lengths = torch.tensor([64, 17, 51], device="cuda", dtype=torch.int32)
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))

    with torch.no_grad():
        expected, _attention = _run_explicit_attention_output(
            model,
            hidden_states,
            model.cos,
            model.sin,
            model.sparse_key_blocks,
            block_lengths=block_lengths,
            sparse_query_blocks=2,
        )
        torch._dynamo.reset()
        actual = torch.compile(
            model,
            fullgraph=True,
            options=options,
        )(hidden_states, block_lengths, 2)

    assert_fusion_output_close(actual, expected)
    assert (
        capture.targets.count(
            torch.ops.piper_kernels.convrot_int8_sparse_piper_projected_query_attention_output.default
        )
        == 1
    )
    assert (
        torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default not in capture.targets
    )
    assert torch.ops.piper_kernels.convrot_int8_linear.default not in capture.targets


@pytest.mark.gpu
@pytest.mark.skipif(
    not output_available(),
    reason="requires fused sparse output support",
)
def test_compile_options_fuse_mean_pool_attention_and_output() -> None:
    torch.manual_seed(720)
    model = _MeanPoolSparseProjectionAttentionOutput().eval()
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))

    with torch.no_grad():
        expected, _attention = _run_explicit_attention_output(
            model,
            hidden_states,
            model.cos,
            model.sin,
            model.sparse_key_blocks,
        )
        torch._dynamo.reset()
        actual = torch.compile(
            model,
            fullgraph=True,
            options=options,
        )(hidden_states)

    assert_fusion_output_close(actual, expected)
    assert (
        torch.ops.piper_kernels.convrot_int8_sparse_piper_project_query.default
        not in capture.targets
    )
    assert (
        capture.targets.count(torch.ops.piper_kernels.convrot_int8_sparse_piper_project_key.default)
        == 1
    )
    assert (
        capture.targets.count(
            torch.ops.piper_kernels.convrot_int8_sparse_piper_projected_query_attention_output.default
        )
        == 1
    )
    assert (
        torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default not in capture.targets
    )
    assert torch.ops.piper_kernels.convrot_int8_linear.default not in capture.targets


@pytest.mark.gpu
@pytest.mark.skipif(
    not output_available(),
    reason="requires fused sparse output support",
)
@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize(
    "head_dim",
    [
        pytest.param(
            64,
            marks=pytest.mark.skipif(
                not projection_available(64), reason="requires D64 fused sparse projection support"
            ),
        ),
        128,
    ],
)
def test_compile_fuses_every_bounded_attention_feature(head_dim: int, routing: str) -> None:
    torch.manual_seed(721)
    model = _CoarseSparseProjectionAttentionOutput(routing=routing, head_dim=head_dim).eval()
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    coarse_gate = torch.randn(
        model.batch,
        model.sequence_length,
        model.heads,
        model.head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))
    torch._dynamo.reset()
    compiled = torch.compile(model, fullgraph=True, options=options)

    with torch.no_grad():
        for lengths in ([64, 17, 51], [33, 64, 11]):
            block_lengths = torch.tensor(lengths, device="cuda", dtype=torch.int32)
            expected, _attention = _run_explicit_attention_output(
                model,
                hidden_states,
                model.cos,
                model.sin,
                model.sparse_key_blocks,
                coarse_gate=coarse_gate,
                coarse_scale=model.coarse_scale,
                coarse_key_blocks=model.coarse_key_blocks,
                block_lengths=block_lengths,
                sparse_query_blocks=2,
            )
            actual = compiled(hidden_states, coarse_gate, block_lengths, 2)
            assert_fusion_output_close(actual, expected)

    assert capture.calls == 1
    assert (
        capture.targets.count(
            torch.ops.piper_kernels.convrot_int8_sparse_piper_projected_query_attention_output.default
        )
        == 1
    )
    absent_targets = (
        torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default,
        torch.ops.piper_kernels.convrot_int8_linear.default,
    )
    assert all(target not in capture.targets for target in absent_targets)


@pytest.mark.gpu
@pytest.mark.skipif(
    not output_available(),
    reason="requires fused sparse output support",
)
@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize(
    ("dtype", "query_affine", "sequence_length"),
    [
        (torch.float16, True, 8256),
        (torch.float16, False, 512),
        (torch.bfloat16, True, 512),
        (torch.bfloat16, False, 8256),
        (torch.float32, True, 8256),
        (torch.float32, False, 512),
    ],
)
def test_compile_lifetime_chunks_a_projected_coarse_gate(
    query_affine: bool,
    dtype: torch.dtype,
    routing: str,
    sequence_length: int,
) -> None:
    # Keep every parameter pair across single-chunk (512) and multi-chunk (8256) graphs.
    torch.manual_seed(725)
    model = _ProjectedGateCoarseSparseAttentionOutput(
        routing=routing, sequence_length=sequence_length
    ).eval()
    model.set_activation_dtype(dtype)
    model.set_projection_bias(dtype)
    if not query_affine:
        model.query_norm = None
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=dtype,
    )
    coarse_gate = model.gate(hidden_states).reshape(
        model.batch,
        model.sequence_length,
        model.heads,
        model.head_dim,
    )
    expected, _attention = _run_explicit_attention_output(
        model,
        hidden_states,
        model.cos,
        model.sin,
        model.sparse_key_blocks,
        coarse_gate=coarse_gate,
        coarse_scale=model.coarse_scale,
        coarse_key_blocks=model.coarse_key_blocks,
    )
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))

    with torch.no_grad():
        torch._dynamo.reset()
        actual = torch.compile(
            model,
            fullgraph=True,
            options=options,
        )(hidden_states)

    assert actual.dtype is dtype
    assert_fusion_output_close(actual, expected)
    assert capture.targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == 1
    assert (
        capture.targets.count(
            torch.ops.piper_kernels.convrot_int8_sparse_piper_projected_query_attention_output.default
        )
        == 1
    )
    absent_targets = (
        torch.ops.piper_kernels.convrot_int8_linear.default,
        torch.ops.piper_kernels.convrot_int8_linear_prepared.default,
        torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default,
    )
    assert all(target not in capture.targets for target in absent_targets)
    if sequence_length == 512:
        # Exercise explicit 8-chunk reuse with explicit query_chunk_rows=64 on 512 tokens.
        attention_launches = []

        def record_attention(meta) -> None:
            if meta.get().get("name") == "_sparse_piper_attention_kernel":
                attention_launches.append(meta.get().get("name"))

        triton.knobs.runtime.launch_enter_hook.add(record_attention)
        try:
            with torch.no_grad():
                ensure_convrot_int8_linear_ops()
                prepared, prepared_scale = (
                    torch.ops.piper_kernels.convrot_int8_prepare_input.default(
                        hidden_states, model.query.weight.group_size, None, None
                    )
                )
                routing_mode = model.sparse_attention._routing_mode
                prepared_key = (
                    torch.ops.piper_kernels.convrot_int8_sparse_piper_project_key.default(
                        prepared,
                        prepared_scale,
                        model.key.weight.qdata,
                        model.key.weight.scale,
                        model.key_norm,
                        model.cos,
                        model.sin,
                        1e-5,
                        routing_mode,
                        head_dim=model.head_dim,
                        bias=model.key.bias,
                    )
                )
                value_format = int(
                    ValueFormat.AMD_WMMA
                    if torch.version.hip is not None
                    else ValueFormat.TRANSPOSED
                )
                prepared_value = (
                    torch.ops.piper_kernels.convrot_int8_sparse_piper_project_value.default(
                        prepared,
                        prepared_scale,
                        model.value.weight.qdata,
                        model.value.weight.scale,
                        None,
                        model.head_dim,
                        bias=model.value.bias,
                        value_format=value_format,
                    )
                )
                ops = torch.ops.piper_kernels
                chunked = ops.convrot_int8_sparse_piper_projected_query_attention_output.default(
                    prepared,
                    prepared_scale,
                    model.query.weight.qdata,
                    model.query.weight.scale,
                    model.query_norm,
                    model.cos,
                    model.sin,
                    1e-5,
                    model.head_dim**-0.5,
                    *prepared_key,
                    *prepared_value,
                    model.sparse_attention._ratio_profile,
                    model.sparse_key_blocks,
                    model.sequence_length,
                    routing_mode,
                    model.output.weight.qdata,
                    model.output.weight.scale,
                    model.output.bias,
                    model.output.weight.group_size,
                    64,
                    coarse_scale=model.coarse_scale,
                    coarse_key_blocks=model.coarse_key_blocks,
                    gate_input=prepared,
                    gate_input_scale=prepared_scale,
                    gate_weight_qdata=model.gate.weight.qdata,
                    gate_weight_scale=model.gate.weight.scale,
                    gate_bias=model.gate.bias,
                    query_bias=model.query.bias,
                    output_dtype=dtype,
                )
                torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(record_attention)
        assert len(attention_launches) == 8
        assert_fusion_output_close(chunked, expected)


@pytest.mark.gpu
@pytest.mark.skipif(
    not output_available(),
    reason="requires fused sparse output support",
)
def test_attention_output_fusion_fails_closed_when_attention_escapes() -> None:
    torch.manual_seed(727)
    model = _SparseProjectionAttentionOutput(escape_attention=True).eval()
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))

    with torch.no_grad():
        expected_projected, expected_attention = _run_explicit_attention_output(
            model,
            hidden_states,
            model.cos,
            model.sin,
            model.sparse_key_blocks,
        )
        torch._dynamo.reset()
        actual_projected, actual_attention = torch.compile(
            model,
            fullgraph=True,
            options=options,
        )(hidden_states)

    assert_fusion_output_close(actual_projected, expected_projected)
    assert_fusion_output_close(actual_attention, expected_attention)
    assert (
        torch.ops.piper_kernels.convrot_int8_sparse_piper_projected_query_attention_output.default
        not in capture.targets
    )
    assert (
        capture.targets.count(torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default)
        == 1
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not projection_available(),
    reason="requires fused sparse projection support",
)
def test_fused_projection_reuses_one_dynamic_shape_route_capacity_graph() -> None:
    torch.manual_seed(709)
    model = _DynamicSparseProjectionAttention().eval()
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))
    compiled = torch.compile(
        model,
        dynamic=True,
        fullgraph=True,
        options=options,
    )

    with _reset_attention_kernel_cache() as attention_kernel, torch.no_grad():
        cases = (
            (192, 2),
            (193, 2),
            (256, 2),
            (256, 3),
            (257, 3),
            (1024, 8),
            (1024, 9),
        )
        for sequence, sparse_key_blocks in cases:
            hidden_states = torch.randn(
                model.batch,
                sequence,
                model.input_features,
                device="cuda",
                dtype=torch.bfloat16,
            )
            angles = torch.rand(
                sequence,
                model.rotary_dim,
                device="cuda",
                dtype=torch.float32,
            ).mul_(2 * torch.pi)
            cos = angles.cos().contiguous()
            sin = angles.sin().contiguous()
            expected = _run_explicit_fused_projection(
                model,
                hidden_states,
                cos,
                sin,
                sparse_key_blocks,
            )
            output = compiled(
                hidden_states,
                cos,
                sin,
                sparse_key_blocks,
            )
            assert output.shape == (model.batch, sequence, model.heads, model.head_dim)
            assert bool(torch.isfinite(output).all())
            assert_fusion_output_close(output, expected)

    assert capture.calls == 1
    assert (
        capture.targets.count(torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default)
        == 1
    )
    # The dynamic Dynamo graph must not add a device kernel per sequence length.
    assert _compiled_specialization_count(attention_kernel) == _expected_specialization_count(cases)


@pytest.mark.gpu
@pytest.mark.skipif(
    not projection_available(),
    reason="requires fused sparse projection support",
)
def test_fused_coarse_projection_reuses_one_dynamic_shape_graph() -> None:
    torch.manual_seed(711)
    model = _DynamicCoarseSparseProjectionAttention().eval()
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))
    compiled = torch.compile(
        model,
        dynamic=True,
        fullgraph=True,
        options=options,
    )

    cases = ((193, 2), (256, 3), (257, 3))
    with _reset_attention_kernel_cache() as attention_kernel, torch.no_grad():
        for sequence, sparse_key_blocks in cases:
            hidden_states = torch.randn(
                model.batch,
                sequence,
                model.input_features,
                device="cuda",
                dtype=torch.bfloat16,
            )
            coarse_gate = torch.randn(
                model.batch,
                sequence,
                model.heads,
                model.head_dim,
                device="cuda",
                dtype=torch.bfloat16,
            )
            angles = torch.rand(
                sequence,
                model.rotary_dim,
                device="cuda",
                dtype=torch.float32,
            ).mul_(2 * torch.pi)
            cos = angles.cos().contiguous()
            sin = angles.sin().contiguous()
            expected = _run_explicit_fused_projection(
                model,
                hidden_states,
                cos,
                sin,
                sparse_key_blocks,
                coarse_gate=coarse_gate,
                coarse_scale=model.coarse_scale,
                coarse_key_blocks=(sequence + 63) // 64,
            )
            actual = compiled(
                hidden_states,
                cos,
                sin,
                sparse_key_blocks,
                coarse_gate,
            )
            assert_fusion_output_close(actual, expected)

    assert capture.calls == 1
    assert (
        capture.targets.count(torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default)
        == 1
    )
    # The dynamic Dynamo graph must not add a device kernel per sequence length.
    assert _compiled_specialization_count(attention_kernel) == _expected_specialization_count(cases)


@pytest.mark.gpu
@pytest.mark.skipif(
    not projection_available(),
    reason="requires fused sparse projection support",
)
def test_dynamic_coarse_scope_recompiles_without_invalid_fusion() -> None:
    torch.manual_seed(712)
    model = _DynamicCoarseSparseProjectionAttention().eval()
    sequence = 192
    hidden_states = torch.randn(
        model.batch,
        sequence,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    coarse_gate = torch.randn(
        model.batch,
        sequence,
        model.heads,
        model.head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    angles = torch.rand(
        sequence,
        model.rotary_dim,
        device="cuda",
        dtype=torch.float32,
    ).mul_(2 * torch.pi)
    cos = angles.cos().contiguous()
    sin = angles.sin().contiguous()
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))

    with torch.no_grad():
        expected_narrow = model(
            hidden_states,
            cos,
            sin,
            3,
            coarse_gate,
            2,
        )
        torch._dynamo.reset()
        compiled = torch.compile(
            model,
            dynamic=True,
            fullgraph=True,
            options=options,
        )
        wide = compiled(hidden_states, cos, sin, 2, coarse_gate, 3)
        assert bool(torch.isfinite(wide).all())
        assert capture.calls == 1
        assert (
            torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default in capture.targets
        )

        narrow = compiled(hidden_states, cos, sin, 3, coarse_gate, 2)

    relative_l2 = (narrow.float() - expected_narrow.float()).norm() / expected_narrow.float().norm()
    assert relative_l2 < 0.025
    assert capture.calls == 2
    assert (
        torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default not in capture.targets
    )
    assert torch.ops.piper_kernels.sparse_piper_attention.default in capture.targets
    assert torch.ops.piper_kernels.sparse_piper_coarse_residual.default in capture.targets


@pytest.mark.gpu
@pytest.mark.skipif(
    not output_available(),
    reason="requires fused sparse output support",
)
def test_attention_output_fusion_reuses_one_dynamic_shape_graph() -> None:
    torch.manual_seed(733)
    model = _DynamicSparseProjectionAttentionOutput().eval()
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))
    compiled = torch.compile(
        model,
        dynamic=True,
        fullgraph=True,
        options=options,
    )

    with torch.no_grad():
        # Cross two default chunk boundaries without retracing.
        long_sequence = 2 * output_fusion._DEFAULT_QUERY_CHUNK_ROWS + 1
        for sequence, sparse_key_blocks in ((193, 2), (256, 3), (257, 3), (long_sequence, 120)):
            hidden_states = torch.randn(
                model.batch,
                sequence,
                model.input_features,
                device="cuda",
                dtype=torch.bfloat16,
            )
            angles = torch.rand(
                sequence,
                model.rotary_dim,
                device="cuda",
                dtype=torch.float32,
            ).mul_(2 * torch.pi)
            cos = angles.cos().contiguous()
            sin = angles.sin().contiguous()
            expected, _attention = _run_explicit_attention_output(
                model,
                hidden_states,
                cos,
                sin,
                sparse_key_blocks,
            )
            actual = compiled(hidden_states, cos, sin, sparse_key_blocks)
            assert_fusion_output_close(actual, expected)

    assert capture.calls == 1
    assert (
        capture.targets.count(
            torch.ops.piper_kernels.convrot_int8_sparse_piper_projected_query_attention_output.default
        )
        == 1
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not projection_available(),
    reason="requires fused sparse projection support",
)
def test_sparse_piper_projection_fails_closed_for_strided_rope() -> None:
    torch.manual_seed(703)
    model = _SparseProjectionAttention(strided_rope=True).eval()
    hidden_states = torch.randn(
        model.batch,
        model.sequence_length,
        model.input_features,
        device="cuda",
        dtype=torch.bfloat16,
    )
    capture = TargetCapturePass()
    options = capture.wrap_options(compile_options(attention=True))
    with torch.no_grad():
        torch._dynamo.reset()
        expected = torch.compile(model, fullgraph=True)(hidden_states)
        torch._dynamo.reset()
        actual = torch.compile(
            model,
            fullgraph=True,
            options=options,
        )(hidden_states)

    assert torch.equal(actual, expected)
    assert (
        torch.ops.piper_kernels.sparse_piper_attention_from_quantized.default not in capture.targets
    )
    assert capture.targets.count(torch.ops.piper_kernels.sparse_piper_attention.default) == 1
    assert capture.targets.count(torch.ops.piper_kernels.convrot_int8_linear.default) == 3


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
def test_forced_output_fusion_reuses_dynamic_shapes_and_runtime_contents() -> None:
    torch.manual_seed(739)
    model = _DynamicSparseProjectionAttentionOutput().eval()

    def run(hidden, cos, sin, ids, counts):
        return model(
            hidden, cos, sin, hidden.shape[1] // 64, force_tile_ids=ids, force_tile_counts=counts
        )

    capture = TargetCapturePass()
    compiled = torch.compile(
        run,
        fullgraph=True,
        options=capture.wrap_options(compile_options(attention=True)),
    )
    kernel_names = (
        "_scatter_force_tile_bits",
        "_single_load_radix_select_packed_routes_kernel",
        "_sparse_piper_attention_kernel",
    )
    specializations = None
    with _install_kernel_specialization_tracker(kernel_names) as tracked, torch.no_grad():
        for batch, sequence, capacity in ((2, 8256, 3), (3, 8704, 7), (2, 8448, 5)):
            hidden = torch.randn(
                batch, sequence, model.input_features, device="cuda", dtype=torch.bfloat16
            )
            angles = torch.randn(sequence, model.rotary_dim, device="cuda")
            cos, sin = angles.cos(), angles.sin()
            blocks = sequence // 64
            ids = (
                (
                    torch.arange(blocks, device="cuda")[:, None]
                    + torch.arange(capacity, device="cuda")[None, :]
                )
                .remainder(blocks)
                .int()
            )
            counts = torch.zeros(blocks, device="cuda", dtype=torch.int32)
            torch._dynamo.mark_dynamic(hidden, (0, 1))
            torch._dynamo.mark_dynamic(cos, 0)
            torch._dynamo.mark_dynamic(sin, 0)
            torch._dynamo.mark_dynamic(ids, (0, 1))
            torch._dynamo.mark_dynamic(counts, 0)
            for active in (0, 2, 1):
                counts.fill_(active)
                ids.add_(1).remainder_(blocks)
                force_tiles = {"force_tile_ids": ids, "force_tile_counts": counts}
                expected, _ = _run_explicit_attention_output(
                    model, hidden, cos, sin, blocks, **force_tiles
                )
                actual = compiled(hidden, cos, sin, ids, counts)
                assert_fusion_output_close(actual, expected)
                assert capture.calls == 1
            compiled_counts = tuple(
                _compiled_specialization_count(tracked[k]) for k in kernel_names
            )
            if specializations is None:
                specializations = compiled_counts
                assert all(count > 0 for count in specializations)
            else:
                assert compiled_counts == specializations
    assert (
        capture.targets.count(
            torch.ops.piper_kernels.convrot_int8_sparse_piper_projected_query_attention_output.default
        )
        == 1
    )


@pytest.mark.gpu
@pytest.mark.skipif(not output_available(), reason="requires fused sparse output support")
def test_forced_coarse_output_builds_membership_once() -> None:
    torch.manual_seed(743)
    sequence = 8256
    blocks = sequence // 64
    model = _ProjectedGateCoarseSparseAttentionOutput(
        routing="minmax",
        sequence_length=sequence,
        sparse_key_blocks=6,
        coarse_key_blocks=8,
    ).eval()
    hidden = torch.randn(1, sequence, model.input_features, device="cuda", dtype=torch.bfloat16)
    tail = torch.tensor([64, 17, 63, 32, 64, 48, 21, 64], device="cuda", dtype=torch.int32)
    lengths = torch.cat((torch.full((blocks - 8,), 64, device="cuda", dtype=torch.int32), tail))
    ids = (
        (torch.arange(blocks, device="cuda")[:, None] + torch.arange(2, device="cuda")[None, :])
        .remainder(6)
        .int()
    )
    counts = torch.tensor(
        [0, 1, 2, 1, 2, 0, 2, 1] * (blocks // 8) + [1], device="cuda", dtype=torch.int32
    )
    force_tiles = {"force_tile_ids": ids, "force_tile_counts": counts}
    capture = TargetCapturePass()
    compiled = torch.compile(
        model,
        fullgraph=True,
        options=capture.wrap_options(compile_options(attention=True)),
    )
    with torch.no_grad():
        gate = model.gate(hidden).reshape(1, sequence, model.heads, model.head_dim)
        expected, _ = _run_explicit_attention_output(
            model,
            hidden,
            model.cos,
            model.sin,
            6,
            coarse_gate=gate,
            coarse_scale=model.coarse_scale,
            coarse_key_blocks=8,
            block_lengths=lengths,
            sparse_query_blocks=6,
            **force_tiles,
        )
        bitmask_launches = []
        attention_launches = []

        def hook(meta) -> None:
            name = meta.get().get("name")
            if name == "_scatter_force_tile_bits":
                bitmask_launches.append(name)
            elif name == "_sparse_piper_attention_kernel":
                attention_launches.append(name)

        triton.knobs.runtime.launch_enter_hook.add(hook)
        try:
            actual = compiled(hidden, lengths, 6, **force_tiles)
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(hook)
    assert len(bitmask_launches) == 1
    assert len(attention_launches) == 2
    valid = (torch.arange(64, device="cuda")[None, :] < lengths[:, None]).flatten()
    assert_fusion_output_close(actual[:, valid], expected[:, valid])
    assert (
        capture.targets.count(
            torch.ops.piper_kernels.convrot_int8_sparse_piper_projected_query_attention_output.default
        )
        == 1
    )
