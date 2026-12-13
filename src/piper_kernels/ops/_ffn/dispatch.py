"""Dense, Trellis, and bounded-workspace ConvRot INT8 FFN chunk orchestration."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._input_activations import ActivationSpec, PreparedActivation
from piper_kernels._residual import (
    ResidualAdd,
    apply_residual_add,
    build_fused_residual,
    can_use_fused_residual,
    prepare_residual_target,
    validate_residual_add,
)
from piper_kernels._validation import tensors_may_overlap
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_backend
from piper_kernels.ops._linear.ops import linear, prepare_input
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._dispatch import QuantizedWeight

from .reference import apply_residual, dense_ffn_slice
from .validation import (
    LinearOperands,
    ValidatedFfn,
    default_chunk_rows,
    generic_default_chunk_rows,
    is_convrot_int8,
    is_convrot_trellis,
    resolve_logical_dtype,
    validate_convrot_int8_ffn,
)

type CompiledFfnPlainFn = Callable[
    [
        torch.Tensor,
        LinearOperands,
        LinearOperands,
        ActivationSpec,
        int,
        torch.Tensor | None,
        torch.dtype | None,
    ],
    torch.Tensor,
]
type CompiledFfnUpdateFn = Callable[
    [
        torch.Tensor,
        LinearOperands,
        LinearOperands,
        ActivationSpec,
        torch.Tensor,
        ResidualAdd,
        int,
        torch.Tensor | None,
        torch.dtype | None,
    ],
    None,
]


@dataclass(frozen=True, slots=True)
class _ChunkedFastPath:
    """Format-specific callbacks plugged into the shared chunked FFN host orchestrator."""

    validate: Callable[[], object]
    run_eager: Callable[[torch.Tensor | None, ResidualAdd | None], torch.Tensor]
    run_compiled_plain: Callable[[], torch.Tensor]
    run_compiled_update: Callable[[torch.Tensor, ResidualAdd], object]


def _copy_into(source: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    out.copy_(source)
    return out


def _tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively check whether two strided tensors may share overlapping storage."""
    if a is b:
        return True
    if a.device != b.device:
        return False
    if (
        torch.compiler.is_compiling()
        or isinstance(a, FakeTensor)
        or isinstance(b, FakeTensor)
        or a.device.type == "meta"
    ):
        base_a = a._base if a._base is not None else a
        base_b = b._base if b._base is not None else b
        return base_a is base_b
    return tensors_may_overlap(a, b)


def _is_aligned_inplace_pair(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return whether ``a`` and ``b`` address identical elements in contiguous row order."""
    return bool(
        a.is_contiguous()
        and b.is_contiguous()
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.dtype is b.dtype
        and a.storage_offset() == b.storage_offset()
    )


def protect_aliased_operands(
    out: torch.Tensor | None,
    *,
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
) -> tuple[
    torch.Tensor | PreparedActivation,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Clone any read operand whose storage would be clobbered by mutating ``out``."""
    if out is None:
        return (
            input,
            gate_up_bias,
            down_bias,
            residual,
            residual_gate,
            residual_gate_indices,
        )

    # When ``out`` is initialized from a separate ``residual`` before computing the FFN,
    # any overlap between ``out`` and ``input`` (including ``out is input``) would
    # overwrite the input before the first projection reads it. When ``out`` is NOT
    # pre-copied from a separate residual, identical contiguous row-aligned storage
    # (e.g. ``ffn(h, gu, down, residual=h, out=h)`` or ``ffn(h, gu, down, out=h)``) is
    # safe because each chunk reads rows ``[start:stop]`` before writing ``[start:stop]``.
    protected_input = input
    pre_copies_residual = residual is not None and out is not residual
    if isinstance(protected_input, PreparedActivation):
        prep_data = protected_input.data
        prep_scale = protected_input.scale
        changed = False
        if _tensors_may_overlap(out, prep_data) and (
            pre_copies_residual or not _is_aligned_inplace_pair(out, prep_data)
        ):
            prep_data = prep_data.clone(memory_format=torch.contiguous_format)
            changed = True
        if prep_scale is not None and _tensors_may_overlap(out, prep_scale):
            prep_scale = prep_scale.clone(memory_format=torch.contiguous_format)
            changed = True
        if changed:
            protected_input = replace(protected_input, data=prep_data, scale=prep_scale)
    elif _tensors_may_overlap(out, protected_input) and (
        pre_copies_residual or not _is_aligned_inplace_pair(out, protected_input)
    ):
        protected_input = protected_input.clone(memory_format=torch.contiguous_format)
    if (
        residual is not None
        and out is not residual
        and _tensors_may_overlap(out, residual)
        and not _is_aligned_inplace_pair(out, residual)
    ):
        residual = residual.clone(memory_format=torch.contiguous_format)
    if gate_up_bias is not None and _tensors_may_overlap(out, gate_up_bias):
        gate_up_bias = gate_up_bias.clone(memory_format=torch.contiguous_format)
    if down_bias is not None and _tensors_may_overlap(out, down_bias):
        down_bias = down_bias.clone(memory_format=torch.contiguous_format)
    if residual_gate is not None and _tensors_may_overlap(out, residual_gate):
        residual_gate = residual_gate.clone(memory_format=torch.contiguous_format)
    if residual_gate_indices is not None and _tensors_may_overlap(out, residual_gate_indices):
        residual_gate_indices = residual_gate_indices.clone(memory_format=torch.contiguous_format)
    return (
        protected_input,
        gate_up_bias,
        down_bias,
        residual,
        residual_gate,
        residual_gate_indices,
    )


def require_quantized_ffn_backend(
    device_tensor: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> None:
    """Ensure a supported ConvRot linear backend exists when executing quantized FFN on GPU."""
    is_compiling = torch.compiler.is_compiling()
    if (
        device_tensor.device.type == "cuda"
        and (
            is_compiling
            or (not isinstance(device_tensor, FakeTensor) and detect_fake_mode() is None)
        )
        and (
            is_convrot_int8(gate_up_weight)
            or is_convrot_int8(down_weight)
            or is_convrot_trellis(gate_up_weight)
            or is_convrot_trellis(down_weight)
        )
    ):
        int8_backend.require_linear_backend(device_tensor)


def can_use_convrot_int8_fast_path(
    device_tensor: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> bool:
    """Return whether both FFN weights can execute via the bounded ConvRot INT8 fast path."""
    if not (is_convrot_int8(gate_up_weight) and is_convrot_int8(down_weight)):
        return False
    if device_tensor.device.type != "cuda":
        return False
    return int8_backend.select_linear_backend(device_tensor) is not None


def _resolve_output_tensor(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    leading_shape: tuple[int, ...],
    output_features: int,
    residual_add: ResidualAdd | None,
    out: torch.Tensor | None,
    *,
    logical_dtype: torch.dtype,
) -> torch.Tensor:
    if residual_add is not None:
        return residual_add.output
    if out is None:
        return torch.empty(
            (*leading_shape, output_features), device=input.device, dtype=logical_dtype
        )
    expected_shape = (*leading_shape, output_features)
    if (
        out.shape != expected_shape
        or out.dtype is not logical_dtype
        or out.device != input.device
        or out.layout is not torch.strided
        or not out.is_contiguous()
    ):
        raise ValueError(
            "ConvRot INT8 FFN out must be a contiguous strided tensor matching "
            f"shape {expected_shape}, dtype {logical_dtype}, and device {input.device}"
        )
    return out


def _probe_fused_swiglu(
    backend: int8_backend.LinearBackend,
    gate_up: LinearOperands,
    activation: ActivationSpec,
    intermediate_features: int,
    logical_dtype: torch.dtype,
    capacity: int,
) -> tuple[
    bool,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None,
]:
    if activation.activation_fn != "swiglu":
        return False, None, None
    first = (
        gate_up.weight_qdata[:intermediate_features],
        gate_up.weight_scale[:intermediate_features],
        None if gate_up.bias is None else gate_up.bias[:intermediate_features],
    )
    second = (
        gate_up.weight_qdata[intermediate_features:],
        gate_up.weight_scale[intermediate_features:],
        None if gate_up.bias is None else gate_up.bias[intermediate_features:],
    )
    up_half, gate_half = (first, second) if activation.up_first else (second, first)
    fused_swiglu = backend.supports_prepared_swiglu(
        up_half[0],
        gate_half[0],
        logical_dtype,
        rows=capacity,
    )
    return fused_swiglu, up_half, gate_half


def run_chunked_ffn(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up: LinearOperands,
    down: LinearOperands,
    activation: ActivationSpec,
    chunk_rows: int,
    *,
    residual_add: ResidualAdd | None = None,
    out: torch.Tensor | None = None,
    prepared_scale: torch.Tensor | None = None,
    logical_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Project, activate, and down-project row chunks with topology-sized workspaces."""
    resolved_dtype = resolve_logical_dtype(
        input, logical_dtype, has_prepared=prepared_scale is not None
    )
    input_features, intermediate_features, output_features = validate_convrot_int8_ffn(
        input,
        gate_up,
        down,
        activation,
        chunk_rows,
        prepared_scale=prepared_scale,
        logical_dtype=resolved_dtype,
    )
    if residual_add is not None:
        validate_residual_add(input, residual_add, output_features, dtype=resolved_dtype)
    backend = int8_backend.require_linear_backend(input)
    leading_shape = tuple(input.shape[:-1])
    rows = math.prod(leading_shape)
    capacity = min(rows, chunk_rows)
    input_2d = input.view(rows, input_features)
    source_q_2d = input_2d if prepared_scale is not None else None
    source_s_1d = None if prepared_scale is None else prepared_scale.view(rows)
    output = _resolve_output_tensor(
        input,
        leading_shape,
        output_features,
        residual_add,
        out,
        logical_dtype=resolved_dtype,
    )
    output_2d = output.view(rows, output_features)

    # For SwiGLU, split contiguous [0:I] / [I:2*I] halves zero-copy to probe the fused
    # prepared-SwiGLU kernel (which halves the projection workspace from 2*I to I).
    fused_swiglu, up_half, gate_half = _probe_fused_swiglu(
        backend,
        gate_up,
        activation,
        intermediate_features,
        resolved_dtype,
        capacity,
    )

    projection_features = intermediate_features if fused_swiglu else gate_up.weight_qdata.shape[0]
    projection_workspace = torch.empty(
        (capacity, projection_features),
        device=input.device,
        dtype=resolved_dtype,
    )
    # Reuse dead gate/up projection storage if the backend needs a materialized down
    # projection. A fused residual epilogue ignores this view and allocates none.
    projection_scratch = (
        projection_workspace.view(-1)[: capacity * output_features].view(capacity, output_features)
        if residual_add is not None and output_features <= projection_features
        else None
    )
    prepared_width = (
        intermediate_features
        if source_q_2d is not None
        else max(input_features, intermediate_features)
    )
    prepared_storage = torch.empty(
        capacity * prepared_width,
        device=input.device,
        dtype=torch.int8,
    )
    scale_storage = torch.empty(capacity, device=input.device, dtype=torch.float32)

    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        chunk_row_count = stop - start
        chunk_scale = scale_storage[:chunk_row_count]
        projections = projection_workspace[:chunk_row_count]

        if source_q_2d is not None:
            assert source_s_1d is not None
            chunk_input_q = source_q_2d[start:stop]
            chunk_input_s = source_s_1d[start:stop]
        else:
            chunk_input_q = prepared_storage[: chunk_row_count * input_features].view(
                chunk_row_count,
                input_features,
            )
            chunk_input_s = chunk_scale
            backend.prepare_input(
                input_2d[start:stop],
                gate_up.group_size,
                input_scale=gate_up.input_scale,
                out=(chunk_input_q, chunk_input_s),
            )
        if fused_swiglu:
            assert up_half is not None
            assert gate_half is not None
            backend.linear_prepared_swiglu(
                chunk_input_q,
                chunk_input_s,
                up_half[0],
                up_half[1],
                up_half[2],
                gate_half,
                resolved_dtype,
                activation=activation,
                out=projections,
            )
        else:
            backend.linear_prepared(
                chunk_input_q,
                chunk_input_s,
                gate_up.weight_qdata,
                gate_up.weight_scale,
                gate_up.bias,
                resolved_dtype,
                out=projections,
            )

        prepared_activation = prepared_storage[: chunk_row_count * intermediate_features].view(
            chunk_row_count,
            intermediate_features,
        )
        backend.prepare_input(
            projections,
            down.group_size,
            activation_fn=None if fused_swiglu else activation.activation_fn,
            input_scale=down.input_scale,
            up_first=False if fused_swiglu else activation.up_first,
            gate_bound=None if fused_swiglu else activation.gate_bound,
            up_bound=None if fused_swiglu else activation.up_bound,
            gate_alpha=None if fused_swiglu else activation.gate_alpha,
            up_bias=None if fused_swiglu else activation.up_bias,
            out=(prepared_activation, chunk_scale),
        )
        if residual_add is None:
            backend.linear_prepared(
                prepared_activation,
                chunk_scale,
                down.weight_qdata,
                down.weight_scale,
                down.bias,
                resolved_dtype,
                out=output_2d[start:stop],
            )
        else:
            backend.linear_prepared_residual(
                prepared_activation,
                chunk_scale,
                down.weight_qdata,
                down.weight_scale,
                down.bias,
                residual_add,
                row_offset=start,
                projection_scratch=None
                if projection_scratch is None
                else projection_scratch[:chunk_row_count],
            )
    return output


def _run_chunked_fast_path(
    contiguous_input: torch.Tensor,
    ops: _ChunkedFastPath,
    *,
    spec: ValidatedFfn,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
) -> torch.Tensor:
    """Shared host orchestration for bounded-workspace GPU FFN fast paths."""
    is_compiling = torch.compiler.is_compiling()

    if residual is not None:
        if can_use_fused_residual(
            leading_shape=spec.leading_shape,
            out_features=spec.out_features,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            out=out,
        ):
            ops.validate()
            target = prepare_residual_target(residual, out)
            fused_residual = build_fused_residual(
                target=target,
                leading_shape=spec.leading_shape,
                rows=spec.rows,
                out_features=spec.out_features,
                residual_gate=residual_gate,
                residual_gate_indices=residual_gate_indices,
                python_indexing=python_indexing,
            )
            assert fused_residual is not None
            validate_residual_add(
                contiguous_input, fused_residual, spec.out_features, dtype=spec.input_dtype
            )
            if is_compiling:
                ops.run_compiled_update(target, fused_residual)
            else:
                ops.run_eager(None, fused_residual)
            return target
        proj = ops.run_compiled_plain() if is_compiling else ops.run_eager(None, None)
        return apply_residual(
            proj,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
        )

    if is_compiling:
        result = ops.run_compiled_plain()
        return result if out is None else _copy_into(result, out)

    if out is not None and out.is_contiguous():
        return ops.run_eager(out, None)
    result = ops.run_eager(None, None)
    return result if out is None else _copy_into(result, out)


def run_convrot_int8_fast_path(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    gate_up: ConvRotInt8Tensor,
    down: ConvRotInt8Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    *,
    spec: ValidatedFfn,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    chunk_rows: int | None,
    compiled_plain: CompiledFfnPlainFn,
    compiled_update: CompiledFfnUpdateFn,
) -> torch.Tensor:
    """Execute a ConvRot INT8 FFN through the bounded-workspace chunked fast path."""
    activation_spec = spec.activation_spec
    activation_fn = activation_spec.activation_fn
    assert activation_fn is not None
    if isinstance(input, PreparedActivation):
        assert input.scale is not None
        contiguous_input = input.data.contiguous()
        prepared_scale: torch.Tensor | None = input.scale
        op_logical_dtype: torch.dtype | None = spec.input_dtype
    else:
        contiguous_input = input.contiguous()
        prepared_scale = None
        op_logical_dtype = None
    canonical_gu_bias = None if gate_up_bias is None else gate_up_bias.contiguous()
    canonical_down_bias = None if down_bias is None else down_bias.contiguous()
    resolved_chunk_rows = (
        default_chunk_rows(
            contiguous_input,
            gate_up.qdata,
            down.qdata,
            activation_fn,
            adds_residual=residual is not None,
            logical_dtype=spec.input_dtype,
        )
        if chunk_rows is None
        else chunk_rows
    )
    gu_operands = LinearOperands(
        gate_up.qdata,
        gate_up.scale,
        canonical_gu_bias,
        gate_up.group_size,
        gate_up.act_per_tensor_scale,
    )
    down_operands = LinearOperands(
        down.qdata,
        down.scale,
        canonical_down_bias,
        down.group_size,
        down.act_per_tensor_scale,
    )
    ops = _ChunkedFastPath(
        validate=lambda: validate_convrot_int8_ffn(
            contiguous_input,
            gu_operands,
            down_operands,
            activation_spec,
            resolved_chunk_rows,
            prepared_scale=prepared_scale,
            logical_dtype=spec.input_dtype,
        ),
        run_eager=lambda target_out, residual_add: run_chunked_ffn(
            contiguous_input,
            gu_operands,
            down_operands,
            activation_spec,
            resolved_chunk_rows,
            residual_add=residual_add,
            out=target_out,
            prepared_scale=prepared_scale,
            logical_dtype=op_logical_dtype,
        ),
        run_compiled_plain=lambda: compiled_plain(
            contiguous_input,
            gu_operands,
            down_operands,
            activation_spec,
            resolved_chunk_rows,
            prepared_scale,
            op_logical_dtype,
        ),
        run_compiled_update=lambda target, fused: compiled_update(
            contiguous_input,
            gu_operands,
            down_operands,
            activation_spec,
            target,
            fused,
            resolved_chunk_rows,
            prepared_scale,
            op_logical_dtype,
        ),
    )
    return _run_chunked_fast_path(
        contiguous_input,
        ops,
        spec=spec,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
    )


def _flatten_ffn_input(
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    rows: int,
) -> torch.Tensor | PreparedActivation:
    if not isinstance(input, PreparedActivation):
        return input.reshape(rows, input.shape[-1])
    if input.format == "dense":
        return replace(
            input,
            data=input.data.reshape(rows, input.in_features),
            leading_shape=(rows,),
        )
    assert input.format == "convrot_int8"
    assert input.scale is not None
    return replace(
        input,
        data=input.data.view(rows, input.in_features),
        scale=input.scale.view(rows),
        leading_shape=(rows,),
    )


def _slice_ffn_input(
    flat_input: torch.Tensor | PreparedActivation,
    start: int,
    stop: int,
) -> torch.Tensor | PreparedActivation:
    if not isinstance(flat_input, PreparedActivation):
        return flat_input[start:stop]
    chunk_len = stop - start
    if flat_input.format == "dense":
        return replace(flat_input, data=flat_input.data[start:stop], leading_shape=(chunk_len,))
    assert flat_input.scale is not None
    return replace(
        flat_input,
        data=flat_input.data[start:stop],
        scale=flat_input.scale[start:stop],
        leading_shape=(chunk_len,),
    )


def _run_generic_ffn_slice(
    input_slice: torch.Tensor | PreparedActivation,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation_spec: ActivationSpec,
) -> torch.Tensor:
    activation_fn = activation_spec.activation_fn
    assert activation_fn is not None
    if not isinstance(gate_up_weight, QuantizedWeight) and not isinstance(
        down_weight, QuantizedWeight
    ):
        effective_input = (
            input_slice.data if isinstance(input_slice, PreparedActivation) else input_slice
        )
        return dense_ffn_slice(
            effective_input,
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            activation_spec,
        )

    prepared_in = (
        input_slice
        if isinstance(input_slice, PreparedActivation)
        else prepare_input(input_slice, gate_up_weight)
    )
    projected = linear(prepared_in, gate_up_weight, gate_up_bias)
    prepared_act = prepare_input(
        projected,
        down_weight,
        activation=activation_fn,
        up_first=activation_spec.up_first,
        gate_bound=activation_spec.gate_bound,
        up_bound=activation_spec.up_bound,
        gate_alpha=activation_spec.gate_alpha,
        up_bias=activation_spec.up_bias,
    )
    return linear(prepared_act, down_weight, down_bias)


def run_generic_ffn(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    *,
    spec: ValidatedFfn,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    chunk_rows: int | None,
) -> torch.Tensor:
    """Execute dense, Trellis, or mixed-format FFN with bounded row chunking."""
    is_compiling = torch.compiler.is_compiling()
    default_chunk = generic_default_chunk_rows(spec.input_dtype, gate_up_weight.shape[0])
    resolved_chunk = default_chunk if chunk_rows is None else chunk_rows
    ref_tensor = input.data if isinstance(input, PreparedActivation) else input
    should_chunk = (
        isinstance(spec.rows, int)
        and spec.rows > resolved_chunk
        and spec.device.type != "meta"
        and not isinstance(ref_tensor, FakeTensor)
        and (not is_compiling or chunk_rows is not None)
    )
    if not should_chunk:
        projected = _run_generic_ffn_slice(
            input,
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            spec.activation_spec,
        )
        return apply_residual(
            projected,
            residual=residual,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
            out=out,
        )

    assert isinstance(spec.rows, int)
    rows = spec.rows
    out_features = spec.out_features
    leading_shape = spec.leading_shape
    flat_input = _flatten_ffn_input(input, rows)
    if spec.requires_grad:
        residual_2d = None if residual is None else residual.reshape(rows, out_features)
        expanded_gate_2d = (
            None
            if residual_gate is None or residual_gate_indices is not None
            else residual_gate.expand(*leading_shape, out_features).reshape(rows, out_features)
        )
        chunks: list[torch.Tensor] = []
        for start in range(0, rows, resolved_chunk):
            stop = min(start + resolved_chunk, rows)
            chunk_out = _run_generic_ffn_slice(
                _slice_ffn_input(flat_input, start, stop),
                gate_up_weight,
                down_weight,
                gate_up_bias,
                down_bias,
                spec.activation_spec,
            )
            chunk_gate = (
                residual_gate
                if residual_gate_indices is not None
                else (None if expanded_gate_2d is None else expanded_gate_2d[start:stop])
            )
            chunk_indices = (
                None if residual_gate_indices is None else residual_gate_indices[start:stop]
            )
            chunks.append(
                apply_residual(
                    chunk_out,
                    residual=None if residual_2d is None else residual_2d[start:stop],
                    residual_gate=chunk_gate,
                    residual_gate_indices=chunk_indices,
                    python_indexing=python_indexing,
                    out=None,
                )
            )
        return torch.cat(chunks, dim=0).reshape(*leading_shape, out_features)

    if residual is not None:
        direct_out = out is not None and out.is_contiguous()
        target = (
            prepare_residual_target(residual, out)
            if (out is None or direct_out)
            else residual.clone(memory_format=torch.contiguous_format)
        )
        fused_residual = build_fused_residual(
            target=target,
            leading_shape=leading_shape,
            rows=rows,
            out_features=out_features,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
        )
        if fused_residual is not None:
            for start in range(0, rows, resolved_chunk):
                stop = min(start + resolved_chunk, rows)
                chunk_out = _run_generic_ffn_slice(
                    _slice_ffn_input(flat_input, start, stop),
                    gate_up_weight,
                    down_weight,
                    gate_up_bias,
                    down_bias,
                    spec.activation_spec,
                )
                apply_residual_add(chunk_out, fused_residual, start)
            return target if (out is None or direct_out) else _copy_into(target, out)

        target_2d = target.view(rows, out_features)
        residual_2d = residual.reshape(rows, out_features)
        expanded_gate_2d = (
            None
            if residual_gate is None or residual_gate_indices is not None
            else residual_gate.expand(*leading_shape, out_features).reshape(rows, out_features)
        )
        for start in range(0, rows, resolved_chunk):
            stop = min(start + resolved_chunk, rows)
            chunk_out = _run_generic_ffn_slice(
                _slice_ffn_input(flat_input, start, stop),
                gate_up_weight,
                down_weight,
                gate_up_bias,
                down_bias,
                spec.activation_spec,
            )
            chunk_gate = (
                residual_gate
                if residual_gate_indices is not None
                else (None if expanded_gate_2d is None else expanded_gate_2d[start:stop])
            )
            chunk_indices = (
                None if residual_gate_indices is None else residual_gate_indices[start:stop]
            )
            apply_residual(
                chunk_out,
                residual=residual_2d[start:stop],
                residual_gate=chunk_gate,
                residual_gate_indices=chunk_indices,
                python_indexing=python_indexing,
                out=target_2d[start:stop],
            )
        return target if (out is None or direct_out) else _copy_into(target, out)

    output = (
        out
        if out is not None and out.is_contiguous()
        else torch.empty(
            (*leading_shape, out_features),
            device=spec.device,
            dtype=spec.input_dtype,
        )
    )
    output_2d = output.view(rows, out_features)
    for start in range(0, rows, resolved_chunk):
        stop = min(start + resolved_chunk, rows)
        chunk_out = _run_generic_ffn_slice(
            _slice_ffn_input(flat_input, start, stop),
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            spec.activation_spec,
        )
        output_2d[start:stop].copy_(chunk_out)
    return output if (out is None or output is out) else _copy_into(output, out)


__all__ = [
    "CompiledFfnPlainFn",
    "CompiledFfnUpdateFn",
    "can_use_convrot_int8_fast_path",
    "protect_aliased_operands",
    "require_quantized_ffn_backend",
    "run_chunked_ffn",
    "run_convrot_int8_fast_path",
    "run_generic_ffn",
]
