"""Unquantized, Trellis, and bounded-workspace ConvRot INT8 FFN chunk orchestration."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TypeGuard

import torch
from torch.fx.experimental.symbolic_shapes import has_static_value

from piper_kernels._input_activations import Activation, PreparedActivation
from piper_kernels._norm import (
    ModLaunchPlan,
    Norm,
    apply_grouped_norm,
    norm_per_group_dim,
    norm_row_alignment,
    plan_mod_launch,
    require_norm_device,
    slice_norm_rows,
)
from piper_kernels._residual import (
    ResidualAdd,
    apply_residual_add,
    build_fused_residual,
    prepare_residual_target,
    validate_residual_add,
)
from piper_kernels._validation import is_fake_or_compiling, tensors_may_overlap
from piper_kernels.ops._linear._norm_dispatch import as_2d_view, can_view_2d
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_backend
from piper_kernels.ops._linear.ops import linear, prepare_input
from piper_kernels.ops._linear.validation import can_fuse_convrot_norm_operands
from piper_kernels.weights._convrot.int8._norm import norm_rotate_quantize_input
from piper_kernels.weights._dispatch import QuantizedWeight

from .reference import apply_residual, ffn_slice
from .validation import (
    LinearOperands,
    ValidatedFfn,
    is_convrot_int8,
    is_convrot_trellis,
    resolve_convrot_int8_chunk_rows,
    resolve_generic_chunk_rows,
    validate_convrot_int8_ffn,
)


def _is_aligned_inplace_pair(
    out: torch.Tensor,
    inp: torch.Tensor,
    *,
    flatten_groups: bool = False,
) -> bool:
    """Return whether ``out`` and ``inp`` address identical elements in contiguous row order."""
    if not flatten_groups and out is inp:
        return bool(out.is_contiguous())
    if torch.compiler.is_compiling():
        return False
    if not (
        out.is_contiguous()
        and inp.is_contiguous()
        and out.dtype is inp.dtype
        and out.storage_offset() == inp.storage_offset()
    ):
        return False
    if not flatten_groups:
        return out.shape == inp.shape and out.stride() == inp.stride()
    return (
        inp.ndim >= 2
        and tuple(out.shape[:-1]) == tuple(inp.shape[:-2])
        and out.shape[-1] == inp.shape[-2] * inp.shape[-1]
    )


def _protect_aliased_norm(out: torch.Tensor, norm: Norm | None) -> Norm | None:
    if norm is None:
        return None
    return norm._map_tensors(
        lambda t: (
            t.clone(memory_format=torch.contiguous_format)
            if tensors_may_overlap(out, t, conservative_under_compile=True)
            else t
        ),
        include_indices=True,
    )


def protect_aliased_operands(
    out: torch.Tensor | None,
    *,
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    norm: Norm | None = None,
    flatten_groups: bool = False,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
) -> tuple[
    torch.Tensor | PreparedActivation,
    Norm | None,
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
            norm,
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
    def _clone_if_overlapping(tensor: torch.Tensor | None) -> torch.Tensor | None:
        if tensor is not None and tensors_may_overlap(out, tensor, conservative_under_compile=True):
            return tensor.clone(memory_format=torch.contiguous_format)
        return tensor

    protected_input = input
    pre_copies_residual = residual is not None and out is not residual
    if isinstance(protected_input, PreparedActivation):
        prep_data = protected_input.data
        prep_scale = _clone_if_overlapping(protected_input.scale)
        if tensors_may_overlap(out, prep_data, conservative_under_compile=True) and (
            pre_copies_residual or not _is_aligned_inplace_pair(out, prep_data)
        ):
            prep_data = prep_data.clone(memory_format=torch.contiguous_format)
        if prep_data is not protected_input.data or prep_scale is not protected_input.scale:
            protected_input = replace(protected_input, data=prep_data, scale=prep_scale)
    elif tensors_may_overlap(out, protected_input, conservative_under_compile=True) and (
        pre_copies_residual
        or not _is_aligned_inplace_pair(out, protected_input, flatten_groups=flatten_groups)
    ):
        protected_input = protected_input.clone(memory_format=torch.contiguous_format)
    if (
        residual is not None
        and out is not residual
        and tensors_may_overlap(out, residual, conservative_under_compile=True)
        and not _is_aligned_inplace_pair(out, residual)
    ):
        residual = residual.clone(memory_format=torch.contiguous_format)
    return (
        protected_input,
        _protect_aliased_norm(out, norm),
        _clone_if_overlapping(gate_up_bias),
        _clone_if_overlapping(down_bias),
        residual,
        _clone_if_overlapping(residual_gate),
        _clone_if_overlapping(residual_gate_indices),
    )


def require_ffn_gpu_backend(
    device_tensor: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    has_norm: bool = False,
    requires_grad: bool = False,
) -> None:
    """Ensure GPU backend support before any empty early-return or ``out`` mutation."""
    if device_tensor.device.type != "cuda" or is_fake_or_compiling((device_tensor,)):
        return
    if (
        is_convrot_int8(gate_up_weight)
        or is_convrot_int8(down_weight)
        or is_convrot_trellis(gate_up_weight)
        or is_convrot_trellis(down_weight)
    ):
        int8_backend.require_linear_target(device_tensor)
    elif has_norm and not requires_grad:
        require_norm_device(device_tensor.device)


def can_use_convrot_int8_fast_path(
    device_tensor: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> bool:
    """Return whether both FFN weights can execute via the bounded ConvRot INT8 fast path."""
    return (
        device_tensor.device.type == "cuda"
        and is_convrot_int8(gate_up_weight)
        and is_convrot_int8(down_weight)
    )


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
    activation: Activation,
    intermediate_features: int,
    logical_dtype: torch.dtype,
    capacity: int,
) -> tuple[
    bool,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None,
]:
    if not activation.is_gated:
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
    up_half, gate_half = (first, second) if activation._up_first else (second, first)
    fused_swiglu = backend.supports_prepared_swiglu(
        up_half[0],
        gate_half[0],
        logical_dtype,
        rows=capacity,
    )
    return fused_swiglu, up_half, gate_half


def _mod_slice_workspace_bytes(norm: Norm | None) -> int:
    """Upper bound on per-row bytes materialized when slicing unindexed broadcast AdaLN."""
    if norm is None or not norm.is_modulated or norm._mod_indices is not None:
        return 0
    return sum(
        t.shape[-1] * t.element_size() for t in (norm._mod_scale, norm._mod_shift) if t is not None
    )


@dataclass(frozen=True, slots=True)
class _ConvRotChunkNorm:
    """Pre-resolved norm fusion plan for chunked ConvRot INT8 FFN execution."""

    norm: Norm
    leading_shape: tuple[int, ...]
    rows: int
    grouped_in_row: bool
    per_group_dim: int | None
    can_fuse: bool
    full_mod_plan: ModLaunchPlan | None
    gate_flat: torch.Tensor | None
    workspace_bytes_per_row: int

    @classmethod
    def build(
        cls,
        input_2d: torch.Tensor,
        norm: Norm,
        gate_up: LinearOperands,
        *,
        leading_shape: tuple[int, ...],
        rows: int,
        grouped_in_row: bool,
        resolved_dtype: torch.dtype,
    ) -> _ConvRotChunkNorm:
        read_tensors = (
            input_2d,
            *(t for _, t in norm._iter_tensors()),
            *((gate_up.input_scale,) if gate_up.input_scale is not None else ()),
        )
        can_fuse = can_fuse_convrot_norm_operands(
            input_2d.shape[-1],
            norm,
            gate_up.group_size,
            grouped_in_row=grouped_in_row,
            read_tensors=read_tensors,
        )
        full_mod_plan = plan_mod_launch(norm, leading_shape, input_2d) if can_fuse else None
        if full_mod_plan is None and norm._mod_indices is not None:
            can_fuse = False
        gate_flat: torch.Tensor | None = None
        if norm._gate is not None:
            in_features = input_2d.shape[-1]
            gate_flat = (
                as_2d_view(norm._gate, rows, in_features)
                if can_view_2d(norm._gate)
                else norm._gate.contiguous().reshape(rows, in_features)
            )
        mod_bytes = _mod_slice_workspace_bytes(norm) if full_mod_plan is None else 0
        unfused_bytes = 0 if can_fuse else input_2d.shape[-1] * resolved_dtype.itemsize
        return cls(
            norm=norm,
            leading_shape=leading_shape,
            rows=rows,
            grouped_in_row=grouped_in_row,
            per_group_dim=norm_per_group_dim(norm, grouped_in_row=grouped_in_row),
            can_fuse=can_fuse,
            full_mod_plan=full_mod_plan,
            gate_flat=gate_flat,
            workspace_bytes_per_row=unfused_bytes + mod_bytes,
        )


def _prepare_chunk_convrot_input(
    backend: int8_backend.LinearBackend,
    chunk_raw: torch.Tensor,
    gate_up: LinearOperands,
    chunk_out: tuple[torch.Tensor, torch.Tensor],
    *,
    norm_plan: _ConvRotChunkNorm | None,
    start: int,
    stop: int,
) -> None:
    """Prepare one chunk into reusable ``(int8, fp32_scale)`` storage, fusing ``norm`` when able."""
    if norm_plan is None:
        backend.prepare_input(
            chunk_raw, gate_up.group_size, input_scale=gate_up.input_scale, out=chunk_out
        )
        return
    if norm_plan.full_mod_plan is not None:
        norm_rotate_quantize_input(
            chunk_raw,
            gate_up.group_size,
            norm=norm_plan.norm,
            gate_2d=None if norm_plan.gate_flat is None else norm_plan.gate_flat[start:stop],
            mod_plan=norm_plan.full_mod_plan,
            mod_row_offset=start,
            input_scale=gate_up.input_scale,
            grouped_in_row=norm_plan.grouped_in_row,
            out=chunk_out,
        )
        return
    chunk_rows, input_features = chunk_raw.shape
    full_slice = start == 0 and stop == norm_plan.rows
    unflatten_group = (not full_slice) and norm_plan.per_group_dim is not None
    chunk_norm = (
        norm_plan.norm
        if full_slice and not norm_plan.can_fuse
        else slice_norm_rows(
            norm_plan.norm,
            norm_plan.leading_shape,
            start,
            stop,
            gate_flat=norm_plan.gate_flat,
            per_group_dim=norm_plan.per_group_dim if unflatten_group else None,
        )
    )
    if norm_plan.can_fuse:
        chunk_mod_plan = plan_mod_launch(chunk_norm, (chunk_rows,), chunk_raw)
        if chunk_mod_plan is not None:
            norm_rotate_quantize_input(
                chunk_raw,
                gate_up.group_size,
                norm=chunk_norm,
                gate_2d=None if norm_plan.gate_flat is None else norm_plan.gate_flat[start:stop],
                mod_plan=chunk_mod_plan,
                input_scale=gate_up.input_scale,
                grouped_in_row=norm_plan.grouped_in_row,
                out=chunk_out,
            )
            return
    norm_in = (
        chunk_raw.view(-1, norm_plan.per_group_dim, input_features)
        if unflatten_group and norm_plan.per_group_dim is not None
        else (chunk_raw.view(*norm_plan.leading_shape, input_features) if full_slice else chunk_raw)
    )
    normed_chunk = apply_grouped_norm(
        norm_in, chunk_norm, grouped_in_row=norm_plan.grouped_in_row
    ).reshape(chunk_rows, input_features)
    backend.prepare_input(
        normed_chunk, gate_up.group_size, input_scale=gate_up.input_scale, out=chunk_out
    )


def run_chunked_ffn(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    gate_up: LinearOperands,
    down: LinearOperands,
    activation: Activation,
    workspace_bytes: int | None = None,
    *,
    pre_norm: tuple[Norm, bool] | None = None,
    residual_add: ResidualAdd | None = None,
    out: torch.Tensor | None = None,
    prepared_scale: torch.Tensor | None = None,
    logical_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Project, activate, and down-project row chunks bounded by ``workspace_bytes``."""
    input_features, intermediate_features, output_features, resolved_dtype = (
        validate_convrot_int8_ffn(
            input,
            gate_up,
            down,
            activation,
            workspace_bytes,
            prepared_scale=prepared_scale,
            logical_dtype=logical_dtype,
        )
    )
    if residual_add is not None:
        validate_residual_add(input, residual_add, output_features, dtype=resolved_dtype)
    backend = int8_backend.require_linear_backend(input)
    leading_shape = tuple(input.shape[:-1])
    rows = math.prod(leading_shape)
    input_2d = input.view(rows, input_features)
    norm, grouped_in_row = (None, False) if pre_norm is None else pre_norm
    norm_plan = (
        None
        if norm is None
        else _ConvRotChunkNorm.build(
            input_2d,
            norm,
            gate_up,
            leading_shape=leading_shape,
            rows=rows,
            grouped_in_row=grouped_in_row,
            resolved_dtype=resolved_dtype,
        )
    )
    chunk_rows = resolve_convrot_int8_chunk_rows(
        gate_up.weight_qdata,
        down.weight_qdata,
        activation,
        adds_residual=residual_add is not None,
        logical_dtype=resolved_dtype,
        total_rows=rows,
        workspace_bytes=workspace_bytes,
        norm_workspace_bytes_per_row=(
            0 if norm_plan is None else norm_plan.workspace_bytes_per_row
        ),
        row_alignment=norm_row_alignment(norm, grouped_in_row=grouped_in_row),
    )
    capacity = min(rows, chunk_rows)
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
            _prepare_chunk_convrot_input(
                backend,
                input_2d[start:stop],
                gate_up,
                (chunk_input_q, chunk_input_s),
                norm_plan=norm_plan,
                start=start,
                stop=stop,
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
            input_scale=down.input_scale,
            activation=None if fused_swiglu else activation,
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


def _flatten_ffn_input(
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    rows: int,
    *,
    flatten_groups: bool = False,
) -> torch.Tensor | PreparedActivation:
    if not isinstance(input, PreparedActivation):
        if flatten_groups:
            return input.reshape(rows, input.shape[-2], input.shape[-1])
        return input.reshape(rows, input.shape[-1])
    if input.format == "unquantized":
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
    *,
    per_group_dim: int | None = None,
) -> torch.Tensor | PreparedActivation:
    if not isinstance(flat_input, PreparedActivation):
        sliced = flat_input[start:stop]
        if per_group_dim is not None:
            return sliced.view(-1, per_group_dim, sliced.shape[-1])
        return sliced
    chunk_len = stop - start
    if flat_input.format == "unquantized":
        return replace(flat_input, data=flat_input.data[start:stop], leading_shape=(chunk_len,))
    assert flat_input.scale is not None
    return replace(
        flat_input,
        data=flat_input.data[start:stop],
        scale=flat_input.scale[start:stop],
        leading_shape=(chunk_len,),
    )


def _slice_residual_chunk(
    residual_2d: torch.Tensor | None,
    expanded_gate_2d: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    start: int,
    stop: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if residual_2d is None:
        return None, None, None
    chunk_gate = (
        residual_gate
        if residual_gate_indices is not None
        else (None if expanded_gate_2d is None else expanded_gate_2d[start:stop])
    )
    chunk_indices = None if residual_gate_indices is None else residual_gate_indices[start:stop]
    return residual_2d[start:stop], chunk_gate, chunk_indices


def _run_generic_ffn_slice(
    input_slice: torch.Tensor | PreparedActivation,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    activation: Activation,
    *,
    norm: Norm | None = None,
    grouped_in_row: bool = False,
    flatten_groups: bool = False,
    requires_grad: bool = False,
) -> torch.Tensor:
    if not isinstance(gate_up_weight, QuantizedWeight) and not isinstance(
        down_weight, QuantizedWeight
    ):
        effective_input = (
            input_slice.data
            if isinstance(input_slice, PreparedActivation)
            else apply_grouped_norm(
                input_slice,
                norm,
                grouped_in_row=grouped_in_row,
                flatten_groups=flatten_groups,
                requires_grad=requires_grad,
            )
        )
        return ffn_slice(
            effective_input,
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            activation,
        )

    if isinstance(input_slice, PreparedActivation):
        prepared_in = input_slice
    elif isinstance(gate_up_weight, QuantizedWeight):
        prepared_in = prepare_input(input_slice, gate_up_weight, norm=norm)
    else:
        normed = apply_grouped_norm(
            input_slice,
            norm,
            grouped_in_row=grouped_in_row,
            flatten_groups=flatten_groups,
            requires_grad=requires_grad,
        )
        prepared_in = prepare_input(normed, gate_up_weight)
    projected = linear(prepared_in, gate_up_weight, gate_up_bias)
    prepared_act = prepare_input(
        projected,
        down_weight,
        activation=activation,
    )
    return linear(prepared_act, down_weight, down_bias)


def _prepare_chunked_output(
    spec: ValidatedFfn,
    *,
    rows: int,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, ResidualAdd | None]:
    if spec.requires_grad:
        return None, None, None
    direct_out = out is not None and out.is_contiguous()
    if residual is not None:
        target = (
            prepare_residual_target(residual, out)
            if (out is None or direct_out)
            else residual.clone(memory_format=torch.contiguous_format)
        )
        fused = build_fused_residual(
            target=target,
            leading_shape=spec.leading_shape,
            rows=rows,
            out_features=spec.out_features,
            residual_gate=residual_gate,
            residual_gate_indices=residual_gate_indices,
            python_indexing=python_indexing,
        )
        return target, (None if fused is not None else target.view(rows, spec.out_features)), fused
    target = (
        out
        if out is not None and direct_out
        else torch.empty(
            (*spec.leading_shape, spec.out_features),
            device=spec.device,
            dtype=spec.input_dtype,
        )
    )
    return target, target.view(rows, spec.out_features), None


def _is_static_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and has_static_value(value)


def _plan_generic_chunk_rows(
    gate_up_weight: torch.Tensor,
    *,
    spec: ValidatedFfn,
    norm: Norm | None,
    workspace_bytes: int | None,
) -> int:
    """Return bounded chunk rows for ``run_generic_ffn``, or ``0`` to execute unchunked."""
    in_features = gate_up_weight.shape[1]
    if (
        spec.is_meta_or_fake
        or (torch.compiler.is_compiling() and workspace_bytes is None)
        or not _is_static_int(spec.rows)
        or not _is_static_int(in_features)
        or not _is_static_int(gate_up_weight.shape[0])
        or (workspace_bytes is not None and not _is_static_int(workspace_bytes))
    ):
        return 0
    unfused_norm_bytes = (
        in_features * spec.input_dtype.itemsize
        if norm is not None and not isinstance(gate_up_weight, QuantizedWeight)
        else 0
    )
    resolved_chunk = resolve_generic_chunk_rows(
        spec.input_dtype,
        gate_up_weight.shape[0],
        spec.activation,
        total_rows=spec.rows,
        workspace_bytes=workspace_bytes,
        norm_workspace_bytes_per_row=unfused_norm_bytes + _mod_slice_workspace_bytes(norm),
        row_alignment=norm_row_alignment(norm, grouped_in_row=spec.grouped_in_row),
    )
    return 0 if spec.rows <= resolved_chunk else resolved_chunk


def run_generic_ffn(  # noqa: PLR0913
    input: torch.Tensor | PreparedActivation,  # noqa: A002 - match linear terminology
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    *,
    spec: ValidatedFfn,
    norm: Norm | None = None,
    residual: torch.Tensor | None,
    residual_gate: torch.Tensor | None,
    residual_gate_indices: torch.Tensor | None,
    python_indexing: bool,
    out: torch.Tensor | None,
    workspace_bytes: int | None,
) -> torch.Tensor:
    """Execute unquantized, Trellis, or mixed-format FFN with bounded row chunking."""
    resolved_chunk = _plan_generic_chunk_rows(
        gate_up_weight,
        spec=spec,
        norm=norm,
        workspace_bytes=workspace_bytes,
    )
    if resolved_chunk == 0:
        projected = _run_generic_ffn_slice(
            input,
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            spec.activation,
            norm=norm,
            grouped_in_row=spec.grouped_in_row,
            flatten_groups=spec.flatten_groups,
            requires_grad=spec.requires_grad,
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
    leading_shape = tuple(int(d) for d in spec.leading_shape)
    flat_input = _flatten_ffn_input(input, rows, flatten_groups=spec.flatten_groups)
    target, target_2d, fused_residual = _prepare_chunked_output(
        spec,
        rows=rows,
        residual=residual,
        residual_gate=residual_gate,
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
        out=out,
    )
    chunks: list[torch.Tensor] | None = [] if spec.requires_grad else None
    residual_2d: torch.Tensor | None = None
    expanded_gate_2d: torch.Tensor | None = None
    if residual is not None and fused_residual is None:
        residual_2d = residual.reshape(rows, out_features)
        if residual_gate is not None and residual_gate_indices is None:
            expanded_gate_2d = residual_gate.expand(*leading_shape, out_features).reshape(
                rows, out_features
            )

    per_group_dim = norm_per_group_dim(norm, grouped_in_row=spec.grouped_in_row)
    gate_flat = (
        None
        if norm is None or norm._gate is None
        else norm._gate.reshape(rows, *norm._gate.shape[len(leading_shape) :])
    )
    for start in range(0, rows, resolved_chunk):
        stop = min(start + resolved_chunk, rows)
        chunk_norm = (
            None
            if norm is None
            else slice_norm_rows(
                norm,
                leading_shape,
                start,
                stop,
                gate_flat=gate_flat,
                per_group_dim=per_group_dim,
            )
        )
        chunk_out = _run_generic_ffn_slice(
            _slice_ffn_input(flat_input, start, stop, per_group_dim=per_group_dim),
            gate_up_weight,
            down_weight,
            gate_up_bias,
            down_bias,
            spec.activation,
            norm=chunk_norm,
            grouped_in_row=spec.grouped_in_row,
            flatten_groups=spec.flatten_groups,
            requires_grad=spec.requires_grad,
        )
        if per_group_dim is not None:
            chunk_out = chunk_out.reshape(stop - start, out_features)
        if fused_residual is not None:
            apply_residual_add(chunk_out, fused_residual, start)
            continue
        chunk_res, chunk_gate, chunk_indices = _slice_residual_chunk(
            residual_2d,
            expanded_gate_2d,
            residual_gate,
            residual_gate_indices,
            start,
            stop,
        )
        chunk_result = apply_residual(
            chunk_out,
            residual=chunk_res,
            residual_gate=chunk_gate,
            residual_gate_indices=chunk_indices,
            python_indexing=python_indexing,
            out=None if target_2d is None else target_2d[start:stop],
        )
        if chunks is not None:
            chunks.append(chunk_result)

    if chunks is not None:
        return torch.cat(chunks, dim=0).reshape(*leading_shape, out_features)
    assert target is not None
    if out is not None and target is not out:
        out.copy_(target)
        return out
    return target


__all__ = [
    "can_use_convrot_int8_fast_path",
    "protect_aliased_operands",
    "require_ffn_gpu_backend",
    "run_chunked_ffn",
    "run_generic_ffn",
]
