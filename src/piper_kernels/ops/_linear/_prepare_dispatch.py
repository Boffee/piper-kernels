"""Input preparation, fused ConvRot INT8 encoding, and sibling deduplication for linear ops."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import torch

from piper_kernels._input_activations import (
    Activation,
    PreparedActivation,
    apply_activation,
    pack_activation_op_params,
)
from piper_kernels._triton import runtime
from piper_kernels._triton.grid import can_fuse_all_reduce_rows
from piper_kernels._validation import (
    autocast_disabled,
    in_fake_mode,
    is_fake_or_compiling,
)
from piper_kernels.collectives import all_reduce
from piper_kernels.weights._convrot.int8._rms_norm import (
    all_reduce_rms_norm_rotate_quantize_input,
    rms_norm_rotate_quantize_input,
)
from piper_kernels.weights._convrot.int8.validation import can_fuse_grouped_in_row
from piper_kernels.weights._dispatch import QuantizedWeight

from ._common import cast_for_autocast
from ._norm_dispatch import (
    CollectiveSpec,
    apply_collective_norm_or_residual,
    apply_norm_or_residual_fallback,
    as_2d_view,
    can_view_2d,
)
from ._storage import same_tensor_storage
from .convrot.int8 import dispatch as int8_backend
from .convrot.int8 import ops as int8_ops
from .validation import (
    NormSpec,
    PreparedSpec,
    PrepDescriptor,
    ValidatedProjectionSpec,
    is_convrot_int8,
    is_convrot_trellis,
)


def _empty_convrot_int8_prepared(
    like: torch.Tensor,
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    group_size: int,
    input_scale_source: torch.Tensor | None,
) -> PreparedActivation:
    return PreparedActivation(
        format="convrot_int8",
        data=like.new_empty((*leading_shape, in_features), dtype=torch.int8),
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=like.new_empty(leading_shape, dtype=torch.float32),
        group_size=group_size,
        input_scale_source=input_scale_source,
    )


def _empty_unquantized_prepared(
    like: torch.Tensor,
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
) -> PreparedActivation:
    return PreparedActivation(
        format="unquantized",
        data=like.new_empty((*leading_shape, in_features), dtype=logical_dtype),
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
    )


def _prepare_unquantized_activation(
    x: torch.Tensor,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    activation: Activation | None,
) -> PreparedActivation:
    activated = apply_activation(x, activation)
    if activated.dtype is not logical_dtype:
        activated = activated.to(dtype=logical_dtype)
    return PreparedActivation(
        format="unquantized",
        data=activated,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
    )


def _try_fused_convrot_int8_collective(
    x: torch.Tensor,
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    rows: int | torch.SymInt,
    group_size: int,
    input_scale_source: torch.Tensor | None,
    collective_spec: CollectiveSpec,
    norm_spec: NormSpec | None,
) -> PreparedActivation | None:
    if (
        x.device.type != "cuda"
        or in_fake_mode((x,))
        or isinstance(rows, torch.SymInt)
        or isinstance(in_features, torch.SymInt)
        or (norm_spec is not None and norm_spec.weight is not None and norm_spec.weight.ndim == 2)
        or (norm_spec is not None and not norm_spec.has_rms_norm and norm_spec.gate is not None)
        or not runtime.supports_device(x.device)
    ):
        return None
    if input_scale_source is not None and (
        input_scale_source.is_neg() or input_scale_source.is_conj()
    ):
        return None
    mb = collective_spec.mailbox
    warmup_only = mb._is_warmup_only()
    if warmup_only and mb._is_fake_or_meta():
        return _empty_convrot_int8_prepared(
            x,
            logical_dtype=logical_dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            group_size=group_size,
            input_scale_source=input_scale_source,
        )
    if not can_fuse_all_reduce_rows(
        rows,
        in_features,
        x.element_size(),
        slot_bytes=mb.specs.slot_bytes,
        max_blocks=mb.specs.max_blocks,
    ):
        return None

    inp_2d = as_2d_view(x, rows, in_features)
    res_2d = (
        None
        if (norm_spec is None or norm_spec.residual is None)
        else as_2d_view(norm_spec.residual, rows, in_features)
    )
    gate_2d: torch.Tensor | None = None
    if norm_spec is not None and norm_spec.gate is not None:
        if can_view_2d(norm_spec.gate):
            gate_2d = as_2d_view(norm_spec.gate, rows, in_features)
        elif warmup_only:
            gate_2d = torch.empty(
                (rows, in_features),
                dtype=norm_spec.gate.dtype,
                device=norm_spec.gate.device,
            )
        else:
            gate_2d = as_2d_view(norm_spec.gate.contiguous(), rows, in_features)
    norm_out_2d = (
        None
        if (norm_spec is None or norm_spec.norm_out is None)
        else as_2d_view(norm_spec.norm_out, rows, in_features)
    )
    with autocast_disabled(x.device):
        q_2d, s_1d = all_reduce_rms_norm_rotate_quantize_input(
            inp_2d,
            group_size,
            mb.data_ptrs,
            mb.flag_ptrs,
            mb.state,
            rank=mb.rank,
            world_size=mb.world_size,
            slot_bytes=mb.specs.slot_bytes,
            num_slots=mb.specs.num_slots,
            flag_row_stride=mb.specs.flag_row_stride,
            is_p2p_push=mb.transport == "p2p_push",
            timeout_ns=collective_spec.timeout_ns,
            residual_2d=res_2d,
            input_norm=None if norm_spec is None else norm_spec.input_norm,
            has_rms_norm=False if norm_spec is None else norm_spec.has_rms_norm,
            norm_weight=None if norm_spec is None else norm_spec.weight,
            norm_eps=1e-6 if norm_spec is None else norm_spec.eps,
            norm_weight_offset=0.0 if norm_spec is None else norm_spec.weight_offset,
            norm_gate_2d=gate_2d,
            norm_gate_type="silu" if norm_spec is None else norm_spec.gate_type,
            norm_before_gate=True if norm_spec is None else norm_spec.norm_before_gate,
            norm_out_2d=norm_out_2d,
            input_scale=input_scale_source,
            warmup_only=warmup_only,
        )
    if norm_spec is not None and not warmup_only:
        if norm_spec.residual is not None:
            torch.autograd.graph.increment_version(norm_spec.residual)
        if norm_spec.norm_out is not None:
            torch.autograd.graph.increment_version(norm_spec.norm_out)
    return PreparedActivation(
        format="convrot_int8",
        data=q_2d.view((*leading_shape, in_features)),
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=s_1d.view(leading_shape),
        group_size=group_size,
        input_scale_source=input_scale_source,
    )


def _try_fused_convrot_int8_norm(
    x: torch.Tensor,
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    rows: int | torch.SymInt,
    group_size: int,
    input_scale_source: torch.Tensor | None,
    norm_spec: NormSpec,
) -> PreparedActivation | None:
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and in_fake_mode((x,))
    flatten_groups = norm_spec.flatten_groups
    grouped_ok = True
    if norm_spec.weight is not None and norm_spec.weight.ndim == 2:
        g_dim, h_dim = norm_spec.weight.shape
        if isinstance(g_dim, torch.SymInt) or isinstance(h_dim, torch.SymInt):
            grouped_ok = False
        elif norm_spec.grouped_in_row:
            grouped_ok = can_fuse_grouped_in_row(g_dim, h_dim, group_size)
        else:
            grouped_ok = g_dim > 0 and h_dim > 0
    triton_ok = (
        grouped_ok
        and x.device.type == "cuda"
        and not is_standalone_fake
        and not isinstance(in_features, torch.SymInt)
        and can_view_2d(x, flatten_groups=flatten_groups)
        and (
            norm_spec.residual is None
            or can_view_2d(norm_spec.residual, flatten_groups=flatten_groups)
        )
        and (norm_spec.gate is None or can_view_2d(norm_spec.gate, flatten_groups=flatten_groups))
        and (
            norm_spec.norm_out is None
            or can_view_2d(norm_spec.norm_out, flatten_groups=flatten_groups)
        )
    )
    if triton_ok and not is_compiling:
        read_tensors = tuple(
            t
            for t in (
                x,
                norm_spec.weight,
                norm_spec.input_norm_weight,
                norm_spec.gate,
                input_scale_source,
            )
            if t is not None
        )
        if any(t.is_neg() or t.is_conj() for t in read_tensors):
            triton_ok = False
    if not (triton_ok and (is_compiling or runtime.supports_device(x.device))):
        return None
    inp = torch.resolve_neg(torch.resolve_conj(x)) if is_compiling else x
    n_weight = (
        torch.resolve_neg(torch.resolve_conj(norm_spec.weight))
        if is_compiling and norm_spec.weight is not None
        else norm_spec.weight
    )
    n_gate = (
        torch.resolve_neg(torch.resolve_conj(norm_spec.gate))
        if is_compiling and norm_spec.gate is not None
        else norm_spec.gate
    )
    static_scale = (
        torch.resolve_neg(torch.resolve_conj(input_scale_source))
        if is_compiling and input_scale_source is not None
        else input_scale_source
    )
    inp_2d = as_2d_view(inp, rows, in_features, flatten_groups=flatten_groups)
    res_2d = (
        None
        if norm_spec.residual is None
        else as_2d_view(norm_spec.residual, rows, in_features, flatten_groups=flatten_groups)
    )
    gate_cols = (
        in_features
        if norm_spec.gate_broadcast_width == 1
        else (in_features // norm_spec.gate_broadcast_width)
    )
    gate_2d = (
        None
        if n_gate is None
        else as_2d_view(n_gate, rows, gate_cols, flatten_groups=flatten_groups)
    )
    norm_out_2d = (
        None
        if norm_spec.norm_out is None
        else as_2d_view(norm_spec.norm_out, rows, in_features, flatten_groups=flatten_groups)
    )
    with autocast_disabled(x.device):
        q_2d, s_1d = rms_norm_rotate_quantize_input(
            inp_2d,
            group_size,
            residual_2d=res_2d,
            input_norm=norm_spec.input_norm,
            has_rms_norm=norm_spec.has_rms_norm,
            norm_weight=n_weight,
            norm_eps=norm_spec.eps,
            norm_weight_offset=norm_spec.weight_offset,
            norm_gate_2d=gate_2d,
            norm_gate_type=norm_spec.gate_type,
            norm_before_gate=norm_spec.norm_before_gate,
            gate_broadcast_width=norm_spec.gate_broadcast_width,
            norm_out_2d=norm_out_2d,
            input_scale=static_scale,
            grouped_in_row=norm_spec.grouped_in_row,
        )
    if not is_compiling:
        if norm_spec.residual is not None:
            torch.autograd.graph.increment_version(norm_spec.residual)
        if norm_spec.norm_out is not None:
            torch.autograd.graph.increment_version(norm_spec.norm_out)
    return PreparedActivation(
        format="convrot_int8",
        data=q_2d.view((*leading_shape, in_features)),
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=s_1d.view(leading_shape),
        group_size=group_size,
        input_scale_source=input_scale_source,
    )


def _prepare_convrot_int8(
    x: torch.Tensor,
    *,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    group_size: int,
    activation: Activation | None = None,
    input_scale_source: torch.Tensor | None = None,
    norm_spec: NormSpec | None = None,
    collective_spec: CollectiveSpec | None = None,
) -> PreparedActivation:
    require_quantized_linear_device(x, subject="ConvRot INT8 input preparation requires")
    if norm_spec is not None or collective_spec is not None:
        rows = math.prod(leading_shape)
        if (
            x.device.type == "meta"
            or (not isinstance(rows, torch.SymInt) and rows == 0)
            or (not isinstance(in_features, torch.SymInt) and in_features == 0)
        ):
            return _empty_convrot_int8_prepared(
                x,
                logical_dtype=logical_dtype,
                leading_shape=leading_shape,
                in_features=in_features,
                group_size=group_size,
                input_scale_source=input_scale_source,
            )
        source = x
        if collective_spec is not None:
            if activation is None:
                fused = _try_fused_convrot_int8_collective(
                    x,
                    logical_dtype=logical_dtype,
                    leading_shape=leading_shape,
                    in_features=in_features,
                    rows=rows,
                    group_size=group_size,
                    input_scale_source=input_scale_source,
                    collective_spec=collective_spec,
                    norm_spec=norm_spec,
                )
                if fused is not None:
                    return fused
            source = all_reduce(x, collective_spec.mailbox, timeout_ns=collective_spec.timeout_ns)
            if collective_spec.mailbox._is_warmup_only():
                return _empty_convrot_int8_prepared(
                    x,
                    logical_dtype=logical_dtype,
                    leading_shape=leading_shape,
                    in_features=in_features,
                    group_size=group_size,
                    input_scale_source=input_scale_source,
                )
        if norm_spec is not None:
            if activation is None:
                fused = _try_fused_convrot_int8_norm(
                    source,
                    logical_dtype=logical_dtype,
                    leading_shape=leading_shape,
                    in_features=in_features,
                    rows=rows,
                    group_size=group_size,
                    input_scale_source=input_scale_source,
                    norm_spec=norm_spec,
                )
                if fused is not None:
                    return fused
            source = apply_norm_or_residual_fallback(source, norm_spec)
    else:
        source = x.resolve_neg().resolve_conj()

    with autocast_disabled(source.device):
        qdata, row_scales = int8_ops.prepare_input(
            source,
            group_size,
            None if activation is None else activation.name,
            input_scale_source,
            up_first=False if activation is None else activation._up_first,
            act_params=pack_activation_op_params(activation),
        )
    return PreparedActivation(
        format="convrot_int8",
        data=qdata,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
        scale=row_scales,
        group_size=group_size,
        input_scale_source=input_scale_source,
    )


def _prepare_stacked_unquantized_input(
    converted_input: torch.Tensor,
    logical_dtype: torch.dtype,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    norm_spec: NormSpec | None,
    collective_spec: CollectiveSpec | None,
) -> PreparedActivation:
    if converted_input.device.type not in ("cuda", "meta") or (
        converted_input.device.type == "cuda"
        and not is_fake_or_compiling((converted_input,))
        and not runtime.supports_device(converted_input.device)
    ):
        raise ValueError(
            "MoE input preparation requires a supported CUDA or ROCm GPU, "
            f"got {converted_input.device}"
        )
    rows = math.prod(leading_shape)
    if (isinstance(rows, int) and rows == 0) or converted_input.device.type == "meta":
        return _empty_unquantized_prepared(
            converted_input,
            logical_dtype=logical_dtype,
            leading_shape=leading_shape,
            in_features=in_features,
        )
    source = apply_collective_norm_or_residual(converted_input, collective_spec, norm_spec)
    if collective_spec is not None and collective_spec.mailbox._is_warmup_only():
        return _empty_unquantized_prepared(
            converted_input,
            logical_dtype=logical_dtype,
            leading_shape=leading_shape,
            in_features=in_features,
        )
    resolved = source.resolve_neg().resolve_conj()
    needs_clone = (
        not resolved.is_contiguous()
        or (norm_spec is None and collective_spec is None)
        or (norm_spec is not None and norm_spec.norm_out is not None)
    )
    data = resolved.clone(memory_format=torch.contiguous_format) if needs_clone else resolved
    return PreparedActivation(
        format="unquantized",
        data=data,
        logical_dtype=logical_dtype,
        leading_shape=leading_shape,
        in_features=in_features,
    )


def prepare_validated_input(
    converted_input: torch.Tensor,
    converted_weight: torch.Tensor,
    leading_shape: tuple[int | torch.SymInt, ...],
    in_features: int | torch.SymInt,
    activation: Activation | None,
    norm_spec: NormSpec | None = None,
    collective_spec: CollectiveSpec | None = None,
) -> PreparedActivation:
    """Prepare a validated input tensor for unquantized, stacked, INT8, or Trellis weights."""
    if is_convrot_int8(converted_weight):
        return _prepare_convrot_int8(
            converted_input,
            logical_dtype=converted_weight.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            group_size=converted_weight.group_size,
            activation=activation,
            input_scale_source=converted_weight.act_per_tensor_scale,
            norm_spec=norm_spec,
            collective_spec=collective_spec,
        )

    if is_convrot_trellis(converted_weight):
        if converted_input.device.type not in ("cuda", "meta"):
            raise ValueError(
                "ConvRot Trellis input preparation requires a supported CUDA or ROCm GPU, "
                f"got {converted_input.device}"
            )
        return _prepare_convrot_int8(
            converted_input,
            logical_dtype=converted_weight.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
            group_size=converted_weight.group_size,
            activation=activation,
            input_scale_source=None,
            norm_spec=norm_spec,
            collective_spec=collective_spec,
        )

    if converted_weight.ndim == 3:
        return _prepare_stacked_unquantized_input(
            converted_input,
            converted_weight.dtype,
            leading_shape,
            in_features,
            norm_spec,
            collective_spec,
        )

    converted_input = apply_collective_norm_or_residual(converted_input, collective_spec, norm_spec)
    if collective_spec is not None and collective_spec.mailbox._is_warmup_only():
        return _empty_unquantized_prepared(
            converted_input,
            logical_dtype=converted_weight.dtype,
            leading_shape=leading_shape,
            in_features=in_features,
        )

    return _prepare_unquantized_activation(
        converted_input,
        converted_weight.dtype,
        leading_shape,
        in_features,
        activation,
    )


def require_quantized_linear_device(
    device_tensor: torch.Tensor,
    *,
    subject: str = "Quantized linear projections require",
) -> None:
    """Validate that a quantized linear projection runs on a supported GPU or meta device."""
    if device_tensor.device.type not in ("cuda", "meta"):
        raise ValueError(f"{subject} a supported CUDA or ROCm GPU, got {device_tensor.device}")
    if device_tensor.device.type == "cuda" and not is_fake_or_compiling((device_tensor,)):
        int8_backend.require_linear_target(device_tensor)


def _weight_prep_descriptor(weight: torch.Tensor) -> PrepDescriptor:
    if is_convrot_int8(weight):
        return (
            "convrot_int8",
            weight.dtype,
            weight.group_size,
            weight.act_per_tensor_scale,
        )
    if is_convrot_trellis(weight):
        return ("convrot_int8", weight.dtype, weight.group_size, None)
    return ("unquantized", weight.dtype, 0, None)


def _descriptors_match(left: PrepDescriptor, right: PrepDescriptor) -> bool:
    l_fmt, l_dtype, l_gs, l_scale = left
    r_fmt, r_dtype, r_gs, r_scale = right
    return (
        l_fmt == r_fmt
        and l_dtype is r_dtype
        and l_gs == r_gs
        and same_tensor_storage(l_scale, r_scale)
    )


def _find_matching_prepared_index(
    cache: list[tuple[PrepDescriptor, PreparedActivation]],
    descriptor: PrepDescriptor,
) -> int | None:
    for idx, (cached_descriptor, _prepared) in enumerate(cache):
        if _descriptors_match(cached_descriptor, descriptor):
            return idx
    return None


def convert_projection_specs(
    validated_specs: Sequence[ValidatedProjectionSpec],
    *,
    warmup_only: bool = False,
) -> tuple[list[PreparedSpec], int]:
    """Cast validated sibling weights/biases and count distinct input-preparation formats."""
    prepared_specs: list[PreparedSpec] = []
    unique_descriptors: list[PrepDescriptor] = []
    for weight, weight_dtype, bias, bias_dtype, in_features in validated_specs:
        converted_weight = cast_for_autocast(weight, weight_dtype)
        converted_bias = (
            None
            if bias is None
            else cast_for_autocast(bias, bias_dtype if bias_dtype is not None else bias.dtype)
        )
        canonical_bias = (
            converted_bias
            if (
                converted_bias is None
                or warmup_only
                or not isinstance(converted_weight, QuantizedWeight)
            )
            else converted_bias.contiguous()
        )
        descriptor = _weight_prep_descriptor(converted_weight)
        if not any(_descriptors_match(existing, descriptor) for existing in unique_descriptors):
            unique_descriptors.append(descriptor)
        prepared_specs.append((converted_weight, canonical_bias, in_features, descriptor))
    return prepared_specs, len(unique_descriptors)


def prepare_projection_inputs(
    converted_input: torch.Tensor,
    prepared_specs: Sequence[PreparedSpec],
    num_unique_descriptors: int,
    leading_shape: tuple[int | torch.SymInt, ...],
    activation: Activation | None,
    norm_spec: NormSpec | None,
    collective_spec: CollectiveSpec | None,
    *,
    warmup_only: bool = False,
) -> list[tuple[int, PreparedActivation]]:
    """Prepare and deduplicate sibling inputs, fusing ``norm_out`` into ConvRot when eligible."""
    cache: list[tuple[PrepDescriptor, PreparedActivation]] = []
    prep_input = converted_input
    prep_norm_spec = norm_spec
    prep_collective_spec = collective_spec
    if (norm_spec is not None or collective_spec is not None) and num_unique_descriptors > 1:
        can_fuse_norm_out = norm_spec is not None and norm_spec.has_rms_norm and activation is None
        quant_spec = (
            next((s for s in prepared_specs if s[3][0] == "convrot_int8"), None)
            if can_fuse_norm_out
            else None
        )
        if quant_spec is not None:
            assert norm_spec is not None
            quant_weight, _, quant_in_features, quant_descriptor = quant_spec
            norm_buf = torch.empty(
                converted_input.shape,
                dtype=converted_input.dtype,
                device=converted_input.device,
            )
            fused_prepared = prepare_validated_input(
                converted_input,
                quant_weight,
                leading_shape,
                quant_in_features,
                activation,
                replace(norm_spec, norm_out=norm_buf),
                collective_spec,
            )
            cache.append((quant_descriptor, fused_prepared))
            prep_input = norm_buf.flatten(-2) if norm_spec.flatten_groups else norm_buf
        else:
            prep_input = apply_collective_norm_or_residual(
                converted_input, collective_spec, norm_spec
            )
        if warmup_only:
            return []
        prep_norm_spec = None
        prep_collective_spec = None

    prepared_per_spec: list[tuple[int, PreparedActivation]] = []
    for converted_weight, _canonical_bias, in_features, descriptor in prepared_specs:
        match_idx = _find_matching_prepared_index(cache, descriptor)
        if match_idx is None:
            prepared = prepare_validated_input(
                prep_input,
                converted_weight,
                leading_shape,
                in_features,
                activation,
                prep_norm_spec,
                prep_collective_spec,
            )
            if warmup_only:
                return []
            match_idx = len(cache)
            cache.append((descriptor, prepared))
        prepared_per_spec.append((match_idx, cache[match_idx][1]))
    return prepared_per_spec


__all__ = [
    "convert_projection_specs",
    "prepare_projection_inputs",
    "prepare_validated_input",
    "require_quantized_linear_device",
]
