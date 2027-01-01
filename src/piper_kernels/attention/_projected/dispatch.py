"""Top-level dispatch and fused ConvRot INT8 fast paths for ``projected_attention``."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import torch
from torch.fx.experimental.symbolic_shapes import guard_scalar

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm.validation import Norm
from piper_kernels._residual import (
    ResidualAdd,
    apply_optional_residual,
    build_fused_residual,
    can_use_fused_residual,
    prepare_residual_target,
    validate_residual_add,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import DEFAULT_WORKSPACE_BYTES, autocast_disabled
from piper_kernels.attention._piper import dispatch as dense_attn_dispatch
from piper_kernels.ops._linear import ops as linear_ops
from piper_kernels.ops._linear.convrot.int8 import ops as int8_linear_ops
from piper_kernels.ops._linear.validation import same_tensor_storage
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from . import reference
from ._general_ops import contiguous_for_convrot_norm
from ._specs import QUANTIZED_PARAM_DTYPES, is_static_int, resolve_neg_conj
from .convrot.int8_piper import dispatch as sparse_fusion_backend
from .convrot.int8_piper import ops as sparse_ops
from .validation import ACTIVATION_DTYPES, ProjectedAttentionPlan, is_convrot_int8

type _Int8SourceCacheEntry = tuple[
    torch.Tensor,
    Norm | None,
    int,
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor],
]


def _optional_contiguous(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return None if tensor is None else resolve_neg_conj(tensor).contiguous()


def _optional_rope_f32(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return None if tensor is None else resolve_neg_conj(tensor).to(dtype=torch.float32).contiguous()


def _unpack_fast_norm(spec: Norm | None) -> tuple[torch.Tensor | None, float | None]:
    if spec is None:
        return None, None
    weight = spec._weight
    if weight is None:
        return None, spec._eps_value
    weight = resolve_neg_conj(weight)
    raw_offset = spec._weight_offset
    if raw_offset is None:
        return weight.contiguous(), spec._eps_value
    offset = spec._weight_offset_value
    # Fold weight_offset in FP32 so all projection backends apply exact FP32 (weight + offset)
    # via their existing FP32 norm_weight path without changing kernel signatures. Guard-free
    # under dynamic torch.compile when weight_offset may be symbolic (encoded strings are
    # concrete captured constants).
    if (
        (torch.compiler.is_compiling() and not isinstance(raw_offset, str))
        or isinstance(offset, torch.SymFloat)
        or offset != 0.0
    ):
        return (weight.to(dtype=torch.float32) + offset).contiguous(), spec._eps_value
    return weight.contiguous(), spec._eps_value


def _concrete_float(value: float | None) -> float | None:
    return None if value is None else float(guard_scalar(value))


def _concrete_int(value: int) -> int:
    return int(guard_scalar(value))


def _can_use_fused_residual(plan: ProjectedAttentionPlan) -> bool:
    res = plan.residual
    return res.residual is not None and can_use_fused_residual(
        leading_shape=(plan.batch, plan.seq_q),
        out_features=plan.out_features,
        residual=res.residual,
        residual_gate=res.gate,
        residual_gate_indices=res.gate_indices,
        out=res.out,
        out_aliases_operand=res.out_aliases_operand or res.out_aliases_residual,
    )


def _resolve_fused_residual(
    ref_tensor: torch.Tensor,
    plan: ProjectedAttentionPlan,
) -> ResidualAdd:
    res = plan.residual
    assert res.residual is not None
    target_candidate = (
        res.residual.clone(memory_format=torch.contiguous_format) if res.out is None else res.out
    )
    fused_res = build_fused_residual(
        target=target_candidate,
        leading_shape=(plan.batch, plan.seq_q),
        rows=cast(int, plan.batch * plan.seq_q),
        out_features=plan.out_features,
        residual_gate=res.gate,
        residual_gate_indices=res.gate_indices,
        python_indexing=res.python_indexing,
    )
    assert fused_res is not None
    validate_residual_add(ref_tensor, fused_res, plan.out_features, dtype=plan.dtype)
    if res.out is not None:
        prepare_residual_target(res.residual, res.out)
    return fused_res


def _prepare_int8_source(
    source: torch.Tensor | PreparedActivation,
    weight: ConvRotInt8Tensor,
    *,
    norm: Norm | None = None,
    cache: list[_Int8SourceCacheEntry],
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(source, PreparedActivation):
        assert norm is None
        assert source.format == "convrot_int8"
        assert source.scale is not None
        b, s = source.leading_shape
        return (
            source.data.view(b, s, source.in_features),
            source.scale.view(b, s),
        )
    # Match entries by object identity (`is`) rather than `id(...)` dict keys so
    # TorchDynamo does not install per-activation ID_MATCH guards that recompile
    # on every newly allocated input tensor.
    for cached_source, cached_norm, cached_group_size, cached_scale, cached_pair in cache:
        if (
            cached_source is source
            and cached_norm is norm
            and cached_group_size == weight.group_size
            and same_tensor_storage(cached_scale, weight.act_per_tensor_scale)
        ):
            return cached_pair
    if norm is None:
        pair = int8_linear_ops.prepare_input(
            resolve_neg_conj(source).contiguous(),
            weight.group_size,
            input_scale=weight.act_per_tensor_scale,
        )
    else:
        prep_in = contiguous_for_convrot_norm(source)
        with autocast_disabled(source.device):
            prepared = linear_ops.prepare_input(prep_in, weight, norm=norm)
        assert prepared.scale is not None
        b, s = prepared.leading_shape
        pair = (
            prepared.data.view(b, s, prepared.in_features),
            prepared.scale.view(b, s),
        )
    cache.append((source, norm, weight.group_size, weight.act_per_tensor_scale, pair))
    return pair


def _is_fast_qk_norm(spec: Norm | None) -> bool:
    if spec is None:
        return True
    if spec.name != "rms":
        return False
    eps = spec._eps_value
    return (
        not isinstance(eps, torch.SymFloat)
        and eps > 0.0
        and (spec._weight is None or spec._weight.dtype in QUANTIZED_PARAM_DTYPES)
    )


def _can_use_convrot_int8_fast_path(
    ref_tensor: torch.Tensor,
    plan: ProjectedAttentionPlan,
) -> bool:
    w = plan.weights
    t = plan.transform
    sp = plan.sparse
    if (
        plan.device.type != "cuda"
        or (sp.config is None and plan.attention != "piper")
        or not (
            is_convrot_int8(w.q)
            and is_convrot_int8(w.k)
            and is_convrot_int8(w.v)
            and is_convrot_int8(w.o)
            and (w.attn_gate is None or is_convrot_int8(w.attn_gate))
            and (sp.coarse_gate_weight is None or is_convrot_int8(sp.coarse_gate_weight))
        )
        or plan.dtype not in ACTIVATION_DTYPES
        or not _is_fast_qk_norm(t.q_norm)
        or not _is_fast_qk_norm(t.k_norm)
    ):
        return False
    # Dense projected attn_gate_weight: route to the Q-chunked general path whenever a
    # full-sequence materialized gate would exceed workspace_bytes (eager / static shapes).
    if (
        sp.config is None
        and w.attn_gate is not None
        and is_static_int(plan.batch)
        and is_static_int(plan.seq_q)
        and (plan.workspace_bytes is None or is_static_int(plan.workspace_bytes))
    ):
        budget = DEFAULT_WORKSPACE_BYTES if plan.workspace_bytes is None else plan.workspace_bytes
        gate_bytes = plan.batch * plan.seq_q * w.attn_gate.shape[0] * plan.dtype.itemsize
        if gate_bytes > budget:
            return False
    target = AcceleratorTarget.from_device(ref_tensor.device)
    return sparse_fusion_backend.supports_projection_target(
        target, head_dim=plan.head_dim
    ) and sparse_fusion_backend.supports_output_target(target)


def _resolve_coarse_key_blocks(plan: ProjectedAttentionPlan) -> int | None:
    sp = plan.sparse
    if sp.coarse_gate is None and sp.coarse_gate_weight is None:
        return None
    if sp.coarse_key_blocks is not None:
        return sp.coarse_key_blocks
    if sp.block_lengths is not None:
        return sp.block_lengths.numel()
    return cast(int, (plan.seq_q + 63) // 64)


def _run_convrot_int8(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    ref_tensor: torch.Tensor,
    plan: ProjectedAttentionPlan,
) -> torch.Tensor:
    w = plan.weights
    t = plan.transform
    sp = plan.sparse
    is_dense = sp.config is None
    assert isinstance(w.q, ConvRotInt8Tensor)
    assert isinstance(w.k, ConvRotInt8Tensor)
    assert isinstance(w.v, ConvRotInt8Tensor)
    assert isinstance(w.o, ConvRotInt8Tensor)
    assert w.attn_gate is None or isinstance(w.attn_gate, ConvRotInt8Tensor)
    assert sp.coarse_gate_weight is None or isinstance(sp.coarse_gate_weight, ConvRotInt8Tensor)

    prep_cache: list[_Int8SourceCacheEntry] = []
    kv_norm = plan.norm if plan.kv_is_primary else None
    q_in = _prepare_int8_source(input, w.q, norm=plan.norm, cache=prep_cache)
    k_in = _prepare_int8_source(plan.kv_source, w.k, norm=kv_norm, cache=prep_cache)
    v_in = _prepare_int8_source(plan.kv_source, w.v, norm=kv_norm, cache=prep_cache)
    gate_in = (
        None
        if sp.coarse_gate_weight is None
        else _prepare_int8_source(input, sp.coarse_gate_weight, norm=plan.norm, cache=prep_cache)
    )
    attn_gate = plan.attn_gate
    if w.attn_gate is not None:
        ag_in = _prepare_int8_source(input, w.attn_gate, norm=plan.norm, cache=prep_cache)
        attn_gate = int8_linear_ops.linear_prepared(
            ag_in[0],
            ag_in[1],
            w.attn_gate.qdata,
            w.attn_gate.scale,
            _optional_contiguous(w.attn_gate_bias),
            plan.dtype,
        ).view(plan.batch, plan.seq_q, plan.q_heads, w.attn_gate.shape[0] // plan.q_heads)

    cos_f32 = _optional_rope_f32(t.cos)
    sin_f32 = _optional_rope_f32(t.sin)
    k_cos_f32 = cos_f32 if t.k_cos is t.cos else _optional_rope_f32(t.k_cos)
    k_sin_f32 = sin_f32 if t.k_sin is t.sin else _optional_rope_f32(t.k_sin)
    q_norm, q_eps = _unpack_fast_norm(t.q_norm)
    k_norm, k_eps = _unpack_fast_norm(t.k_norm)

    if is_dense:
        routing_mode = 0
        ratio_profile = sparse_ops.DENSE_RATIO_PROFILE
        sparse_key_blocks = 0
        coarse_key_blocks = None
    else:
        assert sp.config is not None
        assert sp.key_blocks is not None
        routing_mode = _concrete_int(sp.config._routing_mode)
        ratio_profile = sp.config._ratio_profile
        sparse_key_blocks = sp.key_blocks
        coarse_key_blocks = _resolve_coarse_key_blocks(plan)

    fused_res = _resolve_fused_residual(ref_tensor, plan) if _can_use_fused_residual(plan) else None
    key_config = sparse_ops.KeyProjectionConfig(
        norm_epsilon=_concrete_float(k_eps),
        routing_mode=routing_mode,
        head_dim=_concrete_int(plan.head_dim),
        emit_summaries=not is_dense,
    )
    output_config = sparse_ops.AttentionOutputConfig(
        softmax_scale=float(guard_scalar(plan.eff_scale)),
        group_size=_concrete_int(w.o.group_size),
        query_norm_epsilon=_concrete_float(q_eps),
        routing_mode=routing_mode,
        coarse_scale=_concrete_float(sp.coarse_scale),
        output_dtype=plan.dtype,
        is_dense=is_dense,
        is_causal=plan.is_causal,
        window_left=-1 if plan.window_left is None else _concrete_int(plan.window_left),
        window_right=-1 if plan.window_right is None else _concrete_int(plan.window_right),
        python_indexing=False if fused_res is None else fused_res.python_indexing,
    )

    key_q, key_s, key_c, key_cs, key_sum, key_aux = sparse_ops.project_key_op(
        k_in[0],
        k_in[1],
        w.k.qdata,
        w.k.scale,
        key_config,
        norm_weight=k_norm,
        cos=k_cos_f32,
        sin=k_sin_f32,
        block_lengths=sp.block_lengths,
        bias=_optional_contiguous(w.k_bias),
    )
    val_q, val_m, val_mean = sparse_ops.project_value_op(
        v_in[0],
        v_in[1],
        w.v.qdata,
        w.v.scale,
        sp.block_lengths,
        plan.head_dim,
        _optional_contiguous(w.v_bias),
    )
    common_args = (
        q_in[0],
        q_in[1],
        w.q.qdata,
        w.q.scale,
        key_q,
        key_s,
        key_c,
        key_cs,
        val_q,
        val_m,
        val_mean,
        w.o.qdata,
        w.o.scale,
        output_config,
        ratio_profile,
        cast(int, plan.seq_kv),
        sparse_key_blocks,
        plan.workspace_bytes,
        sp.query_blocks,
        coarse_key_blocks,
        q_norm,
        _optional_contiguous(w.q_bias),
        cos_f32,
        sin_f32,
        None if is_dense else key_sum,
        None if is_dense else key_aux,
        _optional_contiguous(w.o_bias),
        w.o.act_per_tensor_scale,
        sp.block_lengths,
        None if is_dense else sp.force_block_indices,
        None if is_dense else sp.force_block_counts,
        _optional_contiguous(sp.coarse_gate),
        None if gate_in is None else gate_in[0],
        None if gate_in is None else gate_in[1],
        None if sp.coarse_gate_weight is None else sp.coarse_gate_weight.qdata,
        None if sp.coarse_gate_weight is None else sp.coarse_gate_weight.scale,
        _optional_contiguous(sp.coarse_gate_bias),
        plan.sinks,
        attn_gate,
    )
    if fused_res is not None:
        sparse_ops.projected_query_attention_residual_add_op(
            fused_res.base, fused_res.gate, fused_res.gate_indices, *common_args
        )
        return fused_res.base
    proj = sparse_ops.projected_query_attention_output_op(*common_args)
    return apply_optional_residual(
        proj,
        residual=plan.residual.residual,
        residual_gate=plan.residual.gate,
        residual_gate_indices=plan.residual.gate_indices,
        python_indexing=plan.residual.python_indexing,
        out=plan.residual.out,
    )


def dispatch_projected_attention(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
) -> torch.Tensor:
    """Route a validated plan to fused ConvRot INT8 fast paths or general execution."""
    ref_tensor = input.data if isinstance(input, PreparedActivation) else input
    if plan.sparse.config is None and plan.attention == "piper" and not plan.is_meta_or_fake:
        target = AcceleratorTarget.from_device(ref_tensor.device)
        if not dense_attn_dispatch.supports_target(target):
            if plan.requested_attention == "auto":
                plan = replace(plan, attention="sdpa")
            else:
                raise ValueError(
                    "projected_attention(..., attention='piper') requires a supported "
                    f"NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {ref_tensor.device}"
                )
    if _can_use_convrot_int8_fast_path(ref_tensor, plan):
        return _run_convrot_int8(input, ref_tensor, plan)
    return reference.run_general_projected_attention(input, plan)


__all__ = ["dispatch_projected_attention"]
