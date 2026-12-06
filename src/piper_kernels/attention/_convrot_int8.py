"""Fused ConvRot INT8 dense and sparse fast paths for ``projected_attention``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from piper_kernels._residual import (
    ResidualAdd,
    apply_optional_residual,
    validate_residual_add,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._convrot_int8_piper import _backend as dense_proj_backend
from piper_kernels.attention._convrot_int8_piper import key as dense_key
from piper_kernels.attention._convrot_int8_piper import output as dense_output
from piper_kernels.attention._convrot_int8_piper import value as dense_value
from piper_kernels.attention._convrot_int8_sparse_piper import _backend as sparse_fusion_backend
from piper_kernels.attention._convrot_int8_sparse_piper import key as sparse_key
from piper_kernels.attention._convrot_int8_sparse_piper import output as sparse_output
from piper_kernels.attention._convrot_int8_sparse_piper import value as sparse_value
from piper_kernels.attention._piper import _backend as dense_attn_backend
from piper_kernels.attention._piper import _quantized_dispatch as dense_quantized_dispatch
from piper_kernels.attention._sparse_piper import _backend as sparse_attn_backend
from piper_kernels.attention._sparse_piper._contracts import slice_force_blocks_for_heads
from piper_kernels.ops._linear.convrot.int8 import _backend as int8_linear_backend
from piper_kernels.ops._linear.convrot.int8 import _ops as int8_linear_ops
from piper_kernels.weights._convrot.int8 import ConvRotInt8Tensor

if TYPE_CHECKING:
    from piper_kernels.attention._ops import _AttentionPlan
    from piper_kernels.ops._linear._ops import PreparedInput

_ACTIVATION_DTYPES = (torch.float16, torch.bfloat16)
_FAST_NORM_AND_BIAS_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@dataclass(frozen=True, slots=True)
class _FastInputs:
    q_in: tuple[torch.Tensor, torch.Tensor]
    k_in: tuple[torch.Tensor, torch.Tensor]
    v_in: tuple[torch.Tensor, torch.Tensor]
    cos_f32: torch.Tensor
    sin_f32: torch.Tensor
    k_cos_f32: torch.Tensor
    k_sin_f32: torch.Tensor
    gate_in: tuple[torch.Tensor, torch.Tensor] | None = None


def _can_use_fused_residual(plan: _AttentionPlan) -> bool:
    res = plan.residual
    if (
        res.residual is None
        or res.out_aliases_operand
        or (res.out is not None and not res.out.is_contiguous())
    ):
        return False
    if res.gate is None:
        return True
    if res.gate.dtype is not res.residual.dtype:
        return False
    if res.gate_indices is not None:
        return True
    shape = tuple(res.gate.shape)
    out_features = plan.out_features
    if shape in ((out_features,), (1, out_features), (1, 1, out_features)):
        return res.gate.stride(-1) == 1
    return (
        shape
        in (
            (plan.batch, 1, out_features),
            (plan.batch, plan.seq_q, out_features),
        )
        and res.gate.is_contiguous()
    )


def _build_fused_residual(
    target: torch.Tensor,
    plan: _AttentionPlan,
    *,
    force_unit: bool = False,
) -> ResidualAdd:
    rows = cast(int, plan.batch * plan.seq_q)
    out_features = plan.out_features
    res = plan.residual
    if force_unit or res.gate is None:
        gate = target.new_ones((1, out_features))
        indices = torch.zeros((rows,), dtype=torch.int32, device=target.device)
        return ResidualAdd(base=target, gate=gate, gate_indices=indices, python_indexing=False)
    if res.gate_indices is not None:
        return ResidualAdd(
            base=target,
            gate=res.gate,
            gate_indices=res.gate_indices,
            python_indexing=res.python_indexing,
        )
    shape = tuple(res.gate.shape)
    if shape in ((out_features,), (1, out_features), (1, 1, out_features)):
        gate = res.gate.reshape(1, out_features)
        indices = torch.zeros((rows,), dtype=torch.int32, device=target.device)
    elif shape == (plan.batch, 1, out_features):
        gate = res.gate.reshape(cast(int, plan.batch), out_features)
        indices = torch.arange(cast(int, plan.batch), dtype=torch.int32, device=target.device)
        indices = indices.repeat_interleave(cast(int, plan.seq_q))
    else:
        gate = res.gate.reshape(rows, out_features)
        indices = torch.arange(rows, dtype=torch.int32, device=target.device)
    return ResidualAdd(base=target, gate=gate, gate_indices=indices, python_indexing=False)


def _prepare_residual_target(residual: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
    if out is residual:
        return residual
    if out is None:
        return residual.clone(memory_format=torch.contiguous_format)
    out.copy_(residual)
    return out


def _resolve_fused_residual(
    input: torch.Tensor,  # noqa: A002
    plan: _AttentionPlan,
) -> tuple[torch.Tensor, ResidualAdd]:
    assert plan.residual.residual is not None
    if plan.residual.out is None:
        target = plan.residual.residual.clone(memory_format=torch.contiguous_format)
        fused_res = _build_fused_residual(target, plan)
        validate_residual_add(input, fused_res, plan.out_features)
        return target, fused_res
    fused_res = _build_fused_residual(plan.residual.out, plan)
    validate_residual_add(input, fused_res, plan.out_features)
    target = _prepare_residual_target(plan.residual.residual, plan.residual.out)
    return target, fused_res


def _resolve_chunk_rows(chunk_rows: int | None, alignment: int) -> int | None:
    if chunk_rows is None:
        return None
    return max(alignment, (chunk_rows // alignment) * alignment)


type _Int8SourceCacheEntry = tuple[
    torch.Tensor,
    int,
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor],
]


def _prepare_int8_source(
    source: torch.Tensor,
    weight: ConvRotInt8Tensor,
    *,
    prepared_input: PreparedInput | None,
    source_is_primary: bool,
    cache: list[_Int8SourceCacheEntry],
) -> tuple[torch.Tensor, torch.Tensor]:
    # Match entries by object identity (`is`) rather than `id(...)` dict keys so
    # TorchDynamo does not install per-activation ID_MATCH guards that recompile
    # on every newly allocated input tensor.
    for cached_source, cached_group_size, cached_scale, cached_pair in cache:
        if (
            cached_source is source
            and cached_group_size == weight.group_size
            and cached_scale is weight.act_per_tensor_scale
        ):
            return cached_pair
    if (
        source_is_primary
        and prepared_input is not None
        and prepared_input.format == "convrot_int8"
        and prepared_input.group_size == weight.group_size
        and prepared_input.input_scale_source is weight.act_per_tensor_scale
        and prepared_input.scale is not None
    ):
        pair = (
            prepared_input.data.view(source.shape[0], source.shape[1], source.shape[2]),
            prepared_input.scale.view(source.shape[0], source.shape[1]),
        )
        cache.append((source, weight.group_size, weight.act_per_tensor_scale, pair))
        return pair
    pair = int8_linear_ops.prepare_input(
        source.contiguous(),
        weight.group_size,
        input_scale=weight.act_per_tensor_scale,
    )
    cache.append((source, weight.group_size, weight.act_per_tensor_scale, pair))
    return pair


def _fast_path_optional_dtypes_ok(plan: _AttentionPlan) -> bool:
    tensors = (
        plan.transform.q_norm_weight,
        plan.transform.k_norm_weight,
        plan.weights.q_bias,
        plan.weights.k_bias,
        plan.weights.v_bias,
        plan.weights.o_bias,
        plan.sparse.coarse_gate_bias,
    )
    return all(t is None or t.dtype in _FAST_NORM_AND_BIAS_DTYPES for t in tensors)


def _can_use_dense_fast_path(input: torch.Tensor, plan: _AttentionPlan) -> bool:  # noqa: A002
    w = plan.weights
    t = plan.transform
    if not (
        isinstance(w.q, ConvRotInt8Tensor)
        and isinstance(w.k, ConvRotInt8Tensor)
        and isinstance(w.v, ConvRotInt8Tensor)
        and isinstance(w.o, ConvRotInt8Tensor)
    ):
        return False
    if (
        input.device.type != "cuda"
        or input.dtype not in _ACTIVATION_DTYPES
        or plan.head_dim not in (64, 128)
        or plan.window_left is not None
        or plan.window_right is not None
        or not (t.q_use_norm and t.k_use_norm)
        or t.cos is None
        or t.sin is None
        or t.k_cos is None
        or t.k_sin is None
        or not _fast_path_optional_dtypes_ok(plan)
    ):
        return False
    if (
        plan.head_slices > 1
        and ((plan.q_heads // plan.head_slices) * plan.head_dim) % w.o.group_size != 0
    ):
        return False

    target = AcceleratorTarget.from_device(input.device)
    return (
        dense_proj_backend.select_projection_backend(input, head_dim=plan.head_dim, target=target)
        is not None
        and dense_attn_backend.select_backend(target) is not None
        and int8_linear_backend.select_linear_backend(input, target=target) is not None
    )


def _run_dense_slices(
    plan: _AttentionPlan,
    fast: _FastInputs,
    *,
    base_target: torch.Tensor,
    fused_res: ResidualAdd,
    qk_quant: str,
    resolved_chunk_rows: int | None,
) -> torch.Tensor:
    w = plan.weights
    assert isinstance(w.q, ConvRotInt8Tensor)
    assert isinstance(w.k, ConvRotInt8Tensor)
    assert isinstance(w.v, ConvRotInt8Tensor)
    assert isinstance(w.o, ConvRotInt8Tensor)
    q_norm = (
        None if plan.transform.q_norm_weight is None else plan.transform.q_norm_weight.contiguous()
    )
    k_norm = (
        None if plan.transform.k_norm_weight is None else plan.transform.k_norm_weight.contiguous()
    )
    q_bias = None if w.q_bias is None else w.q_bias.contiguous()
    k_bias = None if w.k_bias is None else w.k_bias.contiguous()
    v_bias = None if w.v_bias is None else w.v_bias.contiguous()
    o_bias = None if w.o_bias is None else w.o_bias.contiguous()
    slices = plan.head_slices
    q_slice_heads = plan.q_heads // slices
    q_slice_rows = q_slice_heads * plan.head_dim
    kv_slice_rows = (plan.kv_heads // slices) * plan.head_dim
    slice_chunk_rows = None if resolved_chunk_rows is None else resolved_chunk_rows * slices
    key_length = cast(int, plan.kv_source.shape[1])

    for idx in range(slices):
        qs0, qs1 = idx * q_slice_rows, (idx + 1) * q_slice_rows
        ks0, ks1 = idx * kv_slice_rows, (idx + 1) * kv_slice_rows
        h0, h1 = idx * q_slice_heads, (idx + 1) * q_slice_heads
        sinks_slice = plan.sinks if (slices == 1 or plan.sinks is None) else plan.sinks[h0:h1]
        attn_gate_slice = (
            plan.attn_gate
            if (slices == 1 or plan.attn_gate is None)
            else plan.attn_gate[:, :, h0:h1, :]
        )
        qw_q = w.q.qdata if slices == 1 else w.q.qdata[qs0:qs1]
        qw_s = w.q.scale if slices == 1 else w.q.scale[qs0:qs1]
        qb = q_bias if (slices == 1 or q_bias is None) else q_bias[qs0:qs1]
        kw_q = w.k.qdata if slices == 1 else w.k.qdata[ks0:ks1]
        kw_s = w.k.scale if slices == 1 else w.k.scale[ks0:ks1]
        kb = k_bias if (slices == 1 or k_bias is None) else k_bias[ks0:ks1]
        vw_q = w.v.qdata if slices == 1 else w.v.qdata[ks0:ks1]
        vw_s = w.v.scale if slices == 1 else w.v.scale[ks0:ks1]
        vb = v_bias if (slices == 1 or v_bias is None) else v_bias[ks0:ks1]
        ow_q = w.o.qdata if slices == 1 else w.o.qdata[:, qs0:qs1].contiguous()
        ob = o_bias if idx == 0 else None

        key_q, key_s, key_c = dense_key._project_key_op(
            fast.k_in[0],
            fast.k_in[1],
            kw_q,
            kw_s,
            k_norm,
            fast.k_cos_f32,
            fast.k_sin_f32,
            plan.transform.norm_eps,
            kb,
            head_dim=plan.head_dim,
            qk_quantization=qk_quant,
        )
        val_q, val_m, val_l, val_mean = dense_value._project_value_op(
            fast.v_in[0],
            fast.v_in[1],
            vw_q,
            vw_s,
            vb,
            head_dim=plan.head_dim,
            is_causal=plan.is_causal,
        )
        dense_output._projected_query_attention_residual_add_op(
            base_target,
            fused_res.gate,
            fused_res.gate_indices,
            fused_res.python_indexing,
            fast.q_in[0],
            fast.q_in[1],
            qw_q,
            qw_s,
            q_norm,
            fast.cos_f32,
            fast.sin_f32,
            plan.transform.norm_eps,
            plan.eff_scale,
            qb,
            key_q,
            key_s,
            key_c,
            val_q,
            val_m,
            val_l,
            val_mean,
            key_length,
            plan.is_causal,
            ow_q,
            w.o.scale,
            ob,
            w.o.group_size,
            w.o.act_per_tensor_scale,
            head_dim=plan.head_dim,
            query_chunk_rows=slice_chunk_rows,
            sinks=sinks_slice,
            attn_gate=attn_gate_slice,
        )
        del key_q, key_s, key_c, val_q, val_m, val_l, val_mean
    return base_target


def try_run_dense(input: torch.Tensor, plan: _AttentionPlan) -> torch.Tensor | None:  # noqa: A002
    """Execute the fused ConvRot INT8 dense fast path when eligible, else return ``None``."""
    if not _can_use_dense_fast_path(input, plan):
        return None
    w = plan.weights
    t = plan.transform
    assert isinstance(w.q, ConvRotInt8Tensor)
    assert isinstance(w.k, ConvRotInt8Tensor)
    assert isinstance(w.v, ConvRotInt8Tensor)
    assert isinstance(w.o, ConvRotInt8Tensor)
    assert t.cos is not None
    assert t.sin is not None
    assert t.k_cos is not None
    assert t.k_sin is not None

    qk_quant = dense_quantized_dispatch.select_qk_quantization(
        AcceleratorTarget.from_device(input.device)
    )
    prep_cache: list[_Int8SourceCacheEntry] = []
    q_in = _prepare_int8_source(
        input, w.q, prepared_input=plan.prepared_input, source_is_primary=True, cache=prep_cache
    )
    k_in = _prepare_int8_source(
        plan.kv_source,
        w.k,
        prepared_input=plan.prepared_input,
        source_is_primary=(plan.kv_source is input),
        cache=prep_cache,
    )
    v_in = _prepare_int8_source(
        plan.kv_source,
        w.v,
        prepared_input=plan.prepared_input,
        source_is_primary=(plan.kv_source is input),
        cache=prep_cache,
    )
    cos_f32 = t.cos.to(dtype=torch.float32).contiguous()
    sin_f32 = t.sin.to(dtype=torch.float32).contiguous()
    k_cos_f32 = cos_f32 if t.k_cos is t.cos else t.k_cos.to(dtype=torch.float32).contiguous()
    k_sin_f32 = sin_f32 if t.k_sin is t.sin else t.k_sin.to(dtype=torch.float32).contiguous()
    fast = _FastInputs(q_in, k_in, v_in, cos_f32, sin_f32, k_cos_f32, k_sin_f32)
    resolved_chunk_rows = _resolve_chunk_rows(plan.chunk_rows, 128)

    if _can_use_fused_residual(plan):
        target, fused_res = _resolve_fused_residual(input, plan)
        return _run_dense_slices(
            plan,
            fast,
            base_target=target,
            fused_res=fused_res,
            qk_quant=qk_quant,
            resolved_chunk_rows=resolved_chunk_rows,
        )

    if plan.head_slices > 1:
        zero_base = input.new_zeros((plan.batch, plan.seq_q, plan.out_features))
        unit_res = _build_fused_residual(zero_base, plan, force_unit=True)
        proj = _run_dense_slices(
            plan,
            fast,
            base_target=zero_base,
            fused_res=unit_res,
            qk_quant=qk_quant,
            resolved_chunk_rows=resolved_chunk_rows,
        )
    else:
        q_norm = None if t.q_norm_weight is None else t.q_norm_weight.contiguous()
        k_norm = None if t.k_norm_weight is None else t.k_norm_weight.contiguous()
        key_q, key_s, key_c = dense_key._project_key_op(
            fast.k_in[0],
            fast.k_in[1],
            w.k.qdata,
            w.k.scale,
            k_norm,
            fast.k_cos_f32,
            fast.k_sin_f32,
            t.norm_eps,
            None if w.k_bias is None else w.k_bias.contiguous(),
            head_dim=plan.head_dim,
            qk_quantization=qk_quant,
        )
        val_q, val_m, val_l, val_mean = dense_value._project_value_op(
            fast.v_in[0],
            fast.v_in[1],
            w.v.qdata,
            w.v.scale,
            None if w.v_bias is None else w.v_bias.contiguous(),
            head_dim=plan.head_dim,
            is_causal=plan.is_causal,
        )
        proj = dense_output._projected_query_attention_output_op(
            fast.q_in[0],
            fast.q_in[1],
            w.q.qdata,
            w.q.scale,
            q_norm,
            fast.cos_f32,
            fast.sin_f32,
            t.norm_eps,
            plan.eff_scale,
            None if w.q_bias is None else w.q_bias.contiguous(),
            key_q,
            key_s,
            key_c,
            val_q,
            val_m,
            val_l,
            val_mean,
            cast(int, plan.kv_source.shape[1]),
            plan.is_causal,
            input.dtype,
            w.o.qdata,
            w.o.scale,
            None if w.o_bias is None else w.o_bias.contiguous(),
            w.o.group_size,
            w.o.act_per_tensor_scale,
            head_dim=plan.head_dim,
            query_chunk_rows=resolved_chunk_rows,
            sinks=plan.sinks,
            attn_gate=plan.attn_gate,
        )
    return apply_optional_residual(
        proj,
        residual=plan.residual.residual,
        residual_gate=plan.residual.gate,
        residual_gate_indices=plan.residual.gate_indices,
        python_indexing=plan.residual.python_indexing,
        out=plan.residual.out,
    )


def _can_use_sparse_fast_path(input: torch.Tensor, plan: _AttentionPlan) -> bool:  # noqa: A002
    w = plan.weights
    t = plan.transform
    sp = plan.sparse
    if not (
        isinstance(w.q, ConvRotInt8Tensor)
        and isinstance(w.k, ConvRotInt8Tensor)
        and isinstance(w.v, ConvRotInt8Tensor)
        and isinstance(w.o, ConvRotInt8Tensor)
    ):
        return False
    if sp.coarse_gate_weight is not None and not isinstance(
        sp.coarse_gate_weight, ConvRotInt8Tensor
    ):
        return False
    if (
        input.device.type != "cuda"
        or input.dtype not in _ACTIVATION_DTYPES
        or plan.head_dim not in (64, 128)
        or (isinstance(plan.seq_q, int) and plan.seq_q < 64)
        or not (t.q_use_norm and t.k_use_norm)
        or t.cos is None
        or t.sin is None
        or not _fast_path_optional_dtypes_ok(plan)
    ):
        return False
    if (
        plan.head_slices > 1
        and ((plan.q_heads // plan.head_slices) * plan.head_dim) % w.o.group_size != 0
    ):
        return False

    target = AcceleratorTarget.from_device(input.device)
    return (
        sparse_fusion_backend.select_projection_backend(
            input, head_dim=plan.head_dim, target=target
        )
        is not None
        and sparse_fusion_backend.select_output_backend(input, target=target) is not None
    )


def _resolve_coarse_key_blocks(plan: _AttentionPlan) -> int | None:
    sp = plan.sparse
    if sp.coarse_gate is None and sp.coarse_gate_weight is None:
        return None
    if sp.coarse_key_blocks is not None:
        return sp.coarse_key_blocks
    if sp.block_lengths is not None:
        return cast(int, sp.block_lengths.numel())
    return cast(int, (plan.seq_q + 63) // 64)


def _run_sparse_slices(
    plan: _AttentionPlan,
    fast: _FastInputs,
    *,
    base_target: torch.Tensor,
    fused_res: ResidualAdd,
    value_format: int,
    resolved_chunk_rows: int | None,
) -> torch.Tensor:
    w = plan.weights
    sp = plan.sparse
    assert isinstance(w.q, ConvRotInt8Tensor)
    assert isinstance(w.k, ConvRotInt8Tensor)
    assert isinstance(w.v, ConvRotInt8Tensor)
    assert isinstance(w.o, ConvRotInt8Tensor)
    assert sp.module is not None
    assert sp.key_blocks is not None
    assert sp.coarse_gate_weight is None or isinstance(sp.coarse_gate_weight, ConvRotInt8Tensor)

    q_norm = (
        None if plan.transform.q_norm_weight is None else plan.transform.q_norm_weight.contiguous()
    )
    k_norm = (
        None if plan.transform.k_norm_weight is None else plan.transform.k_norm_weight.contiguous()
    )
    q_bias = None if w.q_bias is None else w.q_bias.contiguous()
    k_bias = None if w.k_bias is None else w.k_bias.contiguous()
    v_bias = None if w.v_bias is None else w.v_bias.contiguous()
    o_bias = None if w.o_bias is None else w.o_bias.contiguous()
    cg_bias = None if sp.coarse_gate_bias is None else sp.coarse_gate_bias.contiguous()
    slices = plan.head_slices
    q_slice_heads = plan.q_heads // slices
    q_slice_rows = q_slice_heads * plan.head_dim
    kv_slice_rows = (plan.kv_heads // slices) * plan.head_dim
    routing_mode = sp.module._routing_mode
    ratio_profile = sp.module._ratio_profile
    coarse_key_blocks = _resolve_coarse_key_blocks(plan)

    for idx in range(slices):
        qs0, qs1 = idx * q_slice_rows, (idx + 1) * q_slice_rows
        ks0, ks1 = idx * kv_slice_rows, (idx + 1) * kv_slice_rows
        h0, h1 = idx * q_slice_heads, (idx + 1) * q_slice_heads
        qw_q = w.q.qdata if slices == 1 else w.q.qdata[qs0:qs1]
        qw_s = w.q.scale if slices == 1 else w.q.scale[qs0:qs1]
        qb = q_bias if (slices == 1 or q_bias is None) else q_bias[qs0:qs1]
        kw_q = w.k.qdata if slices == 1 else w.k.qdata[ks0:ks1]
        kw_s = w.k.scale if slices == 1 else w.k.scale[ks0:ks1]
        kb = k_bias if (slices == 1 or k_bias is None) else k_bias[ks0:ks1]
        vw_q = w.v.qdata if slices == 1 else w.v.qdata[ks0:ks1]
        vw_s = w.v.scale if slices == 1 else w.v.scale[ks0:ks1]
        vb = v_bias if (slices == 1 or v_bias is None) else v_bias[ks0:ks1]
        ow_q = w.o.qdata if slices == 1 else w.o.qdata[:, qs0:qs1].contiguous()
        ob = o_bias if idx == 0 else None
        cg_slice = (
            None
            if sp.coarse_gate is None
            else (
                sp.coarse_gate.contiguous()
                if slices == 1
                else sp.coarse_gate[:, :, h0:h1, :].contiguous()
            )
        )
        cgw_q = (
            None
            if sp.coarse_gate_weight is None
            else (
                sp.coarse_gate_weight.qdata if slices == 1 else sp.coarse_gate_weight.qdata[qs0:qs1]
            )
        )
        cgw_s = (
            None
            if sp.coarse_gate_weight is None
            else (
                sp.coarse_gate_weight.scale if slices == 1 else sp.coarse_gate_weight.scale[qs0:qs1]
            )
        )
        cgb = cg_bias if (cg_bias is None or slices == 1) else cg_bias[qs0:qs1]
        sinks_slice = plan.sinks if (slices == 1 or plan.sinks is None) else plan.sinks[h0:h1]
        attn_gate_slice = (
            plan.attn_gate
            if (slices == 1 or plan.attn_gate is None)
            else plan.attn_gate[:, :, h0:h1, :]
        )

        force_ids_slice, force_counts_slice = slice_force_blocks_for_heads(
            sp.force_block_indices,
            sp.force_block_counts,
            start_head=h0,
            end_head=h1,
            total_heads=plan.q_heads,
        )

        key_q, key_s, key_c, key_cs, key_sum, key_aux = sparse_key._project_key_op(
            fast.k_in[0],
            fast.k_in[1],
            kw_q,
            kw_s,
            k_norm,
            fast.cos_f32,
            fast.sin_f32,
            plan.transform.norm_eps,
            routing_mode,
            sp.block_lengths,
            kb,
            head_dim=plan.head_dim,
        )
        val_q, val_m, val_mean = sparse_value._project_value_op(
            fast.v_in[0],
            fast.v_in[1],
            vw_q,
            vw_s,
            sp.block_lengths,
            plan.head_dim,
            vb,
            value_format,
        )
        sparse_output._projected_query_attention_residual_add_op(
            base_target,
            fused_res.gate,
            fused_res.gate_indices,
            fused_res.python_indexing,
            fast.q_in[0],
            fast.q_in[1],
            qw_q,
            qw_s,
            q_norm,
            fast.cos_f32,
            fast.sin_f32,
            plan.transform.norm_eps,
            plan.eff_scale,
            key_q,
            key_s,
            key_c,
            key_cs,
            key_sum,
            key_aux,
            val_q,
            val_m,
            val_mean,
            ratio_profile,
            sp.key_blocks,
            cast(int, plan.seq_q),
            routing_mode,
            ow_q,
            w.o.scale,
            ob,
            w.o.group_size,
            resolved_chunk_rows,
            sp.block_lengths,
            cg_slice,
            sp.coarse_scale,
            coarse_key_blocks,
            sp.query_blocks,
            None if fast.gate_in is None else fast.gate_in[0],
            None if fast.gate_in is None else fast.gate_in[1],
            cgw_q,
            cgw_s,
            cgb,
            qb,
            w.o.act_per_tensor_scale,
            force_ids_slice,
            force_counts_slice,
            head_slice_index=idx,
            num_head_slices=slices,
            sinks=sinks_slice,
            attn_gate=attn_gate_slice,
        )
        del key_q, key_s, key_c, key_cs, key_sum, key_aux, val_q, val_m, val_mean
    return base_target


def try_run_sparse(input: torch.Tensor, plan: _AttentionPlan) -> torch.Tensor | None:  # noqa: A002
    """Execute the fused ConvRot INT8 sparse fast path when eligible, else return ``None``."""
    if not _can_use_sparse_fast_path(input, plan):
        return None
    w = plan.weights
    t = plan.transform
    sp = plan.sparse
    assert isinstance(w.q, ConvRotInt8Tensor)
    assert isinstance(w.k, ConvRotInt8Tensor)
    assert isinstance(w.v, ConvRotInt8Tensor)
    assert isinstance(w.o, ConvRotInt8Tensor)
    assert sp.module is not None
    assert sp.key_blocks is not None
    assert sp.coarse_gate_weight is None or isinstance(sp.coarse_gate_weight, ConvRotInt8Tensor)
    assert t.cos is not None
    assert t.sin is not None

    value_format = int(sparse_attn_backend.require_attention_backend(input).value_format)
    prep_cache: list[_Int8SourceCacheEntry] = []
    q_in = _prepare_int8_source(
        input, w.q, prepared_input=plan.prepared_input, source_is_primary=True, cache=prep_cache
    )
    k_in = _prepare_int8_source(
        input, w.k, prepared_input=plan.prepared_input, source_is_primary=True, cache=prep_cache
    )
    v_in = _prepare_int8_source(
        input, w.v, prepared_input=plan.prepared_input, source_is_primary=True, cache=prep_cache
    )
    gate_in = (
        None
        if sp.coarse_gate_weight is None
        else _prepare_int8_source(
            input,
            sp.coarse_gate_weight,
            prepared_input=plan.prepared_input,
            source_is_primary=True,
            cache=prep_cache,
        )
    )
    cos_f32 = t.cos.to(dtype=torch.float32).contiguous()
    sin_f32 = t.sin.to(dtype=torch.float32).contiguous()
    fast = _FastInputs(q_in, k_in, v_in, cos_f32, sin_f32, cos_f32, sin_f32, gate_in=gate_in)
    resolved_chunk_rows = _resolve_chunk_rows(plan.chunk_rows, 64)

    if _can_use_fused_residual(plan):
        target, fused_res = _resolve_fused_residual(input, plan)
        return _run_sparse_slices(
            plan,
            fast,
            base_target=target,
            fused_res=fused_res,
            value_format=value_format,
            resolved_chunk_rows=resolved_chunk_rows,
        )

    if plan.head_slices > 1:
        zero_base = input.new_zeros((plan.batch, plan.seq_q, plan.out_features))
        unit_res = _build_fused_residual(zero_base, plan, force_unit=True)
        proj = _run_sparse_slices(
            plan,
            fast,
            base_target=zero_base,
            fused_res=unit_res,
            value_format=value_format,
            resolved_chunk_rows=resolved_chunk_rows,
        )
    else:
        q_norm = None if t.q_norm_weight is None else t.q_norm_weight.contiguous()
        k_norm = None if t.k_norm_weight is None else t.k_norm_weight.contiguous()
        routing_mode = sp.module._routing_mode
        key_q, key_s, key_c, key_cs, key_sum, key_aux = sparse_key._project_key_op(
            fast.k_in[0],
            fast.k_in[1],
            w.k.qdata,
            w.k.scale,
            k_norm,
            fast.cos_f32,
            fast.sin_f32,
            t.norm_eps,
            routing_mode,
            sp.block_lengths,
            None if w.k_bias is None else w.k_bias.contiguous(),
            head_dim=plan.head_dim,
        )
        val_q, val_m, val_mean = sparse_value._project_value_op(
            fast.v_in[0],
            fast.v_in[1],
            w.v.qdata,
            w.v.scale,
            sp.block_lengths,
            plan.head_dim,
            None if w.v_bias is None else w.v_bias.contiguous(),
            value_format,
        )
        proj = sparse_output._projected_query_attention_output_op(
            fast.q_in[0],
            fast.q_in[1],
            w.q.qdata,
            w.q.scale,
            q_norm,
            fast.cos_f32,
            fast.sin_f32,
            t.norm_eps,
            plan.eff_scale,
            key_q,
            key_s,
            key_c,
            key_cs,
            key_sum,
            key_aux,
            val_q,
            val_m,
            val_mean,
            sp.module._ratio_profile,
            sp.key_blocks,
            cast(int, plan.seq_q),
            routing_mode,
            w.o.qdata,
            w.o.scale,
            None if w.o_bias is None else w.o_bias.contiguous(),
            w.o.group_size,
            resolved_chunk_rows,
            sp.block_lengths,
            None if sp.coarse_gate is None else sp.coarse_gate.contiguous(),
            sp.coarse_scale,
            _resolve_coarse_key_blocks(plan),
            sp.query_blocks,
            None if fast.gate_in is None else fast.gate_in[0],
            None if fast.gate_in is None else fast.gate_in[1],
            None if sp.coarse_gate_weight is None else sp.coarse_gate_weight.qdata,
            None if sp.coarse_gate_weight is None else sp.coarse_gate_weight.scale,
            None if sp.coarse_gate_bias is None else sp.coarse_gate_bias.contiguous(),
            None if w.q_bias is None else w.q_bias.contiguous(),
            w.o.act_per_tensor_scale,
            sp.force_block_indices,
            sp.force_block_counts,
            output_dtype=input.dtype,
            sinks=plan.sinks,
            attn_gate=plan.attn_gate,
        )
    return apply_optional_residual(
        proj,
        residual=plan.residual.residual,
        residual_gate=plan.residual.gate,
        residual_gate_indices=plan.residual.gate_indices,
        python_indexing=plan.residual.python_indexing,
        out=plan.residual.out,
    )


__all__ = ["try_run_dense", "try_run_sparse"]
