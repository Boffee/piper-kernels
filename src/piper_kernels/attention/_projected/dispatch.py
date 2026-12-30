"""Top-level dispatch and fused ConvRot INT8 fast paths for ``projected_attention``."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import cast

import torch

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
from piper_kernels._validation import in_fake_mode
from piper_kernels.attention._piper import dispatch as dense_attn_dispatch
from piper_kernels.attention._piper.validation import slice_force_blocks_for_heads
from piper_kernels.ops._linear.convrot.int8 import ops as int8_linear_ops
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

from . import reference
from .convrot.int8_piper import dispatch as sparse_fusion_backend
from .convrot.int8_piper import ops as sparse_ops
from .validation import ACTIVATION_DTYPES, ProjectedAttentionPlan, is_convrot_int8

_FAST_NORM_AND_BIAS_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

type _FusedTarget = tuple[torch.Tensor, ResidualAdd]
type _Int8SourceCacheEntry = tuple[
    torch.Tensor,
    int,
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor],
]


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


@dataclass(frozen=True, slots=True)
class _SliceOperands:
    idx: int
    h0: int
    h1: int
    qs0: int
    qs1: int
    qw_q: torch.Tensor
    qw_s: torch.Tensor
    qb: torch.Tensor | None
    kw_q: torch.Tensor
    kw_s: torch.Tensor
    kb: torch.Tensor | None
    vw_q: torch.Tensor
    vw_s: torch.Tensor
    vb: torch.Tensor | None
    ow_q: torch.Tensor
    ob: torch.Tensor | None
    sinks: torch.Tensor | None
    attn_gate: torch.Tensor | None


def _optional_contiguous(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return None if tensor is None else tensor.contiguous()


def _can_use_fused_residual(plan: ProjectedAttentionPlan) -> bool:
    res = plan.residual
    return res.residual is not None and can_use_fused_residual(
        leading_shape=(plan.batch, plan.seq_q),
        out_features=plan.out_features,
        residual=res.residual,
        residual_gate=res.gate,
        residual_gate_indices=res.gate_indices,
        out=res.out,
        out_aliases_operand=res.out_aliases_operand,
    )


def _build_fused_residual(
    target: torch.Tensor,
    plan: ProjectedAttentionPlan,
    *,
    force_unit: bool = False,
) -> ResidualAdd:
    res = plan.residual
    fused = build_fused_residual(
        target=target,
        leading_shape=(plan.batch, plan.seq_q),
        rows=cast(int, plan.batch * plan.seq_q),
        out_features=plan.out_features,
        residual_gate=res.gate,
        residual_gate_indices=res.gate_indices,
        python_indexing=res.python_indexing,
        force_unit=force_unit,
    )
    assert fused is not None
    return fused


def _resolve_fused_residual(
    ref_tensor: torch.Tensor,
    plan: ProjectedAttentionPlan,
) -> _FusedTarget:
    assert plan.residual.residual is not None
    if plan.residual.out is None:
        target = plan.residual.residual.clone(memory_format=torch.contiguous_format)
        fused_res = _build_fused_residual(target, plan)
        validate_residual_add(ref_tensor, fused_res, plan.out_features, dtype=plan.dtype)
        return target, fused_res
    fused_res = _build_fused_residual(plan.residual.out, plan)
    validate_residual_add(ref_tensor, fused_res, plan.out_features, dtype=plan.dtype)
    target = prepare_residual_target(plan.residual.residual, plan.residual.out)
    return target, fused_res


def _run_with_residual(
    ref_tensor: torch.Tensor,
    plan: ProjectedAttentionPlan,
    run_slices: Callable[[_FusedTarget | None], torch.Tensor],
) -> torch.Tensor:
    if _can_use_fused_residual(plan):
        return run_slices(_resolve_fused_residual(ref_tensor, plan))
    if plan.head_slices > 1:
        zero_base = torch.zeros(
            (plan.batch, plan.seq_q, plan.out_features), device=plan.device, dtype=plan.dtype
        )
        proj = run_slices((zero_base, _build_fused_residual(zero_base, plan, force_unit=True)))
    else:
        proj = run_slices(None)
    return apply_optional_residual(
        proj,
        residual=plan.residual.residual,
        residual_gate=plan.residual.gate,
        residual_gate_indices=plan.residual.gate_indices,
        python_indexing=plan.residual.python_indexing,
        out=plan.residual.out,
    )


def _iter_head_slices(plan: ProjectedAttentionPlan) -> Iterator[_SliceOperands]:
    w = plan.weights
    assert isinstance(w.q, ConvRotInt8Tensor)
    assert isinstance(w.k, ConvRotInt8Tensor)
    assert isinstance(w.v, ConvRotInt8Tensor)
    assert isinstance(w.o, ConvRotInt8Tensor)
    q_bias = _optional_contiguous(w.q_bias)
    k_bias = _optional_contiguous(w.k_bias)
    v_bias = _optional_contiguous(w.v_bias)
    o_bias = _optional_contiguous(w.o_bias)
    slices = plan.head_slices
    q_slice_heads = plan.q_heads // slices
    q_slice_rows = q_slice_heads * plan.head_dim
    kv_slice_rows = (plan.kv_heads // slices) * plan.head_dim
    for idx in range(slices):
        qs0, qs1 = idx * q_slice_rows, (idx + 1) * q_slice_rows
        ks0, ks1 = idx * kv_slice_rows, (idx + 1) * kv_slice_rows
        h0, h1 = idx * q_slice_heads, (idx + 1) * q_slice_heads
        yield _SliceOperands(
            idx=idx,
            h0=h0,
            h1=h1,
            qs0=qs0,
            qs1=qs1,
            qw_q=w.q.qdata if slices == 1 else w.q.qdata[qs0:qs1],
            qw_s=w.q.scale if slices == 1 else w.q.scale[qs0:qs1],
            qb=q_bias if (slices == 1 or q_bias is None) else q_bias[qs0:qs1],
            kw_q=w.k.qdata if slices == 1 else w.k.qdata[ks0:ks1],
            kw_s=w.k.scale if slices == 1 else w.k.scale[ks0:ks1],
            kb=k_bias if (slices == 1 or k_bias is None) else k_bias[ks0:ks1],
            vw_q=w.v.qdata if slices == 1 else w.v.qdata[ks0:ks1],
            vw_s=w.v.scale if slices == 1 else w.v.scale[ks0:ks1],
            vb=v_bias if (slices == 1 or v_bias is None) else v_bias[ks0:ks1],
            ow_q=w.o.qdata if slices == 1 else w.o.qdata[:, qs0:qs1].contiguous(),
            ob=o_bias if idx == 0 else None,
            sinks=plan.sinks if (slices == 1 or plan.sinks is None) else plan.sinks[h0:h1],
            attn_gate=(
                plan.attn_gate
                if (slices == 1 or plan.attn_gate is None)
                else plan.attn_gate[:, :, h0:h1, :]
            ),
        )


def _resolve_chunk_rows(chunk_rows: int | None, alignment: int) -> int | None:
    if chunk_rows is None:
        return None
    return max(alignment, (chunk_rows // alignment) * alignment)


def _prepare_int8_source(
    source: torch.Tensor | PreparedActivation,
    weight: ConvRotInt8Tensor,
    *,
    cache: list[_Int8SourceCacheEntry],
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(source, PreparedActivation):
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
    for cached_source, cached_group_size, cached_scale, cached_pair in cache:
        if (
            cached_source is source
            and cached_group_size == weight.group_size
            and cached_scale is weight.act_per_tensor_scale
        ):
            return cached_pair
    pair = int8_linear_ops.prepare_input(
        source.contiguous(),
        weight.group_size,
        input_scale=weight.act_per_tensor_scale,
    )
    cache.append((source, weight.group_size, weight.act_per_tensor_scale, pair))
    return pair


def _is_fast_qk_norm(spec: Norm | None) -> bool:
    if spec is None or spec.name != "rms":
        return False
    eps = spec._eps_value
    offset = spec._weight_offset_value
    return (
        not isinstance(eps, torch.SymFloat)
        and eps > 0.0
        and not isinstance(offset, torch.SymFloat)
        and offset == 0.0
        and (spec._weight is None or spec._weight.dtype in _FAST_NORM_AND_BIAS_DTYPES)
    )


def _has_common_fast_path_prereqs(plan: ProjectedAttentionPlan) -> bool:
    t = plan.transform
    optional_tensors = (
        plan.weights.q_bias,
        plan.weights.k_bias,
        plan.weights.v_bias,
        plan.weights.o_bias,
        plan.sparse.coarse_gate_bias,
    )
    return (
        plan.dtype in ACTIVATION_DTYPES
        and _is_fast_qk_norm(t.q_norm)
        and _is_fast_qk_norm(t.k_norm)
        and t.cos is not None
        and t.sin is not None
        and t.k_cos is not None
        and t.k_sin is not None
        and all(
            tensor is None or tensor.dtype in _FAST_NORM_AND_BIAS_DTYPES
            for tensor in optional_tensors
        )
    )


def _can_use_dense_fast_path(input: torch.Tensor, plan: ProjectedAttentionPlan) -> bool:  # noqa: A002
    if not _has_common_fast_path_prereqs(plan):
        return False
    target = AcceleratorTarget.from_device(input.device)
    return sparse_fusion_backend.supports_projection_target(
        target, head_dim=plan.head_dim
    ) and sparse_fusion_backend.supports_output_target(target)


def _run_dense_slices(
    plan: ProjectedAttentionPlan,
    fast: _FastInputs,
    *,
    fused_target: _FusedTarget | None,
    resolved_chunk_rows: int | None,
) -> torch.Tensor:
    w = plan.weights
    assert isinstance(w.o, ConvRotInt8Tensor)
    assert plan.transform.q_norm is not None
    assert plan.transform.k_norm is not None
    q_norm = _optional_contiguous(plan.transform.q_norm._weight)
    k_norm = _optional_contiguous(plan.transform.k_norm._weight)
    q_eps = plan.transform.q_norm._eps_value
    k_eps = plan.transform.k_norm._eps_value
    slice_chunk_rows = (
        None if resolved_chunk_rows is None else resolved_chunk_rows * plan.head_slices
    )
    key_length = cast(int, plan.seq_kv)
    window_left = -1 if plan.window_left is None else plan.window_left
    window_right = -1 if plan.window_right is None else plan.window_right

    for s in _iter_head_slices(plan):
        key_q, key_s, key_c, key_cs, _key_sum, _key_aux = sparse_ops.project_key_op(
            fast.k_in[0],
            fast.k_in[1],
            s.kw_q,
            s.kw_s,
            k_norm,
            fast.k_cos_f32,
            fast.k_sin_f32,
            k_eps,
            0,
            None,
            s.kb,
            head_dim=plan.head_dim,
            emit_summaries=False,
        )
        val_q, val_m, val_mean = sparse_ops.project_value_op(
            fast.v_in[0],
            fast.v_in[1],
            s.vw_q,
            s.vw_s,
            None,
            plan.head_dim,
            s.vb,
        )
        if fused_target is None:
            return sparse_ops.projected_query_attention_output_op(
                fast.q_in[0],
                fast.q_in[1],
                s.qw_q,
                s.qw_s,
                q_norm,
                fast.cos_f32,
                fast.sin_f32,
                q_eps,
                plan.eff_scale,
                key_q,
                key_s,
                key_c,
                key_cs,
                None,
                None,
                val_q,
                val_m,
                val_mean,
                sparse_ops.DENSE_RATIO_PROFILE,
                0,
                key_length,
                0,
                s.ow_q,
                w.o.scale,
                s.ob,
                w.o.group_size,
                slice_chunk_rows,
                query_bias=s.qb,
                output_input_scale=w.o.act_per_tensor_scale,
                sinks=s.sinks,
                attn_gate=s.attn_gate,
                output_dtype=plan.dtype,
                is_dense=True,
                is_causal=plan.is_causal,
                window_left=window_left,
                window_right=window_right,
            )
        base_target, fused_res = fused_target
        sparse_ops.projected_query_attention_residual_add_op(
            base_target,
            fused_res.gate,
            fused_res.gate_indices,
            fused_res.python_indexing,
            fast.q_in[0],
            fast.q_in[1],
            s.qw_q,
            s.qw_s,
            q_norm,
            fast.cos_f32,
            fast.sin_f32,
            q_eps,
            plan.eff_scale,
            key_q,
            key_s,
            key_c,
            key_cs,
            None,
            None,
            val_q,
            val_m,
            val_mean,
            sparse_ops.DENSE_RATIO_PROFILE,
            0,
            key_length,
            0,
            s.ow_q,
            w.o.scale,
            s.ob,
            w.o.group_size,
            slice_chunk_rows,
            query_bias=s.qb,
            output_input_scale=w.o.act_per_tensor_scale,
            sinks=s.sinks,
            attn_gate=s.attn_gate,
            head_slice_index=s.idx,
            num_head_slices=plan.head_slices,
            is_dense=True,
            is_causal=plan.is_causal,
            window_left=window_left,
            window_right=window_right,
        )
        del key_q, key_s, key_c, key_cs, val_q, val_m, val_mean
    assert fused_target is not None
    return fused_target[0]


def _try_run_dense(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
) -> torch.Tensor | None:
    ref_tensor = input.data if isinstance(input, PreparedActivation) else input
    if not _can_use_dense_fast_path(ref_tensor, plan):
        return None
    w = plan.weights
    t = plan.transform
    assert isinstance(w.q, ConvRotInt8Tensor)
    assert isinstance(w.k, ConvRotInt8Tensor)
    assert isinstance(w.v, ConvRotInt8Tensor)
    assert t.cos is not None
    assert t.sin is not None
    assert t.k_cos is not None
    assert t.k_sin is not None

    prep_cache: list[_Int8SourceCacheEntry] = []
    q_in = _prepare_int8_source(input, w.q, cache=prep_cache)
    k_in = _prepare_int8_source(plan.kv_source, w.k, cache=prep_cache)
    v_in = _prepare_int8_source(plan.kv_source, w.v, cache=prep_cache)
    cos_f32 = t.cos.to(dtype=torch.float32).contiguous()
    sin_f32 = t.sin.to(dtype=torch.float32).contiguous()
    k_cos_f32 = cos_f32 if t.k_cos is t.cos else t.k_cos.to(dtype=torch.float32).contiguous()
    k_sin_f32 = sin_f32 if t.k_sin is t.sin else t.k_sin.to(dtype=torch.float32).contiguous()
    fast = _FastInputs(q_in, k_in, v_in, cos_f32, sin_f32, k_cos_f32, k_sin_f32)
    resolved_chunk_rows = _resolve_chunk_rows(plan.chunk_rows, 64)
    return _run_with_residual(
        ref_tensor,
        plan,
        lambda fused_target: _run_dense_slices(
            plan,
            fast,
            fused_target=fused_target,
            resolved_chunk_rows=resolved_chunk_rows,
        ),
    )


def _can_use_sparse_fast_path(input: torch.Tensor, plan: ProjectedAttentionPlan) -> bool:  # noqa: A002
    sp = plan.sparse
    if (
        sp.coarse_gate_weight is not None
        and not isinstance(sp.coarse_gate_weight, ConvRotInt8Tensor)
    ) or not _has_common_fast_path_prereqs(plan):
        return False
    target = AcceleratorTarget.from_device(input.device)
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


def _run_sparse_slices(
    plan: ProjectedAttentionPlan,
    fast: _FastInputs,
    *,
    fused_target: _FusedTarget | None,
    resolved_chunk_rows: int | None,
) -> torch.Tensor:
    w = plan.weights
    sp = plan.sparse
    assert isinstance(w.o, ConvRotInt8Tensor)
    assert sp.config is not None
    assert sp.key_blocks is not None
    assert sp.coarse_gate_weight is None or isinstance(sp.coarse_gate_weight, ConvRotInt8Tensor)

    assert plan.transform.q_norm is not None
    assert plan.transform.k_norm is not None
    q_norm = _optional_contiguous(plan.transform.q_norm._weight)
    k_norm = _optional_contiguous(plan.transform.k_norm._weight)
    q_eps = plan.transform.q_norm._eps_value
    k_eps = plan.transform.k_norm._eps_value
    cg_bias = _optional_contiguous(sp.coarse_gate_bias)
    slices = plan.head_slices
    routing_mode = sp.config._routing_mode
    ratio_profile = sp.config._ratio_profile
    coarse_key_blocks = _resolve_coarse_key_blocks(plan)
    gate_q = None if fast.gate_in is None else fast.gate_in[0]
    gate_s = None if fast.gate_in is None else fast.gate_in[1]

    for s in _iter_head_slices(plan):
        cg_slice = (
            None
            if sp.coarse_gate is None
            else (
                sp.coarse_gate.contiguous()
                if slices == 1
                else sp.coarse_gate[:, :, s.h0 : s.h1, :].contiguous()
            )
        )
        cgw_q = (
            None
            if sp.coarse_gate_weight is None
            else (
                sp.coarse_gate_weight.qdata
                if slices == 1
                else sp.coarse_gate_weight.qdata[s.qs0 : s.qs1]
            )
        )
        cgw_s = (
            None
            if sp.coarse_gate_weight is None
            else (
                sp.coarse_gate_weight.scale
                if slices == 1
                else sp.coarse_gate_weight.scale[s.qs0 : s.qs1]
            )
        )
        cgb = cg_bias if (cg_bias is None or slices == 1) else cg_bias[s.qs0 : s.qs1]
        force_ids_slice, force_counts_slice = slice_force_blocks_for_heads(
            sp.force_block_indices,
            sp.force_block_counts,
            start_head=s.h0,
            end_head=s.h1,
            total_heads=plan.q_heads,
        )

        key_q, key_s, key_c, key_cs, key_sum, key_aux = sparse_ops.project_key_op(
            fast.k_in[0],
            fast.k_in[1],
            s.kw_q,
            s.kw_s,
            k_norm,
            fast.cos_f32,
            fast.sin_f32,
            k_eps,
            routing_mode,
            sp.block_lengths,
            s.kb,
            head_dim=plan.head_dim,
        )
        val_q, val_m, val_mean = sparse_ops.project_value_op(
            fast.v_in[0],
            fast.v_in[1],
            s.vw_q,
            s.vw_s,
            sp.block_lengths,
            plan.head_dim,
            s.vb,
        )
        if fused_target is None:
            return sparse_ops.projected_query_attention_output_op(
                fast.q_in[0],
                fast.q_in[1],
                s.qw_q,
                s.qw_s,
                q_norm,
                fast.cos_f32,
                fast.sin_f32,
                q_eps,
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
                s.ow_q,
                w.o.scale,
                s.ob,
                w.o.group_size,
                resolved_chunk_rows,
                sp.block_lengths,
                cg_slice,
                sp.coarse_scale,
                coarse_key_blocks,
                sp.query_blocks,
                gate_q,
                gate_s,
                cgw_q,
                cgw_s,
                cgb,
                s.qb,
                w.o.act_per_tensor_scale,
                force_ids_slice,
                force_counts_slice,
                output_dtype=plan.dtype,
                sinks=s.sinks,
                attn_gate=s.attn_gate,
            )
        base_target, fused_res = fused_target
        sparse_ops.projected_query_attention_residual_add_op(
            base_target,
            fused_res.gate,
            fused_res.gate_indices,
            fused_res.python_indexing,
            fast.q_in[0],
            fast.q_in[1],
            s.qw_q,
            s.qw_s,
            q_norm,
            fast.cos_f32,
            fast.sin_f32,
            q_eps,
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
            s.ow_q,
            w.o.scale,
            s.ob,
            w.o.group_size,
            resolved_chunk_rows,
            sp.block_lengths,
            cg_slice,
            sp.coarse_scale,
            coarse_key_blocks,
            sp.query_blocks,
            gate_q,
            gate_s,
            cgw_q,
            cgw_s,
            cgb,
            s.qb,
            w.o.act_per_tensor_scale,
            force_ids_slice,
            force_counts_slice,
            head_slice_index=s.idx,
            num_head_slices=slices,
            sinks=s.sinks,
            attn_gate=s.attn_gate,
        )
        del key_q, key_s, key_c, key_cs, key_sum, key_aux, val_q, val_m, val_mean
    assert fused_target is not None
    return fused_target[0]


def _try_run_sparse(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
) -> torch.Tensor | None:
    ref_tensor = input.data if isinstance(input, PreparedActivation) else input
    if not _can_use_sparse_fast_path(ref_tensor, plan):
        return None
    w = plan.weights
    t = plan.transform
    sp = plan.sparse
    assert isinstance(w.q, ConvRotInt8Tensor)
    assert isinstance(w.k, ConvRotInt8Tensor)
    assert isinstance(w.v, ConvRotInt8Tensor)
    assert sp.coarse_gate_weight is None or isinstance(sp.coarse_gate_weight, ConvRotInt8Tensor)
    assert t.cos is not None
    assert t.sin is not None

    prep_cache: list[_Int8SourceCacheEntry] = []
    q_in = _prepare_int8_source(input, w.q, cache=prep_cache)
    k_in = _prepare_int8_source(input, w.k, cache=prep_cache)
    v_in = _prepare_int8_source(input, w.v, cache=prep_cache)
    gate_in = (
        None
        if sp.coarse_gate_weight is None
        else _prepare_int8_source(input, sp.coarse_gate_weight, cache=prep_cache)
    )
    cos_f32 = t.cos.to(dtype=torch.float32).contiguous()
    sin_f32 = t.sin.to(dtype=torch.float32).contiguous()
    fast = _FastInputs(q_in, k_in, v_in, cos_f32, sin_f32, cos_f32, sin_f32, gate_in=gate_in)
    resolved_chunk_rows = _resolve_chunk_rows(plan.chunk_rows, 64)
    return _run_with_residual(
        ref_tensor,
        plan,
        lambda fused_target: _run_sparse_slices(
            plan,
            fast,
            fused_target=fused_target,
            resolved_chunk_rows=resolved_chunk_rows,
        ),
    )


def dispatch_projected_attention(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
) -> torch.Tensor:
    """Route a validated plan to fused ConvRot INT8 fast paths or general execution."""
    ref_tensor = input.data if isinstance(input, PreparedActivation) else input
    if (
        plan.sparse.config is None
        and plan.attention == "piper"
        and ref_tensor.device.type != "meta"
        and (torch.compiler.is_compiling() or not in_fake_mode((ref_tensor,)))
    ):
        target = AcceleratorTarget.from_device(ref_tensor.device)
        if not dense_attn_dispatch.supports_target(target):
            raise ValueError(
                "projected_attention(..., attention='piper') requires a supported "
                f"NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {ref_tensor.device}"
            )
    w = plan.weights
    if (
        plan.device.type == "cuda"
        and is_convrot_int8(w.q)
        and is_convrot_int8(w.k)
        and is_convrot_int8(w.v)
        and is_convrot_int8(w.o)
    ):
        fast_out: torch.Tensor | None = None
        if plan.sparse.config is not None:
            fast_out = _try_run_sparse(input, plan)
        elif plan.attention == "piper":
            fast_out = _try_run_dense(input, plan)
        if fast_out is not None:
            return fast_out
    return reference.run_general_projected_attention(input, plan)


__all__ = ["dispatch_projected_attention"]
