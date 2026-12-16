"""General format-polymorphic execution path for ``projected_attention``."""

from __future__ import annotations

import math
from typing import cast

import torch
from torch.nn import functional

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._residual import apply_optional_residual
from piper_kernels.attention._piper import piper_attention
from piper_kernels.attention._sparse_piper import (
    SparsePiperConfig,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.attention._sparse_piper.validation import slice_force_blocks_for_heads
from piper_kernels.attention._validation import apply_attention_gate, fold_attention_sink
from piper_kernels.ops._linear.ops import linear, linear_projections
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._dispatch import QuantizedWeight

from .validation import (
    ACTIVATION_DTYPES,
    ProjectedAttentionPlan,
    SparseSpec,
    WeightsSpec,
    is_convrot_int8,
)


def _apply_qk_norm_rope(
    tensor: torch.Tensor,
    *,
    head_dim: int,
    use_norm: bool,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> torch.Tensor:
    out = tensor
    if use_norm:
        norm_dtype = torch.float32 if out.dtype in ACTIVATION_DTYPES else out.dtype
        weight_cast = None if norm_weight is None else norm_weight.to(dtype=norm_dtype)
        out = functional.rms_norm(out.to(dtype=norm_dtype), (head_dim,), weight_cast, norm_eps).to(
            dtype=tensor.dtype
        )
    if cos is not None:
        assert sin is not None
        rotary_dim = cos.shape[1]
        calc_dtype = torch.float32 if out.dtype in ACTIVATION_DTYPES else out.dtype
        rotary = out[..., :rotary_dim].to(dtype=calc_dtype)
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        cos_b = cos.to(dtype=calc_dtype)[None, :, None, :]
        sin_b = sin.to(dtype=calc_dtype)[None, :, None, :]
        applied = (rotary * cos_b + rotated * sin_b).to(dtype=tensor.dtype)
        out = (
            applied
            if bool(rotary_dim == head_dim)
            else torch.cat((applied, out[..., rotary_dim:]), dim=-1)
        )
    return out


def _dense_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    enable_gqa: bool,
    scale: float,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    if window_left is None and window_right is None and sinks is None:
        if enable_gqa:
            return functional.scaled_dot_product_attention(
                query, key, value, is_causal=is_causal, scale=scale, enable_gqa=True
            )
        return functional.scaled_dot_product_attention(
            query, key, value, is_causal=is_causal, scale=scale, enable_gqa=False
        )
    seq_q, seq_kv = query.shape[2], key.shape[2]
    eff_right = 0 if is_causal else window_right
    has_mask = (window_left is not None) or (eff_right is not None)
    calc_dtype = torch.float32 if query.dtype in ACTIVATION_DTYPES else query.dtype
    k_exp = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1) if enable_gqa else key
    v_exp = value.repeat_interleave(query.shape[1] // key.shape[1], dim=1) if enable_gqa else value
    scores = (
        torch.matmul(query.to(dtype=calc_dtype), k_exp.to(dtype=calc_dtype).transpose(-2, -1))
        * scale
    )
    if has_mask:
        q_pos = torch.arange(seq_q, device=query.device)[:, None]
        k_pos = torch.arange(seq_kv, device=query.device)[None, :]
        allowed = torch.ones((seq_q, seq_kv), dtype=torch.bool, device=query.device)
        if window_left is not None:
            allowed = allowed & (k_pos >= q_pos - window_left)
        if eff_right is not None:
            allowed = allowed & (k_pos <= q_pos + eff_right)
        has_any_b = allowed.any(dim=-1)[None, None, :]
        scores = scores.masked_fill(~allowed[None, None, :, :], -math.inf)
        safe_scores = scores.masked_fill(~has_any_b.unsqueeze(-1), 0.0)
        probs = torch.where(has_any_b.unsqueeze(-1), safe_scores.softmax(dim=-1), 0.0)
    else:
        has_any_b = None
        safe_scores = scores
        probs = scores.softmax(dim=-1)
    out = torch.matmul(probs, v_exp.to(dtype=calc_dtype))
    if sinks is not None:
        lse_kv = torch.logsumexp(safe_scores, dim=-1)
        if has_any_b is not None:
            lse_kv = torch.where(has_any_b, lse_kv, -math.inf)
        out, _ = fold_attention_sink(out, lse_kv, sinks.view(1, -1, 1))
    return out.to(dtype=query.dtype)


def _unquantized_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    cast_bias = (
        None if bias is None else (bias if bias.dtype is x.dtype else bias.to(dtype=x.dtype))
    )
    return functional.linear(x, weight, cast_bias)


def _projection_spec(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if bias is None or isinstance(weight, QuantizedWeight) or bias.dtype is weight.dtype:
        return (weight, bias)
    return (weight, bias.to(dtype=weight.dtype))


def _linear_op(
    x: torch.Tensor | PreparedActivation,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    if not isinstance(weight, QuantizedWeight):
        unquantized_x = x.data if isinstance(x, PreparedActivation) else x
        return _unquantized_linear(unquantized_x, weight, bias)
    return linear(x, weight, bias)


def _project_qkv_general(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    kv_source: torch.Tensor | PreparedActivation,
    weights: WeightsSpec,
    *,
    kv_is_primary: bool,
    has_quantized: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not has_quantized:
        q_in = input.data if isinstance(input, PreparedActivation) else input
        kv_in = kv_source.data if isinstance(kv_source, PreparedActivation) else kv_source
        return (
            _unquantized_linear(q_in, weights.q, weights.q_bias),
            _unquantized_linear(kv_in, weights.k, weights.k_bias),
            _unquantized_linear(kv_in, weights.v, weights.v_bias),
        )
    if kv_is_primary:
        q_proj, k_proj, v_proj = linear_projections(
            input,
            [
                _projection_spec(weights.q, weights.q_bias),
                _projection_spec(weights.k, weights.k_bias),
                _projection_spec(weights.v, weights.v_bias),
            ],
        )
        return q_proj, k_proj, v_proj
    q_proj = _linear_op(input, weights.q, weights.q_bias)
    k_proj, v_proj = linear_projections(
        kv_source,
        [
            _projection_spec(weights.k, weights.k_bias),
            _projection_spec(weights.v, weights.v_bias),
        ],
    )
    return q_proj, k_proj, v_proj


def _slice_weight_rows(weight: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if is_convrot_int8(weight):
        return ConvRotInt8Tensor.from_quantized(
            weight.qdata[start:end],
            weight.scale[start:end],
            group_size=weight.group_size,
            logical_dtype=weight.dtype,
            act_per_tensor_scale=weight.act_per_tensor_scale,
        )
    return weight[start:end]


def _slice_weight_cols(weight: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if is_convrot_int8(weight):
        return ConvRotInt8Tensor.from_quantized(
            weight.qdata[:, start:end].contiguous(),
            weight.scale,
            group_size=weight.group_size,
            logical_dtype=weight.dtype,
            act_per_tensor_scale=weight.act_per_tensor_scale,
        )
    return weight[:, start:end].contiguous()


def _run_general_single_slice(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
    *,
    weights: WeightsSpec,
    sparse_spec: SparseSpec,
    q_heads: int,
    kv_heads: int,
    sinks: torch.Tensor | None,
    attn_gate: torch.Tensor | None,
) -> torch.Tensor:
    q_proj, k_proj, v_proj = _project_qkv_general(
        input,
        plan.kv_source,
        weights,
        kv_is_primary=plan.kv_is_primary,
        has_quantized=plan.has_quantized_weight,
    )
    t = plan.transform
    batch, seq_q, seq_kv = plan.batch, plan.seq_q, plan.seq_kv
    q = _apply_qk_norm_rope(
        q_proj.view(batch, seq_q, q_heads, plan.head_dim),
        head_dim=plan.head_dim,
        use_norm=t.q_use_norm,
        norm_weight=t.q_norm_weight,
        norm_eps=t.norm_eps,
        cos=t.cos,
        sin=t.sin,
    )
    k = _apply_qk_norm_rope(
        k_proj.view(batch, seq_kv, kv_heads, plan.head_dim),
        head_dim=plan.head_dim,
        use_norm=t.k_use_norm,
        norm_weight=t.k_norm_weight,
        norm_eps=t.norm_eps,
        cos=t.k_cos,
        sin=t.k_sin,
    )
    v = v_proj.view(batch, seq_kv, kv_heads, plan.head_dim)

    if sparse_spec.config is not None:
        assert sparse_spec.key_blocks is not None
        attended = sparse_piper_attention(
            q,
            k,
            v,
            sparse_spec.config,
            sparse_key_blocks=sparse_spec.key_blocks,
            sparse_query_blocks=sparse_spec.query_blocks,
            scale=plan.eff_scale,
            block_lengths=sparse_spec.block_lengths,
            force_block_indices=sparse_spec.force_block_indices,
            force_block_counts=sparse_spec.force_block_counts,
            sinks=sinks,
        )
        if sparse_spec.coarse_gate is not None or sparse_spec.coarse_gate_weight is not None:
            assert sparse_spec.coarse_scale is not None
            if sparse_spec.coarse_gate is not None:
                gate_tensor = sparse_spec.coarse_gate
            else:
                assert sparse_spec.coarse_gate_weight is not None
                gate_tensor = _linear_op(
                    input,
                    sparse_spec.coarse_gate_weight,
                    sparse_spec.coarse_gate_bias,
                ).view(batch, seq_q, q_heads, plan.head_dim)
            coarse = sparse_piper_coarse_residual(
                q,
                k,
                v,
                gate_tensor,
                routing=sparse_spec.config.routing,
                coarse_scale=sparse_spec.coarse_scale,
                coarse_key_blocks=sparse_spec.coarse_key_blocks,
                block_lengths=sparse_spec.block_lengths,
            )
            attended = (attended.float() + coarse.float()).to(dtype=attended.dtype)
    elif plan.attention == "piper":
        attended = piper_attention(
            q,
            k,
            v,
            scale=plan.eff_scale,
            is_causal=plan.is_causal,
            window_left=plan.window_left,
            window_right=plan.window_right,
            sinks=sinks,
        )
    else:
        attended = _dense_sdpa(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            enable_gqa=bool(q_heads != kv_heads),
            scale=plan.eff_scale,
            is_causal=plan.is_causal,
            window_left=plan.window_left,
            window_right=plan.window_right,
            sinks=sinks,
        ).transpose(1, 2)

    if attn_gate is not None:
        attended = apply_attention_gate(attended, attn_gate)
    merged = attended.reshape(batch, seq_q, q_heads * plan.head_dim)
    return _linear_op(merged, weights.o, weights.o_bias)


def _ratios_for_exact_budgets(
    budgets: tuple[int, ...],
    key_blocks: int,
) -> tuple[float, ...]:
    """Build fixed-point ratios whose ``SparsePiperConfig`` rounding reproduces ``budgets``."""
    scale = 1_000_000
    units = [(b * scale + key_blocks - 1) // key_blocks for b in budgets]
    overshoot = sum(u * key_blocks - b * scale for u, b in zip(units, budgets, strict=True))
    if overshoot >= scale // 2:
        for i, b in enumerate(budgets):
            if overshoot < scale // 2:
                break
            if b == 1 and units[i] > 1:
                step = min(units[i] - 1, overshoot // key_blocks)
                units[i] -= step
                overshoot -= step * key_blocks
        for i, b in enumerate(budgets):
            if overshoot < scale // 2:
                break
            if b > 1 and (units[i] * key_blocks) > b * scale:
                units[i] -= 1
                overshoot -= key_blocks
    return tuple(u / scale for u in units)


def run_general_projected_attention(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
) -> torch.Tensor:
    """Run format-polymorphic projected attention across unquantized and quantized weights."""
    if plan.head_slices == 1:
        proj = _run_general_single_slice(
            input,
            plan,
            weights=plan.weights,
            sparse_spec=plan.sparse,
            q_heads=plan.q_heads,
            kv_heads=plan.kv_heads,
            sinks=plan.sinks,
            attn_gate=plan.attn_gate,
        )
    else:
        w = plan.weights
        sp = plan.sparse
        slices = plan.head_slices
        q_slice_heads = plan.q_heads // slices
        kv_slice_heads = plan.kv_heads // slices
        q_slice_rows = q_slice_heads * plan.head_dim
        kv_slice_rows = kv_slice_heads * plan.head_dim
        is_zero_sparse = sp.config is not None and sp.config._ratio_profile.is_zero
        global_budgets = (
            None
            if sp.config is None or sp.key_blocks is None or is_zero_sparse
            else sp.config.resolve_head_keep_blocks(sp.key_blocks, num_heads=plan.q_heads)
        )
        accum_dtype = torch.float32 if plan.dtype in ACTIVATION_DTYPES else plan.dtype
        accum: torch.Tensor | None = None
        for idx in range(slices):
            qs0, qs1 = idx * q_slice_rows, (idx + 1) * q_slice_rows
            ks0, ks1 = idx * kv_slice_rows, (idx + 1) * kv_slice_rows
            h0, h1 = idx * q_slice_heads, (idx + 1) * q_slice_heads
            slice_weights = WeightsSpec(
                q=_slice_weight_rows(w.q, qs0, qs1),
                k=_slice_weight_rows(w.k, ks0, ks1),
                v=_slice_weight_rows(w.v, ks0, ks1),
                o=_slice_weight_cols(w.o, qs0, qs1),
                q_bias=None if w.q_bias is None else w.q_bias[qs0:qs1],
                k_bias=None if w.k_bias is None else w.k_bias[ks0:ks1],
                v_bias=None if w.v_bias is None else w.v_bias[ks0:ks1],
                o_bias=w.o_bias if idx == 0 else None,
            )
            force_ids_slice, force_counts_slice = slice_force_blocks_for_heads(
                sp.force_block_indices,
                sp.force_block_counts,
                start_head=h0,
                end_head=h1,
                total_heads=plan.q_heads,
            )
            slice_sparse = SparseSpec(
                config=(
                    None
                    if sp.config is None
                    else SparsePiperConfig(
                        0.0
                        if is_zero_sparse
                        else (
                            _ratios_for_exact_budgets(
                                global_budgets[h0:h1],
                                cast(int, sp.key_blocks),
                            )
                            if global_budgets is not None
                            else (
                                sp.config.head_keep_ratios[0]
                                if sp.config._ratio_profile.is_scalar
                                else sp.config.head_keep_ratios[h0:h1]
                            )
                        ),
                        routing=sp.config.routing,
                    )
                ),
                key_blocks=sp.key_blocks,
                query_blocks=sp.query_blocks,
                block_lengths=sp.block_lengths,
                force_block_indices=force_ids_slice,
                force_block_counts=force_counts_slice,
                coarse_gate=None if sp.coarse_gate is None else sp.coarse_gate[:, :, h0:h1, :],
                coarse_gate_weight=(
                    None
                    if sp.coarse_gate_weight is None
                    else _slice_weight_rows(sp.coarse_gate_weight, qs0, qs1)
                ),
                coarse_gate_bias=(
                    None if sp.coarse_gate_bias is None else sp.coarse_gate_bias[qs0:qs1]
                ),
                coarse_scale=sp.coarse_scale,
                coarse_key_blocks=sp.coarse_key_blocks,
            )
            part = _run_general_single_slice(
                input,
                plan,
                weights=slice_weights,
                sparse_spec=slice_sparse,
                q_heads=q_slice_heads,
                kv_heads=kv_slice_heads,
                sinks=None if plan.sinks is None else plan.sinks[h0:h1],
                attn_gate=None if plan.attn_gate is None else plan.attn_gate[:, :, h0:h1, :],
            )
            part_accum = part.to(dtype=accum_dtype)
            accum = part_accum if accum is None else accum + part_accum
        assert accum is not None
        proj = accum.to(dtype=plan.dtype)

    return apply_optional_residual(
        proj,
        residual=plan.residual.residual,
        residual_gate=plan.residual.gate,
        residual_gate_indices=plan.residual.gate_indices,
        python_indexing=plan.residual.python_indexing,
        out=plan.residual.out,
    )


__all__ = ["run_general_projected_attention"]
