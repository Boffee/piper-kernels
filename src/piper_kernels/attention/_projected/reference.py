"""General format-polymorphic execution path for ``projected_attention``."""

from __future__ import annotations

import math

import torch
from torch.nn import functional

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm.reference import apply_core_norm
from piper_kernels._norm.validation import Norm
from piper_kernels._residual import apply_optional_residual
from piper_kernels.attention._piper import (
    piper_attention,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.attention._validation import apply_attention_gate, fold_attention_sink
from piper_kernels.ops._linear.ops import linear, linear_projections
from piper_kernels.weights._dispatch import QuantizedWeight

from .validation import (
    ACTIVATION_DTYPES,
    ProjectedAttentionPlan,
    WeightsSpec,
)


def _apply_qk_norm_rope(
    tensor: torch.Tensor,
    *,
    norm: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> torch.Tensor:
    out = tensor
    if norm is not None:
        norm_dtype = torch.float32 if out.dtype in ACTIVATION_DTYPES else out.dtype
        out = apply_core_norm(out.to(dtype=norm_dtype), norm).to(dtype=tensor.dtype)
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
            if bool(rotary_dim == tensor.shape[-1])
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
        # Branch to pass a concrete Python bool: C++ SDPA rejects Dynamo SymBool for enable_gqa.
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


def run_general_projected_attention(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
) -> torch.Tensor:
    """Run format-polymorphic projected attention across unquantized and quantized weights."""
    w = plan.weights
    sp = plan.sparse
    t = plan.transform
    q_proj, k_proj, v_proj = _project_qkv_general(
        input,
        plan.kv_source,
        w,
        kv_is_primary=plan.kv_is_primary,
        has_quantized=plan.has_quantized_weight,
    )
    batch, seq_q, seq_kv = plan.batch, plan.seq_q, plan.seq_kv
    q = _apply_qk_norm_rope(
        q_proj.view(batch, seq_q, plan.q_heads, plan.head_dim),
        norm=t.q_norm,
        cos=t.cos,
        sin=t.sin,
    )
    k = _apply_qk_norm_rope(
        k_proj.view(batch, seq_kv, plan.kv_heads, plan.head_dim),
        norm=t.k_norm,
        cos=t.k_cos,
        sin=t.k_sin,
    )
    v = v_proj.view(batch, seq_kv, plan.kv_heads, plan.head_dim)

    if sp.config is not None:
        assert sp.key_blocks is not None
        attended = sparse_piper_attention(
            q,
            k,
            v,
            sp.config,
            sparse_key_blocks=sp.key_blocks,
            sparse_query_blocks=sp.query_blocks,
            scale=plan.eff_scale,
            block_lengths=sp.block_lengths,
            force_block_indices=sp.force_block_indices,
            force_block_counts=sp.force_block_counts,
            sinks=plan.sinks,
        )
        if sp.coarse_gate is not None or sp.coarse_gate_weight is not None:
            assert sp.coarse_scale is not None
            if sp.coarse_gate is not None:
                gate_tensor = sp.coarse_gate
            else:
                assert sp.coarse_gate_weight is not None
                gate_tensor = _linear_op(
                    input,
                    sp.coarse_gate_weight,
                    sp.coarse_gate_bias,
                ).view(batch, seq_q, plan.q_heads, plan.head_dim)
            coarse = sparse_piper_coarse_residual(
                q,
                k,
                v,
                gate_tensor,
                routing=sp.config.routing,
                coarse_scale=sp.coarse_scale,
                coarse_key_blocks=sp.coarse_key_blocks,
                block_lengths=sp.block_lengths,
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
            sinks=plan.sinks,
        )
    else:
        attended = _dense_sdpa(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            enable_gqa=bool(plan.q_heads != plan.kv_heads),
            scale=plan.eff_scale,
            is_causal=plan.is_causal,
            window_left=plan.window_left,
            window_right=plan.window_right,
            sinks=plan.sinks,
        ).transpose(1, 2)

    if plan.attn_gate is not None:
        attended = apply_attention_gate(attended, plan.attn_gate)
    merged = attended.reshape(batch, seq_q, plan.q_heads * plan.head_dim)
    proj = _linear_op(merged, w.o, w.o_bias)
    return apply_optional_residual(
        proj,
        residual=plan.residual.residual,
        residual_gate=plan.residual.gate,
        residual_gate_indices=plan.residual.gate_indices,
        python_indexing=plan.residual.python_indexing,
        out=plan.residual.out,
    )


__all__ = ["run_general_projected_attention"]
