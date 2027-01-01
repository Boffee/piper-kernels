"""General format-polymorphic GPU execution and Q-chunking for ``projected_attention``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm import collapse_2d_row_stride
from piper_kernels._norm.reference import apply_core_norm
from piper_kernels._norm.validation import Norm
from piper_kernels._residual import apply_optional_residual
from piper_kernels._validation import (
    DEFAULT_WORKSPACE_BYTES,
    autocast_disabled,
    balance_chunk_size,
)
from piper_kernels.attention._piper import (
    piper_attention,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.attention._piper.contracts import TILE_ROWS as _PIPER_TILE_ROWS
from piper_kernels.attention._qkv_prepare import prepare_attention_qkv
from piper_kernels.ops._linear.ops import linear_projections, prepare_input
from piper_kernels.ops._linear.validation import (
    is_convrot_int8,
    is_convrot_trellis,
    same_tensor_storage,
)
from piper_kernels.weights._dispatch import QuantizedWeight

from ._specs import QUANTIZED_PARAM_DTYPES, is_static_int, optional_contiguous, resolve_neg_conj
from .validation import ProjectedAttentionPlan


def contiguous_for_convrot_norm(tensor: torch.Tensor) -> torch.Tensor:
    """Resolve lazy views and ensure 2-D row-collapsible layout so ConvRot norm stays fused."""
    resolved = resolve_neg_conj(tensor)
    return resolved if collapse_2d_row_stride(resolved) is not None else resolved.contiguous()


def _apply_qk_norm_rope(
    tensor: torch.Tensor,
    *,
    norm: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> torch.Tensor:
    out = tensor
    if norm is not None:
        out = apply_core_norm(out.float(), norm).to(dtype=tensor.dtype)
    if cos is not None:
        assert sin is not None
        rotary_dim = cos.shape[1]
        rotary = out[..., :rotary_dim].float()
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        applied = (
            rotary * cos.float()[None, :, None, :] + rotated * sin.float()[None, :, None, :]
        ).to(dtype=tensor.dtype)
        out = (
            applied
            if bool(rotary_dim == tensor.shape[-1])
            else torch.cat((applied, out[..., rotary_dim:]), dim=-1)
        )
    return out


def _can_use_qkv_prepare(
    norm: Norm | None, cos: torch.Tensor | None, sin: torch.Tensor | None
) -> bool:
    if norm is not None and (
        norm.name != "rms"
        or (norm._weight is not None and norm._weight.dtype not in QUANTIZED_PARAM_DTYPES)
    ):
        return False
    return cos is None or (
        cos.dtype in QUANTIZED_PARAM_DTYPES
        and sin is not None
        and sin.dtype in QUANTIZED_PARAM_DTYPES
    )


def _clean_qkv_prepare_norm(spec: Norm | None) -> Norm | None:
    if spec is None or spec._weight is None:
        return spec
    w = resolve_neg_conj(spec._weight)
    if w is spec._weight and w.stride(0) == 1:
        return spec
    # Preserve encoded compile floats without re-running Norm.rms validation under compile.
    return spec._copy_slots(weight=w if w.stride(0) == 1 else w.contiguous(), bias=spec._bias)


def _prepare_single_qk(
    tensor: torch.Tensor,
    *,
    is_query: bool,
    norm: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> torch.Tensor:
    if norm is None and cos is None:
        return tensor
    if _can_use_qkv_prepare(norm, cos, sin):
        clean_norm = _clean_qkv_prepare_norm(norm)
        clean_cos, clean_sin = optional_contiguous(cos), optional_contiguous(sin)
        if is_query:
            return prepare_attention_qkv(
                tensor, None, cos=clean_cos, sin=clean_sin, q_norm=clean_norm
            )
        return prepare_attention_qkv(
            None, tensor, cos=clean_cos, sin=clean_sin, k_norm=clean_norm, return_k=True
        )
    return _apply_qk_norm_rope(tensor, norm=norm, cos=cos, sin=sin)


def _prepare_joint_qk(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    plan: ProjectedAttentionPlan,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = plan.transform
    q_needs = t.q_norm is not None or t.cos is not None
    k_needs = t.k_norm is not None or t.k_cos is not None
    if not q_needs and not k_needs:
        return q_raw, k_raw
    if (
        q_needs
        and k_needs
        and (
            plan.kv_is_primary or (not torch.compiler.is_compiling() and plan.seq_q == plan.seq_kv)
        )
        and t.k_cos is t.cos
        and t.k_sin is t.sin
        and _can_use_qkv_prepare(t.q_norm, t.cos, t.sin)
        and _can_use_qkv_prepare(t.k_norm, t.k_cos, t.k_sin)
    ):
        return prepare_attention_qkv(
            q_raw,
            k_raw,
            cos=optional_contiguous(t.cos),
            sin=optional_contiguous(t.sin),
            q_norm=_clean_qkv_prepare_norm(t.q_norm),
            k_norm=_clean_qkv_prepare_norm(t.k_norm),
            return_k=True,
        )
    return (
        _prepare_single_qk(q_raw, is_query=True, norm=t.q_norm, cos=t.cos, sin=t.sin),
        _prepare_single_qk(k_raw, is_query=False, norm=t.k_norm, cos=t.k_cos, sin=t.k_sin),
    )


def _projection_spec(
    weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if bias is None:
        return weight
    if not isinstance(weight, QuantizedWeight) and bias.dtype is not weight.dtype:
        return (weight, bias.to(dtype=weight.dtype))
    return (weight, bias)


def _project_siblings(
    source: torch.Tensor | PreparedActivation,
    specs: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    norm: Norm | None,
) -> tuple[torch.Tensor, ...]:
    proj_specs = [_projection_spec(w, b) for w, b in specs]
    if isinstance(source, PreparedActivation):
        return linear_projections(source, proj_specs)
    if norm is not None and any(isinstance(w, QuantizedWeight) for w, _ in specs):
        source = contiguous_for_convrot_norm(source)
    return linear_projections(source, proj_specs, norm=norm)


def _all_share_convrot_prep(weights: Sequence[torch.Tensor]) -> bool:
    def _key(w: torch.Tensor) -> tuple[int, torch.Tensor | None] | None:
        if is_convrot_int8(w):
            return (w.group_size, w.act_per_tensor_scale)
        return (w.group_size, None) if is_convrot_trellis(w) else None

    first = _key(weights[0]) if weights else None
    return first is not None and all(
        (key := _key(w)) is not None
        and key[0] == first[0]
        and same_tensor_storage(key[1], first[1])
        for w in weights[1:]
    )


def _project_output(
    attended: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    attn_gate: torch.Tensor | None,
) -> torch.Tensor:
    batch, seq_len, q_heads, head_dim = attended.shape
    width = q_heads * head_dim
    merged = attended.reshape(batch, seq_len, width)
    gate_3d: torch.Tensor | None = None
    if attn_gate is not None:
        gate_raw = (
            (
                attn_gate.squeeze(-1)
                if attn_gate.shape[-1] == 1
                else attn_gate.reshape(batch, seq_len, width)
            )
            if attn_gate.ndim == 4
            else attn_gate
        )
        gate_3d = resolve_neg_conj(gate_raw).contiguous()
    (proj,) = linear_projections(
        merged,
        [_projection_spec(weight, bias)],
        input_gate=gate_3d,
        input_gate_type="sigmoid",
    )
    return proj


def _slice_seq_broadcast(
    tensor: torch.Tensor, start: int, stop: int, *, contiguous: bool = False
) -> torch.Tensor:
    if tensor.ndim <= 1:
        return tensor
    sliced = (
        (tensor if tensor.shape[0] == 1 else tensor[start:stop])
        if tensor.ndim == 2
        else (tensor if tensor.shape[1] == 1 else tensor[:, start:stop])
    )
    return sliced.contiguous() if contiguous else sliced


def _slice_seq_indices(
    indices: torch.Tensor, batch: int, seq_q: int, start: int, stop: int
) -> torch.Tensor:
    return indices.view(batch, seq_q)[:, start:stop].reshape(-1).contiguous()


def _slice_seq_norm(spec: Norm, *, batch: int, seq_q: int, start: int, stop: int) -> Norm:
    if spec._gate is not None:
        return spec._with_gate(_slice_seq_broadcast(spec._gate, start, stop, contiguous=True))
    if not spec.is_modulated:
        return spec
    if spec._mod_indices is not None:
        return spec._with_modulated(
            spec._mod_scale,
            spec._mod_shift,
            indices=_slice_seq_indices(spec._mod_indices, batch, seq_q, start, stop),
        )
    chunk_scale = (
        None
        if spec._mod_scale is None
        else _slice_seq_broadcast(spec._mod_scale, start, stop, contiguous=True)
    )
    chunk_shift = (
        None
        if spec._mod_shift is None
        else _slice_seq_broadcast(spec._mod_shift, start, stop, contiguous=True)
    )
    return spec._with_modulated(chunk_scale, chunk_shift, python_indexing=True)


def _slice_prepared_seq(prepared: PreparedActivation, start: int, stop: int) -> PreparedActivation:
    b, chunk_len = prepared.leading_shape[0], stop - start
    if prepared.format == "unquantized":
        return replace(prepared, data=prepared.data[:, start:stop], leading_shape=(b, chunk_len))
    assert prepared.format == "convrot_int8"
    assert prepared.scale is not None
    return replace(
        prepared,
        data=prepared.data[:, start:stop].contiguous(),
        scale=prepared.scale[:, start:stop].contiguous(),
        leading_shape=(b, chunk_len),
    )


def _slice_seq_residual(
    plan: ProjectedAttentionPlan, *, batch: int, seq_q: int, start: int, stop: int
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    res = plan.residual
    if res.residual is None:
        return None, None, None
    chunk_res = res.residual[:, start:stop]
    if res.gate is None:
        return chunk_res, None, None
    if res.gate_indices is not None:
        return chunk_res, res.gate, _slice_seq_indices(res.gate_indices, batch, seq_q, start, stop)
    return chunk_res, _slice_seq_broadcast(res.gate, start, stop), None


def _plan_general_q_chunk_rows(plan: ProjectedAttentionPlan, *, pre_prepared_primary: bool) -> int:
    """Return bounded Q chunk length for general dense attention, or ``0`` to run unchunked."""
    if (
        plan.sparse.config is not None
        or plan.is_meta_or_fake
        or (torch.compiler.is_compiling() and plan.workspace_bytes is None)
        or not is_static_int(plan.batch)
        or not is_static_int(plan.seq_q)
        or not is_static_int(plan.seq_kv)
        or not is_static_int(plan.in_features)
        or (plan.workspace_bytes is not None and not is_static_int(plan.workspace_bytes))
        or (plan.window_left is not None and not is_static_int(plan.window_left))
        or (plan.window_right is not None and not is_static_int(plan.window_right))
    ):
        return 0
    batch, seq_q = plan.batch, plan.seq_q
    if seq_q <= _PIPER_TILE_ROWS:
        return 0
    q_width = plan.q_heads * plan.head_dim
    elem_bytes = plan.dtype.itemsize
    w = plan.weights
    has_q_transform = plan.transform.q_norm is not None or plan.transform.cos is not None

    # Live per-Q-row scratch (tiled K64 Piper never materializes O(S^2) scores):
    # Q (+ QK-norm/RoPE), Piper Q quant scratch, attention output, optional projected gate,
    # and ConvRot/norm prep scratch.
    per_row = batch * q_width * (elem_bytes * (3 if has_q_transform else 2) + 1)
    if w.attn_gate is not None:
        per_row += batch * w.attn_gate.shape[0] * elem_bytes
    if isinstance(w.o, QuantizedWeight):
        per_row += batch * q_width
    if not pre_prepared_primary:
        if isinstance(w.q, QuantizedWeight):
            per_row += batch * plan.in_features
        elif plan.norm is not None:
            per_row += batch * plan.in_features * elem_bytes

    budget = DEFAULT_WORKSPACE_BYTES if plan.workspace_bytes is None else plan.workspace_bytes
    if seq_q * per_row <= budget:
        return 0
    fit_rows = max(
        _PIPER_TILE_ROWS, (budget // max(1, per_row) // _PIPER_TILE_ROWS) * _PIPER_TILE_ROWS
    )
    granularity = 2 * _PIPER_TILE_ROWS
    alignment = granularity if fit_rows >= granularity else _PIPER_TILE_ROWS
    max_rows = max(alignment, (fit_rows // alignment) * alignment)
    resolved = balance_chunk_size(seq_q, max_rows, alignment=alignment)
    return 0 if seq_q <= resolved else resolved


def _run_dense_attention_chunk(
    q_chunk: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: ProjectedAttentionPlan,
    *,
    q_start: int,
    q_end: int,
    seq_kv: int,
) -> torch.Tensor:
    eff_left = plan.window_left
    eff_right = 0 if plan.is_causal else plan.window_right
    k_lo = 0 if eff_left is None else max(0, q_start - eff_left)
    k_hi = seq_kv if eff_right is None else min(seq_kv, q_end + eff_right)
    if k_lo >= k_hi:
        zero_out = torch.zeros_like(q_chunk)
        if plan.sinks is None:
            return zero_out
        bad_sink = torch.isnan(plan.sinks) | torch.isposinf(plan.sinks)
        return torch.where(bad_sink.view(1, 1, -1, 1), float("nan"), zero_out)

    shift = q_start - k_lo
    chunk_wl = None if eff_left is None else eff_left - shift
    chunk_wr = None if eff_right is None else eff_right + shift
    k_slice = k if (k_lo == 0 and k_hi == seq_kv) else k[:, k_lo:k_hi]
    v_slice = v if (k_lo == 0 and k_hi == seq_kv) else v[:, k_lo:k_hi]
    use_causal = (
        plan.is_causal and chunk_wl is None and chunk_wr == 0 and (q_end - q_start) == (k_hi - k_lo)
    )
    return piper_attention(
        q_chunk,
        k_slice,
        v_slice,
        scale=plan.eff_scale,
        is_causal=use_causal,
        window_left=chunk_wl,
        window_right=None if use_causal else chunk_wr,
        sinks=plan.sinks,
    )


def _run_chunked_dense_general(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
    *,
    chunk_q: int,
    prepared_primary: PreparedActivation | None,
) -> torch.Tensor:
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_q, int)
    assert isinstance(plan.seq_kv, int)
    batch, seq_q, seq_kv = plan.batch, plan.seq_q, plan.seq_kv
    w, t, res = plan.weights, plan.transform, plan.residual

    kv_source = (
        prepared_primary
        if (prepared_primary is not None and plan.kv_is_primary)
        else plan.kv_source
    )
    kv_norm = plan.norm if (plan.kv_is_primary and prepared_primary is None) else None
    k_proj, v_proj = _project_siblings(kv_source, [(w.k, w.k_bias), (w.v, w.v_bias)], norm=kv_norm)
    k = _prepare_single_qk(
        k_proj.view(batch, seq_kv, plan.kv_heads, plan.head_dim),
        is_query=False,
        norm=t.k_norm,
        cos=t.k_cos,
        sin=t.k_sin,
    )
    del k_proj
    v = v_proj.view(batch, seq_kv, plan.kv_heads, plan.head_dim)

    direct_out = (
        res.out is not None
        and res.out.is_contiguous()
        and not res.out_aliases_operand
        and not res.out_aliases_residual
    )
    target = (
        res.out
        if direct_out
        else torch.empty((batch, seq_q, plan.out_features), device=plan.device, dtype=plan.dtype)
    )
    assert target is not None

    q_specs: list[tuple[torch.Tensor, torch.Tensor | None]] = [(w.q, w.q_bias)]
    if w.attn_gate is not None:
        q_specs.append((w.attn_gate, w.attn_gate_bias))
    q_source = prepared_primary if prepared_primary is not None else input

    for q_start in range(0, seq_q, chunk_q):
        q_end = min(q_start + chunk_q, seq_q)
        if isinstance(q_source, PreparedActivation):
            q_in_chunk: torch.Tensor | PreparedActivation = _slice_prepared_seq(
                q_source, q_start, q_end
            )
            chunk_norm = None
        else:
            q_in_chunk = q_source[:, q_start:q_end].contiguous()
            chunk_norm = (
                None
                if plan.norm is None
                else _slice_seq_norm(plan.norm, batch=batch, seq_q=seq_q, start=q_start, stop=q_end)
            )
        projected_q = _project_siblings(q_in_chunk, q_specs, norm=chunk_norm)
        q_chunk = _prepare_single_qk(
            projected_q[0].view(batch, q_end - q_start, plan.q_heads, plan.head_dim),
            is_query=True,
            norm=t.q_norm,
            cos=None if t.cos is None else t.cos[q_start:q_end],
            sin=None if t.sin is None else t.sin[q_start:q_end],
        )
        chunk_gate = (
            projected_q[1]
            if w.attn_gate is not None
            else (None if plan.attn_gate is None else plan.attn_gate[:, q_start:q_end])
        )
        attended_chunk = _run_dense_attention_chunk(
            q_chunk, k, v, plan, q_start=q_start, q_end=q_end, seq_kv=seq_kv
        )
        del q_chunk
        proj_chunk = _project_output(attended_chunk, w.o, w.o_bias, attn_gate=chunk_gate)
        chunk_res, chunk_res_gate, chunk_res_idx = _slice_seq_residual(
            plan, batch=batch, seq_q=seq_q, start=q_start, stop=q_end
        )
        apply_optional_residual(
            proj_chunk,
            residual=chunk_res,
            residual_gate=chunk_res_gate,
            residual_gate_indices=chunk_res_idx,
            python_indexing=res.python_indexing,
            out=target[:, q_start:q_end],
        )

    if res.out is not None and target is not res.out:
        res.out.copy_(target)
        return res.out
    return target


def _run_unchunked_general(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
) -> torch.Tensor:
    w, sp = plan.weights, plan.sparse
    primary_specs: list[tuple[torch.Tensor, torch.Tensor | None]] = [(w.q, w.q_bias)]
    if plan.kv_is_primary:
        primary_specs.extend(((w.k, w.k_bias), (w.v, w.v_bias)))
    if w.attn_gate is not None:
        primary_specs.append((w.attn_gate, w.attn_gate_bias))
    if sp.coarse_gate_weight is not None:
        primary_specs.append((sp.coarse_gate_weight, sp.coarse_gate_bias))

    projs = iter(_project_siblings(input, primary_specs, norm=plan.norm))
    q_proj = next(projs)
    k_proj, v_proj = (
        (next(projs), next(projs))
        if plan.kv_is_primary
        else _project_siblings(plan.kv_source, [(w.k, w.k_bias), (w.v, w.v_bias)], norm=None)
    )
    resolved_attn_gate = next(projs) if w.attn_gate is not None else plan.attn_gate
    coarse_gate_proj = next(projs) if sp.coarse_gate_weight is not None else None

    q, k = _prepare_joint_qk(
        q_proj.view(plan.batch, plan.seq_q, plan.q_heads, plan.head_dim),
        k_proj.view(plan.batch, plan.seq_kv, plan.kv_heads, plan.head_dim),
        plan,
    )
    v = v_proj.view(plan.batch, plan.seq_kv, plan.kv_heads, plan.head_dim)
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
        if sp.coarse_gate is not None or coarse_gate_proj is not None:
            assert sp.coarse_scale is not None
            if sp.coarse_gate is not None:
                gate_tensor = sp.coarse_gate
            else:
                assert coarse_gate_proj is not None
                gate_tensor = coarse_gate_proj.view(
                    plan.batch, plan.seq_q, plan.q_heads, plan.head_dim
                )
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
    else:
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
    proj = _project_output(attended, w.o, w.o_bias, attn_gate=resolved_attn_gate)
    return apply_optional_residual(
        proj,
        residual=plan.residual.residual,
        residual_gate=plan.residual.gate,
        residual_gate_indices=plan.residual.gate_indices,
        python_indexing=plan.residual.python_indexing,
        out=plan.residual.out,
    )


def run_general_projected_attention(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
) -> torch.Tensor:
    """Run format-polymorphic projected attention across unquantized and quantized weights."""
    w = plan.weights
    shared_self_weights: list[torch.Tensor] = [w.q, w.k, w.v]
    if w.attn_gate is not None:
        shared_self_weights.append(w.attn_gate)
    can_pre_prepare_primary = (
        plan.sparse.config is None
        and plan.kv_is_primary
        and not isinstance(input, PreparedActivation)
        and _all_share_convrot_prep(shared_self_weights)
    )
    chunk_q = _plan_general_q_chunk_rows(
        plan,
        pre_prepared_primary=(isinstance(input, PreparedActivation) or can_pre_prepare_primary),
    )
    with autocast_disabled(plan.device):
        if chunk_q > 0:
            prepared_primary: PreparedActivation | None = None
            if isinstance(input, PreparedActivation):
                prepared_primary = input
            elif can_pre_prepare_primary:
                prep_in = contiguous_for_convrot_norm(input) if plan.norm is not None else input
                prepared_primary = prepare_input(prep_in, w.q, norm=plan.norm)
            return _run_chunked_dense_general(
                input, plan, chunk_q=chunk_q, prepared_primary=prepared_primary
            )
        return _run_unchunked_general(input, plan)


__all__ = ["contiguous_for_convrot_norm", "run_general_projected_attention"]
