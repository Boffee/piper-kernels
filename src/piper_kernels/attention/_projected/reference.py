"""General format-polymorphic execution and Q-chunking for ``projected_attention``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm.validation import Norm
from piper_kernels._residual import apply_optional_residual
from piper_kernels._validation import (
    DEFAULT_WORKSPACE_BYTES,
    autocast_disabled,
    balance_chunk_size,
)
from piper_kernels.attention._piper import sparse_piper_attention, sparse_piper_coarse_residual
from piper_kernels.attention._piper.contracts import TILE_ROWS as _PIPER_TILE_ROWS
from piper_kernels.ops._linear.ops import prepare_input
from piper_kernels.weights._dispatch import QuantizedWeight

from ._general_ops import (
    all_share_convrot_prep,
    can_run_triton_on_device,
    contiguous_for_convrot_norm,
    prepare_joint_qk,
    prepare_single_qk,
    project_output,
    project_siblings,
    run_dense_attention_backend,
)
from ._specs import is_static_int
from .validation import ProjectedAttentionPlan

_SDPA_CHUNK_GRANULARITY = 64


def _slice_seq_broadcast(
    tensor: torch.Tensor,
    start: int,
    stop: int,
    *,
    contiguous: bool = False,
) -> torch.Tensor:
    if tensor.ndim <= 1:
        return tensor
    if tensor.ndim == 2:
        sliced = tensor if tensor.shape[0] == 1 else tensor[start:stop]
    else:
        sliced = tensor if tensor.shape[1] == 1 else tensor[:, start:stop]
    return sliced.contiguous() if contiguous and not sliced.is_contiguous() else sliced


def _slice_seq_norm(
    spec: Norm,
    *,
    batch: int,
    seq_q: int,
    start: int,
    stop: int,
) -> Norm:
    """Slice sequence-dependent gate/modulation operands along ``dim=1`` for ``[start:stop]``."""
    if spec._gate is not None:
        chunk_gate = spec._gate[:, start:stop]
        return spec._with_gate(
            chunk_gate if chunk_gate.is_contiguous() else chunk_gate.contiguous()
        )
    if not spec.is_modulated:
        return spec
    if spec._mod_indices is not None:
        chunk_indices = spec._mod_indices.view(batch, seq_q)[:, start:stop].reshape(-1).contiguous()
        return spec._with_modulated(spec._mod_scale, spec._mod_shift, indices=chunk_indices)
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


def _slice_prepared_seq(
    prepared: PreparedActivation,
    start: int,
    stop: int,
) -> PreparedActivation:
    chunk_len = stop - start
    b = prepared.leading_shape[0]
    if prepared.format == "unquantized":
        return replace(
            prepared,
            data=prepared.data[:, start:stop],
            leading_shape=(b, chunk_len),
        )
    assert prepared.format == "convrot_int8"
    assert prepared.scale is not None
    data_slice = prepared.data[:, start:stop]
    scale_slice = prepared.scale[:, start:stop]
    if not data_slice.is_contiguous():
        data_slice = data_slice.contiguous()
    if not scale_slice.is_contiguous():
        scale_slice = scale_slice.contiguous()
    return replace(
        prepared,
        data=data_slice,
        scale=scale_slice,
        leading_shape=(b, chunk_len),
    )


def _slice_seq_residual(
    plan: ProjectedAttentionPlan,
    *,
    batch: int,
    seq_q: int,
    start: int,
    stop: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    res = plan.residual
    if res.residual is None:
        return None, None, None
    chunk_res = res.residual[:, start:stop]
    if res.gate is None:
        return chunk_res, None, None
    if res.gate_indices is not None:
        chunk_idx = res.gate_indices.view(batch, seq_q)[:, start:stop].reshape(-1).contiguous()
        return chunk_res, res.gate, chunk_idx
    return chunk_res, _slice_seq_broadcast(res.gate, start, stop), None


def _plan_general_q_chunk_rows(
    plan: ProjectedAttentionPlan,
    *,
    pre_prepared_primary: bool,
) -> int:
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
    ):
        return 0
    batch, seq_q, seq_kv = plan.batch, plan.seq_q, plan.seq_kv
    q_width = plan.q_heads * plan.head_dim
    elem_bytes = plan.dtype.itemsize
    w = plan.weights
    t = plan.transform
    has_q_transform = t.q_norm is not None or t.cos is not None

    # Live per-Q-row scratch bytes: Q proj (+ QK-norm/RoPE), attention output, optional
    # projected gate, ConvRot INT8 prep scratch, and unfused input norm scratch.
    base_bytes_per_row = batch * q_width * elem_bytes * (3 if has_q_transform else 2)
    if w.attn_gate is not None:
        base_bytes_per_row += batch * w.attn_gate.shape[0] * elem_bytes
    if isinstance(w.o, QuantizedWeight):
        base_bytes_per_row += batch * q_width
    if not pre_prepared_primary:
        if isinstance(w.q, QuantizedWeight):
            base_bytes_per_row += batch * plan.in_features
        elif plan.norm is not None:
            base_bytes_per_row += batch * plan.in_features * elem_bytes
    if plan.attention == "piper":
        base_bytes_per_row += batch * q_width

    # SDPA materializes scores + probs only when window_left is set or sinks are present;
    # pure causal/right-bounded non-sink chunks pass a 1-byte (chunk_q, seq_kv) bool mask
    # directly into PyTorch's fused SDPA.
    eff_right = 0 if plan.is_causal else plan.window_right
    sdpa_materializes_scores = plan.attention == "sdpa" and (
        plan.window_left is not None or plan.sinks is not None
    )
    sdpa_uses_bool_mask = (
        plan.attention == "sdpa" and not sdpa_materializes_scores and eff_right is not None
    )
    calc_bytes = 8 if plan.dtype is torch.float64 else 4
    if plan.window_left is not None and eff_right is not None:
        active_k = min(seq_kv, plan.window_left + eff_right + _SDPA_CHUNK_GRANULARITY)
    else:
        active_k = seq_kv
    sdpa_score_bytes = 2 * batch * plan.q_heads * active_k * calc_bytes

    budget = DEFAULT_WORKSPACE_BYTES if plan.workspace_bytes is None else plan.workspace_bytes
    unchunked_sdpa_bytes = (
        sdpa_score_bytes
        if sdpa_materializes_scores
        else (seq_kv if (sdpa_uses_bool_mask and not plan.is_causal) else 0)
    )
    if seq_q * (base_bytes_per_row + unchunked_sdpa_bytes) <= budget:
        return 0

    chunk_sdpa_bytes = (
        sdpa_score_bytes if sdpa_materializes_scores else (seq_kv if sdpa_uses_bool_mask else 0)
    )
    chunk_per_row = base_bytes_per_row + chunk_sdpa_bytes
    min_align = _PIPER_TILE_ROWS if plan.attention == "piper" else 1
    if seq_q <= min_align:
        return 0
    raw_rows = max(min_align, budget // max(1, chunk_per_row))
    fit_rows = max(min_align, (raw_rows // min_align) * min_align)
    if seq_q <= fit_rows:
        return 0
    granularity = 2 * _PIPER_TILE_ROWS if plan.attention == "piper" else _SDPA_CHUNK_GRANULARITY
    alignment = (
        granularity if (granularity % min_align == 0 and fit_rows >= granularity) else min_align
    )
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
        zero_out = q_chunk * 0.0
        if plan.sinks is None:
            return zero_out
        bad_sink = torch.isnan(plan.sinks) | torch.isposinf(plan.sinks)
        return torch.where(bad_sink.view(1, 1, -1, 1), float("nan"), zero_out)

    shift = q_start - k_lo
    chunk_wl = None if eff_left is None else eff_left - shift
    chunk_wr = None if eff_right is None else eff_right + shift
    k_slice = k if (k_lo == 0 and k_hi == seq_kv) else k[:, k_lo:k_hi]
    v_slice = v if (k_lo == 0 and k_hi == seq_kv) else v[:, k_lo:k_hi]

    # When q_start == 0 with pure causal masking (chunk_wl is None, chunk_wr == 0, equal lengths),
    # pass is_causal=True directly so both piper_attention and SDPA hit their causal fast paths.
    use_causal = (
        plan.is_causal and chunk_wl is None and chunk_wr == 0 and (q_end - q_start) == (k_hi - k_lo)
    )
    if use_causal:
        chunk_wr = None

    return run_dense_attention_backend(
        q_chunk,
        k_slice,
        v_slice,
        plan,
        is_causal=use_causal,
        window_left=chunk_wl,
        window_right=chunk_wr,
    )


def _run_q_chunk_step(
    q_source: torch.Tensor | PreparedActivation,
    k: torch.Tensor,
    v: torch.Tensor,
    q_specs: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    plan: ProjectedAttentionPlan,
    *,
    q_start: int,
    q_end: int,
    qkv_prepare_ok: bool,
) -> torch.Tensor:
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_q, int)
    assert isinstance(plan.seq_kv, int)
    batch, seq_q, seq_kv = plan.batch, plan.seq_q, plan.seq_kv
    q_len = q_end - q_start
    w = plan.weights
    t = plan.transform
    if isinstance(q_source, PreparedActivation):
        q_in_chunk: torch.Tensor | PreparedActivation = _slice_prepared_seq(
            q_source, q_start, q_end
        )
        chunk_norm = None
    else:
        q_in_chunk = q_source[:, q_start:q_end]
        if not q_in_chunk.is_contiguous():
            q_in_chunk = q_in_chunk.contiguous()
        chunk_norm = (
            None
            if plan.norm is None
            else _slice_seq_norm(plan.norm, batch=batch, seq_q=seq_q, start=q_start, stop=q_end)
        )
    projected_q = project_siblings(
        q_in_chunk,
        q_specs,
        norm=chunk_norm,
        grouped_in_row=plan.norm_grouped_in_row,
        requires_grad=plan.requires_grad,
        is_meta_or_fake=plan.is_meta_or_fake,
    )
    q_chunk_raw = projected_q[0].view(batch, q_len, plan.q_heads, plan.head_dim)
    if w.attn_gate is not None:
        chunk_gate: torch.Tensor | None = projected_q[1]
    elif plan.attn_gate is not None:
        chunk_gate = plan.attn_gate[:, q_start:q_end]
    else:
        chunk_gate = None

    cos_chunk = None if t.cos is None else t.cos[q_start:q_end]
    sin_chunk = None if t.sin is None else t.sin[q_start:q_end]
    q_chunk = prepare_single_qk(
        q_chunk_raw,
        is_query=True,
        norm=t.q_norm,
        cos=cos_chunk,
        sin=sin_chunk,
        qkv_prepare_ok=qkv_prepare_ok,
    )
    del q_chunk_raw
    attended_chunk = _run_dense_attention_chunk(
        q_chunk, k, v, plan, q_start=q_start, q_end=q_end, seq_kv=seq_kv
    )
    del q_chunk
    return project_output(attended_chunk, w.o, w.o_bias, attn_gate=chunk_gate)


def _run_chunked_dense_general(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
    *,
    chunk_q: int,
    prepared_primary: PreparedActivation | None,
    qkv_prepare_ok: bool,
) -> torch.Tensor:
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_q, int)
    assert isinstance(plan.seq_kv, int)
    batch, seq_q, seq_kv = plan.batch, plan.seq_q, plan.seq_kv
    w = plan.weights
    t = plan.transform
    res = plan.residual

    # 1) Project K and V ONCE, applying K QK-Norm + RoPE once before the Q loop.
    use_prep_kv = prepared_primary is not None and plan.kv_is_primary
    kv_source = prepared_primary if use_prep_kv else plan.kv_source
    assert kv_source is not None
    kv_norm = plan.norm if (plan.kv_is_primary and prepared_primary is None) else None
    k_proj, v_proj = project_siblings(
        kv_source,
        [(w.k, w.k_bias), (w.v, w.v_bias)],
        norm=kv_norm,
        grouped_in_row=plan.norm_grouped_in_row,
        requires_grad=plan.requires_grad,
        is_meta_or_fake=plan.is_meta_or_fake,
    )
    k = prepare_single_qk(
        k_proj.view(batch, seq_kv, plan.kv_heads, plan.head_dim),
        is_query=False,
        norm=t.k_norm,
        cos=t.k_cos,
        sin=t.k_sin,
        qkv_prepare_ok=qkv_prepare_ok,
    )
    del k_proj
    v = v_proj.view(batch, seq_kv, plan.kv_heads, plan.head_dim)

    # 2) Prepare output destination (preserve functional autograd when requires_grad=True).
    direct_out = (
        not plan.requires_grad
        and res.out is not None
        and res.out.is_contiguous()
        and not res.out_aliases_operand
        and not res.out_aliases_residual
    )
    target: torch.Tensor | None = None
    grad_chunks: list[torch.Tensor] | None = [] if plan.requires_grad else None
    if not plan.requires_grad:
        target = (
            res.out
            if direct_out
            else torch.empty(
                (batch, seq_q, plan.out_features), device=plan.device, dtype=plan.dtype
            )
        )

    q_specs: list[tuple[torch.Tensor, torch.Tensor | None]] = [(w.q, w.q_bias)]
    if w.attn_gate is not None:
        q_specs.append((w.attn_gate, w.attn_gate_bias))
    q_source = prepared_primary if prepared_primary is not None else input

    # 3) Stream Q chunks against the shared K/V.
    for q_start in range(0, seq_q, chunk_q):
        q_end = min(q_start + chunk_q, seq_q)
        proj_chunk = _run_q_chunk_step(
            q_source,
            k,
            v,
            q_specs,
            plan,
            q_start=q_start,
            q_end=q_end,
            qkv_prepare_ok=qkv_prepare_ok,
        )
        chunk_res, chunk_res_gate, chunk_res_idx = _slice_seq_residual(
            plan, batch=batch, seq_q=seq_q, start=q_start, stop=q_end
        )
        if grad_chunks is not None:
            grad_chunks.append(
                apply_optional_residual(
                    proj_chunk,
                    residual=chunk_res,
                    residual_gate=chunk_res_gate,
                    residual_gate_indices=chunk_res_idx,
                    python_indexing=res.python_indexing,
                    out=None,
                )
            )
        else:
            assert target is not None
            apply_optional_residual(
                proj_chunk,
                residual=chunk_res,
                residual_gate=chunk_res_gate,
                residual_gate_indices=chunk_res_idx,
                python_indexing=res.python_indexing,
                out=target[:, q_start:q_end],
            )

    if grad_chunks is not None:
        return torch.cat(grad_chunks, dim=1)
    assert target is not None
    if res.out is not None and target is not res.out:
        res.out.copy_(target)
        return res.out
    return target


def _project_unchunked_inputs(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    w = plan.weights
    sp = plan.sparse
    primary_specs: list[tuple[torch.Tensor, torch.Tensor | None]] = [(w.q, w.q_bias)]
    if plan.kv_is_primary:
        primary_specs.extend(((w.k, w.k_bias), (w.v, w.v_bias)))
    if w.attn_gate is not None:
        primary_specs.append((w.attn_gate, w.attn_gate_bias))
    if sp.coarse_gate_weight is not None:
        primary_specs.append((sp.coarse_gate_weight, sp.coarse_gate_bias))

    primary_projs = project_siblings(
        input,
        primary_specs,
        norm=plan.norm,
        grouped_in_row=plan.norm_grouped_in_row,
        requires_grad=plan.requires_grad,
        is_meta_or_fake=plan.is_meta_or_fake,
    )
    idx = 1
    q_proj = primary_projs[0]
    if plan.kv_is_primary:
        k_proj, v_proj = primary_projs[idx], primary_projs[idx + 1]
        idx += 2
    else:
        k_proj, v_proj = project_siblings(
            plan.kv_source,
            [(w.k, w.k_bias), (w.v, w.v_bias)],
            norm=None,
            grouped_in_row=False,
            requires_grad=plan.requires_grad,
            is_meta_or_fake=plan.is_meta_or_fake,
        )
    if w.attn_gate is not None:
        resolved_attn_gate: torch.Tensor | None = primary_projs[idx]
        idx += 1
    else:
        resolved_attn_gate = plan.attn_gate
    coarse_gate_proj = primary_projs[idx] if sp.coarse_gate_weight is not None else None
    return q_proj, k_proj, v_proj, resolved_attn_gate, coarse_gate_proj


def _run_unchunked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan: ProjectedAttentionPlan,
    *,
    coarse_gate_proj: torch.Tensor | None,
) -> torch.Tensor:
    sp = plan.sparse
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
        return attended
    return run_dense_attention_backend(
        q,
        k,
        v,
        plan,
        is_causal=plan.is_causal,
        window_left=plan.window_left,
        window_right=plan.window_right,
    )


def run_general_projected_attention(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
) -> torch.Tensor:
    """Run format-polymorphic projected attention across unquantized and quantized weights."""
    w = plan.weights
    ref_tensor = input.data if isinstance(input, PreparedActivation) else input
    qkv_prepare_ok = not plan.requires_grad and can_run_triton_on_device(
        ref_tensor, is_meta_or_fake=plan.is_meta_or_fake
    )

    # Check whether self-attention quantized primary weights share one ConvRot INT8 prep contract
    # so chunked mode can fuse norm + ConvRot + INT8 once and slice the compact INT8 buffer.
    shared_self_weights: list[torch.Tensor] = [w.q, w.k, w.v]
    if w.attn_gate is not None:
        shared_self_weights.append(w.attn_gate)
    can_pre_prepare_primary = (
        plan.sparse.config is None
        and plan.kv_is_primary
        and not isinstance(input, PreparedActivation)
        and plan.device.type in ("cuda", "meta")
        and all_share_convrot_prep(shared_self_weights)
    )
    chunk_q = _plan_general_q_chunk_rows(
        plan,
        pre_prepared_primary=(isinstance(input, PreparedActivation) or can_pre_prepare_primary),
    )
    if chunk_q > 0:
        prepared_primary: PreparedActivation | None = None
        if isinstance(input, PreparedActivation):
            prepared_primary = input
        elif can_pre_prepare_primary:
            prep_in = contiguous_for_convrot_norm(input) if plan.norm is not None else input
            with autocast_disabled(plan.device):
                prepared_primary = prepare_input(prep_in, w.q, norm=plan.norm)
        return _run_chunked_dense_general(
            input,
            plan,
            chunk_q=chunk_q,
            prepared_primary=prepared_primary,
            qkv_prepare_ok=qkv_prepare_ok,
        )

    q_proj, k_proj, v_proj, resolved_attn_gate, coarse_gate_proj = _project_unchunked_inputs(
        input, plan
    )
    q, k = prepare_joint_qk(
        q_proj.view(plan.batch, plan.seq_q, plan.q_heads, plan.head_dim),
        k_proj.view(plan.batch, plan.seq_kv, plan.kv_heads, plan.head_dim),
        plan,
        qkv_prepare_ok=qkv_prepare_ok,
    )
    v = v_proj.view(plan.batch, plan.seq_kv, plan.kv_heads, plan.head_dim)
    attended = _run_unchunked_attention(q, k, v, plan, coarse_gate_proj=coarse_gate_proj)
    proj = project_output(attended, w.o, w.o_bias, attn_gate=resolved_attn_gate)
    return apply_optional_residual(
        proj,
        residual=plan.residual.residual,
        residual_gate=plan.residual.gate,
        residual_gate_indices=plan.residual.gate_indices,
        python_indexing=plan.residual.python_indexing,
        out=plan.residual.out,
    )


__all__ = ["run_general_projected_attention"]
