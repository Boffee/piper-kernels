"""Unified GPU dispatch and streaming INT8 K/V execution for ``projected_attention``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm import collapse_2d_row_stride
from piper_kernels._norm.reference import apply_core_norm
from piper_kernels._norm.validation import Norm
from piper_kernels._residual import (
    ResidualAdd,
    apply_optional_residual,
    build_fused_residual,
    can_use_fused_residual,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    DEFAULT_WORKSPACE_BYTES,
    autocast_disabled,
    balance_chunk_size,
    is_aligned_inplace_pair,
    is_unfused_linear_inputs,
)
from piper_kernels.attention._piper import (
    dispatch as piper_dispatch,
)
from piper_kernels.attention._piper import (
    piper_attention,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.attention._piper.contracts import (
    MEAN_ROUTING,
    QKPrepInputs,
    SparsePiperBackend,
)
from piper_kernels.attention._piper.contracts import (
    TILE_ROWS as _PIPER_TILE_ROWS,
)
from piper_kernels.attention._qkv_prepare import prepare_attention_qkv
from piper_kernels.ops._linear import dispatch as linear_dispatch
from piper_kernels.ops._linear.ops import linear_projections, prepare_input
from piper_kernels.ops._linear.validation import (
    is_convrot_int8,
    is_convrot_trellis,
    same_tensor_storage,
)
from piper_kernels.weights._dispatch import QuantizedWeight

from ._specs import (
    QUANTIZED_PARAM_DTYPES,
    is_static_int,
    optional_contiguous,
    resolve_coarse_key_blocks,
    resolve_neg_conj,
)
from .validation import ProjectedAttentionPlan

_DEFAULT_QUERY_CHUNK_ROWS = 8192
# Keep tiny decode/short-batch calls on unchunked linear_projections so sibling Q/K/V
# projections retain multi-GEMV / multi-GEMM fusion and joint qkv_prepare.
_SMALL_BATCH_UNCHUNKED_ROWS = 16


def _contiguous_for_convrot_norm(tensor: torch.Tensor) -> torch.Tensor:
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


def _can_fuse_qk_transform(
    norm: Norm | None, cos: torch.Tensor | None, sin: torch.Tensor | None
) -> bool:
    if not _can_use_qkv_prepare(norm, cos, sin):
        return False
    if norm is not None:
        eps = norm._eps_value
        if (
            isinstance(eps, torch.SymFloat)
            or eps <= 0.0
            or isinstance(norm._weight_offset_value, torch.SymFloat)
        ):
            return False
    return True


def _resolve_fused_qk_transform(
    norm: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> QKPrepInputs | None:
    """Build a fused Piper Q/K transform when eligible, folding ``weight_offset`` once on host.

    Returns ``QKPrepInputs()`` (identity) when both ``norm`` and ``cos`` are absent, a populated
    ``QKPrepInputs`` when eligible for fused Piper preparation, and ``None`` when the caller must
    fall back to unfused FP32 ops (e.g. ``Norm.layer``, ``eps == 0``, or FP64 parameters).
    """
    if norm is None and cos is None:
        return QKPrepInputs()
    if not _can_fuse_qk_transform(norm, cos, sin):
        return None
    norm_weight: torch.Tensor | None = None
    norm_eps: float | None = None
    if norm is not None:
        norm_eps = float(norm._eps_value)
        if norm._weight is not None:
            w = resolve_neg_conj(norm._weight)
            offset = norm._weight_offset_value
            if offset is not None and offset != 0.0:
                norm_weight = (w.to(dtype=torch.float32) + offset).contiguous()
            else:
                norm_weight = w.contiguous()
    return QKPrepInputs(
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        cos=optional_contiguous(cos),
        sin=optional_contiguous(sin),
    )


def _clean_qkv_prepare_norm(spec: Norm | None) -> Norm | None:
    if spec is None or spec._weight is None:
        return spec
    w = resolve_neg_conj(spec._weight)
    raw_offset = spec._weight_offset
    if raw_offset is not None and (
        isinstance(raw_offset, torch.SymFloat)
        or (torch.compiler.is_compiling() and not isinstance(raw_offset, str))
    ):
        # Fold dynamic/symbolic weight_offset in FP32 so prepare_attention_qkv receives
        # weight_offset=None and never specializes a Python float guard under dynamic compile.
        folded = (w.to(dtype=torch.float32) + spec._weight_offset_value).contiguous()
        return Norm.rms(folded, eps=None if spec._eps is None else spec._eps_value)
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


def _canonical_bias(weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor | None:
    if bias is None:
        return None
    if isinstance(weight, QuantizedWeight):
        return optional_contiguous(bias)
    return bias if bias.dtype is weight.dtype else bias.to(dtype=weight.dtype)


def _projection_spec(
    weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    resolved = _canonical_bias(weight, bias)
    return weight if resolved is None else (weight, resolved)


def _project_siblings(
    source: torch.Tensor | PreparedActivation,
    specs: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    norm: Norm | None,
) -> tuple[torch.Tensor, ...]:
    if isinstance(source, PreparedActivation):
        if len(specs) == 1:
            weight, bias = specs[0]
            return (
                linear_dispatch.execute_validated_linear_prepared(
                    source, weight, _canonical_bias(weight, bias)
                ),
            )
        return linear_projections(source, [_projection_spec(w, b) for w, b in specs])
    proj_specs = [_projection_spec(w, b) for w, b in specs]
    if norm is not None and any(isinstance(w, QuantizedWeight) for w, _ in specs):
        source = _contiguous_for_convrot_norm(source)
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


def _format_gate(
    attn_gate: torch.Tensor | None,
    *,
    leading_shape: tuple[int | torch.SymInt, ...],
    q_heads: int,
    head_dim: int,
    batch_idx: int | None = None,
) -> torch.Tensor | None:
    if attn_gate is None:
        return None
    sliced = attn_gate if batch_idx is None else attn_gate[batch_idx]
    if attn_gate.ndim == 4:
        is_per_head = sliced.shape[-1] == 1
        raw = sliced.squeeze(-1) if is_per_head else sliced
        width = q_heads if is_per_head else q_heads * head_dim
    else:
        raw = sliced
        width = sliced.shape[-1]
    return resolve_neg_conj(raw).reshape(*leading_shape, width).contiguous()


def _project_output(
    attended: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    attn_gate: torch.Tensor | None,
) -> torch.Tensor:
    batch, seq_len, q_heads, head_dim = attended.shape
    merged = attended.reshape(batch, seq_len, q_heads * head_dim)
    gate_3d = _format_gate(
        attn_gate,
        leading_shape=(batch, seq_len),
        q_heads=q_heads,
        head_dim=head_dim,
    )
    (proj,) = linear_projections(
        merged,
        [_projection_spec(weight, bias)],
        input_gate=gate_3d,
        input_gate_type="sigmoid",
    )
    return proj


def _slice_streaming_source(
    source: torch.Tensor | PreparedActivation,
    norm: Norm | None,
    *,
    batch: int,
    seq_len: int,
    start: int,
    stop: int,
) -> tuple[torch.Tensor | PreparedActivation, Norm | None]:
    """Slice one ``[start:stop]`` sequence chunk from ``source`` and optional pre-``norm``."""
    if stop - start == seq_len:
        return source, norm
    if isinstance(source, PreparedActivation):
        return _slice_prepared_seq(source, start, stop), None
    chunk_in = source[:, start:stop].contiguous()
    chunk_norm = (
        None
        if norm is None
        else _slice_seq_norm(norm, batch=batch, seq_q=seq_len, start=start, stop=stop)
    )
    return chunk_in, chunk_norm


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


def _can_use_streaming(plan: ProjectedAttentionPlan) -> bool:
    if (
        plan.is_meta_or_fake
        or torch.compiler.is_compiling()
        or not is_static_int(plan.batch)
        or not is_static_int(plan.seq_q)
        or not is_static_int(plan.seq_kv)
        or not is_static_int(plan.in_features)
        or (plan.workspace_bytes is not None and not is_static_int(plan.workspace_bytes))
        or (plan.window_left is not None and not is_static_int(plan.window_left))
        or (plan.window_right is not None and not is_static_int(plan.window_right))
    ):
        return False
    sp = plan.sparse
    if sp.config is not None:
        if (
            not is_static_int(sp.key_blocks)
            or (sp.query_blocks is not None and not is_static_int(sp.query_blocks))
            or (sp.coarse_key_blocks is not None and not is_static_int(sp.coarse_key_blocks))
        ):
            return False
        coarse_blocks = resolve_coarse_key_blocks(plan)
        if coarse_blocks is not None and coarse_blocks < sp.key_blocks:
            return False
        return plan.seq_q >= _PIPER_TILE_ROWS
    return plan.batch * plan.seq_q > _SMALL_BATCH_UNCHUNKED_ROWS and plan.seq_kv > 0


def _resolve_chunk_rows(
    seq_len: int,
    per_row: int,
    workspace_bytes: int | torch.SymInt | None,
    *,
    alignment: int = _PIPER_TILE_ROWS,
) -> int:
    budget = DEFAULT_WORKSPACE_BYTES if workspace_bytes is None else workspace_bytes
    assert isinstance(budget, int)
    if seq_len <= _DEFAULT_QUERY_CHUNK_ROWS and seq_len * per_row <= budget:
        return seq_len
    raw_rows = max(_PIPER_TILE_ROWS, budget // max(1, per_row))
    eff_align = alignment if raw_rows >= alignment else _PIPER_TILE_ROWS
    cap = max(eff_align, (min(_DEFAULT_QUERY_CHUNK_ROWS, raw_rows) // eff_align) * eff_align)
    return balance_chunk_size(seq_len, cap, alignment=eff_align) if seq_len > cap else seq_len


def _source_row_bytes(
    batch: int, width: int, elem_bytes: int, quantized: bool, normed: bool
) -> int:
    return (batch * width if quantized else 0) + (
        batch * width * elem_bytes
        if normed and (is_unfused_linear_inputs() or not quantized)
        else 0
    )


def _plan_streaming_q_chunk_rows(
    plan: ProjectedAttentionPlan,
    *,
    pre_prepared_primary: bool,
    reuse_target_for_attention: bool,
) -> int:
    """Choose an aligned Q chunk length capped at ``_DEFAULT_QUERY_CHUNK_ROWS`` and budget."""
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_q, int)
    assert isinstance(plan.in_features, int)
    unfused = is_unfused_linear_inputs()
    batch, seq_q = plan.batch, plan.seq_q
    q_width, elem_bytes = plan.q_heads * plan.head_dim, plan.dtype.itemsize
    w, t, sp = plan.weights, plan.transform, plan.sparse
    is_sparse = sp.config is not None
    needs_unfused_q_copy = (t.q_norm is not None or t.cos is not None) and not (
        _can_fuse_qk_transform(t.q_norm, t.cos, t.sin)
    )

    attn_buf_bytes = 0 if reuse_target_for_attention else batch * q_width * elem_bytes
    attn_gate_bytes = 0 if w.attn_gate is None else batch * w.attn_gate.shape[0] * elem_bytes
    coarse_gate_bytes = 0 if sp.coarse_gate_weight is None else batch * q_width * elem_bytes
    primary_chunk_bytes = (
        0
        if pre_prepared_primary
        else _source_row_bytes(
            batch,
            plan.in_features,
            elem_bytes,
            isinstance(w.q, QuantizedWeight),
            plan.norm is not None,
        )
    )
    q_prep_bytes = (
        batch * q_width * max(elem_bytes * (2 if needs_unfused_q_copy else 1), elem_bytes + 1)
    )
    # attended_chunk is allocated only after Q prep frees BF16 Q/norm scratch, so it never
    # coexists with prep_peak; PyTorch's caching allocator reuses the freed Q block in O(1).
    prep_peak = attn_gate_bytes + coarse_gate_bytes + primary_chunk_bytes + q_prep_bytes
    attn_peak = attn_gate_bytes + coarse_gate_bytes + attn_buf_bytes + batch * q_width
    fuses_o_residual = (
        not unfused
        and plan.residual.residual is not None
        and is_convrot_int8(w.o)
        and can_use_fused_residual(
            leading_shape=(batch, seq_q),
            out_features=plan.out_features,
            residual=plan.residual.residual,
            residual_gate=plan.residual.gate,
            residual_gate_indices=plan.residual.gate_indices,
        )
    )
    o_prep_bytes = (
        batch * q_width * elem_bytes
        if unfused and (w.attn_gate is not None or plan.attn_gate is not None)
        else 0
    ) + (batch * q_width if isinstance(w.o, QuantizedWeight) else 0)
    o_peak = (
        attn_buf_bytes
        + attn_gate_bytes
        + o_prep_bytes
        + (
            batch * plan.out_features * elem_bytes
            if unfused or (plan.residual.residual is not None and not fuses_o_residual)
            else 0
        )
    )
    return _resolve_chunk_rows(
        seq_q,
        max(prep_peak, attn_peak, o_peak),
        plan.workspace_bytes,
        alignment=_PIPER_TILE_ROWS if is_sparse else 2 * _PIPER_TILE_ROWS,
    )


def _plan_streaming_kv_chunk_rows(
    plan: ProjectedAttentionPlan,
    *,
    kv_source: torch.Tensor | PreparedActivation,
    kv_norm: Norm | None,
) -> int:
    """Choose a K64-aligned KV chunk length capped at ``_DEFAULT_QUERY_CHUNK_ROWS`` and budget."""
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_kv, int)
    batch, seq_kv = plan.batch, plan.seq_kv
    kv_width, elem_bytes = plan.kv_heads * plan.head_dim, plan.dtype.itemsize
    w, t = plan.weights, plan.transform
    kv_in = int(
        kv_source.in_features if isinstance(kv_source, PreparedActivation) else kv_source.shape[-1]
    )
    needs_unfused_k_copy = (t.k_norm is not None or t.k_cos is not None) and not (
        _can_fuse_qk_transform(t.k_norm, t.k_cos, t.k_sin)
    )
    kv_src_bytes = (
        0
        if isinstance(kv_source, PreparedActivation)
        else _source_row_bytes(
            batch,
            kv_in,
            elem_bytes,
            isinstance(w.k, QuantizedWeight) or isinstance(w.v, QuantizedWeight),
            kv_norm is not None,
        )
    )
    per_row = kv_src_bytes + batch * kv_width * elem_bytes * (2 if needs_unfused_k_copy else 1)
    return _resolve_chunk_rows(seq_kv, per_row, plan.workspace_bytes)


def _prepare_streaming_primary(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
    *,
    reuse_target_for_attention: bool,
) -> tuple[int, torch.Tensor | PreparedActivation, Norm | None]:
    """Plan Q chunk size and prepare shared primary input (ConvRot INT8 or single-chunk norm)."""
    assert isinstance(plan.seq_q, int)
    unfused = is_unfused_linear_inputs()
    w, sp = plan.weights, plan.sparse
    shared_self_weights: list[torch.Tensor] = [w.q, w.k, w.v]
    if w.attn_gate is not None:
        shared_self_weights.append(w.attn_gate)
    if sp.coarse_gate_weight is not None:
        shared_self_weights.append(sp.coarse_gate_weight)
    can_pre_prepare_primary = (
        not unfused
        and plan.kv_is_primary
        and not isinstance(input, PreparedActivation)
        and _all_share_convrot_prep(shared_self_weights)
    )
    chunk_q = _plan_streaming_q_chunk_rows(
        plan,
        pre_prepared_primary=(isinstance(input, PreparedActivation) or can_pre_prepare_primary),
        reuse_target_for_attention=reuse_target_for_attention,
    )

    if isinstance(input, PreparedActivation):
        return chunk_q, input, None
    if can_pre_prepare_primary:
        prep_in = _contiguous_for_convrot_norm(input) if plan.norm is not None else input
        return chunk_q, prepare_input(prep_in, w.q, norm=plan.norm), None
    if plan.kv_is_primary and plan.norm is not None and chunk_q == plan.seq_q:
        norm_weight = (
            w.q
            if unfused
            else next(
                (wt for wt in shared_self_weights if not isinstance(wt, QuantizedWeight)), None
            )
        )
        if norm_weight is not None:
            normed = prepare_input(
                _contiguous_for_convrot_norm(input), norm_weight, norm=plan.norm
            ).data
            return chunk_q, normed, None
    return chunk_q, input, plan.norm


def _apply_or_slice_qk_transform(
    chunk: torch.Tensor,
    transform: QKPrepInputs | None,
    *,
    norm: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    start: int,
    stop: int,
    seq_len: int,
) -> tuple[torch.Tensor, QKPrepInputs | None]:
    """Slice a fused ``QKPrepInputs`` for ``[start:stop]``, or apply unfused norm/RoPE fallback."""
    if transform is None:
        return (
            _apply_qk_norm_rope(
                chunk,
                norm=norm,
                cos=None if cos is None else cos[start:stop],
                sin=None if sin is None else sin[start:stop],
            ),
            None,
        )
    if transform.cos is not None and (start != 0 or stop != seq_len):
        assert transform.sin is not None
        return chunk, replace(
            transform,
            cos=transform.cos[start:stop],
            sin=transform.sin[start:stop],
        )
    return chunk, transform


def _prepare_streaming_kv_context(
    kv_source: torch.Tensor | PreparedActivation,
    kv_norm: Norm | None,
    plan: ProjectedAttentionPlan,
    *,
    backend: SparsePiperBackend,
    coarse_key_blocks: int | None,
    need_summaries: bool,
) -> piper_dispatch.PreparedQuantizedSparsePiperContext:
    """Stream K in chunks -> Piper INT8 (+ optional summaries), then V in chunks -> Piper INT8."""
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_kv, int)
    batch, seq_kv = plan.batch, plan.seq_kv
    w, t, sp = plan.weights, plan.transform, plan.sparse
    is_sparse = sp.config is not None
    mean_pool = sp.config is not None and sp.config._routing_mode == MEAN_ROUTING
    summary_key_blocks = 0
    if is_sparse and need_summaries:
        assert isinstance(sp.key_blocks, int)
        summary_key_blocks = sp.key_blocks if coarse_key_blocks is None else coarse_key_blocks

    def _project_kv_chunk(
        start: int, stop: int, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        chunk_in, chunk_norm = _slice_streaming_source(
            kv_source, kv_norm, batch=batch, seq_len=seq_kv, start=start, stop=stop
        )
        (proj,) = _project_siblings(chunk_in, [(weight, bias)], norm=chunk_norm)
        return proj.view(batch, stop - start, plan.kv_heads, plan.head_dim)

    chunk_kv = _plan_streaming_kv_chunk_rows(plan, kv_source=kv_source, kv_norm=kv_norm)
    k_transform = _resolve_fused_qk_transform(t.k_norm, t.k_cos, t.k_sin)
    prepared_k = piper_dispatch.allocate_key_operands(
        batch=batch,
        kv_heads=plan.kv_heads,
        logical_sequence_length=seq_kv,
        head_dim=plan.head_dim,
        device=plan.device,
        sparse_key_blocks=summary_key_blocks,
        block_lengths=sp.block_lengths,
        emit_summaries=need_summaries,
        mean_pool_summary=mean_pool,
    )
    for kv_start in range(0, seq_kv, chunk_kv):
        kv_end = min(kv_start + chunk_kv, seq_kv)
        k_chunk, chunk_k_transform = _apply_or_slice_qk_transform(
            _project_kv_chunk(kv_start, kv_end, w.k, w.k_bias),
            k_transform,
            norm=t.k_norm,
            cos=t.k_cos,
            sin=t.k_sin,
            start=kv_start,
            stop=kv_end,
            seq_len=seq_kv,
        )
        backend.prepare_key(
            k_chunk.transpose(1, 2),
            sparse_key_blocks=summary_key_blocks,
            block_lengths=sp.block_lengths,
            emit_summaries=need_summaries,
            mean_pool_summary=mean_pool,
            out=prepared_k,
            global_block_offset=kv_start // _PIPER_TILE_ROWS,
            transform=chunk_k_transform,
        )
        del k_chunk

    prepared_v = piper_dispatch.allocate_value_operands(
        batch=batch,
        kv_heads=plan.kv_heads,
        logical_sequence_length=seq_kv,
        head_dim=plan.head_dim,
        device=plan.device,
        block_lengths=sp.block_lengths,
    )
    for kv_start in range(0, seq_kv, chunk_kv):
        kv_end = min(kv_start + chunk_kv, seq_kv)
        v_chunk = _project_kv_chunk(kv_start, kv_end, w.v, w.v_bias)
        backend.prepare_value(
            v_chunk.transpose(1, 2),
            block_lengths=sp.block_lengths,
            out=prepared_v,
            global_block_offset=kv_start // _PIPER_TILE_ROWS,
        )
        del v_chunk

    if not is_sparse:
        return piper_dispatch.build_dense_context(
            prepared_k,
            prepared_v,
            num_query_heads=plan.q_heads,
            backend=backend,
            validate=False,
        )
    assert sp.config is not None
    assert isinstance(sp.key_blocks, int)
    return piper_dispatch.prepare_quantized_sparse_piper_context(
        prepared_k.key,
        prepared_k.key_scale,
        prepared_k.key_center,
        prepared_k.key_center_scale,
        prepared_k.key_summary,
        prepared_k.key_aux,
        prepared_v.value,
        prepared_v.value_scale_multiplier,
        prepared_v.value_mean,
        sp.config._ratio_profile,
        sp.key_blocks,
        seq_kv,
        sp.config._routing_mode,
        sp.block_lengths,
        sp.coarse_scale,
        coarse_key_blocks,
        sp.query_blocks,
        num_query_heads=plan.q_heads,
        force_block_indices=sp.force_block_indices,
        force_block_counts=sp.force_block_counts,
        backend=backend,
        validate=False,
    )


def _project_streaming_q_chunk(
    q_source: torch.Tensor | PreparedActivation,
    q_norm: Norm | None,
    plan: ProjectedAttentionPlan,
    *,
    q_start: int,
    q_end: int,
    q_specs: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Project one query chunk (and optional projected attn/coarse gates) from ``q_source``."""
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_q, int)
    chunk_rows = q_end - q_start
    q_in_chunk, chunk_norm = _slice_streaming_source(
        q_source, q_norm, batch=plan.batch, seq_len=plan.seq_q, start=q_start, stop=q_end
    )
    projs = iter(_project_siblings(q_in_chunk, q_specs, norm=chunk_norm))
    q_proj_chunk = next(projs)
    if plan.weights.attn_gate is not None:
        chunk_attn_gate: torch.Tensor | None = next(projs)
    else:
        chunk_attn_gate = None if plan.attn_gate is None else plan.attn_gate[:, q_start:q_end]
    sp = plan.sparse
    if sp.coarse_gate_weight is not None:
        chunk_coarse_gate: torch.Tensor | None = next(projs).view(
            plan.batch, chunk_rows, plan.q_heads, plan.head_dim
        )
    elif sp.coarse_gate is not None:
        raw_cg = resolve_neg_conj(sp.coarse_gate[:, q_start:q_end])
        chunk_coarse_gate = raw_cg if raw_cg.stride(-1) == 1 else raw_cg.contiguous()
    else:
        chunk_coarse_gate = None
    return q_proj_chunk, chunk_attn_gate, chunk_coarse_gate


def _build_chunk_fused_residuals(
    slices: Sequence[tuple[int | None, torch.Tensor, torch.Tensor]],
    plan: ProjectedAttentionPlan,
    chunk_rows: int,
    gate: torch.Tensor | None,
    idx: torch.Tensor | None,
) -> list[ResidualAdd] | None:
    """Build per-slice ``ResidualAdd`` descriptors when eligible, or return ``None``."""
    if gate is not None and gate.dtype is not plan.dtype:
        return None
    assert isinstance(plan.batch, int)
    clean_gate = None if gate is None else resolve_neg_conj(gate)
    idx_2d = None if idx is None else idx.view(plan.batch, chunk_rows)
    fused_adds: list[ResidualAdd] = []
    for b, merged_2d, target_view in slices:
        s_idx = idx if (b is None or idx_2d is None) else idx_2d[b]
        s_gate = (
            clean_gate[0 if clean_gate.shape[0] == 1 else b]
            if (b is not None and clean_gate is not None and idx is None and clean_gate.ndim == 3)
            else clean_gate
        )
        fused = build_fused_residual(
            target=target_view,
            leading_shape=tuple(target_view.shape[:-1]),
            rows=merged_2d.shape[0],
            out_features=plan.out_features,
            residual_gate=s_gate,
            residual_gate_indices=s_idx,
            python_indexing=plan.residual.python_indexing,
        )
        if fused is None:
            return None
        fused_adds.append(fused)
    return fused_adds


def _finalize_streaming_chunk(
    attended_chunk: torch.Tensor,
    target_slice: torch.Tensor,
    plan: ProjectedAttentionPlan,
    *,
    q_start: int,
    q_end: int,
    chunk_gate: torch.Tensor | None,
) -> None:
    """Project one attention chunk directly into ``target_slice`` (with optional fused residual)."""
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_q, int)
    batch, chunk_rows, q_heads, head_dim = attended_chunk.shape
    q_width, out_features = q_heads * head_dim, target_slice.shape[-1]
    w, res = plan.weights, plan.residual
    chunk_res, chunk_res_gate, chunk_res_idx = _slice_seq_residual(
        plan, batch=plan.batch, seq_q=plan.seq_q, start=q_start, stop=q_end
    )

    def _finalize_unfused() -> None:
        proj_chunk = _project_output(attended_chunk, w.o, w.o_bias, attn_gate=chunk_gate)
        apply_optional_residual(
            proj_chunk,
            residual=chunk_res,
            residual_gate=chunk_res_gate,
            residual_gate_indices=chunk_res_idx,
            python_indexing=res.python_indexing,
            out=target_slice,
        )

    if is_unfused_linear_inputs():
        _finalize_unfused()
        return

    canonical_bias = _canonical_bias(w.o, w.o_bias)

    # Split per-batch when target_slice is non-contiguous (batch > 1, chunk_rows < seq_q) or when
    # a (1, seq_q, out_features) residual gate broadcasts across batch > 1.
    needs_per_batch_gate = (
        res.residual is not None
        and batch > 1
        and res.gate is not None
        and res.gate_indices is None
        and res.gate.ndim == 3
        and res.gate.shape[0] == 1
        and res.gate.shape[1] != 1
    )
    single_flat = (
        target_slice.is_contiguous() and attended_chunk.is_contiguous() and not needs_per_batch_gate
    )
    slices: Sequence[tuple[int | None, torch.Tensor, torch.Tensor]] = (
        ((None, attended_chunk.view(batch * chunk_rows, q_width), target_slice),)
        if single_flat
        else tuple(
            (b, attended_chunk[b].view(chunk_rows, q_width), target_slice[b]) for b in range(batch)
        )
    )

    fused_adds: Sequence[ResidualAdd | None] | None
    if chunk_res is None:
        fused_adds = (None,) * len(slices)
    else:
        fused_adds = _build_chunk_fused_residuals(
            slices, plan, chunk_rows, chunk_res_gate, chunk_res_idx
        )
        if fused_adds is None:
            _finalize_unfused()
            return

    for (batch_idx, merged_2d, target_view), fused in zip(slices, fused_adds, strict=True):
        if fused is not None:
            assert chunk_res is not None
            res_view = chunk_res if batch_idx is None else chunk_res[batch_idx]
            if not is_aligned_inplace_pair(target_view, res_view):
                target_view.copy_(res_view)
        rows = merged_2d.shape[0]
        gate_2d = _format_gate(
            chunk_gate,
            leading_shape=(rows,),
            q_heads=q_heads,
            head_dim=head_dim,
            batch_idx=batch_idx,
        )
        prepared_o = prepare_input(merged_2d, w.o, input_gate=gate_2d, input_gate_type="sigmoid")
        linear_dispatch.execute_validated_linear_prepared(
            prepared_o,
            w.o,
            canonical_bias,
            out=None if fused is not None else target_view.view(rows, out_features),
            residual_add=fused,
        )


def _prepare_streaming_query_chunk(
    q_proj_chunk: torch.Tensor,
    plan: ProjectedAttentionPlan,
    *,
    q_start: int,
    q_end: int,
    q_transform: QKPrepInputs | None,
    backend: SparsePiperBackend,
    need_summaries: bool,
) -> piper_dispatch.PreparedQueryOperands:
    """Apply optional Q-norm/RoPE (fused or fallback), summarize if sparse, and quantize Q."""
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_q, int)
    t, sp = plan.transform, plan.sparse
    chunk_rows = q_end - q_start
    block_offset = q_start // _PIPER_TILE_ROWS
    q_bshd = q_proj_chunk.view(plan.batch, chunk_rows, plan.q_heads, plan.head_dim)
    q_bshd, chunk_transform = _apply_or_slice_qk_transform(
        q_bshd,
        q_transform,
        norm=t.q_norm,
        cos=t.cos,
        sin=t.sin,
        start=q_start,
        stop=q_end,
        seq_len=plan.seq_q,
    )
    mean_pool = sp.config is not None and sp.config._routing_mode == MEAN_ROUTING
    return backend.prepare_query(
        q_bshd.transpose(1, 2),
        plan.eff_scale,
        global_block_offset=block_offset,
        block_lengths=sp.block_lengths,
        emit_summaries=need_summaries,
        mean_pool_summary=mean_pool,
        transform=chunk_transform,
    )


def _launch_streaming_attention_chunk(
    context: piper_dispatch.PreparedQuantizedSparsePiperContext,
    prepared_q: piper_dispatch.PreparedQueryOperands,
    attended_chunk: torch.Tensor,
    plan: ProjectedAttentionPlan,
    *,
    backend: SparsePiperBackend,
    q_start: int,
    dense_launch: piper_dispatch.DenseLaunchInputs | None,
    chunk_coarse_gate: torch.Tensor | None,
) -> None:
    """Route (if sparse) and launch Piper attention for one streaming query chunk."""
    if plan.sparse.config is not None:
        local_attention, coarse_output = piper_dispatch.prepare_quantized_sparse_piper_query(
            context,
            prepared_q.data,
            prepared_q.scale,
            prepared_q.query_summary,
            global_block_offset=q_start // _PIPER_TILE_ROWS,
            validate=False,
        )
        piper_dispatch.launch_quantized_sparse_piper_attention(
            local_attention,
            attended_chunk.transpose(1, 2),
            coarse_output=coarse_output,
            coarse_gate=chunk_coarse_gate,
            sinks=plan.sinks,
        )
        return
    backend.launch_attention(
        context.kernel_context,
        prepared_q,
        attended_chunk.transpose(1, 2),
        sinks=plan.sinks,
        dense=dense_launch,
    )


def _run_streaming(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
    *,
    backend: SparsePiperBackend,
) -> torch.Tensor:
    """Stream K -> Piper INT8, V -> Piper INT8, then chunked Q -> attention -> O into target."""
    assert isinstance(plan.batch, int)
    assert isinstance(plan.seq_q, int)
    assert isinstance(plan.seq_kv, int)
    batch, seq_q, seq_kv = plan.batch, plan.seq_q, plan.seq_kv
    q_width = plan.q_heads * plan.head_dim
    w, t, sp, res = plan.weights, plan.transform, plan.sparse, plan.residual
    is_sparse = sp.config is not None
    coarse_key_blocks = resolve_coarse_key_blocks(plan) if is_sparse else None
    need_summaries = sp.config is not None and (
        coarse_key_blocks is not None or not sp.config._ratio_profile.is_zero
    )

    direct_out = res.out is not None and res.out.is_contiguous() and not res.out_aliases_operand
    reuse_target_for_attention = (
        not is_unfused_linear_inputs()
        and res.residual is None
        and plan.out_features >= q_width
        and isinstance(w.o, QuantizedWeight)
    )
    chunk_q, q_source, q_norm = _prepare_streaming_primary(
        input,
        plan,
        reuse_target_for_attention=reuse_target_for_attention,
    )
    kv_source = q_source if plan.kv_is_primary else plan.kv_source
    kv_norm = q_norm if plan.kv_is_primary else None
    context = _prepare_streaming_kv_context(
        kv_source,
        kv_norm,
        plan,
        backend=backend,
        coarse_key_blocks=coarse_key_blocks,
        need_summaries=need_summaries,
    )
    del kv_source

    target: torch.Tensor | None = res.out if direct_out else None
    q_specs: list[tuple[torch.Tensor, torch.Tensor | None]] = [(w.q, w.q_bias)]
    if w.attn_gate is not None:
        q_specs.append((w.attn_gate, w.attn_gate_bias))
    if sp.coarse_gate_weight is not None:
        q_specs.append((sp.coarse_gate_weight, sp.coarse_gate_bias))
    dense_launch = (
        None
        if is_sparse
        else piper_dispatch.resolve_dense_launch_inputs(
            query_end=seq_q,
            key_length=seq_kv,
            is_causal=plan.is_causal,
            window_left=plan.window_left,
            window_right=plan.window_right,
        )
    )
    q_transform = _resolve_fused_qk_transform(t.q_norm, t.cos, t.sin)

    for q_start in range(0, seq_q, chunk_q):
        q_end = min(q_start + chunk_q, seq_q)
        chunk_rows = q_end - q_start
        q_proj_chunk, chunk_gate, chunk_coarse_gate = _project_streaming_q_chunk(
            q_source, q_norm, plan, q_start=q_start, q_end=q_end, q_specs=q_specs
        )
        if q_end == seq_q and q_source is not input:
            q_source = input
        prepared_q = _prepare_streaming_query_chunk(
            q_proj_chunk,
            plan,
            q_start=q_start,
            q_end=q_end,
            q_transform=q_transform,
            backend=backend,
            need_summaries=need_summaries,
        )
        del q_proj_chunk

        if target is None:
            target = torch.empty(
                (batch, seq_q, plan.out_features), device=plan.device, dtype=plan.dtype
            )
        target_slice = target[:, q_start:q_end]
        if reuse_target_for_attention:
            storage = target_slice.view(batch, chunk_rows * plan.out_features)
            attended_chunk = storage[:, : chunk_rows * q_width].view(
                batch, chunk_rows, plan.q_heads, plan.head_dim
            )
        else:
            attended_chunk = torch.empty(
                (batch, chunk_rows, plan.q_heads, plan.head_dim),
                device=plan.device,
                dtype=plan.dtype,
            )
        _launch_streaming_attention_chunk(
            context,
            prepared_q,
            attended_chunk,
            plan,
            backend=backend,
            q_start=q_start,
            dense_launch=dense_launch,
            chunk_coarse_gate=chunk_coarse_gate,
        )
        del prepared_q, chunk_coarse_gate
        _finalize_streaming_chunk(
            attended_chunk,
            target_slice,
            plan,
            q_start=q_start,
            q_end=q_end,
            chunk_gate=chunk_gate,
        )
        del attended_chunk, chunk_gate

    assert target is not None
    if res.out is not None and target is not res.out:
        res.out.copy_(target)
        return res.out
    return target


def _run_unchunked(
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

    q_raw = q_proj.view(plan.batch, plan.seq_q, plan.q_heads, plan.head_dim)
    k_raw = k_proj.view(plan.batch, plan.seq_kv, plan.kv_heads, plan.head_dim)
    v = v_proj.view(plan.batch, plan.seq_kv, plan.kv_heads, plan.head_dim)
    q, k = _prepare_joint_qk(q_raw, k_raw, plan)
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


def dispatch_projected_attention(
    input: torch.Tensor | PreparedActivation,  # noqa: A002
    plan: ProjectedAttentionPlan,
) -> torch.Tensor:
    """Execute a validated plan across unquantized and quantized weights on supported GPUs."""
    ref_tensor = input.data if isinstance(input, PreparedActivation) else input
    if not plan.is_meta_or_fake:
        target = AcceleratorTarget.from_device(ref_tensor.device)
        if not piper_dispatch.supports_target(target):
            raise ValueError(
                "projected_attention requires a supported NVIDIA SM8x/SM12x or AMD RDNA4 GPU, "
                f"got {ref_tensor.device}"
            )
    with autocast_disabled(plan.device):
        if _can_use_streaming(plan):
            backend = piper_dispatch.select_attention_backend(ref_tensor)
            if backend is not None:
                return _run_streaming(input, plan, backend=backend)
        return _run_unchunked(input, plan)


__all__ = ["dispatch_projected_attention"]
