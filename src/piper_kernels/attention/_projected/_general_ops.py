"""Leaf general-path projection, QK-prepare, and dense attention primitives."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.nn import functional

from piper_kernels._input_activations import PreparedActivation
from piper_kernels._norm import (
    apply_grouped_norm,
    apply_grouped_norm_reference,
    collapse_2d_row_stride,
)
from piper_kernels._norm.reference import apply_core_norm
from piper_kernels._norm.validation import Norm
from piper_kernels._triton.runtime import supports_device
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import autocast_disabled
from piper_kernels.attention._piper import piper_attention
from piper_kernels.attention._qkv_prepare import prepare_attention_qkv
from piper_kernels.attention._qkv_prepare.contracts import MAX_HEAD_DIM as _QKV_PREP_MAX_HEAD_DIM
from piper_kernels.attention._validation import apply_attention_gate, fold_attention_sink
from piper_kernels.ops._linear.ops import linear, linear_projections
from piper_kernels.ops._linear.validation import same_tensor_storage
from piper_kernels.weights._dispatch import QuantizedWeight

from ._specs import QUANTIZED_PARAM_DTYPES, resolve_neg_conj
from .validation import (
    ACTIVATION_DTYPES,
    ProjectedAttentionPlan,
    is_convrot_int8,
    is_convrot_trellis,
)


def can_run_triton_on_device(tensor: torch.Tensor, *, is_meta_or_fake: bool) -> bool:
    """Return whether Triton GPU kernels can run (or trace) on ``tensor.device``."""
    if tensor.device.type == "meta":
        return True
    if tensor.device.type != "cuda":
        return False
    if is_meta_or_fake:
        return True
    target = AcceleratorTarget.from_device(tensor.device)
    if not target.is_supported:
        return False
    return True if torch.compiler.is_compiling() else supports_device(tensor.device)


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


def _can_use_qkv_prepare_side(
    *,
    dtype: torch.dtype,
    head_dim: int,
    norm: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> bool:
    if dtype not in QUANTIZED_PARAM_DTYPES or head_dim < 2 or head_dim > _QKV_PREP_MAX_HEAD_DIM:
        return False
    if norm is not None and (
        norm.name != "rms"
        or (norm._weight is not None and norm._weight.dtype not in QUANTIZED_PARAM_DTYPES)
    ):
        return False
    if cos is not None:
        assert sin is not None
        if cos.dtype not in QUANTIZED_PARAM_DTYPES or sin.dtype not in QUANTIZED_PARAM_DTYPES:
            return False
    return True


def _clean_qkv_prepare_norm(spec: Norm | None) -> Norm | None:
    if spec is None or spec._weight is None:
        return spec
    w = resolve_neg_conj(spec._weight)
    if w is spec._weight and w.stride(0) == 1:
        return spec
    # Preserve encoded compile floats on spec without re-running Norm.rms validation under compile.
    return spec._copy_slots(weight=w if w.stride(0) == 1 else w.contiguous(), bias=spec._bias)


def _clean_qkv_prepare_rope(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    resolved = resolve_neg_conj(tensor)
    return resolved if resolved.is_contiguous() else resolved.contiguous()


def prepare_single_qk(
    tensor: torch.Tensor,
    *,
    is_query: bool,
    norm: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    qkv_prepare_ok: bool,
) -> torch.Tensor:
    """Apply optional per-head Q/K norm and split-half RoPE to a single Q or K stream."""
    if norm is None and cos is None:
        return tensor
    if qkv_prepare_ok and _can_use_qkv_prepare_side(
        dtype=tensor.dtype,
        head_dim=tensor.shape[-1],
        norm=norm,
        cos=cos,
        sin=sin,
    ):
        clean_norm = _clean_qkv_prepare_norm(norm)
        clean_cos = _clean_qkv_prepare_rope(cos)
        clean_sin = _clean_qkv_prepare_rope(sin)
        if is_query:
            return prepare_attention_qkv(
                tensor,
                None,
                cos=clean_cos,
                sin=clean_sin,
                q_norm=clean_norm,
            )
        return prepare_attention_qkv(
            None,
            tensor,
            cos=clean_cos,
            sin=clean_sin,
            k_norm=clean_norm,
            return_k=True,
        )
    return _apply_qk_norm_rope(tensor, norm=norm, cos=cos, sin=sin)


def prepare_joint_qk(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    plan: ProjectedAttentionPlan,
    *,
    qkv_prepare_ok: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply optional Q/K norm and RoPE jointly in one fused launch when eligible."""
    t = plan.transform
    q_needs = t.q_norm is not None or t.cos is not None
    k_needs = t.k_norm is not None or t.k_cos is not None
    if not q_needs and not k_needs:
        return q_raw, k_raw
    if (
        qkv_prepare_ok
        and q_needs
        and k_needs
        and (
            plan.kv_is_primary or (not torch.compiler.is_compiling() and plan.seq_q == plan.seq_kv)
        )
        and t.k_cos is t.cos
        and t.k_sin is t.sin
        and _can_use_qkv_prepare_side(
            dtype=q_raw.dtype, head_dim=plan.head_dim, norm=t.q_norm, cos=t.cos, sin=t.sin
        )
        and _can_use_qkv_prepare_side(
            dtype=k_raw.dtype, head_dim=plan.head_dim, norm=t.k_norm, cos=t.k_cos, sin=t.k_sin
        )
    ):
        return prepare_attention_qkv(
            q_raw,
            k_raw,
            cos=_clean_qkv_prepare_rope(t.cos),
            sin=_clean_qkv_prepare_rope(t.sin),
            q_norm=_clean_qkv_prepare_norm(t.q_norm),
            k_norm=_clean_qkv_prepare_norm(t.k_norm),
            return_k=True,
        )
    q = prepare_single_qk(
        q_raw, is_query=True, norm=t.q_norm, cos=t.cos, sin=t.sin, qkv_prepare_ok=qkv_prepare_ok
    )
    k = prepare_single_qk(
        k_raw,
        is_query=False,
        norm=t.k_norm,
        cos=t.k_cos,
        sin=t.k_sin,
        qkv_prepare_ok=qkv_prepare_ok,
    )
    return q, k


def _call_pytorch_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    enable_gqa: bool,
    scale: float,
    is_causal: bool,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    # Branch to pass a concrete Python bool: C++ SDPA rejects Dynamo SymBool for enable_gqa.
    if enable_gqa:
        return functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=True,
        )
    return functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attn_mask,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=False,
    )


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
        return _call_pytorch_sdpa(
            query, key, value, enable_gqa=enable_gqa, scale=scale, is_causal=is_causal
        )
    seq_q, seq_kv = query.shape[2], key.shape[2]
    eff_right = 0 if is_causal else window_right
    # Right-bounded-only non-sink chunks (including shifted causal Q-chunks where window_right >= 0)
    # always attend to at least k_pos=0, so every row is non-empty and PyTorch's fused SDPA runs
    # directly with a 1-byte (seq_q, seq_kv) bool mask (or no mask when window_right >= seq_kv - 1)
    # instead of materializing O(B * H * seq_q * seq_kv) FP32 scores + probs.
    if window_left is None and sinks is None and eff_right is not None and eff_right >= 0:
        if bool(statically_known_true(eff_right >= seq_kv - 1)):
            return _call_pytorch_sdpa(
                query, key, value, enable_gqa=enable_gqa, scale=scale, is_causal=False
            )
        q_pos = torch.arange(seq_q, device=query.device)[:, None]
        k_pos = torch.arange(seq_kv, device=query.device)[None, :]
        return _call_pytorch_sdpa(
            query,
            key,
            value,
            enable_gqa=enable_gqa,
            scale=scale,
            is_causal=False,
            attn_mask=(k_pos <= q_pos + eff_right),
        )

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
        mask = torch.ones((seq_q, seq_kv), device=query.device, dtype=torch.bool)
        if window_left is not None:
            mask = mask & (k_pos >= q_pos - window_left)
        if eff_right is not None:
            mask = mask & (k_pos <= q_pos + eff_right)
        scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
        all_masked = ~mask.any(dim=-1, keepdim=True)[None, None, :, :]
        safe_scores = scores.masked_fill(all_masked, 0.0)
        probs = torch.softmax(safe_scores, dim=-1)
        probs = torch.where(all_masked, torch.zeros_like(probs), probs)
        out = torch.matmul(probs, v_exp.to(dtype=calc_dtype))
        if sinks is not None:
            lse = torch.where(
                all_masked.squeeze(-1),
                torch.full(scores.shape[:-1], float("-inf"), device=query.device, dtype=calc_dtype),
                torch.logsumexp(safe_scores, dim=-1),
            )
            out, _ = fold_attention_sink(out, lse, sinks[None, :, None])
        return out.to(dtype=query.dtype)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_exp.to(dtype=calc_dtype))
    if sinks is not None:
        out, _ = fold_attention_sink(out, torch.logsumexp(scores, dim=-1), sinks[None, :, None])
    return out.to(dtype=query.dtype)


def run_dense_attention_backend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    plan: ProjectedAttentionPlan,
    *,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
) -> torch.Tensor:
    """Dispatch dense attention over ``[B, S, H, D]`` to ``piper_attention`` or SDPA."""
    if plan.attention == "piper":
        return piper_attention(
            query,
            key,
            value,
            scale=plan.eff_scale,
            is_causal=is_causal,
            window_left=window_left,
            window_right=window_right,
            sinks=plan.sinks,
        )
    return _dense_sdpa(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        enable_gqa=bool(plan.q_heads != plan.kv_heads),
        scale=plan.eff_scale,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        sinks=plan.sinks,
    ).transpose(1, 2)


def _projection_spec(
    weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    return weight if bias is None else (weight, bias)


def _unquantized_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    cast_bias = (
        None if bias is None else (bias if bias.dtype is x.dtype else bias.to(dtype=x.dtype))
    )
    return functional.linear(x, weight, cast_bias)


def _linear_op(
    x: torch.Tensor | PreparedActivation,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    if not isinstance(weight, QuantizedWeight):
        unquantized_x = x.data if isinstance(x, PreparedActivation) else x
        return _unquantized_linear(unquantized_x, weight, bias)
    device = x.data.device if isinstance(x, PreparedActivation) else x.device
    with autocast_disabled(device):
        return linear(x, weight, bias)


def _apply_input_norm_general(
    x: torch.Tensor,
    spec: Norm | None,
    *,
    grouped_in_row: bool,
    requires_grad: bool,
    is_meta_or_fake: bool,
) -> torch.Tensor:
    if spec is None:
        return x
    if (
        x.device.type == "cuda"
        and not requires_grad
        and can_run_triton_on_device(x, is_meta_or_fake=is_meta_or_fake)
    ):
        return apply_grouped_norm(
            x,
            spec,
            grouped_in_row=grouped_in_row,
            requires_grad=False,
        )
    return apply_grouped_norm_reference(x, spec, grouped_in_row=grouped_in_row)


def project_siblings(
    source: torch.Tensor | PreparedActivation,
    specs: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    norm: Norm | None,
    grouped_in_row: bool,
    requires_grad: bool,
    is_meta_or_fake: bool,
) -> tuple[torch.Tensor, ...]:
    """Project sibling linear outputs sharing one optional pre-attention ``norm`` or prep."""
    if not specs:
        return ()
    any_quantized = any(isinstance(w, QuantizedWeight) for w, _ in specs)
    if any_quantized:
        proj_specs = [_projection_spec(w, b) for w, b in specs]
        device = source.data.device if isinstance(source, PreparedActivation) else source.device
        with autocast_disabled(device):
            if isinstance(source, PreparedActivation):
                return linear_projections(source, proj_specs)
            prep_in = contiguous_for_convrot_norm(source) if norm is not None else source
            return linear_projections(prep_in, proj_specs, norm=norm)
    raw = source.data if isinstance(source, PreparedActivation) else source
    effective = _apply_input_norm_general(
        raw,
        norm,
        grouped_in_row=grouped_in_row,
        requires_grad=requires_grad,
        is_meta_or_fake=is_meta_or_fake,
    )
    return tuple(_unquantized_linear(effective, w, b) for w, b in specs)


def _convrot_prep_key(weight: torch.Tensor) -> tuple[int, torch.Tensor | None] | None:
    if is_convrot_int8(weight):
        return (weight.group_size, weight.act_per_tensor_scale)
    if is_convrot_trellis(weight):
        return (weight.group_size, None)
    return None


def all_share_convrot_prep(weights: Sequence[torch.Tensor]) -> bool:
    """Return whether all ``weights`` share one ConvRot INT8 activation-preparation contract."""
    if not weights:
        return False
    first = _convrot_prep_key(weights[0])
    if first is None:
        return False
    return all(
        (key := _convrot_prep_key(w)) is not None
        and key[0] == first[0]
        and same_tensor_storage(key[1], first[1])
        for w in weights[1:]
    )


def project_output(
    attended: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    attn_gate: torch.Tensor | None,
) -> torch.Tensor:
    """Apply optional sigmoid attention gate (fused into ConvRot prep on GPU) and ``o_proj``."""
    batch, seq_len, q_heads, head_dim = attended.shape
    width = q_heads * head_dim
    if (
        attn_gate is not None
        and isinstance(weight, QuantizedWeight)
        and attended.device.type in ("cuda", "meta")
        and attn_gate.dtype in QUANTIZED_PARAM_DTYPES
    ):
        merged = attended.reshape(batch, seq_len, width)
        if attn_gate.ndim == 4:
            gate_3d = (
                attn_gate.squeeze(-1)
                if attn_gate.shape[-1] == 1
                else attn_gate.reshape(batch, seq_len, width)
            )
        else:
            gate_3d = attn_gate
        if not gate_3d.is_contiguous():
            gate_3d = gate_3d.contiguous()
        with autocast_disabled(attended.device):
            (proj,) = linear_projections(
                merged,
                [_projection_spec(weight, bias)],
                input_gate=gate_3d,
                input_gate_type="sigmoid",
            )
        return proj
    if attn_gate is not None:
        gate_4d = (
            attn_gate
            if attn_gate.ndim == 4
            else attn_gate.view(batch, seq_len, q_heads, attn_gate.shape[-1] // q_heads)
        )
        attended = apply_attention_gate(attended, gate_4d)
    merged = attended.reshape(batch, seq_len, width)
    return _linear_op(merged, weight, bias)


__all__ = [
    "all_share_convrot_prep",
    "can_run_triton_on_device",
    "contiguous_for_convrot_norm",
    "prepare_joint_qk",
    "prepare_single_qk",
    "project_output",
    "project_siblings",
    "run_dense_attention_backend",
]
