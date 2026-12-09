"""Single-launch cross-accelerator Triton kernel for ``prepare_attention_qkv``.

Fuses strided Q/K/V unpacking, optional per-head FP32 RMSNorm (``norm_weight_offset + w``),
full or partial split-half RoPE (per-token or fused ``positions`` lookup), and optional
flat/ring or paged KV-cache scatter into one GPU launch across NVIDIA SM8x/SM12x (with
SM12x PDL) and AMD RDNA4 (``gfx1200``/``gfx1201``).
"""

# Triton JIT kernels use uppercase constexpr conventions and wide pointer signatures.
# ruff: noqa: N803, PLR0912, PLR0915
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import gdc_launch_dependents, gdc_wait
from piper_kernels._triton.runtime import device_context, device_sm_count
from piper_kernels._triton.targets import AcceleratorTarget

from .policy import next_power_of_2, select_schedule

_MAX_GRID_Y = 65535
_CACHED_TARGETS: dict[int, AcceleratorTarget] = {}


def _cached_target(device: torch.device) -> AcceleratorTarget:
    idx = int(device.index) if device.index is not None else torch.cuda.current_device()
    target = _CACHED_TARGETS.get(idx)
    if target is None:
        target = AcceleratorTarget.from_device(device)
        _CACHED_TARGETS[idx] = target
    return target


@triton.jit
def _as_i64(x):
    return tl.cast(x, tl.int64)


@triton.jit
def _as_f32(x):
    return tl.cast(x, tl.float32)


@triton.jit
def _resolve_cache_slot(
    slot_ptr,
    b_i64,
    s_i64,
    stride_slotb,
    stride_slots,
    total_cache_slots_i64,
    page_tokens_i64,
    PAGED: tl.constexpr,
):
    slot = tl.load(slot_ptr + b_i64 * stride_slotb + s_i64 * stride_slots).to(tl.int64)
    valid_slot = (slot >= 0) & (slot < total_cache_slots_i64)
    safe_slot = tl.where(valid_slot, slot, 0)
    if PAGED:
        return valid_slot, safe_slot // page_tokens_i64, safe_slot % page_tokens_i64
    return valid_slot, b_i64, safe_slot


@triton.jit
def _run_qk_head_tokens(
    src_ptr,
    norm_w_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    out_ptr,
    cache_ptr,
    slot_ptr,
    tok_base,
    total_tokens,
    seq_len,
    h_i64,
    out_heads_i64,
    head_dim,
    rope_dim,
    max_pos_i64,
    total_cache_slots_i64,
    page_tokens_i64,
    norm_eps,
    norm_weight_offset,
    tokens_per_cta,
    stride_src_b,
    stride_src_s,
    stride_src_h,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_pb,
    stride_ps,
    stride_c0,
    stride_c1,
    stride_c2,
    stride_slotb,
    stride_slots,
    HAS_NORM: tl.constexpr,
    HAS_PASS: tl.constexpr,
    USE_POSITIONS: tl.constexpr,
    WRITE_OUT: tl.constexpr,
    WRITE_CACHE: tl.constexpr,
    PAGED: tl.constexpr,
    HALF_ROPE_PAD: tl.constexpr,
    PASS_PAD: tl.constexpr,
    SINGLE_TOKEN: tl.constexpr,
):
    """Apply optional RMSNorm + split-half RoPE + optional scatter for one Q or K head."""
    head_dim_i64 = _as_i64(head_dim)
    inv_head_dim = 1.0 / _as_f32(head_dim)
    out_dtype = out_ptr.dtype.element_ty if WRITE_OUT else cache_ptr.dtype.element_ty

    half_rope = rope_dim // 2
    r_lo = tl.arange(0, HALF_ROPE_PAD)
    r_mask = r_lo < half_rope
    r_hi = half_rope + r_lo

    if HAS_PASS:
        pass_len = head_dim - rope_dim
        p_offs = tl.arange(0, PASS_PAD)
        p_mask = p_offs < pass_len
        p_d = rope_dim + p_offs

    if HAS_NORM:
        w_lo = (
            tl.load(norm_w_ptr + r_lo, mask=r_mask, other=0.0).to(tl.float32) + norm_weight_offset
        )
        w_hi = (
            tl.load(norm_w_ptr + r_hi, mask=r_mask, other=0.0).to(tl.float32) + norm_weight_offset
        )
        if HAS_PASS:
            w_pass = (
                tl.load(norm_w_ptr + p_d, mask=p_mask, other=0.0).to(tl.float32)
                + norm_weight_offset
            )

    n_iters = 1 if SINGLE_TOKEN else tl.minimum(tokens_per_cta, total_tokens - tok_base)
    for t in tl.range(0, n_iters, loop_unroll_factor=1):
        tok_idx = tok_base + t
        b_i64 = _as_i64(tok_idx // seq_len)
        s_i64 = _as_i64(tok_idx % seq_len)

        if WRITE_CACHE:
            valid_slot, c_idx0, c_idx1 = _resolve_cache_slot(
                slot_ptr,
                b_i64,
                s_i64,
                stride_slotb,
                stride_slots,
                total_cache_slots_i64,
                page_tokens_i64,
                PAGED=PAGED,
            )
        else:
            valid_slot = False
            c_idx0 = _as_i64(0)
            c_idx1 = _as_i64(0)

        need_work = True if WRITE_OUT else valid_slot
        if need_work:
            src_base = src_ptr + b_i64 * stride_src_b + s_i64 * stride_src_s + h_i64 * stride_src_h
            x_lo = tl.load(src_base + r_lo, mask=r_mask, other=0.0).to(tl.float32)
            x_hi = tl.load(src_base + r_hi, mask=r_mask, other=0.0).to(tl.float32)
            if HAS_PASS:
                x_pass = tl.load(src_base + p_d, mask=p_mask, other=0.0).to(tl.float32)

            if HAS_NORM:
                sq = tl.sum(x_lo * x_lo + x_hi * x_hi, axis=0)
                if HAS_PASS:
                    sq += tl.sum(x_pass * x_pass, axis=0)
                inv_rms = tl.rsqrt(sq * inv_head_dim + norm_eps)
                x_lo = (x_lo * inv_rms) * w_lo
                x_hi = (x_hi * inv_rms) * w_hi
                if HAS_PASS:
                    x_pass = (x_pass * inv_rms) * w_pass

            if USE_POSITIONS:
                pos = tl.load(pos_ptr + b_i64 * stride_pb + s_i64 * stride_ps).to(tl.int64)
                valid_pos = (pos >= 0) & (pos < max_pos_i64)
                safe_pos = tl.where(valid_pos, pos, 0)
                c_base = cos_ptr + safe_pos * stride_cs
                s_base = sin_ptr + safe_pos * stride_ss
                cs_mask = r_mask & valid_pos
            else:
                c_base = cos_ptr + b_i64 * stride_cb + s_i64 * stride_cs
                s_base = sin_ptr + b_i64 * stride_sb + s_i64 * stride_ss
                cs_mask = r_mask

            c_lo = tl.load(c_base + r_lo, mask=cs_mask, other=1.0).to(tl.float32)
            c_hi = tl.load(c_base + r_hi, mask=cs_mask, other=1.0).to(tl.float32)
            s_lo = tl.load(s_base + r_lo, mask=cs_mask, other=0.0).to(tl.float32)
            s_hi = tl.load(s_base + r_hi, mask=cs_mask, other=0.0).to(tl.float32)

            out_lo = (x_lo * c_lo - x_hi * s_lo).to(out_dtype)
            out_hi = (x_hi * c_hi + x_lo * s_hi).to(out_dtype)
            if HAS_PASS:
                out_pass = x_pass.to(out_dtype)

            if WRITE_OUT:
                out_base = out_ptr + (_as_i64(tok_idx) * out_heads_i64 + h_i64) * head_dim_i64
                tl.store(out_base + r_lo, out_lo, mask=r_mask)
                tl.store(out_base + r_hi, out_hi, mask=r_mask)
                if HAS_PASS:
                    tl.store(out_base + p_d, out_pass, mask=p_mask)

            if WRITE_CACHE:  # noqa: SIM102 - keep constexpr guard outer for Triton
                if valid_slot:
                    cache_base = (
                        cache_ptr + c_idx0 * stride_c0 + c_idx1 * stride_c1 + h_i64 * stride_c2
                    )
                    tl.store(cache_base + r_lo, out_lo, mask=r_mask)
                    tl.store(cache_base + r_hi, out_hi, mask=r_mask)
                    if HAS_PASS:
                        tl.store(cache_base + p_d, out_pass, mask=p_mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "total_tokens",
        "num_q_heads",
        "num_kv_heads",
        "max_pos",
        "total_cache_slots",
        "page_tokens",
        "norm_eps",
        "norm_weight_offset",
        "tokens_per_cta",
        "stride_pb",
        "stride_ps",
        "stride_slotb",
        "stride_slots",
    ]
)
def _prepare_attention_qkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    q_norm_ptr,
    k_norm_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    q_out_ptr,
    k_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    slot_ptr,
    seq_len,
    total_tokens,
    num_q_heads,
    num_kv_heads,
    head_dim,
    rope_dim,
    max_pos,
    total_cache_slots,
    page_tokens,
    norm_eps,
    norm_weight_offset,
    tokens_per_cta,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_cb,
    stride_cs,
    stride_sb,
    stride_ss,
    stride_pb,
    stride_ps,
    stride_kc0,
    stride_kc1,
    stride_kc2,
    stride_vc0,
    stride_vc1,
    stride_vc2,
    stride_slotb,
    stride_slots,
    HAS_QUERY: tl.constexpr,
    HAS_KEY: tl.constexpr,
    HAS_VALUE_CACHE: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    RETURN_K: tl.constexpr,
    HAS_Q_NORM: tl.constexpr,
    HAS_K_NORM: tl.constexpr,
    HAS_PASS: tl.constexpr,
    USE_POSITIONS: tl.constexpr,
    PAGED: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HALF_ROPE_PAD: tl.constexpr,
    PASS_PAD: tl.constexpr,
    SINGLE_TOKEN: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Single-launch QK-Norm + split-half RoPE + flat/paged KV-cache scatter kernel."""
    # Head-first (pid_0 = head, pid_1 = token) streams contiguous heads per token on [B, S, H, D].
    pid_h = tl.program_id(0)
    pid_tok = tl.program_id(1)
    tok_base = pid_tok if SINGLE_TOKEN else pid_tok * tokens_per_cta
    max_pos_i64 = _as_i64(max_pos)
    total_cache_slots_i64 = _as_i64(total_cache_slots)
    page_tokens_i64 = _as_i64(page_tokens)

    # Wait for any preceding PDL producer before issuing any global loads (including
    # norm weights, which are not required by the public contract to be static).
    gdc_wait(USE_PDL)
    gdc_launch_dependents(USE_PDL)

    if HAS_QUERY:  # noqa: SIM102 - keep constexpr guard outer for Triton
        if pid_h < num_q_heads:
            _run_qk_head_tokens(
                q_ptr,
                q_norm_ptr,
                cos_ptr,
                sin_ptr,
                pos_ptr,
                q_out_ptr,
                k_cache_ptr,
                slot_ptr,
                tok_base,
                total_tokens,
                seq_len,
                _as_i64(pid_h),
                _as_i64(num_q_heads),
                head_dim,
                rope_dim,
                max_pos_i64,
                total_cache_slots_i64,
                page_tokens_i64,
                norm_eps,
                norm_weight_offset,
                tokens_per_cta,
                stride_qb,
                stride_qs,
                stride_qh,
                stride_cb,
                stride_cs,
                stride_sb,
                stride_ss,
                stride_pb,
                stride_ps,
                stride_kc0,
                stride_kc1,
                stride_kc2,
                stride_slotb,
                stride_slots,
                HAS_NORM=HAS_Q_NORM,
                HAS_PASS=HAS_PASS,
                USE_POSITIONS=USE_POSITIONS,
                WRITE_OUT=True,
                WRITE_CACHE=False,
                PAGED=False,
                HALF_ROPE_PAD=HALF_ROPE_PAD,
                PASS_PAD=PASS_PAD,
                SINGLE_TOKEN=SINGLE_TOKEN,
            )
    if HAS_KEY:
        kv_pid_h = pid_h - num_q_heads if HAS_QUERY else pid_h
        in_kv = (pid_h >= num_q_heads) if HAS_QUERY else True
        if in_kv:
            if kv_pid_h < num_kv_heads:
                _run_qk_head_tokens(
                    k_ptr,
                    k_norm_ptr,
                    cos_ptr,
                    sin_ptr,
                    pos_ptr,
                    k_out_ptr,
                    k_cache_ptr,
                    slot_ptr,
                    tok_base,
                    total_tokens,
                    seq_len,
                    _as_i64(kv_pid_h),
                    _as_i64(num_kv_heads),
                    head_dim,
                    rope_dim,
                    max_pos_i64,
                    total_cache_slots_i64,
                    page_tokens_i64,
                    norm_eps,
                    norm_weight_offset,
                    tokens_per_cta,
                    stride_kb,
                    stride_ks,
                    stride_kh,
                    stride_cb,
                    stride_cs,
                    stride_sb,
                    stride_ss,
                    stride_pb,
                    stride_ps,
                    stride_kc0,
                    stride_kc1,
                    stride_kc2,
                    stride_slotb,
                    stride_slots,
                    HAS_NORM=HAS_K_NORM,
                    HAS_PASS=HAS_PASS,
                    USE_POSITIONS=USE_POSITIONS,
                    WRITE_OUT=RETURN_K,
                    WRITE_CACHE=HAS_CACHE,
                    PAGED=PAGED,
                    HALF_ROPE_PAD=HALF_ROPE_PAD,
                    PASS_PAD=PASS_PAD,
                    SINGLE_TOKEN=SINGLE_TOKEN,
                )
            elif HAS_VALUE_CACHE:
                kv_h = _as_i64(kv_pid_h - num_kv_heads)
                d_offs = tl.arange(0, BLOCK_D)
                d_mask = d_offs < head_dim

                n_iters = 1 if SINGLE_TOKEN else tl.minimum(tokens_per_cta, total_tokens - tok_base)
                for t in tl.range(0, n_iters, loop_unroll_factor=1):
                    tok_idx = tok_base + t
                    b_i64 = _as_i64(tok_idx // seq_len)
                    s_i64 = _as_i64(tok_idx % seq_len)
                    valid_slot, c_idx0, c_idx1 = _resolve_cache_slot(
                        slot_ptr,
                        b_i64,
                        s_i64,
                        stride_slotb,
                        stride_slots,
                        total_cache_slots_i64,
                        page_tokens_i64,
                        PAGED=PAGED,
                    )
                    if valid_slot:
                        v_src = v_ptr + b_i64 * stride_vb + s_i64 * stride_vs + kv_h * stride_vh
                        v_dst = (
                            v_cache_ptr
                            + c_idx0 * stride_vc0
                            + c_idx1 * stride_vc1
                            + kv_h * stride_vc2
                        )
                        tl.store(
                            v_dst + d_offs,
                            tl.load(v_src + d_offs, mask=d_mask, other=0.0),
                            mask=d_mask,
                        )


def _batch_seq_strides(tensor: torch.Tensor) -> tuple[int, int]:
    if tensor.ndim == 1:
        return 0, tensor.stride(0)
    return (0 if tensor.shape[0] == 1 else tensor.stride(0)), tensor.stride(1)


def launch_prepare_attention_qkv(
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    *,
    cos: torch.Tensor,
    sin: torch.Tensor,
    value: torch.Tensor | None,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    norm_eps: float,
    norm_weight_offset: float,
    positions: torch.Tensor | None,
    k_cache: torch.Tensor | None,
    v_cache: torch.Tensor | None,
    slot_indices: torch.Tensor | None,
    paged: bool,
    return_k: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate outputs and launch ``_prepare_attention_qkv_kernel`` in ``device_context``."""
    primary = query if query is not None else key
    assert primary is not None
    batch, seq_len, _, head_dim = primary.shape
    device = primary.device
    dtype = primary.dtype
    has_query = query is not None
    has_key = key is not None
    q_heads = query.shape[2] if query is not None else 0
    kv_heads = key.shape[2] if key is not None else 0

    if query is not None:
        q_out = torch.empty((batch, seq_len, q_heads, head_dim), dtype=dtype, device=device)
    else:
        q_out = torch.empty((0,), dtype=dtype, device=device)
    if return_k:
        assert key is not None
        k_out = torch.empty((batch, seq_len, kv_heads, head_dim), dtype=key.dtype, device=device)
    else:
        k_out = torch.empty((0,), dtype=dtype, device=device)

    total_tokens = batch * seq_len
    if total_tokens == 0:
        return q_out, k_out

    has_cache = k_cache is not None
    has_value_cache = value is not None and v_cache is not None
    rope_dim = cos.shape[-1]
    has_pass = rope_dim < head_dim
    use_positions = positions is not None

    total_heads = q_heads + (kv_heads if has_key else 0) + (kv_heads if has_value_cache else 0)
    sched = select_schedule(
        _cached_target(device),
        total_tokens=total_tokens,
        total_heads=total_heads,
        head_dim=head_dim,
        num_sms=device_sm_count(device),
    )

    if positions is not None:
        max_pos = cos.shape[0]
        stride_cb, stride_cs = 0, cos.stride(0)
        stride_sb, stride_ss = 0, sin.stride(0)
        stride_pb, stride_ps = _batch_seq_strides(positions)
    else:
        max_pos = 0
        stride_pb = stride_ps = 0
        if cos.ndim == 2:
            stride_cb, stride_cs = 0, cos.stride(0)
            stride_sb, stride_ss = 0, sin.stride(0)
        else:
            stride_cb = 0 if cos.shape[0] == 1 else cos.stride(0)
            stride_cs = cos.stride(1)
            stride_sb = 0 if sin.shape[0] == 1 else sin.stride(0)
            stride_ss = sin.stride(1)

    if k_cache is not None and slot_indices is not None:
        page_tokens = k_cache.shape[1] if paged else 1
        total_cache_slots = k_cache.shape[0] * page_tokens if paged else k_cache.shape[1]
        stride_kc0 = 0 if (not paged and batch == 1) else k_cache.stride(0)
        stride_kc1, stride_kc2 = k_cache.stride(1), k_cache.stride(2)
        stride_slotb, stride_slots = _batch_seq_strides(slot_indices)
    else:
        page_tokens = 1
        total_cache_slots = 0
        stride_kc0 = stride_kc1 = stride_kc2 = stride_slotb = stride_slots = 0

    stride_qb, stride_qs, stride_qh = (
        (0 if batch == 1 else query.stride(0), query.stride(1), query.stride(2))
        if query is not None
        else (0, 0, 0)
    )
    stride_kb, stride_ks, stride_kh = (
        (0 if batch == 1 else key.stride(0), key.stride(1), key.stride(2))
        if key is not None
        else (0, 0, 0)
    )
    stride_vb, stride_vs, stride_vh = (
        (0 if batch == 1 else value.stride(0), value.stride(1), value.stride(2))
        if value is not None
        else (0, 0, 0)
    )
    stride_vc0, stride_vc1, stride_vc2 = (
        (
            0 if (not paged and batch == 1) else v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
        )
        if v_cache is not None
        else (0, 0, 0)
    )

    tokens_per_cta = max(sched.tokens_per_cta, triton.cdiv(total_tokens, _MAX_GRID_Y))
    grid = (total_heads, triton.cdiv(total_tokens, tokens_per_cta))
    pdl_opts: dict[str, object] = {"launch_pdl": True} if sched.use_pdl else {}

    with device_context(device):
        _prepare_attention_qkv_kernel[grid](
            query if query is not None else primary,
            key if key is not None else primary,
            value if value is not None else primary,
            q_norm_weight if q_norm_weight is not None else primary,
            k_norm_weight if k_norm_weight is not None else primary,
            cos,
            sin,
            positions if positions is not None else primary,
            q_out if has_query else primary,
            k_out if return_k else primary,
            k_cache if k_cache is not None else primary,
            v_cache if v_cache is not None else primary,
            slot_indices if slot_indices is not None else primary,
            seq_len,
            total_tokens,
            q_heads,
            kv_heads,
            head_dim,
            rope_dim,
            max_pos,
            total_cache_slots,
            page_tokens,
            float(norm_eps),
            float(norm_weight_offset),
            tokens_per_cta,
            stride_qb,
            stride_qs,
            stride_qh,
            stride_kb,
            stride_ks,
            stride_kh,
            stride_vb,
            stride_vs,
            stride_vh,
            stride_cb,
            stride_cs,
            stride_sb,
            stride_ss,
            stride_pb,
            stride_ps,
            stride_kc0,
            stride_kc1,
            stride_kc2,
            stride_vc0,
            stride_vc1,
            stride_vc2,
            stride_slotb,
            stride_slots,
            HAS_QUERY=has_query,
            HAS_KEY=has_key,
            HAS_VALUE_CACHE=has_value_cache,
            HAS_CACHE=has_cache,
            RETURN_K=return_k,
            HAS_Q_NORM=q_norm_weight is not None,
            HAS_K_NORM=k_norm_weight is not None,
            HAS_PASS=has_pass,
            USE_POSITIONS=use_positions,
            PAGED=paged,
            BLOCK_D=next_power_of_2(head_dim),
            HALF_ROPE_PAD=max(2, next_power_of_2(rope_dim // 2)),
            PASS_PAD=next_power_of_2(head_dim - rope_dim) if has_pass else 1,
            SINGLE_TOKEN=(tokens_per_cta == 1),
            USE_PDL=sched.use_pdl,
            num_warps=sched.num_warps,
            **pdl_opts,
        )

    return q_out, k_out


__all__ = ["_prepare_attention_qkv_kernel", "launch_prepare_attention_qkv"]
