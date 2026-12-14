"""Tests for optional attention output gating (``attn_gate``) in ``projected_attention``."""

from __future__ import annotations

import math

import pytest
import torch
import triton
from _accelerators import (
    convrot_int8_dense_projection_available,
    convrot_int8_sparse_output_available,
    piper_attention_native_available,
)

from piper_kernels.attention import SparsePiperAttention, projected_attention
from piper_kernels.weights import ConvRotInt8Tensor

_REQUIRES_NATIVE_DENSE = pytest.mark.skipif(
    not piper_attention_native_available(), reason="native Piper Attention GPU required"
)
_REQUIRES_CONVROT_DENSE = pytest.mark.skipif(
    not convrot_int8_dense_projection_available(128),
    reason="fused ConvRot INT8 dense Piper GPU required",
)
_REQUIRES_CONVROT_SPARSE = pytest.mark.skipif(
    not convrot_int8_sparse_output_available(128),
    reason="fused ConvRot INT8 sparse Piper GPU required",
)


def _make_rope(
    seq: int, head_dim: int, *, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(seq, device=device, dtype=torch.float32)[:, None]
    inv = torch.linspace(0.01, 0.25, head_dim // 2, device=device, dtype=torch.float32)[None, :]
    angles = pos * inv
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype).contiguous()
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype).contiguous()
    return cos, sin


def _record_triton_launches() -> tuple[list[str], object]:
    launches: list[str] = []

    def _hook(metadata: object) -> None:
        data = metadata.get() if hasattr(metadata, "get") else metadata  # type: ignore[union-attr]
        if isinstance(data, dict) and "name" in data:
            launches.append(str(data["name"]))

    return launches, _hook


def test_attn_gate_validation_meta_autograd_and_aliasing() -> None:
    """Validate shapes, dtypes, meta tracing, autograd rejection, and out-aliasing safety."""
    # 1) Meta tracing for dense piper and sparse with scalar & elementwise gates.
    xm = torch.empty(2, 64, 128, device="meta", dtype=torch.bfloat16)
    wm = torch.empty(128, 128, device="meta", dtype=torch.bfloat16)
    sp = SparsePiperAttention((0.5, 1.0))
    for last_dim in (1, 64):
        for gate_dtype in (torch.float16, torch.bfloat16, torch.float32):
            gm = torch.empty(2, 64, 2, last_dim, device="meta", dtype=gate_dtype)
            out_p = projected_attention(xm, wm, wm, wm, wm, head_dim=64, attn_gate=gm)
            assert out_p.shape == xm.shape
            out_s = projected_attention(
                xm, wm, wm, wm, wm, head_dim=64, sparse=sp, sparse_key_blocks=1, attn_gate=gm
            )
            assert out_s.shape == xm.shape

    with pytest.raises(TypeError, match=r"attn_gate must be a torch\.Tensor"):
        projected_attention(xm, wm, wm, wm, wm, head_dim=64, attn_gate=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="attn_gate must use float16, bfloat16, float32"):
        projected_attention(
            xm,
            wm,
            wm,
            wm,
            wm,
            head_dim=64,
            attn_gate=torch.empty(2, 64, 2, 1, device="meta", dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="attn_gate must have shape"):
        projected_attention(
            xm,
            wm,
            wm,
            wm,
            wm,
            head_dim=64,
            attn_gate=torch.empty(2, 64, 2, device="meta", dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="attn_gate must have shape"):
        projected_attention(
            xm,
            wm,
            wm,
            wm,
            wm,
            head_dim=64,
            attn_gate=torch.empty(2, 64, 2, 2, device="meta", dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="attn_gate must share device"):
        projected_attention(
            xm, wm, wm, wm, wm, head_dim=64, attn_gate=torch.zeros(2, 64, 2, 1, dtype=torch.float32)
        )

    # 2) Autograd rejection on inference-only paths & out != None.
    x = torch.randn(1, 8, 64, dtype=torch.float32)
    w = torch.randn(64, 64, dtype=torch.float32)
    g_grad = torch.randn(1, 8, 4, 1, dtype=torch.float32, requires_grad=True)
    gm_grad = torch.empty(2, 64, 2, 1, device="meta", dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="inference-only"):
        projected_attention(xm, wm, wm, wm, wm, head_dim=64, attn_gate=gm_grad)
    out_buf = torch.empty_like(x)
    with pytest.raises(RuntimeError, match="out"):
        projected_attention(
            x, w, w, w, w, head_dim=16, attention="sdpa", attn_gate=g_grad, out=out_buf
        )

    # 3) Out-aliasing overlap with attn_gate stays safe (no mid-op clobber).
    buf = torch.randn(1, 8, 64, dtype=torch.float32)
    aliased_gate = buf.view(1, 8, 4, 16)
    expected = projected_attention(
        x, w, w, w, w, head_dim=16, attention="sdpa", attn_gate=aliased_gate.clone()
    )
    actual = projected_attention(
        x, w, w, w, w, head_dim=16, attention="sdpa", attn_gate=aliased_gate, out=buf
    )
    assert actual is buf
    torch.testing.assert_close(buf, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("gate_last_dim", [1, 16])
@pytest.mark.parametrize("with_sinks", [False, True])
def test_projected_attention_sdpa_attn_gate_parity_extremes_and_gradcheck(
    gate_last_dim: int,
    with_sinks: bool,
) -> None:
    """Verify SDPA attn_gate exact math, head slicing, extreme values, and FP64 gradcheck."""
    torch.manual_seed(1100 + gate_last_dim + int(with_sinks))
    batch, seq, d_model, head_dim = 2, 10, 64, 16
    hq, hkv = 4, 2
    x = torch.randn(batch, seq, d_model, dtype=torch.float64) * 0.3
    wq = torch.randn(hq * head_dim, d_model, dtype=torch.float64) * 0.3
    wk = torch.randn(hkv * head_dim, d_model, dtype=torch.float64) * 0.3
    wv = torch.randn(hkv * head_dim, d_model, dtype=torch.float64) * 0.3
    wo = torch.randn(d_model, hq * head_dim, dtype=torch.float64) * 0.3
    ob = torch.randn(d_model, dtype=torch.float64) * 0.1
    gate = (torch.randn(batch, hq, seq, gate_last_dim, dtype=torch.float64) * 2.0).transpose(1, 2)
    sinks = torch.tensor([1.0, 5.0, -math.inf, -1.5], dtype=torch.float64) if with_sinks else None

    actual = projected_attention(
        x,
        wq,
        wk,
        wv,
        wo,
        head_dim=head_dim,
        o_bias=ob,
        attention="sdpa",
        is_causal=True,
        sinks=sinks,
        attn_gate=gate,
    )
    sliced = projected_attention(
        x,
        wq,
        wk,
        wv,
        wo,
        head_dim=head_dim,
        o_bias=ob,
        attention="sdpa",
        is_causal=True,
        head_slices=2,
        sinks=sinks,
        attn_gate=gate,
    )
    torch.testing.assert_close(actual, sliced, atol=1e-12, rtol=1e-12)

    q = (x @ wq.T).view(batch, seq, hq, head_dim).transpose(1, 2)
    k = (x @ wk.T).view(batch, seq, hkv, head_dim).transpose(1, 2).repeat_interleave(2, dim=1)
    v = (x @ wv.T).view(batch, seq, hkv, head_dim).transpose(1, 2).repeat_interleave(2, dim=1)
    scores = torch.matmul(q, k.transpose(-2, -1)) * (head_dim**-0.5)
    causal_mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal_mask, -math.inf)
    if sinks is not None:
        scores_aug = torch.cat((scores, sinks.view(1, hq, 1, 1).expand(batch, hq, seq, 1)), dim=-1)
        v_aug = torch.cat((v, torch.zeros(batch, hq, 1, head_dim, dtype=torch.float64)), dim=-2)
        attn_out = torch.matmul(scores_aug.softmax(dim=-1), v_aug).transpose(1, 2)
    else:
        attn_out = torch.matmul(scores.softmax(dim=-1), v).transpose(1, 2)
    expected = (attn_out * torch.sigmoid(gate)).reshape(batch, seq, hq * head_dim) @ wo.T + ob
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    mute_out = projected_attention(
        x,
        wq,
        wk,
        wv,
        wo,
        head_dim=head_dim,
        o_bias=ob,
        attention="sdpa",
        is_causal=True,
        sinks=sinks,
        attn_gate=torch.full((batch, seq, hq, gate_last_dim), -1000.0, dtype=torch.float64),
    )
    torch.testing.assert_close(
        mute_out, ob.view(1, 1, -1).expand_as(mute_out), atol=1e-12, rtol=1e-12
    )
    open_out = projected_attention(
        x,
        wq,
        wk,
        wv,
        wo,
        head_dim=head_dim,
        o_bias=ob,
        attention="sdpa",
        is_causal=True,
        sinks=sinks,
        attn_gate=torch.full((batch, seq, hq, gate_last_dim), 1000.0, dtype=torch.float64),
    )
    no_gate_out = projected_attention(
        x,
        wq,
        wk,
        wv,
        wo,
        head_dim=head_dim,
        o_bias=ob,
        attention="sdpa",
        is_causal=True,
        sinks=sinks,
    )
    torch.testing.assert_close(open_out, no_gate_out, atol=1e-12, rtol=1e-12)

    xg = (torch.randn(1, 5, 32, dtype=torch.float64) * 0.3).requires_grad_(True)
    w_g = torch.randn(32, 32, dtype=torch.float64) * 0.3
    gg = (
        torch.randn(1, 5, 2, 1 if gate_last_dim == 1 else 16, dtype=torch.float64) * 0.5
    ).requires_grad_(True)
    sg = torch.tensor([0.5, -1.0], dtype=torch.float64) if with_sinks else None
    assert torch.autograd.gradcheck(
        lambda xt, gt: projected_attention(
            xt,
            w_g,
            w_g,
            w_g,
            w_g,
            head_dim=16,
            attention="sdpa",
            is_causal=True,
            sinks=sg,
            attn_gate=gt,
        ),
        (xg, gg),
        eps=1e-6,
        atol=1e-4,
    )


@pytest.mark.gpu
@_REQUIRES_NATIVE_DENSE
@pytest.mark.parametrize("gate_last_dim", [1, 128])
def test_gpu_projected_attention_general_piper_attn_gate(gate_last_dim: int) -> None:
    """Verify general GPU projected_attention (attention='piper') applies attn_gate cleanly."""
    torch.manual_seed(1300 + gate_last_dim)
    batch, seq, head_dim, hq, hkv = 2, 130, 128, 4, 2
    d_in = hq * head_dim
    x = torch.randn(batch, seq, d_in, device="cuda", dtype=torch.bfloat16) * 0.3
    wq = torch.randn(hq * head_dim, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wk = torch.randn(hkv * head_dim, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wv = torch.randn(hkv * head_dim, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wo = torch.randn(d_in, hq * head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    gate = torch.randn(batch, seq, hq, gate_last_dim, device="cuda", dtype=torch.float32) * 2.0
    sinks = torch.tensor([1.0, 15.0, -math.inf, 2.5], device="cuda", dtype=torch.float32)

    with torch.inference_mode():
        out_piper = projected_attention(
            x,
            wq,
            wk,
            wv,
            wo,
            head_dim=head_dim,
            is_causal=True,
            sinks=sinks,
            attn_gate=gate,
        )
        out_sliced = projected_attention(
            x,
            wq,
            wk,
            wv,
            wo,
            head_dim=head_dim,
            is_causal=True,
            head_slices=2,
            sinks=sinks,
            attn_gate=gate,
        )
        out_sdpa = projected_attention(
            x,
            wq,
            wk,
            wv,
            wo,
            head_dim=head_dim,
            attention="sdpa",
            is_causal=True,
            sinks=sinks,
            attn_gate=gate,
        )
    torch.testing.assert_close(out_piper, out_sliced, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_piper, out_sdpa, atol=5e-2, rtol=5e-2)


@pytest.mark.gpu
@_REQUIRES_CONVROT_DENSE
@pytest.mark.parametrize("head_slices", [1, 2])
@pytest.mark.parametrize("gate_last_dim", [1, 128])
def test_gpu_projected_attention_convrot_int8_dense_attn_gate(
    head_slices: int,
    gate_last_dim: int,
) -> None:
    """Verify fused ConvRot INT8 dense projected_attention fuses attn_gate into o_proj prep."""
    torch.manual_seed(1400 + head_slices * 10 + gate_last_dim)
    batch, seq, head_dim, hq, hkv = 2, 260, 128, 4, 2
    d_in = hq * head_dim
    x = torch.randn(batch, seq, d_in, device="cuda", dtype=torch.bfloat16) * 0.3
    wq_hp = torch.randn(hq * head_dim, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wk_hp = torch.randn(hkv * head_dim, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wv_hp = torch.randn(hkv * head_dim, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wo_hp = torch.randn(d_in, hq * head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    wq = ConvRotInt8Tensor.from_hp(wq_hp, group_size=64)
    wk = ConvRotInt8Tensor.from_hp(wk_hp, group_size=64)
    wv = ConvRotInt8Tensor.from_hp(wv_hp, group_size=64)
    wo = ConvRotInt8Tensor.from_hp(wo_hp, group_size=64)
    q_norm = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
    k_norm = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
    cos, sin = _make_rope(seq, head_dim, device=x.device, dtype=x.dtype)
    sinks = torch.tensor([1.5, 18.0, -math.inf, 2.0], device="cuda", dtype=torch.float32)
    attn_gate = (
        torch.randn(batch, hq, seq, gate_last_dim, device="cuda", dtype=torch.bfloat16) * 2.5
    ).transpose(1, 2)
    attn_gate[:, :32, 0] = -1000.0
    attn_gate[:, :32, 3] = 1000.0

    launches, hook = _record_triton_launches()
    with torch.inference_mode():
        triton.knobs.runtime.launch_enter_hook.add(hook)
        try:
            fast_out = projected_attention(
                x,
                wq,
                wk,
                wv,
                wo,
                head_dim=head_dim,
                q_norm_weight=q_norm,
                k_norm_weight=k_norm,
                cos=cos,
                sin=sin,
                chunk_rows=128,
                head_slices=head_slices,
                sinks=sinks,
                attn_gate=attn_gate,
            )
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(hook)
        assert any("convrot_int8_rms_norm_rotate_quantize_rows_kernel" in name for name in launches)
        assert any("piper" in name for name in launches)

        sdpa_ref = projected_attention(
            x,
            wq_hp,
            wk_hp,
            wv_hp,
            wo_hp,
            head_dim=head_dim,
            q_norm_weight=q_norm,
            k_norm_weight=k_norm,
            cos=cos,
            sin=sin,
            attention="sdpa",
            sinks=sinks,
            attn_gate=attn_gate,
        )

        # Fused in-place gated residual + torch.compile(fullgraph=True, dynamic=True).
        res_gate = torch.full((2, d_in), 0.5, device="cuda", dtype=torch.bfloat16)

        def _compiled_fn(
            xt: torch.Tensor,
            res: torch.Tensor,
            c: torch.Tensor,
            s: torch.Tensor,
            g_idx: torch.Tensor,
            ag: torch.Tensor,
        ) -> torch.Tensor:
            return projected_attention(
                xt,
                wq,
                wk,
                wv,
                wo,
                head_dim=head_dim,
                q_norm_weight=q_norm,
                k_norm_weight=k_norm,
                cos=c,
                sin=s,
                residual=res,
                residual_gate=res_gate,
                residual_gate_indices=g_idx,
                out=res,
                chunk_rows=128,
                head_slices=head_slices,
                sinks=sinks,
                attn_gate=ag,
            )

        compile_backend = (
            "inductor" if (head_slices, gate_last_dim) in ((1, 1), (2, 128)) else "aot_eager"
        )
        compiled = torch.compile(
            _compiled_fn, backend=compile_backend, fullgraph=True, dynamic=True
        )
        for test_seq in (130, 260):
            xt = x[:, :test_seq].contiguous()
            res_buf = xt.clone()
            ct, st = cos[:test_seq].contiguous(), sin[:test_seq].contiguous()
            g_idx = torch.zeros((batch * test_seq,), device="cuda", dtype=torch.int64)
            ag = attn_gate[:, :test_seq].contiguous()
            out_c = compiled(xt, res_buf, ct, st, g_idx, ag)
            exp_c = projected_attention(
                xt,
                wq_hp,
                wk_hp,
                wv_hp,
                wo_hp,
                head_dim=head_dim,
                q_norm_weight=q_norm,
                k_norm_weight=k_norm,
                cos=ct,
                sin=st,
                attention="sdpa",
                sinks=sinks,
                attn_gate=ag,
            )
            torch.testing.assert_close(out_c, xt + 0.5 * exp_c, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(fast_out, sdpa_ref, atol=6e-2, rtol=6e-2)


@pytest.mark.gpu
@_REQUIRES_CONVROT_DENSE
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("gate_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_gpu_convrot_int8_dense_attn_gate_dtypes_broadcast_extremes_and_aliasing(
    head_dim: int,
    dtype: torch.dtype,
    gate_dtype: torch.dtype,
) -> None:
    """Cover fp16/bf16/fp32 gate dtypes, broadcast expand views, extremes, and GPU out-aliasing."""
    torch.manual_seed(1450 + head_dim + int(dtype is torch.float16))
    batch, seq, hq = 1, 130, 4
    d_in = hq * head_dim
    x = torch.randn(batch, seq, d_in, device="cuda", dtype=dtype) * 0.3
    wq_hp = torch.randn(d_in, d_in, device="cuda", dtype=dtype) * 0.1
    wk_hp = torch.randn(d_in, d_in, device="cuda", dtype=dtype) * 0.1
    wv_hp = torch.randn(d_in, d_in, device="cuda", dtype=dtype) * 0.1
    wo_hp = torch.randn(d_in, d_in, device="cuda", dtype=dtype) * 0.1
    ob = torch.randn(d_in, device="cuda", dtype=dtype) * 0.1
    wq = ConvRotInt8Tensor.from_hp(wq_hp, group_size=64)
    wk = ConvRotInt8Tensor.from_hp(wk_hp, group_size=64)
    wv = ConvRotInt8Tensor.from_hp(wv_hp, group_size=64)
    wo = ConvRotInt8Tensor.from_hp(wo_hp, group_size=64)
    qn = torch.ones(head_dim, device="cuda", dtype=dtype)
    kn = torch.ones(head_dim, device="cuda", dtype=dtype)
    cos, sin = _make_rope(seq, head_dim, device=x.device, dtype=dtype)

    # Broadcast expand view (stride(3) == 0) + extreme values (-inf, +inf, -1000, +1000, 0).
    base_g = torch.randn(batch, seq, hq, 1, device="cuda", dtype=gate_dtype) * 2.0
    base_g[0, 0, :, 0] = -math.inf
    base_g[0, 1, :, 0] = math.inf
    base_g[0, 2, :, 0] = -1000.0
    base_g[0, 3, :, 0] = 1000.0
    base_g[0, 4, :, 0] = 0.0
    expanded_gate = base_g.expand(batch, seq, hq, head_dim)

    with torch.inference_mode():
        fast_scalar = projected_attention(
            x,
            wq,
            wk,
            wv,
            wo,
            head_dim=head_dim,
            o_bias=ob,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            attn_gate=base_g,
        )
        fast_expanded = projected_attention(
            x,
            wq,
            wk,
            wv,
            wo,
            head_dim=head_dim,
            o_bias=ob,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            attn_gate=expanded_gate,
        )
        sdpa_ref = projected_attention(
            x,
            wq_hp,
            wk_hp,
            wv_hp,
            wo_hp,
            head_dim=head_dim,
            o_bias=ob,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            attention="sdpa",
            attn_gate=base_g,
        )
        # Rows 0 (-inf) and 2 (-1000) mute attention completely -> output equals o_bias.
        torch.testing.assert_close(fast_scalar[0, 0], ob, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(fast_scalar[0, 2], ob, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(fast_expanded, fast_scalar, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(fast_scalar, sdpa_ref, atol=6e-2, rtol=6e-2)

        # GPU out-aliasing + untouched guard region when gate shares storage with out.
        if gate_dtype is dtype:
            padded = torch.full((batch, seq + 2, d_in), 7.5, device="cuda", dtype=dtype)
            out_view = padded[:, 1:-1, :]
            out_view.normal_(0.0, 1.5)
            aliased_gate = out_view.view(batch, seq, hq, head_dim)
            expected_alias = projected_attention(
                x,
                wq,
                wk,
                wv,
                wo,
                head_dim=head_dim,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=cos,
                sin=sin,
                residual=x,
                attn_gate=aliased_gate.clone(),
            )
            actual_alias = projected_attention(
                x,
                wq,
                wk,
                wv,
                wo,
                head_dim=head_dim,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=cos,
                sin=sin,
                residual=x,
                attn_gate=aliased_gate,
                out=out_view,
            )
            assert actual_alias is out_view
            torch.testing.assert_close(out_view, expected_alias, atol=2e-2, rtol=2e-2)
            assert torch.all(padded[:, 0, :] == 7.5)
            assert torch.all(padded[:, -1, :] == 7.5)


@pytest.mark.gpu
@_REQUIRES_CONVROT_DENSE
@pytest.mark.parametrize("gate_last_dim", [1, 128])
def test_gpu_convrot_int8_dense_attn_gate_two_pass_wide_row(gate_last_dim: int) -> None:
    """Verify two-pass fused gate+ConvRot+INT8 path for wide rows (K > 8192)."""
    torch.manual_seed(1490 + gate_last_dim)
    batch, seq, head_dim, hq, hkv = 1, 64, 128, 72, 8
    k_width = hq * head_dim  # 9216 > 8192 triggers two-pass kernel
    d_in, d_out = 256, 256
    x = torch.randn(batch, seq, d_in, device="cuda", dtype=torch.bfloat16) * 0.3
    wq_hp = torch.randn(k_width, d_in, device="cuda", dtype=torch.bfloat16) * 0.05
    wk_hp = torch.randn(hkv * head_dim, d_in, device="cuda", dtype=torch.bfloat16) * 0.05
    wv_hp = torch.randn(hkv * head_dim, d_in, device="cuda", dtype=torch.bfloat16) * 0.05
    wo_hp = torch.randn(d_out, k_width, device="cuda", dtype=torch.bfloat16) * 0.02
    wq = ConvRotInt8Tensor.from_hp(wq_hp, group_size=64)
    wk = ConvRotInt8Tensor.from_hp(wk_hp, group_size=64)
    wv = ConvRotInt8Tensor.from_hp(wv_hp, group_size=64)
    wo = ConvRotInt8Tensor.from_hp(wo_hp, group_size=64)
    qn = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
    kn = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
    cos, sin = _make_rope(seq, head_dim, device=x.device, dtype=x.dtype)
    gate = torch.randn(batch, seq, hq, gate_last_dim, device="cuda", dtype=torch.bfloat16) * 2.0

    with torch.inference_mode():
        fast_out = projected_attention(
            x,
            wq,
            wk,
            wv,
            wo,
            head_dim=head_dim,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            attn_gate=gate,
        )
        sdpa_ref = projected_attention(
            x,
            wq_hp,
            wk_hp,
            wv_hp,
            wo_hp,
            head_dim=head_dim,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            attention="sdpa",
            attn_gate=gate,
        )
    torch.testing.assert_close(fast_out, sdpa_ref, atol=8e-2, rtol=8e-2)


@pytest.mark.gpu
@_REQUIRES_CONVROT_SPARSE
@pytest.mark.parametrize("head_slices", [1, 2])
@pytest.mark.parametrize("gate_last_dim", [1, 128])
@pytest.mark.parametrize("with_coarse", [False, True])
def test_gpu_projected_attention_convrot_int8_sparse_attn_gate(
    head_slices: int,
    gate_last_dim: int,
    with_coarse: bool,
) -> None:
    """Verify fused ConvRot INT8 sparse path fuses attn_gate after coarse residual + compiles."""
    torch.manual_seed(1500 + head_slices * 20 + gate_last_dim + int(with_coarse))
    batch, seq, head_dim, heads = 2, 192, 128, 4
    d_in = heads * head_dim
    x = torch.randn(batch, seq, d_in, device="cuda", dtype=torch.bfloat16) * 0.3
    wq_hp = torch.randn(d_in, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wk_hp = torch.randn(d_in, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wv_hp = torch.randn(d_in, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wo_hp = torch.randn(d_in, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wq = ConvRotInt8Tensor.from_hp(wq_hp, group_size=64)
    wk = ConvRotInt8Tensor.from_hp(wk_hp, group_size=64)
    wv = ConvRotInt8Tensor.from_hp(wv_hp, group_size=64)
    wo = ConvRotInt8Tensor.from_hp(wo_hp, group_size=64)
    q_norm = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
    k_norm = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
    cos, sin = _make_rope(seq, head_dim, device=x.device, dtype=x.dtype)
    sp = SparsePiperAttention((0.5, 0.5, 1.0, 1.0), routing="minmax")
    sinks = torch.tensor([1.0, 15.0, -math.inf, 0.5], device="cuda", dtype=torch.float32)
    attn_gate = (
        torch.randn(batch, seq, heads, gate_last_dim, device="cuda", dtype=torch.float32) * 2.5
    )
    attn_gate[:, :, 0] = -20.0
    cg_hp = (
        torch.randn(d_in, d_in, device="cuda", dtype=torch.bfloat16) * 0.1 if with_coarse else None
    )
    cg_w = ConvRotInt8Tensor.from_hp(cg_hp, group_size=64) if cg_hp is not None else None

    launches, hook = _record_triton_launches()
    with torch.inference_mode():
        triton.knobs.runtime.launch_enter_hook.add(hook)
        try:
            fast_out = projected_attention(
                x,
                wq,
                wk,
                wv,
                wo,
                head_dim=head_dim,
                q_norm_weight=q_norm,
                k_norm_weight=k_norm,
                cos=cos,
                sin=sin,
                sparse=sp,
                sparse_key_blocks=2,
                coarse_gate_weight=cg_w,
                coarse_scale=(head_dim**-0.5) if with_coarse else None,
                chunk_rows=64,
                head_slices=head_slices,
                sinks=sinks,
                attn_gate=attn_gate,
            )
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(hook)
        assert any("convrot_int8_rms_norm_rotate_quantize_rows_kernel" in name for name in launches)
        assert any("_sparse_piper_attention_kernel" in name for name in launches)

        general_ref = projected_attention(
            x,
            wq_hp,
            wk_hp,
            wv_hp,
            wo_hp,
            head_dim=head_dim,
            q_norm_weight=q_norm,
            k_norm_weight=k_norm,
            cos=cos,
            sin=sin,
            sparse=sp,
            sparse_key_blocks=2,
            coarse_gate_weight=cg_hp,
            coarse_scale=(head_dim**-0.5) if with_coarse else None,
            head_slices=1,
            sinks=sinks,
            attn_gate=attn_gate,
        )
        torch.testing.assert_close(fast_out, general_ref, atol=6e-2, rtol=6e-2)

        # Verify dynamic fullgraph torch.compile on sparse ConvRot INT8 + attn_gate.
        if head_slices == 1:

            def _compiled_sparse(
                xt: torch.Tensor, c: torch.Tensor, s: torch.Tensor, ag: torch.Tensor
            ) -> torch.Tensor:
                return projected_attention(
                    xt,
                    wq,
                    wk,
                    wv,
                    wo,
                    head_dim=head_dim,
                    q_norm_weight=q_norm,
                    k_norm_weight=k_norm,
                    cos=c,
                    sin=s,
                    sparse=sp,
                    sparse_key_blocks=2,
                    coarse_gate_weight=cg_w,
                    coarse_scale=(head_dim**-0.5) if with_coarse else None,
                    chunk_rows=64,
                    sinks=sinks,
                    attn_gate=ag,
                )

            compile_backend = (
                "inductor"
                if (gate_last_dim, with_coarse) in ((1, False), (128, True))
                else "aot_eager"
            )
            compiled = torch.compile(
                _compiled_sparse, backend=compile_backend, fullgraph=True, dynamic=True
            )
            for test_seq in (128, 192):
                xt = x[:1, :test_seq].contiguous()
                ct, st = cos[:test_seq].contiguous(), sin[:test_seq].contiguous()
                ag = attn_gate[:1, :test_seq].contiguous()
                out_c = compiled(xt, ct, st, ag)
                exp_c = projected_attention(
                    xt,
                    wq,
                    wk,
                    wv,
                    wo,
                    head_dim=head_dim,
                    q_norm_weight=q_norm,
                    k_norm_weight=k_norm,
                    cos=ct,
                    sin=st,
                    sparse=sp,
                    sparse_key_blocks=2,
                    coarse_gate_weight=cg_w,
                    coarse_scale=(head_dim**-0.5) if with_coarse else None,
                    chunk_rows=64,
                    sinks=sinks,
                    attn_gate=ag,
                )
                torch.testing.assert_close(out_c, exp_c, atol=2e-2, rtol=2e-2)
