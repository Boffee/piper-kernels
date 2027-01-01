"""Tests for optional attention output gating (``attn_gate``) in ``projected_attention``."""

from __future__ import annotations

import math

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    piper_attention_native_available,
    sparse_piper_native_available,
)
from _oracles import make_rope, projected_attention_sdpa_oracle
from _triton_inspection import capture_triton_launches

from piper_kernels.attention import SparsePiperConfig, projected_attention
from piper_kernels.ops import Norm
from piper_kernels.weights import ConvRotInt8Tensor

_REQUIRES_NATIVE_DENSE = pytest.mark.skipif(
    not piper_attention_native_available(), reason="native Piper Attention GPU required"
)
_REQUIRES_CONVROT_DENSE = pytest.mark.skipif(
    not (piper_attention_native_available() and convrot_int8_w8a8_available()),
    reason="native Piper Attention + ConvRot INT8 GPU required",
)
_REQUIRES_CONVROT_SPARSE = pytest.mark.skipif(
    not (sparse_piper_native_available(128) and convrot_int8_w8a8_available()),
    reason="native Sparse Piper + ConvRot INT8 GPU required",
)


def test_attn_gate_validation_meta_autograd_and_aliasing() -> None:
    """Validate shapes, dtypes, meta tracing, autograd rejection, and out-aliasing safety."""
    # 1) Meta tracing for dense piper and sparse with scalar & elementwise gates.
    xm = torch.empty(2, 64, 128, device="meta", dtype=torch.bfloat16)
    wm = torch.empty(128, 128, device="meta", dtype=torch.bfloat16)
    sp = SparsePiperConfig((0.5, 1.0))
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

    # 2) Autograd & CPU rejection before mutating out.
    gm_grad = torch.empty(2, 64, 2, 1, device="meta", dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="inference-only"):
        projected_attention(xm, wm, wm, wm, wm, head_dim=64, attn_gate=gm_grad)
    out_m = torch.empty_like(xm)
    with pytest.raises(RuntimeError, match="inference-only"):
        projected_attention(xm, wm, wm, wm, wm, head_dim=64, attn_gate=gm_grad, out=out_m)

    x_cpu = torch.randn(1, 8, 128, dtype=torch.bfloat16)
    w_cpu = torch.randn(128, 128, dtype=torch.bfloat16)
    out_cpu = torch.full_like(x_cpu, 3.0)
    with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
        projected_attention(
            x_cpu,
            w_cpu,
            w_cpu,
            w_cpu,
            w_cpu,
            head_dim=64,
            attn_gate=torch.zeros(1, 8, 2, 1, dtype=torch.float32),
            out=out_cpu,
        )
    assert torch.equal(out_cpu, torch.full_like(x_cpu, 3.0))


@pytest.mark.gpu
@_REQUIRES_NATIVE_DENSE
@pytest.mark.parametrize("gate_last_dim", [1, 128])
def test_gpu_projected_attention_general_piper_attn_gate(gate_last_dim: int) -> None:
    """Verify general GPU projected_attention applies attn_gate, extremes, and aliasing cleanly."""
    torch.manual_seed(1300 + gate_last_dim)
    batch, seq, head_dim, hq, hkv = 2, 130, 128, 4, 2
    d_in = hq * head_dim
    x = torch.randn(batch, seq, d_in, device="cuda", dtype=torch.bfloat16) * 0.3
    wq = torch.randn(hq * head_dim, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wk = torch.randn(hkv * head_dim, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wv = torch.randn(hkv * head_dim, d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    wo = torch.randn(d_in, hq * head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    ob = torch.randn(d_in, device="cuda", dtype=torch.bfloat16) * 0.1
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
            o_bias=ob,
            is_causal=True,
            sinks=sinks,
            attn_gate=gate,
        )
        out_sdpa = projected_attention_sdpa_oracle(
            x,
            wq,
            wk,
            wv,
            wo,
            head_dim=head_dim,
            o_bias=ob,
            is_causal=True,
            sinks=sinks,
            attn_gate=gate,
        )
        mute_out = projected_attention(
            x,
            wq,
            wk,
            wv,
            wo,
            head_dim=head_dim,
            o_bias=ob,
            is_causal=True,
            sinks=sinks,
            attn_gate=torch.full(
                (batch, seq, hq, gate_last_dim), -1000.0, device="cuda", dtype=torch.float32
            ),
        )
        open_out = projected_attention(
            x,
            wq,
            wk,
            wv,
            wo,
            head_dim=head_dim,
            o_bias=ob,
            is_causal=True,
            sinks=sinks,
            attn_gate=torch.full(
                (batch, seq, hq, gate_last_dim), 1000.0, device="cuda", dtype=torch.float32
            ),
        )
        no_gate_out = projected_attention(
            x, wq, wk, wv, wo, head_dim=head_dim, o_bias=ob, is_causal=True, sinks=sinks
        )
        if gate_last_dim == 128:
            buf = torch.randn(batch, seq, d_in, device="cuda", dtype=torch.bfloat16) * 2.0
            aliased_gate = buf.view(batch, seq, hq, head_dim)
            exp_alias = projected_attention(
                x, wq, wk, wv, wo, head_dim=head_dim, o_bias=ob, attn_gate=aliased_gate.clone()
            )
            act_alias = projected_attention(
                x, wq, wk, wv, wo, head_dim=head_dim, o_bias=ob, attn_gate=aliased_gate, out=buf
            )
            assert act_alias is buf
            torch.testing.assert_close(buf, exp_alias, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_piper, out_sdpa, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(
        mute_out, ob.view(1, 1, -1).expand_as(mute_out), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(open_out, no_gate_out, atol=1e-2, rtol=1e-2)


@pytest.mark.gpu
@_REQUIRES_CONVROT_DENSE
@pytest.mark.parametrize("gate_last_dim", [1, 128])
def test_gpu_projected_attention_convrot_int8_dense_attn_gate(
    gate_last_dim: int,
) -> None:
    """Verify fused ConvRot INT8 dense projected_attention fuses attn_gate into o_proj prep."""
    torch.manual_seed(1400 + gate_last_dim)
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
    cos, sin = make_rope(seq, head_dim, device=x.device, dtype=x.dtype)
    sinks = torch.tensor([1.5, 18.0, -math.inf, 2.0], device="cuda", dtype=torch.float32)
    attn_gate = (
        torch.randn(batch, hq, seq, gate_last_dim, device="cuda", dtype=torch.bfloat16) * 2.5
    ).transpose(1, 2)
    attn_gate[:, :32, 0] = -1000.0
    attn_gate[:, :32, 3] = 1000.0

    with torch.inference_mode():
        with capture_triton_launches() as launches:
            fast_out = projected_attention(
                x,
                wq,
                wk,
                wv,
                wo,
                head_dim=head_dim,
                q_norm=Norm.rms(q_norm, eps=1e-5),
                k_norm=Norm.rms(k_norm, eps=1e-5),
                cos=cos,
                sin=sin,
                workspace_bytes=1,
                sinks=sinks,
                attn_gate=attn_gate,
            )
            torch.cuda.synchronize()
        assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in name for name in launches)
        assert any("piper" in name for name in launches)

        sdpa_ref = projected_attention_sdpa_oracle(
            x,
            wq_hp,
            wk_hp,
            wv_hp,
            wo_hp,
            head_dim=head_dim,
            q_norm=Norm.rms(q_norm, eps=1e-5),
            k_norm=Norm.rms(k_norm, eps=1e-5),
            cos=cos,
            sin=sin,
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
                q_norm=Norm.rms(q_norm, eps=1e-5),
                k_norm=Norm.rms(k_norm, eps=1e-5),
                cos=c,
                sin=s,
                residual=res,
                residual_gate=res_gate,
                residual_gate_indices=g_idx,
                out=res,
                workspace_bytes=1,
                sinks=sinks,
                attn_gate=ag,
            )

        compile_backend = "inductor" if gate_last_dim == 128 else "eager"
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
            exp_c = projected_attention_sdpa_oracle(
                xt,
                wq_hp,
                wk_hp,
                wv_hp,
                wo_hp,
                head_dim=head_dim,
                q_norm=Norm.rms(q_norm, eps=1e-5),
                k_norm=Norm.rms(k_norm, eps=1e-5),
                cos=ct,
                sin=st,
                sinks=sinks,
                attn_gate=ag,
            )
            torch.testing.assert_close(out_c, xt + 0.5 * exp_c, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(fast_out, sdpa_ref, atol=6e-2, rtol=6e-2)


@pytest.mark.gpu
@_REQUIRES_CONVROT_DENSE
@pytest.mark.parametrize(
    ("head_dim", "dtype", "gate_dtype"),
    [
        (64, torch.bfloat16, torch.bfloat16),
        (64, torch.float16, torch.float32),
        (128, torch.bfloat16, torch.bfloat16),
        (128, torch.float16, torch.float16),
        (128, torch.bfloat16, torch.float32),
    ],
)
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
    cos, sin = make_rope(seq, head_dim, device=x.device, dtype=dtype)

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
            q_norm=Norm.rms(qn, eps=1e-5),
            k_norm=Norm.rms(kn, eps=1e-5),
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
            q_norm=Norm.rms(qn, eps=1e-5),
            k_norm=Norm.rms(kn, eps=1e-5),
            cos=cos,
            sin=sin,
            attn_gate=expanded_gate,
        )
        sdpa_ref = projected_attention_sdpa_oracle(
            x,
            wq_hp,
            wk_hp,
            wv_hp,
            wo_hp,
            head_dim=head_dim,
            o_bias=ob,
            q_norm=Norm.rms(qn, eps=1e-5),
            k_norm=Norm.rms(kn, eps=1e-5),
            cos=cos,
            sin=sin,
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
                q_norm=Norm.rms(qn, eps=1e-5),
                k_norm=Norm.rms(kn, eps=1e-5),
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
                q_norm=Norm.rms(qn, eps=1e-5),
                k_norm=Norm.rms(kn, eps=1e-5),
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
    cos, sin = make_rope(seq, head_dim, device=x.device, dtype=x.dtype)
    gate = torch.randn(batch, seq, hq, gate_last_dim, device="cuda", dtype=torch.bfloat16) * 2.0

    with torch.inference_mode():
        fast_out = projected_attention(
            x,
            wq,
            wk,
            wv,
            wo,
            head_dim=head_dim,
            q_norm=Norm.rms(qn, eps=1e-5),
            k_norm=Norm.rms(kn, eps=1e-5),
            cos=cos,
            sin=sin,
            attn_gate=gate,
        )
        sdpa_ref = projected_attention_sdpa_oracle(
            x,
            wq_hp,
            wk_hp,
            wv_hp,
            wo_hp,
            head_dim=head_dim,
            q_norm=Norm.rms(qn, eps=1e-5),
            k_norm=Norm.rms(kn, eps=1e-5),
            cos=cos,
            sin=sin,
            attn_gate=gate,
        )
    torch.testing.assert_close(fast_out, sdpa_ref, atol=8e-2, rtol=8e-2)


@pytest.mark.gpu
@_REQUIRES_CONVROT_SPARSE
@pytest.mark.parametrize(
    ("gate_last_dim", "with_coarse"),
    [
        (1, False),
        (128, True),
        (1, True),
        (128, False),
    ],
)
def test_gpu_projected_attention_convrot_int8_sparse_attn_gate(
    gate_last_dim: int,
    with_coarse: bool,
) -> None:
    """Verify fused ConvRot INT8 sparse path fuses attn_gate after coarse residual + compiles."""
    torch.manual_seed(1500 + gate_last_dim + int(with_coarse))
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
    cos, sin = make_rope(seq, head_dim, device=x.device, dtype=x.dtype)
    sp = SparsePiperConfig((0.5, 0.5, 1.0, 1.0), routing="minmax")
    sinks = torch.tensor([1.0, 15.0, -math.inf, 0.5], device="cuda", dtype=torch.float32)
    attn_gate = (
        torch.randn(batch, seq, heads, gate_last_dim, device="cuda", dtype=torch.float32) * 2.5
    )
    attn_gate[:, :, 0] = -20.0
    cg_hp = (
        torch.randn(d_in, d_in, device="cuda", dtype=torch.bfloat16) * 0.1 if with_coarse else None
    )
    cg_w = ConvRotInt8Tensor.from_hp(cg_hp, group_size=64) if cg_hp is not None else None

    with torch.inference_mode():
        with capture_triton_launches() as launches:
            fast_out = projected_attention(
                x,
                wq,
                wk,
                wv,
                wo,
                head_dim=head_dim,
                q_norm=Norm.rms(q_norm, eps=1e-5),
                k_norm=Norm.rms(k_norm, eps=1e-5),
                cos=cos,
                sin=sin,
                sparse=sp,
                sparse_key_blocks=2,
                coarse_gate_weight=cg_w,
                coarse_scale=(head_dim**-0.5) if with_coarse else None,
                workspace_bytes=1,
                sinks=sinks,
                attn_gate=attn_gate,
            )
            torch.cuda.synchronize()
        assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in name for name in launches)
        assert any("piper_attention_" in name for name in launches)

        general_ref = projected_attention(
            x,
            wq_hp,
            wk_hp,
            wv_hp,
            wo_hp,
            head_dim=head_dim,
            q_norm=Norm.rms(q_norm, eps=1e-5),
            k_norm=Norm.rms(k_norm, eps=1e-5),
            cos=cos,
            sin=sin,
            sparse=sp,
            sparse_key_blocks=2,
            coarse_gate_weight=cg_hp,
            coarse_scale=(head_dim**-0.5) if with_coarse else None,
            sinks=sinks,
            attn_gate=attn_gate,
        )
        torch.testing.assert_close(fast_out, general_ref, atol=6e-2, rtol=6e-2)

        # Verify dynamic fullgraph torch.compile on sparse ConvRot INT8 + attn_gate.
        if (gate_last_dim, with_coarse) in ((1, False), (128, True)):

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
                    q_norm=Norm.rms(q_norm, eps=1e-5),
                    k_norm=Norm.rms(k_norm, eps=1e-5),
                    cos=c,
                    sin=s,
                    sparse=sp,
                    sparse_key_blocks=2,
                    coarse_gate_weight=cg_w,
                    coarse_scale=(head_dim**-0.5) if with_coarse else None,
                    workspace_bytes=1,
                    sinks=sinks,
                    attn_gate=ag,
                )

            compile_backend = "inductor" if (gate_last_dim, with_coarse) == (128, True) else "eager"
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
                    q_norm=Norm.rms(q_norm, eps=1e-5),
                    k_norm=Norm.rms(k_norm, eps=1e-5),
                    cos=ct,
                    sin=st,
                    sparse=sp,
                    sparse_key_blocks=2,
                    coarse_gate_weight=cg_w,
                    coarse_scale=(head_dim**-0.5) if with_coarse else None,
                    workspace_bytes=1,
                    sinks=sinks,
                    attn_gate=ag,
                )
                torch.testing.assert_close(out_c, exp_c, atol=2e-2, rtol=2e-2)
