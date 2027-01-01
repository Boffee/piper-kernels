"""Tests for modernized ``projected_attention``: auto backend, norm, attn_gate_weight, chunking."""

from __future__ import annotations

import gc
import math
from typing import Any, Literal

import pytest
import torch
from _accelerators import (
    convrot_int8_dense_projection_available,
    mock_cuda_target,
    mock_triton_driver,
    piper_attention_native_available,
    trellis_encoder_available,
)
from _oracles import make_rope
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch.nn import functional
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._norm.reference import apply_grouped_norm_reference
from piper_kernels.attention import SparsePiperConfig, projected_attention
from piper_kernels.ops import Norm, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from piper_kernels.weights.trellis import TrellisLayout

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_native_piper = pytest.mark.skipif(
    not piper_attention_native_available(), reason="requires native Piper Attention GPU"
)
_convrot_dense = pytest.mark.skipif(
    not convrot_int8_dense_projection_available(128),
    reason="requires fused ConvRot INT8 dense Piper GPU",
)


class _CapturePiperOps(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        name = str(func)
        if name.startswith("piper_kernels."):
            self.ops.append(name)
        return func(*args, **(kwargs or {}))


def _make_weights(
    in_features: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    out_features: int,
    *,
    kv_in_features: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
    with_bias: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    kv_in = in_features if kv_in_features is None else kv_in_features
    scale = 0.2 / math.sqrt(in_features)
    qw = (torch.randn(q_heads * head_dim, in_features, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    kw = (torch.randn(kv_heads * head_dim, kv_in, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    vw = (torch.randn(kv_heads * head_dim, kv_in, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    ow = (torch.randn(out_features, q_heads * head_dim, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    if not with_bias:
        return qw, kw, vw, ow, None, None, None, None
    qb = (torch.randn(q_heads * head_dim, generator=gen) * 0.05).to(device=device, dtype=dtype)
    kb = (torch.randn(kv_heads * head_dim, generator=gen) * 0.05).to(device=device, dtype=dtype)
    vb = (torch.randn(kv_heads * head_dim, generator=gen) * 0.05).to(device=device, dtype=dtype)
    ob = (torch.randn(out_features, generator=gen) * 0.05).to(device=device, dtype=dtype)
    return qw, kw, vw, ow, qb, kb, vb, ob


def _make_trellis(
    weight: torch.Tensor,
    *,
    block_size: int = 64,
    group_size: int = 64,
    code_bits: float = 4.0,
    seed: int = 0,
) -> tuple[ConvRotTrellisTensor, torch.Tensor]:
    if trellis_encoder_available():
        return (
            ConvRotTrellisTensor.from_hp(
                weight, block_size=block_size, group_size=group_size, code_bits=code_bits
            ),
            weight,
        )
    out_features, in_features = weight.shape
    blocks_per_row = in_features // block_size
    bpb = TrellisLayout.from_code_bits(block_size, code_bits).bytes_per_block
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bitstreams = torch.randint(
        0, 256, (out_features * blocks_per_row * bpb,), dtype=torch.uint8, generator=gen
    ).to(weight.device)
    block_scales = torch.randint(
        1, 200, (out_features, blocks_per_row), dtype=torch.uint8, generator=gen
    ).to(weight.device)
    scale = (torch.rand((out_features, 1), dtype=torch.float32, generator=gen) * 0.04 + 0.01).to(
        weight.device
    ) * max(float(weight.float().std().item()), 1e-3)
    row_offsets = torch.arange(out_features + 1, dtype=torch.int32, device=weight.device) * bpb
    trellis = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=weight.dtype,
    )
    return trellis, trellis.dequantize()


def _fp32_sdpa_oracle(  # noqa: PLR0913
    x: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    vw: torch.Tensor,
    ow: torch.Tensor,
    *,
    head_dim: int,
    kv_input: torch.Tensor | None = None,
    norm: Norm | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    v_bias: torch.Tensor | None = None,
    o_bias: torch.Tensor | None = None,
    q_norm: Norm | None = None,
    k_norm: Norm | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    kv_cos: torch.Tensor | None = None,
    kv_sin: torch.Tensor | None = None,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    sinks: torch.Tensor | None = None,
    attn_gate: torch.Tensor | None = None,
    attn_gate_weight: torch.Tensor | None = None,
    attn_gate_bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
    python_indexing: bool = True,
) -> torch.Tensor:
    """High-precision SDPA reference computing pre-norm and gate via explicit PyTorch ops."""
    calc_dtype = torch.float64 if x.dtype is torch.float64 else torch.float32

    def _c(t: torch.Tensor | None) -> torch.Tensor | None:
        return None if t is None else t.to(dtype=calc_dtype)

    if norm is not None:
        affine_ref = norm._affine_ref
        grouped_in_row = affine_ref is not None and affine_ref.ndim == 2
        x_in = apply_grouped_norm_reference(x, norm, grouped_in_row=grouped_in_row).to(
            dtype=calc_dtype
        )
    else:
        x_in = x.to(dtype=calc_dtype)

    def _cast_side_norm(spec: Norm | None) -> Norm | None:
        if spec is None:
            return None
        if spec.name == "layer":
            return Norm.layer(
                _c(spec._weight),
                _c(spec._bias),
                eps=spec._eps_opt,
                weight_offset=spec._weight_offset_opt,
            )
        return Norm.rms(
            _c(spec._weight),
            eps=spec._eps_opt,
            weight_offset=spec._weight_offset_opt,
        )

    eff_gate = _c(attn_gate)
    if attn_gate_weight is not None:
        ag_proj = functional.linear(x_in, attn_gate_weight.to(dtype=calc_dtype), _c(attn_gate_bias))
        q_heads = qw.shape[0] // head_dim
        eff_gate = ag_proj.view(x.shape[0], x.shape[1], q_heads, ag_proj.shape[-1] // q_heads)

    out = projected_attention(
        x_in,
        qw.to(dtype=calc_dtype),
        kw.to(dtype=calc_dtype),
        vw.to(dtype=calc_dtype),
        ow.to(dtype=calc_dtype),
        head_dim=head_dim,
        kv_input=_c(kv_input),
        q_bias=_c(q_bias),
        k_bias=_c(k_bias),
        v_bias=_c(v_bias),
        o_bias=_c(o_bias),
        q_norm=_cast_side_norm(q_norm),
        k_norm=_cast_side_norm(k_norm),
        cos=_c(cos),
        sin=_c(sin),
        kv_cos=_c(kv_cos),
        kv_sin=_c(kv_sin),
        attention="sdpa",
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        sinks=_c(sinks),
        attn_gate=eff_gate,
        residual=_c(residual),
        residual_gate=_c(residual_gate),
        residual_gate_indices=residual_gate_indices,
        python_indexing=python_indexing,
    )
    return out.to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# 1. Validation & CPU Parity: norm, attn_gate_weight, attention="auto", chunking
# ---------------------------------------------------------------------------


def test_norm_and_attn_gate_weight_validation_cpu() -> None:
    """Validate pre-attention norm and attn_gate_weight contracts before any mutation."""
    torch.manual_seed(701)
    b, s, h = 2, 10, 32
    x = torch.randn(b, s, h, dtype=torch.float32)
    qw, kw, vw, ow, _, _, _, _ = _make_weights(h, 4, 2, 8, h, seed=703, with_bias=False)
    prep = prepare_input(x, qw)
    ag_w_head = torch.randn(4, h, dtype=torch.float32)
    ag_w_elem = torch.randn(32, h, dtype=torch.float32)
    ag_b_head = torch.randn(4, dtype=torch.float32)
    out_sentinel = torch.full_like(x, 4.25)

    # norm validation
    with pytest.raises(ValueError, match="Cannot combine PreparedActivation input with norm"):
        projected_attention(prep, qw, kw, vw, ow, head_dim=8, norm=Norm.rms(eps=1e-5))
    with pytest.raises(TypeError, match="norm must be a Norm or None"):
        projected_attention(x, qw, kw, vw, ow, head_dim=8, norm=torch.ones(h))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="G \\* D == in_features"):
        projected_attention(x, qw, kw, vw, ow, head_dim=8, norm=Norm.rms(torch.ones(3, 8)))
    with pytest.raises(ValueError, match="float16, bfloat16, or float32"):
        projected_attention(
            x.double(),
            qw.double(),
            kw.double(),
            vw.double(),
            ow.double(),
            head_dim=8,
            norm=Norm.rms(eps=1e-5),
        )

    # attn_gate_weight validation
    with pytest.raises(ValueError, match="at most one of attn_gate or attn_gate_weight"):
        projected_attention(
            x,
            qw,
            kw,
            vw,
            ow,
            head_dim=8,
            attn_gate=torch.zeros(b, s, 4, 1),
            attn_gate_weight=ag_w_head,
            out=out_sentinel,
        )
    assert torch.equal(out_sentinel, torch.full_like(x, 4.25))
    with pytest.raises(ValueError, match="attn_gate_bias requires attn_gate_weight"):
        projected_attention(x, qw, kw, vw, ow, head_dim=8, attn_gate_bias=ag_b_head)
    with pytest.raises(ValueError, match=r"attn_gate_weight must produce 4 .* or 32"):
        projected_attention(x, qw, kw, vw, ow, head_dim=8, attn_gate_weight=torch.randn(16, h))
    with pytest.raises(ValueError, match="attn_gate_bias must be a 1-D"):
        projected_attention(
            x,
            qw,
            kw,
            vw,
            ow,
            head_dim=8,
            attn_gate_weight=ag_w_head,
            attn_gate_bias=torch.randn(8),
        )
    with pytest.raises(ValueError, match="expects 16 input features"):
        projected_attention(x, qw, kw, vw, ow, head_dim=8, attn_gate_weight=torch.randn(4, 16))

    # PreparedActivation + attn_gate_weight succeeds when compatible
    torch.testing.assert_close(
        projected_attention(prep, qw, kw, vw, ow, head_dim=8, attn_gate_weight=ag_w_elem),
        projected_attention(x, qw, kw, vw, ow, head_dim=8, attn_gate_weight=ag_w_elem),
    )

    # Meta tracing with norm + attn_gate_weight + head_dim=72 (auto -> sdpa) & head_dim=256
    for hd in (72, 256):
        dim = 2 * hd
        xm = torch.empty(2, 16, dim, device="meta", dtype=torch.bfloat16)
        wm = torch.empty(dim, dim, device="meta", dtype=torch.bfloat16)
        agm = torch.empty(2, dim, device="meta", dtype=torch.bfloat16)
        nw = torch.empty(dim, device="meta", dtype=torch.bfloat16)
        out_m = projected_attention(
            xm,
            wm,
            wm,
            wm,
            wm,
            head_dim=hd,
            norm=Norm.rms(nw, weight_offset=1.0),
            attn_gate_weight=agm,
        )
        assert out_m.shape == xm.shape
        assert out_m.device.type == "meta"


@pytest.mark.parametrize(
    "norm_kind",
    [
        "rms_offset",
        "layer_affine",
        "grouped_2d",
        "gated_silu",
        "gated_sigmoid_post",
        "mod_b1h",
        "mod_1sh",
        "mod_bsh",
        "mod_indexed_1d",
        "mod_indexed_2d",
    ],
)
@pytest.mark.parametrize("cross_attn", [False, True])
def test_norm_and_chunked_sdpa_parity_cpu(norm_kind: str, cross_attn: bool) -> None:
    """Verify every Norm variant on CPU across unchunked and tight-workspace Q-chunked SDPA."""
    torch.manual_seed(721 + int(cross_attn))
    b, sq, sk, h = 2, 13, (9 if cross_attn else 13), 32
    x = torch.randn(b, sq, h) * 0.4
    kv = torch.randn(b, sk, h) * 0.4 if cross_attn else None
    qw, kw, vw, ow, qb, kb, vb, ob = _make_weights(h, 4, 2, 8, h, seed=723)
    ag_w = torch.randn(4, h) * 0.2
    ag_b = torch.randn(4) * 0.05
    cos, sin = make_rope(sq, 8)
    kv_cos, kv_sin = make_rope(sk, 8) if cross_attn else (None, None)

    if norm_kind == "rms_offset":
        norm = Norm.rms(torch.randn(h) * 0.2, eps=1e-5, weight_offset=1.0)
    elif norm_kind == "layer_affine":
        norm = Norm.layer(torch.randn(h) * 0.2 + 1.0, torch.randn(h) * 0.1, eps=1e-5)
    elif norm_kind == "grouped_2d":
        norm = Norm.rms(torch.randn(4, 8) * 0.2 + 1.0, eps=1e-5)
    elif norm_kind == "gated_silu":
        norm = Norm.rms(torch.randn(h) * 0.2 + 1.0).gated(torch.randn(b, sq, h))
    elif norm_kind == "gated_sigmoid_post":
        norm = Norm.layer(torch.randn(h) * 0.2 + 1.0).gated(
            torch.randn(b, sq, h), gate_type="sigmoid", norm_before_gate=False
        )
    elif norm_kind == "mod_b1h":
        norm = Norm.layer(eps=1e-5).modulated(
            torch.randn(b, 1, h) * 0.2, torch.randn(b, 1, h) * 0.1
        )
    elif norm_kind == "mod_1sh":
        norm = Norm.rms(eps=1e-5).modulated(
            torch.randn(1, sq, h) * 0.2, torch.randn(1, sq, h) * 0.1, scale_offset=0.0
        )
    elif norm_kind == "mod_bsh":
        norm = Norm.layer(torch.randn(h) + 1.0).modulated(
            torch.randn(b, sq, h) * 0.2, torch.randn(b, sq, h) * 0.1
        )
    elif norm_kind == "mod_indexed_1d":
        idx = torch.arange(b * sq, dtype=torch.int32) % 3
        norm = Norm.layer(eps=1e-5).modulated(
            torch.randn(3, h) * 0.2, torch.randn(3, h) * 0.1, indices=idx
        )
    else:
        idx2d = torch.arange(b * sq, dtype=torch.int64).view(b, sq) % 3
        norm = Norm.rms(torch.randn(h) + 1.0).modulated(
            torch.randn(3, h) * 0.2, torch.randn(3, h) * 0.1, indices=idx2d
        )

    common: dict[str, Any] = {
        "head_dim": 8,
        "kv_input": kv,
        "norm": norm,
        "q_bias": qb,
        "k_bias": kb,
        "v_bias": vb,
        "o_bias": ob,
        "cos": cos,
        "sin": sin,
        "kv_cos": kv_cos,
        "kv_sin": kv_sin,
        "attn_gate_weight": ag_w,
        "attn_gate_bias": ag_b,
        "is_causal": not cross_attn,
    }
    expected = _fp32_sdpa_oracle(x, qw, kw, vw, ow, **common)
    unchunked = projected_attention(x, qw, kw, vw, ow, **common)
    chunked = projected_attention(x, qw, kw, vw, ow, workspace_bytes=1, **common)
    torch.testing.assert_close(unchunked, expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(chunked, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("is_causal", "wl", "wr", "cross"),
    [
        (False, None, None, False),
        (True, None, None, False),
        (True, 5, None, False),
        (False, 4, 3, False),
        (False, 0, 0, False),
        (False, None, None, True),
        (False, 3, 2, True),
        (False, 0, 0, True),
    ],
)
def test_chunked_sdpa_masking_sinks_residuals_and_autograd_cpu(
    is_causal: bool,
    wl: int | None,
    wr: int | None,
    cross: bool,
) -> None:
    """Verify Q-chunked SDPA matches unchunked across masks, empty chunks, sinks, and grad."""
    torch.manual_seed(751)
    b, sq, sk, h = 2, 17, (7 if cross else 17), 32
    x = torch.randn(b, sq, h, requires_grad=True)
    kv = torch.randn(b, sk, h, requires_grad=True) if cross else None
    qw, kw, vw, ow, qb, kb, vb, ob = _make_weights(h, 4, 2, 8, h, seed=753)
    ag_w = (torch.randn(32, h) * 0.2).requires_grad_(True)
    ag_b = (torch.randn(32) * 0.05).requires_grad_(True)
    nw = (torch.randn(h) * 0.1 + 1.0).requires_grad_(True)
    sinks = torch.tensor([0.5, 4.0, -math.inf, -1.0], requires_grad=True)
    res = torch.randn(b, sq, h, requires_grad=True)
    res_gate = torch.randn(3, h, requires_grad=True)
    res_idx = torch.tensor([i % 3 for i in range(b * sq)], dtype=torch.int32)
    leaves = [
        t for t in (x, kv, qw, kw, vw, ow, ag_w, ag_b, nw, sinks, res, res_gate) if t is not None
    ]
    for t in leaves:
        t.requires_grad_(True)

    common: dict[str, Any] = {
        "head_dim": 8,
        "kv_input": kv,
        "norm": Norm.rms(nw, eps=1e-5, weight_offset=0.5),
        "q_bias": qb,
        "k_bias": kb,
        "v_bias": vb,
        "o_bias": ob,
        "is_causal": is_causal,
        "window_left": wl,
        "window_right": wr,
        "sinks": sinks,
        "attn_gate_weight": ag_w,
        "attn_gate_bias": ag_b,
        "residual": res,
        "residual_gate": res_gate,
        "residual_gate_indices": res_idx,
    }
    grad_out = torch.randn(b, sq, h)
    # Chunked autograd via default attention="auto" -> "sdpa"
    out_chunked = projected_attention(x, qw, kw, vw, ow, workspace_bytes=1, **common)
    out_chunked.backward(grad_out)
    grads_chunked = [t.grad.clone() for t in leaves if t.grad is not None]
    for t in leaves:
        t.grad = None

    out_ref = projected_attention(x, qw, kw, vw, ow, attention="sdpa", **common)
    out_ref.backward(grad_out)
    grads_ref = [t.grad.clone() for t in leaves if t.grad is not None]

    torch.testing.assert_close(out_chunked, out_ref, rtol=1e-4, atol=1e-4)
    assert len(grads_chunked) == len(leaves)
    for gc_t, gr_t in zip(grads_chunked, grads_ref, strict=True):
        torch.testing.assert_close(gc_t, gr_t, rtol=1e-4, atol=1e-4)

    # Inference aliasing safety: out aliases x and residual in chunked mode without clobbering.
    with torch.no_grad():
        x_det = x.detach().clone()
        buf = x_det.clone()
        common_inf = {
            **common,
            "kv_input": None if kv is None else kv.detach(),
            "norm": Norm.rms(nw.detach(), eps=1e-5, weight_offset=0.5),
            "sinks": sinks.detach(),
            "attn_gate_weight": ag_w.detach(),
            "attn_gate_bias": ag_b.detach(),
            "residual": buf,
            "residual_gate": res_gate.detach(),
        }
        exp_inf = projected_attention(
            buf.clone(),
            qw.detach(),
            kw.detach(),
            vw.detach(),
            ow.detach(),
            **{**common_inf, "residual": buf.clone()},
        )
        got_inf = projected_attention(
            buf,
            qw.detach(),
            kw.detach(),
            vw.detach(),
            ow.detach(),
            out=buf,
            workspace_bytes=1,
            **common_inf,
        )
        assert got_inf is buf
        torch.testing.assert_close(buf, exp_inf, rtol=1e-4, atol=1e-4)


def test_chunked_sdpa_empty_chunk_nan_sink_cpu() -> None:
    """Empty visible key chunks with NaN/+inf sinks propagate NaN identically to unchunked."""
    torch.manual_seed(777)
    x = torch.randn(1, 10, 16)
    kv = torch.randn(1, 2, 16)
    qw, kw, vw, ow, _, _, _, _ = _make_weights(16, 4, 2, 4, 16, seed=778, with_bias=False)
    sinks = torch.tensor([1.0, -math.inf, float("nan"), float("inf")])
    unchunked = projected_attention(
        x, qw, kw, vw, ow, head_dim=4, kv_input=kv, window_left=0, window_right=0, sinks=sinks
    )
    chunked = projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=4,
        kv_input=kv,
        window_left=0,
        window_right=0,
        sinks=sinks,
        workspace_bytes=1,
    )
    torch.testing.assert_close(chunked, unchunked, equal_nan=True, rtol=1e-5, atol=1e-5)


def test_attn_gate_weight_fp64_gradcheck_cpu() -> None:
    """Verify exact FP64 gradients through attn_gate_weight and attn_gate_bias."""
    torch.manual_seed(781)
    for out_dim in (2, 16):
        x = (torch.randn(1, 5, 16, dtype=torch.float64) * 0.3).requires_grad_(True)
        w = torch.randn(16, 16, dtype=torch.float64) * 0.3
        ag_w = (torch.randn(out_dim, 16, dtype=torch.float64) * 0.3).requires_grad_(True)
        ag_b = (torch.randn(out_dim, dtype=torch.float64) * 0.1).requires_grad_(True)

        def _fn(
            xt: torch.Tensor,
            gw: torch.Tensor,
            gb: torch.Tensor,
            weight: torch.Tensor = w,
        ) -> torch.Tensor:
            return projected_attention(
                xt,
                weight,
                weight,
                weight,
                weight,
                head_dim=8,
                is_causal=True,
                attn_gate_weight=gw,
                attn_gate_bias=gb,
                workspace_bytes=1,
            )

        assert torch.autograd.gradcheck(_fn, (x, ag_w, ag_b), eps=1e-6, atol=1e-4)


def test_attention_auto_unsupported_gpu_falls_back_to_sdpa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported GPU capability falls back to SDPA under auto, while piper rejects strictly."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA device")
    x = torch.randn(1, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.3
    w = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    nw = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    mock_cuda_target(monkeypatch, capability=(7, 5))
    # Dynamo cannot trace unittest.mock.Mock; use a plain callable for get_device_capability.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 5))
    mock_triton_driver(monkeypatch, backend="cuda", arch=75, device_index=x.device.index or 0)
    with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
        projected_attention(x, w, w, w, w, head_dim=64, attention="piper")
    with torch.no_grad():
        got = projected_attention(x, w, w, w, w, head_dim=64, norm=Norm.rms(nw), attention="auto")
        ref = projected_attention(x, w, w, w, w, head_dim=64, norm=Norm.rms(nw), attention="sdpa")
    torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# 2. GPU: attention="auto" (head_dim=72, head_dim=256, FP32, autograd)
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@_native_piper
@pytest.mark.parametrize("weight_kind", ["dense", "int8", "trellis"])
def test_gpu_head_dim_72_attention_auto_qkv_prepare_and_chunking(
    weight_kind: Literal["dense", "int8", "trellis"],
) -> None:
    """head_dim=72 resolves attention='auto' to SDPA with fused QK-Norm+RoPE & Q-chunking."""
    torch.manual_seed(811)
    # 4 * 72 = 288 -> use in_features=256 (multiple of 64 for ConvRot), q_out=288, kv_out=144,
    # and o_in=288 is not multiple of 64, so use q_heads=8, kv_heads=4 -> q_out=576 (mult of 64!).
    b, s, d_in, head_dim, q_heads, kv_heads = 2, 135, 576, 72, 8, 4
    x = torch.randn(b, s, d_in, device="cuda", dtype=torch.bfloat16) * 0.3
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_weights(
        d_in, q_heads, kv_heads, head_dim, d_in, device="cuda", dtype=torch.bfloat16, seed=813
    )
    ag_hp = torch.randn(q_heads, d_in, device="cuda", dtype=torch.bfloat16) * 0.05
    ag_b = torch.randn(q_heads, device="cuda", dtype=torch.bfloat16) * 0.02
    if weight_kind == "int8":
        qw, kw, vw, ow, ag_w = (
            ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (qw_hp, kw_hp, vw_hp, ow_hp, ag_hp)
        )
    elif weight_kind == "trellis":
        (qw, qw_hp), (kw, kw_hp), (vw, vw_hp), (ow, ow_hp), (ag_w, ag_hp) = (
            _make_trellis(w, seed=820 + i)
            for i, w in enumerate((qw_hp, kw_hp, vw_hp, ow_hp, ag_hp))
        )
    else:
        qw, kw, vw, ow, ag_w = qw_hp, kw_hp, vw_hp, ow_hp, ag_hp

    in_nw = torch.randn(d_in, device="cuda", dtype=torch.bfloat16) * 0.1
    qn_w = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    kn_w = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1
    cos, sin = make_rope(s, head_dim, device="cuda", dtype=torch.bfloat16)
    in_norm = Norm.rms(in_nw, eps=1e-6, weight_offset=1.0)
    q_norm = Norm.rms(qn_w, eps=1e-6, weight_offset=1.0)
    k_norm = Norm.rms(kn_w, eps=1e-6, weight_offset=1.0)

    with pytest.raises(ValueError, match="head_dim 64, 128, or 256"):
        projected_attention(x, qw, kw, vw, ow, head_dim=head_dim, attention="piper")

    with torch.inference_mode():
        with _CapturePiperOps() as cap, capture_triton_launches() as launched:
            out_unchunked = projected_attention(
                x,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                norm=in_norm,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm=q_norm,
                k_norm=k_norm,
                cos=cos,
                sin=sin,
                is_causal=True,
                attn_gate_weight=ag_w,
                attn_gate_bias=ag_b,
            )
            torch.cuda.synchronize()
        assert not any("piper_attention" in op or "_piper_" in op for op in cap.ops)
        assert any("prepare_attention_qkv" in op for op in cap.ops)
        assert any("qkv_prepare_kernel" in name for name in launched), launched
        if weight_kind != "dense":
            assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in name for name in launched)

        out_chunked = projected_attention(
            x,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            norm=in_norm,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm=q_norm,
            k_norm=k_norm,
            cos=cos,
            sin=sin,
            is_causal=True,
            attn_gate_weight=ag_w,
            attn_gate_bias=ag_b,
            workspace_bytes=256 * 1024,
        )
        ref = _fp32_sdpa_oracle(
            x,
            qw_hp,
            kw_hp,
            vw_hp,
            ow_hp,
            head_dim=head_dim,
            norm=in_norm,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm=q_norm,
            k_norm=k_norm,
            cos=cos,
            sin=sin,
            is_causal=True,
            attn_gate_weight=ag_hp,
            attn_gate_bias=ag_b,
        )
    tol = 2e-2 if weight_kind == "dense" else 8e-2
    torch.testing.assert_close(out_unchunked, ref, rtol=tol, atol=tol)
    torch.testing.assert_close(out_chunked, out_unchunked, rtol=1e-2, atol=1e-2)


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_attention_auto_fp32_and_autograd_resolve_to_sdpa() -> None:
    """attention='auto' resolves FP32 and active autograd on BF16 GPU cleanly to SDPA."""
    torch.manual_seed(831)
    x32 = torch.randn(1, 32, 256, device="cuda", dtype=torch.float32) * 0.3
    w32 = torch.randn(256, 256, device="cuda", dtype=torch.float32) * 0.1
    with torch.inference_mode(), _CapturePiperOps() as cap32:
        got32 = projected_attention(x32, w32, w32, w32, w32, head_dim=64)
    assert not any("piper_attention" in op for op in cap32.ops)
    ref32 = projected_attention(x32, w32, w32, w32, w32, head_dim=64, attention="sdpa")
    torch.testing.assert_close(got32, ref32)

    # BF16 head_dim=64 with requires_grad=True resolves auto -> sdpa and supports backward.
    x_bf = (torch.randn(1, 32, 256, device="cuda", dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    w_bf = (torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    nw = (torch.randn(256, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    ag_w = (torch.randn(4, 256, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    out = projected_attention(
        x_bf,
        w_bf,
        w_bf,
        w_bf,
        w_bf,
        head_dim=64,
        norm=Norm.rms(nw, weight_offset=1.0),
        attn_gate_weight=ag_w,
        is_causal=True,
    )
    out.sum().backward()
    for t in (x_bf, w_bf, nw, ag_w):
        assert t.grad is not None
        assert torch.isfinite(t.grad).all()


# ---------------------------------------------------------------------------
# 3. GPU: ConvRot INT8 fast path with norm + attn_gate_weight
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@_convrot_dense
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("gate_kind", ["per_head", "elementwise"])
def test_gpu_convrot_int8_fast_path_norm_and_attn_gate_weight(
    head_dim: int,
    gate_kind: Literal["per_head", "elementwise"],
) -> None:
    """Verify int8_piper fuses pre-attention norm once and projects attn_gate_weight from q_in."""
    torch.manual_seed(851 + head_dim)
    b, s, q_heads, kv_heads = 2, 192, 4, 2
    dim = q_heads * head_dim
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.35
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_weights(
        dim, q_heads, kv_heads, head_dim, dim, device="cuda", dtype=torch.bfloat16, seed=853
    )
    ag_out = q_heads if gate_kind == "per_head" else dim
    ag_hp = torch.randn(ag_out, dim, device="cuda", dtype=torch.bfloat16) * 0.08
    ag_b = torch.randn(ag_out, device="cuda", dtype=torch.bfloat16) * 0.05
    qw, kw, vw, ow, ag_w = (
        ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (qw_hp, kw_hp, vw_hp, ow_hp, ag_hp)
    )
    in_nw = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1
    mod_scale = torch.randn(b, 1, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    mod_shift = torch.randn(b, 1, dim, device="cuda", dtype=torch.bfloat16) * 0.05
    in_norm = Norm.layer(in_nw, eps=1e-5, weight_offset=1.0).modulated(mod_scale, mod_shift)
    qn = Norm.rms(
        torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1, weight_offset=1.0
    )
    kn = Norm.rms(
        torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1, weight_offset=1.0
    )
    cos, sin = make_rope(s, head_dim, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        # Default workspace_bytes (512 MiB) fits materialized gate -> stays on int8_piper fast path.
        with _CapturePiperOps() as cap, capture_triton_launches() as launched:
            out_fast = projected_attention(
                x,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                norm=in_norm,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm=qn,
                k_norm=kn,
                cos=cos,
                sin=sin,
                is_causal=True,
                attn_gate_weight=ag_w,
                attn_gate_bias=ag_b,
            )
            torch.cuda.synchronize()
        assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap.ops)
        assert not any("prepare_attention_qkv" in op for op in cap.ops)
        # Pre-norm fused into ConvRot INT8 prep (1 launch) + fused attn_gate into o_proj prep.
        assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in n for n in launched)
        assert not any(n == "norm_kernel" for n in launched), launched

        ref = _fp32_sdpa_oracle(
            x,
            qw_hp,
            kw_hp,
            vw_hp,
            ow_hp,
            head_dim=head_dim,
            norm=in_norm,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm=qn,
            k_norm=kn,
            cos=cos,
            sin=sin,
            is_causal=True,
            attn_gate_weight=ag_hp,
            attn_gate_bias=ag_b,
        )
        torch.testing.assert_close(out_fast, ref, rtol=8e-2, atol=8e-2)

        # Tight workspace_bytes=1 routes dense attn_gate_weight to Q-chunked general path!
        with _CapturePiperOps() as cap_tight:
            out_tight = projected_attention(
                x,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                norm=in_norm,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm=qn,
                k_norm=kn,
                cos=cos,
                sin=sin,
                is_causal=True,
                attn_gate_weight=ag_w,
                attn_gate_bias=ag_b,
                workspace_bytes=1,
            )
        assert not any("convrot_int8_piper" in op for op in cap_tight.ops)
        assert any("piper_attention" in op for op in cap_tight.ops)
        torch.testing.assert_close(out_tight, ref, rtol=8e-2, atol=8e-2)

        # Mixed group_size (w.q gs=64, w.k gs=256) + norm stays safe and accurate on int8_piper.
        kw_256 = ConvRotInt8Tensor.from_hp(kw_hp, group_size=256)
        out_mix_gs = projected_attention(
            x,
            qw,
            kw_256,
            vw,
            ow,
            head_dim=head_dim,
            norm=in_norm,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm=qn,
            k_norm=kn,
            cos=cos,
            sin=sin,
            is_causal=True,
        )
        ref_no_gate = _fp32_sdpa_oracle(
            x,
            qw_hp,
            kw_hp,
            vw_hp,
            ow_hp,
            head_dim=head_dim,
            norm=in_norm,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm=qn,
            k_norm=kn,
            cos=cos,
            sin=sin,
            is_causal=True,
        )
        torch.testing.assert_close(out_mix_gs, ref_no_gate, rtol=8e-2, atol=8e-2)

        # Mixed unquantized attn_gate_weight cleanly falls back to general path.
        with _CapturePiperOps() as cap_mix_ag:
            out_mix_ag = projected_attention(
                x,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                norm=in_norm,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm=qn,
                k_norm=kn,
                cos=cos,
                sin=sin,
                is_causal=True,
                attn_gate_weight=ag_hp,
                attn_gate_bias=ag_b,
            )
        assert not any("convrot_int8_piper" in op for op in cap_mix_ag.ops)
        torch.testing.assert_close(out_mix_ag, ref, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
@_convrot_dense
def test_gpu_convrot_int8_fast_path_norm_and_attn_gate_weight_compile_and_graph() -> None:
    """Verify int8_piper + norm + attn_gate_weight compiles in 1 frame & replays CUDA graph."""
    torch.manual_seed(871)
    dim, head_dim = 512, 128
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_weights(
        dim, 4, 2, head_dim, dim, device="cuda", dtype=torch.bfloat16, seed=873
    )
    ag_hp = torch.randn(4, dim, device="cuda", dtype=torch.bfloat16) * 0.08
    qw, kw, vw, ow, ag_w = (
        ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (qw_hp, kw_hp, vw_hp, ow_hp, ag_hp)
    )
    in_nw = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1
    in_norm = Norm.rms(in_nw, eps=1e-6, weight_offset=1.0)
    qn = Norm.rms(torch.ones(head_dim, device="cuda", dtype=torch.bfloat16), eps=1e-5)
    kn = Norm.rms(torch.ones(head_dim, device="cuda", dtype=torch.bfloat16), eps=1e-5)

    def _run(inp: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return projected_attention(
            inp,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            norm=in_norm,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm=qn,
            k_norm=kn,
            cos=c,
            sin=s,
            is_causal=True,
            attn_gate_weight=ag_w,
        )

    counter = CompileCounterWithBackend("inductor")
    torch._dynamo.reset()
    try:
        compiled = torch.compile(_run, backend=counter, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            warmup_frames = 0
            for idx, seq in enumerate((136, 192, 256)):
                x = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.3
                c, s = make_rope(seq, head_dim, device="cuda")
                torch.testing.assert_close(compiled(x, c, s), _run(x, c, s), rtol=2e-2, atol=2e-2)
                if idx == 0:
                    warmup_frames = counter.frame_count
            assert warmup_frames == 1
            assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()

    # CUDA Graph capture + replay with in-place input & norm-weight mutation
    x_buf = torch.randn(1, 128, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    nw_buf = in_nw.clone()
    norm_g = Norm.rms(nw_buf, eps=1e-6, weight_offset=1.0)
    c_g, s_g = make_rope(128, head_dim, device="cuda")
    out_buf = torch.empty_like(x_buf)
    with torch.inference_mode():
        projected_attention(
            x_buf,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            norm=norm_g,
            q_norm=qn,
            k_norm=kn,
            cos=c_g,
            sin=s_g,
            attn_gate_weight=ag_w,
            out=out_buf,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            projected_attention(
                x_buf,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                norm=norm_g,
                q_norm=qn,
                k_norm=kn,
                cos=c_g,
                sin=s_g,
                attn_gate_weight=ag_w,
                out=out_buf,
            )
        x_buf.copy_(torch.randn_like(x_buf) * 0.3)
        nw_buf.copy_(torch.randn_like(nw_buf) * 0.2)
        out_buf.zero_()
        graph.replay()
        expected = projected_attention(
            x_buf,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            norm=norm_g,
            q_norm=qn,
            k_norm=kn,
            cos=c_g,
            sin=s_g,
            attn_gate_weight=ag_w,
        )
        torch.testing.assert_close(out_buf, expected, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 4. GPU: head_dim=256 (INT8, Trellis, Dense) + Q-chunking + Peak VRAM + Compile
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@_native_piper
@pytest.mark.parametrize("weight_kind", ["dense", "int8", "trellis"])
@pytest.mark.parametrize("gate_kind", ["per_head", "elementwise"])
def test_gpu_head_dim_256_modernized_general_path_parity_and_kernels(
    weight_kind: Literal["dense", "int8", "trellis"],
    gate_kind: Literal["per_head", "elementwise"],
) -> None:
    """D=256 with norm + weight_offset + attn_gate_weight + workspace_bytes hits fused kernels."""
    torch.manual_seed(911 + int(gate_kind == "elementwise"))
    b, s, head_dim, q_heads, kv_heads = 2, 197, 256, 4, 2
    dim = q_heads * head_dim  # 1024
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.35
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_weights(
        dim, q_heads, kv_heads, head_dim, dim, device="cuda", dtype=torch.bfloat16, seed=913
    )
    ag_out = q_heads if gate_kind == "per_head" else dim
    ag_hp = torch.randn(ag_out, dim, device="cuda", dtype=torch.bfloat16) * 0.08
    ag_b = torch.randn(ag_out, device="cuda", dtype=torch.bfloat16) * 0.03
    if weight_kind == "int8":
        qw, kw, vw, ow, ag_w = (
            ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (qw_hp, kw_hp, vw_hp, ow_hp, ag_hp)
        )
    elif weight_kind == "trellis":
        (qw, qw_hp), (kw, kw_hp), (vw, vw_hp), (ow, ow_hp), (ag_w, ag_hp) = (
            _make_trellis(w, seed=920 + i)
            for i, w in enumerate((qw_hp, kw_hp, vw_hp, ow_hp, ag_hp))
        )
    else:
        qw, kw, vw, ow, ag_w = qw_hp, kw_hp, vw_hp, ow_hp, ag_hp

    in_norm = Norm.rms(
        torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1, eps=1e-6, weight_offset=1.0
    )
    # Non-contiguous [::2] norm weights exercise clean contiguous adaptation for qkv_prepare.
    qn_w = (torch.randn(2 * head_dim, device="cuda", dtype=torch.bfloat16) * 0.1)[::2]
    kn_w = (torch.randn(2 * head_dim, device="cuda", dtype=torch.float32) * 0.1)[::2]
    q_norm = Norm.rms(qn_w, eps=1e-6, weight_offset=1.0)
    k_norm = Norm.rms(kn_w, eps=1e-6, weight_offset=1.0)
    cos, sin = make_rope(s, 128, device="cuda", dtype=torch.bfloat16)
    sinks = torch.tensor([0.5, 10.0, -math.inf, -1.0], device="cuda", dtype=torch.float32)

    common: dict[str, Any] = {
        "head_dim": head_dim,
        "norm": in_norm,
        "q_bias": qb,
        "k_bias": kb,
        "v_bias": vb,
        "o_bias": ob,
        "q_norm": q_norm,
        "k_norm": k_norm,
        "cos": cos,
        "sin": sin,
        "is_causal": True,
        "sinks": sinks,
        "attn_gate_weight": ag_w,
        "attn_gate_bias": ag_b,
    }
    with torch.inference_mode():
        # Unchunked: 1 joint qkv_prepare launch + 1 D=256 piper_attention launch.
        with _CapturePiperOps() as cap_u, capture_triton_launches() as launched_u:
            out_unchunked = projected_attention(x, qw, kw, vw, ow, **common)
            torch.cuda.synchronize()
        assert any("piper_attention" in op for op in cap_u.ops)
        assert any("prepare_attention_qkv" in op for op in cap_u.ops)
        assert sum("qkv_prepare_kernel" in n for n in launched_u) == 1, launched_u
        if weight_kind != "dense":
            assert (
                sum("convrot_int8_norm_rotate_quantize_rows_kernel" in n for n in launched_u) >= 2
            )

        # Chunked (workspace_bytes=1 -> 64-row chunks: 64, 64, 64, 5 -> 4 chunks!).
        with _CapturePiperOps() as cap_c, capture_triton_launches() as launched_c:
            out_chunked = projected_attention(x, qw, kw, vw, ow, workspace_bytes=1, **common)
            torch.cuda.synchronize()
        assert sum("piper_attention" in op for op in cap_c.ops) == 4, cap_c.ops
        # 1 K prepare_attention_qkv + 4 Q chunk prepare_attention_qkv = 5 launches.
        assert sum("qkv_prepare_kernel" in n for n in launched_c) == 5, launched_c
        if weight_kind != "dense":
            # 1 shared pre-norm prepare_input + 4 fused o_proj gated prepares = 5 launches.
            assert (
                sum("convrot_int8_norm_rotate_quantize_rows_kernel" in n for n in launched_c) == 5
            ), launched_c

        ref = _fp32_sdpa_oracle(
            x,
            qw_hp,
            kw_hp,
            vw_hp,
            ow_hp,
            **{**common, "attn_gate_weight": ag_hp},
        )
    torch.testing.assert_close(out_unchunked, ref, rtol=9e-2, atol=9e-2)
    torch.testing.assert_close(out_chunked, out_unchunked, rtol=2e-2, atol=2e-2)


@_gpu
@pytest.mark.gpu
@_native_piper
@pytest.mark.parametrize(
    ("is_causal", "wl", "wr", "cross"),
    [
        (False, None, None, False),
        (True, None, None, False),
        (True, 72, None, False),
        (False, 50, 40, False),
        (False, 0, 0, False),
        (False, None, None, True),
        (False, 45, 30, True),
        (False, 0, 0, True),
    ],
)
def test_gpu_piper_q_chunking_masks_cross_sinks_and_residuals(
    is_causal: bool,
    wl: int | None,
    wr: int | None,
    cross: bool,
) -> None:
    """Verify Q-chunked D=256 piper_attention parity across all mask/cross/sink/residual combos."""
    torch.manual_seed(941)
    b, sq, sk, head_dim, q_heads, kv_heads = 2, 195, (131 if cross else 195), 256, 4, 2
    dim = q_heads * head_dim
    x = torch.randn(b, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    kv = torch.randn(b, sk, dim, device="cuda", dtype=torch.bfloat16) * 0.3 if cross else None
    qw, kw, vw, ow, qb, kb, vb, ob = _make_weights(
        dim, q_heads, kv_heads, head_dim, dim, device="cuda", dtype=torch.bfloat16, seed=943
    )
    cos, sin = make_rope(sq, head_dim, device="cuda", dtype=torch.bfloat16)
    kv_cos, kv_sin = (
        make_rope(sk, head_dim, device="cuda", dtype=torch.bfloat16) if cross else (None, None)
    )
    sinks = torch.tensor([1.0, 12.0, -math.inf, 0.0], device="cuda", dtype=torch.float32)
    res = torch.randn(b, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.2
    res_gate = torch.randn(b, 1, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    in_norm = Norm.rms(
        torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0, eps=1e-5
    ).modulated(torch.randn(b, 1, dim, device="cuda", dtype=torch.bfloat16) * 0.1)

    common: dict[str, Any] = {
        "head_dim": head_dim,
        "kv_input": kv,
        "norm": in_norm,
        "q_bias": qb,
        "k_bias": kb,
        "v_bias": vb,
        "o_bias": ob,
        "cos": cos,
        "sin": sin,
        "kv_cos": kv_cos,
        "kv_sin": kv_sin,
        "is_causal": is_causal,
        "window_left": wl,
        "window_right": wr,
        "sinks": sinks,
        "residual": res,
        "residual_gate": res_gate,
    }
    with torch.inference_mode():
        res_out = res.clone()
        out_chunked = projected_attention(
            x, qw, kw, vw, ow, out=res_out, workspace_bytes=1, **common
        )
        assert out_chunked is res_out
        out_unchunked = projected_attention(x, qw, kw, vw, ow, **common)
        ref_sdpa = _fp32_sdpa_oracle(x, qw, kw, vw, ow, **common)
    torch.testing.assert_close(out_chunked, out_unchunked, rtol=4e-2, atol=4e-2)
    torch.testing.assert_close(out_chunked, ref_sdpa, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
@_native_piper
@pytest.mark.parametrize("weight_kind", ["int8", "trellis"])
def test_gpu_head_dim_256_workspace_bytes_bounds_peak_vram(
    weight_kind: Literal["int8", "trellis"],
) -> None:
    """Verify tight workspace_bytes substantially lowers peak VRAM on long D=256 ConvRot prefill."""
    torch.manual_seed(961)
    # B=1, S=8192, q_heads=8, kv_heads=2, head_dim=256 -> q_width=2048.
    # Keeps weight/Trellis-encoder footprint small (2048x2048) while unchunked Q + Q_prep +
    # attn_out + elementwise attn_gate + o_prep ~ 144 MiB drops to ~5 MiB at workspace_bytes=8 MiB.
    b, s, q_heads, kv_heads, head_dim = 1, 8192, 8, 2, 256
    dim = q_heads * head_dim  # 2048
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.2
    qw_hp, kw_hp, vw_hp, ow_hp, _, _, _, _ = _make_weights(
        dim,
        q_heads,
        kv_heads,
        head_dim,
        dim,
        device="cuda",
        dtype=torch.bfloat16,
        seed=963,
        with_bias=False,
    )
    ag_hp = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.05
    if weight_kind == "int8":
        qw, kw, vw, ow, ag_w = (
            ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (qw_hp, kw_hp, vw_hp, ow_hp, ag_hp)
        )
    else:
        (qw, _), (kw, _), (vw, _), (ow, _), (ag_w, _) = (
            _make_trellis(w, seed=970 + i)
            for i, w in enumerate((qw_hp, kw_hp, vw_hp, ow_hp, ag_hp))
        )
    del qw_hp, kw_hp, vw_hp, ow_hp, ag_hp

    in_norm = Norm.rms(
        torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1, weight_offset=1.0
    )
    q_norm = Norm.rms(
        torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1, weight_offset=1.0
    )
    k_norm = Norm.rms(
        torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1, weight_offset=1.0
    )
    cos, sin = make_rope(s, head_dim, device="cuda", dtype=torch.bfloat16)
    out_buf = torch.empty_like(x)
    kw_args: dict[str, Any] = {
        "head_dim": head_dim,
        "norm": in_norm,
        "q_norm": q_norm,
        "k_norm": k_norm,
        "cos": cos,
        "sin": sin,
        "is_causal": True,
        "attn_gate_weight": ag_w,
        "out": out_buf,
    }

    with torch.inference_mode():
        # Warmup kernels before measuring peak allocations.
        projected_attention(x, qw, kw, vw, ow, workspace_bytes=8 * 1024 * 1024, **kw_args)
        projected_attention(x, qw, kw, vw, ow, workspace_bytes=1024 * 1024 * 1024, **kw_args)
        torch.cuda.synchronize()

        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        base_u = torch.cuda.memory_allocated()
        out_u = projected_attention(
            x, qw, kw, vw, ow, workspace_bytes=1024 * 1024 * 1024, **kw_args
        ).clone()
        torch.cuda.synchronize()
        peak_unchunked = torch.cuda.max_memory_allocated() - base_u

        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        base_c = torch.cuda.memory_allocated()
        out_c = projected_attention(
            x, qw, kw, vw, ow, workspace_bytes=8 * 1024 * 1024, **kw_args
        ).clone()
        torch.cuda.synchronize()
        peak_chunked = torch.cuda.max_memory_allocated() - base_c

    torch.testing.assert_close(out_c, out_u, rtol=2e-2, atol=2e-2)
    # Chunking must save at least 60 MiB of peak scratch on this 8192-token D=256 prefill.
    assert peak_unchunked - peak_chunked >= 60 * 1024 * 1024, (
        f"expected >= 60 MiB peak VRAM savings ({weight_kind}), got "
        f"unchunked={peak_unchunked / 1e6:.1f} MB vs chunked={peak_chunked / 1e6:.1f} MB"
    )


@_gpu
@pytest.mark.gpu
@_native_piper
@pytest.mark.parametrize("weight_kind", ["int8", "trellis"])
def test_gpu_head_dim_256_dynamic_compile_single_frame(
    weight_kind: Literal["int8", "trellis"],
) -> None:
    """D=256 ConvRot INT8 & Trellis with norm + attn_gate_weight compiles in 1 dynamic frame."""
    torch.manual_seed(981)
    dim, head_dim, q_heads, kv_heads = 1024, 256, 4, 2
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_weights(
        dim, q_heads, kv_heads, head_dim, dim, device="cuda", dtype=torch.bfloat16, seed=983
    )
    ag_hp = torch.randn(q_heads, dim, device="cuda", dtype=torch.bfloat16) * 0.08
    if weight_kind == "int8":
        qw, kw, vw, ow, ag_w = (
            ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (qw_hp, kw_hp, vw_hp, ow_hp, ag_hp)
        )
    else:
        (qw, _), (kw, _), (vw, _), (ow, _), (ag_w, _) = (
            _make_trellis(w, seed=990 + i)
            for i, w in enumerate((qw_hp, kw_hp, vw_hp, ow_hp, ag_hp))
        )
    in_norm = Norm.rms(
        torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1, weight_offset=1.0
    )
    q_norm = Norm.rms(
        torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1, weight_offset=1.0
    )
    k_norm = Norm.rms(
        torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1, weight_offset=1.0
    )

    def _run(inp: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return projected_attention(
            inp,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            norm=in_norm,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm=q_norm,
            k_norm=k_norm,
            cos=c,
            sin=s,
            is_causal=True,
            attn_gate_weight=ag_w,
        )

    counter = CompileCounterWithBackend("inductor")
    torch._dynamo.reset()
    try:
        compiled = torch.compile(_run, backend=counter, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            warmup_frames = 0
            for idx, seq in enumerate((128, 193, 256)):
                x = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.3
                c, s = make_rope(seq, head_dim, device="cuda", dtype=torch.bfloat16)
                torch.testing.assert_close(compiled(x, c, s), _run(x, c, s), rtol=2e-2, atol=2e-2)
                if idx == 0:
                    warmup_frames = counter.frame_count
            assert warmup_frames == 1
            assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_general_path_prematerialized_attn_gate_fuses_into_o_proj() -> None:
    """Pre-materialized attn_gate on general ConvRot path fuses into o_proj ConvRot prep."""
    torch.manual_seed(991)
    dim, head_dim, q_heads, kv_heads = 1024, 256, 4, 2
    x = torch.randn(1, 130, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    qw_hp, kw_hp, vw_hp, ow_hp, _, _, _, _ = _make_weights(
        dim,
        q_heads,
        kv_heads,
        head_dim,
        dim,
        device="cuda",
        dtype=torch.bfloat16,
        seed=993,
        with_bias=False,
    )
    qw, kw, vw, ow = (
        ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (qw_hp, kw_hp, vw_hp, ow_hp)
    )
    gate = (torch.randn(1, q_heads, 130, 1, device="cuda", dtype=torch.bfloat16) * 2.0).transpose(
        1, 2
    )
    with torch.inference_mode():
        with capture_triton_launches() as launched:
            out = projected_attention(x, qw, kw, vw, ow, head_dim=head_dim, attn_gate=gate)
            torch.cuda.synchronize()
        assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in n for n in launched), launched
        ref = _fp32_sdpa_oracle(x, qw_hp, kw_hp, vw_hp, ow_hp, head_dim=head_dim, attn_gate=gate)
    torch.testing.assert_close(out, ref, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
@_convrot_dense
def test_gpu_sparse_convrot_int8_with_norm_and_attn_gate_weight() -> None:
    """Verify sparse int8_piper fast path supports both pre-attention norm and attn_gate_weight."""
    torch.manual_seed(997)
    dim, head_dim, heads = 512, 128, 4
    x = torch.randn(1, 192, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    qw_hp, kw_hp, vw_hp, ow_hp, _, _, _, _ = _make_weights(
        dim,
        heads,
        heads,
        head_dim,
        dim,
        device="cuda",
        dtype=torch.bfloat16,
        seed=998,
        with_bias=False,
    )
    cg_hp = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.08
    ag_hp = torch.randn(heads, dim, device="cuda", dtype=torch.bfloat16) * 0.08
    qw, kw, vw, ow, cg_w, ag_w = (
        ConvRotInt8Tensor.from_hp(w, group_size=64)
        for w in (qw_hp, kw_hp, vw_hp, ow_hp, cg_hp, ag_hp)
    )
    in_norm = Norm.rms(
        torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1, weight_offset=1.0
    )
    cos, sin = make_rope(192, head_dim, device="cuda", dtype=torch.bfloat16)
    sp = SparsePiperConfig((0.5, 0.5, 1.0, 1.0), routing="minmax")

    with torch.inference_mode():
        with _CapturePiperOps() as cap:
            out_fast = projected_attention(
                x,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                norm=in_norm,
                cos=cos,
                sin=sin,
                sparse=sp,
                sparse_key_blocks=2,
                coarse_gate_weight=cg_w,
                coarse_scale=head_dim**-0.5,
                attn_gate_weight=ag_w,
                workspace_bytes=1,
            )
        assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap.ops)
        out_gen = projected_attention(
            x,
            qw_hp,
            kw_hp,
            vw_hp,
            ow_hp,
            head_dim=head_dim,
            norm=in_norm,
            cos=cos,
            sin=sin,
            sparse=sp,
            sparse_key_blocks=2,
            coarse_gate_weight=cg_hp,
            coarse_scale=head_dim**-0.5,
            attn_gate_weight=ag_hp,
        )
    torch.testing.assert_close(out_fast, out_gen, rtol=8e-2, atol=8e-2)


# ---------------------------------------------------------------------------
# 6. Pass 2 regression tests: neg views, compile on unsupported GPU, dynamic
#    cross-attention, B>1 chunked mod fusion, autocast, grouped norm, SDPA mask
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@_convrot_dense
@pytest.mark.parametrize("path", ["int8_piper", "general_d256"])
def test_gpu_compile_neg_views_qk_norm_and_rope(
    path: Literal["int8_piper", "general_d256"],
) -> None:
    """Negated q_norm/k_norm/cos/sin views must match eager under torch.compile."""
    torch.manual_seed(1001)
    head_dim = 128 if path == "int8_piper" else 256
    dim = 4 * head_dim
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_weights(
        dim, 4, 2, head_dim, dim, device="cuda", dtype=torch.bfloat16, seed=1003
    )
    if path == "int8_piper":
        qw, kw, vw, ow = (
            ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (qw_hp, kw_hp, vw_hp, ow_hp)
        )
    else:
        qw, kw, vw, ow = qw_hp, kw_hp, vw_hp, ow_hp

    qn_base = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    kn_base = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    qn_neg = Norm.rms(torch.ops.aten._neg_view(qn_base), eps=1e-5)
    kn_neg = Norm.rms(torch.ops.aten._neg_view(kn_base), eps=1e-5)

    def _run(inp: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return projected_attention(
            inp,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm=qn_neg,
            k_norm=kn_neg,
            cos=c,
            sin=s,
            is_causal=True,
        )

    torch._dynamo.reset()
    try:
        compiled = torch.compile(_run, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            x = torch.randn(1, 136, dim, device="cuda", dtype=torch.bfloat16) * 0.3
            c, s = make_rope(136, head_dim, device="cuda", dtype=torch.bfloat16)
            c_neg = torch.ops.aten._neg_view(c)
            s_neg = torch.ops.aten._neg_view(s)
            torch.testing.assert_close(
                compiled(x, c_neg, s_neg), _run(x, c_neg, s_neg), rtol=2e-2, atol=2e-2
            )
    finally:
        torch._dynamo.reset()


@_gpu
@pytest.mark.gpu
def test_gpu_compile_unsupported_gpu_auto_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unsupported GPU under torch.compile + attention='auto' falls back to SDPA/reference norm."""
    torch.manual_seed(1011)
    dim, head_dim = 128, 64
    x = torch.randn(1, 16, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    w = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    in_nw = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    qn_w = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    cos, sin = make_rope(16, head_dim, device="cuda", dtype=torch.bfloat16)
    mock_cuda_target(monkeypatch, capability=(7, 5))
    # Dynamo cannot trace unittest.mock.Mock; use a plain callable for get_device_capability.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 5))
    mock_triton_driver(monkeypatch, backend="cuda", arch=75, device_index=x.device.index or 0)

    def _run(inp: torch.Tensor) -> torch.Tensor:
        return projected_attention(
            inp,
            w,
            w,
            w,
            w,
            head_dim=head_dim,
            norm=Norm.rms(in_nw, eps=1e-5),
            q_norm=Norm.rms(qn_w, eps=1e-5),
            cos=cos,
            sin=sin,
            attention="auto",
        )

    counter = CompileCounterWithBackend("eager")
    torch._dynamo.reset()
    try:
        compiled = torch.compile(_run, backend=counter, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            with capture_triton_launches() as launched:
                got = compiled(x)
            assert launched == [], launched
            ref = projected_attention(
                x,
                w,
                w,
                w,
                w,
                head_dim=head_dim,
                norm=Norm.rms(in_nw, eps=1e-5),
                q_norm=Norm.rms(qn_w, eps=1e-5),
                cos=cos,
                sin=sin,
                attention="sdpa",
            )
            torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)
            assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_dynamic_compile_cross_attention_qk_norm_single_frame() -> None:
    """Dynamic compile of cross-attention with Q/K norm must not recompile on seq_q != seq_kv."""
    torch.manual_seed(1021)
    dim, head_dim = 512, 256
    qw, kw, vw, ow, _, _, _, _ = _make_weights(
        dim, 2, 2, head_dim, dim, device="cuda", dtype=torch.bfloat16, seed=1023, with_bias=False
    )
    qn = Norm.rms(torch.ones(head_dim, device="cuda", dtype=torch.bfloat16), eps=1e-5)
    kn = Norm.rms(torch.ones(head_dim, device="cuda", dtype=torch.bfloat16), eps=1e-5)

    def _run(q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        return projected_attention(
            q_in, qw, kw, vw, ow, head_dim=head_dim, kv_input=kv_in, q_norm=qn, k_norm=kn
        )

    counter = CompileCounterWithBackend("inductor")
    torch._dynamo.reset()
    try:
        compiled = torch.compile(_run, backend=counter, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            for sq, sk in ((128, 64), (128, 128), (192, 96)):
                q_in = torch.randn(1, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.3
                kv_in = torch.randn(1, sk, dim, device="cuda", dtype=torch.bfloat16) * 0.3
                torch.testing.assert_close(
                    compiled(q_in, kv_in), _run(q_in, kv_in), rtol=2e-2, atol=2e-2
                )
            assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()


@_gpu
@pytest.mark.gpu
@_convrot_dense
def test_gpu_chunked_b2_modulated_norm_stays_fused_and_autocast_safe() -> None:
    """Verify B>1 chunked (B, S, H) mod norm stays fused and autocast does not crash with norm."""
    torch.manual_seed(1031)
    # 1) B=2 chunked ConvRot cross-attention with (B, S, H) modulated norm hits fused ConvRot norm.
    b, sq, sk, head_dim, q_heads, kv_heads = 2, 132, 68, 256, 4, 2
    dim = q_heads * head_dim
    x = torch.randn(b, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    kv = torch.randn(b, sk, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    qw_hp, kw_hp, vw_hp, ow_hp, _, _, _, _ = _make_weights(
        dim,
        q_heads,
        kv_heads,
        head_dim,
        dim,
        device="cuda",
        dtype=torch.bfloat16,
        seed=1033,
        with_bias=False,
    )
    qw, kw, vw, ow = (
        ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (qw_hp, kw_hp, vw_hp, ow_hp)
    )
    ms = torch.randn(b, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.1
    msh = torch.randn(b, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.05
    mod_norm = Norm.rms(
        torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0, eps=1e-5
    ).modulated(ms, msh)

    with torch.inference_mode():
        with capture_triton_launches() as launched_q:
            out_q = projected_attention(
                x, qw, kw, vw, ow, head_dim=head_dim, kv_input=kv, norm=mod_norm, workspace_bytes=1
            )
            torch.cuda.synchronize()
        assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in n for n in launched_q), (
            launched_q
        )
        ref_q = _fp32_sdpa_oracle(
            x, qw_hp, kw_hp, vw_hp, ow_hp, head_dim=head_dim, kv_input=kv, norm=mod_norm
        )
        torch.testing.assert_close(out_q, ref_q, rtol=8e-2, atol=8e-2)

        # Unquantized B=2 chunked (B, S, H) mod norm hits fused Triton norm_kernel.
        with capture_triton_launches() as launched_d:
            out_d = projected_attention(
                x,
                qw_hp,
                kw_hp,
                vw_hp,
                ow_hp,
                head_dim=head_dim,
                kv_input=kv,
                norm=mod_norm,
                workspace_bytes=1,
            )
            torch.cuda.synchronize()
        assert any(n == "norm_kernel" for n in launched_d), launched_d
        torch.testing.assert_close(out_d, ref_q, rtol=6e-2, atol=6e-2)

        # 2) BF16 ConvRot INT8 + norm inside FP16 autocast succeeds on both int8_piper & D=256.
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out_d256_ac = projected_attention(
                x, qw, kw, vw, ow, head_dim=head_dim, kv_input=kv, norm=mod_norm, workspace_bytes=1
            )
        assert out_d256_ac.dtype is torch.bfloat16
        torch.testing.assert_close(out_d256_ac, out_q, rtol=1e-2, atol=1e-2)

        qw128_hp, kw128_hp, vw128_hp, ow128_hp, _, _, _, _ = _make_weights(
            512, 4, 2, 128, 512, device="cuda", dtype=torch.bfloat16, seed=1035, with_bias=False
        )
        qw128, kw128, vw128, ow128 = (
            ConvRotInt8Tensor.from_hp(w, group_size=64)
            for w in (qw128_hp, kw128_hp, vw128_hp, ow128_hp)
        )
        x128 = torch.randn(1, 128, 512, device="cuda", dtype=torch.bfloat16) * 0.3
        n128 = Norm.rms(torch.ones(512, device="cuda", dtype=torch.bfloat16), eps=1e-5)
        out_fast_no_ac = projected_attention(
            x128, qw128, kw128, vw128, ow128, head_dim=128, norm=n128
        )
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out_fast_ac = projected_attention(
                x128, qw128, kw128, vw128, ow128, head_dim=128, norm=n128
            )
        assert out_fast_ac.dtype is torch.bfloat16
        torch.testing.assert_close(out_fast_ac, out_fast_no_ac, rtol=1e-2, atol=1e-2)


@_gpu
@pytest.mark.gpu
@_convrot_dense
def test_gpu_grouped_norm_prepared_chunking_and_aliased_out() -> None:
    """Verify 2-D grouped [G, D] norm, PreparedActivation chunking, and chunked out aliasing."""
    torch.manual_seed(1041)
    # 1) 2-D grouped [G, D] norm on both int8_piper (D=128) and general D=256.
    for head_dim, groups, gdim in ((128, 4, 128), (256, 8, 128)):
        dim = groups * gdim
        x = torch.randn(1, 130, dim, device="cuda", dtype=torch.bfloat16) * 0.3
        qw_hp, kw_hp, vw_hp, ow_hp, _, _, _, _ = _make_weights(
            dim,
            dim // head_dim,
            2,
            head_dim,
            dim,
            device="cuda",
            dtype=torch.bfloat16,
            seed=1043 + head_dim,
            with_bias=False,
        )
        qw, kw, vw, ow = (
            ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (qw_hp, kw_hp, vw_hp, ow_hp)
        )
        gnorm = Norm.rms(
            torch.randn(groups, gdim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0, eps=1e-5
        )
        with torch.inference_mode():
            got = projected_attention(x, qw, kw, vw, ow, head_dim=head_dim, norm=gnorm)
            ref = _fp32_sdpa_oracle(x, qw_hp, kw_hp, vw_hp, ow_hp, head_dim=head_dim, norm=gnorm)
        torch.testing.assert_close(got, ref, rtol=8e-2, atol=8e-2)

    # 2) PreparedActivation + workspace_bytes=1 + out aliasing kv_input & norm on GPU D=256.
    dim, head_dim = 1024, 256
    x2 = torch.randn(2, 132, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    qw_hp, kw_hp, vw_hp, ow_hp, _, _, _, _ = _make_weights(
        dim, 4, 2, head_dim, dim, device="cuda", dtype=torch.bfloat16, seed=1049, with_bias=False
    )
    qw, kw, vw, ow = (
        ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (qw_hp, kw_hp, vw_hp, ow_hp)
    )
    with torch.inference_mode():
        prep = prepare_input(x2, qw)
        got_p = projected_attention(prep, qw, kw, vw, ow, head_dim=head_dim, workspace_bytes=1)
        ref_p = projected_attention(x2, qw, kw, vw, ow, head_dim=head_dim)
        torch.testing.assert_close(got_p, ref_p, rtol=2e-2, atol=2e-2)

        # Out aliases kv_input and 1-D/2-D modulated norm scales in chunked cross-attention.
        for mod_shape in ((dim,), (1, dim), (132, dim)):
            buf = torch.randn(2, 132, dim, device="cuda", dtype=torch.bfloat16) * 0.3
            mod_s = (
                buf[0, 0]
                if mod_shape == (dim,)
                else (buf[0, :1] if mod_shape == (1, dim) else buf[0])
            )
            nm_ref = Norm.rms(eps=1e-5).modulated(mod_s.clone())
            nm_alias = Norm.rms(eps=1e-5).modulated(mod_s)
            exp_a = projected_attention(
                x2, qw, kw, vw, ow, head_dim=head_dim, kv_input=buf.clone(), norm=nm_ref
            )
            got_a = projected_attention(
                x2,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                kv_input=buf,
                norm=nm_alias,
                out=buf,
                workspace_bytes=1,
            )
            assert got_a is buf
            torch.testing.assert_close(got_a, exp_a, rtol=2e-2, atol=2e-2)


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_chunked_causal_sdpa_head_dim_72_uses_fused_bool_mask() -> None:
    """Chunked causal head_dim=72 SDPA uses 1-byte bool mask & large chunks vs FP32 matmul."""
    torch.manual_seed(1061)
    b, s, q_heads, kv_heads, head_dim = 1, 2048, 8, 4, 72
    dim = q_heads * head_dim  # 576
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.25
    qw, kw, vw, ow, _, _, _, _ = _make_weights(
        dim,
        q_heads,
        kv_heads,
        head_dim,
        dim,
        device="cuda",
        dtype=torch.bfloat16,
        seed=1063,
        with_bias=False,
    )
    with torch.inference_mode():
        # Count SDPA calls via TorchDispatchMode: at workspace_bytes=8 MiB, chunk_q should be
        # large (>= 512 rows -> <= 4 chunks), NOT tiny FP32-score-bound chunks (~15 rows).
        sdpa_calls = 0

        class _CountSdpa(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
                nonlocal sdpa_calls
                if "scaled_dot_product" in str(func):
                    sdpa_calls += 1
                return func(*args, **(kwargs or {}))

        with _CountSdpa():
            out_chunked = projected_attention(
                x,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                is_causal=True,
                workspace_bytes=4 * 1024 * 1024,
            )
        out_unchunked = projected_attention(x, qw, kw, vw, ow, head_dim=head_dim, is_causal=True)
    assert 2 <= sdpa_calls <= 8, f"expected 2..8 fused SDPA chunks, got {sdpa_calls}"
    torch.testing.assert_close(out_chunked, out_unchunked, rtol=3e-2, atol=3e-2)


@_gpu
@pytest.mark.gpu
@_convrot_dense
def test_gpu_quantized_bias_validation_shared_scale_views_and_norm_fusion_edge_cases() -> None:
    """Lock upfront fp64 bias check, scale-view prep reuse, and non-collapsible/neg norm fusion."""
    torch.manual_seed(1071)
    dim = 256
    x = torch.randn(1, 128, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    scale_base = torch.tensor([0.5], device="cuda", dtype=torch.float32)
    ws = [
        ConvRotInt8Tensor.from_hp(
            torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.05,
            group_size=64,
            act_per_tensor_scale=scale_base.view(()) if idx % 2 else scale_base.squeeze(0),
        )
        for idx in range(4)
    ]
    nw = torch.ones(dim, device="cuda", dtype=torch.bfloat16)

    # 1) Quantized weight + float64 bias fails upfront in validation without mutating out.
    out_guard = torch.full_like(x, 7.0)
    with (
        torch.inference_mode(),
        pytest.raises(ValueError, match="quantized q_bias must use float16, bfloat16, or float32"),
    ):
        projected_attention(
            x,
            *ws,
            head_dim=64,
            q_bias=torch.zeros(dim, device="cuda", dtype=torch.float64),
            out=out_guard,
        )
    assert torch.equal(out_guard, torch.full_like(x, 7.0))

    # 2) Distinct views of the same act_per_tensor_scale share 1 fused prep on int8_piper,
    #    and a contiguous _neg_view input with norm stays on the single fused kernel.
    x_neg_view = torch.ops.aten._neg_view(x)
    assert x_neg_view.is_neg()
    assert x_neg_view.is_contiguous()
    with torch.inference_mode():
        with capture_triton_launches() as launched_fast:
            got_neg = projected_attention(x_neg_view, *ws, head_dim=64, norm=Norm.rms(nw))
            torch.cuda.synchronize()
        exp_neg = projected_attention(
            (-x).contiguous().clone(), *ws, head_dim=64, norm=Norm.rms(nw)
        )
    assert sum("norm_rotate_quantize" in name for name in launched_fast) == 1, launched_fast
    assert not any(name == "norm_kernel" for name in launched_fast), launched_fast
    torch.testing.assert_close(got_neg, exp_neg, rtol=0.0, atol=0.0)

    # 3) Non-collapsible 3-D B=2 input + norm stays fused on both unchunked and chunked D=256.
    x_big = torch.randn(2, 512, 1024, device="cuda", dtype=torch.bfloat16) * 0.2
    x_nc = x_big[:, :200:2, :]
    ws_256 = [
        ConvRotInt8Tensor.from_hp(
            torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16) * 0.05,
            group_size=64,
            act_per_tensor_scale=scale_base.view(()) if idx % 2 else scale_base.squeeze(0),
        )
        for idx in range(4)
    ]
    nw_256 = torch.ones(1024, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        for wb in (None, 1):
            with capture_triton_launches() as launched_256:
                got_nc = projected_attention(
                    x_nc, *ws_256, head_dim=256, norm=Norm.rms(nw_256), workspace_bytes=wb
                )
                torch.cuda.synchronize()
            exp_nc = projected_attention(
                x_nc.contiguous(),
                *ws_256,
                head_dim=256,
                norm=Norm.rms(nw_256),
                workspace_bytes=wb,
            )
            assert sum("norm_rotate_quantize" in name for name in launched_256) == 1, launched_256
            assert not any(name == "norm_kernel" for name in launched_256), launched_256
            torch.testing.assert_close(got_nc, exp_nc, rtol=0.0, atol=0.0)
