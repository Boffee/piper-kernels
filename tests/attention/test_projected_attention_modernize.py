"""Tests for modernized ``projected_attention``: norm, attn_gate_weight, QKV-prep, Q-chunking."""

from __future__ import annotations

import gc
import math
from typing import Any, Literal

import pytest
import torch
from _accelerators import (
    convrot_int8_dense_projection_available,
    mock_cuda_target,
    piper_attention_native_available,
    trellis_encoder_available,
)
from _oracles import make_rope, projected_attention_sdpa_oracle
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch.autograd import forward_ad
from torch.utils._python_dispatch import TorchDispatchMode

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


def _rand(*shape: int, dtype: torch.dtype = torch.bfloat16, scale: float = 0.3) -> torch.Tensor:
    return torch.randn(*shape, device="cuda", dtype=dtype) * scale


def _qk_rms_offset(head_dim: int) -> Norm:
    return Norm.rms(_rand(head_dim, scale=0.1), eps=1e-6, weight_offset=1.0)


def _make_trellis(
    weight: torch.Tensor, *, seed: int = 0
) -> tuple[ConvRotTrellisTensor, torch.Tensor]:
    if trellis_encoder_available():
        return ConvRotTrellisTensor.from_hp(
            weight, block_size=64, group_size=64, code_bits=4.0
        ), weight
    out_f, in_f = weight.shape
    blocks = in_f // 64
    bpb = TrellisLayout.from_code_bits(64, 4.0).bytes_per_block
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tr = ConvRotTrellisTensor.from_quantized(
        torch.randint(0, 256, (out_f * blocks * bpb,), dtype=torch.uint8, generator=gen).to(
            weight.device
        ),
        torch.randint(1, 200, (out_f, blocks), dtype=torch.uint8, generator=gen).to(weight.device),
        (torch.rand((out_f, 1), dtype=torch.float32, generator=gen) * 0.04 + 0.01).to(weight.device)
        * max(float(weight.float().std().item()), 1e-3),
        torch.arange(out_f + 1, dtype=torch.int32, device=weight.device) * bpb,
        block_size=64,
        group_size=64,
        logical_dtype=weight.dtype,
    )
    return tr, tr.dequantize()


def _make_block(
    head_dim: int,
    q_heads: int = 4,
    kv_heads: int = 2,
    *,
    kind: Literal["dense", "int8", "trellis"] = "dense",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 0,
    with_bias: bool = True,
    gate_dim: int | None = None,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], dict[str, Any]]:
    dim = q_heads * head_dim
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sc = 0.2 / math.sqrt(dim)
    w = lambda m, n: (torch.randn(m, n, generator=gen) * sc).to(device="cuda", dtype=dtype)  # noqa: E731
    hp_ws = [w(dim, dim), w(kv_heads * head_dim, dim), w(kv_heads * head_dim, dim), w(dim, dim)]
    if gate_dim is not None:
        hp_ws.append(w(gate_dim, dim))
    if kind == "int8":
        ws, refs = tuple(ConvRotInt8Tensor.from_hp(t, group_size=64) for t in hp_ws), tuple(hp_ws)
    elif kind == "trellis":
        pairs = [_make_trellis(t, seed=seed + 10 + i) for i, t in enumerate(hp_ws)]
        ws, refs = tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)
    else:
        ws = refs = tuple(hp_ws)
    biases: dict[str, Any] = {}
    if with_bias:
        for k, n in (
            ("q_bias", dim),
            ("k_bias", kv_heads * head_dim),
            ("v_bias", kv_heads * head_dim),
            ("o_bias", dim),
        ):
            biases[k] = (torch.randn(n, generator=gen) * 0.05).to(device="cuda", dtype=dtype)
        if gate_dim is not None:
            biases["attn_gate_bias"] = (torch.randn(gate_dim, generator=gen) * 0.03).to(
                device="cuda", dtype=dtype
            )
    return ws, refs, biases


def _make_norm(kind: str, b: int, s: int, dim: int) -> Norm:
    w = _rand(dim, scale=0.1)
    builders: dict[str, Any] = {
        "rms_offset": lambda: Norm.rms(w, eps=1e-5, weight_offset=1.0),
        "layer_affine": lambda: Norm.layer(w + 1.0, _rand(dim, scale=0.05), eps=1e-5),
        "grouped_2d": lambda: Norm.rms(w.view(4, dim // 4) + 1.0, eps=1e-5),
        "gated_silu": lambda: Norm.rms(w + 1.0).gated(_rand(b, s, dim, scale=1.0)),
        "gated_sigmoid_post": lambda: Norm.layer(w + 1.0).gated(
            _rand(b, s, dim, scale=1.0), gate_type="sigmoid", norm_before_gate=False
        ),
        "mod_b1h": lambda: Norm.layer(eps=1e-5).modulated(
            _rand(b, 1, dim, scale=0.1), _rand(b, 1, dim, scale=0.05)
        ),
        "mod_bsh": lambda: Norm.rms(w + 1.0, eps=1e-5).modulated(
            _rand(b, s, dim, scale=0.1), _rand(b, s, dim, scale=0.05)
        ),
        "mod_indexed": lambda: Norm.layer(eps=1e-5).modulated(
            _rand(3, dim, scale=0.1),
            _rand(3, dim, scale=0.05),
            indices=torch.arange(b * s, device="cuda", dtype=torch.int32) % 3,
        ),
    }
    return builders[kind]()


def _assert_one_frame_compile(fn: Any, arg_sets: list[tuple[torch.Tensor, ...]]) -> None:
    counter = CompileCounterWithBackend("inductor")
    torch._dynamo.reset()
    try:
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            for args in arg_sets:
                torch.testing.assert_close(compiled(*args), fn(*args), rtol=2e-2, atol=2e-2)
            assert counter.frame_count == 1
    finally:
        torch._dynamo.reset()


# ---------------------------------------------------------------------------
# 1. Validation, Mutability, Unsupported GPU & Meta Contracts
# ---------------------------------------------------------------------------


def test_modernize_validation_mutability_and_meta(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate norm, attn_gate_weight, out mutability/views/strides, quantized bias, and SM75."""
    xm = torch.empty(2, 16, 256, device="meta", dtype=torch.bfloat16)
    wm = torch.empty(256, 256, device="meta", dtype=torch.bfloat16)
    ag_head = torch.empty(4, 256, device="meta", dtype=torch.bfloat16)
    bad_cases: list[tuple[type[Exception], str, Any, dict[str, Any]]] = [
        (
            ValueError,
            "PreparedActivation input with norm",
            prepare_input(xm, wm),
            {"norm": Norm.rms()},
        ),
        (TypeError, "norm must be a Norm or None", xm, {"norm": torch.empty(256, device="meta")}),
        (
            ValueError,
            r"G \* D == in_features",
            xm,
            {"norm": Norm.rms(torch.empty(3, 64, device="meta"))},
        ),
        (
            ValueError,
            "at most one of attn_gate",
            xm,
            {
                "attn_gate": torch.empty(2, 16, 4, 1, device="meta", dtype=torch.bfloat16),
                "attn_gate_weight": ag_head,
            },
        ),
        (
            ValueError,
            "attn_gate_bias requires",
            xm,
            {"attn_gate_bias": torch.empty(4, device="meta", dtype=torch.bfloat16)},
        ),
        (
            ValueError,
            r"attn_gate_weight must produce 4 .* or 256",
            xm,
            {"attn_gate_weight": torch.empty(16, 256, device="meta", dtype=torch.bfloat16)},
        ),
        (
            RuntimeError,
            "inference-only",
            xm,
            {
                "norm": Norm.rms(
                    torch.empty(256, device="meta", dtype=torch.bfloat16, requires_grad=True)
                )
            },
        ),
        (
            ValueError,
            "negated or conjugated",
            xm,
            {"out": torch.ops.aten._neg_view(torch.empty_like(xm))},
        ),
        (
            ValueError,
            "broadcast or self-overlapping",
            xm,
            {"out": torch.empty(2, 1, 256, device="meta", dtype=torch.bfloat16).expand(2, 16, 256)},
        ),
    ]
    for exc, pat, inp, kw in bad_cases:
        with pytest.raises(exc, match=pat):
            projected_attention(inp, wm, wm, wm, wm, head_dim=64, **kw)

    with forward_ad.dual_level():
        dual_ag = forward_ad.make_dual(ag_head, torch.empty_like(ag_head))
        with pytest.raises(RuntimeError, match="inference-only"):
            projected_attention(xm, wm, wm, wm, wm, head_dim=64, attn_gate_weight=dual_ag)

    xm2, wm2 = (
        torch.empty(2, 16, 512, device="meta", dtype=torch.bfloat16),
        torch.empty(512, 512, device="meta", dtype=torch.bfloat16),
    )
    out_m = projected_attention(
        xm2,
        wm2,
        wm2,
        wm2,
        wm2,
        head_dim=256,
        norm=Norm.rms(torch.empty(512, device="meta", dtype=torch.bfloat16), weight_offset=1.0),
        attn_gate_weight=torch.empty(2, 512, device="meta", dtype=torch.bfloat16),
    )
    assert out_m.shape == xm2.shape
    assert out_m.device.type == "meta"

    if torch.cuda.is_available():
        xg, wg = _rand(1, 64, 256), _rand(256, 256, scale=0.1)
        i8w = ConvRotInt8Tensor.from_hp(wg, group_size=64)
        out_g = torch.full_like(xg, 7.0)

        # Inference tensor out outside inference_mode & non-inference view out inside inference_mode
        # must raise before mutating out on both general and int8_piper paths.
        with torch.inference_mode():
            inf_out = torch.full_like(xg, 9.0)
        for ws_run in ((wg, wg, wg, wg), (i8w, i8w, i8w, i8w)):
            with pytest.raises(RuntimeError, match="Cannot mutate inference out"):
                projected_attention(xg, *ws_run, head_dim=64, residual=inf_out, out=inf_out)
            assert torch.equal(inf_out, torch.full_like(xg, 9.0))
        normal_view = torch.full_like(xg, 5.0)[:, :, :]
        with torch.inference_mode():
            with pytest.raises(RuntimeError, match="non-inference out view"):
                projected_attention(
                    xg, i8w, i8w, i8w, i8w, head_dim=64, residual=normal_view, out=normal_view
                )
            assert torch.equal(normal_view, torch.full_like(xg, 5.0))
            with pytest.raises(ValueError, match="quantized q_bias must use float16"):
                projected_attention(
                    xg,
                    i8w,
                    i8w,
                    i8w,
                    i8w,
                    head_dim=64,
                    q_bias=torch.zeros(256, device="cuda", dtype=torch.float64),
                    out=out_g,
                )
        mock_cuda_target(monkeypatch, capability=(7, 5))
        with (
            torch.inference_mode(),
            pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"),
        ):
            projected_attention(xg, wg, wg, wg, wg, head_dim=64, out=out_g)
        assert torch.equal(out_g, torch.full_like(xg, 7.0))


# ---------------------------------------------------------------------------
# 2. Pre-Attention Norm Parity & Fusion (int8_piper + D=256 Dense/INT8)
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@_convrot_dense
@pytest.mark.parametrize(
    ("head_dim", "kind", "norm_kind"),
    [
        *(
            (128, "int8", nk)
            for nk in (
                "rms_offset",
                "layer_affine",
                "grouped_2d",
                "gated_silu",
                "gated_sigmoid_post",
                "mod_b1h",
                "mod_bsh",
                "mod_indexed",
            )
        ),
        *(
            (256, "int8", nk)
            for nk in (
                "rms_offset",
                "layer_affine",
                "grouped_2d",
                "gated_silu",
                "gated_sigmoid_post",
                "mod_b1h",
                "mod_bsh",
                "mod_indexed",
            )
        ),
        *((256, "dense", nk) for nk in ("rms_offset", "grouped_2d", "gated_silu", "mod_indexed")),
    ],
)
def test_gpu_pre_attention_norm_variants_and_fusion(
    head_dim: int, kind: Literal["dense", "int8"], norm_kind: str
) -> None:
    """Verify every pre-attention Norm variant (including cross-attn) & fused ConvRot prep."""
    torch.manual_seed(721 + head_dim)
    b, sq, sk, dim = 2, 132, 68, 4 * head_dim
    cross = norm_kind in ("rms_offset", "mod_bsh", "mod_indexed")
    x, kv = _rand(b, sq, dim), (_rand(b, sk, dim) if cross else None)
    ws, refs, biases = _make_block(head_dim, kind=kind, seed=723 + head_dim)
    kw: dict[str, Any] = {
        "head_dim": head_dim,
        "kv_input": kv,
        "norm": _make_norm(norm_kind, b, sq, dim),
        "is_causal": not cross,
        **biases,
    }
    with torch.inference_mode():
        with capture_triton_launches() as launched:
            out = projected_attention(
                x, *ws, workspace_bytes=1 if (head_dim == 256 and cross) else None, **kw
            )
            torch.cuda.synchronize()
        if kind == "int8":
            assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in n for n in launched), (
                launched
            )
            assert not any(n == "norm_kernel" for n in launched), launched
        else:
            assert any(n == "norm_kernel" for n in launched), launched
        ref = projected_attention_sdpa_oracle(x, *refs, **kw)
    torch.testing.assert_close(out, ref, rtol=8e-2, atol=8e-2)


# ---------------------------------------------------------------------------
# 3. Projected attn_gate_weight, Budget Routing, Mixed Bias & Autocast (Codex P2)
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@_convrot_dense
@pytest.mark.parametrize(
    ("head_dim", "kind", "gate_kind"),
    [
        (64, "int8", "per_head"),
        (128, "int8", "elementwise"),
        (256, "dense", "per_head"),
        (256, "int8", "elementwise"),
        (256, "trellis", "per_head"),
    ],
)
def test_gpu_attn_gate_weight_fusion_and_budget_routing(
    head_dim: int,
    kind: Literal["dense", "int8", "trellis"],
    gate_kind: Literal["per_head", "elementwise"],
) -> None:
    """Verify attn_gate_weight parity, fused o_proj prep, tight-workspace routing, and sparse."""
    torch.manual_seed(851 + head_dim + int(gate_kind == "elementwise"))
    b, s, q_heads = 2, 192, 4
    dim = q_heads * head_dim
    ag_dim = q_heads if gate_kind == "per_head" else dim
    x = _rand(b, s, dim, scale=0.35)
    (*ws, ag_w), (*refs, ag_r), biases = _make_block(
        head_dim, kind=kind, seed=853 + head_dim, gate_dim=ag_dim
    )
    cos, sin = make_rope(s, head_dim, device="cuda", dtype=torch.bfloat16)
    kw: dict[str, Any] = {
        "head_dim": head_dim,
        "norm": _make_norm("rms_offset", b, s, dim),
        "q_norm": _qk_rms_offset(head_dim),
        "k_norm": _qk_rms_offset(head_dim),
        "cos": cos,
        "sin": sin,
        "is_causal": True,
        **biases,
    }
    with torch.inference_mode():
        with _CapturePiperOps() as cap, capture_triton_launches() as launched:
            out = projected_attention(x, *ws, attn_gate_weight=ag_w, **kw)
            torch.cuda.synchronize()
        if head_dim in (64, 128) and kind == "int8":
            assert any(
                "convrot_int8_piper_projected_query_attention_output" in op for op in cap.ops
            )
            assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in n for n in launched)
            with _CapturePiperOps() as cap_tight:
                out_tight = projected_attention(
                    x, *ws, attn_gate_weight=ag_w, workspace_bytes=1, **kw
                )
            assert not any("convrot_int8_piper" in op for op in cap_tight.ops)
            assert any("piper_attention" in op for op in cap_tight.ops)
            torch.testing.assert_close(out_tight, out, rtol=3e-2, atol=3e-2)
        elif kind != "dense":
            assert any("piper_attention" in op for op in cap.ops)
            assert sum("convrot_int8_norm_rotate_quantize_rows_kernel" in n for n in launched) >= 2
        ref = projected_attention_sdpa_oracle(x, *refs, attn_gate_weight=ag_r, **kw)
    torch.testing.assert_close(out, ref, rtol=9e-2, atol=9e-2)

    if (head_dim, kind, gate_kind) == (128, "int8", "elementwise"):
        cg_hp = _rand(dim, dim, scale=0.08)
        cg_w = ConvRotInt8Tensor.from_hp(cg_hp, group_size=64)
        sp_kw: dict[str, Any] = {
            "head_dim": head_dim,
            "norm": kw["norm"],
            "cos": cos,
            "sin": sin,
            "sparse": SparsePiperConfig((0.5, 0.5, 1.0, 1.0), routing="minmax"),
            "sparse_key_blocks": 2,
            "coarse_scale": head_dim**-0.5,
        }
        with torch.inference_mode(), _CapturePiperOps() as cap_sp:
            out_sp = projected_attention(
                x[:1],
                *ws,
                coarse_gate_weight=cg_w,
                attn_gate_weight=ag_w,
                workspace_bytes=1,
                **sp_kw,
            )
            ref_sp = projected_attention(
                x[:1], *refs, coarse_gate_weight=cg_hp, attn_gate_weight=ag_r, **sp_kw
            )
        assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap_sp.ops)
        torch.testing.assert_close(out_sp, ref_sp, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
@_convrot_dense
def test_gpu_mixed_unquantized_fp32_bias_and_autocast_consistency() -> None:
    """Lock Codex P2 regressions: mixed unquantized FP32 bias cast & autocast dtype consistency."""
    torch.manual_seed(891)
    head_dim, q_heads, dim = 256, 4, 1024
    x_bf = _rand(2, 136, dim)
    (qw_hp, kw_hp, vw_hp, ow_hp, ag_hp), _, biases = _make_block(
        head_dim, seed=893, gate_dim=q_heads
    )
    kw_i8, vw_i8, ow_i8 = (
        ConvRotInt8Tensor.from_hp(w, group_size=64) for w in (kw_hp, vw_hp, ow_hp)
    )
    mix_kw: dict[str, Any] = {
        **biases,
        "head_dim": head_dim,
        "norm": Norm.rms(torch.ones(dim, device="cuda", dtype=torch.bfloat16), eps=1e-5),
        "q_bias": _rand(dim, dtype=torch.float32, scale=0.05),
        "attn_gate_weight": ag_hp,
        "attn_gate_bias": _rand(q_heads, dtype=torch.float32, scale=0.03),
        "is_causal": True,
    }
    with torch.inference_mode():
        ref_mix = projected_attention_sdpa_oracle(x_bf, qw_hp, kw_hp, vw_hp, ow_hp, **mix_kw)
        for wb in (None, 1):
            out_mix = projected_attention(
                x_bf, qw_hp, kw_i8, vw_i8, ow_i8, workspace_bytes=wb, **mix_kw
            )
            assert out_mix.dtype is torch.bfloat16
            torch.testing.assert_close(out_mix, ref_mix, rtol=8e-2, atol=8e-2)

    for in_dt, ac_dt in ((torch.bfloat16, torch.float16), (torch.float16, torch.bfloat16)):
        xa = _rand(1, 136, dim, dtype=in_dt)
        ws_a, _, b_a = _make_block(head_dim, dtype=in_dt, seed=897)
        kw_a: dict[str, Any] = {
            "head_dim": head_dim,
            "norm": Norm.rms(torch.ones(dim, device="cuda", dtype=in_dt), eps=1e-5),
            "is_causal": True,
            **b_a,
        }
        with torch.inference_mode():
            base = projected_attention(xa, *ws_a, **kw_a)
            with torch.amp.autocast("cuda", dtype=ac_dt):
                u_ac = projected_attention(xa, *ws_a, **kw_a)
                c_ac = projected_attention(xa, *ws_a, workspace_bytes=1, **kw_a)
            assert u_ac.dtype is in_dt
            assert c_ac.dtype is in_dt
            torch.testing.assert_close(u_ac, base, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(c_ac, base, rtol=2e-2, atol=2e-2)

    ws128, _, _ = _make_block(128, kind="int8", seed=899, with_bias=False)
    x128, n128 = (
        _rand(1, 128, 512),
        Norm.rms(torch.ones(512, device="cuda", dtype=torch.bfloat16), eps=1e-5),
    )
    with torch.inference_mode():
        ref_f = projected_attention(x128, *ws128, head_dim=128, norm=n128)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            ac_f = projected_attention(x128, *ws128, head_dim=128, norm=n128)
    assert ac_f.dtype is torch.bfloat16
    torch.testing.assert_close(ac_f, ref_f, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# 4. QKV-Prepare Fusion, LayerNorm Fallback, General Q-Chunking & Peak VRAM
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_qkv_prepare_fusion_and_layernorm_fallback() -> None:
    """Verify joint + chunked prepare_attention_qkv launches and Norm.layer fallback."""
    torch.manual_seed(911)
    b, s, head_dim, q_heads = 2, 197, 256, 4
    x = _rand(b, s, q_heads * head_dim)
    ws, refs, biases = _make_block(head_dim, kind="int8", seed=913)
    qn_w, kn_w = (
        _rand(2 * head_dim, scale=0.1)[::2],
        _rand(2 * head_dim, dtype=torch.float32, scale=0.1)[::2],
    )
    cos, sin = make_rope(s, 128, device="cuda", dtype=torch.bfloat16)
    gate = _rand(b, q_heads, s, 1, scale=2.0).transpose(1, 2)
    kw: dict[str, Any] = {
        "head_dim": head_dim,
        "q_norm": Norm.rms(qn_w, eps=1e-6, weight_offset=1.0),
        "k_norm": Norm.rms(kn_w, eps=1e-6, weight_offset=1.0),
        "cos": cos,
        "sin": sin,
        "is_causal": True,
        "attn_gate": gate,
        **biases,
    }
    with torch.inference_mode():
        with _CapturePiperOps() as cap_u, capture_triton_launches() as launched_u:
            out_u = projected_attention(x, *ws, **kw)
            torch.cuda.synchronize()
        assert any("prepare_attention_qkv" in op for op in cap_u.ops)
        assert sum("qkv_prepare_kernel" in n for n in launched_u) == 1, launched_u
        assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in n for n in launched_u)

        with _CapturePiperOps() as cap_c, capture_triton_launches() as launched_c:
            out_c = projected_attention(x, *ws, workspace_bytes=1, **kw)
            torch.cuda.synchronize()
        assert sum("piper_attention" in op for op in cap_c.ops) == 4, cap_c.ops
        assert sum("qkv_prepare_kernel" in n for n in launched_c) == 5, launched_c
        ref = projected_attention_sdpa_oracle(x, *refs, **kw)
        torch.testing.assert_close(out_u, ref, rtol=9e-2, atol=9e-2)
        torch.testing.assert_close(out_c, out_u, rtol=2e-2, atol=2e-2)

        ln_kw = {
            **kw,
            "q_norm": Norm.layer(_rand(head_dim, scale=0.1) + 1.0, _rand(head_dim, scale=0.05)),
            "k_norm": Norm.layer(_rand(head_dim, scale=0.1) + 1.0),
        }
        with capture_triton_launches() as launched_ln:
            out_ln = projected_attention(x, *refs, **ln_kw)
            torch.cuda.synchronize()
        assert not any("qkv_prepare_kernel" in n for n in launched_ln), launched_ln
        torch.testing.assert_close(
            out_ln, projected_attention_sdpa_oracle(x, *refs, **ln_kw), rtol=8e-2, atol=8e-2
        )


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
        (False, None, None, True),
        (False, 45, 30, True),
        (False, 0, 0, True),
    ],
)
def test_gpu_general_q_chunking_masks_sinks_residuals_and_aliasing(
    is_causal: bool, wl: int | None, wr: int | None, cross: bool
) -> None:
    """Verify Q-chunked D=256 piper_attention parity across masks, empty sinks, and aliasing."""
    torch.manual_seed(941)
    b, sq, sk, head_dim, dim = 2, 195, (131 if cross else 195), 256, 1024
    x, kv = _rand(b, sq, dim), (_rand(b, sk, dim) if cross else None)
    ws, _, biases = _make_block(head_dim, seed=943)
    cos, sin = make_rope(sq, head_dim, device="cuda", dtype=torch.bfloat16)
    kv_cos, kv_sin = (
        make_rope(sk, head_dim, device="cuda", dtype=torch.bfloat16) if cross else (None, None)
    )
    empty_nan = cross and wl == 0 and wr == 0
    sinks = torch.tensor(
        [1.0, float("nan"), float("inf"), -math.inf] if empty_nan else [1.0, 12.0, -math.inf, 0.0],
        device="cuda",
        dtype=torch.float32,
    )
    res = _rand(b, sq, dim, scale=0.2)
    kw: dict[str, Any] = {
        "head_dim": head_dim,
        "kv_input": kv,
        "norm": _make_norm("mod_b1h", b, sq, dim),
        "cos": cos,
        "sin": sin,
        "kv_cos": kv_cos,
        "kv_sin": kv_sin,
        "is_causal": is_causal,
        "window_left": wl,
        "window_right": wr,
        "sinks": sinks,
        "residual": res,
        "residual_gate": _rand(3, dim, scale=0.5),
        "residual_gate_indices": torch.arange(b * sq, device="cuda", dtype=torch.int32) % 3,
        **biases,
    }
    with torch.inference_mode():
        res_out = res.clone()
        out_c = projected_attention(x, *ws, out=res_out, workspace_bytes=1, **kw)
        assert out_c is res_out
        out_u = projected_attention(x, *ws, **kw)
        ref = projected_attention_sdpa_oracle(x, *ws, **kw)
        torch.testing.assert_close(out_c, out_u, equal_nan=empty_nan, rtol=4e-2, atol=4e-2)
        torch.testing.assert_close(out_c, ref, equal_nan=empty_nan, rtol=8e-2, atol=8e-2)

        if (is_causal, wl, wr, cross) == (False, None, None, False):
            i8_ws = tuple(ConvRotInt8Tensor.from_hp(w, group_size=64) for w in ws)
            torch.testing.assert_close(
                projected_attention(
                    prepare_input(x, i8_ws[0]), *i8_ws, head_dim=head_dim, workspace_bytes=1
                ),
                projected_attention(x, *i8_ws, head_dim=head_dim),
                rtol=2e-2,
                atol=2e-2,
            )
            for mod_sel in (lambda t: t[0, 0], lambda t: t[0, :1], lambda t: t[0]):
                buf = _rand(b, sq, dim)
                ms = mod_sel(buf)
                exp_a = projected_attention(
                    x,
                    *i8_ws,
                    head_dim=head_dim,
                    kv_input=buf.clone(),
                    norm=Norm.rms(eps=1e-5).modulated(ms.clone()),
                )
                got_a = projected_attention(
                    x,
                    *i8_ws,
                    head_dim=head_dim,
                    kv_input=buf,
                    norm=Norm.rms(eps=1e-5).modulated(ms),
                    out=buf,
                    workspace_bytes=1,
                )
                assert got_a is buf
                torch.testing.assert_close(got_a, exp_a, rtol=2e-2, atol=2e-2)


@_gpu
@pytest.mark.gpu
@_native_piper
@pytest.mark.parametrize("kind", ["int8", "trellis"])
def test_gpu_head_dim_256_workspace_bytes_bounds_peak_vram(
    kind: Literal["int8", "trellis"],
) -> None:
    """Verify tight workspace_bytes substantially lowers peak VRAM on long D=256 ConvRot prefill."""
    torch.manual_seed(961)
    s, head_dim, dim = 8192, 256, 2048
    x = _rand(1, s, dim, scale=0.2)
    (*ws, ag_w), _, _ = _make_block(
        head_dim, q_heads=8, kv_heads=2, kind=kind, seed=963, with_bias=False, gate_dim=dim
    )
    cos, sin = make_rope(s, head_dim, device="cuda", dtype=torch.bfloat16)
    kw: dict[str, Any] = {
        "head_dim": head_dim,
        "norm": _make_norm("rms_offset", 1, s, dim),
        "q_norm": _qk_rms_offset(head_dim),
        "k_norm": _qk_rms_offset(head_dim),
        "cos": cos,
        "sin": sin,
        "is_causal": True,
        "attn_gate_weight": ag_w,
        "out": torch.empty_like(x),
    }
    with torch.inference_mode():
        for wb in (8 * 1024 * 1024, 1024 * 1024 * 1024):
            projected_attention(x, *ws, workspace_bytes=wb, **kw)
        torch.cuda.synchronize()
        peaks, outs = [], []
        for wb in (1024 * 1024 * 1024, 8 * 1024 * 1024):
            gc.collect()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            outs.append(projected_attention(x, *ws, workspace_bytes=wb, **kw).clone())
            torch.cuda.synchronize()
            peaks.append(torch.cuda.max_memory_allocated() - base)
    torch.testing.assert_close(outs[1], outs[0], rtol=2e-2, atol=2e-2)
    assert peaks[0] - peaks[1] >= 60 * 1024 * 1024, (
        f"saved {(peaks[0] - peaks[1]) / 1e6:.1f} MB ({kind})"
    )


# ---------------------------------------------------------------------------
# 5. Dynamic Compile (1-Frame), CUDA Graph Replay & View/Storage Edge Cases
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@_convrot_dense
@pytest.mark.parametrize(("head_dim", "kind"), [(128, "int8"), (256, "int8"), (256, "trellis")])
def test_gpu_dynamic_compile_single_frame_and_cudagraph(
    head_dim: int, kind: Literal["int8", "trellis"]
) -> None:
    """Verify 1-frame dynamic Inductor compile (self & cross-attn) and CUDA Graph replay."""
    torch.manual_seed(981 + head_dim)
    dim = 4 * head_dim
    (*ws, ag_w), (*refs, _), biases = _make_block(head_dim, kind=kind, seed=983, gate_dim=4)
    in_nw = _rand(dim, scale=0.1)
    qn, kn = _qk_rms_offset(head_dim), _qk_rms_offset(head_dim)
    kw: dict[str, Any] = {
        "head_dim": head_dim,
        "norm": Norm.rms(in_nw, eps=1e-6, weight_offset=1.0),
        "q_norm": qn,
        "k_norm": kn,
        "is_causal": True,
        "attn_gate_weight": ag_w,
        **biases,
    }
    _assert_one_frame_compile(
        lambda inp, c, s: projected_attention(inp, *ws, cos=c, sin=s, **kw),
        [
            (_rand(1, seq, dim), *make_rope(seq, head_dim, device="cuda", dtype=torch.bfloat16))
            for seq in (136, 193, 256)
        ],
    )
    if (head_dim, kind) == (256, "int8"):
        _assert_one_frame_compile(
            lambda qi, kvi: projected_attention(
                qi, *refs, head_dim=head_dim, kv_input=kvi, q_norm=qn, k_norm=kn
            ),
            [
                (_rand(1, sq, dim), _rand(1, sk, dim))
                for sq, sk in ((128, 64), (128, 128), (192, 96))
            ],
        )
    if (head_dim, kind) == (128, "int8"):
        x_buf, nw_buf = _rand(1, 128, dim), in_nw.clone()
        c_g, s_g = make_rope(128, head_dim, device="cuda")
        out_buf = torch.empty_like(x_buf)
        g_kw = {**kw, "norm": Norm.rms(nw_buf, eps=1e-6, weight_offset=1.0), "cos": c_g, "sin": s_g}
        with torch.inference_mode():
            projected_attention(x_buf, *ws, out=out_buf, **g_kw)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                projected_attention(x_buf, *ws, out=out_buf, **g_kw)
            x_buf.copy_(_rand(1, 128, dim))
            nw_buf.copy_(_rand(dim, scale=0.2))
            out_buf.zero_()
            graph.replay()
            torch.testing.assert_close(
                out_buf, projected_attention(x_buf, *ws, **g_kw), rtol=0, atol=0
            )


@_gpu
@pytest.mark.gpu
@_convrot_dense
def test_gpu_neg_views_noncollapsible_input_and_shared_scale_views() -> None:
    """Lock asymmetric _neg_view (eager + compile), non-collapsible norm fusion, and scale views."""
    torch.manual_seed(1071)
    scale_base = torch.tensor([0.5], device="cuda", dtype=torch.float32)

    def _scaled_i8(dim: int) -> list[ConvRotInt8Tensor]:
        return [
            ConvRotInt8Tensor.from_hp(
                _rand(dim, dim, scale=0.05),
                group_size=64,
                act_per_tensor_scale=scale_base.view(()) if i % 2 else scale_base.squeeze(0),
            )
            for i in range(4)
        ]

    # 1) Shared act_per_tensor_scale views + _neg_view input stay on 1 fused prep launch.
    x, ws, nw = (
        _rand(1, 128, 256),
        _scaled_i8(256),
        torch.ones(256, device="cuda", dtype=torch.bfloat16),
    )
    with torch.inference_mode():
        with capture_triton_launches() as launched:
            got_neg = projected_attention(
                torch.ops.aten._neg_view(x), *ws, head_dim=64, norm=Norm.rms(nw)
            )
            torch.cuda.synchronize()
        exp_neg = projected_attention(
            (-x).contiguous().clone(), *ws, head_dim=64, norm=Norm.rms(nw)
        )
    assert sum("norm_rotate_quantize" in n for n in launched) == 1, launched
    assert not any(n == "norm_kernel" for n in launched), launched
    torch.testing.assert_close(got_neg, exp_neg, rtol=0.0, atol=0.0)

    # 2) Non-collapsible 3-D B=2 input + norm stays fused across unchunked and chunked D=256.
    x_nc = _rand(2, 512, 1024, scale=0.2)[:, :200:2, :]
    ws256, nw256 = _scaled_i8(1024), torch.ones(1024, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        for wb in (None, 1):
            with capture_triton_launches() as launched_256:
                got_nc = projected_attention(
                    x_nc, *ws256, head_dim=256, norm=Norm.rms(nw256), workspace_bytes=wb
                )
                torch.cuda.synchronize()
            exp_nc = projected_attention(
                x_nc.contiguous(), *ws256, head_dim=256, norm=Norm.rms(nw256), workspace_bytes=wb
            )
            assert sum("norm_rotate_quantize" in n for n in launched_256) == 1, launched_256
            assert not any(n == "norm_kernel" for n in launched_256), launched_256
            torch.testing.assert_close(got_nc, exp_nc, rtol=0.0, atol=0.0)

    # 3) Asymmetric _neg_view (negated q_norm + positive k_norm; negated sin + positive cos)
    #    constructed inside torch.compile exercises resolve_neg_conj without sign cancellation.
    for head_dim, kind in ((128, "int8"), (256, "dense")):
        ws_run, _, _ = _make_block(head_dim, kind=kind, seed=1080 + head_dim, with_bias=False)  # type: ignore[arg-type]
        qw_base = _rand(head_dim, scale=0.2) + 1.0
        kn_pos = Norm.rms(_rand(head_dim, scale=0.2) + 1.0, eps=1e-5)

        def _run_asym(
            inp: torch.Tensor,
            c: torch.Tensor,
            s: torch.Tensor,
            _w: tuple[torch.Tensor, ...] = ws_run,
            _hd: int = head_dim,
            _qwb: torch.Tensor = qw_base,
            _kn: Norm = kn_pos,
        ) -> torch.Tensor:
            return projected_attention(
                inp,
                *_w,
                head_dim=_hd,
                q_norm=Norm.rms(torch.ops.aten._neg_view(_qwb), eps=1e-5),
                k_norm=_kn,
                cos=c,
                sin=torch.ops.aten._neg_view(s),
                is_causal=True,
            )

        xi = _rand(1, 136, 4 * head_dim)
        ci, si = make_rope(136, head_dim, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            exp_real = projected_attention(
                xi,
                *ws_run,
                head_dim=head_dim,
                q_norm=Norm.rms((-qw_base).contiguous(), eps=1e-5),
                k_norm=kn_pos,
                cos=ci,
                sin=(-si).contiguous(),
                is_causal=True,
            )
            torch.testing.assert_close(_run_asym(xi, ci, si), exp_real, rtol=2e-2, atol=2e-2)
        torch._dynamo.reset()
        try:
            compiled = torch.compile(_run_asym, fullgraph=True, dynamic=True)
            with torch.inference_mode():
                torch.testing.assert_close(compiled(xi, ci, si), exp_real, rtol=2e-2, atol=2e-2)
        finally:
            torch._dynamo.reset()
