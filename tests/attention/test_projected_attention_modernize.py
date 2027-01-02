"""Tests for modernized ``projected_attention``: norm, attn_gate_weight, QKV-prep, Q-chunking."""

from __future__ import annotations

import gc
import math
from typing import Any, Literal

import pytest
import torch
from _accelerators import (
    mock_cuda_target,
    piper_attention_native_available,
    trellis_encoder_available,
)
from _oracles import _oracle_qk_transform, make_rope, projected_attention_sdpa_oracle
from _triton_inspection import capture_triton_launch_metadata, capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch.autograd import forward_ad
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.attention import (
    SparsePiperConfig,
    projected_attention,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.ops import Norm, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from piper_kernels.weights.trellis import TrellisLayout

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_native_piper = pytest.mark.skipif(
    not piper_attention_native_available(), reason="requires native Piper Attention GPU"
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
        # must raise before mutating out on both unquantized and ConvRot INT8 weights.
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
# 2. Pre-Attention Norm Parity & Fusion (D=128 & D=256 Dense/INT8)
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@_native_piper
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
@_native_piper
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
        with capture_triton_launches() as launched:
            out = projected_attention(x, *ws, attn_gate_weight=ag_w, **kw)
            torch.cuda.synchronize()
        assert any("piper_attention_" in n for n in launched), launched
        assert sum("piper_prepare_key" in n for n in launched) == 1, launched
        assert sum("piper_prepare_value" in n for n in launched) == 1, launched
        if kind != "dense":
            assert sum("convrot_int8_norm_rotate_quantize_rows_kernel" in n for n in launched) >= 2
        if head_dim in (64, 128) and kind == "int8":
            with capture_triton_launches() as launched_tight:
                out_tight = projected_attention(
                    x, *ws, attn_gate_weight=ag_w, workspace_bytes=1, **kw
                )
                torch.cuda.synchronize()
            assert sum("piper_attention_" in n for n in launched_tight) > 1, launched_tight
            assert sum("piper_prepare_key" in n for n in launched_tight) == 3, launched_tight
            assert sum("piper_prepare_value" in n for n in launched_tight) == 3, launched_tight
            torch.testing.assert_close(out_tight, out, rtol=3e-2, atol=3e-2)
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
        with torch.inference_mode():
            with capture_triton_launches() as launched_sp:
                out_sp = projected_attention(
                    x[:1],
                    *ws,
                    coarse_gate_weight=cg_w,
                    attn_gate_weight=ag_w,
                    workspace_bytes=1,
                    **sp_kw,
                )
                torch.cuda.synchronize()
            ref_sp = projected_attention(
                x[:1], *refs, coarse_gate_weight=cg_hp, attn_gate_weight=ag_r, **sp_kw
            )
        assert sum("piper_prepare_key" in n for n in launched_sp) == 3, launched_sp
        assert sum("piper_prepare_value" in n for n in launched_sp) == 3, launched_sp
        assert sum("piper_attention_" in n for n in launched_sp) > 1, launched_sp
        torch.testing.assert_close(out_sp, ref_sp, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
@_native_piper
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
    """Verify fused Piper Q/K prep skips qkv_prepare_kernel while retaining tiny-M & Norm.layer."""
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
        assert not any("prepare_attention_qkv" in op for op in cap_u.ops), cap_u.ops
        assert not any("qkv_prepare_kernel" in n for n in launched_u), launched_u
        assert sum("piper_prepare_key" in n for n in launched_u) == 1, launched_u
        assert sum("piper_prepare_value" in n for n in launched_u) == 1, launched_u
        assert sum("piper_prepare_query" in n for n in launched_u) == 1, launched_u
        assert sum("piper_attention_" in n for n in launched_u) == 1, launched_u
        assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in n for n in launched_u)

        with capture_triton_launches() as launched_c:
            out_c = projected_attention(x, *ws, workspace_bytes=1, **kw)
            torch.cuda.synchronize()
        assert not any("qkv_prepare_kernel" in n for n in launched_c), launched_c
        assert sum("piper_prepare_key" in n for n in launched_c) == 4, launched_c
        assert sum("piper_prepare_value" in n for n in launched_c) == 4, launched_c
        assert sum("piper_prepare_query" in n for n in launched_c) == 4, launched_c
        assert sum("piper_attention_" in n for n in launched_c) == 4, launched_c
        ref = projected_attention_sdpa_oracle(x, *refs, **kw)
        torch.testing.assert_close(out_u, ref, rtol=9e-2, atol=9e-2)
        torch.testing.assert_close(out_c, out_u, rtol=2e-2, atol=2e-2)

        # Tiny-batch decode retains joint Q/K fusion and unchunked piper_attention custom_op.
        s_tiny = 16
        kw_tiny = {
            **kw,
            "cos": cos[:s_tiny],
            "sin": sin[:s_tiny],
            "attn_gate": gate[:1, :s_tiny],
        }
        with _CapturePiperOps() as cap_tiny, capture_triton_launches() as launched_tiny:
            out_tiny = projected_attention(x[:1, :s_tiny], *ws, **kw_tiny)
            torch.cuda.synchronize()
        assert any("piper_attention" in op for op in cap_tiny.ops), cap_tiny.ops
        assert sum("qkv_prepare_kernel" in n for n in launched_tiny) == 1, launched_tiny
        ref_tiny = projected_attention_sdpa_oracle(x[:1, :s_tiny], *refs, **kw_tiny)
        torch.testing.assert_close(out_tiny, ref_tiny, rtol=9e-2, atol=9e-2)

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


def _unfused_sparse_projected_reference(
    x: torch.Tensor,
    refs: tuple[torch.Tensor, ...],
    biases: dict[str, Any],
    kw: dict[str, Any],
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    b, s, dim = x.shape
    q_ref = _oracle_qk_transform(
        torch.nn.functional.linear(x, refs[0], biases["q_bias"]).view(b, s, q_heads, head_dim),
        kw["q_norm"],
        kw["cos"],
        kw["sin"],
    ).to(dtype=x.dtype)
    k_ref = _oracle_qk_transform(
        torch.nn.functional.linear(x, refs[1], biases["k_bias"]).view(b, s, kv_heads, head_dim),
        kw["k_norm"],
        kw["cos"],
        kw["sin"],
    ).to(dtype=x.dtype)
    v_ref = torch.nn.functional.linear(x, refs[2], biases["v_bias"]).view(b, s, kv_heads, head_dim)
    att_ref = sparse_piper_attention(
        q_ref,
        k_ref,
        v_ref,
        kw["sparse"],
        sparse_key_blocks=kw["sparse_key_blocks"],
        force_block_indices=kw.get("force_block_indices"),
        force_block_counts=kw.get("force_block_counts"),
    )
    return torch.nn.functional.linear(att_ref.reshape(b, s, dim), refs[3], biases["o_bias"])


@_gpu
@pytest.mark.gpu
@_native_piper
@pytest.mark.parametrize(
    ("head_dim", "kind", "norm_kind", "rotary_dim", "sparse_mode"),
    [
        pytest.param(64, "dense", "weightless", 48, "dense", id="d64-dense-wl-r48"),
        pytest.param(128, "dense", "weight_offset", 96, "dense", id="d128-dense-off-r96"),
        pytest.param(128, "dense", "weighted", 128, "sparse_minmax", id="d128-bf16-sparse-r128"),
        pytest.param(
            128, "trellis", "weight_offset", 96, "sparse_minmax", id="d128-trellis-sparse-r96"
        ),
        pytest.param(256, "int8", "weight_offset", 192, "dense", id="d256-int8-off-r192"),
        pytest.param(256, "int8", "weightless", 256, "sparse_minmax", id="d256-int8-sparse-r256"),
        pytest.param(256, "dense", "weighted", 96, "sparse_zero", id="d256-dense-sparse0-r96"),
    ],
)
def test_gpu_fused_piper_qk_norm_rope_projected_attention_parity(
    head_dim: int,
    kind: Literal["dense", "int8", "trellis"],
    norm_kind: Literal["weightless", "weighted", "weight_offset"],
    rotary_dim: int,
    sparse_mode: Literal["dense", "sparse_minmax", "sparse_zero"],
) -> None:
    """Verify fused Piper Q/K prep across dense & sparse general paths, norms, and partial RoPE."""
    torch.manual_seed(920 + head_dim + rotary_dim)
    b, s, q_heads, kv_heads = 1, 192, 4, 2
    dim = q_heads * head_dim
    x = _rand(b, s, dim, scale=0.3)
    ws, refs, biases = _make_block(
        head_dim, q_heads=q_heads, kv_heads=kv_heads, kind=kind, seed=923
    )
    cos, sin = make_rope(s, rotary_dim, device="cuda", dtype=torch.bfloat16)

    def _build_norm() -> Norm:
        if norm_kind == "weightless":
            return Norm.rms(eps=1e-6)
        if norm_kind == "weighted":
            return Norm.rms(_rand(head_dim, scale=0.1) + 1.0, eps=1e-5)
        return Norm.rms(_rand(head_dim, scale=0.1), eps=1e-6, weight_offset=1.0)

    kw: dict[str, Any] = {
        "head_dim": head_dim,
        "q_norm": _build_norm(),
        "k_norm": _build_norm(),
        "cos": cos,
        "sin": sin,
        **biases,
    }
    if sparse_mode == "dense":
        kw["is_causal"] = True
    elif sparse_mode == "sparse_minmax":
        kw["sparse"] = SparsePiperConfig((0.5, 0.5, 1.0, 1.0), routing="minmax")
        kw["sparse_key_blocks"] = 2
    else:
        kw["sparse"] = SparsePiperConfig(0.0)
        kw["sparse_key_blocks"] = 2
        kw["force_block_indices"] = torch.tensor(
            [[0, 1], [1, 0], [0, 1]], device="cuda", dtype=torch.int32
        )
        kw["force_block_counts"] = torch.tensor([2, 1, 2], device="cuda", dtype=torch.int32)

    with torch.inference_mode():
        with capture_triton_launches() as launched:
            out = projected_attention(x, *ws, **kw)
            torch.cuda.synchronize()
        assert not any("qkv_prepare_kernel" in n for n in launched), launched
        assert sum("piper_prepare_query" in n for n in launched) == 1, launched
        assert sum("piper_prepare_key" in n for n in launched) == 1, launched

        if sparse_mode == "dense":
            ref = projected_attention_sdpa_oracle(x, *refs, **kw)
            torch.testing.assert_close(out, ref, rtol=9e-2, atol=9e-2)
        else:
            ref_out = _unfused_sparse_projected_reference(
                x, refs, biases, kw, q_heads=q_heads, kv_heads=kv_heads, head_dim=head_dim
            )
            torch.testing.assert_close(out, ref_out, rtol=9e-2, atol=9e-2)
            # Also verify exact agreement with torch.compile(fullgraph=True, dynamic=True) path.
            if sparse_mode == "sparse_minmax" and kind == "int8":
                _assert_one_frame_compile(
                    lambda inp, c, sn: projected_attention(
                        inp,
                        *ws,
                        head_dim=head_dim,
                        q_norm=kw["q_norm"],
                        k_norm=kw["k_norm"],
                        cos=c,
                        sin=sn,
                        sparse=kw["sparse"],
                        sparse_key_blocks=2,
                        **biases,
                    ),
                    [
                        (
                            _rand(1, seq, dim, scale=0.3),
                            *make_rope(seq, rotary_dim, device="cuda", dtype=torch.bfloat16),
                        )
                        for seq in (192, 256)
                    ],
                )
    if (head_dim, kind, sparse_mode) == (256, "int8", "dense"):
        # Verify CUDA Graph capture & replay on fused streaming projected_attention (partial RoPE).
        x_buf = x.clone()
        out_buf = torch.empty_like(x_buf)
        with torch.inference_mode():
            projected_attention(x_buf, *ws, out=out_buf, **kw)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                projected_attention(x_buf, *ws, out=out_buf, **kw)
            x_buf.copy_(_rand(b, s, dim, scale=0.3))
            out_buf.zero_()
            graph.replay()
            torch.testing.assert_close(
                out_buf, projected_attention(x_buf, *ws, **kw), rtol=0, atol=0
            )


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_fused_piper_qk_norm_rope_edge_fallbacks_and_block_lengths() -> None:
    """Verify eps==0 fallback, sparse coarse_gate fallback, and fused sparse block_lengths."""
    torch.manual_seed(933)
    b, s, q_heads, kv_heads, head_dim = 1, 192, 4, 2, 128
    dim = q_heads * head_dim
    x = _rand(b, s, dim, scale=0.3)
    ws, refs, biases = _make_block(
        head_dim, q_heads=q_heads, kv_heads=kv_heads, kind="dense", seed=935
    )
    cos, sin = make_rope(s, 96, device="cuda", dtype=torch.float32)
    qn_zero_eps = Norm.rms(_rand(head_dim, scale=0.1) + 1.0, eps=0.0)
    kn_zero_eps = Norm.rms(_rand(head_dim, scale=0.1) + 1.0, eps=0.0)

    with torch.inference_mode():
        # 1) eps == 0.0 must fall back safely on both streaming dense and sparse general paths.
        out_eps0 = projected_attention(
            x,
            *ws,
            head_dim=head_dim,
            q_norm=qn_zero_eps,
            k_norm=kn_zero_eps,
            cos=cos,
            sin=sin,
            is_causal=True,
            **biases,
        )
        ref_eps0 = projected_attention_sdpa_oracle(
            x,
            *refs,
            head_dim=head_dim,
            q_norm=qn_zero_eps,
            k_norm=kn_zero_eps,
            cos=cos,
            sin=sin,
            is_causal=True,
            **biases,
        )
        torch.testing.assert_close(out_eps0, ref_eps0, rtol=9e-2, atol=9e-2)

        # 2) Sparse coarse_gate fuses QK-Norm+RoPE + coarse residual directly into streaming Piper.
        qn_ok = Norm.rms(_rand(head_dim, scale=0.1) + 1.0, eps=1e-6)
        kn_ok = Norm.rms(_rand(head_dim, scale=0.1) + 1.0, eps=1e-6)
        coarse_gate = _rand(b, s, q_heads, head_dim, scale=0.5)
        sp_cfg = SparsePiperConfig(0.5, routing="minmax")
        with capture_triton_launches() as launched_cg:
            out_cg = projected_attention(
                x,
                *ws,
                head_dim=head_dim,
                q_norm=qn_ok,
                k_norm=kn_ok,
                cos=cos,
                sin=sin,
                sparse=sp_cfg,
                sparse_key_blocks=2,
                coarse_gate=coarse_gate,
                coarse_scale=head_dim**-0.5,
                **biases,
            )
            torch.cuda.synchronize()
        assert not any("qkv_prepare_kernel" in n for n in launched_cg), launched_cg
        # Compare against explicit unfused sparse + coarse residual.
        q_r = _oracle_qk_transform(
            torch.nn.functional.linear(x, refs[0], biases["q_bias"]).view(b, s, q_heads, head_dim),
            qn_ok,
            cos,
            sin,
        ).to(dtype=x.dtype)
        k_r = _oracle_qk_transform(
            torch.nn.functional.linear(x, refs[1], biases["k_bias"]).view(b, s, kv_heads, head_dim),
            kn_ok,
            cos,
            sin,
        ).to(dtype=x.dtype)
        v_r = torch.nn.functional.linear(x, refs[2], biases["v_bias"]).view(
            b, s, kv_heads, head_dim
        )
        att_sp = sparse_piper_attention(q_r, k_r, v_r, sp_cfg, sparse_key_blocks=2)
        att_cg = sparse_piper_coarse_residual(
            q_r, k_r, v_r, coarse_gate, routing="minmax", coarse_scale=head_dim**-0.5
        )
        exp_cg = torch.nn.functional.linear(
            (att_sp.float() + att_cg.float()).to(dtype=x.dtype).reshape(b, s, dim),
            refs[3],
            biases["o_bias"],
        )
        torch.testing.assert_close(out_cg, exp_cg, rtol=9e-2, atol=9e-2)

        # Explicit coarse_key_blocks < sparse_key_blocks falls back cleanly to unfused coarse.
        out_cg_small = projected_attention(
            x,
            *ws,
            head_dim=head_dim,
            q_norm=qn_ok,
            k_norm=kn_ok,
            cos=cos,
            sin=sin,
            sparse=sp_cfg,
            sparse_key_blocks=2,
            coarse_gate=coarse_gate,
            coarse_scale=head_dim**-0.5,
            coarse_key_blocks=1,
            **biases,
        )
        att_cg_small = sparse_piper_coarse_residual(
            q_r,
            k_r,
            v_r,
            coarse_gate,
            routing="minmax",
            coarse_scale=head_dim**-0.5,
            coarse_key_blocks=1,
        )
        exp_cg_small = torch.nn.functional.linear(
            (att_sp.float() + att_cg_small.float()).to(dtype=x.dtype).reshape(b, s, dim),
            refs[3],
            biases["o_bias"],
        )
        torch.testing.assert_close(out_cg_small, exp_cg_small, rtol=9e-2, atol=9e-2)

        # 3) Sparse block_lengths with fused QK-Norm + partial FP32 RoPE skips qkv_prepare_kernel.
        block_lengths = torch.tensor([64, 17, 9], device="cuda", dtype=torch.int32)
        with capture_triton_launches() as launched_bl:
            out_bl = projected_attention(
                x,
                *ws,
                head_dim=head_dim,
                q_norm=qn_ok,
                k_norm=kn_ok,
                cos=cos,
                sin=sin,
                sparse=sp_cfg,
                sparse_key_blocks=2,
                block_lengths=block_lengths,
                **biases,
            )
            torch.cuda.synchronize()
        assert not any("qkv_prepare_kernel" in n for n in launched_bl), launched_bl
        att_bl = sparse_piper_attention(
            q_r, k_r, v_r, sp_cfg, sparse_key_blocks=2, block_lengths=block_lengths
        )
        exp_bl = torch.nn.functional.linear(att_bl.reshape(b, s, dim), refs[3], biases["o_bias"])
        valid_rows = (torch.arange(64, device="cuda")[None, :] < block_lengths[:, None]).reshape(-1)
        torch.testing.assert_close(
            out_bl[:, valid_rows], exp_bl[:, valid_rows], rtol=9e-2, atol=9e-2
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
        (False, None, 0, True),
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
    assert peaks[0] - peaks[1] >= 50 * 1024 * 1024, (
        f"saved {(peaks[0] - peaks[1]) / 1e6:.1f} MB ({kind})"
    )
    assert peaks[1] <= 45 * 1024 * 1024, f"tight peak {peaks[1] / 1e6:.1f} MB ({kind})"


@_gpu
@pytest.mark.gpu
@_native_piper
@pytest.mark.parametrize(
    ("head_dim", "kind", "dtype", "out_features_override"),
    [
        pytest.param(64, "dense", torch.float16, None, id="d64-fp16-eq"),
        pytest.param(128, "int8", torch.bfloat16, 768, id="d128-int8-wider-out"),
        pytest.param(256, "int8", torch.bfloat16, 512, id="d256-int8-narrow-out"),
        pytest.param(256, "int8", torch.bfloat16, 1025, id="d256-int8-odd-wider-out"),
        pytest.param(256, "trellis", torch.bfloat16, None, id="d256-trellis-eq"),
        pytest.param(256, "trellis", torch.bfloat16, 1025, id="d256-trellis-odd-wider-out"),
    ],
)
def test_gpu_streaming_target_reuse_and_noncontiguous_out_parity(
    head_dim: int,
    kind: Literal["dense", "int8", "trellis"],
    dtype: torch.dtype,
    out_features_override: int | None,
) -> None:
    """Verify streaming direct-target write, guard regions, odd wider O, and strided out."""
    torch.manual_seed(971 + head_dim)
    b, s, q_heads, kv_heads = 2, 195, 4, 2
    q_width = q_heads * head_dim
    out_features = q_width if out_features_override is None else out_features_override
    x = _rand(b, s, q_width, dtype=dtype)
    sc = 0.2 / math.sqrt(q_width)
    q_hp = _rand(q_width, q_width, dtype=dtype, scale=sc)
    k_hp = _rand(kv_heads * head_dim, q_width, dtype=dtype, scale=sc)
    v_hp = _rand(kv_heads * head_dim, q_width, dtype=dtype, scale=sc)
    o_hp = _rand(out_features, q_width, dtype=dtype, scale=sc)
    o_bias = _rand(out_features, dtype=dtype, scale=0.02)
    hp_ws = (q_hp, k_hp, v_hp, o_hp)
    if kind == "int8":
        ws: tuple[torch.Tensor, ...] = tuple(
            ConvRotInt8Tensor.from_hp(w, group_size=64) for w in hp_ws
        )
        refs = hp_ws
    elif kind == "trellis":
        pairs = [_make_trellis(w, seed=971 + head_dim + i) for i, w in enumerate(hp_ws)]
        ws, refs = tuple(p[0] for p in pairs), tuple(p[1] for p in pairs)
    else:
        ws = refs = hp_ws
    cos, sin = make_rope(s, head_dim, device="cuda", dtype=dtype)
    gate = _rand(b, s, q_heads, 1, dtype=dtype, scale=1.5)
    kw: dict[str, Any] = {
        "head_dim": head_dim,
        "o_bias": o_bias,
        "cos": cos,
        "sin": sin,
        "is_causal": True,
        "attn_gate": gate,
    }
    with torch.inference_mode():
        ref = projected_attention_sdpa_oracle(x, *refs, **kw)
        out_u = projected_attention(x, *ws, **kw)
        # Contiguous direct out slice with untouched guard regions (multi-chunk, B=2, target reuse).
        backing_c = torch.full((3, b, s, out_features), -7.0, device="cuda", dtype=dtype)
        out_contig = backing_c[1]
        got_c = projected_attention(x, *ws, out=out_contig, workspace_bytes=1, **kw)
        assert got_c is out_contig
        assert bool((backing_c[0] == -7.0).all())
        assert bool((backing_c[2] == -7.0).all())
        torch.testing.assert_close(got_c, out_u, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(got_c, ref, rtol=9e-2, atol=9e-2)

        # Non-contiguous strided out buffer (copy-back fallback preserves caller storage).
        backing = torch.full((b, s * 2, out_features), -3.0, device="cuda", dtype=dtype)
        out_strided = backing[:, ::2, :]
        got_s = projected_attention(x, *ws, out=out_strided, workspace_bytes=1, **kw)
        assert got_s is out_strided
        torch.testing.assert_close(got_s, got_c, rtol=2e-2, atol=2e-2)
        assert bool((backing[:, 1::2, :] == -3.0).all())


@_gpu
@pytest.mark.gpu
@_native_piper
@pytest.mark.parametrize("kind", ["dense", "int8", "trellis"])
def test_gpu_streaming_direct_out_increments_autograd_version(
    kind: Literal["dense", "int8", "trellis"],
) -> None:
    """Direct streaming writes into ``out=`` must bump autograd version counters."""
    torch.manual_seed(977)
    x = _rand(1, 128, 1024)
    ws, _, _ = _make_block(256, kind=kind, seed=979, with_bias=False)
    buf = torch.randn(1, 128, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    loss = (buf * buf).sum()
    v0 = buf._version
    with torch.no_grad():
        got = projected_attention(x, *ws, head_dim=256, out=buf.detach(), workspace_bytes=1)
    assert got.data_ptr() == buf.data_ptr()
    assert buf._version > v0
    with pytest.raises(RuntimeError, match="inplace operation"):
        loss.backward()


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_streaming_8192_cap_single_window_spec_and_inplace_residual() -> None:
    """Lock 8,192-row default Q cap, single causal/windowed specialization, and out-is-residual."""
    torch.manual_seed(980)
    # 1) Default workspace_bytes=None still caps Q chunks at 8,192 rows while prepping K/V once.
    s_long, hd_cap, dim_cap = 8256, 64, 128
    x_long = _rand(1, s_long, dim_cap, scale=0.2)
    ws_cap, _, _ = _make_block(hd_cap, q_heads=2, kv_heads=1, seed=981, with_bias=False)
    with torch.inference_mode():
        with capture_triton_launches() as launched_long:
            out_long = projected_attention(x_long, *ws_cap, head_dim=hd_cap, is_causal=True)
            torch.cuda.synchronize()
        assert sum("piper_prepare_key" in n for n in launched_long) == 2, launched_long
        assert sum("piper_prepare_value" in n for n in launched_long) == 2, launched_long
        assert sum("piper_prepare_query" in n for n in launched_long) == 2, launched_long
        assert sum("piper_attention_" in n for n in launched_long) == 2, launched_long
        out_tight = projected_attention(
            x_long, *ws_cap, head_dim=hd_cap, is_causal=True, workspace_bytes=1
        )
        torch.testing.assert_close(out_long, out_tight, rtol=2e-2, atol=2e-2)

    # 2) Cross-attention with seq_q > seq_kv and window_right=0 uses one attention binary across
    #    all Q chunks (no dual causal + windowed specialization within a single call).
    b, sq, sk, hd, dim = 2, 197, 131, 256, 1024
    x = _rand(b, sq, dim, scale=0.2)
    kv = _rand(b, sk, dim, scale=0.2)
    ws, _, _ = _make_block(hd, kind="int8", seed=982, with_bias=False)
    with torch.inference_mode():
        expected = projected_attention(x, *ws, head_dim=hd, kv_input=kv, window_right=0)
        with capture_triton_launch_metadata() as meta:
            chunked = projected_attention(
                x, *ws, head_dim=hd, kv_input=kv, window_right=0, workspace_bytes=1
            )
            torch.cuda.synchronize()
        attn_fns = [
            rec["function"] for rec in meta if "piper_attention_" in str(rec.get("name", ""))
        ]
        assert len(attn_fns) == 4
        assert len(set(attn_fns)) == 1, "expected single windowed specialization across chunks"
        torch.testing.assert_close(chunked, expected, rtol=2e-2, atol=2e-2)

        # 3) out is residual (both contiguous and strided with guard slots) in chunked streaming.
        res_base = _rand(b, sq, dim, scale=0.2)
        exp_res = projected_attention(x, *ws, head_dim=hd, residual=res_base)
        res_contig = res_base.clone()
        got_rc = projected_attention(
            x, *ws, head_dim=hd, residual=res_contig, out=res_contig, workspace_bytes=1
        )
        assert got_rc is res_contig
        torch.testing.assert_close(got_rc, exp_res, rtol=2e-2, atol=2e-2)

        backing_r = torch.full((b, sq * 2, dim), -5.0, device="cuda", dtype=torch.bfloat16)
        backing_r[:, ::2, :].copy_(res_base)
        res_strided = backing_r[:, ::2, :]
        got_rs = projected_attention(
            x, *ws, head_dim=hd, residual=res_strided, out=res_strided, workspace_bytes=1
        )
        assert got_rs is res_strided
        assert bool((backing_r[:, 1::2, :] == -5.0).all())
        torch.testing.assert_close(got_rs, exp_res, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# 5. Dynamic Compile (1-Frame), CUDA Graph Replay & View/Storage Edge Cases
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@_native_piper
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
    if kind == "int8" and head_dim in (128, 256):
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
@_native_piper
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


# ---------------------------------------------------------------------------
# 6. Streaming Sparse projected_attention (minmax & mean, coarse_gate/weight,
#    force_blocks/zero-ratio, block_lengths, out/aliasing, compile, CUDA Graph)
# ---------------------------------------------------------------------------


def _sparse_oracle(
    x: torch.Tensor,
    refs: tuple[torch.Tensor, ...],
    biases: dict[str, Any],
    kw: dict[str, Any],
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    coarse_gate_ref: torch.Tensor | None = None,
    coarse_gate_bias: torch.Tensor | None = None,
    attn_gate_ref: torch.Tensor | None = None,
) -> torch.Tensor:
    b, s, dim = x.shape
    h = x
    if kw.get("norm") is not None:
        from piper_kernels._norm.reference import apply_core_norm  # noqa: PLC0415

        h = apply_core_norm(h.float(), kw["norm"]).to(dtype=x.dtype)
    q = _oracle_qk_transform(
        torch.nn.functional.linear(h, refs[0], biases.get("q_bias")).view(b, s, q_heads, head_dim),
        kw.get("q_norm"),
        kw.get("cos"),
        kw.get("sin"),
    ).to(dtype=x.dtype)
    k = _oracle_qk_transform(
        torch.nn.functional.linear(h, refs[1], biases.get("k_bias")).view(b, s, kv_heads, head_dim),
        kw.get("k_norm"),
        kw.get("cos"),
        kw.get("sin"),
    ).to(dtype=x.dtype)
    v = torch.nn.functional.linear(h, refs[2], biases.get("v_bias")).view(b, s, kv_heads, head_dim)
    att = sparse_piper_attention(
        q,
        k,
        v,
        kw["sparse"],
        sparse_key_blocks=kw["sparse_key_blocks"],
        sparse_query_blocks=kw.get("sparse_query_blocks"),
        block_lengths=kw.get("block_lengths"),
        force_block_indices=kw.get("force_block_indices"),
        force_block_counts=kw.get("force_block_counts"),
        sinks=kw.get("sinks"),
    )
    cg = kw.get("coarse_gate")
    if coarse_gate_ref is not None:
        cg = torch.nn.functional.linear(h, coarse_gate_ref, coarse_gate_bias).view(
            b, s, q_heads, head_dim
        )
    if cg is not None:
        coarse = sparse_piper_coarse_residual(
            q,
            k,
            v,
            cg,
            routing=kw["sparse"].routing,
            coarse_scale=kw["coarse_scale"],
            coarse_key_blocks=kw.get("coarse_key_blocks"),
            block_lengths=kw.get("block_lengths"),
        )
        att = (att.float() + coarse.float()).to(dtype=x.dtype)
    ag = kw.get("attn_gate")
    if attn_gate_ref is not None:
        ag_raw = torch.nn.functional.linear(h, attn_gate_ref, biases.get("attn_gate_bias"))
        ag = ag_raw.view(b, s, q_heads, ag_raw.shape[-1] // q_heads)
    if ag is not None:
        att = (att.float() * torch.sigmoid(ag.float())).to(dtype=x.dtype)
    out = torch.nn.functional.linear(att.reshape(b, s, dim), refs[3], biases.get("o_bias"))
    res = kw.get("residual")
    if res is not None:
        rg = kw.get("residual_gate")
        rgi = kw.get("residual_gate_indices")
        if rg is not None and rgi is not None:
            g = rg.index_select(0, rgi.long()).view(b, s, dim)
            out = (res.float() + g.float() * out.float()).to(dtype=x.dtype)
        elif rg is not None:
            out = (res.float() + rg.float() * out.float()).to(dtype=x.dtype)
        else:
            out = (res.float() + out.float()).to(dtype=x.dtype)
    return out


def _build_sparse_case_kwargs(
    *,
    b: int,
    s: int,
    head_dim: int,
    q_heads: int,
    kind: Literal["dense", "int8", "trellis"],
    routing: Literal["minmax", "mean"],
    coarse_mode: Literal["none", "gate", "weight"],
    use_block_lengths: bool,
    ag_w: torch.Tensor | None,
    biases: dict[str, Any],
) -> tuple[dict[str, Any], torch.Tensor | None, torch.Tensor | None]:
    dim = q_heads * head_dim
    num_blocks = (s + 63) // 64
    cos, sin = make_rope(s, head_dim // 2 if head_dim == 256 else head_dim, device="cuda")
    kw: dict[str, Any] = {
        "head_dim": head_dim,
        "norm": _make_norm("rms_offset", b, s, dim),
        "q_norm": _qk_rms_offset(head_dim),
        "k_norm": _qk_rms_offset(head_dim),
        "cos": cos,
        "sin": sin,
        "sparse": SparsePiperConfig((0.5, 0.5, 1.0, 0.5), routing=routing),
        "sparse_key_blocks": 2,
        "sparse_query_blocks": num_blocks - 1,
        "sinks": torch.tensor([0.5, -1.0, 1.5, -math.inf], device="cuda", dtype=torch.float32),
        **biases,
    }
    if use_block_lengths:
        kw["block_lengths"] = torch.tensor([64, 33, 64, 17], device="cuda", dtype=torch.int32)
    if coarse_mode == "none":
        kw["force_block_indices"] = torch.tensor(
            [[0, 1], [1, 0], [0, 1], [1, 0]][:num_blocks], device="cuda", dtype=torch.int32
        )
        kw["force_block_counts"] = torch.tensor(
            [1, 1, 2, 1][:num_blocks], device="cuda", dtype=torch.int32
        )
    if ag_w is not None:
        kw["attn_gate_weight"] = ag_w
    elif coarse_mode == "gate":
        kw["attn_gate"] = _rand(b, s, q_heads, 1, scale=1.0)
    if coarse_mode == "weight":
        cg_hp = _rand(dim, dim, scale=0.2 / math.sqrt(dim))
        if kind == "int8":
            cg_w: torch.Tensor = ConvRotInt8Tensor.from_hp(cg_hp, group_size=64)
            cg_r: torch.Tensor | None = cg_hp
        elif kind == "trellis":
            cg_w, cg_r = _make_trellis(cg_hp, seed=1199)
        else:
            cg_w = cg_r = cg_hp
        cg_bias: torch.Tensor | None = _rand(dim, scale=0.03)
        kw["coarse_gate_weight"] = cg_w
        kw["coarse_gate_bias"] = cg_bias
        kw["coarse_scale"] = head_dim**-0.5
        if use_block_lengths:
            kw["coarse_key_blocks"] = 3
        kw["residual"] = _rand(b, s, dim, scale=0.2)
        kw["residual_gate"] = _rand(3, dim, scale=0.5)
        kw["residual_gate_indices"] = torch.arange(b * s, device="cuda", dtype=torch.int32) % 3
        return kw, cg_r, cg_bias
    if coarse_mode == "gate":
        kw["coarse_gate"] = _rand(b, s, q_heads, head_dim, scale=0.4)
        kw["coarse_scale"] = head_dim**-0.5
        kw["coarse_key_blocks"] = 3
    return kw, None, None


@_gpu
@pytest.mark.gpu
@_native_piper
@pytest.mark.parametrize(
    ("head_dim", "kind", "routing", "coarse_mode", "use_block_lengths"),
    [
        pytest.param(64, "dense", "minmax", "weight", False, id="d64-bf16-minmax-cgw"),
        pytest.param(128, "dense", "minmax", "weight", True, id="d128-bf16-minmax-cgw-bl"),
        pytest.param(128, "trellis", "minmax", "gate", False, id="d128-trellis-minmax-cg"),
        pytest.param(128, "dense", "mean", "weight", True, id="d128-bf16-mean-cgw-bl"),
        pytest.param(256, "int8", "minmax", "weight", False, id="d256-int8-minmax-cgw"),
        pytest.param(256, "trellis", "mean", "gate", False, id="d256-trellis-mean-cg"),
        pytest.param(256, "dense", "minmax", "none", True, id="d256-bf16-minmax-force-bl"),
    ],
)
def test_gpu_streaming_sparse_parity_routing_coarse_and_chunking(
    head_dim: int,
    kind: Literal["dense", "int8", "trellis"],
    routing: Literal["minmax", "mean"],
    coarse_mode: Literal["none", "gate", "weight"],
    use_block_lengths: bool,
) -> None:
    """Verify streaming sparse projected_attention across D=64/128/256, formats, routing, coarse."""
    torch.manual_seed(1100 + head_dim + int(routing == "mean") * 7 + int(use_block_lengths) * 13)
    b, s, q_heads, kv_heads = 2, (256 if use_block_lengths else 197), 4, 2
    num_blocks = (s + 63) // 64
    x = _rand(b, s, q_heads * head_dim, scale=0.25)
    gate_dim = q_heads if coarse_mode == "weight" else None
    ws_all, refs_all, biases = _make_block(
        head_dim, q_heads=q_heads, kv_heads=kv_heads, kind=kind, seed=1111, gate_dim=gate_dim
    )
    ws, refs = ws_all[:4], refs_all[:4]
    ag_w, ag_r = (ws_all[4], refs_all[4]) if gate_dim is not None else (None, None)
    kw, cg_r, cg_bias = _build_sparse_case_kwargs(
        b=b,
        s=s,
        head_dim=head_dim,
        q_heads=q_heads,
        kind=kind,
        routing=routing,
        coarse_mode=coarse_mode,
        use_block_lengths=use_block_lengths,
        ag_w=ag_w,
        biases=biases,
    )

    with torch.inference_mode():
        with capture_triton_launches() as launched_full:
            out_full = projected_attention(x, *ws, **kw)
            torch.cuda.synchronize()
        with capture_triton_launches() as launched_tight:
            out_tight = projected_attention(x, *ws, workspace_bytes=1, **kw)
            torch.cuda.synchronize()
        assert not any("qkv_prepare_kernel" in n for n in launched_full), launched_full
        assert not any("qkv_prepare_kernel" in n for n in launched_tight), launched_tight
        assert not any("sparse_piper_block_summary_kernel" in n for n in launched_full), (
            launched_full
        )
        assert not any("sparse_piper_block_summary_kernel" in n for n in launched_tight), (
            launched_tight
        )
        assert sum("piper_prepare_key" in n for n in launched_tight) == num_blocks, launched_tight
        assert sum("piper_prepare_value" in n for n in launched_tight) == num_blocks, launched_tight
        assert sum("piper_prepare_query" in n for n in launched_tight) == num_blocks, launched_tight
        assert sum("piper_attention_" in n for n in launched_tight) == num_blocks, launched_tight

        ref = _sparse_oracle(
            x,
            refs,
            biases,
            kw,
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            coarse_gate_ref=cg_r,
            coarse_gate_bias=cg_bias,
            attn_gate_ref=ag_r,
        )
        if use_block_lengths:
            bl = kw["block_lengths"]
            valid_rows = (torch.arange(64, device="cuda")[None, :] < bl[:, None]).reshape(-1)
            torch.testing.assert_close(
                out_full[:, valid_rows], ref[:, valid_rows], rtol=9e-2, atol=9e-2
            )
            torch.testing.assert_close(
                out_tight[:, valid_rows], out_full[:, valid_rows], rtol=2e-2, atol=2e-2
            )
        else:
            torch.testing.assert_close(out_full, ref, rtol=9e-2, atol=9e-2)
            torch.testing.assert_close(out_tight, out_full, rtol=2e-2, atol=2e-2)


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_streaming_sparse_zero_ratio_routes() -> None:
    """Verify ratio=0 per-query routes (with and without coarse_gate_weight) under tight budget."""
    torch.manual_seed(1201)
    b, s, head_dim, q_heads, kv_heads = 2, 195, 256, 4, 2
    dim = q_heads * head_dim
    num_blocks = (s + 63) // 64
    x = _rand(b, s, dim, scale=0.25)
    (*ws, ag_w), (*refs, ag_r), biases = _make_block(
        head_dim, q_heads=q_heads, kv_heads=kv_heads, kind="int8", seed=1203, gate_dim=q_heads
    )
    cg_hp = _rand(dim, dim, scale=0.2 / math.sqrt(dim))
    cg_w = ConvRotInt8Tensor.from_hp(cg_hp, group_size=64)
    cos, sin = make_rope(s, 192, device="cuda")
    force_idx = torch.tensor([[0, 1], [1, 2], [0, 2], [2, 1]], device="cuda", dtype=torch.int32)
    force_cnt = torch.tensor([2, 1, 2, 1], device="cuda", dtype=torch.int32)

    for with_coarse in (False, True):
        z_kw: dict[str, Any] = {
            "head_dim": head_dim,
            "q_norm": _qk_rms_offset(head_dim),
            "k_norm": _qk_rms_offset(head_dim),
            "cos": cos,
            "sin": sin,
            "sparse": SparsePiperConfig(0.0),
            "sparse_key_blocks": 3,
            "force_block_indices": force_idx,
            "force_block_counts": force_cnt,
            "attn_gate_weight": ag_w,
            **biases,
        }
        if with_coarse:
            z_kw["coarse_gate_weight"] = cg_w
            z_kw["coarse_scale"] = head_dim**-0.5
        with torch.inference_mode():
            with capture_triton_launches() as launched_z:
                out_z = projected_attention(x, *ws, workspace_bytes=1, **z_kw)
                torch.cuda.synchronize()
            assert not any("qkv_prepare_kernel" in n for n in launched_z), launched_z
            assert sum("piper_prepare_query" in n for n in launched_z) == num_blocks, launched_z
            ref_z = _sparse_oracle(
                x,
                refs,
                biases,
                z_kw,
                q_heads=q_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                coarse_gate_ref=cg_hp if with_coarse else None,
                attn_gate_ref=ag_r,
            )
            torch.testing.assert_close(out_z, ref_z, rtol=9e-2, atol=9e-2)


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_streaming_sparse_out_aliasing_and_version() -> None:
    """Verify out/guard/alias/residual/version contracts and PreparedActivation on sparse stream."""
    torch.manual_seed(1211)
    b, s, head_dim, q_heads, kv_heads = 2, 195, 256, 4, 2
    dim = q_heads * head_dim
    x = _rand(b, s, dim, scale=0.25)
    (*ws, ag_w), _, biases = _make_block(
        head_dim, q_heads=q_heads, kv_heads=kv_heads, kind="int8", seed=1213, gate_dim=q_heads
    )
    cg_w = ConvRotInt8Tensor.from_hp(_rand(dim, dim, scale=0.2 / math.sqrt(dim)), group_size=64)
    cos, sin = make_rope(s, 192, device="cuda")
    sp_kw: dict[str, Any] = {
        "head_dim": head_dim,
        "q_norm": _qk_rms_offset(head_dim),
        "k_norm": _qk_rms_offset(head_dim),
        "cos": cos,
        "sin": sin,
        "sparse": SparsePiperConfig((0.5, 0.5, 1.0, 1.0), routing="minmax"),
        "sparse_key_blocks": 2,
        "coarse_gate_weight": cg_w,
        "coarse_scale": head_dim**-0.5,
        "attn_gate_weight": ag_w,
        **biases,
    }
    with torch.inference_mode():
        expected = projected_attention(x, *ws, **sp_kw)
        prep_x = prepare_input(x, ws[0])
        torch.testing.assert_close(
            projected_attention(prep_x, *ws, workspace_bytes=1, **sp_kw),
            expected,
            rtol=2e-2,
            atol=2e-2,
        )
        backing_c = torch.full((3, b, s, dim), -7.0, device="cuda", dtype=torch.bfloat16)
        out_c = backing_c[1]
        got_c = projected_attention(x, *ws, out=out_c, workspace_bytes=1, **sp_kw)
        assert got_c is out_c
        assert bool((backing_c[0] == -7.0).all())
        assert bool((backing_c[2] == -7.0).all())
        torch.testing.assert_close(got_c, expected, rtol=2e-2, atol=2e-2)

        backing_s = torch.full((b, s * 2, dim), -3.0, device="cuda", dtype=torch.bfloat16)
        got_s = projected_attention(x, *ws, out=backing_s[:, ::2, :], workspace_bytes=1, **sp_kw)
        assert bool((backing_s[:, 1::2, :] == -3.0).all())
        torch.testing.assert_close(got_s, expected, rtol=2e-2, atol=2e-2)

        x_alias = x.clone()
        got_a = projected_attention(x_alias, *ws, out=x_alias, workspace_bytes=1, **sp_kw)
        assert got_a is x_alias
        torch.testing.assert_close(got_a, expected, rtol=2e-2, atol=2e-2)

        res_base = _rand(b, s, dim, scale=0.2)
        exp_res = projected_attention(x, *ws, residual=res_base, **sp_kw)
        res_c = res_base.clone()
        got_rc = projected_attention(x, *ws, residual=res_c, out=res_c, workspace_bytes=1, **sp_kw)
        assert got_rc is res_c
        torch.testing.assert_close(got_rc, exp_res, rtol=2e-2, atol=2e-2)
        backing_r = torch.full((b, s * 2, dim), -5.0, device="cuda", dtype=torch.bfloat16)
        backing_r[:, ::2, :].copy_(res_base)
        res_s = backing_r[:, ::2, :]
        got_rs = projected_attention(x, *ws, residual=res_s, out=res_s, workspace_bytes=1, **sp_kw)
        assert got_rs is res_s
        assert bool((backing_r[:, 1::2, :] == -5.0).all())
        torch.testing.assert_close(got_rs, exp_res, rtol=2e-2, atol=2e-2)

    buf = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    loss = (buf * buf).sum()
    v0 = buf._version
    with torch.no_grad():
        got_v = projected_attention(x, *ws, out=buf.detach(), workspace_bytes=1, **sp_kw)
    assert got_v.data_ptr() == buf.data_ptr()
    assert buf._version > v0
    with pytest.raises(RuntimeError, match="inplace operation"):
        loss.backward()


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_streaming_sparse_compile_and_cudagraph() -> None:
    """Verify 1-frame dynamic compile and CUDA Graph capture/replay on streaming sparse."""
    torch.manual_seed(1231)
    head_dim, q_heads, kv_heads = 256, 4, 2
    dim = q_heads * head_dim
    (*ws, ag_w), _, biases = _make_block(
        head_dim, q_heads=q_heads, kv_heads=kv_heads, kind="int8", seed=1233, gate_dim=q_heads
    )
    cg_w = ConvRotInt8Tensor.from_hp(_rand(dim, dim, scale=0.2 / math.sqrt(dim)), group_size=64)
    qn, kn = _qk_rms_offset(head_dim), _qk_rms_offset(head_dim)
    sp_cfg = SparsePiperConfig((0.5, 0.5, 1.0, 1.0), routing="minmax")

    _assert_one_frame_compile(
        lambda inp, c, sn, bl: projected_attention(
            inp,
            *ws,
            head_dim=head_dim,
            q_norm=qn,
            k_norm=kn,
            cos=c,
            sin=sn,
            sparse=sp_cfg,
            sparse_key_blocks=2,
            block_lengths=bl,
            coarse_gate_weight=cg_w,
            coarse_scale=head_dim**-0.5,
            attn_gate_weight=ag_w,
            **biases,
        ),
        [
            (
                _rand(1, len(bl_vals) * 64, dim, scale=0.25),
                *make_rope(len(bl_vals) * 64, 192, device="cuda"),
                torch.tensor(bl_vals, device="cuda", dtype=torch.int32),
            )
            for bl_vals in ([64, 33, 17, 29, 41], [64, 48, 20, 31, 19, 55, 13])
        ],
    )

    s = 195
    x_buf = _rand(1, s, dim, scale=0.25)
    cos, sin = make_rope(s, 192, device="cuda")
    out_buf = torch.empty_like(x_buf)
    cg_kw: dict[str, Any] = {
        "head_dim": head_dim,
        "q_norm": qn,
        "k_norm": kn,
        "cos": cos,
        "sin": sin,
        "sparse": sp_cfg,
        "sparse_key_blocks": 2,
        "coarse_gate_weight": cg_w,
        "coarse_scale": head_dim**-0.5,
        "attn_gate_weight": ag_w,
        **biases,
    }
    with torch.inference_mode():
        projected_attention(x_buf, *ws, out=out_buf, **cg_kw)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            projected_attention(x_buf, *ws, out=out_buf, **cg_kw)
        x_buf.copy_(_rand(1, s, dim, scale=0.25))
        out_buf.zero_()
        graph.replay()
        torch.testing.assert_close(
            out_buf, projected_attention(x_buf, *ws, **cg_kw), rtol=0, atol=0
        )


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_streaming_sparse_workspace_bytes_bounds_peak_vram() -> None:
    """Verify tight workspace_bytes substantially lowers peak VRAM on long sparse D=256."""
    torch.manual_seed(1251)
    s, head_dim, dim = 8192, 256, 2048
    x = _rand(1, s, dim, scale=0.2)
    (*ws, ag_w), _, _ = _make_block(
        head_dim, q_heads=8, kv_heads=2, kind="int8", seed=1253, with_bias=False, gate_dim=dim
    )
    cg_w = ConvRotInt8Tensor.from_hp(_rand(dim, dim, scale=0.01), group_size=64)
    cos, sin = make_rope(s, head_dim, device="cuda", dtype=torch.bfloat16)
    kw: dict[str, Any] = {
        "head_dim": head_dim,
        "norm": _make_norm("rms_offset", 1, s, dim),
        "q_norm": _qk_rms_offset(head_dim),
        "k_norm": _qk_rms_offset(head_dim),
        "cos": cos,
        "sin": sin,
        "sparse": SparsePiperConfig(0.25, routing="minmax"),
        "sparse_key_blocks": s // 64,
        "coarse_gate_weight": cg_w,
        "coarse_scale": head_dim**-0.5,
        "attn_gate_weight": ag_w,
        "out": torch.empty_like(x),
    }
    with torch.inference_mode():
        for wb in (12 * 1024 * 1024, 1024 * 1024 * 1024):
            projected_attention(x, *ws, workspace_bytes=wb, **kw)
        torch.cuda.synchronize()
        peaks, outs = [], []
        for wb in (1024 * 1024 * 1024, 12 * 1024 * 1024):
            gc.collect()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            res = projected_attention(x, *ws, workspace_bytes=wb, **kw)
            torch.cuda.synchronize()
            peaks.append(torch.cuda.max_memory_allocated() - base)
            outs.append(res.clone())
    torch.testing.assert_close(outs[1], outs[0], rtol=2e-2, atol=2e-2)
    assert peaks[0] - peaks[1] >= 55 * 1024 * 1024, f"saved {(peaks[0] - peaks[1]) / 1e6:.1f} MB"
    # Tight working set is ~35 MB plus BLAS transient bmm workspace (32 MiB cuBLAS, 80 MiB hipBLAS).
    tight_peak_cap = (125 if torch.version.hip else 75) * 1024 * 1024
    assert peaks[1] <= tight_peak_cap, f"tight peak {peaks[1] / 1e6:.1f} MB"


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_streaming_sparse_neg_view_quantized_biases_and_gqa_routes() -> None:
    """Regression: lazy _neg_view quantized biases & coarse_gate + 4-D GQA ratio=0 routes."""
    torch.manual_seed(1271)
    b, s, head_dim, q_heads, kv_heads = 2, 195, 256, 4, 2
    dim = q_heads * head_dim
    num_blocks = (s + 63) // 64
    x = _rand(b, s, dim, scale=0.25)
    (*ws, ag_w), (*refs, ag_r), biases = _make_block(
        head_dim, q_heads=q_heads, kv_heads=kv_heads, kind="int8", seed=1273, gate_dim=q_heads
    )
    cg_hp = _rand(dim, dim, scale=0.2 / math.sqrt(dim))
    cg_w = ConvRotInt8Tensor.from_hp(cg_hp, group_size=64)
    cg_bias_base = _rand(dim, scale=0.4)
    bias_bases = {**biases, "q_bias": _rand(dim, scale=0.4), "coarse_gate_bias": cg_bias_base}
    neg_biases = {k: torch.ops.aten._neg_view(v) for k, v in bias_bases.items()}
    mat_biases = {k: (-v).contiguous() for k, v in bias_bases.items()}
    common: dict[str, Any] = {
        "head_dim": head_dim,
        "sparse": SparsePiperConfig(0.5, routing="minmax"),
        "sparse_key_blocks": 2,
        "coarse_gate_weight": cg_w,
        "coarse_scale": head_dim**-0.5,
        "attn_gate_weight": ag_w,
    }
    with torch.inference_mode():
        # Both multi-spec quantized Q+attn_gate+coarse_gate and single-spec K/V/O resolve _neg_view.
        got_neg = projected_attention(x, *ws, workspace_bytes=1, **common, **neg_biases)
        exp_mat = projected_attention(x, *ws, workspace_bytes=1, **common, **mat_biases)
        torch.testing.assert_close(got_neg, exp_mat, rtol=0, atol=0)

        # 4-D GQA-grouped per-query routes (ratio=0, strided Q, zero counts) + mean + _neg_view cg.
        cg_base = _rand(b, s, q_heads, head_dim, scale=0.4)
        fidx = torch.randint(
            0, 3, (b, kv_heads, num_blocks * 2, 2), device="cuda", dtype=torch.int32
        )[:, :, ::2, :]
        fcnt = torch.tensor(
            [[[2, 0, 1, 2], [1, 2, 0, 1]], [[0, 1, 2, 0], [2, 1, 1, 0]]],
            device="cuda",
            dtype=torch.int32,
        )
        sinks = torch.tensor([0.3, -0.5, 1.0, 0.2], device="cuda", dtype=torch.float32)
        gqa_kw: dict[str, Any] = {
            "head_dim": head_dim,
            "sparse": SparsePiperConfig(0.0, routing="mean"),
            "sparse_key_blocks": 3,
            "sparse_query_blocks": 2,
            "force_block_indices": fidx,
            "force_block_counts": fcnt,
            "sinks": torch.ops.aten._neg_view(sinks),
            "coarse_gate": torch.ops.aten._neg_view(cg_base),
            "coarse_scale": head_dim**-0.5,
            "attn_gate_weight": ag_w,
            **biases,
        }
        got_gqa = projected_attention(x, *ws, workspace_bytes=1, **gqa_kw)
        exp_gqa_mat = projected_attention(
            x,
            *ws,
            workspace_bytes=1,
            **{**gqa_kw, "sinks": (-sinks).contiguous(), "coarse_gate": (-cg_base).contiguous()},
        )
        torch.testing.assert_close(got_gqa, exp_gqa_mat, rtol=0, atol=0)
        ref_gqa = _sparse_oracle(
            x,
            refs,
            biases,
            {**gqa_kw, "sinks": (-sinks).contiguous(), "coarse_gate": (-cg_base).contiguous()},
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            attn_gate_ref=ag_r,
        )
        torch.testing.assert_close(got_gqa, ref_gqa, rtol=9e-2, atol=9e-2)
        # Dense streaming path also honors lazy _neg_view sinks.
        got_dense_neg = projected_attention(
            x, *ws, head_dim=head_dim, sinks=torch.ops.aten._neg_view(sinks), workspace_bytes=1
        )
        exp_dense_mat = projected_attention(
            x, *ws, head_dim=head_dim, sinks=(-sinks).contiguous(), workspace_bytes=1
        )
        torch.testing.assert_close(got_dense_neg, exp_dense_mat, rtol=0, atol=0)


@_gpu
@pytest.mark.gpu
@_native_piper
@pytest.mark.parametrize(
    ("kind", "head_dim", "batch", "sparse_routing"),
    [
        pytest.param("int8", 64, 1, None, id="int8-d64-b1-dense"),
        pytest.param("int8", 128, 2, None, id="int8-d128-b2-dense"),
        pytest.param("int8", 128, 2, "minmax", id="int8-d128-b2-minmax"),
        pytest.param("int8", 256, 1, "mean", id="int8-d256-b1-mean"),
        pytest.param("trellis", 128, 2, "minmax", id="trellis-d128-b2-minmax"),
        pytest.param("dense", 128, 2, None, id="bf16-d128-b2-dense"),
        pytest.param("dense", 256, 1, "mean", id="bf16-d256-b1-mean"),
    ],
)
def test_gpu_streaming_inplace_residual_and_out_aliasing_matrix(
    kind: Literal["dense", "int8", "trellis"],
    head_dim: int,
    batch: int,
    sparse_routing: Literal["minmax", "mean"] | None,
) -> None:
    """Verify in-place residual=x/out=x, residual=r/out=r, residual=r/out=x, out=x, and overlap."""
    torch.manual_seed(1301 + head_dim + batch * 11 + (0 if sparse_routing is None else 31))
    seq = 195 if sparse_routing is None else 192
    q_heads, kv_heads = 4, 2
    dim = q_heads * head_dim
    x = _rand(batch, seq, dim, scale=0.25)
    r = _rand(batch, seq, dim, scale=0.25)
    ws, _, biases = _make_block(
        head_dim, q_heads=q_heads, kv_heads=kv_heads, kind=kind, seed=1303 + head_dim
    )
    cos, sin = make_rope(seq, head_dim, device="cuda")
    kw: dict[str, Any] = {
        "head_dim": head_dim,
        "q_norm": _qk_rms_offset(head_dim),
        "k_norm": _qk_rms_offset(head_dim),
        "cos": cos,
        "sin": sin,
        **biases,
    }
    if sparse_routing is None:
        kw["is_causal"] = True
    else:
        kw["sparse"] = SparsePiperConfig((0.5, 0.5, 1.0, 0.5), routing=sparse_routing)
        kw["sparse_key_blocks"] = 2

    with torch.inference_mode():
        # Reference outputs with fresh disjoint allocations (no aliasing).
        ref_no_res = projected_attention(x, *ws, **kw)
        ref_res_x = projected_attention(x, *ws, residual=x, **kw)
        ref_res_r = projected_attention(x, *ws, residual=r, **kw)

        # 1) residual=x, out=x (in-place on input) with chunking and untouched guard slabs.
        arena = torch.full((3, batch, seq, dim), 7.5, device="cuda", dtype=torch.bfloat16)
        x_rx = arena[1].copy_(x)
        with capture_triton_launches() as launched_rx:
            got_rx = projected_attention(
                x_rx, *ws, residual=x_rx, out=x_rx, workspace_bytes=1, **kw
            )
            torch.cuda.synchronize()
        assert got_rx is x_rx
        assert torch.all(arena[[0, 2]] == 7.5)
        torch.testing.assert_close(got_rx, ref_res_x, rtol=2e-2, atol=2e-2)
        if kind == "int8":
            assert not any(n == "residual_add_kernel" for n in launched_rx), launched_rx
        else:
            assert any(n == "residual_add_kernel" for n in launched_rx), launched_rx

        # 2) residual=r, out=r (in-place on separate residual).
        r_rr = r.clone()
        got_rr = projected_attention(x, *ws, residual=r_rr, out=r_rr, workspace_bytes=1, **kw)
        assert got_rr is r_rr
        torch.testing.assert_close(got_rr, ref_res_r, rtol=2e-2, atol=2e-2)

        # 3) residual=r, out=x (out aliases input while residual is distinct!).
        x_ro = x.clone()
        got_ro = projected_attention(x_ro, *ws, residual=r, out=x_ro, workspace_bytes=1, **kw)
        assert got_ro is x_ro
        torch.testing.assert_close(got_ro, ref_res_r, rtol=2e-2, atol=2e-2)

        # 4) out=x (no residual, in-place on input).
        x_ox = x.clone()
        got_ox = projected_attention(x_ox, *ws, out=x_ox, workspace_bytes=1, **kw)
        assert got_ox is x_ox
        torch.testing.assert_close(got_ox, ref_no_res, rtol=2e-2, atol=2e-2)

        # 5) Partial / offset slice overlap (input & out overlap non-identically -> safe fallback).
        big = torch.randn(batch, seq + 1, dim, device="cuda", dtype=torch.bfloat16) * 0.25
        in_slice = big[:, :seq]
        out_slice = big[:, 1 : seq + 1]
        exp_part = projected_attention(in_slice.clone(), *ws, **kw)
        got_part = projected_attention(in_slice, *ws, out=out_slice, workspace_bytes=1, **kw)
        assert got_part is out_slice
        torch.testing.assert_close(got_part, exp_part, rtol=2e-2, atol=2e-2)


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_streaming_inplace_out_wider_than_q_residual_gates_and_compile() -> None:
    """Verify out=x with out_features > q_width, broadcast/indexed/mixed gates, and compile."""
    torch.manual_seed(1351)
    b, s, head_dim = 2, 192, 128
    q_width, out_dim = 2 * head_dim, 4 * head_dim  # out_features > q_width (reuse_target_for_attn)
    x = _rand(b, s, out_dim, scale=0.25)
    r = _rand(b, s, out_dim, scale=0.25)
    for kind in ("int8", "dense"):
        gen = torch.Generator(device="cpu").manual_seed(1353)
        raw = [
            (torch.randn(m, n, generator=gen) * 0.04).to(device="cuda", dtype=torch.bfloat16)
            for m, n in (
                (q_width, out_dim),
                (q_width, out_dim),
                (q_width, out_dim),
                (out_dim, q_width),
            )
        ]
        ws = (
            tuple(ConvRotInt8Tensor.from_hp(t, group_size=64) for t in raw)
            if kind == "int8"
            else tuple(raw)
        )
        with torch.inference_mode():
            ref = projected_attention(x, *ws, head_dim=head_dim, is_causal=True)
            x_ox = x.clone()
            got = projected_attention(
                x_ox, *ws, head_dim=head_dim, is_causal=True, out=x_ox, workspace_bytes=1
            )
            assert got is x_ox
            torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

            # Broadcast gates (D,), (B,1,D), (1,S,D), (B,S,D), indexed, and FP32 fallback.
            gate_cases: list[tuple[torch.Tensor, torch.Tensor | None, bool]] = [
                (_rand(out_dim, scale=0.5), None, False),
                (_rand(b, 1, out_dim, scale=0.5), None, False),
                (_rand(1, s, out_dim, scale=0.5), None, False),
                (_rand(b, s, out_dim, scale=0.5), None, False),
                (
                    _rand(4, out_dim, scale=0.5),
                    (torch.arange(b * s, device="cuda", dtype=torch.int32) % 4) - 4,
                    True,
                ),
                (_rand(b, s, out_dim, dtype=torch.float32, scale=0.5), None, False),
            ]
            for g, gi, py_idx in gate_cases:
                ref_g = projected_attention(
                    x,
                    *ws,
                    head_dim=head_dim,
                    is_causal=True,
                    residual=r,
                    residual_gate=g,
                    residual_gate_indices=gi,
                    python_indexing=py_idx,
                )
                x_in = x.clone()
                got_g = projected_attention(
                    x_in,
                    *ws,
                    head_dim=head_dim,
                    is_causal=True,
                    residual=r,
                    residual_gate=g,
                    residual_gate_indices=gi,
                    python_indexing=py_idx,
                    out=x_in,
                    workspace_bytes=1,
                )
                assert got_g is x_in
                torch.testing.assert_close(got_g, ref_g, rtol=2e-2, atol=2e-2)

    # Fullgraph dynamic compile with residual=x, out=x.
    ws_c, _, _ = _make_block(128, q_heads=4, kv_heads=2, kind="int8", seed=1361, with_bias=False)

    def _compiled_fn(inp: torch.Tensor) -> torch.Tensor:
        buf = inp.clone()
        return projected_attention(buf, *ws_c, head_dim=128, is_causal=True, residual=buf, out=buf)

    _assert_one_frame_compile(
        _compiled_fn,
        [(_rand(1, 128, 512, scale=0.2),), (_rand(1, 192, 512, scale=0.2),)],
    )


@_gpu
@pytest.mark.gpu
@_native_piper
def test_gpu_streaming_long_context_residual_and_kv_vram_bounds() -> None:
    """Lock peak extra VRAM bounds for 16K/65K residual=x/r in-place and ws=128MB KV chunking."""
    torch.manual_seed(1381)
    heads, head_dim, width = 32, 128, 4096
    ws, _, _ = _make_block(
        head_dim, q_heads=heads, kv_heads=heads, kind="int8", seed=1383, with_bias=False
    )

    def _measure_peak_mb(fn: Any) -> float:
        with torch.inference_mode():
            fn()
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            _ = fn()
            torch.cuda.synchronize()
            return (torch.cuda.max_memory_allocated() - base) / 1e6

    # 1) 16K residual=x, out=x and residual=r, out=r must stay well below 400 MB (was 889 / 755 MB).
    x16 = _rand(1, 16384, width, scale=0.2)
    r16 = _rand(1, 16384, width, scale=0.2)
    peak_16_xx = _measure_peak_mb(
        lambda _x=x16: projected_attention(
            _x, *ws, head_dim=head_dim, is_causal=True, residual=_x, out=_x
        )
    )
    peak_16_rr = _measure_peak_mb(
        lambda _x=x16, _r=r16: projected_attention(
            _x, *ws, head_dim=head_dim, is_causal=True, residual=_r, out=_r
        )
    )
    assert peak_16_xx < 400.0, f"16K residual=x,out=x peak {peak_16_xx:.1f} MB >= 400 MB"
    assert peak_16_rr < 400.0, f"16K residual=r,out=r peak {peak_16_rr:.1f} MB >= 400 MB"
    del x16, r16
    gc.collect()
    torch.cuda.empty_cache()

    # 2) 65K residual=x, out=x (default & ws=128MB) must stay well below 1,100 MB (was 1,947 MB).
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if total_gb >= 12.0:
        x65 = _rand(1, 65536, width, scale=0.2)
        peak_65_xx = _measure_peak_mb(
            lambda _x=x65: projected_attention(
                _x, *ws, head_dim=head_dim, is_causal=True, residual=_x, out=_x
            )
        )
        peak_65_ws = _measure_peak_mb(
            lambda _x=x65: projected_attention(
                _x,
                *ws,
                head_dim=head_dim,
                is_causal=True,
                residual=_x,
                out=_x,
                workspace_bytes=128 * 1024 * 1024,
            )
        )
        assert peak_65_xx < 1100.0, f"65K residual=x,out=x peak {peak_65_xx:.1f} MB >= 1100 MB"
        assert peak_65_ws < 1100.0, f"65K ws=128MB peak {peak_65_ws:.1f} MB >= 1100 MB"
        del x65
        gc.collect()
        torch.cuda.empty_cache()

    # 3) Tight workspace_bytes caps BF16 KV scratch as well (multi-chunk KV prep on 16K BF16).
    x16_b = _rand(1, 16384, width, scale=0.2)
    out16_b = torch.empty_like(x16_b)
    ws_bf16, _, _ = _make_block(
        head_dim, q_heads=heads, kv_heads=heads, kind="dense", seed=1387, with_bias=False
    )
    peak_kv_tight = _measure_peak_mb(
        lambda: projected_attention(
            x16_b,
            *ws_bf16,
            head_dim=head_dim,
            is_causal=True,
            out=out16_b,
            workspace_bytes=32 * 1024 * 1024,
        )
    )
    # 16K prepared_k + prepared_v INT8 is ~142 MB; 32 MB budget bounds BF16 KV/Q chunk scratch
    # (hipBLASLt allocates an 80 MiB transient mm workspace vs cuBLAS's 32 MiB).
    kv_tight_cap_mb = 310.0 if torch.version.hip else 260.0
    assert peak_kv_tight < kv_tight_cap_mb, (
        f"16K BF16 ws=32MB peak {peak_kv_tight:.1f} MB >= {kv_tight_cap_mb:.0f} MB"
    )
