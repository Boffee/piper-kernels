"""Contract and parity tests for ``piper_kernels.attention.projected_attention``."""

from __future__ import annotations

import math
from typing import Literal

import pytest
import torch
from _accelerators import sparse_piper_native_available
from _oracles import make_rope
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.attention import (
    SparsePiperConfig,
    piper_attention,
    projected_attention,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.ops import Norm, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight
from piper_kernels.weights.trellis import TrellisLayout

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")


class _CapturePiperOps(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        name = str(func)
        if name.startswith("piper_kernels."):
            self.ops.append(name)
        return func(*args, **(kwargs or {}))


def _reference_qk_transform(
    x: torch.Tensor,
    *,
    use_norm: bool,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> torch.Tensor:
    out = x
    if use_norm:
        w = None if norm_weight is None else norm_weight.float()
        out = functional.rms_norm(out.float(), (out.shape[-1],), w, norm_eps).to(dtype=x.dtype)
    if cos is not None:
        assert sin is not None
        rdim = cos.shape[1]
        rot = out[..., :rdim].float()
        a, b = rot.chunk(2, dim=-1)
        rotated = torch.cat((-b, a), dim=-1)
        applied = (
            rot * cos.float()[None, :, None, :] + rotated * sin.float()[None, :, None, :]
        ).to(dtype=x.dtype)
        out = applied if rdim == out.shape[-1] else torch.cat((applied, out[..., rdim:]), dim=-1)
    return out


def _reference_dense_projected_attention(  # noqa: PLR0913
    x: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    o_w: torch.Tensor,
    *,
    head_dim: int,
    kv_input: torch.Tensor | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    v_bias: torch.Tensor | None = None,
    o_bias: torch.Tensor | None = None,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    qk_norm: bool = False,
    norm_eps: float = 1e-5,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    kv_cos: torch.Tensor | None = None,
    kv_sin: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    kv_src = x if kv_input is None else kv_input
    k_cos = (cos if kv_cos is None else kv_cos) if kv_input is None else kv_cos
    k_sin = (sin if kv_sin is None else kv_sin) if kv_input is None else kv_sin
    b, sq, _ = x.shape
    sk = kv_src.shape[1]
    qh = q_w.shape[0] // head_dim
    kvh = k_w.shape[0] // head_dim

    q_proj = functional.linear(x.float(), q_w.float(), None if q_bias is None else q_bias.float())
    k_proj = functional.linear(
        kv_src.float(), k_w.float(), None if k_bias is None else k_bias.float()
    )
    v_proj = functional.linear(
        kv_src.float(), v_w.float(), None if v_bias is None else v_bias.float()
    )
    q = _reference_qk_transform(
        q_proj.view(b, sq, qh, head_dim),
        use_norm=qk_norm or q_norm_weight is not None,
        norm_weight=q_norm_weight,
        norm_eps=norm_eps,
        cos=cos,
        sin=sin,
    )
    k = _reference_qk_transform(
        k_proj.view(b, sk, kvh, head_dim),
        use_norm=qk_norm or k_norm_weight is not None,
        norm_weight=k_norm_weight,
        norm_eps=norm_eps,
        cos=k_cos,
        sin=k_sin,
    )
    v = v_proj.view(b, sk, kvh, head_dim)
    if qh != kvh:
        repeat = qh // kvh
        k = k.repeat_interleave(repeat, dim=2)
        v = v.repeat_interleave(repeat, dim=2)
    eff_scale = head_dim**-0.5 if scale is None else scale
    scores = torch.einsum("bshd,bthd->bhst", q, k) * eff_scale
    if is_causal or window_left is not None or window_right is not None:
        q_pos = torch.arange(sq, device=x.device)[:, None]
        k_pos = torch.arange(sk, device=x.device)[None, :]
        eff_right = 0 if is_causal else window_right
        mask = torch.ones((sq, sk), dtype=torch.bool, device=x.device)
        if window_left is not None:
            mask &= k_pos >= q_pos - window_left
        if eff_right is not None:
            mask &= k_pos <= q_pos + eff_right
        scores = scores.masked_fill(~mask[None, None], -math.inf)
    probs = scores.softmax(dim=-1)
    attended = torch.einsum("bhst,bthd->bshd", probs, v).reshape(b, sq, qh * head_dim)
    out = functional.linear(attended, o_w.float(), None if o_bias is None else o_bias.float())
    if residual is not None:
        if residual_gate is None:
            out = residual.float() + out
        elif residual_gate_indices is not None:
            gate = residual_gate.float()[residual_gate_indices.long()].view_as(out)
            out = residual.float() + out * gate
        else:
            out = residual.float() + out * residual_gate.float()
    return out.to(dtype=x.dtype)


def _make_dense_weights(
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
    with_bias: bool = False,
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
    scale = 0.25 / math.sqrt(in_features)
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


def _quantize_int8(
    weight: torch.Tensor,
    *,
    group_size: int = 64,
) -> ConvRotInt8Tensor:
    return ConvRotInt8Tensor.from_hp(weight, group_size=group_size)


def _quantize_trellis(
    weight: torch.Tensor,
    *,
    block_size: int = 64,
    group_size: int = 64,
    code_bits: float = 4.0,
    seed: int = 0,
) -> tuple[ConvRotTrellisTensor, torch.Tensor]:
    """Return ``(trellis_weight, dense_reference)`` on both NVIDIA CUDA and AMD ROCm."""
    if torch.version.hip is None:
        return (
            ConvRotTrellisTensor.from_hp(
                weight, block_size=block_size, group_size=group_size, code_bits=code_bits
            ),
            weight,
        )
    # Trellis Viterbi encoding (from_hp) is NVIDIA-only; synthesize a valid quantized
    # tensor and dequantize it for dense parity so ROCm exercises Trellis inference live.
    out_features, in_features = weight.shape
    blocks_per_row = in_features // block_size
    bytes_per_block = TrellisLayout.from_code_bits(block_size, code_bits).bytes_per_block
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bitstreams = torch.randint(
        0, 256, (out_features * blocks_per_row * bytes_per_block,), dtype=torch.uint8, generator=gen
    ).to(weight.device)
    block_scales = torch.randint(
        1, 200, (out_features, blocks_per_row), dtype=torch.uint8, generator=gen
    ).to(weight.device)
    target_std = max(float(weight.float().std().item()), 1e-3)
    scale = (
        (torch.rand((out_features, 1), dtype=torch.float32, generator=gen) * 0.04 + 0.01)
        * target_std
    ).to(weight.device)
    row_offsets = (
        torch.arange(out_features + 1, dtype=torch.int32, device=weight.device) * bytes_per_block
    )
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


def _make_force_blocks(
    query_blocks: int,
    sparse_key_blocks: int,
    *,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    cap = min(2, sparse_key_blocks)
    ids = torch.zeros((query_blocks, cap), dtype=torch.int32, device=device)
    counts = torch.zeros((query_blocks,), dtype=torch.int32, device=device)
    for qb in range(query_blocks):
        ids[qb, 0] = qb % sparse_key_blocks
        counts[qb] = 1
    return ids, counts


# ---------------------------------------------------------------------------
# CPU Dense, Autograd, Residual, Meta & Validation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "head_dim", "is_causal", "rotary_fraction", "norm_mode"),
    [
        (4, 4, 32, False, 0.0, "none"),
        (4, 4, 32, True, 0.5, "weightless"),
        (4, 4, 32, False, 1.0, "affine"),
        (4, 2, 32, True, 0.0, "affine"),
        (4, 2, 32, False, 0.5, "none"),
        (4, 2, 32, True, 1.0, "weightless"),
        (4, 4, 64, False, 0.0, "weightless"),
        (4, 4, 64, True, 0.5, "affine"),
        (4, 4, 64, True, 1.0, "none"),
        (4, 2, 64, False, 0.0, "affine"),
        (4, 2, 64, True, 0.5, "weightless"),
        (4, 2, 64, False, 1.0, "none"),
    ],
)
def test_dense_self_attention_cpu_parity(
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    is_causal: bool,
    rotary_fraction: float,
    norm_mode: str,
) -> None:
    batch, seq, dim = 2, 11, 64
    torch.manual_seed(17)
    x = torch.randn(batch, seq, dim, dtype=torch.float32)
    qw, kw, vw, ow, qb, kb, vb, ob = _make_dense_weights(
        dim, q_heads, kv_heads, head_dim, dim, with_bias=True, seed=19
    )
    q_norm = torch.randn(head_dim) * 0.2 + 1.0 if norm_mode == "affine" else None
    k_norm = torch.randn(head_dim) * 0.2 + 1.0 if norm_mode == "affine" else None
    qk_norm = norm_mode == "weightless"
    cos, sin = (
        (None, None) if rotary_fraction == 0.0 else make_rope(seq, int(head_dim * rotary_fraction))
    )
    actual = projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=head_dim,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        q_norm_weight=q_norm,
        k_norm_weight=k_norm,
        qk_norm=qk_norm,
        cos=cos,
        sin=sin,
        attention="sdpa",
        is_causal=is_causal,
    )
    expected = _reference_dense_projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=head_dim,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        q_norm_weight=q_norm,
        k_norm_weight=k_norm,
        qk_norm=qk_norm,
        cos=cos,
        sin=sin,
        is_causal=is_causal,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_dense_cross_attention_and_sliding_window_cpu() -> None:
    torch.manual_seed(3)
    x = torch.randn(2, 9, 48)
    kv = torch.randn(2, 13, 32)
    qw, kw, vw, ow, qb, kb, vb, ob = _make_dense_weights(
        48, 4, 2, 16, 40, kv_in_features=32, with_bias=True, seed=5
    )
    cos, sin = make_rope(9, 16)
    kv_cos, kv_sin = make_rope(13, 16)
    actual = projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=16,
        kv_input=kv,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        qk_norm=True,
        cos=cos,
        sin=sin,
        kv_cos=kv_cos,
        kv_sin=kv_sin,
        attention="sdpa",
        window_left=3,
        window_right=2,
        scale=0.35,
        head_slices=2,
    )
    expected = _reference_dense_projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=16,
        kv_input=kv,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        qk_norm=True,
        cos=cos,
        sin=sin,
        kv_cos=kv_cos,
        kv_sin=kv_sin,
        window_left=3,
        window_right=2,
        scale=0.35,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("gate_kind", "out_mode"),
    [
        ("none", "alloc"),
        ("none", "inplace_residual"),
        ("none", "distinct_out"),
        ("none", "alias_input"),
        ("1d", "inplace_residual"),
        ("b1h", "distinct_out"),
        ("bsh", "alloc"),
        ("indexed_py", "inplace_residual"),
        ("indexed_raw", "alias_input"),
    ],
)
def test_dense_residual_and_out_contracts_cpu(gate_kind: str, out_mode: str) -> None:
    torch.manual_seed(29)
    b, s, h = 2, 7, 32
    x = torch.randn(b, s, h)
    qw, kw, vw, ow, qb, kb, vb, ob = _make_dense_weights(h, 4, 4, 8, h, with_bias=True, seed=31)
    cos, sin = make_rope(s, 8)
    residual = x.clone() if out_mode == "alias_input" else torch.randn(b, s, h)
    gate: torch.Tensor | None = None
    gate_indices: torch.Tensor | None = None
    py_idx = True
    if gate_kind == "1d":
        gate = torch.randn(h)
    elif gate_kind == "b1h":
        gate = torch.randn(b, 1, h)
    elif gate_kind == "bsh":
        gate = torch.randn(b, s, h)
    elif gate_kind == "indexed_py":
        gate = torch.randn(3, h)
        gate_indices = torch.tensor(
            [-1 if i % 3 == 0 else i % 3 for i in range(b * s)], dtype=torch.int32
        )
        py_idx = True
    elif gate_kind == "indexed_raw":
        gate = torch.randn(3, h)
        gate_indices = torch.tensor([i % 3 for i in range(b * s)], dtype=torch.int32)
        py_idx = False

    expected = _reference_dense_projected_attention(
        x.clone(),
        qw,
        kw,
        vw,
        ow,
        head_dim=8,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        qk_norm=True,
        cos=cos,
        sin=sin,
        residual=residual.clone(),
        residual_gate=gate,
        residual_gate_indices=gate_indices,
    )
    if out_mode == "alloc":
        res_arg, out_arg = residual.clone(), None
    elif out_mode == "inplace_residual":
        res_arg = residual.clone()
        out_arg = res_arg
    elif out_mode == "distinct_out":
        res_arg = residual.clone()
        out_arg = torch.empty_like(residual)
    else:
        res_arg = x
        out_arg = x
    ptr_before = None if out_arg is None else out_arg.data_ptr()
    actual = projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=8,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        qk_norm=True,
        cos=cos,
        sin=sin,
        attention="sdpa",
        residual=res_arg,
        residual_gate=gate,
        residual_gate_indices=gate_indices,
        python_indexing=py_idx,
        out=out_arg,
    )
    if out_arg is not None:
        assert actual is out_arg
        assert actual.data_ptr() == ptr_before
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_dense_autograd_cpu() -> None:
    torch.manual_seed(41)
    b, s, h = 2, 6, 32
    x = torch.randn(b, s, h, requires_grad=True)
    qw, kw, vw, ow, qb, kb, vb, ob = _make_dense_weights(h, 4, 2, 8, h, with_bias=True, seed=43)
    for t in (qw, kw, vw, ow, qb, kb, vb, ob):
        assert t is not None
        t.requires_grad_(True)
    qn = (torch.randn(8) * 0.1 + 1.0).requires_grad_(True)
    kn = (torch.randn(8) * 0.1 + 1.0).requires_grad_(True)
    res = torch.randn(b, s, h, requires_grad=True)
    gate = torch.randn(b, 1, h, requires_grad=True)
    cos, sin = make_rope(s, 8)
    grad_out = torch.randn(b, s, h)

    y = projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=8,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        q_norm_weight=qn,
        k_norm_weight=kn,
        cos=cos,
        sin=sin,
        attention="sdpa",
        is_causal=True,
        residual=res,
        residual_gate=gate,
    )
    y.backward(grad_out)
    grads_actual = [
        t.grad.clone()
        for t in (x, qw, kw, vw, ow, qb, kb, vb, ob, qn, kn, res, gate)
        if t is not None
    ]

    for t in (x, qw, kw, vw, ow, qb, kb, vb, ob, qn, kn, res, gate):
        assert t is not None
        t.grad = None
    y_ref = _reference_dense_projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=8,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        q_norm_weight=qn,
        k_norm_weight=kn,
        cos=cos,
        sin=sin,
        is_causal=True,
        residual=res,
        residual_gate=gate,
    )
    y_ref.backward(grad_out)
    grads_ref = [
        t.grad.clone()
        for t in (x, qw, kw, vw, ow, qb, kb, vb, ob, qn, kn, res, gate)
        if t is not None
    ]
    for ga, gr in zip(grads_actual, grads_ref, strict=True):
        torch.testing.assert_close(ga, gr, rtol=1e-4, atol=1e-4)


def test_dense_prepared_input_and_fp32_bias_cpu() -> None:
    torch.manual_seed(53)
    x = torch.randn(2, 8, 32, dtype=torch.bfloat16)
    qw, kw, vw, ow, _, _, _, _ = _make_dense_weights(32, 4, 4, 8, 32, dtype=torch.bfloat16, seed=55)
    o_bias_f32 = torch.randn(32, dtype=torch.float32) * 0.05
    prep = prepare_input(x, qw)
    cos, sin = make_rope(8, 8)
    actual = projected_attention(
        prep,
        qw,
        kw,
        vw,
        ow,
        head_dim=8,
        o_bias=o_bias_f32,
        qk_norm=True,
        cos=cos,
        sin=sin,
        attention="sdpa",
    )
    expected = projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=8,
        o_bias=o_bias_f32,
        qk_norm=True,
        cos=cos,
        sin=sin,
        attention="sdpa",
    )
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


def test_meta_and_eager_compile_cpu() -> None:
    x_meta = torch.empty(2, 128, 256, dtype=torch.bfloat16, device="meta")
    qw_meta = ConvRotInt8Tensor.from_quantized(
        torch.empty(256, 256, dtype=torch.int8, device="meta"),
        torch.empty(256, 1, dtype=torch.float32, device="meta"),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    cos_meta = torch.empty(128, 64, dtype=torch.float32, device="meta")
    sin_meta = torch.empty(128, 64, dtype=torch.float32, device="meta")
    out_meta = projected_attention(
        x_meta,
        qw_meta,
        qw_meta,
        qw_meta,
        qw_meta,
        head_dim=64,
        qk_norm=True,
        cos=cos_meta,
        sin=sin_meta,
    )
    assert out_meta.shape == (2, 128, 256)
    assert out_meta.device.type == "meta"
    assert out_meta.dtype is torch.bfloat16

    dense_meta = torch.empty(256, 256, dtype=torch.bfloat16, device="meta")
    out_meta_dense_piper = projected_attention(
        x_meta,
        dense_meta,
        dense_meta,
        dense_meta,
        dense_meta,
        head_dim=64,
        qk_norm=True,
        cos=cos_meta,
        sin=sin_meta,
        attention="piper",
    )
    assert out_meta_dense_piper.shape == (2, 128, 256)
    assert out_meta_dense_piper.device.type == "meta"
    assert out_meta_dense_piper.dtype is torch.bfloat16

    out_meta_sdpa = projected_attention(
        x_meta,
        dense_meta,
        dense_meta,
        dense_meta,
        dense_meta,
        head_dim=32,
        attention="sdpa",
    )
    assert out_meta_sdpa.shape == (2, 128, 256)
    assert out_meta_sdpa.device.type == "meta"
    assert out_meta_sdpa.dtype is torch.bfloat16

    with FakeTensorMode():
        x_fake_cuda = torch.empty(2, 64, 256, dtype=torch.bfloat16, device="cuda")
        w_fake_cuda = torch.empty(256, 256, dtype=torch.bfloat16, device="cuda")
        out_fake_cuda = projected_attention(
            x_fake_cuda,
            w_fake_cuda,
            w_fake_cuda,
            w_fake_cuda,
            w_fake_cuda,
            head_dim=64,
            attention="piper",
        )
        assert out_fake_cuda.shape == (2, 64, 256)
        assert out_fake_cuda.device.type == "cuda"
        x_fake_cpu = torch.empty(2, 64, 256, dtype=torch.bfloat16, device="cpu")
        w_fake_cpu = torch.empty(256, 256, dtype=torch.bfloat16, device="cpu")
        with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
            projected_attention(
                x_fake_cpu,
                w_fake_cpu,
                w_fake_cpu,
                w_fake_cpu,
                w_fake_cpu,
                head_dim=64,
                attention="piper",
            )

    qw, kw, vw, ow, _, _, _, _ = _make_dense_weights(32, 4, 2, 8, 32, seed=61)

    @torch.compile(backend="eager", fullgraph=True, dynamic=True)
    def fn(inp: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return projected_attention(
            inp, qw, kw, vw, ow, head_dim=8, qk_norm=True, cos=c, sin=s, attention="sdpa"
        )

    for seq in (6, 10):
        inp = torch.randn(2, seq, 32)
        c, s = make_rope(seq, 8)
        torch.testing.assert_close(
            fn(inp, c, s),
            projected_attention(
                inp, qw, kw, vw, ow, head_dim=8, qk_norm=True, cos=c, sin=s, attention="sdpa"
            ),
        )


def test_validation_error_contracts_cpu() -> None:
    x = torch.randn(2, 8, 32)
    qw, kw, vw, ow, _, _, _, _ = _make_dense_weights(32, 4, 2, 8, 32, seed=71)
    cos, sin = make_rope(8, 8)
    sparse = SparsePiperConfig([0.5] * 4)

    with pytest.raises(ValueError, match="3-D"):
        projected_attention(x[0], qw, kw, vw, ow, head_dim=8, attention="sdpa")
    with pytest.raises(ValueError, match="head_dim"):
        projected_attention(x, qw, kw, vw, ow, head_dim=0, attention="sdpa")
    with pytest.raises(ValueError, match="multiples of head_dim"):
        projected_attention(x, qw, kw, vw, ow, head_dim=12, attention="sdpa")
    with pytest.raises(ValueError, match="dtype"):
        projected_attention(x, qw.to(torch.bfloat16), kw, vw, ow, head_dim=8, attention="sdpa")
    with pytest.raises(ValueError, match="cos and sin"):
        projected_attention(x, qw, kw, vw, ow, head_dim=8, cos=cos, attention="sdpa")
    with pytest.raises(ValueError, match="rotary_dim"):
        projected_attention(
            x, qw, kw, vw, ow, head_dim=8, cos=cos[:, :3], sin=sin[:, :3], attention="sdpa"
        )
    with pytest.raises(ValueError, match="SparsePiperConfig"):
        projected_attention(x, qw, kw, vw, ow, head_dim=8, sparse_key_blocks=1, attention="sdpa")
    with pytest.raises(ValueError, match="non-causal full-range"):
        projected_attention(
            x, qw, kw, vw, ow, head_dim=8, sparse=sparse, sparse_key_blocks=1, is_causal=True
        )
    with pytest.raises(ValueError, match="self-attention only"):
        projected_attention(
            x, qw, kw, vw, ow, head_dim=8, sparse=sparse, sparse_key_blocks=1, kv_input=x
        )
    x_sp = torch.randn(1, 64, 128)
    qw_sp, kw_sp, vw_sp, ow_sp, _, _, _, _ = _make_dense_weights(128, 2, 1, 64, 128, seed=72)
    sparse2 = SparsePiperConfig([0.5] * 2)
    # GQA coarse_gate must match q_heads (2), not kv_heads (1).
    with pytest.raises(ValueError, match="coarse_gate must be a strided"):
        projected_attention(
            x_sp,
            qw_sp,
            kw_sp,
            vw_sp,
            ow_sp,
            head_dim=64,
            sparse=sparse2,
            sparse_key_blocks=1,
            coarse_gate=torch.zeros(1, 64, 1, 64),
            coarse_scale=0.1,
        )
    with pytest.raises(ValueError, match="at most one"):
        projected_attention(
            x_sp,
            qw_sp,
            qw_sp,
            qw_sp,
            ow_sp,
            head_dim=64,
            sparse=sparse2,
            sparse_key_blocks=1,
            coarse_gate=torch.zeros(1, 64, 2, 64),
            coarse_gate_weight=qw_sp,
            coarse_scale=0.1,
        )
    with pytest.raises(ValueError, match="residual_gate"):
        projected_attention(
            x, qw, kw, vw, ow, head_dim=8, attention="sdpa", residual_gate=torch.ones(32)
        )
    with pytest.raises(ValueError, match="head_slices"):
        projected_attention(x, qw, kw, vw, ow, head_dim=8, attention="sdpa", head_slices=3)


def test_validation_attention_backend_contracts_cpu() -> None:
    x = torch.randn(2, 8, 32)
    qw, kw, vw, ow, _, _, _, _ = _make_dense_weights(32, 4, 2, 8, 32, seed=71)
    sparse = SparsePiperConfig([0.5] * 4)

    with pytest.raises(TypeError, match="attention must be a string"):
        projected_attention(x, qw, kw, vw, ow, head_dim=8, attention=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="'piper' or 'sdpa'"):
        projected_attention(x, qw, kw, vw, ow, head_dim=8, attention="auto")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be combined with attention='sdpa'"):
        projected_attention(
            x,
            qw,
            kw,
            vw,
            ow,
            head_dim=8,
            attention="sdpa",
            sparse=sparse,
            sparse_key_blocks=1,
        )

    # Default attention="piper" rejects FP32, unsupported head_dim, and CPU before mutating out.
    x_fp32 = torch.randn(1, 8, 128)
    w_fp32 = torch.randn(128, 128)
    x_bf16_32 = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    w_bf16_32 = torch.randn(64, 64, dtype=torch.bfloat16)
    x_bf16_64 = torch.randn(1, 8, 128, dtype=torch.bfloat16)
    w_bf16_64 = torch.randn(128, 128, dtype=torch.bfloat16)
    out_sentinel = torch.full_like(x_bf16_64, 5.0)
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        projected_attention(x_fp32, w_fp32, w_fp32, w_fp32, w_fp32, head_dim=64)
    with pytest.raises(ValueError, match="head_dim 64, 128, or 256"):
        projected_attention(x_bf16_32, w_bf16_32, w_bf16_32, w_bf16_32, w_bf16_32, head_dim=32)
    with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
        projected_attention(
            x_bf16_64, w_bf16_64, w_bf16_64, w_bf16_64, w_bf16_64, head_dim=64, out=out_sentinel
        )
    assert torch.equal(out_sentinel, torch.full_like(x_bf16_64, 5.0))


def test_validation_quantized_autograd_and_mutation_safety_cpu() -> None:
    x = torch.randn(2, 8, 32)
    qw, kw, vw, ow, _, _, _, _ = _make_dense_weights(32, 4, 2, 8, 32, seed=71)
    x_sp = torch.randn(1, 64, 128)
    qw_sp, kw_sp, vw_sp, ow_sp, _, _, _, _ = _make_dense_weights(128, 2, 1, 64, 128, seed=72)
    sparse2 = SparsePiperConfig([0.5] * 2)

    # Unsupported quantized format -> TypeError
    class _UnsupportedQuantizedWeight(QuantizedWeight):
        def __new__(cls):
            return torch.Tensor._make_wrapper_subclass(
                cls, (32, 32), dtype=torch.float32, requires_grad=False
            )

    unsupported_w = _UnsupportedQuantizedWeight()
    with pytest.raises(TypeError, match="_UnsupportedQuantizedWeight"):
        projected_attention(x, unsupported_w, kw, vw, ow, head_dim=8, attention="sdpa")

    # Quantized weight on CPU -> ValueError (both attention="sdpa" and default attention="piper")
    int8_x = torch.randn(1, 8, 128, dtype=torch.bfloat16)
    int8_w = ConvRotInt8Tensor.from_quantized(
        torch.zeros(128, 128, dtype=torch.int8),
        torch.ones(128, 1, dtype=torch.float32),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        projected_attention(int8_x, int8_w, int8_w, int8_w, int8_w, head_dim=64, attention="sdpa")
    with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
        projected_attention(int8_x, int8_w, int8_w, int8_w, int8_w, head_dim=64)

    # Autograd rejected on out != None, attention="piper", and sparse != None
    x_grad = x.clone().requires_grad_(True)
    out_buf = torch.zeros_like(x)
    with pytest.raises(RuntimeError, match="out="):
        projected_attention(x_grad, qw, kw, vw, ow, head_dim=8, attention="sdpa", out=out_buf)
    assert torch.equal(out_buf, torch.zeros_like(x))
    x_meta_grad = torch.empty(1, 8, 128, dtype=torch.bfloat16, device="meta", requires_grad=True)
    w_meta = torch.empty(128, 128, dtype=torch.bfloat16, device="meta")
    with pytest.raises(RuntimeError, match="autograd"):
        projected_attention(x_meta_grad, w_meta, w_meta, w_meta, w_meta, head_dim=64)
    x_sp_grad = x_sp.clone().requires_grad_(True)
    with pytest.raises(RuntimeError, match="autograd"):
        projected_attention(
            x_sp_grad, qw_sp, kw_sp, vw_sp, ow_sp, head_dim=64, sparse=sparse2, sparse_key_blocks=1
        )

    # Validation failure never mutates out
    out_sentinel = torch.full_like(x_sp, 7.0)
    with pytest.raises(ValueError, match="force_block_indices"):
        projected_attention(
            x_sp,
            qw_sp,
            kw_sp,
            vw_sp,
            ow_sp,
            head_dim=64,
            sparse=sparse2,
            sparse_key_blocks=1,
            force_block_indices=torch.zeros(1, 1, dtype=torch.int32),
            out=out_sentinel,
        )
    assert torch.equal(out_sentinel, torch.full_like(x_sp, 7.0))

    # Retired prepared_input kwarg and bad PreparedActivation shape/dtype
    with pytest.raises(TypeError):
        projected_attention(
            x,
            qw,
            kw,
            vw,
            ow,
            head_dim=8,
            attention="sdpa",
            prepared_input=x,  # type: ignore[call-arg]
        )
    bad_prep = prepare_input(torch.randn(1, 8, 32, dtype=torch.bfloat16), qw.to(torch.bfloat16))
    with pytest.raises(ValueError, match="dtype"):
        projected_attention(
            bad_prep,
            qw,
            kw,
            vw,
            ow,
            head_dim=8,
            attention="sdpa",
        )
    bad_rank_prep = prepare_input(torch.randn(8, 32), qw)
    with pytest.raises(ValueError, match="3-D"):
        projected_attention(
            bad_rank_prep,
            qw,
            kw,
            vw,
            ow,
            head_dim=8,
            attention="sdpa",
        )


def test_windowed_dense_fp64_and_fully_masked_autograd_cpu() -> None:
    # 1) Preserve FP64 range/precision in windowed dense attention & head slicing (1e40 > FP32 max).
    x64 = torch.full((1, 1, 16), 1e40, dtype=torch.float64)
    zeros = torch.zeros((16, 16), dtype=torch.float64)
    eye = torch.eye(16, dtype=torch.float64)
    for slices in (1, 2):
        y64 = projected_attention(
            x64,
            zeros,
            zeros,
            eye,
            eye,
            head_dim=8,
            attention="sdpa",
            window_left=0,
            window_right=0,
            head_slices=slices,
        )
        assert torch.isfinite(y64).all()
        torch.testing.assert_close(y64, x64, rtol=1e-12, atol=0.0)

    # 2) Fully masked query rows in windowed cross-attention must not yield NaN gradients.
    torch.manual_seed(89)
    q_in = torch.randn(1, 2, 16, requires_grad=True)
    kv_in = torch.randn(1, 1, 16, requires_grad=True)
    qw, kw, vw, ow, _, _, _, _ = _make_dense_weights(16, 2, 2, 8, 16, seed=91)
    for w in (qw, kw, vw, ow):
        w.requires_grad_(True)
    out = projected_attention(
        q_in,
        qw,
        kw,
        vw,
        ow,
        head_dim=8,
        kv_input=kv_in,
        attention="sdpa",
        window_left=0,
        window_right=0,
    )
    assert torch.equal(out[:, 1, :], torch.zeros_like(out[:, 1, :]))
    out.sum().backward()
    for tensor in (q_in, kv_in, qw, kw, vw, ow):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


# ---------------------------------------------------------------------------
# Live GPU Tests (ConvRot INT8 Dense & Sparse Fast Paths, FX Parity, General)
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("head_dim", "q_heads", "kv_heads", "dtype", "is_causal"),
    [
        (64, 4, 4, torch.bfloat16, False),
        (64, 4, 4, torch.float16, True),
        (64, 4, 2, torch.bfloat16, True),
        (64, 4, 2, torch.float16, False),
        (128, 4, 4, torch.bfloat16, False),
        (128, 4, 4, torch.float16, True),
    ],
)
def test_gpu_convrot_int8_dense_fast_path_parity(
    head_dim: int,
    q_heads: int,
    kv_heads: int,
    dtype: torch.dtype,
    is_causal: bool,
) -> None:
    torch.manual_seed(101)
    b, s, dim = 2, 256, q_heads * head_dim
    x = torch.randn(b, s, dim, device="cuda", dtype=dtype) * 0.5
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim, q_heads, kv_heads, head_dim, dim, device="cuda", dtype=dtype, with_bias=True, seed=103
    )
    qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    qn = torch.randn(head_dim, device="cuda", dtype=dtype) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=dtype) * 0.1 + 1.0
    cos, sin = make_rope(s, head_dim, device="cuda", dtype=torch.float32)

    actual = projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=head_dim,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        q_norm_weight=qn,
        k_norm_weight=kn,
        cos=cos,
        sin=sin,
        is_causal=is_causal,
        chunk_rows=128,
    )
    expected = _reference_dense_projected_attention(
        x,
        qw_hp,
        kw_hp,
        vw_hp,
        ow_hp,
        head_dim=head_dim,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        q_norm_weight=qn,
        k_norm_weight=kn,
        cos=cos,
        sin=sin,
        is_causal=is_causal,
    )
    cos_sim = functional.cosine_similarity(
        actual.float().flatten(), expected.float().flatten(), dim=0
    )
    assert cos_sim.item() > 0.995
    torch.testing.assert_close(actual, expected, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
def test_gpu_convrot_int8_dense_cross_attn_head_slices_and_residuals() -> None:
    torch.manual_seed(121)
    b, sq, sk, dim, kv_dim = 2, 256, 192, 512, 256
    head_dim, q_heads, kv_heads = 128, 4, 2
    x = torch.randn(b, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    kv = torch.randn(b, sk, kv_dim, device="cuda", dtype=torch.bfloat16) * 0.5
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim,
        q_heads,
        kv_heads,
        head_dim,
        dim,
        kv_in_features=kv_dim,
        device="cuda",
        dtype=torch.bfloat16,
        with_bias=True,
        seed=123,
    )
    qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    cos, sin = make_rope(sq, 64, device="cuda")  # partial rotary_dim
    kv_cos, kv_sin = make_rope(sk, 64, device="cuda")

    # 1) Cross-attn + partial RoPE + weightless QK-Norm + head_slices=2 + fused indexed residual
    residual = torch.randn(b, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    gate = torch.randn(4, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    gate_idx = torch.arange(b * sq, device="cuda", dtype=torch.int32) % 4
    expected = _reference_dense_projected_attention(
        x,
        qw_hp,
        kw_hp,
        vw_hp,
        ow_hp,
        head_dim=head_dim,
        kv_input=kv,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        qk_norm=True,
        cos=cos,
        sin=sin,
        kv_cos=kv_cos,
        kv_sin=kv_sin,
        residual=residual.clone(),
        residual_gate=gate,
        residual_gate_indices=gate_idx,
    )
    res_buf = residual.clone()
    ptr_before = res_buf.data_ptr()
    actual = projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=head_dim,
        kv_input=kv,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        qk_norm=True,
        cos=cos,
        sin=sin,
        kv_cos=kv_cos,
        kv_sin=kv_sin,
        residual=res_buf,
        residual_gate=gate,
        residual_gate_indices=gate_idx,
        out=res_buf,
        chunk_rows=128,
        head_slices=2,
    )
    assert actual is res_buf
    assert actual.data_ptr() == ptr_before
    torch.testing.assert_close(actual, expected, rtol=8e-2, atol=8e-2)

    # 2) Aliasing safety: residual=x, out=x with broadcast [B, 1, H] gate + PreparedActivation
    norm_w = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    prep = prepare_input(x, qw, norm=Norm.rms(norm_w, eps=1e-5))
    b1h_gate = torch.randn(b, 1, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    normed = functional.rms_norm(x.float(), (dim,), norm_w.float(), 1e-5).to(dtype=torch.bfloat16)
    expected_alias = _reference_dense_projected_attention(
        normed,
        qw_hp,
        kw_hp,
        vw_hp,
        ow_hp,
        head_dim=head_dim,
        kv_input=kv,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        qk_norm=True,
        cos=cos,
        sin=sin,
        kv_cos=kv_cos,
        kv_sin=kv_sin,
        residual=x.clone(),
        residual_gate=b1h_gate,
    )
    alias_buf = x.clone()
    alias_ptr = alias_buf.data_ptr()
    actual_alias = projected_attention(
        prep,
        qw,
        kw,
        vw,
        ow,
        head_dim=head_dim,
        kv_input=kv,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        qk_norm=True,
        cos=cos,
        sin=sin,
        kv_cos=kv_cos,
        kv_sin=kv_sin,
        residual=alias_buf,
        residual_gate=b1h_gate,
        out=alias_buf,
    )
    assert actual_alias is alias_buf
    assert actual_alias.data_ptr() == alias_ptr
    torch.testing.assert_close(actual_alias, expected_alias, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
def test_gpu_convrot_int8_dense_dispatches_fused_residual_add() -> None:
    """Verify dense ``projected_attention`` hits the fused residual-add kernel and matches eager."""
    torch.manual_seed(141)
    b, s, dim, head_dim = 1, 256, 512, 128
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    residual = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    gate = torch.randn(2, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    gate_idx = torch.arange(b * s, device="cuda", dtype=torch.int32) % 2
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim, 4, 4, head_dim, dim, device="cuda", dtype=torch.bfloat16, with_bias=True, seed=143
    )
    qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    qn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    cos, sin = make_rope(s, head_dim, device="cuda")

    def eager_block(
        inp: torch.Tensor,
        res: torch.Tensor,
        g: torch.Tensor,
        gi: torch.Tensor,
        c: torch.Tensor,
        sn: torch.Tensor,
    ) -> torch.Tensor:
        q = functional.linear(inp, qw, qb).view(b, s, 4, head_dim)
        k = functional.linear(inp, kw, kb).view(b, s, 4, head_dim)
        v = functional.linear(inp, vw, vb).view(b, s, 4, head_dim)
        q = functional.rms_norm(q.float(), (head_dim,), qn.float(), 1e-5).to(inp.dtype)
        k = functional.rms_norm(k.float(), (head_dim,), kn.float(), 1e-5).to(inp.dtype)
        qa, qb_half = q.float().chunk(2, dim=-1)
        q = (
            q.float() * c[None, :, None, :]
            + torch.cat((-qb_half, qa), dim=-1) * sn[None, :, None, :]
        ).to(inp.dtype)
        ka, kb_half = k.float().chunk(2, dim=-1)
        k = (
            k.float() * c[None, :, None, :]
            + torch.cat((-kb_half, ka), dim=-1) * sn[None, :, None, :]
        ).to(inp.dtype)
        attn = piper_attention(q, k, v)
        out = functional.linear(attn.reshape(b, s, dim), ow, ob)
        return res + out * g[gi].view(b, s, dim)

    with torch.no_grad():
        eager_out = eager_block(x, residual.clone(), gate, gate_idx, cos, sin)
        with _CapturePiperOps() as cap:
            direct_out = projected_attention(
                x,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=cos,
                sin=sin,
                residual=residual.clone(),
                residual_gate=gate,
                residual_gate_indices=gate_idx,
                head_slices=2,
            )
    assert any("convrot_int8_piper_projected_query_attention_residual_add" in op for op in cap.ops)
    torch.testing.assert_close(direct_out, eager_out, rtol=3e-2, atol=3e-2)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128])
def test_gpu_convrot_int8_dense_k64_window_short_and_cross_attention(head_dim: int) -> None:
    """Verify unified K64 dense ConvRot fast path covers windows, S<64, and cross-attention."""
    torch.manual_seed(149 + head_dim)
    q_heads, kv_heads = 4, 2
    dim = q_heads * head_dim
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim,
        q_heads,
        kv_heads,
        head_dim,
        dim,
        device="cuda",
        dtype=torch.bfloat16,
        with_bias=True,
        seed=151 + head_dim,
    )
    qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    qn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0

    # 1) Sliding window + causal + multi-chunk (chunk_rows=64) must stay on fused K64 op.
    x_win = torch.randn(1, 193, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    c_win, s_win = make_rope(193, head_dim, device="cuda")
    for is_causal, wl, wr in ((False, 32, 16), (True, 48, None), (False, 0, 0)):
        with _CapturePiperOps() as cap:
            actual = projected_attention(
                x_win,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=c_win,
                sin=s_win,
                is_causal=is_causal,
                window_left=wl,
                window_right=wr,
                chunk_rows=64,
            )
        assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap.ops)
        assert not any(op.endswith("piper_attention.default") for op in cap.ops)
        expected = _reference_dense_projected_attention(
            x_win,
            qw_hp,
            kw_hp,
            vw_hp,
            ow_hp,
            head_dim=head_dim,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=c_win,
            sin=s_win,
            is_causal=is_causal,
            window_left=wl,
            window_right=wr,
        )
        torch.testing.assert_close(actual, expected, rtol=8e-2, atol=8e-2)

    # 2) Short sequences S < 64 (self-attn & cross-attn) hit the fused K64 op cleanly.
    for sq, sk in ((1, 1), (17, 17), (63, 63), (19, 85), (77, 29)):
        xq = torch.randn(2, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.5
        xk = xq if sq == sk else torch.randn(2, sk, dim, device="cuda", dtype=torch.bfloat16) * 0.5
        cq, sq_sin = make_rope(sq, head_dim, device="cuda")
        ck, sk_sin = (cq, sq_sin) if sq == sk else make_rope(sk, head_dim, device="cuda")
        with _CapturePiperOps() as cap:
            actual = projected_attention(
                xq,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                kv_input=None if sq == sk else xk,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=cq,
                sin=sq_sin,
                kv_cos=None if sq == sk else ck,
                kv_sin=None if sq == sk else sk_sin,
                is_causal=(sq == sk and sq == 17),
            )
        assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap.ops)
        expected = _reference_dense_projected_attention(
            xq,
            qw_hp,
            kw_hp,
            vw_hp,
            ow_hp,
            head_dim=head_dim,
            kv_input=None if sq == sk else xk,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cq,
            sin=sq_sin,
            kv_cos=None if sq == sk else ck,
            kv_sin=None if sq == sk else sk_sin,
            is_causal=(sq == sk and sq == 17),
        )
        torch.testing.assert_close(actual, expected, rtol=8e-2, atol=8e-2)

    # 3) Dynamic torch.compile over short and windowed dense fused K64 shapes.
    compile_backend = "inductor" if head_dim == 128 else "eager"

    @torch.compile(backend=compile_backend, fullgraph=True, dynamic=True)
    def compiled_windowed_dense(
        inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor
    ) -> torch.Tensor:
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
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=c,
            sin=sn,
            window_left=16,
            window_right=8,
            chunk_rows=64,
        )

    with torch.no_grad():
        for seq in (17, 129):
            inp = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.5
            c_dyn, s_dyn = make_rope(seq, head_dim, device="cuda")
            got = compiled_windowed_dense(inp, c_dyn, s_dyn)
            exp = projected_attention(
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
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=c_dyn,
                sin=s_dyn,
                window_left=16,
                window_right=8,
                chunk_rows=64,
            )
            torch.testing.assert_close(got, exp, rtol=1e-2, atol=1e-2)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("routing", "head_dim", "coarse_mode"),
    [
        ("minmax", 64, "none_mha"),
        ("minmax", 64, "tensor_gqa"),
        ("minmax", 64, "fused_weight"),
        ("minmax", 128, "none_gqa"),
        ("minmax", 128, "tensor"),
        ("minmax", 128, "fused_weight_gqa"),
        ("mean", 64, "none_gqa"),
        ("mean", 64, "fused_weight_gqa"),
        ("mean", 128, "none_mha"),
        ("mean", 128, "tensor_gqa"),
        ("mean", 128, "fused_weight"),
    ],
)
def test_gpu_convrot_int8_sparse_fast_path_parity(
    routing: str,
    head_dim: int,
    coarse_mode: str,
) -> None:
    torch.manual_seed(201)
    b, s, q_heads = 2, 256, 4
    kv_heads = 2 if coarse_mode.endswith("_gqa") else 4
    dim = q_heads * head_dim
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim,
        q_heads,
        kv_heads,
        head_dim,
        dim,
        device="cuda",
        dtype=torch.bfloat16,
        with_bias=True,
        seed=203,
    )
    qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    qn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    cos, sin = make_rope(s, head_dim, device="cuda")
    sparse = SparsePiperConfig([0.5] * q_heads, routing=routing)  # type: ignore[arg-type]
    force_ids, force_counts = _make_force_blocks(s // 64, 4, device="cuda")

    cg_tensor: torch.Tensor | None = None
    cg_weight: ConvRotInt8Tensor | None = None
    cg_bias: torch.Tensor | None = None
    cg_weight_hp: torch.Tensor | None = None
    coarse_scale: float | None = None
    if coarse_mode in ("tensor", "tensor_gqa"):
        cg_tensor = torch.randn(b, s, q_heads, head_dim, device="cuda", dtype=torch.bfloat16) * 0.3
        coarse_scale = 0.25
    elif coarse_mode in ("fused_weight", "fused_weight_gqa"):
        cg_weight_hp = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * (
            0.2 / math.sqrt(dim)
        )
        cg_weight = _quantize_int8(cg_weight_hp)
        cg_bias = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.05
        coarse_scale = 0.25

    residual = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    gate = torch.randn(2, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    gate_idx = torch.arange(b * s, device="cuda", dtype=torch.int32) % 2
    res_buf = residual.clone()
    ptr_before = res_buf.data_ptr()

    with _CapturePiperOps() as cap:
        actual = projected_attention(
            x,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            sparse=sparse,
            sparse_key_blocks=4,
            force_block_indices=force_ids,
            force_block_counts=force_counts,
            coarse_gate=cg_tensor,
            coarse_gate_weight=cg_weight,
            coarse_gate_bias=cg_bias,
            coarse_scale=coarse_scale,
            residual=res_buf,
            residual_gate=gate,
            residual_gate_indices=gate_idx,
            out=res_buf,
            chunk_rows=128,
            head_slices=2,
        )
    assert actual is res_buf
    assert actual.data_ptr() == ptr_before
    assert (
        sum("convrot_int8_piper_projected_query_attention_residual_add" in op for op in cap.ops)
        == 2
    )
    assert not any(op.endswith("sparse_piper_attention.default") for op in cap.ops)

    # Compare against dense-weight reference running the same sparse operator
    ref_cg = (
        cg_tensor
        if cg_tensor is not None
        else (
            None
            if cg_weight_hp is None
            else functional.linear(x, cg_weight_hp, cg_bias).view(b, s, q_heads, head_dim)
        )
    )
    expected = projected_attention(
        x,
        qw_hp,
        kw_hp,
        vw_hp,
        ow_hp,
        head_dim=head_dim,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        q_norm_weight=qn,
        k_norm_weight=kn,
        cos=cos,
        sin=sin,
        sparse=sparse,
        sparse_key_blocks=4,
        force_block_indices=force_ids,
        force_block_counts=force_counts,
        coarse_gate=ref_cg,
        coarse_scale=coarse_scale,
        residual=residual.clone(),
        residual_gate=gate,
        residual_gate_indices=gate_idx,
    )
    cos_sim = functional.cosine_similarity(
        actual.float().flatten(), expected.float().flatten(), dim=0
    )
    assert cos_sim.item() > 0.99
    torch.testing.assert_close(actual, expected, rtol=1e-1, atol=1e-1)


@_gpu
@pytest.mark.gpu
def test_gpu_convrot_int8_sparse_dispatches_fused_residual_add() -> None:
    """Verify sparse ``projected_attention`` hits fused residual-add and matches eager."""
    torch.manual_seed(241)
    b, s, dim, head_dim = 1, 256, 512, 128
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    residual = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    gate = torch.randn(2, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    gate_idx = torch.arange(b * s, device="cuda", dtype=torch.int32) % 2
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim, 4, 4, head_dim, dim, device="cuda", dtype=torch.bfloat16, with_bias=True, seed=243
    )
    cgw_hp = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * (0.2 / math.sqrt(dim))
    cgb = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.05
    qw, kw, vw, ow, cgw = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp, cgw_hp))
    qn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    cos, sin = make_rope(s, head_dim, device="cuda")
    sparse = SparsePiperConfig([0.5, 0.5, 0.75, 0.75], routing="minmax")
    block_lengths = torch.tensor([64, 60, 64, 58], dtype=torch.int32, device="cuda")

    def eager_sparse_block(
        inp: torch.Tensor,
        res: torch.Tensor,
        g: torch.Tensor,
        gi: torch.Tensor,
        c: torch.Tensor,
        sn: torch.Tensor,
        bl: torch.Tensor,
    ) -> torch.Tensor:
        q = functional.linear(inp, qw, qb).view(b, s, 4, head_dim)
        k = functional.linear(inp, kw, kb).view(b, s, 4, head_dim)
        v = functional.linear(inp, vw, vb).view(b, s, 4, head_dim)
        q = functional.rms_norm(q.float(), (head_dim,), qn.float(), 1e-5).to(inp.dtype)
        k = functional.rms_norm(k.float(), (head_dim,), kn.float(), 1e-5).to(inp.dtype)
        qa, qb_half = q.float().chunk(2, dim=-1)
        q = (
            q.float() * c[None, :, None, :]
            + torch.cat((-qb_half, qa), dim=-1) * sn[None, :, None, :]
        ).to(inp.dtype)
        ka, kb_half = k.float().chunk(2, dim=-1)
        k = (
            k.float() * c[None, :, None, :]
            + torch.cat((-kb_half, ka), dim=-1) * sn[None, :, None, :]
        ).to(inp.dtype)
        attn = sparse_piper_attention(q, k, v, sparse, sparse_key_blocks=4, block_lengths=bl)
        cg = functional.linear(inp, cgw, cgb).view(b, s, 4, head_dim)
        coarse = sparse_piper_coarse_residual(
            q, k, v, cg, routing="minmax", coarse_scale=0.25, block_lengths=bl
        )
        merged = (attn + coarse).reshape(b, s, dim)
        out = functional.linear(merged, ow, ob)
        return res + out * g[gi].view(b, s, dim)

    with torch.no_grad():
        eager_out = eager_sparse_block(x, residual.clone(), gate, gate_idx, cos, sin, block_lengths)
        with _CapturePiperOps() as cap:
            direct_out = projected_attention(
                x,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=cos,
                sin=sin,
                sparse=sparse,
                sparse_key_blocks=4,
                block_lengths=block_lengths,
                coarse_gate_weight=cgw,
                coarse_gate_bias=cgb,
                coarse_scale=0.25,
                residual=residual.clone(),
                residual_gate=gate,
                residual_gate_indices=gate_idx,
                head_slices=2,
            )
    assert any("convrot_int8_piper_projected_query_attention_residual_add" in op for op in cap.ops)
    # Compare valid rows within each padded 64-row block (padded tail rows are unspecified)
    for blk, valid in enumerate(block_lengths.tolist()):
        sl = slice(blk * 64, blk * 64 + valid)
        torch.testing.assert_close(direct_out[:, sl], eager_out[:, sl], rtol=5e-2, atol=5e-2)


@_gpu
@pytest.mark.gpu
def test_gpu_general_paths_trellis_mixed_sliding_and_no_rope() -> None:
    torch.manual_seed(301)
    b, s, dim, head_dim = 1, 128, 256, 64
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim, 4, 4, head_dim, dim, device="cuda", dtype=torch.bfloat16, with_bias=True, seed=303
    )
    cos, sin = make_rope(s, head_dim, device="cuda")

    # 1) ConvRotTrellisTensor weights (general GPU path)
    (qw_t, qw_ref), (kw_t, kw_ref), (vw_t, vw_ref), (ow_t, ow_ref) = (
        _quantize_trellis(w, group_size=64, code_bits=4.0, seed=310 + i)
        for i, w in enumerate((qw_hp, kw_hp, vw_hp, ow_hp))
    )
    out_trellis = projected_attention(
        x,
        qw_t,
        kw_t,
        vw_t,
        ow_t,
        head_dim=head_dim,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        qk_norm=True,
        cos=cos,
        sin=sin,
    )
    ref_trellis = _reference_dense_projected_attention(
        x,
        qw_ref,
        kw_ref,
        vw_ref,
        ow_ref,
        head_dim=head_dim,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        qk_norm=True,
        cos=cos,
        sin=sin,
    )
    assert (
        functional.cosine_similarity(
            out_trellis.float().flatten(), ref_trellis.float().flatten(), dim=0
        ).item()
        > 0.99
    )

    # Trellis ignores head_slices > 1 after validating divisibility so callers can pass a
    # uniform memory-slicing hint without branching on weight format.
    out_trellis_s2 = projected_attention(
        x,
        qw_t,
        kw_t,
        vw_t,
        ow_t,
        head_dim=head_dim,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        qk_norm=True,
        cos=cos,
        sin=sin,
        head_slices=2,
    )
    torch.testing.assert_close(out_trellis_s2, out_trellis, rtol=0, atol=0)
    compiled_trellis_s1 = torch.compile(
        lambda inp: projected_attention(
            inp,
            qw_t,
            kw_t,
            vw_t,
            ow_t,
            head_dim=head_dim,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            qk_norm=True,
            cos=cos,
            sin=sin,
            head_slices=1,
        ),
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    compiled_trellis_s2 = torch.compile(
        lambda inp: projected_attention(
            inp,
            qw_t,
            kw_t,
            vw_t,
            ow_t,
            head_dim=head_dim,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            qk_norm=True,
            cos=cos,
            sin=sin,
            head_slices=2,
        ),
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    torch.testing.assert_close(compiled_trellis_s2(x), compiled_trellis_s1(x), rtol=0, atol=0)
    with pytest.raises(ValueError, match="head_slices"):
        projected_attention(x, qw_t, kw_t, vw_t, ow_t, head_dim=head_dim, head_slices=3)

    # 2) Mixed ConvRotInt8 + dense weights + sliding window + no RoPE
    qw_i8, kw_i8 = _quantize_int8(qw_hp), _quantize_int8(kw_hp)
    out_mixed = projected_attention(
        x,
        qw_i8,
        kw_i8,
        vw_hp,
        ow_hp,
        head_dim=head_dim,
        window_left=16,
        window_right=8,
    )
    ref_mixed = _reference_dense_projected_attention(
        x, qw_hp, kw_hp, vw_hp, ow_hp, head_dim=head_dim, window_left=16, window_right=8
    )
    torch.testing.assert_close(out_mixed, ref_mixed, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
def test_gpu_torch_compile_dynamic_dense_and_sparse() -> None:
    torch.manual_seed(351)
    dim, head_dim = 256, 64
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim, 4, 4, head_dim, dim, device="cuda", dtype=torch.bfloat16, with_bias=True, seed=353
    )
    qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    qn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    sparse = SparsePiperConfig([0.5] * 4, routing="minmax")

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_dense(inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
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
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=c,
            sin=sn,
            chunk_rows=128,
        )

    @torch.compile(fullgraph=True, dynamic=True)
    def compiled_sparse(inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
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
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=c,
            sin=sn,
            sparse=sparse,
            sparse_key_blocks=2,
            chunk_rows=128,
        )

    with torch.no_grad():
        for seq in (128, 256):
            inp = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.5
            c, sn = make_rope(seq, head_dim, device="cuda")
            got_d = compiled_dense(inp, c, sn)
            exp_d = projected_attention(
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
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=c,
                sin=sn,
                chunk_rows=128,
            )
            torch.testing.assert_close(got_d, exp_d, rtol=1e-2, atol=1e-2)

            got_s = compiled_sparse(inp, c, sn)
            exp_s = projected_attention(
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
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=c,
                sin=sn,
                sparse=sparse,
                sparse_key_blocks=2,
                chunk_rows=128,
            )
            torch.testing.assert_close(got_s, exp_s, rtol=1e-2, atol=1e-2)


@_gpu
@pytest.mark.gpu
def test_gpu_convrot_int8_noncontiguous_residual_and_sparse_out_mutation_safety() -> None:
    torch.manual_seed(401)
    b, s, dim, head_dim = 1, 128, 256, 64
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    qw_hp, kw_hp, vw_hp, ow_hp, _, _, _, _ = _make_dense_weights(
        dim, 4, 4, head_dim, dim, device="cuda", dtype=torch.bfloat16, seed=403
    )
    qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    qn = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
    kn = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
    cos, sin = make_rope(s, head_dim, device="cuda")
    sparse = SparsePiperConfig([0.5] * 4, routing="minmax")

    # 1) Noncontiguous residual with out=None must work on both dense and sparse fused fast paths.
    backing = torch.randn(b, s * 2, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    strided_res = backing[:, ::2, :]
    assert not strided_res.is_contiguous()
    with torch.no_grad():
        got_dense = projected_attention(
            x,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            residual=strided_res,
        )
        exp_dense = projected_attention(
            x,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            residual=strided_res.contiguous(),
        )
        torch.testing.assert_close(got_dense, exp_dense, rtol=1e-2, atol=1e-2)

        got_sparse = projected_attention(
            x,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            sparse=sparse,
            sparse_key_blocks=2,
            residual=strided_res,
        )
        exp_sparse = projected_attention(
            x,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            sparse=sparse,
            sparse_key_blocks=2,
            residual=strided_res.contiguous(),
        )
        torch.testing.assert_close(got_sparse, exp_sparse, rtol=1e-2, atol=1e-2)

        # 2) Invalid sparse block_lengths with distinct out + residual must not mutate out.
        out_sentinel = torch.full((b, s, dim), 9.0, device="cuda", dtype=torch.bfloat16)
        bad_bl = torch.tensor([64], dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="block lengths"):
            projected_attention(
                x,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=cos,
                sin=sin,
                sparse=sparse,
                sparse_key_blocks=1,
                block_lengths=bad_bl,
                residual=strided_res.contiguous(),
                out=out_sentinel,
            )
        assert torch.equal(
            out_sentinel, torch.full((b, s, dim), 9.0, device="cuda", dtype=torch.bfloat16)
        )


@_gpu
@pytest.mark.gpu
def test_gpu_fp32_broadcast_gate_no_narrowing_and_general_sparse_head_slice_budgets() -> None:
    torch.manual_seed(431)
    # 1) FP32 broadcast residual_gate > FP16 max (65504) on FP16 ConvRot INT8 fast path must stay
    # finite (no FP32 -> FP16 narrowing).
    b, s, dim, head_dim = 1, 128, 256, 64
    x16 = torch.zeros(b, s, dim, device="cuda", dtype=torch.float16)
    qw_hp, kw_hp, vw_hp, ow_hp, _, _, _, _ = _make_dense_weights(
        dim, 4, 4, head_dim, dim, device="cuda", dtype=torch.float16, seed=433
    )
    qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    qn = torch.ones(head_dim, device="cuda", dtype=torch.float16)
    kn = torch.ones(head_dim, device="cuda", dtype=torch.float16)
    cos, sin = make_rope(s, head_dim, device="cuda")
    res16 = torch.full((b, s, dim), 2.0, device="cuda", dtype=torch.float16)
    gate32 = torch.full((dim,), 100000.0, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        got16 = projected_attention(
            x16,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            residual=res16,
            residual_gate=gate32,
        )
    assert torch.isfinite(got16).all()
    torch.testing.assert_close(got16, res16, rtol=0.0, atol=0.0)

    # 2) General-path sparse head_slices=2 must preserve globally resolved budgets [2, 2, 1, 1]
    # rather than re-rounding per slice to [2, 1, 2, 1].
    s_sp = 192
    x_sp = torch.randn(1, s_sp, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    qw_d, kw_d, vw_d, ow_d, _, _, _, _ = _make_dense_weights(
        dim, 4, 4, head_dim, dim, device="cuda", dtype=torch.bfloat16, seed=437
    )
    sparse = SparsePiperConfig([0.5, 0.5, 0.5, 0.5], routing="minmax")
    cos_sp, sin_sp = make_rope(s_sp, head_dim, device="cuda")
    with torch.no_grad():
        unsliced = projected_attention(
            x_sp,
            qw_d,
            kw_d,
            vw_d,
            ow_d,
            head_dim=head_dim,
            qk_norm=True,
            cos=cos_sp,
            sin=sin_sp,
            sparse=sparse,
            sparse_key_blocks=3,
            head_slices=1,
        )
        sliced = projected_attention(
            x_sp,
            qw_d,
            kw_d,
            vw_d,
            ow_d,
            head_dim=head_dim,
            qk_norm=True,
            cos=cos_sp,
            sin=sin_sp,
            sparse=sparse,
            sparse_key_blocks=3,
            head_slices=2,
        )
    torch.testing.assert_close(sliced, unsliced, rtol=1e-2, atol=1e-2)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(("head_dim", "dtype"), [(64, torch.bfloat16), (128, torch.float16)])
def test_gpu_dense_weights_explicit_attention_backends(
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    """Dense weights explicitly dispatch Piper Attention by default and SDPA on request."""
    torch.manual_seed(461)
    b, s, q_heads, kv_heads = 2, 128, 4, 2
    dim = q_heads * head_dim
    x = torch.randn(b, s, dim, device="cuda", dtype=dtype) * 0.5
    residual = torch.randn(b, s, dim, device="cuda", dtype=dtype) * 0.3
    qw, kw, vw, ow, qb, kb, vb, ob = _make_dense_weights(
        dim, q_heads, kv_heads, head_dim, dim, device="cuda", dtype=dtype, with_bias=True, seed=463
    )
    qn = torch.randn(head_dim, device="cuda", dtype=dtype) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=dtype) * 0.1 + 1.0
    cos, sin = make_rope(s, head_dim, device="cuda")

    ref_sdpa = _reference_dense_projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        head_dim=head_dim,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        q_norm_weight=qn,
        k_norm_weight=kn,
        cos=cos,
        sin=sin,
        residual=residual.clone(),
    )

    with torch.no_grad():
        # 1) Default attention="piper" dispatches piper_kernels::piper_attention even for dense W.
        res_piper = residual.clone()
        with _CapturePiperOps() as cap_piper:
            out_piper = projected_attention(
                x,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=cos,
                sin=sin,
                residual=res_piper,
                out=res_piper,
                head_slices=2,
            )
        assert out_piper is res_piper
        assert any("piper_attention" in op for op in cap_piper.ops)
        assert (
            functional.cosine_similarity(
                out_piper.float().flatten(), ref_sdpa.float().flatten(), dim=0
            ).item()
            > 0.995
        )
        torch.testing.assert_close(out_piper, ref_sdpa, rtol=8e-2, atol=8e-2)

        # 2) Explicit attention="sdpa" dispatches zero piper_kernels ops and matches FP32 tightly.
        res_sdpa = residual.clone()
        with _CapturePiperOps() as cap_sdpa:
            out_sdpa = projected_attention(
                x,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=cos,
                sin=sin,
                attention="sdpa",
                residual=res_sdpa,
                out=res_sdpa,
                head_slices=2,
            )
        assert out_sdpa is res_sdpa
        assert cap_sdpa.ops == []
        torch.testing.assert_close(out_sdpa, ref_sdpa, rtol=2e-2, atol=2e-2)

    # 3) Dense weights with default attention="piper" reject autograd without mutating out.
    x_grad = x.clone().requires_grad_(True)
    out_sentinel = torch.full_like(x, 3.0)
    with pytest.raises(RuntimeError, match="autograd"):
        projected_attention(x_grad, qw, kw, vw, ow, head_dim=head_dim, out=out_sentinel)
    assert torch.equal(out_sentinel, torch.full_like(x, 3.0))

    # 4) Dense weights + attention="piper" compiles dynamically with fullgraph=True.
    compile_backend = "inductor" if head_dim == 64 else "eager"

    @torch.compile(backend=compile_backend, fullgraph=True, dynamic=True)
    def compiled_dense_piper(inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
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
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=c,
            sin=sn,
            attention="piper",
        )

    with torch.no_grad():
        for seq in (96, 160):
            inp = torch.randn(1, seq, dim, device="cuda", dtype=dtype) * 0.5
            c, sn = make_rope(seq, head_dim, device="cuda")
            got = compiled_dense_piper(inp, c, sn)
            exp = projected_attention(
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
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=c,
                sin=sn,
                attention="piper",
            )
            torch.testing.assert_close(got, exp, rtol=1e-2, atol=1e-2)


@_gpu
@pytest.mark.gpu
def test_gpu_quantized_weights_explicit_sdpa_backend() -> None:
    """Explicit attention='sdpa' bypasses fused Piper fast paths while keeping quantized linears."""
    torch.manual_seed(491)
    b, s, dim, head_dim = 1, 128, 256, 64
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    residual = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim, 4, 4, head_dim, dim, device="cuda", dtype=torch.bfloat16, with_bias=True, seed=493
    )
    qw_i8, kw_i8, vw_i8, ow_i8 = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    qn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    cos, sin = make_rope(s, head_dim, device="cuda")

    ref_sdpa = _reference_dense_projected_attention(
        x,
        qw_hp,
        kw_hp,
        vw_hp,
        ow_hp,
        head_dim=head_dim,
        q_bias=qb,
        k_bias=kb,
        v_bias=vb,
        o_bias=ob,
        q_norm_weight=qn,
        k_norm_weight=kn,
        cos=cos,
        sin=sin,
        residual=residual.clone(),
    )

    with torch.no_grad():
        # 1) Homogeneous ConvRotInt8 + attention="sdpa" bypasses fused Piper attention kernels.
        res_buf = residual.clone()
        with _CapturePiperOps() as cap_i8:
            out_i8 = projected_attention(
                x,
                qw_i8,
                kw_i8,
                vw_i8,
                ow_i8,
                head_dim=head_dim,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=cos,
                sin=sin,
                attention="sdpa",
                residual=res_buf,
                out=res_buf,
                head_slices=2,
            )
        assert out_i8 is res_buf
        assert cap_i8.ops
        assert not any("piper_attention" in op or "_piper_" in op for op in cap_i8.ops)
        assert (
            functional.cosine_similarity(
                out_i8.float().flatten(), ref_sdpa.float().flatten(), dim=0
            ).item()
            > 0.998
        )
        torch.testing.assert_close(out_i8, ref_sdpa, rtol=5e-2, atol=5e-2)

        # 2) ConvRotInt8 + attention="sdpa" supports non-Piper head_dim (e.g. 32).
        x_d32 = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        w32_hp, kw32_hp, vw32_hp, ow32_hp, _, _, _, _ = _make_dense_weights(
            128, 4, 4, 32, 128, device="cuda", dtype=torch.bfloat16, seed=497
        )
        w32_i8, kw32_i8, vw32_i8, ow32_i8 = (
            _quantize_int8(w) for w in (w32_hp, kw32_hp, vw32_hp, ow32_hp)
        )
        with pytest.raises(ValueError, match="head_dim 64, 128, or 256"):
            projected_attention(x_d32, w32_i8, kw32_i8, vw32_i8, ow32_i8, head_dim=32)
        out_d32 = projected_attention(
            x_d32, w32_i8, kw32_i8, vw32_i8, ow32_i8, head_dim=32, attention="sdpa"
        )
        ref_d32 = _reference_dense_projected_attention(
            x_d32, w32_hp, kw32_hp, vw32_hp, ow32_hp, head_dim=32
        )
        torch.testing.assert_close(out_d32, ref_d32, rtol=5e-2, atol=5e-2)

        # 3) ConvRotInt8 + attention="sdpa" compiles dynamically with fullgraph=True.
        @torch.compile(backend="eager", fullgraph=True, dynamic=True)
        def compiled_i8_sdpa(inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
            return projected_attention(
                inp,
                qw_i8,
                kw_i8,
                vw_i8,
                ow_i8,
                head_dim=head_dim,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=c,
                sin=sn,
                attention="sdpa",
            )

        for seq in (96, 160):
            inp = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.5
            c, sn = make_rope(seq, head_dim, device="cuda")
            got_c = compiled_i8_sdpa(inp, c, sn)
            exp_c = projected_attention(
                inp,
                qw_i8,
                kw_i8,
                vw_i8,
                ow_i8,
                head_dim=head_dim,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=c,
                sin=sn,
                attention="sdpa",
            )
            torch.testing.assert_close(got_c, exp_c, rtol=1e-2, atol=1e-2)

        # 4) ConvRotTrellisTensor + attention="sdpa" uses Trellis linears + SDPA.
        (qw_t, qw_t_ref), (kw_t, kw_t_ref), (vw_t, vw_t_ref), (ow_t, ow_t_ref) = (
            _quantize_trellis(w, group_size=64, code_bits=4.0, seed=490 + i)
            for i, w in enumerate((qw_hp, kw_hp, vw_hp, ow_hp))
        )
        ref_sdpa_t = (
            ref_sdpa
            if torch.version.hip is None
            else _reference_dense_projected_attention(
                x,
                qw_t_ref,
                kw_t_ref,
                vw_t_ref,
                ow_t_ref,
                head_dim=head_dim,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=cos,
                sin=sin,
                residual=residual,
            )
        )
        with _CapturePiperOps() as cap_t:
            out_t = projected_attention(
                x,
                qw_t,
                kw_t,
                vw_t,
                ow_t,
                head_dim=head_dim,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=cos,
                sin=sin,
                attention="sdpa",
                residual=residual.clone(),
            )
        assert not any("piper_attention" in op for op in cap_t.ops)
        assert (
            functional.cosine_similarity(
                out_t.float().flatten(), ref_sdpa_t.float().flatten(), dim=0
            ).item()
            > 0.99
        )


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("weight_kind", "backend"),
    [
        ("convrot_int8", "piper"),
        ("convrot_int8", "sdpa"),
        ("convrot_trellis", "piper"),
        ("convrot_trellis", "sdpa"),
    ],
)
def test_gpu_quantized_projected_attention_out_compiles_without_recompiles(
    weight_kind: str,
    backend: Literal["piper", "sdpa"],
) -> None:
    """Quantized projected_attention(..., out=...) compiles once under dynamic Inductor."""
    torch.manual_seed(503)
    dim, head_dim = 256, 64
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim, 4, 4, head_dim, dim, device="cuda", dtype=torch.bfloat16, with_bias=True, seed=505
    )
    if weight_kind == "convrot_int8":
        qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
        head_slices = 2
    else:
        qw, kw, vw, ow = (
            _quantize_trellis(w, group_size=64, code_bits=4.0, seed=510 + i)[0]
            for i, w in enumerate((qw_hp, kw_hp, vw_hp, ow_hp))
        )
        head_slices = 1
    qn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0

    backend_name = "inductor" if (weight_kind, backend) == ("convrot_int8", "piper") else "eager"
    compile_backend = torch._dynamo.lookup_backend(backend_name)
    compile_count = 0

    def counting_backend(gm: torch.fx.GraphModule, example_inputs: list[object]):
        nonlocal compile_count
        compile_count += 1
        return compile_backend(gm, example_inputs)

    @torch.compile(backend=counting_backend, fullgraph=True, dynamic=True)
    def run_compiled(
        inp: torch.Tensor,
        c: torch.Tensor,
        sn: torch.Tensor,
        res_out: torch.Tensor,
    ) -> torch.Tensor:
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
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=c,
            sin=sn,
            attention=backend,
            residual=res_out,
            out=res_out,
            head_slices=head_slices,
        )

    with torch.inference_mode():
        warmup_compiles = 0
        for idx, seq in enumerate((192, 320)):
            inp = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.5
            c, sn = make_rope(seq, head_dim, device="cuda")
            res_base = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.3
            res_eager = res_base.clone()
            res_compiled = res_base.clone()

            expected = projected_attention(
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
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=c,
                sin=sn,
                attention=backend,
                residual=res_eager,
                out=res_eager,
                head_slices=head_slices,
            )
            actual = run_compiled(inp, c, sn, res_compiled)
            assert actual.data_ptr() == res_compiled.data_ptr()
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
            if idx == 0:
                warmup_compiles = compile_count
    assert compile_count == warmup_compiles


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("weight_kind", "routing"),
    [
        ("convrot_int8", "minmax"),
        ("dense", "mean"),
    ],
)
def test_gpu_sparse_vsa_projected_attention_out_inductor_single_compile(
    weight_kind: str,
    routing: Literal["mean", "minmax"],
) -> None:
    """Dense and ConvRot INT8 sparse+VSA projected_attention compile once under Inductor."""
    if not sparse_piper_native_available():
        pytest.skip("requires native Sparse Piper GPU support")
    torch.manual_seed(509)
    dim, head_dim = 256, 128
    qw_hp, kw_hp, vw_hp, ow_hp, _, _, _, _ = _make_dense_weights(
        dim, 2, 2, head_dim, dim, device="cuda", dtype=torch.bfloat16, with_bias=False, seed=511
    )
    gw_hp = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * 0.05
    if weight_kind == "convrot_int8":
        qw, kw, vw, ow, gw = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp, gw_hp))
    else:
        qw, kw, vw, ow, gw = qw_hp, kw_hp, vw_hp, ow_hp, gw_hp
    qn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0

    sparse_60 = SparsePiperConfig((0.6, 0.6), routing=routing)
    sparse_100 = SparsePiperConfig((1.0, 1.0), routing=routing)

    backend_name = "inductor" if weight_kind == "convrot_int8" else "eager"
    compile_backend = torch._dynamo.lookup_backend(backend_name)
    compile_count = 0

    def counting_backend(gm: torch.fx.GraphModule, example_inputs: list[object]):
        nonlocal compile_count
        compile_count += 1
        return compile_backend(gm, example_inputs)

    @torch.compile(backend=counting_backend, fullgraph=True, dynamic=True)
    def run_compiled(
        inp: torch.Tensor,
        sparse: SparsePiperConfig,
        block_lengths: torch.Tensor,
        res_out: torch.Tensor,
    ) -> torch.Tensor:
        return projected_attention(
            inp,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            q_norm_weight=qn,
            k_norm_weight=kn,
            sparse=sparse,
            sparse_key_blocks=2,
            sparse_query_blocks=2,
            block_lengths=block_lengths,
            coarse_gate_weight=gw,
            coarse_scale=head_dim**-0.5,
            residual=res_out,
            out=res_out,
        )

    with torch.inference_mode():
        warmup_compiles = 0
        cases = [
            (sparse_60, torch.tensor([64, 17, 51], dtype=torch.int32, device="cuda")),
            (sparse_100, torch.tensor([64, 33, 45], dtype=torch.int32, device="cuda")),
            (sparse_60, torch.tensor([64, 48, 20, 31], dtype=torch.int32, device="cuda")),
        ]
        for idx, (sparse, block_lengths) in enumerate(cases):
            seq = int(block_lengths.numel()) * 64
            inp = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.5
            res_base = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.3
            res_eager = res_base.clone()
            res_compiled = res_base.clone()

            expected = projected_attention(
                inp,
                qw,
                kw,
                vw,
                ow,
                head_dim=head_dim,
                q_norm_weight=qn,
                k_norm_weight=kn,
                sparse=sparse,
                sparse_key_blocks=2,
                sparse_query_blocks=2,
                block_lengths=block_lengths,
                coarse_gate_weight=gw,
                coarse_scale=head_dim**-0.5,
                residual=res_eager,
                out=res_eager,
            )
            actual = run_compiled(inp, sparse, block_lengths, res_compiled)
            assert actual.data_ptr() == res_compiled.data_ptr()
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
            if idx == 0:
                warmup_compiles = compile_count
    assert compile_count == warmup_compiles


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("head_dim", "q_heads", "kv_heads", "out_dim", "gate_last_dim"),
    [
        (64, 4, 1, 256, 1),  # MQA + output buffer reuse + scalar attn_gate
        (128, 4, 2, 384, 128),  # GQA + narrow output (no reuse) + elementwise attn_gate
        (128, 6, 2, 768, 1),  # Non-power-of-2 GQA (3:1, QSA-style) + output reuse
    ],
)
def test_gpu_convrot_int8_sparse_gqa_output_op_and_dynamic_compile(
    head_dim: int,
    q_heads: int,
    kv_heads: int,
    out_dim: int,
    gate_last_dim: int,
) -> None:
    """Verify fused ConvRot INT8 sparse GQA/MQA dispatches fast path and compiles dynamically."""
    torch.manual_seed(361)
    q_width = q_heads * head_dim
    in_dim = q_width
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        in_dim,
        q_heads,
        kv_heads,
        head_dim,
        out_dim,
        device="cuda",
        dtype=torch.bfloat16,
        with_bias=True,
        seed=363,
    )
    cgw_hp = torch.randn(q_width, in_dim, device="cuda", dtype=torch.bfloat16) * (
        0.2 / math.sqrt(in_dim)
    )
    cgb = torch.randn(q_width, device="cuda", dtype=torch.bfloat16) * 0.05
    qw, kw, vw, ow, cgw = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp, cgw_hp))
    qn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    sinks = torch.randn(q_heads, device="cuda", dtype=torch.float32) * 0.25
    ratios = (*(0.5 if idx % 2 == 0 else 0.75 for idx in range(q_heads - 1)), 1.0)
    sparse = SparsePiperConfig(ratios, routing="minmax")

    # 1) Eager dispatch verification + parity against dense reference (non-residual output op)
    seq_eager = 192
    x_eager = torch.randn(1, seq_eager, in_dim, device="cuda", dtype=torch.bfloat16) * 0.5
    cos_e, sin_e = make_rope(seq_eager, head_dim, device="cuda")
    attn_gate_e = (
        torch.randn(1, seq_eager, q_heads, gate_last_dim, device="cuda", dtype=torch.bfloat16) * 0.5
    )
    block_lengths_e = torch.tensor([64, 41, 53], dtype=torch.int32, device="cuda")
    with torch.no_grad(), _CapturePiperOps() as cap:
        actual_e = projected_attention(
            x_eager,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos_e,
            sin=sin_e,
            sparse=sparse,
            sparse_key_blocks=3,
            block_lengths=block_lengths_e,
            coarse_gate_weight=cgw,
            coarse_gate_bias=cgb,
            coarse_scale=0.25,
            chunk_rows=64,
            sinks=sinks,
            attn_gate=attn_gate_e,
        )
    assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap.ops)
    assert not any(op.endswith("sparse_piper_attention.default") for op in cap.ops)
    with torch.no_grad():
        ref_e = projected_attention(
            x_eager,
            qw_hp,
            kw_hp,
            vw_hp,
            ow_hp,
            head_dim=head_dim,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos_e,
            sin=sin_e,
            sparse=sparse,
            sparse_key_blocks=3,
            block_lengths=block_lengths_e,
            coarse_gate=functional.linear(x_eager, cgw_hp, cgb).view(
                1, seq_eager, q_heads, head_dim
            ),
            coarse_scale=0.25,
            sinks=sinks,
            attn_gate=attn_gate_e,
        )
    for blk, valid in enumerate(block_lengths_e.tolist()):
        sl = slice(blk * 64, blk * 64 + valid)
        cos_sim = functional.cosine_similarity(
            actual_e[:, sl].float().flatten(), ref_e[:, sl].float().flatten(), dim=0
        )
        assert cos_sim.item() > 0.99
        torch.testing.assert_close(actual_e[:, sl], ref_e[:, sl], rtol=1e-1, atol=1e-1)

    # 2) torch.compile(fullgraph=True, dynamic=True) single-compile invariance across seq lengths
    backend_name = "inductor" if (head_dim == 128 and q_heads == 4) else "eager"
    compile_backend = torch._dynamo.lookup_backend(backend_name)
    compile_count = 0

    def counting_backend(gm: torch.fx.GraphModule, example_inputs: list[object]):
        nonlocal compile_count
        compile_count += 1
        return compile_backend(gm, example_inputs)

    @torch.compile(backend=counting_backend, fullgraph=True, dynamic=True)
    def run_compiled(
        inp: torch.Tensor,
        c: torch.Tensor,
        sn: torch.Tensor,
        ag: torch.Tensor,
    ) -> torch.Tensor:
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
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=c,
            sin=sn,
            sparse=sparse,
            sparse_key_blocks=2,
            coarse_gate_weight=cgw,
            coarse_gate_bias=cgb,
            coarse_scale=0.25,
            chunk_rows=128,
            sinks=sinks,
            attn_gate=ag,
        )

    with torch.inference_mode():
        warmup_compiles = 0
        for idx, seq in enumerate((192, 193, 256)):
            inp = torch.randn(1, seq, in_dim, device="cuda", dtype=torch.bfloat16) * 0.5
            c, sn = make_rope(seq, head_dim, device="cuda")
            ag = (
                torch.randn(1, seq, q_heads, gate_last_dim, device="cuda", dtype=torch.bfloat16)
                * 0.5
            )
            expected = projected_attention(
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
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=c,
                sin=sn,
                sparse=sparse,
                sparse_key_blocks=2,
                coarse_gate_weight=cgw,
                coarse_gate_bias=cgb,
                coarse_scale=0.25,
                chunk_rows=128,
                sinks=sinks,
                attn_gate=ag,
            )
            actual = run_compiled(inp, c, sn, ag)
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
            if idx == 0:
                warmup_compiles = compile_count
    assert compile_count == warmup_compiles


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("use_sparse", [False, True])
def test_gpu_torch_compile_dynamic_auto_chunk_rows_varying_batch_and_seq(
    use_sparse: bool,
) -> None:
    """Auto chunk_rows=None resolves workspace chunks inside the op with zero batch recompiles."""
    torch.manual_seed(421)
    dim, head_dim = 256, 64
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim, 4, 4, head_dim, dim, device="cuda", dtype=torch.bfloat16, with_bias=True, seed=423
    )
    qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    qn = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
    kn = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
    sparse = SparsePiperConfig([0.5] * 4, routing="minmax") if use_sparse else None
    compile_count = 0
    compile_backend = torch._dynamo.lookup_backend("inductor" if use_sparse else "eager")

    def counting_backend(gm: torch.fx.GraphModule, example_inputs: list[object]):
        nonlocal compile_count
        compile_count += 1
        return compile_backend(gm, example_inputs)

    @torch.compile(backend=counting_backend, fullgraph=True, dynamic=True)
    def run_compiled(
        inp: torch.Tensor,
        c: torch.Tensor,
        sn: torch.Tensor,
        res: torch.Tensor,
    ) -> torch.Tensor:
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
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=c,
            sin=sn,
            sparse=sparse,
            sparse_key_blocks=2 if use_sparse else None,
            residual=res,
        )

    warmup_compiles = 0
    with torch.inference_mode():
        for idx, (batch, seq) in enumerate(((2, 192), (5, 320))):
            inp = torch.randn(batch, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.4
            res = torch.randn(batch, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.2
            c, sn = make_rope(seq, head_dim, device="cuda")
            actual = run_compiled(inp, c, sn, res)
            expected = projected_attention(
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
                q_norm_weight=qn,
                k_norm_weight=kn,
                cos=c,
                sin=sn,
                sparse=sparse,
                sparse_key_blocks=2 if use_sparse else None,
                residual=res,
                chunk_rows=128,
            )
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
            if idx == 0:
                warmup_compiles = compile_count
    assert compile_count == warmup_compiles


@_gpu
@pytest.mark.gpu
def test_gpu_prepared_trellis_general_batches_qkv_projections() -> None:
    """Verify prepared self-attention batches Trellis Q/K/V into one multi-projection launch."""
    torch.manual_seed(611)
    b, s, dim, head_dim = 1, 2, 256, 64
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.4
    qw_hp, kw_hp, vw_hp, ow_hp, _, _, _, _ = _make_dense_weights(
        dim, 4, 4, head_dim, dim, device="cuda", dtype=torch.bfloat16, seed=613
    )
    qw, kw, vw, ow = (
        _quantize_trellis(w, block_size=64, group_size=64, code_bits=4, seed=620 + i)[0]
        for i, w in enumerate((qw_hp, kw_hp, vw_hp, ow_hp))
    )
    prep = prepare_input(x, qw)

    with torch.inference_mode():
        # Warm up both paths before recording kernel launches.
        expected = projected_attention(x, qw, kw, vw, ow, head_dim=head_dim, attention="sdpa")
        actual = projected_attention(prep, qw, kw, vw, ow, head_dim=head_dim, attention="sdpa")
        torch.cuda.synchronize()
        assert torch.equal(actual, expected)

        with capture_triton_launches() as launched:
            actual2 = projected_attention(prep, qw, kw, vw, ow, head_dim=head_dim, attention="sdpa")
            torch.cuda.synchronize()

    assert torch.equal(actual2, expected)
    # 1 batched multi-projection QKV kernel + 1 o_proj prep + 1 o_proj linear (no separate Q/K/V).
    assert sum("multi" in name for name in launched) == 1, launched
    assert sum("rotate_quantize" in name for name in launched) == 1, launched


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("weight_kind", ["dense", "convrot_int8"])
def test_gpu_sparse_d256_projected_attention_parity_and_dynamic_compile(weight_kind: str) -> None:
    """D=256 sparse projected_attention runs via the general sparse path and compiles once."""
    if not sparse_piper_native_available(256):
        pytest.skip("requires D256 native sparse-attention backend")
    torch.manual_seed(641)
    head_dim, q_heads, kv_heads = 256, 4, 2
    dim = q_heads * head_dim
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        dim,
        q_heads,
        kv_heads,
        head_dim,
        dim,
        device="cuda",
        dtype=torch.bfloat16,
        with_bias=True,
        seed=643,
    )
    if weight_kind == "convrot_int8":
        qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    else:
        qw, kw, vw, ow = qw_hp, kw_hp, vw_hp, ow_hp
    qn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    kn = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    sinks = torch.randn(q_heads, device="cuda", dtype=torch.float32) * 0.2
    sparse = SparsePiperConfig((0.5, 0.75, 0.5, 1.0), routing="minmax")

    x = torch.randn(1, 192, dim, device="cuda", dtype=torch.bfloat16) * 0.4
    cos, sin = make_rope(192, head_dim, device="cuda")
    block_lengths = torch.tensor([64, 48, 52], dtype=torch.int32, device="cuda")
    coarse_gate = torch.randn(1, 192, q_heads, head_dim, device="cuda", dtype=torch.bfloat16) * 0.2
    with torch.inference_mode(), _CapturePiperOps() as cap:
        actual = projected_attention(
            x,
            qw,
            kw,
            vw,
            ow,
            head_dim=head_dim,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            sparse=sparse,
            sparse_key_blocks=3,
            block_lengths=block_lengths,
            coarse_gate=coarse_gate,
            coarse_scale=head_dim**-0.5,
            sinks=sinks,
        )
    assert any(op.endswith("sparse_piper_attention.default") for op in cap.ops), cap.ops
    assert not any("convrot_int8_piper_projected_query" in op for op in cap.ops), cap.ops

    with torch.inference_mode():
        expected = projected_attention(
            x,
            qw_hp,
            kw_hp,
            vw_hp,
            ow_hp,
            head_dim=head_dim,
            q_bias=qb,
            k_bias=kb,
            v_bias=vb,
            o_bias=ob,
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=cos,
            sin=sin,
            sparse=sparse,
            sparse_key_blocks=3,
            block_lengths=block_lengths,
            coarse_gate=coarse_gate,
            coarse_scale=head_dim**-0.5,
            sinks=sinks,
        )
    for blk, valid in enumerate(block_lengths.tolist()):
        sl = slice(blk * 64, blk * 64 + valid)
        cos_sim = functional.cosine_similarity(
            actual[:, sl].float().flatten(), expected[:, sl].float().flatten(), dim=0
        )
        assert cos_sim.item() > 0.99
        torch.testing.assert_close(actual[:, sl], expected[:, sl], rtol=1e-1, atol=1e-1)

    compile_count = 0
    compile_backend = torch._dynamo.lookup_backend(
        "inductor" if weight_kind == "convrot_int8" else "eager"
    )

    def counting_inductor(gm: torch.fx.GraphModule, example_inputs: list[object]):
        nonlocal compile_count
        compile_count += 1
        return compile_backend(gm, example_inputs)

    @torch.compile(backend=counting_inductor, fullgraph=True, dynamic=True)
    def run_compiled(inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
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
            q_norm_weight=qn,
            k_norm_weight=kn,
            cos=c,
            sin=sn,
            sparse=sparse,
            sparse_key_blocks=2,
            sinks=sinks,
        )

    torch._dynamo.reset()
    try:
        warmup_compiles = 0
        with torch.inference_mode():
            for idx, seq in enumerate((192, 256)):
                inp = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.4
                c, sn = make_rope(seq, head_dim, device="cuda")
                got = run_compiled(inp, c, sn)
                ref = projected_attention(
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
                    q_norm_weight=qn,
                    k_norm_weight=kn,
                    cos=c,
                    sin=sn,
                    sparse=sparse,
                    sparse_key_blocks=2,
                    sinks=sinks,
                )
                torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
                if idx == 0:
                    warmup_compiles = compile_count
        assert compile_count == warmup_compiles
    finally:
        torch._dynamo.reset()
