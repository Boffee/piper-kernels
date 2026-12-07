"""Validation, reference parity, compile, and GPU coverage for Piper attention sinks."""

from __future__ import annotations

import math

import pytest
import torch
import triton
from _accelerators import (
    convrot_int8_dense_projection_available,
    convrot_int8_sparse_output_available,
    piper_attention_native_available,
    sparse_piper_native_available,
)

from piper_kernels import (
    SparsePiperAttention,
    piper_attention,
    projected_attention,
)
from piper_kernels.attention import merge_attention_lse
from piper_kernels.attention._piper.reference import reference_piper_attention
from piper_kernels.attention._sparse_piper.reference import (
    PackedRoutes,
    reference_exact_sparse_attention,
    reference_sparse_piper_attention,
)
from piper_kernels.weights import ConvRotInt8Tensor

_REQUIRES_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm GPU")
_REQUIRES_NATIVE_PIPER = pytest.mark.skipif(
    not piper_attention_native_available(),
    reason="requires native dense Piper Attention GPU",
)
_REQUIRES_NATIVE_SPARSE = pytest.mark.skipif(
    not sparse_piper_native_available(128),
    reason="requires native sparse Piper Attention GPU",
)
_REQUIRES_CONVROT_DENSE = pytest.mark.skipif(
    not convrot_int8_dense_projection_available(128),
    reason="requires native ConvRot INT8 dense projected attention GPU",
)
_REQUIRES_CONVROT_SPARSE = pytest.mark.skipif(
    not convrot_int8_sparse_output_available(128),
    reason="requires native ConvRot INT8 sparse projected attention GPU",
)


def _appended_zero_value_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    *,
    scale: float,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 oracle appending a zero-value entry with score ``sinks`` (BSHD)."""
    q_bhsd = q.transpose(1, 2)
    k_bhsd = k.transpose(1, 2)
    v_bhsd = v.transpose(1, 2)
    b, hq, sq, _d = q_bhsd.shape
    hkv = k_bhsd.shape[1]
    sk = k_bhsd.shape[2]
    k_exp = k_bhsd.repeat_interleave(hq // hkv, dim=1) if hq != hkv else k_bhsd
    v_exp = v_bhsd.repeat_interleave(hq // hkv, dim=1) if hq != hkv else v_bhsd
    scores = torch.matmul(q_bhsd.double(), k_exp.double().transpose(-2, -1)) * scale
    q_pos = torch.arange(sq, device=q.device)[:, None]
    k_pos = torch.arange(sk, device=q.device)[None, :]
    eff_right = 0 if is_causal else window_right
    allowed = torch.ones((sq, sk), dtype=torch.bool, device=q.device)
    if window_left is not None:
        allowed &= k_pos >= q_pos - window_left
    if eff_right is not None:
        allowed &= k_pos <= q_pos + eff_right
    scores = scores.masked_fill(~allowed[None, None, :, :], -math.inf)

    s_col = (
        sinks.double().view(1, hq, 1, 1).expand(b, hq, sq, 1)
        if sinks.ndim == 1
        else sinks.transpose(1, 2).double().unsqueeze(-1)
    )
    scores_aug = torch.cat((scores, s_col), dim=-1)
    v_zero = torch.zeros((b, hq, 1, v.shape[-1]), device=q.device, dtype=torch.float64)
    v_aug = torch.cat((v_exp.double(), v_zero), dim=2)

    has_nan = (torch.isnan(scores_aug) | torch.isposinf(scores_aug)).any(dim=-1)
    max_s = torch.where(has_nan, float("nan"), scores_aug.amax(dim=-1))
    has_any = (max_s != -math.inf) & (~has_nan)
    safe_m = torch.where(has_any, max_s, 0.0)
    exp_s = torch.where(
        (scores_aug != -math.inf) & (~has_nan.unsqueeze(-1)),
        torch.exp(
            torch.where(
                (scores_aug != -math.inf) & (~has_nan.unsqueeze(-1)),
                scores_aug - safe_m.unsqueeze(-1),
                0.0,
            )
        ),
        0.0,
    )
    denom = exp_s.sum(dim=-1)
    safe_denom = torch.where(has_any, denom, 1.0)
    probs = torch.where(has_any.unsqueeze(-1), exp_s / safe_denom.unsqueeze(-1), 0.0)
    out = torch.where(has_nan.unsqueeze(-1), float("nan"), torch.matmul(probs, v_aug))
    lse = torch.where(
        has_nan,
        float("nan"),
        torch.where(has_any, safe_m + torch.log(safe_denom), -math.inf),
    )
    return out.transpose(1, 2).contiguous().to(q.dtype), lse.transpose(1, 2).contiguous().to(
        torch.float32
    )


def _merge_oracle(
    outputs: list[torch.Tensor],
    lses: list[torch.Tensor],
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 oracle for ``merge_attention_lse`` including optional ``sinks``."""
    out_stack = torch.stack([o.double() for o in outputs], dim=0)
    lse_stack = torch.stack([s.double() for s in lses], dim=0)
    if sinks is not None:
        zero_out = torch.zeros_like(out_stack[:1])
        sink_lse = sinks.double().expand_as(lse_stack[0]).unsqueeze(0)
        out_stack = torch.cat((out_stack, zero_out), dim=0)
        lse_stack = torch.cat((lse_stack, sink_lse), dim=0)
    has_nan = (torch.isnan(lse_stack) | torch.isposinf(lse_stack)).any(dim=0)
    valid = (lse_stack != -math.inf) & (~torch.isnan(lse_stack)) & (~torch.isposinf(lse_stack))
    max_l = torch.where(valid, lse_stack, -math.inf).amax(dim=0)
    has_any = valid.any(dim=0) & (~has_nan)
    safe_m = torch.where(has_any, max_l, 0.0)
    w = torch.where(valid, torch.exp(torch.where(valid, lse_stack - safe_m.unsqueeze(0), 0.0)), 0.0)
    denom = w.sum(dim=0)
    safe_denom = torch.where(has_any, denom, 1.0)
    safe_out = torch.where(valid.unsqueeze(-1), out_stack, 0.0)
    merged_out = torch.where(
        has_nan.unsqueeze(-1),
        float("nan"),
        torch.where(
            has_any.unsqueeze(-1),
            (w.unsqueeze(-1) * safe_out).sum(dim=0) / safe_denom.unsqueeze(-1),
            0.0,
        ),
    )
    merged_lse = torch.where(
        has_nan,
        float("nan"),
        torch.where(has_any, safe_m + torch.log(safe_denom), -math.inf),
    )
    return merged_out.to(outputs[0].dtype), merged_lse.to(torch.float32)


def _make_rope(
    seq: int, head_dim: int, *, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(seq, device=device, dtype=torch.float32)[:, None]
    inv = torch.linspace(0.01, 0.25, head_dim // 2, device=device, dtype=torch.float32)[None, :]
    angles = pos * inv
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype).contiguous()
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype).contiguous()
    return cos, sin


def test_sinks_validation_and_meta_contracts() -> None:
    """Validate shapes, dtypes, autograd, aliasing, and meta tracing across all surfaces."""
    # 1) piper_attention meta tracing + invalid shapes/dtypes/autograd.
    qm = torch.empty(2, 32, 4, 64, device="meta", dtype=torch.bfloat16)
    km = torch.empty(2, 48, 2, 64, device="meta", dtype=torch.bfloat16)
    vm = torch.empty_like(km)
    for sink_dtype in (torch.float16, torch.bfloat16, torch.float32):
        sm = torch.empty((4,), device="meta", dtype=sink_dtype)
        out_m, lse_m = piper_attention(qm, km, vm, sinks=sm, return_lse=True)
        assert out_m.shape == qm.shape
        assert lse_m.shape == (2, 32, 4)
        assert lse_m.dtype is torch.float32

    with pytest.raises(TypeError, match=r"sinks must be a torch\.Tensor"):
        piper_attention(qm, km, vm, sinks=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sinks must use float16, bfloat16, float32"):
        piper_attention(qm, km, vm, sinks=torch.empty(4, device="meta", dtype=torch.float64))
    with pytest.raises(ValueError, match="sinks must have shape"):
        piper_attention(qm, km, vm, sinks=torch.empty(2, 32, 4, device="meta", dtype=torch.float32))
    with pytest.raises(ValueError, match="sinks must have shape"):
        piper_attention(qm, km, vm, sinks=torch.empty(3, device="meta", dtype=torch.float32))
    with pytest.raises(ValueError, match="sinks must share device"):
        piper_attention(qm, km, vm, sinks=torch.zeros(4, dtype=torch.float32))
    q_cpu = torch.randn(1, 16, 4, 64, dtype=torch.bfloat16)
    s_grad = torch.zeros(4, dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="inference-only"):
        piper_attention(q_cpu, q_cpu, q_cpu, sinks=s_grad)

    # 2) SparsePiperAttention meta tracing + validation.
    sp = SparsePiperAttention((0.5, 0.5, 1.0, 1.0))
    sq_m = torch.empty(1, 128, 4, 64, device="meta", dtype=torch.bfloat16)
    sk_m = torch.empty(1, 128, 2, 64, device="meta", dtype=torch.bfloat16)
    out_sp = sp(
        sq_m,
        sk_m,
        sk_m,
        sparse_key_blocks=1,
        sinks=torch.empty((4,), device="meta", dtype=torch.float32),
    )
    assert out_sp.shape == sq_m.shape
    with pytest.raises(ValueError, match="sinks must have shape"):
        sp(
            sq_m,
            sk_m,
            sk_m,
            sparse_key_blocks=1,
            sinks=torch.empty(1, 128, 4, device="meta", dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="sinks must use float16, bfloat16, float32"):
        sp(
            sq_m,
            sk_m,
            sk_m,
            sparse_key_blocks=1,
            sinks=torch.empty(4, device="meta", dtype=torch.float64),
        )


def test_sinks_validation_merge_and_projected_contracts() -> None:
    """Validate merge_attention_lse and projected_attention sink contracts & out-aliasing."""
    # 1) merge_attention_lse validation + helpful 1-D [H] hint.
    o0 = torch.randn(2, 4, 8, 16, dtype=torch.bfloat16)
    l0 = torch.randn(2, 4, 8, dtype=torch.float32)
    with pytest.raises(ValueError, match=r"reshape to \[1, H, 1\]"):
        merge_attention_lse([o0], [l0], sinks=torch.zeros(4, dtype=torch.float32))
    with pytest.raises(ValueError, match="must have rank 3"):
        merge_attention_lse([o0], [l0], sinks=torch.zeros(2, 3, 8, dtype=torch.float32))
    with pytest.raises(ValueError, match="supported floating dtype"):
        merge_attention_lse([o0], [l0], sinks=torch.zeros(1, 4, 1, dtype=torch.int32))

    # 4) projected_attention validation (dtype, shape, autograd, out-aliasing).
    x = torch.randn(1, 8, 64, dtype=torch.float32)
    w = torch.randn(64, 64, dtype=torch.float32)
    with pytest.raises(ValueError, match="sinks must have shape"):
        projected_attention(
            x, w, w, w, w, head_dim=16, attention="sdpa", sinks=torch.zeros(1, 4, 8)
        )
    with pytest.raises(ValueError, match="sinks must use float16, bfloat16, float32"):
        projected_attention(
            torch.empty(1, 8, 128, device="meta", dtype=torch.bfloat16),
            torch.empty(128, 128, device="meta", dtype=torch.bfloat16),
            torch.empty(128, 128, device="meta", dtype=torch.bfloat16),
            torch.empty(128, 128, device="meta", dtype=torch.bfloat16),
            torch.empty(128, 128, device="meta", dtype=torch.bfloat16),
            head_dim=64,
            attention="piper",
            sinks=torch.empty(2, device="meta", dtype=torch.float64),
        )
    # Out-aliasing overlap with sinks must stay safe (no mid-op clobber) and match non-aliased out.
    buf = torch.randn(1, 8, 64, dtype=torch.float32)
    aliased_sinks = buf[0, 0, :4]
    expected_aliased = projected_attention(
        x, w, w, w, w, head_dim=16, attention="sdpa", sinks=aliased_sinks.clone()
    )
    actual_aliased = projected_attention(
        x, w, w, w, w, head_dim=16, attention="sdpa", sinks=aliased_sinks, out=buf
    )
    assert actual_aliased is buf
    torch.testing.assert_close(buf, expected_aliased, atol=1e-6, rtol=1e-6)


def test_reference_sinks_match_appended_zero_value_oracle() -> None:
    """Compare dense & sparse references against an appended zero-value softmax entry."""
    torch.manual_seed(101)
    q = torch.randn(2, 24, 4, 64, dtype=torch.float16) * 0.5
    k = torch.randn(2, 32, 2, 64, dtype=torch.float16) * 0.5
    v = torch.randn(2, 32, 2, 64, dtype=torch.float16) * 0.5
    scale = 64**-0.5

    # Normal + dominant + very negative + -inf sinks across heads.
    sinks_1d = torch.tensor([1.5, 25.0, -1000.0, -math.inf], dtype=torch.float32)
    ref_out, ref_lse = reference_piper_attention(
        q, k, v, scale, False, sinks=sinks_1d, return_lse=True
    )
    oracle_out, oracle_lse = _appended_zero_value_oracle(q, k, v, sinks_1d, scale=scale)
    torch.testing.assert_close(ref_out, oracle_out, atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(ref_lse, oracle_lse, atol=6e-2, rtol=6e-2)

    # -inf sink must match absent sink identically in reference_piper_attention.
    no_sink_out, no_sink_lse = reference_piper_attention(q, k, v, scale, False, return_lse=True)
    torch.testing.assert_close(ref_out[:, :, 3], no_sink_out[:, :, 3], atol=0.0, rtol=0.0)
    torch.testing.assert_close(ref_lse[:, :, 3], no_sink_lse[:, :, 3], atol=0.0, rtol=0.0)

    # Dominant sink (+1000) drives output to 0 and LSE to +1000 without overflow/NaN.
    dom_sinks = torch.full((4,), 1000.0, dtype=torch.float32)
    dom_out, dom_lse = reference_piper_attention(
        q, k, v, scale, False, sinks=dom_sinks, return_lse=True
    )
    assert torch.all(dom_out == 0.0)
    torch.testing.assert_close(dom_lse, torch.full_like(dom_lse, 1000.0), atol=1e-4, rtol=1e-4)

    # Empty visible rows: window_left=0, window_right=0 against short key_len=8 gives ZERO
    # visible keys for rows 8..23 (LSE_kv = -inf).
    k_short = k[:, :8].contiguous()
    v_short = v[:, :8].contiguous()
    sinks_edge = torch.tensor([-math.inf, float("nan"), float("inf"), 2.25], dtype=torch.float32)
    empty_out, empty_lse = reference_piper_attention(
        q,
        k_short,
        v_short,
        scale,
        False,
        window_left=0,
        window_right=0,
        sinks=sinks_edge,
        return_lse=True,
    )
    # Rows 8..23 have no visible keys -> output is 0.0 (except NaN/+inf heads) and LSE == sink.
    assert torch.all(empty_out[:, 8:, 3] == 0.0)
    torch.testing.assert_close(
        empty_lse[:, 8:, 3], torch.full((2, 16), 2.25, dtype=torch.float32), atol=0.0, rtol=0.0
    )
    assert torch.all(empty_out[:, 8:, 0] == 0.0)
    assert torch.isneginf(empty_lse[:, 8:, 0]).all()
    assert torch.isnan(empty_out[:, :, 1]).all()
    assert torch.isnan(empty_lse[:, :, 1]).all()
    assert torch.isnan(empty_out[:, :, 2]).all()
    assert torch.isnan(empty_lse[:, :, 2]).all()

    # Exact sparse reference parity vs appended zero-value oracle (full keep == dense).
    qs = torch.randn(1, 64, 4, 64, dtype=torch.bfloat16) * 0.5
    ks = torch.randn(1, 64, 2, 64, dtype=torch.bfloat16) * 0.5
    vs = torch.randn(1, 64, 2, 64, dtype=torch.bfloat16) * 0.5
    sp_ref = reference_sparse_piper_attention(
        qs, ks, vs, sparse_key_blocks=1, head_keep_ratios=(1.0, 1.0, 1.0, 1.0), sinks=sinks_1d
    )
    sp_oracle, _ = _appended_zero_value_oracle(qs, ks, vs, sinks_1d, scale=scale)
    torch.testing.assert_close(sp_ref, sp_oracle, atol=5e-2, rtol=5e-2)
    # Full exact sparse reference matches appended oracle closely.
    routes = PackedRoutes(
        indices=torch.zeros((1, 1, 4), dtype=torch.int32),
        head_keep_blocks=torch.ones(4, dtype=torch.int32),
        route_head_offsets=torch.arange(5, dtype=torch.int32),
    )
    exact_sp = reference_exact_sparse_attention(
        qs, ks, vs, routes, sparse_key_blocks=1, scale=scale, sinks=sinks_1d
    )
    torch.testing.assert_close(exact_sp, sp_oracle, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_REQUIRES_CUDA)])
@pytest.mark.parametrize("num_waves", [1, 2, 3, 10])
@pytest.mark.parametrize("broadcast_sinks", [False, True])
def test_merge_attention_lse_sinks_waves_and_broadcast(
    device: str, num_waves: int, broadcast_sinks: bool
) -> None:
    if device == "cpu" and num_waves == 3:
        pytest.skip("redundant on CPU")
    torch.manual_seed(300 + num_waves + int(broadcast_sinks))
    shape = (2, 4, 19, 64)
    outputs = [torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(num_waves)]
    lses = [torch.randn(shape[:-1], device=device, dtype=torch.float32) for _ in range(num_waves)]
    sinks = (
        torch.randn(1, 4, 1, device=device, dtype=torch.float32) * 3.0
        if broadcast_sinks
        else torch.randn(shape[:-1], device=device, dtype=torch.float16) * 3.0
    )
    actual_out, actual_lse = merge_attention_lse(outputs, lses, sinks=sinks)
    ref_out, ref_lse = _merge_oracle(outputs, lses, sinks=sinks)
    torch.testing.assert_close(actual_out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_lse, ref_lse, atol=2e-3, rtol=2e-3)


@_REQUIRES_CUDA
def test_merge_attention_lse_sinks_edge_cases_and_compile() -> None:
    # 1) All -inf waves + finite sink -> zero output and LSE == sink.
    out_nan = torch.full((1, 4, 2, 16), float("nan"), device="cuda", dtype=torch.float32)
    lse_neginf = torch.full((1, 4, 2), -math.inf, device="cuda", dtype=torch.float32)
    sinks = torch.tensor([1.25, -3.5, 50.0, -math.inf], device="cuda", dtype=torch.float32).view(
        1, 4, 1
    )
    m_out, m_lse = merge_attention_lse([out_nan, out_nan], [lse_neginf, lse_neginf], sinks=sinks)
    assert torch.all(m_out == 0.0)
    torch.testing.assert_close(m_lse[:, :3], sinks[:, :3].expand(1, 3, 2), atol=0.0, rtol=0.0)
    assert torch.isneginf(m_lse[:, 3]).all()

    # 2) One active wave + one -inf wave with NaN output + finite sink -> NaN does NOT poison.
    out_good = torch.ones((1, 4, 2, 16), device="cuda", dtype=torch.float32) * 2.0
    lse_good = torch.zeros((1, 4, 2), device="cuda", dtype=torch.float32)
    m_out2, m_lse2 = merge_attention_lse([out_good, out_nan], [lse_good, lse_neginf], sinks=sinks)
    ref_out2, ref_lse2 = _merge_oracle([out_good, out_nan], [lse_good, lse_neginf], sinks=sinks)
    torch.testing.assert_close(m_out2, ref_out2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(m_lse2, ref_lse2, atol=1e-5, rtol=1e-5)

    # 3) +inf / NaN sink -> NaN output & NaN LSE.
    bad_sinks = torch.tensor([float("nan"), float("inf"), 0.0, 0.0], device="cuda").view(1, 4, 1)
    b_out, b_lse = merge_attention_lse([out_good], [lse_good], sinks=bad_sinks)
    assert torch.isnan(b_out[:, :2]).all()
    assert torch.isnan(b_lse[:, :2]).all()
    assert torch.isfinite(b_out[:, 2:]).all()
    assert torch.isfinite(b_lse[:, 2:]).all()

    # 4) torch.compile(fullgraph=True, dynamic=True) emits a single Triton kernel launch.
    launches: list[str] = []

    def _fn(
        o0: torch.Tensor,
        o1: torch.Tensor,
        l0: torch.Tensor,
        l1: torch.Tensor,
        s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return merge_attention_lse([o0, o1], [l0, l1], sinks=s)

    compiled = torch.compile(_fn, fullgraph=True, dynamic=True)
    warm = (
        torch.randn(1, 4, 17, 64, device="cuda", dtype=torch.bfloat16),
        torch.randn(1, 4, 17, 64, device="cuda", dtype=torch.bfloat16),
        torch.randn(1, 4, 17, device="cuda", dtype=torch.float32),
        torch.randn(1, 4, 17, device="cuda", dtype=torch.float32),
        torch.randn(1, 4, 1, device="cuda", dtype=torch.float32),
    )
    _ = compiled(*warm)
    torch.cuda.synchronize()
    test_in = (
        torch.randn(2, 4, 33, 64, device="cuda", dtype=torch.bfloat16),
        torch.randn(2, 4, 33, 64, device="cuda", dtype=torch.bfloat16),
        torch.randn(2, 4, 33, device="cuda", dtype=torch.float32),
        torch.randn(2, 4, 33, device="cuda", dtype=torch.float32),
        torch.randn(1, 4, 1, device="cuda", dtype=torch.float32),
    )

    def _hook(metadata: object) -> None:
        data = metadata.get() if hasattr(metadata, "get") else metadata  # type: ignore[union-attr]
        if isinstance(data, dict) and "name" in data:
            launches.append(str(data["name"]))

    triton.knobs.runtime.launch_enter_hook.add(_hook)
    try:
        oc, lc = compiled(*test_in)
        torch.cuda.synchronize()
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(_hook)
    oe, le = _fn(*test_in)
    torch.testing.assert_close(oc, oe, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(lc, le, atol=1e-4, rtol=1e-4)
    assert len(launches) == 1
    assert "_merge_two_attention_waves_kernel" in launches[0]


def test_merge_attention_lse_sinks_gradcheck() -> None:
    torch.manual_seed(42)
    o0 = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    o1 = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    l0 = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    l1 = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    s = torch.randn(1, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d, sk: merge_attention_lse([a, b], [c, d], sinks=sk),
        (o0, o1, l0, l1, s),
        eps=1e-6,
        atol=1e-4,
    )


@pytest.mark.gpu
@_REQUIRES_NATIVE_PIPER
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("strided_sinks", [False, True])
@pytest.mark.parametrize("sink_dtype", [torch.float32, torch.bfloat16])
def test_gpu_piper_attention_sinks_parity(
    head_dim: int,
    dtype: torch.dtype,
    strided_sinks: bool,
    sink_dtype: torch.dtype,
) -> None:
    torch.manual_seed(500 + head_dim + (1 if dtype is torch.bfloat16 else 0))
    batch, hq, hkv, sq, sk = 2, 6, 2, 133, 197
    q = torch.randn(batch, sq, hq, head_dim, device="cuda", dtype=dtype) * 0.4
    k = torch.randn(batch, sk, hkv, head_dim, device="cuda", dtype=dtype) * 0.4
    v = torch.randn(batch, sk, hkv, head_dim, device="cuda", dtype=dtype) * 0.4
    scale = head_dim**-0.5

    vals = [0.5, 20.0, -4.0, -math.inf, 1000.0, 2.5]
    if strided_sinks:
        base = torch.tensor(
            [v_i for x in vals for v_i in (x, 0.0)],
            device="cuda",
            dtype=sink_dtype,
        )
        sinks = base[::2]
    else:
        sinks = torch.tensor(vals, device="cuda", dtype=sink_dtype)

    with torch.inference_mode():
        actual_out, actual_lse = piper_attention(q, k, v, scale=scale, sinks=sinks, return_lse=True)
        out_only = piper_attention(q, k, v, scale=scale, sinks=sinks, return_lse=False)
        ref_out, ref_lse = reference_piper_attention(
            q, k, v, scale, False, sinks=sinks, return_lse=True
        )
    torch.testing.assert_close(actual_out, out_only, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(actual_out, ref_out, atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(actual_lse, ref_lse, atol=3e-2, rtol=3e-2)
    # Dominant +1000 sink head must be exact zero output and finite ~1000 LSE.
    assert torch.all(actual_out[:, :, 4] == 0.0)
    assert torch.all(out_only[:, :, 4] == 0.0)
    torch.testing.assert_close(
        actual_lse[:, :, 4], torch.full_like(actual_lse[:, :, 4], 1000.0), atol=1e-2, rtol=1e-2
    )
    # -inf sink head must match absent-sink call closely.
    with torch.inference_mode():
        base_out, base_lse = piper_attention(q, k, v, scale=scale, return_lse=True)
    torch.testing.assert_close(actual_out[:, :, 3], base_out[:, :, 3], atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(actual_lse[:, :, 3], base_lse[:, :, 3], atol=1e-2, rtol=1e-2)


@pytest.mark.gpu
@_REQUIRES_NATIVE_PIPER
def test_gpu_piper_attention_sinks_causal_window_empty_split_and_compile() -> None:
    torch.manual_seed(601)
    q = torch.randn(1, 130, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    k = torch.randn(1, 130, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    v = torch.randn(1, 130, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    sinks = torch.tensor([1.0, 18.0, -math.inf, 3.25], device="cuda", dtype=torch.float32)

    # 1) Causal + sliding window parity.
    with torch.inference_mode():
        out_c, lse_c = piper_attention(
            q, k, v, is_causal=True, window_left=31, sinks=sinks, return_lse=True
        )
        ref_c, ref_lse_c = reference_piper_attention(
            q, k, v, 128**-0.5, True, window_left=31, sinks=sinks, return_lse=True
        )
    torch.testing.assert_close(out_c, ref_c, atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(lse_c, ref_lse_c, atol=3e-2, rtol=3e-2)

    # 2) Empty visible key rows (LSE_kv = -inf) -> output == 0.0 and LSE == sink.
    k_short = k[:, :32].contiguous()
    v_short = v[:, :32].contiguous()
    with torch.inference_mode():
        out_e, lse_e = piper_attention(
            q, k_short, v_short, window_left=0, window_right=0, sinks=sinks, return_lse=True
        )
    assert torch.all(out_e[:, 32:] == 0.0)
    torch.testing.assert_close(
        lse_e[:, 32:, 0], torch.full((1, 98), 1.0, device="cuda"), atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        lse_e[:, 32:, 3], torch.full((1, 98), 3.25, device="cuda"), atol=0.0, rtol=0.0
    )
    assert torch.isneginf(lse_e[:, 32:, 2]).all()

    # 3) Multi-source split merge: split K/V at a 1024-token chunk boundary so K/V centering
    #    matches exactly, run piper_attention without sinks on each half, merge once with sinks.
    k_long = torch.randn(1, 2048, 2, 64, device="cuda", dtype=torch.bfloat16) * 0.35
    v_long = torch.randn(1, 2048, 2, 64, device="cuda", dtype=torch.bfloat16) * 0.35
    q_long = torch.randn(1, 65, 4, 64, device="cuda", dtype=torch.bfloat16) * 0.35
    with torch.inference_mode():
        full_o, full_l = piper_attention(q_long, k_long, v_long, sinks=sinks, return_lse=True)
        o_a, l_a = piper_attention(q_long, k_long[:, :1024], v_long[:, :1024], return_lse=True)
        o_b, l_b = piper_attention(q_long, k_long[:, 1024:], v_long[:, 1024:], return_lse=True)
        merged_o, merged_l = merge_attention_lse([o_a, o_b], [l_a, l_b], sinks=sinks.view(1, 1, 4))
    torch.testing.assert_close(merged_o, full_o, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(merged_l, full_l, atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@_REQUIRES_NATIVE_PIPER
def test_gpu_piper_attention_sinks_compile_and_graph_replay() -> None:
    torch.manual_seed(602)
    q = torch.randn(1, 130, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    k = torch.randn(1, 130, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    v = torch.randn(1, 130, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    sinks = torch.tensor([1.0, 18.0, -math.inf, 3.25], device="cuda", dtype=torch.float32)

    # 1) torch.compile(fullgraph=True, dynamic=True) across varying sequence lengths.
    def _compiled_fn(
        qt: torch.Tensor, kt: torch.Tensor, vt: torch.Tensor, st: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return piper_attention(qt, kt, vt, is_causal=True, sinks=st, return_lse=True)

    compiled = torch.compile(_compiled_fn, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for seq_len in (65, 130):
            qt = q[:, :seq_len].contiguous()
            kt = k[:, :seq_len].contiguous()
            vt = v[:, :seq_len].contiguous()
            oc, lc = compiled(qt, kt, vt, sinks)
            oe, le = _compiled_fn(qt, kt, vt, sinks)
            torch.testing.assert_close(oc, oe, atol=1e-3, rtol=1e-3)
            torch.testing.assert_close(lc, le, atol=1e-3, rtol=1e-3)

    # CUDA/HIP Graph capture & replay verifying sink updates take effect without recapture.
    q_g = q[:, :64].contiguous()
    k_g = k[:, :64].contiguous()
    v_g = v[:, :64].contiguous()
    s_g = torch.zeros(4, device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        _ = piper_attention(q_g, k_g, v_g, sinks=s_g, return_lse=True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out, g_lse = piper_attention(q_g, k_g, v_g, sinks=s_g, return_lse=True)
        s_g.copy_(torch.tensor([20.0, -5.0, 2.0, -math.inf], device="cuda", dtype=torch.float32))
        graph.replay()
        torch.cuda.synchronize()
        exp_out, exp_lse = piper_attention(q_g, k_g, v_g, sinks=s_g, return_lse=True)
    torch.testing.assert_close(g_out, exp_out, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(g_lse, exp_lse, atol=1e-3, rtol=1e-3)


@pytest.mark.gpu
@_REQUIRES_NATIVE_SPARSE
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("sink_dtype", [torch.float32, torch.bfloat16])
def test_gpu_sparse_piper_attention_sinks_parity_and_compile(
    head_dim: int,
    sink_dtype: torch.dtype,
) -> None:
    torch.manual_seed(700 + head_dim)
    batch, seq, hq, hkv = 1, 193, 4, 2
    q = torch.randn(batch, seq, hq, head_dim, device="cuda", dtype=torch.bfloat16) * 0.4
    k = torch.randn(batch, seq, hkv, head_dim, device="cuda", dtype=torch.bfloat16) * 0.4
    v = torch.randn(batch, seq, hkv, head_dim, device="cuda", dtype=torch.bfloat16) * 0.4
    sp = SparsePiperAttention((0.5, 0.5, 1.0, 1.0), routing="minmax")

    sinks = torch.tensor(
        [1.5, 0.0, 25.0, 0.0, -math.inf, 0.0, 1000.0, 0.0],
        device="cuda",
        dtype=sink_dtype,
    )[::2]

    with torch.inference_mode():
        actual = sp(q, k, v, sparse_key_blocks=2, sparse_query_blocks=2, sinks=sinks)
        expected = reference_sparse_piper_attention(
            q,
            k,
            v,
            sparse_key_blocks=2,
            sparse_query_blocks=2,
            head_keep_ratios=sp.head_keep_ratios,
            routing=sp.routing,
            sinks=sinks,
        )
    torch.testing.assert_close(actual, expected, atol=4e-2, rtol=4e-2)
    assert torch.all(actual[:, :, 3] == 0.0)
    with torch.inference_mode():
        no_sink = sp(q, k, v, sparse_key_blocks=2, sparse_query_blocks=2)
    torch.testing.assert_close(actual[:, :, 2], no_sink[:, :, 2], atol=1e-2, rtol=1e-2)

    # Padded block_lengths + torch.compile(fullgraph=True, dynamic=True).
    q_pad = torch.randn(1, 192, 4, head_dim, device="cuda", dtype=torch.bfloat16) * 0.4
    k_pad = torch.randn(1, 192, 2, head_dim, device="cuda", dtype=torch.bfloat16) * 0.4
    v_pad = torch.randn(1, 192, 2, head_dim, device="cuda", dtype=torch.bfloat16) * 0.4
    block_lengths = torch.tensor([64, 48, 32], device="cuda", dtype=torch.int32)
    sinks_pad = torch.tensor([2.0, 12.0, -math.inf, 0.5], device="cuda", dtype=torch.float32)

    def _sp_fn(
        qt: torch.Tensor,
        kt: torch.Tensor,
        vt: torch.Tensor,
        bl: torch.Tensor,
        st: torch.Tensor,
    ) -> torch.Tensor:
        return sp(qt, kt, vt, sparse_key_blocks=2, block_lengths=bl, sinks=st)

    compiled = torch.compile(_sp_fn, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        out_c = compiled(q_pad, k_pad, v_pad, block_lengths, sinks_pad)
        out_r = reference_sparse_piper_attention(
            q_pad,
            k_pad,
            v_pad,
            sparse_key_blocks=2,
            block_lengths=block_lengths,
            head_keep_ratios=sp.head_keep_ratios,
            routing=sp.routing,
            sinks=sinks_pad,
        )
    # Compare only valid tokens in each K64 block.
    for blk, length in enumerate((64, 48, 32)):
        start = blk * 64
        torch.testing.assert_close(
            out_c[:, start : start + length],
            out_r[:, start : start + length],
            atol=4e-2,
            rtol=4e-2,
        )


def test_projected_attention_sdpa_sinks_cpu_and_gradcheck() -> None:
    """Verify projected_attention attention='sdpa' sinks parity, slicing, and autograd."""
    torch.manual_seed(801)
    batch, seq, d_model, head_dim = 1, 12, 64, 16
    hq, hkv = 4, 2
    x = torch.randn(batch, seq, d_model, dtype=torch.float64) * 0.3
    wq = torch.randn(hq * head_dim, d_model, dtype=torch.float64) * 0.3
    wk = torch.randn(hkv * head_dim, d_model, dtype=torch.float64) * 0.3
    wv = torch.randn(hkv * head_dim, d_model, dtype=torch.float64) * 0.3
    wo = torch.randn(d_model, hq * head_dim, dtype=torch.float64) * 0.3
    sinks = torch.tensor([1.0, 6.0, -math.inf, 2.5], dtype=torch.float64)
    out_full = projected_attention(
        x, wq, wk, wv, wo, head_dim=head_dim, attention="sdpa", is_causal=True, sinks=sinks
    )
    out_sliced = projected_attention(
        x,
        wq,
        wk,
        wv,
        wo,
        head_dim=head_dim,
        attention="sdpa",
        is_causal=True,
        head_slices=2,
        sinks=sinks,
    )
    torch.testing.assert_close(out_full, out_sliced, atol=1e-12, rtol=1e-12)
    q_bshd = (x @ wq.T).view(batch, seq, hq, head_dim)
    k_bshd = (x @ wk.T).view(batch, seq, hkv, head_dim)
    v_bshd = (x @ wv.T).view(batch, seq, hkv, head_dim)
    attn_ref, _ = _appended_zero_value_oracle(
        q_bshd, k_bshd, v_bshd, sinks, scale=head_dim**-0.5, is_causal=True
    )
    expected = attn_ref.reshape(batch, seq, hq * head_dim) @ wo.T
    torch.testing.assert_close(out_full, expected, atol=1e-12, rtol=1e-12)

    # Differentiable autograd w.r.t. input and sinks on attention="sdpa".
    x_g = (torch.randn(1, 6, 32, dtype=torch.float64) * 0.3).requires_grad_(True)
    wq_g = torch.randn(32, 32, dtype=torch.float64) * 0.3
    wk_g = torch.randn(16, 32, dtype=torch.float64) * 0.3
    wv_g = torch.randn(16, 32, dtype=torch.float64) * 0.3
    wo_g = torch.randn(32, 32, dtype=torch.float64) * 0.3
    s_g = torch.randn(4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda xt, st: projected_attention(
            xt, wq_g, wk_g, wv_g, wo_g, head_dim=8, attention="sdpa", sinks=st
        ),
        (x_g, s_g),
        eps=1e-6,
        atol=1e-4,
    )


@pytest.mark.gpu
@_REQUIRES_CONVROT_DENSE
@pytest.mark.parametrize("head_slices", [1, 2])
@pytest.mark.parametrize("strided_sinks", [False, True])
def test_gpu_projected_attention_convrot_int8_dense_sinks(
    head_slices: int,
    strided_sinks: bool,
) -> None:
    """Verify fused ConvRot INT8 dense projected_attention forwards sinks across chunks & slices."""
    torch.manual_seed(900 + head_slices * 10 + int(strided_sinks))
    batch, seq, head_dim, hq, hkv = 1, 260, 128, 4, 2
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
    sinks = (
        torch.tensor(
            [1.5, 0.0, 20.0, 0.0, -math.inf, 0.0, 3.0, 0.0], device="cuda", dtype=torch.float32
        )[::2]
        if strided_sinks
        else torch.tensor([1.5, 20.0, -math.inf, 3.0], device="cuda", dtype=torch.float32)
    )

    # Compare fused ConvRot INT8 dense fast path (chunk_rows=128, head_slices) against SDPA oracle.
    launches: list[str] = []

    def _hook(metadata: object) -> None:
        data = metadata.get() if hasattr(metadata, "get") else metadata  # type: ignore[union-attr]
        if isinstance(data, dict) and "name" in data:
            launches.append(str(data["name"]))

    with torch.inference_mode():
        triton.knobs.runtime.launch_enter_hook.add(_hook)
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
            )
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(_hook)
        assert any("piper" in name for name in launches)
        assert any("query" in name or "project" in name for name in launches)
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
        )
        # Also test fused in-place gated residual + torch.compile(fullgraph=True, dynamic=True).
        res_buf = x.clone()
        gate = torch.full((2, d_in), 0.5, device="cuda", dtype=torch.bfloat16)
        gate_idx = torch.zeros((batch * seq,), device="cuda", dtype=torch.int64)

        def _fused_res(xt: torch.Tensor, res: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
            return projected_attention(
                xt,
                wq,
                wk,
                wv,
                wo,
                head_dim=head_dim,
                q_norm_weight=q_norm,
                k_norm_weight=k_norm,
                cos=cos,
                sin=sin,
                residual=res,
                residual_gate=gate,
                residual_gate_indices=gate_idx,
                out=res,
                chunk_rows=128,
                head_slices=head_slices,
                sinks=st,
            )

        compiled = torch.compile(_fused_res, fullgraph=True, dynamic=True)
        out_res = compiled(x, res_buf, sinks)
    torch.testing.assert_close(fast_out, sdpa_ref, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(out_res, x + 0.5 * fast_out, atol=4e-2, rtol=4e-2)


@pytest.mark.gpu
@_REQUIRES_CONVROT_SPARSE
@pytest.mark.parametrize("head_slices", [1, 2])
@pytest.mark.parametrize("with_coarse", [False, True])
def test_gpu_projected_attention_convrot_int8_sparse_sinks(
    head_slices: int,
    with_coarse: bool,
) -> None:
    """Verify fused ConvRot INT8 sparse projected_attention forwards sinks before coarse."""
    torch.manual_seed(950 + head_slices * 10 + int(with_coarse))
    batch, seq, head_dim, heads = 1, 192, 128, 4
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
    # Include one dominant head (+1000) so coarse residual remains clearly visible!
    sinks = torch.tensor(
        [1000.0, 0.0, 2.5, 0.0, -math.inf, 0.0, -1.5, 0.0], device="cuda", dtype=torch.float32
    )[::2]
    cg_hp = (
        torch.randn(d_in, d_in, device="cuda", dtype=torch.bfloat16) * 0.1 if with_coarse else None
    )
    cg_w = ConvRotInt8Tensor.from_hp(cg_hp, group_size=64) if cg_hp is not None else None

    launches: list[str] = []

    def _hook(metadata: object) -> None:
        data = metadata.get() if hasattr(metadata, "get") else metadata  # type: ignore[union-attr]
        if isinstance(data, dict) and "name" in data:
            launches.append(str(data["name"]))

    with torch.inference_mode():
        triton.knobs.runtime.launch_enter_hook.add(_hook)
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
            )
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(_hook)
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
        )
    torch.testing.assert_close(fast_out, general_ref, atol=6e-2, rtol=6e-2)
