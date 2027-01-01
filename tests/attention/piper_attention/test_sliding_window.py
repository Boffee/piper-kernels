"""Public-API tests for sliding-window piper_attention and merge_attention_lse."""

import math

import pytest
import torch
from _accelerators import piper_attention_native_available
from _triton_inspection import capture_triton_launches

from piper_kernels.attention import merge_attention_lse, piper_attention

_REQUIRES_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
_REQUIRES_NATIVE_PIPER = pytest.mark.skipif(
    not piper_attention_native_available(),
    reason="requires native Piper Attention GPU (NVIDIA SM8x/SM12x or AMD RDNA4)",
)


def _explicit_dense_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq_q, q_heads, head_dim = query.shape
    _, seq_k, kv_heads, _ = key.shape
    group = q_heads // kv_heads
    q_fp32 = query.transpose(1, 2).to(torch.float32)
    k_fp32 = key.transpose(1, 2).repeat_interleave(group, dim=1).to(torch.float32)
    v_fp32 = value.transpose(1, 2).repeat_interleave(group, dim=1).to(torch.float32)
    eff_scale = (head_dim**-0.5) if scale is None else scale
    scores = torch.matmul(q_fp32, k_fp32.transpose(-1, -2)) * eff_scale

    q_pos = torch.arange(seq_q, device=query.device).unsqueeze(1)
    k_pos = torch.arange(seq_k, device=query.device).unsqueeze(0)
    mask = torch.ones((seq_q, seq_k), device=query.device, dtype=torch.bool)
    if window_left is not None:
        mask = mask & (k_pos >= q_pos - window_left)
    eff_right = 0 if is_causal else window_right
    if eff_right is not None:
        mask = mask & (k_pos <= q_pos + eff_right)
    mask_4d = mask.view(1, 1, seq_q, seq_k).expand(batch, q_heads, seq_q, seq_k)

    scores = scores.masked_fill(~mask_4d, float("-inf"))
    has_any = mask_4d.any(dim=-1, keepdim=True)
    row_max = scores.amax(dim=-1, keepdim=True)
    safe_max = torch.where(has_any, row_max, torch.zeros_like(row_max))
    exp_scores = torch.where(mask_4d, torch.exp(scores - safe_max), torch.zeros_like(scores))
    denom = exp_scores.sum(dim=-1, keepdim=True)
    probs = torch.where(has_any, exp_scores / denom, torch.zeros_like(exp_scores))
    out = torch.matmul(probs, v_fp32).to(query.dtype).transpose(1, 2).contiguous()
    lse = (
        torch.where(
            has_any.squeeze(-1),
            safe_max.squeeze(-1) + torch.log(denom.squeeze(-1)),
            torch.full(
                (batch, q_heads, seq_q), float("-inf"), device=query.device, dtype=torch.float32
            ),
        )
        .transpose(1, 2)
        .contiguous()
    )
    return out, lse


# --- Validation tests (CPU + GPU) ---


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"window_left": -1}, ValueError),
        ({"window_right": -2}, ValueError),
        ({"window_left": True}, TypeError),
        ({"window_right": False}, TypeError),
        ({"window_left": 1.5}, TypeError),
        ({"window_right": "10"}, TypeError),
    ],
)
def test_dense_piper_attention_rejects_invalid_window_args(
    kwargs: dict[str, object], exc_type: type[Exception]
) -> None:
    q = torch.randn(1, 16, 2, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 2, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(exc_type):
        piper_attention(q, k, v, **kwargs)  # type: ignore[arg-type]


@pytest.mark.gpu
@_REQUIRES_NATIVE_PIPER
def test_dense_piper_attention_causal_caps_positive_window_right() -> None:
    torch.manual_seed(77)
    q = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.bfloat16)
    out_capped, lse_capped = piper_attention(
        q, k, v, is_causal=True, window_left=4, window_right=8, return_lse=True
    )
    out_zero, lse_zero = piper_attention(
        q, k, v, is_causal=True, window_left=4, window_right=0, return_lse=True
    )
    torch.testing.assert_close(out_capped, out_zero, atol=0, rtol=0)
    torch.testing.assert_close(lse_capped, lse_zero, atol=0, rtol=0)


def test_dense_piper_attention_rejects_rectangular_causal_even_with_window_left() -> None:
    q = torch.randn(1, 16, 2, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 32, 2, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 32, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="equal query and key lengths"):
        piper_attention(q, k, v, is_causal=True, window_left=8)


# --- Dense piper_attention sliding window & return_lse ---


@pytest.mark.gpu
@_REQUIRES_NATIVE_PIPER
@pytest.mark.parametrize(
    ("dtype", "head_dim", "seq_q", "seq_k", "is_causal", "window_left", "window_right"),
    [
        (torch.bfloat16, 64, 1, 1, False, 0, 0),
        (torch.bfloat16, 64, 129, 129, True, 63, None),
        (torch.float16, 64, 193, 65, False, 16, 4),
        (torch.bfloat16, 128, 17, 1, False, 0, 0),
        (torch.bfloat16, 128, 129, 129, False, 63, 0),
        (torch.bfloat16, 128, 129, 129, False, None, 0),
        (torch.bfloat16, 128, 129, 129, False, 32, 16),
        (torch.float16, 128, 65, 193, False, 10, 20),
        (torch.bfloat16, 256, 129, 129, True, 63, None),
        (torch.bfloat16, 256, 129, 129, False, 32, 16),
        (torch.float16, 256, 193, 65, False, 16, 4),
        (torch.float16, 256, 17, 1, False, 0, 0),
    ],
)
def test_dense_sliding_window_and_lse_matches_reference(
    dtype: torch.dtype,
    head_dim: int,
    seq_q: int,
    seq_k: int,
    is_causal: bool,
    window_left: int | None,
    window_right: int | None,
) -> None:
    torch.manual_seed(42 + seq_q + seq_k + head_dim)
    batch, q_heads, kv_heads = 2, 6, 2
    q = torch.randn(batch, seq_q, q_heads, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(batch, seq_k, kv_heads, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(batch, seq_k, kv_heads, head_dim, device="cuda", dtype=dtype)

    out, lse = piper_attention(
        q,
        k,
        v,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        return_lse=True,
    )
    out_only = piper_attention(
        q,
        k,
        v,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
    )
    ref_out, ref_lse = _explicit_dense_reference(
        q,
        k,
        v,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
    )

    assert out.shape == q.shape
    assert lse.shape == (batch, seq_q, q_heads)
    assert lse.dtype is torch.float32
    torch.testing.assert_close(out, out_only, atol=5e-3, rtol=5e-3)

    empty_mask = torch.isneginf(ref_lse)
    if empty_mask.any():
        assert torch.all(out[empty_mask] == 0)
        assert torch.all(torch.isneginf(lse[empty_mask]))
    non_empty = ~empty_mask
    if non_empty.any():
        torch.testing.assert_close(out[non_empty], ref_out[non_empty], atol=0.05, rtol=0.05)
        torch.testing.assert_close(lse[non_empty], ref_lse[non_empty], atol=0.08, rtol=0.05)


@pytest.mark.gpu
@_REQUIRES_NATIVE_PIPER
@pytest.mark.parametrize("seq_len", [1023, 1024, 1025, 2049])
def test_dense_window_chunk_and_tile_boundaries_empty_first_tile_cuda(seq_len: int) -> None:
    torch.manual_seed(900 + seq_len)
    # Narrow backward window causes bottom queries (positions >= 1024) to skip early chunks/tiles,
    # and for causal window_left=63 skips the first tile on almost all rows.
    q = torch.randn(1, seq_len, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, seq_len, 2, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, seq_len, 2, 128, device="cuda", dtype=torch.bfloat16)

    out, lse = piper_attention(q, k, v, is_causal=True, window_left=127, return_lse=True)
    ref_out, ref_lse = _explicit_dense_reference(q, k, v, is_causal=True, window_left=127)
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    torch.testing.assert_close(out, ref_out, atol=0.05, rtol=0.05)
    torch.testing.assert_close(lse, ref_lse, atol=0.08, rtol=0.05)


@pytest.mark.gpu
@_REQUIRES_NATIVE_PIPER
def test_dense_bshd_strided_layout_with_window_and_lse() -> None:
    torch.manual_seed(177)
    q_bhsd = torch.randn(2, 6, 193, 128, device="cuda", dtype=torch.bfloat16)
    k_bhsd = torch.randn(2, 2, 193, 128, device="cuda", dtype=torch.bfloat16)
    v_bhsd = torch.randn(2, 2, 193, 128, device="cuda", dtype=torch.bfloat16)
    q = q_bhsd.transpose(1, 2)
    k = k_bhsd.transpose(1, 2)
    v = v_bhsd.transpose(1, 2)
    out, lse = piper_attention(q, k, v, window_left=64, window_right=32, return_lse=True)
    ref_out, ref_lse = _explicit_dense_reference(q, k, v, window_left=64, window_right=32)
    torch.testing.assert_close(out, ref_out, atol=0.05, rtol=0.05)
    torch.testing.assert_close(lse, ref_lse, atol=0.08, rtol=0.05)


@pytest.mark.gpu
@_REQUIRES_NATIVE_PIPER
def test_dense_left_none_right_zero_matches_is_causal() -> None:
    torch.manual_seed(314)
    q = torch.randn(2, 129, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 129, 2, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 129, 2, 128, device="cuda", dtype=torch.bfloat16)
    out_w, lse_w = piper_attention(q, k, v, is_causal=False, window_right=0, return_lse=True)
    out_c, lse_c = piper_attention(q, k, v, is_causal=True, return_lse=True)
    torch.testing.assert_close(out_w, out_c, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse_w, lse_c, atol=2e-2, rtol=2e-2)


@pytest.mark.gpu
@_REQUIRES_NATIVE_PIPER
def test_dense_torch_compile_window_and_lse_fullgraph_dynamic() -> None:
    torch.manual_seed(512)

    def _fn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return piper_attention(q, k, v, window_left=95, window_right=16, return_lse=True)

    compiled = torch.compile(_fn, fullgraph=True, dynamic=True)
    for seq_k in (65, 193):
        q = torch.randn(2, seq_k, 4, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(2, seq_k, 2, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(2, seq_k, 2, 128, device="cuda", dtype=torch.bfloat16)
        out_c, lse_c = compiled(q, k, v)
        out_e, lse_e = _fn(q, k, v)
        torch.testing.assert_close(out_c, out_e, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(lse_c, lse_e, atol=1e-3, rtol=1e-3)


# --- Fused merge_attention_lse ---


def _torch_merge_reference(
    outputs: list[torch.Tensor], lses: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    stacked_out = torch.stack([o.to(torch.float32) for o in outputs], dim=0)
    stacked_lse = torch.stack([s.to(torch.float32) for s in lses], dim=0).unsqueeze(-1)
    max_lse = stacked_lse.amax(dim=0, keepdim=True)
    safe_max = torch.where(torch.isneginf(max_lse), torch.zeros_like(max_lse), max_lse)
    weights = torch.exp(stacked_lse - safe_max)
    denom = weights.sum(dim=0)
    merged_out = torch.where(
        denom > 0,
        (weights * stacked_out).sum(dim=0) / denom,
        torch.zeros_like(stacked_out[0]),
    ).to(outputs[0].dtype)
    merged_lse = (safe_max.squeeze(0) + torch.log(denom)).squeeze(-1)
    return merged_out, merged_lse


@pytest.mark.parametrize(
    ("device", "num_waves", "head_dim"),
    [
        ("cpu", 1, 1),
        ("cpu", 2, 64),
        ("cpu", 10, 96),
        ("cpu", 2, 300),
        pytest.param("cuda", 1, 1, marks=[pytest.mark.gpu, _REQUIRES_CUDA]),
        pytest.param("cuda", 2, 3, marks=[pytest.mark.gpu, _REQUIRES_CUDA]),
        pytest.param("cuda", 3, 7, marks=[pytest.mark.gpu, _REQUIRES_CUDA]),
        pytest.param("cuda", 4, 64, marks=[pytest.mark.gpu, _REQUIRES_CUDA]),
        pytest.param("cuda", 8, 96, marks=[pytest.mark.gpu, _REQUIRES_CUDA]),
        pytest.param("cuda", 10, 128, marks=[pytest.mark.gpu, _REQUIRES_CUDA]),
        pytest.param("cuda", 4, 300, marks=[pytest.mark.gpu, _REQUIRES_CUDA]),
        pytest.param("cuda", 10, 1, marks=[pytest.mark.gpu, _REQUIRES_CUDA]),
    ],
)
def test_merge_attention_lse_waves_and_head_dims(
    device: str, num_waves: int, head_dim: int
) -> None:
    torch.manual_seed(700 + num_waves + head_dim)
    shape = (2, 4, 19, head_dim)
    outputs = [torch.randn(shape, device=device, dtype=torch.bfloat16) for _ in range(num_waves)]
    lses = [torch.randn(shape[:-1], device=device, dtype=torch.float32) for _ in range(num_waves)]
    actual_out, actual_lse = merge_attention_lse(outputs, lses)
    ref_out, ref_lse = _torch_merge_reference(outputs, lses)
    torch.testing.assert_close(actual_out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_lse, ref_lse, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
@_REQUIRES_CUDA
@pytest.mark.parametrize("shape", [(17,), (3, 33), (2, 5, 19, 65), (2, 3, 4, 5, 17)])
def test_merge_attention_lse_ranks_and_non_contiguous_strided_layouts(
    shape: tuple[int, ...],
) -> None:
    torch.manual_seed(len(shape) * 101)
    outputs: list[torch.Tensor] = []
    lses: list[torch.Tensor] = []
    for idx in range(3):
        # Alternate transposed and strided-last-dim views.
        base = torch.randn(*shape[:-1], shape[-1] * 2, device="cuda", dtype=torch.float16)
        out = (
            base[..., ::2]
            if idx % 2 == 1
            else torch.randn(shape, device="cuda", dtype=torch.float16)
        )
        lse_dtype = torch.float16 if idx == 1 else torch.float32
        lse_base = torch.randn(*shape[:-1], 2, device="cuda", dtype=lse_dtype)
        lse = lse_base[..., 0]
        outputs.append(out)
        lses.append(lse)
    actual_out, actual_lse = merge_attention_lse(outputs, lses)
    ref_out, ref_lse = _torch_merge_reference(outputs, lses)
    torch.testing.assert_close(actual_out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_lse, ref_lse, atol=2e-3, rtol=2e-3)


@pytest.mark.gpu
@_REQUIRES_CUDA
def test_merge_attention_lse_special_float_edge_cases() -> None:
    # 1) -inf LSE wave containing NaN in output must NOT poison active wave.
    out0 = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device="cuda", dtype=torch.float32)
    out1 = torch.full((1, 4), float("nan"), device="cuda", dtype=torch.float32)
    lse0 = torch.tensor([0.5], device="cuda", dtype=torch.float32)
    lse1 = torch.tensor([float("-inf")], device="cuda", dtype=torch.float32)
    m_out, m_lse = merge_attention_lse([out0, out1], [lse0, lse1])
    torch.testing.assert_close(m_out, out0, atol=0, rtol=0)
    torch.testing.assert_close(m_lse, lse0, atol=0, rtol=0)

    # 2) All -inf LSE -> zero output and -inf LSE.
    z_out, z_lse = merge_attention_lse([out1, out1], [lse1, lse1])
    assert torch.all(z_out == 0)
    assert math.isinf(float(z_lse.item()))
    assert float(z_lse.item()) < 0

    # 3) +inf LSE -> NaN output and NaN LSE (matching PyTorch reference).
    p_inf = torch.tensor([float("inf")], device="cuda", dtype=torch.float32)
    pinf_out, pinf_lse = merge_attention_lse([out0, out0], [p_inf, p_inf])
    assert torch.isnan(pinf_out).all()
    assert torch.isnan(pinf_lse).all()

    # 4) Near-overflow finite LSE (2.0e38) stays finite.
    huge = torch.tensor([2.0e38], device="cuda", dtype=torch.float32)
    h_out, h_lse = merge_attention_lse([out0, out0 * 3.0], [huge, huge])
    torch.testing.assert_close(h_out, out0 * 2.0, atol=1e-4, rtol=1e-4)
    assert torch.isfinite(h_lse).all()


def test_merge_attention_lse_fallbacks_float64_neg_and_autograd() -> None:
    o0 = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    o1 = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    l0 = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    l1 = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b, c, d: merge_attention_lse([a, b], [c, d])[0],
        (o0, o1, l0, l1),
        eps=1e-6,
        atol=1e-4,
    )
    if torch.cuda.is_available():
        base = torch.randn(2, 4, 16, device="cuda", dtype=torch.float32)
        neg_view = -base.detach()
        # Simulate negative stride / negated fallback vs ref.
        m_out, m_lse = merge_attention_lse([neg_view, base], [torch.zeros(2, 4, device="cuda")] * 2)
        ref_out, ref_lse = _torch_merge_reference(
            [neg_view, base], [torch.zeros(2, 4, device="cuda")] * 2
        )
        torch.testing.assert_close(m_out, ref_out, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(m_lse, ref_lse, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@_REQUIRES_CUDA
def test_merge_attention_lse_torch_compile_single_triton_launch() -> None:
    def _fn(
        o0: torch.Tensor,
        o1: torch.Tensor,
        o2: torch.Tensor,
        o3: torch.Tensor,
        l0: torch.Tensor,
        l1: torch.Tensor,
        l2: torch.Tensor,
        l3: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return merge_attention_lse([o0, o1, o2, o3], [l0, l1, l2, l3])

    compiled = torch.compile(_fn, fullgraph=True, dynamic=True)
    inputs_warm = [
        *[torch.randn(1, 2, 17, 64, device="cuda", dtype=torch.bfloat16) for _ in range(4)],
        *[torch.randn(1, 2, 17, device="cuda", dtype=torch.float32) for _ in range(4)],
    ]
    _ = compiled(*inputs_warm)
    torch.cuda.synchronize()

    inputs_test = [
        *[torch.randn(2, 4, 33, 64, device="cuda", dtype=torch.bfloat16) for _ in range(4)],
        *[torch.randn(2, 4, 33, device="cuda", dtype=torch.float32) for _ in range(4)],
    ]

    with capture_triton_launches() as launches:
        out_c, lse_c = compiled(*inputs_test)
        torch.cuda.synchronize()

    out_e, lse_e = _fn(*inputs_test)
    torch.testing.assert_close(out_c, out_e, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(lse_c, lse_e, atol=1e-4, rtol=1e-4)
    assert len(launches) == 1
    assert "lse_merge_waves_kernel" in launches[0]


# --- Compiled projection + windowed/LSE piper_attention safety ---


@pytest.mark.gpu
@_REQUIRES_NATIVE_PIPER
def test_piper_attention_compile_with_matmul_window_and_lse() -> None:
    torch.manual_seed(999)
    hidden = torch.randn(1, 65, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 65, 2, 64, device="cuda", dtype=torch.bfloat16)
    value = torch.randn(1, 65, 2, 64, device="cuda", dtype=torch.bfloat16)

    def _windowed_model(x: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        proj = torch.matmul(x, weight).view(1, 65, 4, 64)
        out, _lse = piper_attention(proj, k, v, is_causal=True, window_left=15, return_lse=True)
        return out

    compiled = torch.compile(_windowed_model, fullgraph=True)
    with torch.no_grad():
        actual = compiled(hidden, key, value)
        expected = _windowed_model(hidden, key, value)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.gpu
@_REQUIRES_NATIVE_PIPER
def test_large_int64_max_windows_do_not_overflow() -> None:
    device = "cuda"
    int64_max = (1 << 63) - 1
    torch.manual_seed(1234)
    q = torch.randn(1, 128, 4, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 128, 4, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 128, 4, 64, device=device, dtype=torch.bfloat16)

    out_w1000, lse_w1000 = piper_attention(q, k, v, window_right=1000, return_lse=True)
    for kw in (
        {"window_right": int64_max},
        {"window_left": int64_max},
        {"window_left": int64_max, "window_right": int64_max},
        {"window_right": 1 << 40},
    ):
        out, lse = piper_attention(q, k, v, **kw, return_lse=True)
        assert torch.isfinite(out).all()
        assert torch.isfinite(lse).all()
        torch.testing.assert_close(out, out_w1000, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse, lse_w1000, atol=2e-2, rtol=2e-2)
