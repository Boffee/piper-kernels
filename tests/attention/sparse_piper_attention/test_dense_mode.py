"""Runtime parity, edge-case, and validation tests for Unified-K64 dense attention mode."""

from __future__ import annotations

import math

import pytest
import torch

from piper_kernels.attention import merge_attention_lse, piper_attention
from piper_kernels.attention._piper.contracts import (
    DenseLaunchInputs,
    PreparedQueryOperands,
)
from piper_kernels.attention._piper.dispatch import (
    launch_quantized_sparse_piper_attention,
    run_dense_k64_attention,
    select_attention_backend,
)

pytestmark = pytest.mark.gpu


def _fp32_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 attention + natural-log LSE reference supporting GQA, windows, and sinks."""
    batch, sq, hq, head_dim = query.shape
    sk = key.shape[1]
    hkv = key.shape[2]
    eff_scale = head_dim**-0.5 if scale is None else scale
    qf = query.transpose(1, 2).float()
    kf = key.transpose(1, 2).float().repeat_interleave(hq // hkv, dim=1)
    vf = value.transpose(1, 2).float().repeat_interleave(hq // hkv, dim=1)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * eff_scale

    eff_right = 0 if is_causal else window_right
    q_idx = torch.arange(sq, device=query.device)[:, None]
    k_idx = torch.arange(sk, device=query.device)[None, :]
    valid = torch.ones((sq, sk), dtype=torch.bool, device=query.device)
    if window_left is not None:
        valid = valid & (k_idx >= q_idx - window_left)
    if eff_right is not None:
        valid = valid & (k_idx <= q_idx + eff_right)
    scores = scores.masked_fill(~valid[None, None], -float("inf"))

    row_has_any = valid.any(dim=-1)
    lse_kv = torch.where(
        row_has_any[None, None],
        torch.logsumexp(scores, dim=-1),
        torch.full((batch, hq, sq), -float("inf"), device=query.device, dtype=torch.float32),
    )
    probs = torch.where(
        valid[None, None],
        torch.exp(scores - torch.where(row_has_any[None, None, :, None], lse_kv[..., None], 0.0)),
        0.0,
    )
    out = torch.matmul(probs, vf)
    if sinks is not None:
        sink = sinks.float()[None, :, None].expand_as(lse_kv)
        lse_total = torch.logaddexp(lse_kv, sink)
        kv_valid = torch.isfinite(lse_kv)
        scale_kv = torch.where(
            kv_valid,
            torch.exp(torch.where(kv_valid, lse_kv - lse_total, 0.0)),
            0.0,
        )
        out = out * scale_kv.unsqueeze(-1)
        lse_kv = lse_total
    return out.transpose(1, 2), lse_kv.transpose(1, 2)


def _assert_attention_close(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    max_mean_err: float = 0.015,
    min_cosine: float = 0.997,
) -> None:
    a = actual.float()
    r = reference.float()
    assert torch.isfinite(a).all()
    mean_err = (a - r).abs().mean().item()
    assert mean_err < max_mean_err, f"mean_err={mean_err:.6f} >= {max_mean_err}"
    r_norm = r.norm().item()
    if r_norm > 1e-3:
        cos = torch.nn.functional.cosine_similarity(a.reshape(-1), r.reshape(-1), dim=0).item()
        assert cos > min_cosine, f"cosine={cos:.6f} <= {min_cosine}"


def _assert_lse_close(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    max_abs_err: float = 0.08,
) -> None:
    assert actual.dtype is torch.float32
    assert torch.equal(torch.isneginf(actual), torch.isneginf(reference))
    finite = torch.isfinite(reference)
    if finite.any():
        err = (actual[finite] - reference[finite]).abs().max().item()
        assert err < max_abs_err, f"lse max_err={err:.6f} >= {max_abs_err}"


@pytest.mark.parametrize(
    ("head_dim", "dtype", "is_causal", "window_left", "window_right", "use_sink", "return_lse"),
    [
        pytest.param(64, torch.bfloat16, False, None, None, False, False, id="d64-bf16-none"),
        pytest.param(64, torch.float16, True, None, None, True, True, id="d64-fp16-causal-sink"),
        pytest.param(64, torch.bfloat16, False, 70, 30, True, True, id="d64-bf16-window-sink"),
        pytest.param(64, torch.float16, True, 96, None, True, True, id="d64-fp16-sliding-sink"),
        pytest.param(128, torch.bfloat16, True, None, None, False, False, id="d128-bf16-causal"),
        pytest.param(128, torch.float16, False, 70, None, False, True, id="d128-fp16-left"),
        pytest.param(128, torch.bfloat16, False, None, 35, True, True, id="d128-bf16-right-sink"),
        pytest.param(128, torch.float16, False, 0, 0, False, True, id="d128-fp16-diag"),
        pytest.param(256, torch.bfloat16, True, None, None, True, True, id="d256-bf16-causal-sink"),
        pytest.param(256, torch.float16, False, None, None, False, False, id="d256-fp16-none"),
        pytest.param(256, torch.bfloat16, False, 70, 30, True, True, id="d256-bf16-window-sink"),
        pytest.param(256, torch.float16, True, 96, None, True, True, id="d256-fp16-sliding-sink"),
    ],
)
def test_dense_k64_parity_vs_fp32_and_dense_piper(
    require_native_routing,
    head_dim,
    dtype,
    is_causal,
    window_left,
    window_right,
    use_sink,
    return_lse,
):
    torch.manual_seed(42 + head_dim)
    device = torch.device("cuda")
    q = torch.randn(2, 193, 6, head_dim, device=device, dtype=dtype)
    k = torch.randn(2, 193, 2, head_dim, device=device, dtype=dtype)
    v = torch.randn(2, 193, 2, head_dim, device=device, dtype=dtype)
    sinks = torch.randn(6, device=device, dtype=torch.float32) * 0.5 if use_sink else None

    ref_out, ref_lse = _fp32_attention_reference(
        q,
        k,
        v,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        sinks=sinks,
    )
    dense_res = piper_attention(
        q,
        k,
        v,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        sinks=sinks,
        return_lse=return_lse,
    )
    k64_res = run_dense_k64_attention(
        q,
        k,
        v,
        is_causal=is_causal,
        window_left=window_left,
        window_right=window_right,
        sinks=sinks,
        return_lse=return_lse,
    )
    if return_lse:
        k64_out, k64_lse = k64_res
        dense_out, dense_lse = dense_res
        _assert_attention_close(k64_out, ref_out)
        _assert_attention_close(k64_out, dense_out)
        _assert_lse_close(k64_lse, ref_lse)
        _assert_lse_close(k64_lse, dense_lse)
    else:
        assert isinstance(k64_res, torch.Tensor)
        assert isinstance(dense_res, torch.Tensor)
        _assert_attention_close(k64_res, ref_out)
        _assert_attention_close(k64_res, dense_res)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_dense_k64_multichunk_nonzero_first_tile_window(require_native_routing, head_dim):
    """Exercise multi-16-tile chunks where sliding-window first_tile > 0 is not 16-aligned."""
    torch.manual_seed(100 + head_dim)
    device = torch.device("cuda")
    # S=1153 (19 tiles); later CTAs start at first_tile in {1..15}, crossing chunk boundaries.
    q = torch.randn(1, 1153, 4, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 1153, 2, head_dim, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 1153, 2, head_dim, device=device, dtype=torch.bfloat16)
    sinks = torch.randn(4, device=device, dtype=torch.float32) * 0.4

    ref_out, ref_lse = _fp32_attention_reference(
        q, k, v, window_left=192, window_right=64, sinks=sinks
    )
    out, lse = run_dense_k64_attention(
        q, k, v, window_left=192, window_right=64, sinks=sinks, return_lse=True
    )
    _assert_attention_close(out, ref_out)
    _assert_lse_close(lse, ref_lse)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize(
    ("sq", "sk", "window_left", "window_right", "use_sink"),
    [
        pytest.param(1, 1, None, None, False, id="s1-s1"),
        pytest.param(17, 63, None, None, False, id="sq17-sk63"),
        pytest.param(63, 17, None, None, True, id="sq63-sk17-sink"),
        pytest.param(64, 64, None, None, False, id="s64-s64"),
        pytest.param(65, 65, None, None, False, id="s65-s65"),
        pytest.param(130, 37, 10, 5, False, id="empty-window-rows-nosink"),
        pytest.param(130, 37, 10, 5, True, id="empty-window-rows-sink"),
        pytest.param(19, 257, 20, 40, True, id="sq19-sk257-win"),
    ],
)
def test_dense_k64_unequal_short_and_empty_window(
    require_native_routing,
    head_dim,
    sq,
    sk,
    window_left,
    window_right,
    use_sink,
):
    torch.manual_seed(200 + head_dim + sq + sk)
    device = torch.device("cuda")
    # Odd head count (3) also exercises D=64 odd-head preparation masking.
    q = torch.randn(1, sq, 3, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, sk, 1, head_dim, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, sk, 1, head_dim, device=device, dtype=torch.bfloat16)
    sinks = torch.randn(3, device=device, dtype=torch.float32) * 0.5 if use_sink else None

    ref_out, ref_lse = _fp32_attention_reference(
        q, k, v, window_left=window_left, window_right=window_right, sinks=sinks
    )
    out, lse = run_dense_k64_attention(
        q, k, v, window_left=window_left, window_right=window_right, sinks=sinks, return_lse=True
    )
    _assert_attention_close(out, ref_out)
    _assert_lse_close(lse, ref_lse)
    if window_left == 10 and sk == 37:
        # Rows >= 47 have k_lo >= 37 = S_k -> completely empty visible key window.
        assert torch.all(out[:, 47:] == 0)
        if use_sink:
            assert sinks is not None
            assert torch.allclose(lse[:, 47:], sinks[None, None, :].expand_as(lse[:, 47:]))
        else:
            assert torch.all(torch.isneginf(lse[:, 47:]))


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("use_sink", [False, True])
def test_dense_k64_return_lse_merge_attention_lse_parity(
    require_native_routing, head_dim, use_sink
):
    """Splitting K/V and merging with merge_attention_lse matches full dense K64 attention."""
    torch.manual_seed(300 + head_dim)
    device = torch.device("cuda")
    q = torch.randn(1, 137, 4, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 211, 2, head_dim, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 211, 2, head_dim, device=device, dtype=torch.bfloat16)
    sinks = torch.randn(4, device=device, dtype=torch.float32) * 0.5 if use_sink else None

    full_out, full_lse = run_dense_k64_attention(q, k, v, sinks=sinks, return_lse=True)
    splits = [(0, 53), (53, 140), (140, 211)]
    partials = [
        run_dense_k64_attention(q, k[:, s:e], v[:, s:e], return_lse=True) for s, e in splits
    ]
    merged_out, merged_lse = merge_attention_lse(
        [p[0] for p in partials],
        [p[1] for p in partials],
        sinks=None if sinks is None else sinks[None, None, :],
    )
    _assert_attention_close(merged_out, full_out, max_mean_err=0.01)
    _assert_lse_close(merged_lse, full_lse, max_abs_err=0.05)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize(
    ("window_mode", "window_left", "window_right"),
    [
        pytest.param("causal", None, 0, id="causal"),
        pytest.param("windowed", 80, 40, id="windowed"),
    ],
)
def test_dense_k64_chunked_query_offsets(
    require_native_routing, head_dim, window_mode, window_left, window_right
):
    """Launching local Q chunks with query_block_offset and global_block_offset matches full run."""
    torch.manual_seed(400 + head_dim)
    device = torch.device("cuda")
    seq_len = 205
    q = torch.randn(1, seq_len, 4, head_dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, seq_len, 2, head_dim, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, seq_len, 2, head_dim, device=device, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(head_dim)
    backend = select_attention_backend(q)
    assert backend is not None

    full_out, full_lse = run_dense_k64_attention(
        q,
        k,
        v,
        scale=scale,
        is_causal=(window_mode == "causal"),
        window_left=window_left,
        window_right=window_right if window_mode == "windowed" else None,
        return_lse=True,
        backend=backend,
    )

    prepared = backend.prepare(
        q.transpose(1, 2),
        scale,
        sparse_key_blocks=0,
        combined_key=k.transpose(1, 2),
        combined_value=v.transpose(1, 2),
    ).as_dense(backend=backend)

    # Launch query blocks [1..3) via query_block_offset=1, query_block_count=2.
    out_off = torch.empty((1, 4, 128, head_dim), device=device, dtype=torch.bfloat16)
    lse_off = torch.empty((1, 4, 128), device=device, dtype=torch.float32)
    launch_quantized_sparse_piper_attention(
        prepared,
        out_off,
        query_block_offset=1,
        query_block_count=2,
        dense=DenseLaunchInputs(
            lse=lse_off,
            window_mode=window_mode,
            window_left=window_left,
            window_right=window_right,
        ),
    )
    assert torch.equal(out_off.transpose(1, 2), full_out[:, 64:192])
    assert torch.equal(lse_off.transpose(1, 2), full_lse[:, 64:192])

    # Launch standalone final chunk (global_block_offset=3, 13 logical rows).
    q_tail_ops = backend.prepare(
        q[:, 192:].transpose(1, 2),
        scale,
        sparse_key_blocks=0,
        combined_key=k.transpose(1, 2),
        combined_value=v.transpose(1, 2),
    )
    q_tail = PreparedQueryOperands(
        data=q_tail_ops.query,
        scale=q_tail_ops.query_scale,
        routes=None,
        global_block_offset=3,
        logical_sequence_length=seq_len - 192,
    )
    out_tail = torch.empty((1, 4, seq_len - 192, head_dim), device=device, dtype=torch.bfloat16)
    lse_tail = torch.empty((1, 4, seq_len - 192), device=device, dtype=torch.float32)
    backend.launch_attention(
        prepared.context,
        q_tail,
        out_tail,
        dense=DenseLaunchInputs(
            lse=lse_tail,
            window_mode=window_mode,
            window_left=window_left,
            window_right=window_right,
        ),
    )
    assert torch.equal(out_tail.transpose(1, 2), full_out[:, 192:])
    assert torch.equal(lse_tail.transpose(1, 2), full_lse[:, 192:])


def test_dense_k64_strided_buffers_and_fp32_output(require_native_routing):
    torch.manual_seed(500)
    device = torch.device("cuda")
    q = torch.randn(2, 131, 4, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(2, 131, 2, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(2, 131, 2, 128, device=device, dtype=torch.bfloat16)
    ref_out, ref_lse = run_dense_k64_attention(q, k, v, is_causal=True, return_lse=True)

    # Padded non-contiguous [B, S, H, D] output and [B, S, H] LSE views + FP32 output.
    out_buf = torch.empty((2, 140, 4, 128), device=device, dtype=torch.float32)[:, :131]
    lse_buf = torch.empty((2, 140, 4), device=device, dtype=torch.float32)[:, :131]
    out, lse = run_dense_k64_attention(
        q,
        k,
        v,
        is_causal=True,
        return_lse=True,
        output=out_buf,
        lse=lse_buf,
    )
    assert out is out_buf
    assert lse is lse_buf
    assert torch.allclose(out, ref_out.float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(lse, ref_lse)


def test_dense_k64_cuda_graph_capture_and_replay(require_native_routing):
    torch.manual_seed(600)
    device = torch.device("cuda")
    q = torch.randn(1, 130, 4, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 130, 2, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 130, 2, 128, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    lse = torch.empty((1, 130, 4), device=device, dtype=torch.float32)

    # Warmup outside graph capture.
    run_dense_k64_attention(
        q, k, v, window_left=64, window_right=16, return_lse=True, output=out, lse=lse
    )
    torch.cuda.synchronize()
    expected_out = out.clone()
    expected_lse = lse.clone()

    graph = torch.cuda.CUDAGraph()
    out.zero_()
    lse.zero_()
    with torch.cuda.graph(graph):
        run_dense_k64_attention(
            q, k, v, window_left=64, window_right=16, return_lse=True, output=out, lse=lse
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected_out)
    assert torch.equal(lse, expected_lse)


def test_dense_k64_validation_errors(require_native_routing):
    device = torch.device("cuda")
    q_cpu = torch.randn(1, 64, 4, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="supported CUDA or ROCm GPU"):
        run_dense_k64_attention(q_cpu, q_cpu, q_cpu)

    q = torch.randn(1, 64, 4, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 128, 4, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 128, 4, 64, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="equal query and key lengths"):
        run_dense_k64_attention(q, k, v, is_causal=True)
    with pytest.raises(ValueError, match="window_left must be a nonnegative"):
        run_dense_k64_attention(q, k, v, window_left=-1)
    with pytest.raises(ValueError, match="window_right must be a nonnegative"):
        run_dense_k64_attention(q, k, v, window_right=-2)

    bad_lse = torch.empty((1, 64, 4), device=device, dtype=torch.float16)
    with pytest.raises(ValueError, match="lse must match"):
        run_dense_k64_attention(q, q, q, return_lse=True, lse=bad_lse)

    overlap_lse = torch.empty((1, 1, 4), device=device, dtype=torch.float32).expand(1, 64, 4)
    with pytest.raises(ValueError, match="nonoverlapping"):
        run_dense_k64_attention(q, q, q, return_lse=True, lse=overlap_lse)

    overlap_out = torch.empty((1, 1, 4, 64), device=device, dtype=torch.bfloat16).expand(
        1, 64, 4, 64
    )
    with pytest.raises(ValueError, match="nonoverlapping"):
        run_dense_k64_attention(q, q, q, output=overlap_out)

    # Reject writable output and LSE views that alias the same storage before mutating either.
    shared_fp32 = torch.full((1, 64, 4, 64), 7.5, device=device, dtype=torch.float32)
    aliased_lse = shared_fp32[..., 0]
    with pytest.raises(ValueError, match="overlapping storage"):
        run_dense_k64_attention(q, q, q, return_lse=True, output=shared_fp32, lse=aliased_lse)
    assert torch.all(shared_fp32 == 7.5)

    shared_bf16 = torch.full((1, 64, 4, 64), 3.0, device=device, dtype=torch.bfloat16)
    aliased_bf16_lse = shared_bf16.view(torch.float32)[..., 0]
    with pytest.raises(ValueError, match="overlapping storage"):
        run_dense_k64_attention(q, q, q, return_lse=True, output=shared_bf16, lse=aliased_bf16_lse)
    assert torch.all(shared_bf16 == 3.0)

    # Disjoint slices from a single pre-allocated arena must still be allowed.
    arena = torch.empty(1 * 64 * 4 * (64 + 1), device=device, dtype=torch.float32)
    arena_out = arena[: 1 * 64 * 4 * 64].view(1, 64, 4, 64)
    arena_lse = arena[1 * 64 * 4 * 64 :].view(1, 64, 4)
    ref_out, ref_lse = run_dense_k64_attention(q, q, q, is_causal=True, return_lse=True)
    got_out, got_lse = run_dense_k64_attention(
        q, q, q, is_causal=True, return_lse=True, output=arena_out, lse=arena_lse
    )
    assert got_out is arena_out
    assert got_lse is arena_lse
    assert torch.allclose(got_out, ref_out.float(), atol=2e-2, rtol=2e-2)
    assert torch.equal(got_lse, ref_lse)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_dense_k64_windowed_masked_nan_key_block_does_not_poison_output(
    require_native_routing,
    head_dim: int,
) -> None:
    """Masked-out key tiles containing NaN must not poison paired_k128 safe_softmax."""
    device = torch.device("cuda")
    query = torch.ones((1, 256, 2, head_dim), device=device, dtype=torch.bfloat16)
    key = torch.ones_like(query)
    value = torch.ones_like(query)
    key[:, 128:192] = float("nan")

    with torch.no_grad():
        actual = piper_attention(query, key, value, window_left=0, window_right=100)

    # Rows 0..27 only see keys 0..127; tile 2 (128..191) is masked out despite CTA 0 visiting it.
    assert torch.isfinite(actual[:, :28]).all()
    torch.testing.assert_close(actual[:, :28], value[:, :28], atol=0.0, rtol=2.0**-7)
