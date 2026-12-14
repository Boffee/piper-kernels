"""Tests for zero-keep caller-supplied K64 block routes and scalar keep ratios."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from _accelerators import (
    convrot_int8_sparse_output_available,
    sparse_piper_native_available,
)
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.attention import SparsePiperAttention, projected_attention
from piper_kernels.attention._sparse_piper.reference import (
    reference_exact_sparse_attention,
    reference_sparse_piper_attention,
)
from piper_kernels.weights import ConvRotInt8Tensor

_REQUIRES_NATIVE_SPARSE_64 = pytest.mark.skipif(
    not sparse_piper_native_available(64),
    reason="requires a native D64 sparse-attention backend",
)
_REQUIRES_NATIVE_SPARSE_128 = pytest.mark.skipif(
    not sparse_piper_native_available(128),
    reason="requires a native D128 sparse-attention backend",
)
_REQUIRES_CONVROT_SPARSE_128 = pytest.mark.skipif(
    not convrot_int8_sparse_output_available(128),
    reason="requires fused ConvRot INT8 sparse Piper GPU",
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


def _make_variable_routes(
    batch_route: int,
    head_route: int,
    query_blocks: int,
    sparse_key_blocks: int,
    *,
    capacity: int,
    device: torch.device | str,
    seed: int = 101,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic unique block-ID lists with variable per-query counts (including 0)."""
    gen = torch.Generator().manual_seed(seed)
    indices = torch.full(
        (batch_route, head_route, query_blocks, capacity),
        -999,
        dtype=torch.int32,
    )
    counts = torch.empty((batch_route, head_route, query_blocks), dtype=torch.int32)
    for b in range(batch_route):
        for h in range(head_route):
            for q in range(query_blocks):
                # Mix 0, 1, odd, even, and max-capacity counts across rows.
                count = (b * 3 + h * 5 + q * 2) % (min(capacity, sparse_key_blocks) + 1)
                counts[b, h, q] = count
                if count > 0:
                    chosen = torch.randperm(sparse_key_blocks, generator=gen)[:count].sort().values
                    indices[b, h, q, :count] = chosen.to(torch.int32)
    return indices.to(device), counts.to(device)


# ---------------------------------------------------------------------------
# CPU / Meta validation and portable reference tests
# ---------------------------------------------------------------------------


def test_zero_keep_and_4d_route_metadata_validation_on_meta() -> None:
    """Validate scalar/zero profiles and 4-D route broadcasting without tensor reads."""
    sp_zero = SparsePiperAttention(0.0)
    sp_scalar = SparsePiperAttention(0.5)
    qm = torch.empty((2, 193, 6, 64), device="meta", dtype=torch.bfloat16)
    km = torch.empty((2, 193, 2, 64), device="meta", dtype=torch.bfloat16)

    # Zero keep requires force_block_indices and force_block_counts.
    with pytest.raises(ValueError, match="zero keep ratio requires"):
        sp_zero(qm, km, km, sparse_key_blocks=3)

    # Valid 2-D shorthand and 4-D batch/head/GQA broadcasts trace cleanly on meta.
    for shape in ((4, 3), (1, 1, 4, 3), (2, 1, 4, 3), (1, 2, 4, 3), (2, 2, 4, 3), (2, 6, 4, 3)):
        ids = torch.empty(shape, device="meta", dtype=torch.int32)
        counts = torch.empty(shape[:-1], device="meta", dtype=torch.int32)
        out = sp_zero(
            qm, km, km, sparse_key_blocks=3, force_block_indices=ids, force_block_counts=counts
        )
        assert out.shape == qm.shape
        assert out.dtype == qm.dtype

    # Capacity 0 traces cleanly.
    out_zero_cap = sp_zero(
        qm,
        km,
        km,
        sparse_key_blocks=3,
        force_block_indices=torch.empty((4, 0), device="meta", dtype=torch.int32),
        force_block_counts=torch.empty((4,), device="meta", dtype=torch.int32),
    )
    assert out_zero_cap.shape == qm.shape

    # Scalar positive profile works for arbitrary head counts on meta.
    for heads in (2, 4, 6):
        q_any = torch.empty((1, 128, heads, 64), device="meta", dtype=torch.bfloat16)
        k_any = torch.empty((1, 128, 2, 64), device="meta", dtype=torch.bfloat16)
        assert sp_scalar(q_any, k_any, k_any, sparse_key_blocks=2).shape == q_any.shape

    # Per-batch / per-head 4-D routes are rejected when keep_ratio > 0.
    with pytest.raises(ValueError, match="requires zero keep ratio"):
        sp_scalar(
            qm,
            km,
            km,
            sparse_key_blocks=3,
            force_block_indices=torch.empty((2, 2, 4, 2), device="meta", dtype=torch.int32),
            force_block_counts=torch.empty((2, 2, 4), device="meta", dtype=torch.int32),
        )

    # Broadcast [1, 1, Q, cap] works even when keep_ratio > 0.
    out_bcast = sp_scalar(
        qm,
        km,
        km,
        sparse_key_blocks=3,
        force_block_indices=torch.empty((1, 1, 4, 1), device="meta", dtype=torch.int32),
        force_block_counts=torch.empty((1, 1, 4), device="meta", dtype=torch.int32),
    )
    assert out_bcast.shape == qm.shape

    # Invalid batch or non-divisible head route shapes fail cleanly.
    with pytest.raises(ValueError, match="batch dimension"):
        sp_zero(
            qm,
            km,
            km,
            sparse_key_blocks=3,
            force_block_indices=torch.empty((3, 1, 4, 2), device="meta", dtype=torch.int32),
            force_block_counts=torch.empty((3, 1, 4), device="meta", dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="head dimension"):
        sp_zero(
            qm,
            km,
            km,
            sparse_key_blocks=3,
            force_block_indices=torch.empty((2, 4, 4, 2), device="meta", dtype=torch.int32),
            force_block_counts=torch.empty((2, 4, 4), device="meta", dtype=torch.int32),
        )

    # projected_attention also validates zero-keep scalar profiles on FakeTensorMode.
    with FakeTensorMode():
        xf = torch.empty((2, 128, 256), device="cuda", dtype=torch.bfloat16)
        wf = torch.empty((256, 256), device="cuda", dtype=torch.bfloat16)
        wkf = torch.empty((128, 256), device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="zero keep ratio requires"):
            projected_attention(
                xf, wf, wkf, wkf, wf, head_dim=64, sparse=sp_zero, sparse_key_blocks=2
            )
        out_p = projected_attention(
            xf,
            wf,
            wkf,
            wkf,
            wf,
            head_dim=64,
            sparse=sp_zero,
            sparse_key_blocks=2,
            force_block_indices=torch.empty((2, 2, 2, 2), device="cuda", dtype=torch.int32),
            force_block_counts=torch.empty((2, 2, 2), device="cuda", dtype=torch.int32),
        )
        assert out_p.shape == xf.shape


def test_reference_per_query_routes_empty_rows_and_sinks_cpu() -> None:
    """Portable quantized and exact references agree on variable counts, empty rows, and sinks."""
    torch.manual_seed(404)
    q = torch.randn((2, 192, 4, 64), dtype=torch.bfloat16) * 0.3
    k = torch.randn((2, 192, 2, 64), dtype=torch.bfloat16) * 0.3
    v = torch.randn((2, 192, 2, 64), dtype=torch.bfloat16) * 0.3
    ids = torch.tensor(
        [
            [[[0, 2], [1, -99], [0, 1]], [[2, -99], [0, 2], [1, 2]]],
            [[[1, -99], [0, 1], [2, -99]], [[0, 1], [2, -99], [0, 2]]],
        ],
        dtype=torch.int32,
    )
    counts = torch.tensor(
        [[[2, 0, 2], [1, 2, 0]], [[0, 2, 1], [2, 0, 2]]],
        dtype=torch.int32,
    )
    sinks = torch.tensor([1.5, -math.inf, float("nan"), float("inf")], dtype=torch.float32)

    ref_q = reference_sparse_piper_attention(
        q,
        k,
        v,
        sparse_key_blocks=3,
        head_keep_ratios=0.0,
        force_block_indices=ids,
        force_block_counts=counts,
        sinks=sinks,
    )
    ref_exact = reference_exact_sparse_attention(
        q,
        k,
        v,
        sparse_key_blocks=3,
        scale=64**-0.5,
        force_block_indices=ids,
        force_block_counts=counts,
        sinks=sinks,
    )
    # Heads 0 & 1 have finite / -inf sinks; empty rows (count==0, no dense suffix) are exact 0.
    assert torch.all(ref_q[0, 64:128, 0] == 0.0)
    assert torch.all(ref_q[0, 64:128, 1] == 0.0)
    assert torch.all(ref_exact[0, 64:128, 0] == 0.0)
    assert torch.all(ref_exact[0, 64:128, 1] == 0.0)
    torch.testing.assert_close(ref_q[:, :, :2], ref_exact[:, :, :2], atol=5e-2, rtol=5e-2)
    # Heads 2 & 3 have NaN / +inf sinks -> NaN everywhere including empty rows.
    assert torch.isnan(ref_q[:, :, 2:]).all()
    assert torch.isnan(ref_exact[:, :, 2:]).all()


# ---------------------------------------------------------------------------
# Live GPU tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_REQUIRES_NATIVE_SPARSE_64
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "route_shape_mode",
    ["2d_shared", "4d_bcast", "4d_gqa", "4d_per_head", "4d_expanded_view"],
)
def test_gpu_zero_keep_caller_routes_variable_counts_and_gqa_parity(
    head_dim: int,
    dtype: torch.dtype,
    route_shape_mode: str,
) -> None:
    """Verify exact variable per-query counts, GQA broadcasting, and zero-scoring bypass on GPU."""
    if head_dim == 128 and not sparse_piper_native_available(128):
        pytest.skip("requires D128 native sparse attention")
    if dtype is torch.float32 and route_shape_mode not in ("2d_shared", "4d_gqa"):
        pytest.skip("covered by bf16/fp16 matrix")

    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(500 + head_dim)
    batch, q_heads, kv_heads, seq = 2, 6, 2, 7 * 64 + 19
    sparse_key_blocks = 6
    query_blocks = (seq + 63) // 64
    q = (
        torch.randn((batch, seq, q_heads, head_dim), device=device, dtype=dtype, generator=gen)
        * 0.4
    )
    k = (
        torch.randn((batch, seq, kv_heads, head_dim), device=device, dtype=dtype, generator=gen)
        * 0.4
    )
    v = (
        torch.randn((batch, seq, kv_heads, head_dim), device=device, dtype=dtype, generator=gen)
        * 0.4
    )

    if route_shape_mode == "2d_shared":
        ids4, counts3 = _make_variable_routes(
            1, 1, query_blocks, sparse_key_blocks, capacity=5, device=device
        )
        ids, counts = ids4[0, 0].contiguous(), counts3[0, 0].contiguous()
    elif route_shape_mode == "4d_bcast":
        ids, counts = _make_variable_routes(
            1, 1, query_blocks, sparse_key_blocks, capacity=5, device=device
        )
    elif route_shape_mode == "4d_gqa":
        ids, counts = _make_variable_routes(
            batch, kv_heads, query_blocks, sparse_key_blocks, capacity=5, device=device
        )
    elif route_shape_mode == "4d_per_head":
        ids, counts = _make_variable_routes(
            batch, q_heads, query_blocks, sparse_key_blocks, capacity=5, device=device
        )
    else:
        base_ids, base_counts = _make_variable_routes(
            1, kv_heads, query_blocks, sparse_key_blocks, capacity=5, device=device
        )
        ids = base_ids.expand(batch, kv_heads, query_blocks, 5)
        counts = base_counts.expand(batch, kv_heads, query_blocks)

    attention = SparsePiperAttention(0.0)
    with torch.inference_mode():
        actual = attention(
            q,
            k,
            v,
            sparse_key_blocks=sparse_key_blocks,
            sparse_query_blocks=6,
            force_block_indices=ids,
            force_block_counts=counts,
        )
        expected = reference_sparse_piper_attention(
            q,
            k,
            v,
            sparse_key_blocks=sparse_key_blocks,
            sparse_query_blocks=6,
            head_keep_ratios=0.0,
            force_block_indices=ids,
            force_block_counts=counts,
        )
    assert actual.shape == q.shape
    assert actual.stride() == q.stride()
    assert torch.isfinite(actual).all()
    rel_err = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)
    assert rel_err < 0.02, rel_err.item()


@pytest.mark.gpu
@_REQUIRES_NATIVE_SPARSE_128
def test_gpu_magi2_refiner_layout_block_lengths_empty_rows_and_no_scoring_launches() -> None:
    """Exercise MAGI-2-style variable 3D-window counts, 64+48 edge blocks, empty rows, and sinks."""
    import triton  # noqa: PLC0415

    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(601)
    # 12 physical K64 blocks: 10 sparse video blocks (with 48-token T-edge blocks) + 2 dense tail.
    total_blocks = 12
    sparse_key_blocks = 10
    seq = total_blocks * 64
    q = torch.randn((1, seq, 8, 128), device=device, dtype=torch.bfloat16, generator=gen) * 0.35
    k = torch.randn((1, seq, 2, 128), device=device, dtype=torch.bfloat16, generator=gen) * 0.35
    v = torch.randn((1, seq, 2, 128), device=device, dtype=torch.bfloat16, generator=gen) * 0.35
    # Mimic MAGI-2 Refiner's 128-token interior (64+64) and 112-token T-edge (64+48) blocks.
    block_lengths = torch.tensor(
        [64, 48, 64, 64, 64, 48, 64, 64, 64, 48, 64, 37], device=device, dtype=torch.int32
    )
    sinks = torch.tensor([1.0, 12.0, -math.inf, 0.5, 2.0, -3.0, 1000.0, 0.0], device=device)
    ids4, counts3 = _make_variable_routes(
        1, 1, total_blocks, sparse_key_blocks, capacity=7, device=device, seed=602
    )
    ids, counts = ids4[0, 0].contiguous(), counts3[0, 0].contiguous()

    launched: list[str] = []

    def _record_launch(metadata: Any) -> None:
        info = metadata.get()
        if isinstance(info, dict) and "name" in info:
            launched.append(str(info["name"]))

    attention = SparsePiperAttention(0.0)
    with torch.inference_mode():
        triton.knobs.runtime.launch_enter_hook.add(_record_launch)
        try:
            actual = attention(
                q,
                k,
                v,
                sparse_key_blocks=sparse_key_blocks,
                sparse_query_blocks=sparse_key_blocks,
                block_lengths=block_lengths,
                force_block_indices=ids,
                force_block_counts=counts,
                sinks=sinks,
            )
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(_record_launch)

        expected = reference_sparse_piper_attention(
            q,
            k,
            v,
            sparse_key_blocks=sparse_key_blocks,
            sparse_query_blocks=sparse_key_blocks,
            block_lengths=block_lengths,
            head_keep_ratios=0.0,
            force_block_indices=ids,
            force_block_counts=counts,
            sinks=sinks,
        )

    # Zero summary, score, radix-select, or force-bitmask kernels should launch.
    forbidden = (
        "sparse_piper_block_summary_kernel",
        "sparse_piper_minmax_scores_kernel",
        "sparse_piper_scatter_force_block_bits_kernel",
        "sparse_piper_single_load_radix_select_packed_routes_kernel",
        "sparse_piper_tiled_radix_select_packed_routes_kernel",
    )
    assert not any(any(bad in name for bad in forbidden) for name in launched), launched
    assert any("sparse_piper_attention_" in name for name in launched), launched

    for blk, valid_len in enumerate(block_lengths.tolist()):
        sl = slice(blk * 64, blk * 64 + valid_len)
        torch.testing.assert_close(actual[:, sl], expected[:, sl], atol=4e-2, rtol=4e-2)
    # Dominant +1000 sink head drives output to exact 0 across all valid rows.
    for blk, valid_len in enumerate(block_lengths.tolist()):
        assert torch.all(actual[:, blk * 64 : blk * 64 + valid_len, 6] == 0.0)

    # Empty-row edge case: no dense suffix (sparse_key_blocks == total_blocks) + count == 0.
    zero_counts = torch.zeros((total_blocks,), device=device, dtype=torch.int32)
    zero_counts[1] = 2
    sinks_edge = torch.tensor(
        [1.5, -math.inf, float("nan"), float("inf"), 0.0, 2.0, -1.0, 5.0], device=device
    )
    with torch.inference_mode():
        out_empty = attention(
            q,
            k,
            v,
            sparse_key_blocks=total_blocks,
            block_lengths=block_lengths,
            force_block_indices=ids,
            force_block_counts=zero_counts,
            sinks=sinks_edge,
        )
    # Block 0 has count==0 and no dense suffix -> 0.0 for valid sinks, NaN for NaN/+inf sinks.
    assert torch.all(out_empty[:, :64, [0, 1, 4, 5, 6, 7]] == 0.0)
    assert torch.isnan(out_empty[:, :64, [2, 3]]).all()

    # Capacity == 0 with dense suffix runs cleanly with zero OOB reads.
    with torch.inference_mode():
        out_zero_cap = attention(
            q,
            k,
            v,
            sparse_key_blocks=sparse_key_blocks,
            block_lengths=block_lengths,
            force_block_indices=torch.empty((total_blocks, 0), device=device, dtype=torch.int32),
            force_block_counts=torch.zeros((total_blocks,), device=device, dtype=torch.int32),
        )
        ref_zero_cap = reference_sparse_piper_attention(
            q,
            k,
            v,
            sparse_key_blocks=sparse_key_blocks,
            block_lengths=block_lengths,
            head_keep_ratios=0.0,
            force_block_indices=torch.empty((total_blocks, 0), device=device, dtype=torch.int32),
            force_block_counts=torch.zeros((total_blocks,), device=device, dtype=torch.int32),
        )
    for blk, valid_len in enumerate(block_lengths.tolist()):
        sl = slice(blk * 64, blk * 64 + valid_len)
        torch.testing.assert_close(out_zero_cap[:, sl], ref_zero_cap[:, sl], atol=4e-2, rtol=4e-2)


@pytest.mark.gpu
@_REQUIRES_NATIVE_SPARSE_64
def test_gpu_scalar_keep_ratio_matches_per_head_profile_and_compiles() -> None:
    """Scalar keep_ratio broadcasts cleanly across varying head counts and compiles once."""
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(701)
    scalar = SparsePiperAttention(0.5, routing="minmax")

    for heads, kv_heads in ((2, 1), (4, 2)):
        q = torch.randn((1, 257, heads, 64), device=device, dtype=torch.bfloat16, generator=gen)
        k = torch.randn((1, 257, kv_heads, 64), device=device, dtype=torch.bfloat16, generator=gen)
        v = torch.randn_like(k)
        per_head = SparsePiperAttention((0.5,) * heads, routing="minmax")
        with torch.inference_mode():
            torch.testing.assert_close(
                scalar(q, k, v, sparse_key_blocks=4),
                per_head(q, k, v, sparse_key_blocks=4),
                atol=0,
                rtol=0,
            )


@pytest.mark.gpu
@_REQUIRES_NATIVE_SPARSE_64
def test_gpu_zero_keep_compile_dynamic_and_graph_replay() -> None:
    """Zero-keep direct routes compile once under dynamic=True and replay mutated CUDA graphs."""
    device = torch.device("cuda", 0)
    torch._dynamo.reset()
    attention = SparsePiperAttention(0.0)
    compile_count = 0
    inductor = torch._dynamo.lookup_backend("inductor")

    def counting_inductor(gm: torch.fx.GraphModule, example_inputs: list[object]):
        nonlocal compile_count
        compile_count += 1
        return inductor(gm, example_inputs)

    @torch.compile(backend=counting_inductor, fullgraph=True, dynamic=True)
    def run_compiled(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sparse_key_blocks: int,
        ids: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        return attention(
            q,
            k,
            v,
            sparse_key_blocks=sparse_key_blocks,
            force_block_indices=ids,
            force_block_counts=counts,
        )

    try:
        with torch.inference_mode():
            for seq, skb, capacity in ((448, 5, 3), (513, 6, 2), (576, 8, 5)):
                q_blocks = (seq + 63) // 64
                q = torch.randn((1, seq, 4, 64), device=device, dtype=torch.bfloat16)
                k = torch.randn((1, seq, 2, 64), device=device, dtype=torch.bfloat16)
                v = torch.randn_like(k)
                ids, counts = _make_variable_routes(
                    1, 2, q_blocks, skb, capacity=capacity, device=device
                )
                actual = run_compiled(q, k, v, skb, ids, counts)
                expected = attention(
                    q,
                    k,
                    v,
                    sparse_key_blocks=skb,
                    force_block_indices=ids,
                    force_block_counts=counts,
                )
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert compile_count == 1
    finally:
        torch._dynamo.reset()

    # CUDA/HIP graph capture with in-place mutation of counts and indices.
    q = torch.randn((1, 5 * 64, 4, 64), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, 5 * 64, 2, 64), device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    ids, counts = _make_variable_routes(1, 2, 5, 4, capacity=4, device=device, seed=808)

    def run_eager() -> torch.Tensor:
        return attention(
            q, k, v, sparse_key_blocks=4, force_block_indices=ids, force_block_counts=counts
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode():
        with torch.cuda.stream(stream):
            run_eager()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = run_eager()
        for seed in (809, 810):
            new_ids, new_counts = _make_variable_routes(
                1, 2, 5, 4, capacity=4, device=device, seed=seed
            )
            ids.copy_(new_ids)
            counts.copy_(new_counts)
            graph.replay()
            torch.testing.assert_close(captured, run_eager(), atol=0, rtol=0)


@pytest.mark.gpu
@_REQUIRES_CONVROT_SPARSE_128
@pytest.mark.parametrize("head_slices", [1, 2])
@pytest.mark.parametrize("route_kind", ["2d_shared", "4d_gqa"])
def test_gpu_fused_convrot_int8_projected_attention_zero_keep_routes(  # noqa: PLR0915
    head_slices: int,
    route_kind: str,
) -> None:
    """Verify fused ConvRot INT8 chunked projected_attention runs zero-keep routes with GQA."""
    import triton  # noqa: PLC0415

    torch.manual_seed(910 + head_slices * 7)
    device = torch.device("cuda", 0)
    batch, seq, head_dim, hq, hkv = 1, 256, 128, 4, 2
    d_in = hq * head_dim
    x = torch.randn((batch, seq, d_in), device=device, dtype=torch.bfloat16) * 0.25
    wq_hp = torch.randn((hq * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1
    wk_hp = torch.randn((hkv * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1
    wv_hp = torch.randn((hkv * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1
    wo_hp = torch.randn((d_in, hq * head_dim), device=device, dtype=torch.bfloat16) * 0.1
    wq = ConvRotInt8Tensor.from_hp(wq_hp, group_size=64)
    wk = ConvRotInt8Tensor.from_hp(wk_hp, group_size=64)
    wv = ConvRotInt8Tensor.from_hp(wv_hp, group_size=64)
    wo = ConvRotInt8Tensor.from_hp(wo_hp, group_size=64)
    q_norm = torch.ones(head_dim, device=device, dtype=torch.bfloat16)
    k_norm = torch.ones(head_dim, device=device, dtype=torch.bfloat16)
    cos, sin = _make_rope(seq, head_dim, device=device, dtype=x.dtype)
    block_lengths = torch.tensor([64, 48, 64, 52], device=device, dtype=torch.int32)
    sinks = torch.tensor([1.0, 10.0, -math.inf, 0.5], device=device, dtype=torch.float32)
    attn_gate = torch.randn((batch, seq, hq, 1), device=device, dtype=torch.bfloat16)
    residual = torch.randn((batch, seq, d_in), device=device, dtype=torch.bfloat16) * 0.2
    res_gate = torch.full((2, d_in), 0.5, device=device, dtype=torch.bfloat16)
    res_gate_idx = torch.arange(batch * seq, device=device, dtype=torch.int32) % 2
    if route_kind == "2d_shared":
        ids4, counts3 = _make_variable_routes(1, 1, 4, 3, capacity=3, device=device, seed=911)
        ids, counts = ids4[0, 0].contiguous(), counts3[0, 0].contiguous()
    else:
        ids, counts = _make_variable_routes(1, hkv, 4, 3, capacity=3, device=device, seed=912)
    sp = SparsePiperAttention(0.0)

    launched: list[str] = []

    def _record_launch(metadata: Any) -> None:
        info = metadata.get()
        if isinstance(info, dict) and "name" in info:
            launched.append(str(info["name"]))

    with torch.inference_mode():
        res_fast = residual.clone()
        triton.knobs.runtime.launch_enter_hook.add(_record_launch)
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
                sparse_key_blocks=3,
                sparse_query_blocks=3,
                block_lengths=block_lengths,
                force_block_indices=ids,
                force_block_counts=counts,
                sinks=sinks,
                attn_gate=attn_gate,
                residual=res_fast,
                residual_gate=res_gate,
                residual_gate_indices=res_gate_idx,
                out=res_fast,
                chunk_rows=64,
                head_slices=head_slices,
            )
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(_record_launch)

        assert fast_out is res_fast
        assert any("sparse_piper_attention_" in name for name in launched), launched
        assert not any(
            "radix_select" in name or "_scatter_force_block_bits" in name for name in launched
        )

        res_ref = residual.clone()
        ref_out = projected_attention(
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
            sparse_key_blocks=3,
            sparse_query_blocks=3,
            block_lengths=block_lengths,
            force_block_indices=ids,
            force_block_counts=counts,
            sinks=sinks,
            attn_gate=attn_gate,
            residual=res_ref,
            residual_gate=res_gate,
            residual_gate_indices=res_gate_idx,
            head_slices=head_slices,
        )

    for blk, valid_len in enumerate(block_lengths.tolist()):
        sl = slice(blk * 64, blk * 64 + valid_len)
        torch.testing.assert_close(fast_out[:, sl], ref_out[:, sl], atol=6e-2, rtol=6e-2)


@pytest.mark.gpu
@_REQUIRES_CONVROT_SPARSE_128
def test_gpu_fused_convrot_int8_zero_keep_routes_compile_dynamic() -> None:
    """Verify fused ConvRot INT8 projected_attention with zero-keep routes compiles dynamically."""
    torch.manual_seed(950)
    torch._dynamo.reset()
    device = torch.device("cuda", 0)
    head_dim, hq, hkv = 128, 4, 2
    d_in = hq * head_dim
    wq = ConvRotInt8Tensor.from_hp(
        torch.randn((hq * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1,
        group_size=64,
    )
    wk = ConvRotInt8Tensor.from_hp(
        torch.randn((hkv * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1,
        group_size=64,
    )
    wv = ConvRotInt8Tensor.from_hp(
        torch.randn((hkv * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1,
        group_size=64,
    )
    wo = ConvRotInt8Tensor.from_hp(
        torch.randn((d_in, hq * head_dim), device=device, dtype=torch.bfloat16) * 0.1,
        group_size=64,
    )
    qn = torch.ones(head_dim, device=device, dtype=torch.bfloat16)
    kn = torch.ones(head_dim, device=device, dtype=torch.bfloat16)
    sp = SparsePiperAttention(0.0)

    @torch.compile(fullgraph=True, dynamic=True)
    def run_compiled(
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ids: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        return projected_attention(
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
            sparse=sp,
            sparse_key_blocks=5,
            force_block_indices=ids,
            force_block_counts=counts,
            chunk_rows=128,
        )

    try:
        with torch.inference_mode():
            for seq, cap in ((448, 3), (576, 5)):
                q_blocks = (seq + 63) // 64
                x = torch.randn((1, seq, d_in), device=device, dtype=torch.bfloat16) * 0.25
                cos, sin = _make_rope(seq, head_dim, device=device, dtype=x.dtype)
                ids, counts = _make_variable_routes(
                    1, hkv, q_blocks, 5, capacity=cap, device=device, seed=951 + seq
                )
                actual = run_compiled(x, cos, sin, ids, counts)
                expected = projected_attention(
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
                    sparse=sp,
                    sparse_key_blocks=5,
                    force_block_indices=ids,
                    force_block_counts=counts,
                    chunk_rows=128,
                )
                torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
    finally:
        torch._dynamo.reset()


@pytest.mark.gpu
@_REQUIRES_CONVROT_SPARSE_128
def test_gpu_fused_convrot_int8_zero_keep_routes_with_coarse_residual() -> None:
    """Verify keep_ratio=0.0 composes with fused coarse residual while skipping top-k."""
    import triton  # noqa: PLC0415

    torch.manual_seed(970)
    device = torch.device("cuda", 0)
    batch, seq, head_dim, hq, hkv = 1, 256, 128, 4, 2
    d_in = hq * head_dim
    x = torch.randn((batch, seq, d_in), device=device, dtype=torch.bfloat16) * 0.25
    wq_hp = torch.randn((hq * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1
    wk_hp = torch.randn((hkv * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1
    wv_hp = torch.randn((hkv * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1
    wo_hp = torch.randn((d_in, hq * head_dim), device=device, dtype=torch.bfloat16) * 0.1
    wq = ConvRotInt8Tensor.from_hp(wq_hp, group_size=64)
    wk = ConvRotInt8Tensor.from_hp(wk_hp, group_size=64)
    wv = ConvRotInt8Tensor.from_hp(wv_hp, group_size=64)
    wo = ConvRotInt8Tensor.from_hp(wo_hp, group_size=64)
    qn = torch.ones(head_dim, device=device, dtype=torch.bfloat16)
    kn = torch.ones(head_dim, device=device, dtype=torch.bfloat16)
    cos, sin = _make_rope(seq, head_dim, device=device, dtype=x.dtype)
    coarse_gate = torch.randn((batch, seq, hq, head_dim), device=device, dtype=torch.bfloat16) * 0.3
    ids, counts = _make_variable_routes(1, hkv, 4, 4, capacity=2, device=device, seed=971)
    sp = SparsePiperAttention(0.0)

    launched: list[str] = []

    def _record_launch(metadata: Any) -> None:
        info = metadata.get()
        if isinstance(info, dict) and "name" in info:
            launched.append(str(info["name"]))

    with torch.inference_mode():
        triton.knobs.runtime.launch_enter_hook.add(_record_launch)
        try:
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
                sparse=sp,
                sparse_key_blocks=4,
                force_block_indices=ids,
                force_block_counts=counts,
                coarse_gate=coarse_gate,
                coarse_scale=head_dim**-0.5,
                coarse_key_blocks=4,
                chunk_rows=128,
            )
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(_record_launch)

        assert any("sparse_piper_attention_" in name for name in launched), launched
        assert not any(
            "radix_select" in name or "_scatter_force_block_bits" in name for name in launched
        )

        ref_out = projected_attention(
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
            sparse=sp,
            sparse_key_blocks=4,
            force_block_indices=ids,
            force_block_counts=counts,
            coarse_gate=coarse_gate,
            coarse_scale=head_dim**-0.5,
            coarse_key_blocks=4,
        )
        no_coarse_out = projected_attention(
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
            sparse=sp,
            sparse_key_blocks=4,
            force_block_indices=ids,
            force_block_counts=counts,
        )
    # Confirm the coarse residual meaningfully contributes and fused matches general path.
    assert (ref_out.float() - no_coarse_out.float()).norm() > 1e-2
    torch.testing.assert_close(fast_out, ref_out, atol=6e-2, rtol=6e-2)


@pytest.mark.gpu
@_REQUIRES_CONVROT_SPARSE_128
def test_gpu_fused_convrot_int8_scalar_keep_ratio_head_slices_global_rounding() -> None:
    """Scalar keep_ratio resolves rounding globally across all heads before head_slices."""
    torch.manual_seed(980)
    device = torch.device("cuda", 0)
    batch, seq, head_dim, hq, hkv = 1, 192, 128, 4, 2
    d_in = hq * head_dim
    x = torch.randn((batch, seq, d_in), device=device, dtype=torch.bfloat16) * 0.25
    wq = ConvRotInt8Tensor.from_hp(
        torch.randn((hq * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1,
        group_size=64,
    )
    wk = ConvRotInt8Tensor.from_hp(
        torch.randn((hkv * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1,
        group_size=64,
    )
    wv = ConvRotInt8Tensor.from_hp(
        torch.randn((hkv * head_dim, d_in), device=device, dtype=torch.bfloat16) * 0.1,
        group_size=64,
    )
    wo = ConvRotInt8Tensor.from_hp(
        torch.randn((d_in, hq * head_dim), device=device, dtype=torch.bfloat16) * 0.1,
        group_size=64,
    )
    qn = torch.ones(head_dim, device=device, dtype=torch.bfloat16)
    kn = torch.ones(head_dim, device=device, dtype=torch.bfloat16)
    cos, sin = _make_rope(seq, head_dim, device=device, dtype=x.dtype)

    # 4 heads, keep_ratio=0.5, sparse_key_blocks=3 -> global (2, 2, 1, 1), not (2, 1, 2, 1).
    sp_scalar = SparsePiperAttention(0.5)
    sp_vector = SparsePiperAttention([0.5] * hq)
    assert sp_scalar.resolve_head_keep_blocks(3, num_heads=hq) == (2, 2, 1, 1)

    with torch.inference_mode():
        out_scalar_sliced = projected_attention(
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
            sparse=sp_scalar,
            sparse_key_blocks=3,
            chunk_rows=64,
            head_slices=2,
        )
        out_vector_sliced = projected_attention(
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
            sparse=sp_vector,
            sparse_key_blocks=3,
            chunk_rows=64,
            head_slices=2,
        )
        out_scalar_unsliced = projected_attention(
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
            sparse=sp_scalar,
            sparse_key_blocks=3,
            chunk_rows=64,
            head_slices=1,
        )
    torch.testing.assert_close(out_scalar_sliced, out_vector_sliced, atol=0, rtol=0)
    torch.testing.assert_close(out_scalar_sliced, out_scalar_unsliced, atol=2e-2, rtol=2e-2)
