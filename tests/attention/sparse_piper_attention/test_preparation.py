"""Shared preparation preserves quantization, routing, and padding semantics."""

import pytest
import torch
from _accelerators import rdna4_available, sparse_piper_native_available
from _compile_resources import REQUIRES_LINUX_HIP, compile_and_assert_zero_spills, hip_target
from _triton_inspection import capture_triton_launch_metadata, capture_triton_launches
from triton.compiler import ASTSource

from piper_kernels.attention import SparsePiperAttention
from piper_kernels.attention._kernels._grid import select_block_grid
from piper_kernels.attention._kernels.qk_quantization.int8.sage import triton as qk_quantization
from piper_kernels.attention._sparse_piper import (
    _launch,
    contracts,
)
from piper_kernels.attention._sparse_piper.kernels import sparse_piper_block_summary_kernel
from piper_kernels.attention._sparse_piper.reference import mean_pool_block_values


def test_select_block_grid_respects_strides_and_cuda_grid_y_limit():
    sequence_major = torch.empty((2, 128, 8, 64), device="meta").transpose(1, 2)
    head_major = torch.empty((2, 8, 128, 64), device="meta")
    single_head = torch.empty((2, 128, 1, 64), device="meta").transpose(1, 2)

    assert select_block_grid(sequence_major, 65_535) == ((8, 65_535, 2), 1)
    assert select_block_grid(sequence_major, 65_536) == ((65_536, 8, 2), 0)
    assert select_block_grid(head_major, 64) == ((64, 8, 2), 0)
    assert select_block_grid(single_head, 64) == ((64, 1, 2), 0)
    assert select_block_grid(sequence_major, 65_535, heads_per_program=2) == ((4, 65_535, 2), 1)
    assert select_block_grid(head_major, 64, heads_per_program=2) == ((64, 4, 2), 0)
    assert select_block_grid(single_head, 64, heads_per_program=2) == ((64, 1, 2), 0)


@pytest.fixture
def preparation():
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    return _launch


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("sparse_key_blocks", [1, None])
@pytest.mark.parametrize("head_major", [False, True])
def test_fused_preparation_matches_separate_passes(
    preparation, head_dim, dtype, padded, sparse_key_blocks, head_major
):
    # Cross a K64 tile boundary, with GQA and both sequence-major and head-major strides.
    rows = 17 * 64 if padded else 17 * 64 + 5
    storage = (rows + 63) // 64 * 64
    sparse_key_blocks = rows // 64 if sparse_key_blocks is None else sparse_key_blocks
    generator = torch.Generator(device="cuda").manual_seed(606)

    def make_operand(heads: int) -> torch.Tensor:
        if head_major:
            return torch.randn(2, heads, rows, head_dim, device="cuda", generator=generator).to(
                dtype
            )
        return (
            torch.randn(2, rows, heads, head_dim, device="cuda", generator=generator)
            .to(dtype)
            .transpose(1, 2)
        )

    query = make_operand(4)
    key = make_operand(2) + 5
    value = torch.randn_like(key)
    lengths = None
    masked_query, masked_key, masked_value = query, key, value
    if padded:
        lengths = torch.tensor(([64, 17, 1] * 6)[:17], device="cuda", dtype=torch.int32)
        valid = (torch.arange(64, device="cuda")[None, :] < lengths[:, None]).reshape(1, 1, rows, 1)
        # Invalid storage must never affect statistics, even with non-finite padding.
        query, key, value = (
            torch.where(valid, tensor, float("nan")) for tensor in (query, key, value)
        )
        masked_query, masked_key, masked_value = (
            torch.where(valid, tensor, 0) for tensor in (query, key, value)
        )
    expected_query, expected_query_scale = qk_quantization.prepare_query(
        masked_query,
        head_dim**-0.5,
        grouped=True,
        storage_query_length=storage,
    )
    expected_key, expected_key_scale, expected_key_center, expected_key_center_scale = (
        qk_quantization.prepare_tile_centered_key(
            masked_key,
            storage_key_length=storage,
            block_lengths=lengths,
        )
    )
    expected_summaries = _launch.sequence_block_summaries(
        masked_query,
        masked_key[:, :, : sparse_key_blocks * 64],
        contracts.MINMAX_ROUTING,
        lengths,
    )
    options = {
        "sparse_key_blocks": sparse_key_blocks,
        "combined_key": key,
        "combined_value": value,
        "block_lengths": lengths,
    }
    fused = preparation.prepare_sparse_piper_operands(
        query, head_dim**-0.5, emit_summaries=True, **options
    )
    separate = preparation.prepare_sparse_piper_operands(query, head_dim**-0.5, **options)
    for name, expected in (
        ("query", expected_query),
        ("key", expected_key),
        ("query_scale", expected_query_scale),
        ("key_scale", expected_key_scale),
        ("key_center", expected_key_center),
        ("key_center_scale", expected_key_center_scale),
    ):
        torch.testing.assert_close(getattr(fused, name), expected, atol=0, rtol=0, msg=name)
    for name in (
        "value",
        "value_mean",
        "value_scale_multiplier",
        "key_center",
        "key_center_scale",
    ):
        torch.testing.assert_close(
            getattr(fused, name), getattr(separate, name), atol=0, rtol=0, msg=name
        )
    for name, expected in zip(
        ("query_summary", "key_summary", "key_aux"), expected_summaries, strict=True
    ):
        torch.testing.assert_close(getattr(fused, name), expected, atol=0, rtol=0, msg=name)
    for summary in (fused.key_summary, fused.key_aux):
        assert summary.shape == (2, 2, sparse_key_blocks, head_dim)
        # A prefix view of a full-sequence allocation would retain the wasted storage.
        assert summary.untyped_storage().nbytes() == summary.numel() * summary.element_size()
    expected_v_mean = mean_pool_block_values(masked_value, lengths).to(torch.bfloat16)
    torch.testing.assert_close(fused.value_mean, expected_v_mean, atol=1e-2, rtol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("padded", [False, True])
def test_public_fused_preparation_runs_and_matches_graph(head_dim, padded):
    if not sparse_piper_native_available():
        pytest.skip("requires native sparse attention")

    rows = 2048 if padded else 2051
    query = torch.randn(1, rows, 4, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, rows, 2, head_dim, device="cuda", dtype=torch.bfloat16) + 4
    value = torch.randn_like(key)
    lengths = (
        torch.tensor([64, 17, 1, 64] * 8, device="cuda", dtype=torch.int32) if padded else None
    )
    # Mix per-head budgets and route a small prefix before a long dense suffix.
    attention = SparsePiperAttention((0.25, 0.5, 1.0, 0.25))
    options = {"sparse_key_blocks": 4, "block_lengths": lengths, "sparse_query_blocks": 16}

    with capture_triton_launches() as launched:
        fused = attention(query, key, value, **options)

    expected_query_kernel = (
        "piper_prepare_query_amd_kernel"
        if rdna4_available()
        else "sparse_piper_quantize_query_with_summary_kernel"
    )
    assert any(expected_query_kernel in name for name in launched), launched
    assert not any("sparse_piper_block_summary_kernel" in name for name in launched), launched
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        attention(query, key, value, **options)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = attention(query, key, value, **options)
    graph.replay()
    torch.testing.assert_close(captured, fused, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128])
def test_fused_qk_compilation_is_reused_across_sequence_shapes(preparation, head_dim):
    with capture_triton_launch_metadata() as records:
        for batch, heads, rows, sparse_key_blocks, head_major in (
            (1, 4, 1024, 16, False),
            (1, 6, 1024, 1, True),
            (1, 4, 1024, 3, False),
            (2, 8, 2048, 32, True),
            (1, 4, 4096, 5, False),
        ):
            if head_major:
                query = torch.zeros(
                    batch, heads, rows, head_dim, device="cuda", dtype=torch.bfloat16
                )
                key = torch.zeros(
                    batch, heads // 2, rows, head_dim, device="cuda", dtype=torch.bfloat16
                )
            else:
                query = torch.zeros(
                    batch, rows, heads, head_dim, device="cuda", dtype=torch.bfloat16
                ).transpose(1, 2)
                key = torch.zeros(
                    batch, rows, heads // 2, head_dim, device="cuda", dtype=torch.bfloat16
                ).transpose(1, 2)
            value = torch.zeros_like(key)
            prepared_ops = preparation.prepare_sparse_piper_operands(
                query,
                head_dim**-0.5,
                sparse_key_blocks=sparse_key_blocks,
                combined_key=key,
                combined_value=value,
                emit_summaries=True,
            )
            qk_quantization.prepare_query(
                query, head_dim**-0.5, grouped=True, storage_query_length=rows
            )
            qk_quantization.prepare_tile_centered_key(key, storage_key_length=rows)
            _launch.sequence_block_summaries(query, key, contracts.MINMAX_ROUTING)
            assert torch.count_nonzero(prepared_ops.query) == 0
            assert torch.count_nonzero(prepared_ops.key) == 0
            assert torch.count_nonzero(prepared_ops.key_center) == 0
            assert torch.isfinite(prepared_ops.query_scale).all()
            assert torch.isfinite(prepared_ops.key_scale).all()
            assert torch.isfinite(prepared_ops.key_center_scale).all()
            assert torch.count_nonzero(prepared_ops.query_summary) == 0
            assert torch.count_nonzero(prepared_ops.key_summary) == 0
            assert torch.count_nonzero(prepared_ops.key_aux) == 0
        torch.cuda.synchronize()

    for kernel_name in (
        "sparse_piper_quantize_query_with_summary_kernel",
        "sparse_piper_quantize_value_per_tile_kernel",
        "sage_quantize_query_per_warp_kernel",
    ):
        functions = [info["function"] for info in records if info.get("name") == kernel_name]
        assert len(functions) >= 5, (kernel_name, functions)
        assert len(set(functions)) == 1, (kernel_name, functions)
    for kernel_name in (
        "sage_quantize_key_tile_centered_per_block_kernel",
        "sparse_piper_block_summary_kernel",
    ):
        functions = [info["function"] for info in records if info.get("name") == kernel_name]
        assert len(functions) >= 5, (kernel_name, functions)
        assert 1 <= len(set(functions)) <= 2, (kernel_name, functions)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    ("query_summary", "mean_pool_summary"),
    [(True, False), (False, False), (True, True), (False, True)],
)
@pytest.mark.parametrize("padded", [False, True])
def test_block_summary_compiles_for_rdna4(head_dim, query_summary, mean_pool_summary, padded):
    kernel = sparse_piper_block_summary_kernel
    constants = {
        "block_rows": 64,
        "head_dim": head_dim,
        "query_summary": query_summary,
        "mean_pool_summary": mean_pool_summary,
        "mask_block_lengths": padded,
        "mask_ragged_tail": not padded,
    }
    signature = {name: "i32" for name in kernel.arg_names if name not in constants}
    signature.update(
        input_ptr="*bf16",
        output_primary_ptr="*fp32",
        output_aux_ptr="*fp32",
        block_lengths_ptr="*i32",
    )
    compile_and_assert_zero_spills(
        ASTSource(kernel, signature, constexprs=constants),
        hip_target("gfx1201"),
        {"num_warps": 4, "num_stages": 1},
    )
