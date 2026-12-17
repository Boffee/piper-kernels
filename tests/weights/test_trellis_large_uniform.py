"""Large (>2 GiB and >8.6 GiB) uniform 2-D ConvRotTrellisTensor embedding and slicing tests."""

from __future__ import annotations

import gc

import pytest
import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels.weights import ConvRotTrellisTensor, shard_quantized_weight

_LARGE_META: dict[str, object] = {
    "block_size": 256,
    "group_size": 64,
    "dtype": torch.bfloat16,
}


def _single_row_decode(
    row_bs: torch.Tensor,
    row_bscale: torch.Tensor,
    row_scale: torch.Tensor,
) -> torch.Tensor:
    single = ConvRotTrellisTensor.from_storage(
        {
            "bitstreams": row_bs.unsqueeze(0).contiguous(),
            "block_scales": row_bscale.unsqueeze(0).contiguous(),
            "scale": row_scale.unsqueeze(0).contiguous(),
        },
        _LARGE_META,
    )
    return single.dequantize().squeeze(0)


def _populate_test_rows(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_ids: list[int],
    *,
    seed: int,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    row_bytes = int(bitstreams.shape[1])
    blocks_per_row = int(block_scales.shape[1])
    expected_raw: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for row_id in row_ids:
        r_bs = torch.randint(0, 256, (row_bytes,), dtype=torch.uint8, generator=gen)
        r_bsc = torch.randint(1, 64, (blocks_per_row,), dtype=torch.uint8, generator=gen)
        r_sc = torch.rand((1,), dtype=torch.float32, generator=gen) * 0.04 + 0.005
        bitstreams[row_id].copy_(r_bs)
        block_scales[row_id].copy_(r_bsc)
        scale[row_id].copy_(r_sc)
        expected_raw[row_id] = (r_bs, r_bsc, r_sc)
    return expected_raw


def _decode_expected_rows(
    expected_raw: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    row_ids: list[int],
) -> torch.Tensor:
    return torch.stack([_single_row_decode(*expected_raw[r]) for r in row_ids], dim=0)


def _verify_large_uniform_gpu_embedding(
    rows: int,
    bpb: int,
    test_rows: list[int],
    *,
    min_vram_gib: int,
    require_gpu: bool,
    seed: int = 76602,
    expected_raw: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    expected_rows: torch.Tensor | None = None,
) -> None:
    """Verify multi-GiB uniform 2-D GPU ``F.embedding`` eager and compiled."""
    if not torch.cuda.is_available():
        return
    free_vram, _ = torch.cuda.mem_get_info()
    if free_vram < min_vram_gib * 1024**3:
        if require_gpu:
            pytest.skip(
                f"requires >= {min_vram_gib} GiB free VRAM, got {free_vram / 1024**3:.2f} GiB"
            )
        return

    bs_gpu = torch.empty((rows, bpb), dtype=torch.uint8, device="cuda")
    bsc_gpu = torch.empty((rows, 1), dtype=torch.uint8, device="cuda")
    sc_gpu = torch.empty((rows, 1), dtype=torch.float32, device="cuda")
    try:
        if expected_raw is None:
            expected_raw = _populate_test_rows(bs_gpu, bsc_gpu, sc_gpu, test_rows, seed=seed)
        else:
            for row_id, (r_bs, r_bsc, r_sc) in expected_raw.items():
                bs_gpu[row_id].copy_(r_bs, non_blocking=True)
                bsc_gpu[row_id].copy_(r_bsc, non_blocking=True)
                sc_gpu[row_id].copy_(r_sc, non_blocking=True)
        if expected_rows is None:
            expected_rows = _decode_expected_rows(expected_raw, test_rows)
        weight_gpu = ConvRotTrellisTensor.from_storage(
            {"bitstreams": bs_gpu, "block_scales": bsc_gpu, "scale": sc_gpu}, _LARGE_META
        )
        assert weight_gpu.row_offsets is None
        idx_gpu = torch.tensor([test_rows], dtype=torch.int64, device="cuda")
        expected_gpu = expected_rows.cuda()
        with torch.inference_mode():
            emb_eager = F.embedding(idx_gpu, weight_gpu)
            torch.testing.assert_close(emb_eager.squeeze(0), expected_gpu, rtol=0, atol=0)

            compiled_emb = torch.compile(F.embedding, fullgraph=True, dynamic=True)
            emb_compiled = compiled_emb(idx_gpu, weight_gpu)
            torch.testing.assert_close(emb_compiled.squeeze(0), expected_gpu, rtol=0, atol=0)
    finally:
        del bs_gpu, bsc_gpu, sc_gpu
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.usefixtures("large_device_memory")
def test_uniform_2d_above_2gib_embedding_slice_and_shard_cpu_and_gpu() -> None:
    """Verify uniform 2-D tables >2 GiB work without int32 overflow across CPU/GPU embedding."""
    # 35,000,000 * 64 = 2,240,000,000 bytes > 2^31 - 1 (2,147,483,647).
    rows = 35_000_000
    bpb = 64
    boundary_row = (1 << 31) // bpb  # 33,554,432 (exact 2 GiB byte boundary)
    test_rows = [0, 1, boundary_row - 1, boundary_row, boundary_row + 1, rows - 2, rows - 1]

    bs_cpu = torch.empty((rows, bpb), dtype=torch.uint8, device="cpu")
    bsc_cpu = torch.empty((rows, 1), dtype=torch.uint8, device="cpu")
    sc_cpu = torch.empty((rows, 1), dtype=torch.float32, device="cpu")
    try:
        expected_raw = _populate_test_rows(bs_cpu, bsc_cpu, sc_cpu, test_rows, seed=76601)
        weight_cpu = ConvRotTrellisTensor.from_storage(
            {"bitstreams": bs_cpu, "block_scales": bsc_cpu, "scale": sc_cpu}, _LARGE_META
        )
        assert weight_cpu.row_offsets is None
        assert weight_cpu.bitstreams.shape == (rows, bpb)
        weight_cpu.validate_cpu_slots({})

        expected_rows = _decode_expected_rows(expected_raw, test_rows)

        # Zero-I/O row_slice_plan and shard_quantized_weight across the 2 GiB byte boundary.
        slice_start = boundary_row - 1
        slice_end = boundary_row + 2
        plan = weight_cpu.row_slice_plan(slice_start, slice_end)
        assert "row_offsets" not in plan.slots
        sliced = ConvRotTrellisTensor.from_storage(
            {
                "bitstreams": bs_cpu[slice_start:slice_end],
                "block_scales": bsc_cpu[slice_start:slice_end],
                "scale": sc_cpu[slice_start:slice_end],
            },
            plan.metadata,
        )
        assert sliced.row_offsets is None
        torch.testing.assert_close(sliced.dequantize(), expected_rows[2:5], rtol=0, atol=0)

        sharded = shard_quantized_weight(weight_cpu, dim=0, start=slice_start, length=3)
        assert sharded.row_offsets is None
        torch.testing.assert_close(sharded.dequantize(), expected_rows[2:5], rtol=0, atol=0)

        # CPU F.embedding across front, 2 GiB boundary, and tail rows.
        idx_cpu = torch.tensor([test_rows], dtype=torch.int64, device="cpu")
        with torch.inference_mode():
            emb_cpu = F.embedding(idx_cpu, weight_cpu)
        torch.testing.assert_close(emb_cpu.squeeze(0), expected_rows, rtol=0, atol=0)
    finally:
        del bs_cpu, bsc_cpu, sc_cpu
        gc.collect()

    _verify_large_uniform_gpu_embedding(
        rows,
        bpb,
        test_rows,
        min_vram_gib=5,
        require_gpu=False,
        expected_raw=expected_raw,
        expected_rows=expected_rows,
    )


@pytest.mark.gpu
@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_uniform_2d_above_8_6gib_gpu_embedding_uint64_addressing() -> None:
    """Verify uniform 2-D GPU F.embedding >8.58 GiB (>2^31 uint32 words) stays bit-exact."""
    # 137,500,000 * 64 = 8,800,000,000 bytes > 4 * 2^31 (8,589,934,592) bytes.
    rows = 137_500_000
    bpb = 64
    u32_word_boundary = (1 << 33) // bpb  # 134,217,728 (exact 8 GiB = 2^31 uint32 words)
    test_rows = [
        0,
        (1 << 31) // bpb,
        u32_word_boundary - 1,
        u32_word_boundary,
        u32_word_boundary + 1,
        rows - 1,
    ]
    _verify_large_uniform_gpu_embedding(
        rows, bpb, test_rows, min_vram_gib=12, require_gpu=True, seed=76602
    )


@pytest.mark.gpu
@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_uniform_2d_above_8_6gib_gpu_linear_routes_to_64bit_decode() -> None:
    """Verify uniform 2-D GPU F.linear >8 GiB routes to 64-bit chunked decode bit-exactly."""
    from _triton_inspection import record_triton_launches  # noqa: PLC0415

    free_vram, _ = torch.cuda.mem_get_info()
    if free_vram < 12 * 1024**3:
        pytest.skip(f"requires >= 12 GiB free VRAM, got {free_vram / 1024**3:.2f} GiB")

    # 1,050,000 * 128 * 64 = 8,601,600,000 bytes > 2**33 (2**31 uint32 words).
    rows = 1_050_000
    bpr = 128
    bpb = 64
    u32_word_boundary = (1 << 33) // (bpr * bpb)  # 1,048,576
    test_rows = [0, 1, u32_word_boundary - 1, u32_word_boundary, u32_word_boundary + 1, rows - 1]

    bs_gpu = torch.empty((rows, bpr * bpb), dtype=torch.uint8, device="cuda")
    bsc_gpu = torch.empty((rows, bpr), dtype=torch.uint8, device="cuda")
    sc_gpu = torch.ones((rows, 1), dtype=torch.float32, device="cuda")
    try:
        expected_raw = _populate_test_rows(bs_gpu, bsc_gpu, sc_gpu, test_rows, seed=76603)
        weight_gpu = ConvRotTrellisTensor.from_storage(
            {"bitstreams": bs_gpu, "block_scales": bsc_gpu, "scale": sc_gpu}, _LARGE_META
        )
        assert weight_gpu.row_offsets is None
        x_gpu = torch.randn(1, bpr * 256, dtype=torch.bfloat16, device="cuda") * 0.1
        expected_cols = []
        with torch.inference_mode():
            for row_id in test_rows:
                r_bs, r_bsc, r_sc = expected_raw[row_id]
                single = ConvRotTrellisTensor.from_storage(
                    {
                        "bitstreams": r_bs.unsqueeze(0).cuda(),
                        "block_scales": r_bsc.unsqueeze(0).cuda(),
                        "scale": r_sc.unsqueeze(0).cuda(),
                    },
                    _LARGE_META,
                )
                expected_cols.append(F.linear(x_gpu, single).squeeze())
            expected_t = torch.stack(expected_cols)

            y_eager, launches = record_triton_launches(lambda: F.linear(x_gpu, weight_gpu))
            torch.testing.assert_close(y_eager[0, test_rows], expected_t, rtol=0, atol=0)
            assert any("trellis_decode_int8_kernel" in name for name in launches), launches

            compiled_lin = torch.compile(F.linear, fullgraph=True, dynamic=True)
            y_compiled = compiled_lin(x_gpu, weight_gpu)
            torch.testing.assert_close(y_compiled[0, test_rows], expected_t, rtol=0, atol=0)
    finally:
        del bs_gpu, bsc_gpu, sc_gpu
        gc.collect()
        torch.cuda.empty_cache()
