"""Embedding lookup, mmap, compile, and memory tests for ``ConvRotTrellisTensor``."""

from __future__ import annotations

import mmap
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from _oracles import profile_allocations
from torch._dynamo.testing import CompileCounterWithBackend
from torch.nn import functional as F  # noqa: N812

from piper_kernels.weights import ConvRotTrellisTensor

from ._helpers import gpu_mark, make_weight, variable_row_widths

_EMBEDDING_DEVICES = [
    "cpu",
    pytest.param("cuda", marks=[pytest.mark.gpu, gpu_mark]),
]


def _tensor_raw_bytes(tensor: torch.Tensor) -> bytes:
    """Serialize contiguous CPU tensor bytes without requiring NumPy."""
    contig = tensor.detach().cpu().contiguous()
    byte_offset = contig.storage_offset() * contig.element_size()
    nbytes = contig.numel() * contig.element_size()
    return bytes(contig.untyped_storage()[byte_offset : byte_offset + nbytes])


def _repeat_trellis_table(base_table: ConvRotTrellisTensor, reps: int) -> ConvRotTrellisTensor:
    """Repeat a small packed Trellis table ``reps`` times into contiguous storage."""
    bitstreams = base_table.bitstreams.repeat(reps)
    base_diffs = base_table.row_offsets[1:] - base_table.row_offsets[:-1]
    row_offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.int32, device=base_table.device),
            torch.cumsum(base_diffs.repeat(reps), dim=0, dtype=torch.int32),
        )
    )
    return ConvRotTrellisTensor.from_quantized(
        bitstreams,
        base_table.block_scales.repeat(reps, 1),
        base_table.scale.repeat(reps, 1),
        row_offsets,
        block_size=base_table.block_size,
        group_size=base_table.group_size,
        logical_dtype=base_table.dtype,
    )


def _gpu_peak_memory_delta(fn: Callable[[], torch.Tensor]) -> int:
    """Measure peak CUDA/ROCm device memory delta for a single inference call."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    with torch.inference_mode():
        _ = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


@pytest.mark.parametrize("device", _EMBEDDING_DEVICES)
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "var-row"])
@pytest.mark.parametrize(
    ("width", "block_size", "group_size", "dtype"),
    [
        pytest.param(128, 32, 16, torch.bfloat16, id="ple-128-bf16"),
        pytest.param(160, 16, 16, torch.float16, id="ple-160-bs16-fp16"),
        pytest.param(192, 64, 16, torch.bfloat16, id="ple-192-bs64-bf16"),
        pytest.param(2048, 256, 64, torch.float32, id="embed-2048-fp32"),
    ],
)
def test_trellis_embedding_matches_dequantize(
    device: str,
    variable_rows: bool,
    width: int,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
) -> None:
    num_embeddings = 24
    row_widths = variable_row_widths(num_embeddings, block_size) if variable_rows else None
    table = make_weight(
        num_embeddings,
        width,
        block_size=block_size,
        group_size=group_size,
        dtype=dtype,
        device=device,
        row_widths=row_widths,
        seed=1501 + width + int(variable_rows),
    )
    embedding = torch.nn.Embedding(num_embeddings, width, padding_idx=0, device="meta")
    embedding.weight = torch.nn.Parameter(table, requires_grad=False)
    full_reference = table.dequantize()

    # Repeated, out-of-order, 3-D PLE-like, non-contiguous, int32, 0-D scalar, and empty lookups.
    ids_3d = torch.tensor(
        [[[5, 0, 5, 19], [23, 2, 11, 2]], [[7, 14, 0, 7], [1, 22, 3, 1]]],
        device=device,
        dtype=torch.int64,
    )[..., ::2]
    ids_i32 = torch.tensor([19, 3, 19, 0], device=device, dtype=torch.int32)
    ids_scalar = torch.tensor(11, device=device, dtype=torch.int64)
    ids_empty = torch.empty((2, 0), device=device, dtype=torch.int64)

    with torch.inference_mode():
        out_3d = embedding(ids_3d)
        out_i32 = F.embedding(ids_i32, table)
        out_scalar = F.embedding(ids_scalar, table)
        out_empty = F.embedding(ids_empty, table)

    assert out_3d.dtype is dtype
    assert out_3d.device == table.device
    assert torch.equal(out_3d, full_reference[ids_3d])
    assert torch.equal(out_i32, full_reference[ids_i32.long()])
    assert torch.equal(out_scalar, full_reference[ids_scalar])
    assert out_empty.shape == (2, 0, width)
    assert out_empty.dtype is dtype
    assert out_empty.device == table.device


@pytest.mark.parametrize("device", _EMBEDDING_DEVICES)
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "var-row"])
def test_trellis_embedding_decodes_only_selected_rows(
    device: str,
    variable_rows: bool,
) -> None:
    """Observable allocation bounds prove lookups do not decode or copy the full table."""
    num_base = 16
    reps = 1024
    num_embeddings = num_base * reps
    width = 32
    block_size = 32
    group_size = 16
    full_int8_bytes = num_embeddings * width
    full_offsets_i64_bytes = (num_embeddings + 1) * 8

    row_widths = variable_row_widths(num_base, block_size) if variable_rows else None
    base_table = make_weight(
        num_base,
        width,
        block_size=block_size,
        group_size=group_size,
        dtype=torch.bfloat16,
        device=device,
        row_widths=row_widths,
        seed=1511 + int(variable_rows),
    )
    base_reference = base_table.dequantize()
    large_table = _repeat_trellis_table(base_table, reps)

    ids = torch.tensor(
        [num_embeddings - 1, 0, num_embeddings // 2 + 5, num_embeddings - 1],
        device=device,
        dtype=torch.int64,
    )
    base_ids = ids % num_base
    ids_empty = torch.empty((2, 0), device=device, dtype=torch.int64)

    # Warm up caches / JIT kernels so measured allocations reflect steady-state lookup work.
    with torch.inference_mode():
        _ = F.embedding(base_ids, base_table)
        _ = F.embedding(ids, large_table)
    if device == "cuda":
        torch.cuda.synchronize()

    actual, max_alloc, total_alloc = profile_allocations(lambda: F.embedding(ids, large_table))
    assert torch.equal(actual, base_reference[base_ids])
    # Stay strictly below a full row_offsets int64 copy (128 KiB) and full INT8 decode (512 KiB).
    assert max_alloc < full_offsets_i64_bytes
    assert total_alloc < full_int8_bytes

    empty_out, empty_max_alloc, empty_total_alloc = profile_allocations(
        lambda: F.embedding(ids_empty, large_table)
    )
    assert empty_out.shape == (2, 0, width)
    assert empty_max_alloc == 0
    assert empty_total_alloc == 0

    if device == "cuda":
        peak_base = _gpu_peak_memory_delta(lambda: F.embedding(base_ids, base_table))
        peak_large = _gpu_peak_memory_delta(lambda: F.embedding(ids, large_table))
        assert peak_large - peak_base < full_offsets_i64_bytes


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "var-row"])
def test_trellis_embedding_mmap_host_table_and_meta(
    tmp_path: Path,
    variable_rows: bool,
) -> None:
    num_embeddings, width, block_size, group_size = 16, 160, 16, 16
    row_widths = variable_row_widths(num_embeddings, block_size) if variable_rows else None
    source = make_weight(
        num_embeddings,
        width,
        block_size=block_size,
        group_size=group_size,
        dtype=torch.bfloat16,
        device="cpu",
        row_widths=row_widths,
        seed=1521 + int(variable_rows),
    )
    expected = source.dequantize()

    # Back bitstreams, block_scales, scale, and row_offsets by an mmap'd host file.
    blob_path = tmp_path / f"trellis_ple_{int(variable_rows)}.bin"
    parts: list[tuple[str, torch.Tensor]] = [
        ("bitstreams", source.bitstreams),
        ("block_scales", source.block_scales),
        ("scale", source.scale),
        ("row_offsets", source.row_offsets),
    ]

    offsets: dict[str, tuple[int, int, tuple[int, ...], torch.dtype]] = {}
    with blob_path.open("wb") as fh:
        for name, tensor in parts:
            pos = (fh.tell() + 15) & ~15
            if pos > fh.tell():
                fh.write(b"\x00" * (pos - fh.tell()))
            raw = _tensor_raw_bytes(tensor)
            fh.write(raw)
            offsets[name] = (pos, len(raw), tuple(tensor.shape), tensor.dtype)

    with blob_path.open("r+b") as fh, mmap.mmap(fh.fileno(), 0) as mm:
        views: dict[str, torch.Tensor] = {}
        for name, (pos, nbytes, shape, dt) in offsets.items():
            views[name] = torch.frombuffer(mm, dtype=dt, count=nbytes // dt.itemsize, offset=pos)
            views[name] = views[name].view(shape)
        mmap_table = ConvRotTrellisTensor.from_quantized(
            views["bitstreams"],
            views["block_scales"],
            views["scale"],
            views["row_offsets"],
            block_size=block_size,
            group_size=group_size,
            logical_dtype=torch.bfloat16,
        )
        assert mmap_table.bitstreams.data_ptr() == views["bitstreams"].data_ptr()
        ids = torch.tensor([[15, 0, 7, 15]], dtype=torch.int64)
        with torch.inference_mode():
            actual = F.embedding(ids, mmap_table)
        assert torch.equal(actual, expected[ids])
        # Release tensor views before closing mmap.
        del mmap_table, views

    # Meta device lookup preserves shape and dtype without allocating values.
    meta_table = source.to("meta")
    meta_ids = torch.empty((2, 5, 16), dtype=torch.int64, device="meta")
    meta_out = F.embedding(meta_ids, meta_table)
    assert meta_out.device.type == "meta"
    assert meta_out.shape == (2, 5, 16, width)
    assert meta_out.dtype is torch.bfloat16


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "var-row"])
def test_trellis_embedding_compiled_cpu_matches_eager(variable_rows: bool) -> None:
    torch.compiler.reset()
    row_widths = variable_row_widths(16, 32) if variable_rows else None
    table = make_weight(
        16,
        128,
        block_size=32,
        group_size=16,
        dtype=torch.bfloat16,
        device="cpu",
        row_widths=row_widths,
        seed=1531 + int(variable_rows),
    )

    def lookup(indices: torch.Tensor) -> torch.Tensor:
        return F.embedding(indices, table)

    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(lookup, backend=counter, fullgraph=True, dynamic=True)
    with torch.no_grad():
        for ids in (
            torch.tensor([[3, 12, 3, 0, 5], [15, 7, 1, 9, 2]], dtype=torch.int64),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.int64),
        ):
            assert torch.equal(compiled(ids), table.dequantize()[ids])
    assert counter.frame_count == 1


@pytest.mark.gpu
@gpu_mark
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "var-row"])
def test_trellis_embedding_gpu_compile_cudagraph_and_noncurrent_device(
    variable_rows: bool,
) -> None:
    torch.compiler.reset()
    row_widths = variable_row_widths(20, 32) if variable_rows else None
    table = make_weight(
        20,
        160,
        block_size=32,
        group_size=16,
        dtype=torch.bfloat16,
        device="cuda",
        row_widths=row_widths,
        seed=1541 + int(variable_rows),
    )
    ids = torch.tensor([[19, 4, 19, 0], [8, 2, 15, 8]], device="cuda", dtype=torch.int64)
    ids_alt = torch.tensor([[1, 3, 5], [7, 9, 11], [13, 15, 17]], device="cuda", dtype=torch.int64)
    full_ref = table.dequantize()

    def lookup(indices: torch.Tensor) -> torch.Tensor:
        return F.embedding(indices, table)

    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(lookup, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        assert torch.equal(compiled(ids), full_ref[ids])
        assert torch.equal(compiled(ids_alt), full_ref[ids_alt])
        assert counter.frame_count == 1

        # CUDA Graph capture and replay with fresh indices.
        static_ids = ids.clone()
        _ = F.embedding(static_ids, table)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = F.embedding(static_ids, table)
        replay_ids = torch.tensor([[1, 18, 6, 1], [17, 0, 9, 12]], device="cuda", dtype=torch.int64)
        static_ids.copy_(replay_ids)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(cg_out, full_ref[replay_ids])

    if torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            target_device = torch.device("cuda", 1)
            table_d1 = make_weight(
                16,
                128,
                block_size=32,
                group_size=16,
                dtype=torch.bfloat16,
                device=target_device,
                row_widths=variable_row_widths(16, 32) if variable_rows else None,
                seed=1551 + int(variable_rows),
            )
            ids_d1 = torch.tensor([[15, 2, 15, 0]], device=target_device, dtype=torch.int64)
            out_d1 = F.embedding(ids_d1, table_d1)
            assert torch.cuda.current_device() == 0
            assert out_d1.device == target_device
            assert torch.equal(out_d1, table_d1.dequantize()[ids_d1])


def test_trellis_embedding_rejects_invalid_weights_and_indices() -> None:
    table = make_weight(8, 128, block_size=32, group_size=16)
    with pytest.raises(NotImplementedError, match="transposed"):
        F.embedding(torch.tensor([0, 1]), table.t())
    with pytest.raises(NotImplementedError, match="embedding_renorm"):
        F.embedding(torch.tensor([0, 1]), table, max_norm=1.0)
    with pytest.raises(IndexError):
        F.embedding(torch.tensor([-1]), table)
    with pytest.raises(IndexError):
        F.embedding(torch.tensor([8]), table)
    if torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            F.embedding(torch.tensor([0, 1], device="cuda"), table)
