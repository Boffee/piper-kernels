"""Tests for the ConvRot tensor representation."""

import pytest
import torch
from _oracles import profile_allocations, rotate_groups
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812

from piper_kernels.weights import ConvRotInt8Tensor


def test_dequantize_unrotates_the_stored_weight() -> None:
    qdata = torch.arange(-128, 128, dtype=torch.int8).reshape(16, 16)
    scale = torch.linspace(0.001, 0.016, 16).reshape(16, 1)
    wrapped = ConvRotInt8Tensor.from_quantized(
        qdata,
        scale,
        group_size=16,
        logical_dtype=torch.float32,
    )
    expected = rotate_groups(qdata.float() * scale, 16)
    assert torch.equal(wrapped.dequantize(), expected)


@pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_dequantize_accepts_an_output_dtype(output_dtype: torch.dtype) -> None:
    qdata = torch.arange(-128, 128, dtype=torch.int8).reshape(16, 16)
    scale = torch.linspace(0.001, 0.016, 16).reshape(16, 1)
    wrapped = ConvRotInt8Tensor.from_quantized(
        qdata,
        scale,
        group_size=16,
        logical_dtype=torch.bfloat16,
    )

    actual = wrapped.dequantize(output_dtype)
    expected = rotate_groups(
        qdata.float() * scale,
        16,
    ).to(output_dtype)

    assert actual.dtype is output_dtype
    assert torch.equal(actual, expected)


def test_meta_tensor_preserves_storage_and_rotation_metadata() -> None:
    wrapped = ConvRotInt8Tensor.from_quantized(
        torch.empty(8, 64, dtype=torch.int8, device="meta"),
        torch.empty(8, 1, dtype=torch.float32, device="meta"),
        group_size=64,
    )

    assert wrapped.device.type == "meta"
    assert wrapped.dtype is torch.bfloat16
    assert wrapped.group_size == 64
    assert wrapped.qdata.shape == (8, 64)
    assert wrapped.scale.shape == (8, 1)


def test_dtype_copy_changes_only_the_logical_dtype() -> None:
    wrapped = ConvRotInt8Tensor.from_hp(torch.randn(8, 64), group_size=64)

    converted = wrapped.to(dtype=torch.float16)

    assert type(converted) is ConvRotInt8Tensor
    assert converted.dtype is torch.float16
    assert converted.group_size == wrapped.group_size
    assert converted.qdata.dtype is torch.int8
    assert converted.scale.dtype is torch.float32
    assert converted.qdata is wrapped.qdata
    assert converted.scale is wrapped.scale


@pytest.mark.parametrize("positional", [False, True])
def test_explicit_dtype_copy_duplicates_storage(positional: bool) -> None:
    wrapped = ConvRotInt8Tensor.from_hp(torch.randn(8, 64), group_size=64)

    converted = (
        wrapped.to(torch.float16, False, True)
        if positional
        else wrapped.to(dtype=torch.float16, copy=True)
    )

    assert converted.dtype is torch.float16
    assert converted.qdata is not wrapped.qdata
    assert converted.scale is not wrapped.scale
    assert torch.equal(converted.qdata, wrapped.qdata)
    assert torch.equal(converted.scale, wrapped.scale)


def test_from_quantized_canonicalizes_storage_and_names_logical_dtype() -> None:
    qdata = torch.randint(-128, 128, (8, 128), dtype=torch.int8)[:, ::2]
    scale = torch.arange(1, 17, dtype=torch.float32).reshape(16, 1)[::2]
    assert not qdata.is_contiguous()
    assert not scale.is_contiguous()

    wrapped = ConvRotInt8Tensor.from_quantized(
        qdata,
        scale,
        group_size=64,
        logical_dtype=torch.float32,
    )

    assert wrapped.dtype is torch.float32
    assert wrapped.qdata.is_contiguous()
    assert wrapped.scale.is_contiguous()
    assert torch.equal(wrapped.qdata, qdata)
    assert torch.equal(wrapped.scale, scale)


@pytest.mark.parametrize("scale_shape", [(1, 8), (2, 4), (8, 1, 1)])
def test_from_quantized_rejects_ambiguous_scale_shapes(
    scale_shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="from_quantized scale must have shape"):
        ConvRotInt8Tensor.from_quantized(
            torch.empty(8, 64, dtype=torch.int8),
            torch.empty(scale_shape, dtype=torch.float32),
            group_size=64,
        )


def test_constructor_rejects_noncanonical_storage_layouts() -> None:
    qdata = torch.empty(8, 128, dtype=torch.int8)[:, ::2]
    scale = torch.empty(16, 1, dtype=torch.float32)[::2]

    with pytest.raises(ValueError, match="qdata and scale must be contiguous"):
        ConvRotInt8Tensor(qdata, torch.empty(8, 1), 64)
    with pytest.raises(ValueError, match="qdata and scale must be contiguous"):
        ConvRotInt8Tensor(torch.empty(8, 64, dtype=torch.int8), scale, 64)


@pytest.mark.parametrize("storage_name", ["qdata", "scale"])
def test_dequantize_revalidates_canonical_storage_layout(storage_name: str) -> None:
    wrapped = ConvRotInt8Tensor.from_hp(torch.randn(8, 64), group_size=64)
    if storage_name == "qdata":
        wrapped.qdata = torch.empty(8, 128, dtype=torch.int8)[:, ::2]
    else:
        wrapped.scale = torch.empty(8, 2, dtype=torch.float32)[:, ::2]
    assert not getattr(wrapped, storage_name).is_contiguous()

    with pytest.raises(ValueError, match="qdata and scale must be contiguous"):
        wrapped.dequantize()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_from_hp_rotates_and_quantizes_each_weight_row(dtype: torch.dtype) -> None:
    torch.manual_seed(12)
    weight = torch.randn(7, 32, dtype=dtype)
    rotated = rotate_groups(weight.float(), 16)
    expected_scale = (rotated.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
    expected_qdata = (rotated / expected_scale).round().clamp(-128, 127).to(torch.int8)

    wrapped = ConvRotInt8Tensor.from_hp(weight, group_size=16)

    assert wrapped.dtype is dtype
    assert wrapped.group_size == 16
    assert wrapped.qdata.dtype is torch.int8
    assert wrapped.scale.dtype is torch.float32
    assert wrapped.scale.shape == (7, 1)
    assert torch.equal(wrapped.qdata, expected_qdata)
    assert torch.equal(wrapped.scale, expected_scale)


def test_from_hp_detaches_quantized_storage_from_autograd() -> None:
    weight = torch.randn(3, 16, requires_grad=True)

    wrapped = ConvRotInt8Tensor.from_hp(weight, group_size=16)

    assert not wrapped.qdata.requires_grad
    assert not wrapped.scale.requires_grad


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_from_hp_quantizes_cuda_weight() -> None:
    weight = torch.randn(9, 64, dtype=torch.bfloat16, device="cuda")

    wrapped = ConvRotInt8Tensor.from_hp(weight, group_size=64)

    assert wrapped.device.type == "cuda"
    assert wrapped.qdata.device.type == "cuda"
    assert wrapped.scale.device.type == "cuda"
    assert wrapped.qdata.shape == weight.shape
    assert wrapped.scale.shape == (weight.shape[0], 1)


@pytest.mark.parametrize(
    ("weight", "message"),
    [
        (torch.empty(2, 2, 3, 16), "must be 2-D, 3-D, or 5-D"),
        (torch.empty(2, 16, dtype=torch.int32), "must use float16, bfloat16, or float32"),
        (torch.empty(2, 16, device="meta"), "cannot quantize a meta tensor"),
        (torch.empty(2, 24), "is not divisible by group size"),
    ],
)
def test_from_hp_rejects_unsupported_dense_weight(
    weight: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        ConvRotInt8Tensor.from_hp(weight, group_size=16)


@pytest.mark.parametrize("scale_shape", [(8,), (1, 8), (2, 4), (7, 1)])
def test_constructor_rejects_noncanonical_scale_shape(
    scale_shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match=r"scale must be float32 with shape \(8, 1\)"):
        ConvRotInt8Tensor(
            torch.empty(8, 64, dtype=torch.int8),
            torch.empty(scale_shape, dtype=torch.float32),
            64,
        )


@pytest.mark.parametrize("group_size", [15, 32, 128])
def test_rejects_unsupported_group_size(group_size: int) -> None:
    with pytest.raises(ValueError, match="group size must be one of"):
        ConvRotInt8Tensor.from_quantized(
            torch.empty(8, 256, dtype=torch.int8),
            torch.empty(8, 1, dtype=torch.float32),
            group_size=group_size,
        )


@pytest.mark.parametrize("operation", ["clone", "detach", "alias", "float", "copy", "flatten"])
@pytest.mark.parametrize("shape", [(4, 64), (4, 64, 3, 3, 3)])
def test_activation_scale_survives_tensor_lifecycle(operation, shape):
    scale = torch.tensor(0.02)
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(shape, dtype=torch.float16),
        group_size=64,
        act_per_tensor_scale=scale,
    )
    if operation == "clone":
        result = weight.clone()
    elif operation == "detach":
        result = weight.detach()
    elif operation == "alias":
        result = torch.ops.aten.alias.default(weight)
    elif operation == "float":
        result = weight.float()
    elif operation == "copy":
        result = weight.to(dtype=torch.float32, copy=True)
    else:
        names, metadata = weight.__tensor_flatten__()
        assert names == ["qdata", "scale", "act_per_tensor_scale"]
        result = ConvRotInt8Tensor.__tensor_unflatten__(
            {name: getattr(weight, name) for name in names},
            metadata,
            None,
            None,
        )
    assert isinstance(result, ConvRotInt8Tensor)
    assert result.shape == weight.shape
    assert result.scale.dtype is torch.float32
    assert result.act_per_tensor_scale.dtype is torch.float32
    torch.testing.assert_close(result.act_per_tensor_scale, scale)
    assert (result.act_per_tensor_scale.data_ptr() != scale.data_ptr()) == (
        operation in ("clone", "copy")
    )
    torch.testing.assert_close(result.dequantize(torch.float32), weight.dequantize(torch.float32))


def test_static_linear_scale_survives_transpose():
    input_scale = torch.tensor(0.02)
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(4, 64), group_size=64, act_per_tensor_scale=input_scale
    )
    transposed = weight.t()
    assert transposed.act_per_tensor_scale is input_scale
    assert transposed.t().act_per_tensor_scale is input_scale


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_static_linear_scale_survives_weight_updates():
    input_scale = torch.tensor(0.02, device="cuda")
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(4, 64, device="cuda"), group_size=64, act_per_tensor_scale=input_scale
    )
    expected = weight.clone()
    expected.act_per_tensor_scale = None
    for value in (weight, expected):
        value.add_(torch.ones(4, 64, device="cuda"))
        value.addmm_(torch.ones(4, 2, device="cuda"), torch.ones(2, 64, device="cuda"))
    torch.testing.assert_close(weight.qdata, expected.qdata)
    torch.testing.assert_close(weight.scale, expected.scale)
    assert weight.act_per_tensor_scale is input_scale
    assert input_scale.item() == pytest.approx(0.02)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available"
                ),
            ],
        ),
    ],
)
@pytest.mark.parametrize(
    ("width", "group_size", "dtype"),
    [
        pytest.param(32, 16, torch.float16, id="fp16-g16"),
        pytest.param(2048, 64, torch.float32, id="fp32-g64"),
    ],
)
def test_embedding_dequantizes_only_the_looked_up_rows(
    device: str,
    width: int,
    group_size: int,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(309 + width)
    num_base = 20
    reps = 256
    base_table = ConvRotInt8Tensor.from_hp(
        torch.randn(num_base, width, dtype=dtype, device=device), group_size=group_size
    )
    large_table = ConvRotInt8Tensor.from_quantized(
        base_table.qdata.repeat(reps, 1),
        base_table.scale.repeat(reps, 1),
        group_size=group_size,
        logical_dtype=dtype,
    )
    num_embeddings = num_base * reps
    embedding = torch.nn.Embedding(num_embeddings, width, padding_idx=0, device="meta")
    embedding.weight = torch.nn.Parameter(large_table, requires_grad=False)
    base_ids = torch.tensor([[2, 1, 2, 0], [6, 9, 4, 5]], device=device)
    ids = base_ids + torch.tensor(
        [[0, num_base * 100, 0, 0], [num_base * 200, 0, 0, 0]], device=device
    )
    expected = base_table.dequantize()[base_ids]

    # Warm up caches / JIT kernels so measured allocations reflect steady-state lookup work.
    with torch.inference_mode():
        _ = embedding(ids)
    if device == "cuda":
        torch.cuda.synchronize()

    actual, max_alloc, total_alloc = profile_allocations(lambda: embedding(ids))
    full_dequant_fp32_bytes = num_embeddings * width * 4

    assert actual.dtype is dtype
    assert torch.equal(actual, expected)
    assert max_alloc < full_dequant_fp32_bytes // 4
    assert total_alloc < full_dequant_fp32_bytes
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        with torch.inference_mode():
            _ = embedding(ids)
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() - before < full_dequant_fp32_bytes // 4


def test_compiled_embedding_matches_eager() -> None:
    torch.compiler.reset()
    table = ConvRotInt8Tensor.from_hp(torch.randn(20, 32, dtype=torch.bfloat16), group_size=16)
    ids = torch.tensor([[3, 7, 3]])

    def look_up(indices: torch.Tensor) -> torch.Tensor:
        return F.embedding(indices, table)

    compiled = torch.compile(look_up, backend="aot_eager", fullgraph=True)
    with torch.no_grad():
        assert torch.equal(compiled(ids), table.dequantize()[ids])


def test_embedding_rejects_unsupported_weights_and_renormalization() -> None:
    table = ConvRotInt8Tensor.from_hp(torch.randn(16, 16), group_size=16)
    kernel = ConvRotInt8Tensor.from_hp(torch.randn(16, 64, 3, 3, 3), group_size=64)
    ids = torch.tensor([1, 2])

    with pytest.raises(NotImplementedError, match="transposed"):
        F.embedding(ids, table.t())
    with pytest.raises(NotImplementedError, match="2-D"):
        F.embedding(ids, kernel)
    with pytest.raises(NotImplementedError, match="embedding_renorm"):
        F.embedding(ids, table, max_norm=1.0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_from_hp_chunked_bit_exact_and_bounded_vram() -> None:
    """Chunked 2-D, 3-D, and 5-D from_hp stay bit-exact with ~O(chunk) scratch instead of 8x."""

    def _quantize_oracle(row: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        rot = rotate_groups(row.float(), group_size)
        scale = (rot.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-30)
        return (rot / scale).round().clamp(-128, 127).to(torch.int8), scale

    # Warm up rotation/quantize kernels before peak-memory accounting.
    _ = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, dtype=torch.bfloat16, device="cuda"), group_size=256
    )

    # 1. 2-D: [16384, 2048] BF16 (64 MiB input -> 32 MiB INT8; old unchunked peaked at ~512 MiB).
    w2 = torch.randn(16384, 2048, dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    q2 = ConvRotInt8Tensor.from_hp(w2, group_size=256)
    torch.cuda.synchronize()
    peak2 = torch.cuda.max_memory_allocated() - base
    assert peak2 < 96 * 1024 * 1024
    # Spot-check rows spanning chunk boundaries against unchunked oracle.
    for row in (0, 2047, 2048, 16383):
        exp_q, exp_s = _quantize_oracle(w2[row : row + 1], 256)
        assert torch.equal(q2.qdata[row : row + 1], exp_q)
        assert torch.equal(q2.scale[row : row + 1], exp_s)
    del q2, w2

    # 2. 3-D multi-slot chunking ([32, 1024, 1024]) and per-slot row chunking ([4, 4096, 2048]).
    for shape in ((32, 1024, 1024), (4, 4096, 2048)):
        w3 = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        q3 = ConvRotInt8Tensor.from_hp(w3, group_size=256)
        torch.cuda.synchronize()
        peak3 = torch.cuda.max_memory_allocated() - base
        assert peak3 < 96 * 1024 * 1024
        exp_q, exp_s = _quantize_oracle(w3[-1, -1:], 256)
        assert torch.equal(q3.qdata[-1, -1:], exp_q)
        assert torch.equal(q3.scale[-1, -1:], exp_s)
        # Non-finite values in the final chunk still fail closed.
        w3[-1, -1, 0] = float("nan")
        with pytest.raises(ValueError, match="non-finite"):
            ConvRotInt8Tensor.from_hp(w3, group_size=256)
        del q3, w3

    # 3. 5-D Conv3D: [1280, 1024, 3, 3, 3] BF16 (67.5 MiB -> 33.75 MiB INT8; old peaked ~540 MiB).
    w5 = torch.randn(1280, 1024, 3, 3, 3, dtype=torch.bfloat16, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    q5 = ConvRotInt8Tensor.from_hp(w5, group_size=64)
    torch.cuda.synchronize()
    peak5 = torch.cuda.max_memory_allocated() - base
    assert peak5 < 110 * 1024 * 1024
    for oc in (0, 1279):
        ref = ConvRotInt8Tensor.from_hp(w5[oc : oc + 1], group_size=64)
        assert torch.equal(q5.qdata[oc : oc + 1], ref.qdata)
        assert torch.equal(q5.scale[oc : oc + 1], ref.scale)


def test_from_hp_noncontiguous_3d_matches_contiguous() -> None:
    """Non-contiguous 3-D views and zero-column weights quantize cleanly and deterministically."""
    w = torch.randn(6, 4, 64, dtype=torch.bfloat16).transpose(0, 1)
    assert not w.is_contiguous()
    got = ConvRotInt8Tensor.from_hp(w, group_size=64)
    ref = ConvRotInt8Tensor.from_hp(w.contiguous(), group_size=64)
    assert torch.equal(got.qdata, ref.qdata)
    assert torch.equal(got.scale, ref.scale)

    # Zero-column inputs with non-zero rows must produce finite 1e-30 scales (never uninitialized).
    for empty_shape in ((4, 0), (2, 4, 0)):
        empty_q = ConvRotInt8Tensor.from_hp(
            torch.empty(empty_shape, dtype=torch.bfloat16), group_size=64
        )
        assert bool(torch.isfinite(empty_q.scale).all())
        assert torch.equal(empty_q.scale, torch.full_like(empty_q.scale, 1e-30))


def test_from_hp_rejects_nonfinite_all_ranks() -> None:
    """2-D, 3-D, and 5-D plain tensors fail closed on NaN, Inf, and rotation overflow."""
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for dev in devices:
        for shape in ((4, 64), (2, 4, 64), (2, 64, 3, 3, 3)):
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                bad = torch.zeros(shape, dtype=torch.bfloat16, device=dev)
                bad.view(-1)[-1] = bad_val
                with pytest.raises(ValueError, match="non-finite"):
                    ConvRotInt8Tensor.from_hp(bad, group_size=64)
            # Finite FP32 inputs matching H4's amplifying [+,+,+,-] row overflow during rotation.
            h4_amp = torch.tensor([3e38, 3e38, 3e38, -3e38], dtype=torch.float32, device=dev)
            if len(shape) == 5:
                ovf = h4_amp.repeat(shape[1] // 4).view(1, shape[1], 1, 1, 1).expand(shape).clone()
            else:
                ovf = h4_amp.repeat(shape[-1] // 4).expand(shape).clone()
            with pytest.raises(ValueError, match="non-finite"):
                ConvRotInt8Tensor.from_hp(ovf, group_size=64)
    if torch.cuda.is_available():
        for shape in ((4, 64), (2, 64, 3, 3, 3)):
            bad_cpu = torch.zeros(shape, dtype=torch.bfloat16)
            bad_cpu.view(-1)[0] = float("nan")
            with pytest.raises(ValueError, match="non-finite"):
                ConvRotInt8Tensor.from_hp(bad_cpu, group_size=64, device="cuda")

    # Symbolic tracing remains sync-free for all ranks.
    with FakeTensorMode():
        for shape in ((4, 64), (2, 4, 64), (2, 64, 3, 3, 3)):
            fake_q = ConvRotInt8Tensor.from_hp(
                torch.empty(shape, dtype=torch.bfloat16), group_size=64
            )
            assert fake_q.shape == shape


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_from_hp_multichunk_noncontiguous_3d_matches_contiguous() -> None:
    """Multi-chunk non-contiguous 3-D GPU weights match contiguous without copying up front."""
    # [1024, 8, 1024].transpose(0, 1) -> [8, 1024, 1024] (8M elems > 4M chunk), non-contiguous.
    w = torch.randn(1024, 8, 1024, dtype=torch.bfloat16, device="cuda").transpose(0, 1)
    assert not w.is_contiguous()
    got = ConvRotInt8Tensor.from_hp(w, group_size=256)
    ref = ConvRotInt8Tensor.from_hp(w.contiguous(), group_size=256)
    assert torch.equal(got.qdata, ref.qdata)
    assert torch.equal(got.scale, ref.scale)


def test_from_hp_device_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate target device canonicalization, bounds, ordering, and FakeTensor/compile support."""
    w = torch.randn(4, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="meta device"):
        ConvRotInt8Tensor.from_hp(w, group_size=64, device="meta")
    with pytest.raises(TypeError, match=r"torch\.device, str, or None"):
        ConvRotInt8Tensor.from_hp(w, group_size=64, device=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cpu or cuda"):
        ConvRotInt8Tensor.from_hp(w, group_size=64, device="mps")
    with pytest.raises(ValueError, match="invalid target device"):
        ConvRotInt8Tensor.from_hp(w, group_size=64, device="not_a_device")

    # Validation ordering: invalid meta weight fails before act_per_tensor_scale / device checks.
    with pytest.raises(ValueError, match="cannot quantize a meta tensor"):
        ConvRotInt8Tensor.from_hp(
            torch.empty(4, 64, device="meta"),
            group_size=64,
            act_per_tensor_scale=torch.tensor(0.05),
        )

    # Indexed "cpu:0" canonicalizes to "cpu" and matches CPU act_per_tensor_scale.
    act_cpu = torch.tensor(0.05)
    q_cpu0 = ConvRotInt8Tensor.from_hp(
        w, group_size=64, act_per_tensor_scale=act_cpu, device="cpu:0"
    )
    assert q_cpu0.device == torch.device("cpu")
    assert q_cpu0.act_per_tensor_scale is act_cpu

    # Empty / zero-column CPU weight targeting CPU preserves canonical 1e-30 scales.
    empty = ConvRotInt8Tensor.from_hp(
        torch.empty(4, 0, dtype=torch.bfloat16), group_size=64, device="cpu:0"
    )
    assert empty.device == torch.device("cpu")
    assert torch.equal(empty.scale, torch.full((4, 1), 1e-30))

    # Out-of-range CUDA ordinal fails with clean ValueError (when CUDA is available).
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="out of range"):
            ConvRotInt8Tensor.from_hp(w, group_size=64, device="cuda:99")

    # Unavailable CUDA rejects both "cuda" and "cuda:0" cleanly, while FakeTensorMode succeeds.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for cuda_spec in ("cuda", "cuda:0"):
        with pytest.raises(ValueError, match="not available"):
            ConvRotInt8Tensor.from_hp(w, group_size=64, device=cuda_spec)
    with FakeTensorMode():
        fake_w = torch.empty(4, 64, dtype=torch.bfloat16)
        fake_q = ConvRotInt8Tensor.from_hp(fake_w, group_size=64, device="cuda")
        assert fake_q.device.type == "cuda"
        assert fake_q.qdata.shape == (4, 64)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_from_hp_streams_mmap_2d_and_compile_to_cuda(tmp_path) -> None:
    """Disk-backed mmap 2-D streaming stays VRAM-bounded and matches GPU + torch.compile."""
    _ = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, dtype=torch.bfloat16), group_size=256, device="cuda"
    )
    rows, cols = 16384, 2048
    mmap_file = tmp_path / "w2d.bin"
    mapped = torch.from_file(
        str(mmap_file), shared=True, size=rows * cols, dtype=torch.bfloat16
    ).view(rows, cols)
    mapped.copy_(torch.randn(rows, cols, dtype=torch.bfloat16))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    act_scale = torch.tensor(0.05, device="cuda")
    q2 = ConvRotInt8Tensor.from_hp(
        mapped, group_size=256, act_per_tensor_scale=act_scale, device="cuda"
    )
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    assert q2.device.type == "cuda"
    assert q2.act_per_tensor_scale is act_scale
    assert peak < 72 * 1024 * 1024
    for start, stop in ((0, 16), (2044, 2052), (rows - 16, rows)):
        ref2 = ConvRotInt8Tensor.from_hp(mapped[start:stop].cuda(), group_size=256)
        assert torch.equal(q2.qdata[start:stop], ref2.qdata)
        assert torch.equal(q2.scale[start:stop], ref2.scale)
    del q2, ref2, mapped

    q_empty = ConvRotInt8Tensor.from_hp(
        torch.empty(4, 0, dtype=torch.bfloat16), group_size=64, device="cuda"
    )
    assert q_empty.device.type == "cuda"
    assert torch.equal(q_empty.scale, torch.full((4, 1), 1e-30, device="cuda"))

    torch.compiler.reset()

    def _quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        wrapped = ConvRotInt8Tensor.from_hp(x, group_size=64, device="cuda")
        return wrapped.qdata, wrapped.scale

    compiled = torch.compile(_quant, backend="aot_eager", fullgraph=True, dynamic=True)
    w_c = torch.randn(8, 128, dtype=torch.bfloat16)
    cq, cs = compiled(w_c)
    ref_c = ConvRotInt8Tensor.from_hp(w_c.cuda(), group_size=64)
    assert torch.equal(cq, ref_c.qdata)
    assert torch.equal(cs, ref_c.scale)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm GPU is not available")
def test_from_hp_streams_cpu_3d_5d_and_noncontiguous_to_cuda() -> None:
    """Streaming 3-D, 5-D, non-contiguous, autocast, and GPU->CPU match bit-exactly."""
    w2_nc = torch.randn(256, 32, dtype=torch.bfloat16).t()
    assert not w2_nc.is_contiguous()
    with torch.autocast("cuda", dtype=torch.float16):
        q2_nc = ConvRotInt8Tensor.from_hp(w2_nc, group_size=256, device="cuda")
    ref2_nc = ConvRotInt8Tensor.from_hp(w2_nc.contiguous().cuda(), group_size=256)
    assert torch.equal(q2_nc.qdata, ref2_nc.qdata)
    assert torch.equal(q2_nc.scale, ref2_nc.scale)

    q2_to_cpu = ConvRotInt8Tensor.from_hp(w2_nc.contiguous().cuda(), group_size=256, device="cpu")
    ref2_cpu = ConvRotInt8Tensor.from_hp(w2_nc.contiguous(), group_size=256)
    assert q2_to_cpu.device == torch.device("cpu")
    assert torch.equal(q2_to_cpu.qdata, ref2_cpu.qdata)
    assert torch.equal(q2_to_cpu.scale, ref2_cpu.scale)

    w3 = torch.randn(4, 2048, 1024, dtype=torch.bfloat16)
    q3 = ConvRotInt8Tensor.from_hp(w3, group_size=256, device="cuda")
    ref3 = ConvRotInt8Tensor.from_hp(w3.cuda(), group_size=256)
    assert torch.equal(q3.qdata, ref3.qdata)
    assert torch.equal(q3.scale, ref3.scale)

    w3_nc = w3[:2, :128, :256].transpose(0, 1)
    assert not w3_nc.is_contiguous()
    q3_nc = ConvRotInt8Tensor.from_hp(w3_nc, group_size=256, device="cuda")
    ref3_nc = ConvRotInt8Tensor.from_hp(w3_nc.contiguous().cuda(), group_size=256)
    assert torch.equal(q3_nc.qdata, ref3_nc.qdata)
    assert torch.equal(q3_nc.scale, ref3_nc.scale)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        w3_bad = w3[:2, :16, :256].clone()
        w3_bad[-1, -1, 3] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            ConvRotInt8Tensor.from_hp(w3_bad, group_size=256, device="cuda")

    w5 = torch.randn(16, 64, 3, 3, 3, dtype=torch.bfloat16)
    q5 = ConvRotInt8Tensor.from_hp(w5, group_size=64, device="cuda")
    ref5 = ConvRotInt8Tensor.from_hp(w5.cuda(), group_size=64)
    assert q5.device.type == "cuda"
    assert torch.equal(q5.qdata, ref5.qdata)
    assert torch.equal(q5.scale, ref5.scale)

    with pytest.raises(ValueError, match="must share the weight device"):
        ConvRotInt8Tensor.from_hp(
            w3[0, :4, :256],
            group_size=256,
            act_per_tensor_scale=torch.tensor(0.05),
            device="cuda",
        )
