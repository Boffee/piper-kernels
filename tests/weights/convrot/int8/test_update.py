"""ConvRot INT8 updates preserve logical values, packed storage, and replay."""

import pytest
import torch
from _oracles import rotate_groups
from _triton_inspection import capture_triton_launches

from piper_kernels.weights import ConvRotInt8Tensor

_GPU_MARKS = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU"),
]
_DEVICES = [pytest.param("cuda", marks=_GPU_MARKS)]


class _UnsupportedRocmProperties:
    def __init__(self, real: object) -> None:
        self._real = real
        self.gcnArchName = "gfx1100"

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


def _force_batched_addmm_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route ``addmm_`` to its batched GPU fallback via public PyTorch capability probes."""
    if torch.version.hip is not None:
        real_props = torch.cuda.get_device_properties
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device=None: _UnsupportedRocmProperties(real_props(device)),
        )
    else:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 5))


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("operation", ["add", "addmm"])
def test_update_storage_entrypoints_reject_convolution_weights(device, operation):
    weight = ConvRotInt8Tensor.from_quantized(
        torch.empty(2, 3, 3, 3, 64, dtype=torch.int8, device=device),
        torch.ones(2, 1, device=device),
        group_size=64,
    )
    calls = {
        "add": lambda: weight.add_(torch.empty(weight.shape, device=device)),
        "addmm": lambda: weight.addmm_(
            torch.empty(2, 1, device=device),
            torch.empty(1, 3, device=device),
        ),
    }
    with pytest.raises(NotImplementedError, match="2-D"):
        calls[operation]()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(("beta", "alpha"), [(1, 1), (0.25, 1.75), (0, -0.5)])
def test_addmm_updates_logical_weight_and_requantizes_in_place(
    beta: float,
    alpha: float,
) -> None:
    torch.manual_seed(21)
    weight = torch.randn(7, 32, device="cuda")
    mat1 = torch.randn(7, 5, device="cuda")
    mat2 = torch.randn(5, 32, device="cuda")
    wrapped = ConvRotInt8Tensor.from_hp(weight, group_size=16)
    qdata = wrapped.qdata
    scale = wrapped.scale
    logical_before = wrapped.dequantize()
    expected = ConvRotInt8Tensor.from_hp(
        torch.addmm(logical_before, mat1, mat2, beta=beta, alpha=alpha),
        group_size=16,
    )

    result = wrapped.addmm_(mat1, mat2, beta=beta, alpha=alpha)

    assert result is wrapped
    assert wrapped.qdata is qdata
    assert wrapped.scale is scale
    assert torch.equal(wrapped.qdata, expected.qdata)
    assert torch.allclose(wrapped.scale, expected.scale, rtol=1e-6, atol=1e-7)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("group_size", [16, 64, 256])
@pytest.mark.parametrize(("beta", "alpha"), [(1, 1), (0.25, 0.25), (-1, -0.5), (0, 0.5)])
def test_add_updates_logical_weight_and_requantizes_in_place(
    group_size: int,
    beta: float,
    alpha: float,
) -> None:
    torch.manual_seed(22 + group_size)
    weight = torch.randn(7, 256, device="cuda")
    update = torch.randn_like(weight)
    wrapped = ConvRotInt8Tensor.from_hp(weight, group_size=group_size)
    qdata = wrapped.qdata
    scale = wrapped.scale
    logical_before = wrapped.dequantize()
    expected = ConvRotInt8Tensor.from_hp(
        torch.add(logical_before * beta, update, alpha=alpha),
        group_size=group_size,
    )

    result = wrapped.add_(update, beta=beta, alpha=alpha)

    assert result is wrapped
    assert wrapped.qdata is qdata
    assert wrapped.scale is scale
    assert torch.equal(wrapped.qdata, expected.qdata)
    assert torch.allclose(wrapped.scale, expected.scale, rtol=1e-6, atol=1e-7)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_aten_add_tensor_dispatches_to_convrot_update() -> None:
    torch.manual_seed(23)
    wrapped = ConvRotInt8Tensor.from_hp(torch.randn(7, 32, device="cuda"), group_size=16)
    expected = wrapped.clone()
    update = torch.randn(7, 32, device="cuda")

    expected.add_(update, alpha=0.25)
    result = torch.ops.aten.add_.Tensor(wrapped, update, alpha=0.25)

    assert result is wrapped
    assert torch.equal(wrapped.qdata, expected.qdata)
    assert torch.equal(wrapped.scale, expected.scale)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("operation", ["add_", "addmm_"])
def test_no_op_does_not_requantize_storage(operation: str) -> None:
    wrapped = ConvRotInt8Tensor.from_hp(torch.randn(7, 32, device="cuda"), group_size=16)
    operands = (
        (torch.randn(7, 32, device="cuda"),)
        if operation == "add_"
        else (torch.randn(7, 5, device="cuda"), torch.randn(5, 32, device="cuda"))
    )
    storage = (wrapped.qdata, wrapped.scale)
    before = [(tensor.clone(), tensor._version) for tensor in storage]

    assert getattr(wrapped, operation)(*operands, alpha=0) is wrapped

    assert wrapped.qdata is storage[0]
    assert wrapped.scale is storage[1]
    for tensor, (original, version) in zip(storage, before, strict=True):
        assert torch.equal(tensor, original)
        assert tensor._version == version


def _stochastic_update_fixture(
    *,
    rows: int = 128,
    cols: int = 128,
    device: str = "cpu",
) -> tuple[ConvRotInt8Tensor, torch.Tensor]:
    rotated_update = torch.ones(rows, cols, dtype=torch.bfloat16, device=device)
    rotated_update[:, -1] = 2.0
    update = rotate_groups(rotated_update, 16)
    weight = ConvRotInt8Tensor.from_quantized(
        torch.zeros(rows, cols, dtype=torch.int8, device=device),
        torch.ones(rows, 1, dtype=torch.float32, device=device),
        group_size=16,
        logical_dtype=torch.bfloat16,
    )
    return weight, update


def _stochastic_addmm_fixture(
    *,
    rows: int = 128,
    cols: int = 128,
    device: str = "cpu",
) -> tuple[ConvRotInt8Tensor, torch.Tensor, torch.Tensor]:
    weight, update = _stochastic_update_fixture(rows=rows, cols=cols, device=device)
    return weight, torch.eye(rows, dtype=torch.bfloat16, device=device), update


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("operation", ["add_", "addmm_"])
def test_stochastic_rounding_replays_without_consuming_global_rng(operation: str) -> None:
    seed = (1 << 64) - 1
    make_case = _stochastic_update_fixture if operation == "add_" else _stochastic_addmm_fixture
    first, *operands = make_case(device="cuda")
    options = {"beta": 0}
    replay = first.clone()
    other = first.clone()
    deterministic = first.clone()
    torch.manual_seed(1701)
    rng_before = torch.cuda.get_rng_state()

    getattr(first, operation)(*operands, rounding_seed=seed, **options)
    getattr(replay, operation)(*operands, rounding_seed=seed, **options)
    getattr(other, operation)(*operands, rounding_seed=seed - 1, **options)
    getattr(deterministic, operation)(*operands, **options)

    assert torch.equal(torch.cuda.get_rng_state(), rng_before)
    assert torch.equal(first.qdata, replay.qdata)
    assert torch.equal(first.scale, replay.scale)
    assert not torch.equal(first.qdata, other.qdata)
    assert torch.equal(first.scale, other.scale)
    assert torch.equal(first.scale, deterministic.scale)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_addmm_stochastic_rounding_uses_unbiased_fp32_scaled_probability() -> None:
    weight, mat1, mat2 = _stochastic_addmm_fixture(rows=256, cols=256, device="cuda")

    weight.addmm_(mat1, mat2, beta=0, rounding_seed=12345)

    samples = weight.qdata[:, :-1]
    assert bool(((samples == 63) | (samples == 64)).all())
    assert samples.to(torch.float32).mean().item() == pytest.approx(63.5, abs=0.01)
    assert bool((weight.qdata[:, -1] == 127).all())
    torch.testing.assert_close(
        weight.scale,
        torch.full_like(weight.scale, 2.0 / 127.0),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    ("rounding_seed", "error"),
    [
        (True, TypeError),
        (1.5, TypeError),
        (-1, ValueError),
        (1 << 64, ValueError),
    ],
)
def test_addmm_rejects_invalid_stochastic_rounding_seed(
    rounding_seed: object,
    error: type[Exception],
) -> None:
    weight, mat1, mat2 = _stochastic_addmm_fixture(rows=4, cols=16)
    qdata_before = weight.qdata.clone()
    scale_before = weight.scale.clone()

    with pytest.raises(error, match="unsigned 64-bit integer"):
        weight.addmm_(mat1, mat2, rounding_seed=rounding_seed)  # type: ignore[arg-type]

    assert torch.equal(weight.qdata, qdata_before)
    assert torch.equal(weight.scale, scale_before)


@pytest.mark.parametrize(
    ("mat1", "mat2", "message"),
    [
        (torch.empty(7, 5, 1), torch.empty(5, 32), "matrices must be 2-D"),
        (torch.empty(8, 5), torch.empty(5, 32), "shape mismatch"),
        (torch.empty(7, 5), torch.empty(6, 32), "shape mismatch"),
        (torch.empty(7, 5), torch.empty(5, 48), "shape mismatch"),
        (torch.empty(7, 5, dtype=torch.float16), torch.empty(5, 32), "logical dtype"),
    ],
)
def test_addmm_rejects_invalid_matrices(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    message: str,
) -> None:
    wrapped = ConvRotInt8Tensor.from_hp(torch.randn(7, 32), group_size=16)

    with pytest.raises(ValueError, match=message):
        wrapped.addmm_(mat1, mat2)


@pytest.mark.parametrize(
    ("update", "message"),
    [
        (torch.empty(7, 16), "shape mismatch"),
        (torch.empty(7, 32, dtype=torch.float16), "logical dtype"),
        (torch.ones(7, 32).to_sparse(), "strided layout"),
    ],
)
def test_add_rejects_invalid_update(update: torch.Tensor, message: str) -> None:
    wrapped = ConvRotInt8Tensor.from_hp(torch.randn(7, 32), group_size=16)

    with pytest.raises(ValueError, match=message):
        wrapped.add_(update)


@pytest.mark.parametrize("operation", ["add_", "addmm_"])
def test_updates_reject_autograd_inputs(operation: str) -> None:
    wrapped = ConvRotInt8Tensor.from_hp(torch.randn(7, 32), group_size=16)
    operands = (
        (torch.randn(7, 32, requires_grad=True),)
        if operation == "add_"
        else (torch.randn(7, 5, requires_grad=True), torch.randn(5, 32))
    )
    update = getattr(wrapped, operation)

    with pytest.raises(RuntimeError, match="does not support autograd"):
        update(*operands)


@pytest.mark.parametrize("operation", ["add_", "addmm_"])
@pytest.mark.parametrize("alpha", [1.0, 0.0])
def test_updates_reject_cpu_without_mutation(operation: str, alpha: float) -> None:
    wrapped = ConvRotInt8Tensor.from_hp(torch.randn(7, 32), group_size=16)
    operands = (
        (torch.randn(7, 32),) if operation == "add_" else (torch.randn(7, 5), torch.randn(5, 32))
    )
    qdata_before = wrapped.qdata.clone()
    scale_before = wrapped.scale.clone()
    versions = (wrapped.qdata._version, wrapped.scale._version)

    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        getattr(wrapped, operation)(*operands, alpha=alpha)

    assert torch.equal(wrapped.qdata, qdata_before)
    assert torch.equal(wrapped.scale, scale_before)
    assert (wrapped.qdata._version, wrapped.scale._version) == versions


@pytest.mark.parametrize(
    ("device", "fallback"),
    [
        pytest.param("cuda", False, marks=_GPU_MARKS, id="gpu"),
        pytest.param("cuda", True, marks=_GPU_MARKS, id="gpu-fallback"),
    ],
)
@pytest.mark.parametrize("operation", ["add", "addmm"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("seed", [None, 123])
def test_updates_preserve_storage_and_replay(device, operation, fallback, dtype, seed):
    width = 16640 if fallback else 256
    torch.manual_seed(671)
    value = torch.randn(17, width, device=device, dtype=dtype)
    weight = ConvRotInt8Tensor.from_hp(value, group_size=64)
    replay = weight.clone()
    qdata, scale = weight.qdata, weight.scale
    before = weight.dequantize(torch.float32)
    update = torch.randn(17, width * 2, device=device, dtype=dtype)[:, ::2]
    left = torch.randn(17, 3, device=device, dtype=dtype)
    right = torch.randn(3, width * 2, device=device, dtype=dtype)[:, ::2]
    with capture_triton_launches() as launched:
        if operation == "add":
            weight.add_(update, beta=0.5, alpha=0.25, rounding_seed=seed)
            replay.add_(update, beta=0.5, alpha=0.25, rounding_seed=seed)
            expected = 0.5 * before + 0.25 * update.float()
        else:
            weight.addmm_(left, right, beta=0.5, alpha=0.25, rounding_seed=seed)
            replay.addmm_(left, right, beta=0.5, alpha=0.25, rounding_seed=seed)
            expected = 0.5 * before + 0.25 * (left.float() @ right.float())
    update_kernels = [name for name in launched if name != "convrot_rotate_groups_kernel"]
    actual = weight.dequantize(torch.float32)
    relative_rms = (actual - expected).square().mean().sqrt() / expected.square().mean().sqrt()
    assert relative_rms.item() < 0.04
    assert actual.isfinite().all()
    assert weight.qdata is qdata
    assert weight.scale is scale
    assert torch.equal(weight.qdata, replay.qdata)
    assert torch.equal(weight.scale, replay.scale)
    if device == "cuda":
        assert bool(update_kernels) is (not fallback)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("dtype", "autocast_dtype"),
    [
        (torch.float16, None),
        (torch.bfloat16, None),
        (torch.float32, None),
        (torch.float32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("seed", [None, (1 << 64) - 1])
@pytest.mark.parametrize(
    ("width", "group_size", "batched", "rows"),
    [
        (256, 64, True, 17),
        (12288, 64, True, 1408),
        (128, 16, False, 17),
        (320, 64, False, 17),
        (12288, 256, False, 17),
    ],
)
def test_addmm_matches_full_product(
    monkeypatch, dtype, autocast_dtype, seed, width, group_size, batched, rows
):
    from piper_kernels.weights._convrot import dispatch as rotation_triton  # noqa: PLC0415

    torch.manual_seed(674)
    weight = ConvRotInt8Tensor.from_quantized(
        torch.randint(-16, 16, (rows, width), device="cuda", dtype=torch.int8),
        torch.full((rows, 1), 0.25, device="cuda"),
        group_size=group_size,
        logical_dtype=dtype,
    )
    # Binary fractions make the GEMM exact across tile/batch sizes. Strided
    # factors and partial row/rank/column tiles exercise masked addressing.
    left = (torch.randint(-4, 5, (rows, 6), device="cuda").to(dtype) / 8)[:, ::2]
    right = (torch.randint(-4, 5, (3, width * 2), device="cuda").to(dtype) / 8)[:, ::2]
    expected = ConvRotInt8Tensor.from_quantized(
        weight.qdata.clone(),
        weight.scale.clone(),
        group_size=group_size,
        logical_dtype=torch.float32,
    )
    rotated_right = torch.empty_like(right.contiguous())
    rotation_triton.rotate_input(right.contiguous(), rotated_right, group_size, num_warps=4)
    qdata, scale = weight.qdata, weight.scale

    with torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None):
        # The original full-product path is the oracle, including matmul autocast.
        product = torch.mm(left, rotated_right)
        with monkeypatch.context() as mp:
            if batched:
                _force_batched_addmm_target(mp)
            with capture_triton_launches() as launched:
                weight.addmm_(left, right, beta=0.5, alpha=0.25, rounding_seed=seed)

    if batched:
        assert "convrot_int8_merge_lora_tiles_kernel" not in launched
        requant_launches = launched.count("convrot_int8_requantize_update_rows_kernel")
        if rows * width * left.element_size() > 32 * 1024 * 1024:
            assert requant_launches > 1
        else:
            assert requant_launches == 1
    else:
        assert "convrot_int8_merge_lora_tiles_kernel" in launched

    unrotated = torch.empty_like(product, dtype=torch.float32)
    rotation_triton.rotate_input(product.float(), unrotated, group_size, num_warps=4)
    expected.add_(unrotated, beta=0.5, alpha=0.25, rounding_seed=seed)

    assert weight.qdata is qdata
    assert weight.scale is scale
    torch.testing.assert_close(weight.qdata, expected.qdata, rtol=0, atol=0)
    torch.testing.assert_close(weight.scale, expected.scale, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("operand", ["left", "right"])
@pytest.mark.parametrize("storage", ["scale", "qdata"])
def test_addmm_snapshots_factors_aliasing_weight_storage(monkeypatch, batched, operand, storage):
    # Enough row tiles to overwrite early rows while later tiles still read
    # their factors. In batched mode, 33024 * 256 * 4 B > 32 MiB naturally splits
    # across two row batches without patching the workspace constant.
    rows, width = (33024 if batched else 8192), 256
    weight = ConvRotInt8Tensor.from_quantized(
        torch.zeros(rows, width, device="cuda", dtype=torch.int8),
        torch.linspace(0.01, 1, rows, device="cuda")[:, None],
        group_size=256,
        logical_dtype=torch.float32,
    )
    backing = weight.scale if storage == "scale" else weight.qdata.view(torch.float32)
    values = backing.reshape(-1)[:width]
    values.copy_(torch.linspace(0.01, 1, width, device="cuda"))
    left = values[:1].expand(rows, 1) if operand == "left" else torch.ones(rows, 1, device="cuda")
    right = values[None, :] if operand == "right" else torch.ones(1, width, device="cuda")
    expected = weight.clone()
    qdata, scale = weight.qdata, weight.scale

    with monkeypatch.context() as mp:
        if batched:
            _force_batched_addmm_target(mp)
        expected.addmm_(left.clone(), right.clone(), beta=0, alpha=2)
        with capture_triton_launches() as launched:
            weight.addmm_(left, right, beta=0, alpha=2)

    if batched:
        assert "convrot_int8_merge_lora_tiles_kernel" not in launched
        assert launched.count("convrot_int8_requantize_update_rows_kernel") == 2
    else:
        assert "convrot_int8_merge_lora_tiles_kernel" in launched

    assert weight.qdata is qdata
    assert weight.scale is scale
    torch.testing.assert_close(weight.qdata, expected.qdata, rtol=0, atol=0)
    torch.testing.assert_close(weight.scale, expected.scale, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_addmm_workspace_does_not_grow_with_full_product():
    rows, width, rank = 4097, 8192, 16
    weight = ConvRotInt8Tensor.from_quantized(
        torch.zeros(rows, width, device="cuda", dtype=torch.int8),
        torch.ones(rows, 1, device="cuda"),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    left = torch.randn(rows, rank, device="cuda", dtype=torch.bfloat16)
    right = torch.randn(rank, width, device="cuda", dtype=torch.bfloat16)
    weight.addmm_(left, right, rounding_seed=123)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    weight.addmm_(left, right, rounding_seed=123)
    torch.cuda.synchronize()

    peak_scratch = torch.cuda.max_memory_allocated() - baseline
    # The dense BF16 product is over 64 MiB. Fusion needs only tile maxima
    # and row scales; the fallback retains a single 32 MiB product batch.
    fused = torch.cuda.get_device_capability(weight.device)[0] >= 8 or torch.version.hip is not None
    assert peak_scratch < (3 if fused else 40) * 1024 * 1024


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_addmm_scale_covers_all_column_tiles_and_seed_replays():
    # A larger value in the last, partial tile must set the scale of every
    # element in the row. The regular Hadamard is its own inverse.
    rows, width = 37, 320
    rotated = torch.ones(1, width, device="cuda")
    rotated[:, -1] = 4
    right = rotate_groups(rotated, 64)
    left = torch.arange(1, rows + 1, device="cuda", dtype=torch.float32)[:, None]
    weight = ConvRotInt8Tensor.from_quantized(
        torch.zeros(rows, width, device="cuda", dtype=torch.int8),
        torch.ones(rows, 1, device="cuda"),
        group_size=64,
        logical_dtype=torch.float32,
    )
    replay = weight.clone()
    rng_before = torch.cuda.get_rng_state()
    for value in (weight, replay):
        value.addmm_(left, right, beta=0, rounding_seed=123)
    torch.testing.assert_close(weight.scale, left * (4 / 127), rtol=1e-6, atol=0)
    assert torch.all(weight.qdata[:, -1] == 127)
    assert torch.all((weight.qdata[:, :-1] == 31) | (weight.qdata[:, :-1] == 32))
    assert torch.equal(weight.qdata, replay.qdata)
    assert torch.equal(torch.cuda.get_rng_state(), rng_before)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("mode", ["compile", "graph"])
@pytest.mark.parametrize("alias_scale", [False, True])
def test_addmm_compiled_and_captured_mutation(mode, alias_scale):
    torch.manual_seed(675)
    if alias_scale:
        weight = ConvRotInt8Tensor.from_quantized(
            torch.zeros(8192, 256, device="cuda", dtype=torch.int8),
            torch.linspace(0.01, 1, 8192, device="cuda")[:, None],
            group_size=256,
            logical_dtype=torch.float32,
        )
        left = torch.ones(8192, 1, device="cuda")
        right = weight.scale[:256].T
    else:
        weight = ConvRotInt8Tensor.from_hp(
            torch.randn(37, 768, device="cuda", dtype=torch.bfloat16), group_size=256
        )
        left = torch.randn(37, 37, device="cuda", dtype=torch.bfloat16)
        right = torch.randn(37, 768, device="cuda", dtype=torch.bfloat16)
    initial_q, initial_scale = weight.qdata.clone(), weight.scale.clone()

    def update(value, a, b):
        return value.addmm_(a, b, beta=0.5, alpha=0.25)

    expected = weight.clone()
    update(expected, left, right.clone())
    if mode == "compile":
        result = torch.compile(update, fullgraph=True)(weight, left, right)
        assert result is weight
    else:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            update(weight, left, right)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            update(weight, left, right)
        weight.qdata.copy_(initial_q)
        weight.scale.copy_(initial_scale)
        graph.replay()

    torch.testing.assert_close(weight.qdata, expected.qdata, rtol=0, atol=0)
    torch.testing.assert_close(weight.scale, expected.scale, rtol=0, atol=0)


@pytest.mark.parametrize("device", _DEVICES)
def test_addmm_zero_coefficients_and_rank(device):
    weight = ConvRotInt8Tensor.from_quantized(
        torch.full((3, 320), 12, device=device, dtype=torch.int8),
        torch.full((3, 1), 0.25, device=device),
        group_size=64,
        logical_dtype=torch.float32,
    )
    weight.addmm_(torch.empty(3, 0, device=device), torch.empty(0, 320, device=device), beta=-1)
    torch.testing.assert_close(
        weight.qdata.float() * weight.scale, torch.full((3, 320), -3.0, device=device)
    )
    left = torch.full((3, 1), float("nan"), device=device)
    right = torch.full((1, 320), float("nan"), device=device)
    weight.addmm_(left, right, beta=0, alpha=0)
    assert torch.count_nonzero(weight.qdata) == 0
    torch.testing.assert_close(weight.scale, torch.full_like(weight.scale, 1e-30), rtol=0, atol=0)
    left.fill_(1)
    right.fill_(1)
    # beta=0 ignores old values, including nonfinite old scales.
    weight.scale.fill_(float("nan"))
    weight.addmm_(left, right, beta=0)
    torch.testing.assert_close(weight.dequantize(), torch.ones(3, 320, device=device))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("seed", [(1 << 64) - 1, 1 << 63, (1 << 63) + 12345])
def test_updates_replay_for_seeds_above_the_signed_range(device, seed):
    # These cross the operator schema's int64 as a narrowed scalar. Nothing
    # below the entry point may narrow them a second time.
    def updated():
        weight = torch.randn(8, 64, device=device, generator=_seeded(device))
        mat1 = torch.randn(8, 5, device=device, generator=_seeded(device))
        mat2 = torch.randn(5, 64, device=device, generator=_seeded(device))
        wrapped = ConvRotInt8Tensor.from_hp(weight, group_size=16)
        wrapped.addmm_(mat1, mat2, alpha=0.5, rounding_seed=seed)
        return wrapped.qdata.clone()

    first = updated()
    assert torch.equal(first, updated())


def _seeded(device):
    return torch.Generator(device=device).manual_seed(21)


@pytest.mark.parametrize("device", _DEVICES)
def test_add_zero_coefficients_ignore_values_and_preserve_no_op_versions(device):
    weight = ConvRotInt8Tensor.from_hp(torch.randn(7, 64, device=device), group_size=16)
    before = weight.dequantize(torch.float32)
    unused = torch.full_like(before, float("nan"))
    versions = (weight.qdata._version, weight.scale._version)

    weight.add_(unused, alpha=0, beta=1, rounding_seed=1)
    assert versions == (weight.qdata._version, weight.scale._version)

    weight.add_(unused, alpha=0, beta=-0.5, rounding_seed=1)
    torch.testing.assert_close(weight.dequantize(torch.float32), -0.5 * before)
    weight.add_(unused, alpha=0, beta=0, rounding_seed=1)
    assert not weight.qdata.any()
    assert weight.scale.isfinite().all()

    weight.scale.fill_(float("nan"))
    update = torch.randn_like(before)
    expected = ConvRotInt8Tensor.from_hp(update, group_size=16)
    weight.add_(update, beta=0)
    torch.testing.assert_close(weight.qdata, expected.qdata)
    torch.testing.assert_close(weight.scale, expected.scale)


@pytest.mark.parametrize(
    ("value", "error"),
    [(float("nan"), ValueError), (float("inf"), ValueError), (1j, TypeError), (None, TypeError)],
)
@pytest.mark.parametrize("coefficient", ["alpha", "beta"])
@pytest.mark.parametrize("operation", ["add", "addmm"])
def test_updates_reject_invalid_coefficients_before_mutation(operation, coefficient, value, error):
    weight = ConvRotInt8Tensor.from_hp(torch.randn(7, 32), group_size=16)
    versions = (weight.qdata._version, weight.scale._version)
    operands = (torch.ones(7, 32),) if operation == "add" else (torch.ones(7, 1), torch.ones(1, 32))
    with pytest.raises(error, match=f"{coefficient} must be"):
        getattr(weight, f"{operation}_")(*operands, **{"alpha": 0, coefficient: value})
    assert versions == (weight.qdata._version, weight.scale._version)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_add_bounds_peak_vram_and_matches_chunked_rows() -> None:
    """Large dense add_ stays bounded by _UPDATE_WORKSPACE_BYTES and matches rowwise updates."""
    rows, width = 16384, 4096  # 128 MiB BF16 update -> 4 batches of 4096 rows
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(rows, width, dtype=torch.bfloat16, device="cuda"), group_size=256
    )
    update = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")

    # Warm up Triton kernels before peak-memory accounting.
    warm = ConvRotInt8Tensor.from_hp(
        torch.randn(64, width, dtype=torch.bfloat16, device="cuda"), group_size=256
    )
    warm.add_(torch.randn(64, width, dtype=torch.bfloat16, device="cuda"), beta=0.5, alpha=0.25)
    del warm

    # Snapshot rows spanning batch boundary (4095, 4096) and tail before in-place update.
    check_rows = [0, 4095, 4096, rows - 1]
    ref_slices = [
        ConvRotInt8Tensor.from_quantized(
            weight.qdata[r : r + 1].clone(),
            weight.scale[r : r + 1].clone(),
            group_size=256,
            logical_dtype=torch.bfloat16,
        )
        for r in check_rows
    ]
    for r, ref in zip(check_rows, ref_slices, strict=True):
        ref.add_(update[r : r + 1], beta=0.5, alpha=0.25)

    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    weight.add_(update, beta=0.5, alpha=0.25)
    torch.cuda.synchronize()
    peak_scratch = torch.cuda.max_memory_allocated() - baseline

    assert peak_scratch < 48 * 1024 * 1024
    for r, ref in zip(check_rows, ref_slices, strict=True):
        assert torch.equal(weight.qdata[r : r + 1], ref.qdata)
        assert torch.equal(weight.scale[r : r + 1], ref.scale)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_add_multibatch_stochastic_seed_and_aliasing_invariants() -> None:
    """Multi-batch add_ advances row seeds across batches and snapshots aliased storage."""
    # 1. Stochastic rounding across batches: rows=8192, width=4096 (64 MiB BF16 -> 2 batches).
    # Identical rows across batches must receive distinct Philox streams (start_row=start)
    # while replaying bit-exactly under the same rounding_seed.
    rows, width = 8192, 4096
    row_rot = torch.ones(1, width, dtype=torch.bfloat16, device="cuda")
    row_rot[:, -1] = 2.0
    update = rotate_groups(row_rot, 64).expand(rows, width).contiguous()
    base = ConvRotInt8Tensor.from_quantized(
        torch.zeros(rows, width, dtype=torch.int8, device="cuda"),
        torch.ones(rows, 1, dtype=torch.float32, device="cuda"),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    replay = base.clone()
    base.add_(update, beta=0, rounding_seed=987654321)
    replay.add_(update, beta=0, rounding_seed=987654321)
    assert torch.equal(base.qdata, replay.qdata)
    assert torch.equal(base.scale, replay.scale)
    # Batch 0 (rows 0..4095) and Batch 1 (rows 4096..8191) must not repeat identical noise.
    assert not torch.equal(base.qdata[:4096, :-1], base.qdata[4096:, :-1])
    del base, replay, update

    # 2. Aliased storage across batches: rows=4096, width=4096 FP32 (64 MiB -> 2 batches of 2048).
    # update aliases scale[0], which batch 0 overwrites before batch 1 reads it.
    w_alias = ConvRotInt8Tensor.from_quantized(
        torch.zeros(4096, 4096, dtype=torch.int8, device="cuda"),
        torch.linspace(0.5, 2.0, 4096, dtype=torch.float32, device="cuda")[:, None],
        group_size=256,
        logical_dtype=torch.float32,
    )
    aliased_update = w_alias.scale[:1].expand(4096, 4096)
    expected = w_alias.clone()
    expected.add_(aliased_update.clone(), beta=0.5, alpha=0.25)
    w_alias.add_(aliased_update, beta=0.5, alpha=0.25)
    assert torch.equal(w_alias.qdata, expected.qdata)
    assert torch.equal(w_alias.scale, expected.scale)
