"""Launch integration tests requiring the optional linear dependencies."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels._residual import ResidualAdd, ReusableUpdate
from piper_kernels._residual import triton as residual_kernels
from piper_kernels.attention.sage_attention_2pp import triton as sage
from piper_kernels.attention.sage_attention_2pp._policy import SageAttention2ppExecutionPlan
from piper_kernels.gguf import GGUFQuantizationType
from piper_kernels.linear.convrot.int8 import _backend, _generic
from piper_kernels.linear.convrot.int8 import triton as linear_int8_triton
from piper_kernels.weights.convrot import triton as rotation
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor
from piper_kernels.weights.convrot.int8 import triton as int8_weight_triton
from piper_kernels.weights.gguf import GgufTensor
from piper_kernels.weights.nvfp4 import triton as nvfp4_primitives

amd = _backend._amd_backend
nvidia = _backend._nvidia_backend


@pytest.fixture
def launches(monkeypatch):
    # FakeTensor may initialize its real device even without launching kernels.
    # Use cuda:0 for storage so this also runs on single-GPU hosts; simulate a
    # different caller device through the mocked runtime.
    class _LaunchState:
        def __init__(self) -> None:
            self.current = 1
            self.calls: list[str] = []
            self.queries: list[int] = []
            self.fail = False
            self.streams = {0: 17, 1: 23}
            self._backend = "cuda"
            self.arch = 120

        @property
        def backend(self) -> str:
            return self._backend

        @backend.setter
        def backend(self, value: str) -> None:
            self._backend = value
            monkeypatch.setattr(torch.version, "hip", "7.0" if value == "hip" else None)

    state = _LaunchState()
    state.backend = "cuda"

    @contextmanager
    def guard(device):
        previous = state.current
        state.current = previous if device.index is None else device.index
        try:
            yield
        finally:
            state.current = previous

    monkeypatch.setattr(torch.cuda, "device", guard)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device=None: SimpleNamespace(gcnArchName="gfx1201"),
    )

    def target():
        state.queries.append(state.current)
        return SimpleNamespace(backend=state.backend, arch=state.arch)

    driver = SimpleNamespace(
        get_active_torch_device=lambda: torch.device("cuda", state.current),
        get_current_target=target,
    )
    monkeypatch.setattr(triton.runtime, "driver", SimpleNamespace(active=driver))

    def watch(module, name):
        def launch(*args, **kwargs):
            assert state.current == 0
            assert state.streams[state.current] == 17
            state.calls.append(name)
            if state.fail:
                raise RuntimeError("simulated kernel failure")

        kernel = MagicMock()
        kernel.__getitem__.return_value.side_effect = launch
        monkeypatch.setattr(module, name, kernel)

    state.watch = watch
    return state


def test_gguf_and_generic_operations_accept_supported_noncurrent_gpu(launches):
    value = SimpleNamespace(device=torch.device("cuda:0"), shape=(2, 256), numel=lambda: 512)
    assert _generic._use_triton(value)
    assert launches.queries == [0]
    assert launches.current == 1


@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_gguf_probes_and_launches_on_tensor_device_then_restores_caller(launches, tiled, fail):
    launches.fail = fail
    launches.backend = "hip"
    for name in (
        "rotate_quantize_rows_kernel",
        "convert_gguf_tiles_kernel",
        "reduce_row_scales_kernel",
    ):
        launches.watch(int8_weight_triton, name)
    with FakeTensorMode():
        width = 16384 if tiled else 256
        packed = torch.empty(2, width * 4, dtype=torch.uint8, device="cuda:0")
        gguf = GgufTensor.from_quantized(
            packed, quant_type=GGUFQuantizationType.F32, logical_dtype=torch.bfloat16
        )
        weight = gguf.empty_active(ConvRotInt8Tensor, device="cuda:0")
        assert isinstance(weight, ConvRotInt8Tensor)
        error_context = (
            pytest.raises(RuntimeError, match="simulated kernel failure") if fail else nullcontext()
        )
        with error_context:
            gguf.transcode_into(weight)
            assert not fail
            assert weight.qdata.device == packed.device
    assert launches.calls
    assert launches.current == 1
    if fail:
        assert len(launches.calls) == 1  # No retry after a potentially partial mutation.
    elif tiled:
        assert launches.calls == [
            "convert_gguf_tiles_kernel",
            "reduce_row_scales_kernel",
            "convert_gguf_tiles_kernel",
        ]


@pytest.mark.parametrize("operation", ["prepare_input", "add_", "addmm_"])
def test_generic_operations_keep_triton_on_noncurrent_gpu(launches, operation, monkeypatch):
    # Exercise the bounded fallback independently of the current device's dot support.
    launches.arch = 75
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 5))
    for module, name in (
        (rotation, "rotate_groups_kernel"),
        (int8_weight_triton, "quantize_rows_kernel"),
        (int8_weight_triton, "requantize_update_rows_kernel"),
    ):
        launches.watch(module, name)
    with FakeTensorMode():
        value = torch.empty(2, 256, device="cuda:0")
        qdata = torch.empty_like(value, dtype=torch.int8)
        scale = torch.empty(2, 1, device=value.device)
        if operation == "prepare_input":
            _generic.prepare_input(value, 256)
        elif operation == "add_":
            int8_weight_triton.add_(qdata, scale, value, 256, 1.0, 0.5)
        else:
            int8_weight_triton.addmm_(
                qdata,
                scale,
                value[:, :16],
                torch.empty(16, 256, device=value.device),
                256,
                1.0,
                0.5,
            )
    assert len(launches.calls) == 2
    assert launches.current == 1


@pytest.mark.parametrize("width", [128, 768])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_fused_int8_merge_restores_device_after_all_passes(launches, width, fail, backend):
    launches.fail = fail
    launches.backend = backend
    for name in ("merge_lora_tiles_kernel", "reduce_row_scales_kernel"):
        launches.watch(int8_weight_triton, name)
    with FakeTensorMode():
        qdata = torch.empty(37, width, device="cuda:0", dtype=torch.int8)
        scale = torch.empty(37, 1, device=qdata.device)
        left = torch.empty(37, 17, device=qdata.device)
        right = torch.empty(17, width, device=qdata.device)
        error_context = (
            pytest.raises(RuntimeError, match="simulated kernel failure") if fail else nullcontext()
        )
        with error_context:
            int8_weight_triton.addmm_(qdata, scale, left, right, 64, 0.5, 0.25)
    expected = ["merge_lora_tiles_kernel"]
    if width > 128 and not fail:
        expected += ["reduce_row_scales_kernel", "merge_lora_tiles_kernel"]
    assert launches.calls == expected
    assert launches.current == 1


@pytest.mark.parametrize("backend", [nvidia, amd])
@pytest.mark.parametrize("fail", [False, True])
def test_prepared_paired_projection_owns_context_for_all_launches(launches, backend, fail):
    launches.backend = "hip" if backend is amd else "cuda"
    launches.fail = fail
    kernel_backend = backend.kernels
    launches.watch(linear_int8_triton, "int8_matmul_kernel")
    if backend is nvidia:
        launches.watch(linear_int8_triton, "dynamic_m_int8_matmul_kernel")
    else:
        launches.watch(kernel_backend, "_paired_int8_matmul_kernel")
    with FakeTensorMode():
        value = torch.empty(129, 256, dtype=torch.int8, device="cuda:0")
        scale = torch.empty(129, device=value.device)
        weight = torch.empty(256, 256, dtype=torch.int8, device=value.device)
        weight_scale = torch.empty(256, 1, device=value.device)
        output = torch.empty(129, 514, device=value.device)[:, 1:-1]
        error_context = (
            pytest.raises(RuntimeError, match="simulated kernel failure") if fail else nullcontext()
        )
        with error_context:
            result = backend.linear_prepared(
                value,
                scale,
                weight,
                weight_scale,
                None,
                torch.float32,
                out=output,
                second_projection=(weight, weight_scale, None),
            )
            assert not fail
            assert result is output
    assert launches.calls
    assert launches.current == 1


@pytest.mark.parametrize("backend", [nvidia, amd])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("fail", [False, True])
def test_prepared_residual_projection_owns_context_for_all_launches(launches, backend, dtype, fail):
    launches.backend = "hip" if backend is amd else "cuda"
    launches.fail = fail
    kernel_backend = backend.kernels
    launches.watch(linear_int8_triton, "int8_matmul_kernel")
    launches.watch(residual_kernels, "_residual_add_kernel")
    if backend is nvidia:
        launches.watch(linear_int8_triton, "dynamic_m_int8_matmul_kernel")
        for name in (
            "int8_residual_matmul_kernel",
            "dynamic_m_int8_residual_matmul_kernel",
        ):
            launches.watch(kernel_backend, name)
    else:
        launches.watch(kernel_backend, "_amd_int8_residual_matmul_kernel")
    with FakeTensorMode():
        value = torch.empty(129, 256, dtype=torch.int8, device="cuda:0")
        scale = torch.empty(129, device=value.device)
        weight = torch.empty(256, 256, dtype=torch.int8, device=value.device)
        weight_scale = torch.empty(256, 1, device=value.device)
        base = torch.empty(129, 256, dtype=dtype, device=value.device)
        gate = torch.empty(3, 256, dtype=dtype, device=value.device)
        indices = torch.empty(129, dtype=torch.int64, device=value.device)
        reusable = ReusableUpdate(torch.empty_like(base), gate)
        residual = ResidualAdd(base, gate, indices, True, reusable)
        error_context = (
            pytest.raises(RuntimeError, match="simulated kernel failure") if fail else nullcontext()
        )
        with error_context:
            result = backend.linear_prepared_residual(
                value,
                scale,
                weight,
                weight_scale,
                None,
                residual,
            )
            assert not fail
            assert result.shape == (129, 256)
            assert result.dtype == dtype
    if backend is amd:
        if dtype is torch.bfloat16:
            assert launches.calls == ["_amd_int8_residual_matmul_kernel"]
        else:
            expected = ["int8_matmul_kernel"]
            if not fail:
                expected.append("_residual_add_kernel")
            assert launches.calls == expected
    elif dtype is torch.bfloat16:
        assert len(launches.calls) == 1
        assert launches.calls[0].endswith("int8_residual_matmul_kernel")
    else:
        assert len(launches.calls) == (1 if fail else 2)
        if not fail:
            assert launches.calls[1] == "_residual_add_kernel"
    assert launches.current == 1


@pytest.mark.parametrize("fail", [False, True])
def test_sm120_tma_projections_and_residual_own_device_context(launches, monkeypatch, fail):
    launches.fail = fail
    descriptor_contexts = []

    def make_descriptor(*args, **kwargs):
        assert launches.current == 0
        descriptor_contexts.append(launches.current)
        return object()

    monkeypatch.setattr(nvidia.kernels.gluon_tma, "operands_aligned", lambda *operands: True)
    monkeypatch.setattr(nvidia.kernels.gluon_tma, "TensorDescriptor", make_descriptor)
    launches.watch(nvidia.kernels.gluon_tma, "_int8_tma_matmul_kernel")
    launches.watch(nvidia.kernels.gluon_tma, "_int8_tma_residual_matmul_kernel")
    with FakeTensorMode():
        rows, k, n = 2304, 256, 1024
        value = torch.empty(rows, k, dtype=torch.int8, device="cuda:0")
        scale = torch.empty(rows, device=value.device)
        weight = torch.empty(n, k, dtype=torch.int8, device=value.device)
        weight_scale = torch.empty(n, 1, device=value.device)
        second = (weight, weight_scale, None)
        base = torch.empty(rows, n, dtype=torch.bfloat16, device=value.device)
        gate = torch.empty(3, n, dtype=torch.bfloat16, device=value.device)
        indices = torch.empty(rows, dtype=torch.int64, device=value.device)
        residual = ResidualAdd(
            base, gate, indices, True, ReusableUpdate(torch.empty_like(base), gate)
        )
        error_context = (
            pytest.raises(RuntimeError, match="simulated kernel failure") if fail else nullcontext()
        )
        with error_context:
            nvidia.linear_prepared(
                value, scale, weight, weight_scale, None, torch.bfloat16, second_projection=second
            )
        with error_context:
            nvidia.linear_prepared_residual(value, scale, weight, weight_scale, None, residual)
    assert descriptor_contexts == [0, 0, 0, 0, 0]
    assert launches.calls == ["_int8_tma_matmul_kernel", "_int8_tma_residual_matmul_kernel"]
    assert launches.current == 1


def test_nvfp4_scale_launcher_owns_context(launches):
    launches.watch(nvfp4_primitives, "_amax_partial_kernel")
    launches.watch(nvfp4_primitives, "_amax_scale_kernel")
    with FakeTensorMode():
        value = torch.empty(64, 256, device="cuda:0")
        per_tensor_scale = nvfp4_primitives.dynamic_scale(value)
        assert per_tensor_scale.device == value.device
    assert launches.calls == ["_amax_partial_kernel", "_amax_scale_kernel"]
    assert launches.current == 1


def test_attention_and_fusion_epilogue_launchers_own_context(launches):
    launches.watch(sage, "_sage_attention_2pp_kernel")
    launches.watch(residual_kernels, "_residual_add_kernel")
    with FakeTensorMode():
        value = torch.empty(1, 1, 64, 64, device="cuda:0")
        prepared = SimpleNamespace(
            query=value,
            key=value,
            value=value,
            output=torch.empty_like(value),
            query_scale=value,
            key_scale=value,
            value_scale=value,
            key_length=64,
            is_causal=False,
            execution_plan=SageAttention2ppExecutionPlan(64, False, False),
        )
        assert sage._launch_sage_attention_2pp(prepared) is prepared.output
        gate = torch.empty(1, 64, device=value.device)
        updates = ResidualAdd(
            base=value,
            gate=gate,
            gate_indices=torch.empty(64, device=value.device, dtype=torch.int64),
            python_indexing=False,
            reusable=ReusableUpdate(torch.empty_like(value), gate),
        )
        residual_kernels.apply_residual_add(value.view(64, 64), updates)
    assert launches.calls == [
        "_sage_attention_2pp_kernel",
        "_residual_add_kernel",
    ]
    assert launches.current == 1


@pytest.mark.parametrize(("backend", "width"), [(amd, 18944), (nvidia, 65536)])
@pytest.mark.parametrize("rows", [4, 1024])
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_split_k_preparation_owns_device_context(launches, backend, width, rows, static, fail):
    launches.backend = "hip" if backend is amd else "cuda"
    launches.fail = fail
    launches.watch(int8_weight_triton, "rotate_quantize_split_k_kernel")
    launches.watch(int8_weight_triton, "quantize_split_k_rows_kernel")
    launches.watch(int8_weight_triton, "rotate_quantize_streaming_rows_kernel")
    with FakeTensorMode():
        value = torch.empty(rows, width, dtype=torch.bfloat16, device="cuda:0")
        input_scale = torch.empty((), dtype=torch.float32, device="cuda:0") if static else None
        error_context = (
            pytest.raises(RuntimeError, match="simulated kernel failure") if fail else nullcontext()
        )
        with error_context:
            qdata, scales = backend.prepare_input(value, 64, input_scale=input_scale)
            assert not fail
            assert qdata.device == value.device
            assert scales.device == value.device
    if not static and rows >= 1024:
        expected = ["rotate_quantize_streaming_rows_kernel"]
    else:
        expected = ["rotate_quantize_split_k_kernel"]
        if not static and not fail:
            expected.append("quantize_split_k_rows_kernel")
    assert launches.calls == expected
    assert launches.current == 1
