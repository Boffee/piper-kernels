"""Launch integration tests requiring the optional linear dependencies."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import triton
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.experimental.gluon.nvidia import hopper

from piper_kernels import _residual
from piper_kernels._residual import kernels as residual_kernels
from piper_kernels._triton import runtime
from piper_kernels.ops._linear.convrot.int8 import (
    dispatch as int8_dispatch,
)
from piper_kernels.ops._linear.convrot.int8 import kernels as linear_int8_triton
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend_mod
from piper_kernels.ops._linear.convrot.int8._nvidia import backend as nvidia_backend_mod
from piper_kernels.weights._convrot import triton as rotation
from piper_kernels.weights._convrot.int8 import triton as int8_weight_triton

amd = int8_dispatch.LinearBackend(amd_backend_mod.BACKEND)
nvidia = int8_dispatch.LinearBackend(nvidia_backend_mod.BACKEND)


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


def test_runtime_supports_device_accepts_supported_noncurrent_gpu(launches):
    assert runtime.supports_device(torch.device("cuda:0"))
    assert launches.queries == [0]
    assert launches.current == 1


@pytest.mark.parametrize("operation", ["prepare_input", "add_", "addmm_"])
def test_noncurrent_gpu_operations_own_device_context(launches, operation, monkeypatch):
    launches.arch = 75
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 5))
    for module, name in (
        (rotation, "convrot_rotate_groups_kernel"),
        (int8_weight_triton, "convrot_int8_rotate_quantize_rows_kernel"),
        (int8_weight_triton, "convrot_int8_quantize_rows_kernel"),
        (int8_weight_triton, "convrot_int8_requantize_update_rows_kernel"),
    ):
        launches.watch(module, name)
    with FakeTensorMode():
        value = torch.empty(2, 256, device="cuda:0")
        qdata = torch.empty_like(value, dtype=torch.int8)
        scale = torch.empty(2, 1, device=value.device)
        if operation == "prepare_input":
            with pytest.raises(ValueError, match="optimized linear is unavailable"):
                int8_dispatch.require_linear_backend(value).prepare_input(value, 256)
            assert launches.calls == []
            assert launches.current == 1
            launches.arch = 80
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (8, 0))
            int8_dispatch.require_linear_backend(value).prepare_input(value, 256)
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
    assert launches.calls == (
        ["convrot_int8_rotate_quantize_rows_kernel"]
        if operation == "prepare_input"
        else ["convrot_rotate_groups_kernel", "convrot_int8_requantize_update_rows_kernel"]
    )
    assert launches.current == 1


@pytest.mark.parametrize("width", [128, 768])
@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_fused_int8_merge_restores_device_after_all_passes(launches, width, fail, backend):
    launches.fail = fail
    launches.backend = backend
    for name in ("convrot_int8_merge_lora_tiles_kernel", "convrot_int8_reduce_row_scales_kernel"):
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
    expected = ["convrot_int8_merge_lora_tiles_kernel"]
    if width > 128 and not fail:
        expected += [
            "convrot_int8_reduce_row_scales_kernel",
            "convrot_int8_merge_lora_tiles_kernel",
        ]
    assert launches.calls == expected
    assert launches.current == 1


@pytest.mark.parametrize("backend", [nvidia, amd])
@pytest.mark.parametrize("fail", [False, True])
def test_prepared_paired_projection_owns_context_for_all_launches(launches, backend, fail):
    launches.backend = "hip" if backend is amd else "cuda"
    launches.fail = fail
    launches.watch(linear_int8_triton, "int8_gemm_kernel")
    if backend is nvidia:
        launches.watch(linear_int8_triton, "int8_dynamic_m_gemm_kernel")
    else:
        launches.watch(amd_backend_mod.launch, "int8_paired_gemm_amd_kernel")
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
    launches.watch(linear_int8_triton, "int8_gemm_kernel")
    launches.watch(residual_kernels, "residual_add_kernel")
    if backend is nvidia:
        launches.watch(linear_int8_triton, "int8_dynamic_m_gemm_kernel")
        for name in (
            "int8_residual_gemm_kernel",
            "int8_dynamic_m_residual_gemm_nvidia_kernel",
        ):
            launches.watch(nvidia_backend_mod.launch, name)
    else:
        launches.watch(amd_backend_mod.launch, "int8_residual_gemm_amd_kernel")
    with FakeTensorMode():
        value = torch.empty(129, 256, dtype=torch.int8, device="cuda:0")
        scale = torch.empty(129, device=value.device)
        weight = torch.empty(256, 256, dtype=torch.int8, device=value.device)
        weight_scale = torch.empty(256, 1, device=value.device)
        base = torch.empty(129, 256, dtype=dtype, device=value.device)
        gate = torch.empty(3, 256, dtype=dtype, device=value.device)
        indices = torch.empty(129, dtype=torch.int64, device=value.device)
        reusable = _residual.ReusableUpdate(torch.empty_like(base), gate)
        residual = _residual.ResidualAdd(base, gate, indices, True, reusable)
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
            assert launches.calls == ["int8_residual_gemm_amd_kernel"]
        else:
            expected = ["int8_gemm_kernel"]
            if not fail:
                expected.append("residual_add_kernel")
            assert launches.calls == expected
    elif dtype is torch.bfloat16:
        assert len(launches.calls) == 1
        assert launches.calls[0] in (
            "int8_residual_gemm_kernel",
            "int8_dynamic_m_residual_gemm_nvidia_kernel",
        )
    else:
        assert len(launches.calls) == (1 if fail else 2)
        if not fail:
            assert launches.calls[1] == "residual_add_kernel"
    assert launches.current == 1


@pytest.mark.parametrize("fail", [False, True])
def test_sm120_tma_projections_and_residual_own_device_context(launches, monkeypatch, fail):
    launches.fail = fail
    descriptor_contexts = []

    real_validate_block_shape = hopper.validate_block_shape

    def record_descriptor_context(block_shape):
        assert launches.current == 0
        descriptor_contexts.append(launches.current)
        return real_validate_block_shape(block_shape)

    monkeypatch.setattr(hopper, "validate_block_shape", record_descriptor_context)
    launches.watch(nvidia_backend_mod.launch, "int8_tma_gemm_nvidia_kernel")
    launches.watch(nvidia_backend_mod.launch, "int8_tma_residual_gemm_nvidia_kernel")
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
        residual = _residual.ResidualAdd(
            base, gate, indices, True, _residual.ReusableUpdate(torch.empty_like(base), gate)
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
    assert launches.calls == ["int8_tma_gemm_nvidia_kernel", "int8_tma_residual_gemm_nvidia_kernel"]
    assert launches.current == 1


def test_fusion_epilogue_launcher_owns_context(launches):
    launches.watch(residual_kernels, "residual_add_kernel")
    with FakeTensorMode():
        value = torch.empty(1, 1, 64, 64, device="cuda:0")
        gate = torch.empty(1, 64, device=value.device)
        updates = _residual.ResidualAdd(
            base=value,
            gate=gate,
            gate_indices=torch.empty(64, device=value.device, dtype=torch.int64),
            python_indexing=False,
            reusable=_residual.ReusableUpdate(torch.empty_like(value), gate),
        )
        _residual.apply_residual_add_triton(value.view(64, 64), updates)
    assert launches.calls == ["residual_add_kernel"]
    assert launches.current == 1


@pytest.mark.parametrize(("backend", "width"), [(amd, 36864), (nvidia, 65536)])
@pytest.mark.parametrize("rows", [4, 1024])
@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_split_k_preparation_owns_device_context(launches, backend, width, rows, static, fail):
    launches.backend = "hip" if backend is amd else "cuda"
    launches.fail = fail
    launches.watch(int8_weight_triton, "convrot_int8_rotate_quantize_split_k_kernel")
    launches.watch(int8_weight_triton, "convrot_int8_quantize_split_k_rows_kernel")
    launches.watch(int8_weight_triton, "convrot_int8_rotate_quantize_streaming_rows_kernel")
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
        expected = ["convrot_int8_rotate_quantize_streaming_rows_kernel"]
    else:
        expected = ["convrot_int8_rotate_quantize_split_k_kernel"]
        if not static and not fail:
            expected.append("convrot_int8_quantize_split_k_rows_kernel")
    assert launches.calls == expected
    assert launches.current == 1
