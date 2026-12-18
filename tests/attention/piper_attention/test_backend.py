"""Dense Piper target selection and fake execution must use metadata only."""

import sys

import pytest
import torch
from _accelerators import (
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import piper_attention
from piper_kernels.attention._piper import dispatch as _dispatch
from piper_kernels.attention._piper._amd import backend as _amd_backend
from piper_kernels.attention._piper._nvidia import backend as _nvidia_backend


class _CustomOpRecorder(TorchDispatchMode):
    def __init__(self) -> None:
        self.ops: list[object] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func)
        return func(*args, **(kwargs or {}))


def _assert_fake_cuda_emits_custom_op() -> None:
    with (
        forbid_triton_driver("fake dispatch must not launch Triton"),
        FakeTensorMode(),
        _CustomOpRecorder() as recorder,
    ):
        query = torch.empty(1, 16, 2, 64, device="cuda:0", dtype=torch.bfloat16)
        output = piper_attention(query, query, query)
        assert output.shape == query.shape
        assert output.dtype == query.dtype
        assert output.device == query.device
    assert torch.ops.piper_kernels.piper_attention.default in recorder.ops


@pytest.mark.parametrize("architecture", ["gfx1200", "gfx1201", "gfx942", "gfx1100", "sm120", None])
@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_amd_target_gate(monkeypatch, architecture, platform):
    # Enter FakeTensorMode before stubbing sys.platform (Python 3.14 lazy ctypes.util import).
    with FakeTensorMode():
        query = torch.empty(1, 16, 2, 128, device="cuda:0", dtype=torch.bfloat16)
    monkeypatch.setattr(sys, "platform", platform)
    mock_rocm_target(monkeypatch, architecture)
    target = AcceleratorTarget("hip", architecture)
    expected_native = platform in ("linux", "win32") and architecture in ("gfx1200", "gfx1201")
    assert _dispatch.supports_target(target) is expected_native
    assert _dispatch.select_attention_backend(query, target=target) is (
        _amd_backend.BACKEND if expected_native else None
    )


@pytest.mark.parametrize(
    ("architecture", "capability", "expected_native"),
    [
        ("sm75", (7, 5), False),
        ("sm80", (8, 0), True),
        ("sm86", (8, 6), True),
        ("sm89", (8, 9), True),
        ("sm90", (9, 0), False),
        ("sm100", (10, 0), False),
        ("sm120", (12, 0), True),
        ("sm121", (12, 1), True),
    ],
)
def test_nvidia_target_gate(monkeypatch, architecture, capability, expected_native):
    with FakeTensorMode():
        query = torch.empty(1, 16, 2, 128, device="cuda:0", dtype=torch.bfloat16)
    mock_cuda_target(monkeypatch, capability)
    target = AcceleratorTarget("cuda", architecture)
    assert _dispatch.supports_target(target) is expected_native
    assert _dispatch.select_attention_backend(query, target=target) is (
        _nvidia_backend.BACKEND if expected_native else None
    )


def test_cpu_rejected_and_meta_supported(monkeypatch):
    forbid_device_probes(monkeypatch, "CPU/meta execution must not inspect hardware")
    torch.manual_seed(7)
    cpu_q, cpu_k, cpu_v = [
        torch.randn(1, 8, 2, 64, device="cpu", dtype=torch.bfloat16) for _ in range(3)
    ]
    with (
        forbid_triton_driver("CPU rejection must not launch Triton"),
        pytest.raises(ValueError, match="requires a supported"),
    ):
        piper_attention(cpu_q, cpu_k, cpu_v)

    meta_q = torch.empty(1, 8, 2, 64, device="meta", dtype=torch.bfloat16)
    with (
        forbid_triton_driver("meta execution must not launch Triton"),
        _CustomOpRecorder() as rec,
    ):
        output = piper_attention(meta_q, meta_q, meta_q)
    assert torch.ops.piper_kernels.piper_attention.default in rec.ops
    assert output.shape == meta_q.shape
    assert output.dtype == meta_q.dtype
    assert output.device == meta_q.device


def test_fake_execution_and_empty_batch_do_not_launch_backend(monkeypatch):
    forbid_device_probes(monkeypatch, "fake execution must not inspect hardware")
    with forbid_triton_driver("fake execution must not launch kernels"):
        _assert_fake_cuda_emits_custom_op()

        meta_empty = torch.empty(0, 65, 6, 64, device="meta", dtype=torch.bfloat16)
        assert piper_attention(meta_empty, meta_empty, meta_empty).shape == meta_empty.shape

        cpu_empty = torch.empty(0, 65, 6, 64, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="requires a supported"):
            piper_attention(cpu_empty, cpu_empty, cpu_empty)

        with FakeTensorMode():
            cpu_fake = torch.empty(1, 16, 2, 64, device="cpu", dtype=torch.bfloat16)
            with pytest.raises(ValueError, match="requires a supported"):
                piper_attention(cpu_fake, cpu_fake, cpu_fake)

            query = torch.empty(2, 6, 193, 128, device="cuda:0", dtype=torch.bfloat16).transpose(
                1, 2
            )
            key = torch.empty(2, 257, 2, 128, device="cuda:0", dtype=query.dtype)
            output, lse = torch.ops.piper_kernels.piper_attention.default(
                query, key, key, 128**-0.5, False
            )
            assert output.shape == query.shape
            assert output.dtype == query.dtype
            assert output.is_contiguous()
            assert lse.shape == (0,)
            assert lse.dtype is torch.float32

            empty = torch.empty(0, 65, 6, 64, device="cuda:0", dtype=torch.bfloat16)
            empty_out, _ = torch.ops.piper_kernels.piper_attention.default(
                empty, empty, empty, 64**-0.5, False
            )
            assert empty_out.shape == empty.shape


def test_direct_custom_op_rejects_cpu_and_unsupported_gpu(monkeypatch):
    cpu_q = torch.zeros(1, 5, 3, 64, dtype=torch.float16)
    cpu_k = torch.zeros(1, 7, 1, 64, dtype=cpu_q.dtype)
    with (
        forbid_triton_driver("CPU custom op rejection must not launch Triton"),
        pytest.raises(ValueError, match="requires a supported"),
    ):
        torch.ops.piper_kernels.piper_attention.default(cpu_q, cpu_k, cpu_k, 64**-0.5, False)

    mock_cuda_target(monkeypatch, (7, 5))
    assert not _dispatch.supports_target(AcceleratorTarget("cuda", "sm75"))
