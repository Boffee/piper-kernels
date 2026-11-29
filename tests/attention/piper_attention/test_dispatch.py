"""Dispatch device-context checks for Piper Attention."""

import pytest
import torch
from _accelerators import mock_cuda_target, uint8_int8_mma_available
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels import piper_attention
from piper_kernels.attention.piper_attention import _quantization as piper_quantization
from piper_kernels.attention.piper_attention._nvidia import triton as piper_attention_backend


def _inputs(device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query = torch.randn(1, 2, 16, 64, device=device, dtype=torch.float16)
    return query, torch.randn_like(query), torch.randn_like(query)


def test_native_mixed_int8_hook_uses_query_device_before_preprocessing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    guarded_devices: list[torch.device] = []

    class PreprocessingReachedError(RuntimeError):
        pass

    class DeviceGuard:
        def __init__(self, device: torch.device) -> None:
            guarded_devices.append(device)

        def __enter__(self) -> None:
            events.append("device-enter")

        def __exit__(self, *_args: object) -> None:
            events.append("device-exit")

    def record_hook() -> None:
        events.append("hook")

    def stop_at_preprocessing(*_args: object, **_kwargs: object) -> None:
        events.append("preprocessing")
        raise PreprocessingReachedError

    mock_cuda_target(monkeypatch, (8, 0))
    monkeypatch.setattr(torch.cuda, "device", DeviceGuard)
    monkeypatch.setattr(
        piper_attention_backend,
        "install_uint8_int8_dot_hook",
        record_hook,
    )
    monkeypatch.setattr(
        piper_quantization,
        "prepare_chunk_centered_key",
        stop_at_preprocessing,
    )
    with FakeTensorMode():
        query, key, value = _inputs("cuda:0")
    plan = piper_attention_backend.default_execution_plan(
        query,
        True,
    )

    with pytest.raises(PreprocessingReachedError):
        piper_attention_backend._prepare_piper_attention(
            query,
            key,
            value,
            64**-0.5,
            True,
            execution_plan=plan,
        )

    assert guarded_devices == [query.device]
    assert events == ["device-enter", "hook", "preprocessing", "device-exit"]


@pytest.mark.gpu
@pytest.mark.skipif(
    not uint8_int8_mma_available(),
    reason="requires NVIDIA SM8x or consumer Blackwell SM12x mixed-sign MMAv2",
)
def test_gpu_native_mixed_int8_hook_uses_query_device_before_preprocessing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import triton  # noqa: PLC0415 - GPU-only hook inspection keeps CPU collection Triton-free

    events: list[str] = []
    guarded_devices: list[torch.device] = []
    saw_hook_before_kernel = False
    original_device = torch.cuda.device

    class DeviceGuard:
        def __init__(self, device: torch.device) -> None:
            guarded_devices.append(torch.device(device))
            self._inner = original_device(device)

        def __enter__(self) -> None:
            events.append("device-enter")
            return self._inner.__enter__()

        def __exit__(self, *args: object) -> None:
            events.append("device-exit")
            return self._inner.__exit__(*args)

    def observe_launch(_metadata: object) -> None:
        nonlocal saw_hook_before_kernel
        if not saw_hook_before_kernel:
            assert events[-1:] == ["device-enter"]
            assert triton.knobs.runtime.add_stages_inspection_hook is not None
            saw_hook_before_kernel = True

    monkeypatch.setattr(triton.knobs.runtime, "add_stages_inspection_hook", None)
    monkeypatch.setattr(torch.cuda, "device", DeviceGuard)
    query = torch.randn(1, 2, 16, 64, device="cuda", dtype=torch.float16)
    key = torch.randn_like(query)
    value = torch.randn_like(query)

    triton.knobs.runtime.launch_enter_hook.add(observe_launch)
    try:
        with torch.no_grad():
            output = piper_attention(query, key, value, is_causal=True)
    finally:
        triton.knobs.runtime.launch_enter_hook.remove(observe_launch)

    assert torch.isfinite(output).all()
    assert saw_hook_before_kernel
    assert query.device in guarded_devices
    assert events[0] == "device-enter"
    assert events[-1] == "device-exit"
    assert triton.knobs.runtime.add_stages_inspection_hook is not None
