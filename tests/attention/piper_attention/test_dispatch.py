"""Dispatch device-context checks for Piper Attention."""

import pytest
import torch
from _accelerators import uint8_int8_mma_available

from piper_kernels import piper_attention


@pytest.mark.gpu
@pytest.mark.skipif(
    not uint8_int8_mma_available(),
    reason="requires NVIDIA SM8x or consumer Blackwell SM12x mixed-sign MMAv2",
)
def test_native_mixed_int8_hook_uses_query_device_before_preprocessing(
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
