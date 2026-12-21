"""Tests for shared accelerator gates and hardware-probe test helpers."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import triton
import triton.runtime.jit as triton_jit
from _accelerators import (
    exact_sm120_available,
    forbid_device_probes,
    forbid_triton_driver,
    mock_cuda_target,
    mock_rocm_target,
    mock_triton_driver,
    rocm_fences_only_lds,
    sm80_plus_available,
)
from _oracles import InputCastCounter, make_rope, standard_dtype_tolerance
from _triton_inspection import capture_triton_launch_metadata, capture_triton_launches


@pytest.mark.parametrize("hip", [None, "test"])
def test_sm120_gate_distinguishes_rocm_from_cuda(monkeypatch, hip):
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(gcnArchName="gfx1201"),
    )
    assert exact_sm120_available() is (hip is None)
    assert sm80_plus_available() is (hip is None)


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((7, 5), False),
        ((8, 0), True),
        ((8, 7), False),
        ((8, 9), True),
        ((9, 0), False),
        ((12, 0), True),
        ((12, 1), True),
    ],
)
def test_sm80_plus_gate_checks_capability(monkeypatch, capability, expected):
    mock_cuda_target(monkeypatch, capability)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert sm80_plus_available() is expected


def test_target_mocks_accept_zero_or_one_device_args_and_stub_device_guard(monkeypatch):
    cuda_probe = mock_cuda_target(monkeypatch, (8, 9))
    assert torch.version.hip is None
    assert torch.cuda.get_device_capability() == (8, 9)
    assert torch.cuda.get_device_capability(torch.device("cuda:0")) == (8, 9)
    assert cuda_probe.call_count == 2
    with torch.cuda.device(torch.device("cuda:0")):
        pass

    rocm_probe = mock_rocm_target(monkeypatch, "gfx1201")
    assert torch.version.hip == "7.0"
    props = torch.cuda.get_device_properties()
    assert props.gcnArchName == "gfx1201"
    assert (props.major, props.minor) == (12, 0)
    assert torch.cuda.get_device_properties(torch.device("cuda:0")).gcnArchName == "gfx1201"
    assert rocm_probe.call_count == 2
    mock_rocm_target(monkeypatch, "gfx1036")
    props_1036 = torch.cuda.get_device_properties()
    assert (props_1036.major, props_1036.minor) == (10, 3)
    with torch.cuda.device(torch.device("cuda:0")):
        pass


def test_mock_rocm_target_does_not_enable_rocm_only_fence_assertion_on_cuda(monkeypatch):
    on_rocm_build = torch.version.hip is not None
    mock_rocm_target(monkeypatch, "gfx1201")
    if not on_rocm_build:
        assert not rocm_fences_only_lds()


def test_forbid_device_probes_and_triton_driver_mock(monkeypatch):
    probe = forbid_device_probes(monkeypatch, "no probe")
    with pytest.raises(AssertionError, match="no probe"):
        torch.cuda.get_device_capability(torch.device("cuda:0"))
    with pytest.raises(AssertionError, match="no probe"):
        torch.cuda.get_device_properties(torch.device("cuda:0"))
    assert probe.call_count == 2

    with forbid_triton_driver("no triton") as guard:
        with pytest.raises(AssertionError, match="no triton"):
            triton_jit.driver.active.get_current_device()
        assert guard.call_count == 1

    mock_triton_driver(monkeypatch, backend="cuda", arch=120, device_index=1)
    assert triton.runtime.driver.active.get_active_torch_device() == torch.device("cuda:1")
    target = triton.runtime.driver.active.get_current_target()
    assert (target.backend, target.arch) == ("cuda", 120)
    with torch.cuda.device(torch.device("cuda:1")):
        pass


@pytest.mark.parametrize("helper", ["forbid_device_probes", "mock_cuda_target", "mock_rocm_target"])
def test_probe_mocks_do_not_poison_dynamo_trace_rules(helper: str) -> None:
    """Priming trace_rules before mocking torch.cuda.* keeps Dynamo lookup intact in fresh procs."""
    tests_dir = Path(__file__).resolve().parent
    script = (
        f"import sys; sys.path.insert(0, {str(tests_dir)!r}); "
        "import pytest, torch; "
        "import _accelerators as acc; "
        "mp = pytest.MonkeyPatch(); "
        f"getattr(acc, {helper!r})(mp); "
        "from torch._subclasses.fake_tensor import FakeTensorMode; "
        "FakeTensorMode(); "
        "mp.undo(); "
        "import torch._dynamo.trace_rules as tr; "
        "cap = tr.lookup(torch.cuda.get_device_capability).__name__; "
        "props = tr.lookup(torch.cuda.get_device_properties).__name__; "
        "assert (cap, props) == ('TorchInGraphFunctionVariable', 'TorchInGraphFunctionVariable')"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_capture_triton_launches_chains_nests_and_cleans_up_on_error() -> None:
    hook_chain = triton.knobs.runtime.launch_enter_hook
    baseline = len(hook_chain.calls)

    def _emit(name: str, fn: str) -> None:
        hook_chain(SimpleNamespace(get=lambda: {"name": name, "function": fn}))

    with capture_triton_launches() as outer_names:
        _emit("k1", "f1")
        with capture_triton_launch_metadata() as inner_meta:
            _emit("k2", "f2")
        _emit("k3", "f3")

    assert outer_names == ["k1", "k2", "k3"]
    assert inner_meta == [{"name": "k2", "function": "f2"}]
    assert len(hook_chain.calls) == baseline

    with pytest.raises(RuntimeError, match="boom"), capture_triton_launches():
        raise RuntimeError("boom")
    assert len(hook_chain.calls) == baseline


def test_shared_oracle_utilities() -> None:
    cos, sin = make_rope(8, 16, device="cpu", dtype=torch.float32)
    assert cos.shape == (8, 16)
    assert sin.shape == (8, 16)
    torch.testing.assert_close(cos.pow(2) + sin.pow(2), torch.ones_like(cos))

    assert standard_dtype_tolerance(torch.bfloat16) == (1e-2, 1e-2)
    assert standard_dtype_tolerance(torch.float16) == (2e-3, 2e-3)
    assert standard_dtype_tolerance(torch.float32) == (1e-5, 1e-5)

    x = torch.randn(4, 4, dtype=torch.bfloat16)
    with InputCastCounter(x) as counter:
        _ = x.float()
        _ = (x + 1.0).float()
    assert counter.count == 1
