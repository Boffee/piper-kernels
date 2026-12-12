"""Cold-import isolation: torchao-free, lazy DTensor, zero CUDA probes, and CPU rejection."""

import subprocess
import sys
from pathlib import Path


def test_portable_suite_collects_without_torchao():
    """Verify cold package/weights/ops/attention imports stay torchao-free and device-free."""
    script = """
import builtins
import importlib.abc
import importlib.util
import json
import sys


class WithoutTorchAO(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torchao" or fullname.startswith("torchao."):
            raise ModuleNotFoundError("TorchAO intentionally unavailable", name="torchao")


sys.meta_path.insert(0, WithoutTorchAO())

original_import = builtins.__import__
original_find_spec = importlib.util.find_spec


def guarded_import(name, *args, **kwargs):
    if name == "torchao" or name.startswith("torchao."):
        raise ModuleNotFoundError(f"{name} intentionally unavailable", name=name)
    return original_import(name, *args, **kwargs)


def guarded_find_spec(name, *args, **kwargs):
    if name == "torchao" or name.startswith("torchao."):
        return None
    return original_find_spec(name, *args, **kwargs)


builtins.__import__ = guarded_import
importlib.util.find_spec = guarded_find_spec

import torch
import torch.nn.functional as F

def _forbid_probe(*_args, **_kwargs):
    raise AssertionError("cold import must not probe or initialize CUDA")

torch.cuda.get_device_capability = _forbid_probe
torch.cuda.get_device_properties = _forbid_probe

# 1. Weights meta-only probing must not initialize CUDA or import DTensor.
from piper_kernels.weights import (
    ConvRotInt8Tensor,
    ConvRotTrellisTensor,
    decode_weight_metadata,
    encode_weight_metadata,
)

trellis = ConvRotTrellisTensor.from_storage(
    {
        "bitstreams": torch.empty((4 * 4 * 12,), dtype=torch.uint8, device="meta"),
        "block_scales": torch.empty((4, 4), dtype=torch.uint8, device="meta"),
        "scale": torch.empty((4, 1), dtype=torch.float32, device="meta"),
        "row_offsets": torch.empty((5,), dtype=torch.int32, device="meta"),
        "act_per_tensor_scale": torch.empty((), dtype=torch.float32, device="meta"),
    },
    {"block_size": 16, "group_size": 16, "dtype": torch.bfloat16},
)
spec = decode_weight_metadata(json.loads(json.dumps(encode_weight_metadata(trellis))))
assert spec.weight_type is ConvRotTrellisTensor
cpu_offsets = torch.arange(0, 5 * 12, 12, dtype=torch.int32)
trellis.validate_cpu_slots({"row_offsets": cpu_offsets})
t_plan = trellis.row_slice_plan(1, 3, cpu_slots={"row_offsets": cpu_offsets})
assert t_plan.slots["act_per_tensor_scale"] is None
t_active = trellis.empty_active(ConvRotInt8Tensor, device="meta")
assert isinstance(t_active, ConvRotInt8Tensor) and t_active.act_per_tensor_scale is not None
assert not torch.cuda.is_initialized()

# 2. Ops (ffn, moe_ffn) stay lazy wrt DTensor and avoid CUDA probes.
from piper_kernels.ops import PreparedActivation, ffn, moe_ffn, prepare_input

assert PreparedActivation.__name__ == "PreparedActivation"
assert not any(
    mod == "torch.distributed.tensor" or mod.startswith("torch.distributed.tensor.")
    for mod in sys.modules
), "unexpected eager import of torch.distributed.tensor"

# 3. Top-level package and attention public surfaces import cleanly without torchao or probes.
import piper_kernels
import piper_kernels.attention  # noqa: F401
import piper_kernels.cache  # noqa: F401
import piper_kernels.collectives  # noqa: F401

assert hasattr(torch.ops.piper_kernels, "convrot_int8_prepare_input")
assert not torch.cuda.is_initialized()

# 4. CPU quantized compute rejects cleanly without mutating inputs/outputs.
weight = ConvRotInt8Tensor.from_quantized(
    torch.ones(7, 32, dtype=torch.int8),
    torch.ones(7, 1),
    group_size=16,
    logical_dtype=torch.float32,
)
for call in (
    lambda: F.linear(torch.ones(2, 32), weight),
    lambda: prepare_input(torch.ones(2, 32), weight),
    lambda: weight.add_(torch.ones(7, 32)),
    lambda: weight.addmm_(torch.ones(7, 2), torch.ones(2, 32)),
):
    try:
        call()
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on CPU compute")
assert not torch.cuda.is_initialized()
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
