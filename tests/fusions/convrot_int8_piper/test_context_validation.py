"""K/V fusion validation uses metadata, including fake and empty-batch execution."""

import pytest
import torch
from _accelerators import forbid_device_probes
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels import piper_attention
from piper_kernels.fusions.convrot_int8_piper import key, value

_ = (key, piper_attention, value)


class _MetadataOnly(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if getattr(func, "namespace", None) == "piper_kernels":
            return func(*args, **(kwargs or {}))
        raise AssertionError(f"validation performed a tensor operation: {func}")


class _OutputOnly(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if (
            func is torch.ops.aten.new_empty.default
            or getattr(func, "namespace", None) == "piper_kernels"
        ):
            return func(*args, **(kwargs or {}))
        raise AssertionError(f"empty-batch path performed an unexpected tensor operation: {func}")


def _inputs(*, batch=2, device="cpu"):
    x = torch.empty(batch, 65, 256, device=device, dtype=torch.int8)
    xs = torch.empty(batch, 65, device=device)
    w = torch.empty(128, 256, device=device, dtype=torch.int8)
    ws = torch.empty(128, 1, device=device)
    return [x, xs, w, ws]


def _native_inputs(*, batch=2, device="cpu"):
    q = torch.empty(batch, 4, 128, 64, device=device, dtype=torch.int8)
    qs = torch.empty(batch, 4, 4, device=device)
    k = torch.empty(batch, 2, 128, 64, device=device, dtype=torch.int8)
    ks = torch.empty(batch, 2, 2, device=device)
    kc = torch.empty(batch, 2, 1, 64, device=device)
    v = torch.empty(batch, 2, 64, 128, device=device, dtype=torch.int8)
    mult, logs, mean = (
        torch.empty(batch, 2, 128, device=device),
        torch.empty(batch, 2, 128, device=device),
        torch.empty(batch, 2, 1, 64, device=device),
    )
    return [q, qs, k, ks, kc, v, mult, logs, mean, 65, 97, False, torch.bfloat16]


@pytest.mark.parametrize(
    "invalid",
    [
        "input_dtype",
        "scale_shape",
        "weight_shape",
        "weight_dtype",
        "weight_scale",
        "bias",
        "stride",
        "device",
        "heads",
        "causal",
    ],
)
def test_value_rejects_bad_metadata_without_tensor_operations(invalid):
    with FakeTensorMode():
        operands = _inputs(device="cuda:0")
        bias, head_dim, causal = None, 64, False
        if invalid == "input_dtype":
            operands[0] = operands[0].float()
        elif invalid == "scale_shape":
            operands[1] = torch.empty(2, 64, device="cuda:0")
        elif invalid == "weight_shape":
            operands[2] = torch.empty(128, 255, device="cuda:0", dtype=torch.int8)
        elif invalid == "weight_dtype":
            operands[2] = operands[2].float()
        elif invalid == "weight_scale":
            operands[3] = operands[3].half()
        elif invalid == "bias":
            bias = torch.empty(64, device="cuda:0")
        elif invalid == "stride":
            operands[0] = torch.empty(2, 65, 512, device="cuda:0", dtype=torch.int8)[..., ::2]
        elif invalid == "device":
            operands[1] = operands[1].to("meta")
        elif invalid == "heads":
            head_dim = 32
        elif invalid == "causal":
            causal = "invalid"
        with _MetadataOnly(), pytest.raises((ValueError, TypeError, RuntimeError)):
            torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
                *operands, bias, head_dim=head_dim, is_causal=causal
            )


@pytest.mark.parametrize(
    "invalid",
    [
        "key_dtype",
        "key_shape",
        "scale_shape",
        "key_center_shape",
        "value_shape",
        "mult_dtype",
        "log_shape",
        "mean_shape",
        "stride",
        "device",
        "length",
        "causal",
        "output_dtype",
    ],
)
def test_quantized_context_rejects_bad_metadata_without_tensor_operations(invalid):  # noqa: PLR0912
    with FakeTensorMode():
        operands = _native_inputs(device="cuda:0")
        if invalid == "key_dtype":
            operands[2] = operands[2].float()
        elif invalid == "key_shape":
            operands[2] = torch.empty(2, 3, 128, 64, device="cuda:0", dtype=torch.int8)
        elif invalid == "scale_shape":
            operands[3] = torch.empty(2, 2, 3, device="cuda:0")
        elif invalid == "key_center_shape":
            operands[4] = torch.empty(2, 2, 2, 64, device="cuda:0")
        elif invalid == "value_shape":
            operands[5] = operands[5].transpose(2, 3).contiguous()
        elif invalid == "mult_dtype":
            operands[6] = operands[6].half()
        elif invalid == "log_shape":
            operands[7] = torch.empty(1, device="cuda:0")
        elif invalid == "mean_shape":
            operands[8] = torch.empty(1, device="cuda:0")
        elif invalid == "stride":
            operands[6] = torch.empty(2, 2, 256, device="cuda:0")[..., ::2]
        elif invalid == "device":
            operands[3] = operands[3].to("meta")
        elif invalid == "length":
            operands[10] = 0
        elif invalid == "causal":
            operands[11] = True
        elif invalid == "output_dtype":
            operands[12] = torch.float32
        with _MetadataOnly(), pytest.raises((ValueError, TypeError, RuntimeError)):
            torch.ops.piper_kernels.piper_attention_from_quantized.default(*operands)


def test_inference_only_ops_reject_backward():
    with FakeTensorMode():
        operands = _inputs(device="cpu")
        operands[3].requires_grad_()
        value_out = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
            *operands, None, head_dim=64, is_causal=False
        )
        with pytest.raises(RuntimeError, match="no autograd formula"):
            value_out[1].sum().backward()

        native = _native_inputs(device="cpu")
        native[6].requires_grad_()
        attention_out = torch.ops.piper_kernels.piper_attention_from_quantized.default(*native)
        with pytest.raises(RuntimeError, match="no autograd formula"):
            attention_out.float().sum().backward()


def test_quantized_context_rejects_mixed_qk_granularities():
    with FakeTensorMode():
        operands = _native_inputs(device="cuda:0")
        # Per-row Q scales beside K64-group K scales.
        operands[1] = torch.empty(2, 4, 128, device="cuda:0")
        with _MetadataOnly(), pytest.raises(ValueError, match="share one granularity"):
            torch.ops.piper_kernels.piper_attention_from_quantized.default(*operands)


@pytest.mark.parametrize("number", [0.0, -1.0, float("nan"), float("inf")])
def test_tensor_contents_remain_caller_preconditions(number):
    operands = _native_inputs()
    for index in (1, 3, 4, 6, 7, 8):
        operands[index].fill_(number)
    with FakeTensorMode() as mode:
        fake_ops = [mode.from_tensor(x) if isinstance(x, torch.Tensor) else x for x in operands]
        with _MetadataOnly():
            out = torch.ops.piper_kernels.piper_attention_from_quantized.default(*fake_ops)
        assert out.shape == (2, 4, 65, 64)
        projection = _inputs()
        projection[1].fill_(number)
        projection[3].fill_(number)
        fake_proj = [mode.from_tensor(x) for x in projection]
        with _MetadataOnly():
            val_out = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
                *fake_proj, None, head_dim=64, is_causal=False
            )
        assert val_out[0].shape == (2, 2, 64, 128)
        assert val_out[3].shape == (2, 2, 1, 64)


@pytest.mark.parametrize("batch", [0, 2])
def test_fake_outputs_only_and_empty_execution_skips_target(monkeypatch, batch):
    forbid_device_probes(monkeypatch, "metadata path probed hardware")
    with FakeTensorMode():
        operands = _inputs(batch=batch, device="cuda:0")
        cos = torch.empty(65, 48, device="cuda:0")
        norm = torch.empty(64, device="cuda:0", requires_grad=True)
        with torch.no_grad(), _OutputOnly():
            prepared_key = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
                *operands, norm, cos, cos, 1e-5, head_dim=64, qk_quantization="per_warp"
            )
            prepared_value = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
                *operands, head_dim=64, is_causal=False
            )
            assert prepared_key[0].shape == (batch, 2, 128, 64)
            assert prepared_key[2].shape == (batch, 2, 1, 64)
            assert prepared_value[0].shape == (batch, 2, 64, 128)
            assert prepared_value[3].shape == (batch, 2, 1, 64)
        native = _native_inputs(batch=batch, device="cuda:0")
        with _OutputOnly():
            assert torch.ops.piper_kernels.piper_attention_from_quantized.default(
                *native
            ).shape == (batch, 4, 65, 64)
    if batch == 0:
        cpu_operands = _inputs(batch=0, device="cpu")
        cpu_cos = torch.empty(65, 48, device="cpu")
        cpu_norm = torch.empty(64, device="cpu", requires_grad=True)
        cpu_native = _native_inputs(batch=0, device="cpu")
        with torch.no_grad(), _OutputOnly():
            assert (
                torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
                    *cpu_operands,
                    cpu_norm,
                    cpu_cos,
                    cpu_cos,
                    1e-5,
                    head_dim=64,
                    qk_quantization="per_warp",
                )[0].numel()
                == 0
            )
            assert (
                torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
                    *cpu_operands, head_dim=64, is_causal=False
                )[0].numel()
                == 0
            )
            assert (
                torch.ops.piper_kernels.piper_attention_from_quantized.default(*cpu_native).numel()
                == 0
            )
