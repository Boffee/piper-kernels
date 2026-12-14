"""Shared linear, FFN, and convolution workloads across accelerator backends."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Literal, Protocol, cast

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget

from .cases import Conv3DCase, FFNCase, LinearCase
from .inputs import normal_tensor, sample_indices
from .providers import Implementation, Operation
from .quality import QualityCheck, QualityMetrics, measure_quality, validate_output_metadata

# Optional format and kernel imports stay inside the selected implementation.
# ruff: noqa: PLC0415

type WeightFormat = Literal["torch", "convrot_int8"]
_FORMATS: tuple[WeightFormat, ...] = ("torch", "convrot_int8")
_CPU = torch.device("cpu")


class _Int8Reference(Protocol):
    def linear(
        self,
        input: torch.Tensor,  # noqa: A002
        weight_qdata: torch.Tensor,
        weight_scale: torch.Tensor,
        group_size: int,
        bias: torch.Tensor | None = None,
        *,
        activation_fn: str | None = None,
    ) -> torch.Tensor: ...

    def prepare_input(
        self,
        input: torch.Tensor,  # noqa: A002
        group_size: int,
        input_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


def _int8_reference() -> _Int8Reference:
    from piper_kernels.ops._linear.convrot.int8 import reference

    return reference


def _group_size(width: int) -> int:
    return next(group for group in (256, 64, 16) if width % group == 0)


def _support(
    format_name: WeightFormat, device: torch.device, *, convolution: bool = False
) -> str | None:
    if format_name == "torch":
        return None
    if device.type != "cuda" or not torch.cuda.is_available():
        return "native implementation requires a supported CUDA or ROCm accelerator"
    target = AcceleratorTarget.from_device(device)
    if convolution:
        from piper_kernels.ops._conv3d.convrot.int8._amd.tuning import (
            resolve_arch_tuning as resolve_amd_conv3d,
        )
        from piper_kernels.ops._conv3d.convrot.int8._nvidia.tuning import (
            resolve_arch_tuning as resolve_nv_conv3d,
        )

        supported = (resolve_nv_conv3d(target) or resolve_amd_conv3d(target)) is not None
    else:
        from piper_kernels.ops._linear.convrot.int8._amd.tuning import (
            resolve_arch_tuning as resolve_amd_linear,
        )
        from piper_kernels.ops._linear.convrot.int8._nvidia.tuning import (
            resolve_arch_tuning as resolve_nv_linear,
        )

        supported = (resolve_nv_linear(target) or resolve_amd_linear(target)) is not None
    return None if supported else "no native ConvRot INT8 backend for this accelerator"


def _dense_weight(rows: int, columns: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    return normal_tensor((rows, columns), dtype=dtype, device=_CPU, seed=seed, scale=columns**-0.5)


def _pack_weight(
    weight: torch.Tensor, format_name: WeightFormat, device: torch.device
) -> torch.Tensor:
    if format_name == "torch":
        return weight.to(device)
    from piper_kernels.weights import ConvRotInt8Tensor

    return ConvRotInt8Tensor.from_hp(weight, group_size=_group_size(weight.shape[1])).to(device)


def _quantized_comparison(actual: torch.Tensor, expected: torch.Tensor) -> QualityMetrics:
    """Check implementation agreement separately from quantization's FP error."""
    metrics = measure_quality(actual, expected)
    metrics.validate(0.02, "portable quantized reference")
    return metrics


def _linear(case: LinearCase, device: torch.device, format_name: WeightFormat) -> Operation:
    dtype = getattr(torch, case.dtype)
    source = normal_tensor((case.rows, case.in_features), dtype=dtype, device=_CPU, seed=case.seed)
    dense = _dense_weight(case.out_features, case.in_features, dtype, case.seed + 1)
    bias = (
        normal_tensor((case.out_features,), dtype=dtype, device=_CPU, seed=case.seed + 2, scale=0.1)
        if case.bias
        else None
    )
    selected = sample_indices(case.rows, device=_CPU)
    expected = F.linear(
        source[selected].double(), dense.double(), None if bias is None else bias.double()
    )
    weight = _pack_weight(dense, format_name, device)
    quantized_expected = None
    if format_name == "convrot_int8":
        from piper_kernels.weights import ConvRotInt8Tensor

        packed = cast(ConvRotInt8Tensor, weight)
        quantized_expected = _int8_reference().linear(
            source[selected], packed.qdata.cpu(), packed.scale.cpu(), packed.group_size, bias
        )
    activation = source.to(device)
    device_bias = None if bias is None else bias.to(device)

    def check(actual: torch.Tensor) -> QualityCheck:
        validate_output_metadata(actual, (case.rows, case.out_features), dtype)
        sampled = actual[selected.to(device)].cpu().double()
        comparisons = {}
        if quantized_expected is not None:
            comparisons["portable_quantized_linear"] = _quantized_comparison(
                sampled, quantized_expected.double()
            )
        return QualityCheck(
            measure_quality(sampled, expected),
            "fp64_linear_from_original_weights",
            sampled.numel(),
            actual.numel(),
            0.05,
            comparisons,
        )

    return Operation(
        lambda: F.linear(activation, weight, device_bias),
        check,
        {
            "format": format_name,
            "activation_scaling": None if format_name == "torch" else "dynamic",
            "group_size": _group_size(case.in_features) if format_name == "convrot_int8" else None,
            "bias": case.bias,
        },
    )


def _ffn_reference(
    source: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, activation: str
) -> torch.Tensor:
    projected = F.linear(source.double(), gate_up.double())
    if activation == "gelu":
        activated = F.gelu(projected, approximate="tanh")
    else:
        gate, up = projected.chunk(2, dim=-1)
        activated = F.silu(gate) * up
    return F.linear(activated, down.double())


def _int8_ffn_reference(
    source: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, activation: str
) -> torch.Tensor:
    """Chain portable W8A8 projections with the fused FFN's FP32 activation boundary."""
    from piper_kernels.weights import ConvRotInt8Tensor

    reference = _int8_reference()
    packed_gu = cast(ConvRotInt8Tensor, gate_up)
    packed_down = cast(ConvRotInt8Tensor, down)
    projections = reference.linear(
        source, packed_gu.qdata.cpu(), packed_gu.scale.cpu(), packed_gu.group_size
    )
    return reference.linear(
        projections,
        packed_down.qdata.cpu(),
        packed_down.scale.cpu(),
        packed_down.group_size,
        activation_fn="gelu_tanh" if activation == "gelu" else "swiglu",
    )


def _ffn_launch(
    source: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    case: FFNCase,
    format_name: WeightFormat,
) -> Callable[[], torch.Tensor]:
    if format_name == "torch":

        def run() -> torch.Tensor:
            projected = F.linear(source, gate_up)
            if case.activation == "gelu":
                activated = F.gelu(projected, approximate="tanh")
            else:
                gate, up = projected.chunk(2, dim=-1)
                activated = F.silu(gate) * up
            return F.linear(activated, down)

        return run
    from piper_kernels.ops import ffn

    activation = "gelu_tanh" if case.activation == "gelu" else "swiglu"
    return partial(ffn, source, gate_up, down, activation=activation)


def _ffn(case: FFNCase, device: torch.device, format_name: WeightFormat) -> Operation:
    dtype = getattr(torch, case.dtype)
    source = normal_tensor((case.rows, case.width), dtype=dtype, device=_CPU, seed=case.seed)
    gate_up_rows = case.intermediate if case.activation == "gelu" else 2 * case.intermediate
    gate_up_dense = _dense_weight(gate_up_rows, case.width, dtype, case.seed + 1)
    down_dense = _dense_weight(case.width, case.intermediate, dtype, case.seed + 2)
    selected = sample_indices(case.rows, device=_CPU)
    expected = _ffn_reference(source[selected], gate_up_dense, down_dense, case.activation)
    gate_up = _pack_weight(gate_up_dense, format_name, device)
    down = _pack_weight(down_dense, format_name, device)
    quantized_expected = (
        _int8_ffn_reference(source[selected], gate_up, down, case.activation)
        if format_name == "convrot_int8"
        else None
    )
    run = _ffn_launch(source.to(device), gate_up, down, case, format_name)

    def check(actual: torch.Tensor) -> QualityCheck:
        validate_output_metadata(actual, (case.rows, case.width), dtype)
        sampled = actual[selected.to(device)].cpu().double()
        comparisons = (
            {}
            if quantized_expected is None
            else {
                "portable_quantized_ffn": _quantized_comparison(
                    sampled, quantized_expected.double()
                )
            }
        )
        return QualityCheck(
            measure_quality(sampled, expected),
            "fp64_ffn_from_original_weights",
            sampled.numel(),
            actual.numel(),
            0.1,
            comparisons,
        )

    return Operation(
        run,
        check,
        {
            "format": format_name,
            "activation": case.activation,
            "activation_scaling": None if format_name == "torch" else "dynamic",
            "source_group_size": _group_size(case.width) if format_name == "convrot_int8" else None,
            "down_group_size": _group_size(case.intermediate)
            if format_name == "convrot_int8"
            else None,
            "bias": False,
        },
    )


def _normalize_frames(source: torch.Tensor) -> torch.Tensor:
    batch, channels, frames, height, width = source.shape
    framewise = source.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
    normalized = F.group_norm(framewise, 32, eps=1e-6)
    return F.silu(normalized).reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)


def _convolution_patches(source: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Gather only sampled neighborhoods, with causal time and reflected space."""
    _, _, frames, height, width = source.shape
    batch = positions // (frames * height * width)
    frame = positions // (height * width) % frames
    row, column = positions // width % height, positions % width
    patches = []
    for dt in range(3):
        time = frame + dt - 2
        for dh in range(-1, 2):
            y = (row + dh).abs()
            y = torch.where(y >= height, 2 * height - 2 - y, y)
            for dw in range(-1, 2):
                x = (column + dw).abs()
                x = torch.where(x >= width, 2 * width - 2 - x, x)
                values = source[batch, :, time.clamp_min(0), y, x]
                patches.append(values * (time >= 0)[:, None])
    return torch.stack(patches, dim=1)


def _conv3d(case: Conv3DCase, device: torch.device, format_name: WeightFormat) -> Operation:
    dtype = getattr(torch, case.dtype)
    shape = (case.batch, case.channels, case.frames, case.height, case.width)
    source = normal_tensor(shape, dtype=dtype, device=_CPU, seed=case.seed)
    dense = normal_tensor(
        (case.out_channels, case.channels, 3, 3, 3),
        dtype=dtype,
        device=_CPU,
        seed=case.seed + 1,
        scale=(27 * case.channels) ** -0.5,
    )
    positions = sample_indices(case.batch * case.frames * case.height * case.width, device=_CPU)
    normalized = _normalize_frames(source.float()) if case.group_norm_silu else source.float()
    patches = _convolution_patches(normalized, positions)
    expected = patches.flatten(1).double() @ dense.permute(0, 2, 3, 4, 1).flatten(1).double().T
    activation = source.to(device)
    quantized_expected = None
    if format_name == "torch":
        weight = dense.to(device)

        def run() -> torch.Tensor:
            value = _normalize_frames(activation) if case.group_norm_silu else activation
            value = F.pad(value, (1, 1, 1, 1, 0, 0), mode="reflect")
            return F.conv3d(F.pad(value, (0, 0, 0, 0, 2, 0)), weight)
    else:
        from piper_kernels.ops import conv3d
        from piper_kernels.weights import ConvRotInt8Tensor

        group = _group_size(case.channels)
        input_scale = torch.tensor(8 / 127, dtype=torch.float32)
        packed = ConvRotInt8Tensor.from_hp(
            dense, group_size=group, act_per_tensor_scale=input_scale
        )
        quantized_patches, _ = _int8_reference().prepare_input(patches, group, input_scale)
        quantized_expected = (
            quantized_patches.flatten(1).double() @ packed.qdata.flatten(1).double().T
        )
        quantized_expected *= input_scale.double() * packed.scale.flatten().double()
        weight = packed.to(device)
        norm_weight, norm_bias = (
            torch.ones(case.channels, device=device),
            torch.zeros(case.channels, device=device),
        )

        def run() -> torch.Tensor:
            if case.group_norm_silu:
                return conv3d(
                    activation,
                    weight,
                    padding=(1, 1, 1, 1, 2, 0),
                    spatial_padding_mode="reflect",
                    norm_weight=norm_weight,
                    norm_bias=norm_bias,
                    norm_groups=32,
                    norm_eps=1e-6,
                    activation="silu",
                )
            return conv3d(
                activation,
                weight,
                padding=(1, 1, 1, 1, 2, 0),
                spatial_padding_mode="reflect",
            )

    def check(actual: torch.Tensor) -> QualityCheck:
        validate_output_metadata(
            actual,
            (case.batch, case.out_channels, case.frames, case.height, case.width),
            dtype,
        )
        b = positions // (case.frames * case.height * case.width)
        t = positions // (case.height * case.width) % case.frames
        h, w = positions // case.width % case.height, positions % case.width
        sampled = actual[b.to(device), :, t.to(device), h.to(device), w.to(device)].cpu().double()
        comparisons = (
            {}
            if quantized_expected is None
            else {
                "portable_quantized_convolution": _quantized_comparison(sampled, quantized_expected)
            }
        )
        return QualityCheck(
            measure_quality(sampled, expected),
            "fp64_causal_reflect_convolution_from_original_weights",
            sampled.numel(),
            actual.numel(),
            0.05,
            comparisons,
        )

    return Operation(
        run,
        check,
        {
            "format": format_name,
            "padding": "causal_temporal_reflect_spatial",
            "group_norm_silu": case.group_norm_silu,
            "group_norm_groups": 32 if case.group_norm_silu else None,
            "activation_scale": None if format_name == "torch" else 8 / 127,
            "activation_scale_source": None if format_name == "torch" else "synthetic_fixed",
            "group_size": _group_size(case.channels) if format_name == "convrot_int8" else None,
        },
    )


def implementations(
    case: LinearCase | FFNCase | Conv3DCase, device: torch.device
) -> list[Implementation]:
    """Enumerate stable implementations without constructing tensors or compiling."""
    if isinstance(case, Conv3DCase):
        return [
            Implementation(
                name, partial(_conv3d, case, device, name), _support(name, device, convolution=True)
            )
            for name in _FORMATS
        ]
    if isinstance(case, FFNCase):
        return [
            Implementation(name, partial(_ffn, case, device, name), _support(name, device))
            for name in _FORMATS
        ]
    return [
        Implementation(name, partial(_linear, case, device, name), _support(name, device))
        for name in _FORMATS
    ]
