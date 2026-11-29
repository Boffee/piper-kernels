"""Shared linear, FFN, and convolution workloads across accelerator backends."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from collections.abc import Callable
from functools import partial
from typing import Any, Literal, cast

import torch
from torch.nn import functional as F  # noqa: N812

from .cases import Conv3DCase, FFNCase, LinearCase
from .environment import hip_architecture, is_hip_runtime
from .inputs import normal_tensor, sample_indices
from .providers import Implementation, Operation
from .quality import QualityCheck, QualityMetrics, measure_quality, validate_output_metadata

# Optional format and kernel imports stay inside the selected implementation.
# ruff: noqa: PLC0415

type WeightFormat = Literal["torch", "convrot_int8", "nvfp4", "convrot_nvfp4"]
type LinearFormat = Literal[
    "torch",
    "convrot_int8",
    "nvfp4",
    "convrot_nvfp4",
    "nvfp4_w4a16",
    "convrot_nvfp4_w4a16",
]
_FORMATS: tuple[WeightFormat, ...] = ("torch", "convrot_int8", "nvfp4", "convrot_nvfp4")
_LINEAR_FORMATS: tuple[LinearFormat, ...] = (
    "torch",
    "convrot_int8",
    "nvfp4",
    "convrot_nvfp4",
    "nvfp4_w4a16",
    "convrot_nvfp4_w4a16",
)
_CPU = torch.device("cpu")


def _group_size(width: int) -> int:
    return next(group for group in (256, 64, 16) if width % group == 0)


def _convrot_int8_supported(device: torch.device, *, convolution: bool) -> bool:
    if is_hip_runtime():
        supported_arches = (
            ("gfx1200", "gfx1201")
            if convolution
            else ("gfx942", "gfx1100", "gfx1151", "gfx1200", "gfx1201")
        )
        return sys.platform in ("linux", "win32") and hip_architecture(device) in supported_arches
    major, minor = torch.cuda.get_device_capability(device)
    return ((major, minor) == (12, 0) or major == 8) if convolution else (major, minor) >= (7, 5)


def _nvfp4_supported(device: torch.device, *, w4a16: bool) -> bool:
    if is_hip_runtime():
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major == 12 if w4a16 else (major, minor) == (12, 0)


def _support(
    format_name: LinearFormat, device: torch.device, *, convolution: bool = False
) -> str | None:
    if format_name == "torch":
        return None
    if device.type != "cuda" or not torch.cuda.is_available():
        return "native implementation requires a supported CUDA or ROCm accelerator"
    if importlib.util.find_spec("triton") is None:
        return "native implementation requires Triton"
    if format_name == "convrot_int8":
        return (
            None
            if _convrot_int8_supported(device, convolution=convolution)
            else "no native ConvRot INT8 backend for this accelerator"
        )
    w4a16 = format_name in ("nvfp4_w4a16", "convrot_nvfp4_w4a16")
    if _nvfp4_supported(device, w4a16=w4a16):
        return None
    return (
        "native W4A16 NVFP4 execution requires NVIDIA SM12x"
        if w4a16
        else "native NVFP4 execution requires exact NVIDIA SM120"
    )


def _dense_weight(rows: int, columns: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    return normal_tensor((rows, columns), dtype=dtype, device=_CPU, seed=seed, scale=columns**-0.5)


def _pack_weight(
    weight: torch.Tensor, format_name: LinearFormat, device: torch.device
) -> torch.Tensor:
    if format_name == "torch":
        return weight.to(device)
    if format_name == "convrot_int8":
        from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

        return ConvRotInt8Tensor.from_hp(weight, group_size=_group_size(weight.shape[1])).to(device)
    from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
    from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor

    activation = None if format_name in ("nvfp4_w4a16", "convrot_nvfp4_w4a16") else "dynamic"

    if format_name in ("convrot_nvfp4", "convrot_nvfp4_w4a16"):
        return ConvRotNVFP4Tensor.from_hp(
            weight,
            group_size=_group_size(weight.shape[1]),
            compute_per_tensor_scale=True,
            is_swizzled_scales=True,
            act_quant=activation,
        ).to(device)
    return PiperNVFP4Tensor.from_hp(
        weight,
        compute_per_tensor_scale=True,
        is_swizzled_scales=True,
        act_quant=activation,
    ).to(device)


def _quantized_comparison(actual: torch.Tensor, expected: torch.Tensor) -> QualityMetrics:
    """Check implementation agreement separately from quantization's FP error."""
    metrics = measure_quality(actual, expected)
    metrics.validate(0.02, "portable quantized reference")
    return metrics


def _linear(case: LinearCase, device: torch.device, format_name: LinearFormat) -> Operation:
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
        from piper_kernels.linear.convrot.int8 import reference
        from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

        packed = cast(ConvRotInt8Tensor, weight)
        quantized_expected = reference.linear(
            source[selected], packed.qdata.cpu(), packed.scale.cpu(), packed.group_size, bias
        )
    elif format_name in ("nvfp4_w4a16", "convrot_nvfp4_w4a16"):
        from piper_kernels.linear.nvfp4 import reference
        from piper_kernels.weights.convrot.nvfp4 import ConvRotNVFP4Tensor
        from piper_kernels.weights.nvfp4 import PiperNVFP4Tensor

        packed = cast(PiperNVFP4Tensor, weight)
        group_size = packed.group_size if isinstance(packed, ConvRotNVFP4Tensor) else 0
        quantized_expected = reference.linear_w4a16(
            source[selected],
            packed.qdata.cpu(),
            packed.scale.cpu(),
            None if packed.per_tensor_scale is None else packed.per_tensor_scale.cpu(),
            bias,
            high_first=packed.high_first,
            group_size=group_size,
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
            0.25 if "nvfp4" in format_name else 0.05,
            comparisons,
        )

    return Operation(
        lambda: F.linear(activation, weight, device_bias),
        check,
        {
            "format": format_name,
            "activation_scaling": None
            if format_name in ("torch", "nvfp4_w4a16", "convrot_nvfp4_w4a16")
            else "dynamic",
            "group_size": _group_size(case.in_features)
            if format_name.startswith("convrot")
            else None,
            "bias": case.bias,
        },
    )


def _ffn_reference(
    source: torch.Tensor, weights: list[torch.Tensor], activation: str
) -> torch.Tensor:
    projected = F.linear(source.double(), weights[0].double())
    if activation == "gelu":
        activated = F.gelu(projected, approximate="tanh")
    else:
        activated = projected * F.silu(F.linear(source.double(), weights[1].double()))
    return F.linear(activated, weights[-1].double())


def _int8_ffn_reference(
    source: torch.Tensor, weights: list[torch.Tensor], activation: str
) -> torch.Tensor:
    """Chain portable W8A8 projections with the fused FFN's FP32 activation boundary."""
    from piper_kernels.linear.convrot.int8 import reference
    from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

    packed = [cast(ConvRotInt8Tensor, weight) for weight in weights]
    projections = torch.cat(
        [
            reference.linear(source, weight.qdata.cpu(), weight.scale.cpu(), weight.group_size)
            for weight in packed[:-1]
        ],
        dim=-1,
    )
    down = packed[-1]
    return reference.linear(
        projections,
        down.qdata.cpu(),
        down.scale.cpu(),
        down.group_size,
        activation_fn="gelu_tanh" if activation == "gelu" else "swiglu",
    )


class _FFNModule(torch.nn.Module):
    def __init__(self, weights: list[torch.Tensor], activation: str) -> None:
        super().__init__()
        self.activation = activation
        self.weights = torch.nn.ParameterList(
            [torch.nn.Parameter(weight, requires_grad=False) for weight in weights]
        )

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        up = F.linear(source, self.weights[0])
        activated = (
            F.gelu(up, approximate="tanh")
            if self.activation == "gelu"
            else up * F.silu(F.linear(source, self.weights[1]))
        )
        return F.linear(activated, self.weights[-1])


def _ffn_launch(
    source: torch.Tensor,
    weights: list[torch.Tensor],
    case: FFNCase,
    format_name: WeightFormat,
) -> tuple[Callable[[], torch.Tensor], int | None]:
    model = _FFNModule(weights, case.activation).eval()
    if format_name == "torch":
        return partial(model, source), None

    from torch._inductor.custom_graph_pass import CustomInferenceAwareGraphPass

    from piper_kernels import compile_options

    class _CaptureFFNFusion(CustomInferenceAwareGraphPass):
        def __init__(self) -> None:
            prefix = (
                "piper_kernels.convrot_int8"
                if format_name == "convrot_int8"
                else "piper_kernels.nvfp4"
            )
            self.ffn_target = f"{prefix}_ffn.default"
            self.linear_target = f"{prefix}_linear.default"
            self.calls = 0
            self.targets: list[str] = []
            self.chunk_rows: int | None = None
            self._uuid = uuid.uuid4().bytes

        def __call__(self, graph: torch.fx.Graph, is_inference: bool) -> None:
            assert is_inference
            self.calls += 1
            self.targets = [str(node.target) for node in graph.nodes if node.op == "call_function"]
            for node in graph.nodes:
                if str(node.target) != self.ffn_target:
                    continue
                schema = cast(Any, node.target)._schema
                index = next(
                    i
                    for i, argument in enumerate(schema.arguments)
                    if argument.name == "chunk_rows"
                )
                rows = (
                    node.args[index]
                    if index < len(node.args)
                    else node.kwargs.get("chunk_rows", schema.arguments[index].default_value)
                )
                assert isinstance(rows, int)
                self.chunk_rows = rows

        def uuid(self) -> bytes:
            return self._uuid

        def check(self) -> None:
            assert self.calls == 1, f"expected one compiled graph, got {self.calls}"
            assert self.targets.count(self.ffn_target) == 1, self.targets
            assert self.linear_target not in self.targets, self.targets
            assert self.chunk_rows is not None

    capture = _CaptureFFNFusion()
    options = compile_options(ffn=True)
    passes = options["post_grad_custom_pre_pass"]
    assert isinstance(passes, tuple)
    options["post_grad_custom_pre_pass"] = (*passes, capture)
    torch.compiler.reset()
    compiled = torch.compile(model, fullgraph=True, options=cast(Any, options))
    run = partial(compiled, source)
    warmup = run()
    del warmup
    capture.check()
    return run, capture.chunk_rows


def _ffn(case: FFNCase, device: torch.device, format_name: WeightFormat) -> Operation:
    dtype = getattr(torch, case.dtype)
    source = normal_tensor((case.rows, case.width), dtype=dtype, device=_CPU, seed=case.seed)
    shapes = [(case.intermediate, case.width)] * (1 if case.activation == "gelu" else 2)
    shapes.append((case.width, case.intermediate))
    dense = [
        _dense_weight(rows, columns, dtype, case.seed + index + 1)
        for index, (rows, columns) in enumerate(shapes)
    ]
    selected = sample_indices(case.rows, device=_CPU)
    expected = _ffn_reference(source[selected], dense, case.activation)
    weights = [_pack_weight(weight, format_name, device) for weight in dense]
    quantized_expected = (
        _int8_ffn_reference(source[selected], weights, case.activation)
        if format_name == "convrot_int8"
        else None
    )
    run, chunk_rows = _ffn_launch(source.to(device), weights, case, format_name)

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
            0.35 if "nvfp4" in format_name else 0.1,
            comparisons,
        )

    return Operation(
        run,
        check,
        {
            "format": format_name,
            "activation": case.activation,
            "activation_scaling": None if format_name == "torch" else "dynamic",
            "source_group_size": _group_size(case.width)
            if format_name.startswith("convrot")
            else None,
            "down_group_size": _group_size(case.intermediate)
            if format_name.startswith("convrot")
            else None,
            "chunk_rows": chunk_rows,
            "compiled": format_name != "torch",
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
        from piper_kernels.conv3d.convrot.int8 import conv3d, group_norm_silu_conv3d
        from piper_kernels.linear.convrot.int8 import reference
        from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

        group = _group_size(case.channels)
        input_scale = torch.tensor(8 / 127, dtype=torch.float32)
        packed = ConvRotInt8Tensor.from_hp(
            dense, group_size=group, act_per_tensor_scale=input_scale
        )
        quantized_patches, _ = reference.prepare_input(patches, group, input_scale)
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
                return group_norm_silu_conv3d(
                    activation, norm_weight, norm_bias, 32, 1e-6, weight, padding="reflect"
                )
            return conv3d(activation, weight, padding="reflect")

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
            for name in ("torch", "convrot_int8")
        ]
    if isinstance(case, FFNCase):
        return [
            Implementation(name, partial(_ffn, case, device, name), _support(name, device))
            for name in _FORMATS
        ]
    return [
        Implementation(name, partial(_linear, case, device, name), _support(name, device))
        for name in _LINEAR_FORMATS
    ]
