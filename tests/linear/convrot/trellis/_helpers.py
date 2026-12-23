"""Shared markers and fixtures for ConvRot Trellis linear and embedding tests."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from _accelerators import convrot_int8_w8a8_available, rdna4_available, sm80_plus_available
from _trellis_fixtures import decode_trellis_to_int8, make_trellis_2d, make_trellis_2d_components
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear.convrot.trellis import reference as trellis_reference
from piper_kernels.ops._linear.convrot.trellis._amd import backend as amd_backend
from piper_kernels.ops._linear.convrot.trellis._nvidia import backend as nvidia_backend
from piper_kernels.ops._linear.convrot.trellis.contracts import LinearPlanInputs
from piper_kernels.weights import ConvRotTrellisTensor

gpu_mark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")


nvidia_mark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="trellis encoding requires an NVIDIA GPU",
)


multi_gpu_mark = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 GPUs")
sm80_plus_mark = pytest.mark.skipif(not sm80_plus_available(), reason="requires NVIDIA SM80+ GPU")
rdna4_mark = pytest.mark.skipif(not rdna4_available(), reason="requires supported RDNA4 GPU")
convrot_int8_mark = pytest.mark.skipif(
    not convrot_int8_w8a8_available(), reason="requires ConvRot INT8 W8A8 capable GPU"
)


def tolerance(dtype: torch.dtype) -> tuple[float, float]:
    if dtype is torch.float32:
        return (2e-4, 2e-4)
    if dtype is torch.float16:
        return (6e-3, 6e-3)
    return (2.5e-2, 2.5e-2)


def row_offsets_from_widths(row_widths: list[int]) -> torch.Tensor:
    offsets = [0]
    for width in row_widths:
        offsets.append(offsets[-1] + width)
    return torch.tensor(offsets, dtype=torch.int32)


def make_trellis_inputs(
    out_features: int,
    in_features: int,
    *,
    block_size: int = 256,
    code_bits: float = 4.0,
    bytes_per_block: int | None = None,
    row_widths: list[int] | None = None,
    seed: int = 101,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return make_trellis_2d_components(
        out_features,
        in_features,
        block_size=block_size,
        code_bits=code_bits,
        bytes_per_block=bytes_per_block,
        row_widths=row_widths,
        seed=seed,
    )


def make_weight(  # noqa: PLR0913 - shared test fixture wrapper
    out_features: int,
    in_features: int,
    *,
    block_size: int = 256,
    group_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    code_bits: float = 4.0,
    bytes_per_block: int | None = None,
    row_widths: list[int] | None = None,
    uniform_2d: bool = False,
    seed: int = 101,
) -> ConvRotTrellisTensor:
    return make_trellis_2d(
        out_features,
        in_features,
        block_size=block_size,
        group_size=group_size,
        dtype=dtype,
        device=device,
        code_bits=code_bits,
        bytes_per_block=bytes_per_block,
        row_widths=row_widths,
        uniform_2d=uniform_2d,
        seed=seed,
    )


def variable_row_widths(
    out_features: int, block_size: int, *, max_bytes: int | None = None
) -> list[int]:
    step = max(4, block_size // 16)
    lo = max(4, block_size // 8)
    hi = (3 * block_size) // 4
    if max_bytes is not None:
        hi = max(lo, min(hi, (max_bytes // step) * step))
    near_lo = min(hi, lo + step)
    mid = (((lo + hi) // 2) // step) * step
    near_hi = max(lo, hi - step)
    choices = (lo, near_lo, mid, near_hi, hi)
    return [choices[idx % len(choices)] for idx in range(out_features)]


def plan_nvidia_gemv(
    accel: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    stream_bytes: int | None = None,
    has_bias: bool = False,
) -> Any:
    plan = nvidia_backend.BACKEND.plan_prepared(
        LinearPlanInputs(
            target=accel,
            rows=rows,
            out_features=out_features,
            in_features=in_features,
            block_size=block_size,
            num_sms=num_sms,
            stream_bytes=stream_bytes,
            min_stream_bytes=stream_bytes,
            has_bias=has_bias,
        )
    )
    if plan.kernel is None or plan.kernel.name != "gemv":
        return None
    assert type(plan.kernel.config).__name__ == "NvidiaGemvLaunch"
    return plan.kernel.config


def plan_nvidia_gemm(
    accel: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    stream_bytes: int | None = None,
) -> Any:
    plan = nvidia_backend.BACKEND.plan_prepared(
        LinearPlanInputs(
            target=accel,
            rows=rows,
            out_features=out_features,
            in_features=in_features,
            block_size=block_size,
            num_sms=num_sms,
            stream_bytes=stream_bytes,
            min_stream_bytes=stream_bytes,
        )
    )
    if plan.kernel is None or plan.kernel.name != "gemm":
        return None
    assert type(plan.kernel.config).__name__ == "NvidiaGemmLaunch"
    return plan.kernel.config


def plan_amd_gemm(
    accel: AcceleratorTarget,
    num_sms: int,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    stream_bytes: int | None = None,
) -> Any:
    plan = amd_backend.BACKEND.plan_prepared(
        LinearPlanInputs(
            target=accel,
            rows=rows,
            out_features=out_features,
            in_features=in_features,
            block_size=block_size,
            num_sms=num_sms,
            stream_bytes=stream_bytes,
            min_stream_bytes=stream_bytes,
        )
    )
    if plan.kernel is None or plan.kernel.name != "gemm":
        return None
    assert type(plan.kernel.config).__name__ == "AmdGemmLaunch"
    return plan.kernel.config


def assert_gpu_small_batch_matches(
    x: torch.Tensor,
    weight: ConvRotTrellisTensor,
    bias: torch.Tensor | None,
    *,
    atol_scale: float = 1.0,
) -> None:
    """Assert ``F.linear`` matches unified W8A8 ``ConvRotInt8`` and reference."""
    actual = F.linear(x, weight, bias)
    assert torch.isfinite(actual).all()
    if convrot_int8_w8a8_available(x.device):
        w_int8 = decode_trellis_to_int8(
            weight.bitstreams,
            weight.block_scales,
            weight.scale,
            weight.row_offsets,
            block_size=weight.block_size,
            group_size=weight.group_size,
            logical_dtype=weight.dtype,
        )
        expected_i8 = F.linear(x, w_int8, bias)
        if sm80_plus_available(x.device) or x.dtype is not torch.float32:
            assert torch.equal(actual, expected_i8)
            return
        torch.testing.assert_close(actual, expected_i8, rtol=1e-5, atol=1e-5)
        return
    rtol, atol = tolerance(x.dtype)
    atol *= atol_scale
    expected = trellis_reference.linear_w8a8(
        x.cpu(),
        weight.bitstreams.cpu(),
        weight.block_scales.cpu(),
        weight.scale.cpu(),
        None if weight.row_offsets is None else weight.row_offsets.cpu(),
        None if bias is None else bias.cpu(),
        weight.block_size,
        weight.group_size,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)
