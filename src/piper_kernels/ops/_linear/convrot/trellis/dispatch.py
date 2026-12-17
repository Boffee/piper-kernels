"""Host dispatch and chunked fallback orchestration for ConvRot Trellis W8A8 linear.

All supported CUDA and ROCm targets execute W8A8 bit-exact with ``ConvRotInt8``:
vendor backends resolve a 1-shot plan from pure-data ``tuning.json`` tables and bind
``launch.py`` wrappers over pure ``kernels/``, and remaining shapes/targets stream
bounded scratch-decoded N chunks through ``ConvRotInt8``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._triton.runtime import supports_device
from piper_kernels._triton.targets import AcceleratorTarget, device_sm_count
from piper_kernels.ops._linear.convrot.int8 import dispatch as convrot_int8_backend
from piper_kernels.ops._linear.validation import (
    empty_linear_output,
    group_multi_projection_chunks,
)
from piper_kernels.weights.trellis._decode.dispatch import decode_variable_rows_int8_out
from piper_kernels.weights.trellis._layout import uniform_bpb

from .contracts import (
    MAX_MULTI_GEMV_PROJS,
    LinearPlanInputs,
    TrellisLinearBackend,
    TrellisMultiGemvOperands,
    align16,
    default_w8a8_scratch_budget,
    w8a8_chunk_rows,
)

_SUPPORTED_OUTPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _tensor_ptr_align16(tensor: torch.Tensor) -> int:
    return 16 if isinstance(tensor, FakeTensor) else align16(tensor.data_ptr())


def select_backend(target: AcceleratorTarget) -> TrellisLinearBackend | None:
    """Resolve the vendor 1-shot backend for ``target``, or ``None`` for generic fallback."""
    if target.is_amd_hip:
        from ._amd.backend import BACKEND as AMD_BACKEND  # noqa: PLC0415

        return AMD_BACKEND
    if target.is_nvidia_cuda:
        from ._nvidia.backend import BACKEND as NVIDIA_BACKEND  # noqa: PLC0415

        return NVIDIA_BACKEND
    return None


def _require_int8_backend(
    tensor: torch.Tensor,
    target: AcceleratorTarget | None,
) -> tuple[AcceleratorTarget, convrot_int8_backend.LinearBackend]:
    resolved_target = AcceleratorTarget.from_device(tensor.device) if target is None else target
    int8_backend = (
        convrot_int8_backend.select_linear_backend(tensor, target=resolved_target)
        if resolved_target.is_supported and (target is not None or supports_device(tensor.device))
        else None
    )
    if int8_backend is None:
        raise ValueError(
            f"ConvRot Trellis linear requires a supported CUDA or ROCm GPU, got {tensor.device}"
        )
    return resolved_target, int8_backend


def _is_valid_w8a8_input(input_qdata: torch.Tensor, input_scale: torch.Tensor) -> bool:
    return (
        input_qdata.ndim == 2
        and input_qdata.dtype is torch.int8
        and input_scale.dtype is torch.float32
        and input_qdata.is_contiguous()
        and input_scale.is_contiguous()
        and input_scale.numel() == input_qdata.shape[0]
    )


def _is_valid_w8a8_proj(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    in_features: int,
    block_size: int,
) -> bool:
    n = block_scales.shape[0]
    blocks_per_row = block_scales.shape[1]
    if not (
        n > 0
        and bitstreams.dtype is torch.uint8
        and bitstreams.is_contiguous()
        and bitstreams.numel() % 4 == 0
        and block_scales.dtype is torch.uint8
        and block_scales.ndim == 2
        and blocks_per_row * block_size == in_features
        and block_scales.is_contiguous()
        and scale.dtype is torch.float32
        and scale.numel() == n
        and scale.is_contiguous()
        and (bias is None or (bias.ndim == 1 and bias.shape[0] == n and bias.is_contiguous()))
    ):
        return False
    if row_offsets is None:
        if (
            bitstreams.ndim != 2
            or bitstreams.shape[0] != n
            or blocks_per_row <= 0
            or bitstreams.shape[1] % blocks_per_row != 0
        ):
            return False
        uniform_bpb = bitstreams.shape[1] // blocks_per_row
        return uniform_bpb > 0 and uniform_bpb % 4 == 0
    return (
        bitstreams.ndim == 1
        and row_offsets.dtype is torch.int32
        and row_offsets.ndim == 1
        and row_offsets.shape[0] == n + 1
        and row_offsets.is_contiguous()
    )


def _single_plan_inputs(
    target: AcceleratorTarget,
    x_2d: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    block_size: int,
    has_row_offsets: bool,
    group_size: int = 0,
    x_ptr_align: int = 16,
) -> LinearPlanInputs:
    rows, in_features = x_2d.shape
    out_features = block_scales.shape[0]
    stream_bytes = bitstreams.numel()
    return LinearPlanInputs(
        target=target,
        rows=rows,
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
        num_sms=device_sm_count(x_2d.device),
        group_size=group_size,
        stream_bytes=stream_bytes,
        min_stream_bytes=stream_bytes,
        x_ptr_align=x_ptr_align,
        bs_ptr_align=_tensor_ptr_align16(bitstreams),
        bs_len_align=align16(stream_bytes),
        bscale_ptr_align=_tensor_ptr_align16(block_scales),
        has_bias=bias is not None,
        has_row_offsets=has_row_offsets,
    )


def _linear_w8a8_prepared(  # noqa: PLR0913 - mirrors custom-op tensor signature
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    block_size: int,
    logical_dtype: torch.dtype,
    *,
    int8_backend: convrot_int8_backend.LinearBackend,
    target: AcceleratorTarget | None = None,
    backend: TrellisLinearBackend | None = None,
) -> torch.Tensor:
    """Execute ConvRot Trellis W8A8 linear on a rotated, quantized INT8 input."""
    out_features, blocks_per_row = block_scales.shape
    in_features = blocks_per_row * block_size
    leading_shape = input_qdata.shape[:-1]
    rows = math.prod(leading_shape)
    if rows == 0 or out_features == 0:
        return input_qdata.new_empty((*leading_shape, out_features), dtype=logical_dtype)
    if in_features == 0:
        if bias is None:
            return input_qdata.new_zeros((*leading_shape, out_features), dtype=logical_dtype)
        return bias.to(logical_dtype).expand(*leading_shape, out_features).clone()
    resolved_target = (
        AcceleratorTarget.from_device(input_qdata.device) if target is None else target
    )

    q_2d = input_qdata.reshape(rows, in_features).contiguous()
    s_1d = input_scale.reshape(rows).contiguous()
    output = torch.empty((rows, out_features), device=input_qdata.device, dtype=logical_dtype)

    resolved_backend = select_backend(resolved_target) if backend is None else backend
    scratch_budget = default_w8a8_scratch_budget(rows)
    if resolved_backend is not None:
        plan = resolved_backend.plan_prepared(
            _single_plan_inputs(
                resolved_target,
                q_2d,
                bitstreams,
                block_scales,
                bias,
                block_size=block_size,
                has_row_offsets=row_offsets is not None,
                x_ptr_align=_tensor_ptr_align16(q_2d),
            )
        )
        scratch_budget = plan.scratch_budget
        if (
            plan.kernel is not None
            and logical_dtype in _SUPPORTED_OUTPUT_DTYPES
            and _is_valid_w8a8_input(q_2d, s_1d)
            and _is_valid_w8a8_proj(
                bitstreams,
                block_scales,
                scale,
                row_offsets,
                bias,
                in_features=in_features,
                block_size=block_size,
            )
        ):
            plan.kernel.launch(
                q_2d,
                s_1d,
                bitstreams,
                block_scales,
                scale,
                row_offsets,
                bias,
                output,
            )
            return output.reshape(*leading_shape, out_features)

    chunk_rows = w8a8_chunk_rows(scratch_budget, out_features, in_features)
    q_scratch = torch.empty((chunk_rows, in_features), device=input_qdata.device, dtype=torch.int8)

    for start in range(0, out_features, chunk_rows):
        end = min(start + chunk_rows, out_features)
        q_view = q_scratch[: end - start]
        decode_variable_rows_int8_out(
            bitstreams,
            block_scales[start:end],
            row_offsets,
            block_size,
            q_view,
            row_start=start,
        )
        chunk_bias = None if bias is None else bias[start:end]
        int8_backend.linear_prepared(
            q_2d,
            s_1d,
            q_view,
            scale[start:end],
            chunk_bias,
            logical_dtype,
            out=output[:, start:end],
            target=resolved_target,
        )
    return output.reshape(*leading_shape, out_features)


def linear_prepared(  # noqa: PLR0913 - mirrors custom-op tensor signature
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    block_size: int,
    logical_dtype: torch.dtype,
    *,
    target: AcceleratorTarget | None = None,
    backend: TrellisLinearBackend | None = None,
) -> torch.Tensor:
    """Execute ConvRot Trellis W8A8 linear on an already prepared INT8 input."""
    resolved_target, int8_backend = _require_int8_backend(input_qdata, target)
    return _linear_w8a8_prepared(
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        block_size,
        logical_dtype,
        int8_backend=int8_backend,
        target=resolved_target,
        backend=backend,
    )


def _try_fused_unprepared_w8a8(
    input_2d: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    *,
    block_size: int,
    group_size: int,
    target: AcceleratorTarget,
) -> torch.Tensor | None:
    """Resolve and launch a single-kernel fused rotate+quant+Trellis GEMV when available."""
    backend = select_backend(target)
    if (
        backend is None
        or input_2d.ndim != 2
        or not input_2d.is_contiguous()
        or input_2d.dtype not in _SUPPORTED_OUTPUT_DTYPES
    ):
        return None
    rows, in_features = input_2d.shape
    out_features = block_scales.shape[0]
    plan = backend.plan_unprepared(
        _single_plan_inputs(
            target,
            input_2d,
            bitstreams,
            block_scales,
            bias,
            block_size=block_size,
            has_row_offsets=row_offsets is not None,
            group_size=group_size,
        )
    )
    if plan is None or not _is_valid_w8a8_proj(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        in_features=in_features,
        block_size=block_size,
    ):
        return None
    output = torch.empty((rows, out_features), device=input_2d.device, dtype=input_2d.dtype)
    plan.launch(input_2d, bitstreams, block_scales, scale, row_offsets, bias, output)
    return output


def _linear_w8a8(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
    *,
    int8_backend: convrot_int8_backend.LinearBackend,
    target: AcceleratorTarget | None = None,
) -> torch.Tensor:
    """Execute ConvRot Trellis linear via fused W8A8 or chunked scratch decode."""
    out_features, blocks_per_row = block_scales.shape
    in_features = blocks_per_row * block_size
    empty = empty_linear_output(input, out_features, in_features, bias)
    if empty is not None:
        return empty
    leading_shape = input.shape[:-1]
    rows = math.prod(leading_shape)
    resolved_target = AcceleratorTarget.from_device(input.device) if target is None else target

    input_2d = input.reshape(rows, in_features).contiguous()
    fused_out = _try_fused_unprepared_w8a8(
        input_2d,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        block_size=block_size,
        group_size=group_size,
        target=resolved_target,
    )
    if fused_out is not None:
        return fused_out.reshape(*leading_shape, out_features)
    input_qdata, input_scale = int8_backend.prepare_input(
        input_2d, group_size, target=resolved_target
    )
    return _linear_w8a8_prepared(
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        block_size,
        input.dtype,
        int8_backend=int8_backend,
        target=resolved_target,
    ).reshape(*leading_shape, out_features)


def linear(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Execute ConvRot Trellis W8A8 linear via fused kernels or chunked scratch decode."""
    target, int8_backend = _require_int8_backend(input, None)
    return _linear_w8a8(
        input,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        block_size,
        group_size,
        int8_backend=int8_backend,
        target=target,
    )


def _prepare_multi_gemv_slots(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: Sequence[torch.Tensor],
    block_scales: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    row_offsets: Sequence[torch.Tensor | None],
    biases: Sequence[torch.Tensor | None],
    outputs: Sequence[torch.Tensor],
    *,
    block_size: int,
) -> TrellisMultiGemvOperands | None:
    """Validate sibling W8A8 operands once and pack 4 padded slots for vendor GEMV."""
    num_projs = len(bitstreams)
    if not 2 <= num_projs <= MAX_MULTI_GEMV_PROJS or not _is_valid_w8a8_input(
        input_qdata, input_scale
    ):
        return None

    rows, in_features = input_qdata.shape
    logical_dtype = outputs[0].dtype
    if logical_dtype not in _SUPPORTED_OUTPUT_DTYPES:
        return None
    total_n = 0
    total_stream_bytes = 0
    bias_dtype: torch.dtype | None = None
    dummy_bias: torch.Tensor | None = None
    bias_mask = 0
    has_row_offsets = row_offsets[0] is not None
    uniform_bpbs: list[int] = []
    for idx in range(num_projs):
        b, ro, out = biases[idx], row_offsets[idx], outputs[idx]
        if (ro is not None) != has_row_offsets:
            return None
        n = block_scales[idx].shape[0]
        if (
            out.dtype is not logical_dtype
            or out.ndim != 2
            or out.shape != (rows, n)
            or not out.is_contiguous()
            or not _is_valid_w8a8_proj(
                bitstreams[idx],
                block_scales[idx],
                scales[idx],
                ro,
                b,
                in_features=in_features,
                block_size=block_size,
            )
        ):
            return None
        if b is not None:
            if bias_dtype is None:
                bias_dtype, dummy_bias = b.dtype, b
            elif b.dtype is not bias_dtype:
                return None
            bias_mask |= 1 << idx
        uniform_bpbs.append(uniform_bpb(bitstreams[idx], block_scales[idx], ro))
        total_n += n
        total_stream_bytes += bitstreams[idx].numel()

    fallback_bias = dummy_bias if dummy_bias is not None else outputs[0]
    pad_bs = [t.view(-1) for t in bitstreams]
    pad_bsc, pad_rsc = list(block_scales), [t.reshape(-1) for t in scales]
    pad_roff: list[torch.Tensor | None] = list(row_offsets)
    pad_bias, pad_out = [b if b is not None else fallback_bias for b in biases], list(outputs)
    ns, bs_bytes = [t.shape[0] for t in block_scales], [t.numel() for t in bitstreams]
    while len(pad_bs) < MAX_MULTI_GEMV_PROJS:
        pad_bs.append(pad_bs[-1])
        pad_bsc.append(pad_bsc[-1])
        pad_rsc.append(pad_rsc[-1])
        pad_roff.append(pad_roff[-1])
        pad_bias.append(pad_bias[-1])
        pad_out.append(pad_out[-1])
        ns.append(0)
        bs_bytes.append(bs_bytes[-1])
        uniform_bpbs.append(0)

    return TrellisMultiGemvOperands(
        num_projs=num_projs,
        m=rows,
        in_features=in_features,
        blocks_per_row=block_scales[0].shape[1],
        block_size=block_size,
        total_n=total_n,
        total_stream_bytes=total_stream_bytes,
        bias_mask=bias_mask,
        has_row_offsets=has_row_offsets,
        bitstreams=tuple(pad_bs),
        block_scales=tuple(pad_bsc),
        scales=tuple(pad_rsc),
        row_offsets=tuple(pad_roff),
        biases=tuple(pad_bias),
        outputs=tuple(pad_out),
        ns=tuple(ns),
        bs_bytes=tuple(bs_bytes),
        uniform_bpbs=tuple(uniform_bpbs),
    )


def _try_launch_fused_multi_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: Sequence[torch.Tensor],
    block_scales: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    row_offsets: Sequence[torch.Tensor | None],
    biases: Sequence[torch.Tensor | None],
    outputs: Sequence[torch.Tensor],
    *,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Validate once and launch fused vendor multi-projection W8A8 GEMV across 2..4 siblings."""
    backend = select_backend(target)
    if backend is None:
        return False
    slots = _prepare_multi_gemv_slots(
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scales,
        row_offsets,
        biases,
        outputs,
        block_size=block_size,
    )
    if slots is None:
        return False

    active_bs = slots.bitstreams[: slots.num_projs]
    active_bsc = slots.block_scales[: slots.num_projs]
    active_bs_bytes = slots.bs_bytes[: slots.num_projs]
    plan = backend.plan_multi(
        LinearPlanInputs(
            target=target,
            rows=slots.m,
            out_features=slots.total_n,
            in_features=slots.in_features,
            block_size=block_size,
            num_sms=device_sm_count(input_qdata.device),
            num_projs=slots.num_projs,
            stream_bytes=slots.total_stream_bytes,
            min_stream_bytes=min(active_bs_bytes),
            x_ptr_align=_tensor_ptr_align16(input_qdata),
            bs_ptr_align=min(_tensor_ptr_align16(t) for t in active_bs),
            bs_len_align=min(align16(n) for n in active_bs_bytes),
            bscale_ptr_align=min(_tensor_ptr_align16(t) for t in active_bsc),
            has_bias=slots.bias_mask != 0,
            bias_mask=slots.bias_mask,
            has_row_offsets=slots.has_row_offsets,
        )
    )
    if plan is None:
        return False
    plan.launch(input_qdata, input_scale, slots)
    return True


def _iter_multi_chunks(
    block_scales: Sequence[torch.Tensor],
    row_offsets: Sequence[torch.Tensor | None],
    biases: Sequence[torch.Tensor | None],
) -> list[list[int]]:
    chunks: list[list[int]] = []
    for is_uniform in (True, False):
        bucket = [i for i, ro in enumerate(row_offsets) if (ro is None) is is_uniform]
        if not bucket:
            continue
        for sub in group_multi_projection_chunks(
            [block_scales[i] for i in bucket],
            [biases[i] for i in bucket],
            max_projs=MAX_MULTI_GEMV_PROJS,
        ):
            chunks.append([bucket[j] for j in sub])
    return chunks


def linear_prepared_multi(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: Sequence[torch.Tensor],
    block_scales: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    row_offsets: Sequence[torch.Tensor | None],
    biases: Sequence[torch.Tensor | None],
    block_size: int,
    logical_dtype: torch.dtype,
    *,
    target: AcceleratorTarget | None = None,
) -> list[torch.Tensor]:
    """Execute sibling ConvRot Trellis W8A8 projections on one prepared INT8 activation."""
    resolved_target, int8_backend = _require_int8_backend(input_qdata, target)

    num_projs = len(bitstreams)
    leading_shape = input_qdata.shape[:-1]
    rows = math.prod(leading_shape)
    in_features = block_scales[0].shape[1] * block_size
    results: list[torch.Tensor | None] = [None] * num_projs

    for idx, bsc in enumerate(block_scales):
        if bsc.shape[0] == 0 or rows == 0:
            results[idx] = input_qdata.new_empty(
                (*leading_shape, bsc.shape[0]), dtype=logical_dtype
            )
    if rows == 0:
        return [out for out in results if out is not None]

    q_2d = input_qdata.reshape(rows, in_features).contiguous()
    s_1d = input_scale.reshape(rows).contiguous()

    for chunk in _iter_multi_chunks(block_scales, row_offsets, biases):
        launched = False
        if len(chunk) >= 2 and in_features > 0:
            chunk_outs = [
                torch.empty(
                    (rows, block_scales[i].shape[0]),
                    device=input_qdata.device,
                    dtype=logical_dtype,
                )
                for i in chunk
            ]
            launched = _try_launch_fused_multi_w8a8(
                q_2d,
                s_1d,
                [bitstreams[i] for i in chunk],
                [block_scales[i] for i in chunk],
                [scales[i] for i in chunk],
                [row_offsets[i] for i in chunk],
                [biases[i] for i in chunk],
                chunk_outs,
                block_size=block_size,
                target=resolved_target,
            )
            if launched:
                for idx, out in zip(chunk, chunk_outs, strict=True):
                    results[idx] = out.reshape(*leading_shape, block_scales[idx].shape[0])
        if not launched:
            for idx in chunk:
                results[idx] = _linear_w8a8_prepared(
                    input_qdata,
                    input_scale,
                    bitstreams[idx],
                    block_scales[idx],
                    scales[idx],
                    row_offsets[idx],
                    biases[idx],
                    block_size,
                    logical_dtype,
                    int8_backend=int8_backend,
                    target=resolved_target,
                )

    return [out for out in results if out is not None]


__all__ = [
    "linear",
    "linear_prepared",
    "linear_prepared_multi",
    "select_backend",
]
