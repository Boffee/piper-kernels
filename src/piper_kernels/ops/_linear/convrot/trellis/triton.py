"""Triton W8A8 execution for ConvRot Trellis linear.

All supported CUDA and ROCm targets execute W8A8 bit-exact with ``ConvRotInt8``:
small batches run fused in-register INT8 GEMV (zero-SMEM Gluon ``dp4a`` for
``M = 1..8`` on NVIDIA SM80+; fused ``v_dot4_i32_i8`` for ``M = 1..8`` on AMD
RDNA4), medium batches run fused Gluon tensor-core W8A8 (SMEM ``mma_v2`` for
``M = 9..256`` on SM80+; LDS WMMA up to ``M = 512`` on RDNA4),
and remaining shapes/targets stream bounded scratch-decoded N chunks through
``ConvRotInt8``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._linear._dispatch import (
    empty_linear_output,
    group_multi_projection_chunks,
)
from piper_kernels.ops._linear._splitk import device_sm_count
from piper_kernels.ops._linear.convrot.int8 import _backend as convrot_int8_backend
from piper_kernels.weights.trellis._triton import decode_variable_rows_int8_out

from ._policy import (
    MAX_MULTI_GEMV_PROJS,
    TrellisMultiGemvSlots,
    prepare_gluon_w8a8_launch,
    w8a8_chunk_rows,
    w8a8_scratch_budget,
)


def _try_launch_amd_fused_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    num_sms: int,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Resolve and launch RDNA4 INT8 GEMV (M <= 8) or Gluon W8A8 WMMA (M = 9..512)."""
    from ._amd import policy as amd_policy  # noqa: PLC0415

    m, k = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    multiwarp_schedule = amd_policy.select_multiwarp_gemv_schedule(
        target,
        num_sms,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        input_dtype=output.dtype,
        stream_bytes=bitstreams.numel(),
    )
    if multiwarp_schedule is not None:
        from ._amd import gemv_multiwarp as amd_gemv_multiwarp  # noqa: PLC0415

        launch = prepare_gluon_w8a8_launch(
            m=m,
            n=n,
            k=k,
            blocks_per_row=blocks_per_row,
            block_size=block_size,
            block_m=multiwarp_schedule.block_m,
            block_n=1,
            has_bias=bias is not None,
        )
        if amd_gemv_multiwarp.launch_w8a8_multiwarp_gemv(
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            bias,
            output,
            launch=launch,
            schedule=multiwarp_schedule,
        ):
            return True

    int8_gemv_schedule = amd_policy.select_int8_gemv_schedule(
        target,
        num_sms,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        input_dtype=output.dtype,
        stream_bytes=bitstreams.numel(),
    )
    if int8_gemv_schedule is not None:
        from ._amd import gemv_int8 as amd_gemv_int8  # noqa: PLC0415

        launch = prepare_gluon_w8a8_launch(
            m=m,
            n=n,
            k=k,
            blocks_per_row=blocks_per_row,
            block_size=block_size,
            block_m=int8_gemv_schedule.block_m,
            block_n=int8_gemv_schedule.block_n,
            has_bias=bias is not None,
        )
        return amd_gemv_int8.launch_w8a8_gemv(
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            bias,
            output,
            launch=launch,
            schedule=int8_gemv_schedule,
        )

    amd_schedule = amd_policy.select_gluon_w8a8_schedule(
        target,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        num_sms=num_sms,
        stream_bytes=bitstreams.numel(),
    )
    if amd_schedule is None:
        return False
    from ._amd import gluon as amd_gluon  # noqa: PLC0415

    launch = prepare_gluon_w8a8_launch(
        m=m,
        n=n,
        k=k,
        blocks_per_row=blocks_per_row,
        block_size=block_size,
        block_m=amd_schedule.block_m,
        block_n=amd_schedule.block_n,
        has_bias=bias is not None,
    )
    return amd_gluon.launch_w8a8(
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        output,
        launch=launch,
        schedule=amd_schedule,
        target=target,
    )


def _try_launch_nvidia_fused_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    num_sms: int,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Resolve SM12x ``dp4a`` W8A8 GEMV or Gluon SMEM ``mma_v2`` schedule and launch."""
    from ._nvidia import policy as nvidia_policy  # noqa: PLC0415

    m, k = input_qdata.shape
    n, blocks_per_row = block_scales.shape
    gemv_schedule = nvidia_policy.select_w8a8_gemv_schedule(
        target,
        num_sms,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        input_dtype=output.dtype,
    )
    if gemv_schedule is not None:
        from ._nvidia import gemv_w8a8 as nvidia_gemv_w8a8  # noqa: PLC0415

        return nvidia_gemv_w8a8.launch_w8a8_gemv(
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            bias,
            output,
            block_size=block_size,
            schedule=gemv_schedule,
            use_pdl=target.supports_pdl,
        )

    nvidia_schedule = nvidia_policy.select_gluon_w8a8_schedule(
        target,
        num_sms,
        m,
        out_features=n,
        in_features=k,
        block_size=block_size,
        stream_bytes=bitstreams.numel(),
    )
    if nvidia_schedule is None:
        return False
    launch = prepare_gluon_w8a8_launch(
        m=m,
        n=n,
        k=k,
        blocks_per_row=blocks_per_row,
        block_size=block_size,
        block_m=nvidia_schedule.block_m,
        block_n=nvidia_schedule.block_n,
        has_bias=bias is not None,
    )
    from ._nvidia import gluon as nvidia_gluon  # noqa: PLC0415

    bias_arg = bias if bias is not None else output
    return nvidia_gluon.launch_w8a8(
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias_arg,
        output,
        launch=launch,
        schedule=nvidia_schedule,
    )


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
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    rows: int,
    in_features: int,
    block_size: int,
) -> bool:
    n = block_scales.shape[0]
    return (
        n > 0
        and output.ndim == 2
        and output.shape == (rows, n)
        and output.is_contiguous()
        and bitstreams.dtype is torch.uint8
        and bitstreams.ndim == 1
        and bitstreams.numel() % 4 == 0
        and bitstreams.is_contiguous()
        and block_scales.dtype is torch.uint8
        and block_scales.ndim == 2
        and block_scales.shape[1] * block_size == in_features
        and block_scales.is_contiguous()
        and scale.dtype is torch.float32
        and scale.numel() == n
        and scale.is_contiguous()
        and row_offsets.dtype is torch.int32
        and row_offsets.ndim == 1
        and row_offsets.shape[0] == n + 1
        and row_offsets.is_contiguous()
        and (bias is None or (bias.ndim == 1 and bias.shape[0] == n and bias.is_contiguous()))
    )


def _try_launch_fused_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Validate shared W8A8 operands and launch fused vendor INT8 GEMV or Gluon WMMA."""
    if not _is_valid_w8a8_input(input_qdata, input_scale) or not _is_valid_w8a8_proj(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        output,
        rows=input_qdata.shape[0],
        in_features=input_qdata.shape[1],
        block_size=block_size,
    ):
        return False

    num_sms = device_sm_count(input_qdata.device)
    if target.is_amd_hip:
        return _try_launch_amd_fused_w8a8(
            input_qdata,
            input_scale,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            bias,
            output,
            num_sms=num_sms,
            block_size=block_size,
            target=target,
        )

    if not target.is_nvidia_cuda:
        return False
    return _try_launch_nvidia_fused_w8a8(
        input_qdata,
        input_scale,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        output,
        num_sms=num_sms,
        block_size=block_size,
        target=target,
    )


def _linear_w8a8_prepared(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    block_size: int,
    logical_dtype: torch.dtype,
    *,
    int8_backend: convrot_int8_backend.LinearBackend,
    target: AcceleratorTarget | None = None,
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
    if _try_launch_fused_w8a8(
        q_2d,
        s_1d,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        output,
        block_size=block_size,
        target=resolved_target,
    ):
        return output.reshape(*leading_shape, out_features)

    scratch_budget = w8a8_scratch_budget(resolved_target, rows, in_features, out_features)
    chunk_rows = w8a8_chunk_rows(scratch_budget, out_features, in_features)
    q_scratch = torch.empty((chunk_rows, in_features), device=input_qdata.device, dtype=torch.int8)
    block_scales_u8 = block_scales

    for start in range(0, out_features, chunk_rows):
        end = min(start + chunk_rows, out_features)
        q_view = q_scratch[: end - start]
        decode_variable_rows_int8_out(
            bitstreams,
            block_scales_u8[start:end],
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


def linear_prepared(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    block_size: int,
    logical_dtype: torch.dtype,
    *,
    target: AcceleratorTarget | None = None,
) -> torch.Tensor:
    """Execute ConvRot Trellis W8A8 linear on an already prepared INT8 input."""
    resolved_target = (
        AcceleratorTarget.from_device(input_qdata.device) if target is None else target
    )
    int8_backend = convrot_int8_backend.select_linear_backend(input_qdata, target=resolved_target)
    if int8_backend is None:
        raise ValueError(
            "Prepared INT8 ConvRot Trellis linear requires a supported ConvRot INT8 GPU backend, "
            f"got {input_qdata.device}"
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
        logical_dtype,
        int8_backend=int8_backend,
        target=resolved_target,
    )


def _try_amd_fused_rotquant_w8a8(
    input_2d: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    block_size: int,
    group_size: int,
    target: AcceleratorTarget,
) -> torch.Tensor | None:
    """Resolve and launch single-kernel RDNA4 fused rotate+quant+Trellis GEMV."""
    if not target.is_amd_hip or input_2d.ndim != 2 or not input_2d.is_contiguous():
        return None
    rows, in_features = input_2d.shape
    out_features = block_scales.shape[0]
    from ._amd import policy as amd_policy  # noqa: PLC0415

    schedule = amd_policy.select_fused_rotquant_gemv_schedule(
        target,
        device_sm_count(input_2d.device),
        rows,
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
        group_size=group_size,
        input_dtype=input_2d.dtype,
        stream_bytes=bitstreams.numel(),
    )
    if schedule is None:
        return None
    output = torch.empty((rows, out_features), device=input_2d.device, dtype=input_2d.dtype)
    if not _is_valid_w8a8_proj(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        output,
        rows=rows,
        in_features=in_features,
        block_size=block_size,
    ):
        return None
    from ._amd import fused_rotquant_gemv as amd_fused  # noqa: PLC0415

    if amd_fused.launch_fused_rotquant_gemv(
        input_2d,
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        output,
        schedule=schedule,
    ):
        return output
    return None


def _linear_w8a8(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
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
    fused_out = _try_amd_fused_rotquant_w8a8(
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
        input_qdata.reshape(*leading_shape, in_features),
        input_scale.reshape(leading_shape),
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        bias,
        block_size,
        input.dtype,
        int8_backend=int8_backend,
        target=resolved_target,
    )


def linear(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Execute ConvRot Trellis W8A8 linear via fused kernels or chunked scratch decode."""
    target = AcceleratorTarget.from_device(input.device)
    int8_backend = convrot_int8_backend.select_linear_backend(input, target=target)
    if int8_backend is None:
        raise ValueError(
            "ConvRot Trellis linear requires a supported ConvRot INT8 GPU backend, "
            f"got {input.device}"
        )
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
    row_offsets: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    outputs: Sequence[torch.Tensor],
    *,
    block_size: int,
) -> TrellisMultiGemvSlots | None:
    """Validate sibling W8A8 operands once and pack 4 padded slots for vendor GEMV."""
    num_projs = len(bitstreams)
    if not 2 <= num_projs <= MAX_MULTI_GEMV_PROJS or not _is_valid_w8a8_input(
        input_qdata, input_scale
    ):
        return None

    rows, in_features = input_qdata.shape
    logical_dtype = outputs[0].dtype
    total_n = 0
    total_stream_bytes = 0
    bias_dtype: torch.dtype | None = None
    dummy_bias: torch.Tensor | None = None
    bias_mask = 0
    for idx in range(num_projs):
        b = biases[idx]
        if outputs[idx].dtype is not logical_dtype or not _is_valid_w8a8_proj(
            bitstreams[idx],
            block_scales[idx],
            scales[idx],
            row_offsets[idx],
            b,
            outputs[idx],
            rows=rows,
            in_features=in_features,
            block_size=block_size,
        ):
            return None
        if b is not None:
            if bias_dtype is None:
                bias_dtype = b.dtype
                dummy_bias = b
            elif b.dtype is not bias_dtype:
                return None
            bias_mask |= 1 << idx
        total_n += block_scales[idx].shape[0]
        total_stream_bytes += bitstreams[idx].numel()

    fallback_bias = dummy_bias if dummy_bias is not None else outputs[0]
    pad_bs = [t.view(-1) for t in bitstreams]
    pad_bsc = list(block_scales)
    pad_rsc = [t.reshape(-1) for t in scales]
    pad_roff = list(row_offsets)
    pad_bias = [b if b is not None else fallback_bias for b in biases]
    pad_out = list(outputs)
    ns = [t.shape[0] for t in block_scales]
    bs_bytes = [t.numel() for t in bitstreams]
    while len(pad_bs) < MAX_MULTI_GEMV_PROJS:
        pad_bs.append(pad_bs[-1])
        pad_bsc.append(pad_bsc[-1])
        pad_rsc.append(pad_rsc[-1])
        pad_roff.append(pad_roff[-1])
        pad_bias.append(pad_bias[-1])
        pad_out.append(pad_out[-1])
        ns.append(0)
        bs_bytes.append(bs_bytes[-1])

    return TrellisMultiGemvSlots(
        num_projs=num_projs,
        m=rows,
        in_features=in_features,
        blocks_per_row=block_scales[0].shape[1],
        block_size=block_size,
        total_n=total_n,
        total_stream_bytes=total_stream_bytes,
        bias_mask=bias_mask,
        bitstreams=tuple(pad_bs),
        block_scales=tuple(pad_bsc),
        scales=tuple(pad_rsc),
        row_offsets=tuple(pad_roff),
        biases=tuple(pad_bias),
        outputs=tuple(pad_out),
        ns=tuple(ns),
        bs_bytes=tuple(bs_bytes),
    )


def _try_launch_fused_multi_w8a8(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: Sequence[torch.Tensor],
    block_scales: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    row_offsets: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    outputs: Sequence[torch.Tensor],
    *,
    block_size: int,
    target: AcceleratorTarget,
) -> bool:
    """Validate once and launch fused vendor multi-projection W8A8 GEMV across 2..4 siblings."""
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
    logical_dtype = outputs[0].dtype
    num_sms = device_sm_count(input_qdata.device)

    if target.is_amd_hip:
        from ._amd import gemv_int8 as amd_gemv_int8  # noqa: PLC0415
        from ._amd import policy as amd_policy  # noqa: PLC0415

        mw_sched = amd_policy.select_multiwarp_gemv_schedule(
            target,
            num_sms,
            slots.m,
            out_features=slots.total_n,
            in_features=slots.in_features,
            block_size=block_size,
            input_dtype=logical_dtype,
            stream_bytes=slots.total_stream_bytes,
            is_multi=True,
        )
        if mw_sched is not None:
            from ._amd import gemv_multiwarp as amd_gemv_multiwarp  # noqa: PLC0415

            if amd_gemv_multiwarp.launch_w8a8_multi_lds_gemv(
                input_qdata, input_scale, slots, schedule=mw_sched
            ):
                return True

        sched = amd_policy.select_int8_gemv_schedule(
            target,
            num_sms,
            slots.m,
            out_features=slots.total_n,
            in_features=slots.in_features,
            block_size=block_size,
            input_dtype=logical_dtype,
            stream_bytes=slots.total_stream_bytes,
        )
        return (
            sched is not None
            and sched.split_k == 1
            and amd_gemv_int8.launch_w8a8_multi_gemv(
                input_qdata, input_scale, slots, schedule=sched
            )
        )

    if not target.is_nvidia_cuda:
        return False
    from ._nvidia import gemv_w8a8 as nvidia_gemv_w8a8  # noqa: PLC0415
    from ._nvidia import policy as nvidia_policy  # noqa: PLC0415

    nv_sched = nvidia_policy.select_w8a8_gemv_schedule(
        target,
        num_sms,
        slots.m,
        out_features=slots.total_n,
        in_features=slots.in_features,
        block_size=block_size,
        input_dtype=logical_dtype,
    )
    return (
        nv_sched is not None
        and nv_sched.split_k == 1
        and nvidia_gemv_w8a8.launch_w8a8_multi_gemv(
            input_qdata,
            input_scale,
            slots,
            schedule=nv_sched,
            use_pdl=target.supports_pdl,
        )
    )


def linear_prepared_multi(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: Sequence[torch.Tensor],
    block_scales: Sequence[torch.Tensor],
    scales: Sequence[torch.Tensor],
    row_offsets: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    block_size: int,
    logical_dtype: torch.dtype,
    *,
    target: AcceleratorTarget | None = None,
) -> list[torch.Tensor]:
    """Execute sibling ConvRot Trellis W8A8 projections on one prepared INT8 activation."""
    resolved_target = (
        AcceleratorTarget.from_device(input_qdata.device) if target is None else target
    )
    int8_backend = convrot_int8_backend.select_linear_backend(input_qdata, target=resolved_target)
    if int8_backend is None:
        raise ValueError(
            "Prepared INT8 ConvRot Trellis linear requires a supported ConvRot INT8 GPU backend, "
            f"got {input_qdata.device}"
        )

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

    for chunk in group_multi_projection_chunks(
        block_scales, biases, max_projs=MAX_MULTI_GEMV_PROJS
    ):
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
]
