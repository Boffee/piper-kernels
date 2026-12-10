"""Trellis-coded ConvRot linear weight subclass."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Self, cast

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._triton import runtime
from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._convrot.int8._quantization import (
    dequantize_weight,
    validate_activation_scale,
    validate_hp_weight,
)
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor
from piper_kernels.weights._dispatch import (
    ColSlicePlan,
    ColSliceSlot,
    GatherSlotSpan,
    QuantizedWeight,
    RowSlicePlan,
    SlotSpan,
    StridedSlotSpan,
    WeightCapabilities,
    is_slot_contiguous,
    require_untransposed,
    strided_2d_slot_span,
    unsupported_operation_dispatch,
    validate_col_slice_bounds,
    validate_cpu_slot_mapping,
    validate_empty_active_args,
    validate_row_slice_bounds,
    validate_transcode_target_type,
)
from piper_kernels.weights._matmul import register_matrix_ops
from piper_kernels.weights._views import register_view_ops
from piper_kernels.weights.trellis._encode import encode_hp_trellis
from piper_kernels.weights.trellis._hessian import TrellisHessian
from piper_kernels.weights.trellis._layout import (
    TrellisLayout,
    block_width_step,
    stored_bytes_bounds,
    validate_block_size,
)
from piper_kernels.weights.trellis._reference import (
    decode_variable_rows_reference,
)
from piper_kernels.weights.trellis._triton import (
    decode_slots_int8_out,
    decode_variable_rows_int8_out,
)

_SUPPORTED_LOGICAL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT32_MAX = (1 << 31) - 1


def _validate_bitstream_ptr_alignment(bitstreams: torch.Tensor, *, prefix: str) -> None:
    if bitstreams.storage_offset() % 4 != 0:
        raise ValueError(
            f"{prefix} bitstreams storage offset must be 4-byte aligned, "
            f"got {bitstreams.storage_offset()}"
        )
    if (
        bitstreams.device.type != "meta"
        and not torch.compiler.is_compiling()
        and not isinstance(bitstreams, FakeTensor)
        and detect_fake_mode() is None
        and bitstreams.numel() > 0
        and bitstreams.data_ptr() % 4 != 0
    ):
        raise ValueError(
            f"{prefix} bitstreams data pointer must be 4-byte aligned, got {bitstreams.data_ptr()}"
        )


def _resolve_block_size(
    block_size: int | None,
    blocks_per_row: int,
    inferred_width: int | None,
    *,
    prefix: str,
) -> int:
    if block_size is not None:
        return block_size
    if inferred_width is None or blocks_per_row == 0 or inferred_width % blocks_per_row:
        raise ValueError(f"{prefix} output storage is incompatible")
    return inferred_width // blocks_per_row


def validate_bitstream_alignment(bitstreams: torch.Tensor, *, prefix: str) -> None:
    if bitstreams.shape[0] % 4 != 0:
        raise ValueError(
            f"{prefix} bitstreams byte length must be a multiple of 4, got {bitstreams.shape[0]}"
        )
    _validate_bitstream_ptr_alignment(bitstreams, prefix=prefix)


def _derive_uniform_bytes_per_block(
    block_size: int,
    rows: int,
    blocks_per_row: int,
    row_bytes: int,
    *,
    prefix: str,
) -> int:
    if blocks_per_row == 0:
        if row_bytes != 0:
            raise ValueError(
                f"{prefix} uniform bitstreams row byte width must be 0 when blocks_per_row is 0, "
                f"got {row_bytes}"
            )
        return 0
    if row_bytes % blocks_per_row != 0:
        raise ValueError(
            f"{prefix} uniform bitstreams row byte width ({row_bytes}) must be divisible by "
            f"blocks_per_row ({blocks_per_row})"
        )
    bytes_per_block = row_bytes // blocks_per_row
    TrellisLayout.from_storage(block_size, bytes_per_block)
    if rows * bytes_per_block > _INT32_MAX:
        raise ValueError(
            f"{prefix} uniform row_offsets exceed int32 range ({rows} * {bytes_per_block})"
        )
    return bytes_per_block


def _materialize_uniform_row_offsets(
    rows: int,
    bytes_per_block: int,
    *,
    like: torch.Tensor,
    num_slots: int | None = None,
) -> torch.Tensor:
    if like.device.type == "meta" or isinstance(like, FakeTensor):
        shape = (rows + 1,) if num_slots is None else (num_slots, rows + 1)
        return like.new_empty(shape, dtype=torch.int32)
    base = torch.arange(rows + 1, dtype=torch.int32, device=like.device) * bytes_per_block
    if num_slots is None:
        return base
    return base.unsqueeze(0).expand(num_slots, -1).contiguous()


def _materialize_uniform_slot_offsets(
    num_slots: int,
    slot_stride: int,
    *,
    like: torch.Tensor,
) -> torch.Tensor:
    if like.device.type == "meta" or isinstance(like, FakeTensor):
        return like.new_empty((num_slots,), dtype=torch.int64)
    if num_slots == 0 or slot_stride == 0:
        return torch.zeros((num_slots,), dtype=torch.int64, device=like.device)
    return torch.arange(num_slots, dtype=torch.int64, device=like.device) * slot_stride


def _validate_uniform_common(
    tensors: tuple[torch.Tensor, ...],
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
    *,
    prefix: str,
) -> int:
    validate_group_size(group_size)
    resolved_block_size = validate_block_size(block_size)
    if dtype not in _SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(
            f"ConvRot Trellis logical dtype must be float16, bfloat16, or float32, got {dtype}"
        )
    if any(tensor.layout is not torch.strided for tensor in tensors):
        raise ValueError(f"{prefix} weight storage must use strided layout")
    if not torch.compiler.is_compiling() and any(
        tensor.is_neg() or tensor.is_conj() for tensor in tensors
    ):
        raise ValueError(f"{prefix} weight storage must not use negated or conjugated views")
    device = tensors[0].device
    if any(tensor.device != device for tensor in tensors[1:]):
        raise ValueError(
            f"{prefix} weight tensors must share a device, "
            f"got {tuple(tensor.device for tensor in tensors)}"
        )
    return resolved_block_size


def _validate_and_unpack_uniform_2d(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
    *,
    act_per_tensor_scale: torch.Tensor | None,
    require_contiguous: bool,
    allow_1d_scale: bool,
) -> tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor]:
    prefix = "ConvRot Trellis"
    tensors = (bitstreams, block_scales, scale)
    resolved_block_size = _validate_uniform_common(
        tensors, block_size, group_size, dtype, prefix=prefix
    )
    if block_scales.dtype is not torch.uint8 or block_scales.ndim != 2:
        raise ValueError(
            f"{prefix} block_scales must be a 2-D uint8 tensor "
            f"[out, blocks], got {block_scales.dtype} {tuple(block_scales.shape)}"
        )
    rows, blocks_per_row = block_scales.shape
    if bitstreams.dtype is not torch.uint8 or bitstreams.ndim != 2 or bitstreams.shape[0] != rows:
        raise ValueError(
            f"{prefix} uniform bitstreams without row_offsets must be a 2-D uint8 tensor "
            f"[{rows}, row_bytes] (pass row_offsets for 1-D variable-row bitstreams), "
            f"got {bitstreams.dtype} {tuple(bitstreams.shape)}"
        )
    expected_shapes = ((rows,), (rows, 1)) if allow_1d_scale else ((rows, 1),)
    if tuple(scale.shape) not in expected_shapes:
        shape_desc = f"({rows},) or ({rows}, 1)" if allow_1d_scale else f"{(rows, 1)}"
        raise ValueError(f"{prefix} scale must have shape {shape_desc}, got {tuple(scale.shape)}")
    if scale.dtype is not torch.float32:
        raise ValueError(f"{prefix} scale must be float32, got {scale.dtype}")
    validate_activation_scale(act_per_tensor_scale, bitstreams.device, prefix=prefix)
    if require_contiguous and any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError(
            f"{prefix} storage tensors must be contiguous; "
            "use from_quantized to canonicalize storage"
        )
    row_bytes = int(bitstreams.shape[1])
    bytes_per_block = _derive_uniform_bytes_per_block(
        resolved_block_size, rows, blocks_per_row, row_bytes, prefix=prefix
    )
    in_features = blocks_per_row * resolved_block_size
    if in_features % group_size:
        raise ValueError(
            f"{prefix} in_features {in_features} is not divisible by group size {group_size}"
        )
    canonical_bs = bitstreams if bitstreams.is_contiguous() else bitstreams.contiguous()
    _validate_bitstream_ptr_alignment(canonical_bs, prefix=prefix)
    flat_bs = canonical_bs.reshape(-1)
    row_offsets = _materialize_uniform_row_offsets(rows, bytes_per_block, like=flat_bs)
    canonical_scale = scale if scale.ndim == 2 else scale.view(rows, 1)
    return rows, in_features, bytes_per_block, flat_bs, canonical_scale, row_offsets


def _validate_uniform_3d_tensors(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
    *,
    act_per_tensor_scale: torch.Tensor | None,
    require_contiguous: bool,
) -> tuple[int, int, int, int, int]:
    prefix = "ConvRot Trellis 3-D"
    if act_per_tensor_scale is not None:
        raise ValueError(f"{prefix} weights do not support act_per_tensor_scale")
    tensors = (bitstreams, block_scales, scale)
    resolved_block_size = _validate_uniform_common(
        tensors, block_size, group_size, dtype, prefix=prefix
    )
    if block_scales.dtype is not torch.uint8 or block_scales.ndim != 3:
        raise ValueError(
            f"{prefix} block_scales must be a 3-D uint8 tensor "
            f"[num_slots, out, blocks], got {block_scales.dtype} {tuple(block_scales.shape)}"
        )
    num_slots, rows, blocks_per_row = block_scales.shape
    if (
        bitstreams.dtype is not torch.uint8
        or bitstreams.ndim != 3
        or bitstreams.shape[0] != num_slots
        or bitstreams.shape[1] != rows
    ):
        raise ValueError(
            f"{prefix} uniform bitstreams without row_offsets must be a 3-D uint8 tensor "
            f"[{(num_slots, rows)}, row_bytes] (pass row_offsets and slot_offsets for 1-D "
            f"variable-row bitstreams), got {bitstreams.dtype} {tuple(bitstreams.shape)}"
        )
    if scale.dtype is not torch.float32 or tuple(scale.shape) != (num_slots, rows, 1):
        raise ValueError(
            f"{prefix} scale must be float32 with shape {(num_slots, rows, 1)}, "
            f"got {scale.dtype} {tuple(scale.shape)}"
        )
    if require_contiguous and not all(is_slot_contiguous(tensor) for tensor in tensors):
        raise ValueError(
            f"{prefix} per-slot tensors must be contiguous within each slot; "
            "use from_quantized to canonicalize storage"
        )
    return (
        resolved_block_size,
        int(num_slots),
        int(rows),
        int(blocks_per_row),
        int(bitstreams.shape[2]),
    )


def _unpack_uniform_3d_bitstreams(
    bitstreams: torch.Tensor,
    *,
    num_slots: int,
    slot_bytes: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, int | None]:
    prefix = "ConvRot Trellis 3-D"
    canonical_bs = bitstreams if is_slot_contiguous(bitstreams) else bitstreams.contiguous()
    _validate_bitstream_ptr_alignment(canonical_bs, prefix=prefix)
    if num_slots == 0 or slot_bytes == 0:
        flat_bs = canonical_bs.reshape(-1)
        slot_offsets = _materialize_uniform_slot_offsets(num_slots, 0, like=flat_bs)
        return flat_bs, slot_offsets, None
    slot_align = 8 if block_size == 256 else 4
    if canonical_bs.is_contiguous():
        slot_stride = slot_bytes
        flat_bs = canonical_bs.reshape(-1)
        uniform_slot_stride: int | None = None
    else:
        slot_stride = int(canonical_bs.stride(0))
        arena_bytes = (num_slots - 1) * slot_stride + slot_bytes
        if arena_bytes % 4 != 0:
            raise ValueError(
                f"{prefix} bitstreams byte length must be a multiple of 4, got {arena_bytes}"
            )
        flat_bs = torch.as_strided(canonical_bs, (arena_bytes,), (1,))
        uniform_slot_stride = slot_stride
    if num_slots > 1 and slot_stride % slot_align != 0:
        raise ValueError(
            f"{prefix} uniform slot byte stride ({slot_stride}) for block size "
            f"{block_size} must be a multiple of {slot_align}"
        )
    slot_offsets = _materialize_uniform_slot_offsets(num_slots, slot_stride, like=flat_bs)
    return flat_bs, slot_offsets, uniform_slot_stride


def _validate_and_unpack_uniform_3d(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
    *,
    act_per_tensor_scale: torch.Tensor | None,
    require_contiguous: bool,
) -> tuple[int, int, int, int, int | None, torch.Tensor, torch.Tensor, torch.Tensor]:
    resolved_block_size, num_slots, rows, blocks_per_row, row_bytes = _validate_uniform_3d_tensors(
        bitstreams,
        block_scales,
        scale,
        block_size,
        group_size,
        dtype,
        act_per_tensor_scale=act_per_tensor_scale,
        require_contiguous=require_contiguous,
    )
    bytes_per_block = _derive_uniform_bytes_per_block(
        resolved_block_size, rows, blocks_per_row, row_bytes, prefix="ConvRot Trellis 3-D"
    )
    in_features = blocks_per_row * resolved_block_size
    if in_features % group_size:
        raise ValueError(
            f"ConvRot Trellis in_features {in_features} is not divisible by group size {group_size}"
        )
    flat_bs, slot_offsets, uniform_slot_stride = _unpack_uniform_3d_bitstreams(
        bitstreams,
        num_slots=num_slots,
        slot_bytes=rows * row_bytes,
        block_size=resolved_block_size,
    )
    row_offsets = _materialize_uniform_row_offsets(
        rows, bytes_per_block, like=flat_bs, num_slots=num_slots
    )
    return (
        num_slots,
        rows,
        in_features,
        bytes_per_block,
        uniform_slot_stride,
        flat_bs,
        row_offsets,
        slot_offsets,
    )


def validate_trellis_tensors(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    block_size: int | None,
    *,
    inferred_width: int | None = None,
    require_contiguous: bool = True,
    allow_1d_scale: bool = False,
    prefix: str = "ConvRot Trellis",
) -> tuple[int, int, int, torch.Tensor]:
    """Validate trellis tensor shapes, dtypes, alignment, layout, and devices."""
    tensors = (bitstreams, block_scales, scale, row_offsets)
    if any(tensor.layout is not torch.strided for tensor in tensors):
        raise ValueError(f"{prefix} weight storage must use strided layout")

    device = bitstreams.device
    if any(tensor.device != device for tensor in tensors[1:]):
        raise ValueError(
            f"{prefix} weight tensors must share a device, "
            f"got {tuple(tensor.device for tensor in tensors)}"
        )

    if block_size is not None:
        validate_block_size(block_size)
    if bitstreams.dtype is not torch.uint8 or bitstreams.ndim != 1:
        raise ValueError(
            f"{prefix} bitstreams must be a 1-D uint8 tensor "
            f"[total_bytes], got {bitstreams.dtype} {tuple(bitstreams.shape)}"
        )
    validate_bitstream_alignment(bitstreams, prefix=prefix)
    if block_scales.dtype is not torch.uint8 or block_scales.ndim != 2:
        raise ValueError(
            f"{prefix} block_scales must be a 2-D uint8 tensor "
            f"[out, blocks], got {block_scales.dtype} {tuple(block_scales.shape)}"
        )
    rows, blocks_per_row = block_scales.shape
    resolved_block_size = validate_block_size(
        _resolve_block_size(block_size, blocks_per_row, inferred_width, prefix=prefix)
    )
    if row_offsets.dtype is not torch.int32 or tuple(row_offsets.shape) != (rows + 1,):
        raise ValueError(
            f"{prefix} row_offsets must be int32 with shape {(rows + 1,)}, "
            f"got {row_offsets.dtype} {tuple(row_offsets.shape)}"
        )

    expected_shapes = ((rows,), (rows, 1)) if allow_1d_scale else ((rows, 1),)
    if tuple(scale.shape) not in expected_shapes:
        shape_desc = f"({rows},) or ({rows}, 1)" if allow_1d_scale else f"{(rows, 1)}"
        raise ValueError(f"{prefix} scale must have shape {shape_desc}, got {tuple(scale.shape)}")
    if scale.dtype is not torch.float32:
        raise ValueError(f"{prefix} scale must be float32, got {scale.dtype}")

    if require_contiguous and any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError(
            f"{prefix} storage tensors must be contiguous; "
            "use from_quantized to canonicalize storage"
        )
    return rows, blocks_per_row, resolved_block_size, scale.view(rows, 1)


def validate_row_offsets_values(
    offsets_cpu: torch.Tensor,
    *,
    block_size: int | None = None,
    blocks_per_row: int | None = None,
    bitstream_bytes: int | None = None,
) -> torch.Tensor:
    """Validate materialized int64 CPU row offsets against layout bpw bounds and capacity."""
    if offsets_cpu.ndim != 1 or offsets_cpu.numel() < 1:
        raise ValueError(
            "ConvRot Trellis row_offsets must be a non-empty 1-D int32 tensor, "
            f"got shape {tuple(offsets_cpu.shape)}"
        )
    base_offset = int(offsets_cpu[0].item())
    if base_offset < 0:
        raise ValueError(f"ConvRot Trellis row_offsets must be non-negative, got {base_offset}")
    widths_cpu = offsets_cpu[1:] - offsets_cpu[:-1]
    if widths_cpu.numel() > 0:
        low = int(widths_cpu.min().item())
        high = int(widths_cpu.max().item())
        if block_size is not None:
            size = validate_block_size(block_size)
            min_bytes, max_bytes = stored_bytes_bounds(size)
            step_bytes = block_width_step(size)
            if low < min_bytes or high > max_bytes or bool((widths_cpu % step_bytes != 0).any()):
                raise ValueError(
                    f"trellis variable-row widths for block size {size} must be multiples of "
                    f"{step_bytes} in [{min_bytes}, {max_bytes}] bytes, got [{low}, {high}]"
                )
        elif low < 0:
            raise ValueError(
                f"ConvRot Trellis row_offsets must be non-decreasing, got min diff {low}"
            )
    if blocks_per_row is not None and bitstream_bytes is not None:
        required_bytes = int((offsets_cpu[-1] - offsets_cpu[0]).item()) * blocks_per_row
        if required_bytes > bitstream_bytes:
            raise ValueError(
                "ConvRot Trellis variable-row bitstreams is shorter than row_offsets requires: "
                f"need {required_bytes} bytes, got {bitstream_bytes}"
            )
    return widths_cpu


def row_slice_byte_range(
    offsets_cpu: torch.Tensor,
    *,
    blocks_per_row: int,
    start: int,
    length: int,
) -> tuple[int, int]:
    """Return contiguous bitstream ``(offset, byte_length)`` for ``[start, start + length)``."""
    base_offset = int(offsets_cpu[0].item())
    offset = (int(offsets_cpu[start].item()) - base_offset) * blocks_per_row
    byte_length = int((offsets_cpu[start + length] - offsets_cpu[start]).item()) * blocks_per_row
    return offset, byte_length


def validate_storage(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
    *,
    act_per_tensor_scale: torch.Tensor | None = None,
    require_contiguous: bool = True,
) -> tuple[int, int]:
    """Validate ConvRot Trellis storage tensors and return ``(rows, in_features)``."""
    validate_group_size(group_size)
    if dtype not in _SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(
            f"ConvRot Trellis logical dtype must be float16, bfloat16, or float32, got {dtype}"
        )
    rows, blocks_per_row, resolved_block_size, _ = validate_trellis_tensors(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        block_size,
        require_contiguous=require_contiguous,
        allow_1d_scale=False,
        prefix="ConvRot Trellis",
    )
    validate_activation_scale(act_per_tensor_scale, bitstreams.device, prefix="ConvRot Trellis")
    in_features = blocks_per_row * resolved_block_size
    if in_features % group_size:
        raise ValueError(
            f"ConvRot Trellis in_features {in_features} is not divisible by group size {group_size}"
        )
    return rows, in_features


def _validate_stacked_contiguity(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
) -> None:
    if not bitstreams.is_contiguous() or not slot_offsets.is_contiguous():
        raise ValueError(
            "ConvRot Trellis 3-D bitstreams and slot_offsets must be contiguous; "
            "use from_quantized to canonicalize storage"
        )
    if not (
        is_slot_contiguous(block_scales)
        and is_slot_contiguous(scale)
        and is_slot_contiguous(row_offsets)
    ):
        raise ValueError(
            "ConvRot Trellis 3-D per-slot tensors must be contiguous within each slot; "
            "use from_quantized to canonicalize storage"
        )


def _validate_stacked_shapes(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor,
) -> tuple[int, int, int]:
    if bitstreams.dtype is not torch.uint8 or bitstreams.ndim != 1:
        raise ValueError(
            "ConvRot Trellis 3-D bitstreams must be a 1-D uint8 tensor "
            f"[total_bytes], got {bitstreams.dtype} {tuple(bitstreams.shape)}"
        )
    validate_bitstream_alignment(bitstreams, prefix="ConvRot Trellis 3-D")
    if block_scales.dtype is not torch.uint8 or block_scales.ndim != 3:
        raise ValueError(
            "ConvRot Trellis 3-D block_scales must be a 3-D uint8 tensor "
            f"[num_slots, out, blocks], got {block_scales.dtype} {tuple(block_scales.shape)}"
        )
    num_slots, rows, blocks_per_row = block_scales.shape
    if scale.dtype is not torch.float32 or tuple(scale.shape) != (num_slots, rows, 1):
        raise ValueError(
            f"ConvRot Trellis 3-D scale must be float32 with shape {(num_slots, rows, 1)}, "
            f"got {scale.dtype} {tuple(scale.shape)}"
        )
    if row_offsets.dtype is not torch.int32 or tuple(row_offsets.shape) != (num_slots, rows + 1):
        raise ValueError(
            f"ConvRot Trellis 3-D row_offsets must be int32 with shape {(num_slots, rows + 1)}, "
            f"got {row_offsets.dtype} {tuple(row_offsets.shape)}"
        )
    if slot_offsets.dtype is not torch.int64 or tuple(slot_offsets.shape) != (num_slots,):
        raise ValueError(
            f"ConvRot Trellis 3-D slot_offsets must be int64 with shape {(num_slots,)}, "
            f"got {slot_offsets.dtype} {tuple(slot_offsets.shape)}"
        )
    return num_slots, rows, blocks_per_row


def validate_stacked_storage(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    slot_offsets: torch.Tensor | None,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
    *,
    act_per_tensor_scale: torch.Tensor | None = None,
    require_contiguous: bool = True,
) -> tuple[int, int, int]:
    """Validate 3-D stacked ConvRot Trellis storage and return ``(slots, rows, in)``."""
    validate_group_size(group_size)
    resolved_block_size = validate_block_size(block_size)
    if dtype not in _SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(
            f"ConvRot Trellis logical dtype must be float16, bfloat16, or float32, got {dtype}"
        )
    if act_per_tensor_scale is not None:
        raise ValueError("ConvRot Trellis 3-D weights do not support act_per_tensor_scale")
    if slot_offsets is None:
        raise ValueError("ConvRot Trellis 3-D weights require slot_offsets")
    tensors = (bitstreams, block_scales, scale, row_offsets, slot_offsets)
    if any(tensor.layout is not torch.strided for tensor in tensors):
        raise ValueError("ConvRot Trellis 3-D weight storage must use strided layout")
    if not torch.compiler.is_compiling() and any(
        tensor.is_neg() or tensor.is_conj() for tensor in tensors
    ):
        raise ValueError(
            "ConvRot Trellis 3-D weight storage must not use negated or conjugated views"
        )
    device = bitstreams.device
    if any(tensor.device != device for tensor in tensors[1:]):
        raise ValueError(
            "ConvRot Trellis 3-D weight tensors must share a device, "
            f"got {tuple(tensor.device for tensor in tensors)}"
        )
    num_slots, rows, blocks_per_row = _validate_stacked_shapes(
        bitstreams, block_scales, scale, row_offsets, slot_offsets
    )
    if require_contiguous:
        _validate_stacked_contiguity(bitstreams, block_scales, scale, row_offsets, slot_offsets)
    in_features = blocks_per_row * resolved_block_size
    if in_features % group_size:
        raise ValueError(
            f"ConvRot Trellis in_features {in_features} is not divisible by group size {group_size}"
        )
    return num_slots, rows, in_features


def _resolve_trellis_init(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
    row_offsets: torch.Tensor | None,
    act_per_tensor_scale: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    transposed: bool,
) -> tuple[
    tuple[int, ...],
    int,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    int | None,
    int | None,
]:
    if type(transposed) is not bool:
        raise TypeError("ConvRot Trellis transposed must be bool")
    is_stacked = block_scales.ndim == 3
    if is_stacked and transposed:
        raise NotImplementedError("ConvRot Trellis transpose requires a 2-D weight")
    if row_offsets is None:
        if slot_offsets is not None:
            raise ValueError(
                "ConvRot Trellis uniform weights without row_offsets do not accept slot_offsets"
            )
        if is_stacked:
            (
                num_slots,
                rows,
                in_features,
                uniform_w,
                uniform_stride,
                flat_bs,
                derived_offsets,
                derived_slot_offsets,
            ) = _validate_and_unpack_uniform_3d(
                bitstreams,
                block_scales,
                scale,
                block_size,
                group_size,
                dtype,
                act_per_tensor_scale=act_per_tensor_scale,
                require_contiguous=True,
            )
            return (
                (num_slots, rows, in_features),
                in_features,
                flat_bs,
                scale,
                derived_offsets,
                derived_slot_offsets,
                uniform_w,
                uniform_stride,
            )
        rows, in_features, uniform_w, flat_bs, canonical_scale, derived_offsets = (
            _validate_and_unpack_uniform_2d(
                bitstreams,
                block_scales,
                scale,
                block_size,
                group_size,
                dtype,
                act_per_tensor_scale=act_per_tensor_scale,
                require_contiguous=True,
                allow_1d_scale=False,
            )
        )
        logical_shape: tuple[int, ...] = (in_features, rows) if transposed else (rows, in_features)
        return (
            logical_shape,
            in_features,
            flat_bs,
            canonical_scale,
            derived_offsets,
            None,
            uniform_w,
            None,
        )
    if is_stacked:
        num_slots, rows, in_features = validate_stacked_storage(
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            slot_offsets,
            block_size,
            group_size,
            dtype,
            act_per_tensor_scale=act_per_tensor_scale,
            require_contiguous=True,
        )
        return (
            (num_slots, rows, in_features),
            in_features,
            bitstreams,
            scale,
            row_offsets,
            slot_offsets,
            None,
            None,
        )
    if slot_offsets is not None:
        raise ValueError("ConvRot Trellis 2-D weights do not accept slot_offsets")
    rows, in_features = validate_storage(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        block_size,
        group_size,
        dtype,
        act_per_tensor_scale=act_per_tensor_scale,
        require_contiguous=True,
    )
    logical_shape = (in_features, rows) if transposed else (rows, in_features)
    return logical_shape, in_features, bitstreams, scale, row_offsets, None, None, None


class ConvRotTrellisTensor(QuantizedWeight):  # pyright: ignore[reportIncompatibleMethodOverride]
    """Trellis v4 coded ConvRot weight for 2-D linear/embedding and 3-D stacked MoE execution.

    Supports two storage layouts on disk/transport (zero extra metadata keys):

    - **Variable-row storage:** ``bitstreams`` (4-byte-aligned 1-D uint8 ``[total_bytes]``
      with guard-free 4-byte-aligned blocks), ``block_scales`` (uint8 ``[out, blocks]`` or
      ``[num_slots, out, blocks]`` whose low 6 bits hold ``m_b = code & 63``), ``scale``
      (float32 ``[out, 1]`` or ``[num_slots, out, 1]``), and ``row_offsets`` (int32
      ``[out + 1]`` or ``[num_slots, out + 1]``), plus required ``slot_offsets`` (int64
      ``[num_slots]``) for 3-D stacked weights.
    - **Uniform storage (``row_offsets`` omitted):** ``bitstreams`` is 2-D uint8
      ``[out, row_bytes]`` or 3-D uint8 ``[num_slots, out, row_bytes]`` (contiguous or
      slot-contiguous slab view) with no ``row_offsets`` or ``slot_offsets``. The constant
      per-block byte width is derived and validated in O(1) via :class:`TrellisLayout` and
      runtime offsets are materialized on wrap so execution kernels stay unified.

    For 3-D weights, per-slot tensors accept an arbitrary non-overlapping outer
    ``stride(0)`` so interleaved slabs and paged arenas wrap zero-copy via
    :meth:`from_storage`. Wrapping and inference never issue host readbacks or
    synchronizations; validate untrusted variable-row ``row_offsets`` once on CPU with
    :meth:`validate_cpu_slots` (which is O(1) and accepts an empty dict for uniform weights).
    """

    format_id: ClassVar[str] = "convrot_trellis"
    _format_name: ClassVar[str] = "ConvRot Trellis"

    tensor_data_names: ClassVar[tuple[str, ...]] = (
        "bitstreams",
        "block_scales",
        "scale",
    )
    tensor_attribute_names: ClassVar[tuple[str, ...]] = ("block_size", "group_size", "dtype")
    optional_tensor_data_names: ClassVar[tuple[str, ...]] = (
        "row_offsets",
        "act_per_tensor_scale",
        "slot_offsets",
    )
    optional_tensor_attribute_names: ClassVar[tuple[str, ...]] = ("transposed",)
    cpu_validated_slots: ClassVar[tuple[str, ...]] = ("row_offsets",)
    variable_storage_slots: ClassVar[tuple[tuple[str, str], ...]] = (
        ("bitstreams", "slot_offsets"),
    )

    bitstreams: torch.Tensor
    block_scales: torch.Tensor
    scale: torch.Tensor
    row_offsets: torch.Tensor
    block_size: int
    group_size: int
    act_per_tensor_scale: torch.Tensor | None = None
    slot_offsets: torch.Tensor | None = None
    transposed: bool = False
    _uniform_bytes_per_block: int | None = None
    _uniform_slot_stride: int | None = None

    def __new__(
        cls,
        bitstreams: torch.Tensor,
        block_scales: torch.Tensor,
        scale: torch.Tensor,
        block_size: int,
        group_size: int,
        dtype: torch.dtype = torch.bfloat16,
        row_offsets: torch.Tensor | None = None,
        act_per_tensor_scale: torch.Tensor | None = None,
        slot_offsets: torch.Tensor | None = None,
        transposed: bool = False,
        *,
        _validate: bool = True,
        _uniform_bytes_per_block: int | None = None,
        _uniform_slot_stride: int | None = None,
    ) -> ConvRotTrellisTensor:
        is_stacked = block_scales.ndim == 3
        uniform_w = _uniform_bytes_per_block
        uniform_stride = _uniform_slot_stride
        if _validate:
            (
                logical_shape,
                in_features,
                bitstreams,
                scale,
                row_offsets,
                slot_offsets,
                resolved_uniform_w,
                resolved_uniform_stride,
            ) = _resolve_trellis_init(
                bitstreams,
                block_scales,
                scale,
                block_size,
                group_size,
                dtype,
                row_offsets,
                act_per_tensor_scale,
                slot_offsets,
                transposed,
            )
            if resolved_uniform_w is not None:
                uniform_w = resolved_uniform_w
                uniform_stride = resolved_uniform_stride
        elif is_stacked:
            assert row_offsets is not None
            num_slots, rows, blocks = block_scales.shape
            in_features = blocks * block_size
            logical_shape = (num_slots, rows, in_features)
        else:
            assert row_offsets is not None
            rows = block_scales.shape[0]
            in_features = block_scales.shape[1] * block_size
            logical_shape = (in_features, rows) if transposed else (rows, in_features)
        assert row_offsets is not None
        tensor = torch.Tensor._make_wrapper_subclass(
            cls,
            logical_shape,
            strides=(1, max(1, in_features)) if (not is_stacked and transposed) else None,
            device=bitstreams.device,
            dtype=dtype,
            requires_grad=False,
        )
        tensor.bitstreams = bitstreams
        tensor.block_scales = block_scales
        tensor.scale = scale
        tensor.row_offsets = row_offsets
        tensor.block_size = block_size
        tensor.group_size = validate_group_size(group_size)
        tensor.act_per_tensor_scale = act_per_tensor_scale
        tensor.slot_offsets = slot_offsets
        tensor.transposed = transposed
        tensor._uniform_bytes_per_block = uniform_w
        tensor._uniform_slot_stride = uniform_stride
        return cast(ConvRotTrellisTensor, tensor)

    def _apply_fn_to_data(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> Self:
        result = super()._apply_fn_to_data(fn)
        result._uniform_bytes_per_block = self._uniform_bytes_per_block
        result._uniform_slot_stride = self._uniform_slot_stride
        return result

    def _rebuild_with_logical_dtype(self, dtype: torch.dtype) -> Self:
        result = super()._rebuild_with_logical_dtype(dtype)
        result._uniform_bytes_per_block = self._uniform_bytes_per_block
        result._uniform_slot_stride = self._uniform_slot_stride
        return result

    def _on_copied_from(self, src: QuantizedWeight) -> None:
        if (
            not isinstance(src, ConvRotTrellisTensor)
            or self._uniform_bytes_per_block != src._uniform_bytes_per_block
        ):
            self._uniform_bytes_per_block = None
            self._uniform_slot_stride = None

    def __setstate__(self, state: object) -> None:
        super().__setstate__(state)
        if "_uniform_bytes_per_block" not in self.__dict__:
            self._uniform_bytes_per_block = None
        if "_uniform_slot_stride" not in self.__dict__:
            self._uniform_slot_stride = None

    def _export_storage_tensors(self) -> dict[str, torch.Tensor]:
        if self._uniform_bytes_per_block is None:
            return super()._export_storage_tensors()
        if self.ndim == 3:
            num_slots, rows, blocks_per_row = (
                int(self.block_scales.shape[0]),
                int(self.block_scales.shape[1]),
                int(self.block_scales.shape[2]),
            )
            row_bytes = self._uniform_bytes_per_block * blocks_per_row
            if self._uniform_slot_stride is not None and num_slots > 0 and rows * row_bytes > 0:
                bs_view = torch.as_strided(
                    self.bitstreams,
                    (num_slots, rows, row_bytes),
                    (self._uniform_slot_stride, row_bytes, 1),
                )
            else:
                bs_view = self.bitstreams.view(num_slots, rows, row_bytes)
        else:
            rows, blocks_per_row = (
                int(self.block_scales.shape[0]),
                int(self.block_scales.shape[1]),
            )
            row_bytes = self._uniform_bytes_per_block * blocks_per_row
            bs_view = self.bitstreams.view(rows, row_bytes)
        tensors: dict[str, torch.Tensor] = {
            "bitstreams": bs_view,
            "block_scales": self.block_scales,
            "scale": self.scale,
        }
        if self.act_per_tensor_scale is not None:
            tensors["act_per_tensor_scale"] = self.act_per_tensor_scale
        return tensors

    def _require_matrix(self, operation: str) -> None:
        if self.ndim != 2:
            raise NotImplementedError(f"ConvRot Trellis {operation} requires a 2-D weight")

    def _transpose(self) -> Self:
        """Reverse the logical axes while retaining canonical rowwise storage."""
        self._require_matrix("transpose")
        return type(self)(
            self.bitstreams,
            self.block_scales,
            self.scale,
            self.block_size,
            self.group_size,
            self.dtype,
            row_offsets=self.row_offsets,
            act_per_tensor_scale=self.act_per_tensor_scale,
            slot_offsets=None,
            transposed=not self.transposed,
            _uniform_bytes_per_block=self._uniform_bytes_per_block,
            _uniform_slot_stride=self._uniform_slot_stride,
        )

    @classmethod
    def from_quantized(
        cls,
        bitstreams: torch.Tensor,
        block_scales: torch.Tensor,
        scale: torch.Tensor,
        row_offsets: torch.Tensor | None = None,
        *,
        block_size: int,
        group_size: int,
        logical_dtype: torch.dtype = torch.bfloat16,
        act_per_tensor_scale: torch.Tensor | None = None,
        slot_offsets: torch.Tensor | None = None,
    ) -> ConvRotTrellisTensor:
        """Wrap 2-D or 3-D trellis-coded storage without decoding to dense INT8.

        Accepts ``scale`` with or without a trailing singleton dimension and either:

        - **Variable-row storage:** 4-byte-aligned 1-D ``bitstreams`` paired with
          ``row_offsets`` (plus ``slot_offsets`` for 3-D stacked weights), or
        - **Uniform storage (``row_offsets=None``):** 2-D ``[out, row_bytes]`` or
          3-D ``[num_slots, out, row_bytes]`` ``bitstreams`` whose constant per-block
          rate is derived from ``bitstreams.shape[-1]`` and ``block_scales.shape[-1]``
          and whose ``row_offsets`` (and ``slot_offsets`` for 3-D) are synthesized on
          read.

        Contiguous 2-D storage and slot-contiguous 3-D storage (including interleaved
        1-DMA slab views) are reused zero-copy; non-contiguous storage is canonicalized.
        """
        if scale.layout is not torch.strided:
            raise ValueError("ConvRot Trellis weight storage must use strided layout")
        if row_offsets is None:
            if slot_offsets is not None:
                raise ValueError(
                    "ConvRot Trellis uniform weights without row_offsets do not accept slot_offsets"
                )
            if block_scales.ndim == 3:
                canonical_scale = scale.unsqueeze(2) if scale.ndim == 2 else scale
                (
                    _,
                    _,
                    _,
                    uniform_w,
                    uniform_stride,
                    flat_bs,
                    derived_offsets,
                    derived_slot_offsets,
                ) = _validate_and_unpack_uniform_3d(
                    bitstreams,
                    block_scales,
                    canonical_scale,
                    block_size,
                    group_size,
                    logical_dtype,
                    act_per_tensor_scale=act_per_tensor_scale,
                    require_contiguous=False,
                )
                return cls(
                    flat_bs,
                    block_scales if is_slot_contiguous(block_scales) else block_scales.contiguous(),
                    (
                        canonical_scale
                        if is_slot_contiguous(canonical_scale)
                        else canonical_scale.contiguous()
                    ),
                    block_size,
                    group_size,
                    logical_dtype,
                    row_offsets=derived_offsets,
                    act_per_tensor_scale=None,
                    slot_offsets=derived_slot_offsets,
                    _validate=False,
                    _uniform_bytes_per_block=uniform_w,
                    _uniform_slot_stride=uniform_stride,
                )
            _, _, uniform_w, flat_bs, canonical_scale, derived_offsets = (
                _validate_and_unpack_uniform_2d(
                    bitstreams,
                    block_scales,
                    scale,
                    block_size,
                    group_size,
                    logical_dtype,
                    act_per_tensor_scale=act_per_tensor_scale,
                    require_contiguous=False,
                    allow_1d_scale=True,
                )
            )
            return cls(
                flat_bs,
                block_scales.contiguous(),
                canonical_scale.contiguous(),
                block_size,
                group_size,
                logical_dtype,
                row_offsets=derived_offsets,
                act_per_tensor_scale=act_per_tensor_scale,
                slot_offsets=None,
                _validate=False,
                _uniform_bytes_per_block=uniform_w,
            )
        if block_scales.ndim == 3:
            canonical_scale = scale.unsqueeze(2) if scale.ndim == 2 else scale
            validate_stacked_storage(
                bitstreams,
                block_scales,
                canonical_scale,
                row_offsets,
                slot_offsets,
                block_size,
                group_size,
                logical_dtype,
                act_per_tensor_scale=act_per_tensor_scale,
                require_contiguous=False,
            )
            assert slot_offsets is not None
            return cls(
                bitstreams.contiguous(),
                block_scales if is_slot_contiguous(block_scales) else block_scales.contiguous(),
                (
                    canonical_scale
                    if is_slot_contiguous(canonical_scale)
                    else canonical_scale.contiguous()
                ),
                block_size,
                group_size,
                logical_dtype,
                row_offsets=(
                    row_offsets if is_slot_contiguous(row_offsets) else row_offsets.contiguous()
                ),
                act_per_tensor_scale=None,
                slot_offsets=slot_offsets.contiguous(),
                _validate=False,
            )
        if slot_offsets is not None:
            raise ValueError("ConvRot Trellis 2-D weights do not accept slot_offsets")
        canonical_scale = scale.view(-1, 1) if scale.ndim == 1 else scale
        validate_storage(
            bitstreams,
            block_scales,
            canonical_scale,
            row_offsets,
            block_size,
            group_size,
            logical_dtype,
            act_per_tensor_scale=act_per_tensor_scale,
            require_contiguous=False,
        )
        return cls(
            bitstreams.contiguous(),
            block_scales.contiguous(),
            canonical_scale.contiguous(),
            block_size,
            group_size,
            logical_dtype,
            row_offsets=row_offsets.contiguous(),
            act_per_tensor_scale=act_per_tensor_scale,
            slot_offsets=None,
            _validate=False,
        )

    @classmethod
    def from_hp(
        cls,
        hp_tensor: torch.Tensor,
        *,
        group_size: int,
        code_bits: float | torch.Tensor,
        block_size: int | None = None,
        hessian: torch.Tensor | TrellisHessian | None = None,
        hessian_damping: float | None = None,
        act_per_tensor_scale: torch.Tensor | None = None,
    ) -> ConvRotTrellisTensor:
        """Rotate and Trellis v4 encode a 2-D or 3-D high-precision weight.

        ``hp_tensor`` is a float16, bfloat16, or float32 tensor of shape ``[out, in]``
        or ``[num_slots, out, in]``. Non-empty encoding requires an NVIDIA SM80+ CUDA
        device (Triton 3.9+) and finite rotated values; ``hp_tensor`` is detached first.

        ``group_size`` sets the ConvRot block-Hadamard rotation width (16, 64, or 256).
        ``block_size`` optionally sets the Trellis block width in
        ``{16, 32, 64, 128, 256}`` dividing ``in``, defaulting to
        :func:`~piper_kernels.weights.trellis.resolve_block_size`. ``code_bits`` sets
        the exact payload code bits per weight (excluding the 8-bit block scale) as
        either a uniform scalar or a per-row tensor (``[out]`` for 2-D or
        ``[num_slots, out]`` for 3-D), with every value an exact rung in
        :func:`~piper_kernels.weights.trellis.supported_code_bits`.

        Optionally pass ``hessian`` (a raw 2-D unrotated second-moment matrix
        ``[in, in]`` or a reusable :class:`~piper_kernels.weights.trellis.TrellisHessian`)
        and ``hessian_damping`` (default ``0.1`` for raw tensors) to run Block-LDLQ
        error feedback across blocks from right to left. ``act_per_tensor_scale`` is
        accepted on 2-D weights only.
        """
        source = hp_tensor.detach()
        validate_hp_weight(source, group_size, ndims=(2, 3))
        if source.ndim == 3:
            if act_per_tensor_scale is not None:
                raise ValueError("ConvRot Trellis 3-D weights do not support act_per_tensor_scale")
        else:
            validate_activation_scale(act_per_tensor_scale, source.device, prefix="ConvRot Trellis")
        bitstreams, block_scales, scale, row_offsets, slot_offsets, resolved_block_size = (
            encode_hp_trellis(
                source,
                group_size=group_size,
                code_bits=code_bits,
                block_size=block_size,
                hessian=hessian,
                hessian_damping=hessian_damping,
            )
        )
        uniform_w: int | None = None
        if not isinstance(code_bits, torch.Tensor):
            blocks_per_row = int(block_scales.shape[-1])
            uniform_w = (
                0
                if blocks_per_row == 0
                else TrellisLayout.from_code_bits(resolved_block_size, code_bits).bytes_per_block
            )
        return cls(
            bitstreams,
            block_scales,
            scale,
            resolved_block_size,
            group_size,
            source.dtype,
            row_offsets=row_offsets,
            act_per_tensor_scale=act_per_tensor_scale,
            slot_offsets=slot_offsets,
            _validate=False,
            _uniform_bytes_per_block=uniform_w,
        )

    def _decode_rows_to_int8(
        self,
        *,
        n_rows: int | torch.SymInt,
        in_features: int,
        block_scales: torch.Tensor,
        row_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode all rows (``row_indices=None``) or only the indexed rows into INT8."""
        use_triton = (
            runtime.supports_device(self.device)
            and not isinstance(self.bitstreams, FakeTensor)
            and detect_fake_mode() is None
        )
        if use_triton:
            values = torch.empty((n_rows, in_features), device=self.device, dtype=torch.int8)
            decode_variable_rows_int8_out(
                self.bitstreams,
                block_scales,
                self.row_offsets,
                self.block_size,
                values,
                row_indices=row_indices,
            )
            return values
        return decode_variable_rows_reference(
            self.bitstreams,
            block_scales,
            self.row_offsets,
            self.block_size,
            row_indices=row_indices,
        )

    def dequantize(self, output_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Recover the logical weight in the unrotated basis and requested dtype."""
        if output_dtype is None:
            output_dtype = self.dtype
        if output_dtype not in _SUPPORTED_LOGICAL_DTYPES:
            raise ValueError(
                "ConvRot Trellis dequantization output dtype must be float16, bfloat16, or "
                f"float32, got {output_dtype}"
            )
        if self.ndim == 3:
            num_slots, rows, in_features = validate_stacked_storage(
                self.bitstreams,
                self.block_scales,
                self.scale,
                self.row_offsets,
                self.slot_offsets,
                self.block_size,
                self.group_size,
                self.dtype,
                act_per_tensor_scale=self.act_per_tensor_scale,
                require_contiguous=True,
            )
            assert self.slot_offsets is not None
            if (
                self.device.type == "meta"
                or num_slots == 0
                or rows == 0
                or in_features == 0
                or isinstance(self.bitstreams, FakeTensor)
                or detect_fake_mode() is not None
            ):
                return self.bitstreams.new_empty(self.shape, dtype=output_dtype)
            use_triton = (
                runtime.supports_device(self.device)
                and not isinstance(self.bitstreams, FakeTensor)
                and detect_fake_mode() is None
            )
            if use_triton:
                values = torch.empty(
                    (num_slots, rows, in_features), device=self.device, dtype=torch.int8
                )
                decode_slots_int8_out(
                    self.bitstreams,
                    self.block_scales,
                    values,
                    block_size=self.block_size,
                    row_offsets=self.row_offsets,
                    slot_offsets=self.slot_offsets,
                )
            else:
                slot_values = [
                    decode_variable_rows_reference(
                        self.bitstreams[int(self.slot_offsets[s].item()) :],
                        self.block_scales[s],
                        self.row_offsets[s],
                        self.block_size,
                    )
                    for s in range(num_slots)
                ]
                values = torch.stack(slot_values, dim=0)
            with torch.amp.autocast(values.device.type, enabled=False):
                return dequantize_weight(values, self.scale, self.group_size, output_dtype)

        rows, in_features = validate_storage(
            self.bitstreams,
            self.block_scales,
            self.scale,
            self.row_offsets,
            self.block_size,
            self.group_size,
            self.dtype,
            act_per_tensor_scale=self.act_per_tensor_scale,
            require_contiguous=True,
        )
        if (
            self.device.type == "meta"
            or rows == 0
            or in_features == 0
            or isinstance(self.bitstreams, FakeTensor)
            or detect_fake_mode() is not None
        ):
            return self.bitstreams.new_empty(self.shape, dtype=output_dtype)

        values = self._decode_rows_to_int8(
            n_rows=rows,
            in_features=in_features,
            block_scales=self.block_scales,
        )
        with torch.amp.autocast(values.device.type, enabled=False):
            result = dequantize_weight(values, self.scale, self.group_size, output_dtype)
        return result.t() if self.transposed else result

    def _validate_storage_for_export(self) -> None:
        require_untransposed(self, "storage export")
        if self.ndim == 3:
            validate_stacked_storage(
                self.bitstreams,
                self.block_scales,
                self.scale,
                self.row_offsets,
                self.slot_offsets,
                self.block_size,
                self.group_size,
                self.dtype,
                act_per_tensor_scale=self.act_per_tensor_scale,
                require_contiguous=True,
            )
            return
        validate_storage(
            self.bitstreams,
            self.block_scales,
            self.scale,
            self.row_offsets,
            self.block_size,
            self.group_size,
            self.dtype,
            act_per_tensor_scale=self.act_per_tensor_scale,
            require_contiguous=True,
        )

    @property
    def capabilities(self) -> WeightCapabilities:
        """Return meta-safe layout capabilities for this ConvRot Trellis weight."""
        if self.transposed:
            return WeightCapabilities(direct_execution=False)
        if self.ndim == 3:
            return WeightCapabilities(direct_execution=True)
        if self.ndim != 2:
            return WeightCapabilities(direct_execution=False)
        return WeightCapabilities(
            direct_execution=True,
            addmm_update=False,
            add_update=False,
            column_sharding=True,
        )

    def _resolve_cpu_slot_offsets(
        self,
        slot_offsets_override: torch.Tensor | None,
        num_slots: int,
    ) -> torch.Tensor | None:
        if slot_offsets_override is not None:
            if (
                slot_offsets_override.ndim != 1
                or slot_offsets_override.dtype is not torch.int64
                or tuple(slot_offsets_override.shape) != (num_slots,)
            ):
                raise ValueError(
                    "ConvRotTrellisTensor validate_cpu_slots slot 'slot_offsets' must be 1-D "
                    f"int64 with shape {(num_slots,)}, "
                    f"got {slot_offsets_override.dtype} {tuple(slot_offsets_override.shape)}"
                )
            return slot_offsets_override.detach().to(device="cpu", dtype=torch.int64)
        if (
            self.slot_offsets is not None
            and self.slot_offsets.device.type == "cpu"
            and not isinstance(self.slot_offsets, FakeTensor)
        ):
            return self.slot_offsets.detach().to(device="cpu", dtype=torch.int64)
        return None

    def _validate_stacked_cpu_slots(
        self,
        offsets: torch.Tensor,
        slot_offsets_override: torch.Tensor | None,
    ) -> None:
        num_slots, rows = int(self.shape[0]), int(self.shape[1])
        blocks_per_row = int(self.block_scales.shape[2])
        total_bytes = int(self.bitstreams.numel())
        if (
            offsets.ndim != 2
            or offsets.dtype is not torch.int32
            or tuple(offsets.shape) != (num_slots, rows + 1)
        ):
            raise ValueError(
                "ConvRotTrellisTensor validate_cpu_slots slot 'row_offsets' must be 2-D int32 "
                f"with shape {(num_slots, rows + 1)}, got {offsets.dtype} {tuple(offsets.shape)}"
            )
        slot_offsets_cpu = self._resolve_cpu_slot_offsets(slot_offsets_override, num_slots)
        if num_slots == 0:
            return

        offsets_cpu = offsets.detach().to(device="cpu", dtype=torch.int64)
        bases = offsets_cpu[:, 0]
        if bool((bases != 0).any()):
            bad_idx = int((bases != 0).nonzero()[0].item())
            raise ValueError(
                "ConvRot Trellis 3-D row_offsets must start at 0 per slot, "
                f"got {int(bases[bad_idx].item())} at slot {bad_idx}"
            )
        size = validate_block_size(self.block_size)
        widths = offsets_cpu[:, 1:] - offsets_cpu[:, :-1]
        if widths.numel() > 0:
            min_bytes, max_bytes = stored_bytes_bounds(size)
            step_bytes = block_width_step(size)
            low = int(widths.min().item())
            high = int(widths.max().item())
            if low < min_bytes or high > max_bytes or bool((widths % step_bytes != 0).any()):
                raise ValueError(
                    f"trellis variable-row widths for block size {size} must be multiples of "
                    f"{step_bytes} in [{min_bytes}, {max_bytes}] bytes, got [{low}, {high}]"
                )
        required_bytes = offsets_cpu[:, -1] * blocks_per_row
        if slot_offsets_cpu is not None:
            if bool((slot_offsets_cpu < 0).any()) or bool((slot_offsets_cpu > total_bytes).any()):
                raise ValueError(f"ConvRot Trellis slot_offsets must be in [0, {total_bytes}]")
            slot_align = 8 if size == 256 else 4
            if bool((slot_offsets_cpu % slot_align != 0).any()):
                raise ValueError(
                    f"ConvRot Trellis slot_offsets for block size {size} must be multiples of "
                    f"{slot_align}"
                )
            avail = total_bytes - slot_offsets_cpu
            if bool((required_bytes > avail).any()):
                bad_idx = int((required_bytes > avail).nonzero()[0].item())
                raise ValueError(
                    "ConvRot Trellis variable-row bitstreams is shorter than row_offsets "
                    f"requires at slot {bad_idx}: need {int(required_bytes[bad_idx].item())} "
                    f"bytes, got {int(avail[bad_idx].item())}"
                )
        elif bool((required_bytes > total_bytes).any()):
            bad_idx = int((required_bytes > total_bytes).nonzero()[0].item())
            raise ValueError(
                "ConvRot Trellis variable-row bitstreams is shorter than row_offsets "
                f"requires at slot {bad_idx}: need {int(required_bytes[bad_idx].item())} "
                f"bytes, got {total_bytes}"
            )

    def _validate_cpu_row_offsets(
        self,
        offsets: torch.Tensor,
        *,
        operation: str,
    ) -> torch.Tensor:
        rows = int(self.shape[0])
        if (
            offsets.ndim != 1
            or offsets.dtype is not torch.int32
            or tuple(offsets.shape) != (rows + 1,)
        ):
            raise ValueError(
                f"ConvRotTrellisTensor {operation} slot 'row_offsets' must be 1-D int32 with shape "
                f"{(rows + 1,)}, got {offsets.dtype} {tuple(offsets.shape)}"
            )
        offsets_cpu = offsets.detach().to(device="cpu", dtype=torch.int64)
        validate_row_offsets_values(
            offsets_cpu,
            block_size=self.block_size,
            blocks_per_row=int(self.block_scales.shape[1]),
            bitstream_bytes=int(self.bitstreams.numel()),
        )
        return offsets_cpu

    def validate_cpu_slots(self, cpu_slots: Mapping[str, torch.Tensor]) -> None:
        """Validate CPU-resident ``row_offsets`` (and optional ``slot_offsets`` for 3-D).

        Uniform weights (constructed without ``row_offsets``) are validated in O(1) from
        their storage shapes, so ``cpu_slots`` may be empty.
        """
        require_untransposed(self, "validate_cpu_slots")
        self._validate_storage_for_export()
        is_uniform = self._uniform_bytes_per_block is not None
        if self.ndim == 3:
            validated = validate_cpu_slot_mapping(
                self,
                cpu_slots,
                expected_names=() if is_uniform else ("row_offsets",),
                optional_names=("row_offsets", "slot_offsets") if is_uniform else ("slot_offsets",),
                operation="validate_cpu_slots",
            )
            if "row_offsets" in validated:
                self._validate_stacked_cpu_slots(
                    validated["row_offsets"],
                    validated.get("slot_offsets"),
                )
            elif "slot_offsets" in validated:
                self._resolve_cpu_slot_offsets(validated["slot_offsets"], int(self.shape[0]))
            return
        validated = validate_cpu_slot_mapping(
            self,
            cpu_slots,
            expected_names=() if is_uniform else ("row_offsets",),
            optional_names=("row_offsets",) if is_uniform else (),
            operation="validate_cpu_slots",
        )
        if "row_offsets" in validated:
            self._validate_cpu_row_offsets(validated["row_offsets"], operation="validate_cpu_slots")

    def _resolve_row_offset_cpu_slots(
        self,
        cpu_slots: Mapping[str, torch.Tensor] | None,
    ) -> tuple[Mapping[str, torch.Tensor] | None, tuple[str, ...]]:
        if self._uniform_bytes_per_block is not None:
            return cpu_slots, ()
        resolved = cpu_slots
        if (
            resolved is None
            and self.row_offsets.device.type == "cpu"
            and not isinstance(self.row_offsets, FakeTensor)
        ):
            resolved = {"row_offsets": self.row_offsets}
        return resolved, ("row_offsets",)

    def row_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> RowSlicePlan:
        """Return contiguous spans for Trellis rows ``[start, end)``."""
        resolved_cpu_slots, expected_cpu = self._resolve_row_offset_cpu_slots(cpu_slots)
        _, _, validated_cpu, metadata = validate_row_slice_bounds(
            self,
            start,
            end,
            cpu_slots=resolved_cpu_slots,
            expected_cpu_slots=expected_cpu,
        )
        length = end - start
        blocks_per_row = int(self.block_scales.shape[1])
        if self._uniform_bytes_per_block is not None:
            row_bytes = self._uniform_bytes_per_block * blocks_per_row
            slots: dict[str, SlotSpan | None] = {
                "bitstreams": SlotSpan(start * row_bytes, (length, row_bytes)),
                "block_scales": SlotSpan(start * blocks_per_row, (length, blocks_per_row)),
                "scale": SlotSpan(start, (length, 1)),
            }
            if self.act_per_tensor_scale is not None:
                slots["act_per_tensor_scale"] = None
            return RowSlicePlan(slots=slots, metadata=metadata)
        offsets_cpu = self._validate_cpu_row_offsets(
            validated_cpu["row_offsets"], operation="row_slice_plan"
        )
        offset, byte_length = row_slice_byte_range(
            offsets_cpu,
            blocks_per_row=blocks_per_row,
            start=start,
            length=length,
        )
        slots = {
            "bitstreams": SlotSpan(offset, (byte_length,)),
            "block_scales": SlotSpan(start * blocks_per_row, (length, blocks_per_row)),
            "scale": SlotSpan(start, (length, 1)),
            "row_offsets": SlotSpan(start, (length + 1,)),
        }
        if self.act_per_tensor_scale is not None:
            slots["act_per_tensor_scale"] = None
        return RowSlicePlan(slots=slots, metadata=metadata)

    def col_slice_plan(
        self,
        start: int,
        end: int,
        *,
        cpu_slots: Mapping[str, torch.Tensor] | None = None,
    ) -> ColSlicePlan:
        """Return per-slot spans for Trellis columns ``[start, end)``."""
        resolved_cpu_slots, expected_cpu = self._resolve_row_offset_cpu_slots(cpu_slots)
        rows, _, validated_cpu, metadata = validate_col_slice_bounds(
            self,
            start,
            end,
            alignment=self.group_size,
            cpu_slots=resolved_cpu_slots,
            expected_cpu_slots=expected_cpu,
        )
        length = end - start
        if start % self.block_size or length % self.block_size:
            raise ValueError(
                "ConvRotTrellisTensor col_slice_plan requires start and length to align to "
                f"block_size {self.block_size}, got [{start}, {end})"
            )
        blocks_per_row = int(self.block_scales.shape[1])
        block_start = start // self.block_size
        block_end = end // self.block_size
        block_length = block_end - block_start
        block_scales_span = strided_2d_slot_span(
            rows,
            blocks_per_row,
            block_start,
            block_end,
            shape=(rows, block_length),
        )
        if self._uniform_bytes_per_block is not None:
            w0 = self._uniform_bytes_per_block
            row_bytes = w0 * blocks_per_row
            out_row_bytes = w0 * block_length
            bitstreams_span: SlotSpan | StridedSlotSpan | GatherSlotSpan = strided_2d_slot_span(
                rows,
                row_bytes,
                block_start * w0,
                block_end * w0,
                shape=(rows, out_row_bytes),
            )
            slots: dict[str, ColSliceSlot] = {
                "bitstreams": bitstreams_span,
                "block_scales": block_scales_span,
                "scale": None,
            }
            if self.act_per_tensor_scale is not None:
                slots["act_per_tensor_scale"] = None
            return ColSlicePlan(slots=slots, metadata=metadata)
        offsets_cpu = self._validate_cpu_row_offsets(
            validated_cpu["row_offsets"], operation="col_slice_plan"
        )
        widths_cpu = offsets_cpu[1:] - offsets_cpu[:-1]
        width_sum = int((offsets_cpu[-1] - offsets_cpu[0]).item())
        total_out_bytes = width_sum * block_length
        if total_out_bytes == 0:
            bitstreams_span = SlotSpan(0, (0,))
        elif rows == 1:
            w0 = int(widths_cpu[0].item())
            bitstreams_span = SlotSpan(w0 * block_start, (total_out_bytes,))
        elif block_start == 0 and block_length == blocks_per_row:
            bitstreams_span = SlotSpan(0, (total_out_bytes,))
        elif bool((widths_cpu == widths_cpu[0]).all()):
            w0 = int(widths_cpu[0].item())
            bitstreams_span = StridedSlotSpan(
                offset=w0 * block_start,
                chunk=w0 * block_length,
                stride=w0 * blocks_per_row,
                num_chunks=rows,
                shape=(total_out_bytes,),
            )
        else:
            row_starts = (
                (offsets_cpu[:-1] - offsets_cpu[0]) * blocks_per_row + widths_cpu * block_start
            ).contiguous()
            row_lengths = (widths_cpu * block_length).contiguous()
            bitstreams_span = GatherSlotSpan(
                offsets=row_starts,
                lengths=row_lengths,
                shape=(total_out_bytes,),
            )
        slots = {
            "bitstreams": bitstreams_span,
            "block_scales": block_scales_span,
            "scale": None,
            "row_offsets": None,
        }
        if self.act_per_tensor_scale is not None:
            slots["act_per_tensor_scale"] = None
        return ColSlicePlan(slots=slots, metadata=metadata)

    def empty_active(
        self,
        target_type: type[torch.Tensor],
        *,
        device: torch.device | str,
    ) -> torch.Tensor:
        """Allocate an uninitialized ``ConvRotInt8Tensor`` matching this Trellis weight."""
        self._require_matrix("empty_active")
        target_device = validate_empty_active_args(self, target_type, device)
        if target_type is not ConvRotInt8Tensor:
            raise NotImplementedError(
                f"{type(self).__name__} does not support transcoding to {target_type.__name__}"
            )
        rows, in_features = int(self.shape[0]), int(self.shape[1])
        qdata = torch.empty((rows, in_features), dtype=torch.int8, device=target_device)
        scale = torch.empty((rows, 1), dtype=torch.float32, device=target_device)
        act_scale = (
            None
            if self.act_per_tensor_scale is None
            else torch.empty((), dtype=torch.float32, device=target_device)
        )
        return ConvRotInt8Tensor(
            qdata,
            scale,
            self.group_size,
            self.dtype,
            act_per_tensor_scale=act_scale,
        )

    def transcode_into(self, target: torch.Tensor) -> None:
        """Decode this Trellis weight in place into a preallocated ``ConvRotInt8Tensor``."""
        self._require_matrix("transcode_into")
        validate_transcode_target_type(self, target, supported_types=(ConvRotInt8Tensor,))
        assert isinstance(target, ConvRotInt8Tensor)
        require_untransposed(target, "transcode_into")
        target._validate_storage_for_export()
        if target.ndim != 2 or tuple(target.shape) != tuple(self.shape):
            raise ValueError(
                f"ConvRotTrellisTensor transcode_into target shape mismatch: "
                f"expected {tuple(self.shape)}, got {tuple(target.shape)}"
            )
        if target.dtype is not self.dtype:
            raise ValueError(
                f"ConvRotTrellisTensor transcode_into target dtype mismatch: "
                f"expected {self.dtype}, got {target.dtype}"
            )
        if target.group_size != self.group_size:
            raise ValueError(
                f"ConvRotTrellisTensor transcode_into target group_size mismatch: "
                f"expected {self.group_size}, got {target.group_size}"
            )
        if target.device != self.device:
            raise ValueError(
                f"ConvRotTrellisTensor transcode_into requires source and target on the same "
                f"device, got {self.device} and {target.device}"
            )
        if (self.act_per_tensor_scale is None) != (target.act_per_tensor_scale is None):
            raise ValueError(
                "ConvRotTrellisTensor transcode_into requires matching act_per_tensor_scale "
                "presence between source and target"
            )
        if not runtime.supports_device(self.device):
            raise ValueError(
                "ConvRot Trellis transcode_into requires a supported Triton accelerator; "
                f"decoding is unavailable on {self.device}"
            )
        rows = int(self.shape[0])
        blocks_per_row = int(self.block_scales.shape[1])
        if rows > 0 and blocks_per_row > 0:
            decode_variable_rows_int8_out(
                self.bitstreams,
                self.block_scales,
                self.row_offsets,
                self.block_size,
                target.qdata,
            )
        if target.scale is not self.scale:
            target.scale.copy_(self.scale)
        if self.act_per_tensor_scale is not None:
            assert target.act_per_tensor_scale is not None
            if target.act_per_tensor_scale is not self.act_per_tensor_scale:
                target.act_per_tensor_scale.copy_(self.act_per_tensor_scale)

    def _shard(self, dim: int, start: int, length: int) -> Self:
        from ._structural import shard_trellis_weight  # noqa: PLC0415

        return cast(Self, shard_trellis_weight(self, dim, start, length))

    @classmethod
    def _concat_rows(cls, weights: Sequence[QuantizedWeight]) -> Self:
        from ._structural import concat_trellis_rows  # noqa: PLC0415

        return cast(Self, concat_trellis_rows(cls, cast("Sequence[ConvRotTrellisTensor]", weights)))


register_view_ops(ConvRotTrellisTensor)
register_matrix_ops(ConvRotTrellisTensor)
ConvRotTrellisTensor.implements(
    [
        torch.ops.aten.add_.Tensor,
        torch.ops.aten.addmm_.default,
        torch.ops.aten.new_zeros.default,
        torch.ops.aten.split.Tensor,
    ]
)(unsupported_operation_dispatch)


@ConvRotTrellisTensor.implements(torch.ops.aten.embedding.default)
def _embedding_dispatch(
    _func: Callable[..., torch.Tensor],
    _types: tuple[type, ...],
    args: tuple[Any, ...],
    _kwargs: dict[str, Any],
) -> torch.Tensor:
    """Decode and dequantize only the looked-up Trellis rows, never the full table.

    The remaining arguments (``padding_idx``, ``scale_grad_by_freq``, ``sparse``) affect
    only gradients, which frozen quantized weights do not have.
    """
    weight, indices = args[0], args[1]
    assert isinstance(weight, ConvRotTrellisTensor)
    weight._require_matrix("embedding")
    require_untransposed(weight, "embedding")
    _, in_features = validate_storage(
        weight.bitstreams,
        weight.block_scales,
        weight.scale,
        weight.row_offsets,
        weight.block_size,
        weight.group_size,
        weight.dtype,
        act_per_tensor_scale=weight.act_per_tensor_scale,
        require_contiguous=True,
    )
    rows = indices.reshape(-1)
    selected_scale = weight.scale.index_select(0, rows)
    n_rows = rows.shape[0]
    if weight.device.type == "meta" or n_rows == 0 or in_features == 0:
        return weight.bitstreams.new_empty((*indices.shape, in_features), dtype=weight.dtype)
    selected_block_scales = weight.block_scales.index_select(0, rows)
    values = weight._decode_rows_to_int8(
        n_rows=n_rows,
        in_features=in_features,
        block_scales=selected_block_scales,
        row_indices=rows,
    )
    with torch.amp.autocast(values.device.type, enabled=False):
        result = dequantize_weight(values, selected_scale, weight.group_size, weight.dtype)
    return result.view(*indices.shape, in_features)


__all__ = [
    "ConvRotTrellisTensor",
    "row_slice_byte_range",
    "validate_row_offsets_values",
    "validate_stacked_storage",
    "validate_storage",
]
