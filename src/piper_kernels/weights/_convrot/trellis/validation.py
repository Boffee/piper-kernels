"""Pure storage, alignment, and row-offset validation helpers for ConvRot Trellis weights."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels.weights._convrot._quantization import (
    SUPPORTED_LOGICAL_DTYPES,
    validate_activation_scale,
)
from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._dispatch import (
    QuantizedWeight,
    is_slot_contiguous,
    validate_cpu_slot_mapping,
)
from piper_kernels.weights.trellis._layout import (
    block_width_step,
    stored_bytes_bounds,
    trellis_slot_align,
    uniform_3d_span_bytes,
    validate_block_size,
    validate_uniform_3d_slot_stride,
    validate_uniform_trellis_row_bytes,
)

_INT32_MAX = (1 << 31) - 1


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
    """Validate 4-byte length, storage-offset, and data-pointer alignment of Trellis bitstreams."""
    if bitstreams.shape[-1] % 4 != 0:
        raise ValueError(
            f"{prefix} bitstreams byte length must be a multiple of 4, got {bitstreams.shape[-1]}"
        )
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


def _effective_uniform_width(uniform_w: int, rows: int, block_size: int) -> int:
    return stored_bytes_bounds(block_size)[0] if uniform_w == 0 and rows > 0 else uniform_w


def _materialize_uniform_row_offsets(
    rows: int,
    bytes_per_block: int,
    *,
    like: torch.Tensor | None = None,
    num_slots: int | None = None,
) -> torch.Tensor:
    if rows * bytes_per_block > _INT32_MAX:
        raise ValueError(
            f"ConvRot Trellis uniform row_offsets exceed int32 range ({rows} * {bytes_per_block})"
        )
    if like is not None and (like.device.type == "meta" or isinstance(like, FakeTensor)):
        shape = (rows + 1,) if num_slots is None else (num_slots, rows + 1)
        return like.new_empty(shape, dtype=torch.int32)
    device = torch.device("cpu") if like is None else like.device
    base = (
        torch.zeros((rows + 1,), dtype=torch.int32, device=device)
        if bytes_per_block == 0
        else torch.arange(
            0, rows * bytes_per_block + 1, bytes_per_block, dtype=torch.int32, device=device
        )
    )
    return base if num_slots is None else base.unsqueeze(0).expand(num_slots, -1).contiguous()


def _materialize_uniform_slot_offsets(
    num_slots: int,
    slot_stride: int,
    *,
    like: torch.Tensor | None = None,
) -> torch.Tensor:
    if like is not None and (like.device.type == "meta" or isinstance(like, FakeTensor)):
        return like.new_empty((num_slots,), dtype=torch.int64)
    device = torch.device("cpu") if like is None else like.device
    if num_slots == 0 or slot_stride == 0:
        return torch.zeros((num_slots,), dtype=torch.int64, device=device)
    return torch.arange(0, num_slots * slot_stride, slot_stride, dtype=torch.int64, device=device)


def _unpack_uniform_3d_bitstreams(
    bitstreams: torch.Tensor,
    *,
    num_slots: int,
    rows: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    row_bytes = int(bitstreams.shape[2])
    slot_bytes = rows * row_bytes
    if num_slots == 0 or slot_bytes == 0:
        flat_bs = bitstreams.reshape(-1)
        return flat_bs, _materialize_uniform_slot_offsets(num_slots, 0, like=flat_bs)
    validate_uniform_3d_slot_stride(
        bitstreams,
        num_slots=num_slots,
        rows=rows,
        row_bytes=row_bytes,
        block_size=block_size,
        prefix="ConvRot Trellis 3-D",
    )
    if bitstreams.is_contiguous():
        slot_stride = slot_bytes
        flat_bs = bitstreams.reshape(-1)
    else:
        slot_stride = int(bitstreams.stride(0))
        span = uniform_3d_span_bytes(num_slots, rows, row_bytes, slot_stride)
        flat_bs = torch.as_strided(bitstreams, (span,), (1,))
    return flat_bs, _materialize_uniform_slot_offsets(num_slots, slot_stride, like=flat_bs)


def _resolve_varrow_cpu_slots(
    weight: object,
    cs: Mapping[str, torch.Tensor] | None,
    *,
    expected_names: tuple[str, ...],
    operation: str,
) -> Mapping[str, torch.Tensor]:
    if cs is None:
        auto = {
            name: tensor
            for name in expected_names
            if isinstance(tensor := getattr(weight, name), torch.Tensor)
            and tensor.device.type == "cpu"
            and not isinstance(tensor, FakeTensor)
        }
        if len(auto) == len(expected_names):
            cs = auto
    return validate_cpu_slot_mapping(
        cast(QuantizedWeight, weight),
        {} if cs is None else cs,
        expected_names=expected_names,
        operation=operation,
    )


def _collect_storage_tensors(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    *,
    stacked: bool,
    prefix: str,
) -> tuple[torch.Tensor, ...]:
    if stacked:
        if row_offsets is None:
            if slot_offsets is not None:
                raise ValueError(
                    f"{prefix} uniform weights without row_offsets do not accept slot_offsets "
                    "(row_offsets and slot_offsets must both be provided or both be None)"
                )
            return (bitstreams, block_scales, scale)
        if slot_offsets is None:
            raise ValueError(
                f"{prefix} variable-row weights require slot_offsets "
                "(row_offsets and slot_offsets must both be provided or both be None)"
            )
        return (bitstreams, block_scales, scale, row_offsets, slot_offsets)
    if slot_offsets is not None:
        if row_offsets is None:
            raise ValueError(
                "ConvRot Trellis uniform weights without row_offsets do not accept slot_offsets"
            )
        raise ValueError("ConvRot Trellis 2-D weights do not accept slot_offsets")
    return (
        (bitstreams, block_scales, scale)
        if row_offsets is None
        else (bitstreams, block_scales, scale, row_offsets)
    )


def _validate_bitstreams_and_offsets(
    bitstreams: torch.Tensor,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    *,
    lead_shape: tuple[int, ...],
    blocks_per_row: int,
    resolved_block_size: int,
    stacked: bool,
    prefix: str,
) -> None:
    expected_ndim = 3 if stacked else 2
    rows = lead_shape[-1]
    if row_offsets is None:
        if (
            bitstreams.dtype is not torch.uint8
            or bitstreams.ndim != expected_ndim
            or tuple(bitstreams.shape[:-1]) != lead_shape
        ):
            hint = (
                "pass row_offsets and slot_offsets for 1-D variable-row bitstreams"
                if stacked
                else "pass row_offsets for 1-D variable-row bitstreams"
            )
            raise ValueError(
                f"{prefix} uniform bitstreams without row_offsets must be a {expected_ndim}-D "
                f"uint8 tensor [{lead_shape}, row_bytes] ({hint}), "
                f"got {bitstreams.dtype} {tuple(bitstreams.shape)}"
            )
        row_bytes = int(bitstreams.shape[-1])
        validate_uniform_trellis_row_bytes(
            resolved_block_size, int(blocks_per_row), row_bytes, prefix=prefix
        )
        validate_bitstream_alignment(bitstreams, prefix=prefix)
        if stacked and is_slot_contiguous(bitstreams):
            validate_uniform_3d_slot_stride(
                bitstreams,
                num_slots=int(lead_shape[0]),
                rows=int(rows),
                row_bytes=row_bytes,
                block_size=resolved_block_size,
                prefix=prefix,
            )
        return
    if bitstreams.dtype is not torch.uint8 or bitstreams.ndim != 1:
        raise ValueError(
            f"{prefix} bitstreams must be a 1-D uint8 tensor "
            f"[total_bytes], got {bitstreams.dtype} {tuple(bitstreams.shape)}"
        )
    validate_bitstream_alignment(bitstreams, prefix=prefix)
    expected_roff_shape = (*lead_shape[:-1], rows + 1)
    if row_offsets.dtype is not torch.int32 or tuple(row_offsets.shape) != expected_roff_shape:
        raise ValueError(
            f"{prefix} row_offsets must be int32 with shape {expected_roff_shape}, "
            f"got {row_offsets.dtype} {tuple(row_offsets.shape)}"
        )
    if stacked:
        assert slot_offsets is not None
        if slot_offsets.dtype is not torch.int64 or tuple(slot_offsets.shape) != (lead_shape[0],):
            raise ValueError(
                f"{prefix} slot_offsets must be int64 with shape {(lead_shape[0],)}, "
                f"got {slot_offsets.dtype} {tuple(slot_offsets.shape)}"
            )


def _validate_storage_contiguity(
    tensors: tuple[torch.Tensor, ...],
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    *,
    stacked: bool,
    prefix: str,
) -> None:
    if not stacked:
        if any(not tensor.is_contiguous() for tensor in tensors):
            raise ValueError(
                f"{prefix} storage tensors must be contiguous; "
                "use from_quantized to canonicalize storage"
            )
        return
    if row_offsets is not None:
        assert slot_offsets is not None
        if not bitstreams.is_contiguous() or not slot_offsets.is_contiguous():
            raise ValueError(
                f"{prefix} bitstreams and slot_offsets must be contiguous; "
                "use from_quantized to canonicalize storage"
            )
    per_slot = (
        (bitstreams, block_scales, scale)
        if row_offsets is None
        else (block_scales, scale, row_offsets)
    )
    if any(not is_slot_contiguous(t) for t in per_slot):
        raise ValueError(
            f"{prefix} per-slot tensors must be contiguous per slot; "
            "use from_quantized to canonicalize storage"
        )


def _validate_trellis_tensors_core(  # noqa: PLR0913 - unified 2-D/3-D storage validator
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    block_size: int | None,
    *,
    stacked: bool,
    inferred_width: int | None = None,
    require_contiguous: bool = True,
    allow_squeezed_scale: bool = False,
    expected_device: torch.device | None = None,
    expected_bscales_shape: tuple[int, ...] | None = None,
    prefix: str = "ConvRot Trellis",
) -> tuple[tuple[int, ...], int, int, torch.Tensor]:
    """Validate 2-D or 3-D uniform/variable-row Trellis tensors with one source of truth."""
    tensors = _collect_storage_tensors(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        slot_offsets,
        stacked=stacked,
        prefix=prefix,
    )
    if any(tensor.layout is not torch.strided for tensor in tensors):
        raise ValueError(f"{prefix} weight storage must use strided layout")
    if not torch.compiler.is_compiling() and any(
        tensor.is_neg() or tensor.is_conj() for tensor in tensors
    ):
        raise ValueError(f"{prefix} weight storage must not use negated or conjugated views")

    device = bitstreams.device if expected_device is None else expected_device
    if any(tensor.device != device for tensor in tensors):
        raise ValueError(
            f"{prefix} weight tensors must share a device (expected {device}), "
            f"got {tuple(tensor.device for tensor in tensors)}"
        )

    if block_size is not None:
        validate_block_size(block_size)
    expected_ndim = 3 if stacked else 2
    bscales_desc = "[num_slots, out, blocks]" if stacked else "[out, blocks]"
    if block_scales.dtype is not torch.uint8 or block_scales.ndim != expected_ndim:
        raise ValueError(
            f"{prefix} block_scales must be a {expected_ndim}-D uint8 tensor "
            f"{bscales_desc}, got {block_scales.dtype} {tuple(block_scales.shape)}"
        )
    if expected_bscales_shape is not None and tuple(block_scales.shape) != expected_bscales_shape:
        raise ValueError(
            f"{prefix} block_scales must be uint8 with shape {expected_bscales_shape}, "
            f"got {block_scales.dtype} {tuple(block_scales.shape)}"
        )

    lead_shape = block_scales.shape[:-1]
    blocks_per_row = block_scales.shape[-1]
    resolved_block_size = validate_block_size(
        _resolve_block_size(block_size, blocks_per_row, inferred_width, prefix=prefix)
    )

    expected_scale_shapes = (
        (lead_shape, (*lead_shape, 1)) if allow_squeezed_scale else ((*lead_shape, 1),)
    )
    if tuple(scale.shape) not in expected_scale_shapes:
        shape_desc = (
            f"{lead_shape} or {(*lead_shape, 1)}" if allow_squeezed_scale else f"{(*lead_shape, 1)}"
        )
        raise ValueError(f"{prefix} scale must have shape {shape_desc}, got {tuple(scale.shape)}")
    if scale.dtype is not torch.float32:
        raise ValueError(f"{prefix} scale must be float32, got {scale.dtype}")

    _validate_bitstreams_and_offsets(
        bitstreams,
        row_offsets,
        slot_offsets,
        lead_shape=lead_shape,
        blocks_per_row=blocks_per_row,
        resolved_block_size=resolved_block_size,
        stacked=stacked,
        prefix=prefix,
    )
    if require_contiguous:
        _validate_storage_contiguity(
            tensors,
            bitstreams,
            block_scales,
            scale,
            row_offsets,
            slot_offsets,
            stacked=stacked,
            prefix=prefix,
        )

    resolved_scale = scale if scale.ndim == len(lead_shape) + 1 else scale.view(*lead_shape, 1)
    return lead_shape, blocks_per_row, resolved_block_size, resolved_scale


def validate_trellis_tensors(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    block_size: int | None,
    *,
    inferred_width: int | None = None,
    require_contiguous: bool = True,
    allow_1d_scale: bool = False,
    prefix: str = "ConvRot Trellis",
) -> tuple[int, int, int, torch.Tensor]:
    """Validate 2-D uniform or variable-row trellis tensor shapes, dtypes, alignment, and layout."""
    lead_shape, blocks_per_row, resolved_block_size, scale_2d = _validate_trellis_tensors_core(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        None,
        block_size,
        stacked=False,
        inferred_width=inferred_width,
        require_contiguous=require_contiguous,
        allow_squeezed_scale=allow_1d_scale,
        prefix=prefix,
    )
    return lead_shape[0], blocks_per_row, resolved_block_size, scale_2d


def validate_stacked_trellis_tensors(  # noqa: PLR0913 - mirrors 3-D storage slots
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    block_size: int,
    *,
    require_contiguous: bool = True,
    allow_2d_scale: bool = False,
    expected_device: torch.device | None = None,
    expected_bscales_shape: tuple[int, int, int] | None = None,
    prefix: str = "ConvRot Trellis 3-D",
) -> tuple[int, int, int, int]:
    """Validate 3-D uniform or variable-row trellis tensor shapes, dtypes, alignment, and layout."""
    lead_shape, blocks_per_row, resolved_block_size, _ = _validate_trellis_tensors_core(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        slot_offsets,
        block_size,
        stacked=True,
        require_contiguous=require_contiguous,
        allow_squeezed_scale=allow_2d_scale,
        expected_device=expected_device,
        expected_bscales_shape=expected_bscales_shape,
        prefix=prefix,
    )
    return lead_shape[0], lead_shape[1], blocks_per_row, resolved_block_size


def _validate_width_bounds(widths: torch.Tensor, block_size: int) -> None:
    if widths.numel() == 0:
        return
    size = validate_block_size(block_size)
    min_bytes, max_bytes = stored_bytes_bounds(size)
    step_bytes = block_width_step(size)
    low = int(widths.min().item())
    high = int(widths.max().item())
    if low < min_bytes or high > max_bytes or bool((widths % step_bytes != 0).any()):
        raise ValueError(
            f"trellis variable-row widths for block size {size} must be multiples of "
            f"{step_bytes} in [{min_bytes}, {max_bytes}] bytes, got [{low}, {high}]"
        )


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
        if block_size is not None:
            _validate_width_bounds(widths_cpu, block_size)
        else:
            low = int(widths_cpu.min().item())
            if low < 0:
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


def resolve_cpu_slot_offsets(
    slot_offsets_override: torch.Tensor | None,
    weight_slot_offsets: torch.Tensor | None,
    num_slots: int,
    *,
    operation: str = "validate_cpu_slots",
) -> torch.Tensor | None:
    """Resolve and validate CPU-resident int64 ``slot_offsets`` for 3-D stacked weights."""
    if slot_offsets_override is not None:
        if (
            slot_offsets_override.ndim != 1
            or slot_offsets_override.dtype is not torch.int64
            or tuple(slot_offsets_override.shape) != (num_slots,)
        ):
            raise ValueError(
                f"ConvRotTrellisTensor {operation} slot 'slot_offsets' must be 1-D "
                f"int64 with shape {(num_slots,)}, "
                f"got {slot_offsets_override.dtype} {tuple(slot_offsets_override.shape)}"
            )
        return slot_offsets_override.detach().to(device="cpu", dtype=torch.int64)
    if (
        weight_slot_offsets is not None
        and weight_slot_offsets.device.type == "cpu"
        and not isinstance(weight_slot_offsets, FakeTensor)
    ):
        return weight_slot_offsets.detach().to(device="cpu", dtype=torch.int64)
    return None


def validate_stacked_cpu_slots(
    offsets: torch.Tensor,
    slot_offsets_override: torch.Tensor | None,
    *,
    weight_slot_offsets: torch.Tensor | None,
    num_slots: int,
    rows: int,
    blocks_per_row: int,
    block_size: int,
    bitstream_bytes: int,
    operation: str = "validate_cpu_slots",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Validate CPU-resident 3-D ``row_offsets`` and optional ``slot_offsets`` values."""
    if (
        offsets.ndim != 2
        or offsets.dtype is not torch.int32
        or tuple(offsets.shape) != (num_slots, rows + 1)
    ):
        raise ValueError(
            f"ConvRotTrellisTensor {operation} slot 'row_offsets' must be 2-D int32 "
            f"with shape {(num_slots, rows + 1)}, got {offsets.dtype} {tuple(offsets.shape)}"
        )
    slot_offsets_cpu = resolve_cpu_slot_offsets(
        slot_offsets_override, weight_slot_offsets, num_slots, operation=operation
    )
    offsets_cpu = offsets.detach().to(device="cpu", dtype=torch.int64)
    if num_slots == 0:
        return offsets_cpu, slot_offsets_cpu

    bases = offsets_cpu[:, 0]
    if bool((bases != 0).any()):
        bad_idx = int((bases != 0).nonzero()[0].item())
        raise ValueError(
            "ConvRot Trellis 3-D row_offsets must start at 0 per slot, "
            f"got {int(bases[bad_idx].item())} at slot {bad_idx}"
        )
    size = validate_block_size(block_size)
    widths = offsets_cpu[:, 1:] - offsets_cpu[:, :-1]
    _validate_width_bounds(widths, size)
    required_bytes = offsets_cpu[:, -1] * blocks_per_row
    if slot_offsets_cpu is not None:
        if bool((slot_offsets_cpu < 0).any()) or bool((slot_offsets_cpu > bitstream_bytes).any()):
            raise ValueError(f"ConvRot Trellis slot_offsets must be in [0, {bitstream_bytes}]")
        slot_align = trellis_slot_align(size)
        if bool((slot_offsets_cpu % slot_align != 0).any()):
            raise ValueError(
                f"ConvRot Trellis slot_offsets for block size {size} must be multiples of "
                f"{slot_align}"
            )
        avail = bitstream_bytes - slot_offsets_cpu
    else:
        avail = torch.full((num_slots,), bitstream_bytes, dtype=torch.int64)
    if bool((required_bytes > avail).any()):
        bad_idx = int((required_bytes > avail).nonzero()[0].item())
        raise ValueError(
            "ConvRot Trellis variable-row bitstreams is shorter than row_offsets "
            f"requires at slot {bad_idx}: need {int(required_bytes[bad_idx].item())} "
            f"bytes, got {int(avail[bad_idx].item())}"
        )
    return offsets_cpu, slot_offsets_cpu


def validate_cpu_row_offsets(
    offsets: torch.Tensor,
    *,
    rows: int,
    block_size: int,
    blocks_per_row: int,
    bitstream_bytes: int,
    operation: str,
) -> torch.Tensor:
    """Validate 2-D CPU-resident ``row_offsets`` shape, dtype, bounds, and bitstream capacity."""
    if offsets.ndim != 1 or offsets.dtype is not torch.int32 or tuple(offsets.shape) != (rows + 1,):
        raise ValueError(
            f"ConvRotTrellisTensor {operation} slot 'row_offsets' must be 1-D int32 with shape "
            f"{(rows + 1,)}, got {offsets.dtype} {tuple(offsets.shape)}"
        )
    offsets_cpu = offsets.detach().to(device="cpu", dtype=torch.int64)
    validate_row_offsets_values(
        offsets_cpu,
        block_size=block_size,
        blocks_per_row=blocks_per_row,
        bitstream_bytes=bitstream_bytes,
    )
    return offsets_cpu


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


def _validate_storage_core(  # noqa: PLR0913 - mirrors 2-D/3-D storage validation
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
    *,
    stacked: bool,
    act_per_tensor_scale: torch.Tensor | None = None,
    require_contiguous: bool = True,
) -> tuple[tuple[int, ...], int]:
    validate_group_size(group_size)
    if dtype not in SUPPORTED_LOGICAL_DTYPES:
        raise ValueError(
            f"ConvRot Trellis logical dtype must be float16, bfloat16, or float32, got {dtype}"
        )
    if stacked and act_per_tensor_scale is not None:
        raise ValueError("ConvRot Trellis 3-D weights do not support act_per_tensor_scale")
    lead_shape, blocks_per_row, resolved_block_size, _ = _validate_trellis_tensors_core(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        slot_offsets,
        block_size,
        stacked=stacked,
        require_contiguous=require_contiguous,
        allow_squeezed_scale=False,
        prefix="ConvRot Trellis 3-D" if stacked else "ConvRot Trellis",
    )
    if not stacked:
        validate_activation_scale(act_per_tensor_scale, bitstreams.device, prefix="ConvRot Trellis")
    in_features = blocks_per_row * resolved_block_size
    if in_features % group_size:
        raise ValueError(
            f"ConvRot Trellis in_features {in_features} is not divisible by group size {group_size}"
        )
    return lead_shape, in_features


def validate_storage(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
    *,
    act_per_tensor_scale: torch.Tensor | None = None,
    require_contiguous: bool = True,
) -> tuple[int, int]:
    """Validate ConvRot Trellis storage tensors and return ``(rows, in_features)``."""
    lead_shape, in_features = _validate_storage_core(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        None,
        block_size,
        group_size,
        dtype,
        stacked=False,
        act_per_tensor_scale=act_per_tensor_scale,
        require_contiguous=require_contiguous,
    )
    return lead_shape[0], in_features


def validate_stacked_storage(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None,
    slot_offsets: torch.Tensor | None,
    block_size: int,
    group_size: int,
    dtype: torch.dtype,
    *,
    act_per_tensor_scale: torch.Tensor | None = None,
    require_contiguous: bool = True,
) -> tuple[int, int, int]:
    """Validate 3-D stacked ConvRot Trellis storage and return ``(slots, rows, in)``."""
    lead_shape, in_features = _validate_storage_core(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        slot_offsets,
        block_size,
        group_size,
        dtype,
        stacked=True,
        act_per_tensor_scale=act_per_tensor_scale,
        require_contiguous=require_contiguous,
    )
    return lead_shape[0], lead_shape[1], in_features


def _canonicalize_storage_tensor(tensor: torch.Tensor, *, stacked_slot: bool) -> torch.Tensor:
    ok = is_slot_contiguous(tensor) if stacked_slot else tensor.is_contiguous()
    return tensor if ok else tensor.contiguous()


__all__ = [
    "resolve_cpu_slot_offsets",
    "row_slice_byte_range",
    "validate_bitstream_alignment",
    "validate_cpu_row_offsets",
    "validate_row_offsets_values",
    "validate_stacked_cpu_slots",
    "validate_stacked_storage",
    "validate_stacked_trellis_tensors",
    "validate_storage",
    "validate_trellis_tensors",
]
