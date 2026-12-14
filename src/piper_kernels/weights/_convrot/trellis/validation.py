"""Pure storage, alignment, and row-offset validation helpers for ConvRot Trellis weights."""

from __future__ import annotations

import torch
from torch._guards import detect_fake_mode
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels.weights._convrot._quantization import (
    SUPPORTED_LOGICAL_DTYPES,
    validate_activation_scale,
)
from piper_kernels.weights._convrot._rotation import validate_group_size
from piper_kernels.weights._dispatch import is_slot_contiguous
from piper_kernels.weights.trellis._layout import (
    TrellisLayout,
    block_width_step,
    stored_bytes_bounds,
    validate_block_size,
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
    if bitstreams.shape[0] % 4 != 0:
        raise ValueError(
            f"{prefix} bitstreams byte length must be a multiple of 4, got {bitstreams.shape[0]}"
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


def _derive_uniform_bytes_per_block(
    block_size: int,
    rows: int,
    blocks_per_row: int,
    row_bytes: int,
    *,
    prefix: str,
) -> int:
    resolved = validate_block_size(block_size)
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
    TrellisLayout.from_storage(resolved, bytes_per_block)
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
    if rows * bytes_per_block > _INT32_MAX:
        raise ValueError(
            f"ConvRot Trellis uniform row_offsets exceed int32 range ({rows} * {bytes_per_block})"
        )
    if like.device.type == "meta" or isinstance(like, FakeTensor):
        shape = (rows + 1,) if num_slots is None else (num_slots, rows + 1)
        return like.new_empty(shape, dtype=torch.int32)
    base = (
        torch.zeros((rows + 1,), dtype=torch.int32, device=like.device)
        if bytes_per_block == 0
        else torch.arange(
            0, rows * bytes_per_block + 1, bytes_per_block, dtype=torch.int32, device=like.device
        )
    )
    return base if num_slots is None else base.unsqueeze(0).expand(num_slots, -1).contiguous()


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
    return torch.arange(
        0, num_slots * slot_stride, slot_stride, dtype=torch.int64, device=like.device
    )


def _unpack_uniform_3d_bitstreams(
    bitstreams: torch.Tensor,
    *,
    num_slots: int,
    slot_bytes: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    prefix = "ConvRot Trellis 3-D"
    if num_slots == 0 or slot_bytes == 0:
        flat_bs = bitstreams.reshape(-1)
        return flat_bs, _materialize_uniform_slot_offsets(num_slots, 0, like=flat_bs)
    slot_align = 8 if block_size == 256 else 4
    if bitstreams.is_contiguous():
        slot_stride = slot_bytes
        flat_bs = bitstreams.reshape(-1)
    else:
        slot_stride = int(bitstreams.stride(0))
        flat_bs = torch.as_strided(bitstreams, ((num_slots - 1) * slot_stride + slot_bytes,), (1,))
    if num_slots > 1 and slot_stride % slot_align != 0:
        raise ValueError(
            f"{prefix} uniform slot byte stride ({slot_stride}) for block size "
            f"{block_size} must be a multiple of {slot_align}"
        )
    return flat_bs, _materialize_uniform_slot_offsets(num_slots, slot_stride, like=flat_bs)


def _unpack_uniform_bitstreams(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    block_size: int,
    *,
    is_stacked: bool,
    require_contiguous: bool,
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Validate uniform N-D bitstreams and materialize 1-D bitstreams + derived offsets."""
    prefix = "ConvRot Trellis 3-D" if is_stacked else "ConvRot Trellis"
    ndim = 3 if is_stacked else 2
    if bitstreams.layout is not torch.strided:
        raise ValueError(f"{prefix} weight storage must use strided layout")
    if block_scales.dtype is not torch.uint8 or block_scales.ndim != ndim:
        shape_hint = "[num_slots, out, blocks]" if is_stacked else "[out, blocks]"
        raise ValueError(
            f"{prefix} block_scales must be a {ndim}-D uint8 tensor {shape_hint}, "
            f"got {block_scales.dtype} {tuple(block_scales.shape)}"
        )
    leading = block_scales.shape[:-1]
    if (
        bitstreams.dtype is not torch.uint8
        or bitstreams.ndim != ndim
        or bitstreams.shape[:-1] != leading
    ):
        var_hint = "row_offsets and slot_offsets" if is_stacked else "row_offsets"
        lead_desc = f"{tuple(leading)}" if is_stacked else f"{leading[0]}"
        raise ValueError(
            f"{prefix} uniform bitstreams without row_offsets must be a {ndim}-D uint8 tensor "
            f"[{lead_desc}, row_bytes] (pass {var_hint} for 1-D variable-row bitstreams), "
            f"got {bitstreams.dtype} {tuple(bitstreams.shape)}"
        )
    is_canon = is_slot_contiguous(bitstreams) if is_stacked else bitstreams.is_contiguous()
    if require_contiguous and not is_canon:
        msg = (
            f"{prefix} per-slot tensors must be contiguous within each slot; "
            if is_stacked
            else f"{prefix} storage tensors must be contiguous; "
        )
        raise ValueError(f"{msg}use from_quantized to canonicalize storage")
    rows, blocks_per_row, row_bytes = (
        int(leading[-1]),
        int(block_scales.shape[-1]),
        int(bitstreams.shape[-1]),
    )
    bytes_per_block = _derive_uniform_bytes_per_block(
        block_size, rows, blocks_per_row, row_bytes, prefix=prefix
    )
    canonical_bs = bitstreams if is_canon else bitstreams.contiguous()
    num_slots = int(leading[0]) if is_stacked else None
    if num_slots is None:
        flat_bs, slot_offsets = canonical_bs.reshape(-1), None
    else:
        flat_bs, slot_offsets = _unpack_uniform_3d_bitstreams(
            canonical_bs, num_slots=num_slots, slot_bytes=rows * row_bytes, block_size=block_size
        )
    row_offsets = _materialize_uniform_row_offsets(
        rows, bytes_per_block, like=flat_bs, num_slots=num_slots
    )
    return bytes_per_block, flat_bs, row_offsets, slot_offsets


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
        slot_align = 8 if size == 256 else 4
        if bool((slot_offsets_cpu % slot_align != 0).any()):
            raise ValueError(
                f"ConvRot Trellis slot_offsets for block size {size} must be multiples of "
                f"{slot_align}"
            )
        avail = bitstream_bytes - slot_offsets_cpu
        if bool((required_bytes > avail).any()):
            bad_idx = int((required_bytes > avail).nonzero()[0].item())
            raise ValueError(
                "ConvRot Trellis variable-row bitstreams is shorter than row_offsets "
                f"requires at slot {bad_idx}: need {int(required_bytes[bad_idx].item())} "
                f"bytes, got {int(avail[bad_idx].item())}"
            )
    elif bool((required_bytes > bitstream_bytes).any()):
        bad_idx = int((required_bytes > bitstream_bytes).nonzero()[0].item())
        raise ValueError(
            "ConvRot Trellis variable-row bitstreams is shorter than row_offsets "
            f"requires at slot {bad_idx}: need {int(required_bytes[bad_idx].item())} "
            f"bytes, got {bitstream_bytes}"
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
    if dtype not in SUPPORTED_LOGICAL_DTYPES:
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
    if dtype not in SUPPORTED_LOGICAL_DTYPES:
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
    "validate_storage",
    "validate_trellis_tensors",
]
