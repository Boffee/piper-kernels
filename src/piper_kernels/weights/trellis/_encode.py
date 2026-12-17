"""Host orchestration for 2-D and 3-D uniform and variable-row Trellis v4 encoding."""

from __future__ import annotations

import torch

from piper_kernels._triton import runtime
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot._quantization import validate_hp_weight
from piper_kernels.weights._convrot._rotation import rotate_groups

from ._encoder.dispatch import encode_matrix, encode_variable_matrix, max_encode_chunk_rows
from ._hessian import TrellisHessian, factorize_rotated_hessian, validate_hessian_argument
from ._layout import (
    TrellisLayout,
    resolve_block_size,
    resolve_code_bits_widths,
    validate_block_size,
)
from ._nvidia import supports_encoder_device

_INT32_MAX = (1 << 31) - 1


def _require_encoder_device(device: torch.device) -> None:
    """Raise unless ``device`` is an NVIDIA SM80+ CUDA GPU with Triton 3.9+ Gluon support."""
    target = AcceleratorTarget.from_device(device)
    supported = (
        target.is_nvidia_cuda
        and runtime.supports_device(device)
        and supports_encoder_device(device)
    )
    if not supported:
        raise ValueError(
            "trellis encoding requires an NVIDIA CUDA device (SM80+) with Triton 3.9+, "
            f"got {device}"
        )


def _encode_chunk(
    src_rows: torch.Tensor,
    layout: TrellisLayout,
    *,
    group_size: int,
    feedback: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rotated = rotate_groups(src_rows.float(), group_size)
    if not bool(torch.isfinite(rotated).all()):
        raise ValueError("trellis encoding requires a finite weight")
    return encode_matrix(rotated, layout, feedback=feedback)


def _encode_uniform_rows(
    flat_source: torch.Tensor,
    layout: TrellisLayout,
    *,
    group_size: int,
    chunk_rows: int,
    feedback: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    total_rows, in_features = flat_source.shape
    if total_rows <= chunk_rows:
        bits_3d, block_scales, scale = _encode_chunk(
            flat_source, layout, group_size=group_size, feedback=feedback
        )
        return bits_3d.reshape(-1), block_scales, scale
    device = flat_source.device
    blocks = in_features // layout.block_size
    bits_3d = torch.empty(
        (total_rows, blocks, layout.bytes_per_block), dtype=torch.uint8, device=device
    )
    block_scales = torch.empty((total_rows, blocks), dtype=torch.uint8, device=device)
    scale = torch.empty((total_rows, 1), dtype=torch.float32, device=device)
    for start in range(0, total_rows, chunk_rows):
        end = min(total_rows, start + chunk_rows)
        bits_3d[start:end], block_scales[start:end], scale[start:end] = _encode_chunk(
            flat_source[start:end], layout, group_size=group_size, feedback=feedback
        )
    return bits_3d.reshape(-1), block_scales, scale


def _pack_rate_chunks(
    flat_widths: torch.Tensor,
    unique_widths: list[int],
    chunk_rows: int,
) -> list[list[tuple[int, torch.Tensor]]]:
    """Pack whole rate buckets into chunks of at most ``chunk_rows`` (first-fit decreasing)."""
    rate_slices: list[tuple[int, torch.Tensor]] = []
    for width in unique_widths:
        row_idx = torch.nonzero(flat_widths == width, as_tuple=False).reshape(-1)
        for s in range(0, int(row_idx.numel()), chunk_rows):
            rate_slices.append((width, row_idx[s : s + chunk_rows]))
    rate_slices.sort(key=lambda item: -int(item[1].numel()))
    chunks: list[list[tuple[int, torch.Tensor]]] = []
    chunk_sizes: list[int] = []
    for item in rate_slices:
        sz = int(item[1].numel())
        for ci, cur_sz in enumerate(chunk_sizes):
            if cur_sz + sz <= chunk_rows:
                chunks[ci].append(item)
                chunk_sizes[ci] += sz
                break
        else:
            chunks.append([item])
            chunk_sizes.append(sz)
    for chunk in chunks:
        chunk.sort(key=lambda item: item[0])
    return chunks


def _encode_variable_rows(
    flat_source: torch.Tensor,
    widths_2d_cpu: torch.Tensor,
    unique_widths: list[int],
    *,
    block_size: int,
    group_size: int,
    chunk_rows: int,
    feedback: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    num_slots, out_features = widths_2d_cpu.shape
    total_rows, in_features = flat_source.shape
    blocks = in_features // block_size
    device = flat_source.device

    row_offsets_i64 = torch.zeros((num_slots, out_features + 1), dtype=torch.int64)
    torch.cumsum(widths_2d_cpu.to(torch.int64), dim=1, out=row_offsets_i64[:, 1:])
    slot_end = row_offsets_i64[:, -1]
    if (max_end := int(slot_end.max().item())) > _INT32_MAX:
        raise ValueError(
            f"trellis row_offsets exceed int32 limit ({_INT32_MAX}); max slot sum is {max_end}"
        )

    slot_bytes = slot_end * blocks
    slot_offsets_cpu = torch.zeros((num_slots,), dtype=torch.int64)
    if num_slots > 1:
        torch.cumsum(slot_bytes[:-1], dim=0, out=slot_offsets_cpu[1:])
    row_byte_starts_gpu = (
        (slot_offsets_cpu[:, None] + row_offsets_i64[:, :-1] * blocks).reshape(-1).to(device=device)
    )

    bitstreams = torch.empty((int(slot_bytes.sum().item()),), dtype=torch.uint8, device=device)
    block_scales = torch.empty((total_rows, blocks), dtype=torch.uint8, device=device)
    scale = torch.empty((total_rows, 1), dtype=torch.float32, device=device)

    flat_widths = widths_2d_cpu.reshape(-1)
    chunk_specs = (
        [(None, flat_widths, unique_widths)]
        if total_rows <= chunk_rows
        else [
            (
                idx := torch.cat([item[1] for item in chunk]),
                flat_widths.index_select(0, idx),
                sorted({item[0] for item in chunk}),
            )
            for chunk in _pack_rate_chunks(flat_widths, unique_widths, chunk_rows)
        ]
    )
    for chunk_idx_cpu, chunk_widths, chunk_unique in chunk_specs:
        if chunk_idx_cpu is None:
            chunk_idx_gpu = None
            src_chunk = flat_source
            starts_chunk = row_byte_starts_gpu
            bscales_chunk = block_scales
            scale_chunk = scale
        else:
            chunk_idx_gpu = chunk_idx_cpu.to(device=device)
            src_chunk = flat_source.index_select(0, chunk_idx_gpu)
            starts_chunk = row_byte_starts_gpu.index_select(0, chunk_idx_gpu)
            chunk_n = int(chunk_idx_cpu.numel())
            bscales_chunk = torch.empty((chunk_n, blocks), dtype=torch.uint8, device=device)
            scale_chunk = torch.empty((chunk_n, 1), dtype=torch.float32, device=device)
        rotated = rotate_groups(src_chunk.float(), group_size)
        if not bool(torch.isfinite(rotated).all()):
            raise ValueError("trellis encoding requires a finite weight")
        encode_variable_matrix(
            rotated,
            chunk_widths,
            chunk_unique,
            block_size=block_size,
            row_byte_starts_gpu=starts_chunk,
            bitstreams_out=bitstreams,
            block_scales_out=bscales_chunk,
            scale_out=scale_chunk,
            feedback=feedback,
        )
        if chunk_idx_gpu is not None:
            block_scales.index_copy_(0, chunk_idx_gpu, bscales_chunk)
            scale.index_copy_(0, chunk_idx_gpu, scale_chunk)

    return (
        bitstreams,
        block_scales,
        scale,
        row_offsets_i64.to(device=device, dtype=torch.int32),
        slot_offsets_cpu.to(device=device, dtype=torch.int64),
    )


def _resolve_feedback(
    hessian: torch.Tensor | TrellisHessian | None,
    damping: float | None,
    *,
    group_size: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor | None:
    if isinstance(hessian, TrellisHessian):
        return hessian.feedback.detach()
    if isinstance(hessian, torch.Tensor):
        assert damping is not None
        feedback, _ = factorize_rotated_hessian(
            hessian, group_size=group_size, block_size=block_size, damping=damping, device=device
        )
        return feedback
    return None


def encode_hp_trellis(
    source: torch.Tensor,
    *,
    group_size: int,
    code_bits: float | torch.Tensor,
    block_size: int | None = None,
    hessian: torch.Tensor | TrellisHessian | None = None,
    hessian_damping: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
    """Rotate and Trellis v4 encode a 2-D ``[out, in]`` or 3-D ``[slots, out, in]`` weight."""
    validate_hp_weight(source, group_size, ndims=(2, 3))
    is_stacked = source.ndim == 3
    lead_shape = source.shape[:-1]
    num_slots, out_features, in_features = (
        source.shape if is_stacked else (1, source.shape[0], source.shape[1])
    )
    resolved_block = (
        resolve_block_size(in_features) if block_size is None else validate_block_size(block_size)
    )
    if in_features <= 0 or in_features % resolved_block:
        raise ValueError(
            f"trellis in_features {in_features} must be a positive multiple of "
            f"block_size {resolved_block}"
        )

    uniform_width, row_widths_cpu = resolve_code_bits_widths(
        code_bits,
        block_size=resolved_block,
        expected_shape=tuple(lead_shape),
        weight_device=source.device,
    )
    damping = validate_hessian_argument(
        hessian,
        hessian_damping,
        in_features=in_features,
        group_size=group_size,
        block_size=resolved_block,
        weight_device=source.device,
    )

    blocks = in_features // resolved_block
    total_rows = num_slots * out_features
    device = source.device
    if total_rows == 0:
        bscales_empty = source.new_empty((*lead_shape, blocks), dtype=torch.uint8)
        scale_empty = source.new_empty((*lead_shape, 1), dtype=torch.float32)
        if uniform_width is not None:
            return (
                source.new_empty((*lead_shape, blocks * uniform_width), dtype=torch.uint8),
                bscales_empty,
                scale_empty,
                None,
                None,
                resolved_block,
            )
        return (
            source.new_empty((0,), dtype=torch.uint8),
            bscales_empty,
            scale_empty,
            torch.zeros((*lead_shape[:-1], out_features + 1), dtype=torch.int32, device=device),
            torch.zeros((num_slots,), dtype=torch.int64, device=device) if is_stacked else None,
            resolved_block,
        )

    unique_widths = (
        [int(w) for w in torch.unique(row_widths_cpu, sorted=True).tolist()]
        if row_widths_cpu is not None
        else []
    )
    encode_uniform_width = unique_widths[0] if len(unique_widths) == 1 else uniform_width

    _require_encoder_device(device)
    with torch.no_grad(), torch.amp.autocast(device.type, enabled=False):
        feedback = _resolve_feedback(
            hessian, damping, group_size=group_size, block_size=resolved_block, device=device
        )
        chunk_rows = max_encode_chunk_rows(in_features, has_feedback=feedback is not None)
        flat_source = source.reshape(total_rows, in_features)
        if encode_uniform_width is not None:
            slot_end = out_features * encode_uniform_width
            if uniform_width is None and slot_end > _INT32_MAX:
                raise ValueError(
                    f"trellis row_offsets exceed int32 limit ({_INT32_MAX}); slot sum is {slot_end}"
                )
            bitstreams_flat, bscales_2d, scale_2d = _encode_uniform_rows(
                flat_source,
                TrellisLayout.from_storage(resolved_block, encode_uniform_width),
                group_size=group_size,
                chunk_rows=chunk_rows,
                feedback=feedback,
            )
            if uniform_width is not None:
                bitstreams = bitstreams_flat.view(*lead_shape, blocks * encode_uniform_width)
                row_offsets_out: torch.Tensor | None = None
                slot_offsets_out: torch.Tensor | None = None
            else:
                bitstreams = bitstreams_flat
                base = (
                    torch.arange(out_features + 1, dtype=torch.int32, device=device)
                    * encode_uniform_width
                )
                row_offsets_out = (
                    base.unsqueeze(0).expand(num_slots, out_features + 1).contiguous()
                    if is_stacked
                    else base
                )
                slot_offsets_out = (
                    torch.arange(num_slots, dtype=torch.int64, device=device) * (slot_end * blocks)
                    if is_stacked
                    else None
                )
        else:
            assert row_widths_cpu is not None
            bitstreams, bscales_2d, scale_2d, row_offsets_2d, slot_offsets_1d = (
                _encode_variable_rows(
                    flat_source,
                    row_widths_cpu.reshape(num_slots, out_features),
                    unique_widths,
                    block_size=resolved_block,
                    group_size=group_size,
                    chunk_rows=chunk_rows,
                    feedback=feedback,
                )
            )
            row_offsets_out = row_offsets_2d if is_stacked else row_offsets_2d.squeeze(0)
            slot_offsets_out = slot_offsets_1d if is_stacked else None

    return (
        bitstreams,
        bscales_2d.view(*lead_shape, blocks),
        scale_2d.view(*lead_shape, 1),
        row_offsets_out,
        slot_offsets_out,
        resolved_block,
    )


__all__ = ["encode_hp_trellis"]
