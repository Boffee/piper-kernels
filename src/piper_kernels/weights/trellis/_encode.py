"""Host orchestration for 2-D and 3-D uniform and variable-row Trellis v4 encoding."""

from __future__ import annotations

import torch

from piper_kernels._triton import runtime
from piper_kernels._validation import all_finite, autocast_disabled
from piper_kernels.weights._convrot._rotation import rotate_groups

from ._encoder.dispatch import (
    EncodeTargets,
    encode_chunk,
    max_encode_chunk_rows,
    supports_encoder_device,
)
from ._hessian import (
    TrellisHessian,
    factorize_rotated_hessian,
    validate_hessian_argument,
)
from ._layout import (
    TrellisLayout,
    resolve_block_size,
    resolve_code_bits_widths,
    validate_block_size,
)

_INT32_MAX = (1 << 31) - 1
# Cap per-slot FP32 feedback residency per encoder chunk (1 GiB, sizing up to 16 K=4096 experts
# on >=16 GB GPUs) while factorize_rotated_hessian bounds per-chunk Cholesky scratch.
_MAX_FEEDBACK_RESIDENCY_BYTES = 1024 << 20


def _require_encoder_device(device: torch.device) -> None:
    """Raise unless ``device`` is an NVIDIA SM80+ CUDA GPU with Triton 3.9+ Gluon support."""
    if not (supports_encoder_device(device) and runtime.supports_device(device)):
        raise ValueError(
            "trellis encoding requires an NVIDIA CUDA device (SM80+) with Triton 3.9+, "
            f"got {device}"
        )


def _pack_rate_chunks(
    flat_widths: torch.Tensor, unique_widths: list[int], chunk_rows: int
) -> list[tuple[torch.Tensor, torch.Tensor, list[int]]]:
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
    packed: list[tuple[torch.Tensor, torch.Tensor, list[int]]] = []
    for chunk in chunks:
        chunk.sort(key=lambda item: item[0])
        idx = torch.cat([item[1] for item in chunk])
        packed.append((idx, flat_widths.index_select(0, idx), sorted({item[0] for item in chunk})))
    return packed


def _plan_bitstreams(
    num_slots: int,
    out_features: int,
    blocks: int,
    *,
    is_stacked: bool,
    uniform_width: int | None,
    row_widths_cpu: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Allocate bitstream storage and compute row/slot offsets for scalar or tensor rates."""
    lead_shape = (num_slots, out_features) if is_stacked else (out_features,)
    total_rows = num_slots * out_features
    if uniform_width is not None:
        row_bytes = blocks * uniform_width
        flat = torch.empty((total_rows * row_bytes,), dtype=torch.uint8, device=device)
        starts = torch.arange(total_rows, dtype=torch.int64, device=device) * row_bytes
        return flat.view(*lead_shape, row_bytes), flat, starts, None, None

    assert row_widths_cpu is not None
    widths_2d = row_widths_cpu.reshape(num_slots, out_features)
    row_offsets_i64 = torch.zeros((num_slots, out_features + 1), dtype=torch.int64)
    torch.cumsum(widths_2d.to(torch.int64), dim=1, out=row_offsets_i64[:, 1:])
    slot_end = row_offsets_i64[:, -1]
    if (max_end := int(slot_end.max().item())) > _INT32_MAX:
        raise ValueError(
            f"trellis row_offsets exceed int32 limit ({_INT32_MAX}); max slot sum is {max_end}"
        )
    slot_bytes = slot_end * blocks
    slot_offsets_cpu = torch.zeros((num_slots,), dtype=torch.int64)
    if num_slots > 1:
        torch.cumsum(slot_bytes[:-1], dim=0, out=slot_offsets_cpu[1:])
    starts = (
        (slot_offsets_cpu[:, None] + row_offsets_i64[:, :-1] * blocks)
        .reshape(total_rows)
        .to(device=device)
    )
    bitstreams = torch.empty((int(slot_bytes.sum().item()),), dtype=torch.uint8, device=device)
    row_offsets = row_offsets_i64.to(device=device, dtype=torch.int32)
    return (
        bitstreams,
        bitstreams,
        starts,
        row_offsets if is_stacked else row_offsets.squeeze(0),
        slot_offsets_cpu.to(device=device, dtype=torch.int64) if is_stacked else None,
    )


def _resolve_slot_hessian(
    hessian: torch.Tensor | TrellisHessian | None,
    damping: float | None,
    s0: int,
    s1: int,
    *,
    group_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if hessian is None:
        return None, None
    if isinstance(hessian, TrellisHessian):
        fb = hessian.feedback.detach()
        bf = None if hessian.block_factors is None else hessian.block_factors.detach()
        if fb.ndim == 2:
            return fb.unsqueeze(0), None if bf is None else bf.unsqueeze(0)
        return fb[s0:s1], None if bf is None else bf[s0:s1]
    assert damping is not None
    h_slice = hessian.unsqueeze(0) if hessian.ndim == 2 else hessian[s0:s1]
    fb, bf, _ = factorize_rotated_hessian(
        h_slice, group_size=group_size, block_size=block_size, damping=damping, device=device
    )
    return fb, bf


def _rotate_finite(
    rows_3d: torch.Tensor,
    group_size: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    chunk = rows_3d.to(device=device) if rows_3d.device != device else rows_3d
    rotated = rotate_groups(chunk, group_size, dtype=torch.float32)
    del chunk
    if not all_finite(rotated):
        raise ValueError("trellis encoding requires a finite weight")
    return rotated


def _encode_slot_batch(
    src_s: torch.Tensor,
    rate_spec: TrellisLayout | tuple[torch.Tensor, list[int]],
    *,
    targets: EncodeTargets,
    group_size: int,
    block_size: int,
    chunk_rows: int,
    feedback: torch.Tensor | None,
    block_factors: torch.Tensor | None,
) -> None:
    slots, rows, cols = src_s.shape
    blocks = cols // block_size
    target_device = targets.bitstreams.device

    if slots * rows <= chunk_rows:
        rotated = _rotate_finite(src_s, group_size, device=target_device)
        dst_starts, bscales, scale = targets.dst_starts, targets.block_scales, targets.scale
        if slots > 1 and (feedback is None or feedback.shape[0] == 1):
            flat_rows = slots * rows
            rotated = rotated.view(1, flat_rows, cols)
            dst_starts = dst_starts.view(1, flat_rows)
            bscales = bscales.view(1, flat_rows, blocks)
            scale = scale.view(1, flat_rows, 1)
        encode_chunk(
            rotated,
            rate_spec,
            block_size=block_size,
            targets=EncodeTargets(dst_starts, targets.bitstreams, bscales, scale),
            feedback=feedback,
            block_factors=block_factors,
        )
        return

    assert slots == 1
    if not isinstance(rate_spec, TrellisLayout):
        widths_s, unique_widths = rate_spec
        for idx_cpu, chunk_widths, chunk_unique in _pack_rate_chunks(
            widths_s[0], unique_widths, chunk_rows
        ):
            idx_dst = idx_cpu.to(device=target_device)
            idx_src = idx_dst if src_s.device == target_device else idx_cpu.to(device=src_s.device)
            chunk_n = int(idx_cpu.numel())
            bscales_c = torch.empty((1, chunk_n, blocks), dtype=torch.uint8, device=target_device)
            scale_c = torch.empty((1, chunk_n, 1), dtype=torch.float32, device=target_device)
            encode_chunk(
                _rotate_finite(src_s.index_select(1, idx_src), group_size, device=target_device),
                (chunk_widths, chunk_unique),
                block_size=block_size,
                targets=EncodeTargets(
                    targets.dst_starts.index_select(1, idx_dst),
                    targets.bitstreams,
                    bscales_c,
                    scale_c,
                ),
                feedback=feedback,
                block_factors=block_factors,
            )
            targets.block_scales.index_copy_(1, idx_dst, bscales_c)
            targets.scale.index_copy_(1, idx_dst, scale_c)
        return

    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        encode_chunk(
            _rotate_finite(src_s[:, r0:r1], group_size, device=target_device),
            rate_spec,
            block_size=block_size,
            targets=EncodeTargets(
                targets.dst_starts[:, r0:r1],
                targets.bitstreams,
                targets.block_scales[:, r0:r1],
                targets.scale[:, r0:r1],
            ),
            feedback=feedback,
            block_factors=block_factors,
        )


def _prepare_source_view(
    source: torch.Tensor,
    *,
    is_stacked: bool,
    num_slots: int,
    out_features: int,
    in_features: int,
    is_per_slot_hessian: bool,
) -> tuple[torch.Tensor, int, int]:
    """Return a zero-copy 3-D view ``(src_3d, eff_slots, eff_rows)`` without copying strided 3-D."""
    can_flatten = not is_per_slot_hessian and (
        not is_stacked
        or num_slots <= 1
        or out_features <= 1
        or source.stride(0) == out_features * source.stride(1)
    )
    if can_flatten:
        total_rows = num_slots * out_features
        src_3d = source.unsqueeze(0) if not is_stacked else source.view(1, total_rows, in_features)
        return src_3d, 1, total_rows
    return source, num_slots, out_features


def encode_hp_trellis(
    source: torch.Tensor,
    *,
    group_size: int,
    code_bits: float | torch.Tensor,
    block_size: int | None = None,
    hessian: torch.Tensor | TrellisHessian | None = None,
    hessian_damping: float | None = None,
    target_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
    """Rotate and Trellis v4 encode a validated 2-D ``[out, in]`` or 3-D ``[slots, out, in]``."""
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
        weight_device=target_device,
    )
    damping = validate_hessian_argument(
        hessian,
        hessian_damping,
        in_features=in_features,
        group_size=group_size,
        block_size=resolved_block,
        weight_device=target_device,
        num_slots=num_slots if is_stacked else None,
    )

    blocks = in_features // resolved_block
    total_rows = num_slots * out_features
    if total_rows == 0:
        bscales_empty = torch.empty((*lead_shape, blocks), dtype=torch.uint8, device=target_device)
        scale_empty = torch.empty((*lead_shape, 1), dtype=torch.float32, device=target_device)
        if uniform_width is not None:
            return (
                torch.empty(
                    (*lead_shape, blocks * uniform_width), dtype=torch.uint8, device=target_device
                ),
                bscales_empty,
                scale_empty,
                None,
                None,
                resolved_block,
            )
        return (
            torch.empty((0,), dtype=torch.uint8, device=target_device),
            bscales_empty,
            scale_empty,
            torch.zeros(
                (*lead_shape[:-1], out_features + 1), dtype=torch.int32, device=target_device
            ),
            torch.zeros((num_slots,), dtype=torch.int64, device=target_device)
            if is_stacked
            else None,
            resolved_block,
        )

    unique_widths = (
        [int(w) for w in torch.unique(row_widths_cpu, sorted=True).tolist()]
        if row_widths_cpu is not None
        else []
    )
    encode_uniform_width = unique_widths[0] if len(unique_widths) == 1 else uniform_width
    uniform_layout = (
        None
        if encode_uniform_width is None
        else TrellisLayout.from_storage(resolved_block, encode_uniform_width)
    )
    is_per_slot_hessian = (isinstance(hessian, TrellisHessian) and hessian.feedback.ndim == 3) or (
        isinstance(hessian, torch.Tensor) and hessian.ndim == 3
    )

    _require_encoder_device(target_device)
    with torch.no_grad(), autocast_disabled(target_device):
        block_scales = torch.empty((*lead_shape, blocks), dtype=torch.uint8, device=target_device)
        scale = torch.empty((*lead_shape, 1), dtype=torch.float32, device=target_device)
        bitstreams_out, bitstreams_flat, starts_flat, row_offsets_out, slot_offsets_out = (
            _plan_bitstreams(
                num_slots,
                out_features,
                blocks,
                is_stacked=is_stacked,
                uniform_width=uniform_width,
                row_widths_cpu=row_widths_cpu,
                device=target_device,
            )
        )

        src_3d, eff_slots, eff_rows = _prepare_source_view(
            source,
            is_stacked=is_stacked,
            num_slots=num_slots,
            out_features=out_features,
            in_features=in_features,
            is_per_slot_hessian=is_per_slot_hessian,
        )
        starts_2d = starts_flat.view(eff_slots, eff_rows)
        bscales_3d = block_scales.view(eff_slots, eff_rows, blocks)
        scale_3d = scale.view(eff_slots, eff_rows, 1)
        widths_eff = (
            None
            if uniform_layout is not None or row_widths_cpu is None
            else row_widths_cpu.reshape(eff_slots, eff_rows)
        )

        chunk_rows = max_encode_chunk_rows(in_features, has_feedback=hessian is not None)
        shared_2d_hessian = hessian is not None and not is_per_slot_hessian
        shared_fb, shared_bf = (
            _resolve_slot_hessian(
                hessian,
                damping,
                0,
                1,
                group_size=group_size,
                block_size=resolved_block,
                device=target_device,
            )
            if shared_2d_hessian
            else (None, None)
        )
        slot_chunk = max(1, min(eff_slots, chunk_rows // max(1, eff_rows)))
        if isinstance(hessian, torch.Tensor) and is_per_slot_hessian:
            slot_chunk = min(
                slot_chunk,
                max(1, _MAX_FEEDBACK_RESIDENCY_BYTES // max(1, in_features * in_features * 4)),
            )

        for s0 in range(0, eff_slots, slot_chunk):
            s1 = min(eff_slots, s0 + slot_chunk)
            if shared_2d_hessian:
                fb_chunk, bf_chunk = shared_fb, shared_bf
            else:
                fb_chunk, bf_chunk = _resolve_slot_hessian(
                    hessian,
                    damping,
                    s0,
                    s1,
                    group_size=group_size,
                    block_size=resolved_block,
                    device=target_device,
                )
            slot_rate: TrellisLayout | tuple[torch.Tensor, list[int]]
            if uniform_layout is not None:
                slot_rate = uniform_layout
            else:
                assert widths_eff is not None
                slot_rate = (widths_eff[s0:s1], unique_widths)
            _encode_slot_batch(
                src_3d[s0:s1],
                slot_rate,
                targets=EncodeTargets(
                    starts_2d[s0:s1], bitstreams_flat, bscales_3d[s0:s1], scale_3d[s0:s1]
                ),
                group_size=group_size,
                block_size=resolved_block,
                chunk_rows=chunk_rows,
                feedback=fb_chunk,
                block_factors=bf_chunk,
            )
            if not shared_2d_hessian:
                del fb_chunk, bf_chunk
        del shared_fb, shared_bf

    return bitstreams_out, block_scales, scale, row_offsets_out, slot_offsets_out, resolved_block


__all__ = ["encode_hp_trellis"]
