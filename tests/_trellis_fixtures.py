"""Shared synthetic ``ConvRotTrellisTensor`` builders and decode helpers for tests."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from piper_kernels.weights.trellis import TrellisLayout


def decode_trellis_to_int8(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor | None = None,
    *,
    block_size: int,
    group_size: int,
    logical_dtype: torch.dtype = torch.bfloat16,
) -> ConvRotInt8Tensor:
    """Wrap raw Trellis buffers and transcode them to ``ConvRotInt8Tensor`` for parity checks."""
    trellis = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=logical_dtype,
    )
    target = trellis.empty_active(ConvRotInt8Tensor, device=trellis.device)
    assert isinstance(target, ConvRotInt8Tensor)
    trellis.transcode_into(target)
    return target


def _resolve_generator(seed: int, generator: torch.Generator | None) -> torch.Generator:
    if generator is not None:
        return generator
    return torch.Generator(device="cpu").manual_seed(seed)


def _resolve_widths(
    out_features: int,
    *,
    block_size: int,
    code_bits: float,
    bytes_per_block: int | None,
    widths: Sequence[int] | None,
    row_widths: Sequence[int] | None,
) -> tuple[torch.Tensor, int]:
    if row_widths is not None:
        assert len(row_widths) == out_features
        resolved = list(row_widths)
        for width in resolved:
            TrellisLayout.from_storage(block_size, width)
        return torch.tensor(resolved, dtype=torch.int32), sum(resolved)
    if widths is not None:
        assert len(widths) > 0
        for width in widths:
            TrellisLayout.from_storage(block_size, width)
        expanded = [widths[idx % len(widths)] for idx in range(out_features)]
        return torch.tensor(expanded, dtype=torch.int32), sum(expanded)
    resolved_bpb = (
        TrellisLayout.from_code_bits(block_size, code_bits).bytes_per_block
        if bytes_per_block is None
        else bytes_per_block
    )
    TrellisLayout.from_storage(block_size, resolved_bpb)
    return torch.full((out_features,), resolved_bpb, dtype=torch.int32), out_features * resolved_bpb


def make_trellis_2d_components(  # noqa: PLR0913 - shared test fixture builder
    out_features: int,
    in_features: int,
    *,
    block_size: int = 256,
    code_bits: float = 4.0,
    bytes_per_block: int | None = None,
    widths: Sequence[int] | None = None,
    row_widths: Sequence[int] | None = None,
    extra_tail_bytes: int = 0,
    base_offset: int = 0,
    block_scale_range: tuple[int, int] = (1, 64),
    seed: int = 101,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic ``(bitstreams, block_scales, scale, row_offsets)`` for 2-D Trellis."""
    assert in_features % block_size == 0
    blocks_per_row = in_features // block_size
    gen = _resolve_generator(seed, generator)
    gen_dev = gen.device
    lo_bs, hi_bs = block_scale_range
    block_scales = torch.randint(
        lo_bs,
        hi_bs,
        (out_features, blocks_per_row),
        dtype=torch.uint8,
        device=gen_dev,
        generator=gen,
    )
    scale_denom = max(1.0, (in_features / 256.0) ** 0.5)
    scale = (
        torch.rand((out_features, 1), dtype=torch.float32, device=gen_dev, generator=gen) * 0.002
        + 0.0003
    ) / scale_denom
    widths_t, total_row_bytes = _resolve_widths(
        out_features,
        block_size=block_size,
        code_bits=code_bits,
        bytes_per_block=bytes_per_block,
        widths=widths,
        row_widths=row_widths,
    )
    row_offsets = torch.full((out_features + 1,), base_offset, dtype=torch.int32)
    if out_features > 0:
        row_offsets[1:] = base_offset + widths_t.cumsum(dim=0)
    row_offsets = row_offsets.to(gen_dev)
    total_bytes = blocks_per_row * total_row_bytes + extra_tail_bytes
    bitstreams = torch.randint(
        0, 256, (total_bytes,), dtype=torch.uint8, device=gen_dev, generator=gen
    )
    return bitstreams, block_scales, scale, row_offsets


def make_trellis_2d(  # noqa: PLR0913 - shared test fixture builder
    out_features: int,
    in_features: int,
    *,
    block_size: int = 256,
    group_size: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    code_bits: float = 4.0,
    bytes_per_block: int | None = None,
    widths: Sequence[int] | None = None,
    row_widths: Sequence[int] | None = None,
    uniform_2d: bool = False,
    extra_tail_bytes: int = 0,
    base_offset: int = 0,
    act_per_tensor_scale: torch.Tensor | None = None,
    block_scale_range: tuple[int, int] = (1, 64),
    seed: int = 101,
    generator: torch.Generator | None = None,
) -> ConvRotTrellisTensor:
    """Build a synthetic 2-D ``ConvRotTrellisTensor`` (variable-row or uniform 2-D storage)."""
    resolved_group_size = block_size if group_size is None else group_size
    bitstreams, block_scales, scale, row_offsets = make_trellis_2d_components(
        out_features,
        in_features,
        block_size=block_size,
        code_bits=code_bits,
        bytes_per_block=bytes_per_block,
        widths=widths,
        row_widths=row_widths,
        extra_tail_bytes=extra_tail_bytes,
        base_offset=base_offset,
        block_scale_range=block_scale_range,
        seed=seed,
        generator=generator,
    )
    target_device = torch.device(device)
    act_scale = None if act_per_tensor_scale is None else act_per_tensor_scale.to(target_device)
    if uniform_2d:
        assert widths is None
        assert row_widths is None
        assert extra_tail_bytes == 0
        assert base_offset == 0
        blocks_per_row = in_features // block_size
        resolved_bpb = (
            TrellisLayout.from_code_bits(block_size, code_bits).bytes_per_block
            if bytes_per_block is None
            else bytes_per_block
        )
        tensors: dict[str, torch.Tensor] = {
            "bitstreams": bitstreams.view(out_features, blocks_per_row * resolved_bpb).to(
                target_device
            ),
            "block_scales": block_scales.to(target_device),
            "scale": scale.to(target_device),
        }
        if act_scale is not None:
            tensors["act_per_tensor_scale"] = act_scale
        return ConvRotTrellisTensor.from_storage(
            tensors,
            {"block_size": block_size, "group_size": resolved_group_size, "dtype": dtype},
        )
    return ConvRotTrellisTensor.from_quantized(
        bitstreams.to(target_device),
        block_scales.to(target_device),
        scale.to(target_device),
        row_offsets.to(target_device),
        block_size=block_size,
        group_size=resolved_group_size,
        logical_dtype=dtype,
        act_per_tensor_scale=act_scale,
    )


def make_trellis_3d(  # noqa: PLR0913 - shared test fixture builder
    num_slots: int,
    out_features: int,
    in_features: int,
    *,
    block_size: int = 256,
    group_size: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    code_bits: float = 4.0,
    bytes_per_block: int | None = None,
    widths_per_slot: Sequence[Sequence[int]] | None = None,
    uniform_3d: bool = False,
    block_scale_range: tuple[int, int] = (1, 64),
    seed: int = 409,
    generator: torch.Generator | None = None,
) -> ConvRotTrellisTensor:
    """Build a synthetic 3-D ``ConvRotTrellisTensor`` (slot-offset arena or uniform 3-D)."""
    assert in_features % block_size == 0
    blocks_per_row = in_features // block_size
    resolved_group_size = block_size if group_size is None else group_size
    gen = _resolve_generator(seed, generator)
    gen_dev = gen.device
    target_device = torch.device(device)
    lo_bs, hi_bs = block_scale_range

    if uniform_3d:
        assert widths_per_slot is None
        resolved_bpb = (
            TrellisLayout.from_code_bits(block_size, code_bits).bytes_per_block
            if bytes_per_block is None
            else bytes_per_block
        )
        row_bytes = blocks_per_row * resolved_bpb
        bitstreams = torch.randint(
            0,
            256,
            (num_slots, out_features, row_bytes),
            dtype=torch.uint8,
            device=gen_dev,
            generator=gen,
        ).to(target_device)
        block_scales = torch.randint(
            lo_bs,
            hi_bs,
            (num_slots, out_features, blocks_per_row),
            dtype=torch.uint8,
            device=gen_dev,
            generator=gen,
        ).to(target_device)
        scale = (
            torch.rand(
                (num_slots, out_features, 1), dtype=torch.float32, device=gen_dev, generator=gen
            )
            * 0.05
            + 0.01
        ).to(target_device)
        return ConvRotTrellisTensor.from_storage(
            {"bitstreams": bitstreams, "block_scales": block_scales, "scale": scale},
            {"block_size": block_size, "group_size": resolved_group_size, "dtype": dtype},
        )

    bs_chunks: list[torch.Tensor] = []
    block_scales_list: list[torch.Tensor] = []
    scale_list: list[torch.Tensor] = []
    row_offsets_list: list[torch.Tensor] = []
    slot_offsets_list: list[int] = []
    cursor = 0
    for slot in range(num_slots):
        slot_widths = (
            None if widths_per_slot is None else widths_per_slot[slot % len(widths_per_slot)]
        )
        bits, bscales, sc, row_off = make_trellis_2d_components(
            out_features,
            in_features,
            block_size=block_size,
            code_bits=code_bits,
            bytes_per_block=bytes_per_block,
            widths=slot_widths,
            block_scale_range=block_scale_range,
            generator=gen,
        )
        slot_offsets_list.append(cursor)
        cursor += int(bits.numel())
        bs_chunks.append(bits)
        block_scales_list.append(bscales)
        scale_list.append(sc)
        row_offsets_list.append(row_off)

    bitstreams = torch.cat(bs_chunks) if bs_chunks else torch.empty((0,), dtype=torch.uint8)
    block_scales = (
        torch.stack(block_scales_list)
        if block_scales_list
        else torch.empty((0, out_features, blocks_per_row), dtype=torch.uint8)
    )
    scale = (
        torch.stack(scale_list)
        if scale_list
        else torch.empty((0, out_features, 1), dtype=torch.float32)
    )
    row_offsets = (
        torch.stack(row_offsets_list)
        if row_offsets_list
        else torch.empty((0, out_features + 1), dtype=torch.int32)
    )
    slot_offsets = torch.tensor(slot_offsets_list, dtype=torch.int64)
    return ConvRotTrellisTensor.from_quantized(
        bitstreams.to(target_device),
        block_scales.to(target_device),
        scale.to(target_device),
        row_offsets.to(target_device),
        block_size=block_size,
        group_size=resolved_group_size,
        logical_dtype=dtype,
        slot_offsets=slot_offsets.to(target_device),
    )


def uniform_to_variable(weight: ConvRotTrellisTensor) -> ConvRotTrellisTensor:
    """Convert a 2-D or 3-D uniform ``ConvRotTrellisTensor`` into equivalent variable-row form."""
    assert weight.row_offsets is None
    tensors, meta = weight.as_storage()
    bs = tensors["bitstreams"].contiguous()
    bscales = tensors["block_scales"].contiguous()
    scale = tensors["scale"].contiguous()
    bpr = int(bscales.shape[-1])
    rows = int(bscales.shape[-2])
    row_bytes = int(bs.shape[-1])
    bpb = row_bytes // bpr if bpr > 0 else 0
    base_roff = torch.arange(rows + 1, dtype=torch.int32, device=bs.device) * bpb
    var_tensors: dict[str, torch.Tensor] = {
        "bitstreams": bs.reshape(-1),
        "block_scales": bscales,
        "scale": scale,
    }
    if bs.ndim == 3:
        num_slots = int(bs.shape[0])
        var_tensors["row_offsets"] = base_roff.unsqueeze(0).expand(num_slots, -1).contiguous()
        var_tensors["slot_offsets"] = torch.arange(
            num_slots, dtype=torch.int64, device=bs.device
        ) * (rows * row_bytes)
    else:
        var_tensors["row_offsets"] = base_roff
    if "act_per_tensor_scale" in tensors:
        var_tensors["act_per_tensor_scale"] = tensors["act_per_tensor_scale"]
    return ConvRotTrellisTensor.from_storage(var_tensors, meta)
