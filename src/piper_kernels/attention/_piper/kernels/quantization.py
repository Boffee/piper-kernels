"""Pure Triton JIT K1024/V1024 chunk-centering and quantization kernels for dense Piper Attention.

Numerical boundaries:
- Dense V has an FP32 scale per token (sparse V has one per K64 tile), so a full
  sparse route list does not reproduce dense quantization. Q/K scale granularity is
  backend-specific (per-thread scales on NVIDIA SM8x/SM12x; Q32/K64 groups on RDNA4).
- Both K and V are centered independently per 1024-token chunk (``K1024 + V1024``)
  in FP32 for both non-causal and causal attention without sequence-wide reductions:
  per-chunk K bias is computed in FP32 inside each attention kernel from quantized Q
  and ``key_center`` to compensate centered K scores inside the online softmax
  maximum, and per-chunk V means fold into the FP32 numerator once per chunk.
- The recurrence uses signed INT8 QK, unsigned-by-signed INT8 PV, and FP32 online
  softmax. Numerators remain in UINT8 probability-code units until final division by
  255 and the unrounded FP32 softmax denominator. Preserve the all-zero scale guards
  and handle zero QK scales before applying masked infinities.
- GQA/MQA maps each query head to its KV head without repeating K/V storage. Query
  windows retain global row coordinates for causal masking. Window shapes and output
  strides can change FMA contraction and final rounding; cross-backend bitwise
  equality is not guaranteed. Preparation and attention reductions are numerical work,
  not implicit input validation; changes here must stay aligned with
  ``piper_kernels.attention._projected.convrot.int8_piper``.
"""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportCallIssue=false

import triton
import triton.language as tl

from piper_kernels._triton.primitives import round_to_int8
from piper_kernels.attention._kernels.qk_quantization.int8.sage import (
    triton as qk_quantization,
)

CENTER_CHUNK = 1024
BLOCK_N = 64
TILES_PER_CHUNK = CENTER_CHUNK // BLOCK_N
_TL_CENTER_CHUNK = tl.constexpr(CENTER_CHUNK)
_TL_BLOCK_N = tl.constexpr(BLOCK_N)
_TL_TILES_PER_CHUNK = tl.constexpr(TILES_PER_CHUNK)
_P_UINT8_RANGE = tl.constexpr(255.0)
_INT8_RANGE = tl.constexpr(127.0)
_SCALE_EPSILON = tl.constexpr(1e-7)
# Keep per-chunk mean restoration finite when a constant chunk has tiny residual scale.
VALUE_MEAN_SCALE_FLOOR = tl.constexpr(2.0**-80)


@triton.jit
def quantize_value_rows(value, scale_floor=None):
    """Return dense Piper's per-token signed INT8 values and FP32 scales."""
    value_scale = tl.max(tl.abs(value), axis=1) / _INT8_RANGE + _SCALE_EPSILON
    if scale_floor is not None:
        value_scale = tl.maximum(value_scale, scale_floor)
    return round_to_int8(value / value_scale[:, None], symmetric=tl.constexpr(True)), value_scale


@triton.jit
def _quantize_key_k1024_body(
    key_base,
    out_base,
    scale_base,
    center_base,
    chunk,
    key_length,
    storage_key_length,
    scale_groups,
    stride_kn,
    stride_on,
    grouped_qk: tl.constexpr,
    head_dim: tl.constexpr,
):
    chunk_start = chunk * _TL_CENTER_CHUNK
    valid_count = tl.maximum(tl.minimum(_TL_CENTER_CHUNK, key_length - chunk_start), 0)
    active_tiles = tl.cdiv(valid_count, _TL_BLOCK_N)
    offsets_tile = tl.arange(0, _TL_BLOCK_N)
    offsets_d = tl.arange(0, head_dim)

    key_sum = tl.zeros((head_dim,), dtype=tl.float32)
    for tile_idx in tl.range(0, active_tiles, disable_licm=True):  # pyright: ignore[reportGeneralTypeIssues]
        rows = chunk_start + tile_idx * _TL_BLOCK_N + offsets_tile
        valid = rows < key_length
        values = tl.load(
            key_base + rows[:, None] * stride_kn + offsets_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        key_sum += tl.sum(values, axis=0)

    key_mean = key_sum / tl.maximum(valid_count, 1).to(tl.float32)
    rotated_mean = tl.reshape(
        qk_quantization.rotate_signed_hadamard_heads(key_mean[None, :], head_dim),
        (head_dim,),
    )
    tl.store(
        center_base + chunk * head_dim + offsets_d,
        rotated_mean,
    )

    base_tile = chunk * _TL_TILES_PER_CHUNK
    for tile_idx in tl.range(0, active_tiles, disable_licm=True):  # pyright: ignore[reportGeneralTypeIssues]
        tile = base_tile + tile_idx
        rows = tile * _TL_BLOCK_N + offsets_tile
        valid = rows < key_length
        values = tl.load(
            key_base + rows[:, None] * stride_kn + offsets_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        centered = tl.where(valid[:, None], values - key_mean[None, :], 0.0)
        rotated = qk_quantization.rotate_signed_hadamard_heads(centered, head_dim)
        if grouped_qk:
            maximum = tl.max(tl.max(tl.abs(rotated), axis=1), axis=0)
            tile_scale = maximum / _INT8_RANGE + _SCALE_EPSILON
            quantized = round_to_int8(rotated / tile_scale, symmetric=tl.constexpr(True))
            tl.store(scale_base + tile, tile_scale, mask=tile < scale_groups)
        else:
            grouped = tl.reshape(rotated, (8, 4, 2, head_dim))
            thread_max = tl.max(tl.max(tl.max(tl.abs(grouped), axis=3), axis=2), axis=0)
            thread_scale = thread_max / _INT8_RANGE + _SCALE_EPSILON
            row_scales = tl.reshape(
                tl.broadcast_to(thread_scale[None, :, None], (8, 4, 2)),
                (_TL_BLOCK_N,),
            )
            quantized = round_to_int8(rotated / row_scales[:, None], symmetric=tl.constexpr(True))
            tl.store(scale_base + rows, row_scales, mask=rows < scale_groups)
        tl.store(
            out_base + rows[:, None] * stride_on + offsets_d[None, :],
            quantized,
            mask=(rows < storage_key_length)[:, None],
        )


@triton.jit(
    do_not_specialize=[
        "key_length",
        "storage_key_length",
        "scale_groups",
    ]
)
def piper_quantize_key_k1024_kernel(
    key_ptr,
    output_ptr,
    scale_ptr,
    center_ptr,
    key_length,
    storage_key_length,
    scale_groups,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_ob,
    stride_oh,
    stride_on,
    stride_sb,
    stride_sh,
    stride_cb,
    stride_ch,
    grouped_qk: tl.constexpr,
    head_dim: tl.constexpr,
):
    """Compute one K1024 chunk's rotated mean and center/quantize its keys in one CTA."""
    chunk = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    _quantize_key_k1024_body(
        key_ptr + batch * stride_kb + head * stride_kh,
        output_ptr + batch * stride_ob + head * stride_oh,
        scale_ptr + batch * stride_sb + head * stride_sh,
        center_ptr + batch * stride_cb + head * stride_ch,
        chunk,
        key_length,
        storage_key_length,
        scale_groups,
        stride_kn,
        stride_on,
        grouped_qk=grouped_qk,
        head_dim=head_dim,
    )


@triton.jit
def _quantize_value_k1024_body(
    value_base,
    out_base,
    scale_multiplier_base,
    value_mean_base,
    chunk,
    key_length,
    storage_key_length,
    meta_storage_length,
    stride_vn,
    stride_od,
    stride_ok,
    head_dim: tl.constexpr,
):
    chunk_start = chunk * _TL_CENTER_CHUNK
    valid_count = tl.maximum(tl.minimum(_TL_CENTER_CHUNK, key_length - chunk_start), 0)
    active_tiles = tl.cdiv(valid_count, _TL_BLOCK_N)
    offsets_tile = tl.arange(0, _TL_BLOCK_N)
    offsets_d = tl.arange(0, head_dim)

    value_sum = tl.zeros((head_dim,), dtype=tl.float32)
    for tile_idx in tl.range(0, active_tiles, disable_licm=True):  # pyright: ignore[reportGeneralTypeIssues]
        rows = chunk_start + tile_idx * _TL_BLOCK_N + offsets_tile
        valid = rows < key_length
        values = tl.load(
            value_base + rows[:, None] * stride_vn + offsets_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        value_sum += tl.sum(values, axis=0)

    value_mean = value_sum / tl.maximum(valid_count, 1).to(tl.float32)
    tl.store(
        value_mean_base + chunk * head_dim + offsets_d,
        value_mean,
    )
    scale_floor = tl.max(tl.abs(value_mean), axis=0) * VALUE_MEAN_SCALE_FLOOR

    base_tile = chunk * _TL_TILES_PER_CHUNK
    for tile_idx in tl.range(0, active_tiles, disable_licm=True):  # pyright: ignore[reportGeneralTypeIssues]
        tile = base_tile + tile_idx
        rows = tile * _TL_BLOCK_N + offsets_tile
        valid = rows < key_length
        values = tl.load(
            value_base + rows[:, None] * stride_vn + offsets_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        centered = tl.where(valid[:, None], values - value_mean[None, :], 0.0)
        codes, scales = quantize_value_rows(centered, scale_floor)
        meta_mask = rows < meta_storage_length
        tl.store(scale_multiplier_base + rows, scales * _P_UINT8_RANGE, mask=meta_mask)
        tl.store(
            out_base + offsets_d[:, None] * stride_od + rows[None, :] * stride_ok,
            tl.trans(codes),
            mask=(rows < storage_key_length)[None, :],
        )


# Unspecializing ``stride_od`` prevents output-padding alignment from altering the
# value-sum reduction tree (keeping padded vs unpadded V means bitwise equal) and
# avoids 16-byte transpose register bloat that halves value quantization throughput.
@triton.jit(
    do_not_specialize=[
        "key_length",
        "storage_key_length",
        "meta_storage_length",
        "stride_od",
    ]
)
def piper_quantize_value_k1024_kernel(
    value_ptr,
    output_ptr,
    scale_multiplier_ptr,
    value_mean_ptr,
    key_length,
    storage_key_length,
    meta_storage_length,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_ob,
    stride_oh,
    stride_od,
    stride_ok,
    stride_mb,
    stride_mh,
    stride_cb,
    stride_ch,
    head_dim: tl.constexpr,
):
    """Center and quantize one V1024 chunk per CTA without partial workspace."""
    chunk = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    meta_offset = batch * stride_mb + head * stride_mh
    _quantize_value_k1024_body(
        value_ptr + batch * stride_vb + head * stride_vh,
        output_ptr + batch * stride_ob + head * stride_oh,
        scale_multiplier_ptr + meta_offset,
        value_mean_ptr + batch * stride_cb + head * stride_ch,
        chunk,
        key_length,
        storage_key_length,
        meta_storage_length,
        stride_vn,
        stride_od,
        stride_ok,
        head_dim=head_dim,
    )


__all__ = [
    "BLOCK_N",
    "CENTER_CHUNK",
    "TILES_PER_CHUNK",
    "VALUE_MEAN_SCALE_FLOOR",
    "piper_quantize_key_k1024_kernel",
    "piper_quantize_value_k1024_kernel",
    "quantize_value_rows",
]
