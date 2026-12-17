"""Pure Triton JIT K1024/V1024 chunk-centering and quantization kernels for dense Piper Attention.

Numerical boundaries:
- Dense Q, K, and V all use one FP32 scale per token across both NVIDIA SM8x/SM12x
  and AMD RDNA4, while sparse Piper uses K64-centered per-token Q/K/V quantization
  scales. Dense V is stored explicitly as 5-D tile-packed
  ``[batch, kv_heads, storage // 64, head_dim, 64]`` INT8 (plain ``[D, 64]`` per
  tile on NVIDIA; WMMA bit3<->bit4 swizzled on AMD RDNA4).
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
from piper_kernels.attention._kernels.piper.kernels import piper_int8_scale
from piper_kernels.attention._kernels.qk_quantization.int8.sage import (
    kernels as qk_quantization,
)

CENTER_CHUNK = 1024
BLOCK_N = 64
TILES_PER_CHUNK = CENTER_CHUNK // BLOCK_N
CHUNK_MEAN_SPLITS = 4
_TL_CENTER_CHUNK = tl.constexpr(CENTER_CHUNK)
_TL_BLOCK_N = tl.constexpr(BLOCK_N)
_TL_TILES_PER_CHUNK = tl.constexpr(TILES_PER_CHUNK)
_P_UINT8_RANGE = tl.constexpr(255.0)
# Keep per-chunk mean restoration finite when a constant chunk has tiny residual scale.
VALUE_MEAN_SCALE_FLOOR = tl.constexpr(2.0**-80)


@triton.jit
def quantize_value_rows(value, scale_floor=None):
    """Return dense Piper's per-token signed INT8 values and FP32 scales."""
    value_scale = piper_int8_scale(tl.max(tl.abs(value), axis=1))
    if scale_floor is not None:
        value_scale = tl.maximum(value_scale, scale_floor)
    return round_to_int8(value / value_scale[:, None], symmetric=tl.constexpr(True)), value_scale


@triton.jit(
    do_not_specialize=[
        "key_length",
        "chunks",
        "heads",
        "heads_inner",
    ]
)
def piper_chunk_partial_sum_k1024_kernel(
    x_ptr,
    partial_ptr,
    key_length,
    stride_xb,
    stride_xh,
    stride_xn,
    chunks,
    heads,
    heads_inner,
    head_dim: tl.constexpr,
    split: tl.constexpr,
    tile_rows: tl.constexpr,
):
    """Accumulate deterministic FP32 partial sums over fixed sub-chunks of each K1024 chunk."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    block = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)

    rows_per_part: tl.constexpr = _TL_CENTER_CHUNK // split
    n_iters: tl.constexpr = rows_per_part // tile_rows
    part_start = block * rows_per_part
    x_base = x_ptr + batch * stride_xb + head * stride_xh
    offsets_tile = tl.arange(0, tile_rows)
    offsets_d = tl.arange(0, head_dim)

    acc = tl.zeros((head_dim,), dtype=tl.float32)
    for idx in tl.range(0, n_iters, disable_licm=True):  # pyright: ignore[reportGeneralTypeIssues]
        rows = part_start + idx * tile_rows + offsets_tile
        valid = rows < key_length
        vals = tl.load(
            x_base + rows[:, None] * stride_xn + offsets_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(vals, axis=0)

    out_idx = (batch * heads + head) * (chunks * split) + block
    tl.store(partial_ptr + out_idx * head_dim + offsets_d, acc)


@triton.jit
def _load_chunk_mean(
    partial_ptr,
    batch,
    head,
    heads,
    chunks,
    chunk,
    key_length,
    offsets_d,
    head_dim: tl.constexpr,
    split: tl.constexpr,
):
    """Deterministically reduce a chunk's split partial sums into its FP32 channel mean."""
    chunk_start = chunk * _TL_CENTER_CHUNK
    valid_count = tl.maximum(tl.minimum(_TL_CENTER_CHUNK, key_length - chunk_start), 0)
    partial_base = partial_ptr + ((batch * heads + head) * chunks + chunk) * split * head_dim
    total = tl.zeros((head_dim,), dtype=tl.float32)
    for part in tl.static_range(split):  # pyright: ignore[reportGeneralTypeIssues]
        total += tl.load(partial_base + part * head_dim + offsets_d)
    return total / tl.maximum(valid_count, 1).to(tl.float32)


@triton.jit(
    do_not_specialize=[
        "key_length",
        "storage_key_length",
        "scale_length",
        "chunks",
        "heads",
        "heads_inner",
    ]
)
def piper_quantize_key_k1024_kernel(
    key_ptr,
    partial_ptr,
    output_ptr,
    scale_ptr,
    center_ptr,
    key_length,
    storage_key_length,
    scale_length,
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
    chunks,
    heads,
    heads_inner,
    head_dim: tl.constexpr,
    split: tl.constexpr,
    tile_rows: tl.constexpr,
):
    """Center, rotate, and per-token quantize one key subtile using pre-accumulated chunk sums."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    tile_idx = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)

    subtiles_per_chunk: tl.constexpr = _TL_CENTER_CHUNK // tile_rows
    chunk = tile_idx // subtiles_per_chunk
    local_sub = tile_idx % subtiles_per_chunk
    offsets_d = tl.arange(0, head_dim)

    key_mean = _load_chunk_mean(
        partial_ptr,
        batch,
        head,
        heads,
        chunks,
        chunk,
        key_length,
        offsets_d,
        head_dim=head_dim,
        split=split,
    )
    if local_sub == 0:
        rotated_mean = tl.reshape(
            qk_quantization.rotate_signed_hadamard_heads(key_mean[None, :], head_dim),
            (head_dim,),
        )
        tl.store(
            center_ptr + batch * stride_cb + head * stride_ch + chunk * head_dim + offsets_d,
            rotated_mean,
        )

    rows = tile_idx * tile_rows + tl.arange(0, tile_rows)
    valid = rows < key_length
    values = tl.load(
        key_ptr
        + batch * stride_kb
        + head * stride_kh
        + rows[:, None] * stride_kn
        + offsets_d[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    centered = tl.where(valid[:, None], values - key_mean[None, :], 0.0)
    rotated = qk_quantization.rotate_signed_hadamard_heads(centered, head_dim)
    row_scales = piper_int8_scale(tl.max(tl.abs(rotated), axis=1))
    quantized = round_to_int8(rotated / row_scales[:, None], symmetric=tl.constexpr(True))
    tl.store(
        scale_ptr + batch * stride_sb + head * stride_sh + rows,
        row_scales,
        mask=rows < scale_length,
    )
    tl.store(
        output_ptr
        + batch * stride_ob
        + head * stride_oh
        + rows[:, None] * stride_on
        + offsets_d[None, :],
        quantized,
        mask=(rows < storage_key_length)[:, None],
    )


@triton.jit(
    do_not_specialize=[
        "key_length",
        "meta_storage_length",
        "chunks",
        "heads",
        "heads_inner",
    ]
)
def piper_quantize_value_k1024_kernel(
    value_ptr,
    partial_ptr,
    output_ptr,
    scale_multiplier_ptr,
    value_mean_ptr,
    key_length,
    meta_storage_length,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_ob,
    stride_oh,
    stride_mb,
    stride_mh,
    stride_cb,
    stride_ch,
    chunks,
    heads,
    heads_inner,
    head_dim: tl.constexpr,
    split: tl.constexpr,
    tile_rows: tl.constexpr,
):
    """Center, per-token quantize, and tile-pack one value subtile into [B, H, T, D, 64]."""
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    tile_idx = tl.where(heads_inner != 0, pid1, pid0).to(tl.int64)
    head = tl.where(heads_inner != 0, pid0, pid1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)

    subtiles_per_chunk: tl.constexpr = _TL_CENTER_CHUNK // tile_rows
    subtiles_per_k64: tl.constexpr = _TL_BLOCK_N // tile_rows
    chunk = tile_idx // subtiles_per_chunk
    local_sub = tile_idx % subtiles_per_chunk
    offsets_d = tl.arange(0, head_dim)

    value_mean = _load_chunk_mean(
        partial_ptr,
        batch,
        head,
        heads,
        chunks,
        chunk,
        key_length,
        offsets_d,
        head_dim=head_dim,
        split=split,
    )
    if local_sub == 0:
        tl.store(
            value_mean_ptr + batch * stride_cb + head * stride_ch + chunk * head_dim + offsets_d,
            value_mean,
        )
    scale_floor = tl.max(tl.abs(value_mean), axis=0) * VALUE_MEAN_SCALE_FLOOR

    offsets_tile = tl.arange(0, tile_rows)
    rows = tile_idx * tile_rows + offsets_tile
    valid = rows < key_length
    values = tl.load(
        value_ptr
        + batch * stride_vb
        + head * stride_vh
        + rows[:, None] * stride_vn
        + offsets_d[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    centered = tl.where(valid[:, None], values - value_mean[None, :], 0.0)
    codes, scales = quantize_value_rows(centered, scale_floor)
    tl.store(
        scale_multiplier_ptr + batch * stride_mb + head * stride_mh + rows,
        scales * _P_UINT8_RANGE,
        mask=rows < meta_storage_length,
    )
    k64_tile = tile_idx // subtiles_per_k64
    sub_col = (tile_idx % subtiles_per_k64) * tile_rows + offsets_tile
    tile_stride: tl.constexpr = head_dim * _TL_BLOCK_N
    tile_base = output_ptr + batch * stride_ob + head * stride_oh + k64_tile * tile_stride
    # Output storage is structurally K64-padded; omitting a per-column mask preserves 16B stores.
    tl.store(
        tile_base + offsets_d[:, None] * _TL_BLOCK_N + sub_col[None, :],
        tl.trans(codes),
    )


__all__ = [
    "BLOCK_N",
    "CENTER_CHUNK",
    "CHUNK_MEAN_SPLITS",
    "TILES_PER_CHUNK",
    "VALUE_MEAN_SCALE_FLOOR",
    "piper_chunk_partial_sum_k1024_kernel",
    "piper_quantize_key_k1024_kernel",
    "piper_quantize_value_k1024_kernel",
    "quantize_value_rows",
]
