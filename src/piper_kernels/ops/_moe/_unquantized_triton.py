"""Unquantized FP16/BF16/FP32 MoE Triton grouped GEMM kernel and launcher."""

# Triton's JIT launcher, constexpr arguments, and wide kernel signatures are not
# fully represented by Python typing rules.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

from piper_kernels._triton.primitives import swizzle_grouped_pid
from piper_kernels._triton.runtime import device_context

from . import _schedule
from ._routing_triton import PrefillBuckets


@triton.jit(do_not_specialize=["max_tiles", "num_input_rows"])
def unquantized_moe_grouped_gemm_kernel(
    input_ptr,
    weight_ptr,
    tile_slots_ptr,
    tile_m_start_ptr,
    tile_m_len_ptr,
    compact_to_pair_ptr,
    output_ptr,
    max_tiles,
    out_features,
    in_features,
    weight_slot_stride,
    num_input_rows,
    top_k,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    group_m: tl.constexpr,
    aligned_nk: tl.constexpr,
    use_ieee: tl.constexpr,
    gather_free: tl.constexpr = False,
    cast_dot_fp32: tl.constexpr = False,
):
    """Grouped unquantized FP16/BF16/FP32 MoE GEMM over slot-compacted tiles."""
    num_pid_n = tl.cdiv(out_features, block_n)
    tile_idx, pid_n = swizzle_grouped_pid(tl.program_id(0), max_tiles, num_pid_n, group_m)
    slot = tl.load(tile_slots_ptr + tile_idx).to(tl.int64)
    if slot < 0:
        return
    m_start = tl.load(tile_m_start_ptr + tile_idx).to(tl.int64)
    tile_len = tl.load(tile_m_len_ptr + tile_idx)

    offs_m = tl.arange(0, block_m)
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    m_valid = offs_m < tile_len
    n_valid = offs_n < out_features
    k_stride = in_features.to(tl.int64)

    if gather_free:
        orig_pair = tl.load(
            compact_to_pair_ptr + m_start + offs_m.to(tl.int64),
            mask=m_valid,
            other=-1,
        )
        pair_valid = m_valid & (orig_pair >= 0)
        safe_pair = tl.where(pair_valid, orig_pair, 0)
        src_rows = tl.where(pair_valid, safe_pair // top_k, 0).to(tl.int64)
        a_row_offsets = src_rows * k_stride
        a_row_valid = pair_valid & (src_rows < num_input_rows)
    else:
        a_row_offsets = (m_start + offs_m.to(tl.int64)) * k_stride
        a_row_valid = m_valid

    offsets_k = tl.arange(0, block_k)
    offsets_k_i64 = offsets_k.to(tl.int64)
    slot_weight_ptr = weight_ptr + slot * weight_slot_stride
    weight_pointers = (
        slot_weight_ptr + offs_n.to(tl.int64)[None, :] * k_stride + offsets_k_i64[:, None]
    )
    accumulator = tl.zeros((block_m, block_n), dtype=tl.float32)

    for k_offset in range(tl.cdiv(in_features, block_k)):
        k_base = tl.full((), k_offset, tl.int64) * block_k
        in_ptrs = input_ptr + a_row_offsets[:, None] + (k_base + offsets_k_i64)[None, :]
        if aligned_nk:
            input_values = tl.load(in_ptrs, mask=a_row_valid[:, None], other=0.0)
            weight = tl.load(weight_pointers)
        else:
            remaining_k = in_features - k_offset * block_k
            input_values = tl.load(
                in_ptrs,
                mask=a_row_valid[:, None] & (offsets_k[None, :] < remaining_k),
                other=0.0,
            )
            weight = tl.load(
                weight_pointers,
                mask=n_valid[None, :] & (offsets_k[:, None] < remaining_k),
                other=0.0,
            )
        if cast_dot_fp32:
            input_values = input_values.to(tl.float32)
            weight = weight.to(tl.float32)
        if use_ieee:
            accumulator = tl.dot(
                input_values, weight, accumulator, out_dtype=tl.float32, input_precision="ieee"
            )
        else:
            accumulator = tl.dot(input_values, weight, accumulator, out_dtype=tl.float32)
        weight_pointers += block_k

    out_offs_m = tl.arange(0, block_m)
    out_offs_n = pid_n * block_n + tl.arange(0, block_n)
    tl.store(
        output_ptr
        + (m_start + out_offs_m.to(tl.int64))[:, None] * out_features
        + out_offs_n.to(tl.int64)[None, :],
        accumulator,
        mask=(out_offs_m < tile_len)[:, None] & (out_offs_n < out_features)[None, :],
    )


def launch_unquantized_grouped_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    buckets: PrefillBuckets,
    output: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    schedule: _schedule.UnquantizedPrefillSchedule,
    cast_dot_fp32: bool,
    top_k: int = 1,
    gather_free: bool = False,
) -> None:
    """Launch grouped unquantized FP16/BF16/FP32 MoE GEMM over slot-compacted tiles."""
    is_fp32 = x.dtype is torch.float32
    grid = (buckets.max_tiles * triton.cdiv(out_features, schedule.block_n),)
    with device_context(x.device):
        unquantized_moe_grouped_gemm_kernel[grid](
            x,
            w,
            buckets.tile_slots,
            buckets.tile_m_start,
            buckets.tile_m_len,
            buckets.compact_to_pair if gather_free else None,
            output,
            buckets.max_tiles,
            out_features,
            in_features,
            w.stride(0),
            x.shape[0],
            top_k,
            block_m=schedule.block_m,
            block_n=schedule.block_n,
            block_k=schedule.block_k,
            group_m=_schedule.PREFILL_GROUP_M,
            aligned_nk=(
                out_features % schedule.block_n == 0 and in_features % schedule.block_k == 0
            ),
            use_ieee=(is_fp32 or cast_dot_fp32),
            gather_free=gather_free,
            cast_dot_fp32=cast_dot_fp32,
            num_stages=schedule.num_stages,
            num_warps=schedule.num_warps,
        )
