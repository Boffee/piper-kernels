"""AMD RDNA4 (``gfx1200``/``gfx1201``) 2-kernel ``M=1`` ConvRot INT8 ``v_dot4_i32_i8`` kernels.

Eliminates both the standalone input ConvRot launch and the intermediate
bottleneck reduction launch by running direct 8-register/lane
``rotate_hadamard_warp32_8reg`` (0 B rotation LDS) + ``global_load_b64`` packed
``v_dot4_i32_i8`` in two launches:

1. ``hc_down_int8_m1_amd_kernel``: streams cold ``down_weight`` (and optional
   dense or ConvRot INT8 ``inject_weight``) with ``split_k == 1``, fusing
   ``down_bias`` + ``SiLU`` into a compact FP32 ``h_act [rank]`` vector and
   storing ``inject_logits`` directly.
2. ``hc_up_mix_int8_m1_amd_kernel``: issues cold ``up_weight`` ``b64`` loads
   first, then loads ``h_act`` from L2, rotates/quantizes in registers, and
   computes packed ``v_dot4_i32_i8`` ``up_proj`` + ``sigmoid`` stream mixing.
"""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# ruff: noqa: ANN001, ANN202, PLR0912, PLR0913, PLR0915, PLR0917
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels._triton.warp32 import rotate_hadamard_warp32_8reg
from piper_kernels.weights._convrot.int8.tensor import ConvRotInt8Tensor

_MAX_M1_RANK = 1024
_MAX_M1_STREAMS = 8


@triton.jit
def _amd_pack4_i8_u32(v0, v1, v2, v3, inv_scale):
    """Scale, round-nearest-even, saturate to ``[-128, 127]``, and pack 4 INT8s into u32."""
    i0 = tl.clamp(libdevice.rint(v0 * inv_scale), -128.0, 127.0).to(tl.int32)
    i1 = tl.clamp(libdevice.rint(v1 * inv_scale), -128.0, 127.0).to(tl.int32)
    i2 = tl.clamp(libdevice.rint(v2 * inv_scale), -128.0, 127.0).to(tl.int32)
    i3 = tl.clamp(libdevice.rint(v3 * inv_scale), -128.0, 127.0).to(tl.int32)
    packed, _ = tl.inline_asm_elementwise(
        asm=(
            "v_perm_b32 $0, $3, $2, 0x00000400;\n\t"
            "v_perm_b32 $1, $5, $4, 0x00000400;\n\t"
            "v_perm_b32 $0, $1, $0, 0x05040100;"
        ),
        constraints="=&v,=&v,v,v,v,v",
        args=[i0, i1, i2, i3],
        dtype=(tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    return packed


@triton.jit
def _amd_dot4_i32_i8(a_u32, b_u32, c_i32):
    """Accumulate packed 4xINT8 signed dot product via RDNA4 ``v_dot4_i32_i8``."""
    return tl.inline_asm_elementwise(
        asm="v_dot4_i32_i8 $0, $1, $2, $3;",
        constraints="=v,v,v,v",
        args=[a_u32, b_u32, c_i32],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _load_h4_pack_u64_pair(
    ptr,
    base_idx,
    limit,
    lane,
    act_scale_ptr,
    aligned: tl.constexpr,
    has_static_scale: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
):
    """Load 8 contiguous elements/lane, apply in-register wave32 ConvRot H4 + INT8 quant."""
    if aligned:
        v0 = tl.load(ptr + base_idx + 0).to(tl.float32)
        v1 = tl.load(ptr + base_idx + 1).to(tl.float32)
        v2 = tl.load(ptr + base_idx + 2).to(tl.float32)
        v3 = tl.load(ptr + base_idx + 3).to(tl.float32)
        v4 = tl.load(ptr + base_idx + 4).to(tl.float32)
        v5 = tl.load(ptr + base_idx + 5).to(tl.float32)
        v6 = tl.load(ptr + base_idx + 6).to(tl.float32)
        v7 = tl.load(ptr + base_idx + 7).to(tl.float32)
    else:
        v0 = tl.load(ptr + base_idx + 0, mask=(base_idx + 0) < limit, other=0.0).to(tl.float32)
        v1 = tl.load(ptr + base_idx + 1, mask=(base_idx + 1) < limit, other=0.0).to(tl.float32)
        v2 = tl.load(ptr + base_idx + 2, mask=(base_idx + 2) < limit, other=0.0).to(tl.float32)
        v3 = tl.load(ptr + base_idx + 3, mask=(base_idx + 3) < limit, other=0.0).to(tl.float32)
        v4 = tl.load(ptr + base_idx + 4, mask=(base_idx + 4) < limit, other=0.0).to(tl.float32)
        v5 = tl.load(ptr + base_idx + 5, mask=(base_idx + 5) < limit, other=0.0).to(tl.float32)
        v6 = tl.load(ptr + base_idx + 6, mask=(base_idx + 6) < limit, other=0.0).to(tl.float32)
        v7 = tl.load(ptr + base_idx + 7, mask=(base_idx + 7) < limit, other=0.0).to(tl.float32)
    v0, v1, v2, v3, v4, v5, v6, v7 = rotate_hadamard_warp32_8reg(
        v0, v1, v2, v3, v4, v5, v6, v7, lane, group_size, False, "hip"
    )
    v0, v1, v2, v3 = v0 * inv_sqrt_g, v1 * inv_sqrt_g, v2 * inv_sqrt_g, v3 * inv_sqrt_g
    v4, v5, v6, v7 = v4 * inv_sqrt_g, v5 * inv_sqrt_g, v6 * inv_sqrt_g, v7 * inv_sqrt_g

    if has_static_scale:
        xs = tl.load(act_scale_ptr).to(tl.float32)
        inv_s = 1.0 / xs
    else:
        m01 = tl.maximum(tl.abs(v0), tl.abs(v1))
        m23 = tl.maximum(tl.abs(v2), tl.abs(v3))
        m45 = tl.maximum(tl.abs(v4), tl.abs(v5))
        m67 = tl.maximum(tl.abs(v6), tl.abs(v7))
        m_lane = tl.maximum(tl.maximum(m01, m23), tl.maximum(m45, m67))
        amax = tl.max(m_lane, axis=0)
        xs = tl.where(amax > 0.0, amax * (1.0 / 127.0), 1.0)
        inv_s = tl.where(amax > 0.0, 127.0 / amax, 0.0)
    xq_lo = _amd_pack4_i8_u32(v0, v1, v2, v3, inv_s)
    xq_hi = _amd_pack4_i8_u32(v4, v5, v6, v7, inv_s)
    return xq_lo, xq_hi, xs


@triton.jit
def hc_down_int8_m1_amd_kernel(
    x_ptr,
    wq_i64_ptr,
    ws_ptr,
    act_scale_ptr,
    winj_dense_ptr,
    winj_q_i64_ptr,
    winj_s_ptr,
    h_act_ptr,
    down_bias_ptr,
    inj_bias_ptr,
    inj_out_ptr,
    flat_dim,
    rank,
    n_down,
    sw_inj_row,
    inject_mode: tl.constexpr,
    has_static_scale: tl.constexpr,
    use_silu: tl.constexpr,
    has_down_bias: tl.constexpr,
    has_inj_bias: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    k_aligned: tl.constexpr,
):
    """Single-token RDNA4 ``v_dot4_i32_i8`` ``down_proj`` + bias + SiLU (+ optional ``inject``).

    ``inject_mode``: ``0`` = none, ``1`` = dense FP16/BF16/FP32, ``2`` = ConvRot INT8
    matching ``down_weight``'s ``group_size`` and ``act_per_tensor_scale``.
    """
    pid_n = tl.program_id(0)
    if pid_n * block_n >= n_down:
        return
    offs_n = pid_n * block_n + tl.arange(0, block_n)
    n_mask = offs_n < n_down
    n_i64 = offs_n.to(tl.int64)

    flat_u64 = flat_dim // 8
    block_k_u64: tl.constexpr = block_k // 8
    t_idx = tl.arange(0, block_k_u64)
    lane = t_idx & 31

    # Dense FP16/BF16/FP32 inject rows (rank is always divisible by 16 >= block_n).
    if inject_mode == 1 and pid_n * block_n >= rank:
        inj_n = offs_n - rank
        inj_mask = (offs_n >= rank) & n_mask
        sw_inj_i64 = tl.cast(sw_inj_row, tl.int64)
        acc_inj = tl.zeros((block_n,), dtype=tl.float32)
        for k0 in range(0, flat_dim, block_k):
            offs_k = k0 + tl.arange(0, block_k)
            km = offs_k < flat_dim
            wv = tl.load(
                winj_dense_ptr + inj_n[:, None].to(tl.int64) * sw_inj_i64 + offs_k[None, :],
                mask=inj_mask[:, None] & km[None, :],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            xv = tl.load(x_ptr + offs_k, mask=km, other=0.0).to(tl.float32)
            acc_inj += tl.sum(wv * xv[None, :], axis=1)
        if has_inj_bias:
            acc_inj = acc_inj + tl.load(
                inj_bias_ptr + inj_n.to(tl.int64), mask=inj_mask, other=0.0
            ).to(tl.float32)
        tl.store(
            inj_out_ptr + inj_n.to(tl.int64),
            acc_inj.to(inj_out_ptr.dtype.element_ty),
            mask=inj_mask,
        )
        return

    if inject_mode == 2:
        is_inj = offs_n >= rank
        w_row_ptrs = tl.where(
            is_inj,
            winj_q_i64_ptr + (n_i64 - rank) * flat_u64,
            wq_i64_ptr + n_i64 * flat_u64,
        )
        ws_ptrs = tl.where(is_inj, winj_s_ptr + (n_i64 - rank), ws_ptr + n_i64)
    else:
        w_row_ptrs = wq_i64_ptr + n_i64 * flat_u64
        ws_ptrs = ws_ptr + n_i64

    z_u32 = tl.zeros((block_n, 1), dtype=tl.uint32)
    z_i32 = tl.zeros((block_n, block_k_u64), dtype=tl.int32)
    acc_lane = tl.zeros((block_n, block_k_u64), dtype=tl.float32)
    for k0 in range(0, flat_dim, block_k):
        offs_ku = (k0 // 8) + t_idx
        # Issue cold weight b64 fetch FIRST so GDDR6 latency overlaps with H4(x).
        if k_aligned:
            wv = tl.load(
                w_row_ptrs[:, None] + offs_ku[None, :],
                mask=n_mask[:, None],
                other=0,
                eviction_policy="evict_first",
            )
        else:
            wv = tl.load(
                w_row_ptrs[:, None] + offs_ku[None, :],
                mask=n_mask[:, None] & (offs_ku < flat_u64)[None, :],
                other=0,
                eviction_policy="evict_first",
            )
        xq_lo, xq_hi, xs = _load_h4_pack_u64_pair(
            x_ptr,
            k0 + t_idx * 8,
            flat_dim,
            lane,
            act_scale_ptr,
            k_aligned,
            has_static_scale,
            group_size,
            inv_sqrt_g,
        )
        wv_u64 = wv.to(tl.uint64)
        dot = _amd_dot4_i32_i8(wv_u64.to(tl.uint32), xq_lo[None, :] + z_u32, z_i32)
        dot = _amd_dot4_i32_i8((wv_u64 >> 32).to(tl.uint32), xq_hi[None, :] + z_u32, dot)
        acc_lane += dot.to(tl.float32) * xs

    ws = tl.load(ws_ptrs, mask=n_mask, other=0.0)
    res = tl.sum(acc_lane, axis=1) * ws

    r_mask = (offs_n < rank) & n_mask
    h_val = res
    if has_down_bias:
        h_val = h_val + tl.load(down_bias_ptr + n_i64, mask=r_mask, other=0.0).to(tl.float32)
    if use_silu:
        h_val = h_val * tl.sigmoid(h_val)
    tl.store(h_act_ptr + n_i64, h_val, mask=r_mask)

    if inject_mode == 2:
        inj_mask = (offs_n >= rank) & n_mask
        inj_idx = n_i64 - rank
        inj_val = res
        if has_inj_bias:
            inj_val = inj_val + tl.load(inj_bias_ptr + inj_idx, mask=inj_mask, other=0.0).to(
                tl.float32
            )
        tl.store(inj_out_ptr + inj_idx, inj_val.to(inj_out_ptr.dtype.element_ty), mask=inj_mask)


@triton.jit
def hc_up_mix_int8_m1_amd_kernel(
    h_act_ptr,
    up_act_scale_ptr,
    wq_i64_ptr,
    ws_ptr,
    ub_ptr,
    x_ptr,
    out_ptr,
    rank,
    hidden_dim,
    num_streams: tl.constexpr,
    block_g: tl.constexpr,
    has_ub: tl.constexpr,
    has_static_scale: tl.constexpr,
    group_size: tl.constexpr,
    inv_sqrt_g: tl.constexpr,
    block_r: tl.constexpr,
    block_h: tl.constexpr,
    stream_loop: tl.constexpr,
):
    """Single-token RDNA4 fused ConvRot H4(``h_act``) + ``v_dot4_i32_i8`` ``up_proj`` + gate mix."""
    pid_h = tl.program_id(0)
    if pid_h * block_h >= hidden_dim:
        return
    h_dim_i64 = tl.cast(hidden_dim, tl.int64)
    rank_u64 = rank // 8
    r_u64_i64 = tl.cast(rank_u64, tl.int64)
    block_r_u64: tl.constexpr = block_r // 8
    gh: tl.constexpr = block_g * block_h
    offs_ru = tl.arange(0, block_r_u64)
    lane = offs_ru & 31
    rm_u = offs_ru < rank_u64

    # Issue cold up_weight b64 loads BEFORE rotating/quantizing h_act from L2.
    if stream_loop:
        offs_h = pid_h * block_h + tl.arange(0, block_h)
        h_mask = offs_h < hidden_dim
        h_i64 = offs_h.to(tl.int64)
        w_g0 = tl.load(
            wq_i64_ptr + h_i64[:, None] * r_u64_i64 + offs_ru[None, :],
            mask=h_mask[:, None] & rm_u[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        hq_lo, hq_hi, hs = _load_h4_pack_u64_pair(
            h_act_ptr,
            offs_ru * 8,
            rank,
            lane,
            up_act_scale_ptr,
            False,
            has_static_scale,
            group_size,
            inv_sqrt_g,
        )
        z_u32 = tl.zeros((block_h, 1), dtype=tl.uint32)
        z_i32 = tl.zeros((block_h, block_r_u64), dtype=tl.int32)
        hq_lo_b = hq_lo[None, :] + z_u32
        hq_hi_b = hq_hi[None, :] + z_u32
        mix_acc = tl.zeros((block_h,), dtype=tl.float32)
        for g in tl.static_range(0, num_streams):
            row_ids_g = g * h_dim_i64 + h_i64
            wg = (
                w_g0
                if g == 0
                else tl.load(
                    wq_i64_ptr + row_ids_g[:, None] * r_u64_i64 + offs_ru[None, :],
                    mask=h_mask[:, None] & rm_u[None, :],
                    other=0,
                    eviction_policy="evict_first",
                )
            )
            wg_u64 = wg.to(tl.uint64)
            acc = _amd_dot4_i32_i8(wg_u64.to(tl.uint32), hq_lo_b, z_i32)
            acc = _amd_dot4_i32_i8((wg_u64 >> 32).to(tl.uint32), hq_hi_b, acc)
            ws = tl.load(ws_ptr + row_ids_g, mask=h_mask, other=0.0)
            gate = tl.sum(acc, axis=1).to(tl.float32) * (hs * ws)
            if has_ub:
                gate = gate + tl.load(ub_ptr + row_ids_g, mask=h_mask, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + row_ids_g, mask=h_mask, other=0.0).to(tl.float32)
            mix_acc += tl.sigmoid(gate) * xv
        tl.store(
            out_ptr + h_i64,
            (mix_acc * (1.0 / num_streams)).to(out_ptr.dtype.element_ty),
            mask=h_mask,
        )
    else:
        offs_gh = tl.arange(0, gh)
        g_idx = offs_gh // block_h
        h_local = offs_gh % block_h
        h_abs = pid_h * block_h + h_local
        gh_mask = (g_idx < num_streams) & (h_abs < hidden_dim)
        row_ids = g_idx.to(tl.int64) * h_dim_i64 + h_abs.to(tl.int64)
        w_all = tl.load(
            wq_i64_ptr + row_ids[:, None] * r_u64_i64 + offs_ru[None, :],
            mask=gh_mask[:, None] & rm_u[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        hq_lo, hq_hi, hs = _load_h4_pack_u64_pair(
            h_act_ptr,
            offs_ru * 8,
            rank,
            lane,
            up_act_scale_ptr,
            False,
            has_static_scale,
            group_size,
            inv_sqrt_g,
        )
        z_u32 = tl.zeros((gh, 1), dtype=tl.uint32)
        z_i32 = tl.zeros((gh, block_r_u64), dtype=tl.int32)
        hq_lo_b = hq_lo[None, :] + z_u32
        hq_hi_b = hq_hi[None, :] + z_u32
        ws = tl.load(ws_ptr + row_ids, mask=gh_mask, other=0.0)
        ub = tl.load(ub_ptr + row_ids, mask=gh_mask, other=0.0).to(tl.float32) if has_ub else ws
        xv = tl.load(x_ptr + row_ids, mask=gh_mask, other=0.0).to(tl.float32)
        w_u64 = w_all.to(tl.uint64)
        acc = _amd_dot4_i32_i8(w_u64.to(tl.uint32), hq_lo_b, z_i32)
        acc = _amd_dot4_i32_i8((w_u64 >> 32).to(tl.uint32), hq_hi_b, acc)
        gate = tl.sum(acc, axis=1).to(tl.float32) * (hs * ws)
        if has_ub:
            gate = gate + ub
        prod = tl.where(gh_mask, tl.sigmoid(gate) * xv, 0.0).reshape(block_g, block_h)
        mix = tl.sum(prod, axis=0) * (1.0 / num_streams)
        offs_h = pid_h * block_h + tl.arange(0, block_h)
        tl.store(
            out_ptr + offs_h.to(tl.int64),
            mix.to(out_ptr.dtype.element_ty),
            mask=offs_h < hidden_dim,
        )


def _weights_8b_aligned(*tensors: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return all(
            not isinstance(offset := t.storage_offset(), torch.SymInt) and offset % 8 == 0
            for t in tensors
        )
    return all(t.data_ptr() % 8 == 0 and t.storage_offset() % 8 == 0 for t in tensors)


def dodge_rdna4_wave_cliff(grid_x: int, num_warps: int) -> int:
    """Pad a 1-D grid by 1 CTA when ``grid_x * num_warps`` hits an exact 2048-wave multiple."""
    return grid_x + 1 if (grid_x * num_warps) % 2048 == 0 else grid_x


def can_launch_hc_prepare_int8_m1_amd(
    target: AcceleratorTarget,
    x: torch.Tensor,
    down_weight: ConvRotInt8Tensor,
    up_weight: ConvRotInt8Tensor,
    *,
    inject_weight: torch.Tensor | None,
) -> bool:
    """Return whether AMD RDNA4 ``M=1`` 2-kernel ConvRot INT8 ``hc_prepare`` can run."""
    if not target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return False
    num_streams, hidden_dim = x.shape[-2], x.shape[-1]
    rank = down_weight.shape[0]
    if (
        isinstance(num_streams, torch.SymInt)
        or isinstance(hidden_dim, torch.SymInt)
        or isinstance(rank, torch.SymInt)
    ):
        return False
    if not (
        1 <= num_streams <= _MAX_M1_STREAMS
        and 0 < rank <= _MAX_M1_RANK
        and hidden_dim > 0
        and _weights_8b_aligned(down_weight.qdata, up_weight.qdata)
    ):
        return False
    if isinstance(inject_weight, ConvRotInt8Tensor):
        return _weights_8b_aligned(inject_weight.qdata)
    return inject_weight is None or inject_weight.stride(1) == 1


__all__ = [
    "can_launch_hc_prepare_int8_m1_amd",
    "dodge_rdna4_wave_cliff",
    "hc_down_int8_m1_amd_kernel",
    "hc_up_mix_int8_m1_amd_kernel",
]
