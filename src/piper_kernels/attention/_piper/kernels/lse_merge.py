"""Pure Triton JIT kernel for fused multi-wave attention LSE merge."""

# Triton JIT kernels do not use Python runtime type annotations or narrow signatures.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false

from __future__ import annotations

import triton
import triton.language as tl

REDUCE_NUM_WARPS = 4
MAX_MERGE_WAVES = 8
MERGE_STRIDE_FIELDS: tuple[str, ...] = tuple(
    field
    for wave_idx in range(MAX_MERGE_WAVES)
    for field in (
        f"so0_{wave_idx}",
        f"so1_{wave_idx}",
        f"so2_{wave_idx}",
        f"so3_{wave_idx}",
        f"sod_{wave_idx}",
        f"sl0_{wave_idx}",
        f"sl1_{wave_idx}",
        f"sl2_{wave_idx}",
        f"sl3_{wave_idx}",
    )
)


@triton.jit
def _load_wave_lse(lse_ptr, row, idx, sl, is_contiguous: tl.constexpr):
    if is_contiguous:
        return tl.load(lse_ptr + row).to(tl.float32)
    else:
        i0, i1, i2, i3 = idx
        sl0, sl1, sl2, sl3 = sl
        return tl.load(lse_ptr + i0 * sl0 + i1 * sl1 + i2 * sl2 + i3 * sl3).to(tl.float32)


@triton.jit
def _load_wave_out(out_ptr, row, offs_d, head_dim, idx, so, d_mask, is_contiguous: tl.constexpr):
    if is_contiguous:
        return tl.load(out_ptr + row * head_dim + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    else:
        i0, i1, i2, i3 = idx
        so0, so1, so2, so3, sod = so
        off = i0 * so0 + i1 * so1 + i2 * so2 + i3 * so3 + offs_d * sod
        return tl.load(out_ptr + off, mask=d_mask, other=0.0).to(tl.float32)


@triton.jit
def _reduce_wave_lse(
    lse_ptr,
    row,
    idx,
    sl,
    has_nan,
    has_any,
    max_l,
    is_contiguous: tl.constexpr,
):
    lse = _load_wave_lse(lse_ptr, row, idx, sl, is_contiguous)
    is_nan = (lse != lse) | (lse == float("inf"))  # noqa: PLR0124 - IEEE-754 NaN check
    valid = (lse != -float("inf")) & (~is_nan)
    has_nan = has_nan | is_nan
    has_any = has_any | valid
    max_l = tl.maximum(max_l, tl.where(valid, lse, -float("inf")))
    return lse, valid, has_nan, has_any, max_l


@triton.jit
def _store_wave_fill(
    out_dst_ptr,
    row,
    head_dim,
    val,
    block_d: tl.constexpr,
    exact_d: tl.constexpr,
):
    for d_start in range(0, 1 if exact_d else head_dim, block_d):
        offs_d = d_start + tl.arange(0, block_d)
        d_mask = True if exact_d else (offs_d < head_dim)
        vec = tl.full((block_d,), val, dtype=tl.float32)
        tl.store(
            out_dst_ptr + row * head_dim + offs_d,
            vec.to(out_dst_ptr.dtype.element_ty),
            mask=d_mask,
        )


@triton.jit
def _store_wave_copy(
    out_dst_ptr,
    out_src_ptr,
    row,
    head_dim,
    idx,
    so,
    block_d: tl.constexpr,
    exact_d: tl.constexpr,
    is_contiguous: tl.constexpr,
):
    for d_start in range(0, 1 if exact_d else head_dim, block_d):
        offs_d = d_start + tl.arange(0, block_d)
        d_mask = True if exact_d else (offs_d < head_dim)
        vec = _load_wave_out(
            out_src_ptr,
            row,
            offs_d,
            head_dim,
            idx,
            so,
            d_mask,
            is_contiguous,
        )
        tl.store(
            out_dst_ptr + row * head_dim + offs_d,
            vec.to(out_dst_ptr.dtype.element_ty),
            mask=d_mask,
        )


@triton.jit
def _accum_wave_out(
    acc,
    weight,
    valid,
    out_ptr,
    row,
    offs_d,
    head_dim,
    idx,
    so,
    d_mask,
    is_contiguous: tl.constexpr,
):
    if valid:
        acc += weight * _load_wave_out(
            out_ptr,
            row,
            offs_d,
            head_dim,
            idx,
            so,
            d_mask,
            is_contiguous,
        )
    return acc


@triton.jit(do_not_specialize=["dim1", "dim2", "dim3", "head_dim"])
def piper_merge_two_waves_kernel(
    out_dst_ptr,
    lse_dst_ptr,
    out_0_ptr,
    lse_0_ptr,
    out_1_ptr,
    lse_1_ptr,
    out_2_ptr,
    lse_2_ptr,
    out_3_ptr,
    lse_3_ptr,
    out_4_ptr,
    lse_4_ptr,
    out_5_ptr,
    lse_5_ptr,
    out_6_ptr,
    lse_6_ptr,
    out_7_ptr,
    lse_7_ptr,
    dim1,
    dim2,
    dim3,
    head_dim,
    so0_0,
    so1_0,
    so2_0,
    so3_0,
    sod_0,
    sl0_0,
    sl1_0,
    sl2_0,
    sl3_0,
    so0_1,
    so1_1,
    so2_1,
    so3_1,
    sod_1,
    sl0_1,
    sl1_1,
    sl2_1,
    sl3_1,
    so0_2,
    so1_2,
    so2_2,
    so3_2,
    sod_2,
    sl0_2,
    sl1_2,
    sl2_2,
    sl3_2,
    so0_3,
    so1_3,
    so2_3,
    so3_3,
    sod_3,
    sl0_3,
    sl1_3,
    sl2_3,
    sl3_3,
    so0_4,
    so1_4,
    so2_4,
    so3_4,
    sod_4,
    sl0_4,
    sl1_4,
    sl2_4,
    sl3_4,
    so0_5,
    so1_5,
    so2_5,
    so3_5,
    sod_5,
    sl0_5,
    sl1_5,
    sl2_5,
    sl3_5,
    so0_6,
    so1_6,
    so2_6,
    so3_6,
    sod_6,
    sl0_6,
    sl1_6,
    sl2_6,
    sl3_6,
    so0_7,
    so1_7,
    so2_7,
    so3_7,
    sod_7,
    sl0_7,
    sl1_7,
    sl2_7,
    sl3_7,
    block_d: tl.constexpr,
    exact_d: tl.constexpr,
    num_waves: tl.constexpr,
    is_contiguous: tl.constexpr,
    sinks_ptr=None,
    ss0=None,
    ss1=None,
    ss2=None,
    ss3=None,
    has_sink: tl.constexpr = False,
):
    """Merge 1..8 attention waves and natural-log LSE values into ``(out_dst, lse_dst)``."""
    row = tl.program_id(0).to(tl.int64)
    if not is_contiguous:
        rem = row
        i3 = rem % dim3
        rem = rem // dim3
        i2 = rem % dim2
        rem = rem // dim2
        i1 = rem % dim1
        i0 = rem // dim1
    else:
        zero64 = tl.zeros((), dtype=tl.int64)
        i0, i1, i2, i3 = zero64, zero64, zero64, zero64
    idx = (i0, i1, i2, i3)

    wave_outs = (
        out_0_ptr,
        out_1_ptr,
        out_2_ptr,
        out_3_ptr,
        out_4_ptr,
        out_5_ptr,
        out_6_ptr,
        out_7_ptr,
    )
    wave_lses = (
        lse_0_ptr,
        lse_1_ptr,
        lse_2_ptr,
        lse_3_ptr,
        lse_4_ptr,
        lse_5_ptr,
        lse_6_ptr,
        lse_7_ptr,
    )
    wave_so = (
        (so0_0, so1_0, so2_0, so3_0, sod_0),
        (so0_1, so1_1, so2_1, so3_1, sod_1),
        (so0_2, so1_2, so2_2, so3_2, sod_2),
        (so0_3, so1_3, so2_3, so3_3, sod_3),
        (so0_4, so1_4, so2_4, so3_4, sod_4),
        (so0_5, so1_5, so2_5, so3_5, sod_5),
        (so0_6, so1_6, so2_6, so3_6, sod_6),
        (so0_7, so1_7, so2_7, so3_7, sod_7),
    )
    wave_sl = (
        (sl0_0, sl1_0, sl2_0, sl3_0),
        (sl0_1, sl1_1, sl2_1, sl3_1),
        (sl0_2, sl1_2, sl2_2, sl3_2),
        (sl0_3, sl1_3, sl2_3, sl3_3),
        (sl0_4, sl1_4, sl2_4, sl3_4),
        (sl0_5, sl1_5, sl2_5, sl3_5),
        (sl0_6, sl1_6, sl2_6, sl3_6),
        (sl0_7, sl1_7, sl2_7, sl3_7),
    )

    has_nan = tl.full((), False, dtype=tl.int1)
    has_any = tl.full((), False, dtype=tl.int1)
    max_l = tl.full((), -float("inf"), dtype=tl.float32)

    l_vals = ()
    v_vals = ()
    for w in tl.static_range(num_waves):
        l_w, v_w, has_nan, has_any, max_l = _reduce_wave_lse(
            wave_lses[w],
            row,
            idx,
            wave_sl[w],
            has_nan,
            has_any,
            max_l,
            is_contiguous,
        )
        l_vals += (l_w,)
        v_vals += (v_w,)

    if has_sink:
        s_val = _load_wave_lse(sinks_ptr, row, idx, (ss0, ss1, ss2, ss3), is_contiguous)
        s_nan = (s_val != s_val) | (s_val == float("inf"))  # noqa: PLR0124 - IEEE-754 NaN check
        s_valid = (s_val != -float("inf")) & (~s_nan)
        has_nan = has_nan | s_nan
        max_l = tl.maximum(max_l, tl.where(s_valid, s_val, -float("inf")))
    else:
        s_val = tl.full((), -float("inf"), dtype=tl.float32)
        s_valid = tl.full((), False, dtype=tl.int1)

    if num_waves == 2:
        two_a_wins = v_vals[0] & (~v_vals[1])
        two_b_wins = (~v_vals[0]) & v_vals[1]
    else:
        two_a_wins = tl.full((), False, dtype=tl.int1)
        two_b_wins = tl.full((), False, dtype=tl.int1)

    if has_nan:
        tl.store(lse_dst_ptr + row, float("nan"))
        _store_wave_fill(out_dst_ptr, row, head_dim, float("nan"), block_d, exact_d)
    elif not has_any:
        tl.store(lse_dst_ptr + row, tl.where(s_valid, s_val, -float("inf")))
        _store_wave_fill(out_dst_ptr, row, head_dim, 0.0, block_d, exact_d)
    elif (not s_valid) and (num_waves == 1 or ((num_waves == 2) and two_a_wins)):
        tl.store(lse_dst_ptr + row, l_vals[0])
        _store_wave_copy(
            out_dst_ptr,
            wave_outs[0],
            row,
            head_dim,
            idx,
            wave_so[0],
            block_d,
            exact_d,
            is_contiguous,
        )
    elif (not s_valid) and ((num_waves == 2) and two_b_wins):
        tl.store(lse_dst_ptr + row, l_vals[1])
        _store_wave_copy(
            out_dst_ptr,
            wave_outs[1],
            row,
            head_dim,
            idx,
            wave_so[1],
            block_d,
            exact_d,
            is_contiguous,
        )
    else:
        w_vals = ()
        denom = tl.zeros((), dtype=tl.float32)
        for w in tl.static_range(num_waves):
            w_w = tl.where(v_vals[w], tl.math.exp(l_vals[w] - max_l), 0.0)
            w_vals += (w_w,)
            denom = w_w if w == 0 else (denom + w_w)
        if has_sink:
            denom = denom + tl.where(s_valid, tl.math.exp(s_val - max_l), 0.0)

        merged_lse = max_l + tl.math.log(denom)
        tl.store(lse_dst_ptr + row, merged_lse)

        nw_vals = ()
        for w in tl.static_range(num_waves):
            nw_vals += (w_vals[w] / denom,)

        for d_start in range(0, 1 if exact_d else head_dim, block_d):
            offs_d = d_start + tl.arange(0, block_d)
            d_mask = True if exact_d else (offs_d < head_dim)
            acc = tl.zeros((block_d,), dtype=tl.float32)
            for w in tl.static_range(num_waves):
                acc = _accum_wave_out(
                    acc,
                    nw_vals[w],
                    v_vals[w],
                    wave_outs[w],
                    row,
                    offs_d,
                    head_dim,
                    idx,
                    wave_so[w],
                    d_mask,
                    is_contiguous,
                )
            tl.store(
                out_dst_ptr + row * head_dim + offs_d,
                acc.to(out_dst_ptr.dtype.element_ty),
                mask=d_mask,
            )


__all__ = [
    "MAX_MERGE_WAVES",
    "MERGE_STRIDE_FIELDS",
    "REDUCE_NUM_WARPS",
    "piper_merge_two_waves_kernel",
]
