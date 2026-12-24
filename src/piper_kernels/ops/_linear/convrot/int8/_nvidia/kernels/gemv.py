"""Pure GPU zero-SMEM Gluon ``dp4a`` decode GEMV kernels for NVIDIA ConvRot INT8."""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import gdc_wait

GEMV_WARPS_N = 4
GEMV_VEC_U32 = 4
GEMV_STEP_U32 = 32 * GEMV_VEC_U32  # 128 u32 = 512 INT8 elements per K step per warp.
_GL_WARPS_N = gl.constexpr(GEMV_WARPS_N)
_GL_VEC_U32 = gl.constexpr(GEMV_VEC_U32)
_GL_STEP_U32 = gl.constexpr(GEMV_STEP_U32)


@gluon.jit
def _dp4a_4(w0, w1, w2, w3, x_v, acc, layout_acc: gl.constexpr, warps_n: gl.constexpr):
    """Accumulate 4 packed 4xINT8 words/lane against already-split weight words via ``dp4a``."""
    xe, xo = gl.split(gl.reshape(x_v, (warps_n, 32, 2, 2)))
    x0, x2 = gl.split(xe)
    x1, x3 = gl.split(xo)
    acc = gl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;",
        "=r,r,r,r",
        [w0, gl.convert_layout(x0, layout_acc), acc],
        gl.int32,
        True,
        1,
    )
    acc = gl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;",
        "=r,r,r,r",
        [w1, gl.convert_layout(x1, layout_acc), acc],
        gl.int32,
        True,
        1,
    )
    acc = gl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;",
        "=r,r,r,r",
        [w2, gl.convert_layout(x2, layout_acc), acc],
        gl.int32,
        True,
        1,
    )
    return gl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;",
        "=r,r,r,r",
        [w3, gl.convert_layout(x3, layout_acc), acc],
        gl.int32,
        True,
        1,
    )


@gluon.jit
def _load_vec(ptr, mask, masked: gl.constexpr, evict_first: gl.constexpr):
    if not masked:
        return gl.load(ptr, eviction_policy="evict_first") if evict_first else gl.load(ptr)
    if evict_first:
        return gl.load(ptr, mask=mask, other=0, eviction_policy="evict_first")
    return gl.load(ptr, mask=mask, other=0)


@gluon.jit
def _dp4a_gemv_accum_4rows(
    x_u32_ptr,
    w_u32_ptr,
    tile_n,
    m,
    n,
    k_vec,
    layout_acc: gl.constexpr,
    n_masked: gl.constexpr,
    k_masked: gl.constexpr,
    pdl_wait: gl.constexpr = False,
):
    """Accumulate up to 4 input rows against 4 output rows into INT32 warp sums."""
    layout_w: gl.constexpr = gl.BlockedLayout([1, _GL_VEC_U32], [1, 32], [_GL_WARPS_N, 1], [1, 0])
    n_idx = tile_n * _GL_WARPS_N + gl.arange(0, _GL_WARPS_N, gl.SliceLayout(1, layout_w))
    n_ok = n_idx < n
    k_offs = gl.arange(0, _GL_STEP_U32, gl.SliceLayout(0, layout_w))
    # Scaling by constexpr _GL_VEC_U32 preserves 16-byte alignment proof despite do_not_specialize.
    k_u32 = k_vec * _GL_VEC_U32
    k64 = k_vec.to(gl.int64) * _GL_VEC_U32
    z_w = gl.zeros([_GL_WARPS_N, _GL_STEP_U32], gl.int64, layout_w) + k_offs.to(gl.int64)[None, :]
    w_base = w_u32_ptr + n_idx.to(gl.int64)[:, None] * k64 + k_offs.to(gl.int64)[None, :]

    a0 = gl.zeros([_GL_WARPS_N, 32], gl.int32, layout_acc)
    a1 = gl.zeros([_GL_WARPS_N, 32], gl.int32, layout_acc)
    a2 = gl.zeros([_GL_WARPS_N, 32], gl.int32, layout_acc)
    a3 = gl.zeros([_GL_WARPS_N, 32], gl.int32, layout_acc)

    w_masked: gl.constexpr = n_masked or k_masked
    for kb in range(0, k_u32, _GL_STEP_U32):
        k_mask = (kb + k_offs[None, :]) < k_u32
        w_mask = (
            (n_ok[:, None] & k_mask)
            if (n_masked and k_masked)
            else (n_ok[:, None] if n_masked else k_mask)
        )
        w_v = _load_vec(w_base + kb, w_mask, w_masked, True)
        we, wo = gl.split(gl.reshape(w_v, (_GL_WARPS_N, 32, 2, 2)))
        w0, w2 = gl.split(we)
        w1, w3 = gl.split(wo)
        w0 = gl.convert_layout(w0, layout_acc)
        w1 = gl.convert_layout(w1, layout_acc)
        w2 = gl.convert_layout(w2, layout_acc)
        w3 = gl.convert_layout(w3, layout_acc)

        if kb == 0:
            gdc_wait(pdl_wait)
        x0_v = _load_vec(x_u32_ptr + z_w + kb, k_mask, k_masked, False)
        a0 = _dp4a_4(w0, w1, w2, w3, x0_v, a0, layout_acc, _GL_WARPS_N)
        if m > 1:
            x1_v = _load_vec(x_u32_ptr + k64 + z_w + kb, k_mask, k_masked, False)
            a1 = _dp4a_4(w0, w1, w2, w3, x1_v, a1, layout_acc, _GL_WARPS_N)
        if m > 2:
            x2_v = _load_vec(x_u32_ptr + 2 * k64 + z_w + kb, k_mask, k_masked, False)
            a2 = _dp4a_4(w0, w1, w2, w3, x2_v, a2, layout_acc, _GL_WARPS_N)
        if m > 3:
            x3_v = _load_vec(x_u32_ptr + 3 * k64 + z_w + kb, k_mask, k_masked, False)
            a3 = _dp4a_4(w0, w1, w2, w3, x3_v, a3, layout_acc, _GL_WARPS_N)

    return gl.sum(a0, axis=1), gl.sum(a1, axis=1), gl.sum(a2, axis=1), gl.sum(a3, axis=1)


@gluon.jit
def _store_dp4a_4rows(
    s0,
    s1,
    s2,
    s3,
    output_ptr,
    x_scale_ptr,
    ws,
    bias_val,
    n_ok,
    out_col64,
    out_stride64,
    m,
    apply_bias: gl.constexpr,
    output_dtype: gl.constexpr,
):
    for r_i in gl.static_range(4):
        if r_i < m:
            acc_1d = s0 if r_i == 0 else (s1 if r_i == 1 else (s2 if r_i == 2 else s3))
            row_scaled = acc_1d.to(gl.float32) * gl.load(x_scale_ptr + r_i)
            val = (
                gl.fma(row_scaled, ws, bias_val).to(output_dtype)
                if apply_bias
                else (row_scaled * ws).to(output_dtype)
            )
            gl.store(output_ptr + r_i * out_stride64 + out_col64, val, mask=n_ok)


@gluon.jit(do_not_specialize=["m", "n", "k_vec", "output_row_stride"])
def int8_dp4a_gemv_nvidia_kernel(
    x_u32_ptr,
    w_u32_ptr,
    output_ptr,
    x_scale_ptr,
    w_scale_ptr,
    bias_ptr,
    second_w_u32_ptr,
    second_scale_ptr,
    second_bias_ptr,
    m,
    n,
    k_vec,
    output_row_stride,
    has_bias: gl.constexpr,
    paired: gl.constexpr,
    second_has_bias: gl.constexpr,
    n_masked: gl.constexpr,
    k_masked: gl.constexpr,
    pdl_wait: gl.constexpr = False,
):
    """Zero-SMEM Gluon ``dp4a`` GEMV for single/paired ConvRot INT8 decode (``M = 1..4``)."""
    pid_n = gl.program_id(0)
    n_tiles = gl.cdiv(n, _GL_WARPS_N)
    second = pid_n >= n_tiles
    if paired:
        pid_n %= n_tiles
        w_u32_ptr = gl.where(second, second_w_u32_ptr, w_u32_ptr)
        w_scale_ptr = gl.where(second, second_scale_ptr, w_scale_ptr)

    layout_acc: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [_GL_WARPS_N, 1], [1, 0])
    s0, s1, s2, s3 = _dp4a_gemv_accum_4rows(
        x_u32_ptr, w_u32_ptr, pid_n, m, n, k_vec, layout_acc, n_masked, k_masked, pdl_wait
    )
    n_1d = pid_n * _GL_WARPS_N + gl.arange(0, _GL_WARPS_N, gl.SliceLayout(1, layout_acc))
    n_ok = n_1d < n
    ws = gl.load(w_scale_ptr + n_1d, mask=n_ok, other=0.0)
    apply_bias: gl.constexpr = has_bias or (paired and second_has_bias)
    if paired and (has_bias or second_has_bias):
        b0 = gl.zeros([_GL_WARPS_N], gl.float32, gl.SliceLayout(1, layout_acc))
        b1 = gl.zeros([_GL_WARPS_N], gl.float32, gl.SliceLayout(1, layout_acc))
        if has_bias:
            b0 = gl.load(bias_ptr + n_1d, mask=n_ok & ~second, other=0.0).to(gl.float32)
        if second_has_bias:
            b1 = gl.load(second_bias_ptr + n_1d, mask=n_ok & second, other=0.0).to(gl.float32)
        bias_val = gl.where(second, b1, b0)
    elif has_bias:
        bias_val = gl.load(bias_ptr + n_1d, mask=n_ok, other=0.0).to(gl.float32)
    else:
        bias_val = ws

    out_col64 = n_1d.to(gl.int64) + (second.to(gl.int64) * n if paired else 0)
    _store_dp4a_4rows(
        s0,
        s1,
        s2,
        s3,
        output_ptr,
        x_scale_ptr,
        ws,
        bias_val,
        n_ok,
        out_col64,
        output_row_stride.to(gl.int64),
        m,
        apply_bias,
        output_ptr.dtype.element_ty,
    )


@gluon.jit(do_not_specialize=["m", "n0", "n1", "n2", "n3", "k_vec"])
def int8_dp4a_multi_gemv_nvidia_kernel(
    x_u32_ptr,
    x_scale_ptr,
    w0_ptr,
    s0_ptr,
    b0_ptr,
    o0_ptr,
    n0,
    w1_ptr,
    s1_ptr,
    b1_ptr,
    o1_ptr,
    n1,
    w2_ptr,
    s2_ptr,
    b2_ptr,
    o2_ptr,
    n2,
    w3_ptr,
    s3_ptr,
    b3_ptr,
    o3_ptr,
    n3,
    m,
    k_vec,
    num_projs: gl.constexpr,
    bias_mask: gl.constexpr,
    k_masked: gl.constexpr,
    pdl_wait: gl.constexpr = False,
):
    """Zero-SMEM Gluon ``dp4a`` GEMV across 2..4 sibling weights for ``M = 1..4``."""
    pid_n = gl.program_id(0)
    t0 = gl.cdiv(n0, _GL_WARPS_N)
    t01 = t0 + gl.cdiv(n1, _GL_WARPS_N)
    t012 = t01 + (gl.cdiv(n2, _GL_WARPS_N) if num_projs >= 3 else 0)

    is_p3 = (num_projs >= 4) & (pid_n >= t012)
    is_p2 = (num_projs >= 3) & (pid_n >= t01) & (~is_p3)
    is_p1 = (pid_n >= t0) & (~is_p2) & (~is_p3)

    local_pid = gl.where(
        is_p3, pid_n - t012, gl.where(is_p2, pid_n - t01, gl.where(is_p1, pid_n - t0, pid_n))
    )
    n = gl.where(is_p3, n3, gl.where(is_p2, n2, gl.where(is_p1, n1, n0)))
    w_ptr = gl.where(is_p3, w3_ptr, gl.where(is_p2, w2_ptr, gl.where(is_p1, w1_ptr, w0_ptr)))
    s_ptr = gl.where(is_p3, s3_ptr, gl.where(is_p2, s2_ptr, gl.where(is_p1, s1_ptr, s0_ptr)))
    b_ptr = gl.where(is_p3, b3_ptr, gl.where(is_p2, b2_ptr, gl.where(is_p1, b1_ptr, b0_ptr)))
    o_ptr = gl.where(is_p3, o3_ptr, gl.where(is_p2, o2_ptr, gl.where(is_p1, o1_ptr, o0_ptr)))
    has_b = gl.where(
        is_p3,
        (bias_mask & 8) != 0,
        gl.where(
            is_p2,
            (bias_mask & 4) != 0,
            gl.where(is_p1, (bias_mask & 2) != 0, (bias_mask & 1) != 0),
        ),
    )

    layout_acc: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [_GL_WARPS_N, 1], [1, 0])
    s0, s1, s2, s3 = _dp4a_gemv_accum_4rows(
        x_u32_ptr, w_ptr, local_pid, m, n, k_vec, layout_acc, True, k_masked, pdl_wait
    )
    n_1d = local_pid * _GL_WARPS_N + gl.arange(0, _GL_WARPS_N, gl.SliceLayout(1, layout_acc))
    n_ok = n_1d < n
    ws = gl.load(s_ptr + n_1d, mask=n_ok, other=0.0)
    apply_bias: gl.constexpr = bias_mask != 0
    bias_val = (
        gl.load(b_ptr + n_1d, mask=n_ok & has_b, other=0.0).to(gl.float32) if apply_bias else ws
    )

    _store_dp4a_4rows(
        s0,
        s1,
        s2,
        s3,
        o_ptr,
        x_scale_ptr,
        ws,
        bias_val,
        n_ok,
        n_1d.to(gl.int64),
        n.to(gl.int64),
        m,
        apply_bias,
        o0_ptr.dtype.element_ty,
    )


__all__ = [
    "GEMV_STEP_U32",
    "GEMV_VEC_U32",
    "GEMV_WARPS_N",
    "int8_dp4a_gemv_nvidia_kernel",
    "int8_dp4a_multi_gemv_nvidia_kernel",
]
