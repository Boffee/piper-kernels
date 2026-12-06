"""NVIDIA SM8x zero-SMEM Gluon ``dp4a`` decode GEMV for ConvRot INT8 (``M = 1..4``).

Streams 16-byte vectorized weight slices with ``evict_first`` directly into registers
and accumulates exact INT32 products via ``dp4a.s32.s32`` (4 warps / 4 output rows per
CTA, zero shared memory, zero Split-K partial buffers). Handles single/paired linear
and 2..4 sibling multi-projections with dynamic ``M`` so one compiled kernel serves
``M = 1..4``.
"""

# Gluon exposes low-level layouts and inline PTX signatures not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import AcceleratorTarget

from .policy import NvidiaExecutionPlan

SM8X_DP4A_GEMV_MAX_ROWS = 4
SM8X_DP4A_GEMV_MIN_OUT = 2048
SM8X_DP4A_GEMV_MIN_WEIGHT_BYTES = 8 * 1024 * 1024

_WARPS_N = 4
_VEC_U32 = 4
_STEP_U32 = 32 * _VEC_U32  # 128 u32 = 512 INT8 elements per K step per warp.
_GL_WARPS_N = gl.constexpr(_WARPS_N)
_GL_VEC_U32 = gl.constexpr(_VEC_U32)
_GL_STEP_U32 = gl.constexpr(_STEP_U32)


def _operands_eligible(
    m: int,
    total_n: int,
    k: int,
    operands: Sequence[torch.Tensor],
) -> bool:
    if (
        not 1 <= m <= SM8X_DP4A_GEMV_MAX_ROWS
        or total_n < SM8X_DP4A_GEMV_MIN_OUT
        or k < 16
        or k % 16 != 0
        or total_n * k < SM8X_DP4A_GEMV_MIN_WEIGHT_BYTES
    ):
        return False
    return all(
        t.dtype is torch.int8 and t.is_contiguous() and t.data_ptr() % 16 == 0 for t in operands
    )


def can_use_sm8x_dp4a_gemv(
    target: AcceleratorTarget | None,
    plan: NvidiaExecutionPlan,
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    second_weight: torch.Tensor,
    *,
    paired: bool,
) -> bool:
    """Return True when SM8x ``_SM8X_SMALL`` decode should use zero-SMEM Gluon ``dp4a`` GEMV."""
    if (
        input_qdata.device.type != "cuda"
        or plan.matmul_kernel != "triton"
        or plan.matmul_block_m != 16
        or plan.matmul_block_n != 64
        or plan.matmul_specialize_m
        or not plan.matmul_explicit_bias_fma
    ):
        return False
    resolved = AcceleratorTarget.from_device(input_qdata.device) if target is None else target
    if not resolved.is_cuda_capability(8):
        return False
    m, k = input_qdata.shape
    total_n = weight_qdata.shape[0] * (2 if paired else 1)
    operands = (input_qdata, weight_qdata, second_weight) if paired else (input_qdata, weight_qdata)
    return _operands_eligible(m, total_n, k, operands)


def can_use_sm8x_multi_dp4a_gemv(
    target: AcceleratorTarget,
    input_qdata: torch.Tensor,
    weight_qdata: Sequence[torch.Tensor],
) -> bool:
    """Return True when SM8x multi-projection decode (M=1..4) should use Gluon ``dp4a`` GEMV."""
    if input_qdata.device.type != "cuda" or not target.is_cuda_capability(8):
        return False
    m, k = input_qdata.shape
    total_n = sum(w.shape[0] for w in weight_qdata)
    return _operands_eligible(m, total_n, k, (input_qdata, *weight_qdata))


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
    k_u32,
    layout_acc: gl.constexpr,
    n_masked: gl.constexpr,
    k_masked: gl.constexpr,
):
    """Accumulate up to 4 input rows against 4 output rows into INT32 warp sums."""
    layout_w: gl.constexpr = gl.BlockedLayout([1, _GL_VEC_U32], [1, 32], [_GL_WARPS_N, 1], [1, 0])
    n_idx = tile_n * _GL_WARPS_N + gl.arange(0, _GL_WARPS_N, gl.SliceLayout(1, layout_w))
    n_ok = n_idx < n
    k_offs = gl.arange(0, _GL_STEP_U32, gl.SliceLayout(0, layout_w))
    k64 = k_u32.to(gl.int64)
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


@gluon.jit(do_not_specialize=["m"])
def _int8_dp4a_gemv_kernel(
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
    k_u32,
    output_row_stride,
    has_bias: gl.constexpr,
    paired: gl.constexpr,
    second_has_bias: gl.constexpr,
    n_masked: gl.constexpr,
    k_masked: gl.constexpr,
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
        x_u32_ptr, w_u32_ptr, pid_n, m, n, k_u32, layout_acc, n_masked, k_masked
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


@gluon.jit(do_not_specialize=["m", "n0", "n1", "n2", "n3"])
def _int8_dp4a_multi_gemv_kernel(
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
    k_u32,
    num_projs: gl.constexpr,
    bias_mask: gl.constexpr,
    k_masked: gl.constexpr,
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
        x_u32_ptr, w_ptr, local_pid, m, n, k_u32, layout_acc, True, k_masked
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


def launch_int8_dp4a_gemv(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    output: torch.Tensor,
    input_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    second_weight: torch.Tensor,
    second_scale: torch.Tensor,
    second_bias: torch.Tensor | None,
    *,
    paired: bool,
) -> None:
    """Launch SM8x zero-SMEM Gluon ``dp4a`` GEMV for ``M = 1..4``."""
    m, k = input_qdata.shape
    n = weight_qdata.shape[0]
    k_u32 = k // 4
    grid = (triton.cdiv(n, _WARPS_N) * (2 if paired else 1),)
    with device_context(input_qdata.device):
        _int8_dp4a_gemv_kernel[grid](
            input_qdata.view(torch.uint32),
            weight_qdata.view(torch.uint32),
            output,
            input_scale,
            weight_scale.reshape(-1),
            bias if bias is not None else output,
            second_weight.view(torch.uint32),
            second_scale.reshape(-1),
            second_bias if second_bias is not None else output,
            m,
            n,
            k_u32,
            output.stride(0),
            bias is not None,
            paired,
            second_bias is not None,
            n % _WARPS_N != 0,
            k_u32 % _STEP_U32 != 0,
            num_warps=_WARPS_N,
        )


def launch_int8_dp4a_multi_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    packed: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], ...],
    ns: tuple[int, ...],
    num_projs: int,
    bias_mask: int,
) -> None:
    """Launch SM8x zero-SMEM Gluon ``dp4a`` multi-projection GEMV for ``M = 1..4``."""
    m, k = input_qdata.shape
    k_u32 = k // 4
    total_tiles = sum(triton.cdiv(n, _WARPS_N) for n in ns[:num_projs])
    u32_packed = tuple((w.view(torch.uint32), s, b, o, n) for w, s, b, o, n in packed)
    p0, p1, p2, p3 = u32_packed
    with device_context(input_qdata.device):
        _int8_dp4a_multi_gemv_kernel[(total_tiles,)](
            input_qdata.view(torch.uint32),
            input_scale,
            *p0,
            *p1,
            *p2,
            *p3,
            m,
            k_u32,
            num_projs,
            bias_mask,
            k_u32 % _STEP_U32 != 0,
            num_warps=_WARPS_N,
        )


__all__ = [
    "SM8X_DP4A_GEMV_MAX_ROWS",
    "SM8X_DP4A_GEMV_MIN_OUT",
    "SM8X_DP4A_GEMV_MIN_WEIGHT_BYTES",
    "_int8_dp4a_gemv_kernel",
    "_int8_dp4a_multi_gemv_kernel",
    "can_use_sm8x_dp4a_gemv",
    "can_use_sm8x_multi_dp4a_gemv",
    "launch_int8_dp4a_gemv",
    "launch_int8_dp4a_multi_gemv",
]
