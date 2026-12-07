"""NVIDIA SM80+ zero-SMEM Gluon ``dp4a`` W8A8 GEMV kernel and offline compiler for Trellis v4."""

# Gluon exposes low-level signatures and layouts that are not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOperatorIssue=false

from __future__ import annotations

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import GluonASTSource
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels.weights.trellis._nvidia import gluon_w8a8_launch_opts
from piper_kernels.weights.trellis._nvidia.gemv_w8a8 import dp4a_w8a8_gemv_accumulate
from piper_kernels.weights.trellis._nvidia.isa import gluon_decode_row_bounds

from .._policy import MAX_MULTI_GEMV_PROJS, TrellisMultiGemvSlots
from .._splitk_reduce import launch_w8a8_splitk_reduce
from .policy import NvidiaW8A8GemvSchedule


@gluon.jit
def _store_w8a8_row(
    acc_2d,
    m_idx: gl.constexpr,
    m,
    n,
    out_rn,
    out_n_mask,
    pid_k,
    x_scale_ptr,
    r_sc,
    bias_val,
    out_ptr,
    rows_per_warp: gl.constexpr,
    warps_k: gl.constexpr,
    red_layout: gl.constexpr,
    is_splitk: gl.constexpr,
    has_bias: gl.constexpr,
):
    acc_1d = gl.sum(acc_2d, axis=1)
    if warps_k > 1:
        acc_red = gl.convert_layout(gl.reshape(acc_1d, (warps_k, rows_per_warp)), red_layout)
        acc_out = gl.sum(acc_red, axis=0)
    else:
        acc_out = acc_1d
    if is_splitk:
        partial_base = (pid_k.to(gl.int64) * m + m_idx) * n + out_rn.to(gl.int64)
        gl.store(out_ptr + partial_base, acc_out, mask=out_n_mask)
    else:
        a_sc = gl.load(x_scale_ptr + m_idx)
        row_scaled = acc_out.to(gl.float32) * a_sc
        out = gl.fma(row_scaled, r_sc, bias_val) if has_bias else (row_scaled * r_sc)
        out_row = gl.full((), m_idx, gl.int64) * n + out_rn.to(gl.int64)
        gl.store(out_ptr + out_row, out.to(out_ptr.dtype.element_ty), mask=out_n_mask)


@gluon.jit
def _accumulate_w8a8_warps_k(
    acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
    bs_u32_ptr, b_scale_ptr, x_u32_ptr,
    row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32,
    eff_step_bits, zero_b,
    warp_id, b_start, b_end, k_u32_stride,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    warps_k: gl.constexpr,
    use_unified_bs256: gl.constexpr,
    has_rem: gl.constexpr,
):  # fmt: skip
    """Partition ``[b_start, b_end)`` contiguously across ``warps_k`` warps inside one CTA."""
    block_u32: gl.constexpr = block_size // 4
    cta_blks = b_end - b_start
    q = cta_blks // warps_k
    z32 = gl.full((), 0, gl.int32)
    if has_rem:
        rem = cta_blks % warps_k
        s_start = gl.where(q > 0, 0, 1)
        s_end = gl.where(rem != 0, 2, 1)
        for s in range(s_start, s_end):
            is_main = s == 0
            w_active = (warp_id >= 0) if is_main else (warp_id < rem)
            blk_off = (
                b_start + warp_id * q
                if is_main
                else (b_start + warps_k * q + gl.where(w_active, warp_id, 0))
            )
            n_blks = q if is_main else gl.full((), 1, gl.int32)
            s1d = row_safe_1d & w_active
            s2d = s1d[:, None]
            wb_s = gl.where(s2d, row_wb + blk_off[:, None] * wpb, 0)
            wpb_s = gl.where(s2d, wpb, 0)
            bscale_s = row_bscale_base + gl.where(s1d, blk_off.to(gl.int64), 0)
            x_base = (gl.where(w_active, blk_off, 0).to(gl.int64) * block_u32)[:, None]
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = dp4a_w8a8_gemv_accumulate(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                bscale_s, wb_s, wpb_s, s1d, s2d, g_u32,
                eff_step_bits, zero_b,
                x_base,
                x_base + k_u32_stride,
                x_base + 2 * k_u32_stride,
                x_base + 3 * k_u32_stride,
                x_base + 4 * k_u32_stride,
                x_base + 5 * k_u32_stride,
                x_base + 6 * k_u32_stride,
                x_base + 7 * k_u32_stride,
                z32, n_blks,
                block_size=block_size,
                block_m=block_m,
                single_warp=False,
                unified_bs256=use_unified_bs256,
                ping_pong_bs256=use_unified_bs256,
            )  # fmt: skip
        return acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7

    blk_off = b_start + warp_id * q
    wb_s = gl.where(row_safe_2d, row_wb + blk_off[:, None] * wpb, 0)
    bscale_s = row_bscale_base + gl.where(row_safe_1d, blk_off.to(gl.int64), 0)
    x_base = (blk_off.to(gl.int64) * block_u32)[:, None]
    return dp4a_w8a8_gemv_accumulate(
        acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
        bs_u32_ptr, b_scale_ptr, x_u32_ptr,
        bscale_s, wb_s, wpb, row_safe_1d, row_safe_2d, g_u32,
        eff_step_bits, zero_b,
        x_base,
        x_base + k_u32_stride,
        x_base + 2 * k_u32_stride,
        x_base + 3 * k_u32_stride,
        x_base + 4 * k_u32_stride,
        x_base + 5 * k_u32_stride,
        x_base + 6 * k_u32_stride,
        x_base + 7 * k_u32_stride,
        z32, q,
        block_size=block_size,
        block_m=block_m,
        single_warp=False,
        unified_bs256=use_unified_bs256,
        ping_pong_bs256=use_unified_bs256,
    )  # fmt: skip


@gluon.jit
def _run_w8a8_gemv_tile(
    x_u32_ptr,
    x_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    row_offsets_ptr,
    bias_ptr,
    out_ptr,
    local_pid_n,
    m,
    n,
    blocks_per_row,
    bitstreams_bytes,
    pid_k,
    b_start,
    b_end,
    has_bias_active,
    block_m: gl.constexpr,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    rows_per_warp: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    has_bias: gl.constexpr,
    is_splitk: gl.constexpr,
    warps_k: gl.constexpr = 1,
    has_rem: gl.constexpr = False,
):
    """Shared SM80+ Gluon ``dp4a`` W8A8 tile accumulate (with optional intra-CTA ``warps_k``)."""
    gl.static_assert((block_size == 64) | (block_size == 128) | (block_size == 256))
    gl.static_assert(block_k == 128)
    gl.static_assert((block_m >= 1) & (block_m <= 8))
    gl.static_assert((warps_k == 1) | (num_warps_cfg == warps_k))

    block_u32: gl.constexpr = block_size // 4
    k_u32: gl.constexpr = 32
    total_rows_cta: gl.constexpr = rows_per_warp * num_warps_cfg
    block_n: gl.constexpr = rows_per_warp if warps_k > 1 else total_rows_cta
    use_unified_bs256: gl.constexpr = (block_size == 256) and (num_warps_cfg > 1)

    b_layout: gl.constexpr = gl.BlockedLayout(
        [rows_per_warp, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0]
    )
    red_layout: gl.constexpr = gl.BlockedLayout([1, 1], [1, k_u32], [num_warps_cfg, 1], [1, 0])
    row_layout: gl.constexpr = gl.SliceLayout(1, b_layout)
    out_layout: gl.constexpr = gl.SliceLayout(0, red_layout) if warps_k > 1 else row_layout
    g_u32 = gl.arange(0, k_u32, layout=gl.SliceLayout(0, b_layout))

    acc0 = gl.zeros([total_rows_cta, k_u32], gl.int32, layout=b_layout)
    acc1 = gl.zeros([total_rows_cta, k_u32], gl.int32, layout=b_layout) if block_m >= 2 else acc0
    acc2 = gl.zeros([total_rows_cta, k_u32], gl.int32, layout=b_layout) if block_m >= 3 else acc0
    acc3 = gl.zeros([total_rows_cta, k_u32], gl.int32, layout=b_layout) if block_m >= 4 else acc0
    acc4 = gl.zeros([total_rows_cta, k_u32], gl.int32, layout=b_layout) if block_m >= 5 else acc0
    acc5 = gl.zeros([total_rows_cta, k_u32], gl.int32, layout=b_layout) if block_m >= 6 else acc0
    acc6 = gl.zeros([total_rows_cta, k_u32], gl.int32, layout=b_layout) if block_m >= 7 else acc0
    acc7 = gl.zeros([total_rows_cta, k_u32], gl.int32, layout=b_layout) if block_m >= 8 else acc0

    flat_id = gl.arange(0, total_rows_cta, layout=row_layout)
    warp_id = flat_id // rows_per_warp
    local_r = flat_id % rows_per_warp if warps_k > 1 else flat_id
    rn = local_pid_n * block_n + local_r
    n_mask = rn < n

    if b_start < b_end:
        rn_safe = gl.minimum(rn, n - 1)
        bs_u32_ptr = bs_ptr.to(gl.pointer_type(gl.uint32))
        row_bscale_base = rn_safe.to(gl.int64) * blocks_per_row
        zero_b = gl.zeros([total_rows_cta, k_u32], gl.uint32, layout=b_layout)
        k_u32_stride = blocks_per_row.to(gl.int64) * block_u32

        eff_step_bits, row_safe_1d, row_safe_2d, row_wb, wpb = gluon_decode_row_bounds(
            row_offsets_ptr,
            rn_safe,
            n_mask,
            blocks_per_row,
            bitstreams_bytes,
            block_size=block_size,
        )

        if warps_k == 1:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = dp4a_w8a8_gemv_accumulate(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32,
                eff_step_bits, zero_b,
                0, k_u32_stride, 2 * k_u32_stride, 3 * k_u32_stride,
                4 * k_u32_stride, 5 * k_u32_stride, 6 * k_u32_stride, 7 * k_u32_stride,
                b_start, b_end,
                block_size=block_size,
                block_m=block_m,
                single_warp=(num_warps_cfg == 1),
                unified_bs256=use_unified_bs256,
                ping_pong_bs256=use_unified_bs256,
            )  # fmt: skip
        else:
            acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7 = _accumulate_w8a8_warps_k(
                acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                bs_u32_ptr, b_scale_ptr, x_u32_ptr,
                row_bscale_base, row_wb, wpb, row_safe_1d, row_safe_2d, g_u32,
                eff_step_bits, zero_b,
                warp_id, b_start, b_end, k_u32_stride,
                block_size=block_size,
                block_m=block_m,
                warps_k=warps_k,
                use_unified_bs256=use_unified_bs256,
                has_rem=has_rem,
            )  # fmt: skip

    out_rn = local_pid_n * block_n + gl.arange(0, block_n, layout=out_layout) if warps_k > 1 else rn
    out_n_mask = out_rn < n
    r_sc = (
        gl.full([block_n], 1.0, gl.float32, layout=out_layout)
        if is_splitk
        else gl.load(r_scale_ptr + out_rn, mask=out_n_mask, other=0.0).to(gl.float32)
    )
    bias_val = (
        gl.load(bias_ptr + out_rn, mask=out_n_mask & has_bias_active, other=0.0).to(gl.float32)
        if (has_bias and not is_splitk)
        else gl.zeros([block_n], gl.float32, layout=out_layout)
    )
    for mi in gl.static_range(block_m):
        acc_i = (
            acc0 if mi == 0 else acc1 if mi == 1 else acc2 if mi == 2 else acc3 if mi == 3 else
            acc4 if mi == 4 else acc5 if mi == 5 else acc6 if mi == 6 else acc7
        )  # fmt: skip
        _store_w8a8_row(
            acc_i, mi, m, n, out_rn, out_n_mask, pid_k, x_scale_ptr, r_sc, bias_val, out_ptr,
            rows_per_warp, warps_k, red_layout, is_splitk, has_bias,
        )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "m",
        "n",
        "blocks_per_row",
        "bitstreams_bytes",
        "split_k",
    ]
)
def trellis_dp4a_w8a8_gemv_kernel(
    x_u32_ptr,
    x_scale_ptr,
    bs_ptr,
    b_scale_ptr,
    r_scale_ptr,
    row_offsets_ptr,
    bias_ptr,
    out_ptr,
    m,
    n,
    blocks_per_row,
    bitstreams_bytes,
    split_k,
    block_m: gl.constexpr,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    rows_per_warp: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    has_bias: gl.constexpr,
    is_splitk: gl.constexpr,
    warps_k: gl.constexpr = 1,
    has_rem: gl.constexpr = False,
):
    """Fused SM80+ Gluon ``dp4a`` W8A8 Split-K / intra-CTA ``warps_k`` GEMV for Trellis v4."""
    pid_n = gl.program_id(0)
    pid_k = gl.program_id(1) if is_splitk else 0
    b_per_split = (blocks_per_row + split_k - 1) // split_k if is_splitk else blocks_per_row
    b_start = pid_k * b_per_split if is_splitk else gl.full((), 0, gl.int32)
    b_end = gl.minimum(b_start + b_per_split, blocks_per_row) if is_splitk else blocks_per_row
    _run_w8a8_gemv_tile(
        x_u32_ptr,
        x_scale_ptr,
        bs_ptr,
        b_scale_ptr,
        r_scale_ptr,
        row_offsets_ptr,
        bias_ptr,
        out_ptr,
        pid_n,
        m,
        n,
        blocks_per_row,
        bitstreams_bytes,
        pid_k,
        b_start,
        b_end,
        True,
        block_m=block_m,
        block_k=block_k,
        block_size=block_size,
        rows_per_warp=rows_per_warp,
        num_warps_cfg=num_warps_cfg,
        has_bias=has_bias,
        is_splitk=is_splitk,
        warps_k=warps_k,
        has_rem=has_rem,
    )


def gemv_has_rem(blocks_per_row: int, split_k: int, warps_k: int) -> bool:
    """Return True when intra-CTA ``warps_k`` splits need the remainder block pass."""
    if warps_k <= 1:
        return False
    if split_k <= 1:
        return blocks_per_row % warps_k != 0
    b_per_split = triton.cdiv(blocks_per_row, split_k)
    return (b_per_split % warps_k != 0) or (blocks_per_row % warps_k != 0)


def launch_w8a8_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    row_scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    block_size: int,
    schedule: NvidiaW8A8GemvSchedule,
) -> bool:
    """Launch SM80+ Gluon ``dp4a`` W8A8 GEMV when aligned; return False to fall back."""
    if (
        input_qdata.data_ptr() % 4 != 0
        or bitstreams.data_ptr() % 4 != 0
        or bitstreams.numel() < 4
        or bitstreams.numel() % 4 != 0
    ):
        return False

    m = input_qdata.shape[0]
    n, blocks_per_row = block_scales.shape
    row_offsets_arg = row_offsets.contiguous()

    is_splitk = schedule.split_k > 1
    has_bias = bias is not None
    has_rem = gemv_has_rem(blocks_per_row, schedule.split_k, schedule.warps_k)
    bias_arg = bias if bias is not None else output
    n_tiles = triton.cdiv(n, schedule.block_n)
    grid: tuple[int, ...] = (n_tiles, schedule.split_k) if is_splitk else (n_tiles,)
    launch_opts = gluon_w8a8_launch_opts(
        schedule.num_warps,
        schedule.maxnreg if (is_splitk or not has_bias) else None,
    )

    with device_context(input_qdata.device):
        partial = (
            torch.empty((schedule.split_k, m, n), device=input_qdata.device, dtype=torch.int32)
            if is_splitk
            else None
        )
        trellis_dp4a_w8a8_gemv_kernel[grid](
            input_qdata.view(-1).view(torch.uint32),
            input_scale.view(-1),
            bitstreams,
            block_scales,
            row_scale.reshape(-1),
            row_offsets_arg,
            bias_arg,
            partial if partial is not None else output,
            m,
            n,
            blocks_per_row,
            bitstreams.numel(),
            schedule.split_k,
            block_m=schedule.block_m,
            block_k=schedule.block_k,
            block_size=block_size,
            rows_per_warp=schedule.rows_per_warp,
            num_warps_cfg=schedule.num_warps,
            has_bias=False if is_splitk else has_bias,
            is_splitk=is_splitk,
            warps_k=schedule.warps_k,
            has_rem=has_rem,
            **launch_opts,
        )
        if partial is not None:
            launch_w8a8_splitk_reduce(
                partial,
                input_scale,
                row_scale,
                bias,
                output,
                m=m,
                n=n,
                split_k=schedule.split_k,
                explicit_bias_fma=True,
            )
    return True


def compile_w8a8_gemv(
    target: GPUTarget,
    *,
    schedule: NvidiaW8A8GemvSchedule,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    has_rem: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ Gluon ``dp4a`` W8A8 GEMV kernel offline."""
    if input_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported SM80+ W8A8 GEMV input dtype: {input_dtype}")
    if bias_dtype is not None and bias_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported Trellis bias dtype: {bias_dtype}")

    is_splitk = schedule.split_k > 1
    has_bias = bias_dtype is not None
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    signature: dict[str, str] = {
        "x_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bs_ptr": "*u8",
        "b_scale_ptr": "*u8",
        "r_scale_ptr": "*fp32",
        "row_offsets_ptr": "*i32",
        "bias_ptr": bias_ty,
        "out_ptr": "*i32" if is_splitk else out_ty,
        "m": "i32",
        "n": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "split_k": "i32",
    }
    constexprs: dict[str, object] = {
        "block_m": schedule.block_m,
        "block_k": schedule.block_k,
        "block_size": block_size,
        "rows_per_warp": schedule.rows_per_warp,
        "num_warps_cfg": schedule.num_warps,
        "has_bias": False if is_splitk else has_bias,
        "is_splitk": is_splitk,
        "warps_k": schedule.warps_k,
        "has_rem": has_rem if schedule.warps_k > 1 else False,
    }
    attrs = {
        (trellis_dp4a_w8a8_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    compile_opts = gluon_w8a8_launch_opts(
        schedule.num_warps,
        schedule.maxnreg if (is_splitk or not has_bias) else None,
    )
    return compile_fn(
        GluonASTSource(
            trellis_dp4a_w8a8_gemv_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        compile_opts,
    )


@gluon.jit
def _select_nvidia_multi_proj(
    pid_n,
    bs0_ptr,
    b_scale0_ptr,
    r_scale0_ptr,
    row_offsets0_ptr,
    bias0_ptr,
    out0_ptr,
    n0,
    bs0_bytes,
    bs1_ptr,
    b_scale1_ptr,
    r_scale1_ptr,
    row_offsets1_ptr,
    bias1_ptr,
    out1_ptr,
    n1,
    bs1_bytes,
    bs2_ptr,
    b_scale2_ptr,
    r_scale2_ptr,
    row_offsets2_ptr,
    bias2_ptr,
    out2_ptr,
    n2,
    bs2_bytes,
    bs3_ptr,
    b_scale3_ptr,
    r_scale3_ptr,
    row_offsets3_ptr,
    bias3_ptr,
    out3_ptr,
    n3,
    bs3_bytes,
    block_n: gl.constexpr,
    num_projs: gl.constexpr,
    bias_mask: gl.constexpr,
):
    """Tile-aligned uniform scalar projection selection for NVIDIA multi-projection GEMV."""
    t0 = (n0 + block_n - 1) // block_n
    t01 = t0 + (n1 + block_n - 1) // block_n
    t012 = t01 + ((n2 + block_n - 1) // block_n if num_projs >= 3 else 0)
    if num_projs >= 4 and pid_n >= t012:
        return (
            pid_n - t012,
            bs3_ptr,
            b_scale3_ptr,
            r_scale3_ptr,
            row_offsets3_ptr,
            bias3_ptr,
            out3_ptr,
            n3,
            bs3_bytes,
            (bias_mask & 8) != 0,
        )
    if num_projs >= 3 and pid_n >= t01:
        return (
            pid_n - t01,
            bs2_ptr,
            b_scale2_ptr,
            r_scale2_ptr,
            row_offsets2_ptr,
            bias2_ptr,
            out2_ptr,
            n2,
            bs2_bytes,
            (bias_mask & 4) != 0,
        )
    if pid_n >= t0:
        return (
            pid_n - t0,
            bs1_ptr,
            b_scale1_ptr,
            r_scale1_ptr,
            row_offsets1_ptr,
            bias1_ptr,
            out1_ptr,
            n1,
            bs1_bytes,
            (bias_mask & 2) != 0,
        )
    return (
        pid_n,
        bs0_ptr,
        b_scale0_ptr,
        r_scale0_ptr,
        row_offsets0_ptr,
        bias0_ptr,
        out0_ptr,
        n0,
        bs0_bytes,
        (bias_mask & 1) != 0,
    )


@gluon.jit(
    do_not_specialize=[
        "m",
        "n0",
        "bs0_bytes",
        "n1",
        "bs1_bytes",
        "n2",
        "bs2_bytes",
        "n3",
        "bs3_bytes",
        "blocks_per_row",
    ]
)
def trellis_dp4a_w8a8_multi_gemv_kernel(
    x_u32_ptr,
    x_scale_ptr,
    bs0_ptr,
    b_scale0_ptr,
    r_scale0_ptr,
    row_offsets0_ptr,
    bias0_ptr,
    out0_ptr,
    n0,
    bs0_bytes,
    bs1_ptr,
    b_scale1_ptr,
    r_scale1_ptr,
    row_offsets1_ptr,
    bias1_ptr,
    out1_ptr,
    n1,
    bs1_bytes,
    bs2_ptr,
    b_scale2_ptr,
    r_scale2_ptr,
    row_offsets2_ptr,
    bias2_ptr,
    out2_ptr,
    n2,
    bs2_bytes,
    bs3_ptr,
    b_scale3_ptr,
    r_scale3_ptr,
    row_offsets3_ptr,
    bias3_ptr,
    out3_ptr,
    n3,
    bs3_bytes,
    m,
    blocks_per_row,
    num_projs: gl.constexpr,
    block_m: gl.constexpr,
    block_k: gl.constexpr,
    block_size: gl.constexpr,
    rows_per_warp: gl.constexpr,
    num_warps_cfg: gl.constexpr,
    bias_mask: gl.constexpr,
    warps_k: gl.constexpr = 1,
    has_rem: gl.constexpr = False,
):
    """Fused SM80+ Gluon ``dp4a`` W8A8 GEMV across 2..4 sibling Trellis weights."""
    gl.static_assert((num_projs >= 2) & (num_projs <= 4))
    gl.static_assert((warps_k == 1) | (num_warps_cfg == warps_k))
    block_n: gl.constexpr = rows_per_warp if warps_k > 1 else rows_per_warp * num_warps_cfg

    (
        local_pid_n,
        bs_ptr,
        b_scale_ptr,
        r_scale_ptr,
        row_offsets_ptr,
        bias_ptr,
        out_ptr,
        n,
        bitstreams_bytes,
        has_bias_p,
    ) = _select_nvidia_multi_proj(
        gl.program_id(0),
        bs0_ptr,
        b_scale0_ptr,
        r_scale0_ptr,
        row_offsets0_ptr,
        bias0_ptr,
        out0_ptr,
        n0,
        bs0_bytes,
        bs1_ptr,
        b_scale1_ptr,
        r_scale1_ptr,
        row_offsets1_ptr,
        bias1_ptr,
        out1_ptr,
        n1,
        bs1_bytes,
        bs2_ptr,
        b_scale2_ptr,
        r_scale2_ptr,
        row_offsets2_ptr,
        bias2_ptr,
        out2_ptr,
        n2,
        bs2_bytes,
        bs3_ptr,
        b_scale3_ptr,
        r_scale3_ptr,
        row_offsets3_ptr,
        bias3_ptr,
        out3_ptr,
        n3,
        bs3_bytes,
        block_n=block_n,
        num_projs=num_projs,
        bias_mask=bias_mask,
    )
    _run_w8a8_gemv_tile(
        x_u32_ptr,
        x_scale_ptr,
        bs_ptr,
        b_scale_ptr,
        r_scale_ptr,
        row_offsets_ptr,
        bias_ptr,
        out_ptr,
        local_pid_n,
        m,
        n,
        blocks_per_row,
        bitstreams_bytes,
        0,
        gl.full((), 0, gl.int32),
        blocks_per_row,
        has_bias_p,
        block_m=block_m,
        block_k=block_k,
        block_size=block_size,
        rows_per_warp=rows_per_warp,
        num_warps_cfg=num_warps_cfg,
        has_bias=(bias_mask != 0),
        is_splitk=False,
        warps_k=warps_k,
        has_rem=has_rem,
    )


def _multi_gemv_maxnreg(
    schedule: NvidiaW8A8GemvSchedule,
    block_size: int,
    bias_mask: int,
) -> int | None:
    """Resolve ``maxnreg`` for multi-projection GEMV without spurious SM120 spills."""
    # On SM120 at block_size=128, M=1, ptxas-blackwell naturally uses 79-80 regs with
    # 0 spills when uncapped, whereas maxnreg=80 triggers a spurious 4-byte spill.
    if bias_mask != 0 or (block_size == 128 and schedule.block_m == 1):
        return None
    return schedule.maxnreg


def launch_w8a8_multi_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    slots: TrellisMultiGemvSlots,
    *,
    schedule: NvidiaW8A8GemvSchedule,
) -> bool:
    """Launch SM80+ Gluon ``dp4a`` W8A8 GEMV across 2..4 aligned siblings."""
    if (
        schedule.split_k != 1
        or input_qdata.data_ptr() % 4 != 0
        or any(
            bs.data_ptr() % 4 != 0 or bs.numel() < 4 for bs in slots.bitstreams[: slots.num_projs]
        )
    ):
        return False

    has_rem = gemv_has_rem(slots.blocks_per_row, 1, schedule.warps_k)
    total_tiles = sum(triton.cdiv(n, schedule.block_n) for n in slots.ns[: slots.num_projs])
    launch_opts = gluon_w8a8_launch_opts(
        schedule.num_warps,
        _multi_gemv_maxnreg(schedule, slots.block_size, slots.bias_mask),
    )
    proj_args = [
        arg
        for i in range(MAX_MULTI_GEMV_PROJS)
        for arg in (
            slots.bitstreams[i],
            slots.block_scales[i],
            slots.scales[i],
            slots.row_offsets[i],
            slots.biases[i],
            slots.outputs[i],
            slots.ns[i],
            slots.bs_bytes[i],
        )
    ]
    with device_context(input_qdata.device):
        trellis_dp4a_w8a8_multi_gemv_kernel[(total_tiles,)](
            input_qdata.view(-1).view(torch.uint32),
            input_scale.view(-1),
            *proj_args,
            slots.m,
            slots.blocks_per_row,
            num_projs=slots.num_projs,
            block_m=schedule.block_m,
            block_k=schedule.block_k,
            block_size=slots.block_size,
            rows_per_warp=schedule.rows_per_warp,
            num_warps_cfg=schedule.num_warps,
            bias_mask=slots.bias_mask,
            warps_k=schedule.warps_k,
            has_rem=has_rem,
            **launch_opts,
        )
    return True


def compile_w8a8_multi_gemv(
    target: GPUTarget,
    *,
    num_projs: int,
    schedule: NvidiaW8A8GemvSchedule,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    has_rem: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the SM80+ multi-projection Gluon ``dp4a`` W8A8 GEMV kernel offline."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    bias_mask = ((1 << num_projs) - 1) if bias_dtype is not None else 0
    signature: dict[str, str] = {"x_u32_ptr": "*u32", "x_scale_ptr": "*fp32"}
    for i in range(4):
        signature.update(
            {
                f"bs{i}_ptr": "*u8",
                f"b_scale{i}_ptr": "*u8",
                f"r_scale{i}_ptr": "*fp32",
                f"row_offsets{i}_ptr": "*i32",
                f"bias{i}_ptr": bias_ty,
                f"out{i}_ptr": out_ty,
                f"n{i}": "i32",
                f"bs{i}_bytes": "i64",
            }
        )
    signature.update({"m": "i32", "blocks_per_row": "i32"})
    constexprs: dict[str, object] = {
        "num_projs": num_projs,
        "block_m": schedule.block_m,
        "block_k": schedule.block_k,
        "block_size": block_size,
        "rows_per_warp": schedule.rows_per_warp,
        "num_warps_cfg": schedule.num_warps,
        "bias_mask": bias_mask,
        "warps_k": schedule.warps_k,
        "has_rem": has_rem if schedule.warps_k > 1 else False,
    }
    attrs = {
        (trellis_dp4a_w8a8_multi_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    compile_opts = gluon_w8a8_launch_opts(
        schedule.num_warps,
        _multi_gemv_maxnreg(schedule, block_size, bias_mask),
    )
    return compile_fn(
        GluonASTSource(
            trellis_dp4a_w8a8_multi_gemv_kernel,
            signature,
            attrs=attrs,
            constexprs=constexprs,
        ),
        target,
        compile_opts,
    )


__all__ = [
    "compile_w8a8_gemv",
    "compile_w8a8_multi_gemv",
    "gemv_has_rem",
    "launch_w8a8_gemv",
    "launch_w8a8_multi_gemv",
    "trellis_dp4a_w8a8_gemv_kernel",
    "trellis_dp4a_w8a8_multi_gemv_kernel",
]
