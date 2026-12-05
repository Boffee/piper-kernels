"""RDNA4 Gluon wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` W8A8 Linear GEMV."""

# Gluon JIT kernels and constexpr signatures are not fully modeled by static type checkers.
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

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
from piper_kernels.weights.trellis._amd.gemv_int8 import (
    gluon_int8_dot4_gemv_accumulate_k_blocks,
)

from .._policy import MAX_MULTI_GEMV_PROJS, GluonW8A8Launch, TrellisMultiGemvSlots
from .._splitk_reduce import launch_w8a8_splitk_reduce
from .policy import Rdna4Int8GemvSchedule

_GFX1201_WAVE_GRID_PERIOD = 2048
_GFX1201_WAVE_GRID_CLIFF_LO = 2033
_GFX1201_WAVE_GRID_PAD_OFFSET = 256
_GFX1201_WIDE_M_MAX_PAD_N = 4352


def _resolve_int8_gemv_grid_n(
    out_features: int,
    *,
    block_m: int,
    num_warps: int,
    is_splitk: bool,
) -> int:
    """Pad wave32 ``grid_x`` past gfx1201's 2048-CTA occupancy-multiple stall windows.

    Extra CTAs exit immediately on ``pid_n >= out_features``. For ``block_m > 4``
    (higher VGPR count), only pad up through the 2048/4096 cliffs so large
    ``N`` shapes like 14336 keep balanced multi-wave scheduling.
    """
    if (
        num_warps != 1
        or is_splitk
        or out_features < _GFX1201_WAVE_GRID_CLIFF_LO
        or (block_m > 4 and out_features > _GFX1201_WIDE_M_MAX_PAD_N)
    ):
        return out_features
    cliff_lead = _GFX1201_WAVE_GRID_PERIOD - _GFX1201_WAVE_GRID_CLIFF_LO
    shifted = out_features + cliff_lead
    if shifted % _GFX1201_WAVE_GRID_PERIOD < cliff_lead + _GFX1201_WAVE_GRID_PAD_OFFSET:
        return (
            shifted // _GFX1201_WAVE_GRID_PERIOD
        ) * _GFX1201_WAVE_GRID_PERIOD + _GFX1201_WAVE_GRID_PAD_OFFSET
    return out_features


@gluon.jit
def _store_int8_row(
    acc,
    x_scale_ptr,
    out_ptr,
    rscale,
    bias_val,
    row_m,
    rows,
    out_features,
    col_n,
    pid_k,
    is_splitk: gl.constexpr,
):
    """Finalize one linear output scalar for ``(row_m, col_n)`` or store Split-K INT32 partial."""
    total_i32 = gl.sum(acc, axis=0)
    m_in = row_m < rows
    if is_splitk:
        off = (pid_k.to(gl.int64) * rows.to(gl.int64) + row_m.to(gl.int64)) * out_features + col_n
        gl.store(out_ptr + off, total_i32, mask=m_in)
    else:
        xs = gl.load(x_scale_ptr + row_m, mask=m_in, other=0.0)
        val = (total_i32.to(gl.float32) * xs) * rscale + bias_val
        off = row_m.to(gl.int64) * out_features + col_n
        gl.store(out_ptr + off, val.to(out_ptr.dtype.element_ty), mask=m_in)


@gluon.jit
def _run_int8_gemv_row(
    xq_u32_ptr,
    x_scale_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    rscale_ptr,
    bias_ptr,
    row_offsets_ptr,
    out_ptr,
    local_n,
    out_features,
    pid_m,
    pid_k,
    rows,
    blocks_per_row,
    split_k,
    has_bias_active,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    is_splitk: gl.constexpr,
    has_bias: gl.constexpr,
    unroll_k: gl.constexpr,
    fast_bpr2: gl.constexpr,
):
    """Shared RDNA4 wave32 row decode, ``v_dot4_i32_i8`` K-loop, and epilogue store."""
    bpr64 = blocks_per_row.to(gl.int64)
    row0_blk = local_n.to(gl.int64) * bpr64
    num_steps: gl.constexpr = block_size // 2

    base_off = gl.load(row_offsets_ptr).to(gl.int64)
    row_off = gl.load(row_offsets_ptr + local_n).to(gl.int64)
    row_next = gl.load(row_offsets_ptr + local_n + 1).to(gl.int64)
    rel_off = row_off - base_off
    width_bytes = (row_next - row_off).to(gl.int32)
    row0_base = gl.maximum(rel_off, 0) * bpr64
    eff_code_bits = gl.minimum(gl.maximum(width_bytes, 0) * 8, num_steps * 12)
    eff_sb = eff_code_bits // num_steps
    ne0 = (rel_off >= 0) & (width_bytes > 0)

    m0 = pid_m * block_m
    m0_safe = gl.minimum(m0, rows - 1).to(gl.int64)
    m1_safe = gl.minimum(m0 + 1, rows - 1).to(gl.int64) if block_m >= 2 else m0_safe
    m2_safe = gl.minimum(m0 + 2, rows - 1).to(gl.int64) if block_m >= 3 else m0_safe
    m3_safe = gl.minimum(m0 + 3, rows - 1).to(gl.int64) if block_m >= 4 else m0_safe
    m4_safe = gl.minimum(m0 + 4, rows - 1).to(gl.int64) if block_m >= 5 else m0_safe
    m5_safe = gl.minimum(m0 + 5, rows - 1).to(gl.int64) if block_m >= 6 else m0_safe
    m6_safe = gl.minimum(m0 + 6, rows - 1).to(gl.int64) if block_m >= 7 else m0_safe
    m7_safe = gl.minimum(m0 + 7, rows - 1).to(gl.int64) if block_m >= 8 else m0_safe

    a0_0, a0_1, a0_2, a0_3, a0_4, a0_5, a0_6, a0_7 = gluon_int8_dot4_gemv_accumulate_k_blocks(
        xq_u32_ptr,
        bs_u8_ptr,
        bscale_u8_ptr,
        row0_blk,
        row0_base,
        width_bytes,
        eff_sb,
        ne0,
        m0_safe,
        m1_safe,
        m2_safe,
        m3_safe,
        m4_safe,
        m5_safe,
        m6_safe,
        m7_safe,
        pid_k,
        blocks_per_row,
        split_k,
        block_size=block_size,
        block_m=block_m,
        is_splitk=is_splitk,
        unroll_k=unroll_k,
        fast_bpr2=fast_bpr2,
    )

    rs0 = gl.load(rscale_ptr + local_n) if not is_splitk else 0.0
    if has_bias and not is_splitk:
        bi0 = gl.load(bias_ptr + local_n, mask=has_bias_active, other=0.0).to(gl.float32)
    else:
        bi0 = 0.0
    for mi in gl.static_range(block_m):
        acc0 = (
            a0_0 if mi == 0 else a0_1 if mi == 1 else a0_2 if mi == 2 else a0_3 if mi == 3 else
            a0_4 if mi == 4 else a0_5 if mi == 5 else a0_6 if mi == 6 else a0_7
        )  # fmt: skip
        _store_int8_row(
            acc0, x_scale_ptr, out_ptr, rs0, bi0, m0 + mi, rows, out_features, local_n, pid_k,
            is_splitk,
        )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "rows",
        "out_features",
        "blocks_per_row",
        "split_k",
    ]
)
def trellis_int8_dot4_gemv_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bs_u8_ptr,
    bscale_u8_ptr,
    rscale_ptr,
    bias_ptr,
    row_offsets_ptr,
    out_ptr,
    rows,
    out_features,
    blocks_per_row,
    split_k,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    is_splitk: gl.constexpr,
    has_bias: gl.constexpr,
    unroll_k: gl.constexpr,
    fast_bpr2: gl.constexpr = False,
):
    """Fused RDNA4 wave32 ``ds_bpermute_b32`` + ``v_dot4_i32_i8`` Split-K W8A8 Linear GEMV."""
    gl.static_assert((block_m >= 1) & (block_m <= 8))

    pid_n = gl.program_id(0)
    if pid_n >= out_features:
        return
    pid_m = gl.program_id(1)
    pid_k = gl.program_id(2) if is_splitk else gl.full((), 0, gl.int32)
    _run_int8_gemv_row(
        xq_u32_ptr,
        x_scale_ptr,
        bs_u8_ptr,
        bscale_u8_ptr,
        rscale_ptr,
        bias_ptr,
        row_offsets_ptr,
        out_ptr,
        pid_n,
        out_features,
        pid_m,
        pid_k,
        rows,
        blocks_per_row,
        split_k,
        True,
        block_size=block_size,
        block_m=block_m,
        is_splitk=is_splitk,
        has_bias=has_bias,
        unroll_k=unroll_k,
        fast_bpr2=fast_bpr2,
    )


def launch_w8a8_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    bias: torch.Tensor | None,
    output: torch.Tensor,
    *,
    launch: GluonW8A8Launch,
    schedule: Rdna4Int8GemvSchedule,
) -> bool:
    """Launch RDNA4 Gluon INT8 ``v_dot4_i32_i8`` W8A8 GEMV when aligned; else return False."""
    x_align = 8 if launch.block_size == 256 else 4
    if (
        bitstreams.data_ptr() % 4 != 0
        or input_qdata.data_ptr() % x_align != 0
        or bitstreams.numel() < 4
        or bitstreams.numel() % 4 != 0
    ):
        return False

    is_splitk = schedule.split_k > 1
    row_scale = scale.reshape(-1)
    grid_n = _resolve_int8_gemv_grid_n(
        launch.n,
        block_m=schedule.block_m,
        num_warps=schedule.num_warps,
        is_splitk=is_splitk,
    )
    fast_bpr2 = (not is_splitk) and (schedule.block_m == 1) and (launch.blocks_per_row == 2)
    grid = (
        grid_n,
        triton.cdiv(launch.m, schedule.block_m),
        schedule.split_k,
    )
    with device_context(input_qdata.device):
        if is_splitk:
            partial = torch.empty(
                (schedule.split_k, launch.m, launch.n),
                device=input_qdata.device,
                dtype=torch.int32,
            )
            kernel_out = partial
            kernel_bias = None
        else:
            partial = None
            kernel_out = output
            kernel_bias = bias

        trellis_int8_dot4_gemv_kernel[grid](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            bitstreams.view(-1),
            block_scales,
            row_scale,
            kernel_bias,
            row_offsets,
            kernel_out,
            launch.m,
            launch.n,
            launch.blocks_per_row,
            schedule.split_k,
            block_size=launch.block_size,
            block_m=schedule.block_m,
            is_splitk=is_splitk,
            has_bias=(not is_splitk) and launch.has_bias,
            unroll_k=schedule.unroll_k,
            fast_bpr2=fast_bpr2,
            num_warps=schedule.num_warps,
        )
        if partial is not None:
            launch_w8a8_splitk_reduce(
                partial,
                input_scale,
                row_scale,
                bias,
                output,
                m=launch.m,
                n=launch.n,
                split_k=schedule.split_k,
                explicit_bias_fma=False,
            )
    return True


def compile_int8_gemv(
    target: GPUTarget,
    *,
    schedule: Rdna4Int8GemvSchedule,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    fast_bpr2: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 Gluon INT8 ``v_dot4_i32_i8`` W8A8 GEMV kernel offline for ``target``."""
    if input_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported RDNA4 INT8 GEMV input dtype: {input_dtype}")
    if bias_dtype is not None and bias_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported RDNA4 INT8 GEMV bias dtype: {bias_dtype}")

    is_splitk = schedule.split_k > 1
    out_ty = "*i32" if is_splitk else TRITON_FLOAT_POINTER_TYPES[input_dtype]
    has_bias = (not is_splitk) and (bias_dtype is not None)

    signature: dict[str, str] = {
        "xq_u32_ptr": "*u32",
        "x_scale_ptr": "*fp32",
        "bs_u8_ptr": "*u8",
        "bscale_u8_ptr": "*u8",
        "rscale_ptr": "*fp32",
        **({"bias_ptr": TRITON_FLOAT_POINTER_TYPES[bias_dtype]} if has_bias and bias_dtype else {}),
        "row_offsets_ptr": "*i32",
        "out_ptr": out_ty,
        "rows": "i32",
        "out_features": "i32",
        "blocks_per_row": "i32",
        "split_k": "i32",
    }
    constexprs: dict[str, object] = {
        **({} if has_bias else {"bias_ptr": None}),
        "block_size": block_size,
        "block_m": schedule.block_m,
        "is_splitk": is_splitk,
        "has_bias": has_bias,
        "unroll_k": schedule.unroll_k,
        "fast_bpr2": (not is_splitk) and (schedule.block_m == 1) and fast_bpr2,
    }
    attrs = {
        (trellis_int8_dot4_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    return compile_fn(
        GluonASTSource(
            trellis_int8_dot4_gemv_kernel,
            signature,
            constexprs=constexprs,
            attrs=attrs,
        ),
        target,
        {"num_warps": schedule.num_warps},
    )


@gluon.jit
def _select_amd_multi_proj(
    pid_n,
    bs0_ptr,
    bscale0_ptr,
    rscale0_ptr,
    bias0_ptr,
    roff0_ptr,
    out0_ptr,
    n0,
    bs1_ptr,
    bscale1_ptr,
    rscale1_ptr,
    bias1_ptr,
    roff1_ptr,
    out1_ptr,
    n1,
    bs2_ptr,
    bscale2_ptr,
    rscale2_ptr,
    bias2_ptr,
    roff2_ptr,
    out2_ptr,
    n2,
    bs3_ptr,
    bscale3_ptr,
    rscale3_ptr,
    bias3_ptr,
    roff3_ptr,
    out3_ptr,
    n3,
    num_projs: gl.constexpr,
    bias_mask: gl.constexpr,
):
    """Uniform scalar SGPR projection pointer selection for RDNA4 multi-projection GEMV."""
    c01 = n0 + n1
    c012 = c01 + n2
    if num_projs >= 4 and pid_n >= c012:
        return (
            pid_n - c012,
            n3,
            bs3_ptr,
            bscale3_ptr,
            rscale3_ptr,
            bias3_ptr,
            roff3_ptr,
            out3_ptr,
            (bias_mask & 8) != 0,
        )
    if num_projs >= 3 and pid_n >= c01:
        return (
            pid_n - c01,
            n2,
            bs2_ptr,
            bscale2_ptr,
            rscale2_ptr,
            bias2_ptr,
            roff2_ptr,
            out2_ptr,
            (bias_mask & 4) != 0,
        )
    if pid_n >= n0:
        return (
            pid_n - n0,
            n1,
            bs1_ptr,
            bscale1_ptr,
            rscale1_ptr,
            bias1_ptr,
            roff1_ptr,
            out1_ptr,
            (bias_mask & 2) != 0,
        )
    return (
        pid_n,
        n0,
        bs0_ptr,
        bscale0_ptr,
        rscale0_ptr,
        bias0_ptr,
        roff0_ptr,
        out0_ptr,
        (bias_mask & 1) != 0,
    )


@gluon.jit(
    do_not_specialize=[
        "rows",
        "n0",
        "n1",
        "n2",
        "n3",
        "blocks_per_row",
    ]
)
def trellis_int8_dot4_multi_gemv_kernel(
    xq_u32_ptr,
    x_scale_ptr,
    bs0_ptr,
    bscale0_ptr,
    rscale0_ptr,
    bias0_ptr,
    roff0_ptr,
    out0_ptr,
    n0,
    bs1_ptr,
    bscale1_ptr,
    rscale1_ptr,
    bias1_ptr,
    roff1_ptr,
    out1_ptr,
    n1,
    bs2_ptr,
    bscale2_ptr,
    rscale2_ptr,
    bias2_ptr,
    roff2_ptr,
    out2_ptr,
    n2,
    bs3_ptr,
    bscale3_ptr,
    rscale3_ptr,
    bias3_ptr,
    roff3_ptr,
    out3_ptr,
    n3,
    rows,
    blocks_per_row,
    num_projs: gl.constexpr,
    block_size: gl.constexpr,
    block_m: gl.constexpr,
    bias_mask: gl.constexpr,
    unroll_k: gl.constexpr,
    fast_bpr2: gl.constexpr = False,
):
    """Fused RDNA4 wave32 ``v_dot4_i32_i8`` GEMV across 2..4 sibling Trellis weights."""
    gl.static_assert((block_m >= 1) & (block_m <= 8))
    gl.static_assert((num_projs >= 2) & (num_projs <= 4))

    pid_n = gl.program_id(0)
    total_n = n0 + n1 + (n2 if num_projs >= 3 else 0) + (n3 if num_projs >= 4 else 0)
    if pid_n >= total_n:
        return
    pid_m = gl.program_id(1)
    (
        local_n,
        out_n,
        bs_ptr,
        bscale_ptr,
        rscale_ptr,
        bias_ptr,
        roff_ptr,
        out_ptr,
        has_bias_p,
    ) = _select_amd_multi_proj(
        pid_n,
        bs0_ptr,
        bscale0_ptr,
        rscale0_ptr,
        bias0_ptr,
        roff0_ptr,
        out0_ptr,
        n0,
        bs1_ptr,
        bscale1_ptr,
        rscale1_ptr,
        bias1_ptr,
        roff1_ptr,
        out1_ptr,
        n1,
        bs2_ptr,
        bscale2_ptr,
        rscale2_ptr,
        bias2_ptr,
        roff2_ptr,
        out2_ptr,
        n2,
        bs3_ptr,
        bscale3_ptr,
        rscale3_ptr,
        bias3_ptr,
        roff3_ptr,
        out3_ptr,
        n3,
        num_projs=num_projs,
        bias_mask=bias_mask,
    )

    _run_int8_gemv_row(
        xq_u32_ptr,
        x_scale_ptr,
        bs_ptr,
        bscale_ptr,
        rscale_ptr,
        bias_ptr,
        roff_ptr,
        out_ptr,
        local_n,
        out_n,
        pid_m,
        gl.full((), 0, gl.int32),
        rows,
        blocks_per_row,
        1,
        has_bias_p,
        block_size=block_size,
        block_m=block_m,
        is_splitk=False,
        has_bias=(bias_mask != 0),
        unroll_k=unroll_k,
        fast_bpr2=fast_bpr2,
    )


def launch_w8a8_multi_gemv(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    slots: TrellisMultiGemvSlots,
    *,
    schedule: Rdna4Int8GemvSchedule,
) -> bool:
    """Launch fused RDNA4 multi-projection W8A8 GEMV across 2..4 aligned siblings."""
    x_align = 8 if slots.block_size == 256 else 4
    if (
        schedule.split_k != 1
        or input_qdata.data_ptr() % x_align != 0
        or any(
            bs.data_ptr() % 4 != 0 or bs.numel() < 4 for bs in slots.bitstreams[: slots.num_projs]
        )
    ):
        return False

    grid_n = _resolve_int8_gemv_grid_n(
        slots.total_n,
        block_m=schedule.block_m,
        num_warps=schedule.num_warps,
        is_splitk=False,
    )
    fast_bpr2 = (schedule.block_m == 1) and (slots.blocks_per_row == 2)
    grid = (grid_n, triton.cdiv(slots.m, schedule.block_m))
    proj_args = [
        arg
        for i in range(MAX_MULTI_GEMV_PROJS)
        for arg in (
            slots.bitstreams[i],
            slots.block_scales[i],
            slots.scales[i],
            slots.biases[i],
            slots.row_offsets[i],
            slots.outputs[i],
            slots.ns[i],
        )
    ]
    with device_context(input_qdata.device):
        trellis_int8_dot4_multi_gemv_kernel[grid](
            input_qdata.view(torch.uint32),
            input_scale.reshape(-1),
            *proj_args,
            slots.m,
            slots.blocks_per_row,
            num_projs=slots.num_projs,
            block_size=slots.block_size,
            block_m=schedule.block_m,
            bias_mask=slots.bias_mask,
            unroll_k=schedule.unroll_k,
            fast_bpr2=fast_bpr2,
            num_warps=schedule.num_warps,
        )
    return True


def compile_int8_multi_gemv(
    target: GPUTarget,
    *,
    num_projs: int,
    schedule: Rdna4Int8GemvSchedule,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    fast_bpr2: bool = False,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the RDNA4 multi-projection W8A8 GEMV kernel offline for ``target``."""
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    bias_mask = ((1 << num_projs) - 1) if bias_dtype is not None else 0
    signature: dict[str, str] = {"xq_u32_ptr": "*u32", "x_scale_ptr": "*fp32"}
    for i in range(4):
        signature.update(
            {
                f"bs{i}_ptr": "*u8",
                f"bscale{i}_ptr": "*u8",
                f"rscale{i}_ptr": "*fp32",
                f"bias{i}_ptr": bias_ty,
                f"roff{i}_ptr": "*i32",
                f"out{i}_ptr": out_ty,
                f"n{i}": "i32",
            }
        )
    signature.update({"rows": "i32", "blocks_per_row": "i32"})
    constexprs: dict[str, object] = {
        "num_projs": num_projs,
        "block_size": block_size,
        "block_m": schedule.block_m,
        "bias_mask": bias_mask,
        "unroll_k": schedule.unroll_k,
        "fast_bpr2": (schedule.block_m == 1) and fast_bpr2,
    }
    attrs = {
        (trellis_int8_dot4_multi_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in signature.items()
        if ty.startswith("*")
    }
    return compile_fn(
        GluonASTSource(
            trellis_int8_dot4_multi_gemv_kernel,
            signature,
            constexprs=constexprs,
            attrs=attrs,
        ),
        target,
        {"num_warps": schedule.num_warps},
    )


__all__ = [
    "compile_int8_gemv",
    "compile_int8_multi_gemv",
    "launch_w8a8_gemv",
    "launch_w8a8_multi_gemv",
    "trellis_int8_dot4_gemv_kernel",
    "trellis_int8_dot4_multi_gemv_kernel",
]
