"""Shared Triton INT8 GEMM and Split-K host launcher for ConvRot INT8 linear."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import triton

from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import (
    AcceleratorTarget,
    device_sm_count,
    gfx1201_int8_accumulator_seed,
)
from piper_kernels.ops._linear._splitk import (
    INT8_SPLITK_MAX_ROWS,
    select_int8_split_k,
    splitk_accumulator_seed,
)

from . import kernels
from .contracts import (
    MAX_INT8_MULTI_GEMV_ROWS,
    GemmOperands,
    LinearExecutionPlan,
    MultiGemmOperands,
    MultiGemmPlan,
)


def _try_launch_splitk(
    operands: GemmOperands,
    plan: LinearExecutionPlan,
    *,
    target: AcceleratorTarget | None,
    compiler_options: Mapping[str, Any] | None,
) -> bool:
    """Resolve Split-K and run 2-stage INT32 accumulation + reduction when beneficial."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    if not (0 < m <= INT8_SPLITK_MAX_ROWS and plan.gemm_group_m == 0 and n > 0 and k > 0):
        return False
    paired = operands.paired
    split_k = select_int8_split_k(
        device_sm_count(operands.input_qdata.device),
        rows=m,
        out_features=n,
        in_features=k,
        block_m=plan.gemm_block_m,
        block_n=plan.gemm_block_n,
        block_k=plan.gemm_block_k,
        paired=paired,
        group_m=plan.gemm_group_m,
    )
    if split_k <= 1:
        return False
    accumulator_seed = splitk_accumulator_seed(
        target,
        rows=m,
        out_features=n,
        in_features=k,
        block_m=plan.gemm_block_m,
        block_n=plan.gemm_block_n,
        block_k=plan.gemm_block_k,
        paired=paired,
        split_k=split_k,
    )
    out_cols = n * (2 if paired else 1)
    partial = torch.empty(
        (split_k, m, out_cols), device=operands.input_qdata.device, dtype=torch.int32
    )
    m_tiles = triton.cdiv(m, plan.gemm_block_m)
    n_tiles = triton.cdiv(n, plan.gemm_block_n) * (2 if paired else 1)
    reduce_block_n = kernels.INT8_SPLITK_REDUCE_BLOCK_N
    reduce_tiles = triton.cdiv(n, reduce_block_n) * (2 if paired else 1)
    extra_options = {} if compiler_options is None else dict(compiler_options)
    with device_context(operands.input_qdata.device):
        kernels.int8_gemm_splitk_kernel[(m_tiles, n_tiles, split_k)](
            operands.input_qdata,
            operands.weight_qdata,
            operands.second_weight,
            partial,
            m,
            n,
            k,
            split_k,
            block_m=plan.gemm_block_m,
            block_n=plan.gemm_block_n,
            block_k=plan.gemm_block_k,
            paired=paired,
            aligned_nk=n % plan.gemm_block_n == 0 and k % plan.gemm_block_k == 0,
            accumulator_seed=accumulator_seed,
            **extra_options,
            num_stages=plan.gemm_num_stages,
            num_warps=plan.gemm_num_warps,
        )
        kernels.int8_splitk_reduce_kernel[(reduce_tiles, m)](
            partial,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            operands.second_scale,
            operands.second_bias if operands.second_bias is not None else operands.output,
            operands.output,
            m,
            n,
            split_k,
            operands.output.stride(0),
            block_n=reduce_block_n,
            has_bias=operands.bias is not None,
            paired=paired,
            second_has_bias=operands.second_bias is not None,
            explicit_bias_fma=plan.gemm_explicit_bias_fma,
            num_warps=4,
        )
    return True


def launch_int8_gemm(
    operands: GemmOperands,
    plan: LinearExecutionPlan,
    *,
    aligned_m: bool | None = None,
    per_tile_tail: bool | None = None,
    target: AcceleratorTarget | None = None,
    compiler_options: Mapping[str, Any] | None = None,
) -> None:
    """Launch the shared INT8 arithmetic (or Split-K when beneficial) for a validated plan."""
    if _try_launch_splitk(
        operands,
        plan,
        target=target,
        compiler_options=compiler_options,
    ):
        return
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    paired = operands.paired
    group_m = plan.gemm_group_m
    specialize_m = plan.gemm_specialize_m
    num_n_tiles = triton.cdiv(n, plan.gemm_block_n) * (2 if paired else 1)
    row_block_count = triton.cdiv(m, plan.gemm_block_m)
    output_tiles = row_block_count * num_n_tiles
    grid = (output_tiles,) if group_m else (row_block_count, num_n_tiles)
    kernel = kernels.int8_gemm_kernel if specialize_m else kernels.dynamic_m_int8_gemm_kernel
    accumulator_seed = (
        gfx1201_int8_accumulator_seed(target, k, output_tiles)
        if target is not None and target.is_amd_hip
        else 0
    )
    resolved_aligned_m = (
        (specialize_m and m % plan.gemm_block_m == 0) if aligned_m is None else aligned_m
    )
    resolved_per_tile_tail = (
        (bool(group_m) or not specialize_m) if per_tile_tail is None else per_tile_tail
    )
    extra_options = {} if compiler_options is None else dict(compiler_options)
    with device_context(operands.input_qdata.device):
        kernel[grid](
            operands.input_qdata,
            operands.weight_qdata,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            operands.second_weight,
            operands.second_scale,
            operands.second_bias if operands.second_bias is not None else operands.output,
            m,
            n,
            k,
            operands.output.stride(0),
            block_m=plan.gemm_block_m,
            block_n=plan.gemm_block_n,
            block_k=plan.gemm_block_k,
            has_bias=operands.bias is not None,
            paired=paired,
            second_has_bias=operands.second_bias is not None,
            aligned_m=resolved_aligned_m,
            aligned_nk=n % plan.gemm_block_n == 0 and k % plan.gemm_block_k == 0,
            group_m=group_m,
            explicit_bias_fma=plan.gemm_explicit_bias_fma,
            per_tile_tail=resolved_per_tile_tail,
            accumulator_seed=accumulator_seed,
            **extra_options,
            num_stages=plan.gemm_num_stages,
            num_warps=plan.gemm_num_warps,
        )


def try_launch_int8_multi(operands: MultiGemmOperands, plan: MultiGemmPlan) -> bool:
    """Launch shared Triton INT8 multi-GEMV (M=1..2) or multi-GEMM (M=3..16) for a resolved plan."""
    rows, in_features = operands.input_qdata.shape
    p0, p1, p2, p3 = operands.packed
    ns = operands.ns
    num_projs = operands.num_projs
    bias_mask = operands.bias_mask
    if rows <= MAX_INT8_MULTI_GEMV_ROWS:
        total_n = sum(ns[:num_projs])
        gemv_bk = min(512, max(64, triton.next_power_of_2(in_features)))
        gemv_warps = 2 if (rows == 1 and total_n > 2048) else 1
        opts: dict[str, Any] = (
            {"llvm_fn_attrs": plan.gemv_llvm_fn_attrs} if plan.gemv_llvm_fn_attrs else {}
        )
        with device_context(operands.input_qdata.device):
            kernels.int8_multi_gemv_kernel[(total_n,)](
                operands.input_qdata,
                operands.input_scale,
                *p0,
                *p1,
                *p2,
                *p3,
                in_features,
                num_projs=num_projs,
                block_m=rows,
                block_k=gemv_bk,
                bias_mask=bias_mask,
                explicit_bias_fma=plan.explicit_bias_fma,
                num_warps=gemv_warps,
                **opts,
            )
        return True

    if in_features % 16 != 0:
        return False
    m_tiles = triton.cdiv(rows, plan.block_m)
    total_n_tiles = sum(triton.cdiv(n, plan.block_n) for n in ns[:num_projs])
    aligned_nk = (in_features % plan.block_k == 0) and all(
        n % plan.block_n == 0 for n in ns[:num_projs]
    )
    opts = {"llvm_fn_attrs": plan.gemm_llvm_fn_attrs} if plan.gemm_llvm_fn_attrs else {}
    with device_context(operands.input_qdata.device):
        kernels.int8_multi_gemm_kernel[(m_tiles, total_n_tiles)](
            operands.input_qdata,
            operands.input_scale,
            *p0,
            *p1,
            *p2,
            *p3,
            rows,
            in_features,
            num_projs=num_projs,
            block_m=plan.block_m,
            block_n=plan.block_n,
            block_k=plan.block_k,
            aligned_m=(rows % plan.block_m == 0),
            aligned_nk=aligned_nk,
            bias_mask=bias_mask,
            explicit_bias_fma=plan.explicit_bias_fma,
            accumulator_seed=plan.accumulator_seed,
            num_stages=plan.num_stages,
            num_warps=plan.num_warps,
            **opts,
        )
    return True


__all__ = ["launch_int8_gemm", "try_launch_int8_multi"]
