"""Shared Triton INT8 GEMM, residual GEMM, and Split-K launcher for ConvRot INT8 linear."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

import torch
import triton

from piper_kernels._triton.runtime import acquire_last_cta_counters, device_context

from . import kernels
from .contracts import (
    MAX_INT8_MULTI_GEMV_ROWS,
    GemmOperands,
    LinearExecutionPlan,
    MultiGemmOperands,
    MultiGemmPlan,
    ResidualOperands,
)


def _launch_splitk(
    operands: GemmOperands,
    plan: LinearExecutionPlan,
    *,
    accelerator_backend: Literal["cuda", "hip"],
    compiler_options: Mapping[str, Any] | None,
    accumulator_seed_fn: Callable[[int, int], int] | None,
) -> None:
    """Run single-launch INT32 Split-K accumulation + last-CTA reduction."""
    split_k = plan.gemm_split_k
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    paired = operands.paired
    dev = operands.input_qdata.device
    m_tiles = triton.cdiv(m, plan.gemm_block_m)
    n_tiles = triton.cdiv(n, plan.gemm_block_n) * (2 if paired else 1)
    accumulator_seed = 0
    if accumulator_seed_fn is not None:
        k_tiles = triton.cdiv(k, plan.gemm_block_k)
        split_reduction = min(k, triton.cdiv(k_tiles, split_k) * plan.gemm_block_k)
        accumulator_seed = accumulator_seed_fn(split_reduction, m_tiles * n_tiles * split_k)
    out_cols = n * (2 if paired else 1)
    partial = torch.empty((split_k, m, out_cols), device=dev, dtype=torch.int32)
    done_cnt = acquire_last_cta_counters(dev, m_tiles * n_tiles)
    extra_options = {} if compiler_options is None else dict(compiler_options)
    with device_context(dev):
        kernels.int8_gemm_splitk_kernel[(m_tiles, n_tiles, split_k)](
            operands.input_qdata,
            operands.weight_qdata,
            operands.second_weight,
            partial,
            done_cnt,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            operands.second_scale,
            operands.second_bias if operands.second_bias is not None else operands.output,
            operands.output,
            m,
            n,
            k,
            split_k,
            operands.output.stride(0),
            block_m=plan.gemm_block_m,
            block_n=plan.gemm_block_n,
            block_k=plan.gemm_block_k,
            has_bias=operands.bias is not None,
            paired=paired,
            second_has_bias=operands.second_bias is not None,
            aligned_nk=n % plan.gemm_block_n == 0 and k % plan.gemm_block_k == 0,
            explicit_bias_fma=plan.gemm_explicit_bias_fma,
            accelerator_backend=accelerator_backend,
            accumulator_seed=accumulator_seed,
            **extra_options,
            num_stages=plan.gemm_num_stages,
            num_warps=plan.gemm_num_warps,
        )


def _resolve_gemm_launch(
    m: int,
    n: int,
    k: int,
    plan: LinearExecutionPlan,
    *,
    paired: bool,
    aligned_m: bool | None,
    per_tile_tail: bool | None,
    accumulator_seed_fn: Callable[[int, int], int] | None,
) -> tuple[tuple[int, ...], int, bool, bool, bool]:
    """Compute grid, accumulator seed, and alignment/tail flags for shared INT8 GEMM launches."""
    group_m = plan.gemm_group_m
    specialize_m = plan.gemm_specialize_m
    num_n_tiles = triton.cdiv(n, plan.gemm_block_n) * (2 if paired else 1)
    row_block_count = triton.cdiv(m, plan.gemm_block_m)
    output_tiles = row_block_count * num_n_tiles
    grid = (output_tiles,) if group_m else (row_block_count, num_n_tiles)
    accumulator_seed = 0 if accumulator_seed_fn is None else accumulator_seed_fn(k, output_tiles)
    resolved_aligned_m = (
        (specialize_m and m % plan.gemm_block_m == 0) if aligned_m is None else aligned_m
    )
    aligned_nk = n % plan.gemm_block_n == 0 and k % plan.gemm_block_k == 0
    resolved_per_tile_tail = (
        (bool(group_m) or not specialize_m) if per_tile_tail is None else per_tile_tail
    )
    return grid, accumulator_seed, resolved_aligned_m, aligned_nk, resolved_per_tile_tail


def launch_int8_gemm(
    operands: GemmOperands,
    plan: LinearExecutionPlan,
    *,
    accelerator_backend: Literal["cuda", "hip"],
    aligned_m: bool | None = None,
    per_tile_tail: bool | None = None,
    compiler_options: Mapping[str, Any] | None = None,
    accumulator_seed_fn: Callable[[int, int], int] | None = None,
) -> None:
    """Launch the shared INT8 GEMM (or Split-K when ``plan.gemm_split_k > 1``)."""
    if plan.gemm_split_k > 1:
        _launch_splitk(
            operands,
            plan,
            accelerator_backend=accelerator_backend,
            compiler_options=compiler_options,
            accumulator_seed_fn=accumulator_seed_fn,
        )
        return
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    paired = operands.paired
    grid, accumulator_seed, resolved_aligned_m, aligned_nk, resolved_per_tile_tail = (
        _resolve_gemm_launch(
            m,
            n,
            k,
            plan,
            paired=paired,
            aligned_m=aligned_m,
            per_tile_tail=per_tile_tail,
            accumulator_seed_fn=accumulator_seed_fn,
        )
    )
    kernel = (
        kernels.int8_gemm_kernel if plan.gemm_specialize_m else kernels.int8_dynamic_m_gemm_kernel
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
            aligned_nk=aligned_nk,
            group_m=plan.gemm_group_m,
            explicit_bias_fma=plan.gemm_explicit_bias_fma,
            per_tile_tail=resolved_per_tile_tail,
            accumulator_seed=accumulator_seed,
            **extra_options,
            num_stages=plan.gemm_num_stages,
            num_warps=plan.gemm_num_warps,
        )


def launch_int8_residual_gemm(
    operands: ResidualOperands,
    plan: LinearExecutionPlan,
    *,
    aligned_m: bool | None = None,
    per_tile_tail: bool | None = None,
    compiler_options: Mapping[str, Any] | None = None,
    accumulator_seed_fn: Callable[[int, int], int] | None = None,
) -> None:
    """Launch the shared Triton INT8 fused residual GEMM kernel."""
    m, k = operands.input_qdata.shape
    n = operands.weight_qdata.shape[0]
    grid, accumulator_seed, resolved_aligned_m, aligned_nk, resolved_per_tile_tail = (
        _resolve_gemm_launch(
            m,
            n,
            k,
            plan,
            paired=False,
            aligned_m=aligned_m,
            per_tile_tail=per_tile_tail,
            accumulator_seed_fn=accumulator_seed_fn,
        )
    )
    kernel = (
        kernels.int8_residual_gemm_kernel
        if plan.gemm_specialize_m
        else kernels.int8_dynamic_m_residual_gemm_kernel
    )
    extra_options = {} if compiler_options is None else dict(compiler_options)
    residual_add = operands.residual_add
    gate = residual_add.gate
    reusable = residual_add.reusable
    reusable_gate = None if reusable is None else reusable.gate
    with device_context(operands.input_qdata.device):
        kernel[grid](
            operands.input_qdata,
            operands.weight_qdata,
            operands.output,
            operands.input_scale,
            operands.weight_scale,
            operands.bias if operands.bias is not None else operands.output,
            m,
            n,
            k,
            block_m=plan.gemm_block_m,
            block_n=plan.gemm_block_n,
            block_k=plan.gemm_block_k,
            has_bias=operands.bias is not None,
            aligned_m=resolved_aligned_m,
            aligned_nk=aligned_nk,
            group_m=plan.gemm_group_m,
            explicit_bias_fma=plan.gemm_explicit_bias_fma,
            per_tile_tail=resolved_per_tile_tail,
            residual_base_ptr=residual_add.base.view(-1, n)[operands.row_offset :],
            residual_gate_ptr=gate,
            residual_indices_ptr=residual_add.gate_indices,
            residual_reusable_gate_ptr=reusable_gate,
            residual_row_offset=operands.row_offset,
            residual_gate_row_stride=gate.stride(0),
            residual_gate_rows=gate.shape[0],
            residual_reusable_gate_row_stride=0
            if reusable_gate is None
            else reusable_gate.stride(0),
            residual_reusable_gate_rows=0 if reusable_gate is None else reusable_gate.shape[0],
            residual_has_reusable_update=reusable is not None,
            residual_python_indexing=residual_add.python_indexing,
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
                num_warps=1,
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


__all__ = ["launch_int8_gemm", "launch_int8_residual_gemm", "try_launch_int8_multi"]
