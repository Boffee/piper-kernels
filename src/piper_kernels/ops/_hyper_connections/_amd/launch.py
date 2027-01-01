"""Thin mechanical AMD RDNA4 HIP ``M=1`` ConvRot INT8 kernel launcher."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import triton

from piper_kernels._triton._amd.grid import dodge_rdna4_wave_cliff
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context

from ..contracts import HcPrepareInt8M1Operands
from .kernels import hc_down_int8_m1_amd_kernel, hc_up_mix_int8_m1_amd_kernel

INT8_M1_ALIGN_BYTES = 8


@dataclass(frozen=True, slots=True)
class AmdInt8M1Launch:
    """Resolved AMD RDNA4 2-kernel ``M=1`` ConvRot INT8 ``v_dot4`` launch parameters."""

    down_block_n: int
    down_block_k: int
    down_num_warps: int
    down_num_stages: int
    up_block_h: int
    up_block_r_u32: int
    up_num_warps: int
    up_num_stages: int
    num_wgps: int = 0


def launch_int8_m1(
    operands: HcPrepareInt8M1Operands,
    *,
    spec: AmdInt8M1Launch,
) -> None:
    """Allocate AMD ``M=1`` INT8 bottleneck buffer and launch the 2-kernel ``v_dot4`` pipeline."""
    device = operands.x_flat.device
    h_act = torch.empty((operands.rank,), dtype=torch.float32, device=device)
    down_q_i64 = operands.down_qdata.view(torch.int64)
    up_q_i64 = operands.up_qdata.view(torch.int64)
    inj_q_i64 = (
        operands.inject_qdata.view(torch.int64) if operands.inject_qdata is not None else down_q_i64
    )
    inj_s = operands.inject_scale if operands.inject_scale is not None else operands.down_scale
    block_g = triton.next_power_of_2(operands.num_streams)
    hip_opts = lds_only_fence_options(True)
    down_grid_x = dodge_rdna4_wave_cliff(
        triton.cdiv(operands.n_down, spec.down_block_n), spec.down_num_warps, num_wgps=spec.num_wgps
    )
    up_grid_x = dodge_rdna4_wave_cliff(
        triton.cdiv(operands.hidden_dim, spec.up_block_h), spec.up_num_warps, num_wgps=spec.num_wgps
    )

    with device_context(device):
        hc_down_int8_m1_amd_kernel[(down_grid_x,)](
            operands.x_flat,
            down_q_i64,
            operands.down_scale,
            operands.down_act_scale,
            operands.inject_unquantized_weight
            if operands.inject_unquantized_weight is not None
            else operands.x_flat,
            inj_q_i64,
            inj_s,
            h_act,
            operands.down_bias if operands.down_bias is not None else operands.x_flat,
            operands.inject_bias if operands.inject_bias is not None else operands.x_flat,
            operands.inj_out,
            operands.flat_dim,
            operands.rank,
            operands.n_down,
            operands.sw_inj_row,
            operands.down_proj_scale,
            inject_mode=operands.inject_mode,
            has_static_scale=operands.down_has_static_scale,
            use_silu=operands.use_silu,
            has_down_bias=operands.down_bias is not None,
            has_inj_bias=operands.inject_bias is not None,
            group_size=operands.down_group_size,
            inv_sqrt_g=1.0 / math.sqrt(operands.down_group_size),
            block_n=spec.down_block_n,
            block_k=spec.down_block_k,
            num_warps=spec.down_num_warps,
            num_stages=spec.down_num_stages,
            **hip_opts,
        )
        hc_up_mix_int8_m1_amd_kernel[(up_grid_x,)](
            h_act,
            operands.up_act_scale,
            up_q_i64,
            operands.up_scale,
            operands.up_bias if operands.up_bias is not None else operands.x_flat,
            operands.x_flat,
            operands.branch_in,
            operands.rank,
            operands.hidden_dim,
            num_streams=operands.num_streams,
            block_g=block_g,
            has_ub=operands.up_bias is not None,
            has_static_scale=operands.up_has_static_scale,
            group_size=operands.up_group_size,
            inv_sqrt_g=1.0 / math.sqrt(operands.up_group_size),
            block_r=spec.up_block_r_u32 * 4,
            block_h=spec.up_block_h,
            num_warps=spec.up_num_warps,
            num_stages=spec.up_num_stages,
            **hip_opts,
        )


__all__ = [
    "INT8_M1_ALIGN_BYTES",
    "AmdInt8M1Launch",
    "launch_int8_m1",
]
