"""Thin mechanical NVIDIA CUDA ``M=1`` ConvRot INT8 kernel launcher."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import triton

from piper_kernels._triton.runtime import device_context

from ..contracts import HcPrepareInt8M1Operands
from ..kernels import hc_reduce_rot_quant_kernel
from .kernels import hc_down_int8_m1_nvidia_kernel, hc_up_mix_int8_m1_nvidia_kernel

INT8_M1_ALIGN_BYTES = 4


@dataclass(frozen=True, slots=True)
class NvidiaInt8M1Launch:
    """Resolved NVIDIA 3-kernel ``M=1`` ConvRot INT8 ``dp4a`` launch parameters."""

    active_split_k: int
    reduce_split_k: int
    down_block_n: int
    down_block_k: int
    down_num_warps: int
    down_num_stages: int
    down_one_shot: bool
    reduce_block_r: int
    reduce_num_warps: int
    reduce_num_stages: int
    up_block_h: int
    up_block_r_u32: int
    up_num_warps: int
    up_num_stages: int
    use_pdl: bool


def launch_int8_m1(
    operands: HcPrepareInt8M1Operands,
    *,
    spec: NvidiaInt8M1Launch,
) -> None:
    """Allocate NVIDIA ``M=1`` INT8 scratchpads and launch the 3-kernel ``dp4a`` pipeline."""
    device = operands.x_flat.device
    partials = torch.empty(
        (spec.active_split_k, operands.n_down), dtype=torch.float32, device=device
    )
    hq = torch.empty((operands.rank,), dtype=torch.int8, device=device)
    hs = torch.empty((1,), dtype=torch.float32, device=device)
    down_q_u32 = operands.down_qdata.view(torch.uint32)
    up_q_u32 = operands.up_qdata.view(torch.uint32)
    inj_q_u32 = (
        operands.inject_qdata.view(torch.uint32)
        if operands.inject_qdata is not None
        else down_q_u32
    )
    inj_s = operands.inject_scale if operands.inject_scale is not None else operands.down_scale
    rank_u32 = operands.rank // 4
    block_g = triton.next_power_of_2(operands.num_streams)
    pdl_opts: dict[str, object] = {"launch_pdl": True} if spec.use_pdl else {}

    with device_context(device):
        # Primary-only PDL producer: emit gdc_launch_dependents without launch_pdl=True so
        # Stage 1 never races ahead of an unrelated preceding PDL producer on the stream.
        hc_down_int8_m1_nvidia_kernel[
            (triton.cdiv(operands.n_down, spec.down_block_n), spec.active_split_k)
        ](
            operands.x_flat,
            down_q_u32,
            operands.down_scale,
            operands.down_act_scale,
            operands.inject_unquantized_weight
            if operands.inject_unquantized_weight is not None
            else operands.x_flat,
            inj_q_u32,
            inj_s,
            partials,
            operands.flat_dim,
            operands.rank,
            operands.n_down,
            operands.sw_inj_row,
            spec.active_split_k,
            inject_mode=operands.inject_mode,
            has_static_scale=operands.down_has_static_scale,
            group_size=operands.down_group_size,
            inv_sqrt_g=1.0 / math.sqrt(operands.down_group_size),
            block_n=spec.down_block_n,
            block_k=spec.down_block_k,
            one_shot=spec.down_one_shot,
            use_pdl=spec.use_pdl,
            num_warps=spec.down_num_warps,
            num_stages=spec.down_num_stages,
        )
        hc_reduce_rot_quant_kernel[(1,)](
            partials,
            partials,
            operands.down_bias if operands.down_bias is not None else operands.x_flat,
            operands.inject_bias if operands.inject_bias is not None else operands.x_flat,
            operands.up_act_scale,
            hq,
            hs,
            operands.inj_out,
            1,
            operands.rank,
            operands.num_streams,
            operands.n_down,
            spec.active_split_k,
            operands.down_proj_scale,
            use_silu=operands.use_silu,
            has_down_bias=operands.down_bias is not None,
            has_inj=operands.inject_mode != 0,
            has_inj_bias=operands.inject_bias is not None,
            inj_from_prep=False,
            has_static_scale=operands.up_has_static_scale,
            split_k=spec.reduce_split_k,
            group_size=operands.up_group_size,
            inv_sqrt_g=1.0 / math.sqrt(operands.up_group_size),
            block_r=spec.reduce_block_r,
            block_g=max(2, block_g),
            accelerator_backend="cuda",
            use_pdl=spec.use_pdl,
            num_warps=spec.reduce_num_warps,
            num_stages=spec.reduce_num_stages,
            **pdl_opts,
        )
        hc_up_mix_int8_m1_nvidia_kernel[(triton.cdiv(operands.hidden_dim, spec.up_block_h),)](
            hq.view(torch.uint32),
            hs,
            up_q_u32,
            operands.up_scale,
            operands.up_bias if operands.up_bias is not None else operands.x_flat,
            operands.x_flat,
            operands.branch_in,
            rank_u32,
            operands.hidden_dim,
            num_streams=operands.num_streams,
            block_g=block_g,
            has_ub=operands.up_bias is not None,
            use_pdl=spec.use_pdl,
            r_fits=rank_u32 <= spec.up_block_r_u32,
            block_h=spec.up_block_h,
            block_r_u32=spec.up_block_r_u32,
            num_warps=spec.up_num_warps,
            num_stages=spec.up_num_stages,
            **pdl_opts,
        )


__all__ = [
    "INT8_M1_ALIGN_BYTES",
    "NvidiaInt8M1Launch",
    "launch_int8_m1",
]
