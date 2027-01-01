"""Shared host orchestration for ``stream_combine`` and ``stream_step`` operators."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import triton

from piper_kernels._norm import Norm, collapse_2d_row_stride, norm_triton
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import dodge_rdna4_wave_cliff
from piper_kernels._triton.runtime import device_context, supports_device
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import clamp_pow2_block_size, row_reduction_num_warps

from .contracts import STREAM_STEP_FULL_MAX_STREAMS
from .kernels import (
    stream_combine_kernel,
    stream_combine_norm_kernel,
    stream_step_kernel,
    stream_step_norm_kernel,
)
from .validation import StreamStepSpec

_STREAM_NORM_SINGLE_PASS_MAX_DIM = 8192


def resolve_hc_target(device: torch.device, *, op_name: str) -> AcceleratorTarget:
    """Validate and resolve the GPU ``AcceleratorTarget`` for a Hyper-Connections op."""
    target = AcceleratorTarget.from_device(device)
    if not torch.compiler.is_compiling() and not (target.is_supported and supports_device(device)):
        raise ValueError(f"{op_name} requires a supported CUDA or ROCm GPU, got {device}")
    return target


def select_row_block_h(
    total_rows: int | torch.SymInt,
    *,
    hidden_dim: int,
    device: torch.device,
    large_block_h: int = 512,
) -> tuple[int, int]:
    """Select ``(block_h, num_warps)`` from GPU occupancy without symbolic shape guards."""
    if torch.compiler.is_compiling() or isinstance(total_rows, torch.SymInt):
        return 256, 4
    num_mps = device_multiprocessor_count(device)
    block_h = max(
        128,
        clamp_pow2_block_size(
            large_block_h,
            items=hidden_dim,
            parallel_groups=int(total_rows),
            num_multiprocessors=num_mps,
            target_ctas_per_mp=2,
        ),
    )
    return block_h, min(4, max(2, block_h // 64))


def _collapse_leading_row_stride(
    tensor: torch.Tensor,
    *,
    trailing_dims: int,
) -> int | torch.SymInt | None:
    """Collapse leading dims of ``tensor`` without requiring unit stride on the last axis."""
    if tensor.ndim < trailing_dims:
        return None
    outer_shape = tensor.shape[:-trailing_dims]
    if not outer_shape:
        return 0
    if tensor.is_contiguous():
        return math.prod(tensor.shape[-trailing_dims:])
    outer_strides = tensor.stride()[:-trailing_dims]
    prev_stride: int | torch.SymInt | None = None
    for dim, stride in zip(outer_shape, outer_strides, strict=True):
        if not isinstance(dim, torch.SymInt) and dim == 1:
            continue
        if prev_stride is not None and (
            isinstance(dim, torch.SymInt)
            or isinstance(prev_stride, torch.SymInt)
            or isinstance(stride, torch.SymInt)
            or prev_stride != dim * stride
        ):
            return None
        prev_stride = stride
    return 0 if prev_stride is None else prev_stride


def _select_norm_row_schedule(hidden_dim: int, *, dual_read: bool = False) -> tuple[int, int]:
    block_h = max(16, triton.next_power_of_2(hidden_dim))
    return block_h, row_reduction_num_warps(block_h, dual_read=dual_read)


def _apply_composed_rms_norm(
    x_f32: torch.Tensor,
    norm: Norm,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Normalize an exact FP32 stream-read buffer directly into ``out_dtype``."""
    out = torch.empty(x_f32.shape, dtype=out_dtype, device=x_f32.device)
    return norm_triton(x_f32, norm, out=out)


def can_launch_stream_combine(
    streams: torch.Tensor,
    h_pre: torch.Tensor,
    *,
    h_pre_is_static: bool,
) -> bool:
    """Return whether ``stream_combine`` Triton kernels can launch zero-copy."""
    num_streams, hidden_dim = streams.shape[-2], streams.shape[-1]
    if isinstance(hidden_dim, torch.SymInt) or hidden_dim <= 0:
        return False
    if not isinstance(num_streams, torch.SymInt) and num_streams <= 0:
        return False
    if streams.stride(-1) != 1:
        return False
    if collapse_2d_row_stride(streams, trailing_dims=2) is None:
        return False
    return h_pre_is_static or _collapse_leading_row_stride(h_pre, trailing_dims=1) is not None


def stream_combine_triton(
    streams: torch.Tensor,
    h_pre: torch.Tensor,
    *,
    h_pre_is_static: bool,
    norm: Norm | None = None,
) -> torch.Tensor:
    """Launch fused pure-Triton ``sum_g(h_pre[g] * streams[g])`` with optional RMSNorm."""
    target = resolve_hc_target(streams.device, op_name="stream_combine")
    wgps = device_multiprocessor_count(streams.device)
    fence_opts = lds_only_fence_options(target)
    num_streams = streams.shape[-2]
    hidden_dim = int(streams.shape[-1])
    leading_shape = streams.shape[:-2]
    total_rows = math.prod(leading_shape) if leading_shape else 1

    sx_row = collapse_2d_row_stride(streams, trailing_dims=2)
    sh_row: int | torch.SymInt | None = (
        0 if h_pre_is_static else _collapse_leading_row_stride(h_pre, trailing_dims=1)
    )
    assert sx_row is not None
    assert sh_row is not None
    sh_g = h_pre.stride(0) if h_pre_is_static else h_pre.stride(-1)
    static_streams = (
        int(num_streams) if (not isinstance(num_streams, torch.SymInt) and num_streams <= 8) else 0
    )

    if norm is not None and hidden_dim <= _STREAM_NORM_SINGLE_PASS_MAX_DIM:
        out = torch.empty((*leading_shape, hidden_dim), dtype=streams.dtype, device=streams.device)
        weight = norm._weight
        eps = norm._eps_value
        weight_offset = norm._weight_offset_value
        has_weight = weight is not None
        sw = weight.stride(0) if weight is not None else 0
        block_h, num_warps = _select_norm_row_schedule(hidden_dim)
        grid_x = dodge_rdna4_wave_cliff(total_rows, num_warps, target=target, num_wgps=wgps)
        with device_context(streams.device):
            stream_combine_norm_kernel[(grid_x,)](
                streams,
                h_pre,
                weight if weight is not None else streams,
                out,
                total_rows,
                num_streams,
                hidden_dim,
                sx_row,
                streams.stride(-2),
                sh_row,
                sh_g,
                sw,
                hidden_dim,
                eps,
                weight_offset,
                static_streams=static_streams,
                has_weight=has_weight,
                block_h=block_h,
                num_warps=num_warps,
                **fence_opts,
            )
        return out

    combine_dtype = streams.dtype if norm is None else torch.float32
    combine_out = torch.empty(
        (*leading_shape, hidden_dim), dtype=combine_dtype, device=streams.device
    )
    block_h, num_warps = select_row_block_h(
        total_rows, hidden_dim=hidden_dim, device=streams.device
    )
    h_tiles = triton.cdiv(hidden_dim, block_h)
    grid_x = dodge_rdna4_wave_cliff(
        total_rows, num_warps, grid_other=h_tiles, target=target, num_wgps=wgps
    )
    with device_context(streams.device):
        stream_combine_kernel[(grid_x, h_tiles)](
            streams,
            h_pre,
            combine_out,
            total_rows,
            num_streams,
            hidden_dim,
            sx_row,
            streams.stride(-2),
            sh_row,
            sh_g,
            hidden_dim,
            static_streams=static_streams,
            block_h=block_h,
            num_warps=num_warps,
            **fence_opts,
        )
    if norm is None:
        return combine_out
    return _apply_composed_rms_norm(combine_out, norm, out_dtype=streams.dtype)


def can_launch_stream_step(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: torch.Tensor | None,
    *,
    h_pre_aux: torch.Tensor | None,
    out: torch.Tensor | None,
    spec: StreamStepSpec,
) -> bool:
    """Return whether ``stream_step`` Triton kernels can launch zero-copy."""
    num_streams, hidden_dim = streams.shape[-2], streams.shape[-1]
    if isinstance(hidden_dim, torch.SymInt) or hidden_dim <= 0:
        return False
    streams_ok = (
        (
            not isinstance(num_streams, torch.SymInt)
            and 1 <= num_streams <= STREAM_STEP_FULL_MAX_STREAMS
        )
        if spec.res_mode == "full"
        else (isinstance(num_streams, torch.SymInt) or num_streams > 0)
    )
    return (
        streams_ok
        and streams.stride(-1) == 1
        and branch_out.stride(-1) == 1
        and (out is None or out.stride(-1) == 1)
        and collapse_2d_row_stride(streams, trailing_dims=2) is not None
        and collapse_2d_row_stride(branch_out, trailing_dims=1) is not None
        and (out is None or collapse_2d_row_stride(out, trailing_dims=2) is not None)
        and (
            h_res is None
            or spec.h_res_is_static
            or _collapse_leading_row_stride(h_res, trailing_dims=2) is not None
        )
        and (
            spec.h_post_is_static
            or _collapse_leading_row_stride(h_post, trailing_dims=1) is not None
        )
        and (
            h_pre is None
            or spec.h_pre_is_static
            or _collapse_leading_row_stride(h_pre, trailing_dims=1) is not None
        )
        and (
            h_pre_aux is None
            or spec.h_pre_aux_is_static
            or _collapse_leading_row_stride(h_pre_aux, trailing_dims=1) is not None
        )
    )


@dataclass(frozen=True, slots=True)
class _StreamStepStrides:
    res_mode_int: int
    sx_row: int | torch.SymInt
    sb_row: int | torch.SymInt
    so_row: int | torch.SymInt
    shr_row: int | torch.SymInt
    shr_i: int | torch.SymInt
    shr_j: int | torch.SymInt
    shp_row: int | torch.SymInt
    shp_g: int | torch.SymInt
    shpre_row: int | torch.SymInt
    shpre_g: int | torch.SymInt
    shaux_row: int | torch.SymInt
    shaux_g: int | torch.SymInt


def _vec_weight_strides(
    tensor: torch.Tensor | None, *, is_static: bool
) -> tuple[int | torch.SymInt, int | torch.SymInt]:
    if tensor is None:
        return 0, 0
    if is_static:
        return 0, tensor.stride(0)
    row_stride = _collapse_leading_row_stride(tensor, trailing_dims=1)
    assert row_stride is not None
    return row_stride, tensor.stride(-1)


def _resolve_stream_step_strides(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: torch.Tensor | None,
    h_pre_aux: torch.Tensor | None,
    result: torch.Tensor,
    spec: StreamStepSpec,
) -> _StreamStepStrides:
    sx_row = collapse_2d_row_stride(streams, trailing_dims=2)
    sb_row = collapse_2d_row_stride(branch_out, trailing_dims=1)
    so_row = collapse_2d_row_stride(result, trailing_dims=2)
    assert sx_row is not None
    assert sb_row is not None
    assert so_row is not None

    if spec.res_mode == "identity":
        res_mode_int, shr_row, shr_i, shr_j = 0, 0, 0, 0
    elif spec.res_mode == "diag":
        assert h_res is not None
        res_mode_int, shr_j = 1, 0
        if spec.h_res_is_static:
            shr_row, shr_i = 0, h_res.stride(0)
        else:
            collapsed_hr = _collapse_leading_row_stride(h_res, trailing_dims=2)
            assert collapsed_hr is not None
            shr_row, shr_i = collapsed_hr, h_res.stride(-2)
    else:
        assert h_res is not None
        res_mode_int = 2
        if spec.h_res_is_static:
            shr_row, shr_i, shr_j = 0, h_res.stride(0), h_res.stride(1)
        else:
            collapsed_hr = _collapse_leading_row_stride(h_res, trailing_dims=2)
            assert collapsed_hr is not None
            shr_row, shr_i, shr_j = collapsed_hr, h_res.stride(-2), h_res.stride(-1)

    shp_row, shp_g = _vec_weight_strides(h_post, is_static=spec.h_post_is_static)
    shpre_row, shpre_g = _vec_weight_strides(h_pre, is_static=spec.h_pre_is_static)
    shaux_row, shaux_g = _vec_weight_strides(h_pre_aux, is_static=spec.h_pre_aux_is_static)
    return _StreamStepStrides(
        res_mode_int=res_mode_int,
        sx_row=sx_row,
        sb_row=sb_row,
        so_row=so_row,
        shr_row=shr_row,
        shr_i=shr_i,
        shr_j=shr_j,
        shp_row=shp_row,
        shp_g=shp_g,
        shpre_row=shpre_row,
        shpre_g=shpre_g,
        shaux_row=shaux_row,
        shaux_g=shaux_g,
    )


@dataclass(frozen=True, slots=True)
class _StreamStepOperands:
    streams: torch.Tensor
    branch_out: torch.Tensor
    h_res: torch.Tensor | None
    h_post: torch.Tensor
    h_pre: torch.Tensor | None
    h_pre_aux: torch.Tensor | None
    result: torch.Tensor
    read_out: torch.Tensor
    aux_out: torch.Tensor
    total_rows: int | torch.SymInt
    num_streams: int | torch.SymInt
    hidden_dim: int
    static_streams: int
    strides: _StreamStepStrides
    spec: StreamStepSpec


def _launch_stream_step_norm(
    ops: _StreamStepOperands, *, target: AcceleratorTarget, num_wgps: int
) -> None:
    norm = ops.spec.norm
    norm_aux = ops.spec.norm_aux
    nw = None if norm is None else norm._weight
    aux_nw = None if norm_aux is None else norm_aux._weight
    eps = 1e-6 if norm is None else norm._eps_value
    weight_offset = 0.0 if norm is None else norm._weight_offset_value
    aux_eps = 1e-6 if norm_aux is None else norm_aux._eps_value
    aux_weight_offset = 0.0 if norm_aux is None else norm_aux._weight_offset_value
    has_aux_read = ops.h_pre_aux is not None
    has_norm_weight = nw is not None
    has_aux_norm_weight = aux_nw is not None
    block_h, num_warps = _select_norm_row_schedule(ops.hidden_dim, dual_read=has_aux_read)
    grid_x = dodge_rdna4_wave_cliff(ops.total_rows, num_warps, target=target, num_wgps=num_wgps)

    with device_context(ops.streams.device):
        stream_step_norm_kernel[(grid_x,)](
            ops.streams,
            ops.branch_out,
            ops.h_res if ops.h_res is not None else ops.streams,
            ops.h_post,
            ops.h_pre if ops.h_pre is not None else ops.streams,
            ops.h_pre_aux if ops.h_pre_aux is not None else ops.streams,
            nw if nw is not None else ops.streams,
            aux_nw if aux_nw is not None else ops.streams,
            ops.result,
            ops.read_out,
            ops.aux_out,
            ops.total_rows,
            ops.num_streams,
            ops.hidden_dim,
            ops.strides.sx_row,
            ops.streams.stride(-2),
            ops.strides.sb_row,
            ops.strides.shr_row,
            ops.strides.shr_i,
            ops.strides.shp_row,
            ops.strides.shp_g,
            ops.strides.shpre_row,
            ops.strides.shpre_g,
            ops.strides.shaux_row,
            ops.strides.shaux_g,
            nw.stride(0) if nw is not None else 0,
            aux_nw.stride(0) if aux_nw is not None else 0,
            ops.strides.so_row,
            ops.result.stride(-2),
            ops.hidden_dim,
            ops.hidden_dim,
            eps,
            weight_offset,
            aux_eps,
            aux_weight_offset,
            res_mode=ops.strides.res_mode_int,
            static_streams=ops.static_streams,
            has_aux_read=has_aux_read,
            has_norm=norm is not None,
            has_norm_weight=has_norm_weight,
            has_aux_norm=norm_aux is not None,
            has_aux_norm_weight=has_aux_norm_weight,
            block_h=block_h,
            num_warps=num_warps,
            **lds_only_fence_options(target),
        )


def stream_step_triton(
    streams: torch.Tensor,
    branch_out: torch.Tensor,
    h_res: torch.Tensor | None,
    h_post: torch.Tensor,
    h_pre: torch.Tensor | None = None,
    *,
    h_pre_aux: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    spec: StreamStepSpec,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Launch fused pure-Triton stream update + optional 1-or-2 reads + RMSNorm(s)."""
    target = resolve_hc_target(streams.device, op_name="stream_step")
    wgps = device_multiprocessor_count(streams.device)
    num_streams = streams.shape[-2]
    hidden_dim = int(streams.shape[-1])
    leading_shape = streams.shape[:-2]
    total_rows = math.prod(leading_shape) if leading_shape else 1
    result = (
        torch.empty(streams.shape, dtype=streams.dtype, device=streams.device)
        if out is None
        else out
    )
    has_read = h_pre is not None
    has_aux_read = h_pre_aux is not None
    strides = _resolve_stream_step_strides(
        streams, branch_out, h_res, h_post, h_pre, h_pre_aux, result, spec
    )
    static_streams = (
        int(num_streams) if (not isinstance(num_streams, torch.SymInt) and num_streams <= 8) else 0
    )
    block_g = max(2, triton.next_power_of_2(int(num_streams))) if strides.res_mode_int == 2 else 2
    has_any_norm = spec.norm is not None or spec.norm_aux is not None
    use_fused_norm = (
        has_any_norm
        and strides.res_mode_int != 2
        and hidden_dim <= _STREAM_NORM_SINGLE_PASS_MAX_DIM
    )

    if use_fused_norm:
        read_out = torch.empty(
            (*leading_shape, hidden_dim), dtype=streams.dtype, device=streams.device
        )
        aux_out = (
            torch.empty((*leading_shape, hidden_dim), dtype=streams.dtype, device=streams.device)
            if has_aux_read
            else result
        )
        _launch_stream_step_norm(
            _StreamStepOperands(
                streams=streams,
                branch_out=branch_out,
                h_res=h_res,
                h_post=h_post,
                h_pre=h_pre,
                h_pre_aux=h_pre_aux,
                result=result,
                read_out=read_out,
                aux_out=aux_out,
                total_rows=total_rows,
                num_streams=num_streams,
                hidden_dim=hidden_dim,
                static_streams=static_streams,
                strides=strides,
                spec=spec,
            ),
            target=target,
            num_wgps=wgps,
        )
    else:
        read_dtype = torch.float32 if spec.norm is not None else streams.dtype
        aux_dtype = torch.float32 if spec.norm_aux is not None else streams.dtype
        read_buf = (
            torch.empty((*leading_shape, hidden_dim), dtype=read_dtype, device=streams.device)
            if has_read
            else result
        )
        aux_buf = (
            torch.empty((*leading_shape, hidden_dim), dtype=aux_dtype, device=streams.device)
            if has_aux_read
            else result
        )
        block_h, num_warps = select_row_block_h(
            total_rows,
            hidden_dim=hidden_dim,
            device=streams.device,
            large_block_h=256 if (strides.res_mode_int == 2 and block_g >= 8) else 512,
        )
        h_tiles = triton.cdiv(hidden_dim, block_h)
        grid_x = dodge_rdna4_wave_cliff(
            total_rows, num_warps, grid_other=h_tiles, target=target, num_wgps=wgps
        )
        with device_context(streams.device):
            stream_step_kernel[(grid_x, h_tiles)](
                streams,
                branch_out,
                h_res if h_res is not None else streams,
                h_post,
                h_pre if h_pre is not None else streams,
                h_pre_aux if h_pre_aux is not None else streams,
                result,
                read_buf,
                aux_buf,
                total_rows,
                num_streams,
                hidden_dim,
                strides.sx_row,
                streams.stride(-2),
                strides.sb_row,
                strides.shr_row,
                strides.shr_i,
                strides.shr_j,
                strides.shp_row,
                strides.shp_g,
                strides.shpre_row,
                strides.shpre_g,
                strides.shaux_row,
                strides.shaux_g,
                strides.so_row,
                result.stride(-2),
                hidden_dim,
                hidden_dim,
                res_mode=strides.res_mode_int,
                static_streams=static_streams,
                block_g=block_g,
                has_read=has_read,
                has_aux_read=has_aux_read,
                block_h=block_h,
                num_warps=num_warps,
                **lds_only_fence_options(target),
            )
        read_out = (
            _apply_composed_rms_norm(read_buf, spec.norm, out_dtype=streams.dtype)
            if spec.norm is not None
            else read_buf
        )
        aux_out = (
            _apply_composed_rms_norm(aux_buf, spec.norm_aux, out_dtype=streams.dtype)
            if spec.norm_aux is not None
            else aux_buf
        )

    if not has_read:
        return result
    if not has_aux_read:
        return result, read_out
    return result, read_out, aux_out


__all__ = [
    "can_launch_stream_combine",
    "can_launch_stream_step",
    "resolve_hc_target",
    "select_row_block_h",
    "stream_combine_triton",
    "stream_step_triton",
]
