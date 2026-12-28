"""Host orchestration and kernel launchers for ConvRot INT8 preparation and weight updates."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import torch
import triton
import triton.language as tl
from torch.fx.experimental.symbolic_shapes import statically_known_true

from piper_kernels._input_activations import (
    Activation,
    activation_kernel_kwargs,
    activation_name,
    activation_width,
)
from piper_kernels._rms_norm.validation import Norm, unpack_input_norm_launch_args
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import supports_warp32_rotation, warp32_launch_config
from piper_kernels._triton.runtime import acquire_last_cta_counters, device_context
from piper_kernels._triton.runtime import cdiv as _cdiv
from piper_kernels._triton.runtime import launch_serialized_kernel as _launch_kernel
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot.dispatch import rotate_input
from piper_kernels.weights._convrot.int8._packing import fused_preparation_chunks
from piper_kernels.weights._convrot.kernels import (
    convrot_quantize_head_groups_kernel,
    convrot_quantize_head_stride64_kernel,
)

from ._amd import backend as _amd_backend
from ._nvidia import backend as _nvidia_backend
from .kernels import (
    convrot_int8_all_reduce_rms_norm_rotate_quantize_rows_kernel,
    convrot_int8_merge_lora_tiles_kernel,
    convrot_int8_quantize_rows_kernel,
    convrot_int8_quantize_split_k_rows_kernel,
    convrot_int8_reduce_row_scales_kernel,
    convrot_int8_requantize_update_rows_kernel,
    convrot_int8_rms_norm_rotate_quantize_rows_kernel,
    convrot_int8_rotate_quantize_rows_kernel,
    convrot_int8_rotate_quantize_split_k_kernel,
    convrot_int8_rotate_quantize_streaming_rows_kernel,
)

_SPLIT_K_BLOCK_K = 1024
_SPLIT_K_REDUCE_BLOCK = 256
_SPLIT_K_NUM_WARPS = 4
_SPLIT_K_WORKSPACE_BYTES = 32 * 1024 * 1024
_STREAMING_K_BLOCK_K = 2048
_STREAMING_K_NUM_WARPS = 8
_DEFAULT_STREAMING_MIN_ROWS = 128
# Amortize GEMM/launch overhead while bounding scratch independently of output rows.
_UPDATE_WORKSPACE_BYTES = 32 * 1024 * 1024
# Shared conservative schedule for fused addmm_; only block_n varies with group_size.
_ADDMM_BLOCK_M = 16
_ADDMM_BLOCK_K = 32
_ADDMM_NUM_WARPS = 4
_ADDMM_NUM_STAGES = 1
_FUSED_NORM_SINGLE_PASS_MAX_WIDTH = 8192
_FUSED_NORM_SUBGROUP_MAX_WIDTH = 4096
_FUSED_NORM_TWO_PASS_BLOCK_K = 2048
# PyTorch's metadata-only alias predicate is missing from its type stubs.
_shares_storage: Callable[[torch.Tensor, torch.Tensor], bool] = torch._C._is_alias_of  # pyright: ignore[reportAttributeAccessIssue]


type _VendorBackend = _amd_backend.AmdBackend | _nvidia_backend.NvidiaBackend


def _select_vendor_backend(target: AcceleratorTarget) -> _VendorBackend:
    if target.is_amd_hip:
        return _amd_backend.BACKEND
    return _nvidia_backend.BACKEND


def _supports_fused_addmm(target: AcceleratorTarget) -> bool:
    """NVIDIA SM80+ (BF16/TF32x3 dots) and AMD RDNA4 (IEEE FP32 dots) share one fused merge."""
    return target.is_supported


def use_convrot_pdl(target: AcceleratorTarget) -> bool:
    """Return whether ConvRot INT8 prep kernels should emit PDL dependent launches."""
    return _select_vendor_backend(target).use_pdl(target)


def fused_rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation: Activation | None = None,
    input_scale: torch.Tensor | None = None,
    num_warps: int | None = None,  # noqa: ARG001 - LinearBackend protocol compatibility
    target: AcceleratorTarget | None = None,
) -> None:
    """Rotate and quantize to ``input_qdata`` in a single in-register pass.

    Shared by NVIDIA SM80+ and AMD RDNA4 launchers. ``input_qdata`` defines the
    activated row width; SwiGLU requires a raw ``[gate | up]`` (or ``[up | gate]``
    when ``up_first=True``) input with twice that width.
    """
    if input.ndim != 2 or input_qdata.ndim != 2:
        raise ValueError(
            "fused preparation tensors must be 2-D, "
            f"got shapes {tuple(input.shape)} and {tuple(input_qdata.shape)}"
        )
    m, k = input_qdata.shape
    expected_input_shape = (m, k * activation_width(activation))
    if tuple(input.shape) != expected_input_shape:
        raise ValueError(
            f"fused preparation input must have shape {expected_input_shape}, "
            f"got {tuple(input.shape)}"
        )
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    fused_chunks = fused_preparation_chunks(k)
    if fused_chunks is None:
        raise ValueError(f"fused preparation does not support row width {k}")
    chunk_count, chunk_size = fused_chunks
    use_warp32, launch_warps, grid_x = warp32_launch_config(
        resolved, m, chunk_size, group_size, default_num_warps=4
    )
    if not use_warp32:
        raise ValueError(f"ConvRot INT8 preparation has no optimized policy for {resolved}")
    backend = _select_vendor_backend(resolved)
    rows_arg: int | None = m if backend.pass_fused_rotate_rows else None
    with device_context(input.device):
        convrot_int8_rotate_quantize_rows_kernel[(grid_x,)](
            input,
            input_qdata,
            row_scales,
            k,
            chunk_size=chunk_size,
            num_chunks=chunk_count,
            group_size=group_size,
            activation_fn=activation_name(activation),
            accelerator_backend=resolved.backend,
            static_scale_ptr=input_scale,
            up_first=False if activation is None else activation._up_first,
            **activation_kernel_kwargs(activation),
            rows=rows_arg,
            pdl_launch_dependents=backend.use_pdl(resolved),
            num_warps=launch_warps,
            **lds_only_fence_options(backend.lds_only_fences),
        )


def _fill_empty_k_scales(
    row_scales: torch.Tensor,
    input_scale: torch.Tensor | None,
) -> None:
    if input_scale is None:
        row_scales.fill_(1e-30)
    else:
        row_scales.copy_(input_scale.reshape(()).expand_as(row_scales))


def rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation: Activation | None = None,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
    streaming_min_rows: int = _DEFAULT_STREAMING_MIN_ROWS,
) -> None:
    """Rotate and quantize any supported width via single-pass or split/streaming-K."""
    m, k = input_qdata.shape
    if m == 0:
        return
    if k == 0:
        _fill_empty_k_scales(row_scales, input_scale)
        return
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    fused_chunks = fused_preparation_chunks(k)
    if fused_chunks is not None and supports_warp32_rotation(resolved, fused_chunks[1], group_size):
        fused_rotate_quantize_input(
            input,
            input_qdata,
            row_scales,
            group_size,
            activation=activation,
            input_scale=input_scale,
            target=resolved,
        )
        return
    split_rotate_quantize_input(
        input,
        input_qdata,
        row_scales,
        group_size,
        activation=activation,
        input_scale=input_scale,
        target=resolved,
        streaming_min_rows=streaming_min_rows,
    )


def split_rotate_quantize_input(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    group_size: int,
    *,
    activation: Activation | None = None,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
    streaming_min_rows: int = _DEFAULT_STREAMING_MIN_ROWS,
) -> None:
    """Rotate and quantize wide rows via single-pass static, streaming-K, or split-K tiling."""
    resolved = AcceleratorTarget.from_device(input.device) if target is None else target
    m, k = input_qdata.shape
    if m == 0:
        return
    if k == 0:
        _fill_empty_k_scales(row_scales, input_scale)
        return
    num_tiles = triton.cdiv(k, _SPLIT_K_BLOCK_K)
    has_static = input_scale is not None
    act_fn = activation_name(activation)
    up_first = False if activation is None else activation._up_first
    act_kwargs = activation_kernel_kwargs(activation)
    split_warp32, _, _ = warp32_launch_config(
        resolved, m, _SPLIT_K_BLOCK_K, group_size, default_num_warps=_SPLIT_K_NUM_WARPS
    )
    backend = _select_vendor_backend(resolved)
    fence_opts = lds_only_fence_options(backend.lds_only_fences)
    with device_context(input.device):
        if has_static:
            convrot_int8_rotate_quantize_split_k_kernel[(m, num_tiles)](
                input,
                None,
                None,
                input_qdata,
                row_scales,
                input_scale,
                m,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act_fn,
                accelerator_backend=resolved.backend,
                up_first=up_first,
                has_static_scale=True,
                **act_kwargs,
                use_warp32=split_warp32,
                num_warps=_SPLIT_K_NUM_WARPS,
                **fence_opts,
            )
            return

        if m >= streaming_min_rows:
            stream_warp32, _, _ = warp32_launch_config(
                resolved,
                m,
                _STREAMING_K_BLOCK_K,
                group_size,
                default_num_warps=_STREAMING_K_NUM_WARPS,
            )
            convrot_int8_rotate_quantize_streaming_rows_kernel[(m,)](
                input,
                input_qdata,
                row_scales,
                m,
                k,
                block_k=_STREAMING_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act_fn,
                accelerator_backend=resolved.backend,
                up_first=up_first,
                **act_kwargs,
                use_warp32=stream_warp32,
                num_warps=_STREAMING_K_NUM_WARPS,
                **fence_opts,
            )
            return

        chunk_rows = min(m, max(1, _SPLIT_K_WORKSPACE_BYTES // (k * 4)))
        rot_buf = torch.empty((chunk_rows, k), device=input.device, dtype=torch.float32)
        partial_amax = torch.empty(
            (chunk_rows, num_tiles), device=input.device, dtype=torch.float32
        )
        for start in range(0, m, chunk_rows):
            stop = min(start + chunk_rows, m)
            n_rows = stop - start
            convrot_int8_rotate_quantize_split_k_kernel[(n_rows, num_tiles)](
                input[start:stop],
                rot_buf,
                partial_amax,
                None,
                None,
                None,
                n_rows,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                group_size=group_size,
                activation_fn=act_fn,
                accelerator_backend=resolved.backend,
                up_first=up_first,
                has_static_scale=False,
                **act_kwargs,
                use_warp32=split_warp32,
                num_warps=_SPLIT_K_NUM_WARPS,
                **fence_opts,
            )
            convrot_int8_quantize_split_k_rows_kernel[(n_rows, num_tiles)](
                rot_buf,
                partial_amax,
                input_qdata[start:stop],
                row_scales[start:stop],
                n_rows,
                k,
                num_tiles,
                block_k=_SPLIT_K_BLOCK_K,
                reduce_block=_SPLIT_K_REDUCE_BLOCK,
                accelerator_backend=resolved.backend,
                num_warps=_SPLIT_K_NUM_WARPS,
            )


def quantize_input(
    rotated: torch.Tensor,
    input_qdata: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    input_scale: torch.Tensor | None = None,
    num_warps: int,
    target: AcceleratorTarget | None = None,
) -> None:
    """Apply the portable split-path rowwise quantization."""
    resolved = AcceleratorTarget.from_device(rotated.device) if target is None else target
    backend = _select_vendor_backend(resolved)
    m, k = rotated.shape
    with device_context(rotated.device):
        convrot_int8_quantize_rows_kernel[(m,)](
            rotated,
            input_qdata,
            row_scales,
            k,
            block_size=max(128, triton.next_power_of_2(k)),
            reciprocal_scale=backend.reciprocal_scale,
            static_scale_ptr=input_scale,
            num_warps=num_warps,
        )


def can_fuse_grouped_in_row(num_groups: int, group_dim: int, group_size: int) -> bool:
    """Return whether grouped-in-row RMSNorm + ConvRot + INT8 fits the single-pass 2-D tile."""
    if num_groups <= 0 or group_dim <= 0 or group_size <= 0:
        return False
    block_g = triton.next_power_of_2(num_groups)
    block_h = triton.next_power_of_2(group_dim)
    if group_dim >= group_size:
        return (
            group_dim % group_size == 0 and block_g * block_h <= _FUSED_NORM_SINGLE_PASS_MAX_WIDTH
        )
    return (
        block_h == group_dim
        and group_size % group_dim == 0
        and (num_groups * group_dim) % group_size == 0
        and block_g * block_h <= _FUSED_NORM_SUBGROUP_MAX_WIDTH
    )


def _select_fused_norm_warps(tile_elems: int) -> int:
    if tile_elems <= 256:
        return 2
    if tile_elems <= 1024:
        return 4
    if tile_elems <= 4096:
        return 8
    return 16


def _select_fused_norm_schedule(
    row_width: int,
    num_groups: int,
    group_dim: int,
    group_size: int,
    *,
    grouped_in_row: bool,
) -> tuple[bool, int, int, int]:
    """Select ``(single_pass, block_g, block_k, num_warps)`` for fused norm+ConvRot+INT8."""
    if grouped_in_row:
        block_g = triton.next_power_of_2(num_groups)
        block_k = triton.next_power_of_2(group_dim)
        return True, block_g, block_k, _select_fused_norm_warps(block_g * block_k)
    if row_width <= _FUSED_NORM_SINGLE_PASS_MAX_WIDTH:
        block_k = max(group_size, triton.next_power_of_2(row_width))
        return True, 1, block_k, _select_fused_norm_warps(block_k)
    return False, 1, _FUSED_NORM_TWO_PASS_BLOCK_K, 8


def _all_rows_contiguous(
    row_width: int | torch.SymInt,
    group_dim: int | torch.SymInt,
    *,
    is_grouped_weight: bool,
    norm_weight: torch.Tensor | None,
    tensors: tuple[torch.Tensor | None, ...],
    norm_gate_2d: torch.Tensor | None = None,
    gate_broadcast_width: int = 1,
) -> bool:
    """Return whether every active 2-D tensor has row stride equal to its logical width."""
    if not all(t is None or bool(statically_known_true(t.stride(0) == row_width)) for t in tensors):
        return False
    if norm_gate_2d is not None:
        gate_row_width = (
            row_width if gate_broadcast_width == 1 else (row_width // gate_broadcast_width)
        )
        if not bool(statically_known_true(norm_gate_2d.stride(0) == gate_row_width)):
            return False
    return (
        not is_grouped_weight
        or norm_weight is None
        or bool(statically_known_true(norm_weight.stride(0) == group_dim))
    )


def _resolve_fused_norm_buffers(
    input_2d: torch.Tensor,
    norm_gate_2d: torch.Tensor | None,
    gate_broadcast_width: int,
    out: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate optional gate/out metadata and return contiguous ``(q_out, scale_out)``."""
    rows, row_width = input_2d.shape
    row_width_int = int(row_width)
    if gate_broadcast_width < 1 or row_width_int % gate_broadcast_width != 0:
        raise ValueError(
            f"gate_broadcast_width ({gate_broadcast_width}) must divide row_width ({row_width_int})"
        )
    if norm_gate_2d is not None:
        expected_gate_cols = row_width_int // gate_broadcast_width
        if norm_gate_2d.ndim != 2 or norm_gate_2d.shape != (rows, expected_gate_cols):
            raise ValueError(
                f"norm_gate_2d must have shape ({rows}, {expected_gate_cols}), "
                f"got {tuple(norm_gate_2d.shape)}"
            )
        if expected_gate_cols > 1 and norm_gate_2d.stride(1) != 1:
            raise ValueError("norm_gate_2d inner dimension must be contiguous")
    if out is None:
        return (
            torch.empty((rows, row_width), device=input_2d.device, dtype=torch.int8),
            torch.empty((rows,), device=input_2d.device, dtype=torch.float32),
        )
    q_out, scale_out = out
    if (
        q_out.shape != (rows, row_width)
        or q_out.dtype is not torch.int8
        or q_out.device != input_2d.device
        or not q_out.is_contiguous()
        or scale_out.shape != (rows,)
        or scale_out.dtype is not torch.float32
        or scale_out.device != input_2d.device
        or not scale_out.is_contiguous()
    ):
        raise ValueError(
            "fused preparation out buffers must be contiguous int8 [rows, row_width] "
            "and float32 [rows] on input device"
        )
    return q_out, scale_out


def _resolve_norm_group_layout(
    row_width: int | torch.SymInt,
    row_width_int: int,
    *,
    has_rms_norm: bool,
    norm_weight: torch.Tensor | None,
) -> tuple[bool, int, int | torch.SymInt, int, int | torch.SymInt, int | torch.SymInt]:
    """Return ``(is_grouped, num_groups, group_dim_raw, group_dim, sw_group, sw)``."""
    if has_rms_norm and norm_weight is not None and norm_weight.ndim == 2:
        group_dim_raw: int | torch.SymInt = norm_weight.shape[1]
        return (
            True,
            int(norm_weight.shape[0]),
            group_dim_raw,
            int(group_dim_raw),
            norm_weight.stride(0),
            norm_weight.stride(1),
        )
    return (
        False,
        1,
        row_width,
        row_width_int,
        0,
        norm_weight.stride(0) if norm_weight is not None else 0,
    )


def rms_norm_rotate_quantize_input(  # noqa: PLR0913 - public fused norm+prep signature
    input_2d: torch.Tensor,
    group_size: int,
    *,
    residual_2d: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    has_rms_norm: bool = True,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    norm_gate_2d: torch.Tensor | None = None,
    norm_gate_type: str = "silu",
    norm_before_gate: bool = True,
    gate_broadcast_width: int = 1,
    norm_out_2d: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    grouped_in_row: bool = False,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    target: AcceleratorTarget | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused ``(input_norm + residual_add +) (rms_norm +) (gate +) ConvRot + INT8``."""
    resolved = AcceleratorTarget.from_device(input_2d.device) if target is None else target
    rows, row_width = input_2d.shape
    row_width_int = int(row_width)
    q_out, scale_out = _resolve_fused_norm_buffers(
        input_2d, norm_gate_2d, gate_broadcast_width, out
    )
    if isinstance(rows, int) and rows == 0:
        return q_out, scale_out

    is_compiling = torch.compiler.is_compiling()
    in_args = unpack_input_norm_launch_args(input_norm, input_2d, resolve_views=is_compiling)
    is_grouped_weight, num_groups_int, group_dim_raw, group_dim_int, sw_group, sw = (
        _resolve_norm_group_layout(
            row_width,
            row_width_int,
            has_rms_norm=has_rms_norm,
            norm_weight=norm_weight,
        )
    )
    single_pass, block_g, block_k, num_warps = _select_fused_norm_schedule(
        row_width_int, num_groups_int, group_dim_int, group_size, grouped_in_row=grouped_in_row
    )

    has_norm_weight = has_rms_norm and norm_weight is not None
    has_norm_weight_offset = has_norm_weight and (
        is_compiling or isinstance(norm_weight_offset, torch.SymFloat) or norm_weight_offset != 0.0
    )

    # Pass already-mutated q_out for unused outputs and scale_out for unused static_scale so
    # Dynamo never falsely marks read-only inputs as mutated.
    res_arg = residual_2d if residual_2d is not None else q_out
    w_arg = norm_weight if norm_weight is not None else input_2d
    g_arg = norm_gate_2d if norm_gate_2d is not None else input_2d
    n_arg = norm_out_2d if norm_out_2d is not None else q_out
    static_arg = input_scale if input_scale is not None else scale_out

    all_row_contiguous = _all_rows_contiguous(
        row_width,
        group_dim_raw,
        is_grouped_weight=is_grouped_weight,
        norm_weight=norm_weight,
        tensors=(input_2d, residual_2d, norm_out_2d),
        norm_gate_2d=norm_gate_2d,
        gate_broadcast_width=gate_broadcast_width,
    )

    tile_elems = block_g * block_k if grouped_in_row else block_k
    use_warp32, num_warps, grid_x = warp32_launch_config(
        resolved, rows, tile_elems, group_size, default_num_warps=num_warps
    )
    # Two-pass residual kernels store res_ptr in Pass 1 and reload it in Pass 2; Triton may
    # assign different wave layouts to the store and reload (e.g. non-contiguous row strides),
    # so RDNA4 workgroup barriers must retain store waits and L0 invalidation across CUs.
    # When neither RMSNorm nor dynamic scaling needs Pass 1, the kernel streams in one pass.
    reloads_residual = (
        (not single_pass) and (residual_2d is not None) and (has_rms_norm or input_scale is None)
    )
    backend = _select_vendor_backend(resolved)
    compiler_options = lds_only_fence_options(backend.lds_only_fences, allow=not reloads_residual)
    pdl_launch_dependents = backend.use_pdl(resolved)

    with device_context(input_2d.device):
        convrot_int8_rms_norm_rotate_quantize_rows_kernel[(grid_x,)](
            input_2d,
            res_arg,
            w_arg,
            g_arg,
            n_arg,
            q_out,
            scale_out,
            static_arg,
            rows,
            row_width_int,
            num_groups_int,
            group_dim_int,
            input_2d.stride(0),
            residual_2d.stride(0) if residual_2d is not None else row_width_int,
            sw_group,
            sw,
            norm_gate_2d.stride(0) if norm_gate_2d is not None else row_width_int,
            norm_out_2d.stride(0) if norm_out_2d is not None else row_width_int,
            norm_eps,
            norm_weight_offset,
            in_args.weight,
            in_args.stride,
            in_args.eps,
            in_args.weight_offset,
            group_size=group_size,
            has_residual=residual_2d is not None,
            has_rms_norm=has_rms_norm,
            has_norm_weight=has_norm_weight,
            is_grouped_weight=is_grouped_weight,
            grouped_in_row=grouped_in_row,
            has_norm_weight_offset=has_norm_weight_offset,
            has_norm_gate=norm_gate_2d is not None,
            gate_is_sigmoid=norm_gate_type == "sigmoid",
            has_norm_out=has_rms_norm and norm_out_2d is not None,
            has_static_scale=input_scale is not None,
            single_pass=single_pass,
            block_g=block_g,
            block_k=block_k,
            accelerator_backend=resolved.backend,
            reciprocal_scale=backend.reciprocal_scale,
            all_row_contiguous=all_row_contiguous,
            gate_broadcast_width=gate_broadcast_width,
            use_warp32=use_warp32,
            pdl_launch_dependents=pdl_launch_dependents,
            norm_before_gate=norm_before_gate,
            has_input_norm=in_args.has_input_norm,
            has_input_norm_weight=in_args.has_weight,
            num_warps=num_warps,
            **compiler_options,
        )
    return q_out, scale_out


def all_reduce_rms_norm_rotate_quantize_input(  # noqa: PLR0913 - public fused collective+prep signature
    input_2d: torch.Tensor,
    group_size: int,
    data_ptrs: torch.Tensor,
    flag_ptrs: torch.Tensor,
    state: torch.Tensor,
    *,
    rank: int,
    world_size: int,
    slot_bytes: int,
    num_slots: int,
    flag_row_stride: int,
    is_p2p_push: bool,
    timeout_ns: int,
    residual_2d: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    has_rms_norm: bool = True,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    norm_gate_2d: torch.Tensor | None = None,
    norm_gate_type: str = "silu",
    norm_before_gate: bool = True,
    norm_out_2d: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
    warmup_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch 1-CTA/row fused ``all_reduce + sandwich norm + ConvRot + INT8``."""
    resolved = AcceleratorTarget.from_device(input_2d.device) if target is None else target
    rows, row_width = input_2d.shape
    q_out = torch.empty((rows, row_width), device=input_2d.device, dtype=torch.int8)
    scale_out = torch.empty((rows,), device=input_2d.device, dtype=torch.float32)
    if rows == 0:
        return q_out, scale_out

    row_width_int = int(row_width)
    elem_bytes = input_2d.element_size()
    vec_elems = 16 // elem_bytes
    slot_elems = slot_bytes // elem_bytes
    row_slot_units = _cdiv(row_width_int, vec_elems)
    block_k = max(group_size, triton.next_power_of_2(row_width_int))
    num_warps = _select_fused_norm_warps(block_k)
    # Keep grid=(rows,) for _advance_step; only enable warp32 when the launch preserves 1 CTA/row.
    use_warp32, num_warps, grid_x = warp32_launch_config(
        resolved, rows, block_k, group_size, default_num_warps=num_warps
    )
    if grid_x != rows:
        use_warp32 = False
        num_warps = _select_fused_norm_warps(block_k)
    backend = _select_vendor_backend(resolved)
    pdl_launch_dependents = backend.use_pdl(resolved)

    is_vec16 = (input_2d.data_ptr() % 16 == 0) and (row_width_int % vec_elems == 0)
    row_units = row_width_int // vec_elems if is_vec16 else row_width_int
    slot_units = slot_elems // vec_elems if is_vec16 else slot_elems

    has_norm_weight = has_rms_norm and norm_weight is not None
    in_args = unpack_input_norm_launch_args(input_norm, input_2d)
    res_arg = residual_2d if residual_2d is not None else q_out
    w_arg = norm_weight if norm_weight is not None else input_2d
    g_arg = norm_gate_2d if norm_gate_2d is not None else input_2d
    n_arg = norm_out_2d if norm_out_2d is not None else q_out
    static_arg = input_scale if input_scale is not None else scale_out

    _launch_kernel(
        convrot_int8_all_reduce_rms_norm_rotate_quantize_rows_kernel,
        device=input_2d.device,
        grid=(rows,),
        args=(
            input_2d,
            res_arg,
            w_arg,
            g_arg,
            n_arg,
            q_out,
            scale_out,
            static_arg,
            data_ptrs,
            flag_ptrs,
            state,
            rank,
            rows,
            row_units,
            slot_units,
            row_slot_units,
            flag_row_stride,
            residual_2d.stride(0) if residual_2d is not None else row_width_int,
            norm_weight.stride(0) if norm_weight is not None else 0,
            norm_gate_2d.stride(0) if norm_gate_2d is not None else row_width_int,
            norm_out_2d.stride(0) if norm_out_2d is not None else row_width_int,
            norm_eps,
            norm_weight_offset,
            timeout_ns,
            in_args.weight,
            in_args.stride,
            in_args.eps,
            in_args.weight_offset,
        ),
        constexprs={
            "group_size": group_size,
            "world_size": world_size,
            "num_slots": num_slots,
            "block_k": block_k,
            "vec_elems": vec_elems,
            "is_p2p_push": is_p2p_push,
            "is_vec16": is_vec16,
            "has_residual": residual_2d is not None,
            "has_rms_norm": has_rms_norm,
            "has_norm_weight": has_norm_weight,
            "has_norm_weight_offset": has_norm_weight and norm_weight_offset != 0.0,
            "has_norm_gate": has_rms_norm and norm_gate_2d is not None,
            "gate_is_sigmoid": norm_gate_type == "sigmoid",
            "has_norm_out": has_rms_norm and norm_out_2d is not None,
            "has_static_scale": input_scale is not None,
            "accelerator_backend": resolved.backend,
            "reciprocal_scale": backend.reciprocal_scale,
            "use_warp32": use_warp32,
            "pdl_launch_dependents": pdl_launch_dependents,
            "norm_before_gate": norm_before_gate,
            "has_input_norm": in_args.has_input_norm,
            "has_input_norm_weight": in_args.has_weight,
            "in_w_is_unit_stride": in_args.is_unit_stride,
        },
        num_warps=num_warps,
        warmup_only=warmup_only,
    )
    return q_out, scale_out


def _addmm_fused_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
    target: AcceleratorTarget | None = None,
) -> None:
    """Merge contiguous INT8 rows with group-aligned tiles.

    The first pass computes maxima; the second recomputes and packs the
    product using complete-row scales. Keeping the old scales until all
    packing CTAs finish prevents a race with base-weight dequantization.
    One-column-tile rows can reduce and pack in one pass. Rotation and GEMM
    retain the batched path's dtype rounding boundaries, including autocast.
    """
    resolved = AcceleratorTarget.from_device(qdata.device) if target is None else target
    if alpha == 0 or mat1.shape[1] == 0:
        _requantize_update_(
            qdata,
            scale,
            qdata,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            has_update=False,
            target=resolved,
        )
        return
    rows, width = qdata.shape
    block_n = max(128, group_size)
    tiles = triton.cdiv(width, block_n)
    maxima = (
        torch.empty((rows, tiles), device=qdata.device, dtype=torch.float32) if tiles > 1 else None
    )
    new_scale = torch.empty_like(scale) if tiles > 1 else scale
    dtype = (
        torch.get_autocast_dtype(qdata.device.type)
        if torch.is_autocast_enabled(qdata.device.type)
        else mat1.dtype
    )
    matmul_dtype = {
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
        torch.float32: tl.float32,
    }[dtype]
    with device_context(qdata.device):
        for write_maxima in (True, False) if tiles > 1 else (False,):
            convrot_int8_merge_lora_tiles_kernel[(triton.cdiv(rows, _ADDMM_BLOCK_M), tiles)](
                qdata,
                scale,
                new_scale,
                mat1,
                mat2,
                maxima,
                rows,
                width,
                mat1.shape[1],
                *mat1.stride(),
                *mat2.stride(),
                beta,
                alpha,
                0 if rounding_seed is None else rounding_seed,
                group_size=group_size,
                matmul_dtype=matmul_dtype,
                has_base=beta != 0,
                stochastic=rounding_seed is not None,
                write_maxima=write_maxima,
                single_tile=tiles == 1,
                accelerator_backend=resolved.backend,
                block_m=_ADDMM_BLOCK_M,
                block_n=block_n,
                block_k=_ADDMM_BLOCK_K,
                num_warps=_ADDMM_NUM_WARPS,
                num_stages=_ADDMM_NUM_STAGES,
            )
            if write_maxima:
                convrot_int8_reduce_row_scales_kernel[(rows,)](
                    maxima,
                    new_scale,
                    tiles,
                    block_size=triton.next_power_of_2(tiles),
                    reciprocal_scale=_select_vendor_backend(resolved).reciprocal_scale,
                    num_warps=4,
                )
        # Every packing CTA must finish reading the old scales before replacement.
        if tiles > 1:
            scale.copy_(new_scale)


def addmm_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
) -> None:
    """Fuse supported matrix updates, with bounded GEMM batches on other targets."""
    if alpha != 0 and mat1.shape[1] != 0:
        # Tiles and row batches overwrite storage while other tiles/batches
        # may still read the factors. Snapshot only factors sharing that storage.
        if _shares_storage(mat1, qdata) or _shares_storage(mat1, scale):
            mat1 = mat1.clone()
        if _shares_storage(mat2, qdata) or _shares_storage(mat2, scale):
            mat2 = mat2.clone()
    target = AcceleratorTarget.from_device(qdata.device)
    if _supports_fused_addmm(target):
        _addmm_fused_(
            qdata,
            scale,
            mat1,
            mat2,
            group_size=group_size,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            target=target,
        )
    else:
        _addmm_batched_(
            qdata,
            scale,
            mat1,
            mat2,
            group_size=group_size,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            target=target,
        )


def _addmm_batched_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
    target: AcceleratorTarget | None = None,
) -> None:
    """Rotate the right factor and merge row batches with a bounded product buffer."""
    has_update = alpha != 0 and mat1.shape[1] != 0
    if not has_update:
        _requantize_update_(
            qdata,
            scale,
            qdata,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            has_update=False,
            target=target,
        )
        return

    mat2_contiguous = mat2.contiguous()
    rotated_mat2 = torch.empty_like(mat2_contiguous)
    rotate_input(mat2_contiguous, rotated_mat2, group_size, num_warps=4)
    rows, width = qdata.shape
    batch_rows = min(rows, max(1, _UPDATE_WORKSPACE_BYTES // (width * mat1.element_size())))
    if batch_rows == rows:
        update = torch.mm(mat1, rotated_mat2)
        _requantize_update_(
            qdata,
            scale,
            update,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            has_update=True,
            target=target,
        )
        return
    for start in range(0, rows, batch_rows):
        stop = min(start + batch_rows, rows)
        batch_update = torch.mm(mat1[start:stop], rotated_mat2)
        _requantize_update_(
            qdata[start:stop],
            scale[start:stop],
            batch_update,
            beta=beta,
            alpha=alpha,
            rounding_seed=rounding_seed,
            has_update=True,
            start_row=start,
            target=target,
        )
        # Release before the next matmul allocates, keeping only one product live.
        del batch_update


def _requantize_update_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    update: torch.Tensor,
    *,
    beta: float,
    alpha: float,
    rounding_seed: int | None,
    has_update: bool,
    start_row: int = 0,
    target: AcceleratorTarget | None = None,
) -> None:
    """Refill rowwise storage with one shared schedule on the weight's device."""
    resolved = AcceleratorTarget.from_device(qdata.device) if target is None else target
    out_features, in_features = qdata.shape
    with device_context(qdata.device):
        convrot_int8_requantize_update_rows_kernel[(out_features,)](
            qdata,
            scale,
            update,
            in_features,
            qdata.stride(0),
            qdata.stride(1),
            scale.stride(0),
            update.stride(0),
            update.stride(1),
            beta,
            alpha,
            0 if rounding_seed is None else rounding_seed,
            start_row,
            block_size=max(128, triton.next_power_of_2(in_features)),
            has_base=beta != 0,
            has_update=has_update,
            stochastic=rounding_seed is not None,
            reciprocal_scale=_select_vendor_backend(resolved).reciprocal_scale,
            num_warps=8,
        )


def add_(
    qdata: torch.Tensor,
    scale: torch.Tensor,
    update: torch.Tensor,
    group_size: int,
    beta: float,
    alpha: float,
    rounding_seed: int | None = None,
) -> None:
    """Rotate a dense update and merge it into existing rowwise storage."""
    has_update = alpha != 0
    if has_update:
        update_contiguous = update.contiguous()
        rotated_update = torch.empty_like(update_contiguous)
        rotate_input(update_contiguous, rotated_update, group_size, num_warps=4)
    else:
        rotated_update = qdata
    _requantize_update_(
        qdata,
        scale,
        rotated_update,
        beta=beta,
        alpha=alpha,
        rounding_seed=rounding_seed,
        has_update=has_update,
    )


_DEFAULT_LAST_CTA_MAX_TOKENS = 16
_DEFAULT_PDL_MAX_TOKENS = 16
_STRIDE64_MAX_IN_FEATURES = 4096
_EMPTY_EPILOGUE_KWARGS: Mapping[str, object] = MappingProxyType({})


def _convrot_head_flags(
    *,
    q_heads: int,
    head_dim: int,
    group_size: int,
    has_input_scale: bool,
) -> tuple[bool, bool, bool]:
    """Return ``(use_fused, needs_stride64, needs_rot_buf)`` for a head-per-CTA epilogue."""
    use_fused = group_size > 0 and (
        (group_size <= head_dim)
        or (
            group_size == 256
            and head_dim == 128
            and (q_heads * head_dim) <= _STRIDE64_MAX_IN_FEATURES
        )
    )
    needs_stride64 = use_fused and (group_size == 256) and (head_dim == 128)
    needs_rot_buf = use_fused and ((not has_input_scale) or needs_stride64)
    return use_fused, needs_stride64, needs_rot_buf


def convrot_head_needs_rot_buf(
    *,
    q_heads: int,
    head_dim: int,
    group_size: int,
    has_input_scale: bool,
) -> bool:
    """Return whether a head-per-CTA ConvRot epilogue requires a rotated FP32 staging buffer."""
    return _convrot_head_flags(
        q_heads=q_heads,
        head_dim=head_dim,
        group_size=group_size,
        has_input_scale=has_input_scale,
    )[2]


@dataclass(frozen=True, slots=True)
class ConvRotHeadEpiloguePlan:
    """Resolved schedule flags for a head-per-CTA ConvRot INT8 epilogue."""

    use_fused: bool
    needs_stride64: bool
    needs_rot_buf: bool
    use_last_cta: bool
    group_size: int
    h4_groups: int
    q_heads: int
    num_heads_pad: int
    has_static_scale: bool
    accel_backend: Literal["cuda", "hip"]
    use_pdl: bool
    reciprocal_scale: bool
    lds_only_fences: bool

    def reduce_constexprs(self) -> dict[str, object]:
        """Return ConvRot epilogue constexpr kwargs for a head-per-CTA reduce kernel."""
        return {
            "convrot_h4_groups": self.h4_groups,
            "needs_stride64": self.needs_stride64,
            "has_static_scale": self.has_static_scale,
            "use_last_cta_quant": self.use_last_cta,
            "num_heads_pad": self.num_heads_pad,
            "accelerator_backend": self.accel_backend,
            "pdl_launch_dependents": self.use_pdl,
        }

    def quant_launch_kwargs(self) -> dict[str, object]:
        """Return PDL / AMD LDS-fence launch kwargs for the active parallel quant kernel."""
        if not (self.needs_rot_buf and not self.use_last_cta):
            return {}
        if self.use_pdl:
            return {
                "pdl_wait": True,
                "pdl_launch_dependents": True,
                "launch_pdl": True,
            }
        return lds_only_fence_options(self.lds_only_fences, allow=self.needs_stride64)


def plan_convrot_head_epilogue(
    *,
    batch: int,
    seq_q: int,
    q_heads: int,
    head_dim: int,
    group_size: int,
    has_input_scale: bool,
    target: AcceleratorTarget,
    use_last_cta: bool | None = None,
    pdl_max_tokens: int | None = None,
) -> ConvRotHeadEpiloguePlan:
    """Resolve fused head-epilogue mode, cross-head stride-64 flag, last-CTA, and PDL."""
    backend = _select_vendor_backend(target)
    use_fused, needs_stride64, needs_rot_buf = _convrot_head_flags(
        q_heads=q_heads,
        head_dim=head_dim,
        group_size=group_size,
        has_input_scale=has_input_scale,
    )
    total_tokens = batch * seq_q
    # AMD RDNA4 benefits from single-launch last-CTA fusion; NVIDIA prefers parallel quant + PDL.
    resolved_last_cta = (
        (
            backend.prefer_last_cta_head_epilogue
            and needs_rot_buf
            and (total_tokens <= _DEFAULT_LAST_CTA_MAX_TOKENS)
        )
        if use_last_cta is None
        else (needs_rot_buf and use_last_cta)
    )
    pdl_cap = _DEFAULT_PDL_MAX_TOKENS if pdl_max_tokens is None else pdl_max_tokens
    # Gate PDL on the host and emit unconditional PREEXIT (pdl_max_grid_x=0): on Blackwell SM120,
    # predicated `@!P0 PREEXIT` stalls overlap on 512-CTA grids and specializes cubins per q_heads.
    use_pdl = (
        use_fused
        and (not resolved_last_cta)
        and backend.use_pdl(target)
        and (pdl_cap > 0)
        and (total_tokens <= pdl_cap)
    )
    return ConvRotHeadEpiloguePlan(
        use_fused=use_fused,
        needs_stride64=needs_stride64,
        needs_rot_buf=needs_rot_buf,
        use_last_cta=resolved_last_cta,
        group_size=group_size,
        h4_groups=min(group_size, head_dim) if use_fused else 0,
        q_heads=q_heads,
        num_heads_pad=triton.next_power_of_2(q_heads) if resolved_last_cta else 1,
        has_static_scale=use_fused and has_input_scale,
        accel_backend=backend.accelerator_backend,
        use_pdl=use_pdl,
        reciprocal_scale=backend.reciprocal_scale,
        lds_only_fences=backend.lds_only_fences,
    )


@dataclass(frozen=True, slots=True)
class ConvRotHeadEpilogue:
    """Bound head-per-CTA ConvRot epilogue owning plan, scratch, kernel kwargs, and finalizer."""

    plan: ConvRotHeadEpiloguePlan
    reduce_dst: torch.Tensor
    kernel_kwargs: Mapping[str, object]
    _rot_buf: torch.Tensor
    _grp_amax: torch.Tensor
    _static_scale_arg: torch.Tensor
    _final_out: torch.Tensor
    _final_qscale: torch.Tensor
    _input_scale: torch.Tensor | None
    _total_tokens: int
    _head_dim: int

    @classmethod
    def prepare(
        cls,
        query: torch.Tensor,
        *,
        final_out: torch.Tensor,
        final_qscale: torch.Tensor,
        group_size: int,
        input_scale: torch.Tensor | None = None,
        target: AcceleratorTarget | None = None,
        use_last_cta: bool | None = None,
        pdl_max_tokens: int | None = None,
    ) -> ConvRotHeadEpilogue:
        """Plan and allocate scratch buffers/counters for one head-epilogue launch."""
        batch, seq_q, q_heads, head_dim = query.shape
        total_tokens = batch * seq_q
        dev = query.device
        resolved_target = AcceleratorTarget.from_device(dev) if target is None else target
        plan = plan_convrot_head_epilogue(
            batch=batch,
            seq_q=seq_q,
            q_heads=q_heads,
            head_dim=head_dim,
            group_size=group_size,
            has_input_scale=input_scale is not None,
            target=resolved_target,
            use_last_cta=use_last_cta,
            pdl_max_tokens=pdl_max_tokens,
        )
        reduce_dst = (
            torch.empty((batch, seq_q, q_heads, head_dim), dtype=query.dtype, device=dev)
            if (group_size > 0 and not plan.use_fused)
            else final_out
        )
        rot_buf = (
            torch.empty((total_tokens * q_heads, head_dim), dtype=torch.float32, device=dev)
            if plan.needs_rot_buf
            else final_qscale
        )
        grp_amax = (
            torch.empty((total_tokens, q_heads), dtype=torch.float32, device=dev)
            if (plan.needs_rot_buf and not plan.needs_stride64)
            else final_qscale
        )
        static_scale_arg = input_scale if input_scale is not None else final_qscale
        if plan.use_fused:
            done_cnt: torch.Tensor | None = None
            if plan.use_last_cta:
                with device_context(dev):
                    done_cnt = acquire_last_cta_counters(dev, total_tokens)
            kernel_kwargs: Mapping[str, object] = {
                "rot_buf_ptr": rot_buf,
                "grp_amax_ptr": grp_amax,
                "done_cnt_ptr": done_cnt,
                "static_scale_ptr": static_scale_arg,
                "scale_ptr": final_qscale,
                **plan.reduce_constexprs(),
            }
        else:
            kernel_kwargs = _EMPTY_EPILOGUE_KWARGS
        return cls(
            plan=plan,
            reduce_dst=reduce_dst,
            kernel_kwargs=kernel_kwargs,
            _rot_buf=rot_buf,
            _grp_amax=grp_amax,
            _static_scale_arg=static_scale_arg,
            _final_out=final_out,
            _final_qscale=final_qscale,
            _input_scale=input_scale,
            _total_tokens=total_tokens,
            _head_dim=head_dim,
        )

    def finalize(self) -> None:
        """Finish ConvRot INT8 quantization when not already completed inside the head kernel."""
        if self._total_tokens == 0:
            return
        plan = self.plan
        if plan.needs_rot_buf and not plan.use_last_cta:
            recip_scale = plan.reciprocal_scale
            quant_kwargs = plan.quant_launch_kwargs()
            with device_context(self._rot_buf.device):
                if plan.needs_stride64:
                    num_groups = plan.q_heads // 2
                    num_groups_pad = triton.next_power_of_2(num_groups)
                    convrot_quantize_head_stride64_kernel[(self._total_tokens,)](
                        self._rot_buf,
                        self._static_scale_arg,
                        self._final_out,
                        self._final_qscale,
                        num_groups,
                        num_groups_pad=num_groups_pad,
                        has_static_scale=plan.has_static_scale,
                        recip_scale=recip_scale,
                        num_warps=min(8, max(2, num_groups_pad // 2)),
                        **quant_kwargs,
                    )
                    return
                convrot_quantize_head_groups_kernel[(self._total_tokens * plan.q_heads,)](
                    self._rot_buf,
                    self._grp_amax,
                    self._final_out,
                    self._final_qscale,
                    plan.q_heads,
                    num_heads_pad=triton.next_power_of_2(plan.q_heads),
                    head_dim=self._head_dim,
                    recip_scale=recip_scale,
                    num_warps=1,
                    **quant_kwargs,
                )
        elif plan.group_size > 0 and not plan.use_fused:
            in_features = plan.q_heads * self._head_dim
            rotate_quantize_input(
                self.reduce_dst.reshape(self._total_tokens, in_features),
                self._final_out.reshape(self._total_tokens, in_features),
                self._final_qscale.reshape(self._total_tokens),
                plan.group_size,
                input_scale=self._input_scale,
            )


__all__ = [
    "ConvRotHeadEpilogue",
    "ConvRotHeadEpiloguePlan",
    "add_",
    "addmm_",
    "all_reduce_rms_norm_rotate_quantize_input",
    "can_fuse_grouped_in_row",
    "convrot_head_needs_rot_buf",
    "fused_rotate_quantize_input",
    "plan_convrot_head_epilogue",
    "quantize_input",
    "rms_norm_rotate_quantize_input",
    "rotate_quantize_input",
    "split_rotate_quantize_input",
    "use_convrot_pdl",
]
