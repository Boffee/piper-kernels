"""Fused RMSNorm / all-reduce + ConvRot INT8 input preparation launchers."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

import torch
import triton
from torch.fx.experimental.symbolic_shapes import statically_known_true

from piper_kernels._rms_norm.validation import Norm, unpack_input_norm_launch_args
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import warp32_launch_config
from piper_kernels._triton.runtime import cdiv as _cdiv
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.runtime import launch_serialized_kernel as _launch_kernel
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import row_reduction_num_warps

from .dispatch import select_vendor_backend
from .kernels.rms_norm import (
    convrot_int8_all_reduce_rms_norm_rotate_quantize_rows_kernel,
    convrot_int8_rms_norm_rotate_quantize_rows_kernel,
)
from .validation import FUSED_NORM_SINGLE_PASS_MAX_WIDTH

_FUSED_NORM_TWO_PASS_BLOCK_K = 2048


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
        return True, block_g, block_k, row_reduction_num_warps(block_g * block_k)
    if row_width <= FUSED_NORM_SINGLE_PASS_MAX_WIDTH:
        block_k = max(group_size, triton.next_power_of_2(row_width))
        return True, 1, block_k, row_reduction_num_warps(block_k)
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
        resolved,
        rows,
        tile_elems,
        group_size,
        default_num_warps=num_warps,
        num_wgps=device_multiprocessor_count(input_2d.device),
    )
    # Two-pass residual kernels store res_ptr in Pass 1 and reload it in Pass 2; Triton may
    # assign different wave layouts to the store and reload (e.g. non-contiguous row strides),
    # so RDNA4 workgroup barriers must retain store waits and L0 invalidation across CUs.
    # When neither RMSNorm nor dynamic scaling needs Pass 1, the kernel streams in one pass.
    reloads_residual = (
        (not single_pass) and (residual_2d is not None) and (has_rms_norm or input_scale is None)
    )
    backend = select_vendor_backend(resolved)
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
    default_warps = row_reduction_num_warps(block_k)
    # Keep grid=(rows,) for _advance_step; only enable warp32 when the launch preserves 1 CTA/row.
    use_warp32, num_warps, grid_x = warp32_launch_config(
        resolved,
        rows,
        block_k,
        group_size,
        default_num_warps=default_warps,
        num_wgps=device_multiprocessor_count(input_2d.device),
    )
    if grid_x != rows:
        use_warp32 = False
        num_warps = default_warps
    backend = select_vendor_backend(resolved)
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


__all__ = [
    "all_reduce_rms_norm_rotate_quantize_input",
    "rms_norm_rotate_quantize_input",
]
