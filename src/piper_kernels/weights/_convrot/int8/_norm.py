"""Fused normalization / all-reduce + ConvRot INT8 input preparation launchers."""

# Triton JITFunction grid launches pass constexprs and compiler kwargs dynamically.
# pyright: reportArgumentType=false, reportCallIssue=false

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
from torch.fx.experimental.symbolic_shapes import statically_known_true

from piper_kernels._norm import ModLaunchPlan, plan_mod_launch
from piper_kernels._norm.validation import InputNormLaunchArgs, Norm, unpack_input_norm_launch_args
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.grid import warp32_launch_config
from piper_kernels._triton.runtime import cdiv as _cdiv
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.runtime import launch_serialized_kernel as _launch_kernel
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels._tuning import row_reduction_num_warps

from ._backend import select_vendor_backend
from .kernels.norm import (
    convrot_int8_all_reduce_norm_rotate_quantize_rows_kernel,
    convrot_int8_norm_rotate_quantize_rows_kernel,
)
from .validation import FUSED_NORM_SINGLE_PASS_MAX_WIDTH

_FUSED_NORM_TWO_PASS_BLOCK_K = 2048


class _UnpackedNormArgs(NamedTuple):
    has_norm: bool
    is_layer_norm: bool
    weight: torch.Tensor | None
    bias: torch.Tensor | None
    gate: torch.Tensor | None
    eps: float
    weight_offset: float
    gate_is_sigmoid: bool
    norm_before_gate: bool
    in_args: InputNormLaunchArgs
    mod: ModLaunchPlan
    is_grouped: bool
    num_groups: int
    group_dim_raw: int | torch.SymInt
    group_dim: int
    sw_group: int | torch.SymInt
    sw: int | torch.SymInt
    sb_group: int | torch.SymInt
    sb: int | torch.SymInt
    affine_unit_stride: bool


def _resolve_opt(tensor: torch.Tensor | None, resolve_views: bool) -> torch.Tensor | None:
    if tensor is None or not resolve_views:
        return tensor
    return torch.resolve_neg(torch.resolve_conj(tensor))


def _unpack_fused_norm_args(
    input_2d: torch.Tensor,
    *,
    norm: Norm | None,
    input_norm: Norm | None,
    gate_2d: torch.Tensor | None,
    gate_type: str | None,
    mod_plan: ModLaunchPlan | None,
    resolve_views: bool,
) -> _UnpackedNormArgs:
    """Resolve ``norm``, ``input_norm``, group strides, and modulation for ConvRot norm kernels."""
    rows, row_width = input_2d.shape
    row_width_int = int(row_width)
    in_args = unpack_input_norm_launch_args(input_norm, input_2d, resolve_views=resolve_views)
    resolved_mod = (
        mod_plan
        if mod_plan is not None
        else plan_mod_launch(norm, (rows,), input_2d, resolve_views=resolve_views)
    )
    assert resolved_mod is not None
    has_norm = norm is not None
    weight = _resolve_opt(None if norm is None else norm._weight, resolve_views)
    bias = _resolve_opt(None if norm is None else norm._bias, resolve_views)
    gate = _resolve_opt(gate_2d, resolve_views)
    eff_gate_type = (
        gate_type if gate_type is not None else ("sigmoid" if norm is None else norm._gate_type)
    )
    affine_ref = None if norm is None else norm._affine_ref
    is_grouped = affine_ref is not None and affine_ref.ndim == 2
    if is_grouped:
        assert affine_ref is not None
        group_dim_raw: int | torch.SymInt = affine_ref.shape[1]
        num_groups = int(affine_ref.shape[0])
        group_dim = int(group_dim_raw)
        sw_group: int | torch.SymInt = weight.stride(0) if weight is not None else 0
        sw: int | torch.SymInt = weight.stride(1) if weight is not None else 0
        sb_group: int | torch.SymInt = bias.stride(0) if bias is not None else 0
        sb: int | torch.SymInt = bias.stride(1) if bias is not None else 0
    else:
        group_dim_raw, num_groups, group_dim = row_width, 1, row_width_int
        sw_group, sb_group = 0, 0
        sw = weight.stride(0) if weight is not None else 0
        sb = bias.stride(0) if bias is not None else 0
    affine_unit_stride = (
        (not in_args.has_weight or in_args.is_unit_stride)
        and (not in_args.has_bias or in_args.bias_is_unit_stride)
        and (weight is None or bool(statically_known_true(sw == 1)))
        and (bias is None or bool(statically_known_true(sb == 1)))
    )
    return _UnpackedNormArgs(
        has_norm=has_norm,
        is_layer_norm=has_norm and norm is not None and norm.name == "layer",
        weight=weight,
        bias=bias,
        gate=gate,
        eps=1e-6 if norm is None else norm._eps_value,
        weight_offset=0.0 if norm is None else norm._weight_offset_value,
        gate_is_sigmoid=eff_gate_type == "sigmoid",
        norm_before_gate=True if norm is None else norm._norm_before_gate,
        in_args=in_args,
        mod=resolved_mod,
        is_grouped=is_grouped,
        num_groups=num_groups,
        group_dim_raw=group_dim_raw,
        group_dim=group_dim,
        sw_group=sw_group,
        sw=sw,
        sb_group=sb_group,
        sb=sb,
        affine_unit_stride=affine_unit_stride,
    )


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
    unpacked: _UnpackedNormArgs,
    *,
    tensors: tuple[torch.Tensor | None, ...],
    gate_broadcast_width: int = 1,
) -> bool:
    """Return whether every active 2-D tensor has row stride equal to its logical width."""
    if not all(t is None or bool(statically_known_true(t.stride(0) == row_width)) for t in tensors):
        return False
    if unpacked.gate is not None:
        gate_row_width = (
            row_width if gate_broadcast_width == 1 else (row_width // gate_broadcast_width)
        )
        if not bool(statically_known_true(unpacked.gate.stride(0) == gate_row_width)):
            return False
    if unpacked.is_grouped:
        for t in (unpacked.weight, unpacked.bias):
            if t is not None and not bool(
                statically_known_true(t.stride(0) == unpacked.group_dim_raw)
            ):
                return False
    return True


def _resolve_fused_norm_buffers(
    input_2d: torch.Tensor,
    gate_2d: torch.Tensor | None,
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
    if gate_2d is not None:
        expected_gate_cols = row_width_int // gate_broadcast_width
        if gate_2d.ndim != 2 or gate_2d.shape != (rows, expected_gate_cols):
            raise ValueError(
                f"gate_2d must have shape ({rows}, {expected_gate_cols}), "
                f"got {tuple(gate_2d.shape)}"
            )
        if expected_gate_cols > 1 and gate_2d.stride(1) != 1:
            raise ValueError("gate_2d inner dimension must be contiguous")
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


def norm_rotate_quantize_input(  # noqa: PLR0913 - fused norm+prep launcher
    input_2d: torch.Tensor,
    group_size: int,
    *,
    norm: Norm | None = None,
    residual_2d: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    gate_2d: torch.Tensor | None = None,
    gate_type: str | None = None,
    gate_broadcast_width: int = 1,
    mod_plan: ModLaunchPlan | None = None,
    mod_row_offset: int = 0,
    norm_out_2d: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    grouped_in_row: bool = False,
    out: tuple[torch.Tensor, torch.Tensor] | None = None,
    target: AcceleratorTarget | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused ``(input_norm + residual_add +) (norm +) (gate | mod +) ConvRot + INT8``."""
    resolved = AcceleratorTarget.from_device(input_2d.device) if target is None else target
    rows, row_width = input_2d.shape
    row_width_int = int(row_width)
    q_out, scale_out = _resolve_fused_norm_buffers(input_2d, gate_2d, gate_broadcast_width, out)
    if isinstance(rows, int) and rows == 0:
        return q_out, scale_out

    is_compiling = torch.compiler.is_compiling()
    u = _unpack_fused_norm_args(
        input_2d,
        norm=norm,
        input_norm=input_norm,
        gate_2d=gate_2d,
        gate_type=gate_type,
        mod_plan=mod_plan,
        resolve_views=is_compiling,
    )
    single_pass, block_g, block_k, num_warps = _select_fused_norm_schedule(
        row_width_int, u.num_groups, u.group_dim, group_size, grouped_in_row=grouped_in_row
    )
    if not single_pass and (
        u.is_layer_norm or u.in_args.is_layer_norm or u.mod.has_scale or u.mod.has_shift
    ):
        raise ValueError(
            "fused ConvRot INT8 LayerNorm / AdaLN requires row_width <= "
            f"{FUSED_NORM_SINGLE_PASS_MAX_WIDTH}, got {row_width_int}"
        )

    static_scale = _resolve_opt(input_scale, is_compiling)
    all_row_contiguous = _all_rows_contiguous(
        row_width,
        u,
        tensors=(input_2d, residual_2d, norm_out_2d),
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
    # Two-pass residual kernels store res_ptr in Pass 1 and reload it in Pass 2; RDNA4 workgroup
    # barriers must keep global store waits + L0 invalidation when reloading residual.
    reloads_residual = (
        (not single_pass) and (residual_2d is not None) and (u.has_norm or static_scale is None)
    )
    backend = select_vendor_backend(resolved)
    compiler_options = lds_only_fence_options(backend.lds_only_fences, allow=not reloads_residual)

    # Pass already-mutated q_out/scale_out for unused outputs so Dynamo never marks inputs mutated.
    with device_context(input_2d.device):
        convrot_int8_norm_rotate_quantize_rows_kernel[(grid_x,)](
            input_2d,
            residual_2d if residual_2d is not None else q_out,
            u.weight if u.weight is not None else input_2d,
            u.bias if u.bias is not None else input_2d,
            u.gate if u.gate is not None else input_2d,
            u.mod.scale,
            u.mod.shift,
            u.mod.indices,
            norm_out_2d if norm_out_2d is not None else q_out,
            q_out,
            scale_out,
            static_scale if static_scale is not None else scale_out,
            rows,
            row_width_int,
            u.num_groups,
            u.group_dim,
            u.mod.num_cond,
            input_2d.stride(0),
            residual_2d.stride(0) if residual_2d is not None else row_width_int,
            u.sw_group,
            u.sw,
            u.sb_group,
            u.sb,
            u.gate.stride(0) if u.gate is not None else row_width_int,
            u.mod.scale_row_stride,
            u.mod.shift_row_stride,
            u.mod.repeat,
            u.mod.period,
            norm_out_2d.stride(0) if norm_out_2d is not None else row_width_int,
            u.eps,
            u.weight_offset,
            u.mod.scale_offset,
            u.in_args.weight,
            u.in_args.stride,
            u.in_args.bias,
            u.in_args.bias_stride,
            u.in_args.eps,
            u.in_args.weight_offset,
            mod_row_offset,
            group_size=group_size,
            has_residual=residual_2d is not None,
            has_norm=u.has_norm,
            is_layer_norm=u.is_layer_norm,
            has_norm_weight=u.weight is not None,
            has_norm_bias=u.bias is not None,
            is_grouped_affine=u.is_grouped,
            grouped_in_row=grouped_in_row,
            has_norm_gate=u.gate is not None,
            gate_is_sigmoid=u.gate_is_sigmoid,
            has_mod_scale=u.has_norm and u.mod.has_scale,
            has_mod_shift=u.has_norm and u.mod.has_shift,
            mod_is_indexed=u.mod.is_indexed,
            mod_python_indexing=u.mod.python_indexing,
            mod_has_repeat=u.mod.has_repeat,
            mod_has_period=u.mod.has_period,
            has_norm_out=u.has_norm and norm_out_2d is not None,
            has_static_scale=static_scale is not None,
            single_pass=single_pass,
            block_g=block_g,
            block_k=block_k,
            accelerator_backend=resolved.backend,
            reciprocal_scale=backend.reciprocal_scale,
            all_row_contiguous=all_row_contiguous,
            gate_broadcast_width=gate_broadcast_width,
            use_warp32=use_warp32,
            pdl_launch_dependents=backend.use_pdl(resolved),
            norm_before_gate=u.norm_before_gate,
            has_input_norm=u.in_args.has_input_norm,
            input_norm_is_layer=u.in_args.is_layer_norm,
            has_input_norm_weight=u.in_args.has_weight,
            has_input_norm_bias=u.in_args.has_bias,
            affine_unit_stride=u.affine_unit_stride,
            num_warps=num_warps,
            **compiler_options,
        )
    return q_out, scale_out


def all_reduce_norm_rotate_quantize_input(  # noqa: PLR0913 - fused collective+prep launcher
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
    norm: Norm | None = None,
    residual_2d: torch.Tensor | None = None,
    input_norm: Norm | None = None,
    gate_2d: torch.Tensor | None = None,
    mod_plan: ModLaunchPlan | None = None,
    norm_out_2d: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    target: AcceleratorTarget | None = None,
    warmup_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch 1-CTA/row fused ``all_reduce + sandwich norm + gate/AdaLN + ConvRot + INT8``."""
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
    # Keep grid=(rows,) for _advance_step; only enable warp32 when launch preserves 1 CTA/row.
    use_warp32, num_warps, grid_x = warp32_launch_config(
        resolved,
        rows,
        block_k,
        group_size,
        default_num_warps=default_warps,
        num_wgps=device_multiprocessor_count(input_2d.device),
    )
    if grid_x != rows:
        use_warp32, num_warps = False, default_warps
    backend = select_vendor_backend(resolved)
    is_vec16 = (input_2d.data_ptr() % 16 == 0) and (row_width_int % vec_elems == 0)
    row_units = row_width_int // vec_elems if is_vec16 else row_width_int
    slot_units = slot_elems // vec_elems if is_vec16 else slot_elems

    u = _unpack_fused_norm_args(
        input_2d,
        norm=norm,
        input_norm=input_norm,
        gate_2d=gate_2d,
        gate_type=None,
        mod_plan=mod_plan,
        resolve_views=False,
    )
    _launch_kernel(
        convrot_int8_all_reduce_norm_rotate_quantize_rows_kernel,
        device=input_2d.device,
        grid=(rows,),
        args=(
            input_2d,
            residual_2d if residual_2d is not None else q_out,
            u.weight if u.weight is not None else input_2d,
            u.bias if u.bias is not None else input_2d,
            u.gate if u.gate is not None else input_2d,
            u.mod.scale,
            u.mod.shift,
            u.mod.indices,
            norm_out_2d if norm_out_2d is not None else q_out,
            q_out,
            scale_out,
            input_scale if input_scale is not None else scale_out,
            data_ptrs,
            flag_ptrs,
            state,
            rank,
            rows,
            int(u.mod.num_cond),
            row_units,
            slot_units,
            row_slot_units,
            flag_row_stride,
            residual_2d.stride(0) if residual_2d is not None else row_width_int,
            int(u.sw),
            int(u.sb),
            u.gate.stride(0) if u.gate is not None else row_width_int,
            int(u.mod.scale_row_stride),
            int(u.mod.shift_row_stride),
            int(u.mod.repeat),
            int(u.mod.period),
            norm_out_2d.stride(0) if norm_out_2d is not None else row_width_int,
            u.eps,
            u.weight_offset,
            u.mod.scale_offset,
            timeout_ns,
            u.in_args.weight,
            u.in_args.stride,
            u.in_args.bias,
            u.in_args.bias_stride,
            u.in_args.eps,
            u.in_args.weight_offset,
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
            "has_norm": u.has_norm,
            "is_layer_norm": u.is_layer_norm,
            "has_norm_weight": u.weight is not None,
            "has_norm_bias": u.bias is not None,
            "has_norm_gate": u.has_norm and u.gate is not None,
            "gate_is_sigmoid": u.gate_is_sigmoid,
            "has_mod_scale": u.has_norm and u.mod.has_scale,
            "has_mod_shift": u.has_norm and u.mod.has_shift,
            "mod_is_indexed": u.mod.is_indexed,
            "mod_python_indexing": u.mod.python_indexing,
            "mod_has_repeat": u.mod.has_repeat,
            "mod_has_period": u.mod.has_period,
            "has_norm_out": u.has_norm and norm_out_2d is not None,
            "has_static_scale": input_scale is not None,
            "accelerator_backend": resolved.backend,
            "reciprocal_scale": backend.reciprocal_scale,
            "use_warp32": use_warp32,
            "pdl_launch_dependents": backend.use_pdl(resolved),
            "norm_before_gate": u.norm_before_gate,
            "has_input_norm": u.in_args.has_input_norm,
            "input_norm_is_layer": u.in_args.is_layer_norm,
            "has_input_norm_weight": u.in_args.has_weight,
            "has_input_norm_bias": u.in_args.has_bias,
            "affine_unit_stride": u.affine_unit_stride,
        },
        num_warps=num_warps,
        warmup_only=warmup_only,
    )
    return q_out, scale_out


__all__ = [
    "all_reduce_norm_rotate_quantize_input",
    "norm_rotate_quantize_input",
]
