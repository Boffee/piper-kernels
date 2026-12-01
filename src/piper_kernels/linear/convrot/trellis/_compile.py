"""Offline multi-target ISA compilation for ConvRot Trellis linear kernels."""

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.trellis._layout import (
    TrellisLayout,
    default_layout_for_block_size,
    validate_block_size,
)

from ._policy import select_schedule
from .triton import REDUCE_BLOCK_N, trellis_gemv_splitk_kernel, trellis_splitk_reduce_kernel


def _compile_amd_kernels(  # noqa: PLR0913
    target: GPUTarget,
    accel: AcceleratorTarget,
    compiled: dict[str, triton.compiler.CompiledKernel],
    *,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    effective_bytes: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    variable_rows: bool,
    num_sms: int,
    compile_fn: TritonCompileFn,
) -> None:
    from ._amd.policy import (  # noqa: PLC0415
        select_gluon_w8a8_schedule,
        select_int8_gemv_schedule,
    )

    int8_gemv_schedule = select_int8_gemv_schedule(
        accel,
        num_sms,
        rows,
        out_features=out_features,
        in_features=input_features,
        block_size=block_size,
        bytes_per_block=effective_bytes,
        input_dtype=input_dtype,
        variable_rows=variable_rows,
    )
    if int8_gemv_schedule is not None:
        from ._amd.gemv_int8 import compile_int8_gemv  # noqa: PLC0415

        compiled["gemv_int8"] = compile_int8_gemv(
            target,
            schedule=int8_gemv_schedule,
            block_size=block_size,
            layout=layout,
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
            variable_rows=variable_rows,
            compile_fn=compile_fn,
        )
        if int8_gemv_schedule.split_k > 1:
            from ._amd.gluon import compile_gluon_w8a8_reduce  # noqa: PLC0415

            compiled["gemv_int8_reduce"] = compile_gluon_w8a8_reduce(
                target,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                compile_fn=compile_fn,
            )

    gluon_schedule = select_gluon_w8a8_schedule(
        accel,
        rows,
        out_features=out_features,
        in_features=input_features,
        block_size=block_size,
        bytes_per_block=effective_bytes,
        variable_rows=variable_rows,
        num_sms=num_sms,
    )
    if gluon_schedule is not None:
        from ._amd.gluon import compile_gluon_w8a8, compile_gluon_w8a8_reduce  # noqa: PLC0415

        compiled["gluon_w8a8"] = compile_gluon_w8a8(
            target,
            schedule=gluon_schedule,
            out_features=out_features,
            input_features=input_features,
            block_size=block_size,
            layout=layout,
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
            rows=rows,
            variable_rows=variable_rows,
            compile_fn=compile_fn,
        )
        if gluon_schedule.split_k > 1:
            compiled["gluon_w8a8_reduce"] = compile_gluon_w8a8_reduce(
                target,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                compile_fn=compile_fn,
            )


def _compile_nvidia_kernels(  # noqa: PLR0913
    target: GPUTarget,
    accel: AcceleratorTarget,
    compiled: dict[str, triton.compiler.CompiledKernel],
    *,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    effective_bytes: int,
    layout: TrellisLayout,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    variable_rows: bool,
    num_sms: int,
    compile_fn: TritonCompileFn,
    compile_reduce: Callable[[], triton.compiler.CompiledKernel],
) -> None:
    from ._nvidia.policy import (  # noqa: PLC0415
        select_fp16_gemv_schedule,
        select_gluon_w8a8_schedule,
    )

    fp16_schedule = select_fp16_gemv_schedule(
        accel,
        num_sms,
        rows,
        out_features=out_features,
        in_features=input_features,
        block_size=block_size,
        bytes_per_block=effective_bytes,
        input_dtype=input_dtype,
        variable_rows=variable_rows,
    )
    if fp16_schedule is not None:
        from ._nvidia.gemv_fp16 import compile_fp16_gemv  # noqa: PLC0415

        compiled["gemv_fp16"] = compile_fp16_gemv(
            target,
            schedule=fp16_schedule,
            block_size=block_size,
            layout=layout,
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
            compile_fn=compile_fn,
        )
        if fp16_schedule.split_k > 1 and "reduce" not in compiled:
            compiled["reduce"] = compile_reduce()

    gluon_schedule = select_gluon_w8a8_schedule(
        accel,
        num_sms,
        rows,
        out_features=out_features,
        in_features=input_features,
        block_size=block_size,
        bytes_per_block=effective_bytes,
        variable_rows=variable_rows,
    )
    if gluon_schedule is not None:
        from ._nvidia.gluon import compile_gluon_w8a8  # noqa: PLC0415

        compiled.update(
            compile_gluon_w8a8(
                target,
                schedule=gluon_schedule,
                block_size=block_size,
                layout=layout,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                compile_fn=compile_fn,
            )
        )


def compile_trellis_kernels(  # noqa: PLR0913
    target: GPUTarget,
    *,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    variable_rows: bool = False,
    bytes_per_block: int | None = None,
    num_sms: int = 64,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> dict[str, triton.compiler.CompiledKernel]:
    """Compile production Trellis GEMV, Split-K reduce, and vendor Gluon kernels."""
    if rows <= 0 or out_features <= 0 or input_features <= 0 or num_sms <= 0:
        raise ValueError("Workload dimensions and SM count must be positive integers")
    validate_block_size(block_size)
    if input_features % block_size:
        raise ValueError(
            f"input_features {input_features} must be divisible by block_size {block_size}"
        )
    if input_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported Trellis input dtype: {input_dtype}")
    if bias_dtype is not None and bias_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported Trellis bias dtype: {bias_dtype}")

    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    has_bias = bias_dtype is not None
    bias_signature = (
        {} if bias_dtype is None else {"bias_ptr": TRITON_FLOAT_POINTER_TYPES[bias_dtype]}
    )
    bias_constexpr: dict[str, object] = {"bias_ptr": None} if bias_dtype is None else {}
    blocks_per_row = input_features // block_size
    layout = default_layout_for_block_size(block_size, bytes_per_block)
    effective_bytes = layout.bytes_per_block
    weight_bytes = out_features * blocks_per_row * effective_bytes
    needs_w2 = True if variable_rows else (layout.block_bits > 5 * layout.block_size)

    tile_steps = triton.next_power_of_2(block_size)
    accel = AcceleratorTarget.from_compiler_target(target)
    schedule = select_schedule(
        accel,
        num_sms,
        rows,
        out_features,
        blocks_per_row,
        weight_bytes,
    )
    is_splitk = schedule.split_k > 1
    exact_pow2 = block_size == tile_steps
    has_tail_bytes = (weight_bytes % 4) != 0 or variable_rows
    ptr_aligned = True

    gemv_signature: dict[str, str] = {
        "x_rot_ptr": "*fp32",
        "bitstreams_ptr": "*u8",
        "block_scales_ptr": "*u8",
        "row_scale_ptr": "*fp32",
        **bias_signature,
        "output_ptr": "*fp32" if is_splitk else out_ty,
        "rows": "i32",
        "out_features": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "block_size": "i32",
        "step_bits": "i32",
        "num_wide_steps": "i32",
        "bytes_per_block": "i32",
        "stride_xm": "i32",
        "stride_om": "i32",
        "split_k": "i32",
    }
    gemv_constexprs: dict[str, object] = {
        **bias_constexpr,
        "tile_steps": tile_steps,
        "block_m": schedule.block_m,
        "block_n": schedule.block_n,
        "is_splitk": is_splitk,
        "variable_rows": variable_rows,
        "exact_pow2": exact_pow2,
        "has_bias": has_bias,
        "needs_w2": needs_w2,
        "use_dp4a": schedule.use_dp4a,
        "use_sad_u8": schedule.use_sad_u8,
        "split_x_loads": schedule.split_x_loads,
        "has_tail_bytes": has_tail_bytes,
        "ptr_aligned": ptr_aligned,
        "x_mul4": (block_size % 4 == 0 and input_features % 4 == 0),
        "unroll_k": schedule.unroll_k,
    }
    if variable_rows:
        gemv_signature["row_offsets_ptr"] = "*i32"
    else:
        gemv_constexprs["row_offsets_ptr"] = None

    gemv_attrs = {
        (trellis_gemv_splitk_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in (
            "x_rot_ptr",
            "bitstreams_ptr",
            "block_scales_ptr",
            "row_scale_ptr",
            "output_ptr",
        )
    }
    compile_options: dict[str, object] = {
        "num_warps": schedule.num_warps,
        "num_stages": schedule.num_stages,
    }
    compiled: dict[str, triton.compiler.CompiledKernel] = {
        "gemv": compile_fn(
            ASTSource(
                trellis_gemv_splitk_kernel,
                gemv_signature,
                attrs=gemv_attrs,
                constexprs=gemv_constexprs,
            ),
            target,
            compile_options,
        )
    }

    def compile_reduce() -> triton.compiler.CompiledKernel:
        return compile_fn(
            ASTSource(
                trellis_splitk_reduce_kernel,
                {
                    "partial_ptr": "*fp32",
                    "row_scale_ptr": "*fp32",
                    **bias_signature,
                    "output_ptr": out_ty,
                    "rows": "i32",
                    "out_features": "i32",
                    "split_k": "i32",
                },
                constexprs={
                    **bias_constexpr,
                    "block_n": REDUCE_BLOCK_N,
                    "has_bias": has_bias,
                },
            ),
            target,
            {"num_warps": 4},
        )

    if is_splitk:
        compiled["reduce"] = compile_reduce()
    if accel.is_amd_hip:
        _compile_amd_kernels(
            target,
            accel,
            compiled,
            rows=rows,
            out_features=out_features,
            input_features=input_features,
            block_size=block_size,
            effective_bytes=effective_bytes,
            layout=layout,
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
            variable_rows=variable_rows,
            num_sms=num_sms,
            compile_fn=compile_fn,
        )
    elif accel.is_nvidia_cuda:
        _compile_nvidia_kernels(
            target,
            accel,
            compiled,
            rows=rows,
            out_features=out_features,
            input_features=input_features,
            block_size=block_size,
            effective_bytes=effective_bytes,
            layout=layout,
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
            variable_rows=variable_rows,
            num_sms=num_sms,
            compile_fn=compile_fn,
            compile_reduce=compile_reduce,
        )
    return compiled


__all__ = ["compile_trellis_kernels"]
