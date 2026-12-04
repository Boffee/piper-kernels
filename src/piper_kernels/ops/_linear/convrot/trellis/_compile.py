"""Offline multi-target ISA compilation for ConvRot Trellis linear kernels."""

from __future__ import annotations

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
from piper_kernels.weights.trellis._layout import validate_block_size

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
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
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
        input_dtype=input_dtype,
    )
    if int8_gemv_schedule is not None:
        from ._amd.gemv_int8 import compile_int8_gemv  # noqa: PLC0415

        compiled["gemv_int8"] = compile_int8_gemv(
            target,
            schedule=int8_gemv_schedule,
            block_size=block_size,
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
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
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
            rows=rows,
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
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    num_sms: int,
    compile_fn: TritonCompileFn,
) -> None:
    from ._nvidia.policy import (  # noqa: PLC0415
        select_gluon_w8a8_schedule,
        select_w8a8_gemv_schedule,
    )

    gemv_w8a8_schedule = select_w8a8_gemv_schedule(
        accel,
        num_sms,
        rows,
        out_features=out_features,
        in_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
    )
    if gemv_w8a8_schedule is not None:
        from ._nvidia.gemv_w8a8 import compile_w8a8_gemv  # noqa: PLC0415

        compiled.update(
            compile_w8a8_gemv(
                target,
                schedule=gemv_w8a8_schedule,
                block_size=block_size,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                compile_fn=compile_fn,
            )
        )

    gluon_schedule = select_gluon_w8a8_schedule(
        accel,
        num_sms,
        rows,
        out_features=out_features,
        in_features=input_features,
        block_size=block_size,
    )
    if gluon_schedule is not None:
        from ._nvidia.gluon import compile_gluon_w8a8  # noqa: PLC0415

        compiled.update(
            compile_gluon_w8a8(
                target,
                schedule=gluon_schedule,
                block_size=block_size,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                compile_fn=compile_fn,
            )
        )


def compile_trellis_kernels(
    target: GPUTarget,
    *,
    rows: int,
    out_features: int,
    input_features: int,
    block_size: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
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
    effective_bytes = ((4 * block_size + 31) // 32) * 4
    weight_bytes = out_features * blocks_per_row * effective_bytes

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

    gemv_signature: dict[str, str] = {
        "x_rot_ptr": "*fp32",
        "bitstreams_ptr": "*u8",
        "block_scales_ptr": "*u8",
        "row_scale_ptr": "*fp32",
        **bias_signature,
        "row_offsets_ptr": "*i32",
        "output_ptr": "*fp32" if is_splitk else out_ty,
        "rows": "i32",
        "out_features": "i32",
        "blocks_per_row": "i32",
        "bitstreams_bytes": "i64",
        "block_size": "i32",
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
        "exact_pow2": exact_pow2,
        "has_bias": has_bias,
        "use_dp4a": schedule.use_dp4a,
        "use_sad_u8": schedule.use_sad_u8,
        "split_x_loads": schedule.split_x_loads,
        "x_mul4": (block_size % 4 == 0 and input_features % 4 == 0),
        "unroll_k": schedule.unroll_k,
    }

    gemv_attrs = {
        (trellis_gemv_splitk_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in (
            "x_rot_ptr",
            "bitstreams_ptr",
            "block_scales_ptr",
            "row_scale_ptr",
            "row_offsets_ptr",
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
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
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
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
            num_sms=num_sms,
            compile_fn=compile_fn,
        )
    return compiled


__all__ = ["compile_trellis_kernels"]
