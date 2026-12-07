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
from piper_kernels.weights.trellis._triton import _decode_stream_flags, decode_int8_kernel

from ._policy import MAX_MULTI_GEMV_PROJS
from ._splitk_reduce import compile_w8a8_splitk_reduce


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
    num_projs: int,
    compile_fn: TritonCompileFn,
) -> None:
    from ._amd.policy import (  # noqa: PLC0415
        select_fused_rotquant_gemv_schedule,
        select_gluon_w8a8_schedule,
        select_int8_gemv_schedule,
        select_multiwarp_gemv_schedule,
    )

    blocks_per_row = input_features // block_size
    int8_gemv_schedule = select_int8_gemv_schedule(
        accel,
        num_sms,
        rows,
        out_features=out_features,
        in_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
    )
    multiwarp_schedule = select_multiwarp_gemv_schedule(
        accel,
        num_sms,
        rows,
        out_features=out_features,
        in_features=input_features,
        block_size=block_size,
        input_dtype=input_dtype,
        is_multi=num_projs > 1,
    )
    if num_projs > 1:
        if multiwarp_schedule is not None:
            from ._amd.gemv_multiwarp import compile_int8_multi_lds_gemv  # noqa: PLC0415

            compiled["gemv_int8_multi_lds"] = compile_int8_multi_lds_gemv(
                target,
                num_projs=num_projs,
                schedule=multiwarp_schedule,
                blocks_per_row=blocks_per_row,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                compile_fn=compile_fn,
            )
        if int8_gemv_schedule is not None and int8_gemv_schedule.split_k == 1:
            from ._amd.gemv_int8 import compile_int8_multi_gemv  # noqa: PLC0415

            compiled["gemv_int8_multi"] = compile_int8_multi_gemv(
                target,
                num_projs=num_projs,
                schedule=int8_gemv_schedule,
                block_size=block_size,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                fast_bpr2=blocks_per_row == 2,
                compile_fn=compile_fn,
            )
        return
    if multiwarp_schedule is not None:
        from ._amd.gemv_multiwarp import compile_int8_multiwarp_gemv  # noqa: PLC0415

        compiled["gemv_int8_multiwarp"] = compile_int8_multiwarp_gemv(
            target,
            schedule=multiwarp_schedule,
            blocks_per_row=blocks_per_row,
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
            compile_fn=compile_fn,
        )
    if int8_gemv_schedule is not None:
        from ._amd.gemv_int8 import compile_int8_gemv  # noqa: PLC0415

        compiled["gemv_int8"] = compile_int8_gemv(
            target,
            schedule=int8_gemv_schedule,
            block_size=block_size,
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
            fast_bpr2=(input_features // block_size) == 2,
            compile_fn=compile_fn,
        )
        if int8_gemv_schedule.split_k > 1:
            compiled["gemv_int8_reduce"] = compile_w8a8_splitk_reduce(
                target,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                explicit_bias_fma=False,
                compile_fn=compile_fn,
            )

    fused_rotquant_schedule = select_fused_rotquant_gemv_schedule(
        accel,
        num_sms,
        rows,
        out_features=out_features,
        in_features=input_features,
        block_size=block_size,
        group_size=block_size,
        input_dtype=input_dtype,
    )
    if fused_rotquant_schedule is not None:
        from ._amd.fused_rotquant_gemv import compile_fused_rotquant_gemv  # noqa: PLC0415

        compiled["fused_rotquant_gemv"] = compile_fused_rotquant_gemv(
            target,
            schedule=fused_rotquant_schedule,
            in_features=input_features,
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
        from ._amd.gluon import compile_gluon_w8a8  # noqa: PLC0415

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
            compiled["gluon_w8a8_reduce"] = compile_w8a8_splitk_reduce(
                target,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                explicit_bias_fma=False,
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
    num_projs: int,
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
    blocks_per_row = input_features // block_size
    if num_projs > 1:
        if gemv_w8a8_schedule is not None and gemv_w8a8_schedule.split_k == 1:
            from ._nvidia.gemv_w8a8 import compile_w8a8_multi_gemv, gemv_has_rem  # noqa: PLC0415

            compiled["gemv_w8a8_multi"] = compile_w8a8_multi_gemv(
                target,
                num_projs=num_projs,
                schedule=gemv_w8a8_schedule,
                block_size=block_size,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                has_rem=gemv_has_rem(blocks_per_row, 1, gemv_w8a8_schedule.warps_k),
                compile_fn=compile_fn,
            )
        return
    if gemv_w8a8_schedule is not None:
        from ._nvidia.gemv_w8a8 import compile_w8a8_gemv, gemv_has_rem  # noqa: PLC0415

        compiled["gemv_w8a8"] = compile_w8a8_gemv(
            target,
            schedule=gemv_w8a8_schedule,
            block_size=block_size,
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
            has_rem=gemv_has_rem(
                blocks_per_row, gemv_w8a8_schedule.split_k, gemv_w8a8_schedule.warps_k
            ),
            compile_fn=compile_fn,
        )
        if gemv_w8a8_schedule.split_k > 1:
            compiled["gluon_w8a8_reduce"] = compile_w8a8_splitk_reduce(
                target,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                explicit_bias_fma=True,
                compile_fn=compile_fn,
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

        compiled["gluon_w8a8"] = compile_gluon_w8a8(
            target,
            schedule=gluon_schedule,
            block_size=block_size,
            input_dtype=input_dtype,
            bias_dtype=bias_dtype,
            compile_fn=compile_fn,
        )
        if gluon_schedule.split_k > 1:
            compiled["gluon_w8a8_reduce"] = compile_w8a8_splitk_reduce(
                target,
                input_dtype=input_dtype,
                bias_dtype=bias_dtype,
                explicit_bias_fma=True,
                compile_fn=compile_fn,
            )


def _compile_decode_kernel(
    target: GPUTarget,
    accel: AcceleratorTarget,
    *,
    block_size: int,
    compile_fn: TritonCompileFn,
) -> triton.compiler.CompiledKernel:
    use_dp4a, use_rdna4_dot4, num_warps = _decode_stream_flags(accel)
    return compile_fn(
        ASTSource(
            decode_int8_kernel,
            {
                "bitstreams": "*u8",
                "block_scales": "*u8",
                "qdata": "*i8",
                "row_offsets": "*i32",
                "num_blocks": "i32",
                "blocks_per_row": "i32",
                "bitstreams_bytes": "i64",
                "row_start": "i32",
            },
            constexprs={
                "tile_steps": block_size,
                "tile_blocks": 4,
                "use_dp4a": use_dp4a,
                "q_u32_aligned": True,
                "use_rdna4_dot4": use_rdna4_dot4,
                "row_indices": None,
                "has_row_indices": False,
            },
        ),
        target,
        {"num_warps": num_warps},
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
    num_projs: int = 1,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> dict[str, triton.compiler.CompiledKernel]:
    """Compile production Trellis W8A8 linear kernels (vendor Gluon or INT8 scratch decode)."""
    if rows <= 0 or out_features <= 0 or input_features <= 0 or num_sms <= 0:
        raise ValueError("Workload dimensions and SM count must be positive integers")
    if not 1 <= num_projs <= MAX_MULTI_GEMV_PROJS:
        raise ValueError(f"num_projs must be in 1..{MAX_MULTI_GEMV_PROJS}, got {num_projs}")
    validate_block_size(block_size)
    if input_features % block_size:
        raise ValueError(
            f"input_features {input_features} must be divisible by block_size {block_size}"
        )
    if input_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported Trellis input dtype: {input_dtype}")
    if bias_dtype is not None and bias_dtype not in TRITON_FLOAT_POINTER_TYPES:
        raise ValueError(f"Unsupported Trellis bias dtype: {bias_dtype}")

    accel = AcceleratorTarget.from_compiler_target(target)
    compiled: dict[str, triton.compiler.CompiledKernel] = {}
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
            num_projs=num_projs,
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
            num_projs=num_projs,
            compile_fn=compile_fn,
        )
    if not compiled and num_projs == 1:
        compiled["decode"] = _compile_decode_kernel(
            target, accel, block_size=block_size, compile_fn=compile_fn
        )
    return compiled


__all__ = ["compile_trellis_kernels"]
