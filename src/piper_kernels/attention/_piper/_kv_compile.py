"""Offline Triton/Gluon compile harnesses for dense RDNA4 quantization and LSE merge."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol

import torch
import triton
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from ._lse_merge import (
    MAX_MERGE_WAVES,
    MERGE_STRIDE_FIELDS,
    REDUCE_NUM_WARPS,
    _merge_two_attention_waves_kernel,
)

_KEY_DIV16_BASE = frozenset(
    {
        "output_ptr",
        "scale_ptr",
        "center_ptr",
        "stride_ob",
        "stride_oh",
        "stride_on",
        "stride_ch",
    }
)
_VALUE_DIV16_BASE = frozenset(
    {
        "output_ptr",
        "scale_multiplier_ptr",
        "log_scale_ptr",
        "value_mean_ptr",
        "stride_ob",
        "stride_oh",
        "stride_mh",
        "stride_ch",
    }
)


def compile_pointer_attrs(
    arg_names: list[str],
    signature: dict[str, str],
    *,
    div16_names: frozenset[str] = frozenset(),
    all_strides_div16: bool = False,
    pointer_range_32: bool = True,
) -> dict[tuple[int, ...], list[list[object]]]:
    """Attach live pointer divisibility/range attrs and selected stride attrs."""
    ptr_attrs: list[list[object]] = [["tt.divisibility", 16]]
    if pointer_range_32:
        ptr_attrs.append(["tt.pointer_range", 32])
    attrs: dict[tuple[int, ...], list[list[object]]] = {}
    for idx, name in enumerate(arg_names):
        ty = signature.get(name)
        if isinstance(ty, str) and ty.startswith("*"):
            attrs[(idx,)] = list(ptr_attrs)
        elif ty is not None and (
            name in div16_names or (all_strides_div16 and name.startswith("stride_"))
        ):
            attrs[(idx,)] = [["tt.divisibility", 16]]
    return attrs


def validate_kv_compile_args(dtype: torch.dtype, head_dim: int) -> str:
    """Validate offline compile dtype/head_dim and return the Triton pointer dtype stem."""
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"dtype must be float16 or bfloat16, got {dtype}")
    if head_dim not in (64, 128):
        raise ValueError(f"head_dim must be 64 or 128, got {head_dim}")
    return "bf16" if dtype is torch.bfloat16 else "fp16"


class _JitKernel(Protocol):
    arg_names: list[str]


def build_kernel_source(
    kernel: _JitKernel,
    *,
    constants: dict[str, object],
    overrides: dict[str, str],
    attrs: Mapping[tuple[int, ...], object] | None = None,
    gluon: bool = False,
    div16_names: frozenset[str] = frozenset(),
    all_strides_div16: bool = False,
    pointer_range_32: bool = True,
) -> object:
    """Construct a Triton ASTSource or GluonASTSource with i32 defaults and pointer attrs."""
    arg_names: list[str] = list(kernel.arg_names)
    sig: dict[str, str] = {name: "i32" for name in arg_names if name not in constants}
    sig.update(overrides)
    resolved_attrs: Any = (
        compile_pointer_attrs(
            arg_names,
            sig,
            div16_names=div16_names,
            all_strides_div16=all_strides_div16,
            pointer_range_32=pointer_range_32,
        )
        if attrs is None
        else attrs
    )
    jit_fn: Any = kernel
    if gluon:
        return GluonASTSource(jit_fn, sig, constexprs=constants, attrs=resolved_attrs)
    return ASTSource(jit_fn, sig, constexprs=constants, attrs=resolved_attrs)


def compile_amd_dense_quantize_kernels(
    target: object,
    *,
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 128,
    mask_heads: bool = False,
    compile_fn: Callable[[object, object, dict[str, object]], object] | None = None,
) -> tuple[object, object]:
    """Offline-compile dense RDNA4 K1024 and V1024 Gluon preparation kernels."""
    from piper_kernels.attention._kernels.piper._amd import (  # noqa: PLC0415
        quantization as amd_quantization,
    )

    triton_dtype = validate_kv_compile_args(dtype, head_dim)
    compiler = triton.compile if compile_fn is None else compile_fn
    key_source = build_kernel_source(
        amd_quantization._prepare_key_k1024_kernel,
        constants={
            "scatter_slots": False,
            "head_dim": head_dim,
            "has_key_lengths": False,
            "mask_heads": mask_heads,
            "aligned_16b": True,
        },
        overrides={
            "key_ptr": f"*{triton_dtype}",
            "output_ptr": "*i8",
            "scale_ptr": "*fp32",
            "center_ptr": "*fp32",
            "slot_ids_ptr": "*i32",
        },
        gluon=True,
        div16_names=_KEY_DIV16_BASE
        | {"stride_cb", "stride_kb", "stride_kh", "stride_kn", "stride_sh"},
    )
    value_source = build_kernel_source(
        amd_quantization._prepare_value_k1024_kernel,
        constants={
            "scale_by_p_range": True,
            "scatter_slots": False,
            "head_dim": head_dim,
            "has_key_lengths": False,
            "mask_heads": mask_heads,
            "aligned_16b": True,
        },
        overrides={
            "value_ptr": f"*{triton_dtype}",
            "output_ptr": "*i8",
            "scale_multiplier_ptr": "*fp32",
            "value_mean_ptr": "*fp32",
            "slot_ids_ptr": "*i32",
        },
        gluon=True,
        div16_names=_VALUE_DIV16_BASE
        | {"stride_mb", "stride_cb", "stride_vb", "stride_vh", "stride_vn"},
    )
    gluon_options: dict[str, object] = {
        "num_warps": 8,
        "num_stages": 1,
        "llvm_fn_attrs": amd_quantization.PREP_LLVM_FN_ATTRS,
    }
    return (
        compiler(key_source, target, gluon_options),
        compiler(value_source, target, gluon_options),
    )


def compile_merge_attention_lse_kernel(  # noqa: PLR0912
    target: object,
    *,
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 128,
    num_waves: int = 2,
    is_contiguous: bool = True,
    in_place_0: bool = True,
    compile_fn: Callable[[object, object, dict[str, object]], object] | None = None,
) -> object:
    """Offline-compile the unified 1..8-wave LSE merge kernel for ``target``."""
    if not 1 <= num_waves <= MAX_MERGE_WAVES:
        raise ValueError(f"num_waves must be in 1..{MAX_MERGE_WAVES}, got {num_waves}")
    if head_dim < 1:
        raise ValueError(f"head_dim must be positive, got {head_dim}")
    triton_dtype = (
        "bf16" if dtype is torch.bfloat16 else ("fp16" if dtype is torch.float16 else "fp32")
    )
    compiler = triton.compile if compile_fn is None else compile_fn
    block_d = min(256, max(16, triton.next_power_of_2(head_dim)))
    exact_d = head_dim == block_d
    constants: dict[str, object] = {
        "block_d": block_d,
        "exact_d": exact_d,
        "num_waves": num_waves,
        "is_contiguous": is_contiguous,
        "in_place_0": in_place_0,
    }
    overrides: dict[str, str] = {
        "out_dst_ptr": f"*{triton_dtype}",
        "lse_dst_ptr": "*fp32",
        "dim1": "i64",
        "dim2": "i64",
        "dim3": "i64",
        "head_dim": "i64",
    }
    for wave_idx in range(MAX_MERGE_WAVES):
        if wave_idx < num_waves:
            overrides[f"out_{wave_idx}_ptr"] = f"*{triton_dtype}"
            overrides[f"lse_{wave_idx}_ptr"] = "*fp32"
        else:
            constants[f"out_{wave_idx}_ptr"] = None
            constants[f"lse_{wave_idx}_ptr"] = None
            overrides[f"out_{wave_idx}_ptr"] = "constexpr"
            overrides[f"lse_{wave_idx}_ptr"] = "constexpr"
    if is_contiguous:
        for field in MERGE_STRIDE_FIELDS:
            constants[field] = None
            overrides[field] = "constexpr"
    else:
        for wave_idx in range(MAX_MERGE_WAVES):
            wave_fields = MERGE_STRIDE_FIELDS[wave_idx * 9 : (wave_idx + 1) * 9]
            if wave_idx < num_waves:
                for field in wave_fields:
                    overrides[field] = "i64"
            else:
                for field in wave_fields:
                    constants[field] = None
                    overrides[field] = "constexpr"
    merge_source = build_kernel_source(
        _merge_two_attention_waves_kernel,
        constants=constants,
        overrides=overrides,
    )
    return compiler(merge_source, target, {"num_warps": REDUCE_NUM_WARPS})
