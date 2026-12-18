"""Host dispatch, Triton launcher, and offline compiler for multi-wave LSE merging."""

# Triton JIT launcher kwargs (num_warps) are outside Python signatures.
# pyright: reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

import torch
import triton
from torch._guards import detect_fake_mode
from triton.compiler import ASTSource

from piper_kernels._triton import runtime
from piper_kernels._triton.runtime import device_context

from .kernels import (
    MAX_MERGE_WAVES,
    MERGE_STRIDE_FIELDS,
    REDUCE_NUM_WARPS,
    lse_merge_waves_kernel,
)
from .reference import reference_merge_attention_lse
from .validation import can_launch_merge_attention_lse, coalesce_4d_strides


class _JitKernel(Protocol):
    arg_names: list[str]


def _compile_pointer_attrs(
    arg_names: list[str],
    signature: dict[str, str],
) -> dict[tuple[int, ...], list[list[object]]]:
    """Attach live pointer divisibility and 32-bit range attrs for offline Triton compile."""
    ptr_attrs: list[list[object]] = [["tt.divisibility", 16], ["tt.pointer_range", 32]]
    return {
        (idx,): list(ptr_attrs)
        for idx, name in enumerate(arg_names)
        if isinstance(ty := signature.get(name), str) and ty.startswith("*")
    }


def _build_triton_source(
    kernel: _JitKernel,
    *,
    constants: dict[str, object],
    overrides: dict[str, str],
) -> ASTSource:
    """Construct a Triton ASTSource with i32 defaults and pointer attrs."""
    arg_names: list[str] = list(kernel.arg_names)
    sig: dict[str, str] = {name: "i32" for name in arg_names if name not in constants}
    sig.update(overrides)
    attrs: Any = _compile_pointer_attrs(arg_names, sig)
    jit_fn: Any = kernel
    return ASTSource(jit_fn, sig, constexprs=constants, attrs=attrs)


def launch_merge_attention_lse_chunk(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    out_dst: torch.Tensor,
    lse_dst: torch.Tensor,
    *,
    sinks: torch.Tensor | None = None,
    num_warps: int = REDUCE_NUM_WARPS,
) -> None:
    """Merge 1..8 waves (and optional sinks) into contiguous ``(out_dst, lse_dst)``."""
    num_waves = len(outputs)
    assert 1 <= num_waves <= MAX_MERGE_WAVES
    head_dim = out_dst.shape[-1]
    leading_dims = tuple(out_dst.shape[:-1])
    total_rows = 1
    for dim in leading_dims:
        total_rows *= dim
    if total_rows == 0 or head_dim == 0:
        return

    block_d = min(256, max(16, triton.next_power_of_2(head_dim)))
    exact_d = head_dim == block_d
    check_tensors = (*outputs, *lses) if sinks is None else (*outputs, *lses, sinks)
    is_contiguous = all(t.is_contiguous() for t in check_tensors)
    if is_contiguous:
        dim1 = 1
        dim2 = 1
        dim3 = 1
        stride_args: list[object] = [None] * (MAX_MERGE_WAVES * 9)
        sink_stride_args: tuple[object, object, object, object] = (None, None, None, None)
    else:
        coalesced = coalesce_4d_strides(outputs, lses, leading_dims, sinks=sinks)
        assert coalesced is not None
        (dim1, dim2, dim3), per_wave, sink_4d = coalesced
        stride_args = []
        for idx in range(MAX_MERGE_WAVES):
            if idx < num_waves:
                stride_args.extend(per_wave[idx])
            else:
                stride_args.extend([None] * 9)
        sink_stride_args = (
            (sink_4d[0], sink_4d[1], sink_4d[2], sink_4d[3])
            if sinks is not None
            else (None, None, None, None)
        )

    ptr_args: list[object] = []
    for idx in range(MAX_MERGE_WAVES):
        if idx < num_waves:
            ptr_args.extend((outputs[idx], lses[idx]))
        else:
            ptr_args.extend((None, None))

    with device_context(out_dst.device):
        lse_merge_waves_kernel[(total_rows,)](
            out_dst,
            lse_dst,
            *ptr_args,
            dim1,
            dim2,
            dim3,
            head_dim,
            *stride_args,
            block_d=block_d,
            exact_d=exact_d,
            num_waves=num_waves,
            is_contiguous=is_contiguous,
            sinks_ptr=sinks,
            ss0=sink_stride_args[0],
            ss1=sink_stride_args[1],
            ss2=sink_stride_args[2],
            ss3=sink_stride_args[3],
            has_sink=sinks is not None,
            num_warps=num_warps,
        )


def launch_triton_lse_merge(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    sinks_expanded: torch.Tensor | None,
    *,
    ref_shape: tuple[int, ...],
    ref_lse_shape: tuple[int, ...],
    ref_dtype: torch.dtype,
    ref_device: torch.device,
    num_warps: int = REDUCE_NUM_WARPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one or more fused 1..8-wave LSE merge kernel launches into fresh outputs."""
    total_rows = 1
    for dim in ref_lse_shape:
        total_rows *= dim
    merged_out = torch.empty(ref_shape, device=ref_device, dtype=ref_dtype)
    merged_lse = torch.empty(ref_lse_shape, device=ref_device, dtype=torch.float32)
    if total_rows == 0:
        return merged_out, merged_lse
    if len(outputs) <= MAX_MERGE_WAVES:
        launch_merge_attention_lse_chunk(
            outputs,
            lses,
            merged_out,
            merged_lse,
            sinks=sinks_expanded,
            num_warps=num_warps,
        )
        return merged_out, merged_lse
    remaining_out = list(outputs)
    remaining_lse = list(lses)
    while len(remaining_out) > MAX_MERGE_WAVES:
        acc_out = torch.empty(ref_shape, device=ref_device, dtype=torch.float32)
        acc_lse = torch.empty(ref_lse_shape, device=ref_device, dtype=torch.float32)
        launch_merge_attention_lse_chunk(
            remaining_out[:7],
            remaining_lse[:7],
            acc_out,
            acc_lse,
            num_warps=num_warps,
        )
        remaining_out = [acc_out, *remaining_out[7:]]
        remaining_lse = [acc_lse, *remaining_lse[7:]]
    launch_merge_attention_lse_chunk(
        remaining_out,
        remaining_lse,
        merged_out,
        merged_lse,
        sinks=sinks_expanded,
        num_warps=num_warps,
    )
    return merged_out, merged_lse


def compile_merge_attention_lse(  # noqa: PLR0912 - static signature specializations
    target: object,
    *,
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 128,
    num_waves: int = 2,
    is_contiguous: bool = True,
    has_sink: bool = False,
    num_warps: int = REDUCE_NUM_WARPS,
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
        "has_sink": has_sink,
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
    if has_sink:
        overrides["sinks_ptr"] = "*fp32"
    else:
        constants["sinks_ptr"] = None
        overrides["sinks_ptr"] = "constexpr"
    if is_contiguous:
        for field in (*MERGE_STRIDE_FIELDS, "ss0", "ss1", "ss2", "ss3"):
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
        for field in ("ss0", "ss1", "ss2", "ss3"):
            if has_sink:
                overrides[field] = "i64"
            else:
                constants[field] = None
                overrides[field] = "constexpr"
    merge_source = _build_triton_source(
        lse_merge_waves_kernel,
        constants=constants,
        overrides=overrides,
    )
    return compiler(merge_source, target, {"num_warps": num_warps})


def run_merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    *,
    sinks: torch.Tensor | None,
    ref_shape: tuple[int, ...],
    ref_dtype: torch.dtype,
    ref_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute fused Triton multi-wave LSE merge when eligible, else differentiable PyTorch."""
    ref_lse_shape = ref_shape[:-1]
    all_inputs = (*outputs, *lses) if sinks is None else (*outputs, *lses, sinks)
    acc_dtype = (
        torch.float64
        if ref_dtype is torch.float64
        or any(lse.dtype is torch.float64 for lse in lses)
        or (sinks is not None and sinks.dtype is torch.float64)
        else torch.float32
    )
    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in all_inputs)
    is_compiling = torch.compiler.is_compiling()
    is_standalone_fake = (not is_compiling) and (detect_fake_mode(all_inputs) is not None)
    triton_ok = (
        (ref_device.type == "cuda")
        and (not needs_grad)
        and (acc_dtype is torch.float32)
        and (not is_standalone_fake)
        and (is_compiling or not any(t.is_neg() or t.is_conj() for t in all_inputs))
    )
    if triton_ok and (is_compiling or runtime.supports_device(ref_device)):
        if is_compiling:
            outputs = [torch.resolve_neg(torch.resolve_conj(t)) for t in outputs]
            lses = [torch.resolve_neg(torch.resolve_conj(t)) for t in lses]
            if sinks is not None:
                sinks = torch.resolve_neg(torch.resolve_conj(sinks))
        sinks_expanded = None if sinks is None else sinks.expand(ref_lse_shape)
        if ref_shape[-1] > 0 and can_launch_merge_attention_lse(
            outputs, lses, sinks=sinks_expanded
        ):
            return launch_triton_lse_merge(
                outputs,
                lses,
                sinks_expanded,
                ref_shape=ref_shape,
                ref_lse_shape=ref_lse_shape,
                ref_dtype=ref_dtype,
                ref_device=ref_device,
                num_warps=REDUCE_NUM_WARPS,
            )

    return reference_merge_attention_lse(
        outputs,
        lses,
        sinks=sinks,
        ref_shape=ref_shape,
        ref_dtype=ref_dtype,
        ref_device=ref_device,
        acc_dtype=acc_dtype,
    )


__all__ = [
    "compile_merge_attention_lse",
    "launch_merge_attention_lse_chunk",
    "launch_triton_lse_merge",
    "run_merge_attention_lse",
]
