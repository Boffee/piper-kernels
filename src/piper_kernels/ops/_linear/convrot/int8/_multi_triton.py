"""Portable Triton fused multi-projection decode GEMV and small-batch matmul for ConvRot INT8."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    TRITON_FLOAT_POINTER_TYPES,
    TritonCompileFn,
    default_triton_compile,
)
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import (
    GFX120X_ARCHITECTURES,
    AcceleratorTarget,
    rdna4_int8_accumulator_seed,
)

from ._nvidia.backend import BACKEND as _NVIDIA_VENDOR
from .contracts import MultiGemmOperands
from .triton import _accumulate_int8_tile

MAX_INT8_MULTI_PROJS = 4
MAX_INT8_MULTI_GEMV_ROWS = 2
MAX_INT8_MULTI_MATMUL_ROWS = 16


@triton.jit(do_not_specialize=["n0", "n1", "n2", "n3"])
def int8_multi_gemv_kernel(
    x_ptr,
    x_scale_ptr,
    w0_ptr,
    s0_ptr,
    b0_ptr,
    o0_ptr,
    n0,
    w1_ptr,
    s1_ptr,
    b1_ptr,
    o1_ptr,
    n1,
    w2_ptr,
    s2_ptr,
    b2_ptr,
    o2_ptr,
    n2,
    w3_ptr,
    s3_ptr,
    b3_ptr,
    o3_ptr,
    n3,
    k,
    num_projs: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    bias_mask: tl.constexpr,
    explicit_bias_fma: tl.constexpr,
):
    """Zero-LDS INT8 GEMV across 2..4 sibling ConvRot INT8 weights for ``M in (1, 2)``."""
    pid_n = tl.program_id(0)
    c01 = n0 + n1
    c012 = c01 + n2

    if num_projs >= 4 and pid_n >= c012:
        local_n = (pid_n - c012).to(tl.int64)
        out_n = n3.to(tl.int64)
        w_ptr, s_ptr, b_ptr, o_ptr = w3_ptr, s3_ptr, b3_ptr, o3_ptr
        has_b = (bias_mask & 8) != 0
    elif num_projs >= 3 and pid_n >= c01:
        local_n = (pid_n - c01).to(tl.int64)
        out_n = n2.to(tl.int64)
        w_ptr, s_ptr, b_ptr, o_ptr = w2_ptr, s2_ptr, b2_ptr, o2_ptr
        has_b = (bias_mask & 4) != 0
    elif pid_n >= n0:
        local_n = (pid_n - n0).to(tl.int64)
        out_n = n1.to(tl.int64)
        w_ptr, s_ptr, b_ptr, o_ptr = w1_ptr, s1_ptr, b1_ptr, o1_ptr
        has_b = (bias_mask & 2) != 0
    else:
        local_n = pid_n.to(tl.int64)
        out_n = n0.to(tl.int64)
        w_ptr, s_ptr, b_ptr, o_ptr = w0_ptr, s0_ptr, b0_ptr, o0_ptr
        has_b = (bias_mask & 1) != 0

    offs_m = tl.arange(0, block_m).to(tl.int64)
    k64 = k.to(tl.int64)
    acc = tl.zeros([block_m], dtype=tl.int32)

    for k0 in range(0, k, block_k):
        offs_k = (k0 + tl.arange(0, block_k)).to(tl.int64)
        mask_k = offs_k < k
        w_vec = tl.load(w_ptr + local_n * k64 + offs_k, mask=mask_k, other=0).to(tl.int32)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * k64 + offs_k[None, :],
            mask=mask_k[None, :],
            other=0,
        ).to(tl.int32)
        acc += tl.sum(x_tile * w_vec[None, :], axis=1)

    in_scale = tl.load(x_scale_ptr + offs_m)
    w_scale = tl.load(s_ptr + local_n)
    row_scaled = acc.to(tl.float32) * in_scale
    if bias_mask != 0:
        bias_val = tl.load(b_ptr + local_n, mask=has_b, other=0.0).to(tl.float32)
        if explicit_bias_fma:
            res = tl.fma(row_scaled, w_scale, bias_val)
        else:
            res = row_scaled * w_scale + bias_val
    else:
        res = row_scaled * w_scale

    tl.store(o_ptr + offs_m * out_n + local_n, res.to(o_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["m"])
def int8_multi_matmul_kernel(
    x_ptr,
    x_scale_ptr,
    w0_ptr,
    s0_ptr,
    b0_ptr,
    o0_ptr,
    n0,
    w1_ptr,
    s1_ptr,
    b1_ptr,
    o1_ptr,
    n1,
    w2_ptr,
    s2_ptr,
    b2_ptr,
    o2_ptr,
    n2,
    w3_ptr,
    s3_ptr,
    b3_ptr,
    o3_ptr,
    n3,
    m,
    k,
    num_projs: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    aligned_m: tl.constexpr,
    aligned_nk: tl.constexpr,
    bias_mask: tl.constexpr,
    explicit_bias_fma: tl.constexpr,
    accumulator_seed: tl.constexpr,
):
    """Tile-aligned INT8 ``tl.dot`` matmul across 2..4 sibling ConvRot INT8 weights."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    t0 = tl.cdiv(n0, block_n)
    t01 = t0 + tl.cdiv(n1, block_n)
    t012 = t01 + (tl.cdiv(n2, block_n) if num_projs >= 3 else 0)

    is_p3 = (num_projs >= 4) & (pid_n >= t012)
    is_p2 = (num_projs >= 3) & (pid_n >= t01) & (~is_p3)
    is_p1 = (pid_n >= t0) & (~is_p2) & (~is_p3)

    local_pid_n = tl.where(
        is_p3,
        pid_n - t012,
        tl.where(is_p2, pid_n - t01, tl.where(is_p1, pid_n - t0, pid_n)),
    )
    n = tl.where(is_p3, n3, tl.where(is_p2, n2, tl.where(is_p1, n1, n0)))
    w_ptr = tl.where(is_p3, w3_ptr, tl.where(is_p2, w2_ptr, tl.where(is_p1, w1_ptr, w0_ptr)))
    s_ptr = tl.where(is_p3, s3_ptr, tl.where(is_p2, s2_ptr, tl.where(is_p1, s1_ptr, s0_ptr)))
    b_ptr = tl.where(is_p3, b3_ptr, tl.where(is_p2, b2_ptr, tl.where(is_p1, b1_ptr, b0_ptr)))
    o_ptr = tl.where(is_p3, o3_ptr, tl.where(is_p2, o2_ptr, tl.where(is_p1, o1_ptr, o0_ptr)))
    has_b = tl.where(
        is_p3,
        (bias_mask & 8) != 0,
        tl.where(
            is_p2,
            (bias_mask & 4) != 0,
            tl.where(is_p1, (bias_mask & 2) != 0, (bias_mask & 1) != 0),
        ),
    )

    offsets_m = pid_m * block_m + tl.arange(0, block_m)
    offsets_n = local_pid_n * block_n + tl.arange(0, block_n)
    acc = _accumulate_int8_tile(
        x_ptr,
        w_ptr,
        offsets_m,
        offsets_n,
        m,
        n,
        k,
        0,
        tl.cdiv(k, block_k),
        block_m,
        block_n,
        block_k,
        aligned_m,
        aligned_nk,
        accumulator_seed,
    )

    m_mask = offsets_m < m
    n_mask = offsets_n < n
    in_scale = tl.load(x_scale_ptr + offsets_m, mask=m_mask, other=0.0)
    w_scale = tl.load(s_ptr + offsets_n, mask=n_mask, other=0.0)
    row_scaled = (acc - accumulator_seed).to(tl.float32) * in_scale[:, None]
    if bias_mask != 0:
        bias_val = tl.load(b_ptr + offsets_n, mask=n_mask & has_b, other=0.0).to(tl.float32)
        if explicit_bias_fma:
            res = tl.fma(row_scaled, w_scale[None, :], bias_val[None, :])
        else:
            res = row_scaled * w_scale[None, :] + bias_val[None, :]
    else:
        res = row_scaled * w_scale[None, :]

    out_offs = offsets_m.to(tl.int64)[:, None] * n.to(tl.int64) + offsets_n.to(tl.int64)[None, :]
    tl.store(
        o_ptr + out_offs,
        res.to(o_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def _amd_multi_compiler_options(
    target: AcceleratorTarget,
    *,
    is_matmul: bool,
) -> dict[str, object]:
    if not target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return {}
    fence_opts = lds_only_fence_options(True)
    if not is_matmul:
        return fence_opts
    fence_attrs = fence_opts.get("llvm_fn_attrs", ())
    assert isinstance(fence_attrs, tuple)
    return {"llvm_fn_attrs": (("amdgpu-sched-strategy", "iterative-ilp"), *fence_attrs)}


def _select_multi_matmul_config(
    target: AcceleratorTarget,
) -> tuple[int, int, int, int, int, bool]:
    """Return ``(block_m, block_n, block_k, num_warps, num_stages, explicit_bias_fma)``."""
    if target.is_hip_architecture(*GFX120X_ARCHITECTURES):
        return (16, 64, 256, 4, 2, False)
    if target.is_sm12x:
        return (32, 64, 128, 8, 4, False)
    return (16, 64, 128, 4, 4, target.is_nvidia_cuda and target.is_cuda_capability(8))


def _validate_and_pack_chunk(
    in_features: int,
    weight_qdata: Sequence[torch.Tensor],
    weight_scales: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    outputs: Sequence[torch.Tensor],
) -> (
    tuple[
        tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], ...],
        tuple[int, ...],
        int,
    ]
    | None
):
    """Validate 2..4 sibling INT8 weights/scales/biases and pack 4 padded projection tuples."""
    num_projs = len(weight_qdata)
    if not 2 <= num_projs <= MAX_INT8_MULTI_PROJS:
        return None

    bias_dtype: torch.dtype | None = None
    dummy_bias: torch.Tensor | None = None
    bias_mask = 0
    for idx in range(num_projs):
        wq = weight_qdata[idx]
        ws = weight_scales[idx]
        b = biases[idx]
        n = wq.shape[0]
        if (
            n <= 0
            or wq.ndim != 2
            or wq.shape[1] != in_features
            or wq.dtype is not torch.int8
            or not wq.is_contiguous()
            or ws.dtype is not torch.float32
            or ws.numel() != n
            or not ws.is_contiguous()
        ):
            return None
        if b is not None:
            if b.ndim != 1 or b.shape[0] != n or not b.is_contiguous():
                return None
            if bias_dtype is None:
                bias_dtype = b.dtype
                dummy_bias = b
            elif b.dtype is not bias_dtype:
                return None
            bias_mask |= 1 << idx

    fallback_bias = dummy_bias if dummy_bias is not None else outputs[0]
    pad_w = list(weight_qdata)
    pad_s = [s.reshape(-1) for s in weight_scales]
    pad_b = [b if b is not None else fallback_bias for b in biases]
    pad_o = list(outputs)
    ns = [w.shape[0] for w in weight_qdata]
    while len(pad_w) < MAX_INT8_MULTI_PROJS:
        pad_w.append(pad_w[-1])
        pad_s.append(pad_s[-1])
        pad_b.append(pad_b[-1])
        pad_o.append(pad_o[-1])
        ns.append(0)
    packed = tuple((pad_w[i], pad_s[i], pad_b[i], pad_o[i], ns[i]) for i in range(4))
    return packed, tuple(ns), bias_mask


def try_launch_int8_multi_chunk(
    input_qdata: torch.Tensor,
    input_scale: torch.Tensor,
    weight_qdata: Sequence[torch.Tensor],
    weight_scales: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    outputs: Sequence[torch.Tensor],
    *,
    target: AcceleratorTarget,
) -> bool:
    """Launch fused INT8 multi-GEMV (M=1..2) or multi-matmul (M=3..16) across 2..4 siblings."""
    rows, in_features = input_qdata.shape
    if not 1 <= rows <= MAX_INT8_MULTI_MATMUL_ROWS or in_features <= 0:
        return False
    validated = _validate_and_pack_chunk(in_features, weight_qdata, weight_scales, biases, outputs)
    if validated is None:
        return False
    (p0, p1, p2, p3), ns, bias_mask = validated
    num_projs = len(weight_qdata)
    total_n = sum(ns[:num_projs])
    if _NVIDIA_VENDOR.try_launch_multi_gemv(
        target,
        weight_qdata,
        MultiGemmOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            packed=(p0, p1, p2, p3),
            ns=ns,
            num_projs=num_projs,
            bias_mask=bias_mask,
        ),
    ):
        return True
    block_m, block_n, block_k, num_warps, num_stages, explicit_bias_fma = (
        _select_multi_matmul_config(target)
    )

    if rows <= MAX_INT8_MULTI_GEMV_ROWS:
        gemv_bk = min(512, max(64, triton.next_power_of_2(in_features)))
        gemv_warps = 2 if (rows == 1 and total_n > 2048) else 1
        opts = _amd_multi_compiler_options(target, is_matmul=False)
        with device_context(input_qdata.device):
            int8_multi_gemv_kernel[(total_n,)](
                input_qdata,
                input_scale,
                *p0,
                *p1,
                *p2,
                *p3,
                in_features,
                num_projs=num_projs,
                block_m=rows,
                block_k=gemv_bk,
                bias_mask=bias_mask,
                explicit_bias_fma=explicit_bias_fma,
                num_warps=gemv_warps,  # pyright: ignore[reportCallIssue]
                **opts,
            )
        return True

    if in_features % 16 != 0:
        return False
    m_tiles = triton.cdiv(rows, block_m)
    total_n_tiles = sum(triton.cdiv(n, block_n) for n in ns[:num_projs])
    aligned_nk = (in_features % block_k == 0) and all(n % block_n == 0 for n in ns[:num_projs])
    accumulator_seed = (
        rdna4_int8_accumulator_seed(target, in_features, m_tiles * total_n_tiles)
        if target.is_amd_hip
        else 0
    )
    opts = _amd_multi_compiler_options(target, is_matmul=True)
    with device_context(input_qdata.device):
        int8_multi_matmul_kernel[(m_tiles, total_n_tiles)](
            input_qdata,
            input_scale,
            *p0,
            *p1,
            *p2,
            *p3,
            rows,
            in_features,
            num_projs=num_projs,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            aligned_m=(rows % block_m == 0),
            aligned_nk=aligned_nk,
            bias_mask=bias_mask,
            explicit_bias_fma=explicit_bias_fma,
            accumulator_seed=accumulator_seed,
            num_stages=num_stages,  # pyright: ignore[reportCallIssue]
            num_warps=num_warps,  # pyright: ignore[reportCallIssue]
            **opts,
        )
    return True


def compile_int8_multi_kernel(
    target: GPUTarget,
    *,
    rows: int,
    num_projs: int,
    input_dtype: torch.dtype,
    bias_dtype: torch.dtype | None = None,
    aligned_nk: bool = True,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile the ConvRot INT8 multi-projection GEMV (M<=2) or matmul (M=3..16) offline."""
    if not 1 <= rows <= MAX_INT8_MULTI_MATMUL_ROWS:
        raise ValueError(f"rows must be in 1..{MAX_INT8_MULTI_MATMUL_ROWS}, got {rows}")
    if not 2 <= num_projs <= MAX_INT8_MULTI_PROJS:
        raise ValueError(f"num_projs must be in 2..{MAX_INT8_MULTI_PROJS}, got {num_projs}")
    out_ty = TRITON_FLOAT_POINTER_TYPES[input_dtype]
    bias_ty = out_ty if bias_dtype is None else TRITON_FLOAT_POINTER_TYPES[bias_dtype]
    bias_mask = ((1 << num_projs) - 1) if bias_dtype is not None else 0
    accel = AcceleratorTarget.from_compiler_target(target)
    block_m, block_n, block_k, num_warps, num_stages, explicit_bias_fma = (
        _select_multi_matmul_config(accel)
    )

    sig: dict[str, str] = {"x_ptr": "*i8", "x_scale_ptr": "*fp32"}
    for i in range(MAX_INT8_MULTI_PROJS):
        sig.update(
            {
                f"w{i}_ptr": "*i8",
                f"s{i}_ptr": "*fp32",
                f"b{i}_ptr": bias_ty,
                f"o{i}_ptr": out_ty,
                f"n{i}": "i32",
            }
        )

    if rows <= MAX_INT8_MULTI_GEMV_ROWS:
        sig["k"] = "i32"
        attrs = {
            (int8_multi_gemv_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
            for name, ty in sig.items()
            if ty.startswith("*") or name == "k"
        }
        consts: dict[str, object] = {
            "num_projs": num_projs,
            "block_m": rows,
            "block_k": 512,
            "bias_mask": bias_mask,
            "explicit_bias_fma": explicit_bias_fma,
        }
        opts: dict[str, object] = {
            "num_warps": 2 if rows == 1 else 1,
            **_amd_multi_compiler_options(accel, is_matmul=False),
        }
        return compile_fn(ASTSource(int8_multi_gemv_kernel, sig, consts, attrs), target, opts)

    sig.update({"m": "i32", "k": "i32"})
    attrs = {
        (int8_multi_matmul_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name, ty in sig.items()
        if ty.startswith("*") or name in ("n0", "n1", "n2", "n3", "k")
    }
    consts = {
        "num_projs": num_projs,
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "aligned_m": rows % block_m == 0,
        "aligned_nk": aligned_nk,
        "bias_mask": bias_mask,
        "explicit_bias_fma": explicit_bias_fma,
        "accumulator_seed": rdna4_int8_accumulator_seed(accel, 2048, 64) if accel.is_amd_hip else 0,
    }
    opts = {
        "num_warps": num_warps,
        "num_stages": num_stages,
        **_amd_multi_compiler_options(accel, is_matmul=True),
    }
    return compile_fn(ASTSource(int8_multi_matmul_kernel, sig, consts, attrs), target, opts)


__all__ = [
    "MAX_INT8_MULTI_GEMV_ROWS",
    "MAX_INT8_MULTI_MATMUL_ROWS",
    "MAX_INT8_MULTI_PROJS",
    "compile_int8_multi_kernel",
    "int8_multi_gemv_kernel",
    "int8_multi_matmul_kernel",
    "try_launch_int8_multi_chunk",
]
