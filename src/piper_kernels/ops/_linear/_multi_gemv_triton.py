"""Fused small-batch Triton GEMV and custom op for floating-point ``linear_projections``."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F  # noqa: N812
import triton
import triton.language as tl

from piper_kernels._triton import runtime
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.runtime import device_context
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels._validation import reject_autograd

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# Measured cold-DRAM crossover on RX 9070 XT: M <= 4 beats BLAS for all multi-projection widths
# (up to 50 MB), while narrow siblings (total_n <= 512, e.g. GDN in_proj_a + in_proj_b) win up to
# M <= 8. A single narrow projection (e.g. merged GDN in_proj_ab [64, 2048]) beats BLAS for
# K <= 4096 when (M <= 4, N <= 256) or (M <= 8, N <= 128).
_MAX_FUSED_ROWS = 4
_MAX_NARROW_FUSED_ROWS = 8
_MAX_NARROW_TOTAL_N = 512
_MAX_SINGLE_NARROW_N = 256
_MAX_SINGLE_NARROW_M8_N = 128
_MAX_SINGLE_NARROW_K = 4096
_MAX_CHUNK_PROJS = 4


def is_single_narrow_gemv_eligible(weight: torch.Tensor) -> bool:
    """Return whether a single floating-point sibling may use the narrow decode GEMV."""
    out_features, in_features = weight.shape
    return (
        isinstance(out_features, int)
        and isinstance(in_features, int)
        and 0 < out_features <= _MAX_SINGLE_NARROW_N
        and 0 < in_features <= _MAX_SINGLE_NARROW_K
    )


def _should_fuse_chunk(chunk_len: int, rows: int, total_n: int, hidden_size: int) -> bool:
    if chunk_len >= 2:
        return rows <= _MAX_FUSED_ROWS or (
            rows <= _MAX_NARROW_FUSED_ROWS and total_n <= _MAX_NARROW_TOTAL_N
        )
    return hidden_size <= _MAX_SINGLE_NARROW_K and (
        (rows <= _MAX_FUSED_ROWS and total_n <= _MAX_SINGLE_NARROW_N)
        or (rows <= _MAX_NARROW_FUSED_ROWS and total_n <= _MAX_SINGLE_NARROW_M8_N)
    )


@triton.jit(
    do_not_specialize=[
        "rows",
        "hidden_size",
        "n0",
        "n1",
        "n2",
        "n3",
    ]
)
def _unquantized_multi_gemv_kernel(
    x_ptr,
    w0_ptr,
    b0_ptr,
    o0_ptr,
    n0,
    s_w0e,
    s_w0k,
    s_b0,
    w1_ptr,
    b1_ptr,
    o1_ptr,
    n1,
    s_w1e,
    s_w1k,
    s_b1,
    w2_ptr,
    b2_ptr,
    o2_ptr,
    n2,
    s_w2e,
    s_w2k,
    s_b2,
    w3_ptr,
    b3_ptr,
    o3_ptr,
    n3,
    s_w3e,
    s_w3k,
    s_b3,
    rows,
    hidden_size,
    stride_xm,
    stride_xk,
    num_projs: tl.constexpr,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    bias_mask: tl.constexpr,
):
    """Fused FP32-accumulating small-batch GEMV across 1..4 sibling floating-point weights."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    c01 = n0 + n1
    c012 = c01 + n2

    if num_projs >= 4 and pid_n >= c012:
        local_n = (pid_n - c012).to(tl.int64)
        out_n = n3.to(tl.int64)
        w_ptr, b_ptr, o_ptr = w3_ptr, b3_ptr, o3_ptr
        s_we, s_wk, s_b = s_w3e, s_w3k, s_b3
        has_b = (bias_mask & 8) != 0
    elif num_projs >= 3 and pid_n >= c01:
        local_n = (pid_n - c01).to(tl.int64)
        out_n = n2.to(tl.int64)
        w_ptr, b_ptr, o_ptr = w2_ptr, b2_ptr, o2_ptr
        s_we, s_wk, s_b = s_w2e, s_w2k, s_b2
        has_b = (bias_mask & 4) != 0
    elif num_projs >= 2 and pid_n >= n0:
        local_n = (pid_n - n0).to(tl.int64)
        out_n = n1.to(tl.int64)
        w_ptr, b_ptr, o_ptr = w1_ptr, b1_ptr, o1_ptr
        s_we, s_wk, s_b = s_w1e, s_w1k, s_b1
        has_b = (bias_mask & 2) != 0
    else:
        local_n = pid_n.to(tl.int64)
        out_n = n0.to(tl.int64)
        w_ptr, b_ptr, o_ptr = w0_ptr, b0_ptr, o0_ptr
        s_we, s_wk, s_b = s_w0e, s_w0k, s_b0
        has_b = (bias_mask & 1) != 0

    offs_m = (pid_m * block_m + tl.arange(0, block_m)).to(tl.int64)
    mask_m = offs_m < rows
    acc = tl.zeros([block_m], dtype=tl.float32)

    for k0 in range(0, hidden_size, block_k):
        offs_k = (k0 + tl.arange(0, block_k)).to(tl.int64)
        mask_k = offs_k < hidden_size
        w_vec = tl.load(
            w_ptr + local_n * s_we + offs_k * s_wk,
            mask=mask_k,
            other=0.0,
        ).to(tl.float32)
        x_tile = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x_tile * w_vec[None, :], axis=1)

    if bias_mask != 0:
        b_val = tl.load(b_ptr + local_n * s_b, mask=has_b, other=0.0).to(tl.float32)
        acc = acc + b_val

    tl.store(
        o_ptr + offs_m * out_n + local_n,
        acc.to(o_ptr.dtype.element_ty),
        mask=mask_m,
    )


def _flatten_2d(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        return tensor
    return tensor.reshape(-1, tensor.shape[-1])


def _launch_chunk_gemv(
    x_2d: torch.Tensor,
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
    *,
    leading: tuple[int, ...],
    fence_opts: dict[str, object],
) -> list[torch.Tensor]:
    rows, hidden_size = x_2d.shape
    num_projs = len(weights)
    device = x_2d.device
    dtype = x_2d.dtype
    outs = [torch.empty((rows, w.shape[0]), dtype=dtype, device=device) for w in weights]

    dummy_bias: torch.Tensor | None = None
    bias_mask = 0
    for idx, b in enumerate(biases):
        if b is not None:
            if dummy_bias is None:
                dummy_bias = b
            bias_mask |= 1 << idx
    fallback_bias = dummy_bias if dummy_bias is not None else outs[0]

    pad_w = list(weights)
    pad_b = [b if b is not None else fallback_bias for b in biases]
    pad_sb = [b.stride(0) if b is not None else 0 for b in biases]
    pad_o = list(outs)
    ns = [w.shape[0] for w in weights]
    while len(pad_w) < _MAX_CHUNK_PROJS:
        pad_w.append(pad_w[-1])
        pad_b.append(pad_b[-1])
        pad_sb.append(0)
        pad_o.append(pad_o[-1])
        ns.append(0)

    total_n = sum(ns[:num_projs])
    block_m = 1 if rows == 1 else (2 if rows == 2 else 4)
    max_bk = 256 if dtype is torch.float32 else 512
    block_k = min(max_bk, max(64, triton.next_power_of_2(hidden_size)))
    grid = (total_n, triton.cdiv(rows, block_m))

    p0, p1, p2, p3 = (
        (
            pad_w[i],
            pad_b[i],
            pad_o[i],
            ns[i],
            pad_w[i].stride(0),
            pad_w[i].stride(1),
            pad_sb[i],
        )
        for i in range(_MAX_CHUNK_PROJS)
    )
    with device_context(device):
        _unquantized_multi_gemv_kernel[grid](
            x_2d,
            *p0,
            *p1,
            *p2,
            *p3,
            rows,
            hidden_size,
            x_2d.stride(0),
            x_2d.stride(1),
            num_projs=num_projs,
            block_m=block_m,
            block_k=block_k,
            bias_mask=bias_mask,
            num_warps=2,  # pyright: ignore[reportCallIssue]
            **fence_opts,
        )
    return [o.view(*leading, w.shape[0]) for o, w in zip(outs, weights, strict=True)]


def _validate_multi_linear(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
) -> None:
    if len(weights) != len(biases) or not weights:
        raise ValueError("linear_projections requires non-empty matching weights and biases")
    if input.ndim < 1:
        raise ValueError(f"linear_projections input must be >= 1-D, got {tuple(input.shape)}")
    if input.device.type not in ("cuda", "meta"):
        raise ValueError(
            f"piper_kernels::linear_projections requires a CUDA or ROCm GPU, got {input.device}"
        )
    in_features = input.shape[-1]
    for w, b in zip(weights, biases, strict=True):
        if w.ndim != 2 or w.shape[1] != in_features:
            raise ValueError(
                f"linear_projections weight must be 2-D [out, {in_features}], got {tuple(w.shape)}"
            )
        if w.device != input.device or w.dtype is not input.dtype:
            raise ValueError("linear_projections weights must match input device and dtype")
        if b is not None and (
            b.ndim != 1
            or b.shape[0] != w.shape[0]
            or b.device != input.device
            or b.dtype is not input.dtype
        ):
            raise ValueError("linear_projections bias must be 1-D matching weight shape/dtype")


@torch.library.custom_op("piper_kernels::linear_projections", mutates_args=())
def unquantized_linear_projections(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
) -> list[torch.Tensor]:
    """Execute sibling floating-point linear projections via fused small-batch GEMV or BLAS."""
    reject_autograd(input, *weights, *biases, operator="linear_projections")
    _validate_multi_linear(input, weights, biases)
    leading = input.shape[:-1]
    if input.device.type == "meta":
        return [input.new_empty((*leading, w.shape[0])) for w in weights]
    if not runtime.supports_device(input.device):
        raise ValueError(
            f"piper_kernels::linear_projections requires a supported GPU, got {input.device}"
        )

    rows = math.prod(leading)
    hidden_size = input.shape[-1]
    if (
        rows == 0
        or hidden_size == 0
        or input.dtype not in _SUPPORTED_DTYPES
        or rows > _MAX_NARROW_FUSED_ROWS
    ):
        with torch.amp.autocast(device_type=input.device.type, enabled=False):
            return [F.linear(input, w, b) for w, b in zip(weights, biases, strict=True)]

    resolved_x = torch.resolve_neg(torch.resolve_conj(input))
    resolved_ws = [torch.resolve_neg(torch.resolve_conj(w)) for w in weights]
    resolved_bs = [None if b is None else torch.resolve_neg(torch.resolve_conj(b)) for b in biases]
    x_2d = _flatten_2d(resolved_x)
    target = AcceleratorTarget.from_device(input.device)
    fence_opts = lds_only_fence_options(target.is_hip_architecture(*GFX120X_ARCHITECTURES))

    results: list[torch.Tensor | None] = [None] * len(weights)
    non_empty_indices: list[int] = []
    for idx, w in enumerate(resolved_ws):
        if w.shape[0] == 0:
            results[idx] = input.new_empty((*leading, 0))
        else:
            non_empty_indices.append(idx)

    for start in range(0, len(non_empty_indices), _MAX_CHUNK_PROJS):
        chunk = non_empty_indices[start : start + _MAX_CHUNK_PROJS]
        chunk_ws = [resolved_ws[i] for i in chunk]
        chunk_bs = [resolved_bs[i] for i in chunk]
        total_n = sum(w.shape[0] for w in chunk_ws)
        if _should_fuse_chunk(len(chunk), rows, total_n, hidden_size):
            chunk_outs = _launch_chunk_gemv(
                x_2d,
                chunk_ws,
                chunk_bs,
                leading=tuple(int(d) for d in leading),
                fence_opts=fence_opts,
            )
            for idx, out in zip(chunk, chunk_outs, strict=True):
                results[idx] = out
        else:
            with torch.amp.autocast(device_type=input.device.type, enabled=False):
                for idx, w, b in zip(chunk, chunk_ws, chunk_bs, strict=True):
                    results[idx] = F.linear(resolved_x, w, b)

    return [out for out in results if out is not None]


@unquantized_linear_projections.register_fake
def _unquantized_linear_projections_fake(
    input: torch.Tensor,  # noqa: A002 - match linear terminology
    weights: Sequence[torch.Tensor],
    biases: Sequence[torch.Tensor | None],
) -> list[torch.Tensor]:
    reject_autograd(input, *weights, *biases, operator="linear_projections")
    _validate_multi_linear(input, weights, biases)
    leading = input.shape[:-1]
    return [input.new_empty((*leading, w.shape[0])) for w in weights]


__all__ = [
    "is_single_narrow_gemv_eligible",
    "unquantized_linear_projections",
]
