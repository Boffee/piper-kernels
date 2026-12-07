"""Shared MoE Triton/Gluon offline ASTSource builder and Gluon routing helpers."""

# Gluon JIT helpers use layout/constexpr patterns not modeled by static type checkers.
# ruff: noqa: ANN001, ANN202
# pyright: reportArgumentType=false, reportAssignmentType=false, reportCallIssue=false
# pyright: reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false
# pyright: reportReturnType=false

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental import gluon
from triton.experimental.gluon import GluonASTSource
from triton.experimental.gluon import language as gl

from piper_kernels._triton.primitives import TritonCompileFn, default_triton_compile

MAX_GRID_Y = 65535
LOGICAL_DTYPE_KINDS: dict[torch.dtype, str] = {
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
}


class _JitKernel(Protocol):
    arg_names: list[str]


_EXACT_ARG_TYPES: dict[str, str] = {
    "a_ptr": "*i8",
    "bitstreams_bytes": "i64",
    "gate_alpha": "fp32",
    "gate_bound": "fp32",
    "row_offsets_stride": "i64",
    "slot_offsets_ptr": "*i64",
    "topk_ids_ptr": "*i64",
    "up_bias": "fp32",
    "up_bound": "fp32",
}
_SUFFIX_ARG_TYPES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("_slot_stride", "_slot_stride_vec"), "i64"),
    (("_u32_ptr",), "*u32"),
    (("_i8_ptr",), "*i8"),
    (
        (
            "_q_ptr",
            "bitstreams",
            "bitstreams_ptr",
            "bs_ptr",
            "block_scales",
            "block_scales_ptr",
            "b_scale_ptr",
        ),
        "*u8",
    ),
    (("_scale_ptr", "_rs_ptr", "_gs_ptr", "scale_out_ptr", "x_rot_ptr"), "*fp32"),
    (("_ptr",), "*i32"),
)


def _default_arg_type(name: str) -> str:
    if name in _EXACT_ARG_TYPES:
        return _EXACT_ARG_TYPES[name]
    for suffixes, ty in _SUFFIX_ARG_TYPES:
        if name.endswith(suffixes):
            return ty
    return "i32"


def opt_ptr(flag: bool, ty: str) -> str | None:
    """Return pointer type ``ty`` when ``flag`` is True, else ``None`` (constexpr null)."""
    return ty if flag else None


def build_kernel_source(
    kernel: _JitKernel,
    *,
    constexprs: Mapping[str, object],
    overrides: Mapping[str, str | None] | None = None,
    div16_ints: Sequence[str] = (),
    align_ptrs: bool = False,
    is_gluon: bool = False,
) -> ASTSource:
    """Build a Triton or Gluon AST source with canonical pointer and scalar defaults."""
    resolved_constexprs = dict(constexprs)
    ov = overrides or {}
    sig: dict[str, str] = {}
    for name in kernel.arg_names:
        if name in resolved_constexprs:
            continue
        if name in ov:
            ty = ov[name]
            if ty is None:
                resolved_constexprs[name] = None
            else:
                sig[name] = ty
        else:
            sig[name] = _default_arg_type(name)
    attrs: dict[tuple[int, ...], list[list[object]]] | None = None
    if align_ptrs or div16_ints:
        aligned = [name for name, ty in sig.items() if ty.startswith("*")] if align_ptrs else []
        aligned.extend(div16_ints)
        attrs = {(kernel.arg_names.index(name),): [["tt.divisibility", 16]] for name in aligned}
    source_cls = GluonASTSource if is_gluon else ASTSource
    return source_cls(kernel, sig, constexprs=resolved_constexprs, attrs=attrs)


def compile_gluon_kernel(
    kernel: _JitKernel,
    target: GPUTarget,
    *,
    constexprs: Mapping[str, object],
    overrides: Mapping[str, str | None] | None = None,
    options: Mapping[str, object] | None = None,
    num_warps: int = 4,
    compile_fn: TritonCompileFn = default_triton_compile,
) -> triton.compiler.CompiledKernel:
    """Compile a MoE Gluon kernel offline with canonical pointer defaults and 16-byte alignment."""
    src = build_kernel_source(
        kernel,
        constexprs=constexprs,
        overrides=overrides,
        align_ptrs=True,
        is_gluon=True,
    )
    merged_opts: dict[str, object] = {"num_warps": num_warps, **(options or {})}
    return compile_fn(src, target, merged_opts)


@gluon.jit
def _gluon_unpack_2d_tile_pid(n_tiles):
    """Unpack ``(pid_n, item_idx)`` from ``(n_tiles * items_per_x, grid_y[, split_k])``."""
    pid_0 = gl.program_id(0)
    pid_n = pid_0 % n_tiles
    item_idx = pid_0 // n_tiles
    if gl.num_programs(1) > 1:
        items_per_x = gl.num_programs(0) // n_tiles
        item_idx = gl.program_id(1) * items_per_x + item_idx
    return pid_n, item_idx


@gluon.jit
def _gluon_resolve_slot(
    topk_ids_ptr, expert_to_slot_ptr, k_idx, num_experts, num_slots, has_slot_map: gl.constexpr
):
    """Resolve logical expert ID for ``k_idx`` to a slot index, or ``-1`` on miss."""
    expert_id = gl.load(topk_ids_ptr + k_idx).to(gl.int64)
    if has_slot_map:
        in_range = (expert_id >= 0) & (expert_id < num_experts)
        slot = gl.load(
            expert_to_slot_ptr + gl.where(in_range, expert_id, 0), mask=in_range, other=-1
        ).to(gl.int64)
    else:
        slot = expert_id
    return gl.where((slot >= 0) & (slot < num_slots), slot, -1)


@gluon.jit
def _weighted_mul_f32(val, weight, is_amd_hip: gl.constexpr = False):
    """Multiply by router weight; unfused ``mul.rn.f32`` on CUDA matches ``weighted_reduce``."""
    if is_amd_hip:
        return val * weight
    return gl.inline_asm_elementwise(
        asm="mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[val, weight],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _load_tile_lane(
    tile_pair_ids_ptr,
    pair_base,
    lane: gl.constexpr,
    m0,
    top_k,
    per_expert_input: gl.constexpr,
    enabled: gl.constexpr,
):
    """Load one batched tile lane ``(pair_id, valid, input_row_idx)`` when ``enabled``."""
    if not enabled:
        return gl.full((), 0, gl.int64), False, m0
    p = gl.load(tile_pair_ids_ptr + pair_base + lane).to(gl.int64)
    v = p >= 0
    return p, v, (p if per_expert_input else (p // top_k)) if v else m0


@gluon.jit
def _gluon_round_logical_dtype(val, logical_dtype_kind: gl.constexpr):
    """Round FP32 values through ``logical_dtype`` before FP32 SwiGLU for unfused parity."""
    if logical_dtype_kind == "bf16":
        return val.to(gl.bfloat16).to(gl.float32)
    if logical_dtype_kind == "fp16":
        return val.to(gl.float16).to(gl.float32)
    return val


@gluon.jit
def _gluon_swiglu(
    up,
    gate,
    gate_bound,
    up_bound,
    gate_alpha,
    up_bias,
    is_clamped: gl.constexpr,
    has_affine: gl.constexpr,
):
    """Apply plain or clamped/affine SwiGLU in FP32 matching ``_input_activations.triton``."""
    if is_clamped:
        gate = gl.minimum(gate, gate_bound)
        up = gl.minimum(gl.maximum(up, -up_bound), up_bound)
    if has_affine:
        return (up + up_bias) * (gate / (1.0 + gl.exp(-(gate * gate_alpha))))
    return up * (gate / (1.0 + gl.exp(-gate)))


__all__ = [
    "LOGICAL_DTYPE_KINDS",
    "MAX_GRID_Y",
    "_gluon_resolve_slot",
    "_gluon_round_logical_dtype",
    "_gluon_swiglu",
    "_gluon_unpack_2d_tile_pid",
    "_load_tile_lane",
    "_weighted_mul_f32",
    "build_kernel_source",
    "compile_gluon_kernel",
    "opt_ptr",
]
