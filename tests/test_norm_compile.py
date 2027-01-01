"""Offline zero-spill Triton compilation tests for single-stream norm across NVIDIA and AMD."""

from __future__ import annotations

from typing import Any

import pytest
from _compile_matrix import arch_covering_params
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._norm import norm_kernel
from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options

# Tuple fields: single_pass, block_d, num_warps, is_grouped, fp32_to_fp16, is_layer_norm, modulated.
_NORM_CONFIGS: dict[str, tuple[bool, int, int, bool, bool, bool, bool]] = {
    "single-pass-d128": (True, 128, 2, False, False, False, False),
    "single-pass-fp32-to-fp16": (True, 256, 2, True, True, False, False),
    "single-pass-d8192": (True, 8192, 16, False, False, False, False),
    "grouped-d8192": (True, 8192, 16, True, False, False, False),
    "two-pass-wide": (False, 1024, 4, False, False, False, False),
    "two-pass-fp32-to-fp16": (False, 1024, 4, True, True, False, False),
    "two-pass-grouped": (False, 1024, 4, True, False, False, False),
    "single-pass-layernorm-adaln-d4096": (True, 4096, 8, False, False, True, True),
    "single-pass-layernorm-adaln-d8192": (True, 8192, 16, False, False, True, True),
    "three-pass-wide-layernorm-adaln": (False, 1024, 4, False, False, True, True),
}
_CONFIG_IDS: dict[tuple[Any, ...], str] = {cfg: name for name, cfg in _NORM_CONFIGS.items()}

_NORM_COMPILE_CASES = [
    *arch_covering_params(
        tuple(_NORM_CONFIGS.values()),
        primary=cuda_target(120),
        canaries=[
            (cuda_target(80), _NORM_CONFIGS["single-pass-d8192"]),
            (cuda_target(80), _NORM_CONFIGS["two-pass-wide"]),
            (cuda_target(80), _NORM_CONFIGS["single-pass-layernorm-adaln-d8192"]),
            (hip_target("gfx1200"), _NORM_CONFIGS["grouped-d8192"]),
            (hip_target("gfx1200"), _NORM_CONFIGS["single-pass-layernorm-adaln-d4096"]),
        ],
        marks_fn=lambda t, _c: REQUIRES_LINUX_HIP if t.backend == "hip" else (),
        id_fn=lambda t, c: f"{t.backend}-{t.arch}-{_CONFIG_IDS[c]}",
    ),
    *arch_covering_params(
        tuple(_NORM_CONFIGS.values()),
        primary=hip_target("gfx1201"),
        marks_fn=lambda _t, _c: REQUIRES_LINUX_HIP,
        id_fn=lambda t, c: f"{t.backend}-{t.arch}-{_CONFIG_IDS[c]}",
    ),
]


@pytest.mark.parametrize(
    (
        "target",
        "single_pass",
        "block_d",
        "num_warps",
        "is_grouped",
        "fp32_x_to_fp16",
        "is_layer_norm",
        "is_modulated",
    ),
    _NORM_COMPILE_CASES,
)
def test_norm_kernel_compiles_zero_spills(
    target: GPUTarget,
    single_pass: bool,
    block_d: int,
    num_warps: int,
    is_grouped: bool,
    fp32_x_to_fp16: bool,
    is_layer_norm: bool,
    is_modulated: bool,
) -> None:
    x_ty = "*fp32" if fp32_x_to_fp16 else "*bf16"
    out_ty = "*fp16" if fp32_x_to_fp16 else "*bf16"
    sig = {
        "x_ptr": x_ty,
        "res_ptr": out_ty,
        "w_ptr": out_ty,
        "b_ptr": out_ty,
        "gate_ptr": out_ty,
        "ms_ptr": out_ty,
        "mt_ptr": out_ty,
        "mod_idx_ptr": "*i32" if is_modulated else out_ty,
        "y_ptr": out_ty,
        "total_rows": "i32",
        "hidden_dim": "i32",
        "num_groups": "i32",
        "num_cond": "i32",
        "n1": "i64",
        "n2": "i64",
        "sx0": "i64",
        "sx1": "i64",
        "sx2": "i64",
        "sr0": "i64",
        "sr1": "i64",
        "sr2": "i64",
        "sw_group": "i64",
        "sw": "i64",
        "sb_group": "i64",
        "sb": "i64",
        "sg0": "i64",
        "sg1": "i64",
        "sg2": "i64",
        "ms_row_stride": "i64",
        "mt_row_stride": "i64",
        "mod_repeat": "i64",
        "mod_period": "i64",
        "sy_row": "i64",
        "eps": "fp32",
        "weight_offset": "fp32",
        "mod_scale_offset": "fp32",
        "in_w_ptr": out_ty,
        "in_sw": "i64",
        "in_b_ptr": out_ty,
        "in_sb": "i64",
        "in_eps": "fp32",
        "in_weight_offset": "fp32",
    }
    constexprs: dict[str, object] = {
        "is_2d_strided": False,
        "has_residual": not fp32_x_to_fp16,
        "has_norm": True,
        "is_layer_norm": is_layer_norm,
        "has_weight": True,
        "has_bias": is_layer_norm,
        "is_grouped_affine": is_grouped,
        "has_gate": not is_modulated,
        "gate_is_sigmoid": True,
        "has_mod_scale": is_modulated,
        "has_mod_shift": is_modulated,
        "mod_is_indexed": is_modulated,
        "mod_python_indexing": True,
        "mod_has_repeat": False,
        "mod_has_period": False,
        "norm_before_gate": True,
        "single_pass": single_pass,
        "block_d": block_d,
        "has_input_norm": not fp32_x_to_fp16,
        "input_norm_is_layer": is_layer_norm and not fp32_x_to_fp16,
        "has_input_norm_weight": not fp32_x_to_fp16,
        "has_input_norm_bias": is_layer_norm and not fp32_x_to_fp16,
        "store_out": True,
    }
    reloads_residual = (not single_pass) and (not fp32_x_to_fp16)
    opts: dict[str, object] = {
        "num_warps": num_warps,
        **lds_only_fence_options(target.backend == "hip", allow=not reloads_residual),
    }
    source = ASTSource(norm_kernel, sig, constexprs=constexprs)
    compiled = compile_and_assert_zero_spills(
        source,
        target,
        opts,
        check_lds_only_fences=target.backend == "hip" and not reloads_residual,
    )
    if reloads_residual:
        if target.backend == "hip":
            amdgcn = compiled.asm["amdgcn"]
            assert "s_wait_storecnt" in amdgcn
            assert "s_barrier_wait" in amdgcn
            assert "global_inv" in amdgcn
        else:
            assert "bar.sync" in compiled.asm["ptx"]
