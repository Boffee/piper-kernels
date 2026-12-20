"""Offline zero-spill Triton compilation tests for single-stream rms_norm across NVIDIA and AMD."""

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

from piper_kernels._rms_norm import rms_norm_kernel

_RMS_NORM_CONFIGS: dict[str, tuple[bool, int, int, bool, bool]] = {
    "single-pass-d128": (True, 128, 2, False, False),
    "single-pass-fp32-to-fp16": (True, 256, 2, True, True),
    "single-pass-d8192": (True, 8192, 16, False, False),
    "grouped-d8192": (True, 8192, 16, True, False),
    "two-pass-wide": (False, 1024, 4, False, False),
    "two-pass-fp32-to-fp16": (False, 1024, 4, True, True),
    "two-pass-grouped": (False, 1024, 4, True, False),
}
_CONFIG_IDS: dict[tuple[Any, ...], str] = {cfg: name for name, cfg in _RMS_NORM_CONFIGS.items()}

_RMS_NORM_COMPILE_CASES = [
    *arch_covering_params(
        tuple(_RMS_NORM_CONFIGS.values()),
        primary=cuda_target(120),
        canaries=[
            (cuda_target(80), _RMS_NORM_CONFIGS["single-pass-d8192"]),
            (cuda_target(80), _RMS_NORM_CONFIGS["two-pass-wide"]),
            (hip_target("gfx1200"), _RMS_NORM_CONFIGS["grouped-d8192"]),
        ],
        marks_fn=lambda t, _c: REQUIRES_LINUX_HIP if t.backend == "hip" else (),
        id_fn=lambda t, c: f"{t.backend}-{t.arch}-{_CONFIG_IDS[c]}",
    ),
    *arch_covering_params(
        tuple(_RMS_NORM_CONFIGS.values()),
        primary=hip_target("gfx1201"),
        marks_fn=lambda _t, _c: REQUIRES_LINUX_HIP,
        id_fn=lambda t, c: f"{t.backend}-{t.arch}-{_CONFIG_IDS[c]}",
    ),
]


@pytest.mark.parametrize(
    ("target", "single_pass", "block_d", "num_warps", "is_grouped", "fp32_x_to_fp16"),
    _RMS_NORM_COMPILE_CASES,
)
def test_rms_norm_kernel_compiles_zero_spills(
    target: GPUTarget,
    single_pass: bool,
    block_d: int,
    num_warps: int,
    is_grouped: bool,
    fp32_x_to_fp16: bool,
) -> None:
    x_ty = "*fp32" if fp32_x_to_fp16 else "*bf16"
    out_ty = "*fp16" if fp32_x_to_fp16 else "*bf16"
    sig = {
        "x_ptr": x_ty,
        "res_ptr": out_ty,
        "w_ptr": out_ty,
        "gate_ptr": out_ty,
        "y_ptr": out_ty,
        "hidden_dim": "i32",
        "num_groups": "i32",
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
        "sg0": "i64",
        "sg1": "i64",
        "sg2": "i64",
        "sy_row": "i64",
        "eps": "fp32",
        "weight_offset": "fp32",
        "in_w_ptr": out_ty,
        "in_sw": "i64",
        "in_eps": "fp32",
        "in_weight_offset": "fp32",
    }
    constexprs: dict[str, object] = {
        "is_2d_strided": False,
        "has_residual": not fp32_x_to_fp16,
        "has_weight": True,
        "is_grouped_weight": is_grouped,
        "has_weight_offset": True,
        "has_gate": True,
        "gate_is_sigmoid": True,
        "norm_before_gate": True,
        "single_pass": single_pass,
        "block_d": block_d,
        "has_input_norm": not fp32_x_to_fp16,
        "has_input_norm_weight": not fp32_x_to_fp16,
        "has_rms_norm": True,
        "store_out": True,
    }
    source = ASTSource(rms_norm_kernel, sig, constexprs=constexprs)
    compiled = compile_and_assert_zero_spills(source, target, {"num_warps": num_warps})
    if not single_pass and not fp32_x_to_fp16:
        if target.backend == "hip":
            amdgcn = compiled.asm["amdgcn"]
            assert "s_wait_storecnt" in amdgcn
            assert "s_barrier_wait" in amdgcn
            assert "global_inv" in amdgcn
        else:
            assert "bar.sync" in compiled.asm["ptx"]
    if block_d in (128, 1024) and (not fp32_x_to_fp16):
        compile_and_assert_zero_spills(
            ASTSource(rms_norm_kernel, sig, constexprs={**constexprs, "norm_before_gate": False}),
            target,
            {"num_warps": num_warps},
        )
    if block_d in (8192, 1024) and (not fp32_x_to_fp16) and (not is_grouped):
        compile_and_assert_zero_spills(
            ASTSource(
                rms_norm_kernel,
                sig,
                constexprs={
                    **constexprs,
                    "has_rms_norm": False,
                    "has_weight": False,
                    "has_weight_offset": False,
                    "has_gate": False,
                    "store_out": False,
                },
            ),
            target,
            {"num_warps": num_warps},
        )
