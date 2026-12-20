"""Offline CUDA PTX and AMD RDNA4 AMDGCN compile tests for Layer 0 Triton primitives."""

from __future__ import annotations

import pytest
import triton
import triton.language as tl
from _compile_resources import REQUIRES_LINUX_HIP, cuda_target, hip_target
from triton.compiler import ASTSource
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import (
    arrive_last_cta,
    gdc_launch_dependents,
    gdc_wait,
    round_to_int8,
)


@triton.jit
def _last_cta_reduce_probe_kernel(
    buf_ptr,
    cnt_ptr,
    expected_arrivals,
    dim: tl.constexpr,
    accelerator_backend: tl.constexpr,
    reset_on_last: tl.constexpr = False,
):
    d = tl.arange(0, dim)
    tl.store(buf_ptr + d, d.to(tl.float32), cache_modifier=".cg")
    if arrive_last_cta(
        cnt_ptr, expected_arrivals, accelerator_backend, reset_on_last=reset_on_last
    ):
        vals = tl.load(buf_ptr + d, cache_modifier=".cg")
        tl.store(buf_ptr + dim + d, vals)


@gluon.jit
def _gluon_last_cta_reduce_probe_kernel(
    buf_ptr,
    cnt_ptr,
    expected_arrivals,
    dim: gl.constexpr,
    accelerator_backend: gl.constexpr,
    reset_on_last: gl.constexpr = False,
):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    d = gl.arange(0, dim, layout)
    gl.store(buf_ptr + d, d.to(gl.float32), cache_modifier=".cg")
    if arrive_last_cta(
        cnt_ptr, expected_arrivals, accelerator_backend, reset_on_last=reset_on_last
    ):
        vals = gl.load(buf_ptr + d, cache_modifier=".cg")
        gl.store(buf_ptr + dim + d, vals)


@pytest.mark.parametrize(
    ("arch", "reset_on_last", "dialect"),
    [
        (120, False, "triton"),
        (120, True, "triton"),
        (120, False, "gluon"),
        (120, True, "gluon"),
        (89, True, "gluon"),
    ],
)
def test_arrive_last_cta_nvidia_ptx_lowers_cg_barrier_and_acq_rel_atomic(
    arch: int, reset_on_last: bool, dialect: str
) -> None:
    sig = {"buf_ptr": "*fp32", "cnt_ptr": "*i32", "expected_arrivals": "i32"}
    constexprs = {
        "dim": 128,
        "accelerator_backend": "cuda",
        "reset_on_last": reset_on_last,
    }
    src = (
        ASTSource(_last_cta_reduce_probe_kernel, sig, constexprs=constexprs)
        if dialect == "triton"
        else GluonASTSource(_gluon_last_cta_reduce_probe_kernel, sig, constexprs=constexprs)
    )
    compiled = triton.compile(
        src,
        target=cuda_target(arch),
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    assert "st.global.cg." in ptx
    assert "bar.sync" in ptx
    add_pos = ptx.find("atom.global.gpu.acq_rel.add.u32")
    assert add_pos != -1
    assert "s_wait_storecnt" not in ptx
    if reset_on_last:
        exch_pos = ptx.find("atom.global.gpu.relaxed.exch.b32")
        assert exch_pos > add_pos
        # Relaxed reset must not insert a redundant CTA barrier after the arrival branch.
        assert ptx.count("bar.sync") == 2
    else:
        assert "exch.b32" not in ptx


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("arch", "reset_on_last", "dialect"),
    [
        ("gfx1201", False, "triton"),
        ("gfx1201", True, "triton"),
        ("gfx1201", False, "gluon"),
        ("gfx1201", True, "gluon"),
        ("gfx1200", True, "gluon"),
    ],
)
def test_arrive_last_cta_amd_amdgcn_drains_global_stores_before_barrier_and_atomic(
    arch: str, reset_on_last: bool, dialect: str
) -> None:
    sig = {"buf_ptr": "*fp32", "cnt_ptr": "*i32", "expected_arrivals": "i32"}
    constexprs = {
        "dim": 128,
        "accelerator_backend": "hip",
        "reset_on_last": reset_on_last,
    }
    src = (
        ASTSource(_last_cta_reduce_probe_kernel, sig, constexprs=constexprs)
        if dialect == "triton"
        else GluonASTSource(_gluon_last_cta_reduce_probe_kernel, sig, constexprs=constexprs)
    )
    compiled = triton.compile(
        src,
        target=hip_target(arch),
        options={"num_warps": 4, **lds_only_fence_options(True)},
    )
    amdgcn = compiled.asm["amdgcn"]
    wait_pos = amdgcn.find("s_wait_storecnt 0x0")
    barrier_pos = amdgcn.find("s_barrier_signal -1")
    atomic_pos = amdgcn.find("global_atomic_add_u32")
    assert wait_pos != -1, "expected explicit global store drain on AMD RDNA4"
    assert barrier_pos != -1, "expected multi-warp workgroup barrier before scalar atomic"
    assert atomic_pos != -1, "expected device-scope global atomic add"
    assert wait_pos < barrier_pos < atomic_pos
    assert "scope:SCOPE_DEV" in amdgcn
    if reset_on_last:
        swap_pos = amdgcn.find("global_atomic_swap_b32")
        assert swap_pos > atomic_pos
        swap_line = amdgcn[swap_pos:].splitlines()[0]
        assert "scope:SCOPE_DEV" in swap_line
        assert amdgcn.count("s_barrier_signal -1") == 2
    else:
        assert "global_atomic_swap_b32" not in amdgcn


@triton.jit
def _round_to_int8_probe_kernel(in_ptr, out_ptr, symmetric: tl.constexpr):
    offs = tl.arange(0, 128)
    tl.store(out_ptr + offs, round_to_int8(tl.load(in_ptr + offs), symmetric=symmetric))


@gluon.jit
def _gluon_round_to_int8_probe_kernel(in_ptr, out_ptr, symmetric: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    offs = gl.arange(0, 128, layout)
    gl.store(out_ptr + offs, round_to_int8(gl.load(in_ptr + offs), symmetric=symmetric))


@pytest.mark.parametrize(
    ("arch", "symmetric", "dialect"),
    [
        (120, False, "triton"),
        (120, True, "triton"),
        (120, False, "gluon"),
        (120, True, "gluon"),
        (89, True, "gluon"),
    ],
)
def test_round_to_int8_nvidia_ptx_uses_hardware_rne(
    arch: int, symmetric: bool, dialect: str
) -> None:
    src = (
        ASTSource(
            _round_to_int8_probe_kernel,
            {"in_ptr": "*fp32", "out_ptr": "*i8"},
            constexprs={"symmetric": symmetric},
        )
        if dialect == "triton"
        else GluonASTSource(
            _gluon_round_to_int8_probe_kernel,
            {"in_ptr": "*fp32", "out_ptr": "*i8"},
            constexprs={"symmetric": symmetric},
        )
    )
    ptx = triton.compile(src, target=cuda_target(arch), options={"num_warps": 4}).asm["ptx"]
    assert "0f4b400000" in ptx.lower()
    assert "setp.ge.f32" not in ptx
    assert "selp.f32" not in ptx


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("arch", "symmetric", "dialect"),
    [
        ("gfx1201", False, "triton"),
        ("gfx1201", True, "triton"),
        ("gfx1201", False, "gluon"),
        ("gfx1201", True, "gluon"),
        ("gfx1200", True, "gluon"),
    ],
)
def test_round_to_int8_amd_amdgcn_uses_hardware_rne(
    arch: str, symmetric: bool, dialect: str
) -> None:
    src = (
        ASTSource(
            _round_to_int8_probe_kernel,
            {"in_ptr": "*fp32", "out_ptr": "*i8"},
            constexprs={"symmetric": symmetric},
        )
        if dialect == "triton"
        else GluonASTSource(
            _gluon_round_to_int8_probe_kernel,
            {"in_ptr": "*fp32", "out_ptr": "*i8"},
            constexprs={"symmetric": symmetric},
        )
    )
    amdgcn = triton.compile(src, target=hip_target(arch), options={"num_warps": 4}).asm["amdgcn"]
    assert "0x4b400000" in amdgcn.lower()
    assert "v_med3_num_f32" in amdgcn
    assert "v_cndmask" not in amdgcn
    assert "v_cvt_i32_f32" not in amdgcn


@gluon.jit
def _gluon_gdc_probe_kernel(ptr, enabled: gl.constexpr):
    gdc_wait(enabled)
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    offs = gl.arange(0, 128, layout)
    gl.store(ptr + offs, gl.load(ptr + offs) + 1.0)
    gdc_launch_dependents(enabled)


def test_gluon_gdc_primitives_nvidia_ptx_lowering() -> None:
    enabled_ptx = triton.compile(
        GluonASTSource(_gluon_gdc_probe_kernel, {"ptr": "*fp32"}, constexprs={"enabled": True}),
        target=cuda_target(120),
        options={"num_warps": 4},
    ).asm["ptx"]
    assert "griddepcontrol.wait" in enabled_ptx
    assert "griddepcontrol.launch_dependents" in enabled_ptx

    disabled_ptx = triton.compile(
        GluonASTSource(_gluon_gdc_probe_kernel, {"ptr": "*fp32"}, constexprs={"enabled": False}),
        target=cuda_target(89),
        options={"num_warps": 4},
    ).asm["ptx"]
    assert "griddepcontrol" not in disabled_ptx
