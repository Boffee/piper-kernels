"""Offline CUDA PTX and AMD RDNA4 AMDGCN compile tests for Layer 0 Triton primitives."""

from __future__ import annotations

import sys

import pytest
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.primitives import arrive_last_cta

_HIP = pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")


@triton.jit
def _last_cta_reduce_probe_kernel(
    buf_ptr,
    cnt_ptr,
    expected_arrivals,
    D: tl.constexpr,  # noqa: N803
    ACCEL_BACKEND: tl.constexpr,  # noqa: N803
):
    d = tl.arange(0, D)
    tl.store(buf_ptr + d, d.to(tl.float32), cache_modifier=".cg")
    if arrive_last_cta(cnt_ptr, expected_arrivals, ACCEL_BACKEND):
        vals = tl.load(buf_ptr + d, cache_modifier=".cg")
        tl.store(buf_ptr + D + d, vals)


@pytest.mark.parametrize("arch", [89, 120])
def test_arrive_last_cta_nvidia_ptx_lowers_cg_barrier_and_acq_rel_atomic(arch: int) -> None:
    compiled = triton.compile(
        ASTSource(
            _last_cta_reduce_probe_kernel,
            {"buf_ptr": "*fp32", "cnt_ptr": "*i32", "expected_arrivals": "i32"},
            constexprs={"D": 128, "ACCEL_BACKEND": "cuda"},
        ),
        target=GPUTarget("cuda", arch, 32),
        options={"num_warps": 4},
    )
    ptx = compiled.asm["ptx"]
    assert "st.global.cg." in ptx
    assert "bar.sync" in ptx
    assert "atom.global.gpu.acq_rel.add.u32" in ptx
    assert "s_wait_storecnt" not in ptx


@_HIP
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_arrive_last_cta_amd_amdgcn_drains_global_stores_before_barrier_and_atomic(
    arch: str,
) -> None:
    compiled = triton.compile(
        ASTSource(
            _last_cta_reduce_probe_kernel,
            {"buf_ptr": "*fp32", "cnt_ptr": "*i32", "expected_arrivals": "i32"},
            constexprs={"D": 128, "ACCEL_BACKEND": "hip"},
        ),
        target=GPUTarget("hip", arch, 32),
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
