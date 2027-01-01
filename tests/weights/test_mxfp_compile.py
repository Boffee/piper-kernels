"""Offline Triton compilation checks for MXFP4/MXFP8 kernels across SM80+ and RDNA4."""

from __future__ import annotations

import pytest
import triton
from _compile_resources import REQUIRES_LINUX_HIP, assert_lds_only_fences, cuda_target, hip_target
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._mxfp.kernels import (
    MXFP_FORMAT_E2M1,
    MXFP_FORMAT_E4M3FN,
    MXFP_FORMAT_E5M2,
    mxfp_dequantize_kernel,
)

_TARGETS = [
    pytest.param(cuda_target(80), id="sm80"),
    pytest.param(cuda_target(86), id="sm86"),
    pytest.param(cuda_target(89), id="sm89"),
    pytest.param(cuda_target(120), id="sm120"),
    pytest.param(cuda_target(121), id="sm121"),
    pytest.param(hip_target("gfx1200"), marks=REQUIRES_LINUX_HIP, id="gfx1200"),
    pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP, id="gfx1201"),
]

_FORMATS = (MXFP_FORMAT_E2M1, MXFP_FORMAT_E4M3FN, MXFP_FORMAT_E5M2)

_BASE_SIG = {
    "qdata_ptr": "*u8",
    "scale_ptr": "*u8",
    "s_row_width": "i64",
    "rows_per_slot": "i64",
    "tiles_per_row": "i64",
    "q_slot_stride": "i64",
    "s_slot_stride": "i64",
}


def _assert_zero_spills_and_lds(compiled: object, target: GPUTarget) -> None:
    asm = getattr(compiled, "asm", {})
    assert compiled.metadata.shared == 0
    if target.backend == "hip":
        gcn = asm.get("amdgcn", "")
        assert ".sgpr_spill_count: 0" in gcn
        assert ".vgpr_spill_count: 0" in gcn
        assert_lds_only_fences(gcn)
    else:
        assert ".local" not in asm.get("ptx", "")


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("out_dtype", ["*bf16", "*fp16", "*fp32"])
def test_mxfp_dequantize_kernels_compile_zero_spills(target: GPUTarget, out_dtype: str) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    sig = {**_BASE_SIG, "output_ptr": out_dtype}
    for format_code in _FORMATS:
        align_modes = (True, False) if format_code == MXFP_FORMAT_E2M1 else (True,)
        for pair_aligned in align_modes:
            compiled = triton.compile(
                ASTSource(
                    mxfp_dequantize_kernel,
                    sig,
                    {
                        "tile_blocks": 32,
                        "format_code": format_code,
                        "native_fp8": accel.supports_native_fp8_cvt,
                        "pair_aligned": pair_aligned,
                    },
                ),
                target=target,
                options={"num_warps": 4, **lds_only_fence_options(accel)},
            )
            _assert_zero_spills_and_lds(compiled, target)
            if accel.supports_native_fp8_cvt and format_code != MXFP_FORMAT_E2M1:
                ptx = compiled.asm["ptx"]
                expected_cvt = "e5m2x2" if format_code == MXFP_FORMAT_E5M2 else "e4m3x2"
                assert expected_cvt in ptx
