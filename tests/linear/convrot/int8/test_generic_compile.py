"""Generic primitives compile without the tuned GEMM architecture allowlist."""

import sys

import pytest
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot.int8 import triton as kernels_weights
from piper_kernels.weights._convrot.triton import rotate_groups_kernel

_HIP_ONLY = pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")

_PRIMITIVE_TARGETS = [
    ("sm80", GPUTarget("cuda", 80, 32), ()),
    ("sm120", GPUTarget("cuda", 120, 32), ()),
    ("gfx1201", GPUTarget("hip", "gfx1201", 32), (_HIP_ONLY,)),
]
_TARGETS = [
    pytest.param(target, marks=marks, id=label) for label, target, marks in _PRIMITIVE_TARGETS
]

_LORA_CONFIGS = [
    (64, 320, 37, True, True),
    (64, 320, 64, False, False),
    (256, 256, 16, False, True),
    (256, 768, 37, False, True),
]

# Covering matrix across primary targets (sm80, sm89, sm120, gfx1201) plus an explicit
# sm121 smoke canary: every primary target compiles all 4 (group_size, width, rank,
# write_maxima, stochastic) configs and all 3 dtypes; every (dtype, config) pair is
# covered on CUDA alone (Windows + Linux); _supports_fused_addmm is asserted on all 5.
_FUSED_LORA_MERGE_CASES = [
    pytest.param(GPUTarget("cuda", 80, 32), "fp16", *_LORA_CONFIGS[0], id="sm80-fp16-gs64-maxima"),
    pytest.param(GPUTarget("cuda", 80, 32), "bf16", *_LORA_CONFIGS[1], id="sm80-bf16-gs64-det"),
    pytest.param(GPUTarget("cuda", 80, 32), "fp32", *_LORA_CONFIGS[2], id="sm80-fp32-gs256-single"),
    pytest.param(GPUTarget("cuda", 80, 32), "bf16", *_LORA_CONFIGS[3], id="sm80-bf16-gs256-multi"),
    pytest.param(GPUTarget("cuda", 89, 32), "bf16", *_LORA_CONFIGS[0], id="sm89-bf16-gs64-maxima"),
    pytest.param(GPUTarget("cuda", 89, 32), "fp32", *_LORA_CONFIGS[1], id="sm89-fp32-gs64-det"),
    pytest.param(GPUTarget("cuda", 89, 32), "fp16", *_LORA_CONFIGS[2], id="sm89-fp16-gs256-single"),
    pytest.param(GPUTarget("cuda", 89, 32), "fp32", *_LORA_CONFIGS[3], id="sm89-fp32-gs256-multi"),
    pytest.param(
        GPUTarget("cuda", 120, 32), "fp32", *_LORA_CONFIGS[0], id="sm120-fp32-gs64-maxima"
    ),
    pytest.param(GPUTarget("cuda", 120, 32), "fp16", *_LORA_CONFIGS[1], id="sm120-fp16-gs64-det"),
    pytest.param(
        GPUTarget("cuda", 120, 32), "bf16", *_LORA_CONFIGS[2], id="sm120-bf16-gs256-single"
    ),
    pytest.param(
        GPUTarget("cuda", 120, 32), "fp16", *_LORA_CONFIGS[3], id="sm120-fp16-gs256-multi"
    ),
    pytest.param(
        GPUTarget("hip", "gfx1201", 32),
        "bf16",
        *_LORA_CONFIGS[0],
        marks=_HIP_ONLY,
        id="gfx1201-bf16-gs64-maxima",
    ),
    pytest.param(
        GPUTarget("hip", "gfx1201", 32),
        "fp16",
        *_LORA_CONFIGS[1],
        marks=_HIP_ONLY,
        id="gfx1201-fp16-gs64-det",
    ),
    pytest.param(
        GPUTarget("hip", "gfx1201", 32),
        "fp32",
        *_LORA_CONFIGS[2],
        marks=_HIP_ONLY,
        id="gfx1201-fp32-gs256-single",
    ),
    pytest.param(
        GPUTarget("hip", "gfx1201", 32),
        "fp16",
        *_LORA_CONFIGS[3],
        marks=_HIP_ONLY,
        id="gfx1201-fp16-gs256-multi",
    ),
    pytest.param(
        GPUTarget("cuda", 121, 32), "bf16", *_LORA_CONFIGS[0], id="sm121-canary-bf16-gs64-maxima"
    ),
]


@pytest.mark.parametrize(
    ("target", "dtype", "group_size", "width", "rank", "write_maxima", "stochastic"),
    _FUSED_LORA_MERGE_CASES,
)
def test_fused_lora_merge_compiles(
    target, dtype, group_size, width, rank, write_maxima, stochastic
):
    assert kernels_weights._supports_fused_addmm(AcceleratorTarget.from_compiler_target(target))
    block_n = max(128, group_size)
    compiled = triton.compile(
        ASTSource(
            kernels_weights.merge_lora_tiles_kernel,
            {
                "q_ptr": "*i8",
                "scale_ptr": "*fp32",
                "new_scale_ptr": "*fp32",
                "mat1_ptr": f"*{dtype}",
                "mat2_ptr": f"*{dtype}",
                "maxima_ptr": "*fp32",
                "rows_count": "i32",
                "beta": "fp32",
                "alpha": "fp32",
                "rounding_seed": "i64",
            },
            constexprs={
                "row_width": width,
                "rank": rank,
                "stride_a_row": rank,
                "stride_a_col": 1,
                "stride_b_row": width,
                "stride_b_col": 1,
                "group_size": group_size,
                "matmul_dtype": {"fp16": tl.float16, "bf16": tl.bfloat16, "fp32": tl.float32}[
                    dtype
                ],
                "has_base": True,
                "stochastic": stochastic,
                "write_maxima": write_maxima,
                "single_tile": width <= block_n,
                "accelerator_backend": target.backend,
                "block_m": kernels_weights._ADDMM_BLOCK_M,
                "block_n": block_n,
                "block_k": kernels_weights._ADDMM_BLOCK_K,
            },
        ),
        target=target,
        options={
            "num_warps": kernels_weights._ADDMM_NUM_WARPS,
            "num_stages": kernels_weights._ADDMM_NUM_STAGES,
        },
    )
    assert compiled.asm["hsaco" if target.backend == "hip" else "ptx"]
    assert compiled.metadata.shared <= 65536


# Covering matrix across 3 targets x 5 operations x 3 dtypes (20 compiles instead of 45):
# all 15 (operation, dtype) pairs are compiled on CUDA alone (Windows + Linux), and
# every (target, operation) and (target, dtype) pair is covered on sm80, sm120, and gfx1201.
_PRIMITIVE_DTYPES = ("fp16", "bf16", "fp32")
_PRIMITIVE_OPERATIONS = ("rotate", "quantize", "quantize_static", "update", "update_wide")
_CUDA_PRIMITIVE_TARGETS = _PRIMITIVE_TARGETS[:2]
_HIP_PRIMITIVE_TARGET = _PRIMITIVE_TARGETS[2]
_GENERIC_PRIMITIVE_CASES = [
    *[
        pytest.param(
            target,
            dtype,
            operation,
            marks=marks,
            id=f"{label}-{dtype}-{operation}",
        )
        for op_idx, operation in enumerate(_PRIMITIVE_OPERATIONS)
        for dtype_idx, dtype in enumerate(_PRIMITIVE_DTYPES)
        for label, target, marks in (
            _CUDA_PRIMITIVE_TARGETS[(op_idx + dtype_idx) % len(_CUDA_PRIMITIVE_TARGETS)],
        )
    ],
    *[
        pytest.param(
            target,
            dtype,
            operation,
            marks=marks,
            id=f"{label}-{dtype}-{operation}",
        )
        for label, target, marks in (_HIP_PRIMITIVE_TARGET,)
        for op_idx, operation in enumerate(_PRIMITIVE_OPERATIONS)
        for dtype in (_PRIMITIVE_DTYPES[op_idx % len(_PRIMITIVE_DTYPES)],)
    ],
]


@pytest.mark.parametrize(("target", "dtype", "operation"), _GENERIC_PRIMITIVE_CASES)
def test_generic_primitives_compile(target, dtype, operation):
    if operation == "rotate":
        kernel = rotate_groups_kernel
        signature = {
            "input_ptr": f"*{dtype}",
            "output_ptr": f"*{dtype}",
            "row_width": "i32",
            "groups_per_row": "i32",
        }
        constants = {"group_size": 256, "inverse_sqrt_group": 256**-0.5}
    else:
        constants = {
            "block_size": 16384 if operation == "update_wide" else 1024,
            "reciprocal_scale": target.backend == "hip",
            "accelerator_backend": target.backend,
        }
        if operation in ("quantize", "quantize_static"):
            kernel = kernels_weights.quantize_rows_kernel
            signature = {
                "x_ptr": f"*{dtype}",
                "q_ptr": "*i8",
                "scale_ptr": "*fp32",
                "row_width": "i32",
            }
            if operation == "quantize_static":
                signature["static_scale_ptr"] = "*fp32"
            else:
                constants["static_scale_ptr"] = None
        else:
            kernel = kernels_weights.requantize_update_rows_kernel
            signature = {
                "q_ptr": "*i8",
                "scale_ptr": "*fp32",
                "update_ptr": f"*{dtype}",
                "row_width": "i32",
                "stride_q_row": "i32",
                "stride_q_col": "i32",
                "stride_scale_row": "i32",
                "stride_update_row": "i32",
                "stride_update_col": "i32",
                "beta": "fp32",
                "alpha": "fp32",
                "rounding_seed": "i64",
                "start_row": "i64",
            }
            constants.update({"has_base": True, "has_update": True, "stochastic": True})
    compiled = triton.compile(
        ASTSource(kernel, signature, constexprs=constants),
        target=target,
        options={"num_warps": 8 if operation.startswith("update") else 4},
    )
    assert compiled.asm["hsaco" if target.backend == "hip" else "ptx"]


@pytest.mark.parametrize("target", _TARGETS)
def test_generic_row_scale_reduction_compiles(target):
    compiled = triton.compile(
        ASTSource(
            kernels_weights.reduce_row_scales_kernel,
            {"maxima_ptr": "*fp32", "scale_ptr": "*fp32", "tiles_per_row": "i32"},
            constexprs={"block_size": 128, "reciprocal_scale": target.backend == "hip"},
        ),
        target=target,
        options={"num_warps": 4},
    )
    assert compiled.asm["hsaco" if target.backend == "hip" else "ptx"]
