"""Generic primitives compile without the tuned GEMM architecture allowlist."""

import sys

import pytest
import triton
import triton.language as tl
from _compile_matrix import arch_covering_params
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot.int8 import triton as kernels_weights
from piper_kernels.weights._convrot.triton import convrot_rotate_groups_kernel

_HIP_ONLY = pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")
_DTYPES = ("fp16", "bf16", "fp32")
_CUDA_TARGETS = (
    GPUTarget("cuda", 80, 32),
    GPUTarget("cuda", 89, 32),
    GPUTarget("cuda", 120, 32),
)
_HIP_TARGET = GPUTarget("hip", "gfx1201", 32)
_TARGETS = [
    pytest.param(GPUTarget("cuda", 80, 32), id="sm80"),
    pytest.param(GPUTarget("cuda", 120, 32), id="sm120"),
    pytest.param(_HIP_TARGET, marks=_HIP_ONLY, id="gfx1201"),
]


def _target_label(target: GPUTarget) -> str:
    return str(target.arch) if target.backend == "hip" else f"sm{target.arch}"


def _target_marks(target: GPUTarget, _case: object = None):
    return _HIP_ONLY if target.backend == "hip" else ()


_LORA_CONFIGS = (
    (64, 320, 37, True, True),
    (64, 320, 64, False, False),
    (256, 256, 16, False, True),
    (256, 768, 37, False, True),
)

# Covering matrix across primary targets (sm80, sm89, sm120, gfx1201) + sm121 canary:
# all 12 (dtype, config) pairs are covered on CUDA alone (Windows + Linux), every primary
# target covers all 4 configs and all 3 dtypes, and _supports_fused_addmm runs on all 5.
_FUSED_LORA_MERGE_CASES = arch_covering_params(
    [(_DTYPES[(ci + di) % 3], *cfg) for ci, cfg in enumerate(_LORA_CONFIGS) for di in range(3)],
    split=_CUDA_TARGETS,
    canaries=[
        *[(_HIP_TARGET, (_DTYPES[i % 3], *cfg)) for i, cfg in enumerate(_LORA_CONFIGS)],
        (GPUTarget("cuda", 121, 32), ("bf16", *_LORA_CONFIGS[0])),
    ],
    marks_fn=_target_marks,
    id_fn=lambda t, c: f"{_target_label(t)}-{c[0]}-gs{c[1]}-w{c[2]}-r{c[3]}",
)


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
            kernels_weights.convrot_int8_merge_lora_tiles_kernel,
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


# Covering matrix across 15 CUDA (sm80/sm89/sm120 covering all 15 (operation, dtype)
# pairs so Windows stays 100% covered) + 5 HIP (gfx1201) = 20 compiles.
_PRIMITIVE_OPERATIONS = ("rotate", "quantize", "quantize_static", "update", "update_wide")
_GENERIC_PRIMITIVE_CASES = arch_covering_params(
    [
        (_DTYPES[(oi + di) % 3], op)
        for oi, op in enumerate(_PRIMITIVE_OPERATIONS)
        for di in range(3)
    ],
    split=_CUDA_TARGETS,
    canaries=[(_HIP_TARGET, (_DTYPES[i % 3], op)) for i, op in enumerate(_PRIMITIVE_OPERATIONS)],
    marks_fn=_target_marks,
    id_fn=lambda t, c: f"{_target_label(t)}-{c[0]}-{c[1]}",
)


@pytest.mark.parametrize(("target", "dtype", "operation"), _GENERIC_PRIMITIVE_CASES)
def test_generic_primitives_compile(target, dtype, operation):
    if operation == "rotate":
        kernel = convrot_rotate_groups_kernel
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
            kernel = kernels_weights.convrot_int8_quantize_rows_kernel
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
            kernel = kernels_weights.convrot_int8_requantize_update_rows_kernel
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
            kernels_weights.convrot_int8_reduce_row_scales_kernel,
            {"maxima_ptr": "*fp32", "scale_ptr": "*fp32", "tiles_per_row": "i32"},
            constexprs={"block_size": 128, "reciprocal_scale": target.backend == "hip"},
        ),
        target=target,
        options={"num_warps": 4},
    )
    assert compiled.asm["hsaco" if target.backend == "hip" else "ptx"]
