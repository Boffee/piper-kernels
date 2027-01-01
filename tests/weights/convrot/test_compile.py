"""Generic primitives compile without the tuned GEMM architecture allowlist."""

import pytest
import triton
import triton.language as tl
from _compile_matrix import arch_covering_params
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    assert_lds_only_fences,
    assert_warp32_lane_layout,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.weights._convrot.int8 import kernels as kernels_weights
from piper_kernels.weights._convrot.kernels import convrot_rotate_groups_kernel

_DTYPES = ("fp16", "bf16", "fp32")
_CUDA_TARGETS = (
    cuda_target(80),
    cuda_target(89),
    cuda_target(120),
)
_HIP_TARGET = hip_target()
_TARGETS = [
    pytest.param(cuda_target(80), id="sm80"),
    pytest.param(cuda_target(120), id="sm120"),
    pytest.param(_HIP_TARGET, marks=REQUIRES_LINUX_HIP, id="gfx1201"),
]


def _target_label(target: GPUTarget) -> str:
    return str(target.arch) if target.backend == "hip" else f"sm{target.arch}"


def _target_marks(target: GPUTarget, _case: object = None):
    return REQUIRES_LINUX_HIP if target.backend == "hip" else ()


_LORA_CONFIGS = (
    (False, True, True),
    (False, False, False),
    (True, False, True),
    (False, False, True),
)

# Covering matrix across primary targets (sm80, sm89, sm120, gfx1201) + sm121 canary:
# all 12 (dtype, config) pairs are covered on CUDA alone (Windows + Linux), every primary
# target covers all 4 configs and all 3 dtypes, and target.is_supported runs on all 5.
_FUSED_LORA_MERGE_CASES = arch_covering_params(
    [(_DTYPES[(ci + di) % 3], *cfg) for ci, cfg in enumerate(_LORA_CONFIGS) for di in range(3)],
    split=_CUDA_TARGETS,
    canaries=[
        *[(_HIP_TARGET, (_DTYPES[i % 3], *cfg)) for i, cfg in enumerate(_LORA_CONFIGS)],
        (cuda_target(121), ("bf16", *_LORA_CONFIGS[0])),
    ],
    marks_fn=_target_marks,
    id_fn=lambda t, c: (
        f"{_target_label(t)}-{c[0]}-single{int(c[1])}-max{int(c[2])}-stoch{int(c[3])}"
    ),
)


@pytest.mark.parametrize(
    ("target", "dtype", "single_tile", "write_maxima", "stochastic"),
    _FUSED_LORA_MERGE_CASES,
)
def test_fused_lora_merge_compiles(target, dtype, single_tile, write_maxima, stochastic):
    accel = AcceleratorTarget.from_compiler_target(target)
    assert accel.is_supported
    compiled = triton.compile(
        ASTSource(
            kernels_weights.convrot_int8_merge_lora_tiles_kernel,
            {
                "q_ptr": "*i8",
                "scale_ptr": "*fp32",
                "new_scale_ptr": "*fp32",
                "mat1_ptr": f"*{dtype}",
                "rotated_mat2_ptr": f"*{dtype}",
                "maxima_ptr": "*fp32",
                "rows_count": "i32",
                "row_width": "i64",
                "rank": "i64",
                "stride_a_row": "i64",
                "stride_a_col": "i64",
                "beta": "fp32",
                "alpha": "fp32",
                "rounding_seed": "i64",
            },
            constexprs={
                "matmul_dtype": {"fp16": tl.float16, "bf16": tl.bfloat16, "fp32": tl.float32}[
                    dtype
                ],
                "has_base": True,
                "stochastic": stochastic,
                "write_maxima": write_maxima,
                "single_tile": single_tile,
                "accelerator_backend": target.backend,
                "block_m": kernels_weights.ADDMM_BLOCK_M,
                "block_n": kernels_weights.ADDMM_BLOCK_N,
                "block_k": kernels_weights.ADDMM_BLOCK_K,
            },
        ),
        target=target,
        options={
            "num_warps": kernels_weights.ADDMM_NUM_WARPS,
            "num_stages": kernels_weights.ADDMM_NUM_STAGES,
            **lds_only_fence_options(accel),
        },
    )
    assert compiled.asm["hsaco" if target.backend == "hip" else "ptx"]
    assert compiled.metadata.shared <= 65536
    if target.backend == "hip":
        gcn = compiled.asm["amdgcn"]
        assert ".sgpr_spill_count: 0" in gcn
        assert ".vgpr_spill_count: 0" in gcn
        assert_lds_only_fences(gcn)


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
            "tiles_per_row": "i64",
        }
        constants = {
            "tile_cols": 1024,
            "group_size": 256,
            "use_warp32": True,
            "accelerator_backend": target.backend,
        }
    else:
        constants = {
            "block_size": 16384 if operation == "update_wide" else 1024,
            "reciprocal_scale": target.backend == "hip",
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
    accel = AcceleratorTarget.from_compiler_target(target)
    attrs = (
        {
            (0,): [["tt.divisibility", 16]],
            (1,): [["tt.divisibility", 16]],
            (2,): [["tt.divisibility", 16]],
        }
        if operation == "rotate"
        else None
    )
    compiled = triton.compile(
        ASTSource(kernel, signature, constexprs=constants, attrs=attrs),
        target=target,
        options={
            "num_warps": 8 if operation.startswith("update") else 4,
            **lds_only_fence_options(accel),
        },
    )
    assert compiled.asm["hsaco" if target.backend == "hip" else "ptx"]
    if operation == "rotate":
        if dtype != "fp32":
            assert compiled.metadata.shared == 0
        assert_warp32_lane_layout(
            compiled,
            expected_instr="ds_bpermute_b32" if target.backend == "hip" else "shfl.sync.bfly.b32",
            num_warps=4,
        )
        if target.backend == "hip":
            gcn = compiled.asm["amdgcn"]
            assert ".sgpr_spill_count: 0" in gcn
            assert ".vgpr_spill_count: 0" in gcn
            assert_lds_only_fences(gcn)


@pytest.mark.parametrize("target", _TARGETS)
@pytest.mark.parametrize("out_dtype", ["*bf16", "*fp16", "*fp32"])
@pytest.mark.parametrize("spatial_size", [1, 27])
def test_convrot_int8_dequantize_compiles_zero_spills_zero_lds(
    target: GPUTarget, out_dtype: str, spatial_size: int
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    attrs = {
        (0,): [["tt.divisibility", 16]],
        (1,): [["tt.divisibility", 16]],
        (2,): [["tt.divisibility", 16]],
        (3,): [["tt.divisibility", 16]],
        (6,): [["tt.divisibility", 16]],
    }
    for group_size in (16, 64, 256):
        compiled = triton.compile(
            ASTSource(
                kernels_weights.convrot_int8_dequantize_groups_kernel,
                {
                    "qdata_ptr": "*i8",
                    "scale_ptr": "*fp32",
                    "output_ptr": out_dtype,
                    "row_width": "i32",
                    "rows_per_slot": "i64",
                    "tiles_per_row": "i64",
                    "q_slot_stride": "i64",
                    "s_slot_stride": "i64",
                },
                constexprs={
                    "tile_cols": 1024,
                    "group_size": group_size,
                    "spatial_size": spatial_size,
                    "use_warp32": True,
                    "accelerator_backend": target.backend,
                },
                attrs=attrs,
            ),
            target=target,
            options={"num_warps": 4, **lds_only_fence_options(accel)},
        )
        if spatial_size == 1 and out_dtype != "*fp32":
            assert compiled.metadata.shared == 0
        assert_warp32_lane_layout(
            compiled,
            expected_instr="ds_bpermute_b32" if target.backend == "hip" else "shfl.sync.bfly.b32",
            num_warps=4,
        )
        if target.backend == "hip":
            gcn = compiled.asm["amdgcn"]
            assert ".sgpr_spill_count: 0" in gcn
            assert ".vgpr_spill_count: 0" in gcn
            assert_lds_only_fences(gcn)
        else:
            assert ".local" not in compiled.asm["ptx"]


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
