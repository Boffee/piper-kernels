"""Offline Triton compile and kernel-schedule tests for ConvRot INT8 fused input preparation."""

from __future__ import annotations

import re

import pytest
import triton
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.grid import supports_warp32_rotation, warp32_num_warps
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import row_reduction_num_warps
from piper_kernels.weights._convrot.int8.validation import can_fuse_grouped_in_row


def _load_int8_kernels():
    from piper_kernels.weights._convrot.int8 import kernels as int8_kernels  # noqa: PLC0415

    return int8_kernels


_FUSED_NORM_CASES = [
    ("single-pass-4096-w8", (False, True, False, 1, 4096, 8, True, False, 1)),
    ("single-pass-8192-grouped-w16", (False, True, True, 1, 8192, 16, True, False, 1)),
    ("two-pass-2048-w8", (False, False, False, 1, 2048, 8, True, False, 1)),
    ("grouped-single-4x2048-w16", (True, True, True, 4, 2048, 16, True, False, 1)),
    ("grouped-subgs-32x128-w8", (True, True, True, 32, 128, 8, True, False, 1)),
    ("grouped-subgs-16x64-w4", (True, True, True, 16, 64, 4, True, False, 1)),
    ("ungated-norm-sigmoid-elem-4096", (False, True, False, 1, 4096, 8, False, True, 1)),
    ("ungated-norm-sigmoid-scalar-4096", (False, True, False, 1, 4096, 8, False, True, 128)),
    ("ungated-norm-sigmoid-scalar-twopass", (False, False, False, 1, 2048, 8, False, True, 128)),
]


@pytest.mark.parametrize(
    (
        "target",
        "grouped_in_row",
        "single_pass",
        "is_grouped_weight",
        "block_g",
        "block_k",
        "num_warps",
        "has_rms_norm",
        "gate_is_sigmoid",
        "gate_broadcast_width",
    ),
    [
        *(
            pytest.param(
                target,
                *case,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=f"{target.backend}-{target.arch}-{cid}",
            )
            for target in (cuda_target(120), hip_target())
            for cid, case in _FUSED_NORM_CASES
        ),
        pytest.param(
            cuda_target(80),
            *_FUSED_NORM_CASES[0][1],
            id=f"cuda-80-{_FUSED_NORM_CASES[0][0]}",
        ),
        pytest.param(
            cuda_target(80),
            *_FUSED_NORM_CASES[4][1],
            id=f"cuda-80-{_FUSED_NORM_CASES[4][0]}",
        ),
        pytest.param(
            cuda_target(89),
            *_FUSED_NORM_CASES[2][1],
            id=f"cuda-89-{_FUSED_NORM_CASES[2][0]}",
        ),
    ],
)
def test_fused_norm_rotate_quantize_kernel_compiles_zero_spills(
    target: GPUTarget,
    grouped_in_row: bool,
    single_pass: bool,
    is_grouped_weight: bool,
    block_g: int,
    block_k: int,
    num_warps: int,
    has_rms_norm: bool,
    gate_is_sigmoid: bool,
    gate_broadcast_width: int,
) -> None:
    int8_kernels = _load_int8_kernels()
    sig = {
        "x_ptr": "*bf16",
        "res_ptr": "*bf16",
        "w_ptr": "*bf16",
        "b_ptr": "*bf16",
        "gate_ptr": "*bf16",
        "ms_ptr": "*bf16",
        "mt_ptr": "*bf16",
        "mod_idx_ptr": "*i32",
        "norm_out_ptr": "*bf16",
        "q_ptr": "*i8",
        "scale_ptr": "*fp32",
        "static_scale_ptr": "*fp32",
        "rows": "i64",
        "row_width": "i32",
        "num_groups": "i32",
        "group_dim": "i32",
        "num_cond": "i32",
        "sx_row": "i64",
        "sr_row": "i64",
        "sw_group": "i64",
        "sw": "i64",
        "sb_group": "i64",
        "sb": "i64",
        "sg_row": "i64",
        "ms_row_stride": "i64",
        "mt_row_stride": "i64",
        "mod_repeat": "i64",
        "mod_period": "i64",
        "sn_row": "i64",
        "eps": "fp32",
        "weight_offset": "fp32",
        "mod_scale_offset": "fp32",
        "in_w_ptr": "*bf16",
        "in_sw": "i64",
        "in_b_ptr": "*bf16",
        "in_sb": "i64",
        "in_eps": "fp32",
        "in_weight_offset": "fp32",
        "mod_row_offset": "i64",
    }
    constexprs: dict[str, object] = {
        "group_size": 256 if has_rms_norm else 64,
        "has_residual": has_rms_norm,
        "has_norm": has_rms_norm,
        "is_layer_norm": False,
        "has_norm_weight": has_rms_norm,
        "has_norm_bias": False,
        "is_grouped_affine": is_grouped_weight,
        "grouped_in_row": grouped_in_row,
        "has_norm_gate": True,
        "gate_is_sigmoid": gate_is_sigmoid,
        "has_mod_scale": False,
        "has_mod_shift": False,
        "mod_is_indexed": False,
        "mod_python_indexing": True,
        "mod_has_repeat": False,
        "mod_has_period": False,
        "norm_before_gate": True,
        "has_norm_out": has_rms_norm,
        "has_static_scale": False,
        "single_pass": single_pass,
        "block_g": block_g,
        "block_k": block_k,
        "accelerator_backend": target.backend,
        "reciprocal_scale": target.backend == "hip",
        "all_row_contiguous": not has_rms_norm,
        "gate_broadcast_width": gate_broadcast_width,
        "use_warp32": False,
        "pdl_launch_dependents": target.backend == "cuda" and int(target.arch) >= 100,
        "has_input_norm": has_rms_norm and not is_grouped_weight,
        "input_norm_is_layer": False,
        "has_input_norm_weight": has_rms_norm and not is_grouped_weight,
        "has_input_norm_bias": False,
        "affine_unit_stride": True,
    }
    source = ASTSource(
        int8_kernels.convrot_int8_norm_rotate_quantize_rows_kernel, sig, constexprs=constexprs
    )
    compiled = compile_and_assert_zero_spills(source, target, {"num_warps": num_warps})
    if target.backend == "cuda":
        assert ("griddepcontrol.launch_dependents" in compiled.asm["ptx"]) is (
            int(target.arch) >= 100
        )
    if has_rms_norm and block_k == 4096 and not grouped_in_row:
        compile_and_assert_zero_spills(
            ASTSource(
                int8_kernels.convrot_int8_norm_rotate_quantize_rows_kernel,
                sig,
                constexprs={**constexprs, "norm_before_gate": False},
            ),
            target,
            {"num_warps": num_warps},
        )
    if has_rms_norm and block_k in (4096, 8192) and not grouped_in_row:
        # Also verify LayerNorm + indexed AdaLN + LayerNorm input_norm compiles zero-spill.
        compile_and_assert_zero_spills(
            ASTSource(
                int8_kernels.convrot_int8_norm_rotate_quantize_rows_kernel,
                sig,
                constexprs={
                    **constexprs,
                    "is_layer_norm": True,
                    "has_norm_bias": True,
                    "is_grouped_affine": False,
                    "has_norm_gate": False,
                    "has_mod_scale": True,
                    "has_mod_shift": True,
                    "mod_is_indexed": True,
                    "has_input_norm": True,
                    "input_norm_is_layer": True,
                    "has_input_norm_weight": True,
                    "has_input_norm_bias": True,
                },
            ),
            target,
            {"num_warps": num_warps},
        )


@pytest.mark.parametrize(
    ("target", "single_pass", "has_input_norm"),
    [
        *(
            pytest.param(
                target,
                sp,
                hin,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=(
                    f"{target.backend}-{target.arch}-"
                    f"{'single' if sp else 'two'}-{'sandwich' if hin else 'plain'}"
                ),
            )
            for target in (cuda_target(120), hip_target())
            for sp in (True, False)
            for hin in (False, True)
        ),
        pytest.param(cuda_target(80), True, True, id="cuda-80-single-sandwich"),
        pytest.param(cuda_target(89), False, False, id="cuda-89-two-plain"),
        pytest.param(cuda_target(121), True, True, id="cuda-121-single-sandwich"),
    ],
)
def test_fused_norm_rotate_quantize_dynamic_matches_eager_codegen(
    target: GPUTarget,
    single_pass: bool,
    has_input_norm: bool,
) -> None:
    """Unspecialized dynamic ``row_width``/strides emit identical vectorized ISA to eager."""
    int8_kernels = _load_int8_kernels()
    sig = {
        "x_ptr": "*bf16",
        "res_ptr": "*bf16",
        "w_ptr": "*bf16",
        "b_ptr": "*bf16",
        "gate_ptr": "*bf16",
        "ms_ptr": "*bf16",
        "mt_ptr": "*bf16",
        "mod_idx_ptr": "*bf16",
        "norm_out_ptr": "*bf16",
        "q_ptr": "*i8",
        "scale_ptr": "*fp32",
        "static_scale_ptr": "*fp32",
        "rows": "i32",
        "row_width": "i32",
        "group_dim": "i32",
        "num_cond": "i32",
        "sx_row": "i32",
        "sr_row": "i32",
        "sw_group": "i32",
        "sb_group": "i32",
        "sg_row": "i32",
        "ms_row_stride": "i32",
        "mt_row_stride": "i32",
        "mod_repeat": "i32",
        "mod_period": "i32",
        "sn_row": "i32",
        "eps": "fp32",
        "weight_offset": "fp32",
        "mod_scale_offset": "fp32",
        "in_w_ptr": "*bf16",
        "in_b_ptr": "*bf16",
        "in_eps": "fp32",
        "in_weight_offset": "fp32",
        "mod_row_offset": "i32",
    }
    constexprs: dict[str, object] = {
        "num_groups": 1,
        "sw": 1,
        "sb": 1,
        "in_sw": 1,
        "in_sb": 1,
        "group_size": 256,
        "has_residual": True,
        "has_norm": True,
        "is_layer_norm": False,
        "has_norm_weight": True,
        "has_norm_bias": False,
        "is_grouped_affine": False,
        "grouped_in_row": False,
        "has_norm_gate": False,
        "gate_is_sigmoid": False,
        "has_mod_scale": False,
        "has_mod_shift": False,
        "mod_is_indexed": False,
        "mod_python_indexing": True,
        "mod_has_repeat": False,
        "mod_has_period": False,
        "norm_before_gate": True,
        "has_norm_out": True,
        "has_static_scale": False,
        "single_pass": single_pass,
        "block_g": 1,
        "block_k": 4096,
        "accelerator_backend": target.backend,
        "reciprocal_scale": target.backend == "hip",
        "all_row_contiguous": True,
        "gate_broadcast_width": 1,
        "use_warp32": False,
        "pdl_launch_dependents": target.backend == "cuda" and int(target.arch) >= 100,
        "has_input_norm": has_input_norm,
        "input_norm_is_layer": False,
        "has_input_norm_weight": has_input_norm,
        "has_input_norm_bias": False,
        "affine_unit_stride": True,
    }
    # Inductor dynamic=True marks pointer alignment only, omitting divisibility on SymInt widths.
    dynamic_attrs = {(i,): [["tt.divisibility", 16]] for i in (*range(12), 19, 21, 32, 34)}
    eager_attrs = {
        (i,): [["tt.divisibility", 16]]
        for i in (*range(12), 13, 15, 17, 18, 19, 21, 23, 24, 25, 28, 32, 34)
    }
    dynamic_source = ASTSource(
        int8_kernels.convrot_int8_norm_rotate_quantize_rows_kernel,
        sig,
        constexprs=constexprs,
        attrs=dynamic_attrs,
    )
    eager_source = ASTSource(
        int8_kernels.convrot_int8_norm_rotate_quantize_rows_kernel,
        sig,
        constexprs=constexprs,
        attrs=eager_attrs,
    )
    compiled_dyn = compile_and_assert_zero_spills(dynamic_source, target, {"num_warps": 8})
    compiled_eag = triton.compile(eager_source, target=target, options={"num_warps": 8})
    asm_key = "amdgcn" if target.backend == "hip" else "ptx"
    assert compiled_dyn.asm[asm_key] == compiled_eag.asm[asm_key]


_ALL_REDUCE_NORM_CASES = [
    ("p2p-w2-k2048", ("p2p_push", 2, 2048, True, False)),
    ("host-w4-k4096", ("host_mapped", 4, 4096, True, False)),
    ("p2p-w2-k8192", ("p2p_push", 2, 8192, True, False)),
    ("host-w2-k2048-unaligned", ("host_mapped", 2, 2048, False, False)),
    ("p2p-w2-k8192-adaln-inln", ("p2p_push", 2, 8192, True, True)),
    ("host-w4-k8192-adaln-inln", ("host_mapped", 4, 8192, True, True)),
]


@pytest.mark.parametrize(
    ("target", "transport", "world_size", "block_k", "is_vec16", "adaln_inln"),
    [
        *(
            pytest.param(
                target,
                *case,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=f"{target.backend}-{target.arch}-{cid}",
            )
            for target in (cuda_target(120), hip_target())
            for cid, case in _ALL_REDUCE_NORM_CASES
        ),
        pytest.param(
            hip_target("gfx1200"),
            *_ALL_REDUCE_NORM_CASES[1][1],
            marks=REQUIRES_LINUX_HIP,
            id="hip-gfx1200-host-w4-k4096",
        ),
        pytest.param(
            cuda_target(80),
            *_ALL_REDUCE_NORM_CASES[0][1],
            id="cuda-80-p2p-w2-k2048",
        ),
        pytest.param(
            cuda_target(80),
            "host_mapped",
            4,
            4096,
            True,
            True,
            id="cuda-80-host-w4-k4096-adaln-inln",
        ),
        pytest.param(
            cuda_target(89),
            "host_mapped",
            4,
            4096,
            True,
            True,
            id="cuda-89-host-w4-k4096-adaln-inln",
        ),
    ],
)
def test_all_reduce_norm_rotate_quantize_kernel_compiles_zero_spills(
    target: GPUTarget,
    transport: str,
    world_size: int,
    block_k: int,
    is_vec16: bool,
    adaln_inln: bool,
) -> None:
    int8_kernels = _load_int8_kernels()
    accel = AcceleratorTarget.from_compiler_target(target)
    use_warp32 = supports_warp32_rotation(accel, block_k, 256)
    num_warps = warp32_num_warps(block_k) if use_warp32 else row_reduction_num_warps(block_k)
    sig = {
        "x_ptr": "*bf16",
        "res_ptr": "*bf16",
        "w_ptr": "*bf16",
        "b_ptr": "*bf16",
        "gate_ptr": "*bf16",
        "ms_ptr": "*bf16",
        "mt_ptr": "*bf16",
        "mod_idx_ptr": "*i32",
        "norm_out_ptr": "*bf16",
        "q_ptr": "*i8",
        "scale_ptr": "*fp32",
        "static_scale_ptr": "*fp32",
        "data_ptrs_ptr": "*i64",
        "flag_ptrs_ptr": "*i64",
        "state_ptr": "*i64",
        "rank": "i32",
        "rows": "i32",
        "num_cond": "i32",
        "row_units": "i32",
        "slot_units": "i64",
        "row_slot_units": "i32",
        "flag_row_stride": "i32",
        "sr_row": "i64",
        "sw": "i64",
        "sb": "i64",
        "sg_row": "i64",
        "ms_row_stride": "i64",
        "mt_row_stride": "i64",
        "mod_repeat": "i64",
        "mod_period": "i64",
        "sn_row": "i64",
        "eps": "fp32",
        "weight_offset": "fp32",
        "mod_scale_offset": "fp32",
        "timeout_ns": "i64",
        "in_w_ptr": "*bf16",
        "in_sw": "i64",
        "in_b_ptr": "*bf16",
        "in_sb": "i64",
        "in_eps": "fp32",
        "in_weight_offset": "fp32",
    }
    constexprs: dict[str, object] = {
        "group_size": 256,
        "world_size": world_size,
        "num_slots": 2,
        "block_k": block_k,
        "vec_elems": 8,
        "is_p2p_push": transport == "p2p_push",
        "is_vec16": is_vec16,
        "has_residual": True,
        "has_norm": True,
        "is_layer_norm": adaln_inln,
        "has_norm_weight": True,
        "has_norm_bias": adaln_inln,
        "has_norm_gate": not adaln_inln,
        "gate_is_sigmoid": False,
        "has_mod_scale": adaln_inln,
        "has_mod_shift": adaln_inln,
        "mod_is_indexed": adaln_inln,
        "mod_python_indexing": True,
        "mod_has_repeat": False,
        "mod_has_period": False,
        "norm_before_gate": True,
        "has_norm_out": True,
        "has_static_scale": False,
        "accelerator_backend": target.backend,
        "reciprocal_scale": target.backend == "hip",
        "use_warp32": use_warp32,
        "pdl_launch_dependents": target.backend == "cuda" and target.arch >= 120,
        "has_input_norm": True,
        "input_norm_is_layer": adaln_inln,
        "has_input_norm_weight": True,
        "has_input_norm_bias": adaln_inln,
        "affine_unit_stride": True,
    }
    source = ASTSource(
        int8_kernels.convrot_int8_all_reduce_norm_rotate_quantize_rows_kernel,
        sig,
        constexprs=constexprs,
        attrs={},
    )
    compiled = compile_and_assert_zero_spills(source, target, {"num_warps": num_warps})
    if target.backend == "hip":
        assert not re.search(r"atomic_[^\n]*(SCOPE_SYS|sc0 sc1)", compiled.asm["amdgcn"])
    else:
        assert not re.search(r"\batom\.[^\n]*\.sys\b", compiled.asm["ptx"])


def test_can_fuse_grouped_in_row_sub_group_size_contracts() -> None:
    # Supported sub-group-size shapes: group_size % group_dim == 0, row aligned, <= 4096 tile.
    for g, h, gs in (
        (32, 128, 256),
        (24, 128, 256),
        (16, 128, 256),
        (16, 64, 256),
        (64, 64, 256),
        (64, 32, 64),
        (16, 16, 256),
        (4, 2048, 256),
    ):
        assert can_fuse_grouped_in_row(g, h, gs), (g, h, gs)
    # Rejected: exceeds 4096 sub-group spill bound, straddles Hadamard group, or non-divisor.
    for g, h, gs in (
        (48, 128, 256),
        (64, 128, 256),
        (3, 128, 256),
        (32, 96, 256),
        (0, 128, 256),
        (32, 0, 256),
        (32, 128, 0),
    ):
        assert not can_fuse_grouped_in_row(g, h, gs), (g, h, gs)


@pytest.mark.parametrize(
    ("target", "has_rms_norm", "has_static_scale"),
    [
        *(
            pytest.param(
                target,
                has_norm,
                has_static,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=f"{target.backend}-{target.arch}-{cid}",
            )
            for target in (cuda_target(120), hip_target())
            for cid, has_norm, has_static in (
                ("no-norm-static-1pass", False, True),
                ("no-norm-dyn-2pass", False, False),
                ("norm-static-2pass", True, True),
            )
        ),
        pytest.param(cuda_target(80), False, False, id="cuda-80-no-norm-dyn-2pass"),
    ],
)
def test_two_pass_residual_streaming_and_inter_pass_barrier(
    target: GPUTarget,
    has_rms_norm: bool,
    has_static_scale: bool,
) -> None:
    """Wide residual prep streams in 1 pass without reductions and barriers Pass 1->2 otherwise."""
    int8_kernels = _load_int8_kernels()
    sig = {
        "x_ptr": "*bf16",
        "res_ptr": "*bf16",
        "w_ptr": "*bf16",
        "b_ptr": "*bf16",
        "gate_ptr": "*bf16",
        "ms_ptr": "*bf16",
        "mt_ptr": "*bf16",
        "mod_idx_ptr": "*bf16",
        "norm_out_ptr": "*bf16" if has_rms_norm else "*i8",
        "q_ptr": "*i8",
        "scale_ptr": "*fp32",
        "static_scale_ptr": "*fp32",
        "rows": "i32",
        "row_width": "i32",
        "num_groups": "i32",
        "group_dim": "i32",
        "num_cond": "i32",
        "sx_row": "i32",
        "sr_row": "i32",
        "sw_group": "i32",
        "sw": "i32",
        "sb_group": "i32",
        "sb": "i32",
        "sg_row": "i32",
        "ms_row_stride": "i32",
        "mt_row_stride": "i32",
        "mod_repeat": "i32",
        "mod_period": "i32",
        "sn_row": "i32",
        "eps": "fp32",
        "weight_offset": "fp32",
        "mod_scale_offset": "fp32",
        "in_w_ptr": "*bf16",
        "in_sw": "i32",
        "in_b_ptr": "*bf16",
        "in_sb": "i32",
        "in_eps": "fp32",
        "in_weight_offset": "fp32",
        "mod_row_offset": "i32",
    }
    constexprs: dict[str, object] = {
        "group_size": 256,
        "has_residual": True,
        "has_norm": has_rms_norm,
        "is_layer_norm": False,
        "has_norm_weight": has_rms_norm,
        "has_norm_bias": False,
        "is_grouped_affine": False,
        "grouped_in_row": False,
        "has_norm_gate": False,
        "gate_is_sigmoid": False,
        "has_mod_scale": False,
        "has_mod_shift": False,
        "mod_is_indexed": False,
        "mod_python_indexing": True,
        "mod_has_repeat": False,
        "mod_has_period": False,
        "norm_before_gate": True,
        "has_norm_out": has_rms_norm,
        "has_static_scale": has_static_scale,
        "single_pass": False,
        "block_g": 1,
        "block_k": 2048,
        "accelerator_backend": target.backend,
        "reciprocal_scale": target.backend == "hip",
        "all_row_contiguous": False,
        "gate_broadcast_width": 1,
        "use_warp32": True,
        "pdl_launch_dependents": False,
        "has_input_norm": False,
        "input_norm_is_layer": False,
        "has_input_norm_weight": False,
        "has_input_norm_bias": False,
        "affine_unit_stride": True,
    }
    source = ASTSource(
        int8_kernels.convrot_int8_norm_rotate_quantize_rows_kernel,
        sig,
        constexprs=constexprs,
        attrs={(i,): [["tt.divisibility", 16]] for i in (*range(12), 32, 34)},
    )
    compiled = compile_and_assert_zero_spills(source, target, {"num_warps": 8})
    needs_two_passes = has_rms_norm or not has_static_scale
    assert compiled.asm["ttgir"].count("scf.for ") == (2 if needs_two_passes else 1)
    if needs_two_passes:
        if target.backend == "hip":
            amdgcn = compiled.asm["amdgcn"]
            assert "s_wait_storecnt" in amdgcn
            assert "s_barrier_wait" in amdgcn
            assert "global_inv" in amdgcn
        else:
            assert "bar.sync" in compiled.asm["ptx"]


@pytest.mark.parametrize(
    ("target", "dtype_str", "num_projs", "block_m", "block_k", "bias_mask"),
    [
        *(
            pytest.param(
                target,
                dtype_str,
                num_projs,
                block_m,
                block_k,
                bias_mask,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=f"{target.backend}-{target.arch}-{dtype_str}-p{num_projs}-bm{block_m}-b{bias_mask}",
            )
            for target in (cuda_target(120), hip_target())
            for dtype_str, num_projs, block_m, block_k, bias_mask in (
                ("bf16", 1, 4, 512, 1),
                ("bf16", 2, 4, 512, 3),
                ("bf16", 4, 4, 512, 15),
                ("fp32", 2, 4, 256, 3),
            )
        ),
        pytest.param(cuda_target(80), "bf16", 2, 4, 512, 3, id="cuda-80-bf16-p2-bm4-b3"),
    ],
)
def test_unquantized_multi_gemv_kernel_compiles_zero_spills(
    target: GPUTarget,
    dtype_str: str,
    num_projs: int,
    block_m: int,
    block_k: int,
    bias_mask: int,
) -> None:
    """Verify linear_unquantized_multi_gemv_kernel compiles zero-spill on CUDA and RDNA4."""
    from piper_kernels._triton.amd_compiler_workarounds import (  # noqa: PLC0415
        lds_only_fence_options,
    )
    from piper_kernels.ops._linear.kernels import (  # noqa: PLC0415
        linear_unquantized_multi_gemv_kernel,
    )

    ptr = f"*{dtype_str}"
    sig: dict[str, str] = {"x_ptr": ptr}
    for idx in range(4):
        sig.update(
            {
                f"w{idx}_ptr": ptr,
                f"b{idx}_ptr": ptr,
                f"o{idx}_ptr": ptr,
                f"n{idx}": "i32",
                f"s_w{idx}e": "i32",
                f"s_w{idx}k": "i32",
                f"s_b{idx}": "i32",
            }
        )
    sig.update({"rows": "i32", "hidden_size": "i32", "stride_xm": "i32", "stride_xk": "i32"})
    source = ASTSource(
        linear_unquantized_multi_gemv_kernel,
        sig,
        constexprs={
            "num_projs": num_projs,
            "block_m": block_m,
            "block_k": block_k,
            "bias_mask": bias_mask,
        },
        attrs={},
    )
    opts: dict[str, object] = {"num_warps": 2, **lds_only_fence_options(target.backend == "hip")}
    compile_and_assert_zero_spills(source, target, opts)
