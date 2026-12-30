"""Offline Triton compilation, zero-spill, ISA, and HIP specialization tests for collectives."""

from __future__ import annotations

import re

import pytest
import torch
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels.collectives import CollectiveTransport
from piper_kernels.collectives._collectives import kernels as collective_kernels

_OFFLINE_TARGETS = [
    *[cuda_target(arch) for arch in (80, 120)],
    pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP),
]


def chunked_collective_ast_source(
    *,
    op_kind: str,
    ptr_sig: str,
    transport: CollectiveTransport,
    world_size: int,
    block_elems: int,
    vec_elems: int,
    is_vec16: bool,
    **overrides: object,
) -> ASTSource:
    """Build an ``ASTSource`` for ``collective_chunked_kernel`` offline compilation."""
    sig = {
        "in_ptr": ptr_sig,
        "out_ptr": ptr_sig,
        "data_ptrs_ptr": "*i64",
        "flag_ptrs_ptr": "*i64",
        "state_ptr": "*i64",
        "rank": "i32",
        "total_units": "i64",
        "inner_elems": "i64",
        "slot_units": "i64",
        "chunk_cap_units": "i64",
        "num_chunks": "i64",
        "num_blocks": "i32",
        "flag_row_stride": "i32",
        "timeout_ns": "i64",
        "use_i64_strided": "i1",
        "skip_self_copy": "i1",
        "op_kind": "constexpr",
        "world_size": "constexpr",
        "num_slots": "constexpr",
        "block_elems": "constexpr",
        "vec_elems": "constexpr",
        "is_p2p_push": "constexpr",
        "is_vec16": "constexpr",
        "is_outer_1": "constexpr",
        "is_single_tile": "constexpr",
    }
    constexprs: dict[str, object] = {
        "op_kind": op_kind,
        "world_size": world_size,
        "num_slots": 2,
        "block_elems": block_elems,
        "vec_elems": vec_elems,
        "is_p2p_push": transport == "p2p_push",
        "is_vec16": is_vec16,
        "is_outer_1": True,
        "is_single_tile": False,
        **overrides,
    }
    # Match do_not_specialize on all pointer args (no tt.divisibility or HIP pointer-range attrs).
    return ASTSource(
        collective_kernels.collective_chunked_kernel, sig, constexprs=constexprs, attrs={}
    )


def assert_compiled_zero_spills_and_isa(
    source: ASTSource,
    target: GPUTarget,
    *,
    num_warps: int = 4,
    expect_vec16: bool = True,
) -> None:
    """Compile a collective kernel offline and assert zero spills, ISA fences, and vectorization."""
    compiled = compile_and_assert_zero_spills(source, target, {"num_warps": num_warps})
    if target.backend == "hip":
        amdgcn = compiled.asm["amdgcn"]
        assert not re.search(r"atomic_[^\n]*(SCOPE_SYS|sc0 sc1)", amdgcn)
        if target.arch == "gfx1201":
            assert "global_wb scope:SCOPE_SYS" in amdgcn
            assert "global_inv scope:SCOPE_SYS" in amdgcn
            if expect_vec16:
                assert re.search(r"\b(?:global|buffer)_load_b128\b", amdgcn)
                assert re.search(r"\b(?:global|buffer)_store_b128\b", amdgcn)
        else:
            assert "buffer_wbl2 sc0 sc1" in amdgcn
            assert "buffer_inv sc0 sc1" in amdgcn
            if expect_vec16:
                assert "dwordx4" in amdgcn
        return

    ptx = compiled.asm["ptx"]
    assert re.search(r"\bfence\.(release|acquire|acq_rel)\.sys\b", ptx)
    assert "st.relaxed.sys.global.b64" in ptx
    assert "ld.relaxed.sys.global.b64" in ptx
    assert not re.search(r"\batom\.[^\n]*\.sys\b", ptx)
    if expect_vec16:
        assert "ld.global.v4.b32" in ptx
        assert re.search(r"st\.global(\.cs)?\.v4\.b32", ptx)


_ALL_REDUCE_CASES = [
    ("p2p-w2-decode-bf16", ("p2p_push", 2, 2, True, True, "*bf16", 8)),
    ("p2p-w4-decode-fp16", ("p2p_push", 4, 2, True, True, "*fp16", 8)),
    ("p2p-w2-chunked-fp32", ("p2p_push", 2, 2, False, True, "*fp32", 4)),
    ("host-w2-decode-bf16", ("host_mapped", 2, 2, True, True, "*bf16", 8)),
    ("host-w4-chunked3-bf16", ("host_mapped", 4, 3, False, True, "*bf16", 8)),
    ("host-w2-unaligned-tail", ("host_mapped", 2, 2, True, False, "*bf16", 8)),
]


@pytest.mark.parametrize(
    (
        "target",
        "transport",
        "world_size",
        "num_slots",
        "single_tile",
        "is_vec16",
        "dtype_sig",
        "vec_elems",
    ),
    [
        *(
            pytest.param(
                target,
                *case,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=f"{target.backend}-{target.arch}-{cid}",
            )
            for target in (cuda_target(120), hip_target("gfx1201"))
            for cid, case in _ALL_REDUCE_CASES
        ),
        pytest.param(
            cuda_target(80),
            *_ALL_REDUCE_CASES[0][1],
            id="cuda-80-p2p-w2-decode-bf16",
        ),
    ],
)
def test_all_reduce_kernel_compiles_zero_spills_and_vectorized(
    target: GPUTarget,
    transport: CollectiveTransport,
    world_size: int,
    num_slots: int,
    single_tile: bool,
    is_vec16: bool,
    dtype_sig: str,
    vec_elems: int,
) -> None:
    source = chunked_collective_ast_source(
        op_kind="all_reduce",
        ptr_sig=dtype_sig,
        transport=transport,
        world_size=world_size,
        num_slots=num_slots,
        block_elems=128 * vec_elems,
        vec_elems=vec_elems,
        is_vec16=is_vec16,
        is_single_tile=single_tile,
    )
    assert_compiled_zero_spills_and_isa(source, target, num_warps=4, expect_vec16=is_vec16)


@pytest.mark.parametrize("target", _OFFLINE_TARGETS, ids=lambda t: f"{t.backend}-{t.arch}")
def test_barrier_kernel_compiles_zero_spills(target: GPUTarget) -> None:
    sig = {
        "flag_ptrs_ptr": "*i64",
        "state_ptr": "*i64",
        "rank": "i32",
        "flag_row_stride": "i32",
        "timeout_ns": "i64",
        "world_size": "constexpr",
        "num_slots": "constexpr",
        "is_p2p_push": "constexpr",
    }
    constexprs: dict[str, object] = {
        "world_size": 4,
        "num_slots": 2,
        "is_p2p_push": True,
    }
    source = ASTSource(
        collective_kernels.collective_barrier_kernel, sig, constexprs=constexprs, attrs={}
    )
    compile_and_assert_zero_spills(source, target, {"num_warps": 1})


@REQUIRES_LINUX_HIP
def test_hip_wide_storage_shares_specialization_with_small_mock_tensors() -> None:
    """HIP buffer-op (>2 GiB) pointers must share the exact specialization of warmup MockTensors."""
    from triton.backends.amd.compiler import HIPBackend  # noqa: PLC0415
    from triton.runtime.jit import MockTensor, create_function_from_signature  # noqa: PLC0415

    class _WideMockTensor(MockTensor):
        @staticmethod
        def ptr_range() -> int:
            return 1 << 32

    backend = HIPBackend(hip_target("gfx1201"))
    small_bf16 = MockTensor(torch.bfloat16)
    wide_bf16 = _WideMockTensor(torch.bfloat16)
    small_i64 = MockTensor(torch.int64)
    wide_i64 = _WideMockTensor(torch.int64)

    chunked_binder = create_function_from_signature(
        collective_kernels.collective_chunked_kernel.signature,
        collective_kernels.collective_chunked_kernel.params,
        backend,
    )
    _, spec_small, _ = chunked_binder(
        small_bf16,
        small_bf16,
        small_i64,
        small_i64,
        small_i64,
        0,
        1,
        0,
        1,
        0,
        1,
        1,
        16,
        0,
        False,
        False,
        op_kind="all_reduce",
        world_size=2,
        num_slots=2,
        block_elems=1024,
        vec_elems=8,
        is_p2p_push=True,
        is_vec16=True,
        is_outer_1=True,
        is_single_tile=True,
    )
    _, spec_wide, _ = chunked_binder(
        wide_bf16,
        wide_bf16,
        wide_i64,
        wide_i64,
        wide_i64,
        1,
        288,
        16,
        1 << 31,
        1 << 31,
        1 << 31,
        4,
        32,
        3_000_000_000,
        True,
        True,
        op_kind="all_reduce",
        world_size=2,
        num_slots=2,
        block_elems=1024,
        vec_elems=8,
        is_p2p_push=True,
        is_vec16=True,
        is_outer_1=True,
        is_single_tile=True,
    )
    assert spec_small == spec_wide

    barrier_binder = create_function_from_signature(
        collective_kernels.collective_barrier_kernel.signature,
        collective_kernels.collective_barrier_kernel.params,
        backend,
    )
    _, b_small, _ = barrier_binder(
        small_i64, small_i64, 0, 16, 0, world_size=2, num_slots=2, is_p2p_push=True
    )
    _, b_wide, _ = barrier_binder(
        wide_i64, wide_i64, 1, 32, 3_000_000_000, world_size=2, num_slots=2, is_p2p_push=True
    )
    assert b_small == b_wide

    fused_binder = create_function_from_signature(
        collective_kernels.collective_all_reduce_fused_rows_kernel.signature,
        collective_kernels.collective_all_reduce_fused_rows_kernel.params,
        backend,
    )
    _, f_small, _ = fused_binder(
        small_bf16,
        small_bf16,
        small_bf16,
        small_bf16,
        small_bf16,
        small_bf16,
        small_bf16,
        small_i64,
        small_bf16,
        small_i64,
        small_i64,
        small_i64,
        0,
        1,
        1,
        1,
        1,
        1,
        16,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1e-5,
        0.0,
        1.0,
        0,
        small_bf16,
        1,
        small_bf16,
        1,
        1e-5,
        0.0,
        world_size=2,
        num_slots=2,
        block_k=4096,
        vec_elems=8,
        is_p2p_push=True,
        is_vec16=True,
        has_residual=True,
        has_norm=True,
        is_layer_norm=True,
        has_norm_weight=True,
        has_norm_bias=True,
        has_norm_gate=False,
        gate_is_sigmoid=False,
        has_mod_scale=True,
        has_mod_shift=True,
        mod_is_indexed=True,
        mod_python_indexing=True,
        mod_has_repeat=False,
        mod_has_period=False,
        store_out=True,
        has_input_norm=True,
        input_norm_is_layer=True,
        has_input_norm_weight=True,
        has_input_norm_bias=True,
        affine_unit_stride=True,
    )
    _, f_wide, _ = fused_binder(
        wide_bf16,
        wide_bf16,
        wide_bf16,
        wide_bf16,
        wide_bf16,
        wide_bf16,
        wide_bf16,
        wide_i64,
        wide_bf16,
        wide_i64,
        wide_i64,
        wide_i64,
        1,
        2,
        3,
        288,
        1 << 31,
        288,
        32,
        2304,
        1,
        1,
        2304,
        2304,
        2304,
        2,
        3,
        1e-5,
        1.0,
        0.0,
        3_000_000_000,
        wide_bf16,
        1,
        wide_bf16,
        1,
        1e-5,
        1.0,
        world_size=2,
        num_slots=2,
        block_k=4096,
        vec_elems=8,
        is_p2p_push=True,
        is_vec16=True,
        has_residual=True,
        has_norm=True,
        is_layer_norm=True,
        has_norm_weight=True,
        has_norm_bias=True,
        has_norm_gate=False,
        gate_is_sigmoid=False,
        has_mod_scale=True,
        has_mod_shift=True,
        mod_is_indexed=True,
        mod_python_indexing=True,
        mod_has_repeat=False,
        mod_has_period=False,
        store_out=True,
        has_input_norm=True,
        input_norm_is_layer=True,
        has_input_norm_weight=True,
        has_input_norm_bias=True,
        affine_unit_stride=True,
    )
    assert f_small == f_wide


_CHUNKED_COLLECTIVE_CASES: list[tuple[str, tuple[object, ...]]] = [
    (
        "rs-p2p-w4-o1-bf16",
        (
            "reduce_scatter",
            "p2p_push",
            4,
            "*bf16",
            True,
            {"block_elems": 1024, "vec_elems": 8, "is_outer_1": True},
        ),
    ),
    (
        "rs-host-w4-o0-fp32",
        (
            "reduce_scatter",
            "host_mapped",
            4,
            "*fp32",
            True,
            {"block_elems": 512, "vec_elems": 4, "is_outer_1": False},
        ),
    ),
    (
        "rs-host-w3-o1-unaligned",
        (
            "reduce_scatter",
            "host_mapped",
            3,
            "*fp16",
            False,
            {"block_elems": 1024, "vec_elems": 8, "is_outer_1": True},
        ),
    ),
    ("ag-p2p-w4-o1", ("all_gather", "p2p_push", 4, "*i32", True, {"is_outer_1": True})),
    ("ag-host-w4-o0", ("all_gather", "host_mapped", 4, "*i32", True, {"is_outer_1": False})),
    ("ag-p2p-w2-unaligned", ("all_gather", "p2p_push", 2, "*u8", False, {"is_outer_1": True})),
    (
        "ag-host-w2-o0-unaligned",
        ("all_gather", "host_mapped", 2, "*u8", False, {"is_outer_1": False}),
    ),
]


@pytest.mark.parametrize(
    ("target", "op_kind", "transport", "world_size", "ptr_sig", "is_vec16", "extra"),
    [
        *(
            pytest.param(
                target,
                *case,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=f"{target.backend}-{target.arch}-{cid}",
            )
            for target in (cuda_target(120), hip_target("gfx1201"))
            for cid, case in _CHUNKED_COLLECTIVE_CASES
        ),
        pytest.param(
            cuda_target(80), *_CHUNKED_COLLECTIVE_CASES[0][1], id="cuda-80-rs-p2p-w4-o1-bf16"
        ),
        pytest.param(cuda_target(80), *_CHUNKED_COLLECTIVE_CASES[3][1], id="cuda-80-ag-p2p-w4-o1"),
    ],
)
def test_chunked_collective_kernel_compiles_zero_spills(
    target: GPUTarget,
    op_kind: str,
    transport: CollectiveTransport,
    world_size: int,
    ptr_sig: str,
    is_vec16: bool,
    extra: dict[str, object],
) -> None:
    overrides = dict(extra)
    block_elems = int(overrides.pop("block_elems", 512))  # type: ignore[arg-type]
    vec_elems = int(overrides.pop("vec_elems", 4 if is_vec16 else 1))  # type: ignore[arg-type]
    source = chunked_collective_ast_source(
        op_kind=op_kind,
        ptr_sig=ptr_sig,
        transport=transport,
        world_size=world_size,
        block_elems=block_elems,
        vec_elems=vec_elems,
        is_vec16=is_vec16,
        **overrides,
    )
    assert_compiled_zero_spills_and_isa(source, target, num_warps=4, expect_vec16=is_vec16)


_FUSED_ROWS_CASES = [
    ("p2p-w2-k4096-bf16", ("p2p_push", 2, 4096, 8, True, "*bf16", True)),
    ("p2p-w2-k4096-bf16-gate-before-norm", ("p2p_push", 2, 4096, 8, True, "*bf16", False)),
    ("host-w4-k8192-bf16", ("host_mapped", 4, 8192, 16, True, "*bf16", True)),
    ("p2p-w2-k2048-unaligned", ("p2p_push", 2, 2048, 8, False, "*fp16", True)),
]


@pytest.mark.parametrize(
    (
        "target",
        "transport",
        "world_size",
        "block_k",
        "num_warps",
        "is_vec16",
        "dtype_sig",
        "norm_before_gate",
    ),
    [
        *(
            pytest.param(
                target,
                *case,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=f"{target.backend}-{target.arch}-{cid}",
            )
            for target in (cuda_target(120), hip_target("gfx1201"))
            for cid, case in _FUSED_ROWS_CASES
        ),
        pytest.param(cuda_target(80), *_FUSED_ROWS_CASES[0][1], id="cuda-80-p2p-w2-k4096-bf16"),
    ],
)
def test_all_reduce_fused_rows_kernel_compiles_zero_spills(
    target: GPUTarget,
    transport: CollectiveTransport,
    world_size: int,
    block_k: int,
    num_warps: int,
    is_vec16: bool,
    dtype_sig: str,
    norm_before_gate: bool,
) -> None:
    sig = {
        "x_ptr": dtype_sig,
        "res_ptr": dtype_sig,
        "w_ptr": dtype_sig,
        "b_ptr": dtype_sig,
        "gate_ptr": dtype_sig,
        "ms_ptr": dtype_sig,
        "mt_ptr": dtype_sig,
        "mod_idx_ptr": "*i32",
        "out_ptr": dtype_sig,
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
        "eps": "fp32",
        "weight_offset": "fp32",
        "mod_scale_offset": "fp32",
        "timeout_ns": "i64",
        "in_w_ptr": dtype_sig,
        "in_sw": "i64",
        "in_b_ptr": dtype_sig,
        "in_sb": "i64",
        "in_eps": "fp32",
        "in_weight_offset": "fp32",
    }
    constexprs: dict[str, object] = {
        "world_size": world_size,
        "num_slots": 2,
        "block_k": block_k,
        "vec_elems": 8,
        "is_p2p_push": transport == "p2p_push",
        "is_vec16": is_vec16,
        "has_residual": True,
        "has_norm": True,
        "is_layer_norm": False,
        "has_norm_weight": True,
        "has_norm_bias": False,
        "has_norm_gate": True,
        "gate_is_sigmoid": False,
        "has_mod_scale": False,
        "has_mod_shift": False,
        "mod_is_indexed": False,
        "mod_python_indexing": True,
        "mod_has_repeat": False,
        "mod_has_period": False,
        "store_out": True,
        "norm_before_gate": norm_before_gate,
        "has_input_norm": True,
        "input_norm_is_layer": False,
        "has_input_norm_weight": True,
        "has_input_norm_bias": False,
        "affine_unit_stride": True,
    }
    source = ASTSource(
        collective_kernels.collective_all_reduce_fused_rows_kernel,
        sig,
        constexprs=constexprs,
        attrs={},
    )
    assert_compiled_zero_spills_and_isa(source, target, num_warps=num_warps, expect_vec16=is_vec16)
    if norm_before_gate and block_k in (4096, 8192):
        # Also verify LayerNorm + indexed AdaLN + sandwich LayerNorm compiles zero-spill.
        adaln_source = ASTSource(
            collective_kernels.collective_all_reduce_fused_rows_kernel,
            sig,
            constexprs={
                **constexprs,
                "is_layer_norm": True,
                "has_norm_bias": True,
                "has_norm_gate": False,
                "has_mod_scale": True,
                "has_mod_shift": True,
                "mod_is_indexed": True,
                "input_norm_is_layer": True,
                "has_input_norm_bias": True,
            },
            attrs={},
        )
        assert_compiled_zero_spills_and_isa(
            adaln_source, target, num_warps=num_warps, expect_vec16=is_vec16
        )
