"""Offline smoke coverage after separating NVIDIA dense Piper execution."""

import re
import sys
from collections.abc import Callable
from dataclasses import replace

import pytest
import torch
import triton
from _nvidia_resources import (
    ATTENTION_STACK_BUDGET_BYTES,
    compile_with_spill_stores,
    stack_frame_bytes,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.mixed_int8 import _MixedInt8StageHook
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._kernels.qk_quantization.int8.sage import triton as sage_q
from piper_kernels.attention._piper import (
    _kv_compile,
    _quantization,
)
from piper_kernels.attention._piper._nvidia.gluon_async_copy import _dense_piper_attention_kernel
from piper_kernels.attention._piper._nvidia.policy import select_execution_plan
from piper_kernels.attention._piper._nvidia.triton import _piper_attention_kernel

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="offline compiler coverage on Linux"
)


def _compile_pointer_dense(
    monkeypatch: pytest.MonkeyPatch,
    architecture: int,
    head_dim: int,
    window_mode: str,
    store_lse: bool,
    aligned_queries: bool,
) -> None:
    causal = window_mode != "none"
    plan = replace(
        select_execution_plan(
            AcceleratorTarget("cuda", f"sm{architecture}"),
            head_dim=head_dim,
            is_causal=causal,
            query_length=128 if aligned_queries else 129,
            window_mode=window_mode,
        ),
        use_tensor_descriptors=False,
    )
    # Launch options and plan fields for other kernels or launch paths are not
    # Triton kernel parameters.
    constants = {
        name: value
        for name, value in plan.as_dict().items()
        if name in _piper_attention_kernel.arg_names
    }
    constants.update(
        query_heads_per_kv_head=3,
        head_dim=head_dim,
        window_mode=window_mode,
        store_lse=store_lse,
        block_n=64,
        aligned_queries=aligned_queries,
        unmasked_key_tiles=window_mode == "none",
        use_query_tensor_descriptor=False,
        full_query=False,
        contiguous_output=False,
        query_group_size=8 if architecture == 120 and head_dim == 64 and causal else 0,
    )
    if not store_lse:
        constants["lse_ptr"] = None
    signature = {name: "i32" for name in _piper_attention_kernel.arg_names if name not in constants}
    signature.update(
        query_ptr="*i8",
        query_descriptor="*i8",
        key_ptr="*i8",
        value_ptr="*i8",
        query_scale_ptr="*fp32",
        key_scale_ptr="*fp32",
        key_center_ptr="*fp32",
        value_scale_multiplier_ptr="*fp32",
        value_log_scale_ptr="*fp16",
        value_mean_ptr="*fp32",
        output_ptr="*fp16",
        window_left="i64",
        window_right="i64",
    )
    signature["lse_ptr"] = "*fp32" if store_lse else "constexpr"
    # Install only the compiler-stage rewrite; no device/driver probe is needed.
    monkeypatch.setattr(
        triton.knobs.runtime, "add_stages_inspection_hook", _MixedInt8StageHook(None)
    )
    compiled = triton.compile(
        ASTSource(_piper_attention_kernel, signature, constexprs=constants),
        target=GPUTarget("cuda", architecture, 32),
        options={"num_warps": plan.num_warps, "num_stages": plan.num_stages},
    )
    assert compiled.asm["cubin"]
    assert ".s32.s8.s8.s32" in compiled.asm["ptx"]
    assert ".s32.u8.s8.s32" in compiled.asm["ptx"]
    assert "piper_attention_u8s8_dot_marker" not in compiled.asm["ptx"]


def _compile_sm89_gluon_dense(
    monkeypatch: pytest.MonkeyPatch,
    head_dim: int,
    window_mode: str,
    store_lse: bool,
    full_launch: bool,
    quantized_query: bool,
) -> None:
    causal = window_mode != "none"
    plan = select_execution_plan(
        AcceleratorTarget("cuda", "sm89"),
        head_dim=head_dim,
        is_causal=causal,
        query_length=129,
        quantized_query=quantized_query,
        window_mode=window_mode,
    )
    assert plan.attention_kernel == "gluon_async_copy"
    constants = {
        "query_heads_per_kv_head": 3,
        "head_dim": head_dim,
        "window_mode": window_mode,
        "store_lse": store_lse,
        "block_q": plan.block_m,
        "quantize_query": plan.fuse_query_quantization,
        "full_query": full_launch,
        "contiguous_output": full_launch,
        # Quantized producers supply K64-padded K/V metadata.
        "padded_kv": quantized_query,
    }
    if plan.fuse_query_quantization:
        constants["query_scale_ptr"] = None
    if not store_lse:
        constants["lse_ptr"] = None
    signature = {
        name: "i32" for name in _dense_piper_attention_kernel.arg_names if name not in constants
    }
    signature.update(
        query_ptr="*bf16" if plan.fuse_query_quantization else "*i8",
        key_ptr="*i8",
        value_ptr="*i8",
        query_scale_ptr="constexpr" if plan.fuse_query_quantization else "*fp32",
        key_scale_ptr="*fp32",
        key_center_ptr="*fp32",
        multiplier_ptr="*fp32",
        value_mean_ptr="*fp32",
        output_ptr="*bf16",
        softmax_scale="fp32",
        window_left="i64",
        window_right="i64",
    )
    signature["lse_ptr"] = "*fp32" if store_lse else "constexpr"
    # A launch specializes pointers, K64/Q64-padded storage lengths, and Q strides
    # as 16-byte aligned, which every cp.async copy requires. Window coordinates and
    # output strides stay unspecialized.
    aligned = [
        name
        for name in signature
        if name not in constants
        and (name.endswith(("_ptr", "_storage")) or name.startswith("stride_q"))
    ]
    attrs = {
        (_dense_piper_attention_kernel.arg_names.index(name),): [["tt.divisibility", 16]]
        for name in aligned
    }
    options = {"num_warps": plan.num_warps, "num_stages": plan.num_stages}
    if plan.max_registers is not None:
        options["maxnreg"] = plan.max_registers
    monkeypatch.setattr(
        triton.knobs.runtime, "add_stages_inspection_hook", _MixedInt8StageHook(None)
    )
    compiled = triton.compile(
        GluonASTSource(_dense_piper_attention_kernel, signature, constexprs=constants, attrs=attrs),
        target=GPUTarget("cuda", 89, 32),
        options=options,
    )
    assert compiled.asm["cubin"]
    assert ".s32.s8.s8.s32" in compiled.asm["ptx"]
    assert ".s32.u8.s8.s32" in compiled.asm["ptx"]
    assert "piper_attention_u8s8_dot_marker" not in compiled.asm["ptx"]
    # This is the exact SM89 production kernel, unlike the pointer variants above.
    assert stack_frame_bytes(compiled.asm["cubin"]) <= ATTENTION_STACK_BUDGET_BYTES


@pytest.mark.parametrize("architecture", [89, 120])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    ("window_mode", "store_lse"),
    [("none", False), ("causal", False), ("windowed", True)],
)
@pytest.mark.parametrize("aligned_queries", [False, True])
def test_nvidia_pointer_kernel_retains_signed_and_mixed_mma(
    monkeypatch, architecture, head_dim, window_mode, store_lse, aligned_queries
):
    _compile_pointer_dense(
        monkeypatch, architecture, head_dim, window_mode, store_lse, aligned_queries
    )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    ("window_mode", "store_lse"),
    [("none", False), ("causal", False), ("windowed", True)],
)
@pytest.mark.parametrize("full_launch", [False, True])
@pytest.mark.parametrize("quantized_query", [False, True])
def test_sm89_gluon_kernel_retains_signed_and_mixed_mma(
    monkeypatch, head_dim, window_mode, store_lse, full_launch, quantized_query
):
    _compile_sm89_gluon_dense(
        monkeypatch, head_dim, window_mode, store_lse, full_launch, quantized_query
    )


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("window_mode", ["none", "causal"])
def test_nvidia_dense_store_lse_non_windowed_compile(monkeypatch, head_dim, window_mode):
    for architecture in (89, 120):
        _compile_pointer_dense(
            monkeypatch,
            architecture,
            head_dim,
            window_mode,
            store_lse=True,
            aligned_queries=False,
        )
    _compile_sm89_gluon_dense(
        monkeypatch,
        head_dim,
        window_mode,
        store_lse=True,
        full_launch=True,
        quantized_query=False,
    )


@pytest.mark.parametrize("architecture", [89, 120])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_nvidia_value_preparation_accepts_runtime_head_count(architecture, head_dim):
    constants = {
        "store_log_scale": True,
        "scale_by_p_range": True,
        "tile_layout": False,
        "scatter_slots": False,
        "head_dim": head_dim,
        "has_key_lengths": False,
    }
    kernel = _quantization._quantize_value_k1024_kernel
    signature = {name: "i32" for name in kernel.arg_names if name not in constants}
    signature.update(
        value_ptr="*fp16",
        output_ptr="*i8",
        scale_multiplier_ptr="*fp32",
        log_scale_ptr="*fp16",
        value_mean_ptr="*fp32",
        slot_ids_ptr="*i8",
    )
    compiled = triton.compile(
        ASTSource(kernel, signature, constexprs=constants),
        target=GPUTarget("cuda", architecture, 32),
        options={"num_warps": 4},
    )
    assert compiled.asm["cubin"]


_KV_COMPILE_TARGETS = (
    GPUTarget("cuda", 75, 32),
    GPUTarget("cuda", 80, 32),
    GPUTarget("cuda", 86, 32),
    GPUTarget("cuda", 89, 32),
    GPUTarget("cuda", 120, 32),
    GPUTarget("hip", "gfx942", 64),
    GPUTarget("hip", "gfx1100", 32),
    GPUTarget("hip", "gfx1151", 32),
    GPUTarget("hip", "gfx1201", 32),
)


def _assert_zero_spill_kernels(
    target: GPUTarget,
    expected_count: int,
    compile_call: Callable[
        [Callable[[object, object, dict[str, object]], object] | None], tuple[object, ...]
    ],
    *,
    check_sgpr_spills: bool = True,
) -> None:
    if target.backend == "cuda":
        spill_counts: list[int] = []

        def _compile_cuda(source: object, tgt: object, options: dict[str, object]) -> object:
            compiled, spills = compile_with_spill_stores(source, tgt, options)  # type: ignore[arg-type]
            assert compiled.asm.get("cubin")
            spill_counts.append(spills)
            return compiled

        compile_call(_compile_cuda)
        assert spill_counts == [0] * expected_count
        return

    compiled_kernels = compile_call(None)
    assert len(compiled_kernels) == expected_count
    for compiled in compiled_kernels:
        assert compiled.asm.get("hsaco")  # type: ignore[attr-defined]
        assert compiled.metadata.global_scratch_size == 0  # type: ignore[attr-defined]
        amdgcn = compiled.asm.get("amdgcn", "")  # type: ignore[attr-defined]
        assert amdgcn
        vgpr_spills = re.search(r"vgpr_spill[^:]*:\s*(\d+)", amdgcn)
        sgpr_spills = re.search(r"sgpr_spill[^:]*:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None or priv_size is not None
        if vgpr_spills is not None:
            assert int(vgpr_spills.group(1)) == 0
        if check_sgpr_spills:
            assert sgpr_spills is not None
            assert int(sgpr_spills.group(1)) == 0
        if priv_size is not None:
            assert int(priv_size.group(1)) == 0


_NVIDIA_QUERY_TARGETS = (
    GPUTarget("cuda", 80, 32),
    GPUTarget("cuda", 86, 32),
    GPUTarget("cuda", 89, 32),
    GPUTarget("cuda", 120, 32),
)


@pytest.mark.parametrize("target", _NVIDIA_QUERY_TARGETS, ids=lambda t: f"{t.backend}-{t.arch}")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_per_row_query_quantize_compile_zero_spills(
    target: GPUTarget,
    dtype: torch.dtype,
    head_dim: int,
) -> None:
    triton_dtype = _kv_compile.validate_kv_compile_args(dtype, head_dim)
    source = _kv_compile.build_kernel_source(
        sage_q.quantize_query_per_thread_kernel,
        constants={"head_dim": head_dim, "per_row": True},
        overrides={
            "query_ptr": f"*{triton_dtype}",
            "output_ptr": "*i8",
            "scale_ptr": "*fp32",
            "softmax_scale": "fp32",
        },
    )
    _, spills = compile_with_spill_stores(source, target, {"num_warps": 4})  # type: ignore[arg-type]
    assert spills == 0


@pytest.mark.parametrize("target", _KV_COMPILE_TARGETS, ids=lambda t: f"{t.backend}-{t.arch}")
@pytest.mark.parametrize("num_waves", [1, 2, 8])
@pytest.mark.parametrize("is_contiguous", [True, False])
def test_merge_attention_lse_9_target_compile_zero_spills(
    target: GPUTarget,
    num_waves: int,
    is_contiguous: bool,
) -> None:
    _assert_zero_spill_kernels(
        target,
        1,
        lambda compile_fn: (
            _kv_compile.compile_merge_attention_lse_kernel(
                target,
                dtype=torch.bfloat16,
                head_dim=128 if is_contiguous else 96,
                num_waves=num_waves,
                is_contiguous=is_contiguous,
                in_place_0=False,
                compile_fn=compile_fn,
            ),
        ),
        check_sgpr_spills=not (target.backend == "hip" and not is_contiguous and num_waves == 8),
    )
