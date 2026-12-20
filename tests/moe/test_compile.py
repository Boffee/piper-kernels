"""Kernel-level and offline compile tests for quantized and unquantized MoE."""

from __future__ import annotations

import re
import sys
from collections.abc import Collection
from functools import partial
from typing import Any, Literal

import pytest
import torch
import triton
from _accelerators import convrot_int8_w8a8_available, forbid_triton_driver
from _compile_matrix import arch_covering_params
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    SkippedKernel,
    assert_amdgcn_clean,
    assert_lds_only_fences,
    cuda_target,
    hip_target,
    only_compile_fns,
)
from _nvidia_resources import capture_cuda_spill_stores, register_count
from triton.backends.compiler import GPUTarget

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe import contracts as moe_contracts
from piper_kernels.ops._moe._amd import backend as amd_backend
from piper_kernels.ops._moe._compile import compile_moe_kernels
from piper_kernels.ops._moe._nvidia import backend as nv_backend
from piper_kernels.ops._moe.contracts import max_bucket_tiles, select_bucket_num_warps
from piper_kernels.ops._moe.kernels import moe_bucket_tokens_kernel

MoEFormat = Literal[
    "convrot_int8",
    "convrot_trellis",
]

_TRELLIS_MOE_GPU_AVAILABLE = convrot_int8_w8a8_available()


@pytest.mark.gpu
@pytest.mark.skipif(not _TRELLIS_MOE_GPU_AVAILABLE, reason="requires MoE GPU target")
def test_gpu_moe_bucket_tokens_inline_neg_one_init_prepoisoned() -> None:
    """Verify inline -1 initialization in ``moe_bucket_tokens_kernel`` overwrites stale tiles."""
    torch.manual_seed(1470)
    device = torch.device("cuda")

    for block_m in (2, 4, 8, 16):
        for num_pairs, num_slots, mode in (
            (1, 8, "all_miss"),
            (7, 4, "mixed"),
            (32, 256, "mixed"),
            (33, 5, "overflow"),
            (256, 16, "mixed"),
            (32, 1, "single_slot"),
        ):
            if mode == "all_miss":
                topk = torch.full((num_pairs,), -1, device=device, dtype=torch.int64)
            elif mode == "single_slot":
                topk = torch.zeros((num_pairs,), device=device, dtype=torch.int64)
            else:
                topk = torch.randint(
                    -2, num_slots + 2, (num_pairs,), device=device, dtype=torch.int64
                )
            max_tiles = max_bucket_tiles(num_pairs, num_slots, block_m)
            block_p = triton.next_power_of_2(max(16, num_pairs))
            # Pre-poison outputs to prove inline -1 initialization leaves zero stale entries.
            tile_slots = torch.full((max_tiles,), 777_777, device=device, dtype=torch.int32)
            tile_pair_ids = torch.full(
                (max_tiles, block_m), 999_999, device=device, dtype=torch.int32
            )
            moe_bucket_tokens_kernel[(1,)](
                topk,
                None,
                tile_slots,
                tile_pair_ids,
                num_slots,
                num_slots,
                num_pairs,
                max_tiles,
                block_p=block_p,
                block_m=block_m,
                has_slot_map=False,
                num_warps=select_bucket_num_warps(block_p),
            )

            by_slot: dict[int, list[int]] = {}
            for pair_idx, slot_val in enumerate(topk.tolist()):
                if 0 <= slot_val < num_slots:
                    by_slot.setdefault(slot_val, []).append(pair_idx)
            exp_slots = [-1] * max_tiles
            exp_pairs = [[-1] * block_m for _ in range(max_tiles)]
            tile_idx = 0
            for slot_val in sorted(by_slot):
                pairs = by_slot[slot_val]
                for start in range(0, len(pairs), block_m):
                    exp_slots[tile_idx] = slot_val
                    for lane, pair_idx in enumerate(pairs[start : start + block_m]):
                        exp_pairs[tile_idx][lane] = pair_idx
                    tile_idx += 1
            assert tile_slots.tolist() == exp_slots
            assert tile_pair_ids.tolist() == exp_pairs


_SM120_SHARED_MEMORY_LIMIT = 99 * 1024


# Primary representative ISAs for offline compile matrices: sm120 gets full
# coverage, sm80/sm89 partition matrices via arch_cases/arch_covering_params, and
# identical/alias ISAs (sm86 == sm89 PTX, sm121 == sm120 ISA, gfx1200 == gfx1201 ISA)
# are covered by the consolidated smoke canaries below.
_NVIDIA_PRIMARY = cuda_target(120)
_NVIDIA_SPLIT = (cuda_target(80), cuda_target(89))
_NVIDIA_TARGETS = [
    cuda_target(80),
    cuda_target(89),
    cuda_target(120),
]


_AMD_TARGETS = [
    hip_target("gfx1201"),
]

_ACTIVATE_KERNEL_FNS = frozenset(
    {
        "moe_activate_kernel",
        "moe_int8_activate_quant_kernel",
        "moe_int8_quantize_split_kernel",
        "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel",
        "moe_trellis_int8_dot4_up_lds_amd_kernel",
    }
)

_TRELLIS_KERNEL_FNS = frozenset(
    {
        "trellis_decode_slots_int8_kernel",
        "moe_trellis_w8a8_gemm_nvidia_kernel",
        "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel",
        "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel",
        "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel",
        "moe_trellis_w8a8_gemm_amd_kernel",
        "moe_trellis_int8_dot4_gemv_amd_kernel",
        "moe_trellis_int8_dot4_down_fused_amd_kernel",
        "moe_trellis_int8_dot4_down_fused_coop_amd_kernel",
        "moe_trellis_int8_dot4_up_lds_amd_kernel",
        "moe_trellis_int8_batched_amd_kernel",
    }
)

_SLOT_MAP_KERNEL_FNS = frozenset(
    {
        "moe_bucket_tokens_kernel",
        "moe_prefill_bucket_count_kernel",
        "moe_int8_activate_quant_kernel",
        "moe_m1_weighted_reduce_kernel",
        "moe_int8_gemv_kernel",
        "moe_int8_down_fused_kernel",
        "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel",
        "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel",
        "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel",
        "moe_trellis_int8_dot4_gemv_amd_kernel",
        "moe_trellis_int8_dot4_down_fused_amd_kernel",
        "moe_trellis_int8_dot4_down_fused_coop_amd_kernel",
        "moe_trellis_int8_dot4_up_lds_amd_kernel",
        "moe_trellis_int8_batched_amd_kernel",
    }
)


def _compile_nvidia_and_assert_clean(
    target: GPUTarget,
    *,
    check_int8_mma: bool = False,
    max_spill_stores: dict[str, int] | None = None,
    only_fns: Collection[str] | None = None,
    **kwargs: Any,
) -> dict[str, triton.compiler.CompiledKernel]:
    spills_by_hash, compiler = capture_cuda_spill_stores()
    active_compiler = compiler if only_fns is None else only_compile_fns(only_fns, compiler)
    compiled = compile_moe_kernels(target, compiler=active_compiler, **kwargs)
    assert compiled
    split_k = kwargs.get("split_k", 1)
    compiled_real = 0
    for name, kernel in compiled.items():
        if isinstance(kernel, SkippedKernel):
            continue
        compiled_real += 1
        assert kernel.asm.get("cubin")
        ptx = kernel.asm.get("ptx", "")
        assert ptx
        limit = 0 if max_spill_stores is None else max_spill_stores.get(name, 0)
        assert spills_by_hash[kernel.hash] <= limit
        assert kernel.metadata.shared <= _SM120_SHARED_MEMORY_LIMIT
        if check_int8_mma and name.startswith("int8_grouped"):
            assert "mma.sync" in ptx or "wgmma.mma_async" in ptx
        if name in ("int8_gemv_up", "int8_gemv_down", "int8_gemv_down_fused"):
            if name == "int8_gemv_up" and split_k > 1:
                assert kernel.metadata.shared == 4
                assert "atom.global.gpu.acq_rel.add.u32" in ptx
                assert "atom.global.gpu.relaxed.exch.b32" in ptx
            else:
                assert kernel.metadata.shared == 0
            assert "dp4a.s32.s32" in ptx
    assert compiled_real > 0, f"only_fns={only_fns!r} matched no kernels in {sorted(compiled)}"
    return compiled


def _assert_clean_amd_compile(
    compiled: triton.compiler.CompiledKernel,
    arch: str,
    *,
    check_vgpr_spills: bool = True,
    max_vgpr_spills: int = 0,
    max_sgpr_spills: int | None = None,
    max_private_scratch_bytes: int = 0,
    check_lds_fences: bool = False,
) -> str:
    return assert_amdgcn_clean(
        compiled,
        max_vgpr_spills=max_vgpr_spills if check_vgpr_spills else None,
        max_sgpr_spills=max_sgpr_spills,
        max_private_scratch_bytes=max_private_scratch_bytes if check_vgpr_spills else None,
        check_global_scratch=True,
        check_lds_only_fences=check_lds_fences and arch == "gfx1201",
        context=arch,
    )


@pytest.mark.parametrize(
    ("target", "split_k", "accumulate"),
    arch_covering_params(
        [(1, False), (2, True)],
        primary=_NVIDIA_PRIMARY,
        split=_NVIDIA_SPLIT,
        id_fn=lambda t, c: f"sm{t.arch}-sk{c[0]}-acc{int(c[1])}",
    ),
)
def test_offline_nvidia_compile_zero_spills(
    target: GPUTarget,
    split_k: int,
    accumulate: bool,
) -> None:
    compiled = _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        split_k=split_k,
        accumulate=accumulate,
    )
    assert "int8_gemv_up" in compiled
    assert ".v4.b32" in compiled["int8_gemv_up"].asm["ptx"]
    down_key = "int8_gemv_down_fused" if split_k == 1 else "int8_gemv_down"
    assert down_key in compiled
    assert ".v4.b32" in compiled[down_key].asm["ptx"]
    assert "int8_activate_quant" in compiled
    assert "weighted_reduce" in compiled
    assert "int8_reduce" not in compiled


def test_offline_compile_validation_and_sm120_routing() -> None:
    sm75 = cuda_target(75)
    sm80 = cuda_target(80)
    sm120 = cuda_target(120)

    bad_targets = [
        sm75,
        GPUTarget("hip", "gfx942", 64),
        hip_target("gfx1100"),
        hip_target("gfx1151"),
    ]
    for bad_target in bad_targets:
        for bad_fmt in ("unquantized", "convrot_int8", "convrot_trellis"):
            for bad_rows in (1, 8, 256):
                with pytest.raises(ValueError, match="SM80"):
                    compile_moe_kernels(
                        bad_target,
                        rows=bad_rows,
                        top_k=6,
                        weight_format=bad_fmt,
                        logical_dtype=torch.float16,
                        group_size=0 if bad_fmt == "unquantized" else 64,
                    )
    with pytest.raises(ValueError, match="divisible"):
        compile_moe_kernels(
            sm80,
            weight_format="convrot_int8",
            hidden_size=80,
            intermediate_size=64,
            group_size=64,
        )
    with pytest.raises(ValueError, match="must be positive"):
        compile_moe_kernels(sm120, rows=0)

    for prefill_rows, prefill_top_k, prefill_slots in ((17, 6, 8), (16, 65, 64)):
        routed = _compile_nvidia_and_assert_clean(
            sm120, rows=prefill_rows, top_k=prefill_top_k, num_slots=prefill_slots
        )
        assert "int8_grouped_up" in routed
        assert "bucket_count" in routed
    sparse_mid = _compile_nvidia_and_assert_clean(sm120, rows=17, top_k=6, num_slots=64)
    assert {"int8_gemv_up", "int8_gemv_down", "bucket"}.issubset(sparse_mid)

    wide_sm120 = _compile_nvidia_and_assert_clean(sm120, rows=20000, top_k=6)
    assert "int8_grouped_up" in wide_sm120

    wide_chunk_sm120 = compile_moe_kernels(
        sm120,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=4096,
        top_k=6,
        num_slots=512,
        hidden_size=8192,
        intermediate_size=4096,
        group_size=64,
        compiler=only_compile_fns(
            {"moe_int8_grouped_gemm_kernel", "moe_prefill_bucket_scatter_kernel"}
        ),
    )
    small_chunk_sm120 = compile_moe_kernels(
        sm120,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=2426,
        top_k=6,
        num_slots=512,
        hidden_size=8192,
        intermediate_size=4096,
        group_size=64,
        compiler=only_compile_fns(
            {"moe_int8_grouped_gemm_kernel", "moe_prefill_bucket_scatter_kernel"}
        ),
    )
    assert wide_chunk_sm120["int8_grouped_up"].hash == small_chunk_sm120["int8_grouped_up"].hash
    assert wide_chunk_sm120["bucket_scatter"].hash == small_chunk_sm120["bucket_scatter"].hash

    if sys.platform == "linux":
        gfx1201 = hip_target("gfx1201")
        # Rows > 8 on gfx1201 route to grouped prefill whose seed tracks expected_bucket_tiles.
        grouped_few_slots = compile_moe_kernels(
            gfx1201,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=16,
            top_k=4,
            num_slots=2,
            hidden_size=4096,
            intermediate_size=512,
            group_size=256,
            compiler=only_compile_fns({"moe_int8_grouped_gemm_kernel"}),
        )
        grouped_many_slots = compile_moe_kernels(
            gfx1201,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=16,
            top_k=4,
            num_slots=64,
            hidden_size=4096,
            intermediate_size=512,
            group_size=256,
            compiler=only_compile_fns({"moe_int8_grouped_gemm_kernel"}),
        )
        assert (
            grouped_few_slots["int8_grouped_up"].hash != grouped_many_slots["int8_grouped_up"].hash
        )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("target", _AMD_TARGETS)
@pytest.mark.parametrize(("split_k", "accumulate"), [(1, False), (2, True)])
def test_offline_amd_compile_matrix_and_fences(
    target: GPUTarget,
    split_k: int,
    accumulate: bool,
) -> None:
    arch = str(target.arch)
    compiled = compile_moe_kernels(
        target,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        split_k=split_k,
        accumulate=accumulate,
    )
    assert compiled
    down_key = "int8_gemv_down_fused" if split_k == 1 else "int8_gemv_down"
    assert {"int8_gemv_up", down_key, "int8_activate_quant", "weighted_reduce"}.issubset(compiled)
    assert "int8_reduce" not in compiled
    for name, kernel in compiled.items():
        _assert_clean_amd_compile(kernel, arch, check_vgpr_spills=True)
        if name in ("int8_gemv_up", "int8_gemv_down", "int8_gemv_down_fused"):
            amdgcn = kernel.asm["amdgcn"]
            if name == "int8_gemv_up" and split_k > 1:
                assert kernel.metadata.shared == 4
                assert "global_atomic_add_u32" in amdgcn
                assert "global_atomic_swap_b32" in amdgcn
                assert "s_wait_storecnt 0x0" in amdgcn
            else:
                assert kernel.metadata.shared == 0
            assert "v_dot4_i32_i8" in amdgcn
            assert "load_b128" in amdgcn


@pytest.mark.parametrize(
    ("target", "rows", "split_k", "accumulate"),
    arch_covering_params(
        [(4, 1, False), (8, 2, True)],
        primary=_NVIDIA_PRIMARY,
        split=_NVIDIA_SPLIT,
        id_fn=lambda t, c: f"sm{t.arch}-m{c[0]}-sk{c[1]}",
    ),
)
def test_offline_nvidia_small_batch_compile_zero_spills(
    target: GPUTarget,
    rows: int,
    split_k: int,
    accumulate: bool,
) -> None:
    compiled = _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=6,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        split_k=split_k,
        accumulate=accumulate,
    )
    expected_keys = {"int8_gemv_up", "int8_gemv_down", "int8_activate_quant"}
    if not (target.arch >= 120 and rows <= 4):
        expected_keys.add("bucket")
    assert expected_keys.issubset(compiled)
    assert ".v4.b32" in compiled["int8_gemv_up"].asm["ptx"]
    assert ".v4.b32" in compiled["int8_gemv_down"].asm["ptx"]


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("target", _AMD_TARGETS)
@pytest.mark.parametrize(
    ("rows", "split_k", "accumulate"), [(4, 1, False), (8, 2, True), (16, 2, True)]
)
def test_offline_amd_small_batch_compile_matrix_and_fences(
    target: GPUTarget,
    rows: int,
    split_k: int,
    accumulate: bool,
) -> None:
    arch = str(target.arch)
    compiled = compile_moe_kernels(
        target,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=6,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        split_k=split_k,
        accumulate=accumulate,
    )
    max_batched_rows = 8 if arch == "gfx1201" else 4
    unbatched_max_rows = 4 if arch == "gfx1201" else 2
    if rows <= max_batched_rows:
        expected = {"int8_gemv_up", "int8_gemv_down"}
        if rows > unbatched_max_rows:
            expected.add("bucket")
        assert expected.issubset(compiled)
    else:
        assert {
            "int8_grouped_up",
            "int8_grouped_down",
            "bucket_count",
            "bucket_scan",
            "bucket_scatter",
        }.issubset(compiled)
    for name, kernel in compiled.items():
        _assert_clean_amd_compile(
            kernel,
            arch,
            check_vgpr_spills=True,
            check_lds_fences=name.startswith("int8_grouped"),
        )
        if name.startswith("int8_grouped"):
            assert "v_wmma_i32" in kernel.asm["amdgcn"]
        elif name in ("int8_gemv_up", "int8_gemv_down", "int8_gemv_down_fused"):
            expected_shared = 4 if (name == "int8_gemv_up" and split_k > 1) else 0
            assert kernel.metadata.shared == expected_shared
            assert "v_dot4_i32_i8" in kernel.asm["amdgcn"]
            assert "load_b128" in kernel.asm["amdgcn"]
    if arch == "gfx1201" and rows == 16 and split_k == 2:
        narrow = compile_moe_kernels(
            target,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=16,
            top_k=6,
            hidden_size=5120,
            intermediate_size=1024,
            group_size=256,
            split_k=2,
        )
        for n_name, kernel in narrow.items():
            _assert_clean_amd_compile(
                kernel,
                arch,
                check_vgpr_spills=True,
                check_lds_fences=n_name.startswith("int8_grouped"),
            )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("rows", "top_k", "num_slots", "expect_bucket", "expect_fused_down"),
    [
        pytest.param(2, 8, 256, False, True, id="sparse-m2-qwen4"),
        pytest.param(4, 8, 256, False, True, id="sparse-m4-qwen4"),
        pytest.param(8, 8, 256, True, True, id="sparse-m8-qwen4"),
        pytest.param(2, 2, 8, False, False, id="mixtral-m2-unbatched-no-fused-down"),
        pytest.param(2, 8, 8, True, False, id="dense-m2-batched"),
    ],
)
def test_offline_rdna4_int8_sparse_decode_policy(
    rows: int,
    top_k: int,
    num_slots: int,
    expect_bucket: bool,
    expect_fused_down: bool,
) -> None:
    target = hip_target("gfx1201")
    compiled = compile_moe_kernels(
        target,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=top_k,
        num_slots=num_slots,
        hidden_size=2048,
        intermediate_size=512,
        group_size=256,
        split_k=1,
        compiler=only_compile_fns({"moe_int8_gemv_kernel", "moe_int8_down_fused_kernel"}),
    )
    assert "int8_gemv_up" in compiled
    assert ("bucket" in compiled) is expect_bucket
    assert ("int8_gemv_down_fused" in compiled) is expect_fused_down
    assert ("int8_gemv_down" in compiled) is (not expect_fused_down)
    for name, kernel in compiled.items():
        if name in ("int8_gemv_up", "int8_gemv_down", "int8_gemv_down_fused"):
            _assert_clean_amd_compile(kernel, "gfx1201", check_vgpr_spills=True)
            assert kernel.metadata.shared == 0
            assert "v_dot4_i32_i8" in kernel.asm["amdgcn"]


@pytest.mark.parametrize(
    ("target", "rows", "accumulate", "dtype"),
    arch_covering_params(
        [
            (128, False, torch.bfloat16),
            (256, False, torch.bfloat16),
            (512, True, torch.bfloat16),
            (512, False, torch.float16),
            (512, False, torch.float32),
        ],
        primary=_NVIDIA_PRIMARY,
        split=_NVIDIA_SPLIT,
        id_fn=lambda t, c: f"sm{t.arch}-m{c[0]}-{str(c[2]).removeprefix('torch.')}",
    ),
)
def test_offline_nvidia_prefill_compile_zero_spills(
    target: GPUTarget,
    rows: int,
    accumulate: bool,
    dtype: torch.dtype,
) -> None:
    compiled = _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format="convrot_int8",
        logical_dtype=dtype,
        rows=rows,
        top_k=6,
        num_slots=64,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        accumulate=accumulate,
    )
    for key in ("bucket_count", "bucket_scan", "bucket_scatter", "weighted_reduce"):
        assert key in compiled
    assert "gather" not in compiled
    assert "int8_grouped_up" in compiled
    assert "int8_grouped_down" in compiled


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("target", _AMD_TARGETS)
@pytest.mark.parametrize(("rows", "accumulate"), [(128, False), (1024, False), (2048, True)])
def test_offline_amd_prefill_compile_matrix_and_fences(
    target: GPUTarget,
    rows: int,
    accumulate: bool,
) -> None:
    arch = str(target.arch)
    compiled = compile_moe_kernels(
        target,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=6,
        num_slots=64,
        hidden_size=5120,
        intermediate_size=2304,
        group_size=256,
        accumulate=accumulate,
    )
    assert "gather" not in compiled
    assert "int8_grouped_up" in compiled
    assert "int8_grouped_down" in compiled
    for name, kernel in compiled.items():
        _assert_clean_amd_compile(
            kernel,
            arch,
            check_vgpr_spills=True,
            check_lds_fences=name.startswith("int8_grouped"),
        )
        if name.startswith("int8_grouped"):
            assert "v_wmma_i32" in kernel.asm["amdgcn"]
    if arch == "gfx1201":
        unaligned = compile_moe_kernels(
            target,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=6,
            num_slots=64,
            hidden_size=144,
            intermediate_size=112,
            group_size=16,
        )
        assert "gather" not in unaligned
        for u_name, kernel in unaligned.items():
            _assert_clean_amd_compile(
                kernel,
                arch,
                check_vgpr_spills=True,
                check_lds_fences=u_name.startswith("int8_grouped"),
            )


_TRELLIS_COMPILE_LAYOUT_SPECS = (
    (256, 512, 512),
    (32, 256, 256),
)

_TRELLIS_COMPILE_LAYOUTS = [
    pytest.param(spec, id=f"bs{spec[0]}") for spec in _TRELLIS_COMPILE_LAYOUT_SPECS
]

_TRELLIS_COMPILE_REGIME_SPECS = (
    ("m1", 1, 2, 1, False),
    ("batched", 4, 2, 2, True),
    ("prefill", 256, 6, 1, True),
)

_TRELLIS_COMPILE_REGIMES = [
    pytest.param(spec, id=spec[0]) for spec in _TRELLIS_COMPILE_REGIME_SPECS
]


def _assert_sm12x_trellis_w8a8_gemv_ptx(
    kernel: triton.compiler.CompiledKernel,
    *,
    fused_splitk: bool = False,
) -> None:
    ptx = kernel.asm["ptx"]
    if fused_splitk:
        assert kernel.metadata.shared == (0 if kernel.metadata.num_warps == 1 else 4)
        assert "atom.global.gpu.acq_rel.add.u32" in ptx
        assert "atom.global.gpu.relaxed.exch.b32" in ptx
    else:
        assert kernel.metadata.shared == 0
        assert ".shared" not in ptx
        assert "bar.sync" not in ptx
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert "shf.r.wrap.b32" in ptx


def _assert_sm12x_trellis_w8a8_down_fused_ptx(kernel: triton.compiler.CompiledKernel) -> None:
    assert kernel.metadata.shared <= 64
    ptx = kernel.asm["ptx"]
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert "shf.r.wrap.b32" in ptx
    assert "mul.rn.f32" in ptx


def _assert_sm12x_trellis_gluon_ptx(kernel: triton.compiler.CompiledKernel) -> None:
    assert 0 < kernel.metadata.shared <= 99 * 1024
    ptx = kernel.asm["ptx"]
    assert "mma.sync.aligned" in ptx
    assert "shfl.sync.idx.b32" in ptx
    assert "dp4a.s32.s32" in ptx
    assert "dp4a.s32.u32" not in ptx
    assert "prmt.b32" in ptx
    assert "cvt.rni.s32.f32" not in ptx
    assert "cp.async" in ptx
    assert "shf.r.wrap.b32" in ptx


def _assert_sm12x_trellis_compiled_keys(
    compiled: dict[str, triton.compiler.CompiledKernel],
    *,
    regime: str,
    block_size: int,
    split_k: int,
    top_k: int = 2,
    rows: int | None = None,
) -> None:
    all_w8a8_gemv = {
        "trellis_w8a8_gemv_up",
        "trellis_w8a8_gemv_up_swiglu",
        "trellis_w8a8_gemv_down",
        "trellis_w8a8_gemv_down_fused",
    }
    fast_gluon = {"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"}
    if regime == "prefill":
        assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(compiled)
        assert all_w8a8_gemv.isdisjoint(compiled)
        if block_size in (64, 128, 256):
            assert fast_gluon.issubset(compiled)
            for name in fast_gluon:
                _assert_sm12x_trellis_gluon_ptx(compiled[name])
        else:
            assert fast_gluon.isdisjoint(compiled)
    elif block_size in (64, 128, 256):
        expect_fused_up = (regime == "m1") and (split_k == 1)
        up_key = "trellis_w8a8_gemv_up_swiglu" if expect_fused_up else "trellis_w8a8_gemv_up"
        other_up_key = "trellis_w8a8_gemv_up" if expect_fused_up else "trellis_w8a8_gemv_up_swiglu"
        expect_fused_down = (regime == "m1") and (top_k >= 2) and (split_k == 1)
        down_key = "trellis_w8a8_gemv_down_fused" if expect_fused_down else "trellis_w8a8_gemv_down"
        other_down_key = (
            "trellis_w8a8_gemv_down" if expect_fused_down else "trellis_w8a8_gemv_down_fused"
        )
        assert {
            up_key,
            down_key,
            "int8_activate_quant",
            "weighted_reduce",
        }.issubset(compiled)
        assert other_up_key not in compiled
        assert other_down_key not in compiled
        assert fast_gluon.isdisjoint(compiled)
        assert "int8_reduce" not in compiled
        assert ("bucket" in compiled) is (regime == "batched")
        _assert_sm12x_trellis_w8a8_gemv_ptx(compiled[up_key], fused_splitk=(split_k > 1))
        if expect_fused_down:
            _assert_sm12x_trellis_w8a8_down_fused_ptx(compiled["trellis_w8a8_gemv_down_fused"])
        else:
            _assert_sm12x_trellis_w8a8_gemv_ptx(compiled["trellis_w8a8_gemv_down"])
    else:
        assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(compiled)
        assert (all_w8a8_gemv | fast_gluon).isdisjoint(compiled)


@pytest.mark.parametrize(
    ("target", "layout_spec", "regime_spec"),
    arch_covering_params(
        [
            (layout, regime)
            for layout in _TRELLIS_COMPILE_LAYOUT_SPECS
            for regime in _TRELLIS_COMPILE_REGIME_SPECS
        ],
        primary=_NVIDIA_PRIMARY,
        split=_NVIDIA_SPLIT,
        id_fn=lambda t, c: f"sm{t.arch}-bs{c[0][0]}-{c[1][0]}",
    ),
)
def test_offline_nvidia_trellis_compile_zero_spills(
    target: GPUTarget,
    layout_spec: tuple[int, int, int],
    regime_spec: tuple[str, int, int, int, bool],
) -> None:
    block_size, hidden_size, inter_size = layout_spec
    regime, rows, top_k, split_k, accumulate = regime_spec
    compiled = _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=top_k,
        num_slots=64,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        group_size=64,
        split_k=split_k,
        accumulate=accumulate,
        block_size=block_size,
    )
    _assert_sm12x_trellis_compiled_keys(
        compiled,
        regime=regime,
        block_size=block_size,
        split_k=split_k,
        top_k=top_k,
        rows=rows,
    )


_RDNA4_TRELLIS_GEMV_EXPECTED_SHARED: dict[str, tuple[int, ...]] = {
    "moe_trellis_int8_dot4_down_fused_coop_amd_kernel": (128,),
    "moe_trellis_int8_dot4_up_lds_amd_kernel": (1024, 2048, 4096),
    "moe_trellis_int8_batched_amd_kernel": (0, 4, 512, 1024, 2048, 4096, 8192, 16384),
}


def _assert_amd_trellis_compiled_kernels(
    compiled: dict[str, triton.compiler.CompiledKernel],
    arch: str,
) -> None:
    compiled_real = 0
    for name, kernel in compiled.items():
        if isinstance(kernel, SkippedKernel):
            continue
        compiled_real += 1
        kname = kernel.metadata.name
        expected_shared = _RDNA4_TRELLIS_GEMV_EXPECTED_SHARED.get(kname, (0,))
        is_gemv_lds = name.startswith("trellis_int8_gemv") and kernel.metadata.shared > 0
        is_gluon = name.startswith("trellis_gluon_w8a8")
        is_lds_kernel = (
            (name.startswith("int8_grouped") and arch == "gfx1201") or is_gluon or is_gemv_lds
        )
        amdgcn = assert_amdgcn_clean(
            kernel,
            max_vgpr_spills=0,
            max_sgpr_spills=0 if is_gluon else None,
            max_private_scratch_bytes=0,
            check_global_scratch=True,
            check_lds_only_fences=is_lds_kernel,
            context=f"{arch} {name}",
        )
        if name.startswith("int8_grouped"):
            assert "v_wmma_i32" in amdgcn
        elif is_gluon:
            for instr in (
                "v_wmma_i32",
                "v_dot4_i32_i8",
                "v_perm_b32",
                "v_mul_u32_u24",
                "v_alignbit_b32",
            ):
                assert instr in amdgcn
            assert "v_dot4_u32_u8" not in amdgcn
            assert "v_rndne_f32" not in amdgcn
        elif name.startswith("trellis_int8_gemv"):
            assert kernel.metadata.shared in expected_shared
            for instr in (
                "v_dot4_i32_i8",
                "ds_bpermute_b32",
                "v_perm_b32",
                "v_mul_u32_u24",
            ):
                assert instr in amdgcn
            assert "v_dot4_u32_u8" not in amdgcn
            assert "v_rndne_f32" not in amdgcn
        elif name == "trellis_decode":
            assert "v_dot4_i32_i8" in amdgcn
            assert "v_mul_u32_u24" in amdgcn
    assert compiled_real > 0, f"no compiled kernels checked in {sorted(compiled)}"


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("target", _AMD_TARGETS)
@pytest.mark.parametrize("layout_spec", _TRELLIS_COMPILE_LAYOUTS)
@pytest.mark.parametrize("regime_spec", _TRELLIS_COMPILE_REGIMES)
def test_offline_amd_trellis_compile_matrix_and_fences(
    target: GPUTarget,
    layout_spec: tuple[int, int, int],
    regime_spec: tuple[str, int, int, int, bool],
) -> None:
    block_size, hidden_size, inter_size = layout_spec
    regime, rows, top_k, split_k, accumulate = regime_spec
    arch = str(target.arch)
    compiled = compile_moe_kernels(
        target,
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=top_k,
        num_slots=64,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        group_size=64,
        split_k=split_k,
        accumulate=accumulate,
        block_size=block_size,
    )
    is_rdna4 = arch in ("gfx1200", "gfx1201")
    fast_gluon = {"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"}
    down_int8_key = (
        "trellis_int8_gemv_down_fused"
        if (regime == "m1" and split_k == 1)
        else "trellis_int8_gemv_down"
    )
    fast_int8 = {
        "trellis_int8_gemv_up",
        down_int8_key,
        "int8_activate_quant",
        "weighted_reduce",
    }
    expect_int8_decode = is_rdna4 and regime != "prefill" and block_size in (16, 32, 64, 128, 256)
    if expect_int8_decode:
        assert fast_int8.issubset(compiled)
        assert "int8_reduce" not in compiled
        assert ("bucket" in compiled) == (regime == "batched")
        assert fast_gluon.isdisjoint(compiled)
        if split_k > 1:
            up_asm = compiled["trellis_int8_gemv_up"].asm["amdgcn"]
            assert "global_atomic_add_u32" in up_asm
            assert "global_atomic_swap_b32" in up_asm
            assert "s_wait_storecnt 0x0" in up_asm
    else:
        assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(compiled)
        expect_gluon = is_rdna4 and block_size in (64, 128, 256)
        assert fast_gluon.issubset(compiled) if expect_gluon else fast_gluon.isdisjoint(compiled)
        assert {
            "trellis_int8_gemv_up",
            "trellis_int8_gemv_up_swiglu",
            "trellis_int8_gemv_down",
            "trellis_int8_gemv_down_fused",
        }.isdisjoint(compiled)
    _assert_amd_trellis_compiled_kernels(compiled, arch)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("layout_spec", _TRELLIS_COMPILE_LAYOUTS)
def test_offline_rdna4_trellis_dense_batched_compiles_zero_spills(
    layout_spec: tuple[int, int, int],
) -> None:
    block_size, hidden_size, inter_size = layout_spec
    target = hip_target("gfx1201")
    compiled = compile_moe_kernels(
        target,
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=16,
        top_k=8,
        num_slots=16,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        group_size=64,
        split_k=1,
        accumulate=True,
        block_size=block_size,
    )
    assert {
        "trellis_int8_gemv_up",
        "trellis_int8_gemv_down",
        "int8_activate_quant",
        "weighted_reduce",
        "bucket",
    }.issubset(compiled)
    _assert_amd_trellis_compiled_kernels(compiled, "gfx1201")


_AMD_TRELLIS_GEMV_KEYS = frozenset(
    {
        "trellis_int8_gemv_up",
        "trellis_int8_gemv_up_swiglu",
        "trellis_int8_gemv_down",
        "trellis_int8_gemv_down_fused",
    }
)


_NVIDIA_TRELLIS_GEMV_KEYS = frozenset(
    {
        "trellis_w8a8_gemv_up",
        "trellis_w8a8_gemv_up_swiglu",
        "trellis_w8a8_gemv_down",
        "trellis_w8a8_gemv_down_fused",
    }
)


_TRELLIS_GLUON_KEYS = frozenset({"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"})


def _assert_trellis_gluon_prefill_excluded(
    target: GPUTarget, cases: tuple[tuple[int, int], ...]
) -> None:
    """Assert policy routes excluded (rows, block_size) shapes to decoded scratch grouped GEMM."""
    accel = AcceleratorTarget.from_compiler_target(target)
    backend = nv_backend.BACKEND if accel.is_nvidia_cuda else amd_backend.BACKEND
    for rows, bs in cases:
        plan = backend.plan_trellis_moe(
            moe_contracts.TrellisMoEPlanInputs(
                target=accel,
                rows=rows,
                top_k=2,
                num_slots=8,
                active_slots_hint=0,
                logical_dtype_supported=True,
                logical_elem_bytes=2,
                hidden_size=256,
                intermediate_size=256,
                gate_up_out=512,
                up_block_size=bs,
                down_block_size=bs,
                activation_fn="swiglu",
            )
        )
        assert plan.kind == "prefill"
        gluon = backend.plan_trellis_gluon_prefill(
            moe_contracts.TrellisGluonPrefillInputs(
                target=accel,
                chunk_rows=plan.chunk_rows,
                top_k=2,
                num_slots=8,
                active_slots_hint=0,
                fallback_block_m=16,
                hidden_size=256,
                intermediate_size=256,
                gate_up_out=512,
                up_block_size=bs,
                down_block_size=bs,
            )
        )
        assert gluon is None or (gluon.up_plan is None and gluon.down_plan is None)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("block_size", [64, 128, 256])
def test_offline_rdna4_trellis_moe_gluon_tiers_zero_spills(block_size: int) -> None:
    """Verify RDNA4 Gluon W8A8 compiles zero-spill across all 3 adaptive M-tiers and block sizes."""
    gfx1201 = hip_target("gfx1201")
    tiers = (
        ((32, 2, 8), (384, 2, 8), (1600, 2, 8)) if block_size == 256 else ((32, 2, 8), (1600, 2, 8))
    )
    for rows, top_k, num_slots in tiers:
        compiled = compile_moe_kernels(
            gfx1201,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            hidden_size=256,
            intermediate_size=256,
            group_size=64,
            block_size=block_size,
            compiler=only_compile_fns({"moe_trellis_w8a8_gemm_amd_kernel"}),
        )
        assert "gather" not in compiled
        assert _TRELLIS_GLUON_KEYS.issubset(compiled)
        assert _AMD_TRELLIS_GEMV_KEYS.isdisjoint(compiled)
        assert 0 < compiled["trellis_gluon_w8a8_up"].metadata.shared <= 64 * 1024
        assert 0 < compiled["trellis_gluon_w8a8_down"].metadata.shared <= 64 * 1024
        _assert_amd_trellis_compiled_kernels(compiled, "gfx1201")


@REQUIRES_LINUX_HIP
def test_offline_rdna4_trellis_moe_fast_paths_and_exclusions() -> None:
    gfx1201 = hip_target("gfx1201")

    # 1. INT8 v_dot4 GEMV across fp16, fp32, and all power-of-two block sizes (16..256),
    #    covering unbatched M=1 fused-down and batched M=2/4/8 across 1w/short/general paths.
    for rows, top_k, hidden_size, inter_size, block_size, group_size, dtype in (
        (1, 1, 256, 256, 64, 64, torch.float16),
        (2, 4, 256, 256, 256, 64, torch.bfloat16),
        (4, 2, 256, 256, 16, 16, torch.float16),
        (1, 2, 256, 256, 64, 64, torch.float32),
        (4, 2, 256, 256, 32, 16, torch.bfloat16),
        (8, 8, 256, 256, 256, 64, torch.bfloat16),
    ):
        compiled = compile_moe_kernels(
            gfx1201,
            weight_format="convrot_trellis",
            logical_dtype=dtype,
            rows=rows,
            top_k=top_k,
            num_slots=8,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            group_size=group_size,
            block_size=block_size,
        )
        down_key = "trellis_int8_gemv_down_fused" if rows == 1 else "trellis_int8_gemv_down"
        assert {
            "trellis_int8_gemv_up",
            down_key,
            "int8_activate_quant",
            "weighted_reduce",
        }.issubset(compiled)
        assert ("bucket" in compiled) == (rows > 1)
        _assert_amd_trellis_compiled_kernels(compiled, "gfx1201")

    # 2. Exclusions on RDNA4: avg_m > 512 prefill and block_size < 64 prefill
    #    route cleanly through W8A8 decoded INT8 scratch grouped GEMM.
    _assert_trellis_gluon_prefill_excluded(gfx1201, ((2080, 64), (32, 32)))
    compiled_ex = compile_moe_kernels(
        gfx1201,
        weight_format="convrot_trellis",
        num_slots=8,
        logical_dtype=torch.bfloat16,
        rows=32,
        top_k=2,
        hidden_size=256,
        intermediate_size=256,
        group_size=16,
        block_size=32,
        compiler=only_compile_fns(set()),
    )
    assert (_AMD_TRELLIS_GEMV_KEYS | _TRELLIS_GLUON_KEYS).isdisjoint(compiled_ex)
    assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(compiled_ex)


@pytest.mark.parametrize(
    ("arch", "rows", "top_k", "bs", "hidden", "inter", "split_k", "dtype"),
    [
        (80, 1, 4, 256, 512, 512, 2, torch.bfloat16),
        (89, 1, 4, 128, 256, 256, 1, torch.float16),
        (120, 1, 1, 256, 512, 512, 1, torch.bfloat16),
        (120, 1, 4, 64, 256, 256, 2, torch.bfloat16),
        (120, 2, 4, 256, 512, 512, 1, torch.bfloat16),
        (120, 4, 4, 128, 256, 256, 1, torch.float16),
        (120, 1, 4, 128, 256, 256, 2, torch.float32),
        (120, 8, 4, 128, 256, 256, 1, torch.bfloat16),
        (120, 1, 4, 256, 512, 512, 1, torch.bfloat16),
    ],
)
def test_offline_nvidia_sm12x_trellis_w8a8_decode_fast_paths(
    arch: int,
    rows: int,
    top_k: int,
    bs: int,
    hidden: int,
    inter: int,
    split_k: int,
    dtype: torch.dtype,
) -> None:
    compiled = _compile_nvidia_and_assert_clean(
        cuda_target(arch),
        only_fns={
            "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel",
            "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel",
            "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel",
        },
        weight_format="convrot_trellis",
        logical_dtype=dtype,
        rows=rows,
        top_k=top_k,
        num_slots=16,
        hidden_size=hidden,
        intermediate_size=inter,
        group_size=64,
        block_size=bs,
        split_k=split_k,
    )
    _assert_sm12x_trellis_compiled_keys(
        compiled,
        regime="m1" if rows == 1 else "batched",
        block_size=bs,
        split_k=split_k,
        top_k=top_k,
        rows=rows,
    )
    assert (_AMD_TRELLIS_GEMV_KEYS | _TRELLIS_GLUON_KEYS).isdisjoint(compiled)


@pytest.mark.parametrize(
    ("arch", "rows", "bs", "hidden", "inter", "dtype"),
    [
        (80, 32, 64, 256, 256, torch.bfloat16),
        (89, 512, 256, 512, 512, torch.bfloat16),
        (120, 16, 256, 512, 512, torch.bfloat16),
        (120, 32, 64, 256, 256, torch.bfloat16),
        (120, 128, 128, 256, 256, torch.float16),
        (120, 128, 256, 512, 512, torch.bfloat16),
        (120, 256, 128, 256, 256, torch.float32),
        (120, 256, 256, 512, 512, torch.bfloat16),
        (120, 512, 256, 512, 512, torch.bfloat16),
    ],
)
def test_offline_nvidia_sm12x_trellis_w8a8_prefill_fast_paths(
    arch: int,
    rows: int,
    bs: int,
    hidden: int,
    inter: int,
    dtype: torch.dtype,
) -> None:
    compiled = _compile_nvidia_and_assert_clean(
        cuda_target(arch),
        only_fns={"moe_trellis_w8a8_gemm_nvidia_kernel"},
        weight_format="convrot_trellis",
        logical_dtype=dtype,
        rows=rows,
        top_k=2,
        num_slots=8,
        hidden_size=hidden,
        intermediate_size=inter,
        group_size=64,
        block_size=bs,
    )
    assert "gather" not in compiled
    assert _TRELLIS_GLUON_KEYS.issubset(compiled)
    assert (_NVIDIA_TRELLIS_GEMV_KEYS | _AMD_TRELLIS_GEMV_KEYS).isdisjoint(compiled)
    for name in _TRELLIS_GLUON_KEYS:
        _assert_sm12x_trellis_gluon_ptx(compiled[name])


def test_offline_nvidia_sm12x_trellis_w8a8_fast_paths_and_exclusions() -> None:
    """Verify SM12x exclusions (avg_m > 512 prefill and block_size < 64) route to scratch."""
    sm120 = cuda_target(120)
    _assert_trellis_gluon_prefill_excluded(
        sm120, ((2080, 64), (2080, 256), (4, 32), (32, 32), (1, 16))
    )
    all_fast = _AMD_TRELLIS_GEMV_KEYS | _NVIDIA_TRELLIS_GEMV_KEYS | _TRELLIS_GLUON_KEYS
    compiled_ex = compile_moe_kernels(
        sm120,
        weight_format="convrot_trellis",
        top_k=2,
        num_slots=8,
        rows=32,
        logical_dtype=torch.bfloat16,
        block_size=32,
        hidden_size=256,
        intermediate_size=256,
        group_size=16,
        compiler=only_compile_fns(set()),
    )
    assert all_fast.isdisjoint(compiled_ex)
    assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(compiled_ex)


def test_offline_trellis_compile_validation_errors() -> None:
    sm80 = cuda_target(80)
    with pytest.raises(ValueError, match="block_size"):
        compile_moe_kernels(
            sm80,
            weight_format="convrot_trellis",
            group_size=64,
            hidden_size=256,
            intermediate_size=256,
            block_size=24,
        )
    with pytest.raises(ValueError, match="divisible"):
        compile_moe_kernels(
            sm80,
            weight_format="convrot_trellis",
            group_size=64,
            hidden_size=320,
            intermediate_size=256,
            block_size=256,
        )


def test_offline_trellis_small_block_size_scratch_compiles() -> None:
    sm80 = cuda_target(80)
    sm120 = cuda_target(120)
    decode_sm80 = _compile_nvidia_and_assert_clean(
        sm80,
        check_int8_mma=True,
        weight_format="convrot_trellis",
        rows=1,
        top_k=2,
        hidden_size=512,
        intermediate_size=512,
        group_size=64,
        block_size=32,
    )
    prefill_compiled = _compile_nvidia_and_assert_clean(
        sm120,
        check_int8_mma=True,
        weight_format="convrot_trellis",
        rows=256,
        top_k=6,
        hidden_size=512,
        intermediate_size=512,
        group_size=64,
        block_size=32,
    )
    assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(decode_sm80)
    assert {"trellis_decode", "int8_grouped_up", "int8_grouped_down"}.issubset(prefill_compiled)


@pytest.mark.parametrize(
    ("target", "weight_format", "group_size", "rows", "split_k"),
    [
        *arch_covering_params(
            [
                ("convrot_trellis", 64, 1, 2),
                ("convrot_int8", 64, 1, 2),
                ("convrot_int8", 64, 256, 1),
                ("convrot_trellis", 64, 256, 1),
            ],
            primary=_NVIDIA_PRIMARY,
            id_fn=lambda t, c: f"sm{t.arch}-{c[0]}-m{c[2]}",
        ),
        pytest.param(cuda_target(80), "convrot_trellis", 64, 1, 2, id="sm80-convrot_trellis-m1"),
        pytest.param(cuda_target(80), "convrot_int8", 64, 256, 1, id="sm80-convrot_int8-m256"),
    ],
)
def test_offline_nvidia_gelu_tanh_compile_zero_spills(
    target: GPUTarget,
    weight_format: MoEFormat,
    group_size: int,
    rows: int,
    split_k: int,
) -> None:
    _compile_nvidia_and_assert_clean(
        target,
        only_fns=_ACTIVATE_KERNEL_FNS,
        weight_format=weight_format,
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=4,
        hidden_size=512,
        intermediate_size=512,
        group_size=group_size,
        activation_fn="gelu_tanh",
        split_k=split_k,
    )


@pytest.mark.parametrize(
    ("target", "rows", "split_k"),
    [
        *arch_covering_params(
            [(1, 2), (4, 1), (256, 1)],
            primary=_NVIDIA_PRIMARY,
            id_fn=lambda t, c: f"sm{t.arch}-m{c[0]}-sk{c[1]}",
        ),
        pytest.param(cuda_target(80), 1, 2, id="sm80-m1-sk2"),
        pytest.param(cuda_target(80), 256, 1, id="sm80-m256-sk1"),
    ],
)
def test_offline_nvidia_int8_unaligned_nk_compile_zero_spills(
    target: GPUTarget,
    rows: int,
    split_k: int,
) -> None:
    _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format="convrot_int8",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=4,
        num_slots=64,
        hidden_size=144,
        intermediate_size=112,
        group_size=16,
        split_k=split_k,
    )


@pytest.mark.parametrize(
    ("target", "weight_format", "group_size"),
    [
        *arch_covering_params(
            [
                ("convrot_trellis", 64),
                ("convrot_int8", 64),
            ],
            primary=_NVIDIA_PRIMARY,
            id_fn=lambda t, c: f"sm{t.arch}-{c[0]}",
        ),
        pytest.param(cuda_target(80), "convrot_int8", 64, id="sm80-convrot_int8"),
    ],
)
def test_offline_nvidia_batched_block_p_1024_compile_zero_spills(
    target: GPUTarget,
    weight_format: MoEFormat,
    group_size: int,
) -> None:
    compiled = _compile_nvidia_and_assert_clean(
        target,
        check_int8_mma=True,
        weight_format=weight_format,
        logical_dtype=torch.bfloat16,
        rows=16,
        top_k=64,
        num_slots=64,
        hidden_size=256,
        intermediate_size=256,
        group_size=group_size,
    )
    assert "bucket" in compiled or "bucket_count" in compiled


_NULL_PTR_CASES = [
    ("convrot_int8", 64, 1, 2),
    ("convrot_trellis", 64, 1, 2),
    ("convrot_int8", 64, 4, 1),
    ("convrot_trellis", 64, 256, 1),
]


@pytest.mark.parametrize(
    ("target", "weight_format", "group_size", "rows", "split_k"),
    [
        *arch_covering_params(
            _NULL_PTR_CASES,
            primary=_NVIDIA_PRIMARY,
            id_fn=lambda t, c: f"sm{t.arch}-{c[0]}-m{c[2]}",
        ),
        pytest.param(cuda_target(80), "convrot_int8", 64, 1, 2, id="sm80-convrot_int8-m1"),
        pytest.param(
            cuda_target(80), "convrot_trellis", 64, 256, 1, id="sm80-convrot_trellis-m256"
        ),
        *(
            pytest.param(
                hip_target("gfx1201"),
                *case,
                marks=REQUIRES_LINUX_HIP,
                id=f"gfx1201-{case[0]}-m{case[2]}",
            )
            for case in _NULL_PTR_CASES
        ),
    ],
)
def test_offline_optional_null_pointers_compile_zero_spills(
    target: GPUTarget,
    weight_format: MoEFormat,
    group_size: int,
    rows: int,
    split_k: int,
) -> None:
    _compile_moe_and_assert_clean(
        target,
        only_fns=_SLOT_MAP_KERNEL_FNS,
        weight_format=weight_format,
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=4,
        hidden_size=512,
        intermediate_size=512,
        group_size=group_size,
        has_slot_map=False,
        split_k=split_k,
    )


def test_swiglu_clamped_compile_hashes() -> None:
    # Kernel hash invariance across (gate_bound, up_bound) values vs swiglu specialization.
    sm120 = cuda_target(120)
    for bad_pair in ((1.0, None), (None, 1.0), (1.0, 1.0)):
        with pytest.raises(ValueError, match="does not accept"):
            compile_moe_kernels(
                sm120,
                activation_fn="gelu_tanh",
                gate_bound=bad_pair[0],
                up_bound=bad_pair[1],
            )
    act_compiler = only_compile_fns(_ACTIVATE_KERNEL_FNS)
    for target, fmt, gs, rows, key in (
        (sm120, "unquantized", 0, 1, "activate"),
        (sm120, "convrot_trellis", 64, 1, "trellis_w8a8_gemv_up_swiglu"),
        (sm120, "convrot_trellis", 64, 2, "int8_activate_quant"),
        (sm120, "convrot_int8", 64, 64, "int8_activate_quant"),
        (sm120, "convrot_int8", 64, 1, "int8_activate_quant"),
    ):
        c_plain = compile_moe_kernels(
            target,
            weight_format=fmt,
            group_size=gs,
            rows=rows,
            top_k=2,
            activation_fn="swiglu",
            compiler=act_compiler,
        )
        c_b1 = compile_moe_kernels(
            target,
            weight_format=fmt,
            group_size=gs,
            rows=rows,
            top_k=2,
            activation_fn="swiglu",
            gate_bound=6.0,
            up_bound=6.0,
            compiler=act_compiler,
        )
        c_b2 = compile_moe_kernels(
            target,
            weight_format=fmt,
            group_size=gs,
            rows=rows,
            top_k=2,
            activation_fn="swiglu",
            gate_bound=11.0,
            up_bound=13.0,
            compiler=act_compiler,
        )
        assert not isinstance(c_b1[key], SkippedKernel)
        assert c_b1[key].hash == c_b2[key].hash
        assert c_b1[key].hash != c_plain[key].hash


@pytest.mark.parametrize(
    ("target", "up_first"),
    [
        (cuda_target(80), False),
        (cuda_target(89), True),
        (cuda_target(120), False),
        (cuda_target(120), True),
    ],
    ids=["sm80-gate-first", "sm89-up-first", "sm120-gate-first", "sm120-up-first"],
)
def test_offline_nvidia_swiglu_clamped_and_wide_int8_zero_spills(
    target: GPUTarget,
    up_first: bool,
) -> None:
    if target.arch == 120:
        format_cases: tuple[tuple[MoEFormat, int, int], ...] = (
            (
                ("convrot_int8", 64, 1),
                ("convrot_int8", 64, 64),
                ("convrot_trellis", 64, 1),
            )
            if up_first
            else (
                ("convrot_int8", 64, 1),
                ("convrot_int8", 64, 8),
                ("convrot_int8", 64, 64),
                ("convrot_trellis", 64, 1),
                ("convrot_trellis", 64, 64),
            )
        )
        wide_cases: tuple[
            tuple[int, int, Literal["swiglu", "gelu_tanh"], dict[str, float | None], int], ...
        ] = (
            (
                (130_816, 256, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 64),
                (131_056, 16, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 1),
            )
            if up_first
            else (
                (130_816, 256, "swiglu", {"gate_bound": None, "up_bound": None}, 1),
                (130_816, 256, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 64),
                (131_056, 16, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 1),
                (131_056, 16, "gelu_tanh", {"gate_bound": None, "up_bound": None}, 1),
                (131_056, 16, "gelu_tanh", {"gate_bound": None, "up_bound": None}, 64),
            )
        )
    elif target.arch == 80:
        format_cases = (("convrot_int8", 64, 1),)
        wide_cases = ((131_056, 16, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 1),)
    else:
        format_cases = (("convrot_trellis", 64, 1),)
        wide_cases = ((130_816, 256, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 64),)

    for weight_format, group_size, rows in format_cases:
        _compile_nvidia_and_assert_clean(
            target,
            only_fns=_ACTIVATE_KERNEL_FNS,
            weight_format=weight_format,
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            hidden_size=256,
            intermediate_size=256,
            group_size=group_size,
            activation_fn="swiglu",
            up_first=up_first,
            gate_bound=7.0,
            up_bound=7.0,
        )

    # Wide intermediate_size up to 131_056 must compile activate_quant (+ split pass) cleanly.
    for inter_size, gs, act, bounds, rows in wide_cases:
        compiled = _compile_nvidia_and_assert_clean(
            target,
            only_fns=_ACTIVATE_KERNEL_FNS,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=2,
            hidden_size=256,
            intermediate_size=inter_size,
            group_size=gs,
            activation_fn=act,
            up_first=up_first if act == "swiglu" else False,
            **bounds,
        )
        assert "int8_activate_quant" in compiled
        assert ("int8_activate_quant_split" in compiled) == (rows == 1)


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("target", _AMD_TARGETS)
@pytest.mark.parametrize("up_first", [False, True])
def test_offline_amd_swiglu_clamped_and_wide_int8_compile(
    target: GPUTarget,
    up_first: bool,
) -> None:
    arch = str(target.arch)
    format_cases: tuple[tuple[MoEFormat, int], ...] = (
        (("convrot_int8", 1), ("convrot_int8", 64), ("convrot_trellis", 1))
        if up_first
        else (
            ("convrot_int8", 1),
            ("convrot_int8", 8),
            ("convrot_int8", 64),
            ("convrot_trellis", 1),
            ("convrot_trellis", 64),
        )
    )
    act_compiler = only_compile_fns(_ACTIVATE_KERNEL_FNS)
    for weight_format, rows in format_cases:
        compiled = compile_moe_kernels(
            target,
            weight_format=weight_format,
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            hidden_size=256,
            intermediate_size=256,
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            gate_bound=7.0,
            up_bound=7.0,
            compiler=act_compiler,
        )
        compiled_real = 0
        for name, kernel in compiled.items():
            if isinstance(kernel, SkippedKernel):
                continue
            compiled_real += 1
            check_spills = not name.startswith("int8_grouped")
            _assert_clean_amd_compile(kernel, arch, check_vgpr_spills=check_spills)
        assert compiled_real > 0

    wide_cases: tuple[
        tuple[int, int, Literal["swiglu", "gelu_tanh"], dict[str, float | None], int], ...
    ] = (
        (
            (130_816, 256, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 64),
            (131_056, 16, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 1),
        )
        if up_first
        else (
            (130_816, 256, "swiglu", {"gate_bound": None, "up_bound": None}, 1),
            (130_816, 256, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 64),
            (131_056, 16, "swiglu", {"gate_bound": 7.0, "up_bound": 7.0}, 1),
            (131_056, 16, "gelu_tanh", {"gate_bound": None, "up_bound": None}, 1),
            (131_056, 16, "gelu_tanh", {"gate_bound": None, "up_bound": None}, 64),
        )
    )
    for inter_size, gs, act, bounds, rows in wide_cases:
        compiled = compile_moe_kernels(
            target,
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=2,
            hidden_size=256,
            intermediate_size=inter_size,
            group_size=gs,
            activation_fn=act,
            up_first=up_first if act == "swiglu" else False,
            compiler=act_compiler,
            **bounds,
        )
        assert "int8_activate_quant" in compiled
        assert ("int8_activate_quant_split" in compiled) == (rows == 1)
        _assert_clean_amd_compile(compiled["int8_activate_quant"], arch, check_vgpr_spills=True)
        if rows == 1:
            _assert_clean_amd_compile(
                compiled["int8_activate_quant_split"], arch, check_vgpr_spills=True
            )
    if not up_first:
        compiled_wide_trellis = compile_moe_kernels(
            target,
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=1,
            top_k=2,
            hidden_size=256,
            intermediate_size=14_336,
            group_size=64,
            activation_fn="swiglu",
            up_first=False,
            compiler=act_compiler,
        )
        assert "int8_activate_quant" in compiled_wide_trellis
        assert "int8_activate_quant_split" in compiled_wide_trellis
        for key in ("int8_activate_quant", "int8_activate_quant_split"):
            _assert_clean_amd_compile(compiled_wide_trellis[key], arch, check_vgpr_spills=True)


_UNQUANTIZED_MOE_SHAPES = (
    (1, 256, 256),
    (32, 256, 256),
    (256, 256, 256),
    (256, 77, 35),
)


@pytest.mark.parametrize(
    ("target", "dtype", "shapes"),
    [
        pytest.param(cuda_target(120), torch.bfloat16, _UNQUANTIZED_MOE_SHAPES, id="sm120-bf16"),
        pytest.param(
            cuda_target(120),
            torch.float16,
            ((1, 256, 256), (256, 77, 35)),
            id="sm120-fp16",
        ),
        pytest.param(
            cuda_target(120),
            torch.float32,
            ((1, 256, 256), (256, 77, 35)),
            id="sm120-fp32",
        ),
        pytest.param(
            cuda_target(80),
            torch.bfloat16,
            ((256, 77, 35),),
            id="sm80-bf16",
        ),
        pytest.param(
            cuda_target(80),
            torch.float32,
            ((1, 256, 256),),
            id="sm80-fp32",
        ),
        pytest.param(
            cuda_target(89),
            torch.float16,
            ((32, 256, 256),),
            id="sm89-fp16",
        ),
    ],
)
def test_offline_nvidia_unquantized_moe_compile_zero_spills(
    target: GPUTarget,
    dtype: torch.dtype,
    shapes: tuple[tuple[int, int, int], ...],
) -> None:
    with forbid_triton_driver():
        for rows, hidden, inter in shapes:
            _compile_nvidia_and_assert_clean(
                target,
                weight_format="unquantized",
                logical_dtype=dtype,
                rows=rows,
                top_k=4,
                num_slots=16,
                hidden_size=hidden,
                intermediate_size=inter,
            )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("target", _AMD_TARGETS)
@pytest.mark.parametrize(
    ("dtype", "shapes"),
    [
        pytest.param(torch.bfloat16, _UNQUANTIZED_MOE_SHAPES, id="bf16"),
        pytest.param(torch.float16, ((1, 256, 256), (256, 77, 35)), id="fp16"),
        pytest.param(torch.float32, ((1, 256, 256), (256, 77, 35)), id="fp32"),
    ],
)
def test_offline_amd_unquantized_moe_compile_zero_spills(
    target: GPUTarget,
    dtype: torch.dtype,
    shapes: tuple[tuple[int, int, int], ...],
) -> None:
    arch = str(target.arch)
    with forbid_triton_driver():
        for rows, hidden, inter in shapes:
            compiled = compile_moe_kernels(
                target,
                weight_format="unquantized",
                logical_dtype=dtype,
                rows=rows,
                top_k=4,
                num_slots=16,
                hidden_size=hidden,
                intermediate_size=inter,
            )
            assert compiled
            for kernel in compiled.values():
                _assert_clean_amd_compile(kernel, arch, check_vgpr_spills=True)


def test_weighted_reduce_vec_k_schedule_and_offline_zero_spills() -> None:
    select_vec_k = moe_contracts.select_weighted_reduce_vec_k
    expected = {0: 0, 1: 2, 2: 2, 3: 4, 4: 4, 5: 8, 8: 8, 9: 16, 16: 16, 17: 0}
    for top_k, vec_k in expected.items():
        assert select_vec_k(top_k) == vec_k

    sm120 = cuda_target(120)
    for top_k in (1, 8, 16, 17):
        for split_k in (1, 2):
            compiled = _compile_nvidia_and_assert_clean(
                sm120,
                only_fns={"moe_m1_weighted_reduce_kernel"},
                weight_format="convrot_trellis",
                logical_dtype=torch.bfloat16,
                rows=1,
                top_k=top_k,
                num_slots=32,
                hidden_size=256,
                intermediate_size=256,
                group_size=64,
                split_k=split_k,
                block_size=256,
                accumulate=True,
            )
            assert "weighted_reduce" in compiled


@pytest.mark.parametrize(
    ("arch", "block_size", "rows"),
    arch_covering_params(
        [
            (64, 2),
            (64, 4),
            (128, 4),
            (128, 2),
            (256, 2),
            (256, 4),
        ],
        primary=120,
        split=(80, 89),
        id_fn=lambda a, c: f"sm{a}-bs{c[0]}-m{c[1]}",
    ),
)
def test_nvidia_batched_sparse_variable_trellis_schedule_and_offline_zero_spills(
    arch: int, block_size: int, rows: int
) -> None:
    gt = cuda_target(arch)
    expect_pdl = arch >= 100
    compiled = _compile_nvidia_and_assert_clean(
        gt,
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=4,
        num_slots=32,
        hidden_size=512,
        intermediate_size=512,
        group_size=64,
        block_size=block_size,
    )
    assert {
        "bucket",
        "trellis_w8a8_gemv_up",
        "int8_activate_quant",
        "trellis_w8a8_gemv_down",
        "weighted_reduce",
    }.issubset(compiled)
    assert "trellis_w8a8_gemv_up_swiglu" not in compiled
    assert "trellis_w8a8_gemv_down_fused" not in compiled
    for proj_key in ("trellis_w8a8_gemv_up", "trellis_w8a8_gemv_down"):
        _assert_sm12x_trellis_w8a8_gemv_ptx(compiled[proj_key])
        ptx = compiled[proj_key].asm["ptx"]
        assert ("griddepcontrol.wait" in ptx) is expect_pdl
        assert ("griddepcontrol.launch_dependents" in ptx) is expect_pdl
    assert ("griddepcontrol.launch_dependents" in compiled["bucket"].asm["ptx"]) is expect_pdl
    assert ("griddepcontrol.wait" in compiled["int8_activate_quant"].asm["ptx"]) is expect_pdl
    assert ("griddepcontrol.wait" in compiled["weighted_reduce"].asm["ptx"]) is expect_pdl


@pytest.mark.parametrize("arch", [80, 89, 120])
def test_nvidia_bs256_bm4_down_split_load_occupancy_and_splitk_v2(arch: int) -> None:
    """Verify bs=256 dynamic bm=4 down_proj uses u32.cs (<=128r) and short-K bpr<=2 uses v2.u32."""
    gt = cuda_target(arch)
    # Dynamic-loop bpr=4: non-Split-K bm=4 down_proj splits pair loads into u32.cs (<=128r),
    # while up_proj, bm=2, and Split-K stay on full 64-bit v2.u32.
    row_cases = (2, 4) if arch == 120 else (4,)
    for rows in row_cases:
        compiled = _compile_nvidia_and_assert_clean(
            gt,
            only_fns={"moe_trellis_dp4a_w8a8_gemv_nvidia_kernel"},
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            num_slots=32,
            hidden_size=1024,
            intermediate_size=1024,
            group_size=64,
            block_size=256,
        )
        up_ptx = compiled["trellis_w8a8_gemv_up"].asm["ptx"]
        dn_ptx = compiled["trellis_w8a8_gemv_down"].asm["ptx"]
        assert "ld.global.cs.v2.u32" in up_ptx
        assert "ld.global.cs.u32" not in up_ptx
        assert "ld.global.cs.v2.u32" in dn_ptx
        assert ("ld.global.cs.u32" in dn_ptx) is (rows == 4)
        if rows == 4:
            dn_regs = register_count(compiled["trellis_w8a8_gemv_down"])
            if dn_regs is not None:
                assert dn_regs <= 128, f"SM{arch} m4_dn_4r reg cliff: {dn_regs}r"

    # Short-K bpr in {1, 2} (bs=256 and bs=128): unrolled static_bpr stays <=48r/<=64r (0B
    # spills, 0 SMEM) and keeps full 64-bit v2.u32 loads without split u32.cs.
    if arch == 120:
        short_k_cases: tuple[tuple[int, int, int, int], ...] = (
            (256, 1, 48, 2),
            (256, 1, 48, 4),
            (256, 2, 64, 2),
            (256, 2, 64, 4),
            (128, 1, 48, 4),
            (128, 2, 48, 4),
        )
    elif arch == 80:
        short_k_cases = ((256, 1, 48, 4), (128, 2, 48, 2))
    else:
        short_k_cases = ((256, 2, 64, 4),)
    for bs, bpr, max_regs, rows in short_k_cases:
        compiled_sk_bpr = _compile_nvidia_and_assert_clean(
            gt,
            only_fns={"moe_trellis_dp4a_w8a8_gemv_nvidia_kernel"},
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            num_slots=32,
            hidden_size=max(512, bs * bpr),
            intermediate_size=bs * bpr,
            group_size=64,
            block_size=bs,
        )
        dn_k = compiled_sk_bpr["trellis_w8a8_gemv_down"]
        assert dn_k.metadata.shared == 0
        if bs == 256:
            dn_ptx = dn_k.asm["ptx"]
            assert "ld.global.cs.v2.u32" in dn_ptx
            assert "ld.global.cs.u32" not in dn_ptx
        dn_regs = register_count(dn_k)
        if dn_regs is not None:
            assert dn_regs <= max_regs, (
                f"SM{arch} bs={bs} bpr={bpr} rows={rows} reg cap: {dn_regs}r > {max_regs}r"
            )

    if arch in (80, 120):
        compiled_sk = _compile_nvidia_and_assert_clean(
            gt,
            only_fns={"moe_trellis_dp4a_w8a8_gemv_nvidia_kernel"},
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=4,
            top_k=4,
            num_slots=32,
            hidden_size=1024,
            intermediate_size=1024,
            group_size=64,
            block_size=256,
            split_k=2,
        )
        sk_dn_ptx = compiled_sk["trellis_w8a8_gemv_down"].asm["ptx"]
        assert "ld.global.cs.v2.u32" in sk_dn_ptx
        assert "ld.global.cs.u32" not in sk_dn_ptx
        sk_dn_regs = register_count(compiled_sk["trellis_w8a8_gemv_down"])
        if sk_dn_regs is not None:
            assert sk_dn_regs <= 128, f"SM{arch} m4_dn_4r splitk reg cliff: {sk_dn_regs}r"


@pytest.mark.parametrize(
    ("arch", "bs", "cases"),
    [
        (120, 64, ((2, False, False), (6, True, True), (9, True, True))),
        (120, 128, ((2, False, False), (6, True, True), (9, True, True))),
        (
            120,
            256,
            ((2, False, False), (6, False, False), (6, True, True), (9, True, True)),
        ),
        (80, 64, ((2, False, False),)),
        (80, 128, ((6, True, True),)),
        (80, 256, ((9, False, False),)),
        (89, 64, ((6, True, True),)),
        (89, 128, ((9, False, False),)),
        (89, 256, ((2, False, False),)),
    ],
    ids=lambda x: f"sm{x}" if isinstance(x, int) else None,
)
def test_nvidia_m1_fused_down_tail_coop_schedule_and_offline_zero_spills(
    arch: int,
    bs: int,
    cases: tuple[tuple[int, bool, bool], ...],
) -> None:
    """Verify M=1 fused-down cooperative-tail zero-spill offline builds on primary NVIDIA ISAs."""
    gt = cuda_target(arch)
    for tail_top_k, has_slot_map, accumulate in cases:
        spills_dn, dn_compiler = capture_cuda_spill_stores()
        compiled = compile_moe_kernels(
            gt,
            compiler=only_compile_fns(
                {"moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel"}, dn_compiler
            ),
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=1,
            top_k=tail_top_k,
            num_slots=16,
            hidden_size=512,
            intermediate_size=512,
            group_size=64,
            block_size=bs,
            has_slot_map=has_slot_map,
            accumulate=accumulate,
        )
        assert "trellis_w8a8_gemv_down_fused" in compiled
        dn_kernel = compiled["trellis_w8a8_gemv_down_fused"]
        assert dn_kernel.asm.get("cubin")
        assert spills_dn[dn_kernel.hash] == 0
        _assert_sm12x_trellis_w8a8_down_fused_ptx(dn_kernel)


@pytest.mark.parametrize("arch", [80, 89, 120])
def test_nvidia_trellis_midbatch_avgm_dispatch_and_offline_zero_spills(arch: int) -> None:
    use_batched = nv_backend.BACKEND.use_trellis_w8a8_batched_decode
    if arch == 120:
        assert not use_batched(
            rows=1, top_k=8, expected_slots=256, up_block_size=256, down_block_size=256
        )
        assert use_batched(
            rows=16, top_k=2, expected_slots=16, up_block_size=256, down_block_size=256
        )
        assert not use_batched(
            rows=16, top_k=8, expected_slots=4, up_block_size=256, down_block_size=256
        )
        assert use_batched(rows=16, top_k=8, expected_slots=4, up_block_size=32, down_block_size=32)
        assert not use_batched(
            rows=2, top_k=513, expected_slots=1024, up_block_size=256, down_block_size=256
        )
        for bs in (64, 128, 256):
            assert use_batched(
                rows=24, top_k=8, expected_slots=256, up_block_size=bs, down_block_size=bs
            )
            assert use_batched(
                rows=32, top_k=8, expected_slots=256, up_block_size=bs, down_block_size=bs
            )
            assert not use_batched(
                rows=33, top_k=8, expected_slots=256, up_block_size=bs, down_block_size=bs
            )
        assert not use_batched(
            rows=200, top_k=8, expected_slots=2048, up_block_size=256, down_block_size=256
        )

    gemv_keys = {"trellis_w8a8_gemv_up", "trellis_w8a8_gemv_down", "bucket"}
    gluon_keys = {"trellis_gluon_w8a8_up", "trellis_gluon_w8a8_down"}
    gt = cuda_target(arch)
    batched_cases = (
        ((24, 256), (16, 64), (32, 128))
        if arch == 120
        else (((24, 256),) if arch == 80 else ((16, 64),))
    )
    prefill_cases = ((48, 0), (16, 16)) if arch == 120 else (((48, 0),) if arch == 80 else ())
    for rows, num_slots in batched_cases:
        compiled = _compile_nvidia_and_assert_clean(
            gt,
            only_fns={"moe_trellis_dp4a_w8a8_gemv_nvidia_kernel", "moe_bucket_tokens_kernel"},
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=8,
            num_slots=num_slots,
            hidden_size=512,
            intermediate_size=512,
            group_size=64,
            block_size=256,
        )
        assert gemv_keys.issubset(compiled)
        assert gluon_keys.isdisjoint(compiled)
    for rows, hint in prefill_cases:
        compiled_pf = _compile_nvidia_and_assert_clean(
            gt,
            only_fns={"moe_trellis_w8a8_gemm_nvidia_kernel"},
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=8,
            num_slots=128,
            active_slots_hint=hint,
            hidden_size=512,
            intermediate_size=512,
            group_size=64,
            block_size=256,
        )
        assert gluon_keys.issubset(compiled_pf)
        assert {"trellis_w8a8_gemv_up", "trellis_w8a8_gemv_down"}.isdisjoint(compiled_pf)


@pytest.mark.parametrize(
    ("target", "decode_cases", "narrow_cases", "exclusion_cases"),
    [
        pytest.param(
            cuda_target(120),
            (
                (1, 8, 128, 1, False, 4096, 1536),
                (1, 8, 128, 1, True, 2048, 768),
                (1, 8, 128, 2, False, 4096, 768),
                (4, 8, 128, 1, False, 4096, 1536),
                (64, 8, 128, 1, False, 4096, 1536),
                (128, 8, 256, 1, True, 4096, 1536),
            ),
            (
                (512, 512, 64, ".v4.b32"),
                (256, 256, 64, ".v2.b32"),
                (144, 112, 16, None),
            ),
            ((8, 2, 1), (32, 2, 4), (128, 8, 128), (256, 8, 64), (512, 8, 64)),
            id="sm120",
        ),
        pytest.param(
            cuda_target(80),
            (
                (1, 8, 128, 1, False, 4096, 1536),
                (1, 8, 128, 2, False, 4096, 768),
                (4, 8, 128, 1, False, 4096, 1536),
            ),
            ((256, 256, 64, ".v2.b32"),),
            ((8, 2, 1),),
            id="sm80",
        ),
        pytest.param(
            cuda_target(89),
            (
                (1, 8, 128, 1, True, 2048, 768),
                (64, 8, 128, 1, False, 4096, 1536),
            ),
            (),
            (),
            id="sm89",
        ),
    ],
)
def test_offline_nvidia_int8_dp4a_gemv_matrix_and_exclusions(
    target: GPUTarget,
    decode_cases: tuple[tuple[int, int, int, int, bool, int, int], ...],
    narrow_cases: tuple[tuple[int, int, int, str | None], ...],
    exclusion_cases: tuple[tuple[int, int, int], ...],
) -> None:
    """Verify SM80-SM121 ConvRot INT8 dp4a GEMV compiles spill-free with 128-bit loads."""
    # 1. M=1 fused down + Split-K, bm=4 batched, and bm=8 sparse mid-batch prefill (incl. 1024p).
    for rows, top_k, num_slots, split_k, accumulate, hidden, inter in decode_cases:
        compiled = _compile_nvidia_and_assert_clean(
            target,
            only_fns={
                "moe_int8_gemv_kernel",
                "moe_int8_down_fused_kernel",
                "moe_bucket_tokens_kernel",
            },
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            hidden_size=hidden,
            intermediate_size=inter,
            group_size=64,
            split_k=split_k,
            accumulate=accumulate,
        )
        assert "int8_gemv_up" in compiled
        assert ".v4.b32" in compiled["int8_gemv_up"].asm["ptx"]
        is_unbatched = rows == 1 or (target.arch >= 120 and rows <= 4 and rows * top_k <= num_slots)
        expect_fused_down = split_k == 1 and (
            rows == 1 or (is_unbatched and rows * top_k * 4 <= num_slots)
        )
        down_key = "int8_gemv_down_fused" if expect_fused_down else "int8_gemv_down"
        other_down = "int8_gemv_down" if expect_fused_down else "int8_gemv_down_fused"
        assert down_key in compiled
        assert other_down not in compiled
        assert ".v4.b32" in compiled[down_key].asm["ptx"]
        assert ("bucket" in compiled) is (not is_unbatched)
        assert {"int8_activate_quant", "weighted_reduce"}.issubset(compiled)

    # 2. Narrow vector widths (vec_u32=1, 2, 4) compile spill-free.
    for hidden, inter, group_size, expect_vec in narrow_cases:
        narrow = _compile_nvidia_and_assert_clean(
            target,
            only_fns={"moe_int8_gemv_kernel", "moe_int8_down_fused_kernel"},
            weight_format="convrot_int8",
            logical_dtype=torch.float16,
            rows=1,
            top_k=4,
            num_slots=16,
            hidden_size=hidden,
            intermediate_size=inter,
            group_size=group_size,
        )
        assert {"int8_gemv_up", "int8_gemv_down_fused"}.issubset(narrow)
        if expect_vec is not None:
            assert expect_vec in narrow["int8_gemv_up"].asm["ptx"]
            assert expect_vec in narrow["int8_gemv_down_fused"].asm["ptx"]

    # 3. Exclusions: avg_m > 4 (batched or prefill) and num_pairs > 1024 route to grouped GEMM
    #    with distinct tile hashes across the 16 / 32 / 64 avg_m prefill tiers.
    tier_hashes: list[str] = []
    for rows, top_k, num_slots in exclusion_cases:
        excluded = _compile_nvidia_and_assert_clean(
            target,
            check_int8_mma=True,
            only_fns={"moe_int8_grouped_gemm_kernel"},
            weight_format="convrot_int8",
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            hidden_size=512,
            intermediate_size=512,
            group_size=64,
        )
        assert not any(k.startswith("int8_gemv") for k in excluded)
        assert {"int8_grouped_up", "int8_grouped_down"}.issubset(excluded)
        if rows in (8, 256, 512):
            tier_hashes.append(excluded["int8_grouped_up"].hash)
    if target.arch == 120:
        assert len(set(tier_hashes)) == 3


def test_parameterized_swiglu_moe_compile_hashes_and_offline_targets() -> None:
    # Distinct compile hashes for plain / clamped / clamped+affine, and identical hash reuse
    # across distinct runtime (gate_bound, up_bound, gate_alpha, up_bias) values.
    target_nv = cuda_target(120)
    act_compiler = only_compile_fns(_ACTIVATE_KERNEL_FNS)
    for fmt, gs, rows, key in (
        ("unquantized", 0, 64, "activate"),
        ("convrot_int8", 64, 1, "int8_activate_quant"),
        ("convrot_int8", 64, 64, "int8_activate_quant"),
        ("convrot_trellis", 64, 64, "int8_activate_quant"),
    ):
        base: dict[str, Any] = {
            "weight_format": fmt,
            "group_size": gs,
            "rows": rows,
            "top_k": 2,
            "compiler": act_compiler,
        }
        c_plain = compile_moe_kernels(target_nv, activation_fn="swiglu", **base)
        c_clamped = compile_moe_kernels(
            target_nv, activation_fn="swiglu", gate_bound=7.0, up_bound=7.0, **base
        )
        c_one_sided = compile_moe_kernels(target_nv, activation_fn="swiglu", gate_bound=7.0, **base)
        c_gpt_oss = compile_moe_kernels(
            target_nv,
            activation_fn="swiglu",
            gate_bound=7.0,
            up_bound=7.0,
            gate_alpha=1.702,
            up_bias=1.0,
            **base,
        )
        c_custom = compile_moe_kernels(
            target_nv,
            activation_fn="swiglu",
            gate_bound=8.0,
            up_bound=5.0,
            gate_alpha=1.5,
            up_bias=0.5,
            **base,
        )
        assert not isinstance(c_gpt_oss[key], SkippedKernel)
        assert c_clamped[key].hash == c_one_sided[key].hash
        assert c_gpt_oss[key].hash == c_custom[key].hash
        assert len({c_plain[key].hash, c_clamped[key].hash, c_gpt_oss[key].hash}) == 3

    # Clean zero-spill offline compile on primary NVIDIA (sm120 + sm80 canary) & gfx1201.
    gpt_oss_kwargs: dict[str, Any] = {
        "activation_fn": "swiglu",
        "gate_bound": 7.0,
        "up_bound": 7.0,
        "gate_alpha": 1.702,
        "up_bias": 1.0,
    }
    nv_gpt_oss_cases: tuple[tuple[GPUTarget, MoEFormat, int, int, int, int, bool], ...] = (
        (cuda_target(120), "convrot_trellis", 64, 1, 6, 1280, False),
        (cuda_target(120), "convrot_int8", 256, 1, 2, 130_816, True),
        (cuda_target(80), "convrot_int8", 64, 1, 6, 1280, False),
        (cuda_target(80), "convrot_trellis", 64, 64, 6, 1280, False),
    )
    for target, fmt, gs, rows, top_k, inter, up_first in nv_gpt_oss_cases:
        _compile_nvidia_and_assert_clean(
            target,
            only_fns=_ACTIVATE_KERNEL_FNS,
            weight_format=fmt,
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=top_k,
            hidden_size=256,
            intermediate_size=inter,
            group_size=gs,
            up_first=up_first,
            **gpt_oss_kwargs,
        )

    if sys.platform == "linux":
        gfx1201 = hip_target("gfx1201")
        for fmt, gs, rows, top_k, inter, up_first in (
            ("convrot_int8", 64, 1, 6, 1280, False),
            ("convrot_int8", 64, 64, 6, 1280, False),
            ("convrot_trellis", 64, 1, 6, 1280, False),
        ):
            compiled = compile_moe_kernels(
                gfx1201,
                weight_format=fmt,
                logical_dtype=torch.bfloat16,
                rows=rows,
                top_k=top_k,
                hidden_size=256,
                intermediate_size=inter,
                group_size=gs,
                up_first=up_first,
                compiler=act_compiler,
                **gpt_oss_kwargs,
            )
            compiled_real = 0
            for name, kernel in compiled.items():
                if isinstance(kernel, SkippedKernel):
                    continue
                compiled_real += 1
                _assert_clean_amd_compile(
                    kernel, "gfx1201", check_vgpr_spills=not name.startswith("int8_grouped")
                )
            assert compiled_real > 0


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(("inter_size", "max_vgprs"), [(256, 64), (512, 64), (768, 84)])
def test_offline_rdna4_trellis_down_fused_coop_dispatch_and_zero_spills(
    inter_size: int, max_vgprs: int
) -> None:
    """Verify RDNA4 cooperative down_fused compile dispatch, 0 spills, and <=64 VGPRs."""
    gfx1201 = hip_target("gfx1201")
    if inter_size == 256:
        # 1. Pure-Python policy audit across all 12 eligibility boundaries + non-coop compile.
        amd_be = amd_backend.BACKEND
        amd_target = AcceleratorTarget.from_compiler_target(gfx1201)
        for top_k, block_size, inter_b, expect_coop in (
            (2, 256, 512, False),
            (3, 256, 512, False),
            (9, 128, 256, False),
            (9, 64, 256, False),
            (9, 256, 1024, False),
            (4, 256, 256, True),
            (5, 256, 512, True),
            (6, 256, 768, True),
            (7, 256, 512, True),
            (8, 256, 512, True),
            (9, 256, 512, True),
            (10, 256, 256, True),
        ):
            plan = amd_be.plan_trellis_moe(
                moe_contracts.TrellisMoEPlanInputs(
                    target=amd_target,
                    rows=1,
                    top_k=top_k,
                    num_slots=16,
                    active_slots_hint=0,
                    logical_dtype_supported=True,
                    logical_elem_bytes=2,
                    hidden_size=2048,
                    intermediate_size=inter_b,
                    gate_up_out=2 * inter_b,
                    up_block_size=block_size,
                    down_block_size=block_size,
                    activation_fn="swiglu",
                )
            )
            assert plan.decode_plan is not None
            assert plan.decode_plan.use_fused_down is True
            assert (
                amd_be.use_trellis_down_fused_coop(
                    amd_target,
                    top_k=top_k,
                    block_size=block_size,
                    blocks_per_row=inter_b // block_size,
                )
                is expect_coop
            )
        # Compile representative non-coop boundary cases on gfx1201.
        down_fused_compiler = only_compile_fns(
            {
                "moe_trellis_int8_dot4_down_fused_amd_kernel",
                "moe_trellis_int8_dot4_down_fused_coop_amd_kernel",
            }
        )
        for tk, bs, inter_c, exp_name in (
            (3, 256, 512, "moe_trellis_int8_dot4_down_fused_amd_kernel"),
            (9, 256, 1024, "moe_trellis_int8_dot4_down_fused_amd_kernel"),
        ):
            compiled = compile_moe_kernels(
                gfx1201,
                weight_format="convrot_trellis",
                logical_dtype=torch.bfloat16,
                rows=1,
                top_k=tk,
                num_slots=16,
                hidden_size=2048,
                intermediate_size=inter_c,
                group_size=64,
                block_size=bs,
                compiler=down_fused_compiler,
            )
            down_k = compiled["trellis_int8_gemv_down_fused"]
            assert down_k.metadata.name == exp_name
            _assert_amd_trellis_compiled_kernels(
                {"trellis_int8_gemv_down_fused": down_k}, "gfx1201"
            )

    # 2. Full gfx1201 audit across bpr in 1..3 (I=256/512/768), slot_map, accumulate, and dtypes.
    coop_compiler = only_compile_fns({"moe_trellis_int8_dot4_down_fused_coop_amd_kernel"})
    variant_cases = (
        (
            (False, False, torch.bfloat16),
            (True, True, torch.bfloat16),
            (False, False, torch.float16),
            (True, True, torch.float32),
        )
        if inter_size == 512
        else (
            (False, False, torch.bfloat16),
            (True, True, torch.float32),
        )
    )
    for has_slot_map, accumulate, dtype in variant_cases:
        compiled = compile_moe_kernels(
            gfx1201,
            weight_format="convrot_trellis",
            logical_dtype=dtype,
            rows=1,
            top_k=9,
            num_slots=16,
            hidden_size=2048,
            intermediate_size=inter_size,
            group_size=64,
            block_size=256,
            has_slot_map=has_slot_map,
            accumulate=accumulate,
            compiler=coop_compiler,
        )
        down_k = compiled["trellis_int8_gemv_down_fused"]
        assert down_k.metadata.name == "moe_trellis_int8_dot4_down_fused_coop_amd_kernel"
        _assert_amd_trellis_compiled_kernels({"trellis_int8_gemv_down_fused": down_k}, "gfx1201")
        vgpr_match = re.search(r"\.vgpr_count:\s*(\d+)", down_k.asm["amdgcn"])
        assert vgpr_match is not None
        assert int(vgpr_match.group(1)) <= max_vgprs, (
            f"gfx1201 I={inter_size} vgpr={vgpr_match.group(1)} > {max_vgprs}"
        )


@pytest.mark.parametrize(
    ("arch", "bs", "variant_cases"),
    [
        (
            120,
            64,
            (
                (2, torch.bfloat16, False, False, False),
                (3, torch.float16, True, True, True),
                (1, torch.float32, True, False, False),
            ),
        ),
        (
            120,
            128,
            (
                (2, torch.bfloat16, False, False, False),
                (3, torch.float16, True, True, True),
                (1, torch.float32, True, False, False),
            ),
        ),
        (
            120,
            256,
            (
                (2, torch.bfloat16, False, False, False),
                (3, torch.float16, True, True, True),
                (1, torch.float32, True, False, False),
            ),
        ),
        (80, 64, ((2, torch.bfloat16, False, False, False),)),
        (80, 128, ((3, torch.float16, True, True, True),)),
        (80, 256, ((2, torch.bfloat16, False, False, False),)),
        (89, 64, ((3, torch.float16, True, True, True),)),
        (89, 128, ((2, torch.bfloat16, False, False, False),)),
        (89, 256, ((3, torch.float16, True, True, True),)),
    ],
    ids=lambda x: f"sm{x}" if isinstance(x, int) else None,
)
def test_nvidia_m1_fused_up_swiglu_schedule_and_offline_zero_spills(
    arch: int,
    bs: int,
    variant_cases: tuple[tuple[int, torch.dtype, bool, bool, bool], ...],
) -> None:
    """Verify M=1 fused SwiGLU up_proj 0-spill / 0-SMEM builds on primary NVIDIA ISAs."""
    gt = cuda_target(arch)
    expect_pdl = arch >= 100
    for hidden_mult, dtype, has_slot_map, up_first, clamped in variant_cases:
        spills_up, up_compiler = capture_cuda_spill_stores()
        compiled = compile_moe_kernels(
            gt,
            compiler=only_compile_fns(
                {
                    "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel",
                    "moe_int8_activate_quant_kernel",
                    "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel",
                },
                up_compiler,
            ),
            weight_format="convrot_trellis",
            logical_dtype=dtype,
            rows=1,
            top_k=9,
            num_slots=16,
            hidden_size=hidden_mult * bs,
            intermediate_size=bs,
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            has_slot_map=has_slot_map,
            block_size=bs,
            gate_bound=7.0 if clamped else None,
            up_bound=7.0 if clamped else None,
            gate_alpha=1.25 if clamped else None,
            up_bias=0.5 if clamped else None,
        )
        assert "trellis_w8a8_gemv_up_swiglu" in compiled
        assert "trellis_w8a8_gemv_up" not in compiled
        up_k = compiled["trellis_w8a8_gemv_up_swiglu"]
        assert up_k.asm.get("cubin")
        assert spills_up[up_k.hash] == 0
        _assert_sm12x_trellis_w8a8_gemv_ptx(up_k)
        assert ("griddepcontrol.wait" in up_k.asm["ptx"]) is expect_pdl
        assert ("griddepcontrol.launch_dependents" in up_k.asm["ptx"]) is expect_pdl
        act_k = compiled["int8_activate_quant"]
        assert ("griddepcontrol.wait" in act_k.asm["ptx"]) is expect_pdl
        assert ("griddepcontrol.launch_dependents" in act_k.asm["ptx"]) is expect_pdl
        dn_k = compiled["trellis_w8a8_gemv_down_fused"]
        assert spills_up[dn_k.hash] == 0
        assert ("griddepcontrol.wait" in dn_k.asm["ptx"]) is expect_pdl

    if bs == 256:
        # Non-swiglu (gelu_tanh) stays on the unfused up_proj kernel.
        if arch == 120:
            compiled_gelu = compile_moe_kernels(
                gt,
                weight_format="convrot_trellis",
                logical_dtype=torch.bfloat16,
                rows=1,
                top_k=4,
                num_slots=16,
                hidden_size=2 * bs,
                intermediate_size=bs,
                group_size=64,
                activation_fn="gelu_tanh",
                block_size=bs,
                compiler=only_compile_fns(set()),
            )
            assert "trellis_w8a8_gemv_up" in compiled_gelu
            assert "trellis_w8a8_gemv_up_swiglu" not in compiled_gelu

        # Audit 3-D grid (>65535 top_k) with clamped/affine SwiGLU & slot map on sm80 + sm120.
        if arch in (80, 120):
            spills_1d, c_1d = capture_cuda_spill_stores()
            compiled_1d = compile_moe_kernels(
                gt,
                compiler=only_compile_fns({"moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel"}, c_1d),
                weight_format="convrot_trellis",
                logical_dtype=torch.bfloat16,
                rows=1,
                top_k=70_000,
                num_slots=16,
                hidden_size=2048,
                intermediate_size=512,
                group_size=64,
                activation_fn="swiglu",
                up_first=True,
                has_slot_map=True,
                block_size=256,
                gate_bound=6.0,
                up_bound=6.0,
                gate_alpha=1.5,
                up_bias=0.25,
            )
            ck = compiled_1d["trellis_w8a8_gemv_up_swiglu"]
            assert ck.asm.get("cubin")
            assert spills_1d[ck.hash] == 0
            _assert_sm12x_trellis_w8a8_gemv_ptx(ck)


@REQUIRES_LINUX_HIP
def test_offline_rdna4_trellis_fused_up_swiglu_and_wave32_activate_quant() -> None:
    """Verify RDNA4 fused up_proj+SwiGLU gating, cliff dodger, 0-spill builds, & wave32 act_q."""
    amd_be = amd_backend.BACKEND
    from_compiler = AcceleratorTarget.from_compiler_target

    # 1. Policy gating across hidden_size, block_size, activation, and sparse vs batched rows.
    for arch in ("gfx1200", "gfx1201"):
        target = from_compiler(hip_target(arch))
        for rows, num_slots, bs, hidden, act_fn, expect_fused, expect_up_kind in (
            (1, 16, 256, 768, "swiglu", True, "1w"),
            (1, 16, 256, 1024, "swiglu", True, "1w"),
            (1, 16, 256, 1536, "swiglu", True, "1w"),
            (1, 16, 256, 2048, "swiglu", True, "1w"),
            (1, 16, 256, 3072, "swiglu", True, "1w"),
            (1, 16, 256, 4096, "swiglu", True, "1w"),
            (1, 16, 256, 768, "relu2", False, "m1_up_lds"),
            (1, 16, 256, 1536, "relu2", False, "m1_up_lds"),
            (1, 16, 256, 2048, "gelu_tanh", False, "m1_up_lds"),
            (1, 16, 256, 4096, "relu2", False, "m1_up_lds"),
            (1, 16, 256, 512, "relu2", False, "1w"),
            (1, 16, 256, 5120, "relu2", False, "1w"),
            (2, 16, 256, 2048, "swiglu", False, "batched_lds"),  # M=2 routes to batched path
            (1, 16, 128, 2048, "swiglu", False, "1w"),
            (1, 16, 128, 2048, "relu2", False, "1w"),
            (1, 16, 256, 512, "swiglu", False, "1w"),
            (1, 16, 256, 5120, "swiglu", False, "1w"),
            (4, 8, 256, 2048, "swiglu", False, "batched_lds"),  # dense batched
        ):
            plan = amd_be.plan_trellis_moe(
                moe_contracts.TrellisMoEPlanInputs(
                    target=target,
                    rows=rows,
                    top_k=6,
                    num_slots=num_slots,
                    active_slots_hint=0,
                    logical_dtype_supported=True,
                    logical_elem_bytes=2,
                    hidden_size=hidden,
                    intermediate_size=256,
                    gate_up_out=512 if act_fn == "swiglu" else 256,
                    up_block_size=bs,
                    down_block_size=bs,
                    activation_fn=act_fn,
                )
            )
            assert plan.kind == "w8a8_decode"
            assert plan.decode_plan is not None
            assert plan.decode_plan.use_fused_up_swiglu is expect_fused
            assert isinstance(plan.decode_plan.launch_up, partial)
            assert plan.decode_plan.launch_up.keywords["spec"].kind == expect_up_kind

    # 2. Wave-cliff dodger keeps neither total waves nor row waves in gfx1201 [2033..2048] mod 2048.
    gfx1201_target = from_compiler(hip_target("gfx1201"))
    fused_up_warps = 4
    for cta_n in (4, 8, 16):
        for inter_size, num_pairs in ((512, 6), (512, 8), (512, 9), (512, 10), (256, 8), (2048, 1)):
            grid_n = amd_be.resolve_trellis_up_swiglu_grid_n(
                gfx1201_target, inter_size, num_pairs, cta_n=cta_n
            )
            assert grid_n >= triton.cdiv(inter_size, cta_n)
            for waves in (
                grid_n * fused_up_warps * num_pairs,
                grid_n * fused_up_warps,
            ):
                rem = waves % 2048
                assert not (waves >= 2033 and (rem == 0 or rem >= 2033)), (
                    f"wave cliff hit for I={inter_size} P={num_pairs} cta_n={cta_n}: "
                    f"grid_n={grid_n}, waves={waves}"
                )

    # 3. Full gfx1201 compile audit across bpr in (3, 4, 6, 8, 12, 16), dtypes, clamped/affine,
    #    3-D top_k=70_000, and wave32 ds_bpermute_b32 int8_activate_quant.
    up_act_compiler = only_compile_fns(
        {"moe_trellis_int8_dot4_up_lds_amd_kernel", "moe_int8_activate_quant_kernel"}
    )
    for hidden, inter, max_vgprs, dtype, has_slot_map, up_first, clamped, top_k in (
        (768, 512, 64, torch.bfloat16, True, False, False, 10),
        (1024, 256, 64, torch.bfloat16, False, False, False, 9),
        (1536, 512, 64, torch.bfloat16, True, True, False, 8),
        (2048, 512, 64, torch.bfloat16, True, False, False, 9),
        (2048, 512, 64, torch.float16, True, True, True, 70_000),
        (3072, 512, 84, torch.float32, False, True, False, 8),
        (4096, 512, 84, torch.bfloat16, True, False, True, 6),
    ):
        compiled = compile_moe_kernels(
            hip_target("gfx1201"),
            weight_format="convrot_trellis",
            logical_dtype=dtype,
            rows=1,
            top_k=top_k,
            num_slots=16,
            hidden_size=hidden,
            intermediate_size=inter,
            group_size=64,
            activation_fn="swiglu",
            up_first=up_first,
            has_slot_map=has_slot_map,
            block_size=256,
            gate_bound=6.0 if clamped else None,
            up_bound=7.0 if clamped else None,
            gate_alpha=1.25 if clamped else None,
            up_bias=0.5 if clamped else None,
            compiler=up_act_compiler,
        )
        assert "trellis_int8_gemv_up_swiglu" in compiled
        assert "trellis_int8_gemv_up" not in compiled
        up_k = compiled["trellis_int8_gemv_up_swiglu"]
        assert up_k.metadata.name == "moe_trellis_int8_dot4_up_lds_amd_kernel"
        amdgcn_up = _assert_clean_amd_compile(
            up_k, "gfx1201", max_sgpr_spills=0, check_lds_fences=True
        )
        vgpr_match = re.search(r"\.vgpr_count:\s*(\d+)", amdgcn_up)
        assert vgpr_match is not None
        assert int(vgpr_match.group(1)) <= max_vgprs, (
            f"gfx1201 H={hidden} vgpr={vgpr_match.group(1)} > {max_vgprs}"
        )
        _assert_amd_trellis_compiled_kernels(compiled, "gfx1201")
        act_k = compiled["int8_activate_quant"]
        act_asm = act_k.asm["amdgcn"]
        assert "ds_bpermute_b32" in act_asm
        assert act_k.metadata.shared <= 64
        assert_lds_only_fences(act_asm, context="gfx1201 int8_activate_quant")

    # Exclusions: 1-input uses 4-warp up_lds (not fused swiglu); split_k>1 stays on 1w dot4_gemv.
    up_ex_compiler = only_compile_fns(
        {"moe_trellis_int8_dot4_up_lds_amd_kernel", "moe_trellis_int8_dot4_gemv_amd_kernel"}
    )
    for act_fn, split_k, exp_up_name in (
        ("gelu_tanh", 1, "moe_trellis_int8_dot4_up_lds_amd_kernel"),
        ("relu2", 2, "moe_trellis_int8_dot4_gemv_amd_kernel"),
        ("swiglu", 2, "moe_trellis_int8_dot4_gemv_amd_kernel"),
    ):
        compiled_ex = compile_moe_kernels(
            hip_target("gfx1201"),
            weight_format="convrot_trellis",
            logical_dtype=torch.bfloat16,
            rows=1,
            top_k=8,
            num_slots=16,
            hidden_size=2048,
            intermediate_size=512,
            group_size=64,
            activation_fn=act_fn,
            split_k=split_k,
            block_size=256,
            compiler=up_ex_compiler,
        )
        assert "trellis_int8_gemv_up" in compiled_ex
        assert "trellis_int8_gemv_up_swiglu" not in compiled_ex
        assert compiled_ex["trellis_int8_gemv_up"].metadata.name == exp_up_name
        _assert_amd_trellis_compiled_kernels(compiled_ex, "gfx1201")


@REQUIRES_LINUX_HIP
def test_offline_rdna4_trellis_m1_up_lds_1input_zero_spills() -> None:
    """Verify 1-input M=1 4-warp LDS up_proj rpw tiers and 0-spill gfx1200/gfx1201 builds."""
    amd_be = amd_backend.BACKEND
    from_compiler = AcceleratorTarget.from_compiler_target
    for arch in ("gfx1200", "gfx1201"):
        target = from_compiler(hip_target(arch))
        for inter, top_k, align8, exp_kind, exp_bn in (
            (256, 2, True, "m1_up_lds", 4),
            (256, 10, True, "m1_up_lds", 8),
            (512, 10, True, "m1_up_lds", 16),
            (512, 10, False, "1w", 1),
        ):
            p_rpw = amd_be.plan_trellis_moe(
                moe_contracts.TrellisMoEPlanInputs(
                    target=target,
                    rows=1,
                    top_k=top_k,
                    num_slots=16,
                    active_slots_hint=0,
                    logical_dtype_supported=True,
                    logical_elem_bytes=2,
                    hidden_size=768,
                    intermediate_size=inter,
                    gate_up_out=inter,
                    up_block_size=256,
                    down_block_size=256,
                    activation_fn="relu2",
                    up_qdata_align8=align8,
                )
            )
            assert p_rpw.decode_plan is not None
            assert isinstance(p_rpw.decode_plan.launch_up, partial)
            up_s = p_rpw.decode_plan.launch_up.keywords["spec"]
            assert up_s.kind == exp_kind
            assert up_s.block_n == exp_bn

    up_lds_compiler = only_compile_fns({"moe_trellis_int8_dot4_up_lds_amd_kernel"})
    for (
        hidden,
        inter,
        top_k,
        act_fn,
        softcap,
        dtype,
        has_slot_map,
        has_row_offsets,
        exp_lds,
        max_vgprs,
    ) in (
        (768, 256, 2, "relu2", None, torch.bfloat16, False, True, 1024, 64),
        (768, 256, 10, "relu2", 16.0, torch.bfloat16, True, True, 1024, 64),
        (768, 512, 10, "relu2", 16.0, torch.bfloat16, True, False, 1024, 64),
        (1024, 512, 8, "gelu_tanh", 16.0, torch.float16, True, True, 1024, 64),
        (1536, 768, 8, "relu2", 16.0, torch.bfloat16, False, True, 2048, 64),
        (2048, 512, 70_000, "gelu_tanh", None, torch.float16, True, True, 2048, 64),
        (3072, 768, 8, "relu2", None, torch.float32, False, True, 4096, 64),
        (4096, 768, 8, "relu2", 16.0, torch.bfloat16, True, False, 4096, 84),
    ):
        compiled_u = compile_moe_kernels(
            hip_target("gfx1201"),
            weight_format="convrot_trellis",
            logical_dtype=dtype,
            rows=1,
            top_k=top_k,
            num_slots=16,
            hidden_size=hidden,
            intermediate_size=inter,
            group_size=64,
            activation_fn=act_fn,
            input_softcap=softcap,
            has_slot_map=has_slot_map,
            has_row_offsets=has_row_offsets,
            block_size=256,
            compiler=up_lds_compiler,
        )
        assert "trellis_int8_gemv_up" in compiled_u
        assert "trellis_int8_gemv_up_swiglu" not in compiled_u
        up_lds_k = compiled_u["trellis_int8_gemv_up"]
        assert up_lds_k.metadata.name == "moe_trellis_int8_dot4_up_lds_amd_kernel"
        assert up_lds_k.metadata.shared == exp_lds
        amdgcn_u = _assert_clean_amd_compile(
            up_lds_k, "gfx1201", max_sgpr_spills=0, check_lds_fences=True
        )
        vgpr_m = re.search(r"\.vgpr_count:\s*(\d+)", amdgcn_u)
        assert vgpr_m is not None
        assert int(vgpr_m.group(1)) <= max_vgprs, (
            f"gfx1201 up_lds H={hidden} I={inter} k={top_k} vgpr={vgpr_m.group(1)} > {max_vgprs}"
        )
        _assert_amd_trellis_compiled_kernels(compiled_u, "gfx1201")


def test_offline_rdna4_trellis_batched_multiwarp_policy_and_cliff_dodger() -> None:
    """Verify RDNA4 batched multi-warp policy routing and 2-D wave-cliff dodger."""
    amd_be = amd_backend.BACKEND
    from_compiler = AcceleratorTarget.from_compiler_target

    # 1. Policy routing across block_m=(2, 4, 8), short/lds/general/1w kinds, and M=2..8 batching.
    for arch in ("gfx1200", "gfx1201"):
        target = from_compiler(hip_target(arch))
        for rows, hidden, inter, bs, exp_bm, exp_up_kind, exp_dn_kind in (
            (2, 2048, 256, 256, 2, "batched_lds", "batched_short"),
            (3, 2048, 512, 256, 4, "batched_lds", "batched_short"),
            (5, 2048, 512, 256, 8, "batched_lds", "batched_short"),
            (8, 1024, 768, 256, 8, "batched_lds", "batched_short"),
            (4, 3072, 1024, 256, 4, "batched_lds", "batched_lds"),
            (8, 3072, 1024, 256, 8, "batched_lds", "batched_lds"),
            (4, 4096, 512, 256, 4, "batched_lds", "batched_short"),
            (8, 4096, 512, 256, 8, "batched_lds", "batched_short"),
            (4, 1280, 512, 256, 4, "batched_lds", "batched_short"),
            (8, 1280, 512, 256, 8, "batched_lds", "batched_short"),
            (4, 1536, 512, 256, 4, "batched_lds", "batched_short"),
            (8, 2560, 512, 256, 8, "batched_lds", "batched_short"),
            (4, 5120, 512, 256, 4, "batched_general", "batched_short"),
            (8, 5120, 512, 256, 8, "batched_general", "batched_short"),
            (4, 512, 256, 128, 4, "batched_general", "batched_general"),
            (2, 512, 256, 64, 2, "batched_general", "batched_general"),
            (4, 256, 128, 32, 4, "1w", "1w"),
            (8, 256, 128, 32, 8, "1w", "1w"),
        ):
            plan = amd_be.plan_trellis_moe(
                moe_contracts.TrellisMoEPlanInputs(
                    target=target,
                    rows=rows,
                    top_k=9,
                    num_slots=64,
                    active_slots_hint=0,
                    logical_dtype_supported=True,
                    logical_elem_bytes=2,
                    hidden_size=hidden,
                    intermediate_size=inter,
                    gate_up_out=2 * inter,
                    up_block_size=bs,
                    down_block_size=bs,
                    activation_fn="swiglu",
                )
            )
            assert plan.kind == "w8a8_decode"
            assert plan.decode_plan is not None
            dp = plan.decode_plan
            assert dp.batched is True
            assert dp.use_fused_up_swiglu is False
            assert dp.use_fused_down is False
            assert dp.bucket_block_m == exp_bm
            assert isinstance(dp.launch_up, partial)
            assert isinstance(dp.launch_down, partial)
            up_spec: Any = dp.launch_up.keywords["spec"]
            dn_spec: Any = dp.launch_down.keywords["spec"]
            assert up_spec.block_m == exp_bm
            assert dn_spec.block_m == exp_bm
            assert up_spec.kind == exp_up_kind
            assert dn_spec.kind == exp_dn_kind

    # 2. 2-D wave-cliff dodger keeps neither total waves nor row waves in [2033..2048] mod 2048.
    gfx1201_target = from_compiler(hip_target("gfx1201"))
    for out_f, block_n, grid_tiles, nw in (
        (1024, 8, 18, 8),
        (1024, 8, 27, 8),
        (512, 8, 18, 8),
        (512, 8, 72, 8),
        (2048, 16, 18, 4),
        (2048, 16, 36, 4),
        (2048, 16, 72, 4),
    ):
        grid_n = amd_be.resolve_trellis_batched_grid_n(
            gfx1201_target, out_f, block_n, grid_tiles, nw
        )
        assert grid_n >= triton.cdiv(out_f, block_n)
        for waves in (grid_n * grid_tiles * nw, grid_n * nw):
            rem = waves % 2048
            assert not (waves >= 2033 and (rem == 0 or rem >= 2033)), (
                f"wave cliff hit for out={out_f} bn={block_n} tiles={grid_tiles} nw={nw}: "
                f"grid_n={grid_n}, waves={waves}"
            )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    (
        "rows",
        "hidden",
        "inter",
        "bs",
        "split_k",
        "dtype",
        "exp_up_sh",
        "exp_dn_sh",
        "max_up_v",
        "max_dn_v",
    ),
    [
        pytest.param(
            2, 2048, 256, 256, 1, torch.bfloat16, 4096, 512, 64, 64, id="bm2-h2048-i256-bf16"
        ),
        pytest.param(
            4, 2048, 512, 256, 1, torch.bfloat16, 8192, 512, 64, 64, id="bm4-h2048-i512-bf16"
        ),
        pytest.param(
            6, 2048, 512, 256, 1, torch.bfloat16, 16384, 1024, 64, 64, id="bm8-h2048-i512-bf16"
        ),
        pytest.param(
            4, 1024, 768, 256, 1, torch.float16, 4096, 512, 64, 64, id="bm4-h1024-i768-fp16"
        ),
        pytest.param(
            8, 1024, 768, 256, 1, torch.float16, 8192, 1024, 64, 88, id="bm8-h1024-i768-fp16"
        ),
        pytest.param(
            4, 3072, 1024, 256, 1, torch.float32, 16384, 4096, 64, 64, id="bm4-h3072-i1024-fp32"
        ),
        pytest.param(
            8, 3072, 1024, 256, 1, torch.float32, 16384, 8192, 72, 64, id="bm8-h3072-i1024-fp32"
        ),
        pytest.param(
            2, 4096, 512, 256, 1, torch.bfloat16, 8192, 512, 96, 64, id="bm2-h4096-i512-bf16"
        ),
        pytest.param(
            8, 4096, 512, 256, 1, torch.bfloat16, 16384, 1024, 72, 64, id="bm8-h4096-i512-bf16"
        ),
        pytest.param(
            4, 512, 256, 256, 1, torch.float16, 512, 512, 64, 64, id="bm4-h512-i256-short"
        ),
        pytest.param(
            4, 1280, 512, 256, 1, torch.float16, 8192, 512, 64, 64, id="bm4-h1280-nonpow2"
        ),
        pytest.param(
            8, 2560, 512, 256, 1, torch.bfloat16, 16384, 1024, 64, 64, id="bm8-h2560-nonpow2"
        ),
        pytest.param(4, 5120, 512, 256, 1, torch.bfloat16, 0, 512, 64, 64, id="bm4-h5120-general"),
        pytest.param(8, 1280, 512, 256, 2, torch.bfloat16, 4, 0, 64, 64, id="bm8-h1280-sk2"),
        pytest.param(8, 512, 256, 128, 1, torch.bfloat16, 0, 0, 64, 64, id="bm8-bs128-general"),
        pytest.param(4, 512, 256, 64, 1, torch.float32, 0, 0, 64, 64, id="bm4-bs64-fp32"),
    ],
)
def test_offline_rdna4_trellis_batched_multiwarp_zero_spills(
    rows: int,
    hidden: int,
    inter: int,
    bs: int,
    split_k: int,
    dtype: torch.dtype,
    exp_up_sh: int,
    exp_dn_sh: int,
    max_up_v: int,
    max_dn_v: int,
) -> None:
    """Verify RDNA4 batched multi-warp 0-spill gfx1201 builds, exact LDS, and VGPR caps."""
    compiled = compile_moe_kernels(
        hip_target("gfx1201"),
        weight_format="convrot_trellis",
        logical_dtype=dtype,
        rows=rows,
        top_k=9,
        num_slots=64,
        hidden_size=hidden,
        intermediate_size=inter,
        group_size=64,
        split_k=split_k,
        block_size=bs,
        compiler=only_compile_fns({"moe_trellis_int8_batched_amd_kernel"}),
    )
    up_k = compiled["trellis_int8_gemv_up"]
    dn_k = compiled["trellis_int8_gemv_down"]
    assert up_k.metadata.name == "moe_trellis_int8_batched_amd_kernel"
    assert dn_k.metadata.name == "moe_trellis_int8_batched_amd_kernel"
    assert up_k.metadata.shared == exp_up_sh
    assert dn_k.metadata.shared == exp_dn_sh
    for k_obj, vgpr_cap in ((up_k, max_up_v), (dn_k, max_dn_v)):
        amdgcn = assert_amdgcn_clean(
            k_obj,
            max_sgpr_spills=0,
            check_global_scratch=True,
            context=f"gfx1201 {k_obj.metadata.name}",
        )
        vgpr_m = re.search(r"\.vgpr_count:\s*(\d+)", amdgcn)
        assert vgpr_m is not None
        assert int(vgpr_m.group(1)) <= vgpr_cap, (
            f"gfx1201 {k_obj.metadata.name} vgpr={vgpr_m.group(1)} > {vgpr_cap}"
        )
    _assert_amd_trellis_compiled_kernels(compiled, "gfx1201")


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("split_k", [1, 2])
def test_offline_rdna4_trellis_batched_1w_fallback_zero_spills(split_k: int) -> None:
    """Verify 1w fallback (bs=32) at block_m=8 compiles with 0 VGPR/SGPR spills."""
    compiled_1w = compile_moe_kernels(
        hip_target("gfx1201"),
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=8,
        top_k=9,
        num_slots=64,
        hidden_size=256,
        intermediate_size=128,
        group_size=64,
        split_k=split_k,
        block_size=32,
        compiler=only_compile_fns({"moe_trellis_int8_dot4_gemv_amd_kernel"}),
    )
    for key in ("trellis_int8_gemv_up", "trellis_int8_gemv_down"):
        k_obj = compiled_1w[key]
        assert k_obj.metadata.name == "moe_trellis_int8_dot4_gemv_amd_kernel"
        assert_amdgcn_clean(
            k_obj,
            max_sgpr_spills=0,
            check_global_scratch=True,
            context=f"gfx1201 1w bm8 sk={split_k} {key}",
        )


def _compile_moe_and_assert_clean(
    target: GPUTarget,
    *,
    check_int8_mma: bool = False,
    max_sgpr_spills: int | None = None,
    only_fns: Collection[str] | None = None,
    **kwargs: Any,
) -> dict[str, triton.compiler.CompiledKernel]:
    if target.backend == "cuda":
        return _compile_nvidia_and_assert_clean(
            target, check_int8_mma=check_int8_mma, only_fns=only_fns, **kwargs
        )
    base_compiler = kwargs.pop("compiler", None)
    active_compiler = (
        base_compiler if only_fns is None else only_compile_fns(only_fns, base_compiler)
    )
    compiled = (
        compile_moe_kernels(target, **kwargs)
        if active_compiler is None
        else compile_moe_kernels(target, compiler=active_compiler, **kwargs)
    )
    assert compiled
    compiled_real = 0
    for name, kernel in compiled.items():
        if isinstance(kernel, SkippedKernel):
            continue
        compiled_real += 1
        _assert_clean_amd_compile(
            kernel,
            str(target.arch),
            check_vgpr_spills=not name.startswith("int8_grouped"),
            max_sgpr_spills=max_sgpr_spills if name.startswith("trellis_") else None,
        )
    assert compiled_real > 0, f"only_fns={only_fns!r} matched no kernels in {sorted(compiled)}"
    return compiled


@pytest.mark.parametrize(
    ("target", "weight_format", "rows", "top_k", "hidden_size"),
    [
        pytest.param(cuda_target(86), "convrot_int8", 1, 4, 512, id="sm86-int8-m1"),
        pytest.param(cuda_target(86), "convrot_trellis", 1, 8, 2048, id="sm86-trellis-m1"),
        pytest.param(cuda_target(86), "convrot_trellis", 64, 4, 512, id="sm86-trellis-prefill"),
        pytest.param(cuda_target(121), "convrot_trellis", 1, 8, 2048, id="sm121-trellis-m1"),
        pytest.param(cuda_target(121), "convrot_trellis", 64, 4, 512, id="sm121-trellis-prefill"),
        pytest.param(cuda_target(121), "unquantized", 32, 4, 512, id="sm121-unquantized-m32"),
        pytest.param(
            hip_target("gfx1200"),
            "convrot_int8",
            1,
            4,
            512,
            marks=REQUIRES_LINUX_HIP,
            id="gfx1200-int8-m1",
        ),
        pytest.param(
            hip_target("gfx1200"),
            "convrot_trellis",
            1,
            8,
            2048,
            marks=REQUIRES_LINUX_HIP,
            id="gfx1200-trellis-m1",
        ),
        pytest.param(
            hip_target("gfx1200"),
            "convrot_trellis",
            64,
            4,
            512,
            marks=REQUIRES_LINUX_HIP,
            id="gfx1200-trellis-prefill",
        ),
    ],
)
def test_offline_secondary_isa_smoke_canaries(
    target: GPUTarget,
    weight_format: Literal["convrot_int8", "convrot_trellis", "unquantized"],
    rows: int,
    top_k: int,
    hidden_size: int,
) -> None:
    """Smoke-check identical/alias ISAs (sm86, sm121, gfx1200) across all MoE formats."""
    compiled = _compile_moe_and_assert_clean(
        target,
        check_int8_mma=(weight_format != "unquantized"),
        max_sgpr_spills=0 if weight_format == "convrot_trellis" else None,
        weight_format=weight_format,
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=top_k,
        num_slots=16,
        hidden_size=hidden_size,
        intermediate_size=512,
        group_size=0 if weight_format == "unquantized" else 64,
        block_size=256,
    )
    if weight_format == "convrot_trellis" and target.backend == "hip":
        if rows == 1:
            assert (
                compiled["trellis_int8_gemv_up_swiglu"].metadata.name
                == "moe_trellis_int8_dot4_up_lds_amd_kernel"
            )
            assert (
                compiled["trellis_int8_gemv_down_fused"].metadata.name
                == "moe_trellis_int8_dot4_down_fused_coop_amd_kernel"
            )
        else:
            assert _TRELLIS_GLUON_KEYS.issubset(compiled)
    elif weight_format == "convrot_trellis" and rows == 64:
        assert _TRELLIS_GLUON_KEYS.issubset(compiled)


_UNIFORM_ROW_OFFSET_CASES = [
    (1, 4, 16, 1024, 512, 256),
    (4, 2, 16, 1024, 512, 256),
    (64, 4, 8, 1024, 512, 256),
    (1, 2, 16, 512, 256, 128),
]


@pytest.mark.parametrize(
    ("target", "rows", "top_k", "num_slots", "hidden_size", "intermediate_size", "block_size"),
    [
        *arch_covering_params(
            _UNIFORM_ROW_OFFSET_CASES,
            primary=_NVIDIA_PRIMARY,
            id_fn=lambda t, c: f"sm{t.arch}-m{c[0]}-bs{c[5]}",
        ),
        pytest.param(
            cuda_target(80),
            *_UNIFORM_ROW_OFFSET_CASES[0],
            id="sm80-m1-bs256",
        ),
        pytest.param(
            cuda_target(80),
            *_UNIFORM_ROW_OFFSET_CASES[2],
            id="sm80-m64-bs256",
        ),
        *(
            pytest.param(
                hip_target("gfx1201"),
                *case,
                marks=REQUIRES_LINUX_HIP,
                id=f"gfx1201-m{case[0]}-bs{case[5]}",
            )
            for case in _UNIFORM_ROW_OFFSET_CASES
        ),
    ],
)
def test_offline_trellis_moe_uniform_has_row_offsets_false_zero_spills(
    target: GPUTarget,
    rows: int,
    top_k: int,
    num_slots: int,
    hidden_size: int,
    intermediate_size: int,
    block_size: int,
) -> None:
    """Verify native 3-D uniform Trellis MoE (has_row_offsets=False) compiles spill-free."""
    _compile_moe_and_assert_clean(
        target,
        only_fns=_TRELLIS_KERNEL_FNS,
        max_sgpr_spills=0,
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=top_k,
        num_slots=num_slots,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        group_size=64,
        block_size=block_size,
        has_row_offsets=False,
    )


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize(
    ("arch", "rows", "top_k", "has_slot_map", "accumulate", "expected_down"),
    [
        pytest.param(
            "gfx1201",
            1,
            8,
            True,
            True,
            "moe_trellis_int8_dot4_down_fused_coop_amd_kernel",
            id="gfx1201-m1-coop-map-acc",
        ),
        pytest.param(
            "gfx1201",
            8,
            8,
            False,
            False,
            "moe_trellis_int8_batched_amd_kernel",
            id="gfx1201-m8-batched-short",
        ),
    ],
)
def test_offline_rdna4_trellis_moe_uniform_zero_spills_and_occupancy(
    arch: str,
    rows: int,
    top_k: int,
    has_slot_map: bool,
    accumulate: bool,
    expected_down: str,
) -> None:
    """Guard RDNA4 native uniform MoE against SGPR spills and VGPR occupancy cliffs."""
    compiled = compile_moe_kernels(
        hip_target(arch),
        weight_format="convrot_trellis",
        logical_dtype=torch.bfloat16,
        rows=rows,
        top_k=top_k,
        num_slots=64,
        hidden_size=2048,
        intermediate_size=512,
        group_size=64,
        block_size=256,
        has_slot_map=has_slot_map,
        accumulate=accumulate,
        has_row_offsets=False,
        compiler=only_compile_fns(
            {
                "moe_trellis_int8_dot4_up_lds_amd_kernel",
                "moe_trellis_int8_dot4_down_fused_coop_amd_kernel",
                "moe_trellis_int8_batched_amd_kernel",
            }
        ),
    )
    down_key = (
        "trellis_int8_gemv_down_fused"
        if "down_fused" in expected_down
        else "trellis_int8_gemv_down"
    )
    assert compiled[down_key].metadata.name == expected_down
    for key in ("trellis_int8_gemv_up", "trellis_int8_gemv_up_swiglu", down_key):
        if key not in compiled:
            continue
        k_obj = compiled[key]
        amdgcn = _assert_clean_amd_compile(k_obj, arch, max_sgpr_spills=0)
        vgpr_m = re.search(r"\.vgpr_count:\s*(\d+)", amdgcn)
        assert vgpr_m is not None
        assert int(vgpr_m.group(1)) <= 64, (
            f"{arch} {k_obj.metadata.name} uniform vgpr={vgpr_m.group(1)} > 64"
        )


_RELU2_SOFTCAP_CASES: list[tuple[Literal["relu2", "gelu_tanh"], float | None]] = [
    ("relu2", None),
    ("relu2", 16.0),
    ("gelu_tanh", 16.0),
]


@pytest.mark.parametrize(
    ("target", "activation_fn", "input_softcap"),
    [
        *arch_covering_params(
            _RELU2_SOFTCAP_CASES,
            primary=_NVIDIA_PRIMARY,
            id_fn=lambda t, c: f"sm{t.arch}-{c[0]}-sc{c[1]}",
        ),
        pytest.param(cuda_target(80), "relu2", 16.0, id="sm80-relu2-sc16.0"),
        *(
            pytest.param(
                hip_target("gfx1201"),
                *case,
                marks=REQUIRES_LINUX_HIP,
                id=f"gfx1201-{case[0]}-sc{case[1]}",
            )
            for case in _RELU2_SOFTCAP_CASES
        ),
    ],
)
def test_offline_moe_relu2_and_input_softcap_zero_spills_and_cache_reuse(
    target: GPUTarget,
    activation_fn: Literal["relu2", "gelu_tanh"],
    input_softcap: float | None,
) -> None:
    """Verify relu2 + input_softcap compile spill-free across targets and reuse hashes."""
    if target.arch in (120, "gfx1201"):
        if activation_fn == "relu2" and input_softcap is not None:
            format_rows: tuple[
                tuple[Literal["unquantized", "convrot_int8", "convrot_trellis"], int], ...
            ] = (
                ("unquantized", 1),
                ("unquantized", 64),
                ("convrot_int8", 1),
                ("convrot_int8", 64),
                ("convrot_trellis", 1),
                ("convrot_trellis", 64),
            )
        elif activation_fn == "relu2":
            format_rows = (
                ("unquantized", 1),
                ("convrot_int8", 1),
                ("convrot_trellis", 1),
            )
        else:
            format_rows = (
                ("unquantized", 64),
                ("convrot_int8", 1),
                ("convrot_trellis", 64),
            )
    else:
        format_rows = (
            ("unquantized", 1),
            ("convrot_int8", 64),
            ("convrot_trellis", 1),
        )

    for weight_format, rows in format_rows:
        compiled = _compile_moe_and_assert_clean(
            target,
            only_fns=_ACTIVATE_KERNEL_FNS,
            weight_format=weight_format,
            logical_dtype=torch.bfloat16,
            rows=rows,
            top_k=4,
            num_slots=8,
            hidden_size=512,
            intermediate_size=512,
            group_size=0 if weight_format == "unquantized" else 64,
            activation_fn=activation_fn,
            input_softcap=input_softcap,
        )
        if target.backend == "hip":
            for kernel in compiled.values():
                if isinstance(kernel, SkippedKernel):
                    continue
                if input_softcap is None:
                    assert "ocml_tanh" not in kernel.asm.get("llir", "")
                else:
                    assert "s_swappc" not in kernel.asm.get("amdgcn", "")

        # Distinct input_softcap values must reuse the exact compiled kernel hashes.
        if input_softcap is not None and rows == 1 and str(target.arch) in ("120", "gfx1201"):
            compiled_other = compile_moe_kernels(
                target,
                weight_format=weight_format,
                logical_dtype=torch.bfloat16,
                rows=rows,
                top_k=4,
                num_slots=8,
                hidden_size=512,
                intermediate_size=512,
                group_size=0 if weight_format == "unquantized" else 64,
                activation_fn=activation_fn,
                input_softcap=30.0,
                compiler=only_compile_fns(_ACTIVATE_KERNEL_FNS),
            )
            assert {k: v.hash for k, v in compiled.items()} == {
                k: v.hash for k, v in compiled_other.items()
            }
