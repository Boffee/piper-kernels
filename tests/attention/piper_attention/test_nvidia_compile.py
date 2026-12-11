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
from piper_kernels.attention._piper import (
    _compile,
    _quantization,
)
from piper_kernels.attention._piper._nvidia.gluon_async_copy import _dense_piper_attention_kernel
from piper_kernels.attention._piper._nvidia.policy import select_execution_plan
from piper_kernels.attention._trellis_kv import _pool as _trellis_pool
from piper_kernels.attention._trellis_kv import triton as _trellis_triton
from piper_kernels.attention._trellis_kv._nvidia import backend as _trellis_nvidia_backend
from piper_kernels.attention._trellis_kv._nvidia import kernels as _trellis_nvidia_kernels
from piper_kernels.attention._trellis_kv._nvidia import tuning as _trellis_nvidia_tuning

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="offline compiler coverage on Linux"
)


def _compile_nvidia_gluon_dense(
    monkeypatch: pytest.MonkeyPatch,
    architecture: int,
    head_dim: int,
    window_mode: str,
    store_lse: bool,
    full_launch: bool,
    quantized_query: bool,
    *,
    has_sink: bool = False,
    aligned_output: bool | None = None,
) -> str:
    causal = window_mode != "none"
    plan = select_execution_plan(
        AcceleratorTarget("cuda", f"sm{architecture}"),
        head_dim=head_dim,
        is_causal=causal,
        quantized_query=quantized_query,
        window_mode=window_mode,
    )
    constants = {
        "query_heads_per_kv_head": 3,
        "head_dim": head_dim,
        "window_mode": window_mode,
        "store_lse": store_lse,
        "has_sink": has_sink,
        "block_q": plan.block_m,
        "quantize_query": plan.fuse_query_quantization,
        "full_query": full_launch,
        "aligned_output": full_launch if aligned_output is None else aligned_output,
    }
    if plan.fuse_query_quantization:
        constants["query_scale_ptr"] = None
    if not store_lse:
        constants["lse_ptr"] = None
    if not has_sink:
        constants["sinks_ptr"] = None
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
    signature["sinks_ptr"] = "*fp32" if has_sink else "constexpr"
    if has_sink:
        signature.update(stride_s="i64")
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
    options = {"num_warps": 4, "num_stages": 1}
    if plan.max_registers is not None:
        options["maxnreg"] = plan.max_registers
    # Install only the compiler-stage rewrite; no device/driver probe is needed.
    monkeypatch.setattr(
        triton.knobs.runtime, "add_stages_inspection_hook", _MixedInt8StageHook(None)
    )
    compiled = triton.compile(
        GluonASTSource(_dense_piper_attention_kernel, signature, constexprs=constants, attrs=attrs),
        target=GPUTarget("cuda", architecture, 32),
        options=options,
    )
    assert compiled.asm["cubin"]
    ptx = compiled.asm["ptx"]
    assert ".s32.s8.s8.s32" in ptx
    assert ".s32.u8.s8.s32" in ptx
    assert "piper_attention_u8s8_dot_marker" not in ptx
    assert stack_frame_bytes(compiled.asm["cubin"]) <= ATTENTION_STACK_BUDGET_BYTES
    return ptx


@pytest.mark.parametrize("architecture", [80, 86, 89, 120])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(
    ("window_mode", "store_lse"),
    [("none", False), ("causal", False), ("windowed", True)],
)
@pytest.mark.parametrize("full_launch", [False, True])
@pytest.mark.parametrize("quantized_query", [False, True])
def test_nvidia_gluon_kernel_retains_signed_and_mixed_mma(
    monkeypatch, architecture, head_dim, window_mode, store_lse, full_launch, quantized_query
):
    if architecture in (80, 86) and (not full_launch or quantized_query):
        return
    _compile_nvidia_gluon_dense(
        monkeypatch, architecture, head_dim, window_mode, store_lse, full_launch, quantized_query
    )


@pytest.mark.parametrize("architecture", [89, 120])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_nvidia_aligned_strided_output_emits_vectorized_stores(monkeypatch, architecture, head_dim):
    ptx = _compile_nvidia_gluon_dense(
        monkeypatch,
        architecture,
        head_dim,
        "none",
        store_lse=False,
        full_launch=False,
        quantized_query=False,
        aligned_output=True,
    )
    assert "st.global.b32" in ptx
    assert "st.global.b16" not in ptx


@pytest.mark.parametrize("architecture", [89, 120])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("window_mode", ["none", "causal"])
def test_nvidia_dense_store_lse_non_windowed_compile(
    monkeypatch, architecture, head_dim, window_mode
):
    _compile_nvidia_gluon_dense(
        monkeypatch,
        architecture,
        head_dim,
        window_mode,
        store_lse=True,
        full_launch=True,
        quantized_query=False,
    )


@pytest.mark.parametrize("architecture", [89, 120])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("window_mode", ["none", "causal", "windowed"])
@pytest.mark.parametrize("store_lse", [False, True])
def test_nvidia_dense_sinks_compile(monkeypatch, architecture, head_dim, window_mode, store_lse):
    _compile_nvidia_gluon_dense(
        monkeypatch,
        architecture,
        head_dim,
        window_mode,
        store_lse=store_lse,
        full_launch=True,
        quantized_query=False,
        has_sink=True,
    )


@pytest.mark.parametrize("architecture", [89, 120])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_nvidia_value_preparation_accepts_runtime_head_count(architecture, head_dim):
    constants = {
        "head_dim": head_dim,
    }
    kernel = _quantization._quantize_value_k1024_kernel
    signature = {name: "i32" for name in kernel.arg_names if name not in constants}
    signature.update(
        value_ptr="*fp16",
        output_ptr="*i8",
        scale_multiplier_ptr="*fp32",
        value_mean_ptr="*fp32",
    )
    compiled = triton.compile(
        ASTSource(kernel, signature, constexprs=constants),
        target=GPUTarget("cuda", architecture, 32),
        options={"num_warps": 4},
    )
    assert compiled.asm["cubin"]


_MERGE_COMPILE_TARGETS = (
    GPUTarget("cuda", 80, 32),
    GPUTarget("cuda", 86, 32),
    GPUTarget("cuda", 89, 32),
    GPUTarget("cuda", 120, 32),
    GPUTarget("cuda", 121, 32),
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


@pytest.mark.parametrize("target", _MERGE_COMPILE_TARGETS, ids=lambda t: f"{t.backend}-{t.arch}")
@pytest.mark.parametrize("num_waves", [1, 2, 8])
@pytest.mark.parametrize("is_contiguous", [True, False])
@pytest.mark.parametrize("has_sink", [False, True])
def test_merge_attention_lse_9_target_compile_zero_spills(
    target: GPUTarget,
    num_waves: int,
    is_contiguous: bool,
    has_sink: bool,
) -> None:
    _assert_zero_spill_kernels(
        target,
        1,
        lambda compile_fn: (
            _compile.compile_merge_attention_lse_kernel(
                target,
                dtype=torch.bfloat16,
                head_dim=128 if is_contiguous else 96,
                num_waves=num_waves,
                is_contiguous=is_contiguous,
                has_sink=has_sink,
                compile_fn=compile_fn,
            ),
        ),
        check_sgpr_spills=not (target.backend == "hip" and not is_contiguous and num_waves == 8),
    )


_TRELLIS_KV_NVIDIA_ARCHS = (80, 89, 120)

_TRELLIS_KV_DECODE_SIG: dict[str, str] = {
    "q_int8_ptr": "*i8",
    "q_scale_ptr": "*fp32",
    "k_bs_ptr": "*u32",
    "k_scale_ptr": "*fp32",
    "v_bs_ptr": "*u32",
    "v_scale_ptr": "*fp32",
    "page_table_ptr": "*i32",
    "num_pages_ptr": "*i32",
    "blk_table_ptr": "*i32",
    "num_blocks_ptr": "*i32",
    "tail_len_ptr": "*i32",
    "q_offsets_ptr": "*i32",
    "union_mask_ptr": "*i32",
    "union_cnt_ptr": "*i32",
    "out_rot_ptr": "*fp32",
    "lse_ptr": "*fp32",
    "k_bs_s0": "i64",
    "k_sc_s0": "i64",
    "v_bs_s0": "i64",
    "v_sc_s0": "i64",
    "pt_sb": "i64",
    "pt_sp": "i64",
    "bt_s0": "i64",
    "bt_s1": "i64",
    "bt_sq": "i64",
    "nb_sb": "i64",
    "nb_sh": "i64",
    "nb_sq": "i64",
    "seq_q": "i32",
    "M_pad": "i32",
    "num_pool_pages": "i32",
    "max_pages": "i32",
    "max_blocks": "i32",
    "tail_cap": "i32",
    "window_left": "i64",
    "window_right": "i64",
    "q_offset_scalar": "i64",
    "split_k": "i32",
    "H_eff": "i32",
    "n_union_groups": "i32",
}


def _compile_trellis_encoder_nvidia(
    architecture: int,
    *,
    head_dim: int,
    bpw: int,
    page_tokens: int,
    enc: _trellis_nvidia_tuning.NvidiaEncoderConfig,
    fuse_kv: bool,
):
    target = GPUTarget("cuda", architecture, 32)
    cap = 1 << (11 - bpw)
    use_smem_bp = enc.smem_bp
    pairs_per_group = enc.pairs
    groups_per_cta = enc.grps
    signature = {
        "w_pairs_ptr": "*u32" if pairs_per_group == 1 else "*u64",
        "q0_h2_ptr": "*u32",
        "bp_u32_ptr": "*u32",
        "x_rot_t_ptr": "*u32" if (use_smem_bp and pairs_per_group == 1) else "*fp16",
        "x_rms_ptr": "*fp32",
        "page_ids_ptr": "*i32",
        "k_bs_ptr": "*u32",
        "k_sc_ptr": "*fp32",
        "v_bs_ptr": "*u32",
        "v_sc_ptr": "*fp32",
        "k_bs_s0": "i64",
        "k_sc_s0": "i64",
        "v_bs_s0": "i64",
        "v_sc_s0": "i64",
        "w_side_stride": "i64",
        "x_rot_side_stride": "i64",
        "x_rms_side_stride": "i64",
        "num_grps_per_side": "i64",
        "total_tokens": "i64",
        "grid_slots": "i64",
        "num_pool_pages": "i32",
        "kv_heads": "i32",
    }
    attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(10)}
    constants = {
        "PAGE_TOK": page_tokens,
        "T": head_dim,
        "L": 11,
        "K": bpw,
        "CAP": cap,
        "NA": 1 << bpw,
        "SPAN": _trellis_pool.TRELLIS_KV_CIRCULAR_OVERLAP_SPANS[bpw],
        "WPB": (bpw * head_dim) // 32,
        "INV_SCALE": 256.0 / (147.800537109375 * 63),
        "IS_VALUE": True,
        "GROUPS_PER_CTA": groups_per_cta,
        "GRP_THREADS": enc.thr,
        "STATES_PER_TH": enc.st,
        "DOUBLE_BUF": enc.dbuf,
        "PAIRS_PER_GRP": pairs_per_group,
        "USE_SMEM_BP": use_smem_bp,
        "FUSE_KV": fuse_kv,
    }
    return compile_with_spill_stores(
        GluonASTSource(
            _trellis_nvidia_kernels.v1_viterbi_encode_paged_nvidia_kernel,
            signature,
            constexprs=constants,
            attrs=attrs,
        ),
        target=target,
        options={"num_warps": (groups_per_cta * enc.thr) // 32},
    )


@pytest.mark.parametrize("architecture", _TRELLIS_KV_NVIDIA_ARCHS)
@pytest.mark.parametrize(
    ("head_dim", "bpw", "page_tokens"),
    [
        (128, 2, 64),
        (128, 3, 64),
        (128, 4, 64),
        (128, 5, 64),
        (128, 6, 64),
        (256, 2, 64),
        (256, 4, 64),
        (256, 6, 64),
        (128, 4, 4),
        (256, 4, 4),
    ],
)
def test_trellis_kv_nvidia_viterbi_encoder_zero_spills(
    architecture: int,
    head_dim: int,
    bpw: int,
    page_tokens: int,
) -> None:
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(
        AcceleratorTarget("cuda", f"sm{architecture}")
    )
    assert arch is not None
    encoder_stage = arch.encoder
    enc = _trellis_nvidia_tuning.match_throughput_encoder(encoder_stage, bpw=bpw)
    compiled, spills = _compile_trellis_encoder_nvidia(
        architecture,
        head_dim=head_dim,
        bpw=bpw,
        page_tokens=page_tokens,
        enc=enc,
        fuse_kv=True,
    )
    assert compiled.asm["cubin"]
    assert spills == 0
    assert "fma.rn.f16x2" in compiled.asm["ptx"]
    assert "set.lt.u32.f16x2" in compiled.asm["ptx"]
    assert "redux.sync.min.u32" in compiled.asm["ptx"]
    assert "dp4a.s32.u32" in compiled.asm["ptx"]
    expected_stg = "st.global.v2.u32" if bpw in (2, 6) else "st.global.v4.u32"
    assert expected_stg in compiled.asm["ptx"]


@pytest.mark.parametrize("architecture", _TRELLIS_KV_NVIDIA_ARCHS)
@pytest.mark.parametrize(
    ("head_dim", "bpw", "page_tokens", "total_pairs", "fuse_kv"),
    [
        pytest.param(256, 2, 64, 128, True, id="smem_d256_k2"),
        pytest.param(256, 3, 64, 128, True, id="smem_d256_k3"),
        pytest.param(256, 4, 64, 128, True, id="smem_d256_k4_fused"),
        pytest.param(256, 4, 4, 64, False, id="smem_d256_k4_pt4_single"),
        pytest.param(256, 5, 64, 128, True, id="smem_d256_k5"),
        pytest.param(256, 6, 64, 128, True, id="smem_d256_k6"),
        pytest.param(128, 4, 64, 256, True, id="smem_d128_k4"),
        pytest.param(256, 2, 64, 512, True, id="l2_1p_d256_k2"),
        pytest.param(256, 3, 64, 1024, True, id="l2_1p_d256_k3"),
        pytest.param(256, 4, 64, 512, True, id="l2_1p_g1_d256_k4"),
        pytest.param(256, 4, 64, 4096, True, id="l2_1p_g4_d256_k4"),
        pytest.param(256, 5, 64, 1024, True, id="l2_1p_small_d256_k5"),
        pytest.param(256, 5, 64, 4096, True, id="l2_1p_g4_d256_k5"),
        pytest.param(256, 6, 64, 1024, True, id="l2_1p_g1_d256_k6"),
    ],
)
def test_trellis_kv_nvidia_viterbi_small_n_tiers_zero_spills(
    architecture: int,
    head_dim: int,
    bpw: int,
    page_tokens: int,
    total_pairs: int,
    fuse_kv: bool,
) -> None:
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(
        AcceleratorTarget("cuda", f"sm{architecture}")
    )
    assert arch is not None
    encoder_stage = arch.encoder
    enc = _trellis_nvidia_tuning.match_encoder_rule(
        encoder_stage,
        bpw=bpw,
        head_dim=head_dim,
        total_pairs=total_pairs,
        num_sms=170,
    )
    expected_pairs = 4 if (architecture in (89, 120) and bpw == 5 and total_pairs == 4096) else 1
    assert enc.pairs == expected_pairs
    compiled, spills = _compile_trellis_encoder_nvidia(
        architecture,
        head_dim=head_dim,
        bpw=bpw,
        page_tokens=page_tokens,
        enc=enc,
        fuse_kv=fuse_kv,
    )
    assert compiled.asm["cubin"]
    assert spills == 0
    assert "fma.rn.f16x2" in compiled.asm["ptx"]
    assert "set.lt.u32.f16x2" in compiled.asm["ptx"]
    assert "redux.sync.min.u32" in compiled.asm["ptx"]
    assert "dp4a.s32.u32" in compiled.asm["ptx"]
    if enc.smem_bp:
        assert "ld.shared.b16" in compiled.asm["ptx"]


def _select_trellis_decode_kernel(frozen: _trellis_nvidia_tuning.NvidiaFrozenConfig):
    if isinstance(frozen, _trellis_nvidia_tuning.NvidiaDecodeM0Config):
        return _trellis_nvidia_kernels.trellis_decode_m0_nvidia_kernel
    if isinstance(frozen, _trellis_nvidia_tuning.NvidiaPrefillM1WSConfig):
        return _trellis_nvidia_kernels.trellis_prefill_m1_ws_sm12x_nvidia_kernel
    return _trellis_nvidia_kernels.trellis_prefill_m1_nvidia_kernel


@pytest.mark.parametrize("architecture", _TRELLIS_KV_NVIDIA_ARCHS)
@pytest.mark.parametrize(
    ("head_dim", "m_real", "k_bpw", "v_bpw", "sparse", "per_query", "windowed", "page_tokens"),
    [
        pytest.param(128, 8, 4, 4, False, False, False, 64, id="m0_d128_k4_dense"),
        pytest.param(128, 8, 4, 4, True, False, False, 4, id="m0_d128_k4_pt4_sparse"),
        pytest.param(128, 8, 5, 5, False, False, True, 64, id="m0_d128_k5_win"),
        pytest.param(128, 8, 6, 6, False, False, False, 64, id="m0_d128_k6_dense"),
        pytest.param(128, 8, 6, 6, False, False, True, 64, id="m0_d128_k6_win"),
        pytest.param(128, 12, 6, 6, False, False, True, 64, id="m0_d128_m12_k6_win"),
        pytest.param(128, 8, 2, 2, True, False, False, 64, id="m0_d128_k2_sparse"),
        pytest.param(128, 32, 4, 4, False, False, False, 64, id="m1_d128_bm64_k4"),
        pytest.param(128, 64, 5, 5, False, False, True, 64, id="m1_d128_bm64_k5_win"),
        pytest.param(128, 64, 6, 6, False, False, True, 64, id="m1_d128_bm64_k6_win"),
        pytest.param(128, 128, 4, 4, False, False, True, 64, id="m1_d128_bm128_k4_win"),
        pytest.param(128, 128, 5, 3, False, False, True, 64, id="m1_d128_bm128_k5v3_win"),
        pytest.param(128, 128, 6, 6, False, False, False, 64, id="m1_d128_bm128_k6"),
        pytest.param(256, 8, 5, 5, False, False, True, 64, id="m0_d256_k5_win"),
        pytest.param(256, 8, 6, 6, False, False, True, 64, id="m0_d256_k6_win"),
        pytest.param(256, 8, 4, 4, True, True, True, 64, id="m0_d256_k4_spq_win"),
        pytest.param(256, 8, 4, 4, True, False, False, 4, id="m0_d256_k4_pt4_sparse"),
        pytest.param(256, 12, 6, 6, True, True, True, 64, id="m0_d256_k6_spq_win"),
        pytest.param(256, 32, 4, 4, True, True, True, 64, id="m1_d256_k4_spq_win"),
        pytest.param(256, 64, 3, 3, False, False, True, 64, id="m1_d256_bm64_k3_win"),
        pytest.param(256, 64, 5, 5, False, False, True, 64, id="m1_d256_bm64_k5_win"),
        pytest.param(256, 64, 6, 6, False, False, True, 64, id="m1_d256_bm64_k6_win"),
        pytest.param(256, 128, 2, 2, False, False, False, 64, id="m1_d256_bm128_k2"),
        pytest.param(256, 128, 4, 4, False, False, True, 64, id="m1_d256_bm128_k4_win"),
        pytest.param(256, 128, 4, 4, True, False, False, 4, id="m1_d256_bm128_k4_pt4_sparse"),
        pytest.param(256, 128, 5, 3, False, False, True, 64, id="m1_d256_bm128_k5v3_win"),
        pytest.param(256, 128, 6, 6, False, False, False, 64, id="m1_d256_bm128_k6"),
        pytest.param(256, 128, 6, 6, False, False, True, 64, id="m1_d256_bm128_k6_win"),
    ],
)
def test_trellis_kv_nvidia_decode_zero_spills(
    architecture: int,
    head_dim: int,
    m_real: int,
    k_bpw: int,
    v_bpw: int,
    sparse: bool,
    per_query: bool,
    windowed: bool,
    page_tokens: int,
) -> None:
    target = GPUTarget("cuda", architecture, 32)
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(
        AcceleratorTarget("cuda", f"sm{architecture}")
    )
    assert arch is not None
    frozen = _trellis_nvidia_tuning.match_rule(arch.frozen.rules, head_dim=head_dim, m=m_real)
    is_m0 = isinstance(frozen, _trellis_nvidia_tuning.NvidiaDecodeM0Config)
    constants = {
        "GQA": m_real if per_query else 4,
        "PACK_GQA": True if per_query else (m_real < 64),
        "HAS_PAGE_TABLE": page_tokens != 4,
        "IS_SPARSE_BLK4": sparse,
        "SPARSE_PER_HEAD": sparse,
        "SPARSE_PER_QUERY": per_query,
        "HAS_Q_OFFSETS": sparse and windowed,
        "HAS_WIN_LEFT": windowed,
        "HAS_WIN_RIGHT": windowed,
        "HAS_TAIL_LEN": windowed and not sparse,
        "BLOCK_M": frozen.bm,
        "NUM_WARPS": frozen.warps,
        "HEAD_DIM": head_dim,
        "PAGE_TOK": page_tokens,
        "K_BPW": k_bpw,
        "V_BPW": v_bpw,
        "HAS_UNION_MASK": False,
        "SPARSE_GROUP_Q": 1,
        "IS_FALLBACK_M0": False,
        "FALLBACK_M_PAD": 1,
        "HAS_FROZEN_PAGE_CAP": sparse,
    }
    if is_m0:
        pdl_m0 = architecture >= 100
        constants["PDL_WAIT"] = pdl_m0
        constants["PDL_LAUNCH_DEPENDENTS"] = pdl_m0
    attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(16)}
    options: dict[str, object] = {"num_warps": frozen.warps}
    if frozen.maxnreg is not None:
        options["maxnreg"] = frozen.maxnreg
    kernel = _select_trellis_decode_kernel(frozen)
    compiled, spills = compile_with_spill_stores(
        GluonASTSource(
            kernel,
            _TRELLIS_KV_DECODE_SIG,
            constexprs=constants,
            attrs=attrs,
        ),
        target=target,
        options=options,
    )
    assert compiled.asm["cubin"]
    assert spills == 0
    assert ".s32.s8.s8.s32" in compiled.asm["ptx"]
    assert ".s32.u8.s8.s32" in compiled.asm["ptx"]
    assert "ld.global.cs." in compiled.asm["ptx"]
    if is_m0:
        assert ("griddepcontrol.wait" in compiled.asm["ptx"]) == (architecture >= 100)
        assert ("griddepcontrol.launch_dependents" in compiled.asm["ptx"]) == (architecture >= 100)
    else:
        assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in compiled.asm["ptx"]
        assert "st.shared.v4.u32" in compiled.asm["ptx"]
        if isinstance(frozen, _trellis_nvidia_tuning.NvidiaPrefillM1WSConfig):
            assert "setmaxnreg." in compiled.asm["ptx"]
            assert "mbarrier.try_wait." in compiled.asm["ptx"]


_FUSED_TAIL_NVIDIA_SIG: dict[str, str] = {
    "q_ptr": "*bf16",
    "tk_ptr": "*bf16",
    "tv_ptr": "*bf16",
    "tail_len_ptr": "*i32",
    "tail_mask_ptr": "*i32",
    "q_sb": "i64",
    "q_sh": "i64",
    "q_ss": "i64",
    "tk_sb": "i64",
    "tk_sh": "i64",
    "tk_st": "i64",
    "tv_sb": "i64",
    "tv_sh": "i64",
    "tv_st": "i64",
    "tm_sb": "i64",
    "tm_sh": "i64",
    "tm_sq": "i64",
    "tail_cap": "i32",
    "sm_scale_log2": "fp32",
    "tail_left": "i64",
    "tail_right": "i64",
}

_TRELLIS_REDUCE_NVIDIA_SIG: dict[str, str] = {
    "out_rot_ptr": "*fp32",
    "lse_ptr": "*fp32",
    "tail_out_ptr": "*fp32",
    "tail_lse_ptr": "*fp32",
    "sinks_ptr": "*fp32",
    "final_out_ptr": "*bf16",
    "final_lse_ptr": "*fp32",
    "sinks_stride": "i32",
    "Hq": "i32",
    "Hkv": "i32",
    "seq_q": "i32",
    "M_pad": "i32",
    "split_k": "i32",
    "M_pad_tail": "i32",
    "tail_split_k": "i32",
    "gate_ptr": "*bf16",
    "gate_sb": "i64",
    "gate_sq": "i64",
    "gate_sh": "i64",
    "gate_sd": "i64",
    "rot_buf_ptr": "*fp32",
    "grp_amax_ptr": "*fp32",
    "done_cnt_ptr": "*i32",
    "static_scale_ptr": "*fp32",
    "scale_ptr": "*fp32",
    **_FUSED_TAIL_NVIDIA_SIG,
}


@pytest.mark.parametrize("architecture", _TRELLIS_KV_NVIDIA_ARCHS)
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_nvidia_helper_kernels_zero_spills(architecture: int, head_dim: int) -> None:
    target = GPUTarget("cuda", architecture, 32)
    acc_target = AcceleratorTarget("cuda", f"sm{architecture}")

    # Live-tail FlashAttention schedules (decode + prefill regimes).
    tail_sig = {
        "q_ptr": "*bf16",
        "tk_ptr": "*bf16",
        "tv_ptr": "*bf16",
        "tail_len_ptr": "*i32",
        "tail_out_ptr": "*fp32",
        "tail_lse_ptr": "*fp32",
        "q_sb": "i64",
        "q_sh": "i64",
        "q_ss": "i64",
        "tk_sb": "i64",
        "tk_sh": "i64",
        "tk_st": "i64",
        "tv_sb": "i64",
        "tv_sh": "i64",
        "tv_st": "i64",
        "seq_q": "i32",
        "tail_cap": "i32",
        "M_pad_tail": "i32",
        "tail_split_k": "i32",
        "H_eff": "i32",
        "sm_scale": "fp32",
        "tail_left": "i64",
        "tail_right": "i64",
        "tail_mask_ptr": "*i32",
        "tm_sb": "i64",
        "tm_sh": "i64",
        "tm_sq": "i64",
        "mask_words": "i32",
    }
    tail_attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(6)}
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(acc_target)
    assert arch is not None
    for m_real in (8, 64, 128, 256):
        tail = _trellis_nvidia_tuning.match_rule(arch.tail.rules, head_dim=head_dim, m=m_real)
        for sparse_tail, sparse_pq in (
            (False, False),
            (True, False),
            (True, True),
        ):
            compiled, spills = compile_with_spill_stores(
                ASTSource(
                    _trellis_triton._live_tail_attn_kernel,
                    tail_sig,
                    constexprs={
                        "GQA": 4,
                        "PACK_GQA": m_real < 64,
                        "HAS_LEFT": True,
                        "HAS_RIGHT": True,
                        "BLOCK_M": tail.bm,
                        "BLOCK_N": tail.bn,
                        "D": head_dim,
                        "SPARSE_TAIL": sparse_tail,
                        "SPARSE_PER_HEAD": sparse_tail,
                        "SPARSE_PER_QUERY": sparse_pq,
                    },
                    attrs=tail_attrs,
                ),
                target=target,
                options={"num_warps": tail.warps, "num_stages": tail.stages},
            )
            assert compiled.asm["cubin"]
            assert spills == 0

    pdl = architecture >= 100

    # Unified query signed-RHT + INT8 prep and sparse live-tail mask packing (with SM12x PDL).
    prep_q_sig = {
        "q_ptr": "*bf16",
        "q_int8_ptr": "*i8",
        "q_scale_ptr": "*fp32",
        "q_sb": "i64",
        "q_sh": "i64",
        "q_ss": "i64",
        "Hq": "i32",
        "Hkv": "i32",
        "seq_q": "i32",
        "M_pad": "i32",
        "sm_scale": "fp32",
        "q_prep_ctas": "i64",
        "num_pages_ptr": "*i32",
        "bt_ptr": "*i32",
        "nb_ptr": "*i32",
        "tail_mask_ptr": "*i32",
        "bt_sb": "i64",
        "bt_sh": "i64",
        "bt_sq": "i64",
        "nb_sb": "i64",
        "nb_sq": "i64",
        "max_pages": "i32",
        "max_blocks": "i32",
        "tail_mask_words": "i32",
        "done_cnt_ptr": "*i32",
        "total_tokens": "i32",
    }
    prep_q_attrs = {(idx,): [["tt.divisibility", 16]] for idx in (0, 1, 2, 12, 13, 14, 15)}
    prep_q_modes = (
        [
            (True, False, False, False, False),
            (True, False, False, False, True),
            (True, True, False, False, True),
            (True, True, True, False, False),
            (True, True, True, True, True),
            (False, True, True, True, True),
        ]
        if head_dim == 128
        else [(True, False, False, False, True), (True, True, True, True, True)]
    )
    for has_q, has_tm, spq, sph, zero_done in prep_q_modes:
        compiled_pq, spills_pq = compile_with_spill_stores(
            ASTSource(
                _trellis_triton._prep_query_int8_kernel,
                prep_q_sig,
                constexprs={
                    "GQA": 8,
                    "PACK_GQA": True,
                    "D": head_dim,
                    "PACK_PER_QUERY": False,
                    "M_PAD_PER_Q": 1,
                    "FROZEN_GROUP_Q": 1,
                    "PDL_LAUNCH_DEPENDENTS": pdl and has_q,
                    "PDL_MAX_GRID_X": 256,
                    "HAS_Q_PREP": has_q,
                    "HAS_TAIL_MASK": has_tm,
                    "SPARSE_PER_HEAD": sph,
                    "SPARSE_PER_QUERY": spq,
                    "BLKS4_PER_PAGE": 16,
                    "ZERO_DONE_CNT": zero_done,
                },
                attrs=prep_q_attrs,
            ),
            target=target,
            options={"num_warps": 1},
        )
        assert compiled_pq.asm["cubin"]
        assert spills_pq == 0
        assert ("griddepcontrol.launch_dependents" in compiled_pq.asm["ptx"]) == (pdl and has_q)

    # Parallel-S Stage-1 Split-KV reduction.
    stage1_sig = {
        "out_rot_ptr": "*fp32",
        "lse_ptr": "*fp32",
        "mid_out_ptr": "*fp32",
        "mid_lse_ptr": "*fp32",
        "Hq": "i32",
        "Hkv": "i32",
        "seq_q": "i32",
        "M_pad": "i32",
        "split_k": "i32",
        "num_chunks": "i32",
    }
    stage1_attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(4)}
    for frozen_per_query, m_pad_per_q, frozen_group_q in (
        (False, 1, 1),
        (True, 8, 1),
        (True, 64, 8),
    ):
        compiled, spills = compile_with_spill_stores(
            ASTSource(
                _trellis_triton._split_kv_reduce_stage1_kernel,
                stage1_sig,
                constexprs={
                    "GQA": 8,
                    "PACK_GQA": True,
                    "D": head_dim,
                    "CHUNK_S": 32,
                    "FROZEN_PER_QUERY": frozen_per_query,
                    "M_PAD_PER_Q": m_pad_per_q,
                    "FROZEN_GROUP_Q": frozen_group_q,
                    "PDL_LAUNCH_DEPENDENTS": pdl,
                },
                attrs=stage1_attrs,
            ),
            target=target,
            options={"num_warps": 4},
        )
        assert compiled.asm["cubin"]
        assert spills == 0
        assert ("griddepcontrol.launch_dependents" in compiled.asm["ptx"]) == pdl

    # Vectorized Split-KV reduction + inverse RHT unrotation (float output modes).
    reduce_attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(7)}
    for (
        frozen_per_query,
        m_pad_per_q,
        frozen_group_q,
        frozen_flat,
        block_s,
        nw,
        has_gate,
        fused_tail,
        has_frozen,
    ) in (
        (False, 1, 1, False, 4, 1, False, False, True),
        (False, 1, 1, True, 4, 1, True, False, True),
        (False, 1, 1, False, 4, 1, True, True, True),
        (False, 1, 1, False, 4, 1, True, True, False),
        (False, 1, 1, False, 32, 4, True, False, True),
        (False, 1, 1, False, 32, 4, True, True, True),
        (False, 1, 1, True, 8, 2, False, False, True),
        (False, 1, 1, True, 8, 2, True, True, True),
        (False, 1, 1, True, 16, 4, True, True, True),
        (True, 16, 1, False, 32, 4, False, False, True),
        (True, 64, 8, False, 32, 4, True, True, True),
    ):
        compiled, spills = compile_with_spill_stores(
            ASTSource(
                _trellis_triton._split_kv_reduce_unrotate_kernel,
                _TRELLIS_REDUCE_NVIDIA_SIG,
                constexprs={
                    "GQA": 4,
                    "PACK_GQA": True,
                    "D": head_dim,
                    "HAS_FROZEN": has_frozen,
                    "HAS_TAIL": True,
                    "HAS_SINKS": True,
                    "BLOCK_S": block_s,
                    "FROZEN_PER_QUERY": frozen_per_query,
                    "M_PAD_PER_Q": m_pad_per_q,
                    "FROZEN_GROUP_Q": frozen_group_q,
                    "FROZEN_FLAT": frozen_flat,
                    "HAS_GATE": has_gate,
                    "GATE_IS_SCALAR": False,
                    "GATE_CONTIG_D": True,
                    "CONVROT_H4_GROUPS": 0,
                    "NEEDS_STRIDE64": False,
                    "HAS_STATIC_SCALE": False,
                    "USE_LAST_CTA_QUANT": False,
                    "NUM_HEADS_PAD": 1,
                    "ACCEL_BACKEND": "cuda",
                    "RECIP_SCALE": False,
                    "PDL_WAIT": (frozen_flat or fused_tail) and pdl,
                    "PDL_LAUNCH_DEPENDENTS": False,
                    "PDL_MAX_GRID_X": 0,
                    "FUSED_TAIL": fused_tail,
                    "HAS_TAIL_LEFT": fused_tail,
                    "HAS_TAIL_RIGHT": fused_tail,
                    "SPARSE_TAIL": fused_tail,
                    "SPARSE_PER_HEAD": fused_tail,
                    "SPARSE_PER_QUERY": fused_tail,
                },
                attrs=reduce_attrs,
            ),
            target=target,
            options={"num_warps": nw},
        )
        assert compiled.asm["cubin"]
        assert spills == 0


@pytest.mark.parametrize("architecture", _TRELLIS_KV_NVIDIA_ARCHS)
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_nvidia_convrot_quantize_zero_spills(architecture: int, head_dim: int) -> None:
    """Audit zero spills and SM12x PDL PTX for ConvRot reduce and parallel quantize kernels."""
    target = GPUTarget("cuda", architecture, 32)
    pdl = architecture >= 100

    # 1. Parallel 1-CTA/head quantize kernel + zero-SMEM D=128 stride-64 H4 quantize kernel.
    quant_grp_sig = {
        "rot_buf_ptr": "*fp32",
        "grp_amax_ptr": "*fp32",
        "qdata_ptr": "*i8",
        "scale_ptr": "*fp32",
        "Hq": "i32",
    }
    for heads_pad in (16, 32):
        compiled_qg, spills_qg = compile_with_spill_stores(
            ASTSource(
                _trellis_triton._quantize_convrot_groups_kernel,
                quant_grp_sig,
                constexprs={
                    "NUM_HEADS_PAD": heads_pad,
                    "D": head_dim,
                    "ACCEL_BACKEND": "cuda",
                    "RECIP_SCALE": False,
                    "PDL_WAIT": pdl,
                    "PDL_LAUNCH_DEPENDENTS": pdl,
                    "PDL_MAX_GRID_X": 128,
                },
                attrs={(idx,): [["tt.divisibility", 16]] for idx in range(4)},
            ),
            target=target,
            options={"num_warps": 1},
        )
        assert compiled_qg.asm["cubin"]
        assert spills_qg == 0
        assert ("griddepcontrol.wait" in compiled_qg.asm["ptx"]) == pdl
        assert ("griddepcontrol.launch_dependents" in compiled_qg.asm["ptx"]) == pdl

    if head_dim == 128:
        quant_s64_sig = {
            "rot_buf_ptr": "*fp32",
            "static_scale_ptr": "*fp32",
            "qdata_ptr": "*i8",
            "scale_ptr": "*fp32",
            "num_groups": "i32",
        }
        for groups_pad, nw, static_scale in ((1, 2, False), (8, 4, False), (16, 8, True)):
            compiled_s64, spills_s64 = compile_with_spill_stores(
                ASTSource(
                    _trellis_triton._quantize_convrot_stride64_kernel,
                    quant_s64_sig,
                    constexprs={
                        "NUM_GROUPS_PAD": groups_pad,
                        "HAS_STATIC_SCALE": static_scale,
                        "ACCEL_BACKEND": "cuda",
                        "RECIP_SCALE": False,
                        "PDL_WAIT": pdl,
                        "PDL_LAUNCH_DEPENDENTS": pdl,
                        "PDL_MAX_GRID_X": 8,
                    },
                    attrs={(idx,): [["tt.divisibility", 16]] for idx in range(4)},
                ),
                target=target,
                options={"num_warps": nw},
            )
            assert compiled_s64.asm["cubin"]
            assert spills_s64 == 0
            assert ("griddepcontrol.wait" in compiled_s64.asm["ptx"]) == pdl
            assert ("griddepcontrol.launch_dependents" in compiled_s64.asm["ptx"]) == pdl

    # 2. ConvRot reduce modes on NVIDIA: static register-INT8 and parallel FP32 H4 + amax handoff.
    convrot_sig = {**_TRELLIS_REDUCE_NVIDIA_SIG, "final_out_ptr": "*i8"}
    convrot_attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(7)}
    for gs, static_scale, block_s, nw, frozen_flat, fused_tail, has_frozen in (
        (16, False, 32, 4, False, False, True),
        (64, False, 32, 4, False, True, True),
        (256, False, 32, 4, False, False, True),
        (256, False, 32, 4, False, True, True),
        (256, False, 8, 2, True, True, True),
        (256, True, 32, 4, False, True, True),
        (256, False, 4, 1, False, True, False),
    ):
        needs_stride64 = (gs == 256) and (head_dim == 128)
        pdl_wait = (frozen_flat or (has_frozen and fused_tail)) and pdl
        compiled_c, spills_c = compile_with_spill_stores(
            ASTSource(
                _trellis_triton._split_kv_reduce_unrotate_kernel,
                convrot_sig,
                constexprs={
                    "GQA": 8,
                    "PACK_GQA": True,
                    "D": head_dim,
                    "HAS_FROZEN": has_frozen,
                    "HAS_TAIL": True,
                    "HAS_SINKS": True,
                    "BLOCK_S": block_s,
                    "FROZEN_PER_QUERY": has_frozen and (not frozen_flat),
                    "M_PAD_PER_Q": 16,
                    "FROZEN_GROUP_Q": 8,
                    "FROZEN_FLAT": frozen_flat,
                    "HAS_GATE": True,
                    "GATE_IS_SCALAR": False,
                    "GATE_CONTIG_D": True,
                    "CONVROT_H4_GROUPS": min(gs, head_dim),
                    "NEEDS_STRIDE64": needs_stride64,
                    "HAS_STATIC_SCALE": static_scale,
                    "USE_LAST_CTA_QUANT": False,
                    "NUM_HEADS_PAD": 1,
                    "ACCEL_BACKEND": "cuda",
                    "RECIP_SCALE": False,
                    "PDL_WAIT": pdl_wait,
                    "PDL_LAUNCH_DEPENDENTS": pdl,
                    "PDL_MAX_GRID_X": 128,
                    "FUSED_TAIL": fused_tail,
                    "HAS_TAIL_LEFT": fused_tail,
                    "HAS_TAIL_RIGHT": fused_tail,
                    "SPARSE_TAIL": fused_tail,
                    "SPARSE_PER_HEAD": fused_tail,
                    "SPARSE_PER_QUERY": fused_tail,
                },
                attrs=convrot_attrs,
            ),
            target=target,
            options={"num_warps": nw},
        )
        assert compiled_c.asm["cubin"]
        assert spills_c == 0
        ptx = compiled_c.asm["ptx"]
        assert ("griddepcontrol.launch_dependents" in ptx) == pdl
        assert ("griddepcontrol.wait" in ptx) == pdl_wait
        assert "atom.global." not in ptx


_TRELLIS_KV_UNION_SIG: dict[str, str] = {
    "bt_ptr": "*i32",
    "nb_ptr": "*i32",
    "q_offsets_ptr": "*i32",
    "out_blk_ptr": "*i32",
    "out_mask_ptr": "*i32",
    "out_cnt_ptr": "*i32",
    "bt_sb": "i64",
    "bt_sh": "i64",
    "bt_sq": "i64",
    "nb_sb": "i64",
    "nb_sq": "i64",
    "seq_q": "i32",
    "max_blocks": "i32",
    "max_valid_blk": "i32",
    "u_cap": "i32",
    "win_left": "i64",
    "win_right": "i64",
    "q_offset_scalar": "i64",
    "num_pages_ptr": "*i32",
    "max_pages": "i32",
}


@pytest.mark.parametrize("architecture", _TRELLIS_KV_NVIDIA_ARCHS)
def test_trellis_kv_nvidia_sparse_union_and_fallback_zero_spills(architecture: int) -> None:
    """Audit zero spills for union/window builder, MODE 1 union, and MODE 0 fallback."""
    target = GPUTarget("cuda", architecture, 32)
    acc_target = AcceleratorTarget("cuda", f"sm{architecture}")
    attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(16)}

    # 1. Exact block-union + folded per-token window builder (4096 on SM80; 4096 & 8192 on SM89+).
    union_attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(6)}
    union_cases = [
        (True, 8, 4096, 16, False),
        (True, 8, 4096, 16, True),
        (False, 8, 1024, 4, True),
        (False, 32, 4096, 16, True),
    ]
    if architecture != 80:
        union_cases.extend(
            [
                (True, 16, 8192, 16, False),
                (True, 16, 8192, 16, True),
                (False, 32, 8192, 16, True),
            ]
        )
    for spq, g_q, n_pad, nw, has_win in union_cases:
        compiled_u, spills_u = compile_with_spill_stores(
            ASTSource(
                _trellis_triton._build_sparse_block_union_kernel,
                _TRELLIS_KV_UNION_SIG,
                constexprs={
                    "G_Q": g_q,
                    "N_PAD": n_pad,
                    "SPARSE_PER_HEAD": True,
                    "SPARSE_PER_QUERY": spq,
                    "H_KV": 4,
                    "HAS_Q_OFFSETS": has_win,
                    "HAS_WIN_LEFT": has_win,
                    "HAS_WIN_RIGHT": has_win,
                    "BLKS4_PER_PAGE": 16,
                    "HAS_FROZEN_PAGE_CAP": has_win,
                },
                attrs=union_attrs,
            ),
            target=target,
            options={"num_warps": nw},
        )
        assert compiled_u.asm["cubin"]
        assert spills_u == 0

    # 1b. Native SMEM lock-free hash-table union builder (32 KB & 64 KB tiers, MASK_WORDS=2 & 4).
    for hash_cap, g_q, mask_words, has_win in (
        (4096, 16, 2, False),
        (4096, 16, 2, True),
        (4096, 32, 4, True),
        (8192, 16, 2, True),
        (8192, 32, 4, False),
        (8192, 32, 4, True),
    ):
        compiled_h, spills_h = compile_with_spill_stores(
            GluonASTSource(
                _trellis_nvidia_kernels.build_sparse_union_hash_nvidia_kernel,
                _TRELLIS_KV_UNION_SIG,
                constexprs={
                    "G_Q": g_q,
                    "HASH_CAP": hash_cap,
                    "MASK_WORDS": mask_words,
                    "SPARSE_PER_HEAD": True,
                    "H_KV": 4,
                    "HAS_Q_OFFSETS": has_win,
                    "HAS_WIN_LEFT": has_win,
                    "HAS_WIN_RIGHT": has_win,
                    "NUM_WARPS": _trellis_nvidia_tuning.NVIDIA_SPARSE_UNION_HASH_WARPS,
                    "BLKS4_PER_PAGE": 16,
                    "HAS_FROZEN_PAGE_CAP": has_win,
                },
                attrs=union_attrs,
            ),
            target=target,
            options={"num_warps": _trellis_nvidia_tuning.NVIDIA_SPARSE_UNION_HASH_WARPS},
        )
        assert compiled_h.asm["cubin"]
        assert spills_h == 0
        assert "atom.relaxed.cta.shared.cas.b32" in compiled_h.asm["ptx"]
        assert "atom.relaxed.cta.shared.or.b32" in compiled_h.asm["ptx"]
        assert "shfl.sync.up.b32" in compiled_h.asm["ptx"]

    # 2. MODE 1 union (MASK_WORDS=2 & 4, window folded into bitmask) and MODE 0 overflow fallback.
    decode_cases = [
        (256, 64, 4, True, True, False, 8, False, 1),
        (256, 64, 6, True, True, False, 8, False, 1),
        (256, 64, 4, True, True, False, 32, False, 1),
        (256, 8, 6, False, True, True, 8, True, 64),
        (128, 64, 4, True, True, False, 32, False, 1),
        (128, 64, 6, True, True, False, 8, False, 1),
        (128, 64, 6, True, True, False, 32, False, 1),
        (128, 8, 6, False, True, True, 8, True, 64),
    ]
    if architecture != 80:
        decode_cases.extend(
            [
                (128, 128, 6, True, True, False, 16, False, 1),
                (128, 128, 4, True, True, False, 32, False, 1),
                (128, 128, 6, True, True, False, 32, False, 1),
                (256, 128, 6, True, True, False, 16, False, 1),
                (256, 128, 4, True, True, False, 32, False, 1),
                (256, 128, 6, True, True, False, 32, False, 1),
            ]
        )
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(acc_target)
    assert arch is not None
    for head_dim, m_real, bpw, hum, spq, hwin, gq, is_fb, fb_mpad in decode_cases:
        frozen = _trellis_nvidia_tuning.match_rule(arch.frozen.rules, head_dim=head_dim, m=m_real)
        kern = _select_trellis_decode_kernel(frozen)
        consts = {
            "GQA": 8,
            "PACK_GQA": bool(spq or m_real < 64),
            "HAS_PAGE_TABLE": True,
            "IS_SPARSE_BLK4": True,
            "SPARSE_PER_HEAD": True,
            "SPARSE_PER_QUERY": spq,
            "HAS_Q_OFFSETS": hwin,
            "HAS_WIN_LEFT": hwin,
            "HAS_WIN_RIGHT": hwin,
            "HAS_TAIL_LEN": False,
            "BLOCK_M": frozen.bm,
            "NUM_WARPS": frozen.warps,
            "HEAD_DIM": head_dim,
            "PAGE_TOK": 64,
            "K_BPW": bpw,
            "V_BPW": bpw,
            "HAS_UNION_MASK": hum,
            "SPARSE_GROUP_Q": gq,
            "IS_FALLBACK_M0": is_fb,
            "FALLBACK_M_PAD": fb_mpad,
            "HAS_FROZEN_PAGE_CAP": True,
        }
        if isinstance(frozen, _trellis_nvidia_tuning.NvidiaDecodeM0Config):
            consts["PDL_WAIT"] = False
            consts["PDL_LAUNCH_DEPENDENTS"] = False
        opts: dict[str, object] = {"num_warps": frozen.warps}
        if frozen.maxnreg is not None:
            opts["maxnreg"] = frozen.maxnreg
        compiled, spills = compile_with_spill_stores(
            GluonASTSource(kern, _TRELLIS_KV_DECODE_SIG, constexprs=consts, attrs=attrs),
            target=target,
            options=opts,
        )
        assert compiled.asm["cubin"]
        assert spills == 0


@pytest.mark.parametrize("architecture", [86, 121])
def test_trellis_kv_nvidia_sparse_union_hash_sm86_sm121_zero_spills(architecture: int) -> None:
    """Verify SM86 and SM121 zero-spill compiles for SMEM hash union and MASK_WORDS=4 prefill."""
    target = GPUTarget("cuda", architecture, 32)
    acc_target = AcceleratorTarget("cuda", f"sm{architecture}")
    union_attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(6)}
    for hash_cap, g_q, mask_words in ((4096, 16, 2), (8192, 32, 4)):
        compiled_h, spills_h = compile_with_spill_stores(
            GluonASTSource(
                _trellis_nvidia_kernels.build_sparse_union_hash_nvidia_kernel,
                _TRELLIS_KV_UNION_SIG,
                constexprs={
                    "G_Q": g_q,
                    "HASH_CAP": hash_cap,
                    "MASK_WORDS": mask_words,
                    "SPARSE_PER_HEAD": True,
                    "H_KV": 4,
                    "HAS_Q_OFFSETS": True,
                    "HAS_WIN_LEFT": True,
                    "HAS_WIN_RIGHT": True,
                    "NUM_WARPS": _trellis_nvidia_tuning.NVIDIA_SPARSE_UNION_HASH_WARPS,
                    "BLKS4_PER_PAGE": 16,
                    "HAS_FROZEN_PAGE_CAP": True,
                },
                attrs=union_attrs,
            ),
            target=target,
            options={"num_warps": _trellis_nvidia_tuning.NVIDIA_SPARSE_UNION_HASH_WARPS},
        )
        assert compiled_h.asm["cubin"]
        assert spills_h == 0

    attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(16)}
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(acc_target)
    assert arch is not None
    for head_dim, m_real, bpw in (
        (128, 64, 4),
        (128, 64, 6),
        (128, 128, 6),
        (256, 64, 4),
        (256, 64, 6),
        (256, 128, 6),
    ):
        frozen = _trellis_nvidia_tuning.match_rule(arch.frozen.rules, head_dim=head_dim, m=m_real)
        opts: dict[str, object] = {"num_warps": frozen.warps}
        if frozen.maxnreg is not None:
            opts["maxnreg"] = frozen.maxnreg
        kern = _select_trellis_decode_kernel(frozen)
        compiled, spills = compile_with_spill_stores(
            GluonASTSource(
                kern,
                _TRELLIS_KV_DECODE_SIG,
                constexprs={
                    "GQA": 4 if m_real == 128 else 2,
                    "PACK_GQA": True,
                    "HAS_PAGE_TABLE": True,
                    "IS_SPARSE_BLK4": True,
                    "SPARSE_PER_HEAD": True,
                    "SPARSE_PER_QUERY": True,
                    "HAS_Q_OFFSETS": False,
                    "HAS_WIN_LEFT": False,
                    "HAS_WIN_RIGHT": False,
                    "HAS_TAIL_LEN": False,
                    "BLOCK_M": frozen.bm,
                    "NUM_WARPS": frozen.warps,
                    "HEAD_DIM": head_dim,
                    "PAGE_TOK": 64,
                    "K_BPW": bpw,
                    "V_BPW": bpw,
                    "HAS_UNION_MASK": True,
                    "SPARSE_GROUP_Q": 32,
                    "IS_FALLBACK_M0": False,
                    "FALLBACK_M_PAD": 1,
                    "HAS_FROZEN_PAGE_CAP": True,
                },
                attrs=attrs,
            ),
            target=target,
            options=opts,
        )
        assert compiled.asm["cubin"]
        assert spills == 0


def test_trellis_kv_nvidia_prefill_split_k_do_not_specialize() -> None:
    """Keep split_k unspecialized so split_k=1 does not fold anti-spill zero_mask barriers."""
    for kernel in (
        _trellis_nvidia_kernels.trellis_prefill_m1_nvidia_kernel,
        _trellis_nvidia_kernels.trellis_prefill_m1_ws_sm12x_nvidia_kernel,
    ):
        assert "split_k" in kernel.do_not_specialize


@pytest.mark.parametrize("architecture", [80, 86, 89, 120, 121])
@pytest.mark.parametrize("bpw", [4, 5])
def test_trellis_kv_nvidia_d256_qwen4_prefill_zero_spills(architecture: int, bpw: int) -> None:
    """Verify Qwen4 D=256 causal-only and GQA=8/12 union prefill compile with zero spills."""
    target = GPUTarget("cuda", architecture, 32)
    acc_target = AcceleratorTarget("cuda", f"sm{architecture}")
    attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(16)}

    # Causal-only dense prefill (Split-D m=64 & FULL_D256 m=128) plus Qwen4 sparse-union
    # prefill (GQA=8 group_q=16 and non-pow2 GQA=12 group_q=10).
    cases: list[tuple[int, int, bool, bool, bool, int]] = [
        (64, 8, False, False, True, 1),
        (128, 8, False, False, True, 1),
    ]
    if architecture != 80:
        cases.extend(
            [
                (128, 8, True, True, False, 16),
                (128, 12, True, True, False, 10),
            ]
        )
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(acc_target)
    assert arch is not None
    for m_real, gqa, is_sparse, has_union, has_win_right, group_q in cases:
        frozen = _trellis_nvidia_tuning.match_rule(arch.frozen.rules, head_dim=256, m=m_real)
        kern = _select_trellis_decode_kernel(frozen)
        opts: dict[str, object] = {"num_warps": frozen.warps}
        if frozen.maxnreg is not None:
            opts["maxnreg"] = frozen.maxnreg
        consts = {
            "GQA": gqa,
            "PACK_GQA": True,
            "HAS_PAGE_TABLE": True,
            "IS_SPARSE_BLK4": is_sparse,
            "SPARSE_PER_HEAD": is_sparse,
            "SPARSE_PER_QUERY": is_sparse,
            "HAS_Q_OFFSETS": False,
            "HAS_WIN_LEFT": False,
            "HAS_WIN_RIGHT": has_win_right,
            "HAS_TAIL_LEN": False,
            "BLOCK_M": frozen.bm,
            "NUM_WARPS": frozen.warps,
            "HEAD_DIM": 256,
            "PAGE_TOK": 64,
            "K_BPW": bpw,
            "V_BPW": bpw,
            "HAS_UNION_MASK": has_union,
            "SPARSE_GROUP_Q": group_q,
            "IS_FALLBACK_M0": False,
            "FALLBACK_M_PAD": 1,
            "HAS_FROZEN_PAGE_CAP": is_sparse,
        }
        compiled, spills = compile_with_spill_stores(
            GluonASTSource(kern, _TRELLIS_KV_DECODE_SIG, constexprs=consts, attrs=attrs),
            target=target,
            options=opts,
        )
        assert compiled.asm["cubin"]
        assert spills == 0
        assert compiled.metadata.shared <= 99 * 1024


def test_trellis_kv_nvidia_stage_config_pdl_and_stage1() -> None:
    """Verify NVIDIA SM8x/SM12x 1-shot plan owns PDL wiring, 2-stage reduce, and fused-tail cap."""
    inputs_cls = _trellis_nvidia_backend.AttentionInputs
    sm120_be = _trellis_nvidia_backend.make_backend(
        _trellis_nvidia_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm120"))
    )
    sm89_be = _trellis_nvidia_backend.make_backend(
        _trellis_nvidia_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm89"))
    )

    # SM12x MODE 0 decode with fused small tail (32 pages -> eff_split_k=32):
    # prep -> frozen -> reduce PDL chain, no stage-1.
    sm12_fused = sm120_be.plan(
        inputs_cls(
            batch=1,
            seq_q=1,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=32,
            max_blocks=0,
            tail_cap=16,
            has_frozen=True,
            has_tail=True,
            is_sparse=False,
            sparse_per_query=False,
            has_sparse_window=False,
            active_pages_hint=32,
            frozen_left=-1,
            use_fused_convrot=True,
            needs_rot_buf=True,
        ),
        num_sms=170,
    )
    assert sm12_fused.accel_backend == "cuda"
    assert sm12_fused.eff_split_k == 32
    assert sm12_fused.use_fused_small_tail is True
    assert sm12_fused.use_last_cta_quant is False
    assert sm12_fused.run_pre_reduce is None
    assert sm12_fused.reduce_block_s == 32
    assert sm12_fused.reduce_num_warps == 4
    assert sm12_fused.prep_kwargs == {"PDL_LAUNCH_DEPENDENTS": True, "PDL_MAX_GRID_X": 256}
    assert sm12_fused.frozen_pass is not None
    assert sm12_fused.frozen_pass.kwargs["PDL_WAIT"] is True
    assert sm12_fused.frozen_pass.kwargs["PDL_LAUNCH_DEPENDENTS"] is True
    assert sm12_fused.frozen_pass.kwargs["launch_pdl"] is True
    assert sm12_fused.tail_kwargs == {"launch_pdl": True}
    assert sm12_fused.reduce_kwargs == {
        "PDL_WAIT": True,
        "launch_pdl": True,
        "PDL_LAUNCH_DEPENDENTS": True,
        "PDL_MAX_GRID_X": 128,
    }
    assert sm12_fused.quant_stride64_kwargs["PDL_WAIT"] is True
    assert sm12_fused.quant_stride64_kwargs["launch_pdl"] is True
    assert sm12_fused.quant_groups_kwargs["PDL_MAX_GRID_X"] == 128

    # SM12x MODE 0 with 128 pages (eff_split_k=128 > 64) and low row count activates 2-stage reduce.
    sm12_stage1 = sm120_be.plan(
        inputs_cls(
            batch=1,
            seq_q=1,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=128,
            max_blocks=0,
            tail_cap=32,
            has_frozen=True,
            has_tail=True,
            is_sparse=False,
            sparse_per_query=False,
            has_sparse_window=False,
            active_pages_hint=128,
            frozen_left=-1,
            use_fused_convrot=False,
            needs_rot_buf=False,
        ),
        num_sms=170,
    )
    assert sm12_stage1.eff_split_k == 128
    assert sm12_stage1.use_fused_small_tail is False
    assert sm12_stage1.run_pre_reduce is not None
    # eff_split_k=128 -> 4 chunks of 32 -> final reduce uses BLOCK_S=4, num_warps=1, PDL_WAIT=True.
    assert sm12_stage1.reduce_block_s == 4
    assert sm12_stage1.reduce_num_warps == 1
    assert sm12_stage1.reduce_kwargs == {"PDL_WAIT": True, "launch_pdl": True}

    # SM8x disables all PDL kwargs while keeping stage-1 reduce active.
    sm8_stage1 = sm89_be.plan(
        inputs_cls(
            batch=1,
            seq_q=1,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=128,
            max_blocks=0,
            tail_cap=0,
            has_frozen=True,
            has_tail=False,
            is_sparse=False,
            sparse_per_query=False,
            has_sparse_window=False,
            active_pages_hint=128,
            frozen_left=-1,
            use_fused_convrot=True,
            needs_rot_buf=True,
        ),
        num_sms=80,
    )
    assert sm8_stage1.eff_split_k == 128
    assert sm8_stage1.run_pre_reduce is not None
    assert sm8_stage1.prep_kwargs == {}
    assert sm8_stage1.frozen_pass is not None
    assert "PDL_WAIT" not in sm8_stage1.frozen_pass.kwargs
    assert sm8_stage1.tail_kwargs == {}
    assert sm8_stage1.reduce_kwargs == {}
    assert sm8_stage1.quant_groups_kwargs == {}

    # Live-tail-only ConvRot on SM12x disables decode PDL wait but keeps epilogue PDL launch.
    sm12_tail_only = sm120_be.plan(
        inputs_cls(
            batch=1,
            seq_q=1,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=0,
            max_blocks=0,
            tail_cap=16,
            has_frozen=False,
            has_tail=True,
            is_sparse=False,
            sparse_per_query=False,
            has_sparse_window=False,
            active_pages_hint=0,
            frozen_left=-1,
            use_fused_convrot=True,
            needs_rot_buf=True,
        ),
        num_sms=170,
    )
    assert sm12_tail_only.frozen_pass is None
    assert sm12_tail_only.prep_kwargs == {}
    assert sm12_tail_only.tail_kwargs == {}
    assert sm12_tail_only.run_pre_reduce is None
    assert "PDL_WAIT" not in sm12_tail_only.reduce_kwargs
    assert sm12_tail_only.reduce_kwargs["PDL_LAUNCH_DEPENDENTS"] is True
    assert sm12_tail_only.quant_groups_kwargs["launch_pdl"] is True


def test_trellis_kv_nvidia_sparse_union_and_encoder_plan() -> None:
    """Verify NVIDIA 1-shot plan handles 32K/64K hash, bitonic fallback, and encoder rules."""
    inputs_cls = _trellis_nvidia_backend.AttentionInputs
    sm120_be = _trellis_nvidia_backend.make_backend(
        _trellis_nvidia_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm120"))
    )

    # 32K SMEM hash table (u_cap <= 2560), MODE 0 fallback guard rows, decode PDL disabled.
    sm12_hash32 = sm120_be.plan(
        inputs_cls(
            batch=1,
            seq_q=64,
            q_heads=8,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=256,
            max_blocks=256,
            tail_cap=0,
            has_frozen=True,
            has_tail=False,
            is_sparse=True,
            sparse_per_query=True,
            has_sparse_window=False,
            active_pages_hint=256,
            frozen_left=-1,
            use_fused_convrot=False,
            needs_rot_buf=False,
        ),
        num_sms=170,
    )
    assert sm12_hash32.use_sparse_union is True
    assert sm12_hash32.hash_union is not None
    assert sm12_hash32.hash_union.kwargs["HASH_CAP"] == 4096
    assert sm12_hash32.frozen_pass is not None
    assert sm12_hash32.fallback_pass is not None
    assert sm12_hash32.fallback_pass.block_m == 16
    assert sm12_hash32.m_pad == sm12_hash32.n_union_groups * sm12_hash32.frozen_pass.block_m + 16
    assert sm12_hash32.prep_kwargs == {}
    assert "PDL_WAIT" not in sm12_hash32.frozen_pass.kwargs

    # 64K SMEM hash table (2560 < u_cap <= 5120).
    sm12_hash64 = sm120_be.plan(
        inputs_cls(
            batch=1,
            seq_q=64,
            q_heads=8,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=512,
            max_blocks=1024,
            tail_cap=0,
            has_frozen=True,
            has_tail=False,
            is_sparse=True,
            sparse_per_query=True,
            has_sparse_window=False,
            active_pages_hint=512,
            frozen_left=-1,
            use_fused_convrot=False,
            needs_rot_buf=False,
        ),
        num_sms=170,
    )
    assert sm12_hash64.use_sparse_union is True
    assert sm12_hash64.hash_union is not None
    assert sm12_hash64.hash_union.kwargs["HASH_CAP"] == 8192

    # Above 64K SMEM hash cap: bitonic union (16-warp cap); ratio == group_q needs no fallback.
    sm12_bitonic_exact = sm120_be.plan(
        inputs_cls(
            batch=1,
            seq_q=64,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=512,
            max_blocks=4096,
            tail_cap=0,
            has_frozen=True,
            has_tail=False,
            is_sparse=True,
            sparse_per_query=True,
            has_sparse_window=False,
            active_pages_hint=512,
            frozen_left=-1,
            use_fused_convrot=False,
            needs_rot_buf=False,
        ),
        num_sms=170,
    )
    assert sm12_bitonic_exact.use_sparse_union is True
    assert sm12_bitonic_exact.hash_union is None
    assert sm12_bitonic_exact.bitonic_union_pad == 8192
    assert sm12_bitonic_exact.bitonic_union_warps == 16
    assert sm12_bitonic_exact.fallback_pass is None

    # Bitonic union with group_q=3 > max_ratio=2 activates MODE 0 fallback.
    sm12_bitonic_fb = sm120_be.plan(
        inputs_cls(
            batch=1,
            seq_q=64,
            q_heads=16,
            kv_heads=2,
            head_dim=128,
            page_tokens=64,
            max_pages=512,
            max_blocks=2600,
            tail_cap=0,
            has_frozen=True,
            has_tail=False,
            is_sparse=True,
            sparse_per_query=True,
            has_sparse_window=False,
            active_pages_hint=512,
            frozen_left=-1,
            use_fused_convrot=False,
            needs_rot_buf=False,
        ),
        num_sms=170,
    )
    assert sm12_bitonic_fb.hash_union is None
    assert sm12_bitonic_fb.fallback_pass is not None

    # 1-shot encoder planning switches between low-batch in-SMEM BP and large-batch 4-pair L2 BP.
    enc_small = sm120_be.plan_encoder_for_sms(
        bpw=4, head_dim=128, total_tokens=128, fuse_kv=True, num_sms=170
    )
    assert enc_small.rht_num_warps == 4
    assert enc_small.num_warps == 2
    assert enc_small.grid_ctas == 128
    assert isinstance(enc_small.launch, _trellis_nvidia_backend.NvidiaEncoderLaunch)
    assert enc_small.launch.smem_bp is True
    assert enc_small.launch.pairs == 1
    assert enc_small.launch.grid_ctas == enc_small.grid_ctas
    enc_large = sm120_be.plan_encoder_for_sms(
        bpw=4, head_dim=128, total_tokens=32768, fuse_kv=True, num_sms=170
    )
    assert enc_large.num_warps == 4
    assert 1 <= enc_large.grid_ctas <= 170 * 5
    assert isinstance(enc_large.launch, _trellis_nvidia_backend.NvidiaEncoderLaunch)
    assert enc_large.launch.smem_bp is False
    assert enc_large.launch.pairs == 4
    assert enc_large.launch.grid_ctas == enc_large.grid_ctas


def test_trellis_kv_sparse_union_reconciles_with_shrunk_frozen_block_m() -> None:
    """Verify sparse-union grouping shrinks (or disables) when frozen rules pick a smaller bm."""
    inputs_cls = _trellis_nvidia_backend.AttentionInputs
    sm86_arch = _trellis_nvidia_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm86"))
    assert sm86_arch is not None
    nv_t = _trellis_nvidia_tuning

    # Tuned FROZEN_RULES picks bm=64 at d=256, m=128 while union wants group_q=16, block_m=128.
    shrunk_arch = replace(
        sm86_arch,
        frozen=replace(
            sm86_arch.frozen,
            rules=(
                nv_t.Rule(
                    d=256,
                    max_m=16,
                    cfg=nv_t.NvidiaDecodeM0Config(bm=16, warps=2, tile=32, ctas=4, maxnreg=255),
                ),
                nv_t.Rule(d=256, cfg=nv_t.NvidiaPrefillM1Config(bm=64, warps=8, tile=64, ctas=1)),
            ),
        ),
    )
    plan = _trellis_nvidia_backend.make_backend(shrunk_arch).plan(
        inputs_cls(
            batch=1,
            seq_q=16,
            q_heads=16,
            kv_heads=2,
            head_dim=256,
            page_tokens=64,
            max_pages=256,
            max_blocks=256,
            tail_cap=0,
            has_frozen=True,
            has_tail=False,
            is_sparse=True,
            sparse_per_query=True,
            has_sparse_window=False,
            active_pages_hint=256,
            frozen_left=-1,
            use_fused_convrot=False,
            needs_rot_buf=False,
        ),
        num_sms=82,
    )
    assert plan.use_sparse_union is True
    assert plan.frozen_pass is not None
    assert plan.frozen_pass.block_m == 64
    assert plan.frozen_group_q == 8
    assert plan.frozen_group_q * plan.gqa <= plan.frozen_pass.block_m
    assert plan.n_union_groups == 2

    # If FROZEN_RULES only yields MODE 0 (bm=16), union disables cleanly and runs per-query.
    m0_only_arch = replace(
        sm86_arch,
        frozen=replace(
            sm86_arch.frozen,
            rules=(
                nv_t.Rule(
                    d=256,
                    cfg=nv_t.NvidiaDecodeM0Config(bm=16, warps=2, tile=32, ctas=4, maxnreg=255),
                ),
            ),
        ),
    )
    m0_plan = _trellis_nvidia_backend.make_backend(m0_only_arch).plan(
        inputs_cls(
            batch=1,
            seq_q=16,
            q_heads=16,
            kv_heads=2,
            head_dim=256,
            page_tokens=64,
            max_pages=256,
            max_blocks=256,
            tail_cap=0,
            has_frozen=True,
            has_tail=False,
            is_sparse=True,
            sparse_per_query=True,
            has_sparse_window=False,
            active_pages_hint=256,
            frozen_left=-1,
            use_fused_convrot=False,
            needs_rot_buf=False,
        ),
        num_sms=82,
    )
    assert m0_plan.use_sparse_union is False
    assert m0_plan.hash_union is None
    assert m0_plan.frozen_pass is not None
    assert m0_plan.frozen_pass.block_m == 16

    # If low-M (m=8) picks prefill bm=64 while m=1 has MODE 0 bm=16, fallback still stays MODE 0.
    prefill_at_m8_arch = replace(
        sm86_arch,
        frozen=replace(
            sm86_arch.frozen,
            rules=(
                nv_t.Rule(
                    d=256,
                    max_m=1,
                    cfg=nv_t.NvidiaDecodeM0Config(bm=16, warps=2, tile=32, ctas=4, maxnreg=255),
                ),
                nv_t.Rule(
                    d=256, max_m=64, cfg=nv_t.NvidiaPrefillM1Config(bm=64, warps=8, tile=64, ctas=1)
                ),
                nv_t.Rule(d=256, cfg=nv_t.NvidiaPrefillM1Config(bm=128, warps=8, tile=64, ctas=1)),
            ),
        ),
    )
    sparse_inp = inputs_cls(
        batch=1,
        seq_q=16,
        q_heads=16,
        kv_heads=2,
        head_dim=256,
        page_tokens=64,
        max_pages=256,
        max_blocks=256,
        tail_cap=0,
        has_frozen=True,
        has_tail=False,
        is_sparse=True,
        sparse_per_query=True,
        has_sparse_window=False,
        active_pages_hint=256,
        frozen_left=-1,
        use_fused_convrot=False,
        needs_rot_buf=False,
    )
    fb_plan = _trellis_nvidia_backend.make_backend(prefill_at_m8_arch).plan(sparse_inp, num_sms=82)
    assert fb_plan.use_sparse_union is True
    assert fb_plan.fallback_pass is not None
    assert fb_plan.fallback_pass.block_m == 16
    assert fb_plan.fallback_pass.kernel is _trellis_nvidia_kernels.trellis_decode_m0_nvidia_kernel

    # If FROZEN_RULES has zero MODE 0 rules at all, union with overflow disables safely.
    no_m0_arch = replace(
        sm86_arch,
        frozen=replace(
            sm86_arch.frozen,
            rules=(
                nv_t.Rule(d=256, cfg=nv_t.NvidiaPrefillM1Config(bm=128, warps=8, tile=64, ctas=1)),
            ),
        ),
    )
    no_m0_plan = _trellis_nvidia_backend.make_backend(no_m0_arch).plan(sparse_inp, num_sms=82)
    assert no_m0_plan.use_sparse_union is False
    assert no_m0_plan.hash_union is None
    assert no_m0_plan.fallback_pass is None


@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_nvidia_decode_m0_multi_block_per_query_zero_spills(head_dim: int) -> None:
    """Verify MODE 0 sparse per-query with GQA > 16 (M_BLOCKS_PER_Q > 1) compiles cleanly."""
    target = GPUTarget("cuda", 120, 32)
    arch = _trellis_nvidia_tuning.ARCH_TUNINGS["sm120"]
    frozen = _trellis_nvidia_tuning.match_rule(arch.frozen.rules, head_dim=head_dim, m=8)
    assert isinstance(frozen, _trellis_nvidia_tuning.NvidiaDecodeM0Config)
    constants = {
        "GQA": 24,
        "PACK_GQA": True,
        "HAS_PAGE_TABLE": True,
        "IS_SPARSE_BLK4": True,
        "SPARSE_PER_HEAD": True,
        "SPARSE_PER_QUERY": True,
        "HAS_Q_OFFSETS": False,
        "HAS_WIN_LEFT": False,
        "HAS_WIN_RIGHT": False,
        "HAS_TAIL_LEN": False,
        "BLOCK_M": 16,
        "NUM_WARPS": frozen.warps,
        "HEAD_DIM": head_dim,
        "PAGE_TOK": 64,
        "K_BPW": 4,
        "V_BPW": 4,
        "HAS_UNION_MASK": False,
        "SPARSE_GROUP_Q": 1,
        "IS_FALLBACK_M0": False,
        "FALLBACK_M_PAD": 1,
        "HAS_FROZEN_PAGE_CAP": True,
        "PDL_WAIT": True,
        "PDL_LAUNCH_DEPENDENTS": True,
    }
    attrs = {(idx,): [["tt.divisibility", 16]] for idx in range(16)}
    compiled, spills = compile_with_spill_stores(
        GluonASTSource(
            _trellis_nvidia_kernels.trellis_decode_m0_nvidia_kernel,
            _TRELLIS_KV_DECODE_SIG,
            constexprs=constants,
            attrs=attrs,
        ),
        target=target,
        options={"num_warps": frozen.warps, "maxnreg": frozen.maxnreg},
    )
    assert compiled.asm["cubin"]
    assert spills == 0
