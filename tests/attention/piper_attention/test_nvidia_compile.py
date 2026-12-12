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
    assert stack_frame_bytes(compiled) <= ATTENTION_STACK_BUDGET_BYTES
    return ptx


# Primary NVIDIA architectures cover distinct dense Gluon codegen paths:
# - SM80: full-launch pre-quantized/fused paths across D64/D128 and all window modes.
# - SM89 / SM120: full/strided launches across D64/D128 and window modes (skipping
#   quantized_query=True at D128, where select_execution_plan ignores quantized_query
#   and compiles an identical ASTSource to quantized_query=False).
# SM86 compiles identical PTX to SM89 and is covered by a dedicated smoke canary below.
_NVIDIA_GLUON_DENSE_CASES = [
    *[
        pytest.param(
            80, head_dim, window_mode, store_lse, True, False, id=f"sm80-d{head_dim}-{window_mode}"
        )
        for head_dim in (64, 128)
        for window_mode, store_lse in (("none", False), ("causal", False), ("windowed", True))
    ],
    *[
        pytest.param(
            arch,
            head_dim,
            window_mode,
            store_lse,
            full_launch,
            quantized_query,
            id=(
                f"sm{arch}-d{head_dim}-{window_mode}-"
                f"{'full' if full_launch else 'strided'}-{'qq' if quantized_query else 'fpq'}"
            ),
        )
        for arch in (89, 120)
        for head_dim in (64, 128)
        for window_mode, store_lse in (("none", False), ("causal", False), ("windowed", True))
        for full_launch in (False, True)
        for quantized_query in ((False, True) if head_dim == 64 else (False,))
    ],
]


@pytest.mark.parametrize(
    ("architecture", "head_dim", "window_mode", "store_lse", "full_launch", "quantized_query"),
    _NVIDIA_GLUON_DENSE_CASES,
)
def test_nvidia_gluon_kernel_retains_signed_and_mixed_mma(
    monkeypatch, architecture, head_dim, window_mode, store_lse, full_launch, quantized_query
):
    _compile_nvidia_gluon_dense(
        monkeypatch, architecture, head_dim, window_mode, store_lse, full_launch, quantized_query
    )


def test_nvidia_gluon_dense_sm86_smoke(monkeypatch):
    """Keep lightweight SM86 target coverage without duplicating SM89's identical-PTX matrix."""
    _compile_nvidia_gluon_dense(
        monkeypatch,
        86,
        128,
        "windowed",
        store_lse=True,
        full_launch=True,
        quantized_query=False,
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


# Covering matrix instead of the 2x2x3x2 (24-case) Cartesian product: covers both
# architectures (SM89, SM120), both head_dims (64, 128), all 3 window modes (including
# SM120's D64 block_m=64 windowed plan and SM89's D128 maxnreg=232 plan), and both
# store_lse flags across every window mode and head_dim.
_NVIDIA_DENSE_SINK_CASES = [
    pytest.param(120, 64, "none", False, id="sm120-d64-none-nolse"),
    pytest.param(120, 64, "causal", True, id="sm120-d64-causal-lse"),
    pytest.param(120, 64, "windowed", False, id="sm120-d64-windowed-nolse"),
    pytest.param(120, 128, "none", True, id="sm120-d128-none-lse"),
    pytest.param(120, 128, "causal", False, id="sm120-d128-causal-nolse"),
    pytest.param(120, 128, "windowed", True, id="sm120-d128-windowed-lse"),
    pytest.param(89, 64, "none", True, id="sm89-d64-none-lse"),
    pytest.param(89, 64, "windowed", True, id="sm89-d64-windowed-lse"),
    pytest.param(89, 128, "causal", True, id="sm89-d128-causal-lse"),
    pytest.param(89, 128, "windowed", False, id="sm89-d128-windowed-nolse"),
]


@pytest.mark.parametrize(
    ("architecture", "head_dim", "window_mode", "store_lse"),
    _NVIDIA_DENSE_SINK_CASES,
)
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


_MERGE_TARGET_SM80 = GPUTarget("cuda", 80, 32)
_MERGE_TARGET_SM86 = GPUTarget("cuda", 86, 32)
_MERGE_TARGET_SM89 = GPUTarget("cuda", 89, 32)
_MERGE_TARGET_SM120 = GPUTarget("cuda", 120, 32)
_MERGE_TARGET_SM121 = GPUTarget("cuda", 121, 32)
_MERGE_TARGET_GFX1201 = GPUTarget("hip", "gfx1201", 32)

# Covering matrix across primary targets (SM80, SM89, SM120, gfx1201) plus worst-case
# smoke canaries on identical-ISA targets (SM86, SM121), replacing the 6x3x2x2 (72-case)
# Cartesian product. Preserves the gfx1201 non-contiguous num_waves=8 SGPR exemption and
# compiles worst-case (num_waves=8, non-contiguous, has_sink=True) on every target.
_MERGE_COMPILE_CASES = [
    pytest.param(_MERGE_TARGET_SM120, 1, True, False, id="cuda-120-w1-contig-nosink"),
    pytest.param(_MERGE_TARGET_SM120, 1, False, True, id="cuda-120-w1-strided-sink"),
    pytest.param(_MERGE_TARGET_SM120, 2, True, True, id="cuda-120-w2-contig-sink"),
    pytest.param(_MERGE_TARGET_SM120, 2, False, False, id="cuda-120-w2-strided-nosink"),
    pytest.param(_MERGE_TARGET_SM120, 8, True, False, id="cuda-120-w8-contig-nosink"),
    pytest.param(_MERGE_TARGET_SM120, 8, False, True, id="cuda-120-w8-strided-sink"),
    pytest.param(_MERGE_TARGET_GFX1201, 1, True, False, id="hip-gfx1201-w1-contig-nosink"),
    pytest.param(_MERGE_TARGET_GFX1201, 1, False, True, id="hip-gfx1201-w1-strided-sink"),
    pytest.param(_MERGE_TARGET_GFX1201, 2, True, True, id="hip-gfx1201-w2-contig-sink"),
    pytest.param(_MERGE_TARGET_GFX1201, 2, False, False, id="hip-gfx1201-w2-strided-nosink"),
    pytest.param(_MERGE_TARGET_GFX1201, 8, True, True, id="hip-gfx1201-w8-contig-sink"),
    pytest.param(_MERGE_TARGET_GFX1201, 8, False, False, id="hip-gfx1201-w8-strided-nosink"),
    pytest.param(_MERGE_TARGET_GFX1201, 8, False, True, id="hip-gfx1201-w8-strided-sink"),
    pytest.param(_MERGE_TARGET_SM89, 1, True, True, id="cuda-89-w1-contig-sink"),
    pytest.param(_MERGE_TARGET_SM89, 2, False, False, id="cuda-89-w2-strided-nosink"),
    pytest.param(_MERGE_TARGET_SM89, 8, True, False, id="cuda-89-w8-contig-nosink"),
    pytest.param(_MERGE_TARGET_SM89, 8, False, True, id="cuda-89-w8-strided-sink"),
    pytest.param(_MERGE_TARGET_SM80, 1, False, False, id="cuda-80-w1-strided-nosink"),
    pytest.param(_MERGE_TARGET_SM80, 2, True, False, id="cuda-80-w2-contig-nosink"),
    pytest.param(_MERGE_TARGET_SM80, 8, False, True, id="cuda-80-w8-strided-sink"),
    # Identical-ISA smoke canaries (worst-case 8-wave non-contiguous + sink).
    pytest.param(_MERGE_TARGET_SM86, 8, False, True, id="cuda-86-w8-strided-sink-smoke"),
    pytest.param(_MERGE_TARGET_SM121, 8, False, True, id="cuda-121-w8-strided-sink-smoke"),
]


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


@pytest.mark.parametrize(
    ("target", "num_waves", "is_contiguous", "has_sink"),
    _MERGE_COMPILE_CASES,
)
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
_TRELLIS_KV_DECODE_ATTRS = {(idx,): [["tt.divisibility", 16]] for idx in range(16)}


def _encoder_compile_key(
    bpw: int, enc: _trellis_nvidia_tuning.NvidiaEncoderConfig
) -> tuple[int, int, int, int, int, bool, bool]:
    """Return the codegen-relevant fields of an ``NvidiaEncoderConfig`` (excluding ``ctas``)."""
    return (bpw, enc.thr, enc.st, enc.grps, enc.pairs, enc.smem_bp, enc.dbuf)


def _frozen_compile_key(
    cfg: _trellis_nvidia_tuning.NvidiaFrozenConfig,
) -> tuple[type, int, int, int, int | None, bool]:
    """Return the codegen-relevant fields of an ``NvidiaFrozenConfig`` (excluding ``ctas``)."""
    return (type(cfg), cfg.bm, cfg.warps, cfg.tile, cfg.maxnreg, getattr(cfg, "pdl", False))


def _small_n_encoder_probes(
    arch_name: str, *, num_sms: int = 170
) -> dict[tuple[int, int, int, int, int, bool, bool], tuple[int, int, int]]:
    """Map each distinct non-throughput encoder compile key to ``(head_dim, bpw, total_pairs)``."""
    arch = _trellis_nvidia_tuning.ARCH_TUNINGS[arch_name]
    throughput_keys = {
        _encoder_compile_key(
            bpw, _trellis_nvidia_tuning.match_throughput_encoder(arch.encoder, bpw=bpw)
        )
        for bpw in (2, 3, 4, 5, 6)
    }
    probes: dict[tuple[int, int, int, int, int, bool, bool], tuple[int, int, int]] = {}
    for rule in arch.encoder.rules:
        key = _encoder_compile_key(rule.bpw, rule.cfg)
        if key in throughput_keys:
            continue
        total_pairs = rule.max_pps * num_sms if rule.max_pps is not None else 4096
        dim_candidates = (rule.d,) if rule.d is not None else (256, 128)
        chosen_dim: int | None = None
        for head_dim in dim_candidates:
            matched = _trellis_nvidia_tuning.match_encoder_rule(
                arch.encoder,
                bpw=rule.bpw,
                head_dim=head_dim,
                total_pairs=total_pairs,
                num_sms=num_sms,
            )
            if matched == rule.cfg:
                chosen_dim = head_dim
                break
        assert chosen_dim is not None, f"Unreachable encoder rule on {arch_name}: {rule}"
        if key not in probes or (chosen_dim == 256 and probes[key][0] == 128):
            probes[key] = (chosen_dim, rule.bpw, total_pairs)
    return probes


def _build_small_n_encoder_cases() -> list[tuple[int, int, int, int, int, bool, str]]:
    """Derive small-N encoder compile cases from ``ARCH_TUNINGS``.

    Compiles every distinct non-throughput ``NvidiaEncoderConfig`` on SM120 (plus one
    ``page_tokens=4, fuse_kv=False`` check), every arch-unique rule on its owning SM8x
    target (SM80 vs SM89), and splits shared SM80/SM89 configs cleanly across SM8x.
    """
    cases: list[tuple[int, int, int, int, int, bool, str]] = []
    sm120_probes = _small_n_encoder_probes("sm120")
    for key, (d, bpw, total_pairs) in sm120_probes.items():
        _, thr, st, grps, _, smem_bp, dbuf = key
        tag = f"{'smem' if smem_bp else 'l2'}_d{d}_k{bpw}_t{thr}_s{st}_g{grps}_db{int(dbuf)}"
        cases.append((120, d, bpw, 64, total_pairs, True, f"sm120-{tag}"))
    # Preserve page_tokens=4 + fuse_kv=False small-N SMEM coverage on SM120.
    cases.append((120, 256, 4, 4, 64, False, "sm120-smem_d256_k4_pt4_single"))

    sm80_probes = _small_n_encoder_probes("sm80")
    sm89_probes = _small_n_encoder_probes("sm89")
    shared_idx = 0
    for key in dict.fromkeys((*sm89_probes, *sm80_probes)):
        in_80 = key in sm80_probes
        in_89 = key in sm89_probes
        if in_89 and not in_80:
            arch_id = 89
            d, bpw, total_pairs = sm89_probes[key]
        elif in_80 and not in_89:
            arch_id = 80
            d, bpw, total_pairs = sm80_probes[key]
        else:
            arch_id = 89 if shared_idx % 2 == 0 else 80
            shared_idx += 1
            d, bpw, total_pairs = (sm89_probes if arch_id == 89 else sm80_probes)[key]
        _, thr, st, grps, _, smem_bp, dbuf = key
        pt = 4 if (arch_id == 80 and smem_bp and bpw == 4) else 64
        fuse_kv = pt != 4
        tag = f"{'smem' if smem_bp else 'l2'}_d{d}_k{bpw}_t{thr}_s{st}_g{grps}_db{int(dbuf)}"
        if pt == 4:
            tag += "_pt4_single"
        cases.append((arch_id, d, bpw, pt, total_pairs, fuse_kv, f"sm{arch_id}-{tag}"))
    return cases


def _unique_tail_rule_probes(
    rules: tuple[_trellis_nvidia_tuning.Rule[_trellis_nvidia_tuning.TailConfig], ...],
) -> list[tuple[int, int]]:
    """Return one ``(head_dim, m_real)`` probe per distinct ``(head_dim, TailConfig)`` rule."""
    probes: list[tuple[int, int]] = []
    for head_dim in (128, 256):
        prev_max_m = 0
        seen: set[_trellis_nvidia_tuning.TailConfig] = set()
        for rule in rules:
            if rule.d != head_dim:
                continue
            if rule.max_m is None:
                m_real = max(256, prev_max_m + 1)
            else:
                m_real = 8 if prev_max_m < 8 <= rule.max_m else rule.max_m
                prev_max_m = max(prev_max_m, rule.max_m)
            assert _trellis_nvidia_tuning.match_rule(rules, head_dim=head_dim, m=m_real) == rule.cfg
            if rule.cfg not in seen:
                seen.add(rule.cfg)
                probes.append((head_dim, m_real))
    return probes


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


# Full throughput encoder matrix on SM120; on SM80 and SM89, cover all 5 distinct
# throughput NvidiaEncoderConfig rules (bpw=2..6) across both head_dims and page_tokens=4/64.
_TRELLIS_ENCODER_FULL_CASES = (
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
)
_TRELLIS_ENCODER_SM8X_CASES = (
    (128, 2, 64),
    (128, 3, 64),
    (256, 4, 4),
    (128, 5, 64),
    (256, 6, 64),
)
_TRELLIS_ENCODER_RAW_CASES: list[tuple[int, int, int, int]] = [
    *((120, d, bpw, pt) for d, bpw, pt in _TRELLIS_ENCODER_FULL_CASES),
    *((arch, d, bpw, pt) for arch in (80, 89) for d, bpw, pt in _TRELLIS_ENCODER_SM8X_CASES),
]
_TRELLIS_ENCODER_COMPILE_CASES = [
    pytest.param(arch, d, bpw, pt, id=f"sm{arch}-d{d}-k{bpw}-pt{pt}")
    for arch, d, bpw, pt in _TRELLIS_ENCODER_RAW_CASES
]


@pytest.mark.parametrize(
    ("architecture", "head_dim", "bpw", "page_tokens"),
    _TRELLIS_ENCODER_COMPILE_CASES,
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


_TRELLIS_SMALL_N_RAW_CASES = _build_small_n_encoder_cases()
_TRELLIS_SMALL_N_COMPILE_CASES = [
    pytest.param(arch, d, bpw, pt, pairs, fuse_kv, id=cid)
    for arch, d, bpw, pt, pairs, fuse_kv, cid in _TRELLIS_SMALL_N_RAW_CASES
]


@pytest.mark.parametrize(
    ("architecture", "head_dim", "bpw", "page_tokens", "total_pairs", "fuse_kv"),
    _TRELLIS_SMALL_N_COMPILE_CASES,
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
    assert enc.pairs == 1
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


# Full 28-case decode/prefill matrix on SM120 (NvidiaPrefillM1WSConfig + PDL + M0); on SM80 and
# SM89, a 12-case covering subset compiles every distinct NvidiaFrozenConfig rule per arch
# (including SM89's m=32 4-warp MODE 0 rule) across D128/D256, k2..k6, mixed k5v3, dense/sparse/
# per-query/windowed/pt4. Exact parity against ARCH_TUNINGS is asserted in
# test_trellis_kv_nvidia_compile_matrices_cover_arch_tunings.
_TRELLIS_DECODE_FULL_CASES: tuple[tuple[str, int, int, int, int, bool, bool, bool, int], ...] = (
    ("m0_d128_k4_dense", 128, 8, 4, 4, False, False, False, 64),
    ("m0_d128_k4_pt4_sparse", 128, 8, 4, 4, True, False, False, 4),
    ("m0_d128_k5_win", 128, 8, 5, 5, False, False, True, 64),
    ("m0_d128_k6_dense", 128, 8, 6, 6, False, False, False, 64),
    ("m0_d128_k6_win", 128, 8, 6, 6, False, False, True, 64),
    ("m0_d128_m12_k6_win", 128, 12, 6, 6, False, False, True, 64),
    ("m0_d128_k2_sparse", 128, 8, 2, 2, True, False, False, 64),
    ("m1_d128_bm64_k4", 128, 32, 4, 4, False, False, False, 64),
    ("m1_d128_bm64_k5_win", 128, 64, 5, 5, False, False, True, 64),
    ("m1_d128_bm64_k6_win", 128, 64, 6, 6, False, False, True, 64),
    ("m1_d128_bm128_k4_win", 128, 128, 4, 4, False, False, True, 64),
    ("m1_d128_bm128_k5v3_win", 128, 128, 5, 3, False, False, True, 64),
    ("m1_d128_bm128_k6", 128, 128, 6, 6, False, False, False, 64),
    ("m0_d256_k5_win", 256, 8, 5, 5, False, False, True, 64),
    ("m0_d256_k6_win", 256, 8, 6, 6, False, False, True, 64),
    ("m0_d256_k4_spq_win", 256, 8, 4, 4, True, True, True, 64),
    ("m0_d256_k4_pt4_sparse", 256, 8, 4, 4, True, False, False, 4),
    ("m0_d256_k6_spq_win", 256, 12, 6, 6, True, True, True, 64),
    ("m1_d256_k4_spq_win", 256, 32, 4, 4, True, True, True, 64),
    ("m1_d256_bm64_k3_win", 256, 64, 3, 3, False, False, True, 64),
    ("m1_d256_bm64_k5_win", 256, 64, 5, 5, False, False, True, 64),
    ("m1_d256_bm64_k6_win", 256, 64, 6, 6, False, False, True, 64),
    ("m1_d256_bm128_k2", 256, 128, 2, 2, False, False, False, 64),
    ("m1_d256_bm128_k4_win", 256, 128, 4, 4, False, False, True, 64),
    ("m1_d256_bm128_k4_pt4_sparse", 256, 128, 4, 4, True, False, False, 4),
    ("m1_d256_bm128_k5v3_win", 256, 128, 5, 3, False, False, True, 64),
    ("m1_d256_bm128_k6", 256, 128, 6, 6, False, False, False, 64),
    ("m1_d256_bm128_k6_win", 256, 128, 6, 6, False, False, True, 64),
)
_TRELLIS_DECODE_SM8X_IDS = frozenset(
    {
        "m0_d128_k2_sparse",
        "m0_d128_k4_pt4_sparse",
        "m0_d128_k6_win",
        "m1_d128_bm64_k4",
        "m1_d128_bm64_k6_win",
        "m1_d128_bm128_k5v3_win",
        "m0_d256_k4_spq_win",
        "m0_d256_k6_win",
        "m1_d256_k4_spq_win",
        "m1_d256_bm64_k3_win",
        "m1_d256_bm128_k4_pt4_sparse",
        "m1_d256_bm128_k6_win",
    }
)
_TRELLIS_DECODE_RAW_CASES: list[tuple[int, str, int, int, int, int, bool, bool, bool, int]] = [
    *((120, *case) for case in _TRELLIS_DECODE_FULL_CASES),
    *(
        (arch, *case)
        for arch in (80, 89)
        for case in _TRELLIS_DECODE_FULL_CASES
        if case[0] in _TRELLIS_DECODE_SM8X_IDS
    ),
]
_TRELLIS_DECODE_COMPILE_CASES = [
    pytest.param(arch, d, m, k, v, sp, pq, win, pt, id=f"sm{arch}-{cid}")
    for arch, cid, d, m, k, v, sp, pq, win, pt in _TRELLIS_DECODE_RAW_CASES
]


@pytest.mark.parametrize(
    (
        "architecture",
        "head_dim",
        "m_real",
        "k_bpw",
        "v_bpw",
        "sparse",
        "per_query",
        "windowed",
        "page_tokens",
    ),
    _TRELLIS_DECODE_COMPILE_CASES,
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
    options: dict[str, object] = {"num_warps": frozen.warps}
    if frozen.maxnreg is not None:
        options["maxnreg"] = frozen.maxnreg
    kernel = _select_trellis_decode_kernel(frozen)
    compiled, spills = compile_with_spill_stores(
        GluonASTSource(
            kernel,
            _TRELLIS_KV_DECODE_SIG,
            constexprs=constants,
            attrs=_TRELLIS_KV_DECODE_ATTRS,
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


_TRELLIS_REDUCE_NVIDIA_ATTRS = {(idx,): [["tt.divisibility", 16]] for idx in range(7)}

_TRELLIS_LIVE_TAIL_NVIDIA_SIG: dict[str, str] = {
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
_TRELLIS_LIVE_TAIL_NVIDIA_ATTRS = {(idx,): [["tt.divisibility", 16]] for idx in range(6)}

_TRELLIS_LIVE_TAIL_SPARSE_MODES = ((False, False), (True, False), (True, True))
# Derive live-tail probes directly from ARCH_TUNINGS so autotuning updates never escape coverage:
# - SM120 compiles every distinct (head_dim, TailConfig) rule across all 3 sparse modes.
# - SM80 and SM89 compile every distinct (head_dim, TailConfig) rule while rotating sparse modes.
_TRELLIS_LIVE_TAIL_NVIDIA_RAW_CASES: list[tuple[int, int, int, bool, bool]] = [
    *(
        (120, head_dim, m_real, sparse_tail, sparse_pq)
        for head_dim, m_real in _unique_tail_rule_probes(
            _trellis_nvidia_tuning.ARCH_TUNINGS["sm120"].tail.rules
        )
        for sparse_tail, sparse_pq in _TRELLIS_LIVE_TAIL_SPARSE_MODES
    ),
    *(
        (arch, head_dim, m_real, sparse_tail, sparse_pq)
        for arch in (80, 89)
        for idx, (head_dim, m_real) in enumerate(
            _unique_tail_rule_probes(_trellis_nvidia_tuning.ARCH_TUNINGS[f"sm{arch}"].tail.rules)
        )
        for sparse_tail, sparse_pq in (_TRELLIS_LIVE_TAIL_SPARSE_MODES[idx % 3],)
    ),
]
_TRELLIS_LIVE_TAIL_NVIDIA_CASES = [
    pytest.param(
        arch,
        head_dim,
        m_real,
        sparse_tail,
        sparse_pq,
        id=f"sm{arch}-d{head_dim}-m{m_real}-st{int(sparse_tail)}-pq{int(sparse_pq)}",
    )
    for arch, head_dim, m_real, sparse_tail, sparse_pq in _TRELLIS_LIVE_TAIL_NVIDIA_RAW_CASES
]


@pytest.mark.parametrize(
    ("architecture", "head_dim", "m_real", "sparse_tail", "sparse_pq"),
    _TRELLIS_LIVE_TAIL_NVIDIA_CASES,
)
def test_trellis_kv_nvidia_live_tail_zero_spills(
    architecture: int,
    head_dim: int,
    m_real: int,
    sparse_tail: bool,
    sparse_pq: bool,
) -> None:
    target = GPUTarget("cuda", architecture, 32)
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(
        AcceleratorTarget("cuda", f"sm{architecture}")
    )
    assert arch is not None
    tail = _trellis_nvidia_tuning.match_rule(arch.tail.rules, head_dim=head_dim, m=m_real)
    compiled, spills = compile_with_spill_stores(
        ASTSource(
            _trellis_triton._live_tail_attn_kernel,
            _TRELLIS_LIVE_TAIL_NVIDIA_SIG,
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
            attrs=_TRELLIS_LIVE_TAIL_NVIDIA_ATTRS,
        ),
        target=target,
        options={"num_warps": tail.warps, "num_stages": tail.stages},
    )
    assert compiled.asm["cubin"]
    assert spills == 0


_TRELLIS_PREP_Q_NVIDIA_SIG: dict[str, str] = {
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
_TRELLIS_PREP_Q_NVIDIA_ATTRS = {
    (idx,): [["tt.divisibility", 16]] for idx in (0, 1, 2, 12, 13, 14, 15)
}
_TRELLIS_PREP_Q_SM120_MODES = (
    (128, True, False, False, False, False),
    (128, True, False, False, False, True),
    (128, True, True, False, False, True),
    (128, True, True, True, False, False),
    (128, True, True, True, True, True),
    (128, False, True, True, True, True),
    (256, True, False, False, False, True),
    (256, True, True, True, True, True),
)
_TRELLIS_PREP_Q_SM8X_MODES = (
    (128, True, False, False, False, True),
    (128, False, True, True, True, True),
    (256, True, True, True, True, True),
)
_TRELLIS_PREP_Q_NVIDIA_CASES = [
    *(
        pytest.param(
            120,
            d,
            has_q,
            has_tm,
            spq,
            sph,
            zero_done,
            id=(
                f"sm120-d{d}-q{int(has_q)}-tm{int(has_tm)}-"
                f"pq{int(spq)}-ph{int(sph)}-z{int(zero_done)}"
            ),
        )
        for d, has_q, has_tm, spq, sph, zero_done in _TRELLIS_PREP_Q_SM120_MODES
    ),
    *(
        pytest.param(
            arch,
            d,
            has_q,
            has_tm,
            spq,
            sph,
            zero_done,
            id=(
                f"sm{arch}-d{d}-q{int(has_q)}-tm{int(has_tm)}-"
                f"pq{int(spq)}-ph{int(sph)}-z{int(zero_done)}"
            ),
        )
        for arch in (80, 89)
        for d, has_q, has_tm, spq, sph, zero_done in _TRELLIS_PREP_Q_SM8X_MODES
    ),
]


@pytest.mark.parametrize(
    ("architecture", "head_dim", "has_q", "has_tm", "spq", "sph", "zero_done"),
    _TRELLIS_PREP_Q_NVIDIA_CASES,
)
def test_trellis_kv_nvidia_prep_query_zero_spills(
    architecture: int,
    head_dim: int,
    has_q: bool,
    has_tm: bool,
    spq: bool,
    sph: bool,
    zero_done: bool,
) -> None:
    target = GPUTarget("cuda", architecture, 32)
    pdl = architecture >= 100
    compiled_pq, spills_pq = compile_with_spill_stores(
        ASTSource(
            _trellis_triton._prep_query_int8_kernel,
            _TRELLIS_PREP_Q_NVIDIA_SIG,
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
            attrs=_TRELLIS_PREP_Q_NVIDIA_ATTRS,
        ),
        target=target,
        options={"num_warps": 1},
    )
    assert compiled_pq.asm["cubin"]
    assert spills_pq == 0
    assert ("griddepcontrol.launch_dependents" in compiled_pq.asm["ptx"]) == (pdl and has_q)


_TRELLIS_STAGE1_NVIDIA_SIG: dict[str, str] = {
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
_TRELLIS_STAGE1_NVIDIA_ATTRS = {(idx,): [["tt.divisibility", 16]] for idx in range(4)}
_TRELLIS_STAGE1_NVIDIA_CASES = [
    *(
        pytest.param(
            120,
            head_dim,
            fpq,
            mpq,
            fgq,
            id=f"sm120-d{head_dim}-fpq{int(fpq)}-gq{fgq}",
        )
        for head_dim in (128, 256)
        for fpq, mpq, fgq in ((False, 1, 1), (True, 8, 1), (True, 64, 8))
    ),
    pytest.param(80, 128, False, 1, 1, id="sm80-d128-fpq0-gq1"),
    pytest.param(80, 256, True, 64, 8, id="sm80-d256-fpq1-gq8"),
    pytest.param(89, 128, True, 8, 1, id="sm89-d128-fpq1-gq1"),
    pytest.param(89, 256, True, 64, 8, id="sm89-d256-fpq1-gq8"),
]


@pytest.mark.parametrize(
    ("architecture", "head_dim", "frozen_per_query", "m_pad_per_q", "frozen_group_q"),
    _TRELLIS_STAGE1_NVIDIA_CASES,
)
def test_trellis_kv_nvidia_split_kv_stage1_zero_spills(
    architecture: int,
    head_dim: int,
    frozen_per_query: bool,
    m_pad_per_q: int,
    frozen_group_q: int,
) -> None:
    target = GPUTarget("cuda", architecture, 32)
    pdl = architecture >= 100
    compiled, spills = compile_with_spill_stores(
        ASTSource(
            _trellis_triton._split_kv_reduce_stage1_kernel,
            _TRELLIS_STAGE1_NVIDIA_SIG,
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
            attrs=_TRELLIS_STAGE1_NVIDIA_ATTRS,
        ),
        target=target,
        options={"num_warps": 4},
    )
    assert compiled.asm["cubin"]
    assert spills == 0
    assert ("griddepcontrol.launch_dependents" in compiled.asm["ptx"]) == pdl


type _NvidiaReduceMode = tuple[bool, int, int, bool, int, int, bool, bool, bool]
_TRELLIS_REDUCE_SM120_MODES: tuple[_NvidiaReduceMode, ...] = (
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
)
# Representative SM8x modes cover all 4 NvidiaReduceConfig tiers (BLOCK_S=4/8/16/32), both
# head_dims, frozen_per_query, frozen_flat, has_gate, fused_tail, and tail-only mode.
_TRELLIS_REDUCE_SM8X_CASES: tuple[tuple[int, _NvidiaReduceMode], ...] = (
    (128, (False, 1, 1, False, 4, 1, True, True, False)),
    (128, (False, 1, 1, True, 8, 2, True, True, True)),
    (256, (False, 1, 1, True, 16, 4, True, True, True)),
    (256, (True, 64, 8, False, 32, 4, True, True, True)),
)
_TRELLIS_REDUCE_NVIDIA_RAW_CASES: list[tuple[int, int, _NvidiaReduceMode]] = [
    *((120, head_dim, mode) for head_dim in (128, 256) for mode in _TRELLIS_REDUCE_SM120_MODES),
    *((arch, head_dim, mode) for arch in (80, 89) for head_dim, mode in _TRELLIS_REDUCE_SM8X_CASES),
]
_TRELLIS_REDUCE_NVIDIA_CASES = [
    pytest.param(
        arch,
        head_dim,
        mode,
        id=(
            f"sm{arch}-d{head_dim}-bs{mode[4]}-nw{mode[5]}-fpq{int(mode[0])}-"
            f"flat{int(mode[3])}-g{int(mode[6])}-ft{int(mode[7])}-fr{int(mode[8])}"
        ),
    )
    for arch, head_dim, mode in _TRELLIS_REDUCE_NVIDIA_RAW_CASES
]


@pytest.mark.parametrize(
    ("architecture", "head_dim", "mode"),
    _TRELLIS_REDUCE_NVIDIA_CASES,
)
def test_trellis_kv_nvidia_reduce_unrotate_zero_spills(
    architecture: int,
    head_dim: int,
    mode: _NvidiaReduceMode,
) -> None:
    (
        frozen_per_query,
        m_pad_per_q,
        frozen_group_q,
        frozen_flat,
        block_s,
        nw,
        has_gate,
        fused_tail,
        has_frozen,
    ) = mode
    target = GPUTarget("cuda", architecture, 32)
    pdl = architecture >= 100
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
            attrs=_TRELLIS_REDUCE_NVIDIA_ATTRS,
        ),
        target=target,
        options={"num_warps": nw},
    )
    assert compiled.asm["cubin"]
    assert spills == 0


_TRELLIS_QUANT_GROUPS_NVIDIA_SIG: dict[str, str] = {
    "rot_buf_ptr": "*fp32",
    "grp_amax_ptr": "*fp32",
    "qdata_ptr": "*i8",
    "scale_ptr": "*fp32",
    "Hq": "i32",
}
_TRELLIS_QUANT_GROUPS_NVIDIA_CASES = [
    *(
        pytest.param(120, head_dim, heads_pad, id=f"sm120-d{head_dim}-hp{heads_pad}")
        for head_dim in (128, 256)
        for heads_pad in (16, 32)
    ),
    pytest.param(80, 128, 16, id="sm80-d128-hp16"),
    pytest.param(80, 256, 32, id="sm80-d256-hp32"),
    pytest.param(89, 128, 32, id="sm89-d128-hp32"),
    pytest.param(89, 256, 16, id="sm89-d256-hp16"),
]


@pytest.mark.parametrize(
    ("architecture", "head_dim", "heads_pad"),
    _TRELLIS_QUANT_GROUPS_NVIDIA_CASES,
)
def test_trellis_kv_nvidia_quantize_convrot_groups_zero_spills(
    architecture: int, head_dim: int, heads_pad: int
) -> None:
    """Audit zero spills and SM12x PDL PTX for parallel 1-CTA/head ConvRot quantize."""
    target = GPUTarget("cuda", architecture, 32)
    pdl = architecture >= 100
    compiled_qg, spills_qg = compile_with_spill_stores(
        ASTSource(
            _trellis_triton._quantize_convrot_groups_kernel,
            _TRELLIS_QUANT_GROUPS_NVIDIA_SIG,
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


_TRELLIS_QUANT_STRIDE64_NVIDIA_SIG: dict[str, str] = {
    "rot_buf_ptr": "*fp32",
    "static_scale_ptr": "*fp32",
    "qdata_ptr": "*i8",
    "scale_ptr": "*fp32",
    "num_groups": "i32",
}
_TRELLIS_QUANT_STRIDE64_NVIDIA_CASES = [
    pytest.param(120, 1, 2, False, id="sm120-g1-nw2-dyn"),
    pytest.param(120, 8, 4, False, id="sm120-g8-nw4-dyn"),
    pytest.param(120, 16, 8, True, id="sm120-g16-nw8-static"),
    pytest.param(80, 1, 2, False, id="sm80-g1-nw2-dyn"),
    pytest.param(80, 16, 8, True, id="sm80-g16-nw8-static"),
    pytest.param(89, 8, 4, False, id="sm89-g8-nw4-dyn"),
    pytest.param(89, 16, 8, True, id="sm89-g16-nw8-static"),
]


@pytest.mark.parametrize(
    ("architecture", "groups_pad", "nw", "static_scale"),
    _TRELLIS_QUANT_STRIDE64_NVIDIA_CASES,
)
def test_trellis_kv_nvidia_quantize_convrot_stride64_zero_spills(
    architecture: int, groups_pad: int, nw: int, static_scale: bool
) -> None:
    """Audit zero spills and SM12x PDL PTX for zero-SMEM D=128 stride-64 H4 quantize."""
    target = GPUTarget("cuda", architecture, 32)
    pdl = architecture >= 100
    compiled_s64, spills_s64 = compile_with_spill_stores(
        ASTSource(
            _trellis_triton._quantize_convrot_stride64_kernel,
            _TRELLIS_QUANT_STRIDE64_NVIDIA_SIG,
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


_TRELLIS_CONVROT_REDUCE_NVIDIA_SIG: dict[str, str] = {
    **_TRELLIS_REDUCE_NVIDIA_SIG,
    "final_out_ptr": "*i8",
}
_TRELLIS_CONVROT_REDUCE_SM120_MODES = (
    (16, False, 32, 4, False, False, True),
    (64, False, 32, 4, False, True, True),
    (256, False, 32, 4, False, False, True),
    (256, False, 32, 4, False, True, True),
    (256, False, 8, 2, True, True, True),
    (256, True, 32, 4, False, True, True),
    (256, False, 4, 1, False, True, False),
)
_TRELLIS_CONVROT_REDUCE_NVIDIA_CASES = [
    *(
        pytest.param(
            120,
            head_dim,
            gs,
            static_scale,
            block_s,
            nw,
            frozen_flat,
            fused_tail,
            has_frozen,
            id=(
                f"sm120-d{head_dim}-gs{gs}-st{int(static_scale)}-bs{block_s}-"
                f"flat{int(frozen_flat)}-ft{int(fused_tail)}-fr{int(has_frozen)}"
            ),
        )
        for head_dim in (128, 256)
        for gs, static_scale, block_s, nw, frozen_flat, fused_tail, has_frozen in (
            _TRELLIS_CONVROT_REDUCE_SM120_MODES
        )
    ),
    # Representative SM80/SM89 subsets cover D128 (gs=64 and stride-64 gs=256), D256 (gs=16/256),
    # static vs dynamic scale, frozen_flat, fused_tail, and tail-only paths.
    pytest.param(80, 128, 256, True, 32, 4, False, True, True, id="sm80-d128-gs256-static"),
    pytest.param(80, 128, 256, False, 4, 1, False, True, False, id="sm80-d128-gs256-tailonly"),
    pytest.param(80, 256, 16, False, 32, 4, False, False, True, id="sm80-d256-gs16-dyn"),
    pytest.param(80, 256, 256, False, 8, 2, True, True, True, id="sm80-d256-gs256-flat"),
    pytest.param(89, 128, 256, False, 32, 4, False, True, True, id="sm89-d128-gs256-dyn"),
    pytest.param(89, 128, 64, False, 32, 4, False, True, True, id="sm89-d128-gs64-dyn"),
    pytest.param(89, 256, 256, True, 32, 4, False, True, True, id="sm89-d256-gs256-static"),
    pytest.param(89, 256, 256, False, 4, 1, False, True, False, id="sm89-d256-gs256-tailonly"),
]


@pytest.mark.parametrize(
    (
        "architecture",
        "head_dim",
        "gs",
        "static_scale",
        "block_s",
        "nw",
        "frozen_flat",
        "fused_tail",
        "has_frozen",
    ),
    _TRELLIS_CONVROT_REDUCE_NVIDIA_CASES,
)
def test_trellis_kv_nvidia_convrot_reduce_zero_spills(
    architecture: int,
    head_dim: int,
    gs: int,
    static_scale: bool,
    block_s: int,
    nw: int,
    frozen_flat: bool,
    fused_tail: bool,
    has_frozen: bool,
) -> None:
    """Audit zero spills and SM12x PDL PTX for ConvRot reduce modes on NVIDIA."""
    target = GPUTarget("cuda", architecture, 32)
    pdl = architecture >= 100
    needs_stride64 = (gs == 256) and (head_dim == 128)
    pdl_wait = (frozen_flat or (has_frozen and fused_tail)) and pdl
    compiled_c, spills_c = compile_with_spill_stores(
        ASTSource(
            _trellis_triton._split_kv_reduce_unrotate_kernel,
            _TRELLIS_CONVROT_REDUCE_NVIDIA_SIG,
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
            attrs=_TRELLIS_REDUCE_NVIDIA_ATTRS,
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


_TRELLIS_KV_UNION_ATTRS = {(idx,): [["tt.divisibility", 16]] for idx in range(6)}

_TRELLIS_BITONIC_UNION_SM120_CASES = (
    (True, 8, 4096, 16, False),
    (True, 8, 4096, 16, True),
    (False, 8, 1024, 4, True),
    (False, 32, 4096, 16, True),
    (True, 16, 8192, 16, False),
    (True, 16, 8192, 16, True),
    (False, 32, 8192, 16, True),
)
_TRELLIS_BITONIC_UNION_NVIDIA_CASES = [
    *(
        pytest.param(
            120,
            spq,
            g_q,
            n_pad,
            nw,
            has_win,
            id=f"sm120-pq{int(spq)}-gq{g_q}-n{n_pad}-w{int(has_win)}",
        )
        for spq, g_q, n_pad, nw, has_win in _TRELLIS_BITONIC_UNION_SM120_CASES
    ),
    # SM80 caps bitonic union pad at 4096; cover both spq flags, pad sizes, and windowing.
    pytest.param(80, True, 8, 4096, 16, False, id="sm80-pq1-gq8-n4096-w0"),
    pytest.param(80, False, 8, 1024, 4, True, id="sm80-pq0-gq8-n1024-w1"),
    pytest.param(80, False, 32, 4096, 16, True, id="sm80-pq0-gq32-n4096-w1"),
    # SM89 supports both 4096 and 8192 pads.
    pytest.param(89, True, 8, 4096, 16, True, id="sm89-pq1-gq8-n4096-w1"),
    pytest.param(89, True, 16, 8192, 16, False, id="sm89-pq1-gq16-n8192-w0"),
    pytest.param(89, False, 32, 8192, 16, True, id="sm89-pq0-gq32-n8192-w1"),
]


@pytest.mark.parametrize(
    ("architecture", "spq", "g_q", "n_pad", "nw", "has_win"),
    _TRELLIS_BITONIC_UNION_NVIDIA_CASES,
)
def test_trellis_kv_nvidia_bitonic_union_zero_spills(
    architecture: int,
    spq: bool,
    g_q: int,
    n_pad: int,
    nw: int,
    has_win: bool,
) -> None:
    """Audit zero spills for the exact bitonic sparse block-union + folded window builder."""
    target = GPUTarget("cuda", architecture, 32)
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
            attrs=_TRELLIS_KV_UNION_ATTRS,
        ),
        target=target,
        options={"num_warps": nw},
    )
    assert compiled_u.asm["cubin"]
    assert spills_u == 0


_TRELLIS_HASH_UNION_SM120_CASES = (
    (4096, 16, 2, False),
    (4096, 16, 2, True),
    (4096, 32, 4, True),
    (8192, 16, 2, True),
    (8192, 32, 4, False),
    (8192, 32, 4, True),
)
_TRELLIS_HASH_UNION_NVIDIA_CASES = [
    *(
        pytest.param(
            120,
            hash_cap,
            g_q,
            mask_words,
            has_win,
            id=f"sm120-cap{hash_cap}-gq{g_q}-mw{mask_words}-w{int(has_win)}",
        )
        for hash_cap, g_q, mask_words, has_win in _TRELLIS_HASH_UNION_SM120_CASES
    ),
    *(
        pytest.param(
            arch,
            hash_cap,
            g_q,
            mask_words,
            has_win,
            id=f"sm{arch}-cap{hash_cap}-gq{g_q}-mw{mask_words}-w{int(has_win)}",
        )
        for arch in (80, 89)
        for hash_cap, g_q, mask_words, has_win in ((4096, 16, 2, False), (8192, 32, 4, True))
    ),
]


@pytest.mark.parametrize(
    ("architecture", "hash_cap", "g_q", "mask_words", "has_win"),
    _TRELLIS_HASH_UNION_NVIDIA_CASES,
)
def test_trellis_kv_nvidia_hash_union_zero_spills(
    architecture: int,
    hash_cap: int,
    g_q: int,
    mask_words: int,
    has_win: bool,
) -> None:
    """Audit zero spills for the native SMEM lock-free hash-table sparse union builder."""
    target = GPUTarget("cuda", architecture, 32)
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
            attrs=_TRELLIS_KV_UNION_ATTRS,
        ),
        target=target,
        options={"num_warps": _trellis_nvidia_tuning.NVIDIA_SPARSE_UNION_HASH_WARPS},
    )
    assert compiled_h.asm["cubin"]
    assert spills_h == 0
    assert "atom.relaxed.cta.shared.cas.b32" in compiled_h.asm["ptx"]
    assert "atom.relaxed.cta.shared.or.b32" in compiled_h.asm["ptx"]
    assert "shfl.sync.up.b32" in compiled_h.asm["ptx"]


_TRELLIS_UNION_DECODE_SM120_CASES = (
    (256, 64, 4, True, True, False, 8, False, 1),
    (256, 64, 6, True, True, False, 8, False, 1),
    (256, 64, 4, True, True, False, 32, False, 1),
    (256, 8, 6, False, True, True, 8, True, 64),
    (128, 64, 4, True, True, False, 32, False, 1),
    (128, 64, 6, True, True, False, 8, False, 1),
    (128, 64, 6, True, True, False, 32, False, 1),
    (128, 8, 6, False, True, True, 8, True, 64),
    (128, 128, 6, True, True, False, 16, False, 1),
    (128, 128, 4, True, True, False, 32, False, 1),
    (128, 128, 6, True, True, False, 32, False, 1),
    (256, 128, 6, True, True, False, 16, False, 1),
    (256, 128, 4, True, True, False, 32, False, 1),
    (256, 128, 6, True, True, False, 32, False, 1),
)
_TRELLIS_UNION_DECODE_NVIDIA_CASES = [
    *(
        pytest.param(
            120,
            d,
            m,
            bpw,
            hum,
            spq,
            hwin,
            gq,
            is_fb,
            fb_mpad,
            id=f"sm120-d{d}-m{m}-k{bpw}-gq{gq}-{'fb' if is_fb else 'union'}",
        )
        for d, m, bpw, hum, spq, hwin, gq, is_fb, fb_mpad in _TRELLIS_UNION_DECODE_SM120_CASES
    ),
    # SM80 union rules cap at bm=64; cover D128/D256, MASK_WORDS=2/4, bpw=4/6, and MODE 0 fallback.
    pytest.param(80, 128, 64, 6, True, True, False, 32, False, 1, id="sm80-d128-m64-k6-gq32-union"),
    pytest.param(80, 128, 8, 6, False, True, True, 8, True, 64, id="sm80-d128-m8-k6-gq8-fb"),
    pytest.param(80, 256, 64, 6, True, True, False, 8, False, 1, id="sm80-d256-m64-k6-gq8-union"),
    pytest.param(80, 256, 64, 4, True, True, False, 32, False, 1, id="sm80-d256-m64-k4-gq32-union"),
    pytest.param(80, 256, 8, 6, False, True, True, 8, True, 64, id="sm80-d256-m8-k6-gq8-fb"),
    # SM89 covers bm=64 & bm=128 across D128/D256, MASK_WORDS=2/4, and MODE 0 fallback.
    pytest.param(89, 128, 64, 6, True, True, False, 32, False, 1, id="sm89-d128-m64-k6-gq32-union"),
    pytest.param(
        89, 128, 128, 6, True, True, False, 32, False, 1, id="sm89-d128-m128-k6-gq32-union"
    ),
    pytest.param(89, 256, 64, 6, True, True, False, 8, False, 1, id="sm89-d256-m64-k6-gq8-union"),
    pytest.param(
        89, 256, 128, 6, True, True, False, 32, False, 1, id="sm89-d256-m128-k6-gq32-union"
    ),
    pytest.param(89, 256, 8, 6, False, True, True, 8, True, 64, id="sm89-d256-m8-k6-gq8-fb"),
]


@pytest.mark.parametrize(
    (
        "architecture",
        "head_dim",
        "m_real",
        "bpw",
        "hum",
        "spq",
        "hwin",
        "gq",
        "is_fb",
        "fb_mpad",
    ),
    _TRELLIS_UNION_DECODE_NVIDIA_CASES,
)
def test_trellis_kv_nvidia_union_decode_and_fallback_zero_spills(
    architecture: int,
    head_dim: int,
    m_real: int,
    bpw: int,
    hum: bool,
    spq: bool,
    hwin: bool,
    gq: int,
    is_fb: bool,
    fb_mpad: int,
) -> None:
    """Audit zero spills for MODE 1 sparse union (MASK_WORDS=2 & 4) and MODE 0 overflow fallback."""
    target = GPUTarget("cuda", architecture, 32)
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(
        AcceleratorTarget("cuda", f"sm{architecture}")
    )
    assert arch is not None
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
        GluonASTSource(
            kern, _TRELLIS_KV_DECODE_SIG, constexprs=consts, attrs=_TRELLIS_KV_DECODE_ATTRS
        ),
        target=target,
        options=opts,
    )
    assert compiled.asm["cubin"]
    assert spills == 0


@pytest.mark.parametrize("architecture", [86, 121])
@pytest.mark.parametrize("kind", ["hash_union", "mask_words4_prefill"])
def test_trellis_kv_nvidia_sparse_union_hash_sm86_sm121_zero_spills(
    architecture: int, kind: str
) -> None:
    """Keep lightweight SM86/SM121 zero-spill smoke canaries for 64K hash and D256 k6 prefill."""
    target = GPUTarget("cuda", architecture, 32)
    if kind == "hash_union":
        compiled_h, spills_h = compile_with_spill_stores(
            GluonASTSource(
                _trellis_nvidia_kernels.build_sparse_union_hash_nvidia_kernel,
                _TRELLIS_KV_UNION_SIG,
                constexprs={
                    "G_Q": 32,
                    "HASH_CAP": 8192,
                    "MASK_WORDS": 4,
                    "SPARSE_PER_HEAD": True,
                    "H_KV": 4,
                    "HAS_Q_OFFSETS": True,
                    "HAS_WIN_LEFT": True,
                    "HAS_WIN_RIGHT": True,
                    "NUM_WARPS": _trellis_nvidia_tuning.NVIDIA_SPARSE_UNION_HASH_WARPS,
                    "BLKS4_PER_PAGE": 16,
                    "HAS_FROZEN_PAGE_CAP": True,
                },
                attrs=_TRELLIS_KV_UNION_ATTRS,
            ),
            target=target,
            options={"num_warps": _trellis_nvidia_tuning.NVIDIA_SPARSE_UNION_HASH_WARPS},
        )
        assert compiled_h.asm["cubin"]
        assert spills_h == 0
        return

    arch = _trellis_nvidia_tuning.resolve_arch_tuning(
        AcceleratorTarget("cuda", f"sm{architecture}")
    )
    assert arch is not None
    frozen = _trellis_nvidia_tuning.match_rule(arch.frozen.rules, head_dim=256, m=128)
    opts: dict[str, object] = {"num_warps": frozen.warps}
    if frozen.maxnreg is not None:
        opts["maxnreg"] = frozen.maxnreg
    kern = _select_trellis_decode_kernel(frozen)
    compiled, spills = compile_with_spill_stores(
        GluonASTSource(
            kern,
            _TRELLIS_KV_DECODE_SIG,
            constexprs={
                "GQA": 4,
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
                "HEAD_DIM": 256,
                "PAGE_TOK": 64,
                "K_BPW": 6,
                "V_BPW": 6,
                "HAS_UNION_MASK": True,
                "SPARSE_GROUP_Q": 32,
                "IS_FALLBACK_M0": False,
                "FALLBACK_M_PAD": 1,
                "HAS_FROZEN_PAGE_CAP": True,
            },
            attrs=_TRELLIS_KV_DECODE_ATTRS,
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


# Primary architectures (SM120 full bpw=4/5 matrix, SM89 all 4 cases across bpw=4/5,
# SM80 both causal Split-D & FULL_D256 across bpw=4/5) plus worst-case non-pow2 GQA=12
# smoke canaries on identical-ISA targets SM86 and SM121.
_TRELLIS_D256_QWEN4_CASES = [
    *(
        pytest.param(
            120,
            bpw,
            m_real,
            gqa,
            is_sparse,
            has_union,
            has_win_right,
            group_q,
            id=f"sm120-k{bpw}-m{m_real}-gqa{gqa}-{'union' if has_union else 'causal'}",
        )
        for bpw in (4, 5)
        for m_real, gqa, is_sparse, has_union, has_win_right, group_q in (
            (64, 8, False, False, True, 1),
            (128, 8, False, False, True, 1),
            (128, 8, True, True, False, 16),
            (128, 12, True, True, False, 10),
        )
    ),
    pytest.param(89, 5, 64, 8, False, False, True, 1, id="sm89-k5-m64-gqa8-causal"),
    pytest.param(89, 4, 128, 8, False, False, True, 1, id="sm89-k4-m128-gqa8-causal"),
    pytest.param(89, 4, 128, 8, True, True, False, 16, id="sm89-k4-m128-gqa8-union"),
    pytest.param(89, 5, 128, 12, True, True, False, 10, id="sm89-k5-m128-gqa12-union"),
    pytest.param(80, 4, 64, 8, False, False, True, 1, id="sm80-k4-m64-gqa8-causal"),
    pytest.param(80, 5, 128, 8, False, False, True, 1, id="sm80-k5-m128-gqa8-causal"),
    pytest.param(86, 5, 128, 12, True, True, False, 10, id="sm86-k5-m128-gqa12-union-smoke"),
    pytest.param(121, 5, 128, 12, True, True, False, 10, id="sm121-k5-m128-gqa12-union-smoke"),
]


@pytest.mark.parametrize(
    (
        "architecture",
        "bpw",
        "m_real",
        "gqa",
        "is_sparse",
        "has_union",
        "has_win_right",
        "group_q",
    ),
    _TRELLIS_D256_QWEN4_CASES,
)
def test_trellis_kv_nvidia_d256_qwen4_prefill_zero_spills(
    architecture: int,
    bpw: int,
    m_real: int,
    gqa: int,
    is_sparse: bool,
    has_union: bool,
    has_win_right: bool,
    group_q: int,
) -> None:
    """Verify Qwen4 D=256 causal-only and GQA=8/12 union prefill compile with zero spills."""
    target = GPUTarget("cuda", architecture, 32)
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(
        AcceleratorTarget("cuda", f"sm{architecture}")
    )
    assert arch is not None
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
        GluonASTSource(
            kern, _TRELLIS_KV_DECODE_SIG, constexprs=consts, attrs=_TRELLIS_KV_DECODE_ATTRS
        ),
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
    compiled, spills = compile_with_spill_stores(
        GluonASTSource(
            _trellis_nvidia_kernels.trellis_decode_m0_nvidia_kernel,
            _TRELLIS_KV_DECODE_SIG,
            constexprs=constants,
            attrs=_TRELLIS_KV_DECODE_ATTRS,
        ),
        target=target,
        options={"num_warps": frozen.warps, "maxnreg": frozen.maxnreg},
    )
    assert compiled.asm["cubin"]
    assert spills == 0


def test_trellis_kv_nvidia_compile_matrices_cover_arch_tunings() -> None:
    """Guard against silent drift when ARCH_TUNINGS rules are autotuned."""
    for arch_id in (80, 89, 120):
        arch = _trellis_nvidia_tuning.ARCH_TUNINGS[f"sm{arch_id}"]

        # 1. Every throughput encoder bpw (2..6) is covered on each primary architecture.
        expected_tp_keys = {
            _encoder_compile_key(
                bpw, _trellis_nvidia_tuning.match_throughput_encoder(arch.encoder, bpw=bpw)
            )
            for bpw in (2, 3, 4, 5, 6)
        }
        covered_tp_keys = {
            _encoder_compile_key(
                bpw, _trellis_nvidia_tuning.match_throughput_encoder(arch.encoder, bpw=bpw)
            )
            for a, _, bpw, _ in _TRELLIS_ENCODER_RAW_CASES
            if a == arch_id
        }
        assert covered_tp_keys == expected_tp_keys

        # 2. Every distinct NvidiaFrozenConfig rule is covered on its exact architecture.
        expected_frozen = {(r.d, _frozen_compile_key(r.cfg)) for r in arch.frozen.rules}
        covered_frozen = {
            (
                d,
                _frozen_compile_key(
                    _trellis_nvidia_tuning.match_rule(arch.frozen.rules, head_dim=d, m=m)
                ),
            )
            for a, _, d, m, *_ in _TRELLIS_DECODE_RAW_CASES
            if a == arch_id
        }
        assert covered_frozen == expected_frozen, (
            f"sm{arch_id} frozen decode matrix missed ARCH_TUNINGS rules: "
            f"{expected_frozen - covered_frozen}"
        )

        # 3. Every distinct TailConfig rule is covered on its exact architecture.
        expected_tail = {(r.d, r.cfg) for r in arch.tail.rules}
        covered_tail = {
            (d, _trellis_nvidia_tuning.match_rule(arch.tail.rules, head_dim=d, m=m))
            for a, d, m, _, _ in _TRELLIS_LIVE_TAIL_NVIDIA_RAW_CASES
            if a == arch_id
        }
        assert covered_tail == expected_tail

        # 4. Every distinct NvidiaReduceConfig tier is covered on its exact architecture.
        expected_reduce = {(r.cfg.block_s, r.cfg.warps) for r in arch.reduce.rules}
        covered_reduce = {
            (mode[4], mode[5]) for a, _, mode in _TRELLIS_REDUCE_NVIDIA_RAW_CASES if a == arch_id
        }
        assert expected_reduce <= covered_reduce

    # 5. Every distinct NvidiaEncoderConfig compile key in ARCH_TUNINGS is covered:
    #    - SM120 covers all of SM120's encoder rules directly.
    #    - SM80 and SM89 cover arch-unique rules directly and cover every SM8x rule across SM8x.
    covered_enc_by_arch: dict[int, set[tuple[int, int, int, int, int, bool, bool]]] = {
        80: set(),
        89: set(),
        120: set(),
    }
    for arch_id, _, bpw, _ in _TRELLIS_ENCODER_RAW_CASES:
        enc = _trellis_nvidia_tuning.match_throughput_encoder(
            _trellis_nvidia_tuning.ARCH_TUNINGS[f"sm{arch_id}"].encoder, bpw=bpw
        )
        covered_enc_by_arch[arch_id].add(_encoder_compile_key(bpw, enc))
    for arch_id, d, bpw, _, total_pairs, _, _ in _TRELLIS_SMALL_N_RAW_CASES:
        enc = _trellis_nvidia_tuning.match_encoder_rule(
            _trellis_nvidia_tuning.ARCH_TUNINGS[f"sm{arch_id}"].encoder,
            bpw=bpw,
            head_dim=d,
            total_pairs=total_pairs,
            num_sms=170,
        )
        covered_enc_by_arch[arch_id].add(_encoder_compile_key(bpw, enc))

    expected_sm120_enc = {
        _encoder_compile_key(r.bpw, r.cfg)
        for r in _trellis_nvidia_tuning.ARCH_TUNINGS["sm120"].encoder.rules
    }
    assert covered_enc_by_arch[120] == expected_sm120_enc
    expected_sm80_enc = {
        _encoder_compile_key(r.bpw, r.cfg)
        for r in _trellis_nvidia_tuning.ARCH_TUNINGS["sm80"].encoder.rules
    }
    expected_sm89_enc = {
        _encoder_compile_key(r.bpw, r.cfg)
        for r in _trellis_nvidia_tuning.ARCH_TUNINGS["sm89"].encoder.rules
    }
    assert (expected_sm80_enc - expected_sm89_enc) <= covered_enc_by_arch[80]
    assert (expected_sm89_enc - expected_sm80_enc) <= covered_enc_by_arch[89]
    assert (expected_sm80_enc | expected_sm89_enc) <= (
        covered_enc_by_arch[80] | covered_enc_by_arch[89]
    )
