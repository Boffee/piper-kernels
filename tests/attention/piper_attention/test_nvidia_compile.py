"""Offline smoke coverage after separating NVIDIA dense Piper execution."""

import re
import sys
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch
import triton
from _compile_matrix import arch_covering_params, dedupe_by_key, select_covering_cases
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
from piper_kernels.attention._piper import dispatch as _piper_dispatch
from piper_kernels.attention._piper import kernels as _piper_kernels
from piper_kernels.attention._piper._nvidia.kernels import piper_attention_nvidia_kernel
from piper_kernels.attention._piper.dispatch import select_execution_plan
from piper_kernels.attention._trellis_kv import kernels as _trellis_triton
from piper_kernels.attention._trellis_kv._nvidia import backend as _trellis_nvidia_backend
from piper_kernels.attention._trellis_kv._nvidia import kernels as _trellis_nvidia_kernels
from piper_kernels.attention._trellis_kv._nvidia import tuning as _trellis_nvidia_tuning
from piper_kernels.attention._trellis_kv.contracts import (
    TRELLIS_KV_CIRCULAR_OVERLAP_SPANS,
    AttentionInputs,
)

from ._trellis_compile_specs import (
    CONVROT_REDUCE_SIG,
    DECODE_ATTRS,
    DECODE_SIG,
    LIVE_TAIL_ATTRS,
    LIVE_TAIL_SIG,
    LIVE_TAIL_SPARSE_MODES,
    PREP_Q_ATTRS,
    PREP_Q_SIG,
    QUANT_ATTRS,
    QUANT_GROUPS_SIG,
    QUANT_STRIDE64_SIG,
    REDUCE_ATTRS,
    REDUCE_SIG,
    STAGE1_ATTRS,
    STAGE1_SIG,
    UNION_ATTRS,
    UNION_SIG,
    build_sig,
    decode_constexprs,
    div16_attrs,
    make_attention_inputs,
    reduce_constexprs,
    unique_tail_rule_probes,
)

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
        name: "i32" for name in piper_attention_nvidia_kernel.arg_names if name not in constants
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
    attrs = div16_attrs(piper_attention_nvidia_kernel.arg_names.index(name) for name in aligned)
    options = {"num_warps": 4, "num_stages": 1}
    if plan.max_registers is not None:
        options["maxnreg"] = plan.max_registers
    # Install only the compiler-stage rewrite; no device/driver probe is needed.
    monkeypatch.setattr(
        triton.knobs.runtime, "add_stages_inspection_hook", _MixedInt8StageHook(None)
    )
    compiled = triton.compile(
        GluonASTSource(piper_attention_nvidia_kernel, signature, constexprs=constants, attrs=attrs),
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
#   quantized_query=True at D128, where select_execution_plan ignores quantized_query).
# SM86 compiles identical PTX to SM89 and is covered by a dedicated smoke canary below.
_DENSE_WINDOW_MODES = (("none", False), ("causal", False), ("windowed", True))
_NVIDIA_GLUON_DENSE_CASES = [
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
    for arch in (80, 89, 120)
    for head_dim in (64, 128)
    for window_mode, store_lse in _DENSE_WINDOW_MODES
    for full_launch in ((True,) if arch == 80 else (False, True))
    for quantized_query in ((False, True) if arch != 80 and head_dim == 64 else (False,))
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


# Covering matrix instead of the 2x2x3x2 (24-case) Cartesian product: covers SM89/SM120,
# D64/D128, all 3 window modes, and both store_lse flags across every window mode and head_dim.
_NVIDIA_DENSE_SINK_CASES = arch_covering_params(
    (
        (64, "none", False),
        (64, "causal", True),
        (64, "windowed", False),
        (128, "none", True),
        (128, "causal", False),
        (128, "windowed", True),
    ),
    primary=120,
    canaries=(
        (89, (64, "none", True)),
        (89, (64, "windowed", True)),
        (89, (128, "causal", True)),
        (89, (128, "windowed", False)),
    ),
    id_fn=lambda a, c: f"sm{a}-d{c[0]}-{c[1]}-{'lse' if c[2] else 'nolse'}",
)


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
    constants = {"head_dim": head_dim}
    kernel = _piper_kernels.piper_quantize_value_k1024_kernel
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


def _merge_case_id(target: GPUTarget, case: tuple[int, bool, bool]) -> str:
    return (
        f"{target.backend}-{target.arch}-w{case[0]}-"
        f"{'contig' if case[1] else 'strided'}-{'sink' if case[2] else 'nosink'}"
    )


# Covering matrix across primary targets (SM80, SM89, SM120, gfx1201) plus worst-case
# smoke canaries on identical-ISA targets (SM86, SM121), replacing the 6x3x2x2 Cartesian
# sweep while preserving worst-case (num_waves=8, non-contiguous, has_sink=True) everywhere.
_MERGE_CORE_MODES = (
    (1, True, False),
    (1, False, True),
    (2, True, True),
    (2, False, False),
    (8, True, False),
    (8, False, True),
)
_MERGE_COMPILE_CASES = [
    *arch_covering_params(
        _MERGE_CORE_MODES,
        primary=GPUTarget("cuda", 120, 32),
        split=(GPUTarget("cuda", 89, 32), GPUTarget("cuda", 80, 32)),
        both=(-1,),
        canaries=(
            (GPUTarget("cuda", 86, 32), (8, False, True)),
            (GPUTarget("cuda", 121, 32), (8, False, True)),
        ),
        id_fn=_merge_case_id,
    ),
    *arch_covering_params(
        _MERGE_CORE_MODES,
        primary=GPUTarget("hip", "gfx1201", 32),
        canaries=((GPUTarget("hip", "gfx1201", 32), (8, False, False)),),
        id_fn=_merge_case_id,
    ),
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
            _piper_dispatch.compile_merge_attention_lse(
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


def _assert_nvidia_zero_spills(
    source: ASTSource | GluonASTSource,
    architecture: int,
    options: dict[str, object],
    *,
    expect_ptx: tuple[str, ...] = (),
    forbid_ptx: tuple[str, ...] = (),
    pdl_wait: bool | None = None,
    pdl_launch: bool | None = None,
):
    compiled, spills = compile_with_spill_stores(
        source,
        target=GPUTarget("cuda", architecture, 32),
        options=options,
    )
    assert compiled.asm["cubin"]
    assert spills == 0
    ptx = compiled.asm["ptx"]
    for snippet in expect_ptx:
        assert snippet in ptx
    for snippet in forbid_ptx:
        assert snippet not in ptx
    if pdl_wait is not None:
        assert ("griddepcontrol.wait" in ptx) == pdl_wait
    if pdl_launch is not None:
        assert ("griddepcontrol.launch_dependents" in ptx) == pdl_launch
    return compiled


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
    tp_keys = {
        _encoder_compile_key(
            b, _trellis_nvidia_tuning.match_throughput_encoder(arch.encoder, bpw=b)
        )
        for b in (2, 3, 4, 5, 6)
    }
    probes: dict[tuple[int, int, int, int, int, bool, bool], tuple[int, int, int]] = {}
    for rule in arch.encoder.rules:
        key = _encoder_compile_key(rule.bpw, rule.cfg)
        if key in tp_keys:
            continue
        pairs = rule.max_pps * num_sms if rule.max_pps is not None else 4096
        dim = next(
            (
                d
                for d in ((rule.d,) if rule.d is not None else (256, 128))
                if _trellis_nvidia_tuning.match_encoder_rule(
                    arch.encoder, bpw=rule.bpw, head_dim=d, total_pairs=pairs, num_sms=num_sms
                )
                == rule.cfg
            ),
            None,
        )
        assert dim is not None, f"Unreachable encoder rule on {arch_name}: {rule}"
        if key not in probes or (dim == 256 and probes[key][0] == 128):
            probes[key] = (dim, rule.bpw, pairs)
    return probes


def _build_small_n_encoder_cases() -> list[Any]:
    """Derive small-N encoder compile cases from ``ARCH_TUNINGS``."""
    sm120 = _small_n_encoder_probes("sm120")
    sm80 = _small_n_encoder_probes("sm80")
    sm89 = _small_n_encoder_probes("sm89")

    def _param(
        arch: int,
        key: tuple[int, int, int, int, int, bool, bool],
        d: int,
        bpw: int,
        pairs: int,
        pt: int = 64,
        fuse: bool = True,
    ):
        _, thr, st, grps, _, smem, dbuf = key
        tag = f"sm{arch}-{'smem' if smem else 'l2'}_d{d}_k{bpw}_t{thr}_s{st}_g{grps}_db{int(dbuf)}"
        return pytest.param(arch, d, bpw, pt, pairs, fuse, id=f"{tag}{'_pt4' if pt == 4 else ''}")

    params: list[Any] = [
        *(_param(120, k, *probe) for k, probe in sm120.items()),
        pytest.param(120, 256, 4, 4, 64, False, id="sm120-smem_d256_k4_pt4_single"),
    ]
    shared = [k for k in sm89 if k in sm80]
    for arch, key in (
        *((89, k) for k in sm89 if k not in sm80),
        *((80, k) for k in sm80 if k not in sm89),
        *((89 if i % 2 == 0 else 80, k) for i, k in enumerate(shared)),
    ):
        d, bpw, pairs = (sm89 if arch == 89 else sm80)[key]
        pt = 4 if (arch == 80 and key[5] and bpw == 4) else 64
        params.append(_param(arch, key, d, bpw, pairs, pt=pt, fuse=pt != 4))
    return params


_ENCODER_BASE_PTX = (
    "fma.rn.f16x2",
    "set.lt.u32.f16x2",
    "redux.sync.min.u32",
    "dp4a.s32.u32",
)


def _compile_trellis_encoder_nvidia(
    architecture: int,
    *,
    head_dim: int,
    bpw: int,
    page_tokens: int,
    enc: _trellis_nvidia_tuning.NvidiaEncoderConfig,
    fuse_kv: bool,
    extra_ptx: tuple[str, ...] = (),
):
    signature = build_sig(
        (
            ("*u32" if enc.pairs == 1 else "*u64", "w_pairs_ptr"),
            ("*u32" if (enc.smem_bp and enc.pairs == 1) else "*fp16", "x_rot_t_ptr"),
            ("*u32", "q0_h2_ptr bp_u32_ptr k_bs_ptr v_bs_ptr"),
            ("*fp32", "x_rms_ptr k_sc_ptr v_sc_ptr"),
            ("*i32", "page_ids_ptr"),
            (
                "i64",
                "k_bs_s0 k_sc_s0 v_bs_s0 v_sc_s0 w_side_stride x_rot_side_stride "
                "x_rms_side_stride num_grps_per_side total_tokens grid_slots",
            ),
            ("i32", "num_pool_pages kv_heads"),
        )
    )
    constants = {
        "PAGE_TOK": page_tokens,
        "T": head_dim,
        "L": 11,
        "K": bpw,
        "CAP": 1 << (11 - bpw),
        "NA": 1 << bpw,
        "SPAN": TRELLIS_KV_CIRCULAR_OVERLAP_SPANS[bpw],
        "WPB": (bpw * head_dim) // 32,
        "INV_SCALE": 256.0 / (147.800537109375 * 63),
        "IS_VALUE": True,
        "GROUPS_PER_CTA": enc.grps,
        "GRP_THREADS": enc.thr,
        "STATES_PER_TH": enc.st,
        "DOUBLE_BUF": enc.dbuf,
        "PAIRS_PER_GRP": enc.pairs,
        "USE_SMEM_BP": enc.smem_bp,
        "FUSE_KV": fuse_kv,
    }
    return _assert_nvidia_zero_spills(
        GluonASTSource(
            _trellis_nvidia_kernels.trellis_kv_viterbi_encode_paged_nvidia_kernel,
            signature,
            constexprs=constants,
            attrs=div16_attrs(range(10)),
        ),
        architecture,
        {"num_warps": (enc.grps * enc.thr) // 32},
        expect_ptx=(*_ENCODER_BASE_PTX, *extra_ptx),
    )


# Full throughput encoder matrix on SM120; on SM80 and SM89, auto-cover all 5 distinct
# throughput NvidiaEncoderConfig rules (bpw=2..6) across both head_dims and page_tokens=4/64.
_TRELLIS_ENCODER_FULL_CASES = (
    (128, 2, 64),
    (128, 3, 64),
    (128, 4, 64),
    (128, 5, 64),
    (128, 6, 64),
    (256, 4, 4),
    (256, 2, 64),
    (256, 4, 64),
    (256, 6, 64),
    (128, 4, 4),
)
_TRELLIS_ENCODER_SM8X_CASES = select_covering_cases(
    _TRELLIS_ENCODER_FULL_CASES,
    lambda c: c[1],
    prefer_new=lambda c: (c[0], c[2]),
)
_TRELLIS_ENCODER_CASES = arch_covering_params(
    _TRELLIS_ENCODER_FULL_CASES,
    primary=120,
    canaries=[(a, c) for a in (80, 89) for c in _TRELLIS_ENCODER_SM8X_CASES],
    id_fn=lambda a, c: f"sm{a}-d{c[0]}-k{c[1]}-pt{c[2]}",
)


@pytest.mark.parametrize(
    ("architecture", "head_dim", "bpw", "page_tokens"),
    _TRELLIS_ENCODER_CASES,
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
    enc = _trellis_nvidia_tuning.match_throughput_encoder(arch.encoder, bpw=bpw)
    expected_stg = "st.global.v2.u32" if bpw in (2, 6) else "st.global.v4.u32"
    _compile_trellis_encoder_nvidia(
        architecture,
        head_dim=head_dim,
        bpw=bpw,
        page_tokens=page_tokens,
        enc=enc,
        fuse_kv=True,
        extra_ptx=(expected_stg,),
    )


_TRELLIS_SMALL_N_CASES = _build_small_n_encoder_cases()


@pytest.mark.parametrize(
    ("architecture", "head_dim", "bpw", "page_tokens", "total_pairs", "fuse_kv"),
    _TRELLIS_SMALL_N_CASES,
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
    enc = _trellis_nvidia_tuning.match_encoder_rule(
        arch.encoder,
        bpw=bpw,
        head_dim=head_dim,
        total_pairs=total_pairs,
        num_sms=170,
    )
    assert enc.pairs == 1
    _compile_trellis_encoder_nvidia(
        architecture,
        head_dim=head_dim,
        bpw=bpw,
        page_tokens=page_tokens,
        enc=enc,
        fuse_kv=fuse_kv,
        extra_ptx=("ld.shared.b16",) if enc.smem_bp else (),
    )


def _select_trellis_decode_kernel(frozen: _trellis_nvidia_tuning.NvidiaFrozenConfig):
    if isinstance(frozen, _trellis_nvidia_tuning.NvidiaDecodeM0Config):
        return _trellis_nvidia_kernels.trellis_kv_decode_m0_nvidia_kernel
    if isinstance(frozen, _trellis_nvidia_tuning.NvidiaPrefillM1WSConfig):
        return _trellis_nvidia_kernels.trellis_kv_prefill_m1_ws_nvidia_kernel
    return _trellis_nvidia_kernels.trellis_kv_prefill_m1_nvidia_kernel


def _compile_trellis_decode_nvidia(
    architecture: int,
    *,
    head_dim: int,
    m_real: int,
    k_bpw: int,
    v_bpw: int | None = None,
    m0_pdl: bool = False,
    expect_ptx: tuple[str, ...] = (),
    **const_overrides: object,
):
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(
        AcceleratorTarget("cuda", f"sm{architecture}")
    )
    assert arch is not None
    frozen = _trellis_nvidia_tuning.match_rule(arch.frozen.rules, head_dim=head_dim, m=m_real)
    consts = decode_constexprs(
        head_dim=head_dim,
        block_m=frozen.bm,
        k_bpw=k_bpw,
        v_bpw=k_bpw if v_bpw is None else v_bpw,
        NUM_WARPS=frozen.warps,
        **const_overrides,
    )
    if isinstance(frozen, _trellis_nvidia_tuning.NvidiaDecodeM0Config):
        consts["PDL_WAIT"] = m0_pdl
        consts["PDL_LAUNCH_DEPENDENTS"] = m0_pdl
    options: dict[str, object] = {"num_warps": frozen.warps}
    if frozen.maxnreg is not None:
        options["maxnreg"] = frozen.maxnreg
    compiled = _assert_nvidia_zero_spills(
        GluonASTSource(
            _select_trellis_decode_kernel(frozen),
            DECODE_SIG,
            constexprs=consts,
            attrs=DECODE_ATTRS,
        ),
        architecture,
        options,
        expect_ptx=expect_ptx,
    )
    return compiled, frozen


# Full 28-case decode/prefill matrix on SM120 (NvidiaPrefillM1WSConfig + PDL + M0); on SM80 and
# SM89, auto-select a minimal covering subset spanning every distinct NvidiaFrozenConfig rule per
# arch (including SM89's m=32 4-warp MODE 0 rule), all k_bpw=2..6, mixed k5v3, and sparse/win/pt4.
type _DecodeCase = tuple[int, int, int, int, bool, bool, bool, int]
_TRELLIS_DECODE_FULL_CASES: tuple[_DecodeCase, ...] = (
    (128, 8, 4, 4, False, False, False, 64),
    (128, 8, 4, 4, True, False, False, 4),
    (128, 8, 5, 5, False, False, True, 64),
    (128, 8, 6, 6, False, False, False, 64),
    (128, 8, 6, 6, False, False, True, 64),
    (128, 12, 6, 6, False, False, True, 64),
    (128, 8, 2, 2, True, False, False, 64),
    (128, 32, 4, 4, False, False, False, 64),
    (128, 64, 5, 5, False, False, True, 64),
    (128, 64, 6, 6, False, False, True, 64),
    (128, 128, 4, 4, False, False, True, 64),
    (128, 128, 5, 3, False, False, True, 64),
    (128, 128, 6, 6, False, False, False, 64),
    (256, 8, 5, 5, False, False, True, 64),
    (256, 8, 6, 6, False, False, True, 64),
    (256, 8, 4, 4, True, True, True, 64),
    (256, 8, 4, 4, True, False, False, 4),
    (256, 12, 6, 6, True, True, True, 64),
    (256, 32, 4, 4, True, True, True, 64),
    (256, 64, 3, 3, False, False, True, 64),
    (256, 64, 5, 5, False, False, True, 64),
    (256, 64, 6, 6, False, False, True, 64),
    (256, 128, 2, 2, False, False, False, 64),
    (256, 128, 4, 4, False, False, True, 64),
    (256, 128, 4, 4, True, False, False, 4),
    (256, 128, 5, 3, False, False, True, 64),
    (256, 128, 6, 6, False, False, False, 64),
    (256, 128, 6, 6, False, False, True, 64),
)


def _sm8x_decode_cases(arch_id: int) -> list[_DecodeCase]:
    rules = _trellis_nvidia_tuning.ARCH_TUNINGS[f"sm{arch_id}"].frozen.rules
    rule_cases = select_covering_cases(
        _TRELLIS_DECODE_FULL_CASES,
        lambda c: (
            c[0],
            _frozen_compile_key(_trellis_nvidia_tuning.match_rule(rules, head_dim=c[0], m=c[1])),
        ),
        prefer_new=lambda c: (c[2] != c[3], c[7] == 4, c[4], c[5], c[6]),
    )
    covered_k = {c[2] for c in rule_cases}
    extra_k = [
        c
        for c in select_covering_cases(reversed(_TRELLIS_DECODE_FULL_CASES), lambda c: c[2])
        if c[2] not in covered_k
    ]
    return dedupe_by_key((*rule_cases, *extra_k), lambda c: c)


def _decode_case_id(arch: int, c: _DecodeCase) -> str:
    d, m, k, v, sp, pq, win, pt = c
    kv = f"k{k}" if k == v else f"k{k}v{v}"
    flags = "".join(
        tag for on, tag in ((sp, "_sp"), (pq, "_pq"), (win, "_win"), (pt != 64, f"_pt{pt}")) if on
    )
    return f"sm{arch}-d{d}-m{m}-{kv}{flags}"


_TRELLIS_DECODE_CASES = arch_covering_params(
    _TRELLIS_DECODE_FULL_CASES,
    primary=120,
    canaries=[(a, c) for a in (80, 89) for c in _sm8x_decode_cases(a)],
    id_fn=_decode_case_id,
)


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
    _TRELLIS_DECODE_CASES,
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
    compiled, frozen = _compile_trellis_decode_nvidia(
        architecture,
        head_dim=head_dim,
        m_real=m_real,
        k_bpw=k_bpw,
        v_bpw=v_bpw,
        m0_pdl=architecture >= 100,
        expect_ptx=(".s32.s8.s8.s32", ".s32.u8.s8.s32", "ld.global.cs."),
        GQA=m_real if per_query else 4,
        PACK_GQA=True if per_query else (m_real < 64),
        HAS_PAGE_TABLE=page_tokens != 4,
        IS_SPARSE_BLK4=sparse,
        SPARSE_PER_HEAD=sparse,
        SPARSE_PER_QUERY=per_query,
        HAS_Q_OFFSETS=sparse and windowed,
        HAS_WIN_LEFT=windowed,
        HAS_WIN_RIGHT=windowed,
        HAS_TAIL_LEN=windowed and not sparse,
        PAGE_TOK=page_tokens,
        HAS_FROZEN_PAGE_CAP=sparse,
    )
    ptx = compiled.asm["ptx"]
    if isinstance(frozen, _trellis_nvidia_tuning.NvidiaDecodeM0Config):
        assert ("griddepcontrol.wait" in ptx) == (architecture >= 100)
        assert ("griddepcontrol.launch_dependents" in ptx) == (architecture >= 100)
    else:
        assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in ptx
        assert "st.shared.v4.u32" in ptx
        if isinstance(frozen, _trellis_nvidia_tuning.NvidiaPrefillM1WSConfig):
            assert "setmaxnreg." in ptx
            assert "mbarrier.try_wait." in ptx


# Derive live-tail probes directly from ARCH_TUNINGS so autotuning updates never escape coverage:
# - SM120 compiles every distinct (head_dim, TailConfig) rule across all 3 sparse modes.
# - SM80 and SM89 compile every distinct (head_dim, TailConfig) rule while rotating sparse modes.
_TRELLIS_LIVE_TAIL_CASES = arch_covering_params(
    [
        (d, m, st, pq)
        for d, m in unique_tail_rule_probes(
            _trellis_nvidia_tuning.ARCH_TUNINGS["sm120"].tail.rules,
            _trellis_nvidia_tuning.match_rule,
        )
        for st, pq in LIVE_TAIL_SPARSE_MODES
    ],
    primary=120,
    canaries=[
        (a, (d, m, *LIVE_TAIL_SPARSE_MODES[i % 3]))
        for a in (80, 89)
        for i, (d, m) in enumerate(
            unique_tail_rule_probes(
                _trellis_nvidia_tuning.ARCH_TUNINGS[f"sm{a}"].tail.rules,
                _trellis_nvidia_tuning.match_rule,
            )
        )
    ],
    id_fn=lambda a, c: f"sm{a}-d{c[0]}-m{c[1]}-st{int(c[2])}-pq{int(c[3])}",
)


@pytest.mark.parametrize(
    ("architecture", "head_dim", "m_real", "sparse_tail", "sparse_pq"),
    _TRELLIS_LIVE_TAIL_CASES,
)
def test_trellis_kv_nvidia_live_tail_zero_spills(
    architecture: int,
    head_dim: int,
    m_real: int,
    sparse_tail: bool,
    sparse_pq: bool,
) -> None:
    arch = _trellis_nvidia_tuning.resolve_arch_tuning(
        AcceleratorTarget("cuda", f"sm{architecture}")
    )
    assert arch is not None
    tail = _trellis_nvidia_tuning.match_rule(arch.tail.rules, head_dim=head_dim, m=m_real)
    _assert_nvidia_zero_spills(
        ASTSource(
            _trellis_triton.trellis_kv_live_tail_attn_kernel,
            LIVE_TAIL_SIG,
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
            attrs=LIVE_TAIL_ATTRS,
        ),
        architecture,
        {"num_warps": tail.warps, "num_stages": tail.stages},
    )


_TRELLIS_PREP_Q_MODES = (
    (128, True, False, False, False, False),
    (128, True, False, False, False, True),
    (128, True, True, False, False, True),
    (128, True, True, True, False, False),
    (128, True, True, True, True, True),
    (128, False, True, True, True, True),
    (256, True, False, False, False, True),
    (256, True, True, True, True, True),
)
_TRELLIS_PREP_Q_CASES = arch_covering_params(
    _TRELLIS_PREP_Q_MODES,
    primary=120,
    canaries=[(a, _TRELLIS_PREP_Q_MODES[i]) for a in (80, 89) for i in (1, 5, 7)],
    id_fn=lambda a, c: (
        f"sm{a}-d{c[0]}-q{int(c[1])}-tm{int(c[2])}-pq{int(c[3])}-ph{int(c[4])}-z{int(c[5])}"
    ),
)


@pytest.mark.parametrize(
    ("architecture", "head_dim", "has_q", "has_tm", "spq", "sph", "zero_done"),
    _TRELLIS_PREP_Q_CASES,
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
    pdl = architecture >= 100
    _assert_nvidia_zero_spills(
        ASTSource(
            _trellis_triton.trellis_kv_prep_query_int8_kernel,
            PREP_Q_SIG,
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
            attrs=PREP_Q_ATTRS,
        ),
        architecture,
        {"num_warps": 1},
        pdl_launch=pdl and has_q,
    )


_TRELLIS_STAGE1_CASES = arch_covering_params(
    [
        (d, fpq, mpq, fgq)
        for d in (128, 256)
        for fpq, mpq, fgq in ((False, 1, 1), (True, 8, 1), (True, 64, 8))
    ],
    primary=120,
    canaries=(
        (80, (128, False, 1, 1)),
        (80, (256, True, 64, 8)),
        (89, (128, True, 8, 1)),
        (89, (256, True, 64, 8)),
    ),
    id_fn=lambda a, c: f"sm{a}-d{c[0]}-fpq{int(c[1])}-gq{c[3]}",
)


@pytest.mark.parametrize(
    ("architecture", "head_dim", "frozen_per_query", "m_pad_per_q", "frozen_group_q"),
    _TRELLIS_STAGE1_CASES,
)
def test_trellis_kv_nvidia_split_kv_stage1_zero_spills(
    architecture: int,
    head_dim: int,
    frozen_per_query: bool,
    m_pad_per_q: int,
    frozen_group_q: int,
) -> None:
    pdl = architecture >= 100
    _assert_nvidia_zero_spills(
        ASTSource(
            _trellis_triton.trellis_kv_split_reduce_stage1_kernel,
            STAGE1_SIG,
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
            attrs=STAGE1_ATTRS,
        ),
        architecture,
        {"num_warps": 4},
        pdl_launch=pdl,
    )


type _NvidiaReduceMode = tuple[bool, int, int, bool, int, int, bool, bool, bool]
_TRELLIS_REDUCE_MODES: tuple[_NvidiaReduceMode, ...] = (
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
_TRELLIS_REDUCE_CASES = arch_covering_params(
    [(d, m) for d in (128, 256) for m in _TRELLIS_REDUCE_MODES],
    primary=120,
    canaries=[
        (a, (d, _TRELLIS_REDUCE_MODES[i]))
        for a in (80, 89)
        for d, i in ((128, 3), (128, 7), (256, 8), (256, 10))
    ],
    id_fn=lambda a, c: (
        f"sm{a}-d{c[0]}-bs{c[1][4]}-nw{c[1][5]}-fpq{int(c[1][0])}-"
        f"flat{int(c[1][3])}-g{int(c[1][6])}-ft{int(c[1][7])}-fr{int(c[1][8])}"
    ),
)


@pytest.mark.parametrize(("architecture", "head_dim", "mode"), _TRELLIS_REDUCE_CASES)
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
    _assert_nvidia_zero_spills(
        ASTSource(
            _trellis_triton.trellis_kv_split_reduce_unrotate_kernel,
            REDUCE_SIG,
            constexprs=reduce_constexprs(
                backend="cuda",
                head_dim=head_dim,
                block_s=block_s,
                fused_tail=fused_tail,
                GQA=4,
                HAS_FROZEN=has_frozen,
                FROZEN_PER_QUERY=frozen_per_query,
                M_PAD_PER_Q=m_pad_per_q,
                FROZEN_GROUP_Q=frozen_group_q,
                FROZEN_FLAT=frozen_flat,
                HAS_GATE=has_gate,
                PDL_WAIT=(frozen_flat or fused_tail) and (architecture >= 100),
            ),
            attrs=REDUCE_ATTRS,
        ),
        architecture,
        {"num_warps": nw},
    )


_TRELLIS_QUANT_GROUPS_CASES = arch_covering_params(
    ((128, 16), (128, 32), (256, 32), (256, 16)),
    primary=120,
    split=(80, 89),
    id_fn=lambda a, c: f"sm{a}-d{c[0]}-hp{c[1]}",
)


@pytest.mark.parametrize(("architecture", "head_dim", "heads_pad"), _TRELLIS_QUANT_GROUPS_CASES)
def test_trellis_kv_nvidia_quantize_convrot_groups_zero_spills(
    architecture: int, head_dim: int, heads_pad: int
) -> None:
    """Audit zero spills and SM12x PDL PTX for parallel 1-CTA/head ConvRot quantize."""
    pdl = architecture >= 100
    _assert_nvidia_zero_spills(
        ASTSource(
            _trellis_triton.trellis_kv_quantize_convrot_groups_kernel,
            QUANT_GROUPS_SIG,
            constexprs={
                "NUM_HEADS_PAD": heads_pad,
                "D": head_dim,
                "ACCEL_BACKEND": "cuda",
                "RECIP_SCALE": False,
                "PDL_WAIT": pdl,
                "PDL_LAUNCH_DEPENDENTS": pdl,
                "PDL_MAX_GRID_X": 128,
            },
            attrs=QUANT_ATTRS,
        ),
        architecture,
        {"num_warps": 1},
        pdl_wait=pdl,
        pdl_launch=pdl,
    )


_TRELLIS_QUANT_STRIDE64_CASES = arch_covering_params(
    ((1, 2, False), (8, 4, False), (16, 8, True)),
    primary=120,
    split=(80, 89),
    both=(-1,),
    id_fn=lambda a, c: f"sm{a}-g{c[0]}-nw{c[1]}-{'static' if c[2] else 'dyn'}",
)


@pytest.mark.parametrize(
    ("architecture", "groups_pad", "nw", "static_scale"),
    _TRELLIS_QUANT_STRIDE64_CASES,
)
def test_trellis_kv_nvidia_quantize_convrot_stride64_zero_spills(
    architecture: int, groups_pad: int, nw: int, static_scale: bool
) -> None:
    """Audit zero spills and SM12x PDL PTX for zero-SMEM D=128 stride-64 H4 quantize."""
    pdl = architecture >= 100
    _assert_nvidia_zero_spills(
        ASTSource(
            _trellis_triton.trellis_kv_quantize_convrot_stride64_kernel,
            QUANT_STRIDE64_SIG,
            constexprs={
                "NUM_GROUPS_PAD": groups_pad,
                "HAS_STATIC_SCALE": static_scale,
                "ACCEL_BACKEND": "cuda",
                "RECIP_SCALE": False,
                "PDL_WAIT": pdl,
                "PDL_LAUNCH_DEPENDENTS": pdl,
                "PDL_MAX_GRID_X": 8,
            },
            attrs=QUANT_ATTRS,
        ),
        architecture,
        {"num_warps": nw},
        pdl_wait=pdl,
        pdl_launch=pdl,
    )


_TRELLIS_CONVROT_REDUCE_MODES = (
    (16, False, 32, 4, False, False, True),
    (64, False, 32, 4, False, True, True),
    (256, False, 32, 4, False, False, True),
    (256, False, 32, 4, False, True, True),
    (256, False, 8, 2, True, True, True),
    (256, True, 32, 4, False, True, True),
    (256, False, 4, 1, False, True, False),
)
# Representative SM80/SM89 subsets cover D128 (gs=64 and stride-64 gs=256), D256 (gs=16/256),
# static vs dynamic scale, frozen_flat, fused_tail, and tail-only paths.
_TRELLIS_CONVROT_REDUCE_CASES = arch_covering_params(
    [(d, *m) for d in (128, 256) for m in _TRELLIS_CONVROT_REDUCE_MODES],
    primary=120,
    canaries=[
        *(
            (80, (d, *_TRELLIS_CONVROT_REDUCE_MODES[i]))
            for d, i in ((128, 5), (128, 6), (256, 0), (256, 4))
        ),
        *(
            (89, (d, *_TRELLIS_CONVROT_REDUCE_MODES[i]))
            for d, i in ((128, 3), (128, 1), (256, 5), (256, 6))
        ),
    ],
    id_fn=lambda a, c: (
        f"sm{a}-d{c[0]}-gs{c[1]}-st{int(c[2])}-bs{c[3]}-flat{int(c[5])}-ft{int(c[6])}-fr{int(c[7])}"
    ),
)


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
    _TRELLIS_CONVROT_REDUCE_CASES,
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
    pdl = architecture >= 100
    pdl_wait = (frozen_flat or (has_frozen and fused_tail)) and pdl
    _assert_nvidia_zero_spills(
        ASTSource(
            _trellis_triton.trellis_kv_split_reduce_unrotate_kernel,
            CONVROT_REDUCE_SIG,
            constexprs=reduce_constexprs(
                backend="cuda",
                head_dim=head_dim,
                block_s=block_s,
                fused_tail=fused_tail,
                HAS_FROZEN=has_frozen,
                FROZEN_PER_QUERY=has_frozen and (not frozen_flat),
                M_PAD_PER_Q=16,
                FROZEN_GROUP_Q=8,
                FROZEN_FLAT=frozen_flat,
                CONVROT_H4_GROUPS=min(gs, head_dim),
                NEEDS_STRIDE64=(gs == 256) and (head_dim == 128),
                HAS_STATIC_SCALE=static_scale,
                PDL_WAIT=pdl_wait,
                PDL_LAUNCH_DEPENDENTS=pdl,
                PDL_MAX_GRID_X=128,
            ),
            attrs=REDUCE_ATTRS,
        ),
        architecture,
        {"num_warps": nw},
        forbid_ptx=("atom.global.",),
        pdl_wait=pdl_wait,
        pdl_launch=pdl,
    )


_TRELLIS_BITONIC_UNION_MODES = (
    (True, 8, 4096, 16, False),
    (True, 8, 4096, 16, True),
    (False, 8, 1024, 4, True),
    (False, 32, 4096, 16, True),
    (True, 16, 8192, 16, False),
    (True, 16, 8192, 16, True),
    (False, 32, 8192, 16, True),
)
# SM80 caps bitonic union pad at 4096; SM89 supports both 4096 and 8192 pads.
_TRELLIS_BITONIC_UNION_CASES = arch_covering_params(
    _TRELLIS_BITONIC_UNION_MODES,
    primary=120,
    canaries=[
        *((80, _TRELLIS_BITONIC_UNION_MODES[i]) for i in (0, 2, 3)),
        *((89, _TRELLIS_BITONIC_UNION_MODES[i]) for i in (1, 4, 6)),
    ],
    id_fn=lambda a, c: f"sm{a}-pq{int(c[0])}-gq{c[1]}-n{c[2]}-w{int(c[4])}",
)


@pytest.mark.parametrize(
    ("architecture", "spq", "g_q", "n_pad", "nw", "has_win"),
    _TRELLIS_BITONIC_UNION_CASES,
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
    _assert_nvidia_zero_spills(
        ASTSource(
            _trellis_triton.trellis_kv_sparse_block_union_kernel,
            UNION_SIG,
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
            attrs=UNION_ATTRS,
        ),
        architecture,
        {"num_warps": nw},
    )


def _compile_hash_union_nvidia(
    architecture: int,
    *,
    hash_cap: int,
    g_q: int,
    mask_words: int,
    has_win: bool,
    expect_ptx: tuple[str, ...] = (),
):
    warps = _trellis_nvidia_tuning.NVIDIA_SPARSE_UNION_HASH_WARPS
    return _assert_nvidia_zero_spills(
        GluonASTSource(
            _trellis_nvidia_kernels.trellis_kv_sparse_union_hash_nvidia_kernel,
            UNION_SIG,
            constexprs={
                "G_Q": g_q,
                "HASH_CAP": hash_cap,
                "MASK_WORDS": mask_words,
                "SPARSE_PER_HEAD": True,
                "H_KV": 4,
                "HAS_Q_OFFSETS": has_win,
                "HAS_WIN_LEFT": has_win,
                "HAS_WIN_RIGHT": has_win,
                "NUM_WARPS": warps,
                "BLKS4_PER_PAGE": 16,
                "HAS_FROZEN_PAGE_CAP": has_win,
            },
            attrs=UNION_ATTRS,
        ),
        architecture,
        {"num_warps": warps},
        expect_ptx=expect_ptx,
    )


_TRELLIS_HASH_UNION_MODES = (
    (4096, 16, 2, False),
    (4096, 16, 2, True),
    (4096, 32, 4, True),
    (8192, 16, 2, True),
    (8192, 32, 4, False),
    (8192, 32, 4, True),
)
_TRELLIS_HASH_UNION_CASES = arch_covering_params(
    _TRELLIS_HASH_UNION_MODES,
    primary=120,
    canaries=[(a, _TRELLIS_HASH_UNION_MODES[i]) for a in (80, 89) for i in (0, 5)],
    id_fn=lambda a, c: f"sm{a}-cap{c[0]}-gq{c[1]}-mw{c[2]}-w{int(c[3])}",
)


@pytest.mark.parametrize(
    ("architecture", "hash_cap", "g_q", "mask_words", "has_win"),
    _TRELLIS_HASH_UNION_CASES,
)
def test_trellis_kv_nvidia_hash_union_zero_spills(
    architecture: int,
    hash_cap: int,
    g_q: int,
    mask_words: int,
    has_win: bool,
) -> None:
    """Audit zero spills for the native SMEM lock-free hash-table sparse union builder."""
    _compile_hash_union_nvidia(
        architecture,
        hash_cap=hash_cap,
        g_q=g_q,
        mask_words=mask_words,
        has_win=has_win,
        expect_ptx=(
            "atom.relaxed.cta.shared.cas.b32",
            "atom.relaxed.cta.shared.or.b32",
            "shfl.sync.up.b32",
        ),
    )


_TRELLIS_UNION_DECODE_MODES = (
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
# SM80 union rules cap at bm=64; SM89 covers bm=64 & bm=128 across D128/D256, MASK_WORDS=2/4, fb.
_TRELLIS_UNION_DECODE_CASES = arch_covering_params(
    _TRELLIS_UNION_DECODE_MODES,
    primary=120,
    canaries=[
        *((80, _TRELLIS_UNION_DECODE_MODES[i]) for i in (6, 7, 1, 2, 3)),
        *((89, _TRELLIS_UNION_DECODE_MODES[i]) for i in (6, 10, 1, 13, 3)),
    ],
    id_fn=lambda a, c: f"sm{a}-d{c[0]}-m{c[1]}-k{c[2]}-gq{c[6]}-{'fb' if c[7] else 'union'}",
)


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
    _TRELLIS_UNION_DECODE_CASES,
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
    _compile_trellis_decode_nvidia(
        architecture,
        head_dim=head_dim,
        m_real=m_real,
        k_bpw=bpw,
        PACK_GQA=bool(spq or m_real < 64),
        IS_SPARSE_BLK4=True,
        SPARSE_PER_HEAD=True,
        SPARSE_PER_QUERY=spq,
        HAS_Q_OFFSETS=hwin,
        HAS_WIN_LEFT=hwin,
        HAS_WIN_RIGHT=hwin,
        HAS_UNION_MASK=hum,
        SPARSE_GROUP_Q=gq,
        IS_FALLBACK_M0=is_fb,
        FALLBACK_M_PAD=fb_mpad,
        HAS_FROZEN_PAGE_CAP=True,
    )


@pytest.mark.parametrize("architecture", [86, 121])
@pytest.mark.parametrize("kind", ["hash_union", "mask_words4_prefill"])
def test_trellis_kv_nvidia_sparse_union_hash_sm86_sm121_zero_spills(
    architecture: int, kind: str
) -> None:
    """Keep lightweight SM86/SM121 zero-spill smoke canaries for 64K hash and D256 k6 prefill."""
    if kind == "hash_union":
        _compile_hash_union_nvidia(architecture, hash_cap=8192, g_q=32, mask_words=4, has_win=True)
        return
    _compile_trellis_decode_nvidia(
        architecture,
        head_dim=256,
        m_real=128,
        k_bpw=6,
        GQA=4,
        IS_SPARSE_BLK4=True,
        SPARSE_PER_HEAD=True,
        SPARSE_PER_QUERY=True,
        HAS_UNION_MASK=True,
        SPARSE_GROUP_Q=32,
        HAS_FROZEN_PAGE_CAP=True,
    )


def test_trellis_kv_nvidia_prefill_split_k_do_not_specialize() -> None:
    """Keep split_k unspecialized so split_k=1 does not fold anti-spill zero_mask barriers."""
    for kernel in (
        _trellis_nvidia_kernels.trellis_kv_prefill_m1_nvidia_kernel,
        _trellis_nvidia_kernels.trellis_kv_prefill_m1_ws_nvidia_kernel,
    ):
        assert "split_k" in kernel.do_not_specialize


# Primary architectures (SM120 full bpw=4/5 matrix, SM89 all 4 cases across bpw=4/5,
# SM80 both causal Split-D & FULL_D256 across bpw=4/5) plus worst-case non-pow2 GQA=12
# smoke canaries on identical-ISA targets SM86 and SM121.
_TRELLIS_D256_QWEN4_MODES = (
    (64, 8, False, False, True, 1),
    (128, 8, False, False, True, 1),
    (128, 8, True, True, False, 16),
    (128, 12, True, True, False, 10),
)
_TRELLIS_D256_QWEN4_CASES = arch_covering_params(
    [(bpw, *m) for bpw in (4, 5) for m in _TRELLIS_D256_QWEN4_MODES],
    primary=120,
    canaries=(
        (89, (5, *_TRELLIS_D256_QWEN4_MODES[0])),
        (89, (4, *_TRELLIS_D256_QWEN4_MODES[1])),
        (89, (4, *_TRELLIS_D256_QWEN4_MODES[2])),
        (89, (5, *_TRELLIS_D256_QWEN4_MODES[3])),
        (80, (4, *_TRELLIS_D256_QWEN4_MODES[0])),
        (80, (5, *_TRELLIS_D256_QWEN4_MODES[1])),
        (86, (5, *_TRELLIS_D256_QWEN4_MODES[3])),
        (121, (5, *_TRELLIS_D256_QWEN4_MODES[3])),
    ),
    id_fn=lambda a, c: f"sm{a}-k{c[0]}-m{c[1]}-gqa{c[2]}-{'union' if c[4] else 'causal'}",
)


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
    compiled, _ = _compile_trellis_decode_nvidia(
        architecture,
        head_dim=256,
        m_real=m_real,
        k_bpw=bpw,
        GQA=gqa,
        IS_SPARSE_BLK4=is_sparse,
        SPARSE_PER_HEAD=is_sparse,
        SPARSE_PER_QUERY=is_sparse,
        HAS_WIN_RIGHT=has_win_right,
        HAS_UNION_MASK=has_union,
        SPARSE_GROUP_Q=group_q,
        HAS_FROZEN_PAGE_CAP=is_sparse,
    )
    assert compiled.metadata.shared <= 99 * 1024


def test_trellis_kv_nvidia_stage_config_pdl_and_stage1() -> None:
    """Verify NVIDIA SM8x/SM12x 1-shot plan owns PDL wiring, 2-stage reduce, and fused-tail cap."""
    inputs_cls = AttentionInputs
    sm120_be = _trellis_nvidia_backend.make_backend(
        _trellis_nvidia_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm120"))
    )
    sm89_be = _trellis_nvidia_backend.make_backend(
        _trellis_nvidia_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm89"))
    )

    # SM12x MODE 0 decode with fused small tail (32 pages -> eff_split_k=32):
    # prep -> frozen -> reduce PDL chain, no stage-1.
    sm12_fused = sm120_be.plan(
        make_attention_inputs(
            inputs_cls,
            max_pages=32,
            tail_cap=16,
            has_tail=True,
            active_pages_hint=32,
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
        make_attention_inputs(
            inputs_cls, max_pages=128, tail_cap=32, has_tail=True, active_pages_hint=128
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
        make_attention_inputs(
            inputs_cls,
            max_pages=128,
            active_pages_hint=128,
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
        make_attention_inputs(
            inputs_cls,
            tail_cap=16,
            has_frozen=False,
            has_tail=True,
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
    inputs_cls = AttentionInputs
    sm120_be = _trellis_nvidia_backend.make_backend(
        _trellis_nvidia_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm120"))
    )

    # 32K SMEM hash table (u_cap <= 2560), MODE 0 fallback guard rows, decode PDL disabled.
    sm12_hash32 = sm120_be.plan(
        make_attention_inputs(
            inputs_cls,
            seq_q=64,
            q_heads=8,
            max_pages=256,
            max_blocks=256,
            is_sparse=True,
            sparse_per_query=True,
            active_pages_hint=256,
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
        make_attention_inputs(
            inputs_cls,
            seq_q=64,
            q_heads=8,
            max_pages=512,
            max_blocks=1024,
            is_sparse=True,
            sparse_per_query=True,
            active_pages_hint=512,
        ),
        num_sms=170,
    )
    assert sm12_hash64.use_sparse_union is True
    assert sm12_hash64.hash_union is not None
    assert sm12_hash64.hash_union.kwargs["HASH_CAP"] == 8192

    # Above 64K SMEM hash cap: bitonic union (16-warp cap); ratio == group_q needs no fallback.
    sm12_bitonic_exact = sm120_be.plan(
        make_attention_inputs(
            inputs_cls,
            seq_q=64,
            max_pages=512,
            max_blocks=4096,
            is_sparse=True,
            sparse_per_query=True,
            active_pages_hint=512,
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
        make_attention_inputs(
            inputs_cls,
            seq_q=64,
            max_pages=512,
            max_blocks=2600,
            is_sparse=True,
            sparse_per_query=True,
            active_pages_hint=512,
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
    small_launch: Any = enc_small.launch
    assert type(small_launch).__name__ == "NvidiaEncoderLaunch"
    assert small_launch.smem_bp is True
    assert small_launch.pairs == 1
    assert small_launch.grid_ctas == enc_small.grid_ctas
    enc_large = sm120_be.plan_encoder_for_sms(
        bpw=4, head_dim=128, total_tokens=32768, fuse_kv=True, num_sms=170
    )
    assert enc_large.num_warps == 4
    assert 1 <= enc_large.grid_ctas <= 170 * 5
    large_launch: Any = enc_large.launch
    assert type(large_launch).__name__ == "NvidiaEncoderLaunch"
    assert large_launch.smem_bp is False
    assert large_launch.pairs == 4
    assert large_launch.grid_ctas == enc_large.grid_ctas


def test_trellis_kv_sparse_union_reconciles_with_shrunk_frozen_block_m() -> None:
    """Verify sparse-union grouping shrinks (or disables) when frozen rules pick a smaller bm."""
    sm86_arch = _trellis_nvidia_tuning.resolve_arch_tuning(AcceleratorTarget("cuda", "sm86"))
    assert sm86_arch is not None
    nv_t = _trellis_nvidia_tuning
    sparse_inp = make_attention_inputs(
        AttentionInputs,
        seq_q=16,
        head_dim=256,
        max_pages=256,
        max_blocks=256,
        is_sparse=True,
        sparse_per_query=True,
        active_pages_hint=256,
    )
    m0_cfg = nv_t.NvidiaDecodeM0Config(bm=16, warps=2, tile=32, ctas=4, maxnreg=255)
    m1_bm64 = nv_t.NvidiaPrefillM1Config(bm=64, warps=8, tile=64, ctas=1)
    m1_bm128 = nv_t.NvidiaPrefillM1Config(bm=128, warps=8, tile=64, ctas=1)

    def _plan_with_rules(rules: tuple[nv_t.Rule[nv_t.NvidiaFrozenConfig], ...]):
        arch = replace(sm86_arch, frozen=replace(sm86_arch.frozen, rules=rules))
        return _trellis_nvidia_backend.make_backend(arch).plan(sparse_inp, num_sms=82)

    # Tuned FROZEN_RULES picks bm=64 at d=256, m=128 while union wants group_q=16, block_m=128.
    plan = _plan_with_rules((nv_t.Rule(d=256, max_m=16, cfg=m0_cfg), nv_t.Rule(d=256, cfg=m1_bm64)))
    assert plan.use_sparse_union is True
    assert plan.frozen_pass is not None
    assert plan.frozen_pass.block_m == 64
    assert plan.frozen_group_q == 8
    assert plan.frozen_group_q * plan.gqa <= plan.frozen_pass.block_m
    assert plan.n_union_groups == 2

    # If FROZEN_RULES only yields MODE 0 (bm=16), union disables cleanly and runs per-query.
    m0_plan = _plan_with_rules((nv_t.Rule(d=256, cfg=m0_cfg),))
    assert m0_plan.use_sparse_union is False
    assert m0_plan.hash_union is None
    assert m0_plan.frozen_pass is not None
    assert m0_plan.frozen_pass.block_m == 16

    # If low-M (m=8) picks prefill bm=64 while m=1 has MODE 0 bm=16, fallback still stays MODE 0.
    fb_plan = _plan_with_rules(
        (
            nv_t.Rule(d=256, max_m=1, cfg=m0_cfg),
            nv_t.Rule(d=256, max_m=64, cfg=m1_bm64),
            nv_t.Rule(d=256, cfg=m1_bm128),
        )
    )
    assert fb_plan.use_sparse_union is True
    assert fb_plan.fallback_pass is not None
    assert fb_plan.fallback_pass.block_m == 16
    assert (
        fb_plan.fallback_pass.kernel is _trellis_nvidia_kernels.trellis_kv_decode_m0_nvidia_kernel
    )

    # If FROZEN_RULES has zero MODE 0 rules at all, union with overflow disables safely.
    no_m0_plan = _plan_with_rules((nv_t.Rule(d=256, cfg=m1_bm128),))
    assert no_m0_plan.use_sparse_union is False
    assert no_m0_plan.hash_union is None
    assert no_m0_plan.fallback_pass is None


@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_nvidia_decode_m0_multi_block_per_query_zero_spills(head_dim: int) -> None:
    """Verify MODE 0 sparse per-query with GQA > 16 (M_BLOCKS_PER_Q > 1) compiles cleanly."""
    _, frozen = _compile_trellis_decode_nvidia(
        120,
        head_dim=head_dim,
        m_real=8,
        k_bpw=4,
        m0_pdl=True,
        GQA=24,
        IS_SPARSE_BLK4=True,
        SPARSE_PER_HEAD=True,
        SPARSE_PER_QUERY=True,
        HAS_FROZEN_PAGE_CAP=True,
    )
    assert isinstance(frozen, _trellis_nvidia_tuning.NvidiaDecodeM0Config)


def test_trellis_kv_nvidia_compile_matrices_cover_arch_tunings() -> None:
    """Guard against silent drift when ARCH_TUNINGS rules are autotuned."""
    nv_t = _trellis_nvidia_tuning
    for a in (80, 89, 120):
        arch = nv_t.ARCH_TUNINGS[f"sm{a}"]
        assert {p.values[2] for p in _TRELLIS_ENCODER_CASES if p.values[0] == a} == {2, 3, 4, 5, 6}
        assert {(r.d, _frozen_compile_key(r.cfg)) for r in arch.frozen.rules} == {
            (
                p.values[1],
                _frozen_compile_key(
                    nv_t.match_rule(arch.frozen.rules, head_dim=p.values[1], m=p.values[2])
                ),
            )
            for p in _TRELLIS_DECODE_CASES
            if p.values[0] == a
        }
        assert {(r.d, r.cfg) for r in arch.tail.rules} == {
            (p.values[1], nv_t.match_rule(arch.tail.rules, head_dim=p.values[1], m=p.values[2]))
            for p in _TRELLIS_LIVE_TAIL_CASES
            if p.values[0] == a
        }
        assert {(r.cfg.block_s, r.cfg.warps) for r in arch.reduce.rules} <= {
            (p.values[2][4], p.values[2][5]) for p in _TRELLIS_REDUCE_CASES if p.values[0] == a
        }
    # Small-N encoder cases derive from ARCH_TUNINGS; verify SM120/SM8x coverage is populated.
    assert {p.values[0] for p in _TRELLIS_SMALL_N_CASES} == {80, 89, 120}
