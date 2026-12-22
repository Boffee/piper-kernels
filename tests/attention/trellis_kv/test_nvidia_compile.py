"""Offline NVIDIA compile coverage for Trellis KV kernels."""

import sys
from dataclasses import replace
from typing import Any

import pytest
from _compile_matrix import arch_covering_params, dedupe_by_key, select_covering_cases
from _compile_resources import assert_warp32_lane_layout, cuda_target
from _nvidia_resources import compile_with_spill_stores
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._trellis_kv import kernels as _trellis_triton
from piper_kernels.attention._trellis_kv._nvidia import backend as _nv_be
from piper_kernels.attention._trellis_kv._nvidia import kernels as _nv_k
from piper_kernels.attention._trellis_kv._nvidia import tuning as _nv_t
from piper_kernels.attention._trellis_kv.contracts import (
    TRELLIS_KV_CIRCULAR_OVERLAP_SPANS,
    AttentionInputs,
)
from piper_kernels.weights._convrot import kernels as _convrot_kernels

from . import _compile_specs as _cs

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="offline compiler coverage on Linux"
)
_ENC_PTX = ("fma.rn.f16x2", "set.lt.u32.f16x2", "redux.sync.min.u32", "dp4a.s32.u32")
_HASH_PTX = (
    "atom.relaxed.cta.shared.cas.b32",
    "atom.relaxed.cta.shared.or.b32",
    "shfl.sync.up.b32",
)
_DEC_PTX = (".s32.s8.s8.s32", ".s32.u8.s8.s32", "ld.global.cs.")


def _spec_params(cases: list[Any]) -> list[Any]:
    return [pytest.param(p.values[0], p.values[1:], id=p.id) for p in cases]


def _resolve_arch(arch: int) -> _nv_t.NvidiaArchTuning:
    cfg = _nv_t.resolve_arch_tuning(AcceleratorTarget("cuda", f"sm{arch}"))
    assert cfg is not None
    return cfg


def _assert_zero_spills(
    source: ASTSource | GluonASTSource,
    arch: int,
    options: dict[str, object],
    *,
    expect_ptx: tuple[str, ...] = (),
    forbid_ptx: tuple[str, ...] = (),
    pdl_wait: bool | None = None,
    pdl_launch: bool | None = None,
):
    compiled, spills = compile_with_spill_stores(source, target=cuda_target(arch), options=options)
    assert compiled.asm["cubin"]
    assert spills == 0
    ptx = compiled.asm["ptx"]
    for s in expect_ptx:
        assert s in ptx
    for s in forbid_ptx:
        assert s not in ptx
    if pdl_wait is not None:
        assert ("griddepcontrol.wait" in ptx) == pdl_wait
    if pdl_launch is not None:
        assert ("griddepcontrol.launch_dependents" in ptx) == pdl_launch
    return compiled


def _compile_ast(
    kernel: Any,
    sig: dict[str, str],
    attrs: dict[tuple[int], list[list[object]]],
    arch: int,
    consts: dict[str, Any],
    *,
    num_warps: int,
    num_stages: int | None = None,
    **check_kw: Any,
):
    opts: dict[str, object] = {"num_warps": num_warps}
    if num_stages is not None:
        opts["num_stages"] = num_stages
    src = ASTSource(kernel, sig, constexprs=consts, attrs=attrs)
    return _assert_zero_spills(src, arch, opts, **check_kw)


def _enc_key(bpw: int, enc: _nv_t.NvidiaEncoderConfig) -> tuple[Any, ...]:
    return (bpw, enc.thr, enc.st, enc.grps, enc.pairs, enc.smem_bp, enc.dbuf)


def _frozen_key(cfg: _nv_t.NvidiaFrozenConfig) -> tuple[Any, ...]:
    return (type(cfg), cfg.bm, cfg.warps, cfg.tile, cfg.maxnreg, getattr(cfg, "pdl", False))


def _small_n_encoder_probes(
    arch_name: str, *, num_sms: int = 170
) -> dict[tuple[Any, ...], tuple[int, int, int]]:
    arch = _nv_t.ARCH_TUNINGS[arch_name]
    tp_keys = {
        _enc_key(b, _nv_t.match_throughput_encoder(arch.encoder, bpw=b)) for b in (2, 3, 4, 5, 6)
    }
    probes: dict[tuple[Any, ...], tuple[int, int, int]] = {}
    for rule in arch.encoder.rules:
        key = _enc_key(rule.bpw, rule.cfg)
        if key in tp_keys:
            continue
        pairs = rule.max_pps * num_sms if rule.max_pps is not None else 4096
        dims = (rule.d,) if rule.d is not None else (256, 128)
        dim = next(
            (
                d
                for d in dims
                if _nv_t.match_encoder_rule(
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
    sm120, sm80, sm89 = (_small_n_encoder_probes(a) for a in ("sm120", "sm80", "sm89"))

    def _p(
        arch: int,
        key: tuple[Any, ...],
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
        *(_p(120, k, *probe) for k, probe in sm120.items()),
        pytest.param(120, 256, 4, 4, 64, False, id="sm120-smem_d256_k4_pt4_single"),
    ]
    shared = [k for k in sm89 if k in sm80]
    order = (
        *((89, k) for k in sm89 if k not in sm80),
        *((80, k) for k in sm80 if k not in sm89),
        *((89 if i % 2 == 0 else 80, k) for i, k in enumerate(shared)),
    )
    for arch, key in order:
        d, bpw, pairs = (sm89 if arch == 89 else sm80)[key]
        pt = 4 if (arch == 80 and key[5] and bpw == 4) else 64
        params.append(_p(arch, key, d, bpw, pairs, pt=pt, fuse=pt != 4))
    return params


def _compile_encoder(
    arch: int,
    *,
    head_dim: int,
    bpw: int,
    page_tokens: int,
    enc: _nv_t.NvidiaEncoderConfig,
    fuse_kv: bool,
    extra_ptx: tuple[str, ...] = (),
):
    i64_args = (
        "k_bs_s0 k_sc_s0 v_bs_s0 v_sc_s0 w_side_stride x_rot_side_stride "
        "x_rms_side_stride num_grps_per_side total_tokens grid_slots"
    )
    sig = _cs.build_sig(
        (
            ("*u32" if enc.pairs == 1 else "*u64", "w_pairs_ptr"),
            ("*u32" if (enc.smem_bp and enc.pairs == 1) else "*fp16", "x_rot_t_ptr"),
            ("*u32", "q0_h2_ptr bp_u32_ptr k_bs_ptr v_bs_ptr"),
            ("*fp32", "x_rms_ptr k_sc_ptr v_sc_ptr"),
            ("*i32", "page_ids_ptr"),
            ("i64", i64_args),
            ("i32", "num_pool_pages kv_heads"),
        )
    )
    consts = {
        "page_tok": page_tokens,
        "t": head_dim,
        "state_bits": 11,
        "step_bits": bpw,
        "cap": 1 << (11 - bpw),
        "na": 1 << bpw,
        "span": TRELLIS_KV_CIRCULAR_OVERLAP_SPANS[bpw],
        "wpb": (bpw * head_dim) // 32,
        "inv_scale": 256.0 / (147.800537109375 * 63),
        "is_value": True,
        "groups_per_cta": enc.grps,
        "grp_threads": enc.thr,
        "states_per_th": enc.st,
        "double_buf": enc.dbuf,
        "pairs_per_grp": enc.pairs,
        "use_smem_bp": enc.smem_bp,
        "fuse_kv": fuse_kv,
    }
    k = _nv_k.trellis_kv_viterbi_encode_paged_nvidia_kernel
    src = GluonASTSource(k, sig, constexprs=consts, attrs=_cs.div16_attrs(range(10)))
    opts: dict[str, object] = {"num_warps": (enc.grps * enc.thr) // 32}
    return _assert_zero_spills(src, arch, opts, expect_ptx=(*_ENC_PTX, *extra_ptx))


def _compile_decode(
    arch: int,
    *,
    head_dim: int,
    m_real: int,
    k_bpw: int,
    v_bpw: int | None = None,
    m0_pdl: bool = False,
    sparse_all: bool = False,
    win_all: bool = False,
    expect_ptx: tuple[str, ...] = (),
    **overrides: object,
):
    frozen = _nv_t.match_rule(_resolve_arch(arch).frozen.rules, head_dim=head_dim, m=m_real)
    extra: dict[str, object] = {}
    if sparse_all:
        extra.update(is_sparse=True, sparse_per_head=True, has_frozen_page_cap=True)
    if win_all:
        extra.update(has_q_offsets=True, has_win_left=True, has_win_right=True)
    extra.update(overrides)
    v_rate = k_bpw if v_bpw is None else v_bpw
    consts = _cs.decode_constexprs(
        head_dim=head_dim,
        block_m=frozen.bm,
        k_bpw=k_bpw,
        v_bpw=v_rate,
        n_warps=frozen.warps,
        **extra,
    )
    if isinstance(frozen, _nv_t.NvidiaDecodeM0Config):
        kernel = _nv_k.trellis_kv_decode_m0_nvidia_kernel
        consts["pdl_wait"] = consts["pdl_launch_dependents"] = m0_pdl
    elif isinstance(frozen, _nv_t.NvidiaPrefillM1WSConfig):
        kernel = _nv_k.trellis_kv_prefill_m1_ws_nvidia_kernel
    else:
        kernel = _nv_k.trellis_kv_prefill_m1_nvidia_kernel
    opts: dict[str, object] = {"num_warps": frozen.warps}
    if frozen.maxnreg is not None:
        opts["maxnreg"] = frozen.maxnreg
    src = GluonASTSource(kernel, _cs.DECODE_SIG, constexprs=consts, attrs=_cs.DECODE_ATTRS)
    return _assert_zero_spills(src, arch, opts, expect_ptx=expect_ptx), frozen


def _compile_live_tail(
    arch: int, *, head_dim: int, m_real: int, expect_bn: int | None = None, **overrides: Any
):
    tail = _nv_t.match_rule(_resolve_arch(arch).tail.rules, head_dim=head_dim, m=m_real)
    if expect_bn is not None:
        assert tail.bn == expect_bn
    consts = {
        "gqa": 4,
        "pack_gqa": m_real < 64,
        "has_left": True,
        "has_right": True,
        "block_m": tail.bm,
        "block_n": tail.bn,
        "head_dim": head_dim,
        "block_tokens": 4,
        **overrides,
    }
    k = _trellis_triton.trellis_kv_live_tail_attn_kernel
    return _compile_ast(
        k,
        _cs.LIVE_TAIL_SIG,
        _cs.LIVE_TAIL_ATTRS,
        arch,
        consts,
        num_warps=tail.warps,
        num_stages=tail.stages,
    )


def _compile_reduce(
    arch: int,
    *,
    head_dim: int,
    block_s: int,
    nw: int,
    fused_tail: bool,
    sig: dict[str, str] = _cs.REDUCE_SIG,
    attrs: dict[tuple[int], list[list[object]]] = _cs.REDUCE_ATTRS,
    check_kw: dict[str, Any] | None = None,
    **overrides: Any,
):
    consts = _cs.reduce_constexprs(
        backend="cuda", head_dim=head_dim, block_s=block_s, fused_tail=fused_tail, **overrides
    )
    k = _trellis_triton.trellis_kv_split_reduce_unrotate_kernel
    return _compile_ast(k, sig, attrs, arch, consts, num_warps=nw, **(check_kw or {}))


def _union_consts(g_q: int, has_win: bool, **overrides: Any) -> dict[str, Any]:
    return {
        "g_q": g_q,
        "sparse_per_head": True,
        "num_kv_heads": 4,
        "has_q_offsets": has_win,
        "has_win_left": has_win,
        "has_win_right": has_win,
        "blks_per_page": 16,
        "has_frozen_page_cap": has_win,
        "block_tokens": 4,
        "has_num_blocks": True,
        **overrides,
    }


def _compile_hash_union(
    arch: int,
    *,
    hash_cap: int,
    g_q: int,
    has_win: bool,
    expect_ptx: tuple[str, ...] = (),
    **overrides: Any,
):
    warps = _nv_t.NVIDIA_SPARSE_UNION_HASH_WARPS
    consts = _union_consts(g_q, has_win, hash_cap=hash_cap, n_warps=warps, **overrides)
    k = _nv_k.trellis_kv_sparse_union_hash_nvidia_kernel
    src = GluonASTSource(k, _cs.UNION_SIG, constexprs=consts, attrs=_cs.UNION_ATTRS)
    return _assert_zero_spills(src, arch, {"num_warps": warps}, expect_ptx=expect_ptx)


# ---------------------------------------------------------------------------
# Viterbi Encoder Compile Coverage (Throughput & Small-N Tiers)
# ---------------------------------------------------------------------------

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
_TRELLIS_ENCODER_SM8X = select_covering_cases(
    _TRELLIS_ENCODER_FULL_CASES, lambda c: c[1], prefer_new=lambda c: (c[0], c[2])
)
_TRELLIS_ENCODER_CASES = arch_covering_params(
    _TRELLIS_ENCODER_FULL_CASES,
    primary=120,
    canaries=[(a, c) for a in (80, 89) for c in _TRELLIS_ENCODER_SM8X],
    id_fn=lambda a, c: f"sm{a}-d{c[0]}-k{c[1]}-pt{c[2]}",
)
_TRELLIS_SMALL_N_CASES = _build_small_n_encoder_cases()


@pytest.mark.parametrize(("arch", "head_dim", "bpw", "page_tokens"), _TRELLIS_ENCODER_CASES)
def test_trellis_kv_nvidia_viterbi_encoder_zero_spills(
    arch: int, head_dim: int, bpw: int, page_tokens: int
) -> None:
    enc = _nv_t.match_throughput_encoder(_resolve_arch(arch).encoder, bpw=bpw)
    stg = "st.global.v2.u32" if bpw in (2, 6) else "st.global.v4.u32"
    _compile_encoder(
        arch,
        head_dim=head_dim,
        bpw=bpw,
        page_tokens=page_tokens,
        enc=enc,
        fuse_kv=True,
        extra_ptx=(stg,),
    )


@pytest.mark.parametrize(
    ("arch", "head_dim", "bpw", "page_tokens", "total_pairs", "fuse_kv"), _TRELLIS_SMALL_N_CASES
)
def test_trellis_kv_nvidia_viterbi_small_n_tiers_zero_spills(
    arch: int, head_dim: int, bpw: int, page_tokens: int, total_pairs: int, fuse_kv: bool
) -> None:
    enc = _nv_t.match_encoder_rule(
        _resolve_arch(arch).encoder,
        bpw=bpw,
        head_dim=head_dim,
        total_pairs=total_pairs,
        num_sms=170,
    )
    assert enc.pairs == 1
    extra = ("ld.shared.b16",) if enc.smem_bp else ()
    _compile_encoder(
        arch,
        head_dim=head_dim,
        bpw=bpw,
        page_tokens=page_tokens,
        enc=enc,
        fuse_kv=fuse_kv,
        extra_ptx=extra,
    )


# ---------------------------------------------------------------------------
# Frozen Decode / Prefill / Union Decode Compile Coverage
# ---------------------------------------------------------------------------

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
    rules = _nv_t.ARCH_TUNINGS[f"sm{arch_id}"].frozen.rules
    rule_cases = select_covering_cases(
        _TRELLIS_DECODE_FULL_CASES,
        lambda c: (c[0], _frozen_key(_nv_t.match_rule(rules, head_dim=c[0], m=c[1]))),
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
        t for on, t in ((sp, "_sp"), (pq, "_pq"), (win, "_win"), (pt != 64, f"_pt{pt}")) if on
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
        "arch",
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
    arch: int,
    head_dim: int,
    m_real: int,
    k_bpw: int,
    v_bpw: int,
    sparse: bool,
    per_query: bool,
    windowed: bool,
    page_tokens: int,
) -> None:
    compiled, frozen = _compile_decode(
        arch,
        head_dim=head_dim,
        m_real=m_real,
        k_bpw=k_bpw,
        v_bpw=v_bpw,
        m0_pdl=arch >= 100,
        sparse_all=sparse,
        expect_ptx=_DEC_PTX,
        gqa=m_real if per_query else 4,
        pack_gqa=True if per_query else (m_real < 64),
        has_page_table=page_tokens != 4,
        sparse_per_query=per_query,
        has_q_offsets=sparse and windowed,
        has_win_left=windowed,
        has_win_right=windowed,
        has_tail_len=windowed and not sparse,
        page_tok=page_tokens,
    )
    ptx = compiled.asm["ptx"]
    if isinstance(frozen, _nv_t.NvidiaDecodeM0Config):
        assert ("griddepcontrol.wait" in ptx) == (arch >= 100)
        assert ("griddepcontrol.launch_dependents" in ptx) == (arch >= 100)
    else:
        assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in ptx
        assert "st.shared.v4.u32" in ptx
        if isinstance(frozen, _nv_t.NvidiaPrefillM1WSConfig):
            assert "setmaxnreg." in ptx
            assert "mbarrier.try_wait." in ptx


_UNION_DEC_MODES = (
    (256, 64, 4, 8, True, True, False, 8, False, 1),
    (256, 64, 6, 8, True, True, False, 8, False, 1),
    (256, 64, 4, 8, True, True, False, 32, False, 1),
    (256, 8, 6, 8, False, True, True, 8, True, 64),
    (128, 64, 4, 8, True, True, False, 32, False, 1),
    (128, 64, 6, 8, True, True, False, 8, False, 1),
    (128, 64, 6, 8, True, True, False, 32, False, 1),
    (128, 8, 6, 8, False, True, True, 8, True, 64),
    (128, 128, 6, 8, True, True, False, 16, False, 1),
    (128, 128, 4, 8, True, True, False, 32, False, 1),
    (128, 128, 6, 8, True, True, False, 32, False, 1),
    (256, 128, 6, 8, True, True, False, 16, False, 1),
    (256, 128, 4, 8, True, True, False, 32, False, 1),
    (256, 128, 6, 8, True, True, False, 32, False, 1),
)
_QWEN4_MODES = (
    (64, 8, False, False, True, 1),
    (128, 8, False, False, True, 1),
    (128, 8, True, True, False, 16),
    (128, 12, True, True, False, 10),
)
_DECODE_VARIANT_CASES = [
    *arch_covering_params(
        [("union", *m) for m in _UNION_DEC_MODES],
        primary=120,
        canaries=[
            *((80, ("union", *_UNION_DEC_MODES[i])) for i in (6, 2, 3)),
            *((89, ("union", *_UNION_DEC_MODES[i])) for i in (10, 13, 7)),
            *((a, ("union", 256, 128, 6, 4, True, True, False, 32, False, 1)) for a in (86, 121)),
        ],
        id_fn=lambda a, c: (
            f"sm{a}-d{c[1]}-m{c[2]}-k{c[3]}-g{c[4]}-gq{c[8]}-{'fb' if c[9] else 'union'}"
        ),
    ),
    *arch_covering_params(
        [("qwen4", 256, bpw, *m) for bpw in (4, 5) for m in _QWEN4_MODES],
        primary=120,
        canaries=[
            (a, ("qwen4", 256, bpw, *_QWEN4_MODES[i]))
            for a, bpw, i in ((89, 4, 1), (89, 5, 3), (80, 4, 0), (86, 5, 3), (121, 5, 3))
        ],
        id_fn=lambda a, c: f"sm{a}-qwen4-k{c[2]}-m{c[3]}-gqa{c[4]}-{'union' if c[6] else 'causal'}",
    ),
    *(
        pytest.param(120, "m0_gqa24", d, 4, 8, 24, True, False, False, 1, id=f"sm120-d{d}-m0-gqa24")
        for d in (128, 256)
    ),
    *(pytest.param(a, "bt1_m0", id=f"sm{a}-bt1-decode_m0") for a in (120, 80)),
    *(pytest.param(a, "bt1_u", id=f"sm{a}-bt1-prefill_union") for a in (120, 80)),
]


@pytest.mark.parametrize(("arch", "spec"), _spec_params(_DECODE_VARIANT_CASES))
def test_trellis_kv_nvidia_decode_variants_zero_spills(arch: int, spec: tuple[Any, ...]) -> None:
    """Audit zero spills for union/fallback, Qwen4 D=256 prefill, GQA=24 M0, and bt=1 decode."""
    kind = spec[0]
    if kind == "union":
        _, hd, m_real, bpw, gqa, hum, spq, hwin, gq, is_fb, fb_mpad = spec
        _compile_decode(
            arch,
            head_dim=hd,
            m_real=m_real,
            k_bpw=bpw,
            sparse_all=True,
            win_all=hwin,
            gqa=gqa,
            pack_gqa=bool(spq or m_real < 64),
            sparse_per_query=spq,
            has_union_mask=hum,
            sparse_group_q=gq,
            is_fallback_m0=is_fb,
            fallback_m_pad=fb_mpad,
        )
    elif kind in ("bt1_m0", "bt1_u"):
        bt1 = {
            "head_dim": 256,
            "k_bpw": 4,
            "gqa": 16,
            "pack_gqa": True,
            "is_sparse": True,
            "sparse_per_head": False,
            "block_tokens": 1,
            "has_frozen_page_cap": True,
        }
        if kind == "bt1_m0":
            _compile_decode(
                arch,
                m_real=16,
                m0_pdl=arch >= 100,
                win_all=True,
                sparse_per_query=False,
                has_num_blocks=False,
                **bt1,
            )
        else:
            m_real = 64 if arch == 80 else 128
            _compile_decode(
                arch,
                m_real=m_real,
                sparse_per_query=True,
                has_union_mask=True,
                sparse_group_q=m_real // 16,
                has_num_blocks=True,
                **bt1,
            )
    else:
        _, hd, bpw, m_real, gqa, is_sp, has_u, has_wr, gq = spec
        is_m0_gqa24 = kind == "m0_gqa24"
        compiled, frozen = _compile_decode(
            arch,
            head_dim=hd,
            m_real=m_real,
            k_bpw=bpw,
            m0_pdl=is_m0_gqa24,
            sparse_all=is_sp,
            gqa=gqa,
            sparse_per_query=is_sp,
            has_win_right=has_wr,
            has_union_mask=has_u,
            sparse_group_q=gq,
        )
        if is_m0_gqa24:
            assert isinstance(frozen, _nv_t.NvidiaDecodeM0Config)
        else:
            assert compiled.metadata.shared <= 99 * 1024


def test_trellis_kv_nvidia_prefill_split_k_do_not_specialize() -> None:
    """Keep split_k unspecialized so split_k=1 does not fold anti-spill zero_mask barriers."""
    for kernel in (
        _nv_k.trellis_kv_prefill_m1_nvidia_kernel,
        _nv_k.trellis_kv_prefill_m1_ws_nvidia_kernel,
    ):
        assert "split_k" in kernel.do_not_specialize


# ---------------------------------------------------------------------------
# Live-Tail, Query Prep, Split-KV Reduce, Quantize, and Sparse Union Coverage
# ---------------------------------------------------------------------------

_TRELLIS_LIVE_TAIL_CASES = arch_covering_params(
    [
        (d, m, st, pq)
        for d, m in _cs.unique_tail_rule_probes(
            _nv_t.ARCH_TUNINGS["sm120"].tail.rules, _nv_t.match_rule
        )
        for st, pq in _cs.LIVE_TAIL_SPARSE_MODES
    ],
    primary=120,
    canaries=[
        (a, (d, m, *_cs.LIVE_TAIL_SPARSE_MODES[i % 3]))
        for a in (80, 89)
        for i, (d, m) in enumerate(
            _cs.unique_tail_rule_probes(_nv_t.ARCH_TUNINGS[f"sm{a}"].tail.rules, _nv_t.match_rule)
        )
    ],
    id_fn=lambda a, c: f"sm{a}-d{c[0]}-m{c[1]}-st{int(c[2])}-pq{int(c[3])}",
)


@pytest.mark.parametrize(
    ("arch", "head_dim", "m_real", "sparse_tail", "sparse_pq"), _TRELLIS_LIVE_TAIL_CASES
)
def test_trellis_kv_nvidia_live_tail_zero_spills(
    arch: int, head_dim: int, m_real: int, sparse_tail: bool, sparse_pq: bool
) -> None:
    _compile_live_tail(
        arch,
        head_dim=head_dim,
        m_real=m_real,
        sparse_tail=sparse_tail,
        sparse_per_head=sparse_tail,
        sparse_per_query=sparse_pq,
    )


_PREP_Q_MODES = (
    (128, True, False, False, False),
    (128, True, True, False, False),
    (128, True, True, True, False),
    (128, True, True, True, True),
    (128, False, True, True, True),
    (256, True, False, False, False),
    (256, True, True, True, True),
)
_TRELLIS_AUX_CASES = [
    *arch_covering_params(
        [("prep_q", *m) for m in _PREP_Q_MODES],
        primary=120,
        canaries=[(a, ("prep_q", *_PREP_Q_MODES[i])) for a, i in ((80, 0), (80, 6), (89, 4))],
        id_fn=lambda a, c: (
            f"sm{a}-prep-d{c[1]}-q{int(c[2])}-tm{int(c[3])}-pq{int(c[4])}-ph{int(c[5])}"
        ),
    ),
    *arch_covering_params(
        [
            ("stage1", d, fpq, mpq, fgq)
            for d in (128, 256)
            for fpq, mpq, fgq in ((False, 1, 1), (True, 8, 1), (True, 64, 8))
        ],
        primary=120,
        canaries=((80, ("stage1", 256, True, 64, 8)), (89, ("stage1", 128, True, 8, 1))),
        id_fn=lambda a, c: f"sm{a}-stage1-d{c[1]}-fpq{int(c[2])}-gq{c[4]}",
    ),
    *arch_covering_params(
        (
            ("q_groups", 128, 16, 1),
            ("q_groups", 128, 32, 1),
            ("q_groups", 256, 32, 1),
            ("q_groups", 256, 16, 1),
        ),
        primary=120,
        split=(80, 89),
        id_fn=lambda a, c: f"sm{a}-groups-d{c[1]}-hp{c[2]}",
    ),
    *arch_covering_params(
        (("q_stride64", 1, False, 2), ("q_stride64", 8, False, 4), ("q_stride64", 16, True, 8)),
        primary=120,
        split=(80, 89),
        both=(-1,),
        id_fn=lambda a, c: f"sm{a}-stride64-g{c[1]}-nw{c[3]}-{'static' if c[2] else 'dyn'}",
    ),
    pytest.param(120, "bt1_tail", 256, 256, None, id="sm120-bt1-live_tail_d256"),
    pytest.param(120, "bt1_tail", 128, 128, 64, id="sm120-bt1-live_tail_d128_bn64"),
    pytest.param(80, "bt1_tail", 128, 256, 64, id="sm80-bt1-live_tail_d128_bn64"),
    pytest.param(120, "bt1_red", id="sm120-bt1-reduce_fused_tail"),
]


@pytest.mark.parametrize(("arch", "spec"), _spec_params(_TRELLIS_AUX_CASES))
def test_trellis_kv_nvidia_aux_kernels_zero_spills(arch: int, spec: tuple[Any, ...]) -> None:
    """Audit zero spills, warp32 WHT layout, and SM12x PDL for prep_q, stage1, quantize, & bt=1."""
    pdl, kind = arch >= 100, spec[0]
    if kind == "prep_q":
        _, hd, has_q, has_tm, spq, sph = spec
        consts = {
            "gqa": 8,
            "pack_gqa": True,
            "head_dim": hd,
            "pack_per_query": False,
            "m_pad_per_q": 1,
            "frozen_group_q": 1,
            "pdl_launch_dependents": pdl and has_q,
            "pdl_max_grid_x": 256,
            "has_q_prep": has_q,
            "has_tail_mask": has_tm,
            "sparse_per_head": sph,
            "sparse_per_query": spq,
            "blks_per_page": 16,
            "has_num_pages": has_q,
            "has_num_blocks": True,
            "accelerator_backend": "cuda",
        }
        k = _trellis_triton.trellis_kv_prep_query_int8_kernel
        compiled = _compile_ast(
            k, _cs.PREP_Q_SIG, _cs.PREP_Q_ATTRS, arch, consts, num_warps=1, pdl_launch=pdl and has_q
        )
        if has_q:
            assert_warp32_lane_layout(compiled, expected_instr="shfl.sync.bfly.b32")
            if not has_tm:
                assert compiled.metadata.shared == 0, (
                    f"Expected 0 B SMEM for D={hd}, got {compiled.metadata.shared}"
                )
    elif kind == "stage1":
        _, hd, fpq, mpq, fgq = spec
        consts = {
            "gqa": 8,
            "pack_gqa": True,
            "head_dim": hd,
            "chunk_s": 32,
            "frozen_per_query": fpq,
            "m_pad_per_q": mpq,
            "frozen_group_q": fgq,
            "pdl_launch_dependents": pdl,
        }
        _compile_ast(
            _trellis_triton.trellis_kv_split_reduce_stage1_kernel,
            _cs.STAGE1_SIG,
            _cs.STAGE1_ATTRS,
            arch,
            consts,
            num_warps=4,
            pdl_launch=pdl,
        )
    elif kind in ("q_groups", "q_stride64"):
        pdl_base = {"recip_scale": False, "pdl_wait": pdl, "pdl_launch_dependents": pdl}
        if kind == "q_groups":
            _, hd, hp, nw = spec
            k, sig = _convrot_kernels.convrot_quantize_head_groups_kernel, _cs.QUANT_GROUPS_SIG
            consts = {**pdl_base, "num_heads_pad": hp, "head_dim": hd, "pdl_max_grid_x": 128}
        else:
            _, gp, static_s, nw = spec
            k, sig = (
                _convrot_kernels.convrot_quantize_head_stride64_kernel,
                _cs.QUANT_STRIDE64_SIG,
            )
            consts = {
                **pdl_base,
                "num_groups_pad": gp,
                "has_static_scale": static_s,
                "pdl_max_grid_x": 8,
            }
        _compile_ast(
            k, sig, _cs.QUANT_ATTRS, arch, consts, num_warps=nw, pdl_wait=pdl, pdl_launch=pdl
        )
    elif kind == "bt1_tail":
        _, hd, m_p, exp_bn = spec
        _compile_live_tail(
            arch,
            head_dim=hd,
            m_real=m_p,
            expect_bn=exp_bn,
            gqa=16,
            pack_gqa=False,
            sparse_tail=True,
            sparse_per_head=False,
            sparse_per_query=True,
            block_tokens=1,
        )
    else:
        _compile_reduce(
            arch,
            head_dim=256,
            block_s=32,
            nw=4,
            fused_tail=True,
            gqa=16,
            has_frozen=True,
            has_gate=True,
            tail_mask_words=4,
            block_tokens=1,
            has_num_pages=True,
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
_TRELLIS_REDUCE_CASES = arch_covering_params(
    [
        *((256, m) for m in _TRELLIS_REDUCE_MODES),
        *((128, _TRELLIS_REDUCE_MODES[i]) for i in (1, 3, 7, 8, 10)),
    ],
    primary=120,
    canaries=[
        (a, (d, _TRELLIS_REDUCE_MODES[i]))
        for a in (80, 89)
        for d, i in ((128, 3), (128, 7), (256, 8), (256, 10))
    ],
    id_fn=lambda a, c: (
        f"sm{a}-d{c[0]}-bs{c[1][4]}-nw{c[1][5]}-fpq{int(c[1][0])}-flat{int(c[1][3])}-g{int(c[1][6])}-ft{int(c[1][7])}-fr{int(c[1][8])}"
    ),
)


@pytest.mark.parametrize(("arch", "head_dim", "mode"), _TRELLIS_REDUCE_CASES)
def test_trellis_kv_nvidia_reduce_unrotate_zero_spills(
    arch: int, head_dim: int, mode: _NvidiaReduceMode
) -> None:
    fpq, mpq, fgq, flat, block_s, nw, has_gate, fused_tail, has_frozen = mode
    _compile_reduce(
        arch,
        head_dim=head_dim,
        block_s=block_s,
        nw=nw,
        fused_tail=fused_tail,
        gqa=4,
        has_frozen=has_frozen,
        frozen_per_query=fpq,
        m_pad_per_q=mpq,
        frozen_group_q=fgq,
        frozen_flat=flat,
        has_gate=has_gate,
        pdl_wait=(flat or fused_tail) and (arch >= 100),
        tail_mask_words=2 if fused_tail else 1,
        has_num_pages=has_frozen,
    )


_CR_MODES = (
    (16, False, 32, 4, False, False, True),
    (64, False, 32, 4, False, True, True),
    (256, False, 32, 4, False, False, True),
    (256, False, 32, 4, False, True, True),
    (256, False, 8, 2, True, True, True),
    (256, True, 32, 4, False, True, True),
    (256, False, 4, 1, False, True, False),
)
_TRELLIS_CONVROT_REDUCE_CASES = [
    *arch_covering_params(
        [(d, *m, False) for d in (128, 256) for m in _CR_MODES],
        primary=120,
        canaries=[
            (a, (d, *_CR_MODES[i], False))
            for a, d, i in ((80, 128, 5), (80, 256, 4), (89, 128, 1), (89, 256, 6))
        ],
        id_fn=lambda a, c: (
            f"sm{a}-d{c[0]}-gs{c[1]}-st{int(c[2])}-bs{c[3]}-flat{int(c[5])}-ft{int(c[6])}-fr{int(c[7])}"
        ),
    ),
    pytest.param(
        120, 256, 256, False, 32, 4, False, False, True, True, id="sm120-d256-dense_qwen4_div16"
    ),
]


@pytest.mark.parametrize(("arch", "mode"), _spec_params(_TRELLIS_CONVROT_REDUCE_CASES))
def test_trellis_kv_nvidia_convrot_reduce_zero_spills(arch: int, mode: tuple[Any, ...]) -> None:
    """Audit zero spills and SM12x PDL PTX for ConvRot reduce modes (including dense Qwen4)."""
    hd, gs, static_s, block_s, nw, flat, fused_tail, has_frz, dense_div16 = mode
    pdl = arch >= 100
    pdl_wait = False if dense_div16 else ((flat or (has_frz and fused_tail)) and pdl)
    attrs = (
        {**_cs.REDUCE_ATTRS, (12,): [["tt.divisibility", 16]]} if dense_div16 else _cs.REDUCE_ATTRS
    )
    extra = (
        {"has_sinks": False, "frozen_per_query": False}
        if dense_div16
        else {"frozen_per_query": has_frz and not flat, "m_pad_per_q": 16, "frozen_group_q": 8}
    )
    _compile_reduce(
        arch,
        head_dim=hd,
        block_s=block_s,
        nw=nw,
        fused_tail=fused_tail,
        sig=_cs.CONVROT_REDUCE_SIG,
        attrs=attrs,
        check_kw={"forbid_ptx": ("atom.global.",), "pdl_wait": pdl_wait, "pdl_launch": pdl},
        has_frozen=has_frz,
        frozen_flat=flat,
        convrot_h4_groups=min(gs, hd),
        needs_stride64=(gs == 256) and (hd == 128),
        has_static_scale=static_s,
        pdl_wait=pdl_wait,
        pdl_launch_dependents=pdl,
        pdl_max_grid_x=128,
        tail_mask_words=2 if fused_tail else 1,
        has_num_pages=has_frz,
        **extra,
    )


_BIT_MODES = (
    (True, 8, 4096, 16, False),
    (True, 8, 4096, 16, True),
    (False, 8, 1024, 4, True),
    (False, 32, 4096, 16, True),
    (True, 16, 8192, 16, False),
    (True, 16, 8192, 16, True),
    (False, 32, 8192, 16, True),
)
_HASH_MODES = (
    (4096, 16, False),
    (4096, 16, True),
    (4096, 32, True),
    (8192, 16, True),
    (8192, 32, False),
    (8192, 32, True),
)
_TRELLIS_UNION_BUILDER_CASES = [
    *arch_covering_params(
        [("bitonic", *m) for m in _BIT_MODES],
        primary=120,
        canaries=[
            (a, ("bitonic", *_BIT_MODES[i])) for a, i in ((80, 0), (80, 3), (89, 4), (89, 6))
        ],
        id_fn=lambda a, c: f"sm{a}-bitonic-pq{int(c[1])}-gq{c[2]}-n{c[3]}-w{int(c[5])}",
    ),
    *arch_covering_params(
        [("hash", *m) for m in _HASH_MODES],
        primary=120,
        canaries=[(a, ("hash", *_HASH_MODES[i])) for a, i in ((80, 0), (86, 5), (89, 5), (121, 5))],
        id_fn=lambda a, c: f"sm{a}-hash-cap{c[1]}-gq{c[2]}-w{int(c[3])}",
    ),
    pytest.param(120, "bt1_hash", id="sm120-bt1-hash_union"),
    pytest.param(120, "bt1_bitonic", id="sm120-bt1-bitonic_union"),
]


@pytest.mark.parametrize(("arch", "spec"), _spec_params(_TRELLIS_UNION_BUILDER_CASES))
def test_trellis_kv_nvidia_sparse_union_builders_zero_spills(
    arch: int, spec: tuple[Any, ...]
) -> None:
    """Audit zero spills for bitonic, SMEM hash-table, and block_tokens=1 union builders."""
    kind = spec[0]
    bt1_u = {
        "blks_per_page": 64,
        "block_tokens": 1,
        "has_num_blocks": False,
        "sparse_per_head": False,
    }
    if kind == "bitonic":
        _, spq, g_q, n_pad, nw, has_win = spec
        consts = _union_consts(g_q, has_win, n_pad=n_pad, sparse_per_query=spq)
        _compile_ast(
            _trellis_triton.trellis_kv_sparse_block_union_kernel,
            _cs.UNION_SIG,
            _cs.UNION_ATTRS,
            arch,
            consts,
            num_warps=nw,
        )
    elif kind == "hash":
        _, hash_cap, g_q, has_win = spec
        _compile_hash_union(arch, hash_cap=hash_cap, g_q=g_q, has_win=has_win, expect_ptx=_HASH_PTX)
    elif kind == "bt1_hash":
        _compile_hash_union(arch, hash_cap=8192, g_q=8, has_win=True, **bt1_u)
    else:
        consts = _union_consts(8, True, n_pad=4096, sparse_per_query=True, num_kv_heads=2, **bt1_u)
        _compile_ast(
            _trellis_triton.trellis_kv_sparse_block_union_kernel,
            _cs.UNION_SIG,
            _cs.UNION_ATTRS,
            arch,
            consts,
            num_warps=16,
        )


# ---------------------------------------------------------------------------
# Pure-CPU Backend Planning & ARCH_TUNINGS Coverage Guardrails
# ---------------------------------------------------------------------------


def _plan_nv(arch: int, num_sms: int, **overrides: Any):
    be = _nv_be.make_backend(_resolve_arch(arch))
    return be.plan(_cs.make_attention_inputs(AttentionInputs, **overrides), num_sms=num_sms)


def test_trellis_kv_nvidia_stage_config_pdl_and_stage1() -> None:
    """Verify NVIDIA SM8x/SM12x 1-shot plan owns PDL wiring, 2-stage reduce, and fused-tail cap."""
    cr = {"needs_rot_buf": True}
    p = _plan_nv(120, 170, max_pages=32, tail_cap=16, has_tail=True, **cr)
    assert (p.accel_backend, p.eff_split_k, p.use_fused_small_tail) == ("cuda", 16, True)
    assert (p.use_last_cta_quant, p.run_pre_reduce, p.reduce_block_s, p.reduce_num_warps) == (
        False,
        None,
        16,
        4,
    )
    assert p.tail_kwargs == {}
    assert p.prep_kwargs == {
        "pdl_launch_dependents": True,
        "pdl_max_grid_x": 256,
        "min_shared_mem": 512,
    }
    assert p.reduce_kwargs == {"pdl_wait": True, "launch_pdl": True}
    assert p.frozen_pass is not None
    assert all(
        p.frozen_pass.kwargs[k] is True for k in ("pdl_wait", "pdl_launch_dependents", "launch_pdl")
    )
    assert p.pdl_epilogue_max_tokens == 8

    s1 = _plan_nv(120, 170, max_pages=256, tail_cap=32, has_tail=True)
    assert (s1.eff_split_k, s1.use_fused_small_tail, s1.reduce_block_s, s1.reduce_num_warps) == (
        128,
        False,
        4,
        1,
    )
    assert s1.run_pre_reduce is not None
    assert s1.tail_kwargs == {"launch_pdl": True}
    assert s1.frozen_pass is not None
    assert s1.frozen_pass.kwargs["pdl_launch_dependents"] is True
    assert s1.reduce_kwargs == {"pdl_wait": True, "launch_pdl": True}

    sep1 = _plan_nv(120, 170, max_pages=32, tail_cap=32, has_tail=True)
    assert (sep1.use_fused_small_tail, sep1.run_pre_reduce) == (False, None)
    assert sep1.tail_kwargs == {"launch_pdl": True}
    assert sep1.frozen_pass is not None
    assert sep1.frozen_pass.kwargs["pdl_launch_dependents"] is True
    assert sep1.reduce_kwargs == {}

    sm8 = _plan_nv(89, 80, max_pages=128, **cr)
    assert sm8.eff_split_k == 128
    assert sm8.run_pre_reduce is not None
    assert sm8.frozen_pass is not None
    assert "pdl_wait" not in sm8.frozen_pass.kwargs
    assert (sm8.prep_kwargs, sm8.tail_kwargs, sm8.reduce_kwargs, sm8.pdl_epilogue_max_tokens) == (
        {},
        {},
        {},
        0,
    )

    to = _plan_nv(120, 170, tail_cap=16, has_frozen=False, has_tail=True, **cr)
    assert (to.frozen_pass, to.prep_kwargs, to.tail_kwargs, to.run_pre_reduce) == (
        None,
        {},
        {},
        None,
    )
    assert to.reduce_kwargs == {}
    assert to.pdl_epilogue_max_tokens == 8


def test_trellis_kv_nvidia_sparse_union_and_encoder_plan() -> None:
    """Verify NVIDIA 1-shot plan handles 32K/64K hash, bitonic fallback, and encoder rules."""
    sp = {"is_sparse": True, "sparse_per_query": True, "block_tokens": 4}

    h32 = _plan_nv(120, 170, seq_q=64, q_heads=8, max_pages=256, max_blocks=256, **sp)
    assert (h32.use_sparse_union, h32.prep_kwargs) == (True, {})
    assert h32.hash_union is not None
    assert h32.hash_union.kwargs["hash_cap"] == 4096
    assert h32.frozen_pass is not None
    assert "pdl_wait" not in h32.frozen_pass.kwargs
    assert h32.fallback_pass is not None
    assert h32.fallback_pass.block_m == 16
    assert h32.m_pad == h32.n_union_groups * h32.frozen_pass.block_m + 16

    h64 = _plan_nv(120, 170, seq_q=64, q_heads=8, max_pages=512, max_blocks=1536, **sp)
    assert h64.use_sparse_union is True
    assert h64.hash_union is not None
    assert h64.hash_union.kwargs["hash_cap"] == 8192
    sp_bt1 = {**sp, "block_tokens": 1}
    assert (
        _plan_nv(
            120, 170, seq_q=64, q_heads=8, max_pages=512, max_blocks=1536, **sp_bt1
        ).use_sparse_union
        is False
    )

    bit_ex = _plan_nv(120, 170, seq_q=256, max_pages=512, max_blocks=4096, **sp)
    assert (bit_ex.use_sparse_union, bit_ex.hash_union, bit_ex.fallback_pass) == (True, None, None)
    assert (bit_ex.bitonic_union_pad, bit_ex.bitonic_union_warps) == (8192, 16)
    bit_fb = _plan_nv(120, 170, seq_q=256, max_pages=512, max_blocks=2600, **sp)
    assert (bit_fb.use_sparse_union, bit_fb.hash_union) == (True, None)
    assert bit_fb.fallback_pass is not None

    be = _nv_be.make_backend(_resolve_arch(120))
    for toks, nw, smem, pairs in ((128, 2, True, 1), (32768, 4, False, 4)):
        enc = be.plan_encoder_for_sms(
            bpw=4, head_dim=128, total_tokens=toks, fuse_kv=True, num_sms=170
        )
        assert enc.num_warps == nw
        if smem:
            assert (enc.rht_num_warps, enc.grid_ctas) == (4, 128)
        else:
            assert 1 <= enc.grid_ctas <= 170 * 5
        launch: Any = enc.launch
        assert type(launch).__name__ == "NvidiaEncoderLaunch"
        assert (launch.smem_bp, launch.pairs, launch.grid_ctas) == (smem, pairs, enc.grid_ctas)


def test_trellis_kv_sparse_union_reconciles_with_shrunk_frozen_block_m() -> None:
    """Verify sparse-union grouping shrinks (or disables) when frozen rules pick a smaller bm."""
    sm86_arch = _resolve_arch(86)
    inp = _cs.make_attention_inputs(
        AttentionInputs,
        seq_q=16,
        head_dim=256,
        max_pages=256,
        max_blocks=256,
        is_sparse=True,
        sparse_per_query=True,
    )
    m0 = _nv_t.NvidiaDecodeM0Config(bm=16, warps=2, tile=32, ctas=4, maxnreg=255)
    m1_64 = _nv_t.NvidiaPrefillM1Config(bm=64, warps=8, tile=64, ctas=1)
    m1_128 = _nv_t.NvidiaPrefillM1Config(bm=128, warps=8, tile=64, ctas=1)

    def _plan_rules(*rules: _nv_t.Rule[_nv_t.NvidiaFrozenConfig]):
        arch = replace(sm86_arch, frozen=replace(sm86_arch.frozen, rules=rules))
        return _nv_be.make_backend(arch).plan(inp, num_sms=82)

    plan = _plan_rules(_nv_t.Rule(d=256, max_m=16, cfg=m0), _nv_t.Rule(d=256, cfg=m1_64))
    assert (plan.use_sparse_union, plan.frozen_group_q, plan.n_union_groups) == (True, 8, 2)
    assert plan.frozen_pass is not None
    assert plan.frozen_pass.block_m == 64
    assert plan.frozen_group_q * plan.gqa <= plan.frozen_pass.block_m

    m0_plan = _plan_rules(_nv_t.Rule(d=256, cfg=m0))
    assert (m0_plan.use_sparse_union, m0_plan.hash_union) == (False, None)
    assert m0_plan.frozen_pass is not None
    assert m0_plan.frozen_pass.block_m == 16

    fb = _plan_rules(
        _nv_t.Rule(d=256, max_m=1, cfg=m0),
        _nv_t.Rule(d=256, max_m=64, cfg=m1_64),
        _nv_t.Rule(d=256, cfg=m1_128),
    )
    assert fb.use_sparse_union is True
    assert fb.fallback_pass is not None
    assert (fb.fallback_pass.block_m, fb.fallback_pass.kernel) == (
        16,
        _nv_k.trellis_kv_decode_m0_nvidia_kernel,
    )

    no_m0 = _plan_rules(_nv_t.Rule(d=256, cfg=m1_128))
    assert (no_m0.use_sparse_union, no_m0.hash_union, no_m0.fallback_pass) == (False, None, None)


def test_trellis_kv_nvidia_compile_matrices_cover_arch_tunings() -> None:
    """Guard against silent drift when ARCH_TUNINGS rules are autotuned."""
    for a in (80, 89, 120):
        arch = _nv_t.ARCH_TUNINGS[f"sm{a}"]
        assert {p.values[2] for p in _TRELLIS_ENCODER_CASES if p.values[0] == a} == {2, 3, 4, 5, 6}
        dec_got = {
            (
                p.values[1],
                _frozen_key(
                    _nv_t.match_rule(arch.frozen.rules, head_dim=p.values[1], m=p.values[2])
                ),
            )
            for p in _TRELLIS_DECODE_CASES
            if p.values[0] == a
        }
        assert {(r.d, _frozen_key(r.cfg)) for r in arch.frozen.rules} == dec_got
        tail_got = {
            (p.values[1], _nv_t.match_rule(arch.tail.rules, head_dim=p.values[1], m=p.values[2]))
            for p in _TRELLIS_LIVE_TAIL_CASES
            if p.values[0] == a
        }
        assert {(r.d, r.cfg) for r in arch.tail.rules} == tail_got
        assert {(r.cfg.block_s, r.cfg.warps) for r in arch.reduce.rules} <= {
            (p.values[2][4], p.values[2][5]) for p in _TRELLIS_REDUCE_CASES if p.values[0] == a
        }
    assert {p.values[0] for p in _TRELLIS_SMALL_N_CASES} == {80, 89, 120}
