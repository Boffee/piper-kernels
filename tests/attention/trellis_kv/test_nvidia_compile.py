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

from piper_kernels._triton.targets import AcceleratorTarget, resolve_max_shared_mem_bytes
from piper_kernels._tuning import TileConfig, WaveSchedule, WaveTile
from piper_kernels.attention._trellis_kv import kernels as _trellis_triton
from piper_kernels.attention._trellis_kv._nvidia import backend as _nv_be
from piper_kernels.attention._trellis_kv._nvidia import kernels as _nv_k
from piper_kernels.attention._trellis_kv._nvidia import tuning as _nv_t
from piper_kernels.attention._trellis_kv.contracts import (
    SPARSE_UNION_HASH_WARPS,
    TRELLIS_KV_CIRCULAR_OVERLAP_SPANS,
    TRELLIS_KV_STATE_BITS,
    AttentionInputs,
)
from piper_kernels.weights._convrot.int8 import kernels as _convrot_kernels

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


def _pick_frozen_tile(arch: _nv_t.NvidiaArchTuning, head_dim: int, m_real: int) -> TileConfig:
    sched = arch.frozen_d256 if head_dim == 256 else arch.frozen_d128
    tiles = [entry.config for entry in sched.tiles]
    if m_real <= 32:
        m0 = [t for t in tiles if t.variant == "decode_m0"]
        if m0:
            return m0[0]
    target_bm = 64 if m_real <= 64 else 128
    exact = [t for t in tiles if t.block_m == target_bm]
    if exact:
        return exact[0]
    mode1 = [t for t in tiles if t.block_m >= 64]
    return mode1[-1] if mode1 else tiles[-1]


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


def _frozen_key(cfg: TileConfig) -> tuple[Any, ...]:
    return (cfg.variant, cfg.block_m, cfg.num_warps, cfg.block_k, cfg.maxnreg)


def _build_small_n_encoder_cases() -> list[Any]:
    """Cover Tier-1 SMEM-BP and Tier-2 L2 1-pair encoder geometries across SM80/SM89/SM120."""
    params: list[Any] = []
    # Tier 1 SMEM-BP across bpw=2..6 on sm120 (D=128/256), plus sm80/sm89 canaries & pt=4 single.
    sm120_target = AcceleratorTarget("cuda", "sm120")
    sm120_arch = _nv_t.ARCH_TUNINGS["sm120"]
    sm120_smem = resolve_max_shared_mem_bytes(sm120_target)
    for bpw in (2, 3, 4, 5, 6):
        params.append(
            pytest.param(
                120, 256 if bpw in (2, 4, 6) else 128, bpw, 64, 128, True, id=f"sm120-smem_k{bpw}"
            )
        )
        # Tier 2 L2 1-pair: strictly above 1 SMEM wave and below 1 saturated 4-pair wave.
        _, _, _, ctas_smem = _nv_t.smem_tier_encoder_geometry(bpw, 128, smem_cap=sm120_smem)
        enc_cfg = sm120_arch.encoder.select(bits_per_weight=bpw)
        grps = (enc_cfg.num_warps * 32) // enc_cfg.block_size
        tier2_toks = min((ctas_smem + 1) * 170, max(1, (170 * grps - 1) * 4))
        tier2_toks = max(ctas_smem * 170 + 8, (tier2_toks // 8) * 8)
        params.append(pytest.param(120, 128, bpw, 64, tier2_toks, True, id=f"sm120-l2_1p_k{bpw}"))
    params.append(pytest.param(120, 256, 4, 4, 64, False, id="sm120-smem_d256_k4_pt4_single"))
    params.append(pytest.param(120, 128, 4, 4, 2048, True, id="sm120-l2_1p_d128_k4_pt4"))
    for arch, d, bpw, pt, toks, fuse in (
        (80, 256, 2, 64, 128, True),
        (80, 256, 4, 4, 128, False),
        (80, 128, 6, 64, 128, True),
        (80, 128, 4, 64, 2048, True),
        (89, 256, 3, 64, 128, True),
        (89, 256, 5, 64, 128, True),
        (89, 128, 6, 64, 2048, True),
    ):
        tag = "smem" if toks == 128 else "l2_1p"
        params.append(
            pytest.param(arch, d, bpw, pt, toks, fuse, id=f"sm{arch}-{tag}_d{d}_k{bpw}_pt{pt}")
        )
    return params


def _compile_encoder(  # noqa: PLR0913 - mirrors Gluon encoder compile matrix
    arch: int,
    *,
    head_dim: int,
    bpw: int,
    page_tokens: int,
    thr: int,
    st: int,
    grps: int,
    pairs: int,
    smem_bp: bool,
    dbuf: bool,
    fuse_kv: bool,
    extra_ptx: tuple[str, ...] = (),
):
    i64_args = (
        "k_bs_s0 k_sc_s0 v_bs_s0 v_sc_s0 w_side_stride x_rot_side_stride "
        "x_rms_side_stride num_grps_per_side total_tokens grid_slots"
    )
    sig = _cs.build_sig(
        (
            ("*u32" if pairs == 1 else "*u64", "w_pairs_ptr"),
            ("*u32" if (smem_bp and pairs == 1) else "*fp16", "x_rot_t_ptr"),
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
        "state_bits": TRELLIS_KV_STATE_BITS,
        "step_bits": bpw,
        "cap": 1 << (TRELLIS_KV_STATE_BITS - bpw),
        "na": 1 << bpw,
        "span": TRELLIS_KV_CIRCULAR_OVERLAP_SPANS[bpw],
        "wpb": (bpw * head_dim) // 32,
        "inv_scale": 256.0 / (147.800537109375 * 63),
        "is_value": True,
        "groups_per_cta": grps,
        "grp_threads": thr,
        "states_per_th": st,
        "double_buf": dbuf,
        "pairs_per_grp": pairs,
        "use_smem_bp": smem_bp,
        "fuse_kv": fuse_kv,
    }
    k = _nv_k.trellis_kv_viterbi_encode_paged_nvidia_kernel
    src = GluonASTSource(k, sig, constexprs=consts, attrs=_cs.div16_attrs(range(10)))
    opts: dict[str, object] = {"num_warps": (grps * thr) // 32}
    maxnreg = _nv_t.encoder_maxnreg(pairs=pairs, states_per_th=st)
    if maxnreg is not None:
        opts["maxnreg"] = maxnreg
    return _assert_zero_spills(src, arch, opts, expect_ptx=(*_ENC_PTX, *extra_ptx))


def _compile_decode_tile(
    arch: int,
    *,
    head_dim: int,
    frozen: TileConfig,
    k_bpw: int,
    v_bpw: int | None = None,
    m0_pdl: bool = False,
    sparse_all: bool = False,
    win_all: bool = False,
    expect_ptx: tuple[str, ...] = (),
    **overrides: object,
):
    extra: dict[str, object] = {}
    if sparse_all:
        extra.update(is_sparse=True, sparse_per_head=True, has_frozen_page_cap=True)
    if win_all:
        extra.update(has_q_offsets=True, has_win_left=True, has_win_right=True)
    extra.update(overrides)
    v_rate = k_bpw if v_bpw is None else v_bpw
    consts = _cs.decode_constexprs(
        head_dim=head_dim,
        block_m=frozen.block_m,
        k_bpw=k_bpw,
        v_bpw=v_rate,
        n_warps=frozen.num_warps,
        **extra,
    )
    if frozen.variant == "decode_m0":
        kernel = _nv_k.trellis_kv_decode_m0_nvidia_kernel
        consts["pdl_wait"] = consts["pdl_launch_dependents"] = m0_pdl
    elif frozen.variant == "prefill_m1_ws":
        kernel = _nv_k.trellis_kv_prefill_m1_ws_nvidia_kernel
    else:
        kernel = _nv_k.trellis_kv_prefill_m1_nvidia_kernel
    opts: dict[str, object] = {"num_warps": frozen.num_warps}
    if frozen.maxnreg is not None:
        opts["maxnreg"] = frozen.maxnreg
    src = GluonASTSource(kernel, _cs.DECODE_SIG, constexprs=consts, attrs=_cs.DECODE_ATTRS)
    return _assert_zero_spills(src, arch, opts, expect_ptx=expect_ptx), frozen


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
    frozen = _pick_frozen_tile(_resolve_arch(arch), head_dim, m_real)
    return _compile_decode_tile(
        arch,
        head_dim=head_dim,
        frozen=frozen,
        k_bpw=k_bpw,
        v_bpw=v_bpw,
        m0_pdl=m0_pdl,
        sparse_all=sparse_all,
        win_all=win_all,
        expect_ptx=expect_ptx,
        **overrides,
    )


def _compile_live_tail_tile(
    arch: int, *, head_dim: int, tail: TileConfig, pack_gqa: bool, **overrides: Any
):
    consts = {
        "gqa": 4,
        "pack_gqa": pack_gqa,
        "has_left": True,
        "has_right": True,
        "block_m": tail.block_m,
        "block_n": tail.block_k,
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
        num_warps=tail.num_warps,
        num_stages=tail.num_stages,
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
    warps = SPARSE_UNION_HASH_WARPS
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
    (128, 6, 4),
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
    canaries=[
        *((a, c) for a in (80, 89) for c in _TRELLIS_ENCODER_SM8X),
        (80, (128, 5, 4)),
    ],
    id_fn=lambda a, c: f"sm{a}-d{c[0]}-k{c[1]}-pt{c[2]}",
)
_TRELLIS_SMALL_N_CASES = _build_small_n_encoder_cases()


@pytest.mark.parametrize(("arch", "head_dim", "bpw", "page_tokens"), _TRELLIS_ENCODER_CASES)
def test_trellis_kv_nvidia_viterbi_encoder_zero_spills(
    arch: int, head_dim: int, bpw: int, page_tokens: int
) -> None:
    cfg = _resolve_arch(arch).encoder.select(bits_per_weight=bpw)
    cap = 1 << (TRELLIS_KV_STATE_BITS - bpw)
    thr = cfg.block_size
    grps = (cfg.num_warps * 32) // thr
    stg = "st.global.v2.u32" if bpw in (2, 6) else "st.global.v4.u32"
    _compile_encoder(
        arch,
        head_dim=head_dim,
        bpw=bpw,
        page_tokens=page_tokens,
        thr=thr,
        st=cap // thr,
        grps=grps,
        pairs=4,
        smem_bp=False,
        dbuf=cfg.num_stages >= 2,
        fuse_kv=True,
        extra_ptx=(stg,),
    )


@pytest.mark.parametrize(
    ("arch", "head_dim", "bpw", "page_tokens", "total_tokens", "fuse_kv"), _TRELLIS_SMALL_N_CASES
)
def test_trellis_kv_nvidia_viterbi_small_n_tiers_zero_spills(
    arch: int, head_dim: int, bpw: int, page_tokens: int, total_tokens: int, fuse_kv: bool
) -> None:
    target = AcceleratorTarget("cuda", f"sm{arch}")
    enc = _nv_be.BACKEND.plan_encoder_for_target(
        target, bpw=bpw, head_dim=head_dim, total_tokens=total_tokens, fuse_kv=fuse_kv, num_sms=170
    ).launch
    assert enc.pairs == 1
    extra = ("ld.shared.b16",) if enc.smem_bp else ()
    _compile_encoder(
        arch,
        head_dim=head_dim,
        bpw=bpw,
        page_tokens=page_tokens,
        thr=enc.thr,
        st=enc.st,
        grps=enc.grps,
        pairs=enc.pairs,
        smem_bp=enc.smem_bp,
        dbuf=enc.dbuf,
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
    arch = _nv_t.ARCH_TUNINGS[f"sm{arch_id}"]
    rule_cases = select_covering_cases(
        _TRELLIS_DECODE_FULL_CASES,
        lambda c: (c[0], _frozen_key(_pick_frozen_tile(arch, c[0], c[1]))),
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
    if frozen.variant == "decode_m0":
        assert ("griddepcontrol.wait" in ptx) == (arch >= 100)
        assert ("griddepcontrol.launch_dependents" in ptx) == (arch >= 100)
    else:
        assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in ptx
        assert "st.shared.v4.u32" in ptx
        if frozen.variant == "prefill_m1_ws":
            assert "setmaxnreg." in ptx
            assert "mbarrier.try_wait." in ptx


_ALL_SHIPPED_FROZEN_TILES = [
    pytest.param(a, d, tile, id=f"sm{a}-d{d}-{tile.variant}-m{tile.block_m}-w{tile.num_warps}")
    for a in (80, 89, 120)
    for d, tile in _cs.unique_wave_tiles(
        _nv_t.ARCH_TUNINGS[f"sm{a}"].frozen_d128, _nv_t.ARCH_TUNINGS[f"sm{a}"].frozen_d256
    )
]


@pytest.mark.parametrize(("arch", "head_dim", "tile"), _ALL_SHIPPED_FROZEN_TILES)
def test_trellis_kv_nvidia_shipped_frozen_tiles_zero_spills(
    arch: int, head_dim: int, tile: TileConfig
) -> None:
    """Compile every tile shipped in frozen_d128 / frozen_d256 WaveSchedules at bpw=6 windowed."""
    _compile_decode_tile(
        arch,
        head_dim=head_dim,
        frozen=tile,
        k_bpw=6,
        m0_pdl=arch >= 100,
        win_all=True,
        expect_ptx=_DEC_PTX,
        gqa=4,
        pack_gqa=tile.block_m < 64,
        has_tail_len=True,
    )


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
            assert frozen.variant == "decode_m0"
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

_TRELLIS_LIVE_TAIL_CASES = [
    *arch_covering_params(
        [
            (d, tile, st, pq, tile.block_m < 64)
            for d, tile in _cs.unique_wave_tiles(
                _nv_t.ARCH_TUNINGS["sm120"].tail_d128, _nv_t.ARCH_TUNINGS["sm120"].tail_d256
            )
            for st, pq in _cs.LIVE_TAIL_SPARSE_MODES
        ],
        primary=120,
        canaries=[
            *(
                (a, (d, tile, *_cs.LIVE_TAIL_SPARSE_MODES[i % 3], tile.block_m < 64))
                for a in (80, 89)
                for i, (d, tile) in enumerate(
                    _cs.unique_wave_tiles(
                        _nv_t.ARCH_TUNINGS[f"sm{a}"].tail_d128,
                        _nv_t.ARCH_TUNINGS[f"sm{a}"].tail_d256,
                    )
                )
            ),
            # Unpacked (pack_gqa=False, seq_q >= 64) D=256 canaries guard epilogue-only m_real_tail.
            (
                120,
                (256, _nv_t.ARCH_TUNINGS["sm120"].tail_d256.tiles[0].config, False, False, False),
            ),
            (120, (256, _nv_t.ARCH_TUNINGS["sm120"].tail_d256.tiles[0].config, True, True, False)),
            (89, (256, _nv_t.ARCH_TUNINGS["sm89"].tail_d256.tiles[0].config, True, True, False)),
        ],
        id_fn=lambda a, c: (
            f"sm{a}-d{c[0]}-m{c[1].block_m}-k{c[1].block_k}"
            f"-st{int(c[2])}-pq{int(c[3])}-pk{int(c[4])}"
        ),
    )
]


@pytest.mark.parametrize(
    ("arch", "head_dim", "tile", "sparse_tail", "sparse_pq", "pack_gqa"), _TRELLIS_LIVE_TAIL_CASES
)
def test_trellis_kv_nvidia_live_tail_zero_spills(
    arch: int,
    head_dim: int,
    tile: TileConfig,
    sparse_tail: bool,
    sparse_pq: bool,
    pack_gqa: bool,
) -> None:
    compiled = _compile_live_tail_tile(
        arch,
        head_dim=head_dim,
        tail=tile,
        pack_gqa=pack_gqa,
        sparse_tail=sparse_tail,
        sparse_per_head=sparse_tail,
        sparse_per_query=sparse_pq,
    )
    assert "st.global.v4." in compiled.asm["ptx"]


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
    pytest.param(120, "bt1_tail", 256, id="sm120-bt1-live_tail_d256"),
    pytest.param(120, "bt1_tail", 128, id="sm120-bt1-live_tail_d128"),
    pytest.param(80, "bt1_tail", 128, id="sm80-bt1-live_tail_d128"),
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
            "pdl_max_grid_x": 0,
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
            k, sig = _convrot_kernels.convrot_int8_quantize_head_groups_kernel, _cs.QUANT_GROUPS_SIG
            consts = {**pdl_base, "num_heads_pad": hp, "head_dim": hd, "pdl_max_grid_x": 128}
        else:
            _, gp, static_s, nw = spec
            k, sig = (
                _convrot_kernels.convrot_int8_quantize_head_stride64_kernel,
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
        _, hd = spec
        sched = _resolve_arch(arch).tail_d256 if hd == 256 else _resolve_arch(arch).tail_d128
        _compile_live_tail_tile(
            arch,
            head_dim=hd,
            tail=sched.tiles[-1].config,
            pack_gqa=False,
            gqa=16,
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
    target = AcceleratorTarget("cuda", f"sm{arch}")
    return _nv_be.BACKEND.plan(
        target, _cs.make_attention_inputs(AttentionInputs, **overrides), num_sms=num_sms
    )


def test_trellis_kv_nvidia_stage_config_pdl_and_stage1() -> None:
    """Verify NVIDIA SM8x/SM12x 1-shot plan owns PDL wiring, 2-stage reduce, and fused-tail cap."""
    cr = {"needs_rot_buf": True}
    p = _plan_nv(120, 170, max_pages=32, tail_cap=16, has_tail=True, **cr)
    assert (p.accel_backend, p.use_fused_small_tail) == ("cuda", True)
    assert (p.use_last_cta_quant, p.stage1_chunks, p.stage1_kwargs) == (False, 0, {})
    assert p.eff_split_k >= 16
    assert p.tail_kwargs == {}
    assert p.prep_kwargs == {
        "pdl_launch_dependents": True,
        "pdl_max_grid_x": 0,
        "min_shared_mem": 512,
    }
    assert p.reduce_kwargs == {"pdl_wait": True, "launch_pdl": True}
    assert p.frozen_pass is not None
    assert all(
        p.frozen_pass.kwargs[k] is True for k in ("pdl_wait", "pdl_launch_dependents", "launch_pdl")
    )
    assert p.pdl_epilogue_max_tokens == (4 * 170) // 16

    s1 = _plan_nv(120, 170, max_pages=256, tail_cap=32, has_tail=True)
    assert s1.eff_split_k > 64
    assert s1.use_fused_small_tail is False
    assert s1.stage1_chunks > 0
    assert s1.stage1_kwargs == {"pdl_launch_dependents": True}
    assert s1.tail_kwargs == {"launch_pdl": True}
    assert s1.frozen_pass is not None
    assert s1.frozen_pass.kwargs["pdl_launch_dependents"] is True
    assert s1.reduce_kwargs == {"pdl_wait": True, "launch_pdl": True}

    sep1 = _plan_nv(120, 170, max_pages=32, tail_cap=32, has_tail=True)
    assert (sep1.use_fused_small_tail, sep1.stage1_chunks, sep1.stage1_kwargs) == (False, 0, {})
    assert sep1.tail_kwargs == {"launch_pdl": True}
    assert sep1.frozen_pass is not None
    assert sep1.frozen_pass.kwargs["pdl_launch_dependents"] is True
    assert sep1.reduce_kwargs == {}

    sm8 = _plan_nv(89, 80, max_pages=256, **cr)
    assert sm8.eff_split_k > 64
    assert sm8.stage1_chunks > 0
    assert sm8.stage1_kwargs == {}
    assert sm8.frozen_pass is not None
    assert "pdl_wait" not in sm8.frozen_pass.kwargs
    assert (sm8.prep_kwargs, sm8.tail_kwargs, sm8.reduce_kwargs, sm8.pdl_epilogue_max_tokens) == (
        {},
        {},
        {},
        0,
    )

    to = _plan_nv(120, 170, tail_cap=16, has_frozen=False, has_tail=True, **cr)
    assert (to.frozen_pass, to.prep_kwargs, to.tail_kwargs, to.stage1_chunks, to.stage1_kwargs) == (
        None,
        {},
        {},
        0,
        {},
    )
    assert to.reduce_kwargs == {}
    assert to.pdl_epilogue_max_tokens == (4 * 170) // 16


def test_trellis_kv_nvidia_batched_mtp_live_tail_routing() -> None:
    """Verify batched MTP routes to 2-D live_tail while preserving B=1/Q=1 and decode_m0 PDL."""
    base = {"q_heads": 32, "kv_heads": 4, "max_pages": 32, "has_tail": True}
    b1_mtp = _plan_nv(120, 170, batch=1, seq_q=4, tail_cap=16, **base)
    b16_q1 = _plan_nv(120, 170, batch=16, seq_q=1, tail_cap=16, **base)
    b16_mtp = _plan_nv(120, 170, batch=16, seq_q=4, tail_cap=16, **base)
    b16_cap8 = _plan_nv(120, 170, batch=16, seq_q=4, tail_cap=8, **base)
    b1_sm89_small = _plan_nv(89, 24, batch=1, seq_q=8, tail_cap=16, **base)
    b32_m0_mtp = _plan_nv(120, 170, batch=32, seq_q=2, tail_cap=16, **base)

    assert b1_mtp.use_fused_small_tail is True
    assert b16_q1.use_fused_small_tail is True
    assert b16_mtp.use_fused_small_tail is False
    assert b16_cap8.use_fused_small_tail is True
    assert b1_sm89_small.use_fused_small_tail is True
    assert b32_m0_mtp.use_fused_small_tail is False
    assert b32_m0_mtp.frozen_pass is not None
    assert b32_m0_mtp.frozen_pass.block_m == 16
    assert b32_m0_mtp.tail_kwargs == {"launch_pdl": True}
    assert b32_m0_mtp.reduce_kwargs == {}


def test_trellis_kv_nvidia_sparse_union_and_encoder_plan() -> None:
    """Verify NVIDIA 1-shot plan handles 32K/64K hash, bitonic shared, and encoder tiers."""
    sp = {"is_sparse": True, "sparse_per_query": True, "block_tokens": 4}

    h32 = _plan_nv(120, 170, seq_q=128, q_heads=8, max_pages=256, max_blocks=256, **sp)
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

    bit_sh = _plan_nv(
        120,
        170,
        seq_q=256,
        max_pages=512,
        max_blocks=4096,
        is_sparse=True,
        sparse_per_query=False,
        has_sparse_window=True,
        block_tokens=4,
    )
    assert (bit_sh.use_sparse_union, bit_sh.hash_union, bit_sh.fallback_pass) == (True, None, None)
    assert (bit_sh.bitonic_union_pad, bit_sh.bitonic_union_warps) == (4096, 16)

    target_120 = AcceleratorTarget("cuda", "sm120")
    for toks, smem, pairs in ((128, True, 1), (32768, False, 4)):
        enc = _nv_be.BACKEND.plan_encoder_for_target(
            target_120, bpw=4, head_dim=128, total_tokens=toks, fuse_kv=True, num_sms=170
        )
        if smem:
            assert (enc.rht_num_warps, enc.grid_ctas) == (4, 128)
        else:
            assert enc.grid_ctas >= 170
        launch: Any = enc.launch
        assert type(launch).__name__ == "NvidiaEncoderLaunch"
        assert (launch.smem_bp, launch.pairs, launch.grid_ctas) == (smem, pairs, enc.grid_ctas)


def test_trellis_kv_sparse_union_reconciles_with_shrunk_frozen_block_m() -> None:
    """Verify sparse-union grouping shrinks or disables when frozen schedule omits larger tiles."""
    sm86_target = AcceleratorTarget("cuda", "sm86")
    sm86_arch = _resolve_arch(86)
    inp = _cs.make_attention_inputs(
        AttentionInputs,
        seq_q=16,
        head_dim=256,
        max_pages=256,
        max_blocks=256,
        is_sparse=True,
        sparse_per_query=True,
        block_tokens=4,
    )
    m0 = TileConfig(16, 256, 32, num_warps=2, num_stages=1, maxnreg=255, variant="decode_m0")
    m1_64 = TileConfig(64, 256, 64, num_warps=8, num_stages=1, variant="prefill_m1")
    m1_128 = TileConfig(128, 256, 64, num_warps=8, num_stages=1, variant="prefill_m1")

    def _plan_tiles(*tiles: TileConfig):
        arch = replace(sm86_arch, frozen_d256=WaveSchedule(tiles=tuple(WaveTile(t) for t in tiles)))
        return _nv_be.make_backend(arch).plan(sm86_target, inp, num_sms=82)

    plan = _plan_tiles(m0, m1_64)
    assert (plan.use_sparse_union, plan.frozen_group_q, plan.n_union_groups) == (True, 8, 2)
    assert plan.frozen_pass is not None
    assert plan.frozen_pass.block_m == 64
    assert plan.frozen_group_q * plan.gqa <= plan.frozen_pass.block_m

    m0_plan = _plan_tiles(m0)
    assert (m0_plan.use_sparse_union, m0_plan.hash_union) == (False, None)
    assert m0_plan.frozen_pass is not None
    assert m0_plan.frozen_pass.block_m == 16

    fb = _plan_tiles(m0, m1_64, m1_128)
    assert fb.use_sparse_union is True
    assert fb.fallback_pass is not None
    assert (fb.fallback_pass.block_m, fb.fallback_pass.kernel) == (
        16,
        _nv_k.trellis_kv_decode_m0_nvidia_kernel,
    )

    no_m0 = _plan_tiles(m1_128)
    assert (no_m0.use_sparse_union, no_m0.hash_union, no_m0.fallback_pass) == (False, None, None)


def test_trellis_kv_nvidia_compile_matrices_cover_arch_tunings() -> None:
    """Guard against silent drift when ARCH_TUNINGS V2 schedules are autotuned."""
    covered_shipped = {(p.values[0], p.values[1], p.values[2]) for p in _ALL_SHIPPED_FROZEN_TILES}
    for a in (80, 89, 120):
        arch = _nv_t.ARCH_TUNINGS[f"sm{a}"]
        assert {p.values[2] for p in _TRELLIS_ENCODER_CASES if p.values[0] == a} == {2, 3, 4, 5, 6}
        for d, sched in ((128, arch.frozen_d128), (256, arch.frozen_d256)):
            for entry in sched.tiles:
                assert (a, d, entry.config) in covered_shipped
        tail_got = {
            (p.values[1], p.values[2]) for p in _TRELLIS_LIVE_TAIL_CASES if p.values[0] == a
        }
        expected_tail = set(_cs.unique_wave_tiles(arch.tail_d128, arch.tail_d256))
        assert expected_tail == tail_got
        assert (arch.reduce.block_size, arch.reduce.num_warps) in {
            (p.values[2][4], p.values[2][5]) for p in _TRELLIS_REDUCE_CASES if p.values[0] == a
        }
    assert {p.values[0] for p in _TRELLIS_SMALL_N_CASES} == {80, 89, 120}
