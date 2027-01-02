"""Offline AMD RDNA4 compile coverage for Trellis KV kernels."""

from typing import Any

import pytest
import triton
from _compile_matrix import arch_covering_params
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    assert_amdgcn_clean,
    assert_warp32_lane_layout,
    hip_target,
)
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import TileConfig
from piper_kernels.attention._trellis_kv import kernels as _trellis_triton
from piper_kernels.attention._trellis_kv._amd import backend as _amd_be
from piper_kernels.attention._trellis_kv._amd import kernels as _amd_k
from piper_kernels.attention._trellis_kv._amd import tuning as _amd_t
from piper_kernels.attention._trellis_kv.contracts import (
    SPARSE_UNION_HASH_CAP_32K,
    SPARSE_UNION_HASH_CAP_64K,
    SPARSE_UNION_HASH_WARPS,
    STAGE1_CHUNK_S,
    STAGE1_WARPS,
    TRELLIS_KV_CIRCULAR_OVERLAP_SPANS,
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_STATE_BITS,
    AttentionInputs,
)
from piper_kernels.weights._convrot.int8 import kernels as _convrot_kernels

from . import _compile_specs as _cs

pytestmark = REQUIRES_LINUX_HIP

_LDS_FENCE = amd_compiler_workarounds.lds_only_fence_options(True)
_ENC_I64_ARGS = "k_bs_s0 k_sc_s0 v_bs_s0 v_sc_s0 w_side_stride x_rot_side_stride x_rms_side_stride"


def _resolve_arch(arch: str) -> _amd_t.AmdArchTuning:
    cfg = _amd_t.resolve_arch_tuning(AcceleratorTarget("hip", arch))
    assert cfg is not None
    return cfg


def _pick_decode_m0_tile(arch: _amd_t.AmdArchTuning, head_dim: int) -> TileConfig:
    sched = arch.frozen_d256 if head_dim == 256 else arch.frozen_d128
    return next(e.config for e in sched.tiles if e.config.variant == "decode_m0")


def _compile_clean(
    source: ASTSource | GluonASTSource,
    arch: str,
    *,
    num_warps: int,
    num_stages: int | None = None,
    lds_fence_opt: bool = False,
    check_lds_only_fences: bool = False,
) -> tuple[Any, str]:
    opts: dict[str, object] = {"num_warps": num_warps}
    if num_stages is not None:
        opts["num_stages"] = num_stages
    if lds_fence_opt:
        opts.update(_LDS_FENCE)
    compiled = triton.compile(source, target=hip_target(arch), options=opts)
    isa = assert_amdgcn_clean(
        compiled,
        max_sgpr_spills=0,
        check_global_scratch=True,
        check_lds_only_fences=check_lds_only_fences,
    )
    return compiled, isa


def _compile_reduce(
    arch: str,
    *,
    head_dim: int,
    block_s: int,
    num_warps: int,
    fused_tail: bool,
    convrot: bool = False,
    check_lds_only_fences: bool = True,
    **overrides: object,
) -> tuple[Any, str]:
    src = ASTSource(
        _trellis_triton.trellis_kv_split_reduce_unrotate_kernel,
        _cs.CONVROT_REDUCE_AMD_SIG if convrot else _cs.REDUCE_AMD_SIG,
        constexprs=_cs.reduce_constexprs(
            backend="hip",
            head_dim=head_dim,
            block_s=block_s,
            fused_tail=fused_tail,
            **overrides,
        ),
        attrs=_cs.REDUCE_ATTRS,
    )
    return _compile_clean(
        src,
        arch,
        num_warps=num_warps,
        lds_fence_opt=True,
        check_lds_only_fences=check_lds_only_fences,
    )


# ---------------------------------------------------------------------------
# Frozen Decode M0, Live Tail, Query Prep, Hash Union, and Aux Kernels
# ---------------------------------------------------------------------------

_PT4_NOPT = {"page_tok": 4, "has_page_table": False}
_FALLBACK_M0 = {"is_fallback_m0": True, "sparse_group_q": 8, "fallback_m_pad": 64}
_DECODE_M0_CASES = [
    pytest.param("gfx1201", (128, 4, False, False, False, True, {}), id="m0_d128_k4_dense"),
    pytest.param("gfx1201", (128, 3, True, False, False, True, {}), id="m0_d128_k3_sparse"),
    pytest.param(
        "gfx1201", (128, 4, True, False, False, True, _PT4_NOPT), id="m0_d128_k4_pt4_nopt"
    ),
    pytest.param("gfx1201", (128, 6, False, False, True, True, {}), id="m0_d128_k6_win"),
    pytest.param("gfx1201", (128, 4, True, True, False, True, {}), id="m0_d128_k4_sparse_pq"),
    pytest.param("gfx1201", (256, 4, False, False, False, True, {}), id="m0_d256_k4_dense"),
    pytest.param("gfx1201", (256, 5, True, False, False, True, {}), id="m0_d256_k5_sparse"),
    pytest.param(
        "gfx1201", (256, 4, True, False, False, True, _PT4_NOPT), id="m0_d256_k4_pt4_nopt"
    ),
    pytest.param("gfx1201", (256, 6, False, False, True, True, {}), id="m0_d256_k6_win"),
    pytest.param("gfx1201", (256, 4, True, True, True, True, {}), id="m0_d256_k4_sparse_pq_win"),
    pytest.param(
        "gfx1201", (256, 6, True, True, True, True, _FALLBACK_M0), id="m0_d256_k6_fallback_win"
    ),
    *(
        pytest.param("gfx1201", (d, 4, True, True, False, False, {"gqa": 24}), id=f"m0_d{d}_gqa24")
        for d in (128, 256)
    ),
    pytest.param("gfx1200", (256, 6, False, False, True, False, {}), id="gfx1200_m0_d256_k6_win"),
    pytest.param(
        "gfx1201",
        (
            256,
            4,
            True,
            False,
            True,
            False,
            {"gqa": 16, "block_tokens": 1, "has_num_blocks": False, "sparse_per_head": False},
        ),
        id="m0_d256_bt1_nonb",
    ),
]


@pytest.mark.parametrize(("arch", "spec"), _DECODE_M0_CASES)
def test_trellis_kv_amd_decode_m0_zero_spills(arch: str, spec: tuple[Any, ...]) -> None:
    """Verify MODE 0 decode kernels compile spill-free and emit vectorized branchless ISA."""
    head_dim, bpw, sparse, per_query, windowed, check_isa, overrides = spec
    frozen = _pick_decode_m0_tile(_resolve_arch(arch), head_dim)
    consts = _cs.decode_constexprs(
        head_dim=head_dim,
        block_m=16,
        k_bpw=bpw,
        v_bpw=bpw,
        **{
            "is_sparse": sparse,
            "sparse_per_head": sparse,
            "sparse_per_query": per_query,
            "has_win_left": windowed,
            "has_win_right": windowed,
            "has_tail_len": windowed,
            "l_bits": 11,
            "has_frozen_page_cap": sparse,
            **overrides,
        },
    )
    src = GluonASTSource(
        _amd_k.trellis_kv_decode_m0_amd_kernel,
        _cs.DECODE_SIG,
        constexprs=consts,
        attrs=_cs.DECODE_ATTRS,
    )
    _, isa = _compile_clean(
        src,
        arch,
        num_warps=frozen.num_warps,
        num_stages=1,
        lds_fence_opt=True,
        check_lds_only_fences=True,
    )
    if check_isa:
        assert "global_store_b128" in isa, "Expected vectorized global_store_b128 epilogue stores"
        max_bar = 2 if head_dim == 256 else 0
        bar_cnt = isa.count("s_barrier_wait")
        assert bar_cnt <= max_bar, (
            f"Expected <={max_bar} s_barrier_wait for D={head_dim}, got {bar_cnt}"
        )
        exec_cnt = isa.count("s_and_saveexec_b32")
        assert exec_cnt <= 4, (
            f"Expected branchless hot-loop loads (<=4 s_and_saveexec_b32), got {exec_cnt}"
        )


_TRELLIS_LIVE_TAIL_AMD_TILES = [
    pytest.param(head_dim, tile, id=f"d{head_dim}-m{tile.block_m}-k{tile.block_k}")
    for head_dim, tile in dict.fromkeys(
        pair
        for arch_name in ("gfx1200", "gfx1201")
        for pair in _cs.unique_wave_tiles(
            _amd_t.ARCH_TUNINGS[arch_name].tail_d128,
            _amd_t.ARCH_TUNINGS[arch_name].tail_d256,
        )
    )
]
_LIVE_TAIL_CASES = [
    *(
        pytest.param((p.values[0], p.values[1], st, st, pq, 8, 4, True), id=f"{tag}-{p.id}")
        for (st, pq), tag in zip(
            _cs.LIVE_TAIL_SPARSE_MODES, ("dense", "sparse", "sparse_pq"), strict=True
        )
        for p in _TRELLIS_LIVE_TAIL_AMD_TILES
    ),
    pytest.param(
        (
            256,
            _amd_t.ARCH_TUNINGS["gfx1201"].tail_d256.tiles[-1].config,
            True,
            False,
            True,
            16,
            1,
            True,
        ),
        id="bt1-d256",
    ),
    # Unpacked (pack_gqa=False, seq_q >= 64) live-tail canaries for D=128 and D=256.
    pytest.param(
        (
            128,
            _amd_t.ARCH_TUNINGS["gfx1201"].tail_d128.tiles[-1].config,
            True,
            True,
            True,
            8,
            4,
            False,
        ),
        id="unpack-sparse_pq-d128",
    ),
    pytest.param(
        (
            256,
            _amd_t.ARCH_TUNINGS["gfx1201"].tail_d256.tiles[0].config,
            True,
            True,
            True,
            8,
            4,
            False,
        ),
        id="unpack-sparse_pq-d256",
    ),
]


@pytest.mark.parametrize("spec", _LIVE_TAIL_CASES)
def test_trellis_kv_amd_live_tail_zero_spills(spec: tuple[Any, ...]) -> None:
    head_dim, tail, sparse_tail, sparse_per_head, sparse_pq, gqa, block_tokens, pack_gqa = spec
    src = ASTSource(
        _trellis_triton.trellis_kv_live_tail_attn_kernel,
        _cs.LIVE_TAIL_SIG,
        constexprs={
            "gqa": gqa,
            "pack_gqa": pack_gqa,
            "has_left": True,
            "has_right": True,
            "block_m": tail.block_m,
            "block_n": tail.block_k,
            "head_dim": head_dim,
            "sparse_tail": sparse_tail,
            "sparse_per_head": sparse_per_head,
            "sparse_per_query": sparse_pq,
            "block_tokens": block_tokens,
        },
        attrs=_cs.LIVE_TAIL_ATTRS,
    )
    _, isa = _compile_clean(
        src,
        "gfx1201",
        num_warps=tail.num_warps,
        num_stages=tail.num_stages,
        lds_fence_opt=True,
        check_lds_only_fences=True,
    )
    assert "global_store_b128" in isa


_PREP_QUERY_CASES = [
    pytest.param("gfx1201", (128, True, False, False, False, {}), id="d128-q-only"),
    pytest.param("gfx1201", (128, True, True, False, False, {}), id="d128-q-tm"),
    pytest.param("gfx1201", (128, True, True, True, False, {}), id="d128-q-tm-pq"),
    pytest.param("gfx1201", (128, True, True, True, True, {}), id="d128-q-tm-pq-ph"),
    pytest.param("gfx1201", (128, False, True, True, True, {}), id="d128-tm-only"),
    pytest.param("gfx1201", (256, True, False, False, False, {}), id="d256-q-only"),
    pytest.param("gfx1201", (256, True, True, True, True, {}), id="d256-q-tm-pq-ph"),
    pytest.param(
        "gfx1200", (256, True, False, False, False, {"pdl_max_grid_x": 0}), id="gfx1200-d256"
    ),
    pytest.param(
        "gfx1201",
        (
            256,
            True,
            True,
            True,
            False,
            {"gqa": 16, "blks_per_page": 64, "has_num_blocks": False, "pdl_max_grid_x": 0},
        ),
        id="bt1-d256-q-tm",
    ),
]


@pytest.mark.parametrize(("arch", "spec"), _PREP_QUERY_CASES)
def test_trellis_kv_amd_prep_query_zero_spills(arch: str, spec: tuple[Any, ...]) -> None:
    head_dim, has_q, has_tm, spq, sph, overrides = spec
    consts = {
        "gqa": 8,
        "pack_gqa": True,
        "head_dim": head_dim,
        "pack_per_query": False,
        "m_pad_per_q": 1,
        "frozen_group_q": 1,
        "pdl_launch_dependents": False,
        "pdl_max_grid_x": 0,
        "has_q_prep": has_q,
        "has_tail_mask": has_tm,
        "sparse_per_head": sph,
        "sparse_per_query": spq,
        "blks_per_page": 16,
        "has_num_pages": has_q,
        "has_num_blocks": True,
        "accelerator_backend": "hip",
        **overrides,
    }
    src = ASTSource(
        _trellis_triton.trellis_kv_prep_query_int8_kernel,
        _cs.PREP_Q_SIG,
        constexprs=consts,
        attrs=_cs.PREP_Q_ATTRS,
    )
    compiled, _ = _compile_clean(src, arch, num_warps=1)
    if has_q:
        assert_warp32_lane_layout(compiled, expected_instr="ds_bpermute_b32")
        if not has_tm:
            assert compiled.metadata.shared == 0, (
                f"Expected 0 B LDS for wave32 WHT D={head_dim}, got {compiled.metadata.shared}"
            )


_HASH_CAPS = (SPARSE_UNION_HASH_CAP_32K, SPARSE_UNION_HASH_CAP_64K)
_HASH_UNION_CASES = [
    *(
        pytest.param(arch, (cap, 16, True, 4, 16, 4, True), id=f"{arch}-cap{cap}")
        for arch in ("gfx1200", "gfx1201")
        for cap in _HASH_CAPS
    ),
    *(
        pytest.param("gfx1201", (cap, 8, False, 2, 64, 1, False), id=f"bt1-cap{cap}")
        for cap in _HASH_CAPS
    ),
]


@pytest.mark.parametrize(("arch", "spec"), _HASH_UNION_CASES)
def test_trellis_kv_amd_sparse_union_hash_zero_spills(arch: str, spec: tuple[Any, ...]) -> None:
    hash_cap, g_q, sph, num_kv_heads, blks_per_page, bt, has_nb = spec
    warps = SPARSE_UNION_HASH_WARPS
    src = GluonASTSource(
        _amd_k.trellis_kv_sparse_union_hash_amd_kernel,
        _cs.UNION_SIG,
        constexprs={
            "g_q": g_q,
            "hash_cap": hash_cap,
            "sparse_per_head": sph,
            "num_kv_heads": num_kv_heads,
            "has_q_offsets": True,
            "has_win_left": True,
            "has_win_right": True,
            "n_warps": warps,
            "blks_per_page": blks_per_page,
            "has_frozen_page_cap": True,
            "block_tokens": bt,
            "has_num_blocks": has_nb,
        },
        attrs=_cs.UNION_ATTRS,
    )
    compiled, isa = _compile_clean(src, arch, num_warps=warps, lds_fence_opt=True)
    # Guard against (blk << 5) | dup_idx == 0xffffffff colliding with EMPTY sentinel.
    assert any("v_cmp_eq_u32_e64" in line and "-1" in line for line in isa.splitlines())
    assert compiled.metadata.shared == hash_cap * 8


_AUX_CASES = [
    pytest.param("prefill_m1", (128, 64, 4, 8, True, 4, 4), id="prefill_m1-d128-bm64-bt4"),
    pytest.param("prefill_m1", (128, 128, 4, 8, True, 4, 8), id="prefill_m1-d128-bm128-bt4"),
    pytest.param("prefill_m1", (128, 256, 6, 8, False, 1, 16), id="prefill_m1-d128-bm256-k6-bt1"),
    pytest.param("prefill_m1", (256, 64, 6, 8, True, 4, 4), id="prefill_m1-d256-bm64-k6-bt4"),
    pytest.param("prefill_m1", (256, 128, 4, 16, False, 1, 8), id="prefill_m1-d256-bm128-bt1"),
    pytest.param("prefill_m1", (256, 256, 6, 8, False, 1, 16), id="prefill_m1-d256-bm256-k6-bt1"),
    *(
        pytest.param("quant_groups", (d, hp), id=f"qgrp-d{d}-hp{hp}")
        for d in (128, 256)
        for hp in (16, 32)
    ),
    pytest.param("quant_s64", (1, 2, False), id="qs64-g1-nw2-dyn"),
    pytest.param("quant_s64", (8, 4, False), id="qs64-g8-nw4-dyn"),
    pytest.param("quant_s64", (16, 8, True), id="qs64-g16-nw8-static"),
    pytest.param("bitonic_union", (False, 8, 1024, 4), id="bitonic-shared-gq8-n1024-nw4"),
    pytest.param("bitonic_union", (False, 32, 4096, 8), id="bitonic-shared-gq32-n4096-nw8"),
    pytest.param("bitonic_union", (False, 32, 8192, 8), id="bitonic-shared-gq32-n8192-nw8"),
    pytest.param("bitonic_union", (True, 2, 8192, 8), id="bitonic-pq-gq2-n8192-nw8"),
]


@pytest.mark.parametrize(("kind", "spec"), _AUX_CASES)
def test_trellis_kv_amd_aux_kernels_zero_spills(kind: str, spec: tuple[Any, ...]) -> None:
    """Verify prefill M1 union, shared bitonic union, and ConvRot quantizers compile spill-free."""
    if kind == "bitonic_union":
        spq, g_q, n_pad, nw = spec
        src: ASTSource | GluonASTSource = ASTSource(
            _trellis_triton.trellis_kv_sparse_block_union_kernel,
            _cs.UNION_SIG,
            constexprs={
                "g_q": g_q,
                "n_pad": n_pad,
                "sparse_per_head": True,
                "sparse_per_query": spq,
                "num_kv_heads": 4,
                "has_q_offsets": True,
                "has_win_left": True,
                "has_win_right": True,
                "blks_per_page": 16,
                "has_frozen_page_cap": True,
                "block_tokens": 4,
                "has_num_blocks": True,
            },
            attrs=_cs.UNION_ATTRS,
        )
        _compile_clean(src, "gfx1201", num_warps=nw)
        return
    if kind == "prefill_m1":
        head_dim, block_m, bpw, gqa, sph, bt, nw = spec
        src = GluonASTSource(
            _amd_k.trellis_kv_prefill_m1_amd_kernel,
            _cs.DECODE_SIG,
            constexprs=_cs.decode_constexprs(
                head_dim=head_dim,
                block_m=block_m,
                k_bpw=bpw,
                v_bpw=bpw,
                gqa=gqa,
                is_sparse=True,
                sparse_per_head=sph,
                sparse_per_query=True,
                block_tokens=bt,
                has_num_blocks=True,
                l_bits=11,
                has_union_mask=True,
                sparse_group_q=8,
                has_frozen_page_cap=True,
            ),
            attrs=_cs.DECODE_ATTRS,
        )
        _compile_clean(src, "gfx1201", num_warps=nw, lds_fence_opt=True, check_lds_only_fences=True)
        return
    if kind == "quant_groups":
        head_dim, heads_pad = spec
        src = ASTSource(
            _convrot_kernels.convrot_int8_quantize_head_groups_kernel,
            _cs.QUANT_GROUPS_SIG,
            constexprs={
                "num_heads_pad": heads_pad,
                "head_dim": head_dim,
                "recip_scale": True,
                "pdl_wait": False,
                "pdl_launch_dependents": False,
                "pdl_max_grid_x": 0,
            },
            attrs=_cs.QUANT_ATTRS,
        )
        _compile_clean(src, "gfx1201", num_warps=1)
        return
    groups_pad, nw, static_scale = spec
    src = ASTSource(
        _convrot_kernels.convrot_int8_quantize_head_stride64_kernel,
        _cs.QUANT_STRIDE64_SIG,
        constexprs={
            "num_groups_pad": groups_pad,
            "has_static_scale": static_scale,
            "recip_scale": True,
            "pdl_wait": False,
            "pdl_launch_dependents": False,
            "pdl_max_grid_x": 0,
        },
        attrs=_cs.QUANT_ATTRS,
    )
    _compile_clean(src, "gfx1201", num_warps=nw, lds_fence_opt=True, check_lds_only_fences=True)


# ---------------------------------------------------------------------------
# Split-Reduce Unrotate (Float & ConvRot) and Viterbi Encoder Matrices
# ---------------------------------------------------------------------------

_TRELLIS_REDUCE_AMD_MODES = (
    (False, 1, 1, 4, 1, False, False, True),
    (False, 1, 1, 4, 1, True, True, True),
    (False, 1, 1, 4, 1, True, True, False),
    (False, 1, 1, 8, 2, False, False, True),
    (False, 1, 1, 8, 2, True, True, True),
    (False, 1, 1, 16, 4, True, True, True),
    (False, 1, 1, 16, 8, True, True, True),
    (False, 1, 1, 32, 8, True, False, True),
    (True, 64, 8, 32, 8, True, True, True),
    (False, 1, 1, 64, 16, True, False, True),
    (False, 1, 1, 64, 16, True, True, True),
    (True, 64, 8, 64, 16, True, True, True),
)
_TRELLIS_REDUCE_AMD_CASES = arch_covering_params(
    _TRELLIS_REDUCE_AMD_MODES,
    primary=256,
    canaries=[(128, _TRELLIS_REDUCE_AMD_MODES[i]) for i in (2, 4, 5, 6, 9, 11)],
    id_fn=lambda d, c: (
        f"d{d}-bs{c[3]}-nw{c[4]}-fpq{int(c[0])}-g{int(c[5])}-ft{int(c[6])}-fr{int(c[7])}"
    ),
)
_REDUCE_ALL_CASES = [
    *(pytest.param("gfx1201", (*p.values, 8, 4, None), id=p.id) for p in _TRELLIS_REDUCE_AMD_CASES),
    pytest.param(
        "gfx1200",
        (256, False, 1, 1, 64, 16, True, True, True, 8, 4, 2),
        id="gfx1200-d256-ft",
    ),
    pytest.param(
        "gfx1201",
        (256, False, 1, 1, 64, 16, True, True, True, 16, 1, 4),
        id="bt1-d256-ft",
    ),
]


@pytest.mark.parametrize(
    ("arch", "head_dim", "fpq", "mpq", "fgq"),
    [
        ("gfx1201", 128, False, 1, 1),
        ("gfx1201", 256, False, 1, 1),
        ("gfx1201", 128, True, 64, 8),
        ("gfx1200", 256, False, 1, 1),
    ],
)
def test_trellis_kv_amd_stage1_reduce_zero_spills(
    arch: str, head_dim: int, fpq: bool, mpq: int, fgq: int
) -> None:
    src = ASTSource(
        _trellis_triton.trellis_kv_split_reduce_stage1_kernel,
        _cs.STAGE1_SIG,
        constexprs={
            "gqa": 8,
            "pack_gqa": True,
            "head_dim": head_dim,
            "chunk_s": STAGE1_CHUNK_S,
            "frozen_per_query": fpq,
            "m_pad_per_q": mpq,
            "frozen_group_q": fgq,
            "pdl_launch_dependents": False,
        },
        attrs=_cs.STAGE1_ATTRS,
    )
    _compile_clean(
        src, arch, num_warps=STAGE1_WARPS, lds_fence_opt=True, check_lds_only_fences=True
    )


@pytest.mark.parametrize(
    ("arch", "head_dim", "block_s", "nw", "convrot"),
    [
        ("gfx1201", 128, 16, 4, False),
        ("gfx1201", 256, 16, 4, False),
        ("gfx1201", 128, 4, 4, True),
        ("gfx1201", 256, 16, 4, True),
        ("gfx1200", 256, 4, 4, True),
    ],
)
def test_trellis_kv_amd_stage2_frozen_flat_reduce_zero_spills(
    arch: str, head_dim: int, block_s: int, nw: int, convrot: bool
) -> None:
    """Verify stage-2 frozen_flat=True float & ConvRot last-CTA reduce compile spill-free."""
    extra: dict[str, object] = (
        {
            "convrot": True,
            "check_lds_only_fences": False,
            "convrot_h4_groups": min(256, head_dim),
            "needs_stride64": head_dim == 128,
            "has_static_scale": False,
            "use_last_cta_quant": True,
            "num_heads_pad": 16,
            "tail_mask_words": 2,
        }
        if convrot
        else {"tail_mask_words": 2}
    )
    _compile_reduce(
        arch,
        head_dim=head_dim,
        block_s=block_s,
        num_warps=nw,
        fused_tail=True,
        has_frozen=True,
        frozen_flat=True,
        has_gate=True,
        has_num_pages=True,
        **extra,
    )


@pytest.mark.parametrize(("arch", "spec"), _REDUCE_ALL_CASES)
def test_trellis_kv_amd_reduce_unrotate_zero_spills(arch: str, spec: tuple[Any, ...]) -> None:
    (
        head_dim,
        frozen_per_query,
        m_pad_per_q,
        frozen_group_q,
        block_s,
        nw,
        has_gate,
        fused_tail,
        has_frozen,
        gqa,
        block_tokens,
        tail_mask_words,
    ) = spec
    _compile_reduce(
        arch,
        head_dim=head_dim,
        block_s=block_s,
        num_warps=nw,
        fused_tail=fused_tail,
        gqa=gqa,
        block_tokens=block_tokens,
        has_frozen=has_frozen,
        frozen_per_query=frozen_per_query,
        m_pad_per_q=m_pad_per_q,
        frozen_group_q=frozen_group_q,
        has_gate=has_gate,
        tail_mask_words=(2 if fused_tail else 1) if tail_mask_words is None else tail_mask_words,
        has_num_pages=has_frozen,
    )


_TRELLIS_CONVROT_REDUCE_AMD_MODES = (
    (16, False, 16, 64, 16, False, True),
    (64, False, 16, 64, 16, True, True),
    (256, False, 16, 32, 8, False, True),
    (256, False, 32, 32, 8, True, True),
    (256, False, 16, 16, 8, True, True),
    (256, False, 16, 16, 4, True, True),
    (256, False, 16, 8, 4, True, True),
    (256, True, 16, 64, 16, True, True),
    (256, False, 32, 4, 4, True, False),
    (256, False, 32, 64, 16, True, True),
)
_TRELLIS_CONVROT_REDUCE_AMD_CASES = arch_covering_params(
    _TRELLIS_CONVROT_REDUCE_AMD_MODES,
    primary=128,
    canaries=[(256, _TRELLIS_CONVROT_REDUCE_AMD_MODES[i]) for i in (0, 1, 5, 6, 7, 8, 9)],
    id_fn=lambda d, c: (
        f"d{d}-gs{c[0]}-st{int(c[1])}-hp{c[2]}-bs{c[3]}-nw{c[4]}-ft{int(c[5])}-fr{int(c[6])}"
    ),
)
_CONVROT_REDUCE_ALL_CASES = [
    *(pytest.param("gfx1201", p.values, id=p.id) for p in _TRELLIS_CONVROT_REDUCE_AMD_CASES),
    pytest.param("gfx1200", (256, 256, False, 16, 64, 16, True, True), id="gfx1200-d256-gs256"),
]


@pytest.mark.parametrize(("arch", "spec"), _CONVROT_REDUCE_ALL_CASES)
def test_trellis_kv_amd_convrot_reduce_zero_spills(arch: str, spec: tuple[Any, ...]) -> None:
    head_dim, gs, static_scale, nhp, block_s, nw, fused_tail, has_frozen = spec
    needs_stride64 = (gs == 256) and (head_dim == 128)
    needs_done_cnt = (not static_scale) or needs_stride64
    compiled, amdgcn = _compile_reduce(
        arch,
        head_dim=head_dim,
        block_s=block_s,
        num_warps=nw,
        fused_tail=fused_tail,
        convrot=True,
        check_lds_only_fences=not needs_done_cnt,
        has_frozen=has_frozen,
        frozen_per_query=has_frozen,
        m_pad_per_q=16,
        frozen_group_q=8,
        convrot_h4_groups=min(gs, head_dim),
        needs_stride64=needs_stride64,
        has_static_scale=static_scale,
        use_last_cta_quant=needs_done_cnt,
        num_heads_pad=nhp,
        tail_mask_words=2 if fused_tail else 1,
        has_num_pages=has_frozen,
    )
    if head_dim == 256:
        assert_warp32_lane_layout(compiled, expected_instr="ds_bpermute_b32")
    if needs_done_cnt:
        for instr in (
            "s_wait_storecnt 0x0",
            "global_atomic_add_u32",
            "global_atomic_swap_b32",
            "scope:SCOPE_DEV",
        ):
            assert instr in amdgcn
    else:
        assert "global_atomic_add_u32" not in amdgcn


@pytest.mark.parametrize(
    ("arch", "head_dim", "bpw", "page_tokens", "fuse_kv"),
    [
        ("gfx1201", 128, 2, 64, True),
        ("gfx1201", 128, 3, 64, True),
        ("gfx1201", 128, 4, 64, True),
        ("gfx1201", 128, 4, 64, False),
        ("gfx1201", 128, 4, 4, True),
        ("gfx1201", 128, 5, 64, True),
        ("gfx1201", 128, 6, 64, True),
        ("gfx1201", 256, 2, 64, True),
        ("gfx1201", 256, 4, 64, True),
        ("gfx1201", 256, 4, 4, False),
        ("gfx1201", 256, 6, 64, True),
        ("gfx1200", 256, 4, 4, True),
    ],
)
def test_trellis_kv_amd_viterbi_encoder_zero_spills(
    arch: str, head_dim: int, bpw: int, page_tokens: int, fuse_kv: bool
) -> None:
    l_bits = TRELLIS_KV_STATE_BITS
    m_bits = l_bits - bpw
    cap = 1 << m_bits
    enc_plan = _amd_be.BACKEND.plan_encoder_for_target(
        AcceleratorTarget("hip", arch),
        bpw=bpw,
        head_dim=head_dim,
        total_tokens=page_tokens * 2,
        fuse_kv=fuse_kv,
        num_wgps=32,
    )
    threads = enc_plan.num_warps * 32
    sig = _cs.build_sig(
        (
            ("*u64", "w_pairs_u64_ptr"),
            ("*u16" if bpw == 2 else "*u32", "bp_ptr"),
            ("*fp16", "x_rot_t_ptr"),
            ("*u32", "q0_h2_ptr k_bs_ptr v_bs_ptr"),
            ("*fp32", "x_rms_ptr k_sc_ptr v_sc_ptr"),
            ("*i32", "page_ids_ptr"),
            ("i64", _ENC_I64_ARGS),
            ("i32", "num_groups_per_side total_tokens grid_slots num_pool_pages kv_heads"),
        )
    )
    src = GluonASTSource(
        _amd_k.trellis_kv_viterbi_encode_paged_amd_kernel,
        sig,
        constexprs={
            "page_tok": page_tokens,
            "t": head_dim,
            "state_bits": l_bits,
            "step_bits": bpw,
            "cap": cap,
            "na": 1 << bpw,
            "span": TRELLIS_KV_CIRCULAR_OVERLAP_SPANS[bpw],
            "wpb": (bpw * head_dim) // 32,
            "inv_scale": TRELLIS_KV_INV_CODE_SCALE,
            "is_value": False,
            "threads": threads,
            "states_per_th": cap // threads,
            "use_readlane": (m_bits < bpw) and (cap == 32),
            "fuse_kv": fuse_kv,
        },
        attrs=_cs.div16_attrs(range(10)),
    )
    _compile_clean(src, arch, num_warps=threads // 32, lds_fence_opt=True)


# ---------------------------------------------------------------------------
# CPU Stage Planning and Tuning Matrix Coverage Guards
# ---------------------------------------------------------------------------


def test_trellis_kv_amd_stage_config_and_sparse_union_plans() -> None:
    """Verify AMD gfx120x stage planning, encoder launch, and 32 KB/64 KB/bitonic union tiers."""
    target = AcceleratorTarget("hip", "gfx1201")
    convrot_base = {"has_tail": True, "needs_rot_buf": True}

    def _plan(**kw: Any) -> Any:
        return _amd_be.BACKEND.plan(
            target, _cs.make_attention_inputs(AttentionInputs, **kw), num_wgps=32
        )

    m1 = _plan(max_pages=16, tail_cap=64, **convrot_base)
    assert (m1.accel_backend, m1.eff_split_k, m1.reduce_block_s, m1.reduce_num_warps) == (
        "hip",
        32,
        32,
        8,
    )
    assert (m1.use_fused_small_tail, m1.use_last_cta_quant, m1.stage1_chunks) == (True, True, 0)
    assert (m1.prep_kwargs, m1.stage1_kwargs, m1.pdl_epilogue_max_tokens) == ({}, {}, 0)
    assert m1.tail_kwargs == m1.reduce_kwargs == _LDS_FENCE

    # Long-context decode (128K, 32:2 GQA -> total_rows=32 > 32//2) stays 1-stage (64/16).
    long_m1 = _plan(q_heads=32, kv_heads=2, max_pages=2048, **convrot_base)
    assert long_m1.eff_split_k > 128
    assert (
        long_m1.reduce_block_s,
        long_m1.reduce_num_warps,
        long_m1.stage1_chunks,
        long_m1.stage1_kwargs,
    ) == (64, 16, 0, {})

    # Low-row wide Split-KV (128K, 16:1 GQA -> total_rows=16 <= 32//2) activates shared 2-stage.
    long_s1 = _plan(q_heads=16, kv_heads=1, max_pages=2048, **convrot_base)
    assert long_s1.eff_split_k > 128
    assert (
        long_s1.stage1_chunks,
        long_s1.stage1_kwargs,
        long_s1.reduce_block_s <= 16,
    ) == ((long_s1.eff_split_k + STAGE1_CHUNK_S - 1) // STAGE1_CHUNK_S, _LDS_FENCE, True)

    # Medium-M verify (seq_q=4, 32:2 GQA -> m=64) uses prefill_m1 bm=64 instead of padding to 256.
    mtp4 = _plan(seq_q=4, q_heads=32, kv_heads=2, max_pages=2048)
    assert mtp4.frozen_pass is not None
    assert mtp4.frozen_pass.block_m == 64

    # seq_q<=8 fuses tails up to fused_tail_max_cap; exceeding cap/last_cta_quant splits them out.
    arch_cfg = _resolve_arch("gfx1201")
    fused_cap, quant_tok = (
        arch_cfg.fused_tail_max_cap.limit,
        arch_cfg.last_cta_quant_max_tokens.limit,
    )
    verify_fused = _plan(
        batch=1,
        seq_q=4,
        max_pages=16,
        tail_cap=64 if fused_cap is None else fused_cap,
        **convrot_base,
    )
    assert (verify_fused.use_fused_small_tail, verify_fused.use_last_cta_quant) == (True, True)

    batch_plan = _plan(
        batch=32 if quant_tok is None else quant_tok // 4 + 1,
        seq_q=4,
        max_pages=4,
        tail_cap=256 if fused_cap is None else fused_cap + 64,
        **convrot_base,
    )
    assert (batch_plan.use_fused_small_tail, batch_plan.use_last_cta_quant) == (
        fused_cap is None,
        quant_tok is None,
    )
    assert 1 <= batch_plan.eff_split_k <= 8
    exp_bs = min(
        arch_cfg.reduce.block_size,
        max(4, 1 << (batch_plan.eff_split_k - 1).bit_length()),
    )
    assert (batch_plan.reduce_block_s, batch_plan.reduce_num_warps) == (
        exp_bs,
        min(arch_cfg.reduce.num_warps, exp_bs // 4),
    )

    # 1-shot encoder planning resolves grid sizing and warps cleanly on CPU.
    enc_plan = _amd_be.BACKEND.plan_encoder_for_target(
        target, bpw=4, head_dim=128, total_tokens=1024, fuse_kv=True, num_wgps=32
    )
    assert (enc_plan.rht_num_warps, enc_plan.num_warps) == (4, 4)
    assert 1 <= enc_plan.grid_ctas <= 32 * 8
    enc_launch: Any = enc_plan.launch
    assert type(enc_launch).__name__ == "AmdEncoderLaunch"
    assert (enc_launch.grid_ctas, enc_launch.num_warps, enc_launch.bp_step_stride) == (
        enc_plan.grid_ctas,
        enc_plan.num_warps,
        128,
    )

    # Sparse union tiers: 32 KB LDS hash -> 64 KB LDS hash -> shared bitonic.
    spq_base = {"seq_q": 64, "is_sparse": True, "sparse_per_query": True, "block_tokens": 4}
    hash32 = _plan(max_pages=256, max_blocks=256, **spq_base)
    assert hash32.use_sparse_union is True
    assert hash32.hash_union is not None
    assert hash32.hash_union.kwargs["hash_cap"] == 4096
    assert hash32.frozen_pass is not None
    assert hash32.fallback_pass is not None
    assert hash32.fallback_pass.block_m == 16
    assert hash32.m_pad == hash32.n_union_groups * hash32.frozen_pass.block_m + 16

    hash64 = _plan(max_pages=512, max_blocks=2048, **spq_base)
    assert hash64.use_sparse_union is True
    assert hash64.hash_union is not None
    assert hash64.hash_union.kwargs["hash_cap"] == 8192
    assert hash64.fallback_pass is not None

    bit_sh = _plan(
        head_dim=256,
        seq_q=256,
        max_pages=512,
        max_blocks=4096,
        is_sparse=True,
        sparse_per_query=False,
        has_sparse_window=True,
        block_tokens=4,
    )
    assert (bit_sh.use_sparse_union, bit_sh.hash_union, bit_sh.fallback_pass) == (True, None, None)
    assert (bit_sh.bitonic_union_pad, bit_sh.bitonic_union_warps) == (4096, 8)


def test_trellis_kv_amd_batched_mtp_live_tail_routing() -> None:
    """Verify B=1 MTP preserves fused small tail on 14/32-WGP RDNA4 while batched MTP splits."""
    base = {"q_heads": 32, "kv_heads": 4, "max_pages": 16, "tail_cap": 16, "has_tail": True}
    b1_1201 = _amd_be.BACKEND.plan(
        AcceleratorTarget("hip", "gfx1201"),
        _cs.make_attention_inputs(AttentionInputs, batch=1, seq_q=8, **base),
        num_wgps=32,
    )
    b1_1200 = _amd_be.BACKEND.plan(
        AcceleratorTarget("hip", "gfx1200"),
        _cs.make_attention_inputs(AttentionInputs, batch=1, seq_q=8, **base),
        num_wgps=14,
    )
    batched_1201 = _amd_be.BACKEND.plan(
        AcceleratorTarget("hip", "gfx1201"),
        _cs.make_attention_inputs(AttentionInputs, batch=8, seq_q=4, **base),
        num_wgps=32,
    )
    assert b1_1201.use_fused_small_tail is True
    assert b1_1200.use_fused_small_tail is True
    assert batched_1201.use_fused_small_tail is False


def test_trellis_kv_amd_compile_matrices_cover_arch_tunings() -> None:
    """Guard against silent drift when AMD ARCH_TUNINGS V2 schedules are autotuned."""
    covered_tail = {(p.values[0], p.values[1]) for p in _TRELLIS_LIVE_TAIL_AMD_TILES}
    covered_decode_d = {p.values[1][0] for p in _DECODE_M0_CASES}
    covered_prefill = {
        (p.values[1][0], p.values[1][1], p.values[1][6])
        for p in _AUX_CASES
        if p.values[0] == "prefill_m1"
    }
    covered_bitonic = {
        (p.values[1][2], p.values[1][3]) for p in _AUX_CASES if p.values[0] == "bitonic_union"
    }
    covered_float_reduce = {(p.values[4], p.values[5]) for p in _TRELLIS_REDUCE_AMD_CASES}
    covered_convrot_reduce = {(p.values[4], p.values[5]) for p in _TRELLIS_CONVROT_REDUCE_AMD_CASES}
    for arch_name in ("gfx1200", "gfx1201"):
        arch_tuning = _amd_t.ARCH_TUNINGS[arch_name]
        assert (
            arch_tuning.sparse_union.block_size,
            arch_tuning.sparse_union.num_warps,
        ) in covered_bitonic
        expected_tail = set(_cs.unique_wave_tiles(arch_tuning.tail_d128, arch_tuning.tail_d256))
        assert expected_tail <= covered_tail
        for head_dim, sched in ((128, arch_tuning.frozen_d128), (256, arch_tuning.frozen_d256)):
            for entry in sched.tiles:
                cfg = entry.config
                if cfg.variant == "decode_m0":
                    assert head_dim in covered_decode_d
                else:
                    assert (head_dim, cfg.block_m, cfg.num_warps) in covered_prefill
        red = arch_tuning.reduce
        assert (red.block_size, red.num_warps) in covered_float_reduce
        assert (
            red.block_size,
            max(_amd_t.AMD_LAST_CTA_MIN_WARPS, red.num_warps),
        ) in covered_convrot_reduce
