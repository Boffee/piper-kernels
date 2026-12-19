"""Offline AMD RDNA4 compile coverage for Trellis KV kernels."""

from typing import Any

import pytest
import triton
from _compile_matrix import arch_covering_params
from _compile_resources import REQUIRES_LINUX_HIP, assert_amdgcn_clean, hip_target
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._trellis_kv import kernels as _trellis_triton
from piper_kernels.attention._trellis_kv._amd import backend as _trellis_amd_backend
from piper_kernels.attention._trellis_kv._amd import kernels as _trellis_amd_kernels
from piper_kernels.attention._trellis_kv._amd import tuning as _trellis_amd_tuning
from piper_kernels.attention._trellis_kv.contracts import (
    TRELLIS_KV_CIRCULAR_OVERLAP_SPANS,
    TRELLIS_KV_INV_CODE_SCALE,
    TRELLIS_KV_STATE_BITS,
    AttentionInputs,
)

from ._compile_specs import (
    CONVROT_REDUCE_AMD_SIG,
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
    REDUCE_AMD_SIG,
    REDUCE_ATTRS,
    STAGE1_ATTRS,
    STAGE1_SIG,
    UNION_ATTRS,
    UNION_SIG,
    assert_warp32_lane_layout,
    build_sig,
    decode_constexprs,
    div16_attrs,
    make_attention_inputs,
    reduce_constexprs,
    unique_tail_rule_probes,
)

pytestmark = REQUIRES_LINUX_HIP


def _compile_trellis_m0_amd(  # noqa: PLR0913 - test helper parameters
    architecture: str,
    *,
    head_dim: int,
    k_bpw: int,
    v_bpw: int,
    sparse: bool,
    per_query: bool,
    windowed: bool,
    is_fallback: bool = False,
    page_tokens: int = 64,
    has_page_table: bool = True,
    gqa: int = 8,
    block_tokens: int = 4,
    has_num_blocks: bool = True,
    sparse_per_head: bool | None = None,
):
    arch = _trellis_amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", architecture))
    assert arch is not None
    frozen = _trellis_amd_tuning.match_rule(arch.frozen.rules, head_dim=head_dim, m=8)
    return triton.compile(
        GluonASTSource(
            _trellis_amd_kernels.trellis_kv_decode_m0_amd_kernel,
            DECODE_SIG,
            constexprs=decode_constexprs(
                head_dim=head_dim,
                block_m=16,
                k_bpw=k_bpw,
                v_bpw=v_bpw,
                gqa=gqa,
                has_page_table=has_page_table,
                is_sparse=sparse,
                sparse_per_head=sparse if sparse_per_head is None else sparse_per_head,
                sparse_per_query=per_query,
                has_win_left=windowed,
                has_win_right=windowed,
                has_tail_len=windowed,
                page_tok=page_tokens,
                block_tokens=block_tokens,
                has_num_blocks=has_num_blocks,
                l_bits=11,
                sparse_group_q=8 if is_fallback else 1,
                is_fallback_m0=is_fallback,
                fallback_m_pad=64 if is_fallback else 1,
                has_frozen_page_cap=sparse,
            ),
            attrs=DECODE_ATTRS,
        ),
        target=hip_target(architecture),
        options={
            "num_warps": frozen.warps,
            "num_stages": 1,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )


@pytest.mark.parametrize(
    (
        "head_dim",
        "k_bpw",
        "v_bpw",
        "sparse",
        "per_query",
        "windowed",
        "is_fallback",
        "page_tokens",
        "has_page_table",
    ),
    [
        pytest.param(128, 4, 4, False, False, False, False, 64, True, id="m0_d128_k4_dense"),
        pytest.param(128, 3, 3, True, False, False, False, 64, True, id="m0_d128_k3_sparse"),
        pytest.param(128, 4, 4, True, False, False, False, 4, False, id="m0_d128_k4_pt4_nopt"),
        pytest.param(128, 6, 6, False, False, True, False, 64, True, id="m0_d128_k6_win"),
        pytest.param(128, 4, 4, True, True, False, False, 64, True, id="m0_d128_k4_sparse_pq"),
        pytest.param(256, 4, 4, False, False, False, False, 64, True, id="m0_d256_k4_dense"),
        pytest.param(256, 5, 5, True, False, False, False, 64, True, id="m0_d256_k5_sparse"),
        pytest.param(256, 4, 4, True, False, False, False, 4, False, id="m0_d256_k4_pt4_nopt"),
        pytest.param(256, 6, 6, False, False, True, False, 64, True, id="m0_d256_k6_win"),
        pytest.param(256, 4, 4, True, True, True, False, 64, True, id="m0_d256_k4_sparse_pq_win"),
        pytest.param(256, 6, 6, True, True, True, True, 64, True, id="m0_d256_k6_fallback_win"),
    ],
)
def test_trellis_kv_amd_decode_m0_compile_zero_spills(
    head_dim: int,
    k_bpw: int,
    v_bpw: int,
    sparse: bool,
    per_query: bool,
    windowed: bool,
    is_fallback: bool,
    page_tokens: int,
    has_page_table: bool,
) -> None:
    compiled = _compile_trellis_m0_amd(
        "gfx1201",
        head_dim=head_dim,
        k_bpw=k_bpw,
        v_bpw=v_bpw,
        sparse=sparse,
        per_query=per_query,
        windowed=windowed,
        is_fallback=is_fallback,
        page_tokens=page_tokens,
        has_page_table=has_page_table,
    )
    isa = assert_amdgcn_clean(
        compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )
    assert "global_store_b128" in isa, "Expected vectorized global_store_b128 epilogue stores"
    max_bar = 2 if head_dim == 256 else 0
    assert isa.count("s_barrier_wait") <= max_bar, (
        f"Expected <={max_bar} s_barrier_wait for D={head_dim}, got {isa.count('s_barrier_wait')}"
    )
    assert isa.count("s_and_saveexec_b32") <= 4, (
        f"Expected branchless hot-loop loads (<=4 s_and_saveexec_b32), "
        f"got {isa.count('s_and_saveexec_b32')}"
    )


@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_amd_decode_m0_multi_block_per_query_zero_spills(head_dim: int) -> None:
    """Verify MODE 0 sparse per-query with GQA > 16 (M_BLOCKS_PER_Q > 1) compiles cleanly."""
    compiled = _compile_trellis_m0_amd(
        "gfx1201",
        head_dim=head_dim,
        k_bpw=4,
        v_bpw=4,
        sparse=True,
        per_query=True,
        windowed=False,
        gqa=24,
    )
    assert_amdgcn_clean(
        compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )


def _compile_reduce_amd(
    architecture: str,
    *,
    head_dim: int,
    block_s: int,
    num_warps: int,
    fused_tail: bool,
    convrot: bool = False,
    **const_overrides: object,
):
    return triton.compile(
        ASTSource(
            _trellis_triton.trellis_kv_split_reduce_unrotate_kernel,
            CONVROT_REDUCE_AMD_SIG if convrot else REDUCE_AMD_SIG,
            constexprs=reduce_constexprs(
                backend="hip",
                head_dim=head_dim,
                block_s=block_s,
                fused_tail=fused_tail,
                **const_overrides,
            ),
            attrs=REDUCE_ATTRS,
        ),
        target=hip_target(architecture),
        options={"num_warps": num_warps, **amd_compiler_workarounds.lds_only_fence_options(True)},
    )


def _compile_reduce_convrot_amd(
    architecture: str,
    *,
    head_dim: int,
    group_size: int,
    static_scale: bool,
    num_heads_pad: int = 16,
    block_s: int = 32,
    num_warps: int = 8,
    frozen_flat: bool = False,
    fused_tail: bool = False,
    has_frozen: bool = True,
):
    needs_stride64 = (group_size == 256) and (head_dim == 128)
    return _compile_reduce_amd(
        architecture,
        head_dim=head_dim,
        block_s=block_s,
        num_warps=num_warps,
        fused_tail=fused_tail,
        convrot=True,
        has_frozen=has_frozen,
        frozen_per_query=has_frozen and (not frozen_flat),
        m_pad_per_q=16,
        frozen_group_q=8,
        frozen_flat=frozen_flat,
        convrot_h4_groups=min(group_size, head_dim),
        needs_stride64=needs_stride64,
        has_static_scale=static_scale,
        use_last_cta_quant=(not static_scale) or needs_stride64,
        num_heads_pad=num_heads_pad,
        tail_mask_words=2 if fused_tail else 1,
        has_num_pages=has_frozen,
    )


_TRELLIS_LIVE_TAIL_AMD_HEAD_M_CASES = [
    pytest.param(head_dim, m_real, id=f"d{head_dim}-m{m_real}")
    for head_dim, m_real in unique_tail_rule_probes(
        _trellis_amd_tuning.ARCH_TUNINGS["gfx1201"].tail.rules,
        _trellis_amd_tuning.match_rule,
    )
]


@pytest.mark.parametrize(("head_dim", "m_real"), _TRELLIS_LIVE_TAIL_AMD_HEAD_M_CASES)
@pytest.mark.parametrize(
    ("sparse_tail", "sparse_pq"),
    [
        pytest.param(st, pq, id=tag)
        for (st, pq), tag in zip(
            LIVE_TAIL_SPARSE_MODES, ("dense", "sparse", "sparse_pq"), strict=True
        )
    ],
)
def test_trellis_kv_amd_live_tail_zero_spills(
    head_dim: int, m_real: int, sparse_tail: bool, sparse_pq: bool
) -> None:
    arch = _trellis_amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1201"))
    assert arch is not None
    tail = _trellis_amd_tuning.match_rule(arch.tail.rules, head_dim=head_dim, m=m_real)
    compiled = triton.compile(
        ASTSource(
            _trellis_triton.trellis_kv_live_tail_attn_kernel,
            LIVE_TAIL_SIG,
            constexprs={
                "gqa": 8,
                "pack_gqa": True,
                "has_left": True,
                "has_right": True,
                "block_m": tail.bm,
                "block_n": tail.bn,
                "head_dim": head_dim,
                "sparse_tail": sparse_tail,
                "sparse_per_head": sparse_tail,
                "sparse_per_query": sparse_pq,
                "block_tokens": 4,
            },
            attrs=LIVE_TAIL_ATTRS,
        ),
        target=hip_target("gfx1201"),
        options={
            "num_warps": tail.warps,
            "num_stages": tail.stages,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )
    assert_amdgcn_clean(
        compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )


@pytest.mark.parametrize(
    ("head_dim", "has_q", "has_tm", "spq", "sph"),
    [
        pytest.param(128, True, False, False, False, id="d128-q-only"),
        pytest.param(128, True, True, False, False, id="d128-q-tm"),
        pytest.param(128, True, True, True, False, id="d128-q-tm-pq"),
        pytest.param(128, True, True, True, True, id="d128-q-tm-pq-ph"),
        pytest.param(128, False, True, True, True, id="d128-tm-only"),
        pytest.param(256, True, False, False, False, id="d256-q-only"),
        pytest.param(256, True, True, True, True, id="d256-q-tm-pq-ph"),
    ],
)
def test_trellis_kv_amd_prep_query_zero_spills(
    head_dim: int,
    has_q: bool,
    has_tm: bool,
    spq: bool,
    sph: bool,
) -> None:
    compiled_pq = triton.compile(
        ASTSource(
            _trellis_triton.trellis_kv_prep_query_int8_kernel,
            PREP_Q_SIG,
            constexprs={
                "gqa": 8,
                "pack_gqa": True,
                "head_dim": head_dim,
                "pack_per_query": False,
                "m_pad_per_q": 1,
                "frozen_group_q": 1,
                "pdl_launch_dependents": False,
                "pdl_max_grid_x": 256,
                "has_q_prep": has_q,
                "has_tail_mask": has_tm,
                "sparse_per_head": sph,
                "sparse_per_query": spq,
                "blks_per_page": 16,
                "has_num_pages": has_q,
                "has_num_blocks": True,
                "accelerator_backend": "hip",
            },
            attrs=PREP_Q_ATTRS,
        ),
        target=hip_target("gfx1201"),
        options={"num_warps": 1},
    )
    assert_amdgcn_clean(compiled_pq, max_sgpr_spills=0, check_global_scratch=True)
    if has_q:
        assert_warp32_lane_layout(compiled_pq, expected_instr="ds_bpermute_b32")
        if not has_tm:
            assert compiled_pq.metadata.shared == 0, (
                f"Expected 0 B LDS for wave32 WHT D={head_dim}, got {compiled_pq.metadata.shared}"
            )


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize(
    "hash_cap",
    [
        _trellis_amd_tuning.AMD_SPARSE_UNION_HASH_CAP_32K,
        _trellis_amd_tuning.AMD_SPARSE_UNION_HASH_CAP_64K,
    ],
)
def test_trellis_kv_amd_sparse_union_hash_zero_spills(arch: str, hash_cap: int) -> None:
    compiled_uh = triton.compile(
        GluonASTSource(
            _trellis_amd_kernels.trellis_kv_sparse_union_hash_amd_kernel,
            UNION_SIG,
            constexprs={
                "g_q": 16,
                "hash_cap": hash_cap,
                "sparse_per_head": True,
                "num_kv_heads": 4,
                "has_q_offsets": True,
                "has_win_left": True,
                "has_win_right": True,
                "n_warps": _trellis_amd_tuning.AMD_SPARSE_UNION_HASH_WARPS,
                "blks_per_page": 16,
                "has_frozen_page_cap": True,
                "block_tokens": 4,
                "has_num_blocks": True,
            },
            attrs=UNION_ATTRS,
        ),
        target=hip_target(arch),
        options={
            "num_warps": _trellis_amd_tuning.AMD_SPARSE_UNION_HASH_WARPS,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )
    assert_amdgcn_clean(compiled_uh, max_sgpr_spills=0, check_global_scratch=True)
    assert compiled_uh.metadata.shared == hash_cap * 8


def test_trellis_kv_amd_prefill_m1_union_zero_spills() -> None:
    compiled_m1 = triton.compile(
        GluonASTSource(
            _trellis_amd_kernels.trellis_kv_prefill_m1_amd_kernel,
            DECODE_SIG,
            constexprs=decode_constexprs(
                head_dim=128,
                block_m=64,
                k_bpw=4,
                v_bpw=4,
                is_sparse=True,
                sparse_per_head=True,
                sparse_per_query=True,
                l_bits=11,
                has_union_mask=True,
                sparse_group_q=8,
                has_frozen_page_cap=True,
            ),
            attrs=DECODE_ATTRS,
        ),
        target=hip_target("gfx1201"),
        options={"num_warps": 4, **amd_compiler_workarounds.lds_only_fence_options(True)},
    )
    assert_amdgcn_clean(
        compiled_m1, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )


@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_amd_split_kv_stage1_zero_spills(head_dim: int) -> None:
    compiled_s1 = triton.compile(
        ASTSource(
            _trellis_triton.trellis_kv_split_reduce_stage1_kernel,
            STAGE1_SIG,
            constexprs={
                "gqa": 8,
                "pack_gqa": True,
                "head_dim": head_dim,
                "chunk_s": 32,
                "frozen_per_query": False,
                "m_pad_per_q": 1,
                "frozen_group_q": 1,
                "pdl_launch_dependents": False,
            },
            attrs=STAGE1_ATTRS,
        ),
        target=hip_target("gfx1201"),
        options={"num_warps": 4},
    )
    assert_amdgcn_clean(compiled_s1, max_sgpr_spills=0, check_global_scratch=True)


# Full 12-mode float reduce matrix at highest-pressure D=256, plus a 5-case D=128 covering
# subset spanning all ReduceConfig tiers (BLOCK_S=4/8/16/32 across gfx1200 & gfx1201),
# frozen_per_query, frozen_flat, fused_tail (2-word tail mask), has_num_pages, and tail-only.
_TRELLIS_REDUCE_AMD_MODES = (
    (False, 1, 1, False, 4, 1, False, False, True),
    (False, 1, 1, True, 4, 1, True, False, True),
    (False, 1, 1, False, 4, 1, True, True, True),
    (False, 1, 1, False, 4, 1, True, True, False),
    (False, 1, 1, False, 8, 2, False, False, True),
    (False, 1, 1, True, 8, 2, True, True, True),
    (False, 1, 1, False, 16, 4, True, True, True),
    (False, 1, 1, False, 16, 8, True, True, True),
    (False, 1, 1, False, 32, 8, True, False, True),
    (False, 1, 1, False, 32, 8, True, True, True),
    (True, 8, 1, False, 32, 8, False, False, True),
    (True, 64, 8, False, 32, 8, True, True, True),
)
_TRELLIS_REDUCE_AMD_CASES = arch_covering_params(
    _TRELLIS_REDUCE_AMD_MODES,
    primary=256,
    canaries=[(128, _TRELLIS_REDUCE_AMD_MODES[i]) for i in (3, 5, 6, 7, 11)],
    id_fn=lambda d, c: (
        f"d{d}-bs{c[4]}-nw{c[5]}-fpq{int(c[0])}-flat{int(c[3])}-"
        f"g{int(c[6])}-ft{int(c[7])}-fr{int(c[8])}"
    ),
)


@pytest.mark.parametrize(
    (
        "head_dim",
        "frozen_per_query",
        "m_pad_per_q",
        "frozen_group_q",
        "frozen_flat",
        "block_s",
        "nw",
        "has_gate",
        "fused_tail",
        "has_frozen",
    ),
    _TRELLIS_REDUCE_AMD_CASES,
)
def test_trellis_kv_amd_reduce_unrotate_zero_spills(
    head_dim: int,
    frozen_per_query: bool,
    m_pad_per_q: int,
    frozen_group_q: int,
    frozen_flat: bool,
    block_s: int,
    nw: int,
    has_gate: bool,
    fused_tail: bool,
    has_frozen: bool,
) -> None:
    compiled_r = _compile_reduce_amd(
        "gfx1201",
        head_dim=head_dim,
        block_s=block_s,
        num_warps=nw,
        fused_tail=fused_tail,
        has_frozen=has_frozen,
        frozen_per_query=frozen_per_query,
        m_pad_per_q=m_pad_per_q,
        frozen_group_q=frozen_group_q,
        frozen_flat=frozen_flat,
        has_gate=has_gate,
        tail_mask_words=2 if fused_tail else 1,
        has_num_pages=has_frozen,
    )
    assert_amdgcn_clean(
        compiled_r, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )


# Full 9-mode ConvRot reduce matrix on D=128 (exercises stride-64 handoff across all tiers),
# plus 6 covering D=256 modes (gs=16/64/256 wave32 H4, gfx1201 bs=16 nw=4, static_scale, tail-only).
_TRELLIS_CONVROT_REDUCE_AMD_MODES = (
    (16, False, 16, 32, 8, False, False, True),
    (64, False, 16, 32, 8, False, True, True),
    (256, False, 16, 32, 8, False, False, True),
    (256, False, 32, 32, 8, False, True, True),
    (256, False, 16, 16, 8, False, True, True),
    (256, False, 16, 16, 4, False, True, True),
    (256, False, 16, 8, 4, True, True, True),
    (256, True, 16, 32, 8, False, True, True),
    (256, False, 32, 4, 4, False, True, False),
)
_TRELLIS_CONVROT_REDUCE_AMD_CASES = arch_covering_params(
    _TRELLIS_CONVROT_REDUCE_AMD_MODES,
    primary=128,
    canaries=[(256, _TRELLIS_CONVROT_REDUCE_AMD_MODES[i]) for i in (0, 1, 5, 6, 7, 8)],
    id_fn=lambda d, c: (
        f"d{d}-gs{c[0]}-st{int(c[1])}-hp{c[2]}-bs{c[3]}-nw{c[4]}-"
        f"flat{int(c[5])}-ft{int(c[6])}-fr{int(c[7])}"
    ),
)


@pytest.mark.parametrize(
    (
        "head_dim",
        "gs",
        "static_scale",
        "nhp",
        "block_s",
        "nw",
        "frozen_flat",
        "fused_tail",
        "has_frozen",
    ),
    _TRELLIS_CONVROT_REDUCE_AMD_CASES,
)
def test_trellis_kv_amd_convrot_reduce_zero_spills(
    head_dim: int,
    gs: int,
    static_scale: bool,
    nhp: int,
    block_s: int,
    nw: int,
    frozen_flat: bool,
    fused_tail: bool,
    has_frozen: bool,
) -> None:
    compiled_c = _compile_reduce_convrot_amd(
        "gfx1201",
        head_dim=head_dim,
        group_size=gs,
        static_scale=static_scale,
        num_heads_pad=nhp,
        block_s=block_s,
        num_warps=nw,
        frozen_flat=frozen_flat,
        fused_tail=fused_tail,
        has_frozen=has_frozen,
    )
    needs_stride64 = (gs == 256) and (head_dim == 128)
    needs_done_cnt = (not static_scale) or needs_stride64
    amdgcn = assert_amdgcn_clean(
        compiled_c,
        max_sgpr_spills=0,
        check_global_scratch=True,
        check_lds_only_fences=not needs_done_cnt,
    )
    if head_dim == 256:
        assert_warp32_lane_layout(compiled_c, expected_instr="ds_bpermute_b32")
    if needs_done_cnt:
        assert "s_wait_storecnt 0x0" in amdgcn
        assert "global_atomic_add_u32" in amdgcn
        assert "global_atomic_swap_b32" in amdgcn
        assert "scope:SCOPE_DEV" in amdgcn
    else:
        assert "global_atomic_add_u32" not in amdgcn


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("heads_pad", [16, 32])
def test_trellis_kv_amd_quantize_convrot_groups_zero_spills(head_dim: int, heads_pad: int) -> None:
    compiled_qg = triton.compile(
        ASTSource(
            _trellis_triton.trellis_kv_quantize_convrot_groups_kernel,
            QUANT_GROUPS_SIG,
            constexprs={
                "num_heads_pad": heads_pad,
                "head_dim": head_dim,
                "recip_scale": True,
                "pdl_wait": False,
                "pdl_launch_dependents": False,
                "pdl_max_grid_x": 0,
            },
            attrs=QUANT_ATTRS,
        ),
        target=hip_target("gfx1201"),
        options={"num_warps": 1},
    )
    assert_amdgcn_clean(compiled_qg, max_sgpr_spills=0, check_global_scratch=True)


@pytest.mark.parametrize(
    ("groups_pad", "nw", "static_scale"),
    [
        pytest.param(1, 2, False, id="g1-nw2-dyn"),
        pytest.param(8, 4, False, id="g8-nw4-dyn"),
        pytest.param(16, 8, True, id="g16-nw8-static"),
    ],
)
def test_trellis_kv_amd_quantize_convrot_stride64_zero_spills(
    groups_pad: int, nw: int, static_scale: bool
) -> None:
    compiled_s64 = triton.compile(
        ASTSource(
            _trellis_triton.trellis_kv_quantize_convrot_stride64_kernel,
            QUANT_STRIDE64_SIG,
            constexprs={
                "num_groups_pad": groups_pad,
                "has_static_scale": static_scale,
                "recip_scale": True,
                "pdl_wait": False,
                "pdl_launch_dependents": False,
                "pdl_max_grid_x": 0,
            },
            attrs=QUANT_ATTRS,
        ),
        target=hip_target("gfx1201"),
        options={"num_warps": nw, **amd_compiler_workarounds.lds_only_fence_options(True)},
    )
    assert_amdgcn_clean(
        compiled_s64, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
    )


@pytest.mark.parametrize("kind", ["m0", "prep", "reduce_float", "reduce_convrot"])
def test_trellis_kv_amd_gfx1200_smoke_compilation(kind: str) -> None:
    """Keep lightweight gfx1200 target smoke coverage for Trellis KV MODE 0, prep, and reduce."""
    if kind == "m0":
        compiled_m0 = _compile_trellis_m0_amd(
            "gfx1200",
            head_dim=256,
            k_bpw=6,
            v_bpw=6,
            sparse=False,
            per_query=False,
            windowed=True,
        )
        assert_amdgcn_clean(
            compiled_m0, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
        )
        return
    if kind == "prep":
        compiled_pq = triton.compile(
            ASTSource(
                _trellis_triton.trellis_kv_prep_query_int8_kernel,
                PREP_Q_SIG,
                constexprs={
                    "gqa": 8,
                    "pack_gqa": True,
                    "head_dim": 256,
                    "pack_per_query": False,
                    "m_pad_per_q": 1,
                    "frozen_group_q": 1,
                    "pdl_launch_dependents": False,
                    "pdl_max_grid_x": 0,
                    "has_q_prep": True,
                    "has_tail_mask": False,
                    "sparse_per_head": False,
                    "sparse_per_query": False,
                    "blks_per_page": 16,
                    "has_num_pages": True,
                    "has_num_blocks": True,
                    "accelerator_backend": "hip",
                },
                attrs=PREP_Q_ATTRS,
            ),
            target=hip_target("gfx1200"),
            options={"num_warps": 1},
        )
        assert_amdgcn_clean(compiled_pq, max_sgpr_spills=0, check_global_scratch=True)
        assert compiled_pq.metadata.shared == 0
        assert_warp32_lane_layout(compiled_pq, expected_instr="ds_bpermute_b32")
        return
    if kind == "reduce_float":
        compiled_red = _compile_reduce_amd(
            "gfx1200",
            head_dim=256,
            block_s=32,
            num_warps=8,
            fused_tail=True,
            tail_mask_words=2,
            has_num_pages=True,
        )
        assert_amdgcn_clean(
            compiled_red, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
        )
        return

    compiled_conv = _compile_reduce_convrot_amd(
        "gfx1200",
        head_dim=256,
        group_size=256,
        static_scale=False,
        fused_tail=True,
    )
    amdgcn = assert_amdgcn_clean(compiled_conv, max_sgpr_spills=0, check_global_scratch=True)
    assert_warp32_lane_layout(compiled_conv, expected_instr="ds_bpermute_b32")
    assert "s_wait_storecnt 0x0" in amdgcn
    assert "global_atomic_add_u32" in amdgcn
    assert "global_atomic_swap_b32" in amdgcn


def _compile_trellis_encoder_amd(
    architecture: str,
    *,
    head_dim: int,
    bpw: int,
    page_tokens: int,
    fuse_kv: bool = True,
):
    l_bits = TRELLIS_KV_STATE_BITS
    m_bits = l_bits - bpw
    cap = 1 << m_bits
    arch_tuning = _trellis_amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", architecture))
    enc_plan = _trellis_amd_backend.make_backend(arch_tuning).plan_encoder_for_wgps(
        bpw=bpw,
        head_dim=head_dim,
        total_tokens=page_tokens * 2,
        fuse_kv=fuse_kv,
        num_wgps=32,
    )
    threads = enc_plan.num_warps * 32
    sig = build_sig(
        (
            ("*u64", "w_pairs_u64_ptr"),
            ("*u16" if bpw == 2 else "*u32", "bp_ptr"),
            ("*fp16", "x_rot_t_ptr"),
            ("*u32", "q0_h2_ptr k_bs_ptr v_bs_ptr"),
            ("*fp32", "x_rms_ptr k_sc_ptr v_sc_ptr"),
            ("*i32", "page_ids_ptr"),
            (
                "i64",
                "k_bs_s0 k_sc_s0 v_bs_s0 v_sc_s0 w_side_stride x_rot_side_stride x_rms_side_stride",
            ),
            ("i32", "num_groups_per_side total_tokens grid_slots num_pool_pages kv_heads"),
        )
    )
    return triton.compile(
        GluonASTSource(
            _trellis_amd_kernels.trellis_kv_viterbi_encode_paged_amd_kernel,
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
            attrs=div16_attrs(range(10)),
        ),
        target=hip_target(architecture),
        options={
            "num_warps": threads // 32,
            **amd_compiler_workarounds.lds_only_fence_options(True),
        },
    )


@pytest.mark.parametrize(
    ("head_dim", "bpw", "page_tokens", "fuse_kv"),
    [
        (128, 2, 64, True),
        (128, 3, 64, True),
        (128, 4, 64, True),
        (128, 4, 64, False),
        (128, 4, 4, True),
        (128, 5, 64, True),
        (128, 6, 64, True),
        (256, 2, 64, True),
        (256, 4, 64, True),
        (256, 4, 4, False),
        (256, 6, 64, True),
    ],
)
def test_trellis_kv_amd_viterbi_encoder_zero_spills(
    head_dim: int, bpw: int, page_tokens: int, fuse_kv: bool
) -> None:
    compiled = _compile_trellis_encoder_amd(
        "gfx1201", head_dim=head_dim, bpw=bpw, page_tokens=page_tokens, fuse_kv=fuse_kv
    )
    assert_amdgcn_clean(compiled, max_sgpr_spills=0, check_global_scratch=True)


def test_trellis_kv_amd_viterbi_encoder_gfx1200_smoke() -> None:
    compiled = _compile_trellis_encoder_amd(
        "gfx1200", head_dim=256, bpw=4, page_tokens=4, fuse_kv=True
    )
    assert_amdgcn_clean(compiled, max_sgpr_spills=0, check_global_scratch=True)


def test_trellis_kv_amd_stage_config() -> None:
    """Verify AMD gfx120x 1-shot plan owns fused-tail cap, last-CTA quant, LDS fences, and 0 PDL."""
    inputs_cls = AttentionInputs
    amd_be = _trellis_amd_backend.make_backend(
        _trellis_amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1201"))
    )

    m1_plan = amd_be.plan(
        make_attention_inputs(
            inputs_cls,
            max_pages=16,
            tail_cap=64,
            has_tail=True,
            use_fused_convrot=True,
            needs_rot_buf=True,
        ),
        num_wgps=32,
    )
    assert m1_plan.accel_backend == "hip"
    assert m1_plan.eff_split_k == 32
    assert m1_plan.use_fused_small_tail is True
    assert m1_plan.use_last_cta_quant is True
    assert m1_plan.run_pre_reduce is None
    assert m1_plan.prep_kwargs == {}
    assert m1_plan.tail_kwargs == amd_compiler_workarounds.lds_only_fence_options(True)
    assert m1_plan.reduce_block_s == 32
    assert m1_plan.reduce_num_warps == 8
    assert m1_plan.reduce_kwargs == amd_compiler_workarounds.lds_only_fence_options(True)
    assert m1_plan.quant_stride64_kwargs == amd_compiler_workarounds.lds_only_fence_options(True)
    assert m1_plan.quant_groups_kwargs == {}

    # Both seq_q=1 and seq_q<=8 fuse tails up to cap=192; cap>192 switches to separate tail,
    # and total_tokens > 16 switches to parallel quant.
    verify_fused_plan = amd_be.plan(
        make_attention_inputs(
            inputs_cls,
            batch=1,
            seq_q=4,
            max_pages=16,
            tail_cap=192,
            has_tail=True,
            use_fused_convrot=True,
            needs_rot_buf=True,
        ),
        num_wgps=32,
    )
    assert verify_fused_plan.use_fused_small_tail is True
    assert verify_fused_plan.use_last_cta_quant is True

    batch_plan = amd_be.plan(
        make_attention_inputs(
            inputs_cls,
            batch=8,
            seq_q=4,
            max_pages=4,
            tail_cap=256,
            has_tail=True,
            use_fused_convrot=True,
            needs_rot_buf=True,
        ),
        num_wgps=32,
    )
    assert batch_plan.use_fused_small_tail is False
    assert batch_plan.use_last_cta_quant is False
    assert batch_plan.eff_split_k <= 8
    assert batch_plan.reduce_block_s == 8
    assert batch_plan.reduce_num_warps == 2

    # 1-shot encoder planning resolves grid sizing and warps cleanly on CPU.
    enc_plan = amd_be.plan_encoder_for_wgps(
        bpw=4, head_dim=128, total_tokens=1024, fuse_kv=True, num_wgps=32
    )
    assert enc_plan.rht_num_warps == 4
    assert enc_plan.num_warps == 4
    assert 1 <= enc_plan.grid_ctas <= 32 * 8
    enc_launch: Any = enc_plan.launch
    assert type(enc_launch).__name__ == "AmdEncoderLaunch"
    assert enc_launch.grid_ctas == enc_plan.grid_ctas
    assert enc_launch.num_warps == enc_plan.num_warps
    assert enc_launch.bp_step_stride == 128


def test_trellis_kv_amd_sparse_union_stage_plans() -> None:
    """Verify AMD 32 KB / 64 KB LDS hash union tiers and bitonic/MODE 0 cutoffs on CPU."""
    inputs_cls = AttentionInputs
    amd_be = _trellis_amd_backend.make_backend(
        _trellis_amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1201"))
    )

    # Per-query sparse 32 KB hash union + MODE 0 fallback pass adds 16 trailing guard rows.
    hash_plan = amd_be.plan(
        make_attention_inputs(
            inputs_cls,
            seq_q=64,
            max_pages=256,
            max_blocks=256,
            is_sparse=True,
            sparse_per_query=True,
        ),
        num_wgps=32,
    )
    assert hash_plan.use_sparse_union is True
    assert hash_plan.hash_union is not None
    assert hash_plan.hash_union.kwargs["hash_cap"] == 4096
    assert hash_plan.frozen_pass is not None
    assert hash_plan.fallback_pass is not None
    assert hash_plan.fallback_pass.block_m == 16
    assert hash_plan.m_pad == hash_plan.n_union_groups * hash_plan.frozen_pass.block_m + 16

    # Mid-range per-query sparse (2560 < u_cap <= 5120): dispatches to 64 KB LDS hash union.
    hash64_plan = amd_be.plan(
        make_attention_inputs(
            inputs_cls,
            seq_q=64,
            max_pages=512,
            max_blocks=2048,
            is_sparse=True,
            sparse_per_query=True,
        ),
        num_wgps=32,
    )
    assert hash64_plan.use_sparse_union is True
    assert hash64_plan.hash_union is not None
    assert hash64_plan.hash_union.kwargs["hash_cap"] == 8192
    assert hash64_plan.fallback_pass is not None

    # Above 64 KB LDS hash cap: D=256 falls cleanly to bitonic union with AMD 8-warp cap,
    # while D=128 (bm=256 prefill_m1) disables bitonic in favor of MODE 0.
    bitonic_plan = amd_be.plan(
        make_attention_inputs(
            inputs_cls,
            head_dim=256,
            seq_q=64,
            max_pages=512,
            max_blocks=2600,
            is_sparse=True,
            sparse_per_query=True,
        ),
        num_wgps=32,
    )
    assert bitonic_plan.use_sparse_union is True
    assert bitonic_plan.hash_union is None
    assert bitonic_plan.bitonic_union_pad == 8192
    assert bitonic_plan.bitonic_union_warps == 8
    assert bitonic_plan.fallback_pass is not None

    d128_over_hash = amd_be.plan(
        make_attention_inputs(
            inputs_cls,
            head_dim=128,
            seq_q=64,
            max_pages=512,
            max_blocks=2600,
            is_sparse=True,
            sparse_per_query=True,
        ),
        num_wgps=32,
    )
    assert d128_over_hash.use_sparse_union is False


def test_trellis_kv_amd_compile_matrices_cover_arch_tunings() -> None:
    """Guard against silent drift when AMD ARCH_TUNINGS tail/reduce rules are autotuned."""
    tail_rules = _trellis_amd_tuning.ARCH_TUNINGS["gfx1201"].tail.rules
    assert {(r.d, r.cfg) for r in tail_rules} == {
        (
            p.values[0],
            _trellis_amd_tuning.match_rule(tail_rules, head_dim=p.values[0], m=p.values[1]),
        )
        for p in _TRELLIS_LIVE_TAIL_AMD_HEAD_M_CASES
    }
    covered_float_reduce = {(p.values[5], p.values[6]) for p in _TRELLIS_REDUCE_AMD_CASES}
    covered_convrot_reduce = {(p.values[4], p.values[5]) for p in _TRELLIS_CONVROT_REDUCE_AMD_CASES}
    for arch_name in ("gfx1200", "gfx1201"):
        reduce_rules = _trellis_amd_tuning.ARCH_TUNINGS[arch_name].reduce.rules
        assert {(r.cfg.block_s, r.cfg.warps) for r in reduce_rules} <= covered_float_reduce
        assert {(r.cfg.block_s, r.cfg.last_cta_warps) for r in reduce_rules} <= (
            covered_convrot_reduce
        )


@pytest.mark.parametrize(
    "kind",
    ["decode_m0", "prefill_m1", "hash_union", "live_tail", "reduce_fused_tail", "prep"],
)
def test_trellis_kv_amd_block_tokens_1_zero_spills(kind: str) -> None:
    """Verify block_tokens=1, num_blocks=None kernels compile spill-free on gfx1201."""
    if kind == "decode_m0":
        compiled = _compile_trellis_m0_amd(
            "gfx1201",
            head_dim=256,
            k_bpw=4,
            v_bpw=4,
            sparse=True,
            per_query=False,
            windowed=True,
            gqa=16,
            block_tokens=1,
            has_num_blocks=False,
            sparse_per_head=False,
        )
        assert_amdgcn_clean(
            compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
        )
        return
    if kind == "prefill_m1":
        compiled = triton.compile(
            GluonASTSource(
                _trellis_amd_kernels.trellis_kv_prefill_m1_amd_kernel,
                DECODE_SIG,
                constexprs=decode_constexprs(
                    head_dim=256,
                    block_m=128,
                    k_bpw=4,
                    v_bpw=4,
                    gqa=16,
                    is_sparse=True,
                    sparse_per_head=False,
                    sparse_per_query=True,
                    block_tokens=1,
                    has_num_blocks=True,
                    l_bits=11,
                    has_union_mask=True,
                    sparse_group_q=8,
                    has_frozen_page_cap=True,
                ),
                attrs=DECODE_ATTRS,
            ),
            target=hip_target("gfx1201"),
            options={"num_warps": 8, **amd_compiler_workarounds.lds_only_fence_options(True)},
        )
        assert_amdgcn_clean(
            compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
        )
        return
    if kind == "hash_union":
        for hash_cap in (
            _trellis_amd_tuning.AMD_SPARSE_UNION_HASH_CAP_32K,
            _trellis_amd_tuning.AMD_SPARSE_UNION_HASH_CAP_64K,
        ):
            compiled = triton.compile(
                GluonASTSource(
                    _trellis_amd_kernels.trellis_kv_sparse_union_hash_amd_kernel,
                    UNION_SIG,
                    constexprs={
                        "g_q": 8,
                        "hash_cap": hash_cap,
                        "sparse_per_head": False,
                        "num_kv_heads": 2,
                        "has_q_offsets": True,
                        "has_win_left": True,
                        "has_win_right": True,
                        "n_warps": _trellis_amd_tuning.AMD_SPARSE_UNION_HASH_WARPS,
                        "blks_per_page": 64,
                        "has_frozen_page_cap": True,
                        "block_tokens": 1,
                        "has_num_blocks": False,
                    },
                    attrs=UNION_ATTRS,
                ),
                target=hip_target("gfx1201"),
                options={
                    "num_warps": _trellis_amd_tuning.AMD_SPARSE_UNION_HASH_WARPS,
                    **amd_compiler_workarounds.lds_only_fence_options(True),
                },
            )
            assert_amdgcn_clean(compiled, max_sgpr_spills=0, check_global_scratch=True)
            assert compiled.metadata.shared == hash_cap * 8
        return
    if kind == "live_tail":
        arch = _trellis_amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1201"))
        assert arch is not None
        tail = _trellis_amd_tuning.match_rule(arch.tail.rules, head_dim=256, m=64)
        compiled = triton.compile(
            ASTSource(
                _trellis_triton.trellis_kv_live_tail_attn_kernel,
                LIVE_TAIL_SIG,
                constexprs={
                    "gqa": 16,
                    "pack_gqa": True,
                    "has_left": True,
                    "has_right": True,
                    "block_m": tail.bm,
                    "block_n": tail.bn,
                    "head_dim": 256,
                    "sparse_tail": True,
                    "sparse_per_head": False,
                    "sparse_per_query": True,
                    "block_tokens": 1,
                },
                attrs=LIVE_TAIL_ATTRS,
            ),
            target=hip_target("gfx1201"),
            options={
                "num_warps": tail.warps,
                "num_stages": tail.stages,
                **amd_compiler_workarounds.lds_only_fence_options(True),
            },
        )
        assert_amdgcn_clean(
            compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
        )
        return
    if kind == "reduce_fused_tail":
        compiled = _compile_reduce_amd(
            "gfx1201",
            head_dim=256,
            block_s=32,
            num_warps=8,
            fused_tail=True,
            gqa=16,
            tail_mask_words=4,
            block_tokens=1,
            has_num_pages=True,
        )
        assert_amdgcn_clean(
            compiled, max_sgpr_spills=0, check_global_scratch=True, check_lds_only_fences=True
        )
        return
    compiled = triton.compile(
        ASTSource(
            _trellis_triton.trellis_kv_prep_query_int8_kernel,
            PREP_Q_SIG,
            constexprs={
                "gqa": 16,
                "pack_gqa": True,
                "head_dim": 256,
                "pack_per_query": False,
                "m_pad_per_q": 1,
                "frozen_group_q": 1,
                "pdl_launch_dependents": False,
                "pdl_max_grid_x": 0,
                "has_q_prep": True,
                "has_tail_mask": True,
                "sparse_per_head": False,
                "sparse_per_query": True,
                "blks_per_page": 64,
                "has_num_pages": True,
                "has_num_blocks": False,
                "accelerator_backend": "hip",
            },
            attrs=PREP_Q_ATTRS,
        ),
        target=hip_target("gfx1201"),
        options={"num_warps": 1},
    )
    assert_amdgcn_clean(compiled, max_sgpr_spills=0, check_global_scratch=True)
