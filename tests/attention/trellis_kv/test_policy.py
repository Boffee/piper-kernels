"""Host-side V2 specialization and wave-planning policy tests for Trellis KV Attention."""

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import AcceleratorTarget, resolve_max_shared_mem_bytes
from piper_kernels._tuning import (
    BlockConfig,
    DispatchThreshold,
    TileConfig,
    WaveSchedule,
    WaveTile,
)
from piper_kernels.attention._trellis_kv._amd import backend as _trellis_kv_amd_backend
from piper_kernels.attention._trellis_kv._amd import tuning as _trellis_kv_amd_tuning
from piper_kernels.attention._trellis_kv._nvidia import backend as _trellis_kv_nv_backend
from piper_kernels.attention._trellis_kv._nvidia import tuning as _trellis_kv_nv_tuning
from piper_kernels.attention._trellis_kv.contracts import (
    DECODE_MAX_SPLITS,
    PREFILL_MAX_SPLITS,
    SPARSE_UNION_HASH_CAP_32K,
    SPARSE_UNION_HASH_CAP_64K,
    SPARSE_UNION_HASH_MAX_DUPS,
    SPARSE_UNION_HASH_MAX_UCAP_32K,
    SPARSE_UNION_HASH_MAX_UCAP_64K,
    AttentionInputs,
)

from . import _compile_specs as _cs

_SM80 = AcceleratorTarget(backend="cuda", architecture="sm80")
_SM86 = AcceleratorTarget(backend="cuda", architecture="sm86")
_SM89 = AcceleratorTarget(backend="cuda", architecture="sm89")
_SM120 = AcceleratorTarget(backend="cuda", architecture="sm120")
_SM121 = AcceleratorTarget(backend="cuda", architecture="sm121")
_GFX1200 = AcceleratorTarget(backend="hip", architecture="gfx1200")
_GFX1201 = AcceleratorTarget(backend="hip", architecture="gfx1201")


def test_trellis_kv_encoder_l2_budget_scales_from_hardware_cache() -> None:
    """Higher-L2 NVIDIA families never receive a smaller Viterbi scratch budget."""
    sm86_b = _trellis_kv_nv_tuning.target_encoder_l2_budget_bytes(_SM86)
    sm80_b = _trellis_kv_nv_tuning.target_encoder_l2_budget_bytes(_SM80)
    sm89_b = _trellis_kv_nv_tuning.target_encoder_l2_budget_bytes(_SM89)
    sm120_b = _trellis_kv_nv_tuning.target_encoder_l2_budget_bytes(_SM120)
    assert 64 * 1024 * 1024 <= sm86_b <= sm80_b <= sm89_b <= sm120_b
    # Explicit hardware LLC size overrides static fallback cleanly.
    assert (
        _trellis_kv_nv_tuning.target_encoder_l2_budget_bytes(_SM120, llc_bytes=96 * 1024 * 1024)
        == 384 * 1024 * 1024
    )
    assert (
        _trellis_kv_amd_tuning.target_encoder_l2_budget_bytes(_GFX1201, llc_bytes=64 * 1024 * 1024)
        == 32 * 1024 * 1024
    )


@pytest.mark.parametrize("target", [_SM80, _SM86, _SM89, _SM120, _SM121])
@pytest.mark.parametrize("bpw", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_nvidia_encoder_schedule_tiers(
    target: AcceleratorTarget, bpw: int, head_dim: int
) -> None:
    cap = 1 << (11 - bpw)
    num_sms = 170
    smem_cap = resolve_max_shared_mem_bytes(target)
    be = _trellis_kv_nv_backend.BACKEND

    # Tier 1: small N (1 page = 128 fused K+V pairs) fits in 1 resident SMEM-BP wave.
    p_small = be.plan_encoder_for_target(
        target, bpw=bpw, head_dim=head_dim, total_tokens=128, fuse_kv=True, num_sms=num_sms
    )
    l_small = p_small.launch
    assert l_small.smem_bp is True
    assert l_small.pairs == 1
    assert l_small.grps == 1
    assert l_small.thr * l_small.st == cap
    smem_bytes = _trellis_kv_nv_tuning.smem_bytes_for_1pair_bp(bpw, head_dim, l_small.dbuf)
    assert smem_bytes <= smem_cap

    # Tier 2: medium N above Tier-1 SMEM wave uses 1-pair L2 BP when 4-pair under-fills 1 wave.
    arch = _trellis_kv_nv_tuning.resolve_arch_tuning(target)
    assert arch is not None
    cfg = arch.encoder.select(bits_per_weight=bpw)
    grps = (cfg.num_warps * 32) // cfg.block_size
    _, _, _, ctas_smem = _trellis_kv_nv_tuning.smem_tier_encoder_geometry(
        bpw, head_dim, smem_cap=smem_cap
    )
    min_t2_toks = ctas_smem * num_sms + 8
    max_t2_toks = (num_sms * grps - 1) * 4
    med_tokens = min_t2_toks if min_t2_toks <= max_t2_toks else (ctas_smem + 1) * num_sms
    p_med = be.plan_encoder_for_target(
        target, bpw=bpw, head_dim=head_dim, total_tokens=med_tokens, fuse_kv=True, num_sms=num_sms
    )
    assert p_med.launch.smem_bp is False
    assert p_med.launch.thr * p_med.launch.st == cap
    if min_t2_toks <= max_t2_toks:
        assert p_med.launch.pairs == 1

    # Tier 3: large prefill uses 4-pair persistent throughput geometry from TraitTable.
    p_large = be.plan_encoder_for_target(
        target, bpw=bpw, head_dim=head_dim, total_tokens=64 * num_sms, fuse_kv=True, num_sms=num_sms
    )
    l_large = p_large.launch
    assert l_large.smem_bp is False
    assert l_large.pairs == 4
    assert l_large.thr == cfg.block_size
    assert l_large.num_warps == cfg.num_warps
    assert l_large.dbuf == (cfg.num_stages >= 2)


@pytest.mark.parametrize("target", [_SM80, _SM86, _SM89, _SM120, _SM121])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_nvidia_split_k_invariants(target: AcceleratorTarget, head_dim: int) -> None:
    be = _trellis_kv_nv_backend.BACKEND
    num_sms = 170

    # Decode Split-KV scales monotonically with sequence length and respects 64 MiB workspace cap.
    p_short = be.plan(
        target,
        _cs.make_attention_inputs(AttentionInputs, head_dim=head_dim, max_pages=16),
        num_sms=num_sms,
    )
    p_long = be.plan(
        target,
        _cs.make_attention_inputs(AttentionInputs, head_dim=head_dim, max_pages=512),
        num_sms=num_sms,
    )
    assert 1 <= p_short.eff_split_k <= p_long.eff_split_k <= DECODE_MAX_SPLITS

    # Single-page context needs no excessive splits; saturated batch drops to split_k=1.
    p_1page = be.plan(
        target,
        _cs.make_attention_inputs(AttentionInputs, head_dim=head_dim, max_pages=1),
        num_sms=num_sms,
    )
    assert p_1page.eff_split_k <= 2
    p_sat = be.plan(
        target,
        _cs.make_attention_inputs(
            AttentionInputs,
            batch=510,
            seq_q=1,
            q_heads=16,
            kv_heads=2,
            head_dim=head_dim,
            max_pages=256,
        ),
        num_sms=num_sms,
    )
    assert p_sat.eff_split_k == 1


@pytest.mark.parametrize(
    ("target", "num_wgps"),
    [(_GFX1200, 14), (_GFX1200, 16), (_GFX1201, 24), (_GFX1201, 28), (_GFX1201, 32)],
)
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_amd_split_k_invariants(
    target: AcceleratorTarget, num_wgps: int, head_dim: int
) -> None:
    be = _trellis_kv_amd_backend.BACKEND

    # 128K decode (2048 pages, 32:2 GQA) scales Split-KV proportionally with consumer RDNA4 WGPs.
    p_128k = be.plan(
        target,
        _cs.make_attention_inputs(
            AttentionInputs, q_heads=32, kv_heads=2, head_dim=head_dim, max_pages=2048
        ),
        num_wgps=num_wgps,
    )
    assert p_128k.eff_split_k >= 3 * num_wgps
    assert p_128k.eff_split_k <= DECODE_MAX_SPLITS

    # Prefill M1 keeps bounded Split-K across consumer RDNA4 WGP counts.
    p_pre = be.plan(
        target,
        _cs.make_attention_inputs(
            AttentionInputs, seq_q=64, q_heads=16, kv_heads=2, head_dim=head_dim, max_pages=128
        ),
        num_wgps=num_wgps,
    )
    assert p_pre.frozen_pass is not None
    assert p_pre.frozen_pass.block_m >= 64
    assert 1 <= p_pre.eff_split_k <= PREFILL_MAX_SPLITS

    # Wave-aligned saturated prefill uses split_k=1; encoder scales with WGP count and LLC.
    p_sat = be.plan(
        target,
        _cs.make_attention_inputs(
            AttentionInputs,
            batch=2 * num_wgps,
            seq_q=64,
            q_heads=16,
            kv_heads=2,
            head_dim=head_dim,
            max_pages=128,
        ),
        num_wgps=num_wgps,
    )
    assert p_sat.eff_split_k == 1

    enc = be.plan_encoder_for_target(
        target, bpw=4, head_dim=head_dim, total_tokens=16384, fuse_kv=True, num_wgps=num_wgps
    )
    assert 1 <= enc.grid_ctas <= num_wgps * 8


@pytest.mark.parametrize("target", [_SM80, _SM86, _SM89, _SM120, _SM121])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_nvidia_sparse_union_invariants(
    target: AcceleratorTarget,
    head_dim: int,
) -> None:
    be = _trellis_kv_nv_backend.BACKEND
    max_hash_ucap = SPARSE_UNION_HASH_MAX_UCAP_64K
    arch = _trellis_kv_nv_tuning.resolve_arch_tuning(target)
    assert arch is not None
    max_pad = arch.sparse_union.block_size

    # Sweep diverse per-query sparse shapes and verify all physical/capacity invariants.
    for gqa in (2, 4, 8, 16):
        for seq_q in (16, 64, 256):
            for max_blocks in (256, 1024, 2048, 4096):
                inp = _cs.make_attention_inputs(
                    AttentionInputs,
                    seq_q=seq_q,
                    q_heads=2 * gqa,
                    kv_heads=2,
                    head_dim=head_dim,
                    max_pages=max(256, (max_blocks * 4 + 63) // 64),
                    max_blocks=max_blocks,
                    is_sparse=True,
                    sparse_per_query=True,
                    block_tokens=4,
                )
                plan = be.plan(target, inp, num_sms=170)
                assert plan.frozen_pass is not None
                if plan.use_sparse_union:
                    assert plan.frozen_pass.block_m in (64, 128)
                    assert plan.frozen_group_q * gqa <= plan.frozen_pass.block_m
                    assert 2 <= plan.frozen_group_q <= 32
                    if plan.hash_union is not None:
                        assert plan.u_cap <= max_hash_ucap
                        expected_cap = (
                            SPARSE_UNION_HASH_CAP_32K
                            if plan.u_cap <= SPARSE_UNION_HASH_MAX_UCAP_32K
                            else SPARSE_UNION_HASH_CAP_64K
                        )
                        assert plan.hash_union.kwargs["hash_cap"] == expected_cap
                    else:
                        assert plan.bitonic_union_pad <= max_pad
                if target.architecture == "sm80" and max_blocks > max_hash_ucap // 2:
                    assert plan.use_sparse_union is False

    # 1-D shared windowed sparse routes unlock MODE 1 sparse union (and block_m=128 at high grid).
    shared_inp = _cs.make_attention_inputs(
        AttentionInputs,
        seq_q=256,
        q_heads=8,
        kv_heads=2,
        head_dim=head_dim,
        max_pages=256,
        max_blocks=1024,
        is_sparse=True,
        sparse_per_query=False,
        has_sparse_window=True,
        block_tokens=4,
    )
    shared_plan = be.plan(target, shared_inp, num_sms=170)
    assert shared_plan.use_sparse_union is True
    assert shared_plan.hash_union is None
    assert shared_plan.frozen_pass is not None
    assert shared_plan.frozen_pass.block_m in (64, 128)
    assert shared_plan.frozen_group_q == shared_plan.frozen_pass.block_m // 4
    wide_shared = be.plan(
        target,
        replace(shared_inp, batch=8, seq_q=512, q_heads=32, kv_heads=8),
        num_sms=170,
    )
    assert wide_shared.use_sparse_union is True
    assert wide_shared.frozen_pass is not None
    assert wide_shared.frozen_pass.block_m == 128
    assert wide_shared.frozen_group_q == 32


@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_sparse_union_hash_max_dups_boundary(head_dim: int) -> None:
    """Verify shared MAX_DUPS=31 fallback boundary on both NVIDIA and AMD."""
    # gqa=16 with seq_q=4 caps group_q=4 <= SPARSE_UNION_HASH_MAX_RATIO=5 so u_cap never clips;
    # batch=128 saturates 170 SMs so hash-union wins cleanly at max_blocks=31 and 32.
    base_kw = {
        "batch": 128,
        "seq_q": 4,
        "q_heads": 32,
        "kv_heads": 2,
        "head_dim": head_dim,
        "max_pages": 64,
        "is_sparse": True,
        "sparse_per_query": True,
        "block_tokens": 32,
    }
    for target, be, mps in (
        (_SM120, _trellis_kv_nv_backend.BACKEND, 170),
        (_GFX1201, _trellis_kv_amd_backend.BACKEND, 32),
    ):
        plan_kw = {"num_wgps": mps} if target.is_amd_hip else {"num_sms": mps}
        p31 = be.plan(
            target,
            _cs.make_attention_inputs(
                AttentionInputs, max_blocks=SPARSE_UNION_HASH_MAX_DUPS, **base_kw
            ),
            **plan_kw,
        )
        p32 = be.plan(
            target,
            _cs.make_attention_inputs(
                AttentionInputs, max_blocks=SPARSE_UNION_HASH_MAX_DUPS + 1, **base_kw
            ),
            **plan_kw,
        )
        assert p31.use_sparse_union
        assert p31.hash_union is not None
        assert p32.use_sparse_union
        assert p32.hash_union is not None
        assert p31.fallback_pass is None
        assert p32.fallback_pass is not None


@pytest.mark.parametrize("target", [_GFX1200, _GFX1201])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_amd_sparse_union_invariants(
    target: AcceleratorTarget,
    head_dim: int,
) -> None:
    be = _trellis_kv_amd_backend.BACKEND
    max_hash_ucap = SPARSE_UNION_HASH_MAX_UCAP_64K

    for gqa in (2, 4, 8, 16):
        for seq_q in (16, 64, 256):
            for max_blocks in (256, 1024, 2048, 4096):
                inp = _cs.make_attention_inputs(
                    AttentionInputs,
                    seq_q=seq_q,
                    q_heads=2 * gqa,
                    kv_heads=2,
                    head_dim=head_dim,
                    max_pages=max(256, (max_blocks * 4 + 63) // 64),
                    max_blocks=max_blocks,
                    is_sparse=True,
                    sparse_per_query=True,
                    block_tokens=4,
                )
                plan = be.plan(target, inp, num_wgps=32)
                assert plan.frozen_pass is not None
                if plan.use_sparse_union:
                    assert plan.frozen_pass.block_m in (64, 128, 256)
                    assert plan.frozen_group_q * gqa <= plan.frozen_pass.block_m
                    if plan.hash_union is not None:
                        assert plan.u_cap <= max_hash_ucap
                    else:
                        assert plan.bitonic_union_pad <= 8192

    # Shared-route 1-D windowing unlocks MODE 1 sparse union on large prefill.
    shared_inp = _cs.make_attention_inputs(
        AttentionInputs,
        seq_q=256,
        q_heads=16,
        kv_heads=2,
        head_dim=head_dim,
        max_pages=256,
        max_blocks=1024,
        is_sparse=True,
        sparse_per_query=False,
        has_sparse_window=True,
        block_tokens=4,
    )
    shared = be.plan(target, shared_inp, num_wgps=32)
    assert shared.use_sparse_union is True
    assert shared.hash_union is None
    assert shared.frozen_pass is not None
    assert shared.frozen_pass.block_m >= 64


def test_trellis_kv_plan_invariants_across_all_arches_and_edge_shapes() -> None:
    """Verify CPU 1-shot plan invariants across every AMD/NVIDIA table and tricky edge shapes."""
    cases = (
        (1, 1, 128, False, False, 0, 0, 1),
        (1, 8, 256, False, False, 0, 64, 1),
        (1, 16, 256, True, False, 2048, 256, 1),
        (2, 24, 128, True, True, 32, 32, 4),
        (16, 8, 128, True, True, 256, 256, 4),
        (64, 8, 256, True, True, 1024, 0, 4),
        (128, 16, 256, True, True, 2048, 0, 1),
        (256, 4, 128, True, False, 512, 128, 16),
        (512, 4, 256, False, False, 0, 256, 1),
    )
    nv_targets = [AcceleratorTarget("cuda", a) for a in _trellis_kv_nv_tuning.ARCH_TUNINGS]
    amd_targets = [AcceleratorTarget("hip", a) for a in _trellis_kv_amd_tuning.ARCH_TUNINGS]
    backends = [
        *[
            (
                t.architecture,
                lambda inp, t=t: _trellis_kv_nv_backend.BACKEND.plan(t, inp, num_sms=82),
            )
            for t in nv_targets
        ],
        *[
            (
                t.architecture,
                lambda inp, t=t: _trellis_kv_amd_backend.BACKEND.plan(t, inp, num_wgps=32),
            )
            for t in amd_targets
        ],
    ]
    for _arch, plan_fn in backends:
        for (
            seq_q,
            gqa,
            head_dim,
            is_sparse,
            per_query,
            max_blocks,
            tail_cap,
            block_tokens,
        ) in cases:
            inp = AttentionInputs(
                batch=1,
                seq_q=seq_q,
                q_heads=2 * gqa,
                kv_heads=2,
                head_dim=head_dim,
                page_tokens=64,
                max_pages=256,
                max_blocks=max_blocks,
                tail_cap=tail_cap,
                has_frozen=True,
                has_tail=tail_cap > 0,
                is_sparse=is_sparse,
                sparse_per_query=per_query,
                has_sparse_window=False,
                block_tokens=block_tokens,
                frozen_left=-1,
                needs_rot_buf=False,
            )
            plan = plan_fn(inp)
            assert plan.frozen_pass is not None
            assert plan.eff_split_k >= 1
            assert plan.m_blocks >= 1
            assert plan.m_out >= 1
            assert plan.m_pad >= plan.m_out
            if plan.use_sparse_union:
                assert plan.frozen_pass.block_m >= 64
                assert plan.frozen_group_q * plan.gqa <= plan.frozen_pass.block_m
                if plan.fallback_pass is not None:
                    assert plan.fallback_pass.block_m == 16
                    assert plan.m_pad == plan.n_union_groups * plan.frozen_pass.block_m + 16
            if inp.has_tail and not plan.use_fused_small_tail:
                assert plan.m_blocks_tail >= 1
                assert plan.tail_split_k >= 1
                assert not hasattr(plan, "m_pad_tail")


def test_trellis_kv_validate_tuning_rejects_invalid_tables() -> None:
    """Verify AMD and NVIDIA V2 tuning validators reject illegal arch combos and configs."""
    sm86 = _trellis_kv_nv_tuning.ARCH_TUNINGS["sm86"]
    sm120 = _trellis_kv_nv_tuning.ARCH_TUNINGS["sm120"]
    gfx1201 = _trellis_kv_amd_tuning.ARCH_TUNINGS["gfx1201"]

    # sm86 lacks TMA so sm120's prefill_m1_ws must be rejected; sm120 rejects non-WS prefill_m1.
    with pytest.raises(ValueError, match="TMA"):
        _trellis_kv_nv_tuning.validate_tuning(
            replace(sm86, frozen_d128=sm120.frozen_d128), arch="sm86"
        )
    with pytest.raises(ValueError, match="prefill_m1_ws"):
        _trellis_kv_nv_tuning.validate_tuning(
            replace(sm120, frozen_d128=sm86.frozen_d128), arch="sm120"
        )

    # Empty WaveSchedule is rejected.
    with pytest.raises(ValueError, match="non-empty"):
        _trellis_kv_nv_tuning.validate_tuning(
            replace(sm120, frozen_d128=WaveSchedule(tiles=())), arch="sm120"
        )
    with pytest.raises(ValueError, match="non-empty"):
        _trellis_kv_amd_tuning.validate_tuning(
            replace(gfx1201, tail_d128=WaveSchedule(tiles=())), arch="gfx1201"
        )

    # Invalid encoder BlockConfig rejected on AMD and NVIDIA.
    for bad_threads in (128, 300):
        with pytest.raises(ValueError, match="encoder"):
            _trellis_kv_amd_tuning.validate_tuning(
                replace(gfx1201, encoder=BlockConfig(block_size=bad_threads, num_warps=4)),
                arch="gfx1201",
            )
    bad_entries = {**sm120.encoder.entries, (2,): BlockConfig(block_size=32, num_warps=4)}
    with pytest.raises(ValueError, match="NVIDIA encoder"):
        _trellis_kv_nv_tuning.validate_tuning(
            replace(sm120, encoder=replace(sm120.encoder, entries=bad_entries)),
            arch="sm120",
        )

    # Invalid reduce BlockConfig rejected on NVIDIA and AMD (including clamped num_warps > bs // 4).
    with pytest.raises(ValueError, match="reduce"):
        _trellis_kv_nv_tuning.validate_tuning(
            replace(sm120, reduce=BlockConfig(block_size=16, num_warps=8)), arch="sm120"
        )
    _trellis_kv_amd_tuning.validate_tuning(
        replace(gfx1201, reduce=BlockConfig(block_size=64, num_warps=8)), arch="gfx1201"
    )
    with pytest.raises(ValueError, match="num_warps <= block_size // 4"):
        _trellis_kv_amd_tuning.validate_tuning(
            replace(gfx1201, reduce=BlockConfig(block_size=16, num_warps=8)), arch="gfx1201"
        )

    # Invalid sparse_union BlockConfig rejected.
    with pytest.raises(ValueError, match="sparse_union"):
        _trellis_kv_amd_tuning.validate_tuning(
            replace(gfx1201, sparse_union=BlockConfig(block_size=3000, num_warps=8)),
            arch="gfx1201",
        )

    # Invalid DispatchThreshold limits rejected; unbounded None accepted on pure crossovers.
    with pytest.raises(ValueError, match="fused_tail_max_cap"):
        _trellis_kv_nv_tuning.validate_tuning(
            replace(sm120, fused_tail_max_cap=DispatchThreshold(limit=-1)), arch="sm120"
        )
    _trellis_kv_nv_tuning.validate_tuning(
        replace(sm120, fused_tail_max_cap=DispatchThreshold(limit=None)), arch="sm120"
    )
    with pytest.raises(ValueError, match="last_cta_quant_max_tokens"):
        _trellis_kv_amd_tuning.validate_tuning(
            replace(gfx1201, last_cta_quant_max_tokens=DispatchThreshold(limit=-1)),
            arch="gfx1201",
        )
    _trellis_kv_amd_tuning.validate_tuning(
        replace(gfx1201, last_cta_quant_max_tokens=DispatchThreshold(limit=None)),
        arch="gfx1201",
    )

    # AMD reduce respects AMD_LAST_CTA_MIN_WARPS floor when last_cta_quant activates.
    amd_be = _trellis_kv_amd_backend.make_backend(gfx1201)
    small_sk_inp = _cs.make_attention_inputs(
        AttentionInputs, q_heads=32, kv_heads=2, max_pages=3, has_tail=False
    )
    plan_no_rot = amd_be.plan(_GFX1201, small_sk_inp, num_wgps=32)
    plan_last_cta = amd_be.plan(_GFX1201, replace(small_sk_inp, needs_rot_buf=True), num_wgps=32)
    assert plan_no_rot.eff_split_k > 1
    assert plan_no_rot.reduce_num_warps < _trellis_kv_amd_tuning.AMD_LAST_CTA_MIN_WARPS
    assert (
        plan_last_cta.use_last_cta_quant,
        plan_last_cta.reduce_block_s,
        plan_last_cta.reduce_num_warps,
    ) == (True, plan_no_rot.reduce_block_s, _trellis_kv_amd_tuning.AMD_LAST_CTA_MIN_WARPS)

    # AMD encoder honors encoder.block_size (wgp_max_threads) instead of hardcoding 1024.
    plan_default = amd_be.plan_encoder_for_target(
        _GFX1201, bpw=3, head_dim=128, total_tokens=2048, fuse_kv=True, num_wgps=32
    )
    gfx1201_half = replace(gfx1201, encoder=BlockConfig(block_size=512, num_warps=4))
    plan_half = _trellis_kv_amd_backend.make_backend(gfx1201_half).plan_encoder_for_target(
        _GFX1201, bpw=3, head_dim=128, total_tokens=2048, fuse_kv=True, num_wgps=32
    )
    assert plan_default.grid_ctas == 128
    assert plan_half.grid_ctas == 64


def test_trellis_kv_plan_block_tokens_and_tail_split_k() -> None:
    """Verify generalized block_tokens tile accounting, union overflow guard, and tail_split_k."""
    nv_be = _trellis_kv_nv_backend.BACKEND
    amd_be = _trellis_kv_amd_backend.BACKEND

    def _m5_inp(*, block_tokens: int, seq_q: int = 1, max_pages: int = 256, tail_cap: int = 0):
        return AttentionInputs(
            batch=1,
            seq_q=seq_q,
            q_heads=32,
            kv_heads=2,
            head_dim=256,
            page_tokens=64,
            max_pages=max_pages,
            max_blocks=2048,
            tail_cap=tail_cap,
            has_frozen=True,
            has_tail=tail_cap > 0,
            is_sparse=True,
            sparse_per_query=seq_q > 1,
            has_sparse_window=False,
            block_tokens=block_tokens,
            frozen_left=-1,
            needs_rot_buf=False,
        )

    # Mistral 5 Nano decode: D=256, GQA=16, K=2048 at block_tokens=1 vs 4 scales Split-KV.
    plan_bt1 = nv_be.plan(_SM120, _m5_inp(block_tokens=1), num_sms=170)
    plan_bt4 = nv_be.plan(_SM120, _m5_inp(block_tokens=4), num_sms=170)
    assert plan_bt1.eff_split_k < plan_bt4.eff_split_k

    # Prefill sparse union uses 64 KB hash union for Mistral 5 Nano (D=256, GQA=16, K=2048, bt=1).
    for plan_pre in (
        nv_be.plan(_SM120, _m5_inp(block_tokens=1, seq_q=128), num_sms=170),
        amd_be.plan(_GFX1201, _m5_inp(block_tokens=1, seq_q=128), num_wgps=32),
    ):
        assert plan_pre.use_sparse_union is True
        assert plan_pre.hash_union is not None
        assert plan_pre.hash_union.kwargs["hash_cap"] == 8192
        assert plan_pre.frozen_pass is not None

    # 64 KB hash-union overflow test shape stays on 3x G_Q=16 groups with 64 KB hash across arches.
    hash64_inp = replace(
        _m5_inp(block_tokens=4, seq_q=48, max_pages=576),
        q_heads=4,
        kv_heads=1,
        max_blocks=1536,
    )
    for arch_plan in (
        *[
            nv_be.plan(AcceleratorTarget("cuda", a), hash64_inp, num_sms=82)
            for a in _trellis_kv_nv_tuning.ARCH_TUNINGS
        ],
        *[
            amd_be.plan(AcceleratorTarget("hip", a), hash64_inp, num_wgps=32)
            for a in _trellis_kv_amd_tuning.ARCH_TUNINGS
        ],
    ):
        assert arch_plan.use_sparse_union is True
        assert arch_plan.hash_union is not None
        assert arch_plan.hash_union.kwargs["hash_cap"] == 8192
        assert arch_plan.frozen_group_q in (16, 32)
        assert (
            arch_plan.n_union_groups
            == (48 + arch_plan.frozen_group_q - 1) // arch_plan.frozen_group_q
        )
        assert 2560 < arch_plan.u_cap <= 5120

    # Sparse union disables cleanly when max_valid_blk exceeds 27-bit hash/bitonic key range.
    huge_pages = (1 << 27) // 64
    plan_overflow = nv_be.plan(
        _SM120, _m5_inp(block_tokens=1, seq_q=64, max_pages=huge_pages), num_sms=170
    )
    assert plan_overflow.use_sparse_union is False

    # Sparse live tail with tail_cap=256 does NOT force tail_split_k > 1 when CTAs fill the GPU.
    prefill_tail_plan = nv_be.plan(
        _SM120, replace(_m5_inp(block_tokens=1, seq_q=128, tail_cap=256), batch=4), num_sms=170
    )
    assert prefill_tail_plan.use_fused_small_tail is False
    assert prefill_tail_plan.tail_split_k == 1

    # Tail WaveSchedule validation rejects oversized SMEM/VGPR tile area cleanly.
    sm120 = _trellis_kv_nv_tuning.ARCH_TUNINGS["sm120"]
    with pytest.raises(ValueError, match="SMEM area"):
        _trellis_kv_nv_tuning.validate_tuning(
            replace(
                sm120,
                tail_d256=WaveSchedule(
                    tiles=(WaveTile(TileConfig(64, 256, 32, num_warps=8, num_stages=2)),)
                ),
            ),
            arch="sm120",
        )
    gfx1201 = _trellis_kv_amd_tuning.ARCH_TUNINGS["gfx1201"]
    for field, bad_tile in (
        ("tail_d128", TileConfig(64, 128, 16, num_warps=8, num_stages=1)),
        ("tail_d256", TileConfig(32, 256, 16, num_warps=8, num_stages=1)),
    ):
        with pytest.raises(ValueError, match="block_m"):
            _trellis_kv_amd_tuning.validate_tuning(
                replace(gfx1201, **{field: WaveSchedule(tiles=(WaveTile(bad_tile),))}),
                arch="gfx1201",
            )

    # Real shipped gfx1201 & sm120 tail schedules avoid dead M-padding / occupancy cliffs across M.
    for target, backend, num_mps in (
        (AcceleratorTarget("hip", "gfx1201"), _trellis_kv_amd_backend.BACKEND, 32),
        (AcceleratorTarget("cuda", "sm120"), _trellis_kv_nv_backend.BACKEND, 170),
    ):
        for head_dim in (128, 256):
            for seq_q in (1, 4, 8, 16):
                plan = backend.plan(
                    target,
                    AttentionInputs(
                        batch=1,
                        seq_q=seq_q,
                        q_heads=32,
                        kv_heads=4,
                        head_dim=head_dim,
                        page_tokens=64,
                        max_pages=0,
                        max_blocks=0,
                        tail_cap=256,
                        has_frozen=False,
                        has_tail=True,
                        is_sparse=False,
                        sparse_per_query=False,
                        has_sparse_window=False,
                        frozen_left=-1,
                        needs_rot_buf=False,
                    ),
                    **({"num_wgps": num_mps} if target.backend == "hip" else {"num_sms": num_mps}),
                )
                if head_dim == 128 and seq_q == 1:
                    assert plan.tail_block_m in (16, 32)
                if target.backend == "hip":
                    assert plan.tail_block_m * head_dim <= 4096
