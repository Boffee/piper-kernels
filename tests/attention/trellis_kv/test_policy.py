"""Host-side specialization policy tests for Trellis KV Attention."""

from dataclasses import replace

import pytest

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._trellis_kv._amd import backend as _trellis_kv_amd_backend
from piper_kernels.attention._trellis_kv._amd import tuning as _trellis_kv_amd_tuning
from piper_kernels.attention._trellis_kv._nvidia import backend as _trellis_kv_nv_backend
from piper_kernels.attention._trellis_kv._nvidia import tuning as _trellis_kv_nv_tuning
from piper_kernels.attention._trellis_kv.contracts import AttentionInputs

from . import _compile_specs as _cs

_SM80 = AcceleratorTarget(backend="cuda", architecture="sm80")
_SM86 = AcceleratorTarget(backend="cuda", architecture="sm86")
_SM89 = AcceleratorTarget(backend="cuda", architecture="sm89")
_SM120 = AcceleratorTarget(backend="cuda", architecture="sm120")
_SM121 = AcceleratorTarget(backend="cuda", architecture="sm121")


def test_trellis_kv_nvidia_encoder_l2_budget_monotonic() -> None:
    """Higher-L2 NVIDIA families never receive a smaller Viterbi scratch budget."""
    sm86 = _trellis_kv_nv_tuning.resolve_arch_tuning(_SM86)
    sm80 = _trellis_kv_nv_tuning.resolve_arch_tuning(_SM80)
    sm89 = _trellis_kv_nv_tuning.resolve_arch_tuning(_SM89)
    sm120 = _trellis_kv_nv_tuning.resolve_arch_tuning(_SM120)
    assert sm86 is not None
    assert sm80 is not None
    assert sm89 is not None
    assert sm120 is not None
    sm86_mb = sm86.encoder.l2_budget_mb
    sm80_mb = sm80.encoder.l2_budget_mb
    sm89_mb = sm89.encoder.l2_budget_mb
    sm120_mb = sm120.encoder.l2_budget_mb
    assert 64 <= sm86_mb <= sm80_mb <= sm89_mb <= sm120_mb


@pytest.mark.parametrize("target", [_SM80, _SM86, _SM89, _SM120, _SM121])
@pytest.mark.parametrize("bpw", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_nvidia_encoder_schedule_tiers(
    target: AcceleratorTarget, bpw: int, head_dim: int
) -> None:
    cap = 1 << (11 - bpw)
    num_sms = 170
    smem_cap = target.max_shared_mem_bytes
    assert smem_cap is not None
    arch = _trellis_kv_nv_tuning.resolve_arch_tuning(target)
    assert arch is not None
    encoder_stage = arch.encoder

    # Tier 1: small N (1 page = 128 pairs across K+V) fits in 1 resident SMEM wave.
    s_small = _trellis_kv_nv_tuning.match_encoder_rule(
        encoder_stage, bpw=bpw, head_dim=head_dim, total_pairs=128, num_sms=num_sms
    )
    assert s_small.smem_bp
    assert s_small.pairs == 1
    assert s_small.grps == 1
    assert s_small.thr * s_small.st == cap
    smem_bytes = _trellis_kv_nv_tuning.smem_bytes_for_1pair_bp(bpw, head_dim, s_small.dbuf)
    assert smem_bytes * s_small.ctas <= smem_cap

    # Tier 2: medium N uses 1-pair L2 BP when a matching L2 1-pair rule exists above Tier 1.
    med_pairs = (s_small.ctas + 1) * num_sms
    l2_1p_max_pps = max(
        (
            r.max_pps
            for r in encoder_stage.rules
            if r.bpw == bpw
            and (r.d is None or r.d == head_dim)
            and (not r.cfg.smem_bp)
            and r.cfg.pairs == 1
            and r.max_pps is not None
        ),
        default=0,
    )
    if med_pairs <= l2_1p_max_pps * num_sms:
        s_med = _trellis_kv_nv_tuning.match_encoder_rule(
            encoder_stage, bpw=bpw, head_dim=head_dim, total_pairs=med_pairs, num_sms=num_sms
        )
        assert not s_med.smem_bp
        assert s_med.pairs == 1
        assert s_med.thr * s_med.st == cap

    # Tier 3: large prefill switches back to the 4-pair throughput geometry.
    s_large = _trellis_kv_nv_tuning.match_encoder_rule(
        encoder_stage, bpw=bpw, head_dim=head_dim, total_pairs=100 * num_sms, num_sms=num_sms
    )
    assert not s_large.smem_bp
    assert s_large.pairs == 4
    assert s_large == _trellis_kv_nv_tuning.match_throughput_encoder(encoder_stage, bpw=bpw)


@pytest.mark.parametrize("target", [_SM80, _SM89, _SM120, _SM121])
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("m_real", [1, 8, 16, 17, 64, 65, 128])
def test_trellis_kv_nvidia_split_k_invariants(
    target: AcceleratorTarget,
    head_dim: int,
    m_real: int,
) -> None:
    arch = _trellis_kv_nv_tuning.resolve_arch_tuning(target)
    assert arch is not None
    frozen = _trellis_kv_nv_tuning.match_rule(arch.frozen.rules, head_dim=head_dim, m=m_real)

    # Wave alignment: total CTAs never exceed one resident wave (num_sms * frozen.ctas),
    # and trailing empty splits are trimmed.
    num_sms = 170
    workspace_bytes = arch.frozen.split_k_workspace_bytes
    for base_ctas, total_tiles in ((2, 2048), (8, 1024), (8, 64), (24, 512), (1024, 512)):
        sk = _trellis_kv_nv_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            base_ctas=base_ctas,
            total_tiles=total_tiles,
            num_sms=num_sms,
            bytes_per_split=base_ctas * frozen.bm * head_dim * 4,
        )
        assert 1 <= sk <= min(total_tiles, frozen.max_splits)
        if base_ctas >= num_sms * frozen.ctas:
            assert sk == 1
        else:
            assert base_ctas * sk <= num_sms * frozen.ctas
            tiles_per_split = (total_tiles + sk - 1) // sk
            assert (sk - 1) * tiles_per_split < total_tiles

    # 64 MiB Split-KV workspace cap bounds split_k on large batches.
    huge_split_bytes = 32 * 1024 * 1024
    capped = _trellis_kv_nv_tuning.select_split_k(
        frozen,
        workspace_bytes=workspace_bytes,
        base_ctas=2,
        total_tiles=1024,
        num_sms=170,
        bytes_per_split=huge_split_bytes,
    )
    assert capped <= 2
    assert (
        _trellis_kv_nv_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            base_ctas=8,
            total_tiles=1,
            num_sms=170,
            bytes_per_split=4096,
        )
        == 1
    )


def _assert_nv_per_query_sched(
    sched: tuple[int, int, int, bool] | None,
    *,
    arch_name: str | None,
    head_dim: int,
    gqa: int,
    max_blocks: int,
    block_tokens: int,
    max_hash_ucap: int,
    max_pad: int,
) -> None:
    if max_blocks <= max_hash_ucap // 2:
        if sched is None:
            # Token-aware sm120/sm121 rules may skip hash on low-token D=128 shapes.
            assert arch_name in ("sm120", "sm121")
            assert head_dim == 128
            assert block_tokens == 1
            return
        group_q, block_m, max_ratio, use_hash = sched
        assert use_hash is True
        assert 2 <= group_q <= 32
        assert block_m in ((64,) if arch_name == "sm80" else (64, 128))
        assert block_m == 64 or (head_dim == 256 and group_q * gqa > 64)
        assert group_q * gqa <= block_m
        assert 2 <= max_ratio <= group_q
        assert min(group_q, max_ratio) * max_blocks <= max_hash_ucap
        if max_blocks <= 512:
            assert (
                min(group_q, max_ratio) * max_blocks
                <= _trellis_kv_nv_tuning.NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K
            )
    elif arch_name == "sm80":
        assert sched is None
    elif sched is not None:
        group_q, block_m, max_ratio, use_hash = sched
        assert use_hash is False
        assert 2 <= group_q <= 16
        assert group_q * max_blocks <= max_pad
        assert block_m == 64
        assert 2 <= max_ratio <= group_q


@pytest.mark.parametrize(
    "target", [_SM80, AcceleratorTarget("cuda", "sm86"), _SM89, _SM120, _SM121]
)
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_nvidia_sparse_union_schedule_invariants(
    target: AcceleratorTarget,
    head_dim: int,
) -> None:
    arch = _trellis_kv_nv_tuning.resolve_arch_tuning(target)
    assert arch is not None
    su = arch.sparse_union
    max_hash_ucap = _trellis_kv_nv_tuning.NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K
    max_pad = 4096 if target.architecture == "sm80" else 8192

    for block_tokens in (1, 4, 16):
        for gqa in (1, 2, 3, 4, 6, 8, 12, 16):
            for seq_q in (16, 64, 96, 128, 256, 1024):
                for max_blocks in (12, 256, 512, 1024, 2048, 2560, 2600, 4096):
                    sched = _trellis_kv_nv_tuning.match_sparse_union(
                        su,
                        head_dim=head_dim,
                        gqa=gqa,
                        seq_q=seq_q,
                        max_blocks=max_blocks,
                        per_query=True,
                        block_tokens=block_tokens,
                    )
                    _assert_nv_per_query_sched(
                        sched,
                        arch_name=target.architecture,
                        head_dim=head_dim,
                        gqa=gqa,
                        max_blocks=max_blocks,
                        block_tokens=block_tokens,
                        max_hash_ucap=max_hash_ucap,
                        max_pad=max_pad,
                    )

    # Per-query topk=1024/2048 at GQA=2/4/8 keeps full BLOCK_M occupancy (no underfilled tiles).
    for gqa_chk, blks_chk in ((4, 1024), (4, 2048), (8, 2048), (2, 1024)):
        full = _trellis_kv_nv_tuning.match_sparse_union(
            su,
            head_dim=head_dim,
            gqa=gqa_chk,
            seq_q=256,
            max_blocks=blks_chk,
            per_query=True,
            block_tokens=4,
        )
        assert full is not None
        grp_q, bm, _, is_hash = full
        assert is_hash is True
        assert grp_q * gqa_chk == bm
    # High-GQA D=256 per-query sparse unlocks non-Split-D BLOCK_M=128 on SM86+.
    d256_gqa8 = _trellis_kv_nv_tuning.match_sparse_union(
        su,
        head_dim=head_dim,
        gqa=8,
        seq_q=256,
        max_blocks=1024,
        per_query=True,
        block_tokens=4,
    )
    if head_dim == 256 and target.architecture != "sm80":
        assert d256_gqa8 == (16, 128, 5, True)
    else:
        assert d256_gqa8 == (8, 64, 5, True)

    # 1-D shared sparse routes unlock G_Q=32 / BM=128 on SM86+ (D=128 & D=256) for seq_q >= 128.
    shared_sched = _trellis_kv_nv_tuning.match_sparse_union(
        su,
        head_dim=head_dim,
        gqa=4,
        seq_q=256,
        max_blocks=1024,
        per_query=False,
        block_tokens=4,
    )
    if target.architecture != "sm80":
        assert shared_sched == (32, 128, 1, False)
    else:
        assert shared_sched == (16, 64, 1, False)


@pytest.mark.parametrize(
    "target",
    [AcceleratorTarget("hip", "gfx1200"), AcceleratorTarget("hip", "gfx1201")],
)
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("m_real", [1, 8, 16, 17, 64, 65, 128, 256])
def test_trellis_kv_amd_split_k_invariants(
    target: AcceleratorTarget,
    head_dim: int,
    m_real: int,
) -> None:
    arch = _trellis_kv_amd_tuning.resolve_arch_tuning(target)
    assert arch is not None
    frozen = _trellis_kv_amd_tuning.match_rule(arch.frozen.rules, head_dim=head_dim, m=m_real)

    num_wgps = 28 if target.architecture == "gfx1200" else 32
    workspace_bytes = arch.frozen.split_k_workspace_bytes
    for base_ctas, total_tiles in ((2, 1024), (3, 2048), (4, 256), (8, 32), (512, 256)):
        sk = _trellis_kv_amd_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            base_ctas=base_ctas,
            total_tiles=total_tiles,
            num_wgps=num_wgps,
            bytes_per_split=base_ctas * min(m_real, frozen.bm) * head_dim * 4,
        )
        assert 1 <= sk <= min(total_tiles, frozen.max_splits)
        if base_ctas >= num_wgps * frozen.ctas_per_wgp:
            assert sk == 1
        else:
            tiles_per_split = (total_tiles + sk - 1) // sk
            assert (sk - 1) * tiles_per_split < total_tiles

    assert (
        _trellis_kv_amd_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            base_ctas=2,
            total_tiles=1024,
            num_wgps=num_wgps,
            bytes_per_split=32 * 1024 * 1024,
        )
        <= 2
    )
    assert (
        _trellis_kv_amd_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            base_ctas=4,
            total_tiles=1,
            num_wgps=num_wgps,
            bytes_per_split=4096,
        )
        == 1
    )

    if isinstance(frozen, _trellis_kv_amd_tuning.AmdDecodeM0Config):
        # Unified MODE 0 (32 tok/tile): K=256 blocks (1024 tokens -> 32 tiles) fills 1 CTA/CU
        # (sk=32) and K=512 blocks (2048 tokens -> 64 tiles) fills 2 CTAs/CU (sk=64) for both D.
        k256_tiles = 1024 // frozen.tile
        k512_tiles = 2048 // frozen.tile
        sk_k256 = _trellis_kv_amd_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            base_ctas=2,
            total_tiles=k256_tiles,
            num_wgps=num_wgps,
            bytes_per_split=2 * min(m_real, frozen.bm) * head_dim * 4,
        )
        sk_k512 = _trellis_kv_amd_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            base_ctas=2,
            total_tiles=k512_tiles,
            num_wgps=num_wgps,
            bytes_per_split=2 * min(m_real, frozen.bm) * head_dim * 4,
        )
        assert sk_k256 == 32
        assert sk_k512 == 64

        # Single-regime decode Split-KV fills 4K (128 tiles) at 1 tile/split and scales 128K
        # up to target_ctas / max_splits.
        bps = 2 * min(m_real, frozen.bm) * head_dim * 4
        sk_4k = _trellis_kv_amd_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            base_ctas=2,
            total_tiles=128,
            num_wgps=num_wgps,
            bytes_per_split=bps,
        )
        assert sk_4k == 128

        sk_128k = _trellis_kv_amd_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            base_ctas=2,
            total_tiles=4096,
            num_wgps=num_wgps,
            bytes_per_split=bps,
        )
        assert sk_128k >= (256 if head_dim == 128 else 160)
    else:
        # Prefill M1 two-regime Split-KV caps 8K (128 tiles) to CU-fill / 4-tile-full splits
        # and uses floor division so non-multiples of 4 never drop below 4 tiles/split.
        bps = 2 * min(m_real, frozen.bm) * head_dim * 4
        sk_prefill_8k = _trellis_kv_amd_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            base_ctas=2,
            total_tiles=128,
            num_wgps=num_wgps,
            bytes_per_split=bps,
        )
        assert 26 <= sk_prefill_8k <= 32
        assert (128 + sk_prefill_8k - 1) // sk_prefill_8k >= 4
        sk_non_mult4 = _trellis_kv_amd_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            base_ctas=num_wgps * 2,
            total_tiles=5,
            num_wgps=num_wgps,
            bytes_per_split=bps,
        )
        assert sk_non_mult4 == 1


def _assert_amd_per_query_sched(
    sched: tuple[int, int, int, bool] | None,
    *,
    arch_name: str | None,
    head_dim: int,
    gqa: int,
    seq_q: int,
    max_blocks: int,
    max_hash_ucap: int,
) -> None:
    max_hash_blks = max_hash_ucap // 2
    if max_blocks <= max_hash_blks:
        if sched is None:
            # Small-seq_q / low-token opt-outs (seq_q < 32 on autotuned gfx1201,
            # or seq_q < 16 on manual gfx1200) legitimately stay on decode_m0.
            assert (arch_name == "gfx1201" and seq_q < 32) or (
                arch_name == "gfx1200" and seq_q < 16
            )
            return
        group_q, block_m, max_ratio, use_hash = sched
        assert use_hash is True
        assert 2 <= group_q <= 32
        assert block_m in (64, 128, 256)
        assert group_q * gqa <= block_m
        assert 2 <= max_ratio <= group_q
        # Stay inside 64 KB LDS hash union (never fall back to bitonic).
        assert min(group_q, max_ratio) * max_blocks <= max_hash_ucap
        return
    if arch_name == "gfx1201" and head_dim == 128:
        # On gfx1201 D=128, per-query decode_m0 beats bitonic sparse union above 64 KB hash cap.
        assert sched is None
        return
    if sched is None:
        assert (arch_name == "gfx1201" and seq_q < 32) or (arch_name == "gfx1200" and seq_q < 16)
        return
    group_q, block_m, max_ratio, use_hash = sched
    assert use_hash is False
    assert 2 <= group_q <= 16
    assert block_m in (64, 128, 256)
    assert group_q * gqa <= block_m
    assert 2 <= max_ratio <= group_q
    assert group_q * max_blocks <= 8192


@pytest.mark.parametrize(
    "target",
    [AcceleratorTarget("hip", "gfx1200"), AcceleratorTarget("hip", "gfx1201")],
)
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_amd_sparse_union_schedule_invariants(
    target: AcceleratorTarget,
    head_dim: int,
) -> None:
    arch = _trellis_kv_amd_tuning.resolve_arch_tuning(target)
    assert arch is not None
    su = arch.sparse_union
    max_hash_ucap = _trellis_kv_amd_tuning.AMD_SPARSE_UNION_HASH_MAX_UCAP_64K

    for block_tokens in (1, 4, 16):
        for gqa in (1, 2, 3, 4, 6, 8, 12, 16):
            for seq_q in (8, 16, 64, 96, 128, 256, 1024):
                for max_blocks in (12, 256, 512, 1024, 1280, 2048, 2560, 2600, 4096):
                    sched = _trellis_kv_amd_tuning.match_sparse_union(
                        su,
                        head_dim=head_dim,
                        gqa=gqa,
                        seq_q=seq_q,
                        max_blocks=max_blocks,
                        per_query=True,
                        block_tokens=block_tokens,
                    )
                    _assert_amd_per_query_sched(
                        sched,
                        arch_name=target.architecture,
                        head_dim=head_dim,
                        gqa=gqa,
                        seq_q=seq_q,
                        max_blocks=max_blocks,
                        max_hash_ucap=max_hash_ucap,
                    )

    if target.architecture == "gfx1201":
        # DFlash2 block_size=8 QSA (bt=4, K=512) activates hash union; low-token bt=1 opts out.
        qsa_sq8 = _trellis_kv_amd_tuning.match_sparse_union(
            su,
            head_dim=head_dim,
            gqa=8,
            seq_q=8,
            max_blocks=512,
            per_query=True,
            block_tokens=4,
        )
        assert qsa_sq8 is not None
        assert qsa_sq8[3] is True
        assert (
            _trellis_kv_amd_tuning.match_sparse_union(
                su,
                head_dim=head_dim,
                gqa=8,
                seq_q=16,
                max_blocks=512,
                per_query=True,
                block_tokens=1,
            )
            is None
        )

    # Shared-route 1-D windowing returns ratio=1 and skips tiny seq_q * gqa <= 16 cases.
    assert (
        _trellis_kv_amd_tuning.match_sparse_union(
            su,
            head_dim=head_dim,
            gqa=4,
            seq_q=4,
            max_blocks=512,
            per_query=False,
            block_tokens=4,
        )
        is None
    )
    shared = _trellis_kv_amd_tuning.match_sparse_union(
        su,
        head_dim=head_dim,
        gqa=8,
        seq_q=256,
        max_blocks=1024,
        per_query=False,
        block_tokens=4,
    )
    assert shared == (32, 256, 1, False)


def test_trellis_kv_plan_invariants_across_all_arches_and_edge_shapes() -> None:
    """Verify CPU 1-shot plan invariants across every AMD/NVIDIA table and tricky edge shapes."""
    # Columns: seq_q, gqa, head_dim, is_sparse, sparse_per_query, max_blocks, tail_cap, block_tokens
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
    inputs_cls = AttentionInputs
    backends = [
        *[
            (arch, lambda inp, a=t: _trellis_kv_nv_backend.make_backend(a).plan(inp, num_sms=82))
            for arch, t in _trellis_kv_nv_tuning.ARCH_TUNINGS.items()
        ],
        *[
            (arch, lambda inp, a=t: _trellis_kv_amd_backend.make_backend(a).plan(inp, num_wgps=32))
            for arch, t in _trellis_kv_amd_tuning.ARCH_TUNINGS.items()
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
            inp = inputs_cls(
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


def test_trellis_kv_validate_tuning_rejects_invalid_tables() -> None:
    """Verify AMD and NVIDIA tuning validators reject broken catch-alls and illegal arch combos."""
    sm86 = _trellis_kv_nv_tuning.ARCH_TUNINGS["sm86"]
    sm120 = _trellis_kv_nv_tuning.ARCH_TUNINGS["sm120"]
    gfx1201 = _trellis_kv_amd_tuning.ARCH_TUNINGS["gfx1201"]

    with pytest.raises(ValueError, match="requires PDL"):
        _trellis_kv_nv_tuning.validate_tuning(replace(sm86, pdl_epilogue=True), arch="sm86")
    with pytest.raises(ValueError, match=r"requires (PDL|TMA)"):
        _trellis_kv_nv_tuning.validate_tuning(
            replace(sm86, frozen=sm120.frozen),
            arch="sm86",
        )
    with pytest.raises(ValueError, match="catch-all"):
        _trellis_kv_nv_tuning.validate_tuning(
            replace(
                sm120,
                frozen=replace(
                    sm120.frozen,
                    rules=tuple(r for r in sm120.frozen.rules if r.max_m is not None),
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="catch-all"):
        _trellis_kv_amd_tuning.validate_tuning(
            replace(
                gfx1201,
                tail=replace(
                    gfx1201.tail,
                    rules=tuple(r for r in gfx1201.tail.rules if r.max_m is not None),
                ),
            ),
            arch="gfx1201",
        )
    for bad_threads in (128, 300):
        with pytest.raises(ValueError, match="AmdEncoderTuning"):
            _trellis_kv_amd_tuning.validate_tuning(
                replace(
                    gfx1201,
                    encoder=replace(gfx1201.encoder, wgp_max_threads=bad_threads),
                ),
                arch="gfx1201",
            )

    with pytest.raises(ValueError, match="ReduceConfig"):
        _trellis_kv_nv_tuning.validate_tuning(
            replace(
                sm120,
                reduce=replace(
                    sm120.reduce,
                    rules=(
                        _trellis_kv_nv_tuning.ReduceRule(
                            cfg=_trellis_kv_nv_tuning.ReduceConfig(block_s=32, warps=64)
                        ),
                    ),
                ),
            ),
            arch="sm120",
        )
    with pytest.raises(ValueError, match="ReduceConfig"):
        _trellis_kv_amd_tuning.validate_tuning(
            replace(
                gfx1201,
                reduce=replace(
                    gfx1201.reduce,
                    rules=(
                        _trellis_kv_amd_tuning.ReduceRule(
                            cfg=_trellis_kv_amd_tuning.ReduceConfig(block_s=64, warps=32)
                        ),
                    ),
                ),
            ),
            arch="gfx1201",
        )
    amd_be = _trellis_kv_amd_backend.make_backend(gfx1201)
    small_sk_inp = _cs.make_attention_inputs(
        AttentionInputs, q_heads=32, kv_heads=2, max_pages=2, has_tail=False
    )
    plan_no_rot = amd_be.plan(small_sk_inp, num_wgps=32)
    plan_last_cta = amd_be.plan(replace(small_sk_inp, needs_rot_buf=True), num_wgps=32)
    assert (plan_no_rot.eff_split_k, plan_no_rot.reduce_block_s, plan_no_rot.reduce_num_warps) == (
        4,
        4,
        1,
    )
    assert (
        plan_last_cta.use_last_cta_quant,
        plan_last_cta.reduce_block_s,
        plan_last_cta.reduce_num_warps,
    ) == (True, 4, _trellis_kv_amd_tuning.AMD_LAST_CTA_MIN_WARPS)

    for bad_rule in (
        _trellis_kv_amd_tuning.SparseUnionRule(per_query=True, min_block_tokens=0, bm=None),
        _trellis_kv_amd_tuning.SparseUnionRule(per_query=True, max_block_tokens=0, bm=None),
        _trellis_kv_amd_tuning.SparseUnionRule(
            per_query=True, min_block_tokens=4, max_block_tokens=2, bm=None
        ),
    ):
        with pytest.raises(ValueError, match="block_tokens bounds"):
            _trellis_kv_amd_tuning.validate_tuning(
                replace(
                    gfx1201,
                    sparse_union=replace(gfx1201.sparse_union, rules=(bad_rule,)),
                ),
                arch="gfx1201",
            )

    for bad_rule in (
        _trellis_kv_amd_tuning.SparseUnionRule(per_query=True, max_blocks=0, bm=None),
        _trellis_kv_amd_tuning.SparseUnionRule(per_query=True, max_tokens=0, bm=None),
    ):
        with pytest.raises(ValueError, match="block/token bounds"):
            _trellis_kv_amd_tuning.validate_tuning(
                replace(
                    gfx1201,
                    sparse_union=replace(gfx1201.sparse_union, rules=(bad_rule,)),
                ),
                arch="gfx1201",
            )

    for bad_su, pat in (
        (replace(gfx1201.sparse_union, hash_max_ucap=9999), "hash_max_ucap"),
        (replace(gfx1201.sparse_union, hash_max_ratio=1), "hash_max_ratio"),
        (replace(gfx1201.sparse_union, bitonic_max_pad=3000), "bitonic_max_pad"),
        (replace(gfx1201.sparse_union, shared_min_rows=0), "shared_min_rows"),
        (
            replace(
                gfx1201.sparse_union,
                rules=(_trellis_kv_amd_tuning.SparseUnionRule(per_query=True, bm=32),),
            ),
            "bm=32",
        ),
    ):
        with pytest.raises(ValueError, match=pat):
            _trellis_kv_amd_tuning.validate_tuning(
                replace(gfx1201, sparse_union=bad_su),
                arch="gfx1201",
            )

    # AMD encoder planner honors AmdEncoderTuning.wgp_max_threads instead of hardcoding 1024.
    plan_default = _trellis_kv_amd_backend.make_backend(gfx1201).plan_encoder_for_wgps(
        bpw=3, num_wgps=32, head_dim=128, total_tokens=2048, fuse_kv=True
    )
    gfx1201_half = replace(gfx1201, encoder=replace(gfx1201.encoder, wgp_max_threads=512))
    plan_half = _trellis_kv_amd_backend.make_backend(gfx1201_half).plan_encoder_for_wgps(
        bpw=3, num_wgps=32, head_dim=128, total_tokens=2048, fuse_kv=True
    )
    assert plan_default.grid_ctas == 128
    assert plan_half.grid_ctas == 64


def test_trellis_kv_plan_block_tokens_and_tail_split_k() -> None:
    """Verify generalized block_tokens tile accounting, union overflow guard, and tail_split_k."""
    sm120_be = _trellis_kv_nv_backend.make_backend(
        _trellis_kv_nv_tuning.resolve_arch_tuning(_SM120)
    )
    amd_be = _trellis_kv_amd_backend.make_backend(
        _trellis_kv_amd_tuning.resolve_arch_tuning(AcceleratorTarget("hip", "gfx1201"))
    )

    # Mistral 5 Nano decode: D=256, GQA=16, K=2048 at block_tokens=1 (2048 tokens) vs
    # block_tokens=4 (8192 tokens) scales Split-KV tiles cleanly by block_tokens.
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

    plan_bt1 = sm120_be.plan(_m5_inp(block_tokens=1), num_sms=170)
    plan_bt4 = sm120_be.plan(_m5_inp(block_tokens=4), num_sms=170)
    assert plan_bt1.eff_split_k < plan_bt4.eff_split_k

    # Prefill sparse union uses 64 KB hash union for Mistral 5 Nano (D=256, GQA=16, K=2048, bt=1).
    for be, units in ((sm120_be, 170), (amd_be, 32)):
        plan_pre = (
            be.plan(_m5_inp(block_tokens=1, seq_q=128), num_sms=units)
            if be is sm120_be
            else be.plan(_m5_inp(block_tokens=1, seq_q=128), num_wgps=units)
        )
        assert plan_pre.use_sparse_union is True
        assert plan_pre.hash_union is not None
        assert plan_pre.hash_union.kwargs["hash_cap"] == 8192
        assert plan_pre.frozen_pass is not None

    # Token-aware rules distinguish bt=1 (2048 tok) from bt=4 (8192 tok) at identical max_blocks.
    amd_bt1 = amd_be.plan(replace(_m5_inp(block_tokens=1, seq_q=256), q_heads=16), num_wgps=32)
    amd_bt4 = amd_be.plan(replace(_m5_inp(block_tokens=4, seq_q=256), q_heads=16), num_wgps=32)
    assert amd_bt1.frozen_pass is not None
    assert amd_bt4.frozen_pass is not None
    assert amd_bt1.frozen_pass.block_m == 128
    assert amd_bt4.frozen_pass.block_m == 256
    nv_bt1 = sm120_be.plan(replace(_m5_inp(block_tokens=1, seq_q=256), q_heads=8), num_sms=170)
    nv_bt4 = sm120_be.plan(replace(_m5_inp(block_tokens=4, seq_q=256), q_heads=8), num_sms=170)
    assert nv_bt1.frozen_pass is not None
    assert nv_bt4.frozen_pass is not None
    assert nv_bt1.frozen_pass.block_m == 64
    assert nv_bt4.frozen_pass.block_m == 128

    # 64 KB hash-union overflow test shape stays on 3x G_Q=16 groups with 64 KB hash across arches.
    hash64_inp = replace(
        _m5_inp(block_tokens=4, seq_q=48, max_pages=576),
        q_heads=4,
        kv_heads=1,
        max_blocks=1536,
    )
    for arch_plan in (
        *[
            _trellis_kv_nv_backend.make_backend(t).plan(hash64_inp, num_sms=82)
            for t in _trellis_kv_nv_tuning.ARCH_TUNINGS.values()
        ],
        *[
            _trellis_kv_amd_backend.make_backend(t).plan(hash64_inp, num_wgps=32)
            for t in _trellis_kv_amd_tuning.ARCH_TUNINGS.values()
        ],
    ):
        assert arch_plan.use_sparse_union is True
        assert arch_plan.hash_union is not None
        assert arch_plan.hash_union.kwargs["hash_cap"] == 8192
        assert arch_plan.frozen_group_q == 16
        assert arch_plan.n_union_groups == 3
        assert 2560 < arch_plan.u_cap <= 5120

    # Sparse union disables cleanly when max_valid_blk exceeds 27-bit hash/bitonic key range.
    huge_pages = (1 << 27) // 64
    plan_overflow = sm120_be.plan(
        _m5_inp(block_tokens=1, seq_q=64, max_pages=huge_pages), num_sms=170
    )
    assert plan_overflow.use_sparse_union is False

    # Sparse live tail with tail_cap=256 does NOT force tail_split_k > 1 when CTAs fill the GPU.
    prefill_tail_plan = sm120_be.plan(
        replace(_m5_inp(block_tokens=1, seq_q=128, tail_cap=256), batch=4), num_sms=170
    )
    assert prefill_tail_plan.use_fused_small_tail is False
    assert prefill_tail_plan.tail_split_k == 1
