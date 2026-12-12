"""Host-side specialization policy tests for Piper Attention."""

from dataclasses import fields, replace

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._nvidia import gluon_async_copy as _piper_gluon
from piper_kernels.attention._piper._nvidia import policy as _piper_policy
from piper_kernels.attention._trellis_kv._amd import backend as _trellis_kv_amd_backend
from piper_kernels.attention._trellis_kv._amd import tuning as _trellis_kv_amd_tuning
from piper_kernels.attention._trellis_kv._nvidia import backend as _trellis_kv_nv_backend
from piper_kernels.attention._trellis_kv._nvidia import tuning as _trellis_kv_nv_tuning
from piper_kernels.attention._trellis_kv.contracts import AttentionInputs

PiperAttentionExecutionPlan = _piper_policy.PiperAttentionExecutionPlan
select_execution_plan = _piper_policy.select_execution_plan
default_execution_plan = _piper_gluon.default_execution_plan

_SM80 = AcceleratorTarget(backend="cuda", architecture="sm80")
_SM86 = AcceleratorTarget(backend="cuda", architecture="sm86")
_SM89 = AcceleratorTarget(backend="cuda", architecture="sm89")
_SM120 = AcceleratorTarget(backend="cuda", architecture="sm120")
_SM121 = AcceleratorTarget(backend="cuda", architecture="sm121")


def _select(
    target: AcceleratorTarget,
    *,
    head_dim: int = 128,
    is_causal: bool = False,
    quantized_query: bool = False,
    window_mode=None,
) -> PiperAttentionExecutionPlan:
    return select_execution_plan(
        target,
        head_dim=head_dim,
        is_causal=is_causal,
        quantized_query=quantized_query,
        window_mode=window_mode,
    )


@pytest.mark.parametrize("target", [_SM80, _SM86, _SM89, _SM120, _SM121])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_execution_plan_is_sequence_length_invariant(
    target: AcceleratorTarget,
    head_dim: int,
    is_causal: bool,
) -> None:
    plans = [
        default_execution_plan(
            torch.empty((1, 8, sequence, head_dim), device="meta"), is_causal, target=target
        )
        for sequence in (1, 65, 1024, 8192, 131073)
    ]
    assert all(plan == plans[0] for plan in plans)


@pytest.mark.parametrize("target", [_SM80, _SM86, _SM89, _SM120, _SM121])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("window_mode", ["none", "causal", "windowed"])
@pytest.mark.parametrize("quantized_query", [False, True])
def test_all_selected_plans_satisfy_target_invariants(
    target: AcceleratorTarget,
    head_dim: int,
    window_mode: str,
    quantized_query: bool,
) -> None:
    plan = _select(
        target,
        head_dim=head_dim,
        is_causal=(window_mode == "causal"),
        quantized_query=quantized_query,
        window_mode=window_mode,
    )
    assert plan.block_m in (64, 128)
    assert plan.fuse_query_quantization is (head_dim == 64 and not quantized_query)
    if head_dim == 128:
        assert plan.block_m == 64
        assert plan.max_registers == (None if target.is_sm12x else 232)
    else:
        assert plan.max_registers is None
        if target.is_sm12x:
            assert plan.block_m == (64 if window_mode == "windowed" else 128)
        else:
            assert plan.block_m == (64 if window_mode == "causal" and quantized_query else 128)
    assert plan.output_ctas_per_sm == (2 if target.is_sm12x and window_mode == "none" else 0)


def test_execution_plan_serializes_all_launch_choices() -> None:
    plan = replace(
        _select(_SM120, is_causal=False),
        block_m=128,
        max_registers=232,
        fuse_query_quantization=True,
    )
    serialized = plan.as_dict()
    expected_keys = {field_info.name for field_info in fields(PiperAttentionExecutionPlan)}
    assert set(serialized) == expected_keys
    for key in expected_keys:
        assert serialized[key] == getattr(plan, key)


@pytest.mark.parametrize(
    "changes",
    [
        {"block_m": 16},
        {"max_registers": 32},
        {"max_registers": 256},
        {"max_registers": True},
        {"output_ctas_per_sm": -1},
        {"output_ctas_per_sm": True},
    ],
)
def test_execution_plan_rejects_invalid_launch_choices(
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="must be"):
        replace(_select(_SM120), **changes)


def test_trellis_kv_nvidia_target_support() -> None:
    for arch in ("sm80", "sm86", "sm89", "sm120", "sm121"):
        target = AcceleratorTarget("cuda", arch)
        assert _trellis_kv_nv_tuning.supports_target(target)
        assert _trellis_kv_nv_tuning.resolve_arch_tuning(target) is not None
    for target in (
        AcceleratorTarget("cuda", "sm75"),
        AcceleratorTarget("cuda", "sm90"),
        AcceleratorTarget("cuda", "sm100"),
        AcceleratorTarget("cpu", "cpu"),
        AcceleratorTarget("hip", "gfx1201"),
        AcceleratorTarget("hip", "gfx942"),
    ):
        assert not _trellis_kv_nv_tuning.supports_target(target)
        assert _trellis_kv_nv_tuning.resolve_arch_tuning(target) is None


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
    smem_cap = 163_840 if target.is_cuda_capability(8, 0) else 98_304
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
    rules = arch.sparse_union.rules
    max_hash_ucap = _trellis_kv_nv_tuning.NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K
    max_hash_blks = max_hash_ucap // 2
    max_pad = 4096 if target.is_cuda_capability(8, 0) else 8192

    for gqa in (1, 2, 3, 4, 6, 8, 12, 16):
        for seq_q in (16, 64, 128, 1024):
            for max_blocks in (12, 256, 512, 1024, 2048, 2560, 2600, 4096):
                sched = _trellis_kv_nv_tuning.match_sparse_union(
                    rules,
                    head_dim=head_dim,
                    gqa=gqa,
                    seq_q=seq_q,
                    max_blocks=max_blocks,
                    per_query=True,
                )
                if max_blocks <= max_hash_blks:
                    assert sched is not None
                    group_q, block_m, max_ratio, use_hash = sched
                    assert use_hash is True
                    assert 2 <= group_q <= 32
                    assert block_m in ((64,) if target.is_cuda_capability(8, 0) else (64, 128))
                    assert block_m == 64 or (head_dim == 256 and group_q * gqa > 64)
                    assert group_q * gqa <= block_m
                    assert 2 <= max_ratio <= group_q
                    # Always stays within the 64 KB SMEM hash-union capacity (no bitonic sort).
                    assert min(group_q, max_ratio) * max_blocks <= max_hash_ucap
                    if max_blocks <= 512:
                        # Common topk<=512 stays inside the 32 KB (3 CTAs/SM) hash-union tier.
                        assert (
                            min(group_q, max_ratio) * max_blocks
                            <= _trellis_kv_nv_tuning.NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K
                        )
                elif target.is_cuda_capability(8, 0):
                    assert sched is None
                else:
                    assert sched is not None
                    group_q, block_m, max_ratio, use_hash = sched
                    assert use_hash is False
                    # Triton bitonic fallback encodes q_loc in 4 bits (G_Q <= 16).
                    assert 2 <= group_q <= 16
                    assert group_q * max_blocks <= max_pad
                    assert block_m == 64
                    assert 2 <= max_ratio <= group_q

    # Per-query topk=1024/2048 at GQA=2/4/8 keeps full BLOCK_M occupancy (no underfilled tiles).
    for gqa_chk, blks_chk in ((4, 1024), (4, 2048), (8, 2048), (2, 1024)):
        full = _trellis_kv_nv_tuning.match_sparse_union(
            rules, head_dim=head_dim, gqa=gqa_chk, seq_q=256, max_blocks=blks_chk, per_query=True
        )
        assert full is not None
        grp_q, bm, _, is_hash = full
        assert is_hash is True
        assert grp_q * gqa_chk == bm
    # High-GQA D=256 per-query sparse unlocks non-Split-D BLOCK_M=128 (MASK_WORDS=2) on SM86+.
    d256_gqa8 = _trellis_kv_nv_tuning.match_sparse_union(
        rules, head_dim=head_dim, gqa=8, seq_q=256, max_blocks=1024, per_query=True
    )
    if head_dim == 256 and not target.is_cuda_capability(8, 0):
        assert d256_gqa8 == (16, 128, 5, True)
    else:
        assert d256_gqa8 == (8, 64, 4, True)

    # 1-D shared sparse routes unlock G_Q=32 / BM=128 on SM86+ (D=128 & D=256) for seq_q >= 128.
    shared_sched = _trellis_kv_nv_tuning.match_sparse_union(
        rules, head_dim=head_dim, gqa=4, seq_q=256, max_blocks=1024, per_query=False
    )
    if not target.is_cuda_capability(8, 0):
        assert shared_sched == (32, 128, 1, False)
    else:
        assert shared_sched == (16, 64, 1, False)


def test_trellis_kv_amd_target_support() -> None:
    for arch in ("gfx1200", "gfx1201"):
        target = AcceleratorTarget("hip", arch)
        assert _trellis_kv_amd_tuning.supports_target(target)
        assert _trellis_kv_amd_tuning.resolve_arch_tuning(target) is not None
    for target in (
        AcceleratorTarget("hip", "gfx1100"),
        AcceleratorTarget("hip", "gfx942"),
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("cpu", "cpu"),
    ):
        assert not _trellis_kv_amd_tuning.supports_target(target)
        assert _trellis_kv_amd_tuning.resolve_arch_tuning(target) is None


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

    num_wgps = 32
    workspace_bytes = arch.frozen.split_k_workspace_bytes
    cus_per_wgp = arch.frozen.cus_per_wgp
    for base_ctas, total_tiles in ((2, 1024), (3, 2048), (4, 256), (8, 32), (512, 256)):
        sk = _trellis_kv_amd_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            cus_per_wgp=cus_per_wgp,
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
            cus_per_wgp=cus_per_wgp,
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
            cus_per_wgp=cus_per_wgp,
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
            cus_per_wgp=cus_per_wgp,
            base_ctas=2,
            total_tiles=k256_tiles,
            num_wgps=num_wgps,
            bytes_per_split=2 * min(m_real, frozen.bm) * head_dim * 4,
        )
        sk_k512 = _trellis_kv_amd_tuning.select_split_k(
            frozen,
            workspace_bytes=workspace_bytes,
            cus_per_wgp=cus_per_wgp,
            base_ctas=2,
            total_tiles=k512_tiles,
            num_wgps=num_wgps,
            bytes_per_split=2 * min(m_real, frozen.bm) * head_dim * 4,
        )
        assert sk_k256 == 32
        assert sk_k512 == 64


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
    rules = arch.sparse_union.rules
    max_hash_ucap = _trellis_kv_amd_tuning.AMD_SPARSE_UNION_HASH_MAX_UCAP
    max_hash_blks = max_hash_ucap // 2

    for gqa in (1, 2, 3, 4, 6, 8, 12, 16):
        for seq_q in (16, 64, 128, 256, 1024):
            for max_blocks in (12, 256, 512, 1024, 1280, 2048, 4096):
                sched = _trellis_kv_amd_tuning.match_sparse_union(
                    rules,
                    head_dim=head_dim,
                    gqa=gqa,
                    seq_q=seq_q,
                    max_blocks=max_blocks,
                    per_query=True,
                )
                assert sched is not None
                group_q, block_m, max_ratio, use_hash = sched
                assert 2 <= group_q <= 32
                assert block_m in (64, 128, 256)
                assert group_q * gqa <= block_m
                assert 2 <= max_ratio <= group_q
                if max_blocks <= max_hash_blks:
                    assert use_hash is True
                    # Stay inside 32 KB LDS hash union (never accidentally fall back to bitonic).
                    assert min(group_q, max_ratio) * max_blocks <= max_hash_ucap
                else:
                    assert use_hash is False
                    assert group_q <= 16
                    assert group_q * max_blocks <= 8192

    # Shared-route 1-D windowing returns ratio=1 and skips tiny seq_q * gqa <= 16 cases.
    assert (
        _trellis_kv_amd_tuning.match_sparse_union(
            rules, head_dim=head_dim, gqa=4, seq_q=4, max_blocks=512, per_query=False
        )
        is None
    )
    shared = _trellis_kv_amd_tuning.match_sparse_union(
        rules, head_dim=head_dim, gqa=8, seq_q=256, max_blocks=1024, per_query=False
    )
    assert shared == (32, 256, 1, False)


def test_trellis_kv_plan_invariants_across_all_arches_and_edge_shapes() -> None:
    """Verify CPU 1-shot plan invariants across every AMD/NVIDIA table and tricky edge shapes."""
    # Columns: seq_q, gqa, head_dim, is_sparse, sparse_per_query, max_blocks, tail_cap
    cases = (
        (1, 1, 128, False, False, 0, 0),
        (1, 8, 256, False, False, 0, 64),
        (2, 24, 128, True, True, 32, 32),
        (16, 8, 128, True, True, 256, 256),
        (64, 8, 256, True, True, 1024, 0),
        (256, 4, 128, True, False, 512, 128),
        (512, 4, 256, False, False, 0, 256),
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
        for seq_q, gqa, head_dim, is_sparse, per_query, max_blocks, tail_cap in cases:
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
                active_pages_hint=256,
                frozen_left=-1,
                use_fused_convrot=False,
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
    with pytest.raises(ValueError, match=r"requires (PDL|warp specialization)"):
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
