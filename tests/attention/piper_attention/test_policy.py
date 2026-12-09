"""Host-side specialization policy tests for Piper Attention."""

from dataclasses import fields, replace

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._nvidia import gluon_async_copy as _piper_gluon
from piper_kernels.attention._piper._nvidia import policy as _piper_policy
from piper_kernels.attention._trellis_kv._amd import policy as _trellis_kv_amd_policy
from piper_kernels.attention._trellis_kv._nvidia import policy as _trellis_kv_policy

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
        assert _trellis_kv_policy.supports_target(AcceleratorTarget("cuda", arch))
    for target in (
        AcceleratorTarget("cuda", "sm75"),
        AcceleratorTarget("cuda", "sm90"),
        AcceleratorTarget("cuda", "sm100"),
        AcceleratorTarget("cpu", "cpu"),
        AcceleratorTarget("hip", "gfx1201"),
        AcceleratorTarget("hip", "gfx942"),
    ):
        assert not _trellis_kv_policy.supports_target(target)


@pytest.mark.parametrize(
    "target", [_SM80, AcceleratorTarget("cuda", "sm86"), _SM89, _SM120, _SM121]
)
@pytest.mark.parametrize("bpw", [2, 3, 4, 5, 6])
def test_trellis_kv_nvidia_encoder_schedule_invariants(target: AcceleratorTarget, bpw: int) -> None:
    sched = _trellis_kv_policy.select_encoder_schedule(target, bpw=bpw)
    cap = 1 << (11 - bpw)
    assert sched.threads % 32 == 0
    assert 64 <= sched.threads <= 128
    assert sched.grp_threads % 32 == 0
    assert sched.grp_threads * sched.states_per_thread == cap
    assert sched.groups_per_cta >= 1
    assert (sched.groups_per_cta == 1) or (sched.grp_threads == 32)
    assert sched.target_ctas_per_sm >= 4
    assert sched.l2_budget_mb >= 64
    # Higher-L2 NVIDIA families never receive a smaller Viterbi scratch budget.
    sm86_mb = _trellis_kv_policy.select_encoder_schedule(
        AcceleratorTarget("cuda", "sm86"), bpw=bpw
    ).l2_budget_mb
    sm80_mb = _trellis_kv_policy.select_encoder_schedule(_SM80, bpw=bpw).l2_budget_mb
    sm89_mb = _trellis_kv_policy.select_encoder_schedule(_SM89, bpw=bpw).l2_budget_mb
    sm120_mb = _trellis_kv_policy.select_encoder_schedule(_SM120, bpw=bpw).l2_budget_mb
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

    # Tier 1: small N (1 page = 128 pairs across K+V) fits in 1 resident SMEM wave.
    s_small = _trellis_kv_policy.select_encoder_schedule(
        target, bpw=bpw, head_dim=head_dim, total_pairs=128, num_sms=num_sms
    )
    assert s_small.pairs_per_group == 1
    assert s_small.use_smem_bp is True
    assert s_small.groups_per_cta == 1
    assert s_small.grp_threads * s_small.states_per_thread == cap
    smem_bytes = _trellis_kv_policy._smem_bytes_for_1pair_bp(bpw, head_dim, s_small.double_buf)
    assert smem_bytes * s_small.target_ctas_per_sm <= smem_cap

    # Tier 2: medium N uses 1-pair L2 BP without SMEM occupancy cliffs.
    med_pairs = (s_small.target_ctas_per_sm + 1) * num_sms
    if med_pairs <= _trellis_kv_policy._NVIDIA_ENCODER_1PAIR_L2_MAX_PAIRS_PER_SM[bpw] * num_sms:
        s_med = _trellis_kv_policy.select_encoder_schedule(
            target, bpw=bpw, head_dim=head_dim, total_pairs=med_pairs, num_sms=num_sms
        )
        assert s_med.pairs_per_group == 1
        assert s_med.use_smem_bp is False
        assert s_med.grp_threads * s_med.states_per_thread == cap

    # Tier 3: large prefill switches back to the 4-pair throughput geometry.
    s_large = _trellis_kv_policy.select_encoder_schedule(
        target, bpw=bpw, head_dim=head_dim, total_pairs=100 * num_sms, num_sms=num_sms
    )
    assert s_large.pairs_per_group == 4
    assert s_large.use_smem_bp is False
    assert s_large == _trellis_kv_policy.select_encoder_schedule(target, bpw=bpw)


@pytest.mark.parametrize("target", [_SM80, _SM89, _SM120, _SM121])
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("m_real", [1, 8, 16, 17, 64, 65, 128])
def test_trellis_kv_nvidia_decode_schedule_and_split_k_invariants(
    target: AcceleratorTarget,
    head_dim: int,
    m_real: int,
) -> None:
    sched = _trellis_kv_policy.select_decode_schedule(target, head_dim=head_dim, m_real=m_real)
    assert sched.block_m >= 16
    assert (sched.block_m & (sched.block_m - 1)) == 0
    assert sched.tile_tokens >= 32
    assert sched.tile_tokens % 32 == 0
    assert sched.target_ctas_per_sm >= 1
    assert sched.maxnreg is None or 64 <= sched.maxnreg <= 255
    if m_real <= 16:
        assert sched.mode == 0
        assert not sched.warp_specialized
        assert sched.num_warps in (2, 4)
        if target.is_sm12x:
            sm80_sched = _trellis_kv_policy.select_decode_schedule(
                _SM80, head_dim=head_dim, m_real=m_real
            )
            assert sched.target_ctas_per_sm >= sm80_sched.target_ctas_per_sm
    else:
        assert sched.mode == 1
        assert sched.block_m == (64 if m_real <= 64 else 128)
        assert sched.num_warps in (4, 8)
        assert sched.warp_specialized is target.is_sm12x
        if head_dim == 128 and m_real <= 64:
            assert sched.maxnreg == (128 if target.is_sm12x else 255)
    assert sched.tail_block_m in (16, 32, 64)
    assert sched.tail_block_n in (32, 64)
    assert sched.tail_num_warps in (4, 8)

    # Wave alignment: total CTAs never exceed one resident wave (num_sms * target_ctas_per_sm),
    # and trailing empty splits are trimmed.
    num_sms = 170
    for base_ctas, total_tiles in ((2, 2048), (8, 1024), (8, 64), (24, 512), (1024, 512)):
        sk = _trellis_kv_policy.select_split_k(
            base_ctas=base_ctas,
            total_tiles=total_tiles,
            num_sms=num_sms,
            bytes_per_split=base_ctas * sched.block_m * head_dim * 4,
            schedule=sched,
        )
        assert 1 <= sk <= min(total_tiles, sched.max_splits)
        if base_ctas >= num_sms * sched.target_ctas_per_sm:
            assert sk == 1
        else:
            assert base_ctas * sk <= num_sms * sched.target_ctas_per_sm
            tiles_per_split = (total_tiles + sk - 1) // sk
            assert (sk - 1) * tiles_per_split < total_tiles

    # 64 MiB Split-KV workspace cap bounds split_k on large batches.
    huge_split_bytes = 32 * 1024 * 1024
    capped = _trellis_kv_policy.select_split_k(
        base_ctas=2,
        total_tiles=1024,
        num_sms=170,
        bytes_per_split=huge_split_bytes,
        schedule=sched,
    )
    assert capped <= 2
    assert (
        _trellis_kv_policy.select_split_k(
            base_ctas=8,
            total_tiles=1,
            num_sms=170,
            bytes_per_split=4096,
            schedule=sched,
        )
        == 1
    )

    # Independent live-tail m_real (e.g. per-query sparse MTP Q=4 with GQA=8 -> m_real=8, tail=32,
    # or large prefill tail=256) keeps MODE 0 for frozen tiles while matching tail tiling to size.
    if m_real <= 16:
        mtp_sched = _trellis_kv_policy.select_decode_schedule(
            target, head_dim=head_dim, m_real=m_real, tail_m_real=64
        )
        assert mtp_sched.mode == 0
        assert mtp_sched.block_m == 16
        assert mtp_sched.tail_block_m == (32 if (head_dim == 256 and not target.is_sm12x) else 16)
        small_tail_sched = _trellis_kv_policy.select_decode_schedule(
            target, head_dim=head_dim, m_real=m_real, tail_m_real=32
        )
        assert small_tail_sched.tail_block_m == 16
        prefill_tail_sched = _trellis_kv_policy.select_decode_schedule(
            target, head_dim=head_dim, m_real=m_real, tail_m_real=256
        )
        assert prefill_tail_sched.mode == 0
        assert prefill_tail_sched.tail_block_m == (32 if head_dim == 256 else 64)


@pytest.mark.parametrize(
    "target", [_SM80, AcceleratorTarget("cuda", "sm86"), _SM89, _SM120, _SM121]
)
@pytest.mark.parametrize("head_dim", [128, 256])
def test_trellis_kv_nvidia_sparse_union_schedule_invariants(
    target: AcceleratorTarget,
    head_dim: int,
) -> None:
    max_hash_ucap = _trellis_kv_policy.NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_64K
    max_hash_blks = max_hash_ucap // 2
    max_pad = 4096 if target.is_cuda_capability(8, 0) else 8192

    for gqa in (1, 2, 3, 4, 6, 8, 12, 16):
        for seq_q in (16, 64, 128, 1024):
            for max_blocks in (12, 256, 512, 1024, 2048, 2560, 2600, 4096):
                sched = _trellis_kv_policy.select_sparse_union_schedule(
                    target,
                    head_dim=head_dim,
                    gqa=gqa,
                    seq_q=seq_q,
                    max_blocks=max_blocks,
                    per_query=True,
                )
                if max_blocks <= max_hash_blks:
                    assert sched is not None
                    group_q, block_m, max_ratio = sched
                    use_d256_bm128 = (
                        head_dim == 256
                        and gqa >= 8
                        and max_blocks <= 1024
                        and not target.is_cuda_capability(8, 0)
                    )
                    assert 2 <= group_q <= (16 if use_d256_bm128 else 32)
                    assert block_m == (128 if (use_d256_bm128 and group_q * gqa > 64) else 64)
                    assert group_q * gqa <= block_m
                    assert 2 <= max_ratio <= group_q
                    # Always stays within the 64 KB SMEM hash-union capacity (no bitonic sort).
                    assert min(group_q, max_ratio) * max_blocks <= max_hash_ucap
                    if max_blocks <= 512:
                        # Common topk<=512 stays inside the 32 KB (3 CTAs/SM) hash-union tier.
                        assert (
                            min(group_q, max_ratio) * max_blocks
                            <= _trellis_kv_policy.NVIDIA_SPARSE_UNION_HASH_MAX_UCAP_32K
                        )
                elif target.is_cuda_capability(8, 0):
                    assert sched is None
                else:
                    assert sched is not None
                    group_q, block_m, max_ratio = sched
                    # Triton bitonic fallback encodes q_loc in 4 bits (G_Q <= 16).
                    assert 2 <= group_q <= 16
                    assert group_q * max_blocks <= max_pad
                    assert block_m == 64
                    assert 2 <= max_ratio <= group_q

    # Per-query topk=1024/2048 at GQA=4/8 no longer drops group_q below full BLOCK_M=64 occupancy.
    assert _trellis_kv_policy.select_sparse_union_schedule(
        target, head_dim=head_dim, gqa=4, seq_q=256, max_blocks=1024, per_query=True
    ) == (16, 64, 5)
    assert _trellis_kv_policy.select_sparse_union_schedule(
        target, head_dim=head_dim, gqa=4, seq_q=256, max_blocks=2048, per_query=True
    ) == (16, 64, 2)
    assert _trellis_kv_policy.select_sparse_union_schedule(
        target, head_dim=head_dim, gqa=8, seq_q=256, max_blocks=2048, per_query=True
    ) == (8, 64, 2)
    assert _trellis_kv_policy.select_sparse_union_schedule(
        target, head_dim=head_dim, gqa=2, seq_q=256, max_blocks=1024, per_query=True
    ) == (32, 64, 5)
    # High-GQA D=256 per-query sparse unlocks non-Split-D BLOCK_M=128 (MASK_WORDS=2) on SM86+.
    d256_gqa8 = _trellis_kv_policy.select_sparse_union_schedule(
        target, head_dim=head_dim, gqa=8, seq_q=256, max_blocks=1024, per_query=True
    )
    if head_dim == 256 and not target.is_cuda_capability(8, 0):
        assert d256_gqa8 == (16, 128, 5)
    else:
        assert d256_gqa8 == (8, 64, 4)

    # 1-D shared sparse routes unlock G_Q=32 / BM=128 on SM86+ (D=128 & D=256) for seq_q >= 128.
    shared_sched = _trellis_kv_policy.select_sparse_union_schedule(
        target, head_dim=head_dim, gqa=4, seq_q=256, max_blocks=1024, per_query=False
    )
    if not target.is_cuda_capability(8, 0):
        assert shared_sched == (32, 128, 1)
    else:
        assert shared_sched == (16, 64, 1)


def test_trellis_kv_amd_target_support() -> None:
    for arch in ("gfx1200", "gfx1201"):
        assert _trellis_kv_amd_policy.supports_target(AcceleratorTarget("hip", arch))
    for target in (
        AcceleratorTarget("hip", "gfx1100"),
        AcceleratorTarget("hip", "gfx942"),
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("cpu", "cpu"),
    ):
        assert not _trellis_kv_amd_policy.supports_target(target)


@pytest.mark.parametrize(
    "target",
    [AcceleratorTarget("hip", "gfx1200"), AcceleratorTarget("hip", "gfx1201")],
)
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("m_real", [1, 8, 16, 17, 64, 65, 128, 256])
def test_trellis_kv_amd_decode_schedule_reduce_and_split_k_invariants(
    target: AcceleratorTarget,
    head_dim: int,
    m_real: int,
) -> None:
    sched = _trellis_kv_amd_policy.select_decode_schedule(target, head_dim=head_dim, m_real=m_real)
    assert sched.block_m >= 16
    assert (sched.block_m & (sched.block_m - 1)) == 0
    assert sched.target_ctas_per_wgp >= 1
    if m_real <= 16:
        assert sched.mode == 0
        assert sched.block_m == 16
        assert sched.num_warps == head_dim // 128
        assert sched.tile_tokens == 32
    else:
        assert sched.mode == 1
        assert sched.block_m in (64, 128, 256)
        assert sched.tile_tokens == 64

    if head_dim == 256:
        assert (
            sched.tail_block_m,
            sched.tail_block_n,
            sched.tail_num_warps,
            sched.tail_num_stages,
        ) == (16, 16, 4, 1)
    elif m_real <= 128:
        assert (
            sched.tail_block_m,
            sched.tail_block_n,
            sched.tail_num_warps,
            sched.tail_num_stages,
        ) == (16, 32, 8, 1)
    else:
        assert (
            sched.tail_block_m,
            sched.tail_block_n,
            sched.tail_num_warps,
            sched.tail_num_stages,
        ) == (32, 32, 4, 1)

    if m_real <= 16:
        mtp_sched = _trellis_kv_amd_policy.select_decode_schedule(
            target, head_dim=head_dim, m_real=m_real, tail_m_real=64
        )
        assert mtp_sched.mode == 0
        assert mtp_sched.tail_block_m == 16
        prefill_tail_sched = _trellis_kv_amd_policy.select_decode_schedule(
            target, head_dim=head_dim, m_real=m_real, tail_m_real=256
        )
        assert prefill_tail_sched.tail_block_m == (16 if head_dim == 256 else 32)

    num_wgps = 32
    for base_ctas, total_tiles in ((2, 1024), (3, 2048), (4, 256), (8, 32), (512, 256)):
        sk = _trellis_kv_amd_policy.select_split_k(
            base_ctas=base_ctas,
            total_tiles=total_tiles,
            num_wgps=num_wgps,
            bytes_per_split=base_ctas * min(m_real, sched.block_m) * head_dim * 4,
            schedule=sched,
        )
        assert 1 <= sk <= min(total_tiles, sched.max_splits)
        if base_ctas >= num_wgps * sched.target_ctas_per_wgp:
            assert sk == 1
        else:
            tiles_per_split = (total_tiles + sk - 1) // sk
            assert (sk - 1) * tiles_per_split < total_tiles

    assert (
        _trellis_kv_amd_policy.select_split_k(
            base_ctas=2,
            total_tiles=1024,
            num_wgps=num_wgps,
            bytes_per_split=32 * 1024 * 1024,
            schedule=sched,
        )
        <= 2
    )
    assert (
        _trellis_kv_amd_policy.select_split_k(
            base_ctas=4,
            total_tiles=1,
            num_wgps=num_wgps,
            bytes_per_split=4096,
            schedule=sched,
        )
        == 1
    )

    if m_real <= 16:
        # Unified MODE 0 (32 tok/tile): K=256 blocks (1024 tokens -> 32 tiles) fills 1 CTA/CU
        # (sk=32) and K=512 blocks (2048 tokens -> 64 tiles) fills 2 CTAs/CU (sk=64) for both D.
        k256_tiles = 1024 // sched.tile_tokens
        k512_tiles = 2048 // sched.tile_tokens
        sk_k256 = _trellis_kv_amd_policy.select_split_k(
            base_ctas=2,
            total_tiles=k256_tiles,
            num_wgps=num_wgps,
            bytes_per_split=2 * min(m_real, sched.block_m) * head_dim * 4,
            schedule=sched,
        )
        sk_k512 = _trellis_kv_amd_policy.select_split_k(
            base_ctas=2,
            total_tiles=k512_tiles,
            num_wgps=num_wgps,
            bytes_per_split=2 * min(m_real, sched.block_m) * head_dim * 4,
            schedule=sched,
        )
        assert sk_k256 == 32
        assert sk_k512 == 64
