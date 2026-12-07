"""Host-side specialization policy tests for Piper Attention."""

from dataclasses import fields, replace

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._nvidia import policy as _piper_policy
from piper_kernels.attention._piper._nvidia import triton as _piper_triton
from piper_kernels.attention._trellis_kv._amd import policy as _trellis_kv_amd_policy
from piper_kernels.attention._trellis_kv._nvidia import policy as _trellis_kv_policy

PiperAttentionExecutionPlan = _piper_policy.PiperAttentionExecutionPlan
groups_qk_scales = _piper_policy.groups_qk_scales
select_execution_plan = _piper_policy.select_execution_plan
_prepare_piper_attention = _piper_triton._prepare_piper_attention
default_execution_plan = _piper_triton.default_execution_plan

_SM80 = AcceleratorTarget(backend="cuda", architecture="sm80")
_SM89 = AcceleratorTarget(backend="cuda", architecture="sm89")
_SM120 = AcceleratorTarget(backend="cuda", architecture="sm120")
_SM121 = AcceleratorTarget(backend="cuda", architecture="sm121")


def _select(
    target: AcceleratorTarget,
    *,
    head_dim: int = 128,
    is_causal: bool = False,
    query_length: int = 128,
    key_length: int | None = None,
    quantized_query: bool = False,
) -> PiperAttentionExecutionPlan:
    return select_execution_plan(
        target,
        head_dim=head_dim,
        is_causal=is_causal,
        query_length=query_length,
        key_length=key_length,
        quantized_query=quantized_query,
    )


def test_noncausal_d128_execution_plan_is_sequence_length_invariant() -> None:
    plans = [
        default_execution_plan(
            torch.empty((1, 8, sequence, 128), device="meta"), False, target=_SM120
        )
        for sequence in (1, 8192, 131073)
    ]
    assert all(plan == plans[0] for plan in plans)
    plans[0].validate_kernel()
    assert plans[0].grouped_qk is True
    assert plans[0].optimize_causal_traversal is False


@pytest.mark.parametrize(("batch", "heads"), [(1, 1), (4, 48)])
def test_sm120_causal_d128_descriptors_switch_monotonically_with_query_length(
    batch: int,
    heads: int,
) -> None:
    sequences = (128, 512, 1023, 1024, 4096, 131073)
    plans = [
        default_execution_plan(
            torch.empty((batch, heads, sequence, 128), device="meta"), True, target=_SM120
        )
        for sequence in sequences
    ]
    descriptor_flags = [plan.use_tensor_descriptors for plan in plans]
    assert descriptor_flags[0] is False
    assert descriptor_flags[-1] is True
    assert descriptor_flags == sorted(descriptor_flags)
    # Only descriptor usage changes across the crossover; other launch choices stay consistent.
    for plan in plans:
        assert replace(plan, use_tensor_descriptors=False) == replace(
            plans[0], use_tensor_descriptors=False
        )


@pytest.mark.parametrize("target", [_SM80, _SM89])
@pytest.mark.parametrize("sequence", [1024, 131073])
def test_other_targets_retain_causal_d128_load_schedule(
    target: AcceleratorTarget,
    sequence: int,
) -> None:
    query = torch.empty((1, 16, sequence, 128), device="meta")

    plan = default_execution_plan(query, True, target=target)

    assert plan == _select(target, is_causal=True)
    assert not plan.use_tensor_descriptors


@pytest.mark.parametrize("target", [_SM80, _SM89, _SM120, _SM121])
@pytest.mark.parametrize("query_length", [65, 8193])
def test_d64_descriptors_depend_on_key_traversal_not_query_length(target, query_length):
    key_lengths = (64, 1024, 4095, 4096, 131073)
    plans = [
        default_execution_plan(
            torch.empty((2, 6, query_length, 64), device="meta"),
            False,
            target=target,
            key_length=key_length,
        )
        for key_length in key_lengths
    ]
    for plan in plans:
        plan.validate_kernel()
    descriptor_flags = [plan.use_tensor_descriptors for plan in plans]
    if target.is_sm12x:
        assert descriptor_flags[0] is False
        assert descriptor_flags[-1] is True
        assert descriptor_flags == sorted(descriptor_flags)
        # Same key_length yields the same descriptor decision regardless of query_length.
        other = default_execution_plan(
            torch.empty((2, 6, 128, 64), device="meta"),
            False,
            target=target,
            key_length=key_lengths[-1],
        )
        assert other.use_tensor_descriptors is plans[-1].use_tensor_descriptors
    else:
        assert not any(descriptor_flags)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sequence", [128, 4096, 131073])
def test_d64_self_attention_default_key_length_matches_explicit_metadata(causal, sequence):
    plan = _select(_SM120, head_dim=64, is_causal=causal, query_length=sequence)
    assert plan == _select(
        _SM120, head_dim=64, is_causal=causal, query_length=sequence, key_length=sequence
    )
    plan.validate_kernel()


@pytest.mark.parametrize("target", [_SM80, _SM89, _SM120, _SM121])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("sequence", [64, 65, 8192, 8193])
def test_all_selected_plans_satisfy_capability_and_safety_invariants(
    target: AcceleratorTarget,
    head_dim: int,
    is_causal: bool,
    sequence: int,
) -> None:
    plan = default_execution_plan(
        torch.empty((1, 8, sequence, head_dim), device="meta"), is_causal, target=target
    )
    plan.validate_kernel()
    assert plan.block_m in (64, 128)
    assert plan.num_warps in (2, 4, 8)
    assert 1 <= plan.num_stages <= 4
    assert plan.grouped_qk is groups_qk_scales(target)
    if not is_causal:
        assert not plan.optimize_causal_traversal
    if head_dim == 64:
        assert not plan.split_pv_head_dim
    # SM12x tuning knobs and tensor descriptors never leak to SM8x targets.
    if not target.is_sm12x:
        assert not plan.use_tensor_descriptors
        assert not plan.optimize_causal_traversal
        assert not plan.loop_licm
        assert plan.output_ctas_per_sm == 0
        assert plan.query_group_size == 0
        assert plan.ragged_maxnreg is None
    # SM89 uses the Gluon async-copy kernel; other targets use Triton.
    assert plan.attention_kernel == ("gluon_async_copy" if target == _SM89 else "triton")
    if target.is_sm12x:
        assert plan.optimize_causal_traversal is is_causal
        assert plan.loop_licm is (head_dim == 64 and is_causal and sequence % plan.block_m != 0)
        causal_d64_descriptors = head_dim == 64 and is_causal and plan.use_tensor_descriptors
        assert plan.query_group_size == (8 if causal_d64_descriptors else 0)
        assert plan.ragged_maxnreg == (168 if causal_d64_descriptors else None)


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
def test_sm89_quantized_query_disables_fused_quantization(head_dim: int, is_causal: bool) -> None:
    floating_plan = _select(_SM89, head_dim=head_dim, is_causal=is_causal, quantized_query=False)
    quantized_plan = _select(_SM89, head_dim=head_dim, is_causal=is_causal, quantized_query=True)

    floating_plan.validate_kernel()
    quantized_plan.validate_kernel()
    assert floating_plan.attention_kernel == quantized_plan.attention_kernel == "gluon_async_copy"
    assert not quantized_plan.fuse_query_quantization
    assert quantized_plan.block_m <= floating_plan.block_m


@pytest.mark.parametrize("target", [_SM80, _SM120, _SM121])
@pytest.mark.parametrize("is_causal", [False, True])
def test_quantized_query_leaves_other_targets_unchanged(
    target: AcceleratorTarget, is_causal: bool
) -> None:
    for head_dim in (64, 128):
        assert _select(
            target, head_dim=head_dim, is_causal=is_causal, quantized_query=True
        ) == _select(target, head_dim=head_dim, is_causal=is_causal)


@pytest.mark.parametrize(
    "architecture", ["sm80", "sm86", "sm89", "sm90", "sm100", "sm120", "sm121"]
)
def test_qk_scale_grouping_depends_only_on_target(architecture: str) -> None:
    target = AcceleratorTarget("cuda", architecture)
    for head_dim in (64, 128):
        for is_causal in (False, True):
            for query_length in (1, 1023, 1024, 65537):
                for quantized_query in (False, True):
                    plan = select_execution_plan(
                        target,
                        head_dim=head_dim,
                        is_causal=is_causal,
                        query_length=query_length,
                        quantized_query=quantized_query,
                    )
                    assert plan.grouped_qk is groups_qk_scales(target)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"fuse_query_quantization": True}, "fused query quantization"),
        ({"max_registers": 232}, "register cap"),
    ],
)
def test_gluon_only_choices_require_the_gluon_kernel(
    changes: dict[str, object],
    message: str,
) -> None:
    query = torch.empty((1, 1, 64, 64), device="meta")
    triton_plan = replace(
        _select(_SM89, head_dim=64),
        attention_kernel="triton",
        max_registers=None,
        fuse_query_quantization=False,
    )
    plan = replace(triton_plan, **changes)

    with pytest.raises(ValueError, match=f"{message} requires the Gluon kernel"):
        _prepare_piper_attention(
            query,
            query,
            query,
            0.125,
            False,
            execution_plan=plan,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"num_warps": 8},
        {"grouped_qk": True},
        {"split_pv_head_dim": True},
        {"derive_value_log_bound": False},
        {"query_group_size": 8},
        {"ragged_maxnreg": 168},
    ],
)
def test_gluon_plan_rejects_unsupported_recurrence_choices(
    changes: dict[str, object],
) -> None:
    query = torch.empty((1, 1, 64, 128), device="meta")
    plan = replace(_select(_SM89), **changes)

    with pytest.raises(ValueError, match="Gluon kernel requires"):
        _prepare_piper_attention(
            query,
            query,
            query,
            0.125,
            False,
            execution_plan=plan,
        )


def test_alternate_plan_can_disable_tensor_descriptors() -> None:
    descriptor_plan = _select(_SM120)
    pointer_plan = replace(
        descriptor_plan,
        use_tensor_descriptors=False,
        num_stages=3,
    )

    assert descriptor_plan.use_tensor_descriptors
    assert not pointer_plan.use_tensor_descriptors
    pointer_plan.validate_kernel()


def test_execution_plan_serializes_all_launch_choices() -> None:
    plan = replace(
        _select(_SM120, is_causal=True),
        optimize_causal_traversal=True,
        loop_num_stages=2,
        loop_licm=True,
    )
    serialized = plan.as_dict()
    expected_keys = {field_info.name for field_info in fields(PiperAttentionExecutionPlan)}
    assert set(serialized) == expected_keys
    for key in expected_keys:
        assert serialized[key] == getattr(plan, key)


def test_execution_plan_rejects_optimized_traversal_for_noncausal_invocation() -> None:
    query = torch.empty((1, 1, 64, 64), device="meta")
    plan = replace(
        _select(_SM80, head_dim=64),
        optimize_causal_traversal=True,
    )

    with pytest.raises(ValueError, match="requires causal attention"):
        _prepare_piper_attention(
            query,
            query,
            query,
            0.125,
            False,
            execution_plan=plan,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"block_m": 16},
        {"num_warps": 1},
        {"num_stages": 5},
        {"loop_num_stages": 5},
    ],
)
def test_execution_plan_rejects_invalid_launch_choices(
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match=r"must be|requires"):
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
    assert sched.tile_tokens == 64
    assert sched.target_ctas_per_wgp >= 1
    if m_real <= 16:
        assert sched.mode == 0
        assert sched.block_m == 16
        assert sched.num_warps == 4
    else:
        assert sched.mode == 1
        assert sched.block_m in (64, 128, 256)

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
