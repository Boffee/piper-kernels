"""Tests for the Trellis v4 (V=2, L=18) FP16x2 Gluon persistent Viterbi forward."""

import subprocess
import sys

import pytest
import torch

from piper_kernels._triton.targets import device_multiprocessor_count
from piper_kernels.weights.trellis import TrellisLayout
from piper_kernels.weights.trellis._encoder._nvidia.backend import (
    BACKPOINTER_BUDGET_BYTES,
    FP16_SCALE,
    SHARED_NEED,
    estimate_viterbi_bucket_work,
    run_viterbi,
    run_viterbi_tail_biting,
    select_viterbi_schedule,
    supports_viterbi_properties,
    viterbi_geometry,
)
from piper_kernels.weights.trellis._encoder.dispatch import supports_encoder_device
from piper_kernels.weights.trellis._reference import compute_code_numerator_pairs

_nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="the persistent forward requires an NVIDIA GPU",
)

_SPECS: dict[str, tuple[int, int]] = {
    "k2": (2, 16),
    "k3": (3, 16),
    "k4": (4, 16),
    "k5": (5, 16),
    "k6": (6, 16),
    "k7": (7, 16),
    "k8": (8, 16),
    "k9": (9, 16),
    "k10": (10, 16),
    "k11": (11, 16),
    "k12": (12, 16),
    "bs256_k2": (TrellisLayout(256, 256).step_bits, TrellisLayout(256, 256).num_steps),
    "bs256_k3": (TrellisLayout(256, 384).step_bits, TrellisLayout(256, 384).num_steps),
    "bs256_k5": (TrellisLayout(256, 640).step_bits, TrellisLayout(256, 640).num_steps),
    "bs256_k7": (TrellisLayout(256, 896).step_bits, TrellisLayout(256, 896).num_steps),
    "bs256_k9": (TrellisLayout(256, 1152).step_bits, TrellisLayout(256, 1152).num_steps),
    "bs256_k11": (TrellisLayout(256, 1408).step_bits, TrellisLayout(256, 1408).num_steps),
    "bs128_k5": (TrellisLayout(128, 320).step_bits, TrellisLayout(128, 320).num_steps),
    "bs128_k9": (TrellisLayout(128, 576).step_bits, TrellisLayout(128, 576).num_steps),
}
_BATCH = 29


def _pytorch_viterbi_v2_fp16(
    state_bits: int,
    step_bits: int,
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    overlap: torch.Tensor | None,
    *,
    cost_only: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch FP16 V=2 chained-FMA Viterbi oracle matching Trellis v4 Fix8+Rnd."""
    n, length, _ = w_norm_h.shape
    device = w_norm_h.device
    n0, n1 = compute_code_numerator_pairs(torch.arange(1 << state_bits, device=device))
    mb = (scale_codes.to(torch.int32) & 63)[:, None]
    q0 = (((n0[None, :] * mb + 128) >> 8).float() * FP16_SCALE).to(torch.float16)
    q1 = (((n1[None, :] * mb + 128) >> 8).float() * FP16_SCALE).to(torch.float16)
    out_bits = state_bits - step_bits
    if overlap is None:
        costs = torch.zeros((n, 1 << out_bits), dtype=torch.float16, device=device)
    else:
        costs = torch.full((n, 1 << out_bits), float("inf"), dtype=torch.float16, device=device)
        costs.scatter_(1, overlap[:, None], 0.0)
    states = torch.arange(1 << state_bits, device=device).view(1 << step_bits, 1 << out_bits)
    prev_idx = states >> step_bits
    backpointers: list[torch.Tensor] = []
    for t in range(length):
        d0 = w_norm_h[:, t : t + 1, 0:1] - q0[:, states]
        d1 = w_norm_h[:, t : t + 1, 1:2] - q1[:, states]
        cand = torch.addcmul(torch.addcmul(costs[:, prev_idx], d0, d0), d1, d1)
        costs, arg = cand.min(dim=1)
        backpointers.append(arg.to(torch.int16))
    if cost_only:
        return costs.amin(dim=1)
    j = costs.argmin(dim=1) if overlap is None else overlap.clone()
    walk = torch.empty((n, length), dtype=torch.int32, device=device)
    for t in range(length - 1, -1, -1):
        a = backpointers[t].gather(1, j[:, None]).squeeze(1).long()
        state = (a << out_bits) | j
        walk[:, t] = state.to(torch.int32)
        j = state >> step_bits
    return walk


def _walk_fp16_fma_cost(
    w_norm_h: torch.Tensor,
    q0: torch.Tensor,
    q1: torch.Tensor,
) -> torch.Tensor:
    """Evaluate exact chained-FMA FP16 path cost for decoded walk values."""
    cost = torch.zeros(w_norm_h.shape[0], dtype=torch.float16, device=w_norm_h.device)
    for t in range(w_norm_h.shape[1]):
        d0 = w_norm_h[:, t, 0] - q0[:, t]
        d1 = w_norm_h[:, t, 1] - q1[:, t]
        cost = torch.addcmul(torch.addcmul(cost, d0, d0), d1, d1)
    return cost


def _make_inputs(length: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(_BATCH, length, 2, generator=gen, device="cuda") * 2.5
    w_norm_h = (w.clamp(-256.0, 256.0) * FP16_SCALE).to(torch.float16)
    mb_choices = torch.tensor([12, 24, 40, 63], dtype=torch.uint8, device="cuda")
    scale_codes = mb_choices[torch.arange(_BATCH, device="cuda") % 4]
    return w_norm_h, scale_codes


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("name", list(_SPECS))
def test_viterbi_coarse_cost_only_matches_oracle(name: str) -> None:
    if not supports_encoder_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    step_bits, length = _SPECS[name]
    state_bits = 10 if step_bits <= 9 else 12
    w_norm_h, scale_codes = _make_inputs(length, seed=100 + list(_SPECS).index(name))
    got = run_viterbi(state_bits, step_bits, w_norm_h, scale_codes, cost_only=True)
    expected = _pytorch_viterbi_v2_fp16(
        state_bits, step_bits, w_norm_h, scale_codes, None, cost_only=True
    )
    assert torch.equal(got, expected)


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize(
    "step_bits",
    [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    ids=[
        "k2_bfly",
        "k3_bfly",
        "k4_bfly",
        "k5_bfly_p4",
        "k6_bfly",
        "k7_bfly",
        "k8_smem",
        "k9_2lvl",
        "k10_2lvl",
        "k11_2lvl",
        "k12_2lvl",
    ],
)
def test_viterbi_large_batch_matches_small_batch(step_bits: int) -> None:
    """Exercise wide-CTA (PAIRS=4/8/16), SMEM butterfly, and 2-level SMEM regimes bit-exactly."""
    if not supports_encoder_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    gen = torch.Generator(device="cuda").manual_seed(999 + step_bits)
    # Large enough to hit max_pairs (P=2 k=2..3, P=4 k=4..5, P=8 k=6..8, P=16 k=9..12) on SM120.
    large_n = 16384
    length = 5 if step_bits <= 4 else 2
    w_base = (torch.randn(16, length, 2, generator=gen, device="cuda") * 2.5 * FP16_SCALE).to(
        torch.float16
    )
    mb_base = torch.tensor([12, 24, 40, 63], dtype=torch.uint8, device="cuda").repeat(4)
    cap = 1 << (18 - step_bits)
    ov_base = torch.randint(0, cap, (16,), generator=gen, device="cuda")
    ov_base[0] = cap - 1
    ov_base[1] = cap // 2
    w_big = w_base.repeat(large_n // 16, 1, 1).contiguous()
    mb_big = mb_base.repeat(large_n // 16).contiguous()
    ov_big = ov_base.repeat(large_n // 16).contiguous()

    _, pairs_big, _ = select_viterbi_schedule(
        18, step_bits, large_n, device_multiprocessor_count(w_big.device), cost_only=False
    )
    assert pairs_big == viterbi_geometry(18, step_bits)[1]

    expected_cost = _pytorch_viterbi_v2_fp16(18, step_bits, w_base, mb_base, None, cost_only=True)
    got_cost = run_viterbi(18, step_bits, w_big, mb_big, cost_only=True)
    ref_cost = run_viterbi(18, step_bits, w_base, mb_base, cost_only=True)
    assert torch.equal(ref_cost, expected_cost)
    assert torch.equal(got_cost, ref_cost.repeat(large_n // 16))

    # Exercise unconstrained, constrained (t=0 +inf unreachable states), and warmup paths.
    got_free = run_viterbi(18, step_bits, w_big, mb_big, cost_only=False)
    ref_free = run_viterbi(18, step_bits, w_base, mb_base, cost_only=False)
    assert torch.equal(got_free, ref_free.repeat(large_n // 16, 1))

    got_ov = run_viterbi(18, step_bits, w_big, mb_big, ov_big, cost_only=False)
    ref_ov = _pytorch_viterbi_v2_fp16(18, step_bits, w_base, mb_base, ov_base, cost_only=False)
    assert torch.equal(got_ov, ref_ov.repeat(large_n // 16, 1))

    got_warm = run_viterbi(18, step_bits, w_big, mb_big, cost_only=False, write_bp_from=1)
    assert torch.equal(got_warm, ref_free[:, 1:].repeat(large_n // 16, 1))


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("constrained", [False, True], ids=["free", "overlap"])
@pytest.mark.parametrize("name", list(_SPECS))
def test_viterbi_l18_walks_match_oracle(name: str, constrained: bool) -> None:
    if not supports_encoder_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    step_bits, length = _SPECS[name]
    seed = 200 + 2 * list(_SPECS).index(name) + int(constrained)
    w_norm_h, scale_codes = _make_inputs(length, seed)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    overlap = (
        torch.randint(0, 1 << (18 - step_bits), (_BATCH,), generator=gen, device="cuda")
        if constrained
        else None
    )

    got = run_viterbi(18, step_bits, w_norm_h, scale_codes, overlap, cost_only=False)
    expected = _pytorch_viterbi_v2_fp16(
        18, step_bits, w_norm_h, scale_codes, overlap, cost_only=False
    )

    n0, n1 = compute_code_numerator_pairs(torch.arange(1 << 18, device="cuda"))
    mb = (scale_codes.to(torch.int32) & 63)[:, None]
    q0_got = (((n0[got] * mb + 128) >> 8).float() * FP16_SCALE).to(torch.float16)
    q1_got = (((n1[got] * mb + 128) >> 8).float() * FP16_SCALE).to(torch.float16)
    q0_exp = (((n0[expected] * mb + 128) >> 8).float() * FP16_SCALE).to(torch.float16)
    q1_exp = (((n1[expected] * mb + 128) >> 8).float() * FP16_SCALE).to(torch.float16)

    # Walk achieves bit-exact optimal chained-FMA FP16 cost across all rows.
    assert torch.equal(
        _walk_fp16_fma_cost(w_norm_h, q0_got, q1_got),
        _walk_fp16_fma_cost(w_norm_h, q0_exp, q1_exp),
    )

    err_got = (
        (w_norm_h[:, :, 0].float() - q0_got.float()).square()
        + (w_norm_h[:, :, 1].float() - q1_got.float()).square()
    ).sum(-1)
    err_exp = (
        (w_norm_h[:, :, 0].float() - q0_exp.float()).square()
        + (w_norm_h[:, :, 1].float() - q1_exp.float()).square()
    ).sum(-1)
    max_rel = ((err_got - err_exp).abs() / err_exp.clamp(min=1e-6)).max().item()
    assert max_rel < 5e-3
    for t in range(1, length):
        assert torch.equal(got[:, t] >> step_bits, got[:, t - 1] & ((1 << (18 - step_bits)) - 1))

    if constrained:
        assert overlap is not None
        assert torch.equal(got[:, 0] >> step_bits, overlap.to(torch.int32))
        assert torch.equal(got[:, -1] & ((1 << (18 - step_bits)) - 1), overlap.to(torch.int32))
    else:
        half = length // 2
        partial = run_viterbi(
            18, step_bits, w_norm_h, scale_codes, None, cost_only=False, write_bp_from=half
        )
        assert partial.shape == (_BATCH, length - half)
        assert torch.equal(partial, got[:, half:])


def test_persistent_forward_scope() -> None:
    assert not supports_encoder_device(torch.device("cpu"))
    assert supports_viterbi_properties((12, 0), SHARED_NEED)
    assert supports_viterbi_properties((8, 0), 163 * 1024)
    assert not supports_viterbi_properties((7, 5), 163 * 1024)
    assert not supports_viterbi_properties((8, 6), SHARED_NEED - 1)


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("step_bits", [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
def test_viterbi_schedule_tiers_match_oracle_bit_exact(step_bits: int) -> None:
    """Small (P=1), medium (P=2), and standard (P=4) schedules match the oracle bit-exactly."""
    if not supports_encoder_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    gen = torch.Generator(device="cuda").manual_seed(400 + step_bits)
    base_n = 63
    length = 5 if step_bits <= 4 else 3
    w_base = (torch.randn(base_n, length, 2, generator=gen, device="cuda") * 2.5 * FP16_SCALE).to(
        torch.float16
    )
    # Cover every valid m_b in 1..63 to exercise sparse + multi-CTA bucket scatter.
    mb_base = torch.arange(1, base_n + 1, device="cuda", dtype=torch.uint8)
    cap = 1 << (18 - step_bits)
    ov_base = torch.randint(0, cap, (base_n,), generator=gen, device="cuda")
    ov_base[0] = cap - 1

    expected = _pytorch_viterbi_v2_fp16(18, step_bits, w_base, mb_base, ov_base, cost_only=False)
    # Exercise real select_viterbi_schedule tiers: P=1 (63 rows), P=2 (441), P=4 / >1024 hist,
    # and the newly unlocked P=8 tier whenever max_pairs >= 8.
    reps_list = [1, 7, 18]
    if viterbi_geometry(18, step_bits)[1] >= 8:
        num_sms = device_multiprocessor_count(torch.device("cuda"))
        p8_reps = next(
            (
                r
                for r in range(1, 200)
                if select_viterbi_schedule(18, step_bits, base_n * r, num_sms)[1] == 8
            ),
            None,
        )
        assert p8_reps is not None
        if p8_reps not in reps_list:
            reps_list.append(p8_reps)
    for reps in reps_list:
        w_rep = w_base.repeat(reps, 1, 1).contiguous()
        mb_rep = mb_base.repeat(reps).contiguous()
        ov_rep = ov_base.repeat(reps).contiguous()
        got = run_viterbi(18, step_bits, w_rep, mb_rep, ov_rep, cost_only=False)
        assert torch.equal(got, expected.repeat(reps, 1))


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize(
    "step_bits", [2, 3, 5, 7, 10], ids=["k2_bfly", "k3_bfly", "k5_bfly", "k7_smem", "k10_smem"]
)
def test_viterbi_multibatch_and_large_hist_match_single_batch(step_bits: int) -> None:
    """Exercise multi-CTA histogram (N>1024) and multi-batch (c0>0) direct row traceback."""
    if not supports_encoder_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    gen = torch.Generator(device="cuda").manual_seed(700 + step_bits)
    n_rows = 1100
    length = 11 if step_bits <= 3 else 12
    w_norm_h = (torch.randn(n_rows, length, 2, generator=gen, device="cuda") * 2.0 * FP16_SCALE).to(
        torch.float16
    )
    scale_codes = torch.randint(1, 64, (n_rows,), generator=gen, device="cuda", dtype=torch.uint8)
    overlap = torch.randint(0, 1 << (18 - step_bits), (n_rows,), generator=gen, device="cuda")

    for ov in (None, overlap):
        ref_single = run_viterbi(18, step_bits, w_norm_h, scale_codes, ov)
        got_multi = run_viterbi(
            18, step_bits, w_norm_h, scale_codes, ov, max_backpointer_bytes=1 << 16
        )
        assert torch.equal(got_multi, ref_single)


@pytest.mark.gpu
@_nvidia
def test_viterbi_geometry_and_explicit_backpointer_cap_bound_vram() -> None:
    """Per-CTA backpointers stay <= 8 MiB across rates, and explicit caps strictly bind VRAM."""
    if not supports_encoder_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")

    # Every rate keeps per-CTA backpointer storage <= 8 MiB on block_size=256 (T=128).
    for step_bits in range(2, 13):
        _, max_pairs = viterbi_geometry(18, step_bits)
        bp_bytes = 1 if step_bits <= 4 else (2 if step_bits <= 8 else 4)
        cap = 1 << (18 - step_bits)
        bp_width = (cap >> 1) if step_bits == 2 else cap
        assert max_pairs * 128 * bp_width * bp_bytes <= 8 << 20

    # Verify explicit small max_backpointer_bytes strictly caps allocated backpointer VRAM
    # below a full GPU wave while producing bit-exact walks vs default batching.
    gen = torch.Generator(device="cuda").manual_seed(777)
    w_norm_h = (torch.randn(1024, 128, 2, generator=gen, device="cuda") * 2.0 * FP16_SCALE).to(
        torch.float16
    )
    scale_codes = torch.randint(1, 64, (1024,), generator=gen, device="cuda", dtype=torch.uint8)
    _ = run_viterbi(18, 4, w_norm_h[:32], scale_codes[:32])

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    got_capped = run_viterbi(18, 4, w_norm_h, scale_codes, max_backpointer_bytes=32 << 20)
    torch.cuda.synchronize()
    peak_capped = torch.cuda.max_memory_allocated() - base
    assert got_capped.dtype is torch.int32
    assert peak_capped < 128 * 1024 * 1024

    ref_default = run_viterbi(18, 4, w_norm_h, scale_codes)
    assert torch.equal(got_capped, ref_default)

    # Zero trace steps (write_bp_from == length) returns empty int32 walks; out-of-range raises.
    empty_walk = run_viterbi(18, 4, w_norm_h[:8], scale_codes[:8], write_bp_from=128)
    assert (empty_walk.shape, empty_walk.dtype) == ((8, 0), torch.int32)
    with pytest.raises(ValueError, match="write_bp_from"):
        run_viterbi(18, 4, w_norm_h[:8], scale_codes[:8], write_bp_from=129)


def test_select_viterbi_schedule_wave_cost_tiers() -> None:
    """Wave-cost scheduler hits P=1..16 tiers without skipping P=8 and reaches max_pairs."""
    assert select_viterbi_schedule(18, 10, 300, 170)[1] == 1
    assert select_viterbi_schedule(18, 10, 500, 170)[1] == 2
    assert select_viterbi_schedule(18, 10, 1000, 170)[1] == 4
    assert select_viterbi_schedule(18, 10, 1536, 170)[1] == 8
    assert select_viterbi_schedule(18, 10, 4096, 170)[1] == 16
    # Small batches never estimate > num_rows CTAs, and num_sms=0 does not divide by zero.
    assert select_viterbi_schedule(18, 10, 18, 20)[1] == 1
    assert select_viterbi_schedule(18, 10, 0, 0)[1] == 1
    for num_sms in (48, 84, 128, 170):
        for step_bits in range(2, 13):
            assert (
                select_viterbi_schedule(18, step_bits, 16384, num_sms)[1]
                == viterbi_geometry(18, step_bits)[1]
            )


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize(
    ("step_bits", "span", "length"), [(2, 18, 64), (4, 12, 64), (5, 10, 64), (4, 4, 8)]
)
def test_run_viterbi_tail_biting_matches_two_pass_bit_exact(
    step_bits: int, span: int, length: int
) -> None:
    """Shared-bucket exact run_viterbi_tail_biting (k < 6) matches two-pass roll bit-exactly."""
    if not supports_encoder_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    w_norm_h, scale_codes = _make_inputs(length, seed=850 + step_bits + length)
    half = length // 2
    ov_w_h = w_norm_h.roll(half, 1)[:, half - span : half + span, :].contiguous()
    ov_states = run_viterbi(18, step_bits, ov_w_h, scale_codes, cost_only=False, write_bp_from=span)
    overlap = (ov_states[:, 0] >> step_bits).contiguous()
    expected = run_viterbi(18, step_bits, w_norm_h, scale_codes, overlap, cost_only=False)

    got = run_viterbi_tail_biting(18, step_bits, w_norm_h, scale_codes, span)
    assert torch.equal(got, expected)
    got_multi = run_viterbi_tail_biting(
        18, step_bits, w_norm_h, scale_codes, span, max_backpointer_bytes=1 << 16
    )
    assert torch.equal(got_multi, expected)

    empty = run_viterbi_tail_biting(18, step_bits, w_norm_h[:0], scale_codes[:0], span)
    assert (empty.shape, empty.dtype) == ((0, length), torch.int32)
    for bad_span in (0, half + 1):
        with pytest.raises(ValueError, match="overlap_span"):
            run_viterbi_tail_biting(18, step_bits, w_norm_h[:4], scale_codes[:4], bad_span)
    with pytest.raises(ValueError, match="length >= 2"):
        run_viterbi_tail_biting(18, step_bits, w_norm_h[:4, :1], scale_codes[:4], 1)


def _assert_valid_tail_biting_states(states: torch.Tensor, step_bits: int) -> None:
    mask = (1 << (18 - step_bits)) - 1
    assert (states >= 0).all()
    assert (states < (1 << 18)).all()
    assert torch.equal(states[:, :-1] & mask, states[:, 1:] >> step_bits)
    assert torch.equal(states[:, 0] >> step_bits, states[:, -1] & mask)


def _sqnr_db_for_states(
    w_norm_h: torch.Tensor, scale_codes: torch.Tensor, states: torch.Tensor
) -> float:
    n0, n1 = compute_code_numerator_pairs(states.to(torch.int64))
    mb = (scale_codes.to(torch.int64) & 63)[:, None]
    q0 = (((n0 * mb + 128) >> 8).to(torch.float32) * FP16_SCALE).double()
    q1 = (((n1 * mb + 128) >> 8).to(torch.float32) * FP16_SCALE).double()
    w = w_norm_h.double()
    noise = (w[:, :, 0] - q0).square().sum() + (w[:, :, 1] - q1).square().sum()
    return float(10.0 * torch.log10(w.square().sum() / noise))


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("step_bits", [6, 7, 8, 9, 10, 11, 12])
def test_run_viterbi_tail_biting_csr_validity_determinism_and_quality(step_bits: int) -> None:
    """High-rate CSR tail-biting Viterbi (k >= 6) is valid, deterministic, and near-exact."""
    if not supports_encoder_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    span = max(6, min(18, (48 + step_bits - 1) // step_bits))
    gen = torch.Generator(device="cuda").manual_seed(900 + step_bits)
    scale_codes = torch.tensor(
        [12, 24, 40, 63] * (_BATCH // 4 + 1), dtype=torch.uint8, device="cuda"
    )[:_BATCH].contiguous()
    # Match each row's input std to its codebook std (~148 * m_b / 256), as Stage 1 does.
    row_std = (scale_codes.float() * (148.0 / 256.0) * FP16_SCALE)[:, None, None]
    w_norm_h = (
        (torch.randn(_BATCH, 64, 2, generator=gen, device="cuda") * row_std)
        .to(torch.float16)
        .contiguous()
    )

    got = run_viterbi_tail_biting(18, step_bits, w_norm_h, scale_codes, span)
    _assert_valid_tail_biting_states(got, step_bits)

    # Deterministic across persistent grid capping and single-row isolation.
    got_capped = run_viterbi_tail_biting(
        18, step_bits, w_norm_h, scale_codes, span, max_backpointer_bytes=1 << 16
    )
    assert torch.equal(got_capped, got)
    got_row0 = run_viterbi_tail_biting(18, step_bits, w_norm_h[:1], scale_codes[:1], span)
    assert torch.equal(got_row0, got[:1])

    # Confirm the CSR fast path actually ran (not a silent fallback to exact) and stays near-exact.
    ov_w_h = w_norm_h.roll(32, 1)[:, 32 - span : 32 + span, :].contiguous()
    ov_states = run_viterbi(18, step_bits, ov_w_h, scale_codes, cost_only=False, write_bp_from=span)
    exact = run_viterbi(18, step_bits, w_norm_h, scale_codes, (ov_states[:, 0] >> step_bits))
    assert not torch.equal(got, exact)
    assert _sqnr_db_for_states(w_norm_h, scale_codes, got) >= (
        _sqnr_db_for_states(w_norm_h, scale_codes, exact) - 0.15
    )

    # Adversarial extreme inputs (zeros, +256, -256, alternating, all m_b=0..63), including
    # length=64 (past the high-radius diagonal extinction horizon) and short/odd boundaries.
    mb_all = torch.arange(0, 64, dtype=torch.uint8, device="cuda")
    for length, short_span in ((2, 1), (3, 1), (8, 4), (64, span)):
        w_zero = torch.zeros(64, length, 2, dtype=torch.float16, device="cuda")
        w_hi = torch.full((64, length, 2), 256.0 * FP16_SCALE, dtype=torch.float16, device="cuda")
        w_alt = w_hi.clone()
        w_alt[:, 1::2, :] = -256.0 * FP16_SCALE
        w_adv = torch.cat((w_zero, w_hi, -w_hi, w_alt), dim=0).contiguous()
        st_adv = run_viterbi_tail_biting(18, step_bits, w_adv, mb_all.repeat(4), short_span)
        _assert_valid_tail_biting_states(st_adv, step_bits)
        if length == 64:
            # Verify sustained high-radius diagonal inputs never go extinct / collapse to state 0.
            n0_hi, n1_hi = compute_code_numerator_pairs(st_adv[64 + 16 : 128].to(torch.int64))
            assert float(n0_hi.float().mean().item()) > 150.0
            assert float(n1_hi.float().mean().item()) > 150.0

    # Non-4-byte-aligned FP16 view exercises the alignment clone in _as_aligned_u32.
    unaligned_buf = torch.empty(1 + w_norm_h[:4].numel(), dtype=torch.float16, device="cuda")
    unaligned_buf[1:].copy_(w_norm_h[:4].reshape(-1))
    w_unaligned = unaligned_buf[1:].view(4, 64, 2)
    assert w_unaligned.data_ptr() % 4 != 0
    assert torch.equal(
        run_viterbi_tail_biting(18, step_bits, w_unaligned, scale_codes[:4], span), got[:4]
    )

    # Partial and full-row FP16 cost overflow (including m_b=0) preserve tail-biting wraps.
    w_ovf = torch.full((5, 64, 2), 300.0, dtype=torch.float16, device="cuda")
    w_ovf[:4, 0] = 184.0
    w_ovf[:4, 1:span] = w_norm_h[:4, 1:span]
    w_ovf[:4, -span:] = w_norm_h[:4, -span:]
    mb_ovf = torch.tensor([63, 63, 63, 0, 63], dtype=torch.uint8, device="cuda")
    st_ovf = run_viterbi_tail_biting(18, step_bits, w_ovf, mb_ovf, span)
    _assert_valid_tail_biting_states(st_ovf, step_bits)

    empty = run_viterbi_tail_biting(18, step_bits, w_norm_h[:0], scale_codes[:0], span)
    assert (empty.shape, empty.dtype) == ((0, 64), torch.int32)


@pytest.mark.gpu
@_nvidia
def test_run_viterbi_tail_biting_csr_cold_inference_mode_then_normal() -> None:
    """Building cached CSR tables inside inference_mode still allows normal-mode reuse."""
    if not supports_encoder_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    snippet = (
        "import torch\n"
        "from piper_kernels.weights.trellis._encoder._nvidia.backend import "
        "run_viterbi_tail_biting\n"
        "w = torch.randn(4, 16, 2, device='cuda', dtype=torch.float16)\n"
        "sc = torch.full((4,), 32, device='cuda', dtype=torch.uint8)\n"
        "with torch.inference_mode():\n"
        "    a = run_viterbi_tail_biting(18, 10, w, sc, 6)\n"
        "b = run_viterbi_tail_biting(18, 10, w, sc, 6)\n"
        "assert torch.equal(a, b)\n"
    )
    subprocess.run([sys.executable, "-c", snippet], check=True)


def test_viterbi_csr_bucket_work_bounds() -> None:
    """CSR work estimates reflect SM-equivalent CTAs, stay in budget, and fall back."""
    assert estimate_viterbi_bucket_work(18, 6, 0, 128, 170) == (0, 0)
    expected_sm_ctas = {6: 1024, 7: 1024, 8: 512, 9: 512, 10: 256, 11: 256, 12: 256}
    for k, want_ctas in expected_sm_ctas.items():
        ctas, bp_bytes = estimate_viterbi_bucket_work(18, k, 2048, 128, 170)
        assert ctas == want_ctas
        assert 0 < bp_bytes <= BACKPOINTER_BUDGET_BYTES
        # num_sms=0 does not divide by zero and still returns a valid positive estimate.
        ctas0, bp0 = estimate_viterbi_bucket_work(18, k, 64, 128, 0)
        assert ctas0 > 0
        assert 0 < bp0 <= BACKPOINTER_BUDGET_BYTES
    # Outside L=18 k in 6..12 falls back to the bucketed estimator without KeyError.
    assert estimate_viterbi_bucket_work(18, 5, 128, 128, 170)[0] < 128
    assert estimate_viterbi_bucket_work(18, 13, 128, 128, 170)[0] > 0
    assert estimate_viterbi_bucket_work(12, 8, 128, 128, 170)[0] > 0
