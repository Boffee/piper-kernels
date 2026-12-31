"""Tests for the Trellis v4 (V=2, L=18) FP16x2 Gluon persistent Viterbi forward."""

import pytest
import torch

from piper_kernels._triton.targets import device_multiprocessor_count
from piper_kernels.weights.trellis import TrellisLayout
from piper_kernels.weights.trellis._encoder._nvidia.backend import (
    FP16_SCALE,
    SHARED_NEED,
    run_viterbi_tail_biting,
    select_viterbi_schedule,
    supports_viterbi_properties,
    viterbi_geometry,
)
from piper_kernels.weights.trellis._encoder.dispatch import (
    run_viterbi,
    supports_encoder_device,
)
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
    ("step_bits", "span", "length"), [(2, 18, 64), (6, 8, 64), (10, 6, 64), (6, 4, 8)]
)
def test_run_viterbi_tail_biting_matches_two_pass_bit_exact(
    step_bits: int, span: int, length: int
) -> None:
    """Shared-bucket run_viterbi_tail_biting matches two-pass roll + run_viterbi bit-exactly."""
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
