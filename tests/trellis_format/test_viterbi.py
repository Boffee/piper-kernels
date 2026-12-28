"""Tests for the Trellis v4 (V=2, L=18) FP16x2 Gluon persistent Viterbi forward."""

from types import ModuleType

import pytest
import torch

from piper_kernels._triton.targets import device_multiprocessor_count
from piper_kernels.weights.trellis import TrellisLayout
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


def _gluon() -> ModuleType:
    from piper_kernels.weights.trellis._nvidia import (  # noqa: PLC0415
        viterbi_forward as _gluon_forward,
    )

    return _gluon_forward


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
    fp16_scale = _gluon().FP16_SCALE
    n, length, _ = w_norm_h.shape
    device = w_norm_h.device
    n0, n1 = compute_code_numerator_pairs(torch.arange(1 << state_bits, device=device))
    mb = (scale_codes.to(torch.int32) & 63)[:, None]
    q0 = (((n0[None, :] * mb + 128) >> 8).float() * fp16_scale).to(torch.float16)
    q1 = (((n1[None, :] * mb + 128) >> 8).float() * fp16_scale).to(torch.float16)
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
    walk = torch.empty((n, length), dtype=torch.int64, device=device)
    for t in range(length - 1, -1, -1):
        a = backpointers[t].gather(1, j[:, None]).squeeze(1).long()
        state = (a << out_bits) | j
        walk[:, t] = state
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
    fp16_scale = _gluon().FP16_SCALE
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(_BATCH, length, 2, generator=gen, device="cuda") * 2.5
    w_norm_h = (w.clamp(-256.0, 256.0) * fp16_scale).to(torch.float16)
    mb_choices = torch.tensor([12, 24, 40, 63], dtype=torch.uint8, device="cuda")
    scale_codes = mb_choices[torch.arange(_BATCH, device="cuda") % 4]
    return w_norm_h, scale_codes


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("name", list(_SPECS))
def test_viterbi_coarse_cost_only_matches_oracle(name: str) -> None:
    gluon = _gluon()
    if not gluon.supports_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    step_bits, length = _SPECS[name]
    state_bits = 10 if step_bits <= 9 else 12
    w_norm_h, scale_codes = _make_inputs(length, seed=100 + list(_SPECS).index(name))
    got = gluon.run_viterbi(state_bits, step_bits, w_norm_h, scale_codes, cost_only=True)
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
        "k5_bfly_p8",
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
    gluon = _gluon()
    if not gluon.supports_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    gen = torch.Generator(device="cuda").manual_seed(999 + step_bits)
    # Large enough to hit max_pairs (P=4 k=2..3, P=8 k=4..8, P=16 k=9..12) on 170-SM SM120.
    large_n = 16384
    length = 5 if step_bits <= 4 else 2
    w_base = (torch.randn(16, length, 2, generator=gen, device="cuda") * 2.5 * gluon.FP16_SCALE).to(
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

    _, pairs_big, _ = gluon._select_schedule(
        18, step_bits, large_n, device_multiprocessor_count(w_big.device), cost_only=False
    )
    assert pairs_big == gluon._geometry(18, step_bits)[1]

    expected_cost = _pytorch_viterbi_v2_fp16(18, step_bits, w_base, mb_base, None, cost_only=True)
    got_cost = gluon.run_viterbi(18, step_bits, w_big, mb_big, cost_only=True)
    ref_cost = gluon.run_viterbi(18, step_bits, w_base, mb_base, cost_only=True)
    assert torch.equal(ref_cost, expected_cost)
    assert torch.equal(got_cost, ref_cost.repeat(large_n // 16))

    # Exercise unconstrained, constrained (t=0 +inf unreachable states), and warmup paths.
    got_free = gluon.run_viterbi(18, step_bits, w_big, mb_big, cost_only=False)
    ref_free = gluon.run_viterbi(18, step_bits, w_base, mb_base, cost_only=False)
    assert torch.equal(got_free, ref_free.repeat(large_n // 16, 1))

    got_ov = gluon.run_viterbi(18, step_bits, w_big, mb_big, ov_big, cost_only=False)
    ref_ov = _pytorch_viterbi_v2_fp16(18, step_bits, w_base, mb_base, ov_base, cost_only=False)
    assert torch.equal(got_ov, ref_ov.repeat(large_n // 16, 1))

    got_warm = gluon.run_viterbi(18, step_bits, w_big, mb_big, cost_only=False, write_bp_from=1)
    assert torch.equal(got_warm, ref_free[:, 1:].repeat(large_n // 16, 1))


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("constrained", [False, True], ids=["free", "overlap"])
@pytest.mark.parametrize("name", list(_SPECS))
def test_viterbi_l18_walks_match_oracle(name: str, constrained: bool) -> None:
    gluon = _gluon()
    if not gluon.supports_device(torch.device("cuda")):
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

    got = gluon.run_viterbi(18, step_bits, w_norm_h, scale_codes, overlap, cost_only=False)
    expected = _pytorch_viterbi_v2_fp16(
        18, step_bits, w_norm_h, scale_codes, overlap, cost_only=False
    )

    n0, n1 = compute_code_numerator_pairs(torch.arange(1 << 18, device="cuda"))
    mb = (scale_codes.to(torch.int32) & 63)[:, None]
    q0_got = (((n0[got] * mb + 128) >> 8).float() * gluon.FP16_SCALE).to(torch.float16)
    q1_got = (((n1[got] * mb + 128) >> 8).float() * gluon.FP16_SCALE).to(torch.float16)
    q0_exp = (((n0[expected] * mb + 128) >> 8).float() * gluon.FP16_SCALE).to(torch.float16)
    q1_exp = (((n1[expected] * mb + 128) >> 8).float() * gluon.FP16_SCALE).to(torch.float16)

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
        assert torch.equal(got[:, 0] >> step_bits, overlap)
        assert torch.equal(got[:, -1] & ((1 << (18 - step_bits)) - 1), overlap)
    else:
        half = length // 2
        partial = gluon.run_viterbi(
            18, step_bits, w_norm_h, scale_codes, None, cost_only=False, write_bp_from=half
        )
        assert partial.shape == (_BATCH, length - half)
        assert torch.equal(partial, got[:, half:])


def test_persistent_forward_scope() -> None:
    gluon = _gluon()
    assert not gluon.supports_device(torch.device("cpu"))
    assert gluon._supports_properties((12, 0), gluon.SHARED_NEED)
    assert gluon._supports_properties((8, 0), 163 * 1024)
    assert not gluon._supports_properties((7, 5), 163 * 1024)
    assert not gluon._supports_properties((8, 6), gluon.SHARED_NEED - 1)


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("step_bits", [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
def test_viterbi_schedule_tiers_match_oracle_bit_exact(step_bits: int) -> None:
    """Small (P=1), medium (P=2), and standard (P=4) schedules match the oracle bit-exactly."""
    gluon = _gluon()
    if not gluon.supports_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    gen = torch.Generator(device="cuda").manual_seed(400 + step_bits)
    base_n = 63
    length = 5 if step_bits <= 4 else 3
    w_base = (
        torch.randn(base_n, length, 2, generator=gen, device="cuda") * 2.5 * gluon.FP16_SCALE
    ).to(torch.float16)
    # Cover every valid m_b in 1..63 to exercise sparse + multi-CTA bucket scatter.
    mb_base = torch.arange(1, base_n + 1, device="cuda", dtype=torch.uint8)
    cap = 1 << (18 - step_bits)
    ov_base = torch.randint(0, cap, (base_n,), generator=gen, device="cuda")
    ov_base[0] = cap - 1

    expected = _pytorch_viterbi_v2_fp16(18, step_bits, w_base, mb_base, ov_base, cost_only=False)
    # Exercise real _select_schedule tiers: P=1 (63 rows), P=2 (441 rows), P=4 / >1024 hist (1134).
    for reps in (1, 7, 18):
        w_rep = w_base.repeat(reps, 1, 1).contiguous()
        mb_rep = mb_base.repeat(reps).contiguous()
        ov_rep = ov_base.repeat(reps).contiguous()
        got = gluon.run_viterbi(18, step_bits, w_rep, mb_rep, ov_rep, cost_only=False)
        assert torch.equal(got, expected.repeat(reps, 1))


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize(
    "step_bits", [2, 3, 5, 7, 10], ids=["k2_bfly", "k3_bfly", "k5_bfly", "k7_smem", "k10_smem"]
)
def test_viterbi_multibatch_and_large_hist_match_single_batch(step_bits: int) -> None:
    """Exercise multi-CTA histogram (N>1024) and multi-batch (c0>0) direct row traceback."""
    gluon = _gluon()
    if not gluon.supports_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    gen = torch.Generator(device="cuda").manual_seed(700 + step_bits)
    n_rows = 1100
    length = 11 if step_bits <= 3 else 12
    w_norm_h = (
        torch.randn(n_rows, length, 2, generator=gen, device="cuda") * 2.0 * gluon.FP16_SCALE
    ).to(torch.float16)
    scale_codes = torch.randint(1, 64, (n_rows,), generator=gen, device="cuda", dtype=torch.uint8)
    overlap = torch.randint(0, 1 << (18 - step_bits), (n_rows,), generator=gen, device="cuda")

    threads, pairs, m_steps = gluon._select_schedule(
        18, step_bits, n_rows, device_multiprocessor_count(w_norm_h.device)
    )
    for ov in (None, overlap):
        ref_single = gluon.run_viterbi(18, step_bits, w_norm_h, scale_codes, ov)
        got_multi = gluon._run_walk(
            w_norm_h,
            scale_codes,
            ov,
            18,
            step_bits,
            threads,
            pairs,
            m_steps,
            0,
            max_backpointer_bytes=1 << 16,
        )
        assert torch.equal(got_multi, ref_single)
