"""Tests for the Trellis v4 (V=2, L=18) FP16x2 Gluon persistent Viterbi forward."""

from types import ModuleType

import pytest
import torch

from piper_kernels.weights.trellis import TrellisLayout
from piper_kernels.weights.trellis._reference import compute_code_numerator_pairs

_nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="the persistent forward requires an NVIDIA GPU",
)

_VR45 = TrellisLayout(256, 576).compute_step_widths()
_VR89 = TrellisLayout(256, 1120).compute_step_widths()
_WIDTHS = {
    "k4": (4,) * 16,
    "k6": (6,) * 16,
    "k8": (8,) * 16,
    "k10": (10,) * 16,
    "k12": (12,) * 16,
    "vr45": _VR45,
    "b544": TrellisLayout(256, 544).compute_step_widths(),
    "b736": TrellisLayout(256, 736).compute_step_widths(),
    "vr67": TrellisLayout(256, 896).compute_step_widths(),
    "vr89": _VR89,
    "vr1112": TrellisLayout(256, 1408).compute_step_widths(),
    "vr45_224": TrellisLayout(224, 544).compute_step_widths(),
    "vr89_224": TrellisLayout(224, 992).compute_step_widths(),
}
_BATCH = 29


def _gluon() -> ModuleType:
    from piper_kernels.weights.trellis._nvidia import (  # noqa: PLC0415
        gluon_forward as _gluon_forward,
    )

    return _gluon_forward


def _pytorch_viterbi_v2_fp16(
    state_bits: int,
    widths: tuple[int, ...],
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    overlap: torch.Tensor | None,
    *,
    cost_only: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch FP16 V=2 Viterbi oracle matching Trellis v4 Fix8+Rnd arithmetic."""
    fp16_scale = _gluon().FP16_SCALE
    n, length, _ = w_norm_h.shape
    device = w_norm_h.device
    n0, n1 = compute_code_numerator_pairs(torch.arange(1 << state_bits, device=device))
    mb = (scale_codes.to(torch.int32) & 63)[:, None]
    q0 = (((n0[None, :] * mb + 128) >> 8).float() * fp16_scale).to(torch.float16)
    q1 = (((n1[None, :] * mb + 128) >> 8).float() * fp16_scale).to(torch.float16)
    k0 = widths[0]
    if overlap is None:
        costs = torch.zeros((n, 1 << (state_bits - k0)), dtype=torch.float16, device=device)
    else:
        costs = torch.full(
            (n, 1 << (state_bits - k0)), float("inf"), dtype=torch.float16, device=device
        )
        costs.scatter_(1, overlap[:, None], 0.0)
    backpointers: list[torch.Tensor] = []
    for t in range(length):
        ke, ka = widths[t], widths[(t + 1) % length]
        states = torch.arange(1 << state_bits, device=device).view(1 << ka, 1 << (state_bits - ka))
        d0 = w_norm_h[:, t : t + 1, 0:1] - q0[:, states]
        d1 = w_norm_h[:, t : t + 1, 1:2] - q1[:, states]
        step_err = torch.addcmul(d0 * d0, d1, d1)
        costs, arg = (costs[:, states >> ke] + step_err).min(dim=1)
        backpointers.append(arg.to(torch.int16))
    if cost_only:
        return costs.amin(dim=1)
    j = costs.argmin(dim=1) if overlap is None else overlap.clone()
    walk = torch.empty((n, length), dtype=torch.int64, device=device)
    for t in range(length - 1, -1, -1):
        ke, ka = widths[t], widths[(t + 1) % length]
        a = backpointers[t].gather(1, j[:, None]).squeeze(1).long()
        state = (a << (state_bits - ka)) | j
        walk[:, t] = state
        j = state >> ke
    return walk


def _make_inputs(widths: tuple[int, ...], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    fp16_scale = _gluon().FP16_SCALE
    gen = torch.Generator(device="cuda").manual_seed(seed)
    length = len(widths)
    w = torch.randn(_BATCH, length, 2, generator=gen, device="cuda") * 2.5
    w_norm_h = (w.clamp(-256.0, 256.0) * fp16_scale).to(torch.float16)
    mb_choices = torch.tensor([12, 24, 40, 63], dtype=torch.uint8, device="cuda")
    scale_codes = mb_choices[torch.arange(_BATCH, device="cuda") % 4]
    return w_norm_h, scale_codes


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("name", list(_WIDTHS))
def test_viterbi_coarse_cost_only_matches_oracle(name: str) -> None:
    gluon = _gluon()
    if not gluon.supports_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    widths = _WIDTHS[name]
    state_bits = 12 if max(widths) <= 10 else 14
    w_norm_h, scale_codes = _make_inputs(widths, seed=100 + list(_WIDTHS).index(name))
    got = gluon.run_viterbi(state_bits, widths, w_norm_h, scale_codes, cost_only=True)
    expected = _pytorch_viterbi_v2_fp16(
        state_bits, widths, w_norm_h, scale_codes, None, cost_only=True
    )
    assert torch.equal(got, expected)


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize(
    "widths", [(4, 4), (6, 6), (8, 8), (12, 12)], ids=["k4_l2", "k6_l2", "k8_smem", "k12_smem"]
)
def test_viterbi_large_batch_matches_small_batch(widths: tuple[int, ...]) -> None:
    """Exercise the wide-CTA (PAIRS=12) dispatch regime and L2 cost-only oracle."""
    gluon = _gluon()
    if not gluon.supports_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    gen = torch.Generator(device="cuda").manual_seed(999 + widths[0])
    # Large enough to exceed the PAIRS=12 threshold even on high-SM GPUs (e.g. 170-SM SM120).
    large_n = 16384
    w_base = (
        torch.randn(16, len(widths), 2, generator=gen, device="cuda") * 2.5 * gluon.FP16_SCALE
    ).to(torch.float16)
    mb_base = torch.tensor([12, 24, 40, 63], dtype=torch.uint8, device="cuda").repeat(4)
    w_big = w_base.repeat(large_n // 16, 1, 1).contiguous()
    mb_big = mb_base.repeat(large_n // 16).contiguous()

    expected_cost = _pytorch_viterbi_v2_fp16(18, widths, w_base, mb_base, None, cost_only=True)
    got_cost = gluon.run_viterbi(18, widths, w_big, mb_big, cost_only=True)
    ref_cost = gluon.run_viterbi(18, widths, w_base, mb_base, cost_only=True)
    assert torch.equal(ref_cost, expected_cost)
    assert torch.equal(got_cost, ref_cost.repeat(large_n // 16))

    got_walk = gluon.run_viterbi(18, widths, w_big, mb_big, cost_only=False)
    ref_walk = gluon.run_viterbi(18, widths, w_base, mb_base, cost_only=False)
    assert torch.equal(got_walk, ref_walk.repeat(large_n // 16, 1))


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("constrained", [False, True], ids=["free", "overlap"])
@pytest.mark.parametrize("name", list(_WIDTHS))
def test_viterbi_l18_walks_match_oracle(name: str, constrained: bool) -> None:
    gluon = _gluon()
    if not gluon.supports_device(torch.device("cuda")):
        pytest.skip("this GPU or Triton release does not run the Trellis v4 persistent forward")
    widths = _WIDTHS[name]
    seed = 200 + 2 * list(_WIDTHS).index(name) + int(constrained)
    w_norm_h, scale_codes = _make_inputs(widths, seed)
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    overlap = (
        torch.randint(0, 1 << (18 - widths[0]), (_BATCH,), generator=gen, device="cuda")
        if constrained
        else None
    )

    got = gluon.run_viterbi(18, widths, w_norm_h, scale_codes, overlap, cost_only=False)
    expected = _pytorch_viterbi_v2_fp16(18, widths, w_norm_h, scale_codes, overlap, cost_only=False)

    n0, n1 = compute_code_numerator_pairs(torch.arange(1 << 18, device="cuda"))
    mb = (scale_codes.to(torch.int32) & 63)[:, None]
    q0_got = (((n0[got] * mb + 128) >> 8).float() * gluon.FP16_SCALE).to(torch.float16)
    q1_got = (((n1[got] * mb + 128) >> 8).float() * gluon.FP16_SCALE).to(torch.float16)
    q0_exp = (((n0[expected] * mb + 128) >> 8).float() * gluon.FP16_SCALE).to(torch.float16)
    q1_exp = (((n1[expected] * mb + 128) >> 8).float() * gluon.FP16_SCALE).to(torch.float16)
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
    for t in range(1, len(widths)):
        ke = widths[t]
        assert torch.equal(got[:, t] >> ke, got[:, t - 1] & ((1 << (18 - ke)) - 1))

    if constrained:
        assert overlap is not None
        assert torch.equal(got[:, 0] >> widths[0], overlap)
        assert torch.equal(got[:, -1] & ((1 << (18 - widths[0])) - 1), overlap)
    else:
        half = len(widths) // 2
        partial = gluon.run_viterbi(
            18, widths, w_norm_h, scale_codes, None, cost_only=False, write_bp_from=half
        )
        assert partial.shape == (_BATCH, len(widths) - half)
        assert torch.equal(partial, got[:, half:])


def test_persistent_forward_scope() -> None:
    gluon = _gluon()
    assert not gluon.supports_device(torch.device("cpu"))
    assert gluon._supports_properties((12, 0), gluon.SHARED_NEED)
    assert gluon._supports_properties((8, 0), 163 * 1024)
    assert not gluon._supports_properties((7, 5), 163 * 1024)
    assert not gluon._supports_properties((8, 6), gluon.SHARED_NEED - 1)
