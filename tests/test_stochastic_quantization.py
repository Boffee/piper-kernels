"""Tests for shared stochastic terminal-code selection."""

import pytest
import torch

from piper_kernels._stochastic_quantization import (
    signed_seed,
    stochastic_round_to_int,
)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available(),
                    reason="CUDA is not available",
                ),
            ],
        ),
    ],
)
def test_integer_rounding_is_unbiased_reproducible_and_rng_isolated(device: str) -> None:
    values = torch.full((256, 512), 0.3, device=device)
    deterministic = torch.zeros_like(values, dtype=torch.int64)
    cpu_rng_before = torch.random.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state() if device == "cuda" else None

    rounded = stochastic_round_to_int(
        values,
        seed=7,
        quant_min=-2,
        quant_max=2,
        deterministic=deterministic,
    )
    replay = stochastic_round_to_int(
        values,
        seed=7,
        quant_min=-2,
        quant_max=2,
        deterministic=deterministic,
    )
    other = stochastic_round_to_int(
        values,
        seed=8,
        quant_min=-2,
        quant_max=2,
        deterministic=deterministic,
    )

    assert torch.equal(rounded, replay)
    assert not torch.equal(rounded, other)
    assert set(rounded.cpu().unique().tolist()) == {0, 1}
    assert rounded.to(torch.float32).mean().item() == pytest.approx(0.3, abs=0.005)
    assert torch.equal(torch.random.get_rng_state(), cpu_rng_before)
    if cuda_rng_before is not None:
        assert torch.equal(torch.cuda.get_rng_state(), cuda_rng_before)


def test_integer_rounding_preserves_deterministic_terminal_codes() -> None:
    values = torch.tensor([[-torch.inf, -2.0, 0.0, 2.0, torch.inf, torch.nan]])
    deterministic = torch.tensor([[41, 42, 43, 44, 45, 46]])

    rounded = stochastic_round_to_int(
        values,
        seed=123,
        quant_min=-2,
        quant_max=2,
        deterministic=deterministic,
    )

    assert torch.equal(rounded, deterministic)


def test_signed_seed_carries_the_unsigned_bit_pattern() -> None:
    assert signed_seed(0) == 0
    assert signed_seed((1 << 63) - 1) == (1 << 63) - 1
    assert signed_seed(1 << 63) == -(1 << 63)
    assert signed_seed((1 << 64) - 1) == -1


def test_signed_seed_rejects_values_outside_the_unsigned_range() -> None:
    # Narrowing twice would land here, and wrapping would alias onto a
    # different, valid seed.
    with pytest.raises(ValueError, match="unsigned 64-bit"):
        signed_seed(-1)
    with pytest.raises(ValueError, match="unsigned 64-bit"):
        signed_seed(1 << 64)
    for invalid in (True, False, None, 1.0):
        with pytest.raises(TypeError, match="unsigned 64-bit"):
            signed_seed(invalid)  # type: ignore[arg-type]
