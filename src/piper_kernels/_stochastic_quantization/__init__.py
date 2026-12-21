"""Stochastic terminal-code selection for quantized updates.

Rounding a quantized weight update to its nearest representable code biases the
result toward that code. These primitives instead pick one of the two adjacent
codes with probability proportional to the distance, so repeated updates stay
unbiased. A `seed` makes the draw reproducible without consuming the
process-global RNG, and every caller applying one update must pass the same
seed to reproduce that update.

Import `piper_kernels._stochastic_quantization.kernels` for the Triton
primitives that express the same rounding inside a kernel.
"""

import torch

__all__ = ["signed_seed", "stochastic_round_to_int"]


def signed_seed(seed: int) -> int:
    """Return the signed int64 carrying an unsigned 64-bit seed's bit pattern.

    Operator schemas and kernel launch arguments are int64, so a seed at or
    above 2**63 cannot cross them unchanged. This is the only place that
    conversion happens: narrowing a seed twice is harmless but leaves a signed
    value where callers expect the seed they supplied.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"rounding seed must be an unsigned 64-bit integer, got {seed!r}")
    if not 0 <= seed < (1 << 64):
        raise ValueError(f"rounding seed must be an unsigned 64-bit integer, got {seed}")
    return seed if seed < (1 << 63) else seed - (1 << 64)


def _uniform(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    """Draw reproducibly without consuming the process-global RNG."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.rand(
        shape,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )


def stochastic_round_to_int(
    values: torch.Tensor,
    *,
    seed: int,
    quant_min: int,
    quant_max: int,
    deterministic: torch.Tensor,
) -> torch.Tensor:
    """Round scaled values to adjacent integers with unbiased probability.

    Rounding is computed in FP32, so a float64 `values` is reduced to that
    precision before its adjacent integers are chosen.
    """
    if deterministic.shape != values.shape:
        raise ValueError("Deterministic integer qdata does not match the values.")
    finite = torch.nan_to_num(
        values.to(torch.float32),
        nan=0.0,
        posinf=float(quant_max),
        neginf=float(quant_min),
    ).clamp_(quant_min, quant_max)
    lower = finite.floor()
    probability = finite - lower
    uniform = _uniform(
        tuple(values.shape),
        device=values.device,
        seed=seed,
    )
    rounded = lower.add_(uniform < probability).to(torch.int64)
    interior = (
        torch.isfinite(values) & (finite > quant_min) & (finite < quant_max) & (probability > 0)
    )
    return torch.where(
        interior,
        rounded,
        deterministic.to(device=values.device, dtype=torch.int64),
    )
