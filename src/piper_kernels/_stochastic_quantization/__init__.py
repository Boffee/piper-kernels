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

__all__ = ["seed_argument", "signed_seed", "stochastic_codebook_indices", "stochastic_round_to_int"]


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


def seed_argument(seed: int | None) -> int:
    """Return a launch-safe signed scalar with an unsigned seed's uint64 bits.

    For a caller launching a kernel directly with the seed it was given. A
    caller whose seed has already crossed an operator boundary holds the signed
    form and passes it through, supplying 0 for no seed; narrowing it again
    would reject it here.
    """
    if seed is None:
        return 0
    return signed_seed(seed)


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


def stochastic_codebook_indices(
    values: torch.Tensor,
    codebook: torch.Tensor,
    *,
    seed: int,
    deterministic: torch.Tensor,
) -> torch.Tensor:
    """Select adjacent finite codebook entries with unbiased probability.

    `codebook` must hold at least one finite entry. That is a caller
    precondition and is not rejected at runtime, because reading the entries to
    check them would synchronize the device on every call; the device and shape
    are host metadata, so those are checked. Selection is computed in FP32, so a
    float64 `values` or `codebook` is reduced to that precision before the
    adjacent entries are chosen.
    """
    if deterministic.shape != values.shape:
        raise ValueError("Deterministic codebook qdata does not match the values.")
    if codebook.ndim != 1 or codebook.numel() < 2:
        raise ValueError(
            "Stochastic rounding requires a one-dimensional codebook with at least two entries."
        )
    if codebook.device != values.device:
        raise ValueError(
            f"Stochastic-rounding codebook is on {codebook.device}, not the values' "
            f"{values.device}."
        )
    finite_mask = torch.isfinite(codebook)

    storage_indices = torch.arange(
        codebook.numel(),
        device=codebook.device,
        dtype=torch.int64,
    )[finite_mask]
    levels, order = torch.sort(codebook[finite_mask].to(torch.float32))
    storage_indices = storage_indices[order]
    finite_values = torch.nan_to_num(
        values.to(device=levels.device, dtype=torch.float32),
        nan=0.0,
        posinf=float(levels[-1]),
        neginf=float(levels[0]),
    ).clamp_(float(levels[0]), float(levels[-1]))
    upper_index = torch.searchsorted(levels, finite_values).clamp_(max=levels.numel() - 1)
    upper = levels[upper_index]
    exact = upper == finite_values
    lower_index = torch.where(
        exact,
        upper_index,
        (upper_index - 1).clamp_(min=0),
    )
    lower = levels[lower_index]
    width = upper - lower
    probability = torch.where(
        width > 0,
        (finite_values - lower) / width,
        torch.zeros_like(width),
    )
    uniform = _uniform(
        tuple(values.shape),
        device=values.device,
        seed=seed,
    )
    chosen = storage_indices[torch.where(uniform < probability, upper_index, lower_index)]
    interior = (
        torch.isfinite(values) & (finite_values > levels[0]) & (finite_values < levels[-1]) & ~exact
    )
    return torch.where(
        interior,
        chosen,
        deterministic.to(device=values.device, dtype=torch.int64),
    )
