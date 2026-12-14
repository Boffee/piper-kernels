"""Shared timing terminology and synchronized wall-clock benchmarking."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class ClockDomain(StrEnum):
    """Clock domains used by benchmark timing implementations."""

    DEVICE_EVENT = "device_event"
    SYNCHRONIZED_WALL = "synchronized_wall"


@dataclass(frozen=True, slots=True)
class Timing:
    """Median latency with a central 60% interval, in milliseconds.

    ``sample_count`` is unknown when an external timer exposes only quantiles.
    """

    median_ms: float
    p20_ms: float
    p80_ms: float
    clock: ClockDomain
    sample_count: int | None = None

    def __post_init__(self) -> None:
        if min(self.median_ms, self.p20_ms, self.p80_ms) < 0:
            raise ValueError("latencies cannot be negative")
        if not self.p20_ms <= self.median_ms <= self.p80_ms:
            raise ValueError("timing quantiles must satisfy p20 <= median <= p80")

    @classmethod
    def from_samples(cls, samples_ms: Sequence[float], clock: ClockDomain) -> Timing:
        """Summarize finite, nonnegative samples with interpolated quantiles."""
        if not samples_ms or any(not math.isfinite(value) or value < 0 for value in samples_ms):
            raise ValueError("requires non-empty, finite, nonnegative latency samples")
        ordered = sorted(samples_ms)
        return cls(
            median_ms=_linear_quantile(ordered, 0.5),
            p20_ms=_linear_quantile(ordered, 0.2),
            p80_ms=_linear_quantile(ordered, 0.8),
            clock=clock,
            sample_count=len(samples_ms),
        )

    def as_dict(self) -> dict[str, float | str | None]:
        """Return stable machine-readable field names."""
        return {
            "median_ms": self.median_ms,
            "p20_ms": self.p20_ms,
            "p80_ms": self.p80_ms,
            "clock": self.clock.value,
            "sample_count": self.sample_count,
        }


def _linear_quantile(ordered_values: Sequence[float], quantile: float) -> float:
    """Interpolate one quantile from an ordered, non-empty sample."""
    position = (len(ordered_values) - 1) * quantile
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    lower = ordered_values[lower_index]
    upper = ordered_values[upper_index]
    return lower + (upper - lower) * (position - lower_index)


def synchronized_wall_benchmark(
    function: Callable[[], Any],
    warmup_ms: int,
    measurement_time_ms: int,
    *,
    synchronize: Callable[[], None] | None = None,
) -> Timing:
    """Measure host and device latency with a synchronized wall clock."""
    if warmup_ms < 0 or measurement_time_ms <= 0:
        raise ValueError("warmup must be non-negative and measurement time must be positive")

    sync = synchronize or (lambda: None)
    sync()
    warmup_started = time.perf_counter()
    while (time.perf_counter() - warmup_started) * 1_000 < warmup_ms:
        function()
        sync()

    samples: list[float] = []
    measured_ms = 0.0
    while measured_ms < measurement_time_ms:
        started = time.perf_counter()
        function()
        sync()
        elapsed_ms = (time.perf_counter() - started) * 1_000
        samples.append(elapsed_ms)
        measured_ms += elapsed_ms

    return Timing.from_samples(samples, ClockDomain.SYNCHRONIZED_WALL)
