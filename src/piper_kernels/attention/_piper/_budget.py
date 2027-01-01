"""Semantic head budgets, opaque ratio profiles, and packed-route layout resolution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch._custom_class_base import CustomClassBase
from torch._library.opaque_object import MemberType, register_custom_class

from piper_kernels._validation import in_fake_mode, validate_finite_float

_RATIO_SCALE = 1_000_000
_UINT16_ROUTE_CAPACITY = 1 << 16


# Runtime ratio configuration opaque to Dynamo except for head count and mode.
# Consumers carry ``cudagraph_unsafe`` because automatic CUDA graph replay does
# not guard symbolic custom-class values; explicit CUDA graphs remain valid for
# a fixed profile.
@dataclass(frozen=True, slots=True)
class _SparsePiperRatioProfile(CustomClassBase):
    """Normalized fixed-point ratios; construct from validated Python configuration."""

    units: tuple[int, ...]
    is_scalar: bool = False

    @property
    def num_heads(self) -> int:
        """Number of query heads covered by the profile (1 when scalar-broadcast)."""
        return len(self.units)

    @property
    def is_zero(self) -> bool:
        """Return whether every head keeps zero score-picked blocks (caller routes only)."""
        return bool(self.units) and all(unit == 0 for unit in self.units)

    def expand_units(self, heads: int) -> tuple[int, ...]:
        """Return concrete per-head fixed-point units for ``heads`` query heads."""
        if self.is_scalar:
            return self.units * heads
        if len(self.units) != heads:
            raise ValueError("sparse Piper ratio profile must contain one value per head")
        return self.units


def _profile_guards(profile: _SparsePiperRatioProfile) -> list[int]:
    return [profile.num_heads, int(profile.is_scalar), int(profile.is_zero)]


register_custom_class(
    _SparsePiperRatioProfile,
    typ="symbolic",
    guard_fn=_profile_guards,
    members={
        "num_heads": MemberType.USE_REAL,
        "is_scalar": MemberType.USE_REAL,
        "is_zero": MemberType.USE_REAL,
    },
)


@dataclass(frozen=True, slots=True)
class _ResolvedRouteLayout:
    """Layout-specific integer metadata consumed by sparse routing and attention."""

    head_keep_blocks: torch.Tensor
    route_head_offsets: torch.Tensor
    routes_per_query: int
    head_keep_block_values: tuple[int, ...]
    route_head_offset_values: tuple[int, ...]

    def keeps_all_blocks(self, sparse_key_blocks: int) -> bool:
        """Recognize a full physical budget without inspecting device values."""
        return self.routes_per_query == self.head_keep_blocks.numel() * sparse_key_blocks


def _normalize_ratio_value(ratio: float) -> int:
    value = validate_finite_float(
        ratio,
        "sparse Piper head keep ratios must be finite and lie in [0, 1]",
    )
    if value < 0.0 or value > 1.0:
        raise ValueError("sparse Piper head keep ratios must be finite and lie in [0, 1]")
    if value == 0.0:
        return 0
    units = round(value * _RATIO_SCALE)
    if not 1 <= units <= _RATIO_SCALE:
        raise ValueError("sparse Piper head keep ratios exceed supported precision")
    return units


def _normalize_head_keep_ratios(
    head_keep_ratios: float | Sequence[float] | torch.Tensor,
) -> tuple[int, ...]:
    if isinstance(head_keep_ratios, bool):
        raise TypeError("sparse Piper head keep ratios must be numeric")
    if isinstance(head_keep_ratios, (int, float)):
        return (_normalize_ratio_value(head_keep_ratios),)
    if isinstance(head_keep_ratios, torch.Tensor):
        if head_keep_ratios.dtype is torch.bool or not head_keep_ratios.is_floating_point():
            raise TypeError("sparse Piper head keep ratios must use a floating-point dtype")
        if head_keep_ratios.ndim == 0:
            return (_normalize_ratio_value(float(head_keep_ratios.detach().item())),)
        if head_keep_ratios.ndim != 1 or head_keep_ratios.numel() < 1:
            raise ValueError(
                "sparse Piper head keep ratios must be a scalar or nonempty 1-D vector"
            )
        ratios: tuple[float, ...] = tuple(
            float(value) for value in head_keep_ratios.detach().tolist()
        )
    else:
        if isinstance(head_keep_ratios, (str, bytes)):
            raise TypeError("sparse Piper head keep ratios must be a numeric sequence")
        ratios = tuple(head_keep_ratios)
        if not ratios:
            raise ValueError("sparse Piper head keep ratios must be a nonempty vector")

    units = tuple(_normalize_ratio_value(ratio) for ratio in ratios)
    has_zero = any(unit == 0 for unit in units)
    has_positive = any(unit > 0 for unit in units)
    if has_zero and has_positive:
        raise ValueError("sparse Piper head keep ratios must either be all 0.0 or all in (0, 1]")
    return units


def _normalize_ratio_profile(
    head_keep_ratios: float | Sequence[float] | torch.Tensor,
) -> _SparsePiperRatioProfile:
    is_scalar = (
        not isinstance(head_keep_ratios, bool) and isinstance(head_keep_ratios, (int, float))
    ) or (isinstance(head_keep_ratios, torch.Tensor) and head_keep_ratios.ndim == 0)
    return _SparsePiperRatioProfile(
        _normalize_head_keep_ratios(head_keep_ratios),
        is_scalar=is_scalar,
    )


def _resolve_head_keep_blocks(
    head_keep_ratio_units: tuple[int, ...],
    sparse_key_blocks: int,
) -> tuple[int, ...]:
    """Round ratios to the nearest feasible aggregate without reducing any floor."""
    if not head_keep_ratio_units:
        raise ValueError("sparse Piper ratio profile must be nonempty")
    if any(
        isinstance(units, bool) or not isinstance(units, int) for units in head_keep_ratio_units
    ):
        raise TypeError("sparse Piper ratio profile must use integer fixed-point values")
    all_zero = all(units == 0 for units in head_keep_ratio_units)
    if not all_zero and any(not 1 <= units <= _RATIO_SCALE for units in head_keep_ratio_units):
        raise ValueError("sparse Piper ratio profile contains an invalid fixed-point value")
    if isinstance(sparse_key_blocks, bool) or not isinstance(sparse_key_blocks, int):
        raise TypeError("sparse Piper sparse key block count must be an integer")
    if all_zero:
        if sparse_key_blocks < 1:
            raise ValueError("sparse Piper sparse key block count must be positive")
        return (0,) * len(head_keep_ratio_units)
    if not 1 <= sparse_key_blocks <= _UINT16_ROUTE_CAPACITY:
        raise ValueError("sparse Piper sparse key block count must lie in [1, 65,536]")

    numerators = tuple(sparse_key_blocks * units for units in head_keep_ratio_units)
    head_keep_blocks = [max(1, numerator // _RATIO_SCALE) for numerator in numerators]
    target_total = (sum(numerators) + _RATIO_SCALE // 2) // _RATIO_SCALE
    target_total = min(
        len(head_keep_blocks) * sparse_key_blocks,
        max(sum(head_keep_blocks), target_total),
    )
    remaining = target_total - sum(head_keep_blocks)
    fractional_order = sorted(
        range(len(head_keep_blocks)),
        key=lambda head: (-(numerators[head] % _RATIO_SCALE), head),
    )
    for head in fractional_order:
        if remaining == 0:
            break
        if head_keep_blocks[head] < sparse_key_blocks:
            head_keep_blocks[head] += 1
            remaining -= 1
    if remaining:
        raise RuntimeError("sparse Piper could not realize the requested physical head budget")
    return tuple(head_keep_blocks)


# Ratio profiles and prefix sizes are immutable configuration that models reuse on
# every layer and step, so round each combination once. Each call still stages its
# own device metadata, as explicit CUDA graph capture requires.
@lru_cache(maxsize=256)
def _build_route_layout_values(
    head_keep_ratio_units: tuple[int, ...],
    sparse_key_blocks: int,
    start_head: int,
    end_head: int | None,
) -> tuple[int, ...]:
    """Return per-head keep counts followed by their packed route offsets."""
    head_keep_block_values = _resolve_head_keep_blocks(
        head_keep_ratio_units,
        sparse_key_blocks,
    )[start_head:end_head]
    route_head_offset_values = [0]
    for count in head_keep_block_values:
        route_head_offset_values.append(route_head_offset_values[-1] + count)
    if route_head_offset_values[-1] > torch.iinfo(torch.int32).max:
        raise ValueError("sparse Piper packed routes exceed INT32 offset capacity")
    return (*head_keep_block_values, *route_head_offset_values)


def _resolve_route_layout(
    head_keep_ratio_units: tuple[int, ...],
    sparse_key_blocks: int,
    device: torch.device,
    *,
    start_head: int = 0,
    end_head: int | None = None,
) -> _ResolvedRouteLayout:
    """Lay out routes for profile heads ``[start_head, end_head)``.

    Rounding distributes blocks across every profile head, so a range keeps the
    blocks its heads keep when all heads run together.
    """
    values = _build_route_layout_values(
        head_keep_ratio_units, sparse_key_blocks, start_head, end_head
    )
    # Pinned staging makes the metadata copy legal during CUDA graph capture.
    pin_memory = device.type == "cuda" and not in_fake_mode()
    metadata = torch.tensor(
        values,
        device="cpu",
        dtype=torch.int32,
        pin_memory=pin_memory,
    ).to(device, non_blocking=pin_memory)
    heads = len(values) // 2
    return _ResolvedRouteLayout(
        head_keep_blocks=metadata[:heads],
        route_head_offsets=metadata[heads:],
        routes_per_query=values[-1],
        head_keep_block_values=values[:heads],
        route_head_offset_values=values[heads:],
    )
