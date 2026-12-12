"""Shared helpers for building compact, deterministic offline compile test matrices."""

from __future__ import annotations

from collections.abc import Callable, Collection, Hashable, Iterable, Sequence
from typing import Any, TypeVar

import pytest

_A = TypeVar("_A")
_T = TypeVar("_T")


def dedupe_by_key(items: Iterable[_T], key_fn: Callable[[_T], Hashable]) -> list[_T]:
    """Return the first item for each distinct ``key_fn(item)`` in iteration order."""
    seen: set[Hashable] = set()
    out: list[_T] = []
    for item in items:
        key = key_fn(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def select_covering_cases(
    candidates: Iterable[_T],
    primary_key: Callable[[_T], Hashable],
    *,
    prefer_new: Callable[[_T], Hashable] | None = None,
) -> list[_T]:
    """Select one representative candidate per distinct ``primary_key``.

    When ``prefer_new`` is provided, each primary group picks the first candidate whose
    secondary feature has not been covered yet (falling back to the first candidate in
    that group). This rotates cleanly across secondary dimensions (e.g., channel widths
    or sparse/window flags) without adding extra compiles.
    """
    groups: dict[Hashable, list[_T]] = {}
    for candidate in candidates:
        groups.setdefault(primary_key(candidate), []).append(candidate)

    if prefer_new is None:
        return [group[0] for group in groups.values()]

    seen_secondary: set[Hashable] = set()
    selected: list[_T] = []
    for group in groups.values():
        chosen = next((item for item in group if prefer_new(item) not in seen_secondary), group[0])
        seen_secondary.add(prefer_new(chosen))
        selected.append(chosen)
    return selected


def arch_cases(
    cases: Sequence[_T],
    *,
    primary: _A | None = None,
    split: Sequence[_A] = (),
    both: Collection[int] = (),
    canaries: Sequence[tuple[_A, _T]] = (),
) -> list[tuple[_A, _T]]:
    """Build ``(arch, case)`` pairs with full primary, round-robin split, and canary coverage.

    - ``primary`` receives every entry in ``cases``.
    - ``split`` architectures partition ``cases`` round-robin (guaranteeing 100% union
      coverage across ``split`` by construction), plus every index in ``both`` (supports
      negative indices) is included on every ``split`` architecture.
    - ``canaries`` appends explicit ``(arch, case)`` smoke checks.
    """
    pairs: list[tuple[_A, _T]] = []
    if primary is not None:
        pairs.extend((primary, case) for case in cases)

    if split and cases:
        n_cases = len(cases)
        pinned = {idx % n_cases for idx in both}
        n_split = len(split)
        for arch_idx, arch in enumerate(split):
            for case_idx, case in enumerate(cases):
                if case_idx % n_split == arch_idx or case_idx in pinned:
                    pairs.append((arch, case))

    pairs.extend(canaries)
    return pairs


def arch_covering_params(
    cases: Sequence[tuple[Any, ...]],
    *,
    primary: _A | None = None,
    split: Sequence[_A] = (),
    both: Collection[int] = (),
    canaries: Sequence[tuple[_A, tuple[Any, ...]]] = (),
    id_fn: Callable[[_A, tuple[Any, ...]], str] | None = None,
    marks_fn: Callable[[_A, tuple[Any, ...]], Any] | None = None,
) -> list[Any]:
    """Return ``pytest.param(arch, *case, ...)`` entries for :func:`arch_cases`."""
    params: list[Any] = []
    for arch, case in arch_cases(
        cases,
        primary=primary,
        split=split,
        both=both,
        canaries=canaries,
    ):
        marks = () if marks_fn is None else marks_fn(arch, case)
        param_id = None if id_fn is None else id_fn(arch, case)
        params.append(pytest.param(arch, *case, marks=marks, id=param_id))
    return params
