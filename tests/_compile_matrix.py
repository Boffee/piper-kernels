"""Shared helpers for building compact, deterministic offline compile test matrices."""

from __future__ import annotations

from collections.abc import Callable, Collection, Hashable, Iterable, Sequence
from typing import Any

import pytest


def dedupe_by_key[T](items: Iterable[T], key_fn: Callable[[T], Hashable]) -> list[T]:
    """Return the first item for each distinct ``key_fn(item)`` in iteration order."""
    seen: set[Hashable] = set()
    out: list[T] = []
    for item in items:
        key = key_fn(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def select_covering_cases[T](
    candidates: Iterable[T],
    primary_key: Callable[[T], Hashable],
    *,
    prefer_new: Callable[[T], Hashable] | None = None,
) -> list[T]:
    """Select one representative candidate per distinct ``primary_key``.

    When ``prefer_new`` is provided, each primary group picks the first candidate whose
    secondary feature has not been covered yet (falling back to the first candidate in
    that group). This rotates cleanly across secondary dimensions (e.g., channel widths
    or sparse/window flags) without adding extra compiles.
    """
    groups: dict[Hashable, list[T]] = {}
    for candidate in candidates:
        groups.setdefault(primary_key(candidate), []).append(candidate)

    if prefer_new is None:
        return [group[0] for group in groups.values()]

    seen_secondary: set[Hashable] = set()
    selected: list[T] = []
    for group in groups.values():
        chosen = next((item for item in group if prefer_new(item) not in seen_secondary), group[0])
        seen_secondary.add(prefer_new(chosen))
        selected.append(chosen)
    return selected


def arch_cases[T, A](
    cases: Sequence[T],
    *,
    primary: A | None = None,
    split: Sequence[A] = (),
    both: Collection[int] = (),
    canaries: Sequence[tuple[A, T]] = (),
) -> list[tuple[A, T]]:
    """Build ``(arch, case)`` pairs with full primary, round-robin split, and canary coverage.

    - ``primary`` receives every entry in ``cases``.
    - ``split`` architectures partition ``cases`` round-robin (guaranteeing 100% union
      coverage across ``split`` by construction), plus every index in ``both`` (supports
      negative indices) is included on every ``split`` architecture.
    - ``canaries`` appends explicit ``(arch, case)`` smoke checks.
    """
    pairs: list[tuple[A, T]] = []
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


def arch_covering_params[A](
    cases: Sequence[tuple[Any, ...]],
    *,
    primary: A | None = None,
    split: Sequence[A] = (),
    both: Collection[int] = (),
    canaries: Sequence[tuple[A, tuple[Any, ...]]] = (),
    id_fn: Callable[[A, tuple[Any, ...]], str] | None = None,
    marks_fn: Callable[[A, tuple[Any, ...]], Any] | None = None,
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
