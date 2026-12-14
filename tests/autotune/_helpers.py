"""Shared helpers for Model C autotune plugin tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from scripts.autotune import engine


def all_stage_candidates(
    defn: engine.StageDefinition[Any, Any],
    target: AcceleratorTarget,
    shape: Any,
) -> list[Any]:
    """Return deduplicated coarse + refine candidates for ``(defn, target, shape)``."""
    validator = engine.make_candidate_validator(defn, target)
    coarse, _ = engine.expand_coarse_space(defn.space, target, shape, validator=validator)
    refined = engine.expand_refine_space(defn.space, target, shape, coarse, validator=validator)
    return list(dict.fromkeys([*coarse, *refined]))


def assert_stage_distinguishes_all_candidates(
    stage_defn: engine.StageDefinition[Any, Any],
    target: AcceleratorTarget,
    captured: list[Any],
    *,
    shapes: Sequence[Any] | None = None,
    device: torch.device | None = None,
    transform: Callable[[list[Any]], tuple[Any, ...]] | None = None,
    expected_count: int | None = None,
) -> None:
    """Assert every active candidate for ``stage_defn`` produces a distinct captured plan."""
    dev = torch.device("cpu") if device is None else device
    harness = stage_defn.prepare(dev, target)
    resolved_shapes = stage_defn.resolve_shapes(target) if shapes is None else tuple(shapes)
    assert resolved_shapes, (target.architecture, stage_defn.stage_id)
    for shape in resolved_shapes:
        all_cands = all_stage_candidates(stage_defn, target, shape)
        assert all_cands, (target.architecture, stage_defn.stage_id, shape)
        if expected_count is not None:
            assert len(all_cands) == expected_count, (
                target.architecture,
                stage_defn.stage_id,
                shape,
                len(all_cands),
                expected_count,
            )
        raw_runners = harness.runners(shape)
        runners = (raw_runners,) if callable(raw_runners) else tuple(raw_runners)
        sigs: dict[Any, tuple[Any, ...]] = {}
        for cand in all_cands:
            captured.clear()
            for runner in runners:
                runner(cand)
            sigs[cand] = tuple(captured) if transform is None else transform(captured)
        assert len(set(sigs.values())) == len(all_cands), (
            target.architecture,
            stage_defn.stage_id,
            shape,
            len(set(sigs.values())),
            len(all_cands),
        )


def make_fake_triton_spills(
    *,
    expected_include_amd_sgpr: bool | None = None,
    log: list[tuple[str, bool, int]] | None = None,
) -> Callable[..., int]:
    """Return a fake ``triton_spills`` callback that runs probes and records kernel metadata."""

    def _fake_triton_spills(
        kernel: object,
        probes: Any,
        *,
        include_amd_sgpr: bool = False,
    ) -> int:
        if expected_include_amd_sgpr is not None:
            assert include_amd_sgpr is expected_include_amd_sgpr
        probe_list = [probes] if callable(probes) else list(probes)
        assert probe_list, f"Spill probe for {kernel} launched zero probes"
        for probe in probe_list:
            probe()
        if log is not None:
            log.append(
                (getattr(kernel, "__name__", str(kernel)), include_amd_sgpr, len(probe_list))
            )
        return 0

    return _fake_triton_spills
