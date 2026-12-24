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


def assert_stage_roundtrip[ShapeT, CfgT](
    defn: engine.StageDefinition[ShapeT, CfgT],
    target: AcceleratorTarget,
    winner_for_shape: Callable[[Any, ShapeT], CfgT] | None = None,
) -> tuple[Any, Any]:
    """Assert ``defn`` builds, validates, and round-trips a patch matching ``winner_for_shape``."""
    assert defn.tuning is not None
    assert defn.target_field is not None
    assert defn.prod_cfg is not None
    arch_name = engine.resolve_tuning_arch(defn.tuning, target)
    base = defn.tuning.ARCH_TUNINGS[arch_name]
    pick = defn.prod_cfg if winner_for_shape is None else winner_for_shape
    results = tuple(
        engine.ShapeResult(
            shape=shape,
            winner=winner,
            winner_ms=0.01,
            winner_spills=0,
            prod_cfg=None if isinstance(prod, engine.ParityBaseline) else prod,
            prod_ms=0.01,
            evaluated=1,
        )
        for shape in defn.resolve_shapes(target)
        for prod in (defn.prod_cfg(base, shape),)
        for winner in (pick(base, shape),)
        if not isinstance(winner, engine.ParityBaseline)
    )
    report = engine.StageReport(defn.stage_id, results, 0.0, 0.0, 0.0)
    patch = engine.build_stage_patch(defn, report)
    engine.validate_stage_patch(defn, target, patch)
    rebuilt = engine.apply_stage_patch(base, defn.target_field, patch)
    for res in results:
        matched = defn.prod_cfg(rebuilt, res.shape)
        assert matched == res.winner, (arch_name, res.shape, matched, res.winner)
    payload = patch["rules"] if defn.rules_field is not None and isinstance(patch, dict) else patch
    return rebuilt, payload


def make_fake_triton_spills(
    *,
    expected_kernel: object | None = None,
    expected_require_kernels: Sequence[object] | None = None,
    expected_include_amd_sgpr: bool | None = None,
    log: list[tuple[str, bool, int]] | None = None,
) -> Callable[..., int]:
    """Return a fake ``triton_spills`` callback that runs probes and records kernel metadata."""

    def _fake_triton_spills(
        kernel: object,
        probes: Any,
        *,
        include_amd_sgpr: bool = False,
        require_kernels: Sequence[object] = (),
        allow_empty: bool = False,
    ) -> int:
        del allow_empty
        if expected_kernel is not None:
            assert kernel == expected_kernel
        if expected_require_kernels is not None:
            assert tuple(require_kernels) == tuple(expected_require_kernels)
        if expected_include_amd_sgpr is not None:
            assert include_amd_sgpr is expected_include_amd_sgpr
        probe_list = [probes] if callable(probes) else list(probes)
        assert probe_list, f"Spill probe for {kernel} launched zero probes"
        for probe in probe_list:
            probe()
        if log is not None:
            label = (
                ",".join(getattr(k, "__name__", str(k)) for k in kernel)
                if isinstance(kernel, (tuple, list))
                else getattr(kernel, "__name__", str(kernel))
            )
            log.append((label, include_amd_sgpr, len(probe_list)))
        return 0

    return _fake_triton_spills
