"""CPU tests for MoE Model C autotune stages, search spaces, spill probes, and observability."""

from __future__ import annotations

from functools import cache, partial
from typing import Any

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._moe import contracts
from scripts.autotune import engine
from scripts.autotune.moe import _harness as moe_harness
from scripts.autotune.moe import amd as amd_moe_stages
from scripts.autotune.moe import nvidia as nv_moe_stages


def _all_stage_candidates(
    defn: engine.StageDefinition[Any, Any],
    target: AcceleratorTarget,
    shape: Any,
) -> list[Any]:
    validator = engine.make_candidate_validator(defn, target)
    coarse, _ = engine.expand_coarse_space(defn.space, target, shape, validator=validator)
    refined = engine.expand_refine_space(defn.space, target, shape, coarse, validator=validator)
    return list(dict.fromkeys([*coarse, *refined]))


def _bound_spec(fn: Any) -> Any:
    """Return ``(func_name, spec)`` bound into a backend's ``partial(launch_*, spec=...)``."""
    if fn is None:
        return None
    assert isinstance(fn, partial)
    return (fn.func.__name__, fn.keywords["spec"])


def _resolve_trellis_decode_kernels(
    dp: contracts.TrellisDecodePlan,
    *,
    is_amd_hip: bool,
) -> tuple[str, str]:
    """Return ``(up_kernel_name, down_kernel_name)`` for a planned Trellis decode."""

    def _resolve_kernel_name(launch_fn: Any) -> str:
        assert isinstance(launch_fn, partial)
        fn_name = launch_fn.func.__name__
        spec = launch_fn.keywords["spec"]
        if is_amd_hip:
            if fn_name == "launch_trellis_up_swiglu":
                return "moe_trellis_int8_dot4_up_swiglu_amd_kernel"
            if fn_name == "launch_trellis_down_fused":
                return (
                    "moe_trellis_int8_dot4_down_fused_coop_amd_kernel"
                    if spec.use_coop
                    else "moe_trellis_int8_dot4_down_fused_amd_kernel"
                )
            assert fn_name == "launch_trellis_proj"
            return (
                "moe_trellis_int8_batched_amd_kernel"
                if (dp.batched and spec.kind != "1w")
                else "moe_trellis_int8_dot4_gemv_amd_kernel"
            )
        if fn_name == "launch_trellis_up_swiglu":
            return "moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel"
        if fn_name == "launch_trellis_down_fused":
            return "moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel"
        assert fn_name == "launch_trellis_proj"
        return "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel"

    up_fn = dp.launch_fused_up if dp.use_fused_up_swiglu else dp.launch_up
    dn_fn = dp.launch_fused_down if dp.use_fused_down else dp.launch_down
    return _resolve_kernel_name(up_fn), _resolve_kernel_name(dn_fn)


def _planned_dispatched_kernels(
    ops: contracts.MoEOperands,
    *,
    backend: Any,
    target: AcceleratorTarget,
) -> tuple[frozenset[str], dict[str, Any]]:
    """Return ``(kernel_names, metadata)`` dispatched by ``run_moe_ffn`` for ``ops``."""
    w = ops.weights
    rows, hidden = int(ops.input.shape[0]), int(ops.input.shape[-1])
    top_k = int(ops.topk_ids.shape[-1])
    elem_bytes = ops.input.element_size()

    if w.has_trellis:
        assert w.gate_up_block_scales is not None
        assert w.down_block_scales is not None
        num_slots = int(w.gate_up_block_scales.shape[0])
        gate_up_out = int(w.gate_up_block_scales.shape[1])
        intermediate = int(w.down_block_scales.shape[2]) * w.down_block_size
        plan = backend.plan_trellis_moe(
            contracts.TrellisMoEPlanInputs(
                target=target,
                rows=rows,
                top_k=top_k,
                num_slots=num_slots,
                active_slots_hint=ops.active_slots_hint,
                logical_dtype_supported=True,
                logical_elem_bytes=elem_bytes,
                hidden_size=hidden,
                intermediate_size=intermediate,
                gate_up_out=gate_up_out,
                up_block_size=w.gate_up_block_size,
                down_block_size=w.down_block_size,
                activation_fn=w.activation_fn,
            )
        )
        if plan.decode_plan is not None:
            dp = plan.decode_plan
            up_k, dn_k = _resolve_trellis_decode_kernels(dp, is_amd_hip=backend.is_amd_hip)
            kernels = {up_k, dn_k}
            if not dp.use_fused_up_swiglu:
                kernels.add("moe_int8_activate_quant_kernel")
            if not dp.use_fused_down:
                kernels.add("moe_m1_weighted_reduce_kernel")
            return frozenset(kernels), {
                "kind": "trellis_decode",
                "up_kernel": up_k,
                "down_kernel": dn_k,
            }
        prefill_cfg = backend.plan_int8_prefill(
            contracts.Int8PrefillInputs(
                target=target,
                chunk_rows=plan.chunk_rows,
                top_k=top_k,
                num_slots=num_slots,
                active_slots_hint=ops.active_slots_hint,
            )
        )
        gluon = backend.plan_trellis_gluon_prefill(
            contracts.TrellisGluonPrefillInputs(
                target=target,
                chunk_rows=plan.chunk_rows,
                top_k=top_k,
                num_slots=num_slots,
                active_slots_hint=ops.active_slots_hint,
                fallback_block_m=prefill_cfg.block_m,
                hidden_size=hidden,
                intermediate_size=intermediate,
                gate_up_out=gate_up_out,
                up_block_size=w.gate_up_block_size,
                down_block_size=w.down_block_size,
            )
        )
        gluon_kernel = (
            "moe_trellis_w8a8_gemm_amd_kernel"
            if backend.is_amd_hip
            else "moe_trellis_w8a8_gemm_nvidia_kernel"
        )
        up_k = (
            gluon_kernel
            if (gluon is not None and gluon.up_plan is not None)
            else "moe_int8_grouped_gemm_kernel"
        )
        dn_k = (
            gluon_kernel
            if (gluon is not None and gluon.down_plan is not None)
            else "moe_int8_grouped_gemm_kernel"
        )
        return (
            frozenset(
                {up_k, dn_k, "moe_int8_activate_quant_kernel", "moe_m1_weighted_reduce_kernel"}
            ),
            {"kind": "trellis_prefill", "up_kernel": up_k, "down_kernel": dn_k},
        )

    num_slots = int(w.gate_up_qdata.shape[0])
    gate_up_out = int(w.gate_up_qdata.shape[1])
    intermediate = int(w.down_qdata.shape[2])
    i_plan = backend.plan_int8_moe(
        contracts.Int8MoEPlanInputs(
            target=target,
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=ops.active_slots_hint,
            logical_dtype_supported=True,
            logical_elem_bytes=elem_bytes,
            hidden_size=hidden,
            intermediate_size=intermediate,
            gate_up_out=gate_up_out,
        )
    )
    if i_plan.gemv_plan is not None:
        gp = i_plan.gemv_plan
        kernels = {"moe_int8_gemv_kernel", "moe_int8_activate_quant_kernel"}
        if gp.use_fused_down:
            kernels.add("moe_int8_down_fused_kernel")
        else:
            kernels.add("moe_m1_weighted_reduce_kernel")
        return frozenset(kernels), {"kind": "int8_gemv", "batched": gp.batched}
    return (
        frozenset(
            {
                "moe_int8_grouped_gemm_kernel",
                "moe_int8_activate_quant_kernel",
                "moe_m1_weighted_reduce_kernel",
            }
        ),
        {"kind": "int8_prefill"},
    )


def _scratch_window(
    scratch_bytes: int, num_slots: int, out_f: int, in_f: int, block_n: int
) -> tuple[int, int]:
    """Mirror ``dispatch._run_prefill_int8_proj`` chunking geometry for Trellis scratch fallback."""
    slot_decoded_bytes = out_f * in_f
    if slot_decoded_bytes <= scratch_bytes:
        return min(num_slots, scratch_bytes // max(1, slot_decoded_bytes)), out_f
    raw_chunk_rows = max(1, scratch_bytes // max(1, in_f))
    n_chunk = (raw_chunk_rows // block_n) * block_n if raw_chunk_rows >= block_n else raw_chunk_rows
    return 1, n_chunk


def test_moe_stage_selection_describe_and_coverage() -> None:
    """Verify MoE stage registration, selection, --describe, and 15/15 writable coverage."""
    sm80 = AcceleratorTarget("cuda", "sm80")
    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    expected_nv = [
        "moe.int8_prefill",
        "moe.int8_gemv",
        "moe.trellis_gemv",
        "moe.trellis_gluon",
        "moe.epilogue",
        "moe.trellis_scratch_bytes",
        "moe.use_pdl",
    ]
    expected_amd = [
        "moe.int8_prefill",
        "moe.int8_gemv",
        "moe.trellis_gemv",
        "moe.trellis_gluon",
        "moe.epilogue",
        "moe.trellis_scratch_bytes",
        "moe.coop_decode",
        "moe.use_int8_accumulator_seed",
    ]
    assert [s.stage_id for s in engine.select_stages(["moe"], target=sm80)] == expected_nv
    assert [s.stage_id for s in engine.select_stages(["moe"], target=sm120)] == expected_nv
    assert [s.stage_id for s in engine.select_stages(["moe"], target=gfx1200)] == expected_amd
    assert [s.stage_id for s in engine.select_stages(["moe"], target=gfx1201)] == expected_amd

    for stage_defn, tgt, token, expected_cov in (
        (nv_moe_stages.INT8_PREFILL, sm120, "Int8PrefillConfig", "Production coverage: 3/3"),
        (nv_moe_stages.INT8_GEMV, sm120, "NvidiaInt8GemvConfig", "Production coverage: 1/1"),
        (
            nv_moe_stages.TRELLIS_GEMV,
            sm120,
            "NvidiaTrellisGemvConfig",
            "Production coverage: 12/12",
        ),
        (
            nv_moe_stages.TRELLIS_GLUON,
            sm120,
            "NvidiaTrellisGluonConfig",
            "Production coverage: 8/8",
        ),
        (nv_moe_stages.EPILOGUE, sm120, "EpilogueConfig", "Production coverage: 1/1"),
        (
            nv_moe_stages.TRELLIS_SCRATCH_BYTES,
            sm120,
            "scratch window",
            "Production coverage: 1/1",
        ),
        (nv_moe_stages.USE_PDL, sm120, "PDL", "Production coverage: 1/1"),
        (nv_moe_stages.USE_PDL, sm80, "PDL", "Production coverage: 1/1"),
        (amd_moe_stages.INT8_PREFILL, gfx1201, "Int8PrefillConfig", "Production coverage: 3/3"),
        (amd_moe_stages.INT8_GEMV, gfx1201, "AmdInt8GemvConfig", "Production coverage: 1/1"),
        (amd_moe_stages.TRELLIS_GEMV, gfx1201, "AmdTrellisGemvConfig", "Production coverage: 7/7"),
        (
            amd_moe_stages.TRELLIS_GLUON,
            gfx1201,
            "AmdTrellisGluonConfig",
            "Production coverage: 8/8",
        ),
        (amd_moe_stages.EPILOGUE, gfx1201, "EpilogueConfig", "Production coverage: 1/1"),
        (
            amd_moe_stages.TRELLIS_SCRATCH_BYTES,
            gfx1201,
            "scratch window",
            "Production coverage: 1/1",
        ),
        (amd_moe_stages.COOP_DECODE, gfx1201, "AmdCoopDecodeConfig", "Production coverage: 1/1"),
        (amd_moe_stages.USE_INT8_ACCUMULATOR_SEED, gfx1201, "seed", "Production coverage: 1/1"),
    ):
        desc = engine.describe_stage_space(stage_defn, tgt)
        assert token in desc
        assert expected_cov in desc

    cov = [row for row in engine.stage_coverage_summary() if "ops/_moe/" in row[0]]
    assert cov == [
        ("ops/_moe/_amd", "use_int8_accumulator_seed", "writable"),
        ("ops/_moe/_amd", "coop_decode", "writable"),
        ("ops/_moe/_amd", "int8_prefill", "writable"),
        ("ops/_moe/_amd", "int8_gemv", "writable"),
        ("ops/_moe/_amd", "trellis_gemv", "writable"),
        ("ops/_moe/_amd", "trellis_gluon", "writable"),
        ("ops/_moe/_amd", "epilogue", "writable"),
        ("ops/_moe/_amd", "trellis_scratch_bytes", "writable"),
        ("ops/_moe/_nvidia", "use_pdl", "writable"),
        ("ops/_moe/_nvidia", "int8_prefill", "writable"),
        ("ops/_moe/_nvidia", "int8_gemv", "writable"),
        ("ops/_moe/_nvidia", "trellis_gemv", "writable"),
        ("ops/_moe/_nvidia", "trellis_gluon", "writable"),
        ("ops/_moe/_nvidia", "epilogue", "writable"),
        ("ops/_moe/_nvidia", "trellis_scratch_bytes", "writable"),
    ]


def test_moe_autotune_spill_probes_wire_expected_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every MoE autotune stage probes its real Triton/Gluon kernels with right SGPR flag."""
    cpu = torch.device("cpu")
    orig_make = moe_harness.make_moe_fixture
    cached_make = cache(lambda dev, spec, seed=101: orig_make(dev, spec, seed=seed))
    monkeypatch.setattr(moe_harness, "make_moe_fixture", cached_make)
    monkeypatch.setattr(nv_moe_stages, "make_moe_fixture", cached_make)
    monkeypatch.setattr(amd_moe_stages, "make_moe_fixture", cached_make)
    probed: list[tuple[str, bool]] = []

    def _fake_triton_spills(
        kernel: object,
        probes: Any,
        *,
        include_amd_sgpr: bool = False,
    ) -> int:
        probed.append((getattr(kernel, "__name__", str(kernel)), include_amd_sgpr))
        for fn in probes:
            fn()
        return 0

    def _fake_run(ops: contracts.MoEOperands, *, backend: Any = None) -> torch.Tensor:
        del backend
        return ops.out if ops.out is not None else torch.empty_like(ops.input)

    monkeypatch.setattr(moe_harness, "triton_spills", _fake_triton_spills)
    monkeypatch.setattr(nv_moe_stages, "triton_spills", _fake_triton_spills)
    monkeypatch.setattr(amd_moe_stages, "triton_spills", _fake_triton_spills)
    monkeypatch.setattr(moe_harness.moe_dispatch, "run_moe_ffn", _fake_run)
    monkeypatch.setattr(nv_moe_stages.moe_dispatch, "run_moe_ffn", _fake_run)
    monkeypatch.setattr(amd_moe_stages.moe_dispatch, "run_moe_ffn", _fake_run)

    sm120 = AcceleratorTarget("cuda", "sm120")
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    expected_probes: tuple[
        tuple[engine.StageDefinition[Any, Any], AcceleratorTarget, Any, list[tuple[str, bool]]],
        ...,
    ] = (
        (nv_moe_stages.INT8_PREFILL, sm120, 16, [("moe_int8_grouped_gemm_kernel", False)]),
        (
            nv_moe_stages.INT8_GEMV,
            sm120,
            "int8_gemv",
            [("moe_int8_gemv_kernel", False), ("moe_int8_down_fused_kernel", False)],
        ),
        (
            nv_moe_stages.TRELLIS_GEMV,
            sm120,
            (False, True, 256),
            [
                ("moe_trellis_dp4a_w8a8_gemv_nvidia_kernel", False),
                ("moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel", False),
            ],
        ),
        (
            nv_moe_stages.TRELLIS_GEMV,
            sm120,
            (False, False, 256),
            [
                ("moe_trellis_dp4a_w8a8_gemv_nvidia_kernel", False),
                ("moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel", False),
            ],
        ),
        (
            nv_moe_stages.TRELLIS_GEMV,
            sm120,
            (True, False, 256),
            [("moe_trellis_dp4a_w8a8_gemv_nvidia_kernel", False)],
        ),
        (
            nv_moe_stages.TRELLIS_GLUON,
            sm120,
            (True, 32),
            [("moe_trellis_w8a8_gemm_nvidia_kernel", False)],
        ),
        (
            nv_moe_stages.EPILOGUE,
            sm120,
            "epilogue",
            [("moe_m1_weighted_reduce_kernel", False), ("moe_int8_activate_quant_kernel", False)],
        ),
        (
            nv_moe_stages.TRELLIS_SCRATCH_BYTES,
            sm120,
            "trellis_scratch_bytes",
            [("moe_int8_grouped_gemm_kernel", False)],
        ),
        (
            nv_moe_stages.USE_PDL,
            sm120,
            "use_pdl",
            [
                ("moe_trellis_dp4a_w8a8_up_swiglu_nvidia_kernel", False),
                ("moe_trellis_dp4a_w8a8_down_fused_nvidia_kernel", False),
            ],
        ),
        (amd_moe_stages.INT8_PREFILL, gfx1201, 48, [("moe_int8_grouped_gemm_kernel", True)]),
        (
            amd_moe_stages.INT8_GEMV,
            gfx1201,
            "int8_gemv",
            [("moe_int8_gemv_kernel", True), ("moe_int8_down_fused_kernel", True)],
        ),
        (
            amd_moe_stages.TRELLIS_GEMV,
            gfx1201,
            (False, 256, 4),
            [
                ("moe_trellis_int8_dot4_gemv_amd_kernel", True),
                ("moe_trellis_int8_dot4_down_fused_amd_kernel", True),
            ],
        ),
        (
            amd_moe_stages.TRELLIS_GEMV,
            gfx1201,
            (True, 256, 4),
            [("moe_trellis_int8_batched_amd_kernel", True)],
        ),
        (
            amd_moe_stages.TRELLIS_GLUON,
            gfx1201,
            (True, 24),
            [("moe_trellis_w8a8_gemm_amd_kernel", True)],
        ),
        (
            amd_moe_stages.EPILOGUE,
            gfx1201,
            "epilogue",
            [("moe_m1_weighted_reduce_kernel", True), ("moe_int8_activate_quant_kernel", True)],
        ),
        (
            amd_moe_stages.TRELLIS_SCRATCH_BYTES,
            gfx1201,
            "trellis_scratch_bytes",
            [("moe_int8_grouped_gemm_kernel", True)],
        ),
        (
            amd_moe_stages.COOP_DECODE,
            gfx1201,
            "coop_decode",
            [
                ("moe_trellis_int8_dot4_up_swiglu_amd_kernel", True),
                ("moe_trellis_int8_dot4_down_fused_coop_amd_kernel", True),
            ],
        ),
        (
            amd_moe_stages.USE_INT8_ACCUMULATOR_SEED,
            gfx1201,
            "use_int8_accumulator_seed",
            [("moe_int8_grouped_gemm_kernel", True)],
        ),
    )

    for stage_defn, target, shape, exp_list in expected_probes:
        probed.clear()
        harness = stage_defn.prepare(cpu, target)
        assert harness.spills is not None
        assert stage_defn.prod_cfg is not None
        arch_table = stage_defn.tuning.resolve_arch_tuning(target)  # type: ignore[union-attr]
        prod = stage_defn.prod_cfg(arch_table, shape)
        assert harness.spills(shape, prod) == 0
        assert probed == exp_list, (stage_defn.stage_id, shape, probed)


def test_all_moe_spill_probes_match_dispatched_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every spill probe across all 15 MoE stages launches its probed kernel."""
    cpu = torch.device("cpu")
    orig_make = moe_harness.make_moe_fixture
    cached_make = cache(lambda dev, spec, seed=101: orig_make(dev, spec, seed=seed))
    monkeypatch.setattr(moe_harness, "make_moe_fixture", cached_make)
    monkeypatch.setattr(nv_moe_stages, "make_moe_fixture", cached_make)
    monkeypatch.setattr(amd_moe_stages, "make_moe_fixture", cached_make)

    nv_stages: tuple[engine.StageDefinition[Any, Any], ...] = (
        nv_moe_stages.INT8_PREFILL,
        nv_moe_stages.INT8_GEMV,
        nv_moe_stages.TRELLIS_GEMV,
        nv_moe_stages.TRELLIS_GLUON,
        nv_moe_stages.EPILOGUE,
        nv_moe_stages.TRELLIS_SCRATCH_BYTES,
        nv_moe_stages.USE_PDL,
    )
    amd_stages: tuple[engine.StageDefinition[Any, Any], ...] = (
        amd_moe_stages.INT8_PREFILL,
        amd_moe_stages.INT8_GEMV,
        amd_moe_stages.TRELLIS_GEMV,
        amd_moe_stages.TRELLIS_GLUON,
        amd_moe_stages.EPILOGUE,
        amd_moe_stages.TRELLIS_SCRATCH_BYTES,
        amd_moe_stages.COOP_DECODE,
        amd_moe_stages.USE_INT8_ACCUMULATOR_SEED,
    )
    target_groups: tuple[
        tuple[AcceleratorTarget, tuple[engine.StageDefinition[Any, Any], ...]], ...
    ] = (
        (AcceleratorTarget("cuda", "sm80"), nv_stages),
        (AcceleratorTarget("cuda", "sm120"), nv_stages),
        (AcceleratorTarget("hip", "gfx1200"), amd_stages),
        (AcceleratorTarget("hip", "gfx1201"), amd_stages),
    )

    for target, stages in target_groups:
        probe_records: list[tuple[str, frozenset[str], dict[str, Any]]] = []
        active_calls: list[tuple[frozenset[str], dict[str, Any]]] = []

        def _capture_run(
            ops: contracts.MoEOperands,
            *,
            backend: Any = None,
            _t: AcceleratorTarget = target,
            _calls: list[tuple[frozenset[str], dict[str, Any]]] = active_calls,
        ) -> torch.Tensor:
            assert backend is not None
            _calls.append(_planned_dispatched_kernels(ops, backend=backend, target=_t))
            return ops.out if ops.out is not None else torch.empty_like(ops.input)

        def _capture_spills(
            kernel: object,
            probes: Any,
            *,
            include_amd_sgpr: bool = False,
            _records: list[tuple[str, frozenset[str], dict[str, Any]]] = probe_records,
            _calls: list[tuple[frozenset[str], dict[str, Any]]] = active_calls,
        ) -> int:
            del include_amd_sgpr
            kernel_name = getattr(kernel, "__name__", str(kernel))
            for fn in probes:
                _calls.clear()
                fn()
                assert len(_calls) == 1
                dispatched, meta = _calls[0]
                _records.append((kernel_name, dispatched, meta))
            return 0

        monkeypatch.setattr(moe_harness, "triton_spills", _capture_spills)
        monkeypatch.setattr(nv_moe_stages, "triton_spills", _capture_spills)
        monkeypatch.setattr(amd_moe_stages, "triton_spills", _capture_spills)
        monkeypatch.setattr(moe_harness.moe_dispatch, "run_moe_ffn", _capture_run)
        monkeypatch.setattr(nv_moe_stages.moe_dispatch, "run_moe_ffn", _capture_run)
        monkeypatch.setattr(amd_moe_stages.moe_dispatch, "run_moe_ffn", _capture_run)

        for stage_defn in stages:
            harness = stage_defn.prepare(cpu, target)
            assert harness.spills is not None
            for shape in stage_defn.resolve_shapes(target):
                for cand in _all_stage_candidates(stage_defn, target, shape):
                    probe_records.clear()
                    assert harness.spills(shape, cand) == 0
                    assert probe_records, (target.architecture, stage_defn.stage_id, shape, cand)
                    for probed_kernel, dispatched, meta in probe_records:
                        assert probed_kernel in dispatched, (
                            f"{target.architecture} {stage_defn.stage_id} shape={shape} "
                            f"cand={cand}: spill probe expects {probed_kernel!r}, but fixture "
                            f"dispatched {sorted(dispatched)!r}"
                        )
                        # Verify NVIDIA unbatched probes exercise the exact projection under tuning.
                        if stage_defn is nv_moe_stages.TRELLIS_GEMV and not shape[0]:
                            is_down = shape[1]
                            if probed_kernel == "moe_trellis_dp4a_w8a8_gemv_nvidia_kernel":
                                expected = meta["down_kernel"] if is_down else meta["up_kernel"]
                                assert expected == probed_kernel
                    # Verify INT8 GEMV probes both unbatched and batched specializations.
                    if stage_defn in (nv_moe_stages.INT8_GEMV, amd_moe_stages.INT8_GEMV):
                        batched_modes = {
                            meta["batched"]
                            for pk, _, meta in probe_records
                            if pk == "moe_int8_gemv_kernel"
                        }
                        assert batched_modes == {False, True}, (
                            f"{target.architecture} {stage_defn.stage_id} cand={cand}: "
                            f"expected both unbatched and batched moe_int8_gemv_kernel probes, "
                            f"got {batched_modes!r}"
                        )


def _capture_moe_plan_signature(
    ops: contracts.MoEOperands,
    *,
    backend: Any,
    target: AcceleratorTarget,
) -> tuple[Any, ...]:
    """Build a hashable tuple capturing only branch-active planner outputs observable on ``ops``."""
    w = ops.weights
    rows, hidden = int(ops.input.shape[0]), int(ops.input.shape[-1])
    top_k = int(ops.topk_ids.shape[-1])
    use_pdl = backend.use_pdl(target)
    elem_bytes = ops.input.element_size()

    if w.has_trellis:
        assert w.gate_up_block_scales is not None
        assert w.down_block_scales is not None
        num_slots = int(w.gate_up_block_scales.shape[0])
        gate_up_out = int(w.gate_up_block_scales.shape[1])
        intermediate = int(w.down_block_scales.shape[2]) * w.down_block_size
        plan = backend.plan_trellis_moe(
            contracts.TrellisMoEPlanInputs(
                target=target,
                rows=rows,
                top_k=top_k,
                num_slots=num_slots,
                active_slots_hint=ops.active_slots_hint,
                logical_dtype_supported=True,
                logical_elem_bytes=elem_bytes,
                hidden_size=hidden,
                intermediate_size=intermediate,
                gate_up_out=gate_up_out,
                up_block_size=w.gate_up_block_size,
                down_block_size=w.down_block_size,
                activation_fn=w.activation_fn,
            )
        )
        if plan.decode_plan is not None:
            dp = plan.decode_plan
            active_up = _bound_spec(dp.launch_fused_up if dp.use_fused_up_swiglu else dp.launch_up)
            active_dn = _bound_spec(dp.launch_fused_down if dp.use_fused_down else dp.launch_down)
            extra: list[Any] = [active_up, active_dn, dp.use_pdl]
            if backend.is_amd_hip:
                extra.append(
                    backend.resolve_trellis_up_swiglu_grid_n(target, intermediate, rows * top_k)
                )
            return ("trellis_decode", plan.chunk_rows, dp.batched, dp.use_fused_down, tuple(extra))
        prefill_cfg = backend.plan_int8_prefill(
            contracts.Int8PrefillInputs(
                target=target,
                chunk_rows=plan.chunk_rows,
                top_k=top_k,
                num_slots=num_slots,
                active_slots_hint=ops.active_slots_hint,
            )
        )
        gluon = backend.plan_trellis_gluon_prefill(
            contracts.TrellisGluonPrefillInputs(
                target=target,
                chunk_rows=plan.chunk_rows,
                top_k=top_k,
                num_slots=num_slots,
                active_slots_hint=ops.active_slots_hint,
                fallback_block_m=prefill_cfg.block_m,
                hidden_size=hidden,
                intermediate_size=intermediate,
                gate_up_out=gate_up_out,
                up_block_size=w.gate_up_block_size,
                down_block_size=w.down_block_size,
            )
        )
        up_spec = (
            None if (gluon is None or gluon.up_plan is None) else _bound_spec(gluon.up_plan.launch)
        )
        dn_spec = (
            None
            if (gluon is None or gluon.down_plan is None)
            else _bound_spec(gluon.down_plan.launch)
        )
        scratch_bytes = backend.trellis_scratch_bytes(target)
        up_scratch = (
            None
            if up_spec is not None
            else _scratch_window(scratch_bytes, num_slots, gate_up_out, hidden, prefill_cfg.block_n)
        )
        dn_scratch = (
            None
            if dn_spec is not None
            else _scratch_window(
                scratch_bytes, num_slots, hidden, intermediate, prefill_cfg.block_n
            )
        )
        epilogue = backend.epilogue_config(target)
        reduce_warps = contracts.select_weighted_reduce_num_warps(
            use_compact_map=True, prefill_warps=epilogue.weighted_reduce_prefill_warps
        )
        act_sched = contracts.select_int8_activate_schedule(
            intermediate,
            use_compact_map=True,
            prefill_narrow_warps=epilogue.activate_prefill_narrow_warps,
        )
        return (
            "trellis_prefill",
            plan.chunk_rows,
            up_spec,
            dn_spec,
            up_scratch,
            dn_scratch,
            reduce_warps,
            act_sched,
            use_pdl,
        )

    num_slots = int(w.gate_up_qdata.shape[0])
    gate_up_out = int(w.gate_up_qdata.shape[1])
    intermediate = int(w.down_qdata.shape[2])
    i_plan = backend.plan_int8_moe(
        contracts.Int8MoEPlanInputs(
            target=target,
            rows=rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=ops.active_slots_hint,
            logical_dtype_supported=True,
            logical_elem_bytes=elem_bytes,
            hidden_size=hidden,
            intermediate_size=intermediate,
            gate_up_out=gate_up_out,
        )
    )
    if i_plan.gemv_plan is not None:
        return ("int8_gemv", i_plan.chunk_rows, i_plan.gemv_plan, use_pdl)
    prefill_cfg = backend.plan_int8_prefill(
        contracts.Int8PrefillInputs(
            target=target,
            chunk_rows=i_plan.chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=ops.active_slots_hint,
        )
    )
    accum_seed = backend.int8_accumulator_seed(target, hidden, 64)
    epilogue = backend.epilogue_config(target)
    reduce_warps = contracts.select_weighted_reduce_num_warps(
        use_compact_map=True, prefill_warps=epilogue.weighted_reduce_prefill_warps
    )
    act_sched = contracts.select_int8_activate_schedule(
        intermediate,
        use_compact_map=True,
        prefill_narrow_warps=epilogue.activate_prefill_narrow_warps,
    )
    return (
        "int8_prefill",
        i_plan.chunk_rows,
        prefill_cfg,
        accum_seed,
        reduce_warps,
        act_sched,
        use_pdl,
    )


def test_moe_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every MoE autotune stage distinguishes all active candidates across all 7 GPUs."""
    cpu = torch.device("cpu")
    orig_make = moe_harness.make_moe_fixture
    cached_make = cache(lambda dev, spec, seed=101: orig_make(dev, spec, seed=seed))
    monkeypatch.setattr(moe_harness, "make_moe_fixture", cached_make)
    monkeypatch.setattr(nv_moe_stages, "make_moe_fixture", cached_make)
    monkeypatch.setattr(amd_moe_stages, "make_moe_fixture", cached_make)
    nv_stages = (
        nv_moe_stages.INT8_PREFILL,
        nv_moe_stages.INT8_GEMV,
        nv_moe_stages.TRELLIS_GEMV,
        nv_moe_stages.TRELLIS_GLUON,
        nv_moe_stages.EPILOGUE,
        nv_moe_stages.TRELLIS_SCRATCH_BYTES,
        nv_moe_stages.USE_PDL,
    )
    amd_stages = (
        amd_moe_stages.INT8_PREFILL,
        amd_moe_stages.INT8_GEMV,
        amd_moe_stages.TRELLIS_GEMV,
        amd_moe_stages.TRELLIS_GLUON,
        amd_moe_stages.EPILOGUE,
        amd_moe_stages.TRELLIS_SCRATCH_BYTES,
        amd_moe_stages.COOP_DECODE,
        amd_moe_stages.USE_INT8_ACCUMULATOR_SEED,
    )
    targets = (
        (AcceleratorTarget("cuda", "sm80"), nv_stages),
        (AcceleratorTarget("cuda", "sm86"), nv_stages),
        (AcceleratorTarget("cuda", "sm89"), nv_stages),
        (AcceleratorTarget("cuda", "sm120"), nv_stages),
        (AcceleratorTarget("cuda", "sm121"), nv_stages),
        (AcceleratorTarget("hip", "gfx1200"), amd_stages),
        (AcceleratorTarget("hip", "gfx1201"), amd_stages),
    )

    for target, stages in targets:
        captured: list[Any] = []

        def _capture_run(
            ops: contracts.MoEOperands,
            *,
            backend: Any = None,
            _t: AcceleratorTarget = target,
            _out: list[Any] = captured,
        ) -> torch.Tensor:
            assert backend is not None
            _out.append(_capture_moe_plan_signature(ops, backend=backend, target=_t))
            return ops.out if ops.out is not None else torch.empty_like(ops.input)

        monkeypatch.setattr(moe_harness.moe_dispatch, "run_moe_ffn", _capture_run)

        for stage_defn in stages:
            shapes = stage_defn.resolve_shapes(target)
            for shape in shapes:
                all_cands = _all_stage_candidates(stage_defn, target, shape)
                assert all_cands, (target.architecture, stage_defn.stage_id, shape)
                runners = stage_defn.prepare(cpu, target).runners(shape)
                assert not callable(runners)
                sigs: dict[Any, tuple[Any, ...]] = {}
                for cand in all_cands:
                    captured.clear()
                    for runner in runners:
                        runner(cand)
                    sigs[cand] = tuple(captured)
                assert len(set(sigs.values())) == len(all_cands), (
                    target.architecture,
                    stage_defn.stage_id,
                    shape,
                    len(set(sigs.values())),
                    len(all_cands),
                )
