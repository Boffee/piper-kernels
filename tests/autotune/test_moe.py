"""CPU tests for V2 MoE and MoE router autotune stages, spill probes, and observability."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, partial
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from piper_kernels._triton._amd.accumulator_seed import GFX1201_INT8_ACCUMULATOR_SEED
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import TileConfig, WarpTileConfig
from piper_kernels.ops._linear.convrot.trellis.contracts import default_w8a8_scratch_budget
from piper_kernels.ops._moe import contracts
from piper_kernels.ops._moe_router.contracts import MoERouterInputs
from scripts.autotune import engine
from scripts.autotune.moe import _harness as moe_harness
from scripts.autotune.moe import amd as amd_moe_stages
from scripts.autotune.moe import nvidia as nv_moe_stages
from scripts.autotune.moe_router import _harness as router_harness
from scripts.autotune.moe_router import amd as amd_router_stages
from scripts.autotune.moe_router import nvidia as nv_router_stages

from ._helpers import (
    all_stage_candidates,
    assert_stage_distinguishes_all_candidates,
    assert_stage_roundtrip,
    make_fake_triton_spills,
)


def _bound_spec(fn: Any) -> Any:
    """Return ``(func_name, spec)`` bound into a backend's ``partial(launch_*, spec=...)``."""
    if fn is None:
        return None
    assert isinstance(fn, partial)
    return (fn.func.__name__, fn.keywords["spec"])


@dataclass(frozen=True, slots=True)
class _PlannedMoE:
    kind: str
    plan: Any
    num_slots: int
    gate_up_out: int
    hidden: int
    intermediate: int
    rows: int
    top_k: int
    prefill_cfg: Any = None
    gluon: Any = None


def _plan_moe_operands(
    ops: contracts.MoEOperands,
    *,
    backend: Any,
    target: AcceleratorTarget,
) -> _PlannedMoE:
    """Run the MoE backend planners matching ``run_moe_ffn`` for ``ops``."""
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
                activation_fn=w.activation.name,
            )
        )
        if plan.decode_plan is not None:
            return _PlannedMoE(
                "trellis_decode", plan, num_slots, gate_up_out, hidden, intermediate, rows, top_k
            )
        prefill_cfg = backend.plan_int8_prefill(
            contracts.Int8PrefillInputs(
                target=target,
                chunk_rows=plan.chunk_rows,
                top_k=top_k,
                num_slots=num_slots,
                active_slots_hint=ops.active_slots_hint,
                hidden_size=hidden,
                intermediate_size=intermediate,
                gate_up_out=gate_up_out,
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
        return _PlannedMoE(
            "trellis_prefill",
            plan,
            num_slots,
            gate_up_out,
            hidden,
            intermediate,
            rows,
            top_k,
            prefill_cfg=prefill_cfg,
            gluon=gluon,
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
        return _PlannedMoE(
            "int8_gemv", i_plan, num_slots, gate_up_out, hidden, intermediate, rows, top_k
        )
    prefill_cfg = backend.plan_int8_prefill(
        contracts.Int8PrefillInputs(
            target=target,
            chunk_rows=i_plan.chunk_rows,
            top_k=top_k,
            num_slots=num_slots,
            active_slots_hint=ops.active_slots_hint,
            hidden_size=hidden,
            intermediate_size=intermediate,
            gate_up_out=gate_up_out,
        )
    )
    return _PlannedMoE(
        "int8_prefill",
        i_plan,
        num_slots,
        gate_up_out,
        hidden,
        intermediate,
        rows,
        top_k,
        prefill_cfg=prefill_cfg,
    )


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
                return "moe_trellis_int8_dot4_up_lds_amd_kernel"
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
                else (
                    "moe_trellis_int8_dot4_up_lds_amd_kernel"
                    if spec.kind == "m1_up_lds"
                    else "moe_trellis_int8_dot4_gemv_amd_kernel"
                )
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
    planned = _plan_moe_operands(ops, backend=backend, target=target)
    if planned.kind == "trellis_decode":
        dp = planned.plan.decode_plan
        up_k, dn_k = _resolve_trellis_decode_kernels(dp, is_amd_hip=target.is_amd_hip)
        kernels = {up_k, dn_k}
        if not dp.use_fused_up_swiglu:
            kernels.add("moe_int8_activate_quant_kernel")
        if not dp.use_fused_down:
            kernels.add("moe_m1_weighted_reduce_kernel")
        return frozenset(kernels), {
            "kind": "trellis_decode",
            "up_kernel": up_k,
            "down_kernel": dn_k,
            "rows": planned.rows,
            "top_k": planned.top_k,
            "has_row_offsets": ops.weights.down_row_offsets is not None,
            "has_slot_map": ops.expert_to_slot is not None,
            "accumulate": ops.accumulate,
        }
    if planned.kind == "trellis_prefill":
        gluon = planned.gluon
        gluon_kernel = (
            "moe_trellis_w8a8_gemm_amd_kernel"
            if target.is_amd_hip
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
    if planned.kind == "int8_gemv":
        gp = planned.plan.gemv_plan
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


def _patch_moe_cpu_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    meta = torch.device("meta")
    orig_make = moe_harness.make_moe_fixture

    @cache
    def _cached_meta_make(
        _dev: torch.device, spec: moe_harness.MoEWorkloadSpec, seed: int = 101
    ) -> contracts.MoEOperands:
        return orig_make(meta, spec, seed=seed)

    monkeypatch.setattr(moe_harness, "make_moe_fixture", _cached_meta_make)
    monkeypatch.setattr(
        moe_harness,
        "ColdWeightRing",
        lambda *_a, **_kw: SimpleNamespace(views=lambda t, **_kw: (t,)),
    )


def _assert_stage_spill_coverage(
    stage_defn: Any,
    cand: Any,
    expected_seeds: set[int],
    probe_records: list[tuple[frozenset[str] | None, frozenset[str], dict[str, Any]]],
) -> None:
    all_dispatched: set[str] = set()
    req_kernels: frozenset[str] | None = None
    for filter_names, dispatched, _meta in probe_records:
        assert dispatched
        all_dispatched.update(dispatched)
        if filter_names is not None:
            req_kernels = filter_names
            assert filter_names & dispatched
    if req_kernels is not None:
        assert req_kernels <= all_dispatched
    if stage_defn.stage_id == "moe.int8_gemm":
        assert {m["aligned_nk"] for _, _, m in probe_records} == {True, False}
        assert {m["seed"] for _, _, m in probe_records} == expected_seeds
        assert {m["gather_free"] for _, _, m in probe_records} == {True, False}
        assert {m["slot_window"] for _, _, m in probe_records} == {True, False}
    elif stage_defn.stage_id == "moe.weighted_reduce":
        assert {m["use_compact_map"] for _, _, m in probe_records} == {True, False}
        assert {m["top_k"] for _, _, m in probe_records} == {2, 8, 17}
        assert {m["accumulate"] for _, _, m in probe_records} == {False, True}
    elif stage_defn is nv_moe_stages.TRELLIS_GEMM:
        assert isinstance(cand, WarpTileConfig)
        probed_modes = {
            (
                m["bs"],
                m["block_k"],
                m["maxnreg"],
                m["has_row_offsets"],
                m["gather_free"],
                m["out_dtype"],
            )
            for _, _, m in probe_records
        }
        assert probed_modes == {
            (
                bs,
                128 if bs in (128, 256) else 64,
                cand.maxnreg if bs == 256 else None,
                hro,
                gf,
                torch.bfloat16 if gf else torch.float32,
            )
            for bs in (256, 128, 64)
            for hro in (True, False)
            for gf in (False, True)
        }
    elif stage_defn is nv_moe_stages.TRELLIS_DOWN_FUSED:
        assert {(m["top_k"], m["has_row_offsets"]) for _, _, m in probe_records} == {
            (tk, hro) for tk in (8, 9, 6) for hro in (False, True)
        }
        assert all(m["has_slot_map"] and m["accumulate"] for _, _, m in probe_records)
    elif stage_defn is nv_moe_stages.TRELLIS_GEMV_BATCHED:
        assert {2, 4} <= {m["rows"] for _, _, m in probe_records}
        assert {m["has_row_offsets"] for _, _, m in probe_records} == {False, True}
    elif stage_defn is amd_moe_stages.TRELLIS_GEMV_BATCHED:
        assert max(m["rows"] for _, _, m in probe_records) >= 8
        assert {m["has_row_offsets"] for _, _, m in probe_records} == {False, True}
    elif stage_defn is amd_moe_stages.TRELLIS_GEMM:
        assert {m["seed"] for _, _, m in probe_records} == expected_seeds
        assert {m["bs"] for _, _, m in probe_records} == {64, 128, 256}
        assert {m["has_row_offsets"] for _, _, m in probe_records} == {True, False}
        assert {m["gather_free"] for _, _, m in probe_records} == {True, False}


def test_all_moe_spill_probes_match_dispatched_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every spill probe across all V2 MoE stages launches its kernel with right SGPR."""
    cpu = torch.device("cpu")
    _patch_moe_cpu_mocks(monkeypatch)
    targets = (
        AcceleratorTarget("cuda", "sm80"),
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("hip", "gfx1200"),
        AcceleratorTarget("hip", "gfx1201"),
    )

    for target in targets:
        stages = engine.select_stages(["moe"], target=target)
        probe_records: list[tuple[frozenset[str] | None, frozenset[str], dict[str, Any]]] = []
        active_calls: list[tuple[frozenset[str], dict[str, Any]]] = []
        is_amd = target.backend == "hip"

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
            require_kernels: Any = (),
            _is_amd: bool = is_amd,
            _records: list[tuple[frozenset[str] | None, frozenset[str], dict[str, Any]]] = (
                probe_records
            ),
            _calls: list[tuple[frozenset[str], dict[str, Any]]] = active_calls,
        ) -> int:
            del require_kernels
            assert include_amd_sgpr is _is_amd
            filter_names = (
                None
                if kernel is None
                else frozenset(
                    getattr(k, "__name__", str(k))
                    for k in (kernel if isinstance(kernel, (tuple, list)) else (kernel,))
                )
            )
            for fn in probes:
                _calls.clear()
                fn()
                assert len(_calls) == 1
                dispatched, meta = _calls[0]
                _records.append((filter_names, dispatched, meta))
            return 0

        def _fake_int8_grouped_probe(
            ops: Any,
            *,
            schedule: Any,
            accumulator_seed: int = 0,
            gather_free: bool = True,
            slot_window: bool = False,
            output: Any = None,
            _calls: list[tuple[frozenset[str], dict[str, Any]]] = active_calls,
        ) -> None:
            _calls.append(
                (
                    frozenset({"moe_int8_grouped_gemm_kernel"}),
                    {
                        "kind": "int8_gemm",
                        "schedule": schedule,
                        "aligned_nk": (
                            ops.out_features % schedule.block_n == 0
                            and ops.in_features % schedule.block_k == 0
                        ),
                        "seed": accumulator_seed,
                        "gather_free": gather_free,
                        "slot_window": slot_window,
                        "out_dtype": (ops.output if output is None else output).dtype,
                    },
                )
            )

        def _fake_weighted_reduce(
            *_a: Any,
            top_k: int,
            accumulate: bool,
            num_warps: int = 4,
            use_compact_map: bool = False,
            _calls: list[tuple[frozenset[str], dict[str, Any]]] = active_calls,
            **_kw: Any,
        ) -> None:
            _calls.append(
                (
                    frozenset({"moe_m1_weighted_reduce_kernel"}),
                    {
                        "kind": "weighted_reduce",
                        "top_k": top_k,
                        "accumulate": accumulate,
                        "num_warps": num_warps,
                        "use_compact_map": use_compact_map,
                    },
                )
            )

        monkeypatch.setattr(engine, "triton_spills", _capture_spills)
        monkeypatch.setattr(moe_harness.moe_dispatch, "run_moe_ffn", _capture_run)
        monkeypatch.setattr(moe_harness, "launch_int8_grouped_probe", _fake_int8_grouped_probe)
        monkeypatch.setattr(moe_harness.moe_launch, "launch_weighted_reduce", _fake_weighted_reduce)
        monkeypatch.setattr(
            nv_moe_stages.nv_backend,
            "launch_trellis_gluon",
            lambda ops, *, spec, _calls=active_calls: _calls.append(
                (
                    frozenset({"moe_trellis_w8a8_gemm_nvidia_kernel"}),
                    {
                        "kind": "trellis_gemm",
                        "bs": spec.block_size,
                        "block_k": spec.block_k,
                        "maxnreg": spec.maxnreg,
                        "gather_free": ops.gather_free,
                        "has_row_offsets": ops.weight.row_offsets is not None,
                        "out_dtype": ops.output.dtype,
                    },
                )
            ),
        )
        monkeypatch.setattr(
            amd_moe_stages.amd_backend,
            "launch_trellis_gluon",
            lambda ops, *, spec, _calls=active_calls: _calls.append(
                (
                    frozenset({"moe_trellis_w8a8_gemm_amd_kernel"}),
                    {
                        "kind": "trellis_gemm",
                        "bs": spec.block_size,
                        "block_k": spec.block_k,
                        "seed": ops.accumulator_seed,
                        "gather_free": ops.gather_free,
                        "has_row_offsets": ops.weight.row_offsets is not None,
                        "out_dtype": ops.output.dtype,
                    },
                )
            ),
        )

        expected_seeds = (
            {0, GFX1201_INT8_ACCUMULATOR_SEED} if target.architecture == "gfx1201" else {0}
        )
        for stage_defn in stages:
            harness = stage_defn.prepare(cpu, target)
            assert harness.spills is not None
            for shape in stage_defn.resolve_shapes(target):
                for cand in all_stage_candidates(stage_defn, target, shape):
                    probe_records.clear()
                    assert harness.spills(shape, cand) == 0
                    assert probe_records, (target.architecture, stage_defn.stage_id, shape, cand)
                    _assert_stage_spill_coverage(stage_defn, cand, expected_seeds, probe_records)


def _capture_moe_plan_signature(
    ops: contracts.MoEOperands,
    *,
    backend: Any,
    target: AcceleratorTarget,
) -> tuple[Any, ...]:
    """Build a hashable tuple capturing only branch-active planner outputs observable on ``ops``."""
    planned = _plan_moe_operands(ops, backend=backend, target=target)
    use_pdl = backend.use_pdl(target)

    if planned.kind == "trellis_decode":
        dp = planned.plan.decode_plan
        active_up = _bound_spec(dp.launch_fused_up if dp.use_fused_up_swiglu else dp.launch_up)
        active_dn = _bound_spec(dp.launch_fused_down if dp.use_fused_down else dp.launch_down)
        return (
            "trellis_decode",
            planned.plan.chunk_rows,
            dp.batched,
            dp.use_fused_down,
            (active_up, active_dn, dp.use_pdl),
        )
    if planned.kind == "trellis_prefill":
        gluon = planned.gluon
        prefill_cfg = planned.prefill_cfg
        up_spec = (
            None if (gluon is None or gluon.up_plan is None) else _bound_spec(gluon.up_plan.launch)
        )
        dn_spec = (
            None
            if (gluon is None or gluon.down_plan is None)
            else _bound_spec(gluon.down_plan.launch)
        )
        scratch_bytes = default_w8a8_scratch_budget(target=target)
        up_scratch = (
            None
            if up_spec is not None
            else _scratch_window(
                scratch_bytes,
                planned.num_slots,
                planned.gate_up_out,
                planned.hidden,
                prefill_cfg.block_n,
            )
        )
        dn_scratch = (
            None
            if dn_spec is not None
            else _scratch_window(
                scratch_bytes,
                planned.num_slots,
                planned.hidden,
                planned.intermediate,
                prefill_cfg.block_n,
            )
        )
        reduce_warps = backend.weighted_reduce_warps(target)
        return (
            "trellis_prefill",
            planned.plan.chunk_rows,
            up_spec,
            dn_spec,
            up_scratch,
            dn_scratch,
            reduce_warps,
            use_pdl,
        )
    if planned.kind == "int8_gemv":
        return ("int8_gemv", planned.plan.chunk_rows, planned.plan.gemv_plan, use_pdl)

    accum_seed = backend.int8_accumulator_seed(target, planned.hidden, 64)
    reduce_warps = backend.weighted_reduce_warps(target)
    return (
        "int8_prefill",
        planned.plan.chunk_rows,
        planned.prefill_cfg,
        accum_seed,
        reduce_warps,
        use_pdl,
    )


def test_moe_autotune_stages_roundtrip_and_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every V2 MoE stage round-trips and distinguishes all candidates across all 7 GPUs."""
    cpu = torch.device("cpu")
    _patch_moe_cpu_mocks(monkeypatch)
    targets = (
        AcceleratorTarget("cuda", "sm80"),
        AcceleratorTarget("cuda", "sm86"),
        AcceleratorTarget("cuda", "sm89"),
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("cuda", "sm121"),
        AcceleratorTarget("hip", "gfx1200"),
        AcceleratorTarget("hip", "gfx1201"),
    )

    for target in targets:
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
        monkeypatch.setattr(
            moe_harness.moe_launch,
            "launch_weighted_reduce",
            lambda *_a, num_warps=4, use_compact_map=False, _out=captured, **_kw: _out.append(
                ("weighted_reduce", num_warps, use_compact_map)
            ),
        )
        monkeypatch.setattr(
            moe_harness,
            "launch_int8_grouped_probe",
            lambda _ops, *, schedule, accumulator_seed=0, _out=captured, **_kw: _out.append(
                ("int8_gemm", schedule, accumulator_seed)
            ),
        )
        monkeypatch.setattr(
            nv_moe_stages.nv_backend,
            "launch_trellis_gluon",
            lambda _ops, *, spec, _out=captured: _out.append(("trellis_gemm", spec)),
        )
        monkeypatch.setattr(
            amd_moe_stages.amd_backend,
            "launch_trellis_gluon",
            lambda _ops, *, spec, _out=captured: _out.append(("trellis_gemm", spec)),
        )

        for stage_defn in engine.select_stages(["moe"], target=target):
            assert_stage_roundtrip(stage_defn, target)
            assert_stage_distinguishes_all_candidates(stage_defn, target, captured, device=cpu)


def test_moe_wave_schedule_exact_wave_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TRELLIS_GEMM benchmarks exact-wave zero-tail geometry and rotates ColdWeightRing."""
    calls: list[tuple[tuple[int, ...], tuple[int, ...], int, bool, int, int | None, int]] = []
    monkeypatch.setattr(engine, "is_benchmarking", lambda: True)
    monkeypatch.setattr(moe_harness, "device_multiprocessor_count", lambda _dev: 170)
    monkeypatch.setattr(
        moe_harness,
        "ColdWeightRing",
        lambda *_a, **_kw: SimpleNamespace(views=lambda t, **_kw: (t, t.clone())),
    )
    monkeypatch.setattr(
        nv_moe_stages.nv_backend,
        "launch_trellis_gluon",
        lambda ops, *, spec: calls.append(
            (
                tuple(ops.x_q.shape),
                tuple(ops.output.shape),
                ops.buckets.max_tiles,
                ops.weight.row_offsets is not None,
                spec.block_k,
                spec.maxnreg,
                ops.weight.qdata.data_ptr(),
            )
        ),
    )
    harness = nv_moe_stages.TRELLIS_GEMM.prepare(
        torch.device("cpu"), AcceleratorTarget("cuda", "sm120")
    )
    runners = harness.runners((32, 64))
    assert not callable(runners)
    assert len(runners) == 1
    runners[0](WarpTileConfig(32, 64, 128, 2, 4, maxnreg=128))
    # 12 * 170 = 2040 CTAs -> gcd(2040, 8) = 8 slots x 255 N-tiles (255 * 64 = 16320) = 2040 CTAs.
    assert [c[:-1] for c in calls] == [((256, 2048), (256, 16320), 8, True, 128, 128)] * 2
    assert len({c[-1] for c in calls}) == 2


def test_moe_wave_calibrator_probes_int8_and_trellis_with_gfx1201_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise INT8_GEMM and TRELLIS_GEMM wave calibrators on CPU including gfx1201 K=4096 seed."""
    meta = torch.device("meta")
    monkeypatch.setattr(moe_harness, "device_multiprocessor_count", lambda _dev: 32)
    monkeypatch.setattr(
        moe_harness,
        "ColdWeightRing",
        lambda *_a, **_kw: SimpleNamespace(views=lambda t, **_kw: (t,)),
    )
    int8_calls: list[tuple[int, int, int]] = []
    trellis_calls: list[tuple[int, int, int]] = []
    monkeypatch.setattr(
        moe_harness,
        "launch_int8_grouped_probe",
        lambda ops, *, accumulator_seed=0, **_kw: int8_calls.append(
            (ops.in_features, ops.buckets.max_tiles, accumulator_seed)
        ),
    )
    monkeypatch.setattr(
        amd_moe_stages.amd_backend,
        "launch_trellis_gluon",
        lambda ops, *, spec: trellis_calls.append(
            (int(ops.x_q.shape[1]), ops.buckets.max_tiles, ops.accumulator_seed)
        ),
    )
    gfx1201 = AcceleratorTarget("hip", "gfx1201")

    def _measure_ms(fn: Any) -> float:
        fn()
        return 0.1

    i8_h = amd_moe_stages.INT8_GEMM.prepare(meta, gfx1201)
    assert i8_h.calibrate is not None
    i8_h.calibrate((16, 64), TileConfig(16, 64, 256, 8, 1), _measure_ms)
    assert any(k == 4096 and seed == GFX1201_INT8_ACCUMULATOR_SEED for k, _, seed in int8_calls)

    tr_h = amd_moe_stages.TRELLIS_GEMM.prepare(meta, gfx1201)
    assert tr_h.calibrate is not None
    tr_h.calibrate((16, 64), WarpTileConfig(16, 64, 128, 1, 4, num_stages=2), _measure_ms)
    assert any(k == 4096 and seed == GFX1201_INT8_ACCUMULATOR_SEED for k, _, seed in trellis_calls)

    # Regression: variable-row row_offsets are in bytes_per_block units, never bytes_per_row.
    ops = moe_harness.make_moe_fixture(
        torch.device("cpu"),
        moe_harness.MoEWorkloadSpec(
            rows=2,
            num_slots=2,
            hidden_size=512,
            intermediate_size=256,
            top_k=2,
            block_size=256,
            has_row_offsets=True,
        ),
    )
    assert ops.weights.gate_up_row_offsets is not None
    assert ops.weights.down_row_offsets is not None
    bpb = moe_harness.TrellisLayout.from_code_bits(256, 4.0).bytes_per_block
    assert int(ops.weights.gate_up_row_offsets[0, 1] - ops.weights.gate_up_row_offsets[0, 0]) == bpb
    assert int(ops.weights.down_row_offsets[0, 1] - ops.weights.down_row_offsets[0, 0]) == bpb


def test_moe_router_autotune_stages_distinguish_all_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every V2 moe_router autotune stage round-trips and distinguishes all candidates."""
    cpu = torch.device("cpu")
    nv_stages_all = (
        nv_router_stages.TC,
        nv_router_stages.SIMT,
        nv_router_stages.TOPK,
        nv_router_stages.TC_MAX_ROWS,
        nv_router_stages.SIMT_MAX_ROWS,
        nv_router_stages.FUSED_SIMT_MAX_ROWS,
    )
    amd_stages_all = (
        amd_router_stages.TC,
        amd_router_stages.SIMT,
        amd_router_stages.TOPK,
        amd_router_stages.TC_MAX_ROWS,
        amd_router_stages.SIMT_MAX_ROWS,
        amd_router_stages.FUSED_SIMT_MAX_ROWS,
    )
    targets = (
        (AcceleratorTarget("cuda", "sm80"), 108, nv_stages_all),
        (AcceleratorTarget("cuda", "sm86"), 82, nv_stages_all),
        (AcceleratorTarget("cuda", "sm89"), 128, nv_stages_all),
        (AcceleratorTarget("cuda", "sm120"), 170, nv_stages_all),
        (AcceleratorTarget("cuda", "sm121"), 48, nv_stages_all),
        (AcceleratorTarget("hip", "gfx1200"), 16, amd_stages_all),
        (AcceleratorTarget("hip", "gfx1201"), 32, amd_stages_all),
    )

    def _light_fixture(
        _dev: torch.device,
        spec: router_harness.RouterWorkloadSpec,
        *,
        seed: int,
    ) -> router_harness.RouterFixture:
        del seed
        x = torch.empty((1, 1), dtype=torch.bfloat16).expand(spec.rows, spec.hidden_size)
        w_dt = torch.float32 if spec.fp32_weight else torch.bfloat16
        w = torch.empty((1, 1), dtype=w_dt).expand(spec.num_experts, spec.hidden_size)
        sw = (
            torch.empty((1, 1), dtype=torch.bfloat16).expand(
                spec.num_shared_gates, spec.hidden_size
            )
            if spec.num_shared_gates > 0
            else None
        )
        return router_harness.RouterFixture(
            x=x,
            weight=w,
            top_k=spec.top_k,
            bias=None,
            correction_bias=None,
            num_shared_experts=spec.num_shared_gates,
            shared_gate_weight=sw,
            convrot_group_size=spec.convrot_group_size,
        )

    monkeypatch.setattr(router_harness, "make_router_fixture", _light_fixture)

    for target, num_mps, stages in targets:
        captured: list[Any] = []

        def _capture_router(
            x: torch.Tensor,
            weight: torch.Tensor,
            *,
            top_k: int,
            num_shared_experts: int = 0,
            shared_gate_weight: torch.Tensor | None = None,
            backend: Any,
            _t: AcceleratorTarget = target,
            _mps: int = num_mps,
            _out: list[Any] = captured,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            plan = backend.plan(
                _t,
                MoERouterInputs(
                    rows=int(x.shape[0]),
                    num_experts=int(weight.shape[0]),
                    hidden_size=int(x.shape[-1]),
                    top_k=top_k,
                    num_shared_experts=num_shared_experts,
                    num_shared_gates=(
                        int(shared_gate_weight.shape[0]) if shared_gate_weight is not None else 0
                    ),
                    is_same_16bit=(
                        x.dtype in (torch.float16, torch.bfloat16) and weight.dtype is x.dtype
                    ),
                    has_fp32_routed_weight=weight.dtype is torch.float32,
                    has_fp32_shared_gate=(
                        shared_gate_weight is not None and shared_gate_weight.dtype is torch.float32
                    ),
                ),
                num_multiprocessors=_mps,
            )
            _out.append(plan)
            empty_i32 = torch.empty((1,), dtype=torch.int32)
            empty_f32 = torch.empty((1,), dtype=torch.float32)
            return empty_i32, empty_f32, torch.empty((1,), dtype=torch.int8), empty_f32

        def _capture_stage1_tc(
            fix: router_harness.RouterFixture,
            tgt: AcceleratorTarget,
            backend: Any,
            *,
            num_multiprocessors: int,
            _out: list[Any] = captured,
        ) -> torch.Tensor:
            plan = backend.plan(
                tgt,
                MoERouterInputs(
                    rows=int(fix.x.shape[0]),
                    num_experts=int(fix.weight.shape[0]),
                    hidden_size=int(fix.x.shape[-1]),
                    top_k=fix.top_k,
                    is_same_16bit=True,
                ),
                num_multiprocessors=num_multiprocessors,
            )
            assert plan.splitk is not None
            assert plan.splitk.mode == "tc"
            assert plan.splitk.split_k == 1
            _out.append(plan.splitk)
            return torch.empty((1,), dtype=torch.float32)

        monkeypatch.setattr(router_harness, "moe_router_dispatch", _capture_router)
        monkeypatch.setattr(router_harness, "run_router_stage1_tc", _capture_stage1_tc)

        for stage_defn in stages:
            assert_stage_roundtrip(stage_defn, target)
            assert_stage_distinguishes_all_candidates(stage_defn, target, captured, device=cpu)

        # Verify AMD SGPR spill policy: SIMT/TOPK require 0 SGPR spills; TC permits them.
        for stage_defn, exp_sgpr, exp_probes in (
            (stages[0], False, len(router_harness.TC_SPILL_SPECS)),
            (stages[1], target.is_amd_hip, len(router_harness.SIMT_SPILL_SPECS)),
            (stages[2], target.is_amd_hip, len(router_harness.TOPK_SPILL_SPECS)),
            (stages[3], False, 2),
            (stages[4], target.is_amd_hip, 2),
            (stages[5], False, 2),
        ):
            probed: list[tuple[str, bool, int]] = []
            monkeypatch.setattr(
                engine,
                "triton_spills",
                make_fake_triton_spills(expected_include_amd_sgpr=exp_sgpr, log=probed),
            )
            harness = stage_defn.prepare(cpu, target)
            assert harness.spills is not None
            assert stage_defn.tuning is not None
            assert stage_defn.prod_cfg is not None
            arch_tbl = stage_defn.tuning.resolve_arch_tuning(target)
            shape = stage_defn.resolve_shapes(target)[0]
            prod_cand = stage_defn.prod_cfg(arch_tbl, shape)
            cand = prod_cand.cfg if isinstance(prod_cand, engine.ParityBaseline) else prod_cand
            assert harness.spills(shape, cand) == 0
            assert probed == [("None", exp_sgpr, exp_probes)]
