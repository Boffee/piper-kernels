"""CPU tests for MoE and MoE router Model C autotune stages, spill probes, and observability."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, partial
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from piper_kernels._triton.targets import AcceleratorTarget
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
    if planned.kind == "trellis_prefill":
        gluon = planned.gluon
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


def _make_meta_moe_fixture(
    _dev: torch.device,
    spec: moe_harness.MoEWorkloadSpec,
    seed: int = 101,
) -> moe_harness.MoEFixture:
    """Build exact-shape meta-device ``MoEFixture`` for pure-CPU planner/probe tests."""
    del seed
    meta = torch.device("meta")
    inp = torch.empty((spec.rows, spec.hidden_size), device=meta, dtype=spec.dtype)
    out = torch.empty_like(inp)
    topk_ids = torch.empty((spec.rows, spec.top_k), device=meta, dtype=torch.int32)
    topk_weights = torch.empty((spec.rows, spec.top_k), device=meta, dtype=spec.dtype)
    gate_up_out = spec.intermediate_size * (2 if spec.activation_fn == "swiglu" else 1)
    activation = moe_harness.validate_activation_args(
        spec.activation_fn, require_activation=True, name="MoE"
    )
    if spec.weight_kind == "convrot_int8":
        weights = moe_harness.MoEWeightOperands(
            gate_up_qdata=torch.empty(
                (spec.num_slots, gate_up_out, spec.hidden_size), device=meta, dtype=torch.int8
            ),
            gate_up_scale=torch.empty(
                (spec.num_slots, gate_up_out), device=meta, dtype=torch.float32
            ),
            down_qdata=torch.empty(
                (spec.num_slots, spec.hidden_size, spec.intermediate_size),
                device=meta,
                dtype=torch.int8,
            ),
            down_scale=torch.empty(
                (spec.num_slots, spec.hidden_size), device=meta, dtype=torch.float32
            ),
            group_size=spec.group_size,
            activation=activation,
        )
    elif spec.weight_kind == "convrot_trellis":
        bpb = moe_harness.TrellisLayout.from_code_bits(spec.block_size, 4.0).bytes_per_block
        up_bpr = spec.hidden_size // spec.block_size
        dn_bpr = spec.intermediate_size // spec.block_size
        weights = moe_harness.MoEWeightOperands(
            gate_up_qdata=torch.empty(
                (spec.num_slots, gate_up_out, up_bpr * bpb), device=meta, dtype=torch.uint8
            ),
            gate_up_scale=torch.empty(
                (spec.num_slots, gate_up_out), device=meta, dtype=torch.float32
            ),
            down_qdata=torch.empty(
                (spec.num_slots, spec.hidden_size, dn_bpr * bpb), device=meta, dtype=torch.uint8
            ),
            down_scale=torch.empty(
                (spec.num_slots, spec.hidden_size), device=meta, dtype=torch.float32
            ),
            group_size=spec.group_size,
            activation=activation,
            gate_up_block_scales=torch.empty(
                (spec.num_slots, gate_up_out, up_bpr), device=meta, dtype=torch.uint8
            ),
            down_block_scales=torch.empty(
                (spec.num_slots, spec.hidden_size, dn_bpr), device=meta, dtype=torch.uint8
            ),
            gate_up_block_size=spec.block_size,
            down_block_size=spec.block_size,
        )
    else:
        raise ValueError(f"Unsupported MoE autotune weight_kind: {spec.weight_kind!r}")
    return moe_harness.MoEFixture(
        spec=spec,
        operands=contracts.MoEOperands(
            input=inp,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            weights=weights,
            out=out,
            active_slots_hint=spec.active_slots_hint,
        ),
    )


def test_all_moe_spill_probes_match_dispatched_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify every spill probe across all 15 MoE stages launches its kernel with right SGPR."""
    cpu = torch.device("cpu")
    cached_make = cache(_make_meta_moe_fixture)
    monkeypatch.setattr(moe_harness, "make_moe_fixture", cached_make)
    monkeypatch.setattr(nv_moe_stages, "make_moe_fixture", cached_make)
    monkeypatch.setattr(amd_moe_stages, "make_moe_fixture", cached_make)
    monkeypatch.setattr(
        nv_moe_stages,
        "ColdWeightRing",
        lambda *_a, **_kw: SimpleNamespace(views=lambda t, **_kw: (t,)),
    )

    targets = (
        AcceleratorTarget("cuda", "sm80"),
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("hip", "gfx1200"),
        AcceleratorTarget("hip", "gfx1201"),
    )

    for target in targets:
        stages = engine.select_stages(["moe"], target=target)
        probe_records: list[tuple[str, frozenset[str], dict[str, Any]]] = []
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
            _is_amd: bool = is_amd,
            _records: list[tuple[str, frozenset[str], dict[str, Any]]] = probe_records,
            _calls: list[tuple[frozenset[str], dict[str, Any]]] = active_calls,
        ) -> int:
            assert include_amd_sgpr is _is_amd
            kernel_name = getattr(kernel, "__name__", str(kernel))
            for fn in probes:
                _calls.clear()
                fn()
                assert len(_calls) == 1
                dispatched, meta = _calls[0]
                _records.append((kernel_name, dispatched, meta))
            return 0

        monkeypatch.setattr(engine, "triton_spills", _capture_spills)
        monkeypatch.setattr(moe_harness.moe_dispatch, "run_moe_ffn", _capture_run)
        monkeypatch.setattr(
            nv_moe_stages.nv_backend,
            "launch_trellis_gluon",
            lambda ops, *, spec, _calls=active_calls: _calls.append(
                (
                    frozenset({"moe_trellis_w8a8_gemm_nvidia_kernel"}),
                    {
                        "kind": "trellis_gluon",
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

        for stage_defn in stages:
            harness = stage_defn.prepare(cpu, target)
            assert harness.spills is not None
            for shape in stage_defn.resolve_shapes(target):
                for cand in all_stage_candidates(stage_defn, target, shape):
                    probe_records.clear()
                    assert harness.spills(shape, cand) == 0
                    assert probe_records, (target.architecture, stage_defn.stage_id, shape, cand)
                    for probed_kernel, dispatched, meta in probe_records:
                        assert probed_kernel == "None"
                        assert dispatched, (
                            f"{target.architecture} {stage_defn.stage_id} shape={shape} "
                            f"cand={cand}: spill probe dispatched zero kernels"
                        )
                        # Verify NVIDIA unbatched probes exercise the exact projection under tuning.
                        if stage_defn is nv_moe_stages.TRELLIS_GEMV and not shape[0]:
                            is_down = shape[1]
                            expected = meta["down_kernel"] if is_down else meta["up_kernel"]
                            assert expected in dispatched
                            assert expected.startswith("moe_trellis_dp4a_w8a8_")
                    if stage_defn is nv_moe_stages.TRELLIS_GLUON:
                        exp_mr = nv_moe_stages.nv_tuning.ARCH_TUNINGS[
                            target.architecture
                        ].trellis_gluon.bs256_maxnreg
                        probed_modes = {
                            (
                                meta["bs"],
                                meta["block_k"],
                                meta["maxnreg"],
                                meta["has_row_offsets"],
                                meta["gather_free"],
                                meta["out_dtype"],
                            )
                            for _, _, meta in probe_records
                        }
                        assert probed_modes == {
                            (
                                bs,
                                128 if bs in (128, 256) else 64,
                                exp_mr if bs == 256 else None,
                                hro,
                                gf,
                                torch.bfloat16 if gf else torch.float32,
                            )
                            for bs in (256, 128, 64)
                            for hro in (True, False)
                            for gf in (False, True)
                        }
                    # Verify INT8 GEMV probes both unbatched and batched specializations.
                    if stage_defn in (nv_moe_stages.INT8_GEMV, amd_moe_stages.INT8_GEMV):
                        batched_modes = {
                            meta["batched"]
                            for _, dispatched, meta in probe_records
                            if "moe_int8_gemv_kernel" in dispatched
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
        scratch_bytes = backend.trellis_scratch_bytes(target)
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
        epilogue = backend.epilogue_config(target)
        reduce_warps = contracts.select_weighted_reduce_num_warps(
            use_compact_map=True, prefill_warps=epilogue.weighted_reduce_prefill_warps
        )
        act_sched = contracts.select_int8_activate_schedule(
            planned.intermediate,
            use_compact_map=True,
            prefill_narrow_warps=epilogue.activate_prefill_narrow_warps,
        )
        return (
            "trellis_prefill",
            planned.plan.chunk_rows,
            up_spec,
            dn_spec,
            up_scratch,
            dn_scratch,
            reduce_warps,
            act_sched,
            use_pdl,
        )
    if planned.kind == "int8_gemv":
        return ("int8_gemv", planned.plan.chunk_rows, planned.plan.gemv_plan, use_pdl)

    accum_seed = backend.int8_accumulator_seed(target, planned.hidden, 64)
    epilogue = backend.epilogue_config(target)
    reduce_warps = contracts.select_weighted_reduce_num_warps(
        use_compact_map=True, prefill_warps=epilogue.weighted_reduce_prefill_warps
    )
    act_sched = contracts.select_int8_activate_schedule(
        planned.intermediate,
        use_compact_map=True,
        prefill_narrow_warps=epilogue.activate_prefill_narrow_warps,
    )
    return (
        "int8_prefill",
        planned.plan.chunk_rows,
        planned.prefill_cfg,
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
    cached_make = cache(_make_meta_moe_fixture)
    monkeypatch.setattr(moe_harness, "make_moe_fixture", cached_make)
    monkeypatch.setattr(nv_moe_stages, "make_moe_fixture", cached_make)
    monkeypatch.setattr(amd_moe_stages, "make_moe_fixture", cached_make)
    monkeypatch.setattr(
        nv_moe_stages,
        "ColdWeightRing",
        lambda *_a, **_kw: SimpleNamespace(views=lambda t, **_kw: (t,)),
    )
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
            nv_moe_stages.nv_backend,
            "launch_trellis_gluon",
            lambda _ops, *, spec, _out=captured: _out.append(("trellis_gluon", spec)),
        )

        for stage_defn in engine.select_stages(["moe"], target=target):
            assert_stage_distinguishes_all_candidates(stage_defn, target, captured, device=cpu)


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
            (stages[4], target.is_amd_hip, 1),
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


def test_build_amd_trellis_gemv_rules_round_trip_and_denoise() -> None:
    """Verify AMD Trellis GEMV rule builder round-trips prod and denoises 1-point flips safely."""
    amd_t = amd_moe_stages.amd_tuning
    defn = amd_moe_stages.TRELLIS_GEMV
    assert defn.prod_cfg is not None

    for arch_name in ("gfx1200", "gfx1201"):
        target = AcceleratorTarget("hip", arch_name)
        arch = amd_t.ARCH_TUNINGS[arch_name]
        prod_results = tuple(
            engine.ShapeResult(
                shape=s,
                winner=defn.prod_cfg(arch, s),
                winner_ms=1.0,
                winner_spills=0,
                prod_cfg=defn.prod_cfg(arch, s),
                prod_ms=1.0,
                evaluated=1,
            )
            for s in defn.resolve_shapes(target)
        )
        rules = amd_moe_stages.build_amd_trellis_gemv_rules(
            engine.StageReport("moe.trellis_gemv", prod_results, 0.0, 0.0, 0.0)
        )
        assert rules == arch.trellis_gemv.rules
        engine.validate_stage_rules(defn, target, rules)

    # Inject an interior 1-point bpr flip (bpr=12 at 4095 -> rpw=1) and an edge cliff
    # (bpr=16 -> rpw=1 across all tiers) on gfx1200's uniform 3..16 baseline; verify the
    # interior flip collapses while the edge breakpoint is preserved.
    target = AcceleratorTarget("hip", "gfx1200")
    arch = amd_t.ARCH_TUNINGS["gfx1200"]
    rpw1 = amd_t.AmdTrellisGemvConfig(kind="m1_up_lds", num_warps=4, rows_per_warp=1)
    rpw2 = amd_t.AmdTrellisGemvConfig(kind="m1_up_lds", num_warps=4, rows_per_warp=2)
    rpw4 = amd_t.AmdTrellisGemvConfig(kind="m1_up_lds", num_warps=4, rows_per_warp=4)
    mutated: list[engine.ShapeResult[Any, Any]] = []
    for s in defn.resolve_shapes(target):
        w = defn.prod_cfg(arch, s)
        if (
            not s.batched
            and s.is_down is False
            and ((s.rep_bpr == 12 and s.max_total_rows == 4095) or s.rep_bpr == 16)
        ):
            w = rpw1
        mutated.append(engine.ShapeResult(s, w, 1.0, 0, w, 1.0, 1))
    rules = amd_moe_stages.build_amd_trellis_gemv_rules(
        engine.StageReport("moe.trellis_gemv", tuple(mutated), 0.0, 0.0, 0.0)
    )
    engine.validate_stage_rules(defn, target, rules)
    m1_rules = [r for r in rules if r.cfg.kind == "m1_up_lds"]
    assert m1_rules == [
        amd_t.AmdTrellisGemvRule(
            batched=False,
            is_down=False,
            block_size=256,
            min_bpr=3,
            max_bpr=15,
            max_total_rows=2047,
            cfg=rpw1,
        ),
        amd_t.AmdTrellisGemvRule(
            batched=False,
            is_down=False,
            block_size=256,
            min_bpr=3,
            max_bpr=15,
            max_total_rows=4095,
            cfg=rpw2,
        ),
        amd_t.AmdTrellisGemvRule(
            batched=False,
            is_down=False,
            block_size=256,
            min_bpr=3,
            max_bpr=15,
            max_total_rows=None,
            cfg=rpw4,
        ),
        amd_t.AmdTrellisGemvRule(
            batched=False,
            is_down=False,
            block_size=256,
            min_bpr=16,
            max_bpr=16,
            max_total_rows=None,
            cfg=rpw1,
        ),
    ]

    # Verify legality guard: an interior flip never propagates batched_lds(8w) onto bpr=4,
    # and arbitrary valid winners always produce a schema-valid rules table.
    lds4 = amd_t.AmdTrellisGemvConfig(kind="batched_lds", num_warps=4, rows_per_warp=1)
    lds8 = amd_t.AmdTrellisGemvConfig(kind="batched_lds", num_warps=8, rows_per_warp=1)
    gen = amd_t.AmdTrellisGemvConfig(kind="batched_general", num_warps=4, rows_per_warp=1)
    edge_results = tuple(
        engine.ShapeResult(
            s,
            lds4
            if (s.batched and s.block_size == 256 and s.min_bpr == 4)
            else (
                gen
                if (s.batched and s.block_size == 256 and s.min_bpr in (3, 5))
                else (
                    lds8
                    if (s.batched and s.block_size == 256 and s.min_bpr == 6)
                    else defn.prod_cfg(arch, s)
                )
            ),
            1.0,
            0,
            defn.prod_cfg(arch, s),
            1.0,
            1,
        )
        for s in defn.resolve_shapes(target)
    )
    edge_rules = amd_moe_stages.build_amd_trellis_gemv_rules(
        engine.StageReport("moe.trellis_gemv", edge_results, 0.0, 0.0, 0.0)
    )
    engine.validate_stage_rules(defn, target, edge_rules)
    # bpr=4 flanked by gen on bpr=3 and bpr=5 legally collapses to gen, merging 3..5.
    assert (
        amd_t.match_trellis_gemv_config(
            amd_t.AmdTrellisGemvTuning(rules=edge_rules),
            batched=True,
            is_down=False,
            block_size=256,
            blocks_per_row=4,
        )
        == gen
    )


def test_build_nvidia_trellis_rules_lossless_roundtrip_and_pruning() -> None:
    """Verify NVIDIA MoE Trellis GEMV rule builder and Gluon tile-palette builder."""
    nv_t = nv_moe_stages.nv_tuning
    sm80 = AcceleratorTarget("cuda", "sm80")
    sm120 = AcceleratorTarget("cuda", "sm120")

    # 1. NVIDIA Trellis GEMV: distinct winners, uniform collapse, and prod table equivalence.
    def _pick_gemv(_base: object, shape: tuple[bool, bool, int]) -> Any:
        batched, is_down, bs = shape
        nw = 1 if bs == 64 else (2 if bs == 128 else 4)
        rpw = 4 if batched else (2 if is_down else 1)
        mreg = 128 if (bs == 128 and not batched) else None
        fmreg = 64 if (not batched and ((not is_down) or bs != 64)) else None
        return nv_t.NvidiaTrellisGemvConfig(
            num_warps=nw, rows_per_warp=rpw, maxnreg=mreg, fused_maxnreg=fmreg
        )

    assert_stage_roundtrip(nv_moe_stages.TRELLIS_GEMV, sm120, _pick_gemv)

    c_uni_gemv = nv_t.NvidiaTrellisGemvConfig(num_warps=2, rows_per_warp=2)
    _, uni_gemv_rules = assert_stage_roundtrip(
        nv_moe_stages.TRELLIS_GEMV, sm120, lambda _b, _s: c_uni_gemv
    )
    assert uni_gemv_rules == (nv_t.NvidiaTrellisGemvRule(cfg=c_uni_gemv),)

    gemv_prod_cfg = nv_moe_stages.TRELLIS_GEMV.prod_cfg
    assert gemv_prod_cfg is not None
    for target, expected_max_len in ((sm80, 6), (sm120, 10)):
        base = nv_t.ARCH_TUNINGS[target.architecture]
        rebuilt, built_rules = assert_stage_roundtrip(
            nv_moe_stages.TRELLIS_GEMV, target, gemv_prod_cfg
        )
        assert len(built_rules) <= expected_max_len
        for batched in (False, True):
            for is_down in (True, False):
                for bs in (64, 128, 256):
                    assert nv_t.match_trellis_gemv_config(
                        rebuilt.trellis_gemv, batched=batched, is_down=is_down, block_size=bs
                    ) == nv_t.match_trellis_gemv_config(
                        base.trellis_gemv, batched=batched, is_down=is_down, block_size=bs
                    )

    # 2. NVIDIA Trellis Gluon: single-stage 6-tile palette + cta_cost normalization.
    gluon_prod = nv_moe_stages.TRELLIS_GLUON.prod_cfg
    assert gluon_prod is not None
    sample_ms = (1.0, 1.2, 1.2, 1.9, 1.62, 2.77)
    expected_costs = (1.0, 1.2, 2.4, 1.9, 3.24, 5.54)
    for target in (sm80, AcceleratorTarget("cuda", "sm89"), sm120):
        desc = engine.describe_stage_space(nv_moe_stages.TRELLIS_GLUON, target)
        assert "Production coverage: 6/6" in desc
        base = nv_t.ARCH_TUNINGS[target.architecture]
        shapes = nv_moe_stages.TRELLIS_GLUON.resolve_shapes(target)
        assert tuple(shapes) == ((16, 32), (32, 32), (32, 64), (64, 32), (64, 64), (128, 64))
        results = tuple(
            engine.ShapeResult(sh, gluon_prod(base, sh), ms, 0, gluon_prod(base, sh), ms, 1)
            for sh, ms in zip(shapes, sample_ms, strict=True)
        )
        patch = engine.build_stage_patch(
            nv_moe_stages.TRELLIS_GLUON,
            engine.StageReport(nv_moe_stages.TRELLIS_GLUON.stage_id, results, 0.0, 0.0, 0.0),
        )
        engine.validate_stage_patch(nv_moe_stages.TRELLIS_GLUON, target, patch)
        assert patch == {
            "tiles": tuple(
                engine.replace(t, cta_cost=cost)
                for t, cost in zip(base.trellis_gluon.tiles, expected_costs, strict=True)
            )
        }


def test_nvidia_moe_trellis_gluon_exact_wave_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TRELLIS_GLUON benchmarks exact-wave geometry and rotates ColdWeightRing views."""
    calls: list[tuple[tuple[int, ...], tuple[int, ...], int, bool, int, int | None, int]] = []
    monkeypatch.setattr(nv_moe_stages, "device_multiprocessor_count", lambda _dev: 170)
    monkeypatch.setattr(
        nv_moe_stages,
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
    monkeypatch.setattr(engine, "is_benchmarking", lambda: True)
    harness = nv_moe_stages.TRELLIS_GLUON.prepare(
        torch.device("cpu"), AcceleratorTarget("cuda", "sm120")
    )
    runners = harness.runners((32, 64))
    assert not callable(runners)
    assert len(runners) == 1
    runners[0](nv_moe_stages.nv_tuning.NvidiaTrellisGluonTileConfig(32, 64, 2, 4))
    assert [c[:-1] for c in calls] == [((128, 2048), (128, 64 * 170), 4, True, 128, 128)] * 2
    assert len({c[-1] for c in calls}) == 2
