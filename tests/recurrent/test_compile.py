"""Offline zero-spill Triton compilation tests for recurrent kernels across NVIDIA and AMD."""

from __future__ import annotations

import re
import sys

import pytest
import torch
import triton
from _nvidia_resources import compile_with_spill_stores
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._recurrent._amd import backend as amd_backend
from piper_kernels.ops._recurrent._nvidia import backend as nv_backend
from piper_kernels.ops._recurrent.contracts import (
    CausalConv1dInputs,
    GdnChunkInputs,
    GdnChunkPlan,
    GdnDtypeKey,
    GdnRecurrentInputs,
    RecurrentBackend,
)
from piper_kernels.ops._recurrent.kernels import (
    causal_conv1d_commit_state_kernel,
    causal_conv1d_prefill_kernel,
    causal_conv1d_step_kernel,
    gdn_chunk_kkt_cumsum_kernel,
    gdn_chunk_output_kernel,
    gdn_chunk_solve_tril_kernel,
    gdn_chunk_state_scan_kernel,
    gdn_chunk_wy_kernel,
    gdn_prepare_qk_kernel,
    gdn_recurrent_kernel,
    softplus_decay_gates_kernel,
)

_HIP = pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")


def _backend_for(target: AcceleratorTarget) -> RecurrentBackend:
    return nv_backend.BACKEND if target.is_nvidia_cuda else amd_backend.BACKEND


def _assert_zero_spills(
    source: ASTSource,
    *,
    target: GPUTarget,
    num_warps: int,
    num_stages: int | None = None,
    lds_only_fences: bool = False,
) -> None:
    options: dict[str, object] = {"num_warps": num_warps}
    if num_stages is not None:
        options["num_stages"] = num_stages
    options.update(lds_only_fence_options(lds_only_fences))
    if target.backend == "hip":
        compiled = triton.compile(source, target=target, options=options)
        assert compiled.asm["hsaco"]
        amdgcn = compiled.asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        assert priv_size is not None
        assert int(priv_size.group(1)) == 0
        if lds_only_fences and torch.version.hip is not None:
            assert re.search(r"\bglobal_inv\b", amdgcn) is None
        return
    compiled, spills = compile_with_spill_stores(source, target=target, options=options)
    assert compiled.asm["ptx"]
    assert spills == 0


@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", arch, 32) for arch in (80, 120)],
        *[pytest.param(GPUTarget("hip", arch, 32), marks=_HIP) for arch in ("gfx1200", "gfx1201")],
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_causal_conv1d_kernels_compile_zero_spills(target: GPUTarget) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    be = _backend_for(accel)
    narrow_plan = be.plan_conv1d(accel, CausalConv1dInputs(channels=256, seq_len=64))
    wide_plan = be.plan_conv1d(accel, CausalConv1dInputs(channels=1024, seq_len=64))
    common_sig = {
        "x_ptr": "*bf16",
        "w_ptr": "*bf16",
        "bias_ptr": "*bf16",
        "state_ptr": "*bf16",
        "cpos_ptr": "*i32",
        "state_idx_ptr": "*i32",
        "y_ptr": "*bf16",
        "seq_len": "i32",
        "channels": "i32",
        "kernel_size": "i32",
        "dilation": "i32",
        "state_len": "i32",
        "ring_size": "i32",
        "num_slots": "i32",
        "stride_xb": "i64",
        "stride_xt": "i64",
        "stride_xc": "i64",
        "stride_wc": "i64",
        "stride_wk": "i64",
        "stride_bias": "i64",
        "stride_sb": "i64",
        "stride_st": "i64",
        "stride_sc": "i64",
        "stride_cp": "i64",
        "stride_si": "i64",
        "stride_yb": "i64",
        "stride_yt": "i64",
        "stride_yc": "i64",
    }
    for has_ring_pos, pow2_ring in ((False, False), (True, True), (True, False)):
        _assert_zero_spills(
            ASTSource(
                causal_conv1d_step_kernel,
                common_sig,
                constexprs={
                    "has_bias": True,
                    "apply_silu": True,
                    "has_state": True,
                    "has_ring_pos": has_ring_pos,
                    "pow2_ring": pow2_ring,
                    "has_state_indices": True,
                    "commit_x": True,
                    "block_c": wide_plan.block_c,
                },
            ),
            target=target,
            num_warps=wide_plan.step_warps,
        )
    for plan in (narrow_plan, wide_plan):
        for has_ring_pos in (False, True):
            _assert_zero_spills(
                ASTSource(
                    causal_conv1d_prefill_kernel,
                    common_sig,
                    constexprs={
                        "has_bias": True,
                        "apply_silu": True,
                        "has_state": True,
                        "has_ring_pos": has_ring_pos,
                        "pow2_ring": has_ring_pos,
                        "has_state_indices": True,
                        "block_t": plan.prefill_block_t,
                        "block_c": plan.block_c,
                    },
                ),
                target=target,
                num_warps=plan.prefill_warps,
            )
    excluded = {
        "w_ptr",
        "bias_ptr",
        "y_ptr",
        "kernel_size",
        "dilation",
        "stride_wc",
        "stride_wk",
        "stride_bias",
        "stride_yb",
        "stride_yt",
        "stride_yc",
    }
    commit_sig = {k: v for k, v in common_sig.items() if k not in excluded}
    for has_ring_pos in (False, True):
        _assert_zero_spills(
            ASTSource(
                causal_conv1d_commit_state_kernel,
                commit_sig,
                constexprs={
                    "has_ring_pos": has_ring_pos,
                    "pow2_ring": has_ring_pos,
                    "has_state_indices": True,
                    "block_c": wide_plan.block_c,
                },
            ),
            target=target,
            num_warps=wide_plan.step_warps,
        )


def _gdn_zero_spill_spec_groups(
    target: GPUTarget,
) -> dict[str, list[tuple[ASTSource, int, int | None, bool]]]:
    accel = AcceleratorTarget.from_compiler_target(target)
    be = _backend_for(accel)

    def _chunk_plan(dtype: GdnDtypeKey, block_k: int, d_v: int) -> GdnChunkPlan:
        return be.plan_gdn_chunk(accel, GdnChunkInputs(dtype=dtype, block_k=block_k, d_v=d_v))

    sched_bf16 = _chunk_plan("bfloat16", 128, 128)
    sched_fp16 = _chunk_plan("float16", 128, 128)

    rec_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "g_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "a_log_ptr": "*fp32",
        "dt_bias_ptr": "*fp32",
        "nw_ptr": "*bf16",
        "z_ptr": "*bf16",
        "cw_ptr": "*bf16",
        "cb_ptr": "*bf16",
        "cs_ptr": "*bf16",
        "cpos_ptr": "*i32",
        "state_ptr": "*fp32",
        "state_idx_ptr": "*i32",
        "pk_ptr": "*bf16",
        "pv_ptr": "*bf16",
        "pg_ptr": "*fp32",
        "pb_ptr": "*fp32",
        "plen_ptr": "*i32",
        "o_ptr": "*bf16",
        **dict.fromkeys(
            (
                "seq_len",
                "h_k",
                "h_v",
                "d_k",
                "d_v",
                "gqa_ratio",
                "num_slots",
                "num_conv_slots",
                "ring_size",
                "pend_cap",
            ),
            "i32",
        ),
        "scale": "fp32",
        "l2norm_eps": "fp32",
        "norm_eps": "fp32",
        "norm_weight_offset": "fp32",
        **dict.fromkeys(
            (
                "stride_qb",
                "stride_qt",
                "stride_qh",
                "stride_qd",
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_kd",
                "stride_vb",
                "stride_vt",
                "stride_vh",
                "stride_vd",
                "stride_gb",
                "stride_gt",
                "stride_gh",
                "stride_bb",
                "stride_bt",
                "stride_bh",
                "stride_alog",
                "stride_dt",
                "stride_nwh",
                "stride_nw",
                "stride_zb",
                "stride_zt",
                "stride_zh",
                "stride_zd",
                "stride_wc",
                "stride_wk",
                "stride_cb",
                "stride_csb",
                "stride_cst",
                "stride_cp",
                "stride_sb",
                "stride_sh",
                "stride_sk",
                "stride_sv",
                "stride_si",
                "stride_pkb",
                "stride_pkt",
                "stride_pkh",
                "stride_pkd",
                "stride_pvb",
                "stride_pvt",
                "stride_pvh",
                "stride_pvd",
                "stride_pgb",
                "stride_pgt",
                "stride_pgh",
                "stride_pbb",
                "stride_pbt",
                "stride_pbh",
                "stride_pl",
                "stride_ob",
                "stride_ot",
                "stride_oh",
            ),
            "i64",
        ),
    }
    prep_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "q_out_ptr": "*bf16",
        "k_out_ptr": "*bf16",
        **dict.fromkeys(("seq_len", "h_k", "d_k"), "i32"),
        "l2norm_eps": "fp32",
        **dict.fromkeys(
            (
                "stride_qb",
                "stride_qt",
                "stride_qh",
                "stride_qd",
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_kd",
                "stride_ob",
                "stride_ot",
                "stride_oh",
            ),
            "i64",
        ),
    }
    kkt_sig = {
        "k_ptr": "*bf16",
        "g_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "a_log_ptr": "*fp32",
        "dt_bias_ptr": "*fp32",
        "g_cum_ptr": "*fp32",
        "a_ptr": "*fp32",
        **dict.fromkeys(("seq_len", "h_v", "d_k", "gqa_ratio"), "i32"),
        **dict.fromkeys(
            (
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_gb",
                "stride_gt",
                "stride_gh",
                "stride_bb",
                "stride_bt",
                "stride_bh",
                "stride_alog",
                "stride_dt",
                "stride_gcb",
                "stride_gct",
                "stride_gch",
                "stride_abh",
                "stride_ac",
                "stride_ar",
            ),
            "i64",
        ),
    }
    wy_sig = {
        "t_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "g_cum_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "w_ptr": "*bf16",
        "u_ptr": "*fp32",
        **dict.fromkeys(("seq_len", "h_v", "d_k", "d_v", "gqa_ratio"), "i32"),
        **dict.fromkeys(
            (
                "stride_tbh",
                "stride_tc",
                "stride_tr",
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_vb",
                "stride_vt",
                "stride_vh",
                "stride_vd",
                "stride_gcb",
                "stride_gct",
                "stride_gch",
                "stride_bb",
                "stride_bt",
                "stride_bh",
                "stride_wb",
                "stride_wt",
                "stride_wh",
                "stride_ub",
                "stride_ut",
                "stride_uh",
            ),
            "i64",
        ),
    }
    scan_sig = {
        "k_ptr": "*bf16",
        "w_ptr": "*bf16",
        "u_ptr": "*fp32",
        "g_cum_ptr": "*fp32",
        "state_ptr": "*fp32",
        "state_idx_ptr": "*i32",
        "h_ptr": "*bf16",
        "v_new_ptr": "*bf16",
        **dict.fromkeys(
            ("seq_len", "num_chunks", "h_v", "d_k", "d_v", "gqa_ratio", "num_slots"), "i32"
        ),
        **dict.fromkeys(
            (
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_wb",
                "stride_wt",
                "stride_wh",
                "stride_ub",
                "stride_ut",
                "stride_uh",
                "stride_gcb",
                "stride_gct",
                "stride_gch",
                "stride_sb",
                "stride_sh",
                "stride_sk",
                "stride_sv",
                "stride_si",
                "stride_hbh",
                "stride_hc",
                "stride_hk",
                "stride_vnb",
                "stride_vnt",
                "stride_vnh",
            ),
            "i64",
        ),
    }
    out_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "h_ptr": "*bf16",
        "v_new_ptr": "*bf16",
        "g_cum_ptr": "*fp32",
        "nw_ptr": "*bf16",
        "z_ptr": "*bf16",
        "o_ptr": "*bf16",
        **dict.fromkeys(("seq_len", "h_v", "d_k", "d_v", "gqa_ratio"), "i32"),
        "scale": "fp32",
        "norm_eps": "fp32",
        "norm_weight_offset": "fp32",
        **dict.fromkeys(
            (
                "stride_qb",
                "stride_qt",
                "stride_qh",
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_hbh",
                "stride_hc",
                "stride_hk",
                "stride_vnb",
                "stride_vnt",
                "stride_vnh",
                "stride_gcb",
                "stride_gct",
                "stride_gch",
                "stride_nwh",
                "stride_nw",
                "stride_zb",
                "stride_zt",
                "stride_zh",
                "stride_zd",
                "stride_ob",
                "stride_ot",
                "stride_oh",
            ),
            "i64",
        ),
    }
    out_fp16_sig = {
        **out_sig,
        "q_ptr": "*fp16",
        "k_ptr": "*fp16",
        "h_ptr": "*fp16",
        "v_new_ptr": "*fp16",
        "nw_ptr": "*fp16",
        "z_ptr": "*fp16",
        "o_ptr": "*fp16",
    }
    tril_sig = {
        "a_ptr": "*fp32",
        "t_ptr": "*bf16",
        **dict.fromkeys(
            ("stride_abh", "stride_ac", "stride_ar", "stride_tbh", "stride_tc", "stride_tr"),
            "i64",
        ),
    }
    gate_sig = {
        "a_ptr": "*bf16",
        "b_ptr": "*bf16",
        "a_log_ptr": "*bf16",
        "dt_bias_ptr": "*bf16",
        "g_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "num_heads": "i32",
        **dict.fromkeys(
            (
                "n1",
                "n2",
                "sa0",
                "sa1",
                "sa2",
                "sa_last",
                "sb0",
                "sb1",
                "sb2",
                "sb_last",
                "sa_log",
                "sdt_bias",
                "sout_row",
            ),
            "i64",
        ),
    }

    def _rec_spec(
        block_k: int, *, d_v: int = 0, fused: bool = False, seq_len: int = 1
    ) -> tuple[ASTSource, int, int | None, bool]:
        rec = be.plan_gdn_recurrent(
            accel,
            GdnRecurrentInputs(block_k=block_k, d_v=d_v, has_rms_norm=fused, seq_len=seq_len),
        )
        fuse_norm = fused and d_v > 0 and rec.block_v >= d_v
        sig = {**rec_sig, "o_ptr": "*fp32"} if (fused and not fuse_norm) else rec_sig
        return (
            ASTSource(
                gdn_recurrent_kernel,
                sig,
                constexprs={
                    "has_g": True,
                    "fuse_softplus": fused,
                    "has_dt_bias": fused,
                    "use_qk_l2norm": True,
                    "fuse_norm": fuse_norm,
                    "has_norm_weight": fuse_norm,
                    "has_norm_gate": fuse_norm,
                    "norm_gate_silu": True,
                    "has_state": True,
                    "has_state_indices": True,
                    "has_pending": True,
                    "has_conv": False,
                    "has_conv_bias": False,
                    "apply_silu": False,
                    "has_conv_state": False,
                    "pow2_ring": False,
                    "kernel_size": 1,
                    "commit_x": True,
                    "block_k": block_k,
                    "block_v": rec.block_v,
                },
            ),
            rec.num_warps,
            None,
            rec.lds_only_fences,
        )

    def _scan_spec(sched: GdnChunkPlan, slice_k: int) -> tuple[ASTSource, int, int | None, bool]:
        return (
            ASTSource(
                gdn_chunk_state_scan_kernel,
                scan_sig,
                constexprs={
                    "has_g": True,
                    "has_state": True,
                    "has_state_indices": True,
                    "commit_x": True,
                    "is_fp32": False,
                    "has_k2": False,
                    "chunk_size": 64,
                    "slice_k": slice_k,
                    "block_v": sched.scan_block_v,
                },
            ),
            sched.scan_warps,
            sched.scan_stages,
            sched.lds_only_fences,
        )

    def _out_spec(
        sig: dict[str, str], sched: GdnChunkPlan, *, fused_norm: bool = False
    ) -> tuple[ASTSource, int, int | None, bool]:
        return (
            ASTSource(
                gdn_chunk_output_kernel,
                sig,
                constexprs={
                    "has_g": True,
                    "fuse_norm": fused_norm,
                    "has_norm_weight": fused_norm,
                    "has_norm_gate": fused_norm,
                    "norm_gate_silu": True,
                    "is_fp32": False,
                    "pre_decay_q": sched.out_pre_decay_q,
                    "chunk_size": 64,
                    "block_k": sched.out_block_k,
                    "block_v": sched.out_block_v,
                },
            ),
            sched.out_warps,
            sched.out_stages,
            sched.lds_only_fences,
        )

    recurrent_specs: list[tuple[ASTSource, int, int | None, bool]] = [
        _rec_spec(128),
        _rec_spec(128, d_v=128, fused=True),
        _rec_spec(128, d_v=160, fused=True),
        _rec_spec(64, d_v=64, fused=True),
    ]
    chunk_prep_specs: list[tuple[ASTSource, int, int | None, bool]] = [
        (
            ASTSource(
                gdn_prepare_qk_kernel,
                prep_sig,
                constexprs={
                    "use_qk_l2norm": True,
                    "block_t": sched_bf16.prep_block_t,
                    "block_k": 128,
                },
            ),
            4,
            None,
            False,
        ),
        (
            ASTSource(
                gdn_chunk_kkt_cumsum_kernel,
                kkt_sig,
                constexprs={
                    "has_g": True,
                    "fuse_softplus": True,
                    "has_dt_bias": True,
                    "is_fp32": False,
                    "chunk_size": 64,
                    "block_k": 128,
                },
            ),
            4,
            None,
            sched_bf16.lds_only_fences,
        ),
        (
            ASTSource(
                gdn_chunk_solve_tril_kernel,
                tril_sig,
                constexprs={},
            ),
            sched_bf16.tril_warps,
            None,
            sched_bf16.lds_only_fences,
        ),
        (
            ASTSource(
                gdn_chunk_wy_kernel,
                wy_sig,
                constexprs={
                    "has_g": True,
                    "fuse_softplus": True,
                    "is_fp32": False,
                    "chunk_size": 64,
                    "block_d": sched_bf16.wy_block_d,
                },
            ),
            sched_bf16.wy_warps,
            1,
            sched_bf16.lds_only_fences,
        ),
        (
            ASTSource(
                softplus_decay_gates_kernel,
                gate_sig,
                constexprs={"is_2d_strided": False, "has_dt_bias": True, "block_h": 64},
            ),
            1,
            None,
            False,
        ),
    ]
    chunk_scan_out_specs: list[tuple[ASTSource, int, int | None, bool]] = [
        _scan_spec(sched_bf16, 128),
        _out_spec(out_sig, sched_bf16, fused_norm=True),
        *(
            [_out_spec(out_fp16_sig, sched_fp16, fused_norm=True)]
            if sched_fp16.out_block_v >= 128
            else []
        ),
        _out_spec({**out_fp16_sig, "o_ptr": "*fp32"}, sched_fp16, fused_norm=False),
    ]
    if target.backend == "hip":
        sched_d64 = _chunk_plan("bfloat16", 64, 64)
        recurrent_specs.extend(
            [
                _rec_spec(64),
                _rec_spec(128, d_v=128, fused=True, seq_len=4),
                _rec_spec(256),
            ]
        )
        chunk_scan_out_specs.extend(
            [
                _scan_spec(sched_d64, 64),
                _out_spec(out_sig, sched_d64, fused_norm=True),
            ]
        )

    def _conv_rec_spec(
        bk: int,
        *,
        d_v: int = 128,
        has_rms_norm: bool = False,
        seq_len: int = 1,
        use_qk_l2norm: bool = True,
        pow2_ring: bool = True,
        kernel_size: int = 4,
        commit_x: bool = True,
    ) -> tuple[ASTSource, int, int | None, bool]:
        sched = be.plan_gdn_recurrent(
            accel,
            GdnRecurrentInputs(
                block_k=bk,
                d_v=d_v,
                has_rms_norm=has_rms_norm and use_qk_l2norm,
                seq_len=seq_len if use_qk_l2norm else max(seq_len, 4),
                commit=commit_x,
            ),
        )
        fuse_norm = has_rms_norm and sched.block_v >= d_v
        sig = rec_sig if (not has_rms_norm or fuse_norm) else {**rec_sig, "o_ptr": "*fp32"}
        return (
            ASTSource(
                gdn_recurrent_kernel,
                sig,
                constexprs={
                    "has_g": True,
                    "fuse_softplus": True,
                    "has_dt_bias": True,
                    "use_qk_l2norm": use_qk_l2norm,
                    "fuse_norm": fuse_norm,
                    "has_norm_weight": fuse_norm,
                    "has_norm_gate": fuse_norm,
                    "norm_gate_silu": True,
                    "has_state": True,
                    "has_state_indices": True,
                    "has_pending": False,
                    "has_conv": True,
                    "has_conv_bias": True,
                    "apply_silu": True,
                    "has_conv_state": True,
                    "pow2_ring": pow2_ring,
                    "kernel_size": kernel_size,
                    "commit_x": commit_x,
                    "block_k": bk,
                    "block_v": sched.block_v,
                },
            ),
            sched.num_warps,
            None,
            sched.lds_only_fences,
        )

    conv_recurrent_d128_specs: list[tuple[ASTSource, int, int | None, bool]] = [
        _conv_rec_spec(128, d_v=128, has_rms_norm=False, pow2_ring=True),
        _conv_rec_spec(128, d_v=128, has_rms_norm=False, pow2_ring=False),
        _conv_rec_spec(128, d_v=128, has_rms_norm=False, pow2_ring=True, commit_x=False),
        _conv_rec_spec(128, d_v=128, has_rms_norm=True, pow2_ring=True),
        _conv_rec_spec(128, d_v=128, has_rms_norm=True, use_qk_l2norm=False),
    ]
    conv_recurrent_aux_specs: list[tuple[ASTSource, int, int | None, bool]] = [
        _conv_rec_spec(64, d_v=64, has_rms_norm=True, pow2_ring=True),
        _conv_rec_spec(64, d_v=64, has_rms_norm=True, use_qk_l2norm=False),
        _conv_rec_spec(64, d_v=64, has_rms_norm=False, pow2_ring=True),
        _conv_rec_spec(64, d_v=32, has_rms_norm=True, pow2_ring=False),
        _conv_rec_spec(256, d_v=128, has_rms_norm=False, pow2_ring=True),
    ]
    if target.backend == "cuda" and accel.architecture in ("sm80", "sm86", "sm89"):
        # Wider-head (total_heads >= 48) commit=True path requires contiguous 16-aligned state.
        sched_h48 = be.plan_gdn_recurrent(
            accel,
            GdnRecurrentInputs(
                block_k=128,
                d_v=128,
                has_rms_norm=True,
                total_heads=48,
                commit=True,
                state_contiguous=True,
            ),
        )
        eq1_keys = {
            "stride_qd",
            "stride_kd",
            "stride_vd",
            "stride_nw",
            "stride_zd",
            "stride_wk",
            "stride_cb",
            "stride_cp",
            "stride_sv",
            "stride_si",
            "stride_pkd",
            "stride_pvd",
            "stride_pl",
        }
        contig_sig = {k: v for k, v in rec_sig.items() if k not in eq1_keys}
        contig_sig["o_ptr"] = "*fp32"
        arg_names = list(gdn_recurrent_kernel.arg_names)
        div16_keys = (
            "state_ptr",
            "q_ptr",
            "k_ptr",
            "v_ptr",
            "o_ptr",
            "d_k",
            "d_v",
            "stride_sb",
            "stride_sh",
            "stride_sk",
            "stride_ob",
            "stride_ot",
            "stride_oh",
        )
        contig_attrs = {(arg_names.index(k),): [["tt.divisibility", 16]] for k in div16_keys}
        conv_recurrent_d128_specs.append(
            (
                ASTSource(
                    gdn_recurrent_kernel,
                    contig_sig,
                    constexprs={
                        "has_g": True,
                        "fuse_softplus": True,
                        "has_dt_bias": True,
                        "use_qk_l2norm": True,
                        "fuse_norm": False,
                        "has_norm_weight": False,
                        "has_norm_gate": False,
                        "norm_gate_silu": True,
                        "has_state": True,
                        "has_state_indices": True,
                        "has_pending": False,
                        "has_conv": True,
                        "has_conv_bias": True,
                        "apply_silu": True,
                        "has_conv_state": True,
                        "pow2_ring": True,
                        "kernel_size": 4,
                        "commit_x": True,
                        "block_k": 128,
                        "block_v": sched_h48.block_v,
                        **dict.fromkeys(eq1_keys, 1),
                    },
                    attrs=contig_attrs,
                ),
                sched_h48.num_warps,
                None,
                sched_h48.lds_only_fences,
            )
        )
    groups: dict[str, list[tuple[ASTSource, int, int | None, bool]]] = {
        "recurrent": recurrent_specs,
        "chunk_prep": chunk_prep_specs,
        "chunk_scan_out": chunk_scan_out_specs,
        "conv_recurrent_d128": conv_recurrent_d128_specs,
        "conv_recurrent_aux": conv_recurrent_aux_specs,
    }
    if target.backend == "hip":
        groups["conv_recurrent_rdna4_mt"] = [
            _conv_rec_spec(128, d_v=128, has_rms_norm=True, seq_len=4, pow2_ring=True),
            _conv_rec_spec(128, d_v=128, has_rms_norm=True, seq_len=4, pow2_ring=False),
            _conv_rec_spec(
                128, d_v=128, has_rms_norm=True, seq_len=4, pow2_ring=True, commit_x=False
            ),
        ]
    return groups


_GDN_COMMON_GROUPS = (
    "recurrent",
    "chunk_prep",
    "chunk_scan_out",
    "conv_recurrent_d128",
    "conv_recurrent_aux",
)
_GDN_PRIMARY_COMPILE_CASES = [
    *[
        pytest.param(GPUTarget("cuda", arch, 32), group, id=f"cuda-{arch}-{group}")
        for arch in (80, 89, 120)
        for group in _GDN_COMMON_GROUPS
    ],
    *[
        pytest.param(
            GPUTarget("hip", "gfx1201", 32),
            group,
            marks=_HIP,
            id=f"hip-gfx1201-{group}",
        )
        for group in (*_GDN_COMMON_GROUPS, "conv_recurrent_rdna4_mt")
    ],
]


@pytest.mark.parametrize(("target", "group"), _GDN_PRIMARY_COMPILE_CASES)
def test_gdn_and_gate_kernels_compile_zero_spills(target: GPUTarget, group: str) -> None:
    for source, num_warps, num_stages, lds_only_fences in _gdn_zero_spill_spec_groups(target)[
        group
    ]:
        _assert_zero_spills(
            source,
            target=target,
            num_warps=num_warps,
            num_stages=num_stages,
            lds_only_fences=lds_only_fences,
        )


@pytest.mark.parametrize(
    "target",
    [
        GPUTarget("cuda", 86, 32),
        GPUTarget("cuda", 121, 32),
        pytest.param(GPUTarget("hip", "gfx1200", 32), marks=_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_gdn_and_gate_kernels_secondary_targets_smoke_compile_zero_spills(
    target: GPUTarget,
) -> None:
    """Smoke-check identical-ISA secondary targets across recurrent, scan, and output kernels."""
    groups = _gdn_zero_spill_spec_groups(target)

    def _constexpr(source: ASTSource, name: str) -> object:
        return source.constants.get((source.fn.arg_names.index(name),))

    smoke_specs = [
        next(
            spec
            for spec in groups["conv_recurrent_d128"]
            if _constexpr(spec[0], "has_conv")
            and _constexpr(spec[0], "use_qk_l2norm")
            and (_constexpr(spec[0], "fuse_norm") or spec[0].signature["o_ptr"] == "*fp32")
        ),
        next(
            spec for spec in groups["chunk_scan_out"] if spec[0].fn is gdn_chunk_state_scan_kernel
        ),
        next(spec for spec in groups["chunk_scan_out"] if spec[0].fn is gdn_chunk_output_kernel),
    ]
    for source, num_warps, num_stages, lds_only_fences in smoke_specs:
        _assert_zero_spills(
            source,
            target=target,
            num_warps=num_warps,
            num_stages=num_stages,
            lds_only_fences=lds_only_fences,
        )
