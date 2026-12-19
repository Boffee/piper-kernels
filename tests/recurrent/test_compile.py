"""Offline zero-spill Triton compilation tests for recurrent kernels across NVIDIA and AMD."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from _accelerators import rocm_fences_only_lds
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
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


def _backend_for(target: AcceleratorTarget) -> RecurrentBackend:
    return nv_backend.BACKEND if target.is_nvidia_cuda else amd_backend.BACKEND


def _compile_options(
    num_warps: int,
    num_stages: int | None = None,
    lds_only_fences: bool = False,
) -> dict[str, object]:
    options: dict[str, object] = {
        "num_warps": num_warps,
        **lds_only_fence_options(lds_only_fences),
    }
    if num_stages is not None:
        options["num_stages"] = num_stages
    return options


@pytest.mark.parametrize(
    "target",
    [
        *[cuda_target(arch) for arch in (80, 120)],
        *[
            pytest.param(hip_target(arch), marks=REQUIRES_LINUX_HIP)
            for arch in ("gfx1200", "gfx1201")
        ],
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
    for pow2_ring in (True, False):
        compile_and_assert_zero_spills(
            ASTSource(
                causal_conv1d_step_kernel,
                common_sig,
                constexprs={
                    "has_bias": True,
                    "apply_silu": True,
                    "has_state": True,
                    "pow2_ring": pow2_ring,
                    "has_state_indices": True,
                    "commit_x": True,
                    "block_c": wide_plan.block_c,
                },
            ),
            target,
            {"num_warps": wide_plan.step_warps},
        )
    for plan in (narrow_plan, wide_plan):
        for pow2_ring in (True, False):
            compile_and_assert_zero_spills(
                ASTSource(
                    causal_conv1d_prefill_kernel,
                    common_sig,
                    constexprs={
                        "has_bias": True,
                        "apply_silu": True,
                        "has_state": True,
                        "pow2_ring": pow2_ring,
                        "has_state_indices": True,
                        "block_t": plan.prefill_block_t,
                        "block_c": plan.block_c,
                    },
                ),
                target,
                {"num_warps": plan.prefill_warps},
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
    for pow2_ring in (True, False):
        compile_and_assert_zero_spills(
            ASTSource(
                causal_conv1d_commit_state_kernel,
                commit_sig,
                constexprs={
                    "pow2_ring": pow2_ring,
                    "has_state_indices": True,
                    "block_c": wide_plan.block_c,
                },
            ),
            target,
            {"num_warps": wide_plan.step_warps},
        )


@dataclass(frozen=True, slots=True)
class _ConvRecOpts:
    bk: int
    d_v: int = 128
    has_rms_norm: bool = False
    seq_len: int = 1
    use_qk_l2norm: bool = True
    pow2_ring: bool = True
    commit_x: bool = True
    has_pending: bool = False
    update_pending: bool = False
    force_split_v_norm: bool = False
    o_tmp_dtype: str = "*bf16"
    has_decay_lower_bound: bool = False
    norm_before_gate: bool = True


def _build_conv_rec_spec(
    target: GPUTarget,
    accel: AcceleratorTarget,
    be: RecurrentBackend,
    rec_sig: dict[str, str],
    opts: _ConvRecOpts,
) -> tuple[ASTSource, int, int | None, bool]:
    sched = be.plan_gdn_recurrent(
        accel,
        GdnRecurrentInputs(
            block_k=opts.bk,
            d_v=opts.d_v,
            has_rms_norm=opts.has_rms_norm,
            seq_len=opts.seq_len,
            commit=opts.commit_x,
            has_pending=opts.has_pending,
        ),
    )
    fuse_norm = opts.has_rms_norm and sched.block_v >= opts.d_v
    grid_v = (opts.d_v + sched.block_v - 1) // sched.block_v
    fuse_norm_split_v = (
        opts.has_rms_norm
        and (not fuse_norm)
        and (sched.fuse_norm_split_v or opts.force_split_v_norm)
        and grid_v > 1
        and opts.d_v <= 256
    )
    norm_fused = fuse_norm or fuse_norm_split_v
    full_v = 1
    if fuse_norm_split_v:
        full_v = 16
        while full_v < opts.d_v:
            full_v *= 2
    sig = (
        {**rec_sig, "o_tmp_ptr": opts.o_tmp_dtype}
        if (not opts.has_rms_norm or norm_fused)
        else {**rec_sig, "o_ptr": "*fp32"}
    )
    has_bar = fuse_norm_split_v or opts.update_pending
    return (
        ASTSource(
            gdn_recurrent_kernel,
            sig,
            constexprs={
                "has_g": True,
                "fuse_softplus": True,
                "has_dt_bias": True,
                "has_decay_lower_bound": opts.has_decay_lower_bound,
                "use_qk_l2norm": opts.use_qk_l2norm,
                "fuse_norm": fuse_norm,
                "fuse_norm_split_v": fuse_norm_split_v,
                "has_norm_weight": norm_fused,
                "has_norm_gate": norm_fused,
                "norm_gate_silu": True,
                "norm_before_gate": opts.norm_before_gate,
                "has_state": True,
                "has_state_indices": True,
                "has_pending": opts.has_pending,
                "update_pending": opts.update_pending,
                "pk_multi_cta": opts.update_pending,
                "ab_multi_cta": opts.update_pending and grid_v > 1,
                "has_conv": True,
                "has_conv_bias": True,
                "apply_silu": True,
                "has_conv_state": True,
                "pow2_ring": opts.pow2_ring,
                "kernel_size": 4,
                "commit_x": opts.commit_x,
                "commit_conv": opts.commit_x or opts.update_pending,
                "accelerator_backend": target.backend,
                "block_k": opts.bk,
                "block_v": sched.block_v,
                "full_v": full_v,
                "grid_v": grid_v if has_bar else 1,
            },
        ),
        sched.num_warps,
        None,
        sched.lds_only_fences,
    )


def _gdn_conv_spec_groups(
    target: GPUTarget,
    accel: AcceleratorTarget,
    be: RecurrentBackend,
    rec_sig: dict[str, str],
) -> dict[str, list[tuple[ASTSource, int, int | None, bool]]]:
    def _spec(opts: _ConvRecOpts) -> tuple[ASTSource, int, int | None, bool]:
        return _build_conv_rec_spec(target, accel, be, rec_sig, opts)

    conv_recurrent_d128_specs = [
        _spec(_ConvRecOpts(128, d_v=128, has_rms_norm=False, pow2_ring=True)),
        _spec(_ConvRecOpts(128, d_v=128, has_rms_norm=False, pow2_ring=False)),
        _spec(_ConvRecOpts(128, d_v=128, has_rms_norm=False, pow2_ring=True, commit_x=False)),
        _spec(_ConvRecOpts(128, d_v=128, has_rms_norm=True, pow2_ring=True)),
        _spec(_ConvRecOpts(128, d_v=128, has_rms_norm=True, use_qk_l2norm=False)),
    ]
    conv_recurrent_aux_specs = [
        _spec(_ConvRecOpts(64, d_v=64, has_rms_norm=True, pow2_ring=True)),
        _spec(_ConvRecOpts(64, d_v=64, has_rms_norm=True, use_qk_l2norm=False)),
        _spec(_ConvRecOpts(64, d_v=64, has_rms_norm=False, pow2_ring=True)),
        _spec(_ConvRecOpts(64, d_v=32, has_rms_norm=True, pow2_ring=False)),
        _spec(_ConvRecOpts(256, d_v=128, has_rms_norm=False, pow2_ring=True)),
    ]
    if target.backend == "cuda" and accel.architecture in ("sm80", "sm86", "sm89"):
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
                        "has_decay_lower_bound": False,
                        "use_qk_l2norm": True,
                        "fuse_norm": False,
                        "fuse_norm_split_v": False,
                        "has_norm_weight": False,
                        "has_norm_gate": False,
                        "norm_gate_silu": True,
                        "norm_before_gate": True,
                        "has_state": True,
                        "has_state_indices": True,
                        "has_pending": False,
                        "update_pending": False,
                        "pk_multi_cta": False,
                        "ab_multi_cta": False,
                        "has_conv": True,
                        "has_conv_bias": True,
                        "apply_silu": True,
                        "has_conv_state": True,
                        "pow2_ring": True,
                        "kernel_size": 4,
                        "commit_x": True,
                        "commit_conv": True,
                        "accelerator_backend": "cuda",
                        "block_k": 128,
                        "block_v": sched_h48.block_v,
                        "full_v": 1,
                        "grid_v": 1,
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
        "conv_recurrent_d128": conv_recurrent_d128_specs,
        "conv_recurrent_aux": conv_recurrent_aux_specs,
        "conv_recurrent_spec_verify": [
            _spec(
                _ConvRecOpts(
                    128,
                    d_v=128,
                    has_rms_norm=True,
                    seq_len=6,
                    pow2_ring=True,
                    commit_x=False,
                    has_pending=True,
                    update_pending=True,
                    force_split_v_norm=True,
                    o_tmp_dtype="*bf16",
                )
            ),
            _spec(
                _ConvRecOpts(
                    128,
                    d_v=128,
                    has_rms_norm=True,
                    seq_len=6,
                    pow2_ring=False,
                    commit_x=False,
                    has_pending=True,
                    update_pending=True,
                    force_split_v_norm=True,
                    o_tmp_dtype="*fp32",
                )
            ),
            _spec(
                _ConvRecOpts(
                    128,
                    d_v=128,
                    has_rms_norm=False,
                    seq_len=6,
                    pow2_ring=True,
                    commit_x=False,
                    has_pending=True,
                    update_pending=True,
                )
            ),
            _spec(
                _ConvRecOpts(
                    64,
                    d_v=64,
                    has_rms_norm=True,
                    seq_len=4,
                    pow2_ring=True,
                    commit_x=False,
                    has_pending=True,
                    update_pending=True,
                )
            ),
        ],
    }
    if target.backend == "hip":
        groups["conv_recurrent_rdna4_mt"] = [
            _spec(_ConvRecOpts(128, d_v=128, has_rms_norm=True, seq_len=4, pow2_ring=True)),
            _spec(_ConvRecOpts(128, d_v=128, has_rms_norm=True, seq_len=4, pow2_ring=False)),
            _spec(
                _ConvRecOpts(
                    128, d_v=128, has_rms_norm=True, seq_len=4, pow2_ring=True, commit_x=False
                )
            ),
        ]
    return groups


def _gdn_zero_spill_spec_groups(
    target: GPUTarget,
) -> dict[str, list[tuple[ASTSource, int, int | None, bool]]]:
    accel = AcceleratorTarget.from_compiler_target(target)
    be = _backend_for(accel)

    def _chunk_plan(
        dtype: GdnDtypeKey,
        block_k: int,
        d_v: int,
    ) -> GdnChunkPlan:
        return be.plan_gdn_chunk(
            accel,
            GdnChunkInputs(
                dtype=dtype,
                block_k=block_k,
                d_v=d_v,
            ),
        )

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
        "bar_ptr": "*i32",
        "o_tmp_ptr": "*bf16",
        "o_ptr": "*bf16",
        **dict.fromkeys(
            (
                "seq_len",
                "h_k",
                "h_v",
                "d_k",
                "d_v",
                "n_h",
                "gqa_ratio",
                "num_slots",
                "num_conv_slots",
                "ring_size",
                "pend_cap",
                "ab_bar_off",
                "norm_bar_off",
            ),
            "i32",
        ),
        "scale": "fp32",
        "decay_lower_bound": "fp32",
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
                "stride_kp",
                "stride_kd",
                "stride_vb",
                "stride_vt",
                "stride_vh",
                "stride_vp",
                "stride_vd",
                "stride_gb",
                "stride_gt",
                "stride_gh",
                "stride_bb",
                "stride_bt",
                "stride_bh",
                "stride_bp",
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
                "stride_pkp",
                "stride_pkd",
                "stride_pvb",
                "stride_pvt",
                "stride_pvh",
                "stride_pvp",
                "stride_pvd",
                "stride_pgb",
                "stride_pgt",
                "stride_pgh",
                "stride_pbb",
                "stride_pbt",
                "stride_pbh",
                "stride_pbp",
                "stride_pl",
                "stride_otb",
                "stride_ott",
                "stride_oth",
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
        **dict.fromkeys(("seq_len", "h_k", "d_k", "n_h"), "i32"),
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
                "stride_kp",
                "stride_kd",
                "stride_qob",
                "stride_qot",
                "stride_qoh",
                "stride_kob",
                "stride_kot",
                "stride_koh",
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
        **dict.fromkeys(("seq_len", "h_v", "d_k", "n_h", "gqa_ratio"), "i32"),
        "decay_lower_bound": "fp32",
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
                "stride_bp",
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
        **dict.fromkeys(("seq_len", "h_v", "d_k", "d_v", "n_h", "gqa_ratio"), "i32"),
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
                "stride_vp",
                "stride_vd",
                "stride_gcb",
                "stride_gct",
                "stride_gch",
                "stride_bb",
                "stride_bt",
                "stride_bh",
                "stride_bp",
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
            ("seq_len", "num_chunks", "h_v", "d_k", "d_v", "n_h", "gqa_ratio", "num_slots"),
            "i32",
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
        "g_ptr": "*fp32",
        "a_log_ptr": "*fp32",
        "dt_bias_ptr": "*fp32",
        "nw_ptr": "*bf16",
        "z_ptr": "*bf16",
        "o_ptr": "*bf16",
        **dict.fromkeys(("seq_len", "h_v", "d_k", "d_v", "n_h", "gqa_ratio"), "i32"),
        "scale": "fp32",
        "decay_lower_bound": "fp32",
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
                "stride_gb",
                "stride_gt",
                "stride_gh",
                "stride_alog",
                "stride_dt",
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
        "decay_lower_bound": "fp32",
    }

    def _rec_spec(
        block_k: int,
        *,
        d_v: int = 0,
        fused: bool = False,
        seq_len: int = 1,
        norm_before_gate: bool = True,
        has_decay_lower_bound: bool = False,
    ) -> tuple[ASTSource, int, int | None, bool]:
        rec = be.plan_gdn_recurrent(
            accel,
            GdnRecurrentInputs(
                block_k=block_k,
                d_v=d_v,
                has_rms_norm=fused,
                seq_len=seq_len,
                has_pending=True,
            ),
        )
        fuse_norm = fused and d_v > 0 and rec.block_v >= d_v
        grid_v = (d_v + rec.block_v - 1) // rec.block_v if d_v > 0 else 1
        fuse_norm_split_v = (
            fused and (not fuse_norm) and rec.fuse_norm_split_v and grid_v > 1 and d_v <= 256
        )
        norm_fused = fuse_norm or fuse_norm_split_v
        full_v = 1
        if fuse_norm_split_v:
            full_v = 16
            while full_v < d_v:
                full_v *= 2
        sig = {**rec_sig, "o_ptr": "*fp32"} if (fused and not norm_fused) else rec_sig
        return (
            ASTSource(
                gdn_recurrent_kernel,
                sig,
                constexprs={
                    "has_g": True,
                    "fuse_softplus": fused,
                    "has_dt_bias": fused,
                    "has_decay_lower_bound": has_decay_lower_bound,
                    "use_qk_l2norm": True,
                    "fuse_norm": fuse_norm,
                    "fuse_norm_split_v": fuse_norm_split_v,
                    "has_norm_weight": norm_fused,
                    "has_norm_gate": norm_fused,
                    "norm_gate_silu": True,
                    "norm_before_gate": norm_before_gate,
                    "has_state": True,
                    "has_state_indices": True,
                    "has_pending": True,
                    "update_pending": False,
                    "pk_multi_cta": False,
                    "ab_multi_cta": False,
                    "has_conv": False,
                    "has_conv_bias": False,
                    "apply_silu": False,
                    "has_conv_state": False,
                    "pow2_ring": False,
                    "kernel_size": 1,
                    "commit_x": True,
                    "commit_conv": True,
                    "accelerator_backend": target.backend,
                    "block_k": block_k,
                    "block_v": rec.block_v,
                    "full_v": full_v,
                    "grid_v": grid_v if fuse_norm_split_v else 1,
                },
            ),
            rec.num_warps,
            None,
            rec.lds_only_fences,
        )

    def _scan_spec(
        sched: GdnChunkPlan,
        slice_k: int,
    ) -> tuple[ASTSource, int, int | None, bool]:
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
        sig: dict[str, str],
        sched: GdnChunkPlan,
        *,
        fused_norm: bool = False,
        norm_before_gate: bool = True,
        fuse_softplus: bool = True,
        has_decay_lower_bound: bool = False,
    ) -> tuple[ASTSource, int, int | None, bool]:
        return (
            ASTSource(
                gdn_chunk_output_kernel,
                sig,
                constexprs={
                    "has_g": True,
                    "fuse_softplus": fuse_softplus,
                    "has_dt_bias": fuse_softplus,
                    "has_decay_lower_bound": has_decay_lower_bound,
                    "fuse_norm": fused_norm,
                    "has_norm_weight": fused_norm,
                    "has_norm_gate": fused_norm,
                    "norm_gate_silu": True,
                    "norm_before_gate": norm_before_gate,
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

    def _prep_spec(sched: GdnChunkPlan) -> tuple[ASTSource, int, int | None, bool]:
        return (
            ASTSource(
                gdn_prepare_qk_kernel,
                prep_sig,
                constexprs={
                    "use_qk_l2norm": True,
                    "block_t": sched.prep_block_t,
                    "block_k": 128,
                },
            ),
            4,
            None,
            False,
        )

    def _kkt_spec(
        sched: GdnChunkPlan,
        *,
        has_decay_lower_bound: bool = False,
    ) -> tuple[ASTSource, int, int | None, bool]:
        return (
            ASTSource(
                gdn_chunk_kkt_cumsum_kernel,
                kkt_sig,
                constexprs={
                    "has_g": True,
                    "fuse_softplus": True,
                    "has_dt_bias": True,
                    "has_decay_lower_bound": has_decay_lower_bound,
                    "is_fp32": False,
                    "chunk_size": 64,
                    "block_k": 128,
                },
            ),
            4,
            None,
            sched.lds_only_fences,
        )

    def _wy_spec(sched: GdnChunkPlan) -> tuple[ASTSource, int, int | None, bool]:
        return (
            ASTSource(
                gdn_chunk_wy_kernel,
                wy_sig,
                constexprs={
                    "has_g": True,
                    "fuse_softplus": True,
                    "is_fp32": False,
                    "chunk_size": 64,
                    "block_d": sched.wy_block_d,
                },
            ),
            sched.wy_warps,
            1,
            sched.lds_only_fences,
        )

    def _gate_spec(
        *, has_decay_lower_bound: bool = False
    ) -> tuple[ASTSource, int, int | None, bool]:
        return (
            ASTSource(
                softplus_decay_gates_kernel,
                gate_sig,
                constexprs={
                    "is_2d_strided": False,
                    "has_dt_bias": True,
                    "has_decay_lower_bound": has_decay_lower_bound,
                    "block_h": 64,
                },
            ),
            1,
            None,
            False,
        )

    recurrent_specs: list[tuple[ASTSource, int, int | None, bool]] = [
        _rec_spec(128),
        _rec_spec(128, d_v=128, fused=True),
        _rec_spec(128, d_v=128, fused=True, norm_before_gate=False),
        _rec_spec(128, d_v=160, fused=True),
        _rec_spec(64, d_v=64, fused=True),
    ]
    chunk_prep_specs: list[tuple[ASTSource, int, int | None, bool]] = [
        _prep_spec(sched_bf16),
        _kkt_spec(sched_bf16),
        (
            ASTSource(gdn_chunk_solve_tril_kernel, tril_sig, constexprs={}),
            sched_bf16.tril_warps,
            None,
            sched_bf16.lds_only_fences,
        ),
        _wy_spec(sched_bf16),
        _gate_spec(),
    ]
    chunk_scan_out_specs: list[tuple[ASTSource, int, int | None, bool]] = [
        _scan_spec(sched_bf16, 128),
        _out_spec(out_sig, sched_bf16, fused_norm=True),
        _out_spec(out_sig, sched_bf16, fused_norm=True, norm_before_gate=False),
        _out_spec(out_sig, sched_bf16, fused_norm=False, fuse_softplus=False),
        *(
            [_out_spec(out_fp16_sig, sched_fp16, fused_norm=True)]
            if sched_fp16.out_block_v >= 128
            else []
        ),
        _out_spec({**out_fp16_sig, "o_ptr": "*fp32"}, sched_fp16, fused_norm=False),
    ]
    sched_bf16_v64 = _chunk_plan("bfloat16", 128, 64)
    multi_step_gdp_specs: list[tuple[ASTSource, int, int | None, bool]] = [
        _rec_spec(
            128,
            d_v=64,
            fused=True,
            norm_before_gate=False,
            has_decay_lower_bound=True,
        ),
        _build_conv_rec_spec(
            target,
            accel,
            be,
            rec_sig,
            _ConvRecOpts(
                128,
                d_v=64,
                has_rms_norm=True,
                seq_len=1,
                pow2_ring=True,
                has_decay_lower_bound=True,
                norm_before_gate=False,
            ),
        ),
        _build_conv_rec_spec(
            target,
            accel,
            be,
            rec_sig,
            _ConvRecOpts(
                128,
                d_v=64,
                has_rms_norm=True,
                seq_len=4,
                pow2_ring=True,
                commit_x=False,
                has_pending=True,
                update_pending=True,
                has_decay_lower_bound=True,
                norm_before_gate=False,
            ),
        ),
        _build_conv_rec_spec(
            target,
            accel,
            be,
            rec_sig,
            _ConvRecOpts(
                64,
                d_v=64,
                has_rms_norm=True,
                seq_len=4,
                pow2_ring=True,
                commit_x=False,
                has_pending=True,
                update_pending=True,
                has_decay_lower_bound=True,
            ),
        ),
        _build_conv_rec_spec(
            target,
            accel,
            be,
            rec_sig,
            _ConvRecOpts(
                128,
                d_v=128,
                has_rms_norm=True,
                seq_len=4,
                pow2_ring=False,
                commit_x=False,
                has_pending=True,
                update_pending=True,
                force_split_v_norm=True,
                has_decay_lower_bound=True,
                norm_before_gate=False,
            ),
        ),
        _build_conv_rec_spec(
            target,
            accel,
            be,
            rec_sig,
            _ConvRecOpts(
                256,
                d_v=128,
                has_rms_norm=False,
                seq_len=1,
                pow2_ring=True,
            ),
        ),
        _build_conv_rec_spec(
            target,
            accel,
            be,
            rec_sig,
            _ConvRecOpts(
                128,
                d_v=64,
                has_rms_norm=True,
                use_qk_l2norm=False,
            ),
        ),
        _kkt_spec(sched_bf16_v64, has_decay_lower_bound=True),
        _wy_spec(sched_bf16_v64),
        _scan_spec(sched_bf16_v64, 128),
        _out_spec(
            out_sig,
            sched_bf16_v64,
            fused_norm=True,
            norm_before_gate=False,
            has_decay_lower_bound=True,
        ),
        _out_spec(
            {**out_fp16_sig, "o_ptr": "*fp32"},
            sched_fp16,
            fused_norm=False,
            has_decay_lower_bound=True,
        ),
        _gate_spec(has_decay_lower_bound=True),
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

    return {
        "recurrent": recurrent_specs,
        "chunk_prep": chunk_prep_specs,
        "chunk_scan_out": chunk_scan_out_specs,
        "multi_step_gdp": multi_step_gdp_specs,
        **_gdn_conv_spec_groups(target, accel, be, rec_sig),
    }


def _uses_last_cta_atomics(source: ASTSource) -> bool:
    if source.fn is not gdn_recurrent_kernel:
        return False
    arg_names = source.fn.arg_names
    return bool(
        source.constants.get((arg_names.index("fuse_norm_split_v"),))
        or source.constants.get((arg_names.index("update_pending"),))
    )


_GDN_COMMON_GROUPS = (
    "recurrent",
    "chunk_prep",
    "chunk_scan_out",
    "multi_step_gdp",
    "conv_recurrent_d128",
    "conv_recurrent_aux",
    "conv_recurrent_spec_verify",
)
_GDN_PRIMARY_COMPILE_CASES = [
    *[
        pytest.param(cuda_target(arch), group, id=f"cuda-{arch}-{group}")
        for arch in (80, 89, 120)
        for group in _GDN_COMMON_GROUPS
    ],
    *[
        pytest.param(
            hip_target("gfx1201"),
            group,
            marks=REQUIRES_LINUX_HIP,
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
        uses_bar = _uses_last_cta_atomics(source)
        compiled = compile_and_assert_zero_spills(
            source,
            target,
            _compile_options(num_warps, num_stages, lds_only_fences),
            check_global_scratch=target.backend == "hip",
            check_lds_only_fences=lds_only_fences and (not uses_bar),
        )
        if uses_bar and target.backend == "hip":
            amdgcn = compiled.asm["amdgcn"]
            assert isinstance(amdgcn, str)
            assert "s_wait_storecnt 0x0" in amdgcn
            assert "global_atomic_add_u32" in amdgcn
            assert "global_atomic_swap_b32" in amdgcn
            assert "scope:SCOPE_DEV" in amdgcn
            # Only the arrive_last_cta device-scope acq_rel atomics (at most 3) emit global_inv;
            # inner recurrence reductions remain LDS-only with zero global_inv when ROCm enables
            # LDS-only barrier fences.
            if lds_only_fences and rocm_fences_only_lds():
                assert amdgcn.count("global_inv") <= 3
        elif uses_bar and target.backend == "cuda":
            ptx = compiled.asm["ptx"]
            assert isinstance(ptx, str)
            assert "atom.global.gpu.acq_rel.add.u32" in ptx
            assert "atom.global.gpu.relaxed.exch.b32" in ptx
            if source.constants.get((source.fn.arg_names.index("fuse_norm_split_v"),)):
                assert "st.global.cg." in ptx
                assert "ld.global.cg." in ptx


@pytest.mark.parametrize(
    "target",
    [
        cuda_target(86),
        cuda_target(121),
        pytest.param(hip_target("gfx1200"), marks=REQUIRES_LINUX_HIP),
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
            and (
                _constexpr(spec[0], "fuse_norm")
                or _constexpr(spec[0], "fuse_norm_split_v")
                or spec[0].signature["o_ptr"] == "*fp32"
            )
        ),
        groups["conv_recurrent_spec_verify"][0],
        next(
            spec for spec in groups["chunk_scan_out"] if spec[0].fn is gdn_chunk_state_scan_kernel
        ),
        next(spec for spec in groups["chunk_scan_out"] if spec[0].fn is gdn_chunk_output_kernel),
        next(
            spec
            for spec in groups["multi_step_gdp"]
            if spec[0].fn is gdn_recurrent_kernel
            and _constexpr(spec[0], "has_conv")
            and not _constexpr(spec[0], "has_pending")
        ),
        next(
            spec
            for spec in groups["multi_step_gdp"]
            if spec[0].fn is gdn_recurrent_kernel
            and _constexpr(spec[0], "has_pending")
            and _constexpr(spec[0], "update_pending")
        ),
        next(spec for spec in groups["multi_step_gdp"] if spec[0].fn is gdn_chunk_wy_kernel),
        next(
            spec for spec in groups["multi_step_gdp"] if spec[0].fn is gdn_chunk_state_scan_kernel
        ),
        next(spec for spec in groups["multi_step_gdp"] if spec[0].fn is gdn_chunk_output_kernel),
    ]
    for source, num_warps, num_stages, lds_only_fences in smoke_specs:
        uses_bar = _uses_last_cta_atomics(source)
        compile_and_assert_zero_spills(
            source,
            target,
            _compile_options(num_warps, num_stages, lds_only_fences),
            check_global_scratch=target.backend == "hip",
            check_lds_only_fences=lds_only_fences and (not uses_bar),
        )


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP, id="hip-gfx1201"),
        pytest.param(hip_target("gfx1200"), marks=REQUIRES_LINUX_HIP, id="hip-gfx1200"),
    ],
)
def test_gdn_rdna4_m1_decode_zero_vgpr_and_scratch_spills(target: GPUTarget) -> None:
    """Specialized M=1 fused conv+norm decode compiles with 0 VGPR/SGPR spills and 0 scratch."""
    groups = _gdn_zero_spill_spec_groups(target)
    arg_names = gdn_recurrent_kernel.arg_names

    # 1. Single-step (n_h=1, equal_to_1) D_v=128 full-head RMSNorm M=1 decode.
    base_source, num_warps, num_stages, lds_only_fences = groups["conv_recurrent_d128"][3]
    sig = {
        k: ("i32" if v == "i64" else v)
        for k, v in base_source.signature.items()
        if k not in ("seq_len", "n_h")
    }
    constants = {arg_names[idx[0]]: val for idx, val in base_source.constants.items()}
    constants["seq_len"] = 1
    constants["n_h"] = 1
    assert constants["block_v"] == 128
    assert constants["fuse_norm"] is True
    assert num_warps == 16
    compile_and_assert_zero_spills(
        ASTSource(gdn_recurrent_kernel, sig, constexprs=constants),
        target,
        _compile_options(num_warps, num_stages, lds_only_fences),
        max_vgpr_spills=0,
        max_sgpr_spills=0,
        max_private_scratch_bytes=0,
        check_global_scratch=True,
        check_lds_only_fences=lds_only_fences,
        context=f"{target.arch}-m1-decode",
    )

    # 2. Multi-step (dynamic n_h) D_v=64 Mistral 5 Nano M=1 decode.
    dp_source, dp_warps, dp_stages, dp_lds = groups["multi_step_gdp"][1]
    assert dp_source.fn is gdn_recurrent_kernel
    dp_sig = {
        k: ("i32" if v == "i64" else v) for k, v in dp_source.signature.items() if k != "seq_len"
    }
    dp_constants = {arg_names[idx[0]]: val for idx, val in dp_source.constants.items()}
    dp_constants["seq_len"] = 1
    assert dp_constants["fuse_norm"] is True
    compile_and_assert_zero_spills(
        ASTSource(gdn_recurrent_kernel, dp_sig, constexprs=dp_constants),
        target,
        _compile_options(dp_warps, dp_stages, dp_lds),
        max_vgpr_spills=0,
        max_sgpr_spills=0,
        max_private_scratch_bytes=0,
        check_global_scratch=True,
        check_lds_only_fences=dp_lds,
        context=f"{target.arch}-m1-dp-decode",
    )
