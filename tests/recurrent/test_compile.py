"""Offline zero-spill Triton compilation tests for recurrent kernels across NVIDIA and AMD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch
from _accelerators import rdna4_available, rocm_fences_only_lds
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from _triton_inspection import capture_triton_launch_metadata
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon import GluonASTSource

from piper_kernels._triton.amd_compiler_workarounds import lds_only_fence_options
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import gated_delta_net
from piper_kernels.ops._recurrent._amd import backend as amd_backend
from piper_kernels.ops._recurrent._nvidia import backend as nv_backend
from piper_kernels.ops._recurrent.contracts import (
    GDN_CHUNK_PREP_BLOCK_T,
    GDN_CHUNK_PREP_WARPS,
    GDN_CHUNK_TRIL_WARPS,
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
    gdn_state_slot_transfer_kernel,
    softplus_decay_gates_kernel,
)
from piper_kernels.ops._recurrent.reference import gated_delta_net_reference


@dataclass(frozen=True, slots=True)
class _CompileSpec:
    source: ASTSource
    num_warps: int
    num_stages: int | None = None
    lds_only_fences: bool = False
    maxnreg: int | None = None
    launch_pdl: bool = False


def _sig(*groups: tuple[str, str]) -> dict[str, str]:
    return {name: typ for typ, names in groups for name in names.split()}


_CONV_SIG = _sig(
    ("*bf16", "x_ptr w_ptr bias_ptr state_ptr"),
    ("*i32", "cpos_ptr state_idx_ptr"),
    ("*bf16", "y_ptr"),
    ("i32", "seq_len channels kernel_size dilation state_len ring_size num_slots"),
    (
        "i64",
        "stride_xb stride_xt stride_xc stride_wc stride_wk stride_bias stride_sb stride_st "
        "stride_sc stride_cp stride_si stride_yb stride_yt stride_yc",
    ),
)
_CONV_PREFILL_SIG = {**_CONV_SIG, "t_start": "i32", "window_len": "i32"}
_CONV_COMMIT_EXCLUDED = frozenset(
    {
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
)
_CONV_COMMIT_SIG = {
    **{k: v for k, v in _CONV_SIG.items() if k not in _CONV_COMMIT_EXCLUDED},
    "ring_offset": "i32",
}

_REC_SIG = _sig(
    ("*bf16", "q_ptr k_ptr v_ptr"),
    ("*fp32", "g_ptr beta_ptr a_log_ptr dt_bias_ptr"),
    ("*bf16", "nw_ptr z_ptr"),
    ("*fp32", "state_ptr"),
    ("*i32", "state_idx_ptr"),
    ("*bf16", "pk_ptr pv_ptr"),
    ("*fp32", "pg_ptr pb_ptr"),
    ("*i32", "plen_ptr bar_ptr"),
    ("*bf16", "o_ptr"),
    ("i32", "seq_len h_k h_v d_k d_v n_h gqa_ratio num_slots pend_cap ab_bar_off"),
    ("fp32", "scale decay_lower_bound l2norm_eps norm_eps norm_weight_offset"),
    (
        "i64",
        "stride_qb stride_qt stride_qh stride_qd stride_kb stride_kt stride_kh stride_kp stride_kd "
        "stride_vb stride_vt stride_vh stride_vp stride_vd stride_gb stride_gt stride_gh "
        "stride_bb stride_bt stride_bh stride_bp stride_alog stride_dt stride_nwh stride_nw "
        "stride_zb stride_zt stride_zh stride_zd stride_sb stride_sh stride_sk stride_sv stride_si "
        "stride_pkb stride_pkt stride_pkh stride_pkp stride_pkd stride_pvb stride_pvt stride_pvh "
        "stride_pvp stride_pvd stride_pgb stride_pgt stride_pgh stride_pbb stride_pbt stride_pbh "
        "stride_pbp stride_pl",
    ),
)
_PREP_SIG = _sig(
    ("*bf16", "q_ptr k_ptr q_out_ptr k_out_ptr"),
    ("i32", "seq_len h_k d_k n_h"),
    ("fp32", "l2norm_eps"),
    (
        "i64",
        "stride_qb stride_qt stride_qh stride_qd stride_kb stride_kt stride_kh stride_kp stride_kd "
        "stride_qob stride_qot stride_qoh stride_kob stride_kot stride_koh",
    ),
)
_KKT_SIG = _sig(
    ("*bf16", "k_ptr"),
    ("*fp32", "g_ptr beta_ptr a_log_ptr dt_bias_ptr g_cum_ptr a_ptr"),
    ("i32", "seq_len h_v d_k n_h gqa_ratio"),
    ("fp32", "decay_lower_bound"),
    (
        "i64",
        "stride_kb stride_kt stride_kh stride_gb stride_gt stride_gh stride_bb stride_bt "
        "stride_bh stride_bp stride_alog stride_dt stride_gcb stride_gct stride_gch "
        "stride_abh stride_ac stride_ar",
    ),
)
_WY_SIG = _sig(
    ("*bf16", "t_ptr k_ptr v_ptr"),
    ("*fp32", "g_cum_ptr beta_ptr"),
    ("*bf16", "w_ptr"),
    ("*fp32", "u_ptr"),
    ("i32", "seq_len h_v d_k d_v n_h gqa_ratio"),
    (
        "i64",
        "stride_tbh stride_tc stride_tr stride_kb stride_kt stride_kh stride_vb stride_vt "
        "stride_vh stride_vp stride_vd stride_gcb stride_gct stride_gch stride_bb stride_bt "
        "stride_bh stride_bp stride_wb stride_wt stride_wh stride_ub stride_ut stride_uh",
    ),
)
_SCAN_SIG = _sig(
    ("*bf16", "k_ptr w_ptr"),
    ("*fp32", "u_ptr g_cum_ptr state_ptr"),
    ("*i32", "state_idx_ptr"),
    ("*bf16", "h_ptr v_new_ptr"),
    ("i32", "seq_len num_chunks h_v d_k d_v n_h gqa_ratio num_slots"),
    (
        "i64",
        "stride_kb stride_kt stride_kh stride_wb stride_wt stride_wh stride_ub stride_ut "
        "stride_uh stride_gcb stride_gct stride_gch stride_sb stride_sh stride_sk stride_sv "
        "stride_si stride_hbh stride_hc stride_hk stride_vnb stride_vnt stride_vnh",
    ),
)
_STATE_TRANSFER_SIG = _sig(
    ("*bf16", "user_ptr"),
    ("*fp32", "carry_ptr"),
    ("*i32", "state_idx_ptr"),
    ("i32", "num_slots h_v d_k d_v"),
    ("i64", "stride_ub stride_uh stride_uk stride_uv stride_si"),
)
_OUT_SIG = _sig(
    ("*bf16", "q_ptr k_ptr h_ptr v_new_ptr"),
    ("*fp32", "g_ptr a_log_ptr dt_bias_ptr"),
    ("*bf16", "nw_ptr z_ptr o_ptr"),
    ("i32", "seq_len h_v d_k d_v n_h gqa_ratio"),
    ("fp32", "scale decay_lower_bound norm_eps norm_weight_offset"),
    (
        "i64",
        "stride_qb stride_qt stride_qh stride_kb stride_kt stride_kh stride_hbh stride_hc "
        "stride_hk stride_vnb stride_vnt stride_vnh stride_gb stride_gt stride_gh stride_alog "
        "stride_dt stride_nwh stride_nw stride_zb stride_zt stride_zh stride_zd stride_ob "
        "stride_ot stride_oh",
    ),
)
_OUT_FP16_SIG = {k: ("*fp16" if v == "*bf16" else v) for k, v in _OUT_SIG.items()}
_TRIL_SIG = _sig(
    ("*fp32", "a_ptr"),
    ("*bf16", "t_ptr"),
    ("i64", "stride_abh stride_ac stride_ar stride_tbh stride_tc stride_tr"),
)
_GATE_SIG = _sig(
    ("*bf16", "a_ptr b_ptr a_log_ptr dt_bias_ptr"),
    ("*fp32", "g_ptr beta_ptr"),
    ("i32", "num_heads"),
    ("i64", "n1 n2 sa0 sa1 sa2 sa_last sb0 sb1 sb2 sb_last sa_log sdt_bias sout_row"),
    ("fp32", "decay_lower_bound"),
)


def _backend_for(target: AcceleratorTarget) -> RecurrentBackend:
    return nv_backend.BACKEND if target.is_nvidia_cuda else amd_backend.BACKEND


def _compile_options(spec: _CompileSpec) -> dict[str, object]:
    opts: dict[str, object] = {
        "num_warps": spec.num_warps,
        **lds_only_fence_options(spec.lds_only_fences),
    }
    if spec.num_stages is not None:
        opts["num_stages"] = spec.num_stages
    if spec.maxnreg is not None:
        opts["maxnreg"] = spec.maxnreg
    if spec.launch_pdl:
        opts["launch_pdl"] = True
    return opts


def _make_spec(
    fn: Any,
    sig: dict[str, str],
    constexprs: dict[str, object],
    num_warps: int,
    num_stages: int | None = None,
    lds_only_fences: bool = False,
    *,
    maxnreg: int | None = None,
    launch_pdl: bool = False,
    **eq1: int,
) -> _CompileSpec:
    """Build an ``ASTSource`` (or ``GluonASTSource``) mirroring ``equal_to_1`` specialization."""
    ones = {name: 1 for name, val in eq1.items() if val == 1}
    if ones:
        sig = {k: v for k, v in sig.items() if k not in ones}
        constexprs = {**constexprs, **ones}
    src_cls = GluonASTSource if fn is gdn_recurrent_kernel else ASTSource
    return _CompileSpec(
        source=src_cls(fn, sig, constexprs=constexprs),
        num_warps=num_warps,
        num_stages=num_stages,
        lds_only_fences=lds_only_fences,
        maxnreg=maxnreg,
        launch_pdl=launch_pdl,
    )


def _prep_spec(*, lds_only_fences: bool = False, n_h: int = 1) -> _CompileSpec:
    cx: dict[str, object] = {
        "use_qk_l2norm": True,
        "block_t": GDN_CHUNK_PREP_BLOCK_T,
        "block_k": 128,
    }
    return _make_spec(
        gdn_prepare_qk_kernel,
        _PREP_SIG,
        cx,
        GDN_CHUNK_PREP_WARPS,
        lds_only_fences=lds_only_fences,
        n_h=n_h,
    )


def _kkt_spec(
    *,
    lds_only_fences: bool = False,
    dl: bool = False,
    allow_neg_eigval: bool = False,
    n_h: int = 1,
) -> _CompileSpec:
    cx: dict[str, object] = {
        "has_g": True,
        "fuse_softplus": True,
        "has_dt_bias": True,
        "has_decay_lower_bound": dl,
        "allow_neg_eigval": allow_neg_eigval,
        "is_fp32": False,
        "chunk_size": 64,
        "block_k": 128,
    }
    return _make_spec(
        gdn_chunk_kkt_cumsum_kernel, _KKT_SIG, cx, 4, lds_only_fences=lds_only_fences, n_h=n_h
    )


def _wy_spec(
    sched: GdnChunkPlan,
    *,
    lds_only_fences: bool = False,
    allow_neg_eigval: bool = False,
    n_h: int = 1,
) -> _CompileSpec:
    cx: dict[str, object] = {
        "has_g": True,
        "fuse_softplus": True,
        "allow_neg_eigval": allow_neg_eigval,
        "is_fp32": False,
        "chunk_size": 64,
        "block_d": sched.wy_block_d,
    }
    return _make_spec(
        gdn_chunk_wy_kernel,
        _WY_SIG,
        cx,
        sched.wy_warps,
        sched.wy_stages,
        lds_only_fences,
        n_h=n_h,
    )


def _scan_spec(
    sched: GdnChunkPlan, slice_k: int, *, lds_only_fences: bool = False, n_h: int = 1
) -> _CompileSpec:
    cx: dict[str, object] = {
        "has_g": True,
        "has_state": True,
        "has_state_indices": True,
        "commit_x": True,
        "is_fp32": False,
        "has_k2": False,
        "chunk_size": 64,
        "slice_k": slice_k,
        "block_v": sched.scan_block_v,
    }
    return _make_spec(
        gdn_chunk_state_scan_kernel,
        _SCAN_SIG,
        cx,
        sched.scan_warps,
        sched.scan_stages,
        lds_only_fences,
        n_h=n_h,
    )


def _state_transfer_spec(*, to_carry: bool) -> _CompileSpec:
    return _CompileSpec(
        source=ASTSource(
            gdn_state_slot_transfer_kernel,
            _STATE_TRANSFER_SIG,
            constexprs={"to_carry": to_carry, "block_n": 256},
        ),
        num_warps=4,
    )


def _out_spec(
    sig: dict[str, str],
    sched: GdnChunkPlan,
    *,
    lds_only_fences: bool = False,
    fused_norm: bool = False,
    norm_before_gate: bool = True,
    fuse_softplus: bool = True,
    dl: bool = False,
    n_h: int = 1,
) -> _CompileSpec:
    cx: dict[str, object] = {
        "has_g": True,
        "fuse_softplus": fuse_softplus,
        "has_dt_bias": fuse_softplus,
        "has_decay_lower_bound": dl,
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
    }
    return _make_spec(
        gdn_chunk_output_kernel,
        sig,
        cx,
        sched.out_warps,
        sched.out_stages,
        lds_only_fences,
        n_h=n_h,
    )


def _gate_spec(*, dl: bool = False, allow_neg_eigval: bool = False) -> _CompileSpec:
    cx: dict[str, object] = {
        "is_2d_strided": False,
        "has_dt_bias": True,
        "has_decay_lower_bound": dl,
        "allow_neg_eigval": allow_neg_eigval,
        "block_h": 64,
    }
    return _make_spec(softplus_decay_gates_kernel, _GATE_SIG, cx, 1)


@pytest.mark.parametrize(
    ("target", "smoke"),
    [
        pytest.param(cuda_target(120), False, id="cuda-120"),
        pytest.param(cuda_target(80), True, id="cuda-80-smoke"),
        pytest.param(hip_target("gfx1201"), False, marks=REQUIRES_LINUX_HIP, id="hip-gfx1201"),
        pytest.param(hip_target("gfx1200"), True, marks=REQUIRES_LINUX_HIP, id="hip-gfx1200-smoke"),
    ],
)
def test_causal_conv1d_kernels_compile_zero_spills(target: GPUTarget, smoke: bool) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    be = _backend_for(accel)
    narrow = be.plan_conv1d(accel, CausalConv1dInputs(channels=256, seq_len=64, batch=1))
    wide = be.plan_conv1d(accel, CausalConv1dInputs(channels=4096, seq_len=132, batch=16))
    ring_modes = (True,) if smoke else (True, False)
    base_cx: dict[str, object] = {
        "has_bias": True,
        "apply_silu": True,
        "has_state": True,
        "has_state_indices": True,
    }

    def _compile(
        fn: Any,
        sig: dict[str, str],
        warps: int,
        cx: dict[str, object],
    ) -> Any:
        return compile_and_assert_zero_spills(
            ASTSource(fn, sig, constexprs=cx), target, {"num_warps": warps}
        )

    step_block_ts = (4,) if smoke else (1, 4, 16)
    for pow2_ring in ring_modes:
        for block_t in step_block_ts:
            use_pdl = accel.supports_pdl and pow2_ring and block_t in (1, 4)
            step_cx = {
                **base_cx,
                "pow2_ring": pow2_ring,
                "commit_x": True,
                "block_t": block_t,
                "block_c": wide.block_c,
                "use_pdl": use_pdl,
            }
            compiled = _compile(
                causal_conv1d_step_kernel,
                _CONV_SIG,
                wide.step_warps,
                step_cx,
            )
            if use_pdl:
                # Primary-only PDL: emit launch_dependents without launch_pdl=True so this kernel
                # never launches early ahead of a preceding PDL producer.
                assert compiled.metadata.launch_pdl is False
                ptx = compiled.asm["ptx"]
                assert isinstance(ptx, str)
                assert "griddepcontrol.launch_dependents" in ptx
    if smoke and target.arch == "gfx1200":
        return
    for plan in (wide,) if smoke else (narrow, wide):
        for pow2_ring in ring_modes:
            pref_cx = {
                **base_cx,
                "pow2_ring": pow2_ring,
                "block_t": plan.prefill_block_t,
                "block_c": plan.prefill_block_c,
            }
            _compile(causal_conv1d_prefill_kernel, _CONV_PREFILL_SIG, plan.prefill_warps, pref_cx)
    for pow2_ring in ring_modes:
        commit_cx: dict[str, object] = {
            "pow2_ring": pow2_ring,
            "has_state_indices": True,
            "block_c": wide.block_c,
        }
        _compile(causal_conv1d_commit_state_kernel, _CONV_COMMIT_SIG, wide.step_warps, commit_cx)


@dataclass(frozen=True, slots=True)
class _RecOpts:
    bk: int
    d_v: int = 128
    parallel_heads: int = 32
    has_rms_norm: bool = False
    seq_len: int = 1
    n_h: int = 1
    use_qk_l2norm: bool = True
    commit_x: bool = True
    has_pending: bool = False
    update_pending: bool = False
    state_dtype: str = "*fp32"
    has_decay_lower_bound: bool = False
    allow_neg_eigval: bool = False
    norm_before_gate: bool = True
    pk_multi_cta: bool | None = None


def _build_rec_spec(
    target: GPUTarget, accel: AcceleratorTarget, be: RecurrentBackend, opts: _RecOpts
) -> _CompileSpec:
    block_k = max(32, opts.bk)
    sched = be.plan_gdn_recurrent(
        accel,
        GdnRecurrentInputs(block_k=block_k, d_v=opts.d_v, parallel_heads=opts.parallel_heads),
    )
    fuse_norm = opts.has_rms_norm and sched.block_v >= opts.d_v
    grid_v = (opts.d_v + sched.block_v - 1) // sched.block_v
    sig = {**_REC_SIG, "state_ptr": opts.state_dtype}
    if opts.has_rms_norm and not fuse_norm:
        sig["o_ptr"] = "*fp32"
    pdl_wait = sched.use_pdl and opts.seq_len <= 16
    pk_multi_cta = opts.update_pending if opts.pk_multi_cta is None else opts.pk_multi_cta
    lds_only_fences = accel.is_amd_hip and (pk_multi_cta or not opts.update_pending)
    cx: dict[str, object] = {
        "has_g": True,
        "fuse_softplus": opts.has_rms_norm or opts.has_decay_lower_bound,
        "has_dt_bias": opts.has_rms_norm or opts.has_decay_lower_bound,
        "has_decay_lower_bound": opts.has_decay_lower_bound,
        "allow_neg_eigval": opts.allow_neg_eigval,
        "use_qk_l2norm": opts.use_qk_l2norm,
        "fuse_norm": fuse_norm,
        "has_norm_weight": fuse_norm,
        "has_norm_gate": fuse_norm,
        "norm_gate_silu": True,
        "norm_before_gate": opts.norm_before_gate,
        "has_state": True,
        "has_state_indices": True,
        "has_pending": opts.has_pending,
        "update_pending": opts.update_pending,
        "pk_multi_cta": pk_multi_cta,
        "ab_multi_cta": opts.update_pending and pk_multi_cta and grid_v > 1,
        "commit_x": opts.commit_x,
        "accelerator_backend": target.backend,
        "block_k": block_k,
        "block_v": sched.block_v,
        "grid_v": grid_v if opts.update_pending else 1,
        "num_warps_c": sched.num_warps,
        "pdl_wait": pdl_wait,
    }
    return _make_spec(
        gdn_recurrent_kernel,
        sig,
        cx,
        sched.num_warps,
        None,
        lds_only_fences,
        maxnreg=sched.maxnreg,
        launch_pdl=pdl_wait,
        seq_len=opts.seq_len,
        n_h=opts.n_h,
    )


def _gdn_zero_spill_spec_groups(target: GPUTarget) -> dict[str, list[_CompileSpec]]:
    accel = AcceleratorTarget.from_compiler_target(target)
    be = _backend_for(accel)

    def _plan(dtype: GdnDtypeKey, bk: int, d_v: int) -> GdnChunkPlan:
        return be.plan_gdn_chunk(accel, GdnChunkInputs(dtype=dtype, block_k=bk, d_v=d_v))

    def _rec(bk: int, **kw: Any) -> _CompileSpec:
        return _build_rec_spec(target, accel, be, _RecOpts(bk, **kw))

    def _verify(bk: int, *, seq_len: int = 6, **kw: Any) -> _CompileSpec:
        return _rec(
            bk, seq_len=seq_len, commit_x=False, has_pending=True, update_pending=True, **kw
        )

    s_bf16, s_fp16 = _plan("bfloat16", 128, 128), _plan("float16", 128, 128)
    s_dp_v64 = _plan("bfloat16", 128, 64)
    dp_norm_kw: dict[str, Any] = {
        "has_rms_norm": True,
        "n_h": 3,
        "has_decay_lower_bound": True,
        "norm_before_gate": False,
    }
    dp_v128_fused = s_bf16.out_block_v >= 128
    dp_v128_sig = _OUT_SIG if dp_v128_fused else {**_OUT_SIG, "o_ptr": "*fp32"}

    recurrent_specs = [
        _rec(128),
        _rec(128, parallel_heads=256, has_rms_norm=True),
        _rec(128, has_rms_norm=True),
        _rec(128, has_rms_norm=True, norm_before_gate=False),
        _rec(128, has_rms_norm=True, use_qk_l2norm=False),
        _rec(128, parallel_heads=256, has_rms_norm=True, state_dtype="*fp16", seq_len=4),
        _rec(128, d_v=160, has_rms_norm=True),
        _rec(128, d_v=32, has_rms_norm=True),
        _rec(64, d_v=128, parallel_heads=512, has_rms_norm=True),
        _rec(64, d_v=64, parallel_heads=768, has_rms_norm=True),
        _rec(64, d_v=64, has_rms_norm=True, use_qk_l2norm=False),
        _rec(64, d_v=32, has_rms_norm=True),
        _rec(32, d_v=128, parallel_heads=256, has_rms_norm=True),
        _rec(256),
        _rec(256, d_v=32, has_rms_norm=True),
    ]
    is_hip = accel.is_amd_hip
    chunk_prep_specs = [
        _prep_spec(lds_only_fences=is_hip),
        _kkt_spec(lds_only_fences=is_hip),
        _CompileSpec(
            source=ASTSource(gdn_chunk_solve_tril_kernel, _TRIL_SIG, constexprs={}),
            num_warps=GDN_CHUNK_TRIL_WARPS,
            lds_only_fences=is_hip,
        ),
        _wy_spec(s_bf16, lds_only_fences=is_hip),
        _gate_spec(),
    ]
    chunk_scan_out_specs = [
        _scan_spec(s_bf16, 128, lds_only_fences=is_hip),
        _state_transfer_spec(to_carry=True),
        _state_transfer_spec(to_carry=False),
        _out_spec(_OUT_SIG, s_bf16, lds_only_fences=is_hip, fused_norm=True),
        _out_spec(
            _OUT_SIG, s_bf16, lds_only_fences=is_hip, fused_norm=True, norm_before_gate=False
        ),
        _out_spec(_OUT_SIG, s_bf16, lds_only_fences=is_hip, fused_norm=False, fuse_softplus=False),
        *(
            [_out_spec(_OUT_FP16_SIG, s_fp16, lds_only_fences=is_hip, fused_norm=True)]
            if s_fp16.out_block_v >= 128
            else []
        ),
        _out_spec(
            {**_OUT_FP16_SIG, "o_ptr": "*fp32"}, s_fp16, lds_only_fences=is_hip, fused_norm=False
        ),
    ]
    dp_rec_specs = [
        _rec(128, d_v=64, has_pending=True, allow_neg_eigval=True, **dp_norm_kw),
        _rec(128, d_v=64, allow_neg_eigval=True, **dp_norm_kw),
        _verify(128, d_v=64, seq_len=4, allow_neg_eigval=True, **dp_norm_kw),
        _verify(64, d_v=64, has_rms_norm=True, seq_len=4, n_h=3, has_decay_lower_bound=True),
        _verify(128, seq_len=4, state_dtype="*fp16", **dp_norm_kw),
        _rec(256, n_h=3),
        _rec(128, d_v=64, has_rms_norm=True, n_h=3, use_qk_l2norm=False),
    ]
    dp_chunk_specs = [
        _prep_spec(lds_only_fences=is_hip, n_h=3),
        _kkt_spec(lds_only_fences=is_hip, dl=True, allow_neg_eigval=True, n_h=3),
        _wy_spec(s_dp_v64, lds_only_fences=is_hip, allow_neg_eigval=True, n_h=3),
        _scan_spec(s_dp_v64, 128, lds_only_fences=is_hip, n_h=3),
        _out_spec(
            _OUT_SIG,
            s_dp_v64,
            lds_only_fences=is_hip,
            fused_norm=True,
            norm_before_gate=False,
            dl=True,
            n_h=3,
        ),
        _scan_spec(s_bf16, 128, lds_only_fences=is_hip, n_h=3),
        _out_spec(
            dp_v128_sig,
            s_bf16,
            lds_only_fences=is_hip,
            fused_norm=dp_v128_fused,
            norm_before_gate=False,
            dl=True,
            n_h=3,
        ),
        _out_spec(
            {**_OUT_FP16_SIG, "o_ptr": "*fp32"},
            s_fp16,
            lds_only_fences=is_hip,
            fused_norm=False,
            dl=True,
            n_h=3,
        ),
        _gate_spec(dl=True, allow_neg_eigval=True),
    ]
    if target.backend == "hip":
        s_d64 = _plan("bfloat16", 64, 64)
        bv16_128 = _rec(128, d_v=128, parallel_heads=2, has_rms_norm=True)
        bv16_256 = _rec(256, d_v=128, parallel_heads=2)
        assert _constexpr(bv16_128.source, "block_v") == 16
        assert _constexpr(bv16_256.source, "block_v") == 16
        recurrent_specs.extend(
            [_rec(64), _rec(128, has_rms_norm=True, seq_len=4), bv16_128, bv16_256]
        )
        chunk_scan_out_specs.extend(
            [
                _scan_spec(s_d64, 64, lds_only_fences=True),
                _out_spec(_OUT_SIG, s_d64, lds_only_fences=True, fused_norm=True),
            ]
        )

    return {
        "recurrent": recurrent_specs,
        "chunk_prep": chunk_prep_specs,
        "chunk_scan_out": chunk_scan_out_specs,
        "multi_step_gdp_rec": dp_rec_specs,
        "multi_step_gdp_chunk": dp_chunk_specs,
        "multi_step_gdp_smoke": [dp_rec_specs[1], dp_chunk_specs[3], dp_chunk_specs[4]],
        "recurrent_spec_verify": [
            _verify(128, has_rms_norm=True),
            _verify(128, has_rms_norm=True, state_dtype="*fp16"),
            _verify(128, has_rms_norm=False),
            _verify(64, d_v=64, has_rms_norm=True, seq_len=4),
        ],
    }


def _constexpr(source: ASTSource, name: str) -> object:
    return source.constants.get((source.fn.arg_names.index(name),))


def _uses_last_cta_atomics(source: ASTSource) -> bool:
    return source.fn is gdn_recurrent_kernel and bool(_constexpr(source, "update_pending"))


_GDN_FULL_GROUPS = (
    "recurrent",
    "recurrent_spec_verify",
    "chunk_prep",
    "chunk_scan_out",
    "multi_step_gdp_rec",
    "multi_step_gdp_chunk",
)
_GDN_SM80_GROUPS = ("recurrent", "chunk_prep", "multi_step_gdp_smoke")
_GDN_SM89_GROUPS = ("chunk_scan_out", "recurrent_spec_verify")
_GDN_PRIMARY_COMPILE_CASES = [
    *[pytest.param(cuda_target(120), g, id=f"cuda-120-{g}") for g in _GDN_FULL_GROUPS],
    *[pytest.param(cuda_target(80), g, id=f"cuda-80-{g}") for g in _GDN_SM80_GROUPS],
    *[pytest.param(cuda_target(89), g, id=f"cuda-89-{g}") for g in _GDN_SM89_GROUPS],
    *[
        pytest.param(hip_target("gfx1201"), g, marks=REQUIRES_LINUX_HIP, id=f"hip-gfx1201-{g}")
        for g in _GDN_FULL_GROUPS
    ],
]


@pytest.mark.parametrize(("target", "group"), _GDN_PRIMARY_COMPILE_CASES)
def test_gdn_and_gate_kernels_compile_zero_spills(target: GPUTarget, group: str) -> None:
    for spec in _gdn_zero_spill_spec_groups(target)[group]:
        source = spec.source
        uses_bar = _uses_last_cta_atomics(source)
        compiled = compile_and_assert_zero_spills(
            source,
            target,
            _compile_options(spec),
            check_global_scratch=target.backend == "hip",
            check_lds_only_fences=spec.lds_only_fences and (not uses_bar),
        )
        if uses_bar and target.backend == "hip":
            amdgcn = compiled.asm["amdgcn"]
            assert isinstance(amdgcn, str)
            for token in (
                "s_wait_storecnt 0x0",
                "global_atomic_add_u32",
                "global_atomic_swap_b32",
                "scope:SCOPE_DEV",
            ):
                assert token in amdgcn
            # Only the arrive_last_cta device-scope acq_rel atomics (at most 2) emit global_inv;
            # inner recurrence K-reductions stay warp-local with zero barriers.
            if spec.lds_only_fences and rocm_fences_only_lds():
                assert amdgcn.count("global_inv") <= 2
        elif uses_bar and target.backend == "cuda":
            ptx = compiled.asm["ptx"]
            assert isinstance(ptx, str)
            assert "atom.global.gpu.acq_rel.add.u32" in ptx
            assert "atom.global.gpu.relaxed.exch.b32" in ptx
        if spec.launch_pdl and target.backend == "cuda":
            ptx = compiled.asm["ptx"]
            assert isinstance(ptx, str)
            assert "griddepcontrol.wait" in ptx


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
    smoke_specs = (
        groups["recurrent"][1],
        next(s for s in groups["chunk_scan_out"] if s.source.fn is gdn_chunk_state_scan_kernel),
        next(s for s in groups["chunk_scan_out"] if s.source.fn is gdn_chunk_output_kernel),
    )
    for spec in smoke_specs:
        uses_bar = _uses_last_cta_atomics(spec.source)
        compile_and_assert_zero_spills(
            spec.source,
            target,
            _compile_options(spec),
            check_global_scratch=target.backend == "hip",
            check_lds_only_fences=spec.lds_only_fences and (not uses_bar),
        )


@REQUIRES_LINUX_HIP
def test_gdn_rdna4_m1_decode_zero_vgpr_and_scratch_spills() -> None:
    """Specialized M=1 recurrent decode compiles with 0 VGPR/SGPR spills and 0 scratch."""
    target = hip_target("gfx1201")
    groups = _gdn_zero_spill_spec_groups(target)
    arg_names = gdn_recurrent_kernel.arg_names

    # 1. Single-step (n_h=1, equal_to_1) D_v=128 M=1 decode.
    # 2. Low-head-count block_v=16 D_v=128 M=1 decode.
    # 3. Multi-step (dynamic n_h) D_v=64 inline-norm Mistral 5 Nano M=1 decode.
    accel = AcceleratorTarget.from_compiler_target(target)
    bv16_spec = _build_rec_spec(
        target,
        accel,
        amd_backend.BACKEND,
        _RecOpts(128, d_v=128, parallel_heads=2, has_rms_norm=True),
    )
    assert _constexpr(bv16_spec.source, "block_v") == 16
    for label, spec in (
        ("m1-decode", groups["recurrent"][1]),
        ("m1-decode-bv16", bv16_spec),
        ("m1-dp-decode", groups["multi_step_gdp_rec"][1]),
    ):
        source = spec.source
        assert source.fn is gdn_recurrent_kernel
        sig = {k: ("i32" if v == "i64" else v) for k, v in source.signature.items()}
        constants = {arg_names[idx[0]]: val for idx, val in source.constants.items()}
        assert constants["seq_len"] == 1
        compile_and_assert_zero_spills(
            GluonASTSource(gdn_recurrent_kernel, sig, constexprs=constants),
            target,
            _compile_options(spec),
            max_vgpr_spills=0,
            max_sgpr_spills=0,
            max_private_scratch_bytes=0,
            check_global_scratch=True,
            check_lds_only_fences=spec.lds_only_fences,
            context=f"{target.arch}-{label}",
        )


def test_gdn_chunk_output_widens_v_indices_for_i32_norm_strides() -> None:
    """Fused RMSNorm epilogue widens V indices to i64 before multiplying i32 norm/gate strides."""
    target = cuda_target(120)
    accel = AcceleratorTarget.from_compiler_target(target)
    plan = _backend_for(accel).plan_gdn_chunk(accel, GdnChunkInputs("bfloat16", 128, 128))
    i32_norm_sig = {**_OUT_SIG, "stride_nw": "i32", "stride_zd": "i32"}
    spec = _out_spec(i32_norm_sig, plan, fused_norm=True)
    compiled = compile_and_assert_zero_spills(
        spec.source,
        target,
        _compile_options(spec),
        context="sm120-chunk-out-i32-norm-strides",
    )
    ttir_lines = compiled.asm["ttir"].splitlines()
    bv = plan.out_block_v
    assert any(
        "arith.extsi" in line and f"tensor<{bv}xi32> to tensor<{bv}xi64>" in line
        for line in ttir_lines
    )
    assert any("arith.muli" in line and f": tensor<{bv}xi64>" in line for line in ttir_lines)
    assert any("arith.muli" in line and f": tensor<1x{bv}xi64>" in line for line in ttir_lines)


@pytest.mark.parametrize(
    "target",
    [
        pytest.param(cuda_target(120), id="cuda-120"),
        pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP, id="hip-gfx1201"),
    ],
)
def test_gdn_recurrent_vectorized_state_io_canary(target: GPUTarget) -> None:
    """Aligned contiguous state/QKV inputs lower to 128-bit vectorized loads with zero spills."""
    accel = AcceleratorTarget.from_compiler_target(target)
    spec = _build_rec_spec(target, accel, _backend_for(accel), _RecOpts(128, seq_len=4))
    arg_names = gdn_recurrent_kernel.arg_names
    unit_strides = ("stride_qd", "stride_kd", "stride_vd", "stride_sv")
    sig = {k: v for k, v in spec.source.signature.items() if k not in unit_strides}
    constants = {
        **{arg_names[idx[0]]: val for idx, val in spec.source.constants.items()},
        **dict.fromkeys(unit_strides, 1),
    }
    aligned = (
        "q_ptr",
        "k_ptr",
        "v_ptr",
        "state_ptr",
        "o_ptr",
        "d_k",
        "d_v",
        "stride_sb",
        "stride_sh",
        "stride_sk",
    )
    attrs = {(arg_names.index(n),): [["tt.divisibility", 16]] for n in aligned}
    compiled = compile_and_assert_zero_spills(
        GluonASTSource(gdn_recurrent_kernel, sig, constexprs=constants, attrs=attrs),
        target,
        _compile_options(spec),
        max_sgpr_spills=0 if target.backend == "hip" else None,
        max_private_scratch_bytes=0 if target.backend == "hip" else None,
        check_global_scratch=target.backend == "hip",
        check_lds_only_fences=spec.lds_only_fences,
        context=f"{target.arch}-vectorized-state-io",
    )
    if target.backend == "cuda":
        ptx = compiled.asm["ptx"]
        assert isinstance(ptx, str)
        assert "ld.global.v4" in ptx
    else:
        amdgcn = compiled.asm["amdgcn"]
        assert isinstance(amdgcn, str)
        assert "global_load_b128" in amdgcn


@REQUIRES_LINUX_HIP
@pytest.mark.parametrize("head_dim", [64, 128])
def test_gdn_recurrent_single_cta_pending_writeback_keeps_global_barrier_on_amd(
    head_dim: int,
) -> None:
    """Single-CTA pending_* writeback (pk_multi_cta=False) must preserve global barrier waits."""
    target = hip_target("gfx1201")
    accel = AcceleratorTarget.from_compiler_target(target)
    spec = _build_rec_spec(
        target,
        accel,
        amd_backend.BACKEND,
        _RecOpts(
            head_dim,
            d_v=head_dim,
            seq_len=4,
            commit_x=False,
            has_pending=True,
            update_pending=True,
            pk_multi_cta=False,
        ),
    )
    assert not spec.lds_only_fences
    compiled = compile_and_assert_zero_spills(
        spec.source,
        target,
        _compile_options(spec),
        check_global_scratch=True,
        check_lds_only_fences=False,
        context=f"gfx1201-single-cta-pending-d{head_dim}",
    )
    llir = compiled.asm["llir"]
    amdgcn = compiled.asm["amdgcn"]
    assert isinstance(llir, str)
    assert isinstance(amdgcn, str)
    assert "amdgpu-synchronize-as" not in llir
    assert "s_wait_loadcnt 0x0" in amdgcn
    assert "s_wait_storecnt 0x0" in amdgcn
    assert "global_inv" in amdgcn
    assert "global_atomic_add_u32" not in amdgcn


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires AMD RDNA4 GPU")
def test_gpu_gdn_recurrent_single_cta_pending_writeback_disables_lds_only_fences() -> None:
    """Single-CTA pending_* writeback (gqa_ratio=1, grid_v=1) omits LDS-only fence stripping."""
    dev = torch.device("cuda")
    torch.manual_seed(957)
    # B*H=64 >= 2*32 WGPs keeps block_v=d_v=64 (grid_v=1) with gqa_ratio=1 -> pk_multi_cta=False.
    batch, seq_len, heads, dim = 8, 2, 8, 64
    q = torch.randn(batch, seq_len, heads, dim, device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    g = -torch.rand(batch, seq_len, heads, device=dev, dtype=torch.float32) * 0.5
    beta = torch.sigmoid(torch.randn(batch, seq_len, heads, device=dev, dtype=torch.bfloat16))
    state = torch.randn(batch, heads, dim, dim, device=dev, dtype=torch.float32) * 0.1
    pk = torch.randn(batch, 4, heads, dim, device=dev, dtype=torch.bfloat16) * 0.25
    pv = torch.randn_like(pk)
    pg = -torch.rand(batch, 4, heads, device=dev, dtype=torch.float32) * 0.5
    pb = torch.sigmoid(torch.randn(batch, 4, heads, device=dev, dtype=torch.bfloat16))
    plen = torch.full((batch,), 2, device=dev, dtype=torch.int32)

    state_ref, pk_ref, pv_ref, pg_ref, pb_ref = (
        state.clone(),
        pk.clone(),
        pv.clone(),
        pg.clone(),
        pb.clone(),
    )
    dev_idx = torch.cuda.current_device() if dev.index is None else dev.index
    gdn_recurrent_kernel.device_caches[dev_idx][0].clear()
    with capture_triton_launch_metadata() as records:
        out = gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=state,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
            update_pending=True,
            commit=False,
        )
    assert any(r.get("name") == "gdn_recurrent_kernel" for r in records)
    compiled_entries = list(gdn_recurrent_kernel.device_caches[dev_idx][0].values())
    assert len(compiled_entries) == 1
    llir = compiled_entries[0].asm["llir"]
    amdgcn = compiled_entries[0].asm["amdgcn"]
    assert "piper-lds-only-fences" not in llir
    assert "amdgpu-synchronize-as" not in llir
    assert "s_wait_loadcnt 0x0" in amdgcn
    assert "s_wait_storecnt 0x0" in amdgcn
    assert "global_inv" in amdgcn
    assert "global_atomic_add_u32" not in amdgcn

    ref = gated_delta_net_reference(
        q,
        k,
        v,
        g,
        beta,
        state=state_ref,
        pending_key=pk_ref,
        pending_value=pv_ref,
        pending_g=pg_ref,
        pending_beta=pb_ref,
        pending_len=plen,
        update_pending=True,
        commit=False,
    )
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state, state_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(pk, pk_ref, rtol=0, atol=0)
    torch.testing.assert_close(pv, pv_ref, rtol=0, atol=0)
    torch.testing.assert_close(pg, pg_ref, rtol=0, atol=0)
    torch.testing.assert_close(pb, pb_ref, rtol=0, atol=0)
