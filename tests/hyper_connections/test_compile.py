"""Offline zero-spill, ISA, and PDL compilation tests for Hyper-Connections kernels."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import triton
from _accelerators import rocm_lds_only_fence_options
from _compile_matrix import arch_covering_params
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from torch._higher_order_ops.triton_kernel_wrap import identify_accessed_tensors
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget, resolve_multiprocessor_count
from piper_kernels.ops._hyper_connections._amd import backend as amd_backend
from piper_kernels.ops._hyper_connections._amd import tuning as amd_tuning
from piper_kernels.ops._hyper_connections._amd.kernels import (
    hc_down_int8_m1_amd_kernel,
    hc_up_mix_int8_m1_amd_kernel,
)
from piper_kernels.ops._hyper_connections._nvidia import backend as nv_backend
from piper_kernels.ops._hyper_connections._nvidia import tuning as nv_tuning
from piper_kernels.ops._hyper_connections._nvidia.kernels import (
    hc_down_int8_m1_nvidia_kernel,
    hc_up_mix_int8_m1_nvidia_kernel,
)
from piper_kernels.ops._hyper_connections.contracts import (
    HcPrepareInputs,
    HcPrepareTcPlan,
    HyperConnectionsBackend,
    MhcRmsProjInputs,
)
from piper_kernels.ops._hyper_connections.kernels import (
    hc_down_int8_tc_kernel,
    hc_down_m1_kernel,
    hc_down_tc_kernel,
    hc_gate_mix_kernel,
    hc_prep_int8_streams_kernel,
    hc_prologue_kernel,
    hc_reduce_rot_quant_kernel,
    hc_up_mix_int8_tc_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
    mhc_rms_proj_kernel,
    mhc_sinkhorn_kernel,
    stream_combine_kernel,
    stream_combine_norm_kernel,
    stream_step_kernel,
    stream_step_norm_kernel,
)

_p = pytest.param
_SM80, _SM86, _SM89, _SM120, _SM121 = (cuda_target(a) for a in (80, 86, 89, 120, 121))
_GFX1200, _GFX1201 = hip_target("gfx1200"), hip_target("gfx1201")
_HC_INT8_TC_SHAPES = ((16, 2048), (16, 2560), (16, 4096), (32, 2048), (32, 2560))

_KERNEL_SIGS: dict[Any, str] = {
    hc_gate_mix_kernel: (
        "*bf16: gate_ptr x_ptr out_ptr; i32: num_groups hidden_dim; "
        "i64: total_rows sg_row sg_group sx_row sx_group so_row"
    ),
    stream_combine_kernel: (
        "*bf16: x_ptr out_ptr; *fp32: h_pre_ptr; i32: num_streams hidden_dim; "
        "i64: total_rows sx_row sx_stream sh_row sh_g so_row"
    ),
    stream_step_kernel: (
        "*bf16: x_ptr branch_ptr out_ptr read_out_ptr aux_out_ptr; "
        "*fp32: h_res_ptr h_post_ptr h_pre_ptr h_pre_aux_ptr; i32: num_streams hidden_dim; "
        "i64: total_rows sx_row sx_stream sb_row shr_row shr_i shr_j shp_row shp_g "
        "shpre_row shpre_g shaux_row shaux_g so_row so_stream sro_row sao_row"
    ),
    stream_combine_norm_kernel: (
        "*bf16: x_ptr w_ptr out_ptr; *fp32: h_pre_ptr; i32: num_streams hidden_dim; "
        "i64: total_rows sx_row sx_stream sh_row sh_g sw so_row; fp32: eps weight_offset"
    ),
    stream_step_norm_kernel: (
        "*bf16: x_ptr branch_ptr nw_ptr aux_nw_ptr out_ptr read_out_ptr aux_out_ptr; "
        "*fp32: h_res_ptr h_post_ptr h_pre_ptr h_pre_aux_ptr; i32: num_streams hidden_dim; "
        "i64: total_rows sx_row sx_stream sb_row shr_row shr_i shp_row shp_g shpre_row shpre_g "
        "shaux_row shaux_g snw saux_nw so_row so_stream sro_row sao_row; "
        "fp32: eps weight_offset aux_eps aux_weight_offset"
    ),
    hc_prologue_kernel: (
        "*bf16: x_ptr res_ptr res_scale_ptr w_ptr y_ptr; i32: hidden_dim num_groups; "
        "i64: n1 n2 sx0 sx1 sx2 sr0 sr1 sr2 srs_row sw_group sw sy_row; fp32: eps weight_offset"
    ),
    hc_down_m1_kernel: (
        "*bf16: x_ptr w_down_ptr w_inj_ptr; *fp32: partials_ptr; "
        "i32: rank flat_dim n_down sw_down_row sw_inj_row"
    ),
    hc_up_mix_m1_kernel: (
        "*fp32: partials_ptr; *bf16: w_up_ptr x_ptr down_bias_ptr up_bias_ptr inj_bias_ptr "
        "out_ptr inj_out_ptr; i32: rank hidden_dim n_down sw_up_row; fp32: down_scale"
    ),
    hc_reduce_rot_quant_kernel: (
        "*fp32: partials_ptr inj_part_ptr up_act_scale_ptr hs_ptr; *bf16: down_bias_ptr "
        "inj_bias_ptr inj_out_ptr; *i8: hq_ptr; i32: total_rows rank num_streams partials_stride "
        "active_split_k; fp32: down_scale"
    ),
    hc_down_int8_m1_nvidia_kernel: (
        "*bf16: x_ptr winj_unquantized_ptr; *u32: wq_u32_ptr winj_q_u32_ptr; "
        "*fp32: ws_ptr act_scale_ptr winj_s_ptr partials_ptr; "
        "i32: flat_dim rank n_down sw_inj_row active_split_k"
    ),
    hc_up_mix_int8_m1_nvidia_kernel: (
        "*u32: hq_u32_ptr wq_u32_ptr; *fp32: hs_ptr ws_ptr; "
        "*bf16: ub_ptr x_ptr out_ptr; i32: rank_u32 hidden_dim"
    ),
    hc_down_int8_m1_amd_kernel: (
        "*bf16: x_ptr winj_unquantized_ptr down_bias_ptr inj_bias_ptr inj_out_ptr; "
        "*i64: wq_i64_ptr winj_q_i64_ptr; *fp32: ws_ptr act_scale_ptr winj_s_ptr h_act_ptr; "
        "i32: flat_dim rank n_down sw_inj_row; fp32: down_scale"
    ),
    hc_up_mix_int8_m1_amd_kernel: (
        "*fp32: h_act_ptr up_act_scale_ptr ws_ptr; *i64: wq_i64_ptr; "
        "*bf16: ub_ptr x_ptr out_ptr; i32: rank hidden_dim"
    ),
    hc_prep_int8_streams_kernel: (
        "*bf16: x_ptr res_ptr res_scale_ptr nw_ptr winj_ptr y_norm_ptr; "
        "*fp32: act_scale_ptr xs_ptr inj_part_ptr; *i8: xq_ptr; "
        "i32: total_rows num_streams hidden_dim sx_row sr_row srs_row snw_group snw_d sw_inj_row; "
        "fp32: eps weight_offset"
    ),
    hc_down_int8_tc_kernel: (
        "*i8: xq_ptr wq_ptr winj_q_ptr; *fp32: xs_ptr ws_ptr winj_s_ptr partials_ptr; "
        "i32: total_rows rank flat_dim partials_stride"
    ),
    hc_up_mix_int8_tc_kernel: (
        "*i8: hq_ptr wq_ptr; *fp32: hs_ptr ws_ptr; *bf16: x_ptr up_bias_ptr out_ptr; "
        "i32: total_rows rank hidden_dim sx_row"
    ),
}


def _ptr_div16_attrs(fn: Any, names: tuple[str, ...]) -> dict[Any, Any]:
    return {(fn.arg_names.index(n),): [["tt.divisibility", 16]] for n in names}


_DOWN_TC_ATTRS = _ptr_div16_attrs(
    hc_down_tc_kernel,
    (
        "x_ptr",
        "w_down_ptr",
        "w_inj_ptr",
        "partials_ptr",
        "done_cnt_ptr",
        "down_bias_ptr",
        "inj_bias_ptr",
        "h_act_ptr",
        "inj_out_ptr",
    ),
)
_DOWN_INT8_TC_ATTRS = _ptr_div16_attrs(
    hc_down_int8_tc_kernel,
    ("xq_ptr", "xs_ptr", "wq_ptr", "ws_ptr", "winj_q_ptr", "winj_s_ptr", "partials_ptr"),
)
_UP_MIX_INT8_TC_ATTRS = _ptr_div16_attrs(
    hc_up_mix_int8_tc_kernel,
    ("hq_ptr", "hs_ptr", "wq_ptr", "ws_ptr", "x_ptr", "up_bias_ptr", "out_ptr"),
)
_UP_MIX_PACKED_TC_ATTRS = _ptr_div16_attrs(
    hc_up_mix_packed_tc_kernel,
    (
        "h_act_ptr",
        "w_up_ptr",
        "x_ptr",
        "up_bias_ptr",
        "out_ptr",
        "rank",
        "hidden_dim",
        "sx_row",
        "sw_up_row",
    ),
)


def _fill(value: object, names: str) -> dict[str, object]:
    return dict.fromkeys(names.split(), value)


def _flags(on: str = "", off: str = "", **extra: object) -> dict[str, object]:
    return {**_fill(True, on), **_fill(False, off), **extra}


def _hc_inputs(
    h: int = 2048, r: int = 256, *, g: int = 4, inj: bool = True, rows: int = 1
) -> HcPrepareInputs:
    return HcPrepareInputs(
        num_streams=g, hidden_dim=h, rank=r, n_down=r + (g if inj else 0), total_rows=rows
    )


def _backend_for(accel: AcceleratorTarget) -> HyperConnectionsBackend:
    return amd_backend.BACKEND if accel.is_amd_hip else nv_backend.BACKEND


def _reference_sm_count(accel: AcceleratorTarget) -> int:
    return resolve_multiprocessor_count(accel)


def _compile(
    fn: Any,
    target: GPUTarget,
    consts: dict[str, object],
    warps: int,
    stages: int | None = None,
    *,
    sig: str | None = None,
    attrs: dict[Any, Any] | None = None,
    hip_fences: bool = False,
) -> Any:
    spec = _KERNEL_SIGS[fn] if sig is None else sig
    sig_dict = {
        n: ty.strip() for c in spec.split(";") for ty, ns in [c.split(":")] for n in ns.split()
    }
    opts: dict[str, object] = {"num_warps": warps}
    if stages is not None:
        opts["num_stages"] = stages
    is_hip = target.backend == "hip"
    if hip_fences and is_hip:
        opts.update(rocm_lds_only_fence_options())
    src = (
        ASTSource(fn, sig_dict, constexprs=consts)
        if attrs is None
        else ASTSource(fn, sig_dict, constexprs=consts, attrs=attrs)
    )
    if hip_fences:
        return compile_and_assert_zero_spills(src, target, opts, check_lds_only_fences=is_hip)
    return compile_and_assert_zero_spills(src, target, opts)


def _compile_reduce_rot_quant(
    target: GPUTarget,
    has_inj: bool,
    split_k: int,
    block_r: int,
    use_pdl: bool,
    warps: int,
    stages: int,
    *,
    inj_from_prep: bool = False,
    hip_fences: bool = False,
) -> Any:
    consts = _flags(
        "use_silu has_down_bias",
        "has_static_scale",
        has_inj=has_inj,
        has_inj_bias=has_inj,
        inj_from_prep=inj_from_prep,
        split_k=split_k,
        group_size=64,
        inv_sqrt_g=0.125,
        block_r=block_r,
        block_g=4,
        accelerator_backend=target.backend,
        use_pdl=use_pdl,
    )
    return _compile(
        hc_reduce_rot_quant_kernel, target, consts, warps, stages, hip_fences=hip_fences
    )


def _assert_split_k_aligned(plan: HcPrepareTcPlan, hidden_dim: int) -> int:
    k_per_split = (
        ((4 * hidden_dim + plan.split_k - 1) // plan.split_k + plan.down_block_k - 1)
        // plan.down_block_k
        * plan.down_block_k
    )
    assert k_per_split <= hidden_dim
    assert hidden_dim % k_per_split == 0
    return k_per_split


def _dual_primary_with_sm80_canaries(
    cases: list[tuple[str, tuple[Any, ...]]], sm80_indices: tuple[int, ...]
) -> list[Any]:
    """Cover full case matrix on sm120 + gfx1201, plus representative sm80 canaries."""
    params: list[Any] = []
    for cid, case in cases:
        params.append(_p(_SM120, *case, id=f"cuda-120-{cid}"))
        params.append(_p(_GFX1201, *case, marks=REQUIRES_LINUX_HIP, id=f"hip-gfx1201-{cid}"))
    for idx in sm80_indices:
        cid, case = cases[idx]
        params.append(_p(_SM80, *case, id=f"cuda-80-{cid}"))
    return params


@pytest.mark.parametrize(
    ("target", "static_groups", "block_h", "num_warps"),
    _dual_primary_with_sm80_canaries(
        [
            ("static-g4-h128", (4, 128, 2)),
            ("static-g4-h512", (4, 512, 4)),
            ("dynamic-g-h512", (0, 512, 4)),
        ],
        sm80_indices=(1,),
    ),
)
def test_hc_gate_mix_kernel_compiles_zero_spills(
    target: GPUTarget, static_groups: int, block_h: int, num_warps: int
) -> None:
    _compile(
        hc_gate_mix_kernel, target, {"static_groups": static_groups, "block_h": block_h}, num_warps
    )


@pytest.mark.parametrize(
    ("target", "x_ty", "w_ty", "use_ieee_dot", "split_fp32_w", "block_n"),
    _dual_primary_with_sm80_canaries(
        [
            ("bf16-fp32w-n32", ("*bf16", "*fp32", False, True, 32)),
            ("fp16-fp32w-n32", ("*fp16", "*fp32", False, True, 32)),
            ("bf16-bf16w-n32", ("*bf16", "*bf16", False, False, 32)),
            ("bf16-fp32w-n64", ("*bf16", "*fp32", False, True, 64)),
            ("fp16-fp32w-n64", ("*fp16", "*fp32", False, True, 64)),
            ("bf16-bf16w-n64", ("*bf16", "*bf16", False, False, 64)),
            ("fp32-ieee-n32", ("*fp32", "*fp32", True, False, 32)),
            ("fp32-ieee-n64", ("*fp32", "*fp32", True, False, 64)),
        ],
        sm80_indices=(3, 6),
    ),
)
def test_mhc_rms_proj_kernel_compiles_zero_spills(
    target: GPUTarget, x_ty: str, w_ty: str, use_ieee_dot: bool, split_fp32_w: bool, block_n: int
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    plan = _backend_for(accel).plan_mhc_rms_proj(
        accel,
        MhcRmsProjInputs(use_ieee_dot=use_ieee_dot, split_fp32_w=split_fp32_w, block_n=block_n),
    )
    sig = (
        f"{x_ty}: x_ptr; {w_ty}: w_ptr; *fp32: phi_ptr; i32: out_dim flat_dim; "
        "i64: total_rows sx_row sw_out; fp32: norm_eps"
    )
    consts = {
        "use_ieee_dot": use_ieee_dot,
        "split_fp32_w": split_fp32_w,
        "block_m": plan.block_m,
        "block_n": block_n,
        "block_k": plan.block_k,
    }
    _compile(mhc_rms_proj_kernel, target, consts, plan.num_warps, plan.num_stages, sig=sig)


@pytest.mark.parametrize(
    ("target", "block_s", "block_g", "has_bias", "end_on_row"),
    [
        *_dual_primary_with_sm80_canaries(
            [
                ("g2-no-bias-rc", (64, 2, False, False)),
                ("g4-no-bias-rc", (64, 4, False, False)),
                ("g4-bias-rc", (64, 4, True, False)),
                ("g4-bias-cr", (64, 4, True, True)),
                ("g8-bias-cr", (16, 8, True, True)),
            ],
            sm80_indices=(1, 2, 3),
        ),
        _p(_SM89, 64, 4, False, False, id="cuda-89-g4-no-bias-rc"),
    ],
)
def test_mhc_sinkhorn_kernel_compiles_zero_spills(
    target: GPUTarget, block_s: int, block_g: int, has_bias: bool, end_on_row: bool
) -> None:
    sig = (
        f"*fp32: phi_ptr h_pre_ptr h_post_ptr h_res_ptr{' bias_ptr' if has_bias else ''}; "
        "i64: total_rows; i32: num_streams sinkhorn_iters; fp32: sinkhorn_eps post_scale"
    )
    consts: dict[str, object] = {
        "has_bias": has_bias,
        "end_on_row": end_on_row,
        "block_s": block_s,
        "block_g": block_g,
    }
    if not has_bias:
        consts["bias_ptr"] = None
    _compile(mhc_sinkhorn_kernel, target, consts, 4, sig=sig)


@pytest.mark.parametrize(
    ("target", "static_streams", "block_g", "block_h", "num_warps", "res_mode"),
    _dual_primary_with_sm80_canaries(
        [
            ("diag-g3-h128", (3, 2, 128, 2, 1)),
            ("full-g4-h512", (4, 4, 512, 4, 2)),
            ("full-g8-h256", (8, 8, 256, 4, 2)),
            ("id-runtime-g-h256", (0, 2, 256, 4, 0)),
        ],
        sm80_indices=(1,),
    ),
)
def test_stream_combine_and_step_kernels_compile_zero_spills(
    target: GPUTarget,
    static_streams: int,
    block_g: int,
    block_h: int,
    num_warps: int,
    res_mode: int,
) -> None:
    _compile(
        stream_combine_kernel,
        target,
        {"static_streams": static_streams, "block_h": block_h},
        num_warps,
    )
    _compile(
        stream_step_kernel,
        target,
        _flags(
            "has_read",
            res_mode=res_mode,
            static_streams=static_streams,
            block_g=block_g,
            has_aux_read=res_mode != 2,
            block_h=block_h,
        ),
        num_warps,
    )


@pytest.mark.parametrize(
    ("target", "res_mode", "static_streams", "block_h", "num_warps", "has_aux"),
    _dual_primary_with_sm80_canaries(
        [
            ("id-dual-g3-h3072", (0, 3, 4096, 16, True)),
            ("mistral5-shortcut-g3-h3072", (1, 3, 4096, 16, True)),
            ("wide-dual-g3-h8192", (1, 3, 8192, 16, True)),
            ("dynamic-g-single-h2048", (1, 0, 2048, 8, False)),
        ],
        sm80_indices=(1,),
    ),
)
def test_stream_norm_kernels_compile_zero_spills(
    target: GPUTarget,
    res_mode: int,
    static_streams: int,
    block_h: int,
    num_warps: int,
    has_aux: bool,
) -> None:
    if res_mode == 1:
        _compile(
            stream_combine_norm_kernel,
            target,
            _flags("has_weight has_weight_offset", static_streams=static_streams, block_h=block_h),
            num_warps,
        )
    consts = _flags(
        "has_norm has_norm_weight has_norm_offset",
        res_mode=res_mode,
        static_streams=static_streams,
        block_h=block_h,
        **_fill(has_aux, "has_aux_read has_aux_norm has_aux_norm_weight has_aux_norm_offset"),
    )
    _compile(stream_step_norm_kernel, target, consts, num_warps)


@pytest.mark.parametrize(
    ("target", "single_pass", "block_d", "num_warps", "apply_norm"),
    _dual_primary_with_sm80_canaries(
        [
            ("single-pass-d8192-norm", (True, 8192, 16, True)),
            ("single-pass-d2048-res-only", (True, 2048, 8, False)),
            ("two-pass-norm", (False, 1024, 4, True)),
            ("two-pass-res-only", (False, 1024, 4, False)),
        ],
        sm80_indices=(0,),
    ),
)
def test_hc_prologue_kernel_compiles_zero_spills(
    target: GPUTarget, single_pass: bool, block_d: int, num_warps: int, apply_norm: bool
) -> None:
    consts = _flags(
        "is_2d_strided has_residual has_residual_scale res_scale_hc_sigmoid",
        single_pass=single_pass,
        block_d=block_d,
        apply_norm=apply_norm,
        **_fill(apply_norm, "has_weight is_grouped_weight has_weight_offset"),
    )
    _compile(hc_prologue_kernel, target, consts, num_warps)


def _assert_ttir_writes(kernel: Any, kw: dict[str, object], expected: list[str]) -> None:
    assert sorted(
        d.name for d in identify_accessed_tensors(kernel, kw, {}).read_writes.writes
    ) == sorted(expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_stream_and_hc_prologue_kernels_ttir_writes() -> None:
    """Verify TTIR mutation tracking on stream_step, stream_step_norm, and hc_prologue kernels."""
    dev, g, h = "cuda", 3, 3072
    x_t, b_t = (
        torch.randn(2, g, h, device=dev, dtype=torch.bfloat16),
        torch.randn(2, h, device=dev, dtype=torch.bfloat16),
    )
    h_ret, h_post, h_attn, h_sc = (torch.ones(g, device=dev, dtype=torch.float32) for _ in range(4))
    w_attn, w_sc = (torch.ones(h, device=dev, dtype=torch.bfloat16) for _ in range(2))
    o_t, r_t, a_t = torch.empty_like(x_t), torch.empty_like(b_t), torch.empty_like(b_t)

    sbase: dict[str, object] = {
        **_fill(0, "shr_row shp_row shpre_row shaux_row"),
        **_fill(1, "shr_i shp_g shpre_g shaux_g res_mode"),
        **_fill(g * h, "sx_row so_row"),
        **_fill(h, "sx_stream sb_row so_stream sro_row sao_row hidden_dim"),
        **_fill(g, "num_streams static_streams"),
        "x_ptr": x_t,
        "branch_ptr": b_t,
        "h_res_ptr": h_ret,
        "h_post_ptr": h_post,
        "out_ptr": o_t,
        "total_rows": 2,
    }
    for has_read, has_aux in ((False, False), (True, False), (True, True)):
        kw = {
            **sbase,
            "h_pre_ptr": h_attn if has_read else x_t,
            "h_pre_aux_ptr": h_sc if has_aux else x_t,
            "read_out_ptr": r_t if has_read else o_t,
            "aux_out_ptr": a_t if has_aux else o_t,
            "shr_j": 0,
            "block_g": 2,
            "has_read": has_read,
            "has_aux_read": has_aux,
            "block_h": 256,
        }
        _assert_ttir_writes(
            stream_step_kernel,
            kw,
            ["out_ptr"]
            + (["read_out_ptr"] if has_read else [])
            + (["aux_out_ptr"] if has_aux else []),
        )

    nbase: dict[str, object] = {
        **sbase,
        "h_pre_ptr": h_attn,
        "nw_ptr": w_attn,
        "read_out_ptr": r_t,
        **_fill(1, "snw saux_nw"),
        **_fill(1e-5, "eps aux_eps"),
        **_fill(0.0, "weight_offset aux_weight_offset"),
        **_flags("has_norm has_norm_weight", "has_norm_offset has_aux_norm_offset", block_h=4096),
    }
    for has_aux in (False, True):
        kw = {
            **nbase,
            "h_pre_aux_ptr": h_sc if has_aux else x_t,
            "aux_nw_ptr": w_sc if has_aux else x_t,
            "aux_out_ptr": a_t if has_aux else o_t,
            **_fill(has_aux, "has_aux_read has_aux_norm has_aux_norm_weight"),
        }
        _assert_ttir_writes(
            stream_step_norm_kernel,
            kw,
            ["out_ptr", "read_out_ptr"] + (["aux_out_ptr"] if has_aux else []),
        )

    for h_dim in (2048, 9216):
        sp = h_dim <= 8192
        px, pres = (
            torch.randn(2, h_dim, device=dev, dtype=torch.bfloat16),
            torch.randn(2, 4, h_dim, device=dev, dtype=torch.bfloat16),
        )
        prs, py = torch.randn_like(pres), torch.empty_like(pres)
        pbase: dict[str, object] = {
            **_fill(0, "sx0 sx1 sr0 sr1 sw_group sw"),
            **_fill(h_dim, "sx2 sr2 sy_row hidden_dim"),
            **_fill(1, "n1 n2 srs_row"),
            **_fill(px, "x_ptr w_ptr"),
            **_flags(
                "is_2d_strided",
                "has_weight is_grouped_weight has_weight_offset",
                res_ptr=pres,
                res_scale_ptr=prs,
                num_groups=4,
                eps=1e-6,
                weight_offset=0.0,
                single_pass=sp,
                block_d=2048 if sp else 1024,
            ),
        }
        for apply_norm, has_res in ((False, True), (True, True), (True, False)):
            kw = {
                **pbase,
                "y_ptr": py if apply_norm else pres,
                "apply_norm": apply_norm,
                **_fill(has_res, "has_residual has_residual_scale res_scale_hc_sigmoid"),
            }
            _assert_ttir_writes(
                hc_prologue_kernel,
                kw,
                (["res_ptr"] if has_res else []) + (["y_ptr"] if apply_norm else []),
            )

    # Verify hc_prep_int8_streams_kernel never marks read-only winj_ptr as mutated and only
    # writes inj_part_ptr when has_unquantized_inj=True (covering both 2D and loop paths).
    for g_dim, h_dim in ((4, 2048), (6, 4096)):
        block_g = triton.next_power_of_2(g_dim)
        px = torch.randn(2, g_dim, h_dim, device=dev, dtype=torch.bfloat16)
        pwi = torch.randn(g_dim, g_dim * h_dim, device=dev, dtype=torch.bfloat16)
        py = torch.empty_like(px)
        pxq = torch.empty(2, g_dim * h_dim, device=dev, dtype=torch.int8)
        pxs = torch.empty(2, g_dim, device=dev, dtype=torch.float32)
        pip = torch.empty(2, g_dim, g_dim, device=dev, dtype=torch.float32)
        for has_uinj in (False, True):
            _assert_ttir_writes(
                hc_prep_int8_streams_kernel,
                {
                    "x_ptr": px,
                    "res_ptr": py,
                    "res_scale_ptr": px,
                    "nw_ptr": px,
                    "act_scale_ptr": pxs,
                    "winj_ptr": pwi if has_uinj else px,
                    "y_norm_ptr": py,
                    "xq_ptr": pxq,
                    "xs_ptr": pxs,
                    "inj_part_ptr": pip if has_uinj else pxs,
                    "total_rows": 2,
                    "num_streams": g_dim,
                    "hidden_dim": h_dim,
                    "sx_row": h_dim,
                    "sr_row": h_dim,
                    "srs_row": 1,
                    "snw_group": 0,
                    "snw_d": 1,
                    "sw_inj_row": g_dim * h_dim if has_uinj else 0,
                    "eps": 1e-6,
                    "weight_offset": 0.0,
                    "block_h": h_dim,
                    "block_g": block_g,
                    "group_size": 256,
                    "inv_sqrt_g": 256**-0.5,
                    **_fill(
                        False,
                        "has_residual has_residual_scale res_scale_hc_sigmoid has_norm "
                        "has_norm_weight is_grouped_norm_weight has_norm_weight_offset "
                        "write_y_norm has_static_scale use_pdl",
                    ),
                    "has_unquantized_inj": has_uinj,
                    "accelerator_backend": "cuda",
                    "use_warp32": True,
                },
                ["xq_ptr", "xs_ptr"] + (["inj_part_ptr"] if has_uinj else []),
            )


@pytest.mark.parametrize(
    ("target", "has_inj", "r_fits", "smoke"),
    [
        _p(_SM120, True, True, False, id="cuda-120-with-inj-r256"),
        _p(_SM120, False, False, False, id="cuda-120-no-inj-r512"),
        _p(_GFX1201, True, True, False, marks=REQUIRES_LINUX_HIP, id="hip-gfx1201-with-inj-r256"),
        _p(_GFX1201, False, False, False, marks=REQUIRES_LINUX_HIP, id="hip-gfx1201-no-inj-r512"),
        _p(_SM80, True, True, True, id="cuda-80-with-inj-r256-smoke"),
        _p(_SM89, False, False, True, id="cuda-89-no-inj-r512-smoke"),
        _p(_SM86, True, True, True, id="cuda-86-smoke"),
        _p(_SM121, True, True, True, id="cuda-121-smoke"),
        _p(_GFX1200, True, True, True, marks=REQUIRES_LINUX_HIP, id="hip-gfx1200-smoke"),
    ],
)
def test_hc_prepare_kernels_compile_zero_spills(
    target: GPUTarget, has_inj: bool, r_fits: bool, smoke: bool
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    num_sms, rank, backend = _reference_sm_count(accel), 256 if r_fits else 512, _backend_for(accel)
    m1 = backend.plan_m1(accel, _hc_inputs(2048, rank, inj=has_inj), num_sms=num_sms)
    tc_plans = {
        bm: backend.plan_tc(accel, _hc_inputs(2048, rank, inj=has_inj, rows=bm), num_sms=num_sms)
        for bm in ((16,) if smoke else (16, 32))
    }

    _compile(
        hc_down_m1_kernel,
        target,
        {
            "has_inj": has_inj,
            "split_k": m1.split_k,
            "block_n": m1.down_block_n,
            "block_k": m1.down_block_k,
            "use_pdl": m1.use_pdl,
        },
        m1.down_num_warps,
        m1.down_num_stages,
    )
    _compile(
        hc_up_mix_m1_kernel,
        target,
        _flags(
            "use_silu has_down_bias has_up_bias",
            num_streams=4,
            block_g=4,
            has_inj=has_inj,
            has_inj_bias=has_inj,
            split_k=m1.split_k,
            r_fits=r_fits,
            block_h=m1.up_block_h,
            block_r=m1.up_block_r,
            use_pdl=m1.use_pdl,
        ),
        m1.up_num_warps,
        m1.up_num_stages,
    )

    up_variants = (
        (("*bf16", "*bf16", False),)
        if smoke
        else (("*bf16", "*bf16", False), ("*fp16", "*fp32", True))
    )
    for plan in tc_plans.values():
        down_variants = [("*bf16", "*bf16", plan.split_k, plan.down_block_k)]
        if not smoke:
            down_variants.extend(
                [
                    ("*bf16", "*bf16", 1, plan.down_block_k),
                    ("*fp16", "*fp32", plan.split_k, plan.down_block_k),
                    ("*fp16", "*fp32", 1, 64),
                ]
                if has_inj
                else [("*fp16", "*fp32", 1, 64)]
            )
        for dn_ptr, h_ptr, split_k, block_k in down_variants:
            p_ty, d_ty = ("*fp32", "*i32") if split_k > 1 else (h_ptr, h_ptr)
            sig = (
                f"{dn_ptr}: x_ptr w_down_ptr w_inj_ptr down_bias_ptr inj_bias_ptr inj_out_ptr; "
                f"{h_ptr}: h_act_ptr; {p_ty}: partials_ptr; {d_ty}: done_cnt_ptr; "
                "i32: total_rows rank num_streams flat_dim sx_row sw_down_row sw_inj_row; "
                "fp32: down_scale"
            )
            consts = _flags(
                "use_silu has_down_bias",
                has_inj=has_inj,
                has_inj_bias=has_inj,
                split_k=split_k,
                block_m=plan.block_m,
                block_n=plan.down_block_n,
                block_k=block_k,
                accelerator_backend=accel.backend,
                use_pdl=plan.use_pdl,
            )
            _compile(
                hc_down_tc_kernel,
                target,
                consts,
                plan.down_num_warps,
                plan.down_num_stages,
                sig=sig,
                attrs=_DOWN_TC_ATTRS if target.backend == "cuda" else None,
            )

        for tc_ptr, h_ptr, scale_h_fp32 in up_variants:
            sig = (
                f"{h_ptr}: h_act_ptr; {tc_ptr}: w_up_ptr x_ptr up_bias_ptr out_ptr; "
                "i32: total_rows rank hidden_dim sx_row sw_up_row"
            )
            consts = _flags(
                "has_up_bias",
                num_streams=4,
                block_g=4,
                scale_h_fp32=scale_h_fp32,
                r_fits=rank <= plan.up_block_r,
                block_m=plan.up_block_m,
                block_h=plan.up_block_h,
                block_r=plan.up_block_r,
                use_pdl=plan.use_pdl,
            )
            _compile(
                hc_up_mix_packed_tc_kernel,
                target,
                consts,
                plan.up_num_warps,
                plan.up_num_stages,
                sig=sig,
                attrs=_UP_MIX_PACKED_TC_ATTRS,
            )


@pytest.mark.parametrize(
    ("target", "hidden_dim", "rank", "inject_mode"),
    arch_covering_params(
        [(2048, 256, 1), (2560, 256, 2), (2048, 512, 0)],
        primary=_SM120,
        split=(_SM89, _SM80),
        canaries=[(_SM86, (2560, 256, 2)), (_SM121, (2560, 256, 2))],
        id_fn=lambda t, c: f"cuda-{t.arch}-h{c[0]}-r{c[1]}-inj{c[2]}",
    ),
)
def test_hc_prepare_int8_m1_nvidia_kernels_compile_zero_spills_and_pdl(
    target: GPUTarget, hidden_dim: int, rank: int, inject_mode: int
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    spec: Any = nv_backend.BACKEND.plan_int8_m1(
        accel, _hc_inputs(hidden_dim, rank, inj=inject_mode != 0)
    ).spec
    assert spec is not None

    ptx_down = _compile(
        hc_down_int8_m1_nvidia_kernel,
        target,
        _flags(
            "",
            "has_static_scale",
            inject_mode=inject_mode,
            group_size=64,
            inv_sqrt_g=0.125,
            block_n=spec.down_block_n,
            block_k=spec.down_block_k,
            one_shot=spec.down_one_shot,
            use_pdl=spec.use_pdl,
        ),
        spec.down_num_warps,
        spec.down_num_stages,
    ).asm["ptx"]
    assert "0f4b400000" in ptx_down.lower()
    assert "prmt.b32" in ptx_down
    assert "cvt.rni" not in ptx_down

    ptx_red = _compile_reduce_rot_quant(
        target,
        inject_mode != 0,
        spec.reduce_split_k,
        spec.reduce_block_r,
        spec.use_pdl,
        spec.reduce_num_warps,
        spec.reduce_num_stages,
    ).asm["ptx"]
    ptx_up = _compile(
        hc_up_mix_int8_m1_nvidia_kernel,
        target,
        _flags(
            "has_ub",
            num_streams=4,
            block_g=4,
            use_pdl=spec.use_pdl,
            r_fits=(rank // 4) <= spec.up_block_r_u32,
            block_h=spec.up_block_h,
            block_r_u32=spec.up_block_r_u32,
        ),
        spec.up_num_warps,
        spec.up_num_stages,
    ).asm["ptx"]
    for ptx in (ptx_down, ptx_red, ptx_up):
        assert ("griddepcontrol" in ptx) is accel.supports_pdl


@pytest.mark.parametrize(
    ("target", "num_streams", "hidden_dim", "rank", "inject_mode", "group_size"),
    arch_covering_params(
        [
            (4, 2048, 256, 1, 64),
            (4, 2560, 256, 2, 64),
            (4, 2048, 512, 0, 256),
            (8, 2048, 256, 1, 64),
            (8, 300, 1024, 0, 16),
        ],
        primary=_GFX1201,
        canaries=[(_GFX1200, (4, 2560, 256, 2, 64))],
        marks_fn=lambda _t, _c: REQUIRES_LINUX_HIP,
        id_fn=lambda t, c: f"hip-{t.arch}-g{c[0]}-h{c[1]}-r{c[2]}-inj{c[3]}-gs{c[4]}",
    ),
)
def test_hc_prepare_int8_m1_amd_kernels_compile_zero_spills_and_isa(
    target: GPUTarget,
    num_streams: int,
    hidden_dim: int,
    rank: int,
    inject_mode: int,
    group_size: int,
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    spec: Any = amd_backend.BACKEND.plan_int8_m1(
        accel, _hc_inputs(hidden_dim, rank, g=num_streams, inj=inject_mode != 0)
    ).spec
    assert spec is not None
    block_g = 1 << (num_streams - 1).bit_length() if num_streams > 1 else 1
    inv_sqrt_g = group_size**-0.5

    asm_down = _compile(
        hc_down_int8_m1_amd_kernel,
        target,
        _flags(
            "use_silu has_down_bias",
            "has_static_scale",
            inject_mode=inject_mode,
            has_inj_bias=inject_mode != 0,
            group_size=group_size,
            inv_sqrt_g=inv_sqrt_g,
            block_n=spec.down_block_n,
            block_k=spec.down_block_k,
        ),
        spec.down_num_warps,
        spec.down_num_stages,
        hip_fences=True,
    ).asm["amdgcn"]
    assert "0x4b400000" in asm_down.lower()
    assert "v_perm_b32" in asm_down
    assert "v_rndne_f32" not in asm_down

    asm_up = _compile(
        hc_up_mix_int8_m1_amd_kernel,
        target,
        _flags(
            "has_ub",
            "has_static_scale",
            num_streams=num_streams,
            block_g=block_g,
            group_size=group_size,
            inv_sqrt_g=inv_sqrt_g,
            block_r=spec.up_block_r_u32 * 4,
            block_h=spec.up_block_h,
        ),
        spec.up_num_warps,
        spec.up_num_stages,
        hip_fences=True,
    ).asm["amdgcn"]
    for asm in (asm_down, asm_up):
        assert "v_dot4_i32_i8" in asm
        assert "global_load_b64" in asm


@pytest.mark.parametrize(
    ("target", "total_rows", "hidden_dim", "check_all_shapes"),
    [
        *(
            _p(
                target,
                rows,
                dim,
                False,
                marks=REQUIRES_LINUX_HIP if target.backend == "hip" else (),
                id=f"{target.backend}-{target.arch}-m{rows}-h{dim}",
            )
            for target in (_SM120, _GFX1201)
            for rows, dim in _HC_INT8_TC_SHAPES
        ),
        _p(_SM80, 16, 2048, False, id="cuda-80-m16-h2048"),
        _p(_SM89, 32, 2560, False, id="cuda-89-m32-h2560"),
        _p(_SM86, 32, 2560, True, id="cuda-86-smoke"),
        _p(_SM121, 32, 2560, True, id="cuda-121-smoke"),
        _p(_GFX1200, 32, 2560, True, marks=REQUIRES_LINUX_HIP, id="hip-gfx1200-smoke"),
    ],
)
def test_hc_prepare_int8_tc_kernels_compile_zero_spills(
    target: GPUTarget, total_rows: int, hidden_dim: int, check_all_shapes: bool
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    backend, num_sms = _backend_for(accel), _reference_sm_count(accel)
    if check_all_shapes:
        for rows, dim in _HC_INT8_TC_SHAPES:
            _assert_split_k_aligned(
                backend.plan_int8_tc(accel, _hc_inputs(dim, 256, rows=rows), num_sms=num_sms), dim
            )
    plan = backend.plan_int8_tc(
        accel, _hc_inputs(hidden_dim, 256, rows=total_rows), num_sms=num_sms
    )
    streams_bh = 2048 if (total_rows == 16 and hidden_dim <= 2048) else 4096
    for bg, bh in ((4, streams_bh), (8, 4096)) if streams_bh == 4096 else ((4, streams_bh),):
        _compile(
            hc_prep_int8_streams_kernel,
            target,
            _flags(
                "has_residual has_residual_scale res_scale_hc_sigmoid has_norm has_norm_weight "
                "is_grouped_norm_weight has_norm_weight_offset write_y_norm has_unquantized_inj "
                "use_warp32",
                "has_static_scale",
                block_h=bh,
                block_g=bg,
                group_size=64,
                inv_sqrt_g=0.125,
                accelerator_backend=accel.backend,
                use_pdl=plan.use_pdl,
            ),
            8 if bh <= 2048 else 16,
            hip_fences=True,
        )
    _assert_split_k_aligned(plan, hidden_dim)
    for has_quant_inj in (False, True):
        _compile(
            hc_down_int8_tc_kernel,
            target,
            {
                "has_quant_inj": has_quant_inj,
                "split_k": plan.split_k,
                "block_m": plan.block_m,
                "block_n": plan.down_block_n,
                "block_k": plan.down_block_k,
                "use_pdl": plan.use_pdl,
                "num_streams": 4,
                "hidden_dim": hidden_dim,
                "pdl_prefetch_w0": plan.use_pdl and plan.down_num_stages == 1,
            },
            plan.down_num_warps,
            plan.down_num_stages,
            attrs=_DOWN_INT8_TC_ATTRS if target.backend == "cuda" else None,
            hip_fences=True,
        )
    _compile_reduce_rot_quant(
        target,
        True,
        triton.next_power_of_2(plan.split_k),
        plan.reduce_block_n,
        plan.use_pdl,
        plan.reduce_num_warps,
        plan.reduce_num_stages,
        inj_from_prep=True,
        hip_fences=True,
    )
    for r_fits in (True, False):
        _compile(
            hc_up_mix_int8_tc_kernel,
            target,
            _flags(
                "has_up_bias",
                num_streams=4,
                block_g=4,
                r_fits=r_fits,
                block_m=plan.up_block_m,
                block_h=plan.up_block_h,
                block_r=plan.up_block_r,
                use_pdl=plan.use_pdl,
            ),
            plan.up_num_warps,
            plan.up_num_stages,
            attrs=_UP_MIX_INT8_TC_ATTRS if target.backend == "cuda" else None,
            hip_fences=True,
        )


@pytest.mark.parametrize(
    "target",
    [
        _p(_SM120, id="cuda-120"),
        _p(_GFX1201, marks=REQUIRES_LINUX_HIP, id="hip-gfx1201"),
    ],
)
def test_hc_prepare_shipped_wave_tiles_compile_zero_spills(target: GPUTarget) -> None:
    """Compile every shipped WaveSchedule tile on primary targets (covering large-M tiles)."""
    accel = AcceleratorTarget.from_compiler_target(target)
    tbl: Any = (
        amd_tuning.ARCH_TUNINGS[accel.architecture]
        if accel.is_amd_hip
        else nv_tuning.ARCH_TUNINGS[accel.architecture]
    )
    use_pdl = (not accel.is_amd_hip) and accel.supports_pdl

    tc_down_sig = (
        "*bf16: x_ptr w_down_ptr w_inj_ptr down_bias_ptr inj_bias_ptr inj_out_ptr h_act_ptr; "
        "*fp32: partials_ptr; *i32: done_cnt_ptr; "
        "i32: total_rows rank num_streams flat_dim sx_row sw_down_row sw_inj_row; "
        "fp32: down_scale"
    )
    for entry in tbl.tc_down.tiles:
        cfg = entry.config
        for split_k in (16, 32):
            _compile(
                hc_down_tc_kernel,
                target,
                _flags(
                    "use_silu has_down_bias has_inj has_inj_bias",
                    split_k=split_k,
                    block_m=cfg.block_m,
                    block_n=cfg.block_n,
                    block_k=cfg.block_k,
                    accelerator_backend=accel.backend,
                    use_pdl=use_pdl,
                ),
                cfg.num_warps,
                cfg.num_stages,
                sig=tc_down_sig,
                attrs=_DOWN_TC_ATTRS if target.backend == "cuda" else None,
            )

    for entry in tbl.tc_up.tiles:
        cfg = entry.config
        for tc_ptr, h_ptr, scale_h_fp32 in (
            ("*bf16", "*bf16", False),
            ("*fp16", "*fp32", True),
        ):
            sig = (
                f"{h_ptr}: h_act_ptr; {tc_ptr}: w_up_ptr x_ptr up_bias_ptr out_ptr; "
                "i32: total_rows rank hidden_dim sx_row sw_up_row"
            )
            for r_fits in (True, False):
                _compile(
                    hc_up_mix_packed_tc_kernel,
                    target,
                    _flags(
                        "has_up_bias",
                        num_streams=4,
                        block_g=4,
                        scale_h_fp32=scale_h_fp32,
                        r_fits=r_fits,
                        block_m=cfg.block_m,
                        block_h=max(1, cfg.block_n // 4),
                        block_r=cfg.block_k,
                        use_pdl=use_pdl,
                    ),
                    cfg.num_warps,
                    cfg.num_stages,
                    sig=sig,
                    attrs=_UP_MIX_PACKED_TC_ATTRS if target.backend == "cuda" else None,
                )

    for entry in tbl.int8_tc_down.tiles:
        cfg = entry.config
        for split_k in (16, 32):
            _compile(
                hc_down_int8_tc_kernel,
                target,
                {
                    "has_quant_inj": True,
                    "split_k": split_k,
                    "block_m": cfg.block_m,
                    "block_n": cfg.block_n,
                    "block_k": cfg.block_k,
                    "use_pdl": use_pdl,
                    "num_streams": 4,
                    "hidden_dim": 2048,
                    "pdl_prefetch_w0": use_pdl and cfg.num_stages == 1,
                },
                cfg.num_warps,
                cfg.num_stages,
                attrs=_DOWN_INT8_TC_ATTRS if target.backend == "cuda" else None,
                hip_fences=True,
            )

    for entry in tbl.int8_tc_up.tiles:
        cfg = entry.config
        for g_dim in (2, 4, 8):
            for r_fits in (True, False):
                _compile(
                    hc_up_mix_int8_tc_kernel,
                    target,
                    _flags(
                        "has_up_bias",
                        num_streams=g_dim,
                        block_g=g_dim,
                        r_fits=r_fits,
                        block_m=cfg.block_m,
                        block_h=max(1, cfg.block_n // g_dim),
                        block_r=cfg.block_k,
                        use_pdl=use_pdl,
                    ),
                    cfg.num_warps,
                    cfg.num_stages,
                    attrs=_UP_MIX_INT8_TC_ATTRS if target.backend == "cuda" else None,
                    hip_fences=True,
                )


@REQUIRES_LINUX_HIP
def test_hc_prepare_amd_wide_int8_tc_tiles_compile_zero_spills() -> None:
    """Verify newly unlocked wide AMD RDNA4 INT8 TC down/up tiles compile with 0 spills."""
    for bm, bn, bk, warps, stages in (
        (64, 64, 128, 8, 1),
        (128, 32, 128, 8, 1),
        (64, 64, 64, 4, 2),
    ):
        _compile(
            hc_down_int8_tc_kernel,
            _GFX1201,
            {
                "has_quant_inj": True,
                "split_k": 32,
                "block_m": bm,
                "block_n": bn,
                "block_k": bk,
                "use_pdl": False,
                "num_streams": 4,
                "hidden_dim": 2048,
                "pdl_prefetch_w0": False,
            },
            warps,
            stages,
            hip_fences=True,
        )

    for bm, bn, bk, warps, stages in (
        (64, 128, 128, 8, 1),
        (128, 64, 128, 8, 1),
        (128, 128, 64, 8, 1),
    ):
        for g_dim in (2, 4, 8):
            for r_fits in (True, False):
                _compile(
                    hc_up_mix_int8_tc_kernel,
                    _GFX1201,
                    _flags(
                        "has_up_bias",
                        num_streams=g_dim,
                        block_g=g_dim,
                        r_fits=r_fits,
                        block_m=bm,
                        block_h=max(1, bn // g_dim),
                        block_r=bk,
                        use_pdl=False,
                    ),
                    warps,
                    stages,
                    hip_fences=True,
                )


@REQUIRES_LINUX_HIP
def test_hc_prepare_amd_wide_bf16_tc_tiles_compile_zero_spills() -> None:
    """Verify newly unlocked wide AMD RDNA4 BF16/FP16 TC down/up tiles compile with 0 spills."""
    for bm, bn, bk, warps, stages in (
        (64, 16, 64, 8, 1),
        (64, 32, 64, 8, 2),
        (64, 32, 128, 8, 2),
    ):
        for dn_ptr, h_ptr in (("*bf16", "*bf16"), ("*fp16", "*fp32")):
            for split_k in (1, 32):
                p_ty, d_ty = ("*fp32", "*i32") if split_k > 1 else (h_ptr, h_ptr)
                sig = (
                    f"{dn_ptr}: x_ptr w_down_ptr w_inj_ptr down_bias_ptr inj_bias_ptr inj_out_ptr; "
                    f"{h_ptr}: h_act_ptr; {p_ty}: partials_ptr; {d_ty}: done_cnt_ptr; "
                    "i32: total_rows rank num_streams flat_dim sx_row sw_down_row sw_inj_row; "
                    "fp32: down_scale"
                )
                _compile(
                    hc_down_tc_kernel,
                    _GFX1201,
                    _flags(
                        "use_silu has_down_bias has_inj has_inj_bias",
                        split_k=split_k,
                        block_m=bm,
                        block_n=bn,
                        block_k=bk,
                        accelerator_backend="hip",
                        use_pdl=False,
                    ),
                    warps,
                    stages,
                    sig=sig,
                )

    for bm, bn, bk, warps, stages in (
        (32, 128, 64, 8, 1),
        (32, 128, 128, 8, 1),
        (64, 64, 64, 8, 1),
        (64, 64, 128, 8, 1),
    ):
        for tc_ptr, h_ptr, scale_h_fp32 in (("*bf16", "*bf16", False), ("*fp16", "*fp32", True)):
            sig = (
                f"{h_ptr}: h_act_ptr; {tc_ptr}: w_up_ptr x_ptr up_bias_ptr out_ptr; "
                "i32: total_rows rank hidden_dim sx_row sw_up_row"
            )
            for g_dim in (2, 4, 8):
                for r_fits in (True, False):
                    _compile(
                        hc_up_mix_packed_tc_kernel,
                        _GFX1201,
                        _flags(
                            "has_up_bias",
                            num_streams=g_dim,
                            block_g=g_dim,
                            scale_h_fp32=scale_h_fp32,
                            r_fits=r_fits,
                            block_m=bm,
                            block_h=max(1, bn // g_dim),
                            block_r=bk,
                            use_pdl=False,
                        ),
                        warps,
                        stages,
                        sig=sig,
                    )


def test_sm120_hc_prepare_primary_only_entry_kernels_emit_pdl_without_launch_pdl() -> None:
    """All 4 Stage-1 hc_prepare PDL producers emit launch_dependents with launch_pdl=False."""
    accel = AcceleratorTarget.from_compiler_target(_SM120)
    m1 = nv_backend.BACKEND.plan_m1(accel, _hc_inputs(rows=1), num_sms=_reference_sm_count(accel))
    tc = nv_backend.BACKEND.plan_tc(accel, _hc_inputs(rows=4), num_sms=_reference_sm_count(accel))
    int8_m1: Any = nv_backend.BACKEND.plan_int8_m1(
        accel, _hc_inputs(rows=1), num_sms=_reference_sm_count(accel)
    ).spec
    assert int8_m1 is not None
    int8_tc = nv_backend.BACKEND.plan_int8_tc(
        accel, _hc_inputs(rows=4), num_sms=_reference_sm_count(accel)
    )
    assert (m1.use_pdl, tc.use_pdl, int8_m1.use_pdl, int8_tc.use_pdl) == (True, True, True, True)

    down_m1 = _compile(
        hc_down_m1_kernel,
        _SM120,
        {
            "has_inj": True,
            "split_k": m1.split_k,
            "block_n": m1.down_block_n,
            "block_k": m1.down_block_k,
            "use_pdl": True,
        },
        m1.down_num_warps,
        m1.down_num_stages,
    )
    tc_down_sig = (
        "*bf16: x_ptr w_down_ptr w_inj_ptr down_bias_ptr inj_bias_ptr inj_out_ptr h_act_ptr; "
        "*fp32: partials_ptr; *i32: done_cnt_ptr; "
        "i32: total_rows rank num_streams flat_dim sx_row sw_down_row sw_inj_row; "
        "fp32: down_scale"
    )
    down_tc = _compile(
        hc_down_tc_kernel,
        _SM120,
        _flags(
            "use_silu has_down_bias has_inj has_inj_bias",
            split_k=tc.split_k,
            block_m=tc.block_m,
            block_n=tc.down_block_n,
            block_k=tc.down_block_k,
            accelerator_backend="cuda",
            use_pdl=True,
        ),
        tc.down_num_warps,
        tc.down_num_stages,
        sig=tc_down_sig,
        attrs=_DOWN_TC_ATTRS,
    )
    down_int8_m1 = _compile(
        hc_down_int8_m1_nvidia_kernel,
        _SM120,
        {
            "inject_mode": 2,
            "has_static_scale": False,
            "group_size": 64,
            "inv_sqrt_g": 0.125,
            "block_n": int8_m1.down_block_n,
            "block_k": int8_m1.down_block_k,
            "one_shot": int8_m1.down_one_shot,
            "use_pdl": True,
        },
        int8_m1.down_num_warps,
        int8_m1.down_num_stages,
    )
    prep_int8 = _compile(
        hc_prep_int8_streams_kernel,
        _SM120,
        _flags(
            "use_pdl",
            "has_residual has_residual_scale res_scale_hc_sigmoid has_norm has_norm_weight "
            "is_grouped_norm_weight has_norm_weight_offset write_y_norm has_static_scale "
            "has_unquantized_inj use_warp32",
            block_h=2048,
            block_g=4,
            group_size=64,
            inv_sqrt_g=0.125,
            accelerator_backend="cuda",
        ),
        int8_tc.prep_default_warps,
    )

    for label, comp in (
        ("hc_down_m1", down_m1),
        ("hc_down_tc", down_tc),
        ("hc_down_int8_m1", down_int8_m1),
        ("hc_prep_int8_streams", prep_int8),
    ):
        assert comp.metadata.launch_pdl is False, label
        ptx = comp.asm["ptx"]
        assert isinstance(ptx, str)
        assert "griddepcontrol.launch_dependents" in ptx, label
        assert "griddepcontrol.wait" not in ptx, label
