"""Offline zero-spill, ISA, and PDL compilation tests for Hyper-Connections kernels."""

from __future__ import annotations

from typing import Any

import pytest
import triton
from _accelerators import rocm_lds_only_fence_options
from _compile_matrix import arch_covering_params
from _compile_resources import (
    REQUIRES_LINUX_HIP,
    compile_and_assert_zero_spills,
    cuda_target,
    hip_target,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._hyper_connections._amd import backend as amd_backend
from piper_kernels.ops._hyper_connections._amd.kernels import (
    hc_down_int8_m1_amd_kernel,
    hc_up_mix_int8_m1_amd_kernel,
)
from piper_kernels.ops._hyper_connections._nvidia import backend as nv_backend
from piper_kernels.ops._hyper_connections._nvidia.kernels import (
    hc_down_int8_m1_nvidia_kernel,
    hc_up_mix_int8_m1_nvidia_kernel,
)
from piper_kernels.ops._hyper_connections.contracts import (
    HcPrepareInputs,
    HyperConnectionsBackend,
    MhcRmsProjInputs,
)
from piper_kernels.ops._hyper_connections.kernels import (
    hc_down_int8_tc_kernel,
    hc_down_m1_kernel,
    hc_down_tc_kernel,
    hc_gate_mix_kernel,
    hc_prep_int8_streams_kernel,
    hc_reduce_act_kernel,
    hc_reduce_rot_quant_kernel,
    hc_up_mix_int8_tc_kernel,
    hc_up_mix_m1_kernel,
    hc_up_mix_packed_tc_kernel,
    mhc_combine_kernel,
    mhc_gather_kernel,
    mhc_rms_proj_kernel,
    mhc_sinkhorn_kernel,
)

_PRIMARY_COMPILE_TARGETS = [
    *[cuda_target(arch) for arch in (80, 89, 120)],
    pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP),
]
_SECONDARY_COMPILE_TARGETS = [
    cuda_target(86),
    cuda_target(121),
    pytest.param(hip_target("gfx1200"), marks=REQUIRES_LINUX_HIP),
]
_HC_INT8_TC_SHAPES = ((16, 2048), (16, 2560), (16, 4096), (32, 2048), (32, 2560))


def _backend_for(accel: AcceleratorTarget) -> HyperConnectionsBackend:
    return amd_backend.BACKEND if accel.is_amd_hip else nv_backend.BACKEND


def _reference_sm_count(accel: AcceleratorTarget) -> int:
    if accel.is_amd_hip:
        return 16 if accel.architecture == "gfx1200" else 32
    return 170 if accel.supports_tma else 80


@pytest.mark.parametrize(
    ("static_groups", "block_h", "num_warps"),
    [
        pytest.param(4, 128, 2, id="static-g4-h128"),
        pytest.param(4, 512, 4, id="static-g4-h512"),
        pytest.param(0, 512, 4, id="dynamic-g-h512"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[cuda_target(arch) for arch in (80, 120)],
        pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_hc_gate_mix_kernel_compiles_zero_spills(
    target: GPUTarget,
    static_groups: int,
    block_h: int,
    num_warps: int,
) -> None:
    ptr_ty = "*bf16"
    sig = {
        "gate_ptr": ptr_ty,
        "x_ptr": ptr_ty,
        "out_ptr": ptr_ty,
        "total_rows": "i64",
        "num_groups": "i32",
        "hidden_dim": "i32",
        "sg_row": "i64",
        "sg_group": "i64",
        "sx_row": "i64",
        "sx_group": "i64",
        "so_row": "i64",
    }
    source = ASTSource(
        hc_gate_mix_kernel,
        sig,
        constexprs={"static_groups": static_groups, "block_h": block_h},
    )
    compile_and_assert_zero_spills(source, target, {"num_warps": num_warps})


@pytest.mark.parametrize(
    ("x_ty", "w_ty", "use_ieee_dot", "split_fp32_w", "block_n"),
    [
        pytest.param("*bf16", "*fp32", False, True, 32, id="bf16-fp32w-n32"),
        pytest.param("*fp16", "*fp32", False, True, 32, id="fp16-fp32w-n32"),
        pytest.param("*bf16", "*bf16", False, False, 32, id="bf16-bf16w-n32"),
        pytest.param("*bf16", "*fp32", False, True, 64, id="bf16-fp32w-n64"),
        pytest.param("*fp16", "*fp32", False, True, 64, id="fp16-fp32w-n64"),
        pytest.param("*bf16", "*bf16", False, False, 64, id="bf16-bf16w-n64"),
        pytest.param("*fp32", "*fp32", True, False, 32, id="fp32-ieee-n32"),
        pytest.param("*fp32", "*fp32", True, False, 64, id="fp32-ieee-n64"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[cuda_target(arch) for arch in (80, 120)],
        pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_mhc_rms_proj_kernel_compiles_zero_spills(
    target: GPUTarget,
    x_ty: str,
    w_ty: str,
    use_ieee_dot: bool,
    split_fp32_w: bool,
    block_n: int,
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    plan = _backend_for(accel).plan_mhc_rms_proj(
        accel,
        MhcRmsProjInputs(
            use_ieee_dot=use_ieee_dot,
            split_fp32_w=split_fp32_w,
            block_n=block_n,
        ),
    )
    sig: dict[str, str] = {
        "x_ptr": x_ty,
        "w_ptr": w_ty,
        "phi_ptr": "*fp32",
        "total_rows": "i64",
        "out_dim": "i32",
        "flat_dim": "i32",
        "sx_row": "i64",
        "sw_out": "i64",
        "norm_eps": "fp32",
    }
    constexprs: dict[str, object] = {
        "use_ieee_dot": use_ieee_dot,
        "split_fp32_w": split_fp32_w,
        "block_m": plan.block_m,
        "block_n": block_n,
        "block_k": plan.block_k,
    }
    source = ASTSource(mhc_rms_proj_kernel, sig, constexprs=constexprs)
    compile_and_assert_zero_spills(
        source, target, {"num_warps": plan.num_warps, "num_stages": plan.num_stages}
    )


@pytest.mark.parametrize(
    ("block_s", "block_g", "has_bias"),
    [
        pytest.param(64, 2, False, id="g2-no-bias"),
        pytest.param(64, 4, True, id="g4-bias"),
        pytest.param(16, 8, True, id="g8-bias"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[cuda_target(arch) for arch in (80, 120)],
        pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_mhc_sinkhorn_kernel_compiles_zero_spills(
    target: GPUTarget,
    block_s: int,
    block_g: int,
    has_bias: bool,
) -> None:
    sig: dict[str, str] = {
        "phi_ptr": "*fp32",
        "h_pre_ptr": "*fp32",
        "h_post_ptr": "*fp32",
        "h_res_ptr": "*fp32",
        "total_rows": "i64",
        "num_streams": "i32",
        "sinkhorn_eps": "fp32",
        "post_scale": "fp32",
        "sinkhorn_iters": "i32",
    }
    constexprs: dict[str, object] = {
        "has_bias": has_bias,
        "block_s": block_s,
        "block_g": block_g,
    }
    if has_bias:
        sig["bias_ptr"] = "*fp32"
    else:
        constexprs["bias_ptr"] = None
    source = ASTSource(mhc_sinkhorn_kernel, sig, constexprs=constexprs)
    compile_and_assert_zero_spills(source, target, {"num_warps": 4})


@pytest.mark.parametrize(
    ("block_g", "block_h", "num_warps"),
    [
        pytest.param(2, 512, 4, id="g2-h512"),
        pytest.param(4, 128, 2, id="g4-h128"),
        pytest.param(4, 512, 4, id="g4-h512"),
        pytest.param(8, 256, 4, id="g8-h256"),
    ],
)
@pytest.mark.parametrize(
    "target",
    [
        *[cuda_target(arch) for arch in (80, 120)],
        pytest.param(hip_target("gfx1201"), marks=REQUIRES_LINUX_HIP),
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_mhc_gather_and_combine_kernels_compile_zero_spills(
    target: GPUTarget,
    block_g: int,
    block_h: int,
    num_warps: int,
) -> None:
    gather_sig = {
        "x_ptr": "*bf16",
        "h_pre_ptr": "*fp32",
        "out_ptr": "*bf16",
        "total_rows": "i64",
        "hidden_dim": "i32",
        "sx_row": "i64",
        "sx_stream": "i64",
    }
    compile_and_assert_zero_spills(
        ASTSource(
            mhc_gather_kernel,
            gather_sig,
            constexprs={"num_streams": min(block_g, 6), "block_h": block_h},
        ),
        target,
        {"num_warps": num_warps},
    )

    combine_sig = {
        "x_ptr": "*bf16",
        "branch_ptr": "*bf16",
        "h_res_ptr": "*fp32",
        "h_post_ptr": "*fp32",
        "out_ptr": "*bf16",
        "total_rows": "i64",
        "num_streams": "i32",
        "hidden_dim": "i32",
        "sx_row": "i64",
        "sx_stream": "i64",
        "sb_row": "i64",
        "shr_row": "i64",
        "shr_i": "i64",
        "shp_row": "i64",
        "so_row": "i64",
        "so_stream": "i64",
    }
    compile_and_assert_zero_spills(
        ASTSource(
            mhc_combine_kernel,
            combine_sig,
            constexprs={"block_g": block_g, "block_h": block_h},
        ),
        target,
        {"num_warps": num_warps},
    )


def _assert_hc_prepare_kernels_compile_zero_spills(
    target: GPUTarget,
    *,
    has_inj: bool,
    r_fits: bool,
    smoke: bool = False,
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    is_hip = accel.is_amd_hip
    num_sms = _reference_sm_count(accel)
    rank = 256 if r_fits else 512
    n_down = rank + (4 if has_inj else 0)
    backend = _backend_for(accel)
    m1_plan = backend.plan_dense_m1(
        accel,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=rank, n_down=n_down, total_rows=1),
        num_sms=num_sms,
    )
    tc_plan = backend.plan_dense_tc(
        accel,
        HcPrepareInputs(num_streams=4, hidden_dim=2048, rank=rank, n_down=n_down, total_rows=16),
        num_sms=num_sms,
    )
    br_tc = tc_plan.up_block_r if (is_hip or r_fits) else 128
    up_tc_warps = 4 if (is_hip or br_tc >= 256) else 2
    ptr = "*bf16"

    # 1. hc_down_m1_kernel
    src_dn_m1 = ASTSource(
        fn=hc_down_m1_kernel,
        signature={
            "x_ptr": ptr,
            "w_down_ptr": ptr,
            "w_inj_ptr": ptr,
            "partials_ptr": "*fp32",
            "rank": "i32",
            "flat_dim": "i32",
            "n_down": "i32",
            "sw_down_row": "i32",
            "sw_inj_row": "i32",
        },
        constexprs={
            "has_inj": has_inj,
            "split_k": m1_plan.split_k,
            "block_n": m1_plan.down_block_n,
            "block_k": m1_plan.down_block_k,
        },
    )
    compile_and_assert_zero_spills(
        src_dn_m1,
        target,
        {"num_warps": m1_plan.down_num_warps, "num_stages": m1_plan.down_num_stages},
    )

    # 2. hc_up_mix_m1_kernel
    src_up_m1 = ASTSource(
        fn=hc_up_mix_m1_kernel,
        signature={
            "partials_ptr": "*fp32",
            "w_up_ptr": ptr,
            "x_ptr": ptr,
            "down_bias_ptr": ptr,
            "up_bias_ptr": ptr,
            "inj_bias_ptr": ptr,
            "out_ptr": ptr,
            "inj_out_ptr": ptr,
            "rank": "i32",
            "hidden_dim": "i32",
            "n_down": "i32",
            "sw_up_row": "i32",
            "down_scale": "fp32",
        },
        constexprs={
            "num_streams": 4,
            "block_g": 4,
            "use_silu": True,
            "has_down_bias": True,
            "has_up_bias": True,
            "has_inj": has_inj,
            "has_inj_bias": has_inj,
            "split_k": m1_plan.split_k,
            "r_fits": r_fits,
            "block_h": m1_plan.up_block_h,
            "block_r": m1_plan.up_block_r,
        },
    )
    compile_and_assert_zero_spills(
        src_up_m1,
        target,
        {"num_warps": m1_plan.up_num_warps, "num_stages": m1_plan.up_num_stages},
    )

    # 3. hc_down_tc_kernel (fused BF16 Split-K + split_k=1 direct store + FP16 partial store)
    tc_block_ms = (16,) if smoke else (16, 32)
    for bm_tc in tc_block_ms:
        bm_plan = (
            tc_plan
            if bm_tc == tc_plan.block_m
            else backend.plan_dense_tc(
                accel,
                HcPrepareInputs(
                    num_streams=4,
                    hidden_dim=2048,
                    rank=rank,
                    n_down=n_down,
                    total_rows=32 if bm_tc == 32 else 16,
                ),
                num_sms=num_sms,
            )
        )
        down_variants: list[tuple[str, bool, int]] = [(ptr, True, bm_plan.split_k)]
        if not smoke:
            down_variants.append((ptr, True, 1))
            if is_hip or bm_tc == 16 or has_inj:
                down_variants.append(("*fp16", False, bm_plan.split_k))
        for dn_ptr, fuse_reduce, split_k in down_variants:
            src_dn_tc = ASTSource(
                fn=hc_down_tc_kernel,
                signature={
                    "x_ptr": dn_ptr,
                    "w_down_ptr": dn_ptr,
                    "w_inj_ptr": dn_ptr,
                    "partials_ptr": "*fp32" if (not fuse_reduce or split_k > 1) else dn_ptr,
                    "done_cnt_ptr": (
                        "*i32"
                        if (fuse_reduce and split_k > 1)
                        else ("*fp32" if not fuse_reduce else dn_ptr)
                    ),
                    "down_bias_ptr": dn_ptr,
                    "inj_bias_ptr": dn_ptr,
                    "h_act_ptr": dn_ptr,
                    "inj_out_ptr": dn_ptr,
                    "total_rows": "i32",
                    "rank": "i32",
                    "num_streams": "i32",
                    "flat_dim": "i32",
                    "n_down": "i32",
                    "sx_row": "i32",
                    "sw_down_row": "i32",
                    "sw_inj_row": "i32",
                    "down_scale": "fp32",
                },
                constexprs={
                    "use_silu": True,
                    "has_down_bias": True,
                    "has_inj": has_inj,
                    "has_inj_bias": has_inj,
                    "fuse_reduce": fuse_reduce,
                    "split_k": split_k,
                    "block_m": bm_tc,
                    "block_n": bm_plan.down_block_n,
                    "block_k": bm_plan.down_block_k,
                    "accelerator_backend": accel.backend,
                },
            )
            compile_and_assert_zero_spills(
                src_dn_tc,
                target,
                {"num_warps": bm_plan.down_num_warps, "num_stages": bm_plan.down_num_stages},
            )

    # 4. hc_reduce_act_kernel (FP16 dynamic rescaling + HIP torch.compile BF16 fallback)
    red_ptrs = ("*fp16", ptr) if (is_hip and not smoke) else ("*fp16",)
    for red_ptr in red_ptrs:
        src_red = ASTSource(
            fn=hc_reduce_act_kernel,
            signature={
                "partials_ptr": "*fp32",
                "down_bias_ptr": red_ptr,
                "inj_bias_ptr": red_ptr,
                "h_act_ptr": red_ptr,
                "h_scale_ptr": "*fp32",
                "inj_out_ptr": red_ptr,
                "total_rows": "i32",
                "rank": "i32",
                "num_streams": "i32",
                "n_down": "i32",
                "down_scale": "fp32",
            },
            constexprs={
                "use_silu": True,
                "has_down_bias": True,
                "has_inj": has_inj,
                "has_inj_bias": has_inj,
                "r_fits": r_fits,
                "block_g": 4,
                "split_k": tc_plan.split_k,
                "block_n": tc_plan.reduce_block_n,
            },
        )
        compile_and_assert_zero_spills(src_red, target, {"num_warps": tc_plan.reduce_num_warps})

    # 5. hc_up_mix_packed_tc_kernel (both BF16 and scaled FP16)
    up_block_ms = (16,) if smoke else ((16, 32) if is_hip else (16,))
    tc_variants = ((ptr, False),) if smoke else ((ptr, False), ("*fp16", True))
    for tc_ptr, has_h_scale in tc_variants:
        for bm_tc in up_block_ms:
            src_up_tc = ASTSource(
                fn=hc_up_mix_packed_tc_kernel,
                signature={
                    "h_act_ptr": tc_ptr,
                    "h_scale_ptr": "*fp32" if has_h_scale else tc_ptr,
                    "w_up_ptr": tc_ptr,
                    "x_ptr": tc_ptr,
                    "up_bias_ptr": tc_ptr,
                    "out_ptr": tc_ptr,
                    "total_rows": "i32",
                    "rank": "i32",
                    "hidden_dim": "i32",
                    "sx_row": "i32",
                    "sw_up_row": "i32",
                },
                constexprs={
                    "num_streams": 4,
                    "block_g": 4,
                    "has_h_scale": has_h_scale,
                    "has_up_bias": True,
                    "r_fits": r_fits,
                    "block_m": bm_tc,
                    "block_h": tc_plan.up_block_h,
                    "block_r": br_tc,
                },
            )
            compile_and_assert_zero_spills(
                src_up_tc,
                target,
                {"num_warps": up_tc_warps, "num_stages": tc_plan.up_num_stages},
            )


@pytest.mark.parametrize(
    ("has_inj", "r_fits"),
    [
        pytest.param(True, True, id="with-inj-r256"),
        pytest.param(False, False, id="no-inj-r512"),
    ],
)
@pytest.mark.parametrize("target", _PRIMARY_COMPILE_TARGETS, ids=lambda t: f"{t.backend}-{t.arch}")
def test_hc_prepare_kernels_compile_zero_spills(
    target: GPUTarget,
    has_inj: bool,
    r_fits: bool,
) -> None:
    _assert_hc_prepare_kernels_compile_zero_spills(target, has_inj=has_inj, r_fits=r_fits)


@pytest.mark.parametrize(
    "target", _SECONDARY_COMPILE_TARGETS, ids=lambda t: f"{t.backend}-{t.arch}"
)
def test_hc_prepare_kernels_secondary_targets_smoke_compile_zero_spills(target: GPUTarget) -> None:
    """Smoke-check identical-ISA secondary targets across all 5 hc_prepare kernel families."""
    _assert_hc_prepare_kernels_compile_zero_spills(target, has_inj=True, r_fits=True, smoke=True)


@pytest.mark.parametrize(
    ("target", "hidden_dim", "rank", "inject_mode"),
    arch_covering_params(
        [(2048, 256, 1), (2560, 256, 2), (2048, 512, 0)],
        primary=cuda_target(120),
        split=(cuda_target(89), cuda_target(80)),
        both=(0, 1, 2),
        canaries=[
            (cuda_target(86), (2560, 256, 2)),
            (cuda_target(121), (2560, 256, 2)),
        ],
        id_fn=lambda t, c: f"cuda-{t.arch}-h{c[0]}-r{c[1]}-inj{c[2]}",
    ),
)
def test_hc_prepare_int8_m1_nvidia_kernels_compile_zero_spills_and_pdl(
    target: GPUTarget,
    hidden_dim: int,
    rank: int,
    inject_mode: int,
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    plan = nv_backend.BACKEND.plan_int8_m1(
        accel,
        HcPrepareInputs(
            num_streams=4,
            hidden_dim=hidden_dim,
            rank=rank,
            n_down=rank + (4 if inject_mode != 0 else 0),
            total_rows=1,
        ),
    )
    spec: Any = plan.spec
    assert spec is not None
    expect_pdl = accel.supports_pdl

    src_down = ASTSource(
        fn=hc_down_int8_m1_nvidia_kernel,
        signature={
            "x_ptr": "*bf16",
            "wq_u32_ptr": "*u32",
            "ws_ptr": "*fp32",
            "act_scale_ptr": "*fp32",
            "winj_dense_ptr": "*bf16",
            "winj_q_u32_ptr": "*u32",
            "winj_s_ptr": "*fp32",
            "partials_ptr": "*fp32",
            "flat_dim": "i32",
            "rank": "i32",
            "n_down": "i32",
            "sw_inj_row": "i32",
            "active_split_k": "i32",
        },
        constexprs={
            "inject_mode": inject_mode,
            "has_static_scale": False,
            "group_size": 64,
            "inv_sqrt_g": 0.125,
            "block_n": spec.down_block_n,
            "block_k": spec.down_block_k,
            "one_shot": spec.down_one_shot,
        },
    )
    ptx_down = compile_and_assert_zero_spills(
        src_down, target, {"num_warps": spec.down_num_warps, "num_stages": 2}
    ).asm["ptx"]
    assert "0f4b400000" in ptx_down.lower()
    assert "prmt.b32" in ptx_down
    assert "cvt.rni" not in ptx_down

    src_red = ASTSource(
        fn=hc_reduce_rot_quant_kernel,
        signature={
            "partials_ptr": "*fp32",
            "down_bias_ptr": "*bf16",
            "inj_bias_ptr": "*bf16",
            "up_act_scale_ptr": "*fp32",
            "hq_ptr": "*i8",
            "hs_ptr": "*fp32",
            "inj_out_ptr": "*bf16",
            "total_rows": "i32",
            "rank": "i32",
            "num_streams": "i32",
            "n_down": "i32",
            "active_split_k": "i32",
            "down_scale": "fp32",
        },
        constexprs={
            "use_silu": True,
            "has_down_bias": True,
            "has_inj": inject_mode != 0,
            "has_inj_bias": inject_mode != 0,
            "has_static_scale": False,
            "split_k": spec.reduce_split_k,
            "group_size": 64,
            "inv_sqrt_g": 0.125,
            "block_r": spec.reduce_block_r,
            "block_g": 4,
            "accelerator_backend": "cuda",
            "use_pdl": spec.use_pdl,
        },
    )
    comp_red = compile_and_assert_zero_spills(
        src_red, target, {"num_warps": spec.reduce_num_warps, "num_stages": 2}
    )
    assert ("griddepcontrol" in comp_red.asm["ptx"]) is expect_pdl

    src_up = ASTSource(
        fn=hc_up_mix_int8_m1_nvidia_kernel,
        signature={
            "hq_u32_ptr": "*u32",
            "hs_ptr": "*fp32",
            "wq_u32_ptr": "*u32",
            "ws_ptr": "*fp32",
            "ub_ptr": "*bf16",
            "x_ptr": "*bf16",
            "out_ptr": "*bf16",
            "rank_u32": "i32",
            "hidden_dim": "i32",
        },
        constexprs={
            "num_streams": 4,
            "block_g": 4,
            "has_ub": True,
            "use_pdl": spec.use_pdl,
            "r_fits": (rank // 4) <= spec.up_block_r_u32,
            "block_h": spec.up_block_h,
            "block_r_u32": spec.up_block_r_u32,
        },
    )
    comp_up = compile_and_assert_zero_spills(
        src_up, target, {"num_warps": spec.up_num_warps, "num_stages": 2}
    )
    assert ("griddepcontrol" in comp_up.asm["ptx"]) is expect_pdl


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
        primary=hip_target("gfx1201"),
        canaries=[(hip_target("gfx1200"), (4, 2560, 256, 2, 64))],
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
    plan = amd_backend.BACKEND.plan_int8_m1(
        accel,
        HcPrepareInputs(
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            rank=rank,
            n_down=rank + (num_streams if inject_mode != 0 else 0),
            total_rows=1,
        ),
    )
    spec: Any = plan.spec
    assert spec is not None
    hip_opts = rocm_lds_only_fence_options()
    block_g = 1 << (num_streams - 1).bit_length() if num_streams > 1 else 1
    inv_sqrt_g = group_size**-0.5

    src_down = ASTSource(
        fn=hc_down_int8_m1_amd_kernel,
        signature={
            "x_ptr": "*bf16",
            "wq_i64_ptr": "*i64",
            "ws_ptr": "*fp32",
            "act_scale_ptr": "*fp32",
            "winj_dense_ptr": "*bf16",
            "winj_q_i64_ptr": "*i64",
            "winj_s_ptr": "*fp32",
            "h_act_ptr": "*fp32",
            "down_bias_ptr": "*bf16",
            "inj_bias_ptr": "*bf16",
            "inj_out_ptr": "*bf16",
            "flat_dim": "i32",
            "rank": "i32",
            "n_down": "i32",
            "sw_inj_row": "i32",
            "down_scale": "fp32",
        },
        constexprs={
            "inject_mode": inject_mode,
            "has_static_scale": False,
            "use_silu": True,
            "has_down_bias": True,
            "has_inj_bias": inject_mode != 0,
            "group_size": group_size,
            "inv_sqrt_g": inv_sqrt_g,
            "block_n": spec.down_block_n,
            "block_k": spec.down_block_k,
        },
    )
    asm_down = compile_and_assert_zero_spills(
        src_down,
        target,
        {"num_warps": spec.down_num_warps, "num_stages": 1, **hip_opts},
        check_lds_only_fences=True,
    ).asm["amdgcn"]
    assert "v_dot4_i32_i8" in asm_down
    assert "global_load_b64" in asm_down
    assert "0x4b400000" in asm_down.lower()
    assert "v_perm_b32" in asm_down
    assert "v_rndne_f32" not in asm_down

    src_up = ASTSource(
        fn=hc_up_mix_int8_m1_amd_kernel,
        signature={
            "h_act_ptr": "*fp32",
            "up_act_scale_ptr": "*fp32",
            "wq_i64_ptr": "*i64",
            "ws_ptr": "*fp32",
            "ub_ptr": "*bf16",
            "x_ptr": "*bf16",
            "out_ptr": "*bf16",
            "rank": "i32",
            "hidden_dim": "i32",
        },
        constexprs={
            "num_streams": num_streams,
            "block_g": block_g,
            "has_ub": True,
            "has_static_scale": False,
            "group_size": group_size,
            "inv_sqrt_g": inv_sqrt_g,
            "block_r": spec.up_block_r_u32 * 4,
            "block_h": spec.up_block_h,
        },
    )
    asm_up = compile_and_assert_zero_spills(
        src_up,
        target,
        {"num_warps": spec.up_num_warps, "num_stages": 1, **hip_opts},
        check_lds_only_fences=True,
    ).asm["amdgcn"]
    assert "v_dot4_i32_i8" in asm_up
    assert "global_load_b64" in asm_up


def _assert_hc_prepare_int8_tc_kernels_compile_zero_spills(
    target: GPUTarget,
    *,
    total_rows: int,
    hidden_dim: int,
) -> None:
    accel = AcceleratorTarget.from_compiler_target(target)
    plan = _backend_for(accel).plan_int8_tc(
        accel,
        HcPrepareInputs(
            num_streams=4,
            hidden_dim=hidden_dim,
            rank=256,
            n_down=260,
            total_rows=total_rows,
        ),
        num_sms=_reference_sm_count(accel),
    )

    hip_opts = rocm_lds_only_fence_options() if accel.is_amd_hip else {}
    streams_block_h = 2048 if (total_rows == 16 and hidden_dim <= 2048) else 4096
    streams_warps = 8 if streams_block_h <= 2048 else 16
    src_streams = ASTSource(
        fn=hc_prep_int8_streams_kernel,
        signature={
            "x_ptr": "*bf16",
            "res_ptr": "*bf16",
            "res_scale_ptr": "*bf16",
            "aux_ptr": "*bf16",
            "aux_gate_ptr": "*bf16",
            "nw_ptr": "*bf16",
            "act_scale_ptr": "*fp32",
            "y_norm_ptr": "*bf16",
            "xq_ptr": "*i8",
            "xs_ptr": "*fp32",
            "total_rows": "i32",
            "num_streams": "i32",
            "hidden_dim": "i32",
            "sx_row": "i32",
            "sr_row": "i32",
            "srs_row": "i32",
            "saux_row": "i32",
            "sag_row": "i32",
            "snw_group": "i32",
            "snw_d": "i32",
            "eps": "fp32",
            "weight_offset": "fp32",
        },
        constexprs={
            "block_h": streams_block_h,
            "group_size": 64,
            "inv_sqrt_g": 0.125,
            "has_residual": True,
            "has_residual_scale": True,
            "res_scale_hc_sigmoid": True,
            "has_residual_aux": True,
            "has_residual_aux_gate": True,
            "has_norm": True,
            "has_norm_weight": True,
            "is_grouped_norm_weight": True,
            "has_norm_weight_offset": True,
            "write_y_norm": True,
            "has_static_scale": False,
            "accelerator_backend": accel.backend,
            "use_warp32": True,
            "use_pdl": plan.use_pdl,
        },
    )
    compile_and_assert_zero_spills(
        src_streams,
        target,
        {"num_warps": streams_warps, **hip_opts},
        check_lds_only_fences=accel.is_amd_hip,
    )

    flat_dim = 4 * hidden_dim
    k_per_split = (
        ((flat_dim + plan.split_k - 1) // plan.split_k + plan.down_block_k - 1)
        // plan.down_block_k
        * plan.down_block_k
    )
    assert k_per_split <= hidden_dim
    assert hidden_dim % k_per_split == 0
    down_one_shot = k_per_split == plan.down_block_k
    src_down = ASTSource(
        fn=hc_down_int8_tc_kernel,
        signature={
            "xq_ptr": "*i8",
            "xs_ptr": "*fp32",
            "wq_ptr": "*i8",
            "ws_ptr": "*fp32",
            "x_hp_ptr": "*bf16",
            "winj_dense_ptr": "*bf16",
            "winj_q_ptr": "*i8",
            "winj_s_ptr": "*fp32",
            "partials_ptr": "*fp32",
            "total_rows": "i32",
            "rank": "i32",
            "flat_dim": "i32",
            "n_down": "i32",
            "sx_hp_row": "i32",
            "sw_inj_row": "i32",
        },
        constexprs={
            "inject_mode": 1,
            "split_k": plan.split_k,
            "block_m": plan.block_m,
            "block_n": plan.down_block_n,
            "block_k": plan.down_block_k,
            "use_pdl": plan.use_pdl,
            "num_streams": 4,
            "hidden_dim": hidden_dim,
            "one_shot": down_one_shot,
        },
    )
    compile_and_assert_zero_spills(
        src_down,
        target,
        {"num_warps": plan.down_num_warps, "num_stages": plan.down_num_stages, **hip_opts},
        check_lds_only_fences=accel.is_amd_hip,
    )

    src_red = ASTSource(
        fn=hc_reduce_rot_quant_kernel,
        signature={
            "partials_ptr": "*fp32",
            "down_bias_ptr": "*bf16",
            "inj_bias_ptr": "*bf16",
            "up_act_scale_ptr": "*fp32",
            "hq_ptr": "*i8",
            "hs_ptr": "*fp32",
            "inj_out_ptr": "*bf16",
            "total_rows": "i32",
            "rank": "i32",
            "num_streams": "i32",
            "n_down": "i32",
            "active_split_k": "i32",
            "down_scale": "fp32",
        },
        constexprs={
            "use_silu": True,
            "has_down_bias": True,
            "has_inj": True,
            "has_inj_bias": True,
            "has_static_scale": False,
            "split_k": triton.next_power_of_2(plan.split_k),
            "group_size": 64,
            "inv_sqrt_g": 0.125,
            "block_r": plan.reduce_block_n,
            "block_g": 4,
            "accelerator_backend": accel.backend,
            "use_pdl": plan.use_pdl,
        },
    )
    compile_and_assert_zero_spills(
        src_red,
        target,
        {"num_warps": plan.reduce_num_warps, "num_stages": plan.reduce_num_stages, **hip_opts},
        check_lds_only_fences=accel.is_amd_hip,
    )

    src_up = ASTSource(
        fn=hc_up_mix_int8_tc_kernel,
        signature={
            "hq_ptr": "*i8",
            "hs_ptr": "*fp32",
            "wq_ptr": "*i8",
            "ws_ptr": "*fp32",
            "x_ptr": "*bf16",
            "up_bias_ptr": "*bf16",
            "out_ptr": "*bf16",
            "total_rows": "i32",
            "rank": "i32",
            "hidden_dim": "i32",
            "sx_row": "i32",
        },
        constexprs={
            "num_streams": 4,
            "block_g": 4,
            "has_up_bias": True,
            "r_fits": plan.up_block_r >= 256,
            "block_m": plan.block_m,
            "block_h": plan.up_block_h,
            "block_r": plan.up_block_r,
            "use_pdl": plan.use_pdl,
        },
    )
    compile_and_assert_zero_spills(
        src_up,
        target,
        {"num_warps": plan.up_num_warps, "num_stages": plan.up_num_stages, **hip_opts},
        check_lds_only_fences=accel.is_amd_hip,
    )


@pytest.mark.parametrize(
    ("total_rows", "hidden_dim"),
    _HC_INT8_TC_SHAPES,
    ids=[f"m{rows}-h{dim}" for rows, dim in _HC_INT8_TC_SHAPES],
)
@pytest.mark.parametrize("target", _PRIMARY_COMPILE_TARGETS, ids=lambda t: f"{t.backend}-{t.arch}")
def test_hc_prepare_int8_tc_kernels_compile_zero_spills(
    target: GPUTarget,
    total_rows: int,
    hidden_dim: int,
) -> None:
    _assert_hc_prepare_int8_tc_kernels_compile_zero_spills(
        target, total_rows=total_rows, hidden_dim=hidden_dim
    )


@pytest.mark.parametrize(
    "target", _SECONDARY_COMPILE_TARGETS, ids=lambda t: f"{t.backend}-{t.arch}"
)
def test_hc_prepare_int8_tc_kernels_secondary_targets_smoke_compile_zero_spills(
    target: GPUTarget,
) -> None:
    """Verify Split-K alignment on all 5 shapes and smoke-compile all 4 TC kernels."""
    accel = AcceleratorTarget.from_compiler_target(target)
    num_sms = _reference_sm_count(accel)
    for total_rows, hidden_dim in _HC_INT8_TC_SHAPES:
        plan = _backend_for(accel).plan_int8_tc(
            accel,
            HcPrepareInputs(
                num_streams=4,
                hidden_dim=hidden_dim,
                rank=256,
                n_down=260,
                total_rows=total_rows,
            ),
            num_sms=num_sms,
        )
        flat_dim = 4 * hidden_dim
        k_per_split = (
            ((flat_dim + plan.split_k - 1) // plan.split_k + plan.down_block_k - 1)
            // plan.down_block_k
            * plan.down_block_k
        )
        assert k_per_split <= hidden_dim
        assert hidden_dim % k_per_split == 0
    _assert_hc_prepare_int8_tc_kernels_compile_zero_spills(target, total_rows=32, hidden_dim=2560)
