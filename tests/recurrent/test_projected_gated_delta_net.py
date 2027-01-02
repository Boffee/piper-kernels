"""Contract, parity, windowing, compile, and CUDA-graph tests for ``projected_gated_delta_net``."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from _accelerators import forbid_device_probes, trellis_encoder_available
from _oracles import apply_grouped_norm_reference
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn import functional as F  # noqa: N812

from piper_kernels.ops import (
    Norm,
    gated_delta_net,
    linear,
    linear_projections,
    prepare_input,
    projected_gated_delta_net,
    unfused_linear_inputs,
)
from piper_kernels.ops._recurrent.reference import gated_delta_net_reference
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight
from piper_kernels.weights.trellis import TrellisLayout


def _gpu(fn: Any) -> Any:
    return pytest.mark.gpu(
        pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")(fn)
    )


def _to_trellis(
    weight: torch.Tensor, *, group_size: int = 64, seed: int = 0
) -> ConvRotTrellisTensor:
    if trellis_encoder_available():
        return ConvRotTrellisTensor.from_hp(
            weight, block_size=64, group_size=group_size, code_bits=4.0
        )
    out_features, in_features = weight.shape
    blocks_per_row = in_features // 64
    bpb = TrellisLayout.from_code_bits(64, 4.0).bytes_per_block
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bitstreams = torch.randint(
        0, 256, (out_features * blocks_per_row * bpb,), dtype=torch.uint8, generator=gen
    ).to(weight.device)
    block_scales = torch.randint(
        1, 200, (out_features, blocks_per_row), dtype=torch.uint8, generator=gen
    ).to(weight.device)
    target_std = max(float(weight.float().std().item()), 1e-3)
    scale = (
        (torch.rand((out_features, 1), dtype=torch.float32, generator=gen) * 0.04 + 0.01)
        * target_std
    ).to(weight.device)
    row_offsets = torch.arange(out_features + 1, dtype=torch.int32, device=weight.device) * bpb
    return ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        block_size=64,
        group_size=group_size,
        logical_dtype=weight.dtype,
    )


def _quantize_weight(
    w: torch.Tensor, kind: str, *, group_size: int = 64, seed: int = 0
) -> torch.Tensor:
    if kind == "dense":
        return w
    if kind == "int8":
        return ConvRotInt8Tensor.from_hp(w, group_size=group_size)
    if kind == "trellis":
        return _to_trellis(w, group_size=group_size, seed=seed)
    raise ValueError(f"Unknown weight kind: {kind}")


def _make_gdn_fixture(  # noqa: PLR0913 - test fixture builder
    batch: int = 1,
    seq_len: int = 160,
    hidden: int = 128,
    *,
    h_k: int = 2,
    d_k: int = 64,
    h_v: int | None = None,
    d_v: int | None = None,
    n_h: int = 1,
    out_features: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
    weight_kind: str = "dense",
    with_z: bool = True,
    with_a: bool = True,
    with_bias: bool = False,
    with_conv: bool = True,
    conv_k: int = 4,
    with_input_norm: bool = True,
    with_out_norm: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    hv = h_k if h_v is None else h_v
    dv = d_k if d_v is None else d_v
    out_f = hidden if out_features is None else out_features
    q_dim = h_k * d_k
    k_dim = h_k * n_h * d_k
    v_dim = hv * n_h * dv
    qkv_dim = q_dim + k_dim + v_dim
    out_v_dim = hv * dv

    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_scale = 0.25 / math.sqrt(hidden)
    o_scale = 0.25 / math.sqrt(out_v_dim)

    def _randn(*shape: int, scale: float = 1.0, dt: torch.dtype = dtype) -> torch.Tensor:
        return (torch.randn(*shape, generator=gen) * scale).to(device=device, dtype=dt)

    x = _randn(batch, seq_len, hidden, scale=0.4)
    qkv_raw = _randn(qkv_dim, hidden, scale=w_scale)
    b_raw = _randn(n_h * hv, hidden, scale=w_scale)
    o_raw = _randn(out_f, out_v_dim, scale=o_scale)
    z_raw = _randn(out_v_dim, hidden, scale=w_scale) if with_z else None
    a_raw = _randn(hv, hidden, scale=w_scale) if with_a else None

    if weight_kind == "mixed":
        qkv_w = _quantize_weight(qkv_raw, "int8", seed=seed + 1)
        z_w = None if z_raw is None else _quantize_weight(z_raw, "int8", seed=seed + 2)
        a_w = a_raw
        b_w = b_raw
        o_w = _quantize_weight(o_raw, "int8", seed=seed + 3)
    else:
        qkv_w = _quantize_weight(qkv_raw, weight_kind, seed=seed + 1)
        z_w = None if z_raw is None else _quantize_weight(z_raw, weight_kind, seed=seed + 2)
        a_w = None if a_raw is None else _quantize_weight(a_raw, weight_kind, seed=seed + 3)
        b_w = _quantize_weight(b_raw, weight_kind, seed=seed + 4)
        o_w = _quantize_weight(o_raw, weight_kind, seed=seed + 5)

    qkv_b = _randn(qkv_dim, scale=0.05) if with_bias else None
    z_b = _randn(out_v_dim, scale=0.05) if (with_bias and with_z) else None
    a_b = _randn(hv, scale=0.05) if (with_bias and with_a) else None
    b_b = _randn(n_h * hv, scale=0.05) if with_bias else None
    o_b = _randn(out_f, scale=0.05) if with_bias else None

    in_norm_w = (torch.ones(hidden) + _randn(hidden, scale=0.05, dt=torch.float32).cpu()).to(
        device=device, dtype=dtype
    )
    input_norm = Norm.rms(in_norm_w, eps=1e-6) if with_input_norm else None

    out_norm_w = (torch.ones(dv) + _randn(dv, scale=0.05, dt=torch.float32).cpu()).to(
        device=device, dtype=dtype
    )
    out_norm = Norm.rms(out_norm_w, eps=1e-6) if with_out_norm else None

    conv_w = _randn(qkv_dim, conv_k, scale=0.15) if with_conv else None
    conv_b = _randn(qkv_dim, scale=0.05) if (with_conv and with_bias) else None
    a_log = (
        (torch.randn(hv, generator=gen) * 0.4 - 1.5).to(device=device, dtype=torch.float32)
        if with_a
        else None
    )
    dt_bias = (
        (torch.randn(hv, generator=gen) * 0.2).to(device=device, dtype=torch.float32)
        if with_a
        else None
    )

    return {
        "input": x,
        "qkv_weight": qkv_w,
        "b_weight": b_w,
        "o_weight": o_w,
        "num_k_heads": h_k,
        "head_k_dim": d_k,
        "num_v_heads": hv,
        "head_v_dim": dv,
        "num_steps": n_h,
        "z_weight": z_w,
        "a_weight": a_w,
        "qkv_bias": qkv_b,
        "z_bias": z_b,
        "a_bias": a_b,
        "b_bias": b_b,
        "o_bias": o_b,
        "input_norm": input_norm,
        "conv_weight": conv_w,
        "conv_bias": conv_b,
        "a_log": a_log,
        "dt_bias": dt_bias,
        "out_norm": out_norm,
    }


def _apply_test_residual(proj: torch.Tensor, kw: dict[str, Any]) -> torch.Tensor:
    res = kw.get("residual")
    if res is None:
        return proj
    rg = kw.get("residual_gate")
    rgi = kw.get("residual_gate_indices")
    if rg is None:
        return (res.float() + proj.float()).to(proj.dtype)
    if rgi is not None:
        g_rows = rg[rgi].view(res.shape)
        return (res.float() + proj.float() * g_rows.float()).to(proj.dtype)
    return (res.float() + proj.float() * rg.float()).to(proj.dtype)


def _unchunked_baseline(fx: dict[str, Any], **overrides: Any) -> torch.Tensor:
    kw = {**fx, **overrides}
    src = kw["input"]
    h_k, d_k = kw["num_k_heads"], kw["head_k_dim"]
    h_v = h_k if kw.get("num_v_heads") is None else kw["num_v_heads"]
    d_v = d_k if kw.get("head_v_dim") is None else kw["head_v_dim"]
    n_h = kw.get("num_steps", 1)
    q_dim, k_dim, v_dim = h_k * d_k, h_k * n_h * d_k, h_v * d_v
    is_5d = n_h > 1

    def _spec(w: torch.Tensor, b: torch.Tensor | None) -> Any:
        return w if b is None else (w, b)

    specs = [_spec(kw["qkv_weight"], kw.get("qkv_bias"))]
    if kw.get("z_weight") is not None:
        specs.append(_spec(kw["z_weight"], kw.get("z_bias")))
    if kw.get("a_weight") is not None:
        specs.append(_spec(kw["a_weight"], kw.get("a_bias")))
    specs.append(_spec(kw["b_weight"], kw.get("b_bias")))

    in_mask = kw.get("input_mask")
    in_norm = kw.get("input_norm")
    in_grouped = in_norm is not None and (
        (in_norm._weight is not None and in_norm._weight.ndim == 2)
        or (in_norm._bias is not None and in_norm._bias.ndim == 2)
    )
    if in_mask is not None:
        s = (
            src
            if in_norm is None
            else apply_grouped_norm_reference(src, in_norm, grouped_in_row=in_grouped)
        )
        m = in_mask.unsqueeze(-1) if in_mask.ndim == 2 else in_mask
        s = torch.where(m, s, s.new_zeros(())) if m.dtype is torch.bool else s * m.to(s.dtype)
        projs = iter(linear_projections(s, specs))
    else:
        projs = iter(linear_projections(src, specs, norm=in_norm))

    qkv = next(projs)
    z = next(projs) if kw.get("z_weight") is not None else None
    a = next(projs) if kw.get("a_weight") is not None else None
    b = next(projs)

    batch, seq_len = qkv.shape[0], qkv.shape[1]
    q = qkv[..., :q_dim].view(batch, seq_len, h_k, d_k)
    k = (
        qkv[..., q_dim : q_dim + k_dim].view(batch, seq_len, h_k, n_h, d_k)
        if is_5d
        else qkv[..., q_dim : q_dim + k_dim].view(batch, seq_len, h_k, d_k)
    )
    v = (
        qkv[..., q_dim + k_dim :].view(batch, seq_len, h_v, n_h, d_v)
        if is_5d
        else qkv[..., q_dim + k_dim :].view(batch, seq_len, h_v, d_v)
    )
    beta = b if a is not None else torch.sigmoid(b.float())
    if is_5d:
        beta = beta.view(batch, seq_len, h_v, n_h)

    out_norm = kw.get("out_norm")
    gate_type = kw.get("out_gate_type", "silu")
    gdn_norm = (
        out_norm.gated(
            z.view(batch, seq_len, h_v, d_v),
            gate_type=gate_type,
            norm_before_gate=kw.get("out_norm_before_gate", True),
        )
        if (out_norm is not None and z is not None)
        else out_norm
    )

    y = gated_delta_net(
        q,
        k,
        v,
        a,
        beta,
        a_log=kw.get("a_log"),
        dt_bias=kw.get("dt_bias"),
        decay_lower_bound=kw.get("decay_lower_bound"),
        allow_neg_eigval=kw.get("allow_neg_eigval", False),
        scale=kw.get("scale"),
        use_qk_l2norm=kw.get("use_qk_l2norm", True),
        l2norm_eps=kw.get("l2norm_eps"),
        norm=gdn_norm,
        state=kw.get("state"),
        state_indices=kw.get("state_indices"),
        pending_key=kw.get("pending_key"),
        pending_value=kw.get("pending_value"),
        pending_g=kw.get("pending_g"),
        pending_beta=kw.get("pending_beta"),
        pending_len=kw.get("pending_len"),
        commit=kw.get("commit", True),
        conv_weight=kw.get("conv_weight"),
        conv_bias=kw.get("conv_bias"),
        conv_state=kw.get("conv_state"),
        conv_state_pos=kw.get("conv_state_pos"),
        conv_dilation=kw.get("conv_dilation", 1),
        conv_activation=kw.get("conv_activation", "silu"),
        update_pending=kw.get("update_pending", False),
    )
    merged = y.reshape(batch, seq_len, v_dim)
    if out_norm is None and z is not None:
        (proj,) = linear_projections(
            merged,
            [_spec(kw["o_weight"], kw.get("o_bias"))],
            input_gate=z,
            input_gate_type=gate_type,
        )
    else:
        proj = linear(merged, kw["o_weight"], kw.get("o_bias"))
    return _apply_test_residual(proj, kw)


def _dequant_fp32(w: torch.Tensor) -> torch.Tensor:
    return (w.dequantize() if isinstance(w, QuantizedWeight) else w).float()


def _fp32_reference(fx: dict[str, Any], **overrides: Any) -> torch.Tensor:
    kw = {**fx, **overrides}
    x = kw["input"].float()
    if kw.get("input_norm") is not None:
        x = apply_grouped_norm_reference(x, kw["input_norm"]).float()
    if kw.get("input_mask") is not None:
        m = kw["input_mask"]
        m = m.unsqueeze(-1) if m.ndim == 2 else m
        x = torch.where(m, x, x.new_zeros(())) if m.dtype is torch.bool else x * m.float()

    def _lin(t: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
        return F.linear(t, _dequant_fp32(w), None if b is None else b.float())

    qkv = _lin(x, kw["qkv_weight"], kw.get("qkv_bias"))
    z = None if kw.get("z_weight") is None else _lin(x, kw["z_weight"], kw.get("z_bias"))
    a = None if kw.get("a_weight") is None else _lin(x, kw["a_weight"], kw.get("a_bias"))
    b = _lin(x, kw["b_weight"], kw.get("b_bias"))

    h_k, d_k = kw["num_k_heads"], kw["head_k_dim"]
    h_v = h_k if kw.get("num_v_heads") is None else kw["num_v_heads"]
    d_v = d_k if kw.get("head_v_dim") is None else kw["head_v_dim"]
    n_h = kw.get("num_steps", 1)
    batch, seq_len = x.shape[0], x.shape[1]
    q_dim, k_dim = h_k * d_k, h_k * n_h * d_k
    is_5d = n_h > 1
    q = qkv[..., :q_dim].view(batch, seq_len, h_k, d_k)
    k = (
        qkv[..., q_dim : q_dim + k_dim].view(batch, seq_len, h_k, n_h, d_k)
        if is_5d
        else qkv[..., q_dim : q_dim + k_dim].view(batch, seq_len, h_k, d_k)
    )
    v = (
        qkv[..., q_dim + k_dim :].view(batch, seq_len, h_v, n_h, d_v)
        if is_5d
        else qkv[..., q_dim + k_dim :].view(batch, seq_len, h_v, d_v)
    )
    beta = b if a is not None else torch.sigmoid(b)
    if is_5d:
        beta = beta.view(batch, seq_len, h_v, n_h)

    out_norm = kw.get("out_norm")
    gate_type = kw.get("out_gate_type", "silu")
    norm_before_gate = kw.get("out_norm_before_gate", True)
    gdn_norm = (
        out_norm.gated(
            z.view(batch, seq_len, h_v, d_v),
            gate_type=gate_type,
            norm_before_gate=norm_before_gate,
        )
        if (out_norm is not None and z is not None)
        else out_norm
    )
    cw = kw.get("conv_weight")
    cb = kw.get("conv_bias")
    y = gated_delta_net_reference(
        q,
        k,
        v,
        a,
        beta,
        a_log=kw.get("a_log"),
        dt_bias=kw.get("dt_bias"),
        decay_lower_bound=kw.get("decay_lower_bound"),
        allow_neg_eigval=kw.get("allow_neg_eigval", False),
        scale=kw.get("scale"),
        use_qk_l2norm=kw.get("use_qk_l2norm", True),
        l2norm_eps=1e-6 if kw.get("l2norm_eps") is None else kw["l2norm_eps"],
        norm=gdn_norm,
        state=kw.get("state"),
        state_indices=kw.get("state_indices"),
        commit=kw.get("commit", True),
        conv_weight=None if cw is None else cw.float(),
        conv_bias=None if cb is None else cb.float(),
        conv_state=kw.get("conv_state"),
        conv_state_pos=kw.get("conv_state_pos"),
        conv_dilation=kw.get("conv_dilation", 1),
        conv_activation=kw.get("conv_activation", "silu"),
    )
    merged = y.reshape(batch, seq_len, h_v * d_v)
    if out_norm is None and z is not None:
        g = F.silu(z) if gate_type == "silu" else torch.sigmoid(z)
        merged = merged * g
    proj = _lin(merged, kw["o_weight"], kw.get("o_bias"))
    res = kw.get("residual")
    if res is not None:
        proj = proj + res.float()
    return proj.to(kw["input"].dtype)


# ---------------------------------------------------------------------------
# 1. Core parity across weight formats, dtypes, and tight workspace_bytes
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.parametrize("weight_kind", ["dense", "int8", "mixed", "trellis"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_projected_gdn_windowed_parity_weight_formats_and_dtypes(
    weight_kind: str, dtype: torch.dtype
) -> None:
    if weight_kind == "trellis" and dtype is torch.float32:
        pytest.skip("Trellis weights target FP16/BF16")
    with torch.inference_mode():
        fx = _make_gdn_fixture(
            batch=2,
            seq_len=147,
            hidden=128,
            h_k=2,
            d_k=64,
            h_v=4,
            d_v=64,
            dtype=dtype,
            weight_kind=weight_kind,
            with_bias=True,
            seed=11,
        )
        ref = _unchunked_baseline(fx)
        with capture_triton_launches() as launches:
            out = projected_gated_delta_net(**fx, workspace_bytes=1)
        # Tight workspace_bytes=1 forces 3 windows (64, 64, 19): 2 chunked WY + 1 recurrent tail.
        chunk_launches = [k for k in launches if "gdn_chunk_output_kernel" in k]
        rec_launches = [k for k in launches if "gdn_recurrent_kernel" in k]
        assert len(chunk_launches) == 2
        assert len(rec_launches) == 1

        atol = 5e-3 if dtype is torch.bfloat16 else (2e-3 if dtype is torch.float16 else 1e-4)
        rtol = 1e-2 if dtype is torch.bfloat16 else (5e-3 if dtype is torch.float16 else 1e-4)
        torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)

        if weight_kind == "dense" and dtype is torch.float32:
            fp32_ref = _fp32_reference(fx)
            torch.testing.assert_close(out, fp32_ref, atol=2e-4, rtol=2e-4)


@_gpu
def test_projected_gdn_windowed_strictly_reduces_peak_vram() -> None:
    with torch.inference_mode():
        fx = _make_gdn_fixture(
            batch=1,
            seq_len=4096,
            hidden=512,
            h_k=8,
            d_k=128,
            h_v=8,
            d_v=128,
            dtype=torch.bfloat16,
            weight_kind="int8",
            seed=21,
        )
        # Warmup Triton JIT compilation before measuring allocations.
        ref = _unchunked_baseline(fx)
        out = projected_gated_delta_net(**fx, workspace_bytes=32 * 1024 * 1024)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
        del ref, out

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        y_unchunked = _unchunked_baseline(fx)
        torch.cuda.synchronize()
        peak_unchunked = torch.cuda.max_memory_allocated() - base
        del y_unchunked

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        y_windowed = projected_gated_delta_net(**fx, workspace_bytes=32 * 1024 * 1024)
        torch.cuda.synchronize()
        peak_windowed = torch.cuda.max_memory_allocated() - base
        del y_windowed

        assert peak_windowed < peak_unchunked * 0.35, (
            f"Expected windowed peak ({peak_windowed / 1024**2:.1f} MiB) to be well below "
            f"unchunked ({peak_unchunked / 1024**2:.1f} MiB)"
        )


@_gpu
def test_projected_gdn_mixed_convrot_group_sizes() -> None:
    with torch.inference_mode():
        fx = _make_gdn_fixture(
            batch=2, seq_len=135, hidden=128, h_k=2, d_k=64, weight_kind="dense", seed=23
        )
        fx["qkv_weight"] = ConvRotInt8Tensor.from_hp(fx["qkv_weight"], group_size=64)
        fx["z_weight"] = ConvRotInt8Tensor.from_hp(fx["z_weight"], group_size=16)
        fx["o_weight"] = ConvRotInt8Tensor.from_hp(fx["o_weight"], group_size=64)
        ref = _unchunked_baseline(fx)
        out = projected_gated_delta_net(**fx, workspace_bytes=1)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@_gpu
def test_projected_gdn_static_act_scale_and_mixed_scales() -> None:
    with torch.inference_mode():
        fx = _make_gdn_fixture(
            batch=2, seq_len=135, hidden=128, h_k=2, d_k=64, weight_kind="dense", seed=25
        )
        s_qkv = torch.tensor(0.03, device="cuda", dtype=torch.float32)
        s_z = torch.tensor(0.05, device="cuda", dtype=torch.float32)
        s_o = torch.tensor(0.04, device="cuda", dtype=torch.float32)
        fx["qkv_weight"] = ConvRotInt8Tensor.from_hp(
            fx["qkv_weight"], group_size=64, act_per_tensor_scale=s_qkv
        )
        fx["z_weight"] = ConvRotInt8Tensor.from_hp(
            fx["z_weight"], group_size=64, act_per_tensor_scale=s_z
        )
        fx["o_weight"] = ConvRotInt8Tensor.from_hp(
            fx["o_weight"], group_size=64, act_per_tensor_scale=s_o
        )
        ref = _unchunked_baseline(fx)
        out = projected_gated_delta_net(**fx, workspace_bytes=1)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@_gpu
def test_projected_gdn_fast_path_kernel_launches() -> None:
    with torch.inference_mode():
        # 1. input_norm + ConvRot INT8 qkv/z/o + residual -> fused norm+ConvRot & residual GEMM.
        fx = _make_gdn_fixture(
            batch=1,
            seq_len=135,
            hidden=128,
            h_k=2,
            d_k=64,
            h_v=4,
            d_v=64,
            weight_kind="mixed",
            seed=27,
        )
        res = torch.randn_like(fx["input"]) * 0.2
        with capture_triton_launches() as launches:
            out = projected_gated_delta_net(**fx, residual=res, workspace_bytes=1)
        ref = _unchunked_baseline(fx, residual=res)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
        assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in k for k in launches)
        assert any("residual_gemm" in k for k in launches)

        # 2. pure z-gate (out_norm=None, z_weight set) with ConvRot INT8 o_weight fuses z-gate.
        fx_pure = {**fx, "input_norm": None, "out_norm": None}
        with capture_triton_launches() as pure_launches:
            out_pure = projected_gated_delta_net(**fx_pure, workspace_bytes=1)
        ref_pure = _unchunked_baseline(fx_pure)
        torch.testing.assert_close(out_pure, ref_pure, atol=1e-2, rtol=1e-2)
        assert any("convrot_int8_norm_rotate_quantize_rows_kernel" in k for k in pure_launches)


# ---------------------------------------------------------------------------
# 2. Variants: ungated, pure-z gate, plain DeltaNet, DeltaProduct, GQA, d_k>128
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.parametrize(
    ("with_z", "with_a", "with_out_norm", "gate_type", "norm_before_gate", "allow_neg"),
    [
        (False, True, True, "silu", True, False),
        (False, True, False, "silu", True, False),
        (True, True, False, "silu", True, False),
        (True, True, False, "sigmoid", True, False),
        (True, True, True, "sigmoid", False, True),
        (True, False, True, "silu", True, False),
        (False, False, False, "silu", True, True),
    ],
)
def test_projected_gdn_gating_and_deltanet_variants(
    with_z: bool,
    with_a: bool,
    with_out_norm: bool,
    gate_type: str,
    norm_before_gate: bool,
    allow_neg: bool,
) -> None:
    with torch.inference_mode():
        fx = _make_gdn_fixture(
            batch=2,
            seq_len=130,
            hidden=128,
            h_k=2,
            d_k=64,
            h_v=4,
            d_v=64,
            weight_kind="mixed",
            with_z=with_z,
            with_a=with_a,
            with_out_norm=with_out_norm,
            seed=31,
        )
        extra: dict[str, Any] = {"allow_neg_eigval": allow_neg}
        if with_z:
            extra["out_gate_type"] = gate_type
            extra["out_norm_before_gate"] = norm_before_gate
        if with_a:
            extra["decay_lower_bound"] = -1.5
        ref = _unchunked_baseline(fx, **extra)
        out = projected_gated_delta_net(**fx, **extra, workspace_bytes=1)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@_gpu
def test_projected_gdn_external_gated_out_norm_and_2d_out_norm_weight() -> None:
    with torch.inference_mode():
        fx = _make_gdn_fixture(
            batch=2,
            seq_len=132,
            hidden=128,
            h_k=2,
            d_k=64,
            h_v=4,
            d_v=128,
            with_z=False,
            with_out_norm=False,
            weight_kind="mixed",
            seed=37,
        )
        ext_z = torch.randn(2, 132, 4, 128, device="cuda", dtype=torch.bfloat16) * 0.3
        w_2d = torch.ones(4, 128, device="cuda", dtype=torch.bfloat16) * 0.9
        out_norm = Norm.rms(w_2d, eps=1e-5, weight_offset=0.1).gated(
            ext_z, gate_type="sigmoid", norm_before_gate=False
        )
        ref = _unchunked_baseline(fx, out_norm=out_norm)
        out = projected_gated_delta_net(**{**fx, "out_norm": out_norm}, workspace_bytes=1)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@_gpu
@pytest.mark.parametrize("batch", [1, 2])
def test_projected_gdn_large_dv_unfused_out_norm_fallback(batch: int) -> None:
    with torch.inference_mode():
        # d_v=256 exceeds out_block_v, exercising GdnWindowSession's unfused out_norm fallback.
        fx = _make_gdn_fixture(
            batch=batch,
            seq_len=135,
            hidden=128,
            h_k=2,
            d_k=64,
            h_v=2,
            d_v=256,
            weight_kind="mixed",
            seed=39 + batch,
        )
        ref = _unchunked_baseline(fx)
        out = projected_gated_delta_net(**fx, workspace_bytes=1)
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@_gpu
def test_projected_gdn_deltaproduct_and_large_dk_and_asymmetric_dims() -> None:
    with torch.inference_mode():
        # Gated DeltaProduct (num_steps=2) + asymmetric d_k != d_v, windowed prefill & decode.
        for seq_len in (1, 133):
            fx = _make_gdn_fixture(
                batch=2,
                seq_len=seq_len,
                hidden=128,
                h_k=2,
                d_k=64,
                h_v=4,
                d_v=32,
                n_h=2,
                weight_kind="mixed",
                seed=41 + seq_len,
            )
            state_ref = torch.randn(2, 4, 64, 32, device="cuda", dtype=torch.float32) * 0.1
            state_got = state_ref.clone()
            ref = _unchunked_baseline(fx, state=state_ref)
            out = projected_gated_delta_net(**fx, state=state_got, workspace_bytes=1)
            torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(state_got, state_ref, atol=1e-2, rtol=1e-2)

        # d_k = 192 (> GDN_CHUNK_MAX_DK=128) routes cleanly through unchunked recurrent path.
        fx_big_dk = _make_gdn_fixture(
            batch=1, seq_len=32, hidden=128, h_k=1, d_k=192, h_v=2, d_v=64, seed=43
        )
        ref_big = _unchunked_baseline(fx_big_dk)
        out_big = projected_gated_delta_net(**fx_big_dk, workspace_bytes=1)
        torch.testing.assert_close(out_big, ref_big, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 3. Input norm variants, input_mask, conv variants, PreparedActivation, unfused
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.parametrize(
    "norm_kind", ["layer", "grouped", "gated", "mod_broadcast", "mod_indexed", "eps0"]
)
def test_projected_gdn_input_norm_variants(norm_kind: str) -> None:
    with torch.inference_mode():
        fx = _make_gdn_fixture(
            batch=2,
            seq_len=130,
            hidden=128,
            h_k=2,
            d_k=64,
            weight_kind="mixed",
            with_input_norm=False,
            seed=51,
        )
        dev, dt = "cuda", torch.bfloat16
        w = torch.ones(128, device=dev, dtype=dt) * 1.1
        b = torch.randn(128, device=dev, dtype=dt) * 0.05
        if norm_kind == "layer":
            in_norm = Norm.layer(w, b, eps=1e-5)
        elif norm_kind == "grouped":
            in_norm = Norm.rms(torch.ones(2, 64, device=dev, dtype=dt) * 1.05, eps=1e-6)
        elif norm_kind == "gated":
            gate = torch.randn(2, 130, 128, device=dev, dtype=dt) * 0.3
            in_norm = Norm.rms(w, eps=1e-6).gated(gate, gate_type="sigmoid")
        elif norm_kind == "mod_broadcast":
            sc = torch.randn(2, 1, 128, device=dev, dtype=dt) * 0.1
            sh = torch.randn(1, 130, 128, device=dev, dtype=dt) * 0.1
            in_norm = Norm.layer(None, None, eps=1e-6).modulated(sc, sh)
        elif norm_kind == "mod_indexed":
            sc = torch.randn(4, 128, device=dev, dtype=dt) * 0.1
            sh = torch.randn(4, 128, device=dev, dtype=dt) * 0.1
            idx = torch.randint(0, 4, (2 * 130,), device=dev, dtype=torch.int32)
            in_norm = Norm.rms(w, eps=1e-6).modulated(sc, sh, indices=idx)
        else:
            in_norm = Norm.rms(w, eps=0.0)

        ref = _unchunked_baseline(fx, input_norm=in_norm)
        out = projected_gated_delta_net(**{**fx, "input_norm": in_norm}, workspace_bytes=1)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@_gpu
@pytest.mark.parametrize("mask_kind", ["bool_2d", "bool_3d_nan", "int64_2d", "float_2d"])
def test_projected_gdn_input_mask_after_layer_norm(mask_kind: str) -> None:
    with torch.inference_mode():
        fx = _make_gdn_fixture(
            batch=2,
            seq_len=140,
            hidden=128,
            h_k=2,
            d_k=64,
            weight_kind="mixed",
            with_input_norm=False,
            seed=61,
        )
        # Non-zero LayerNorm bias ensures mask-after-norm differs from mask-before-norm!
        ln_w = torch.ones(128, device="cuda", dtype=torch.bfloat16)
        ln_b = torch.full((128,), 0.5, device="cuda", dtype=torch.bfloat16)
        in_norm = Norm.layer(ln_w, ln_b, eps=1e-5)

        mask_bool = torch.ones(2, 140, device="cuda", dtype=torch.bool)
        mask_bool[0, 100:] = False
        mask_bool[1, :15] = False
        if mask_kind == "bool_2d":
            mask = mask_bool
        elif mask_kind == "bool_3d_nan":
            mask = mask_bool.unsqueeze(-1)
            fx["input"] = fx["input"].clone()
            fx["input"][0, 100:] = float("nan")
        elif mask_kind == "int64_2d":
            mask = mask_bool.to(torch.int64)
        else:
            mask = mask_bool.to(torch.float32) * 0.5

        ref = _unchunked_baseline(fx, input_norm=in_norm, input_mask=mask)
        out = projected_gated_delta_net(
            **{**fx, "input_norm": in_norm}, input_mask=mask, workspace_bytes=1
        )
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@_gpu
@pytest.mark.parametrize(
    ("conv_mode", "dilation", "activation"),
    [
        ("none", 1, "silu"),
        ("k1", 1, "silu"),
        ("3d_weight", 2, None),
        ("huge_dilation", 25, "silu"),
    ],
)
def test_projected_gdn_conv_variants_and_huge_dilation_with_state(
    conv_mode: str, dilation: int, activation: str | None
) -> None:
    with torch.inference_mode():
        seq_len = 150
        fx = _make_gdn_fixture(
            batch=2,
            seq_len=seq_len,
            hidden=128,
            h_k=2,
            d_k=64,
            weight_kind="mixed",
            with_conv=(conv_mode != "none"),
            conv_k=1 if conv_mode == "k1" else 4,
            seed=71,
        )
        if conv_mode == "3d_weight":
            fx["conv_weight"] = fx["conv_weight"].unsqueeze(1).contiguous()

        extra: dict[str, Any] = {"conv_dilation": dilation, "conv_activation": activation}
        if conv_mode == "huge_dilation":
            # state_len = (4 - 1) * 25 = 75 > 64-token window!
            state_len = 75
            qkv_dim = fx["qkv_weight"].shape[0]
            cs_ref = (
                torch.randn(2, state_len + 5, qkv_dim, device="cuda", dtype=torch.bfloat16) * 0.1
            )
            cs_got = cs_ref.clone()
            cpos = torch.tensor([3, 17], device="cuda", dtype=torch.int32)
            ref = _unchunked_baseline(fx, **extra, conv_state=cs_ref, conv_state_pos=cpos)
            out = projected_gated_delta_net(
                **fx, **extra, conv_state=cs_got, conv_state_pos=cpos, workspace_bytes=1
            )
            torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(cs_got, cs_ref, atol=1e-2, rtol=1e-2)
        else:
            ref = _unchunked_baseline(fx, **extra)
            out = projected_gated_delta_net(**fx, **extra, workspace_bytes=1)
            torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@_gpu
def test_projected_gdn_prepared_activation_and_unfused_linear_inputs() -> None:
    with torch.inference_mode():
        # PreparedActivation with all ConvRot INT8 input weights.
        fx = _make_gdn_fixture(
            batch=2,
            seq_len=135,
            hidden=128,
            h_k=2,
            d_k=64,
            weight_kind="int8",
            with_input_norm=False,
            seed=81,
        )
        prep = prepare_input(fx["input"], fx["qkv_weight"])
        ref = _unchunked_baseline({**fx, "input": prep})
        out = projected_gated_delta_net(**{**fx, "input": prep}, workspace_bytes=1)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

        # unfused_linear_inputs() parity (both with out_norm and pure z-gate).
        fx_m = _make_gdn_fixture(
            batch=2, seq_len=135, hidden=128, h_k=2, d_k=64, weight_kind="mixed", seed=83
        )
        res = torch.randn_like(fx_m["input"])
        with unfused_linear_inputs():
            ref_u = _unchunked_baseline(fx_m, residual=res)
            out_u = projected_gated_delta_net(**fx_m, residual=res, workspace_bytes=1)
            torch.testing.assert_close(out_u, ref_u, atol=1e-2, rtol=1e-2)
            # Also pure z-gate without out_norm under unfused_linear_inputs().
            fx_pure = {**fx_m, "out_norm": None}
            ref_p = _unchunked_baseline(fx_pure, residual=res)
            out_p = projected_gated_delta_net(**fx_pure, residual=res, workspace_bytes=1)
            torch.testing.assert_close(out_p, ref_p, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 4. Stateful prefill -> decode -> MTP verify, ring commit modes, pending_*
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("ring_mode", ["end_tail", "per_window", "end_full"])
def test_projected_gdn_stateful_conv_commit_modes_and_indexed_slots(
    batch: int, ring_mode: str
) -> None:
    with torch.inference_mode():
        if ring_mode == "end_full":
            # seq_len <= state_len and ring_size == state_len + 1 -> end_full commit mode.
            seq_len, dilation, ring_size = 24, 10, 31
        elif ring_mode == "per_window":
            seq_len, dilation, ring_size = 135, 1, 160
        else:
            seq_len, dilation, ring_size = 135, 1, 4

        fx = _make_gdn_fixture(
            batch=batch,
            seq_len=seq_len,
            hidden=128,
            h_k=2,
            d_k=64,
            h_v=4,
            d_v=64,
            weight_kind="mixed",
            seed=91 + batch,
        )
        qkv_dim = fx["qkv_weight"].shape[0]
        num_slots = 5 if batch > 1 else 2
        st_ref = torch.randn(num_slots, 4, 64, 64, device="cuda", dtype=torch.float32) * 0.1
        st_got = st_ref.clone()
        cs_ref = (
            torch.randn(num_slots, ring_size, qkv_dim, device="cuda", dtype=torch.bfloat16) * 0.1
        )
        cs_got = cs_ref.clone()
        # batch=3 tests valid slots (3, 1) + guard slot (-1); batch=1 exercises zero-copy conv path.
        s_idx = (
            torch.tensor([3, -1, 1], device="cuda", dtype=torch.int32)
            if batch == 3
            else torch.tensor([1], device="cuda", dtype=torch.int32)
        )
        cpos = (
            torch.tensor([1, 2, 0], device="cuda", dtype=torch.int32)
            if batch == 3
            else torch.tensor([2], device="cuda", dtype=torch.int32)
        )

        ref = _unchunked_baseline(
            fx,
            conv_dilation=dilation,
            state=st_ref,
            state_indices=s_idx,
            conv_state=cs_ref,
            conv_state_pos=cpos,
        )
        out = projected_gated_delta_net(
            **fx,
            conv_dilation=dilation,
            state=st_got,
            state_indices=s_idx,
            conv_state=cs_got,
            conv_state_pos=cpos,
            workspace_bytes=1,
        )
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(st_got, st_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(cs_got, cs_ref, atol=1e-2, rtol=1e-2)


@_gpu
def test_projected_gdn_prefill_then_decode_continuity() -> None:
    with torch.inference_mode():
        total_len = 135
        fx_full = _make_gdn_fixture(
            batch=2,
            seq_len=total_len,
            hidden=128,
            h_k=2,
            d_k=64,
            h_v=4,
            d_v=64,
            weight_kind="mixed",
            seed=101,
        )
        y_full = projected_gated_delta_net(**fx_full, workspace_bytes=1)

        # Split into 130-token windowed prefill + 5 single-token decodes.
        qkv_dim = fx_full["qkv_weight"].shape[0]
        state = torch.zeros(2, 4, 64, 64, device="cuda", dtype=torch.float32)
        conv_state = torch.zeros(2, 4, qkv_dim, device="cuda", dtype=torch.bfloat16)
        cpos = torch.zeros(2, device="cuda", dtype=torch.int32)

        y_pre = projected_gated_delta_net(
            **{**fx_full, "input": fx_full["input"][:, :130]},
            state=state,
            conv_state=conv_state,
            conv_state_pos=cpos,
            workspace_bytes=1,
        )
        cpos = (cpos + 130) % 4
        dec_outs = [y_pre]
        for t in range(130, total_len):
            y_t = projected_gated_delta_net(
                **{**fx_full, "input": fx_full["input"][:, t : t + 1]},
                state=state,
                conv_state=conv_state,
                conv_state_pos=cpos,
            )
            cpos = (cpos + 1) % 4
            dec_outs.append(y_t)
        y_streamed = torch.cat(dec_outs, dim=1)
        torch.testing.assert_close(y_streamed, y_full, atol=2e-2, rtol=2e-2)


@_gpu
@pytest.mark.parametrize("seq_len", [4, 130])
def test_projected_gdn_pending_replay_and_update_pending(seq_len: int) -> None:
    with torch.inference_mode():
        fx = _make_gdn_fixture(
            batch=2,
            seq_len=seq_len,
            hidden=128,
            h_k=2,
            d_k=64,
            h_v=4,
            d_v=64,
            weight_kind="mixed",
            seed=111 + seq_len,
        )
        p_cap = max(seq_len, 8)
        qkv_dim = fx["qkv_weight"].shape[0]
        ring_size = 3 + seq_len + 4

        st_ref = torch.randn(2, 4, 64, 64, device="cuda", dtype=torch.float32) * 0.1
        st_got = st_ref.clone()
        cs_ref = torch.randn(2, ring_size, qkv_dim, device="cuda", dtype=torch.bfloat16) * 0.1
        cs_got = cs_ref.clone()
        cpos = torch.tensor([1, 2], device="cuda", dtype=torch.int32)

        pk_ref = torch.randn(2, p_cap, 2, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        pv_ref = torch.randn(2, p_cap, 4, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        pg_ref = torch.randn(2, p_cap, 4, device="cuda", dtype=torch.bfloat16) * 0.1
        pb_ref = torch.randn(2, p_cap, 4, device="cuda", dtype=torch.bfloat16) * 0.1
        plen = torch.tensor([2, 0], device="cuda", dtype=torch.int32)

        pk_got, pv_got, pg_got, pb_got = (
            pk_ref.clone(),
            pv_ref.clone(),
            pg_ref.clone(),
            pb_ref.clone(),
        )
        ref = _unchunked_baseline(
            fx,
            state=st_ref,
            conv_state=cs_ref,
            conv_state_pos=cpos,
            pending_key=pk_ref,
            pending_value=pv_ref,
            pending_g=pg_ref,
            pending_beta=pb_ref,
            pending_len=plen,
            commit=False,
            update_pending=True,
        )
        out = projected_gated_delta_net(
            **fx,
            state=st_got,
            conv_state=cs_got,
            conv_state_pos=cpos,
            pending_key=pk_got,
            pending_value=pv_got,
            pending_g=pg_got,
            pending_beta=pb_got,
            pending_len=plen,
            commit=False,
            update_pending=True,
            workspace_bytes=1,
        )
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(st_got, st_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(cs_got, cs_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pk_got, pk_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pv_got, pv_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pg_got, pg_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pb_got, pb_ref, atol=1e-2, rtol=1e-2)


@_gpu
def test_projected_gdn_deltaproduct_5d_update_pending_windowed() -> None:
    with torch.inference_mode():
        seq_len = 130
        fx = _make_gdn_fixture(
            batch=2,
            seq_len=seq_len,
            hidden=128,
            h_k=2,
            d_k=64,
            h_v=4,
            d_v=32,
            n_h=2,
            weight_kind="mixed",
            seed=117,
        )
        qkv_dim = fx["qkv_weight"].shape[0]
        p_cap = seq_len + 4
        ring_size = 3 + seq_len + 4

        st_ref = torch.randn(2, 4, 64, 32, device="cuda", dtype=torch.float32) * 0.1
        st_got = st_ref.clone()
        cs_ref = torch.randn(2, ring_size, qkv_dim, device="cuda", dtype=torch.bfloat16) * 0.1
        cs_got = cs_ref.clone()
        cpos = torch.tensor([1, 3], device="cuda", dtype=torch.int32)

        pk_ref = torch.randn(2, p_cap, 2, 2, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        pv_ref = torch.randn(2, p_cap, 4, 2, 32, device="cuda", dtype=torch.bfloat16) * 0.1
        pg_ref = torch.randn(2, p_cap, 4, device="cuda", dtype=torch.bfloat16) * 0.1
        pb_ref = torch.randn(2, p_cap, 4, 2, device="cuda", dtype=torch.bfloat16) * 0.1
        plen = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
        pk_got, pv_got, pg_got, pb_got = (
            pk_ref.clone(),
            pv_ref.clone(),
            pg_ref.clone(),
            pb_ref.clone(),
        )
        ref = _unchunked_baseline(
            fx,
            state=st_ref,
            conv_state=cs_ref,
            conv_state_pos=cpos,
            pending_key=pk_ref,
            pending_value=pv_ref,
            pending_g=pg_ref,
            pending_beta=pb_ref,
            pending_len=plen,
            commit=False,
            update_pending=True,
        )
        out = projected_gated_delta_net(
            **fx,
            state=st_got,
            conv_state=cs_got,
            conv_state_pos=cpos,
            pending_key=pk_got,
            pending_value=pv_got,
            pending_g=pg_got,
            pending_beta=pb_got,
            pending_len=plen,
            commit=False,
            update_pending=True,
            workspace_bytes=1,
        )
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(st_got, st_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(cs_got, cs_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pk_got, pk_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pv_got, pv_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pg_got, pg_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pb_got, pb_ref, atol=1e-2, rtol=1e-2)


@_gpu
def test_projected_gdn_commit_false_and_empty_shapes() -> None:
    with torch.no_grad():
        fx = _make_gdn_fixture(
            batch=2, seq_len=130, hidden=128, h_k=2, d_k=64, weight_kind="mixed", seed=121
        )
        qkv_dim = fx["qkv_weight"].shape[0]
        state = torch.randn(2, 2, 64, 64, device="cuda", dtype=torch.float32)
        conv_state = torch.randn(2, 4, qkv_dim, device="cuda", dtype=torch.bfloat16)
        cpos = torch.zeros(2, device="cuda", dtype=torch.int32)
        st_snap, cs_snap = state.clone(), conv_state.clone()
        st_v, cs_v = state._version, conv_state._version

        # commit=False leaves state & conv_state values and versions untouched on prefill & decode.
        for seq_check in (4, 130):
            fx_c = _make_gdn_fixture(
                batch=2, seq_len=seq_check, hidden=128, h_k=2, d_k=64, weight_kind="mixed", seed=121
            )
            _ = projected_gated_delta_net(
                **fx_c,
                state=state,
                conv_state=conv_state,
                conv_state_pos=cpos,
                commit=False,
                workspace_bytes=1,
            )
            assert torch.equal(state, st_snap)
            assert torch.equal(conv_state, cs_snap)
            assert state._version == st_v
            assert conv_state._version == cs_v

        # commit=True increments version counters on both state and conv_state.
        _ = projected_gated_delta_net(
            **fx,
            state=state,
            conv_state=conv_state,
            conv_state_pos=cpos,
            commit=True,
            workspace_bytes=1,
        )
        assert state._version > st_v
        assert conv_state._version > cs_v

        # Empty B=0 and S=0 (including S=0 with pending flush into state).
        fx_b0 = _make_gdn_fixture(batch=0, seq_len=8, hidden=128, h_k=2, d_k=64, seed=123)
        y_b0 = projected_gated_delta_net(**fx_b0)
        assert y_b0.shape == (0, 8, 128)

        fx_s0 = _make_gdn_fixture(batch=2, seq_len=0, hidden=128, h_k=2, d_k=64, seed=124)
        st_flush_ref = torch.zeros(2, 2, 64, 64, device="cuda", dtype=torch.float32)
        st_flush_got = st_flush_ref.clone()
        pk = torch.randn(2, 4, 2, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        pv = torch.randn(2, 4, 2, 64, device="cuda", dtype=torch.bfloat16) * 0.2
        pg = torch.randn(2, 4, 2, device="cuda", dtype=torch.bfloat16) * 0.2
        pb = torch.randn(2, 4, 2, device="cuda", dtype=torch.bfloat16) * 0.2
        plen = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
        _unchunked_baseline(
            fx_s0,
            state=st_flush_ref,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
        )
        y_s0 = projected_gated_delta_net(
            **fx_s0,
            state=st_flush_got,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
        )
        assert y_s0.shape == (2, 0, 128)
        torch.testing.assert_close(st_flush_got, st_flush_ref, atol=1e-4, rtol=1e-4)


@_gpu
def test_projected_gdn_low_precision_state_and_multi_window_end_full() -> None:
    with torch.inference_mode():
        for st_dtype in (torch.bfloat16, torch.float16):
            fx = _make_gdn_fixture(
                batch=2, seq_len=130, hidden=128, h_k=2, d_k=64, weight_kind="mixed", seed=125
            )
            st_ref = torch.randn(2, 2, 64, 64, device="cuda", dtype=st_dtype) * 0.1
            st_got = st_ref.clone()
            ref = _unchunked_baseline(fx, state=st_ref)
            got = projected_gated_delta_net(**fx, state=st_got, workspace_bytes=1)
            torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(st_got, st_ref, atol=2e-2, rtol=2e-2)

        # Multi-window end_full conv commit: state_len=75 >= seq_len=72 > window=64, ring=80.
        fx_ef = _make_gdn_fixture(
            batch=2, seq_len=72, hidden=128, h_k=2, d_k=64, weight_kind="mixed", seed=126
        )
        qkv_dim = fx_ef["qkv_weight"].shape[0]
        cs_ref = torch.randn(2, 80, qkv_dim, device="cuda", dtype=torch.bfloat16) * 0.1
        cs_got = cs_ref.clone()
        cpos = torch.tensor([5, 73], device="cuda", dtype=torch.int32)
        ref_ef = _unchunked_baseline(
            fx_ef, conv_dilation=25, conv_state=cs_ref, conv_state_pos=cpos
        )
        got_ef = projected_gated_delta_net(
            **fx_ef, conv_dilation=25, conv_state=cs_got, conv_state_pos=cpos, workspace_bytes=1
        )
        torch.testing.assert_close(got_ef, ref_ef, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(cs_got, cs_ref, atol=1e-2, rtol=1e-2)


@_gpu
@pytest.mark.parametrize("with_state", [True, False])
def test_projected_gdn_guard_slots_with_pending(with_state: bool) -> None:
    with torch.inference_mode():
        fx_g = _make_gdn_fixture(
            batch=3, seq_len=70, hidden=128, h_k=2, d_k=64, weight_kind="mixed", seed=127
        )
        qkv_dim = fx_g["qkv_weight"].shape[0]
        s_idx = torch.tensor([1, -1, 2], device="cuda", dtype=torch.int32)
        st_ref = (
            torch.randn(2, 2, 64, 64, device="cuda", dtype=torch.float32) * 0.1
            if with_state
            else None
        )
        st_got = None if st_ref is None else st_ref.clone()
        cs_ref = torch.randn(2, 80, qkv_dim, device="cuda", dtype=torch.bfloat16) * 0.1
        cs_got = cs_ref.clone()
        cpos_g = torch.tensor([1, 2, 0], device="cuda", dtype=torch.int32)
        pk = torch.randn(3, 4, 2, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        pv = torch.randn(3, 4, 2, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        pg = torch.randn(3, 4, 2, device="cuda", dtype=torch.bfloat16) * 0.1
        pb = torch.randn(3, 4, 2, device="cuda", dtype=torch.bfloat16) * 0.1
        plen = torch.tensor([2, 1, 3], device="cuda", dtype=torch.int32)
        ref_idx = _unchunked_baseline(
            fx_g,
            state=st_ref,
            state_indices=s_idx,
            conv_state=cs_ref,
            conv_state_pos=cpos_g,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
        )
        got_idx = projected_gated_delta_net(
            **fx_g,
            state=st_got,
            state_indices=s_idx,
            conv_state=cs_got,
            conv_state_pos=cpos_g,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
            workspace_bytes=1,
        )
        torch.testing.assert_close(got_idx, ref_idx, atol=1e-2, rtol=1e-2)
        if st_got is not None and st_ref is not None:
            torch.testing.assert_close(st_got, st_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(cs_got, cs_ref, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 5. Residuals, gated/indexed residuals, out storage, and aliasing
# ---------------------------------------------------------------------------


def _setup_residual_mode(
    res_mode: str, fx: dict[str, Any]
) -> tuple[
    dict[str, Any], torch.Tensor | None, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
]:
    x = fx["input"]
    res = torch.randn_like(x) * 0.3
    extra: dict[str, Any] = {}
    out_buf: torch.Tensor | None = None
    slab_guard: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    if res_mode == "plain":
        extra["residual"] = res
    elif res_mode == "gate_1s":
        extra["residual"] = res
        extra["residual_gate"] = torch.randn(1, 133, 128, device="cuda", dtype=torch.bfloat16) * 0.3
    elif res_mode == "gate_b1":
        extra["residual"] = res
        extra["residual_gate"] = torch.randn(2, 1, 128, device="cuda", dtype=torch.bfloat16) * 0.3
    elif res_mode == "gate_fp32":
        extra["residual"] = res
        extra["residual_gate"] = torch.randn(2, 133, 128, device="cuda", dtype=torch.float32) * 0.3
    elif res_mode in ("indexed_py", "indexed_wrap"):
        extra["residual"] = res
        extra["residual_gate"] = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16) * 0.3
        low = -4 if res_mode == "indexed_py" else 0
        extra["residual_gate_indices"] = torch.randint(
            low, 4, (2 * 133,), device="cuda", dtype=torch.int32
        )
        extra["python_indexing"] = res_mode == "indexed_py"
    elif res_mode == "out_is_res":
        extra["residual"] = res
        out_buf = res
    elif res_mode == "out_is_in":
        out_buf = x
    elif res_mode == "out_is_in_sep_res":
        extra["residual"] = res
        out_buf = x
    elif res_mode == "out_partial_alias":
        slab = torch.randn(2, 140, 128, device="cuda", dtype=torch.bfloat16) * 0.3
        slab_guard = (slab, slab[:, :3].clone(), slab[:, 136:].clone())
        fx["input"] = slab[:, :133]
        extra["residual"] = slab[:, 7:140]
        out_buf = slab[:, 3:136]
    elif res_mode == "out_strided":
        extra["residual"] = res
        backing = torch.empty(2, 133, 256, device="cuda", dtype=torch.bfloat16)
        out_buf = backing[:, :, ::2]
    return extra, out_buf, slab_guard


@_gpu
@pytest.mark.parametrize(
    "res_mode",
    [
        "plain",
        "gate_1s",
        "gate_b1",
        "gate_fp32",
        "indexed_py",
        "indexed_wrap",
        "out_is_res",
        "out_is_in",
        "out_is_in_sep_res",
        "out_partial_alias",
        "out_strided",
    ],
)
def test_projected_gdn_residuals_and_out_aliasing(res_mode: str) -> None:
    with torch.no_grad():
        fx = _make_gdn_fixture(
            batch=2, seq_len=133, hidden=128, h_k=2, d_k=64, weight_kind="mixed", seed=131
        )
        extra, out_buf, slab_guard = _setup_residual_mode(res_mode, fx)
        ref = _unchunked_baseline(fx, **extra)
        v_before = None if out_buf is None else out_buf._version
        got = projected_gated_delta_net(**fx, **extra, out=out_buf, workspace_bytes=1)
        if out_buf is not None:
            assert got is out_buf
            assert out_buf._version > v_before  # type: ignore[operator]
        if slab_guard is not None:
            slab, slab_prefix, slab_suffix = slab_guard
            assert torch.equal(slab[:, :3], slab_prefix)
            assert torch.equal(slab[:, 136:], slab_suffix)
        torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)


@_gpu
@pytest.mark.parametrize("o_kind", ["dense", "int8", "trellis"])
@pytest.mark.parametrize("view_kind", ["strided_col", "prefix_col", "transposed"])
def test_projected_gdn_noncontiguous_out_without_residual(o_kind: str, view_kind: str) -> None:
    with torch.no_grad():
        fx = _make_gdn_fixture(
            batch=2, seq_len=133, hidden=128, h_k=2, d_k=64, weight_kind="dense", seed=137
        )
        fx["o_weight"] = _quantize_weight(fx["o_weight"], o_kind, seed=139)
        qkv_dim = fx["qkv_weight"].shape[0]
        st_ref = torch.randn(2, 2, 64, 64, device="cuda", dtype=torch.float32) * 0.1
        st_got = st_ref.clone()
        cs_ref = torch.randn(2, 4, qkv_dim, device="cuda", dtype=torch.bfloat16) * 0.1
        cs_got = cs_ref.clone()
        cpos = torch.zeros(2, device="cuda", dtype=torch.int32)

        sentinel = torch.tensor(9.5, device="cuda", dtype=torch.bfloat16)
        if view_kind == "strided_col":
            backing = torch.full((2, 133, 256), sentinel, device="cuda", dtype=torch.bfloat16)
            out_buf = backing[:, :, ::2]
        elif view_kind == "prefix_col":
            backing = torch.full((2, 133, 192), sentinel, device="cuda", dtype=torch.bfloat16)
            out_buf = backing[:, :, :128]
        else:
            backing = torch.full((133, 2, 128), sentinel, device="cuda", dtype=torch.bfloat16)
            out_buf = backing.transpose(0, 1)

        ref = _unchunked_baseline(fx, state=st_ref, conv_state=cs_ref, conv_state_pos=cpos)
        v_before = out_buf._version
        got = projected_gated_delta_net(
            **fx,
            state=st_got,
            conv_state=cs_got,
            conv_state_pos=cpos,
            out=out_buf,
            workspace_bytes=1,
        )
        assert got is out_buf
        assert out_buf._version > v_before
        torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(st_got, st_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(cs_got, cs_ref, atol=1e-2, rtol=1e-2)
        if view_kind == "strided_col":
            assert torch.equal(backing[:, :, 1::2], torch.full_like(backing[:, :, 1::2], sentinel))
        elif view_kind == "prefix_col":
            assert torch.equal(backing[:, :, 128:], torch.full_like(backing[:, :, 128:], sentinel))


@_gpu
def test_projected_gdn_aliasing_2d_gate_and_unfused_prepared() -> None:
    with torch.no_grad():
        fx = _make_gdn_fixture(
            batch=2,
            seq_len=130,
            hidden=128,
            h_k=2,
            d_k=64,
            weight_kind="mixed",
            with_bias=True,
            seed=138,
        )
        # Triple alias: out is input is residual.
        x_triple = fx["input"].clone()
        ref_t = _unchunked_baseline({**fx, "input": x_triple}, residual=x_triple)
        got_t = projected_gated_delta_net(
            **{**fx, "input": x_triple}, residual=x_triple, out=x_triple, workspace_bytes=1
        )
        assert got_t is x_triple
        torch.testing.assert_close(got_t, ref_t, atol=1e-2, rtol=1e-2)

        # Non-contiguous out is input.
        backing = torch.randn(2, 130, 256, device="cuda", dtype=torch.bfloat16) * 0.3
        x_nc = backing[:, :, ::2]
        ref_nc = _unchunked_baseline({**fx, "input": x_nc.clone()})
        got_nc = projected_gated_delta_net(**{**fx, "input": x_nc}, out=x_nc, workspace_bytes=1)
        assert got_nc is x_nc
        torch.testing.assert_close(got_nc, ref_nc, atol=1e-2, rtol=1e-2)

        # out overlapping read-only state (commit=False, pending_key=None).
        slab_ro = torch.empty(2 * 130 * 128, device="cuda", dtype=torch.bfloat16)
        out_ro = slab_ro.view(2, 130, 128)
        ro_state = slab_ro[: 2 * 2 * 64 * 64 * 2].view(torch.float32).view(2, 2, 64, 64)
        ro_state.copy_(torch.randn(2, 2, 64, 64, device="cuda", dtype=torch.float32) * 0.1)
        ref_ro = _unchunked_baseline(fx, state=ro_state.clone(), commit=False)
        got_ro = projected_gated_delta_net(
            **fx, state=ro_state, commit=False, out=out_ro, workspace_bytes=1
        )
        assert got_ro is out_ro
        torch.testing.assert_close(got_ro, ref_ro, atol=1e-2, rtol=1e-2)

        # 2-D (S, H) residual gate with batch > 1 hits fused residual GEMM.
        res2 = torch.randn_like(fx["input"]) * 0.3
        gate_2d = torch.randn(130, 128, device="cuda", dtype=torch.bfloat16) * 0.3
        ref_g2 = _unchunked_baseline(fx, residual=res2, residual_gate=gate_2d)
        with capture_triton_launches() as launches:
            got_g2 = projected_gated_delta_net(
                **fx, residual=res2, residual_gate=gate_2d, workspace_bytes=1
            )
        assert any("residual_gemm" in k for k in launches)
        torch.testing.assert_close(got_g2, ref_g2, atol=1e-2, rtol=1e-2)

        # PreparedActivation created under unfused_linear_inputs() on batch > 1 multi-window.
        fx_u = {**fx, "input_norm": None}
        with unfused_linear_inputs():
            prep_u = prepare_input(fx_u["input"], fx_u["qkv_weight"])
            ref_u = _unchunked_baseline({**fx_u, "input": prep_u})
            got_u = projected_gated_delta_net(**{**fx_u, "input": prep_u}, workspace_bytes=1)
            torch.testing.assert_close(got_u, ref_u, atol=1e-2, rtol=1e-2)


@_gpu
def test_projected_gdn_neg_views_strided_input_and_unfused_compile_rejected() -> None:
    with torch.no_grad():
        fx_d = _make_gdn_fixture(
            batch=2,
            seq_len=130,
            hidden=128,
            h_k=2,
            d_k=64,
            weight_kind="dense",
            with_bias=True,
            with_input_norm=False,
            seed=139,
        )
        x_stride2 = torch.randn(2, 130, 256, device="cuda", dtype=torch.bfloat16)[:, :, ::2]
        in_norm_2d = Norm.rms(torch.ones(2, 64, device="cuda", dtype=torch.bfloat16))
        mask_f = torch.ops.aten._neg_view(
            torch.ones(2, 130, device="cuda", dtype=torch.float32) * -0.5
        )
        res_neg = torch.ops.aten._neg_view(torch.randn_like(fx_d["input"]) * 0.2)
        gate_neg = torch.ops.aten._neg_view(
            torch.randn(1, 130, 128, device="cuda", dtype=torch.bfloat16) * 0.2
        )
        fx_neg = {
            **fx_d,
            "input": torch.ops.aten._neg_view(x_stride2),
            "qkv_weight": torch.ops.aten._neg_view(fx_d["qkv_weight"]),
            "b_bias": torch.ops.aten._neg_view(fx_d["b_bias"]),
            "o_bias": torch.ops.aten._neg_view(fx_d["o_bias"]),
            "input_norm": in_norm_2d,
        }
        ref_neg = _unchunked_baseline(
            fx_neg, input_mask=mask_f, residual=res_neg, residual_gate=gate_neg
        )
        got_neg = projected_gated_delta_net(
            **fx_neg, input_mask=mask_f, residual=res_neg, residual_gate=gate_neg, workspace_bytes=1
        )
        torch.testing.assert_close(got_neg, ref_neg, atol=1e-2, rtol=1e-2)

        compiled = torch.compile(
            lambda inp: projected_gated_delta_net(**{**fx_d, "input": inp}), fullgraph=True
        )
        with unfused_linear_inputs(), pytest.raises(RuntimeError, match="unfused_linear_inputs"):
            compiled(fx_d["input"])


# ---------------------------------------------------------------------------
# 6. torch.compile(fullgraph=True, dynamic=True) & CUDA Graph capture/replay
# ---------------------------------------------------------------------------


@_gpu
def test_projected_gdn_torch_compile_fullgraph_dynamic() -> None:
    fx = _make_gdn_fixture(
        batch=2, seq_len=64, hidden=128, h_k=2, d_k=64, h_v=4, d_v=64, weight_kind="mixed", seed=141
    )
    res_base = torch.randn_like(fx["input"])
    counter = CompileCounterWithBackend("inductor")

    def fn(
        x: torch.Tensor, mask: torch.Tensor, res: torch.Tensor, state: torch.Tensor
    ) -> torch.Tensor:
        return projected_gated_delta_net(
            x,
            fx["qkv_weight"],
            fx["b_weight"],
            fx["o_weight"],
            num_k_heads=2,
            head_k_dim=64,
            num_v_heads=4,
            head_v_dim=64,
            z_weight=fx["z_weight"],
            a_weight=fx["a_weight"],
            input_norm=fx["input_norm"],
            input_mask=mask,
            conv_weight=fx["conv_weight"],
            a_log=fx["a_log"],
            dt_bias=fx["dt_bias"],
            out_norm=fx["out_norm"],
            state=state,
            residual=res,
        )

    compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        # Varying B and S across the recurrent/chunk boundary (19/37/65) shares 1 frame.
        for b, s in ((2, 37), (3, 19), (4, 65)):
            x = torch.randn(b, s, 128, device="cuda", dtype=torch.bfloat16) * 0.3
            mask = torch.ones(b, s, device="cuda", dtype=torch.bool)
            res = res_base[:1, :1].expand(b, s, 128).contiguous()
            st_c = torch.zeros(b, 4, 64, 64, device="cuda", dtype=torch.float32)
            st_e = st_c.clone()
            y_c = compiled(x, mask, res, st_c)
            y_e = projected_gated_delta_net(
                **{**fx, "input": x}, input_mask=mask, state=st_e, residual=res
            )
            torch.testing.assert_close(y_c, y_e, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(st_c, st_e, atol=2e-2, rtol=2e-2)
    assert counter.frame_count == 1


@_gpu
@pytest.mark.parametrize("mode", ["out_buf", "pure_z_gate", "plain_deltanet"])
def test_projected_gdn_torch_compile_variants_fullgraph_dynamic(mode: str) -> None:
    fx = _make_gdn_fixture(
        batch=2,
        seq_len=32,
        hidden=128,
        h_k=2,
        d_k=64,
        h_v=4,
        d_v=64,
        weight_kind="mixed",
        with_a=(mode != "plain_deltanet"),
        with_out_norm=(mode != "pure_z_gate"),
        seed=145,
    )
    counter = CompileCounterWithBackend("inductor")

    if mode == "out_buf":

        def fn(x: torch.Tensor, state: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
            return projected_gated_delta_net(
                x,
                fx["qkv_weight"],
                fx["b_weight"],
                fx["o_weight"],
                num_k_heads=2,
                head_k_dim=64,
                num_v_heads=4,
                head_v_dim=64,
                z_weight=fx["z_weight"],
                a_weight=fx["a_weight"],
                input_norm=fx["input_norm"],
                conv_weight=fx["conv_weight"],
                a_log=fx["a_log"],
                dt_bias=fx["dt_bias"],
                out_norm=fx["out_norm"],
                state=state,
                out=out,
            )

        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            for b, s in ((2, 17), (3, 35)):
                x = torch.randn(b, s, 128, device="cuda", dtype=torch.bfloat16) * 0.3
                st_c = torch.zeros(b, 4, 64, 64, device="cuda", dtype=torch.float32)
                st_e = st_c.clone()
                out_c = torch.empty_like(x)
                out_e = torch.empty_like(x)
                y_c = compiled(x, st_c, out_c)
                y_e = projected_gated_delta_net(**{**fx, "input": x}, state=st_e, out=out_e)
                assert y_c is out_c
                torch.testing.assert_close(y_c, y_e, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(st_c, st_e, atol=2e-2, rtol=2e-2)
    else:

        def fn_simple(x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
            return projected_gated_delta_net(
                x,
                fx["qkv_weight"],
                fx["b_weight"],
                fx["o_weight"],
                num_k_heads=2,
                head_k_dim=64,
                num_v_heads=4,
                head_v_dim=64,
                z_weight=fx["z_weight"],
                a_weight=fx["a_weight"],
                input_norm=fx["input_norm"],
                conv_weight=fx["conv_weight"],
                a_log=fx["a_log"],
                dt_bias=fx["dt_bias"],
                out_norm=fx["out_norm"],
                state=state,
            )

        compiled = torch.compile(fn_simple, backend=counter, fullgraph=True, dynamic=True)
        with torch.inference_mode():
            for b, s in ((2, 17), (3, 35)):
                x = torch.randn(b, s, 128, device="cuda", dtype=torch.bfloat16) * 0.3
                st_c = torch.zeros(b, 4, 64, 64, device="cuda", dtype=torch.float32)
                st_e = st_c.clone()
                y_c = compiled(x, st_c)
                y_e = projected_gated_delta_net(**{**fx, "input": x}, state=st_e)
                torch.testing.assert_close(y_c, y_e, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(st_c, st_e, atol=2e-2, rtol=2e-2)
    assert counter.frame_count == 1


@_gpu
def test_projected_gdn_torch_compile_conv_pending_fullgraph_dynamic() -> None:
    fx = _make_gdn_fixture(
        batch=2,
        seq_len=32,
        hidden=128,
        h_k=2,
        d_k=64,
        h_v=4,
        d_v=64,
        weight_kind="mixed",
        seed=147,
    )
    qkv_dim = fx["qkv_weight"].shape[0]
    counter = CompileCounterWithBackend("inductor")

    def fn_pend(
        x: torch.Tensor,
        state: torch.Tensor,
        conv_state: torch.Tensor,
        cpos: torch.Tensor,
        pk: torch.Tensor,
        pv: torch.Tensor,
        pg: torch.Tensor,
        pb: torch.Tensor,
        plen: torch.Tensor,
    ) -> torch.Tensor:
        return projected_gated_delta_net(
            x,
            fx["qkv_weight"],
            fx["b_weight"],
            fx["o_weight"],
            num_k_heads=2,
            head_k_dim=64,
            num_v_heads=4,
            head_v_dim=64,
            z_weight=fx["z_weight"],
            a_weight=fx["a_weight"],
            input_norm=fx["input_norm"],
            conv_weight=fx["conv_weight"],
            conv_state=conv_state,
            conv_state_pos=cpos,
            a_log=fx["a_log"],
            dt_bias=fx["dt_bias"],
            out_norm=fx["out_norm"],
            state=state,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
            commit=False,
            update_pending=True,
        )

    compiled = torch.compile(fn_pend, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        # Choose batch sizes distinct from h_k=2 / h_v=4 so Dynamo does not alias b with h_k.
        for b, s in ((3, 13), (5, 27)):
            x = torch.randn(b, s, 128, device="cuda", dtype=torch.bfloat16) * 0.3
            p_cap = s + 4
            ring = 3 + s + 4
            st_c = torch.zeros(b, 4, 64, 64, device="cuda", dtype=torch.float32)
            cs_c = torch.zeros(b, ring, qkv_dim, device="cuda", dtype=torch.bfloat16)
            cpos = torch.zeros(b, device="cuda", dtype=torch.int32)
            pk_c = torch.randn(b, p_cap, 2, 64, device="cuda", dtype=torch.bfloat16) * 0.1
            pv_c = torch.randn(b, p_cap, 4, 64, device="cuda", dtype=torch.bfloat16) * 0.1
            pg_c = torch.randn(b, p_cap, 4, device="cuda", dtype=torch.bfloat16) * 0.1
            pb_c = torch.randn(b, p_cap, 4, device="cuda", dtype=torch.bfloat16) * 0.1
            plen = torch.ones(b, device="cuda", dtype=torch.int32)
            st_e, cs_e = st_c.clone(), cs_c.clone()
            pk_e, pv_e, pg_e, pb_e = pk_c.clone(), pv_c.clone(), pg_c.clone(), pb_c.clone()
            y_c = compiled(x, st_c, cs_c, cpos, pk_c, pv_c, pg_c, pb_c, plen)
            y_e = projected_gated_delta_net(
                **{**fx, "input": x},
                state=st_e,
                conv_state=cs_e,
                conv_state_pos=cpos,
                pending_key=pk_e,
                pending_value=pv_e,
                pending_g=pg_e,
                pending_beta=pb_e,
                pending_len=plen,
                commit=False,
                update_pending=True,
            )
            torch.testing.assert_close(y_c, y_e, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(st_c, st_e, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(cs_c, cs_e, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(pk_c, pk_e, atol=2e-2, rtol=2e-2)
    assert counter.frame_count == 1


@_gpu
@pytest.mark.parametrize("mode", ["out_is_in", "prepared", "dp_5d"])
def test_projected_gdn_torch_compile_more_variants_fullgraph_dynamic(mode: str) -> None:
    fx = _make_gdn_fixture(
        batch=3,
        seq_len=32,
        hidden=128,
        h_k=2,
        d_k=64,
        h_v=4,
        d_v=64,
        n_h=2 if mode == "dp_5d" else 1,
        weight_kind="int8" if mode == "prepared" else "mixed",
        with_input_norm=(mode != "prepared"),
        seed=149,
    )
    counter = CompileCounterWithBackend("inductor")

    def fn(x: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        if mode == "out_is_in":
            return projected_gated_delta_net(**{**fx, "input": x}, state=st, out=x)
        inp = prepare_input(x, fx["qkv_weight"]) if mode == "prepared" else x
        return projected_gated_delta_net(**{**fx, "input": inp}, state=st)

    compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for b, s in ((3, 17), (5, 31)):
            xc = torch.randn(b, s, 128, device="cuda", dtype=torch.bfloat16) * 0.3
            xe = xc.clone()
            stc = torch.zeros(b, 4, 64, 64, device="cuda", dtype=torch.float32)
            ste = stc.clone()
            yc = compiled(xc, stc)
            ye = fn(xe, ste)
            if mode == "out_is_in":
                assert yc is xc
            torch.testing.assert_close(yc, ye, atol=2e-2, rtol=2e-2)
    assert counter.frame_count == 1


@_gpu
def test_projected_gdn_torch_compile_indexed_mod_and_res_fullgraph_dynamic() -> None:
    fx = _make_gdn_fixture(
        batch=3,
        seq_len=32,
        hidden=128,
        h_k=2,
        d_k=64,
        h_v=4,
        d_v=64,
        weight_kind="mixed",
        with_input_norm=False,
        seed=150,
    )
    sc = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    sh = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    w_n = torch.ones(128, device="cuda", dtype=torch.bfloat16)
    rg = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16) * 0.2
    counter = CompileCounterWithBackend("inductor")

    def fn(x: torch.Tensor, res: torch.Tensor, idx: torch.Tensor, st: torch.Tensor) -> torch.Tensor:
        norm = Norm.rms(w_n).modulated(sc, sh, indices=idx)
        return projected_gated_delta_net(
            **{**fx, "input": x, "input_norm": norm},
            state=st,
            residual=res,
            residual_gate=rg,
            residual_gate_indices=idx,
        )

    compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for b, s in ((3, 17), (5, 31)):
            x = torch.randn(b, s, 128, device="cuda", dtype=torch.bfloat16) * 0.3
            res = torch.randn_like(x) * 0.2
            idx = torch.randint(-4, 4, (b * s,), device="cuda", dtype=torch.int32)
            stc = torch.zeros(b, 4, 64, 64, device="cuda", dtype=torch.float32)
            ste = stc.clone()
            yc = compiled(x, res, idx, stc)
            ye = fn(x, res, idx, ste)
            torch.testing.assert_close(yc, ye, atol=2e-2, rtol=2e-2)
    assert counter.frame_count == 1


@_gpu
@pytest.mark.parametrize("seq_len", [1, 140])
def test_projected_gdn_cuda_graph_capture_and_replay(seq_len: int) -> None:
    with torch.inference_mode():
        fx = _make_gdn_fixture(
            batch=2,
            seq_len=seq_len,
            hidden=128,
            h_k=2,
            d_k=64,
            h_v=4,
            d_v=64,
            weight_kind="mixed",
            seed=151,
        )
        qkv_dim = fx["qkv_weight"].shape[0]
        state = torch.zeros(2, 4, 64, 64, device="cuda", dtype=torch.float32)
        conv_state = torch.zeros(2, 4, qkv_dim, device="cuda", dtype=torch.bfloat16)
        cpos = torch.zeros(2, device="cuda", dtype=torch.int32)
        res = torch.randn_like(fx["input"])
        out_buf = torch.empty_like(fx["input"])

        def run() -> torch.Tensor:
            return projected_gated_delta_net(
                **fx,
                state=state,
                conv_state=conv_state,
                conv_state_pos=cpos,
                residual=res,
                out=out_buf,
                workspace_bytes=1,
            )

        # Warmup before capture.
        _ = run()
        state.zero_()
        conv_state.zero_()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _ = run()

        state.zero_()
        conv_state.zero_()
        g.replay()
        torch.cuda.synchronize()
        y_graph = out_buf.clone()
        st_graph = state.clone()

        state.zero_()
        conv_state.zero_()
        y_eager = run()
        torch.testing.assert_close(y_graph, y_eager, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(st_graph, state, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 7. CPU-portable meta & FakeTensorMode (symbolic shapes, zero device probes)
# ---------------------------------------------------------------------------


def test_projected_gdn_meta_and_fake_tensor_symbolic_no_device_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbid_device_probes(monkeypatch)

    def _build_and_run(device: str, *, symbolic: bool = False) -> None:
        shape_env = ShapeEnv()
        mode = FakeTensorMode(shape_env=shape_env) if device == "cuda" else None
        ctx = mode if mode is not None else torch.no_grad()
        with ctx:
            if symbolic and mode is not None:
                sb = shape_env.create_unbacked_symint()
                ss = shape_env.create_unbacked_symint()
                so = shape_env.create_unbacked_symint()
                sg = shape_env.create_unbacked_symint()
                wb = shape_env.create_unbacked_symint()
                torch._check(sb >= 1)
                torch._check(ss >= 1)
                torch._check(so >= 1)
                torch._check(wb >= 1)
                # Strided unbacked slice exercises collapse_2d_row_stride guard with input_norm.
                x = torch.empty((sb, ss, 256), device=device, dtype=torch.bfloat16)[:, :, :128]
                out_f = so
            else:
                x = torch.empty((2, 64, 128), device=device, dtype=torch.bfloat16)
                out_f = 128
                sg = 4
                wb = 65536
            batch, seq_len, hidden = x.shape
            qkv_w: torch.Tensor = torch.empty(
                (3 * 128, hidden), device=device, dtype=torch.bfloat16
            )
            if symbolic and mode is not None:
                qkv_w = ConvRotInt8Tensor(
                    torch.empty((3 * 128, hidden), device=device, dtype=torch.int8),
                    torch.empty((3 * 128, 1), device=device, dtype=torch.float32),
                    64,
                    torch.bfloat16,
                )
            z_w = torch.empty((128, hidden), device=device, dtype=torch.bfloat16)
            a_w = torch.empty((2, hidden), device=device, dtype=torch.bfloat16)
            b_w = torch.empty((2, hidden), device=device, dtype=torch.bfloat16)
            o_w = torch.empty((out_f, 128), device=device, dtype=torch.bfloat16)
            conv_w = torch.empty((3 * 128, 4), device=device, dtype=torch.bfloat16)
            a_log = torch.empty((2,), device=device, dtype=torch.float32)
            out_w = torch.empty((64,), device=device, dtype=torch.bfloat16)
            in_w = torch.empty((hidden,), device=device, dtype=torch.bfloat16)
            mask = torch.empty((batch, seq_len), device=device, dtype=torch.bool)
            state = torch.empty((batch, 2, 64, 64), device=device, dtype=torch.float32)
            conv_state = torch.empty((batch, 4, 3 * 128), device=device, dtype=torch.bfloat16)
            cpos = torch.empty((batch,), device=device, dtype=torch.int32)
            res = torch.empty((batch, seq_len, out_f), device=device, dtype=torch.bfloat16)
            rg = torch.empty((sg, out_f), device=device, dtype=torch.bfloat16)
            rgi = torch.empty((batch * seq_len,), device=device, dtype=torch.int32)
            out_t = torch.empty((batch, seq_len, out_f), device=device, dtype=torch.bfloat16)
            y = projected_gated_delta_net(
                x,
                qkv_w,
                b_w,
                o_w,
                num_k_heads=2,
                head_k_dim=64,
                z_weight=z_w,
                a_weight=a_w,
                input_norm=Norm.rms(in_w),
                input_mask=None if (symbolic and mode is not None) else mask,
                conv_weight=conv_w,
                conv_state=conv_state,
                conv_state_pos=cpos,
                a_log=a_log,
                out_norm=Norm.rms(out_w),
                state=state,
                residual=res,
                residual_gate=rg,
                residual_gate_indices=rgi,
                out=out_t,
                workspace_bytes=wb,
            )
            assert y is out_t
            assert y.shape == (batch, seq_len, out_f)
            assert y.dtype is torch.bfloat16

    _build_and_run("meta")
    _build_and_run("cuda", symbolic=False)
    _build_and_run("cuda", symbolic=True)


# ---------------------------------------------------------------------------
# 8. Negative validation & zero-mutation-on-error (CPU & GPU)
# ---------------------------------------------------------------------------


def test_projected_gdn_rejects_cpu_before_mutating() -> None:
    x = torch.randn(1, 8, 64, dtype=torch.bfloat16)
    qkv_w = torch.randn(3 * 64, 64, dtype=torch.bfloat16)
    b_w = torch.randn(2, 64, dtype=torch.bfloat16)
    o_w = torch.randn(64, 64, dtype=torch.bfloat16)
    state = torch.ones(1, 2, 32, 32, dtype=torch.float32)
    out = torch.full((1, 8, 64), 7.0, dtype=torch.bfloat16)
    st_v, out_v = state._version, out._version
    with pytest.raises(ValueError, match="CUDA or ROCm"):
        projected_gated_delta_net(
            x, qkv_w, b_w, o_w, num_k_heads=2, head_k_dim=32, state=state, out=out
        )
    assert torch.equal(state, torch.ones_like(state))
    assert torch.equal(out, torch.full_like(out, 7.0))
    assert state._version == st_v
    assert out._version == out_v


@_gpu
def test_projected_gdn_validation_errors_and_zero_mutation() -> None:
    fx = _make_gdn_fixture(batch=2, seq_len=32, hidden=128, h_k=2, d_k=64, seed=161)
    qkv_dim = fx["qkv_weight"].shape[0]
    state = torch.full((2, 2, 64, 64), 3.0, device="cuda", dtype=torch.float32)
    conv_state = torch.full((2, 4, qkv_dim), 2.0, device="cuda", dtype=torch.bfloat16)
    cpos = torch.zeros(2, device="cuda", dtype=torch.int32)
    out = torch.full_like(fx["input"], 5.0)
    st_snap, cs_snap, out_snap = state.clone(), conv_state.clone(), out.clone()

    def _expect(exc: type[Exception], match: str, **overrides: Any) -> None:
        kw = {
            **fx,
            "state": state,
            "conv_state": conv_state,
            "conv_state_pos": cpos,
            "out": out,
            **overrides,
        }
        with pytest.raises(exc, match=match):
            projected_gated_delta_net(**kw)
        assert torch.equal(state, st_snap)
        assert torch.equal(conv_state, cs_snap)
        assert torch.equal(out, out_snap)

    _expect(ValueError, "divisible", num_k_heads=3, num_v_heads=4)
    _expect(ValueError, "head_k_dim", head_k_dim=320)
    _expect(ValueError, "a_log requires a_weight", a_weight=None)
    _expect(ValueError, "a_weight requires a_log", a_log=None)
    _expect(
        ValueError,
        "z_bias requires z_weight",
        z_weight=None,
        z_bias=torch.zeros(128, device="cuda", dtype=torch.bfloat16),
    )
    _expect(ValueError, "out_gate_type", z_weight=None, out_gate_type="sigmoid")
    _expect(ValueError, "out_norm_before_gate=False", out_norm=None, out_norm_before_gate=False)
    _expect(
        ValueError,
        "pre-gated out_norm",
        out_norm=Norm.rms(torch.ones(64, device="cuda", dtype=torch.bfloat16)).gated(
            torch.zeros(2, 32, 2, 64, device="cuda", dtype=torch.bfloat16)
        ),
    )
    # Mismatched 16-bit out_norm.weight dtype rejected consistently on both decode and prefill.
    fp16_out_norm = Norm.rms(torch.ones(64, device="cuda", dtype=torch.float16))
    _expect(ValueError, r"out_norm\.weight must have dtype", out_norm=fp16_out_norm)
    fx_short = _make_gdn_fixture(batch=2, seq_len=8, hidden=128, h_k=2, d_k=64, seed=162)
    with pytest.raises(ValueError, match=r"out_norm\.weight must have dtype"):
        projected_gated_delta_net(**{**fx_short, "out_norm": fp16_out_norm})
    with pytest.raises(ValueError, match="weight_offset requires weight"):
        Norm.rms(None, weight_offset=1.0)
    _expect(ValueError, "conv_state_pos", conv_state_pos=None)
    _expect(
        ValueError, "update_pending=True requires commit=False", update_pending=True, commit=True
    )
    _expect(
        ValueError,
        "input_mask must have shape",
        input_mask=torch.ones(2, 16, device="cuda", dtype=torch.bool),
    )
    _expect(
        ValueError,
        "broadcast",
        out=torch.empty(2, 1, 128, device="cuda", dtype=torch.bfloat16).expand(2, 32, 128),
    )
    _expect(
        ValueError,
        "overlap state",
        out=state.view(torch.bfloat16).reshape(-1)[: 2 * 32 * 128].view(2, 32, 128),
    )

    # PreparedActivation combined with input_norm or input_mask rejected.
    prep = prepare_input(fx["input"], fx["qkv_weight"])
    _expect(ValueError, "PreparedActivation.*input_norm", input=prep)
    _expect(
        ValueError,
        "PreparedActivation.*input_mask",
        input=prep,
        input_norm=None,
        input_mask=torch.ones(2, 32, device="cuda", dtype=torch.bool),
    )

    # Reverse-mode autograd & forward-mode AD rejected without mutating state/out.
    x_grad = fx["input"].detach().clone().requires_grad_(True)
    _expect(RuntimeError, "inference-only", input=x_grad)
    with forward_ad.dual_level():
        x_dual = forward_ad.make_dual(fx["input"], torch.ones_like(fx["input"]))
        _expect(RuntimeError, "inference-only", input=x_dual)

    # Non-strided (sparse) unquantized weights rejected with ValueError before mutating.
    _expect(ValueError, "strided", b_weight=fx["b_weight"].to_sparse())
    _expect(ValueError, "strided", o_weight=fx["o_weight"].to_sparse())

    # Inference tensor mutation outside inference_mode rejected.
    with torch.inference_mode():
        inf_out = torch.empty_like(fx["input"])
    _expect(RuntimeError, "InferenceMode", out=inf_out)
