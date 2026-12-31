"""Contract, numerical, MTP replay, compiler, and CUDA Graph tests for GDN & gates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import triton
import triton.language as tl
from _accelerators import mock_cuda_target, sm12x_available
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels.ops import (
    GraphWorkspace,
    Norm,
    causal_conv1d,
    gated_delta_net,
    softplus_decay_gates,
)
from piper_kernels.ops._recurrent.contracts import CONV1D_STEP_MAX_SEQ_LEN, GDN_CHUNK_MIN_SEQ_LEN
from piper_kernels.ops._recurrent.reference import (
    causal_conv1d_reference,
    gated_delta_net_reference,
    softplus_decay_gates_reference,
)

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_DEVICES = [pytest.param("cuda", marks=[pytest.mark.gpu, _gpu])]

type _GdnInputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]
type _PendingPack = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor
]
type _ConvPack = tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]

_GDN_OP_DEFAULTS: dict[str, Any] = {
    "scale": None,
    "use_qk_l2norm": True,
    "l2norm_eps": 1e-6,
    "state": None,
    "state_indices": None,
    "pending_key": None,
    "pending_value": None,
    "pending_g": None,
    "pending_beta": None,
    "pending_len": None,
    "commit": True,
    "a_log": None,
    "dt_bias": None,
    "norm_weight": None,
    "norm_eps": None,
    "norm_weight_offset": None,
    "norm_gate": None,
    "norm_gate_type": "silu",
    "conv_weight": None,
    "conv_bias": None,
    "conv_state": None,
    "conv_state_pos": None,
    "conv_dilation": 1,
    "conv_activation": "silu",
    "update_pending": False,
    "norm_before_gate": True,
    "decay_lower_bound": None,
    "allow_neg_eigval": False,
}
_GDN_OP_FIELDS = tuple(_GDN_OP_DEFAULTS)


# ---------------------------------------------------------------------------
# Shared test fixtures & assertion helpers
# ---------------------------------------------------------------------------


def _meta(*shape: int, dtype: torch.dtype = torch.bfloat16, grad: bool = False) -> torch.Tensor:
    return torch.empty(shape, device="meta", dtype=dtype, requires_grad=grad)


def _gdn_tol(dtype: torch.dtype, state_dtype: torch.dtype = torch.float32) -> tuple[float, float]:
    if dtype is torch.bfloat16 or state_dtype is torch.bfloat16:
        return 3e-2, 3e-2
    if dtype is torch.float16 or state_dtype is torch.float16:
        return 1e-2, 1e-2
    return 1e-4, 1e-4


def _make_inputs(  # noqa: PLR0913 - mirrors full GDN/GDP input geometry
    batch: int,
    seq_len: int,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    *,
    device: str,
    dtype: torch.dtype,
    n_h: int = 1,
    with_g: bool = True,
    seed: int = 701,
) -> _GdnInputs:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((batch, seq_len, h_k, d_k), generator=gen).to(device=device, dtype=dtype)
    k_sh = (batch, seq_len, h_k, n_h, d_k) if n_h > 1 else (batch, seq_len, h_k, d_k)
    v_sh = (batch, seq_len, h_v, n_h, d_v) if n_h > 1 else (batch, seq_len, h_v, d_v)
    b_sh = (batch, seq_len, h_v, n_h) if n_h > 1 else (batch, seq_len, h_v)
    k = torch.randn(k_sh, generator=gen).to(device=device, dtype=dtype)
    v = torch.randn(v_sh, generator=gen).to(device=device, dtype=dtype)
    g = (
        (
            -torch.nn.functional.softplus(torch.randn((batch, seq_len, h_v), generator=gen)) * 0.25
        ).to(device=device, dtype=torch.float32)
        if with_g
        else None
    )
    beta = torch.sigmoid(torch.randn(b_sh, generator=gen)).to(device=device, dtype=torch.float32)
    return q, k, v, g, beta


def _split_packed_pending(
    pending_kv: torch.Tensor, pending_ab: torch.Tensor, h_k: int, h_v: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pk, pv = pending_kv.split((h_k, h_v), dim=2)
    pa, pb = pending_ab.split((h_v, h_v), dim=2)
    return pk, pv, pa, pb


def _split_qkv_views(
    qkv: torch.Tensor, h_k: int, h_v: int, d_k: int, d_v: int, *, n_h: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq_len = qkv.shape[0], qkv.shape[1]
    q_dim, k_dim = h_k * d_k, h_k * n_h * d_k
    k_sh = (batch, seq_len, h_k, n_h, d_k) if n_h > 1 else (batch, seq_len, h_k, d_k)
    v_sh = (batch, seq_len, h_v, n_h, d_v) if n_h > 1 else (batch, seq_len, h_v, d_v)
    return (
        qkv[:, :, :q_dim].view(batch, seq_len, h_k, d_k),
        qkv[:, :, q_dim : q_dim + k_dim].view(*k_sh),
        qkv[:, :, q_dim + k_dim :].view(*v_sh),
    )


def _unpack_gdn_kw(
    kw: dict[str, Any], *, conv: _ConvPack | None = None, pend: _PendingPack | None = None
) -> dict[str, Any]:
    out = dict(kw)
    if conv is not None:
        cw, cb, cs, cp = conv
        out.update(conv_weight=cw, conv_bias=cb, conv_state=cs, conv_state_pos=cp)
    if pend is not None:
        pk, pv, pg, pb, pl = pend
        out.update(pending_key=pk, pending_value=pv, pending_g=pg, pending_beta=pb, pending_len=pl)
    return out


def _assert_gdn_parity(
    inp: _GdnInputs,
    *,
    conv: _ConvPack | None = None,
    pend: _PendingPack | None = None,
    tol: tuple[float, float] | None = None,
    state_tol: tuple[float, float] | None = None,
    pend_tol: tuple[float, float] | None = None,
    pend_gate_tol: tuple[float, float] | None = None,
    ref_buffers: dict[str, torch.Tensor] | None = None,
    launches: bool = False,
    **kw: Any,
) -> tuple[torch.Tensor, list[str]]:
    """Run ``gated_delta_net`` vs reference, asserting parity on output & all mutated buffers."""
    q, k, v, g, beta = inp
    full_kw = _unpack_gdn_kw(kw, conv=conv, pend=pend)
    ref_kw = dict(full_kw)
    mut_keys = ("state", "conv_state", "pending_key", "pending_value", "pending_g", "pending_beta")
    for key in mut_keys:
        if isinstance(ref_kw.get(key), torch.Tensor):
            ref_kw[key] = (
                ref_buffers[key]
                if ref_buffers is not None and key in ref_buffers
                else ref_kw[key].clone()
            )

    if launches:
        actual, ran = record_triton_launches(lambda: gated_delta_net(q, k, v, g, beta, **full_kw))
    else:
        actual, ran = gated_delta_net(q, k, v, g, beta, **full_kw), []
    expected = gated_delta_net_reference(q, k, v, g, beta, **ref_kw)

    st = full_kw.get("state")
    default_tol = _gdn_tol(q.dtype, st.dtype if isinstance(st, torch.Tensor) else torch.float32)
    o_rtol, o_atol = tol or default_tol
    s_rtol, s_atol = state_tol or tol or default_tol
    pkv_rtol, pkv_atol = pend_tol or (o_rtol, o_atol)
    pgb_rtol, pgb_atol = pend_gate_tol if pend_gate_tol is not None else (pkv_rtol, pkv_atol)

    assert (actual.dtype, actual.device) == (q.dtype, q.device)
    torch.testing.assert_close(actual, expected, rtol=o_rtol, atol=o_atol)
    if isinstance(st, torch.Tensor):
        torch.testing.assert_close(st, ref_kw["state"], rtol=s_rtol, atol=s_atol)
    if isinstance(full_kw.get("conv_state"), torch.Tensor):
        assert torch.equal(full_kw["conv_state"], ref_kw["conv_state"])
    for key, (pr, pa) in (
        ("pending_key", (pkv_rtol, pkv_atol)),
        ("pending_value", (pkv_rtol, pkv_atol)),
        ("pending_g", (pgb_rtol, pgb_atol)),
        ("pending_beta", (pgb_rtol, pgb_atol)),
    ):
        if isinstance(full_kw.get(key), torch.Tensor):
            torch.testing.assert_close(full_kw[key], ref_kw[key], rtol=pr, atol=pa)
    return actual, ran


def _assert_gdn_raises(
    inp: _GdnInputs, cases: list[tuple[type[Exception], str, dict[str, Any]]]
) -> None:
    q, k, v, g, beta = inp
    for exc, match, kw in cases:
        with pytest.raises(exc, match=match):
            gated_delta_net(q, k, v, g, beta, **kw)


def _gdn_opcheck(
    inp: _GdnInputs,
    *,
    conv: _ConvPack | None = None,
    pend: _PendingPack | None = None,
    full: bool = False,
    **overrides: Any,
) -> None:
    vals = {**_GDN_OP_DEFAULTS, **_unpack_gdn_kw(overrides, conv=conv, pend=pend)}
    args = (*inp, *(vals[name] for name in _GDN_OP_FIELDS))
    if full:
        torch.library.opcheck(torch.ops.piper_kernels.gated_delta_net.default, args)
    else:
        torch.library.opcheck(
            torch.ops.piper_kernels.gated_delta_net.default,
            args,
            test_utils=("test_schema", "test_faketensor"),
        )


def _compile_with_counter(
    fn: Callable[..., Any], *, backend: str = "inductor"
) -> tuple[Callable[..., Any], CompileCounterWithBackend]:
    torch.compiler.reset()
    counter = CompileCounterWithBackend(backend)
    return torch.compile(fn, backend=counter, fullgraph=True, dynamic=True), counter


def _capture_cudagraph(
    body: Callable[[], torch.Tensor],
    reset_fn: Callable[[], None],
    *,
    workspace: GraphWorkspace | None = None,
    launches: bool = False,
) -> tuple[torch.cuda.CUDAGraph, torch.Tensor, list[str]]:
    """Warm up, reset state, capture into a ``CUDAGraph``, reset again, and return handles."""
    _ = body()
    reset_fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    ran: list[str] = []
    if workspace is not None:
        with workspace, torch.cuda.graph(graph):
            out, ran = record_triton_launches(body) if launches else (body(), [])
    else:
        with torch.cuda.graph(graph):
            out, ran = record_triton_launches(body) if launches else (body(), [])
    reset_fn()
    torch.cuda.synchronize()
    return graph, out, ran


def _assert_conv_launches(launched: list[str], *, with_norm: bool) -> None:
    assert launched[:2] == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], launched
    if not with_norm:
        assert launched == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], launched


def _make_pending_buffers(
    batch: int,
    pend_cap: int,
    dims: tuple[int, int, int, int],
    *,
    device: str,
    dtype: torch.dtype,
    with_g: bool,
    packed: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    h_k, h_v, d_k, d_v = dims
    if packed and d_k == d_v:
        pkv0 = torch.randn(batch, pend_cap, h_k + h_v, d_k, device=device, dtype=dtype) * 0.2
        pab0 = torch.randn(batch, pend_cap, 2 * h_v, device=device) * 0.2
        pk, pv, pg, pb = _split_packed_pending(pkv0, pab0, h_k, h_v)
    else:
        pk = torch.randn(batch, pend_cap, h_k, d_k, device=device, dtype=dtype) * 0.2
        pv = torch.randn(batch, pend_cap, h_v, d_v, device=device, dtype=dtype) * 0.2
        pg = torch.randn(batch, pend_cap, h_v, device=device) * 0.2
        pb = torch.randn(batch, pend_cap, h_v, device=device) * 0.2
    return pk, pv, pg if with_g else None, pb


def _make_spec_verify_inputs(
    batch: int,
    seq_len: int,
    dims: tuple[int, int, int, int],
    *,
    device: str,
    dtype: torch.dtype,
    ring_size: int = 16,
    pend_cap: int = 6,
    seed: int = 4100,
    zero_state: bool = False,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    dict[str, Any],
    torch.Tensor,
]:
    """Build ``(inputs, states, layer_kw, norm_weight)`` for fused speculative-verify tests."""
    h_k, h_v, d_k, d_v = dims
    c_dim = 2 * h_k * d_k + h_v * d_v
    torch.manual_seed(seed)
    inputs = (
        torch.randn(batch, seq_len, c_dim, device=device, dtype=dtype) * 0.25,
        torch.randn(batch, seq_len, h_v, device=device) * 0.25,
        torch.randn(batch, seq_len, h_v, device=device) * 0.25,
        torch.randn(batch, seq_len, h_v, d_v, device=device, dtype=dtype) * 0.25,
    )
    scale = 0.0 if zero_state else 0.1
    states = (
        torch.randn(batch, h_v, d_k, d_v, device=device) * scale,
        torch.randn(batch, ring_size, c_dim, device=device, dtype=dtype) * scale,
        torch.randn(batch, pend_cap, h_k + h_v, d_k, device=device, dtype=dtype) * scale,
        torch.randn(batch, pend_cap, 2 * h_v, device=device) * scale,
    )
    norm_weight = torch.randn(d_v, device=device, dtype=dtype) * 0.2 + 1.0
    layer_kw: dict[str, Any] = {
        "a_log": torch.randn(h_v, device=device) * 0.2,
        "dt_bias": torch.randn(h_v, device=device) * 0.1,
        "conv_weight": torch.randn(c_dim, 4, device=device, dtype=dtype) * 0.2,
        "conv_bias": torch.randn(c_dim, device=device, dtype=dtype) * 0.05,
    }
    return inputs, states, layer_kw, norm_weight


def _uninterrupted_spec_truth(
    inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    dims: tuple[int, int, int, int],
    layer_kw: dict[str, Any],
    norm_weight: torch.Tensor,
) -> torch.Tensor:
    qkv_full, a_full, b_full, z_full = inputs
    qkv_conv = causal_conv1d_reference(
        qkv_full, layer_kw["conv_weight"], layer_kw["conv_bias"], activation="silu"
    )
    q_tr, k_tr, v_tr = _split_qkv_views(qkv_conv, *dims)
    return gated_delta_net_reference(
        q_tr,
        k_tr,
        v_tr,
        a_full,
        b_full,
        a_log=layer_kw["a_log"],
        dt_bias=layer_kw["dt_bias"],
        norm=Norm.rms(norm_weight, eps=1e-6).gated(z_full),
    )


# ---------------------------------------------------------------------------
# Portable CPU / meta / validation contract tests
# ---------------------------------------------------------------------------


def test_gated_delta_net_validation_meta_and_cpu_rejection() -> None:
    """Validate base and fused-gate/norm contracts, overlaps, meta, and pre-mutation CPU gate."""
    inp = _make_inputs(2, 4, 2, 4, 64, 64, device="cpu", dtype=torch.float32)
    q, k, v, g, beta = inp
    state = torch.randn(2, 4, 64, 64)
    state_before, version_before = state.clone(), state._version
    ov_st = torch.randn(2, 4, 64, 64)
    ov_v = ov_st.view(2, 64, 4, 64)[:, :4]
    a_log, dt_bias, nw_1d, ng = (
        torch.randn(4),
        torch.randn(4),
        torch.ones(64),
        torch.randn(2, 4, 4, 64),
    )
    with torch.inference_mode():
        inf_state = torch.zeros(2, 4, 64, 64)

    _assert_gdn_raises(
        inp,
        [
            (ValueError, "provided together", {"state": state, "pending_key": k}),
            (
                ValueError,
                "if and only if g",
                {
                    "state": state,
                    "pending_key": k,
                    "pending_value": v,
                    "pending_g": None,
                    "pending_beta": beta,
                    "pending_len": torch.zeros(2, dtype=torch.int32),
                },
            ),
            (ValueError, "requires state", {"state_indices": torch.zeros(2, dtype=torch.int32)}),
            (RuntimeError, "InferenceMode", {"state": inf_state}),
            (ValueError, "dt_bias requires a_log", {"dt_bias": dt_bias}),
            (ValueError, "a_log must have shape", {"a_log": torch.randn(8)}),
            (ValueError, "dt_bias must have shape", {"a_log": a_log, "dt_bias": torch.randn(8)}),
            (ValueError, "weight must have shape", {"norm": Norm.rms(torch.ones(32))}),
            (ValueError, "weight must have shape", {"norm": Norm.rms(torch.ones(2, 64))}),
            (ValueError, "gate shape", {"norm": Norm.rms().gated(torch.randn(2, 4, 4, 32))}),
            (ValueError, "overlap", {"norm": Norm.rms().gated(ov_v), "state": ov_st}),
            (RuntimeError, "autograd", {"a_log": a_log.clone().requires_grad_(True)}),
            (RuntimeError, "autograd", {"norm": Norm.rms(nw_1d.clone().requires_grad_(True))}),
            (RuntimeError, "autograd", {"norm": Norm.rms().gated(ng.clone().requires_grad_(True))}),
        ],
    )
    for exc, match, call in (
        (TypeError, r"torch\.Tensor", lambda: gated_delta_net([1.0], k, v, g, beta)),  # type: ignore[arg-type]
        (
            ValueError,
            "divisible",
            lambda: gated_delta_net(q, k, torch.randn(2, 4, 3, 64), None, torch.randn(2, 4, 3)),
        ),
        (ValueError, "overlap", lambda: gated_delta_net(q, k, ov_v, g, beta, state=ov_st)),
        (
            RuntimeError,
            "autograd",
            lambda: gated_delta_net(q.clone().requires_grad_(True), k, v, g, beta, state=state),
        ),
        (ValueError, "a_log requires g", lambda: gated_delta_net(q, k, v, None, beta, a_log=a_log)),
        (ValueError, "gate_type", lambda: Norm.rms().gated(ng, gate_type="gelu")),  # type: ignore[arg-type]
        (ValueError, "weight_offset requires weight", lambda: Norm.rms(weight_offset=1.0)),
        (ValueError, "eps must be non-negative", lambda: Norm.rms(eps=-1e-6)),
    ):
        with pytest.raises(exc, match=match):
            call()

    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        gated_delta_net(q, k, v, g, beta, state=state)
    assert torch.equal(state, state_before)
    assert state._version == version_before

    mq, mk, mv = _meta(2, 5, 2, 64), _meta(2, 5, 2, 64), _meta(2, 5, 6, 96)
    mb, ms = _meta(2, 5, 6, dtype=torch.float32), _meta(2, 6, 64, 96, dtype=torch.float32)
    norm_m = Norm.rms(_meta(6, 96), eps=1e-6, weight_offset=1.0).gated(
        _meta(2, 5, 6, 96), gate_type="sigmoid"
    )
    for out in (
        gated_delta_net(mq, mk, mv, None, mb, state=ms),
        gated_delta_net(
            mq,
            mk,
            mv,
            _meta(2, 5, 6),
            mb,
            a_log=_meta(6, dtype=torch.float32),
            dt_bias=_meta(6, dtype=torch.float32),
            norm=norm_m,
            state=ms,
        ),
    ):
        assert (out.device.type, out.shape, out.dtype) == ("meta", (2, 5, 6, 96), torch.bfloat16)


def test_gdn_fused_conv_validation_and_meta() -> None:
    """Validate fused conv1d contracts, AoS slab non-overlap, pre-mutation CPU gate, and meta."""
    inp = _make_inputs(2, 1, 2, 4, 16, 16, device="cpu", dtype=torch.bfloat16)
    q, k, v, g, beta = inp
    assert g is not None
    c_dim = 2 * 2 * 16 + 4 * 16
    cw, cb = torch.randn(c_dim, 4, dtype=torch.bfloat16), torch.randn(c_dim, dtype=torch.bfloat16)
    cs, cpos = (
        torch.zeros(2, 4, c_dim, dtype=torch.bfloat16),
        torch.tensor([0, 3], dtype=torch.int32),
    )
    state = torch.zeros(2, 4, 16, 16)
    flat = torch.zeros(2 * 4 * c_dim + 2 * 4 * 16 * 16 * 2, dtype=torch.bfloat16)
    cs_alias = flat[: 2 * 4 * c_dim].view(2, 4, c_dim)
    st_alias = flat[: 2 * 4 * 16 * 16 * 2].view(torch.float32).view(2, 4, 16, 16)

    _assert_gdn_raises(
        inp,
        [
            (ValueError, "require conv_weight", {"conv_bias": cb}),
            (ValueError, "require conv_weight", {"conv_state": cs, "conv_state_pos": cpos}),
            (
                ValueError,
                "conv_state requires conv_state_pos",
                {"conv_weight": cw, "conv_state": cs},
            ),
            (
                ValueError,
                "conv_state_pos requires conv_state",
                {"conv_weight": cw, "conv_state_pos": cpos},
            ),
            (
                ValueError,
                "ring_size >= 4",
                {
                    "conv_weight": cw,
                    "conv_state": torch.zeros(2, 3, c_dim, dtype=torch.bfloat16),
                    "conv_state_pos": cpos,
                },
            ),
            (
                ValueError,
                "requires a supported CUDA or ROCm GPU",
                {
                    "conv_weight": cw,
                    "pending_key": k.clone(),
                    "pending_value": v.clone(),
                    "pending_g": g.clone(),
                    "pending_beta": beta.clone(),
                    "pending_len": torch.tensor([1, 1], dtype=torch.int32),
                },
            ),
            (
                ValueError,
                "weight channels",
                {"conv_weight": torch.randn(c_dim + 4, 4, dtype=q.dtype)},
            ),
            (ValueError, "conv_dilation must be >= 1", {"conv_weight": cw, "conv_dilation": 0}),
            (ValueError, "conv_activation", {"conv_weight": cw, "conv_activation": "relu"}),
            (
                ValueError,
                "must not overlap",
                {
                    "state": st_alias,
                    "conv_weight": cw,
                    "conv_state": cs_alias,
                    "conv_state_pos": cpos,
                },
            ),
        ],
    )

    st_before, cs_before = state.clone(), cs.clone()
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        gated_delta_net(*inp, state=state, conv_weight=cw, conv_state=cs, conv_state_pos=cpos)
    assert torch.equal(state, st_before)
    assert torch.equal(cs, cs_before)

    # Meta tracing + PageCache-style interleaved AoS slab packing state + conv_state.
    m_inp = (
        _meta(2, 1, 2, 16),
        _meta(2, 1, 2, 16),
        _meta(2, 1, 4, 16),
        _meta(2, 1, 4, dtype=torch.float32),
        _meta(2, 1, 4, dtype=torch.float32),
    )
    mcw, mpos = _meta(c_dim, 4), _meta(2, dtype=torch.int32)
    meta_out = gated_delta_net(
        *m_inp,
        state=_meta(2, 4, 16, 16, dtype=torch.float32),
        conv_weight=mcw,
        conv_bias=_meta(c_dim),
        conv_state=_meta(2, 4, c_dim),
        conv_state_pos=mpos,
    )
    assert (meta_out.shape, meta_out.device.type) == ((2, 1, 4, 16), "meta")

    st_bytes, cs_bytes = 4 * 16 * 16 * 4, 4 * c_dim * 2
    slab = _meta(2, ((st_bytes + cs_bytes + 63) // 64) * 64, dtype=torch.uint8)
    aos_st = slab[:, :st_bytes].view(torch.float32).view(2, 4, 16, 16)
    aos_cs = slab[:, st_bytes : st_bytes + cs_bytes].view(torch.bfloat16).view(2, 4, c_dim)
    assert gated_delta_net(
        *m_inp, state=aos_st, conv_weight=mcw, conv_state=aos_cs, conv_state_pos=mpos
    ).shape == (2, 1, 4, 16)
    bad_cs = slab[:, :cs_bytes].view(torch.bfloat16).view(2, 4, c_dim)
    with pytest.raises(ValueError, match="must not overlap"):
        gated_delta_net(
            *m_inp, state=aos_st, conv_weight=mcw, conv_state=bad_cs, conv_state_pos=mpos
        )


def test_gdn_update_pending_validation_meta_and_dynamic_compile() -> None:
    """Validate ``update_pending=True`` error contracts, CPU gate, meta, and aot_eager compile."""
    batch, seq_len, h_k, h_v, d_k, d_v = 2, 4, 2, 4, 16, 16
    pend_cap, ring_size, c_dim = 6, 8, 2 * 2 * 16 + 4 * 16
    inp = _make_inputs(batch, seq_len, h_k, h_v, d_k, d_v, device="cpu", dtype=torch.bfloat16)
    _, k, _, _, _ = inp
    cw, cb = torch.randn(c_dim, 4, dtype=torch.bfloat16), torch.randn(c_dim, dtype=torch.bfloat16)
    cs = torch.zeros(batch, ring_size, c_dim, dtype=torch.bfloat16)
    cpos, plen = torch.tensor([0, 3], dtype=torch.int32), torch.tensor([0, 2], dtype=torch.int32)
    state = torch.zeros(batch, h_v, d_k, d_v)
    pk = torch.zeros(batch, pend_cap, h_k, d_k, dtype=torch.bfloat16)
    pv = torch.zeros(batch, pend_cap, h_v, d_v, dtype=torch.bfloat16)
    pg, pb = torch.zeros(batch, pend_cap, h_v), torch.zeros(batch, pend_cap, h_v)
    p_kw: dict[str, Any] = {
        "pending_key": pk,
        "pending_value": pv,
        "pending_g": pg,
        "pending_beta": pb,
        "pending_len": plen,
        "commit": False,
        "update_pending": True,
    }
    aliased_pk = torch.zeros(batch * pend_cap * h_k * d_k, dtype=torch.bfloat16).as_strided(
        (batch, pend_cap, h_k, d_k), (1, h_k * d_k, d_k, 1)
    )
    with torch.inference_mode():
        pk_inf = pk.clone()

    _assert_gdn_raises(
        inp,
        [
            (TypeError, "update_pending must be a bool", {"commit": False, "update_pending": 1}),
            (ValueError, "update_pending=True requires commit=False", {**p_kw, "commit": True}),
            (
                ValueError,
                "update_pending=True requires pending_key",
                {"commit": False, "update_pending": True},
            ),
            (
                ValueError,
                "pending capacity",
                {
                    **p_kw,
                    "pending_key": pk[:, :3],
                    "pending_value": pv[:, :3],
                    "pending_g": pg[:, :3],
                    "pending_beta": pb[:, :3],
                },
            ),
            (
                ValueError,
                r"ring conv_state size \(6\) must be >= state_len \+ seq_len \(7\)",
                {
                    **p_kw,
                    "conv_weight": cw,
                    "conv_state": torch.zeros(batch, 6, c_dim, dtype=torch.bfloat16),
                    "conv_state_pos": cpos,
                },
            ),
            (
                ValueError,
                r"broadcast \(stride 0\)",
                {**p_kw, "pending_key": pk[:, :1].expand(batch, pend_cap, h_k, d_k)},
            ),
            (ValueError, "self-overlapping strides", {**p_kw, "pending_key": aliased_pk}),
            (
                ValueError,
                "must not overlap",
                {
                    **p_kw,
                    "pending_key": k,
                    "pending_value": pv[:, :seq_len],
                    "pending_g": pg[:, :seq_len],
                    "pending_beta": pb[:, :seq_len],
                },
            ),
            (ValueError, "must not overlap", {**p_kw, "pending_g": pb}),
            (RuntimeError, "inference tensor pending_key", {**p_kw, "pending_key": pk_inf}),
        ],
    )

    bufs = (state, cs, pk, pv, pg, pb)
    before = tuple(t.clone() for t in bufs)
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        gated_delta_net(
            *inp,
            state=state,
            conv_weight=cw,
            conv_bias=cb,
            conv_state=cs,
            conv_state_pos=cpos,
            **p_kw,
        )
    for cur, prev in zip(bufs, before, strict=True):
        assert torch.equal(cur, prev)

    # Packed split pending_kv / pending_ab meta tracing + dynamic aot_eager compile.
    m_cw, m_cb, m_nw = _meta(c_dim, 4), _meta(c_dim), _meta(d_v)
    m_alog, m_dt = _meta(h_v, dtype=torch.float32), _meta(h_v, dtype=torch.float32)

    def _run_meta(*xs: Any) -> torch.Tensor:
        q_, k_, v_, a_, b_, z_, st_, cs_, cp_, pkv_, pab_, pl_ = xs
        has_g = a_ is not None
        pk_, pv_ = pkv_.split((h_k, h_v), dim=2)
        pg_, pb_ = pab_.split((h_v, h_v), dim=2)
        return gated_delta_net(
            q_,
            k_,
            v_,
            a_,
            b_,
            a_log=m_alog if has_g else None,
            dt_bias=m_dt if has_g else None,
            norm=Norm.rms(m_nw, eps=1e-6).gated(z_),
            state=st_,
            conv_weight=m_cw,
            conv_bias=m_cb,
            conv_state=cs_,
            conv_state_pos=cp_,
            pending_key=pk_,
            pending_value=pv_,
            pending_g=pg_ if has_g else None,
            pending_beta=pb_,
            pending_len=pl_,
            commit=False,
            update_pending=True,
        )

    def _make_meta_args(
        db: int, dt: int, *, with_g: bool = True, rsz: int = ring_size, cap: int = pend_cap
    ) -> tuple[Any, ...]:
        return (
            _meta(db, dt, h_k, d_k),
            _meta(db, dt, h_k, d_k),
            _meta(db, dt, h_v, d_v),
            _meta(db, dt, h_v, dtype=torch.float32) if with_g else None,
            _meta(db, dt, h_v, dtype=torch.float32),
            _meta(db, dt, h_v, d_v),
            _meta(db, h_v, d_k, d_v, dtype=torch.float32),
            _meta(db, rsz, c_dim),
            _meta(db, dtype=torch.int32),
            _meta(db, cap, h_k + h_v, d_k),
            _meta(db, cap, 2 * h_v, dtype=torch.float32),
            _meta(db, dtype=torch.int32),
        )

    for m_seq, with_g in ((seq_len, True), (seq_len, False), (0, True)):
        m_out = _run_meta(*_make_meta_args(batch, m_seq, with_g=with_g))
        assert (m_out.shape, m_out.device.type) == ((batch, m_seq, h_v, d_v), "meta")

    compiled_meta, counter = _compile_with_counter(_run_meta, backend="aot_eager")
    with torch.inference_mode():
        for db, dt in ((2, 4), (3, 6)):
            dyn = _make_meta_args(db, dt, rsz=16, cap=8)
            for t_m in dyn:
                torch._dynamo.mark_dynamic(t_m, 0)
            for t_m in dyn[:6]:
                torch._dynamo.mark_dynamic(t_m, 1)
            assert compiled_meta(*dyn).shape == (db, dt, h_v, d_v)
    assert counter.frame_count == 1


def test_gated_delta_product_validation_meta_and_cpu_rejection() -> None:
    """Validate 5-D multi-step GDP, asymmetric conv channels, decay_lower_bound, and CPU gate."""
    b, t, h_k, h_v, n_h, d_k, d_v = 2, 4, 2, 4, 3, 16, 8
    q, k5, v5 = _meta(b, t, h_k, d_k), _meta(b, t, h_k, n_h, d_k), _meta(b, t, h_v, n_h, d_v)
    g3, b4 = _meta(b, t, h_v, dtype=torch.float32), _meta(b, t, h_v, n_h, dtype=torch.float32)
    k4, v4, b3 = _meta(b, t, h_k, d_k), _meta(b, t, h_v, d_v), _meta(b, t, h_v, dtype=torch.float32)
    conv_ch = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    pk5, pv5 = _meta(b, 4, h_k, n_h, d_k), _meta(b, 4, h_v, n_h, d_v)
    pg3, pb4 = _meta(b, 4, h_v, dtype=torch.float32), _meta(b, 4, h_v, n_h, dtype=torch.float32)
    plen = _meta(b, dtype=torch.int32)

    out_meta = gated_delta_net(
        q,
        k5,
        v5,
        g3,
        b4,
        decay_lower_bound=-4.0,
        norm=Norm.rms(_meta(h_v, d_v)).gated(_meta(b, t, h_v, d_v), norm_before_gate=False),
        pending_key=pk5,
        pending_value=pv5,
        pending_g=pg3,
        pending_beta=pb4,
        pending_len=plen,
        commit=False,
        update_pending=True,
        conv_weight=_meta(conv_ch, 4),
        conv_state=_meta(b, 8, conv_ch),
        conv_state_pos=plen,
    )
    assert (out_meta.shape, out_meta.device.type) == ((b, t, h_v, d_v), "meta")

    _assert_gdn_raises(
        (q, k5, v5, g3, b4),
        [
            (
                ValueError,
                "pending_key",
                {
                    "pending_key": k4,
                    "pending_value": pv5,
                    "pending_g": pg3,
                    "pending_beta": pb4,
                    "pending_len": plen,
                },
            ),
            (
                ValueError,
                "pending_beta",
                {
                    "pending_key": pk5,
                    "pending_value": pv5,
                    "pending_g": pg3,
                    "pending_beta": b3,
                    "pending_len": plen,
                },
            ),
            (ValueError, "weight channels", {"conv_weight": _meta(2 * h_k * d_k + h_v * d_v, 4)}),
            (ValueError, "decay_lower_bound must be <= 0", {"decay_lower_bound": 0.5}),
            (ValueError, "finite float", {"decay_lower_bound": float("-inf")}),
            (TypeError, "decay_lower_bound", {"decay_lower_bound": True}),
        ],
    )
    for match, bad_inp, kw in (
        ("value must have shape", (q, k5, v4, g3, b4), {}),
        ("beta must have shape", (q, k5, v5, g3, b3), {}),
        ("value must have shape", (q, k4, v5, g3, b3), {}),
        ("beta must have shape", (q, k4, v4, g3, b4), {}),
        (
            "key n_h must be >= 1",
            (
                q,
                _meta(b, t, h_k, 0, d_k),
                _meta(b, t, h_v, 0, d_v),
                g3,
                _meta(b, t, h_v, 0, dtype=torch.float32),
            ),
            {},
        ),
        ("value must have shape", (q, k5, _meta(b, t, h_v, 2, d_v), g3, b4), {}),
        ("decay_lower_bound requires g", (q, k5, v5, None, b4), {"decay_lower_bound": -4.0}),
    ):
        with pytest.raises(ValueError, match=match):
            gated_delta_net(*bad_inp, **kw)  # type: ignore[arg-type]

    st_cpu = torch.zeros((b, h_v, d_k, d_v))
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        gated_delta_net(
            *_make_inputs(b, t, h_k, h_v, d_k, d_v, device="cpu", dtype=torch.bfloat16, n_h=n_h),
            state=st_cpu,
            commit=True,
        )
    assert torch.equal(st_cpu, torch.zeros_like(st_cpu))


def test_gdn_speculative_verify_reference_multi_round_and_edges() -> None:
    """CPU reference ``update_pending=True`` matches uninterrupted truth and edge modes."""
    batch, dims, prefill_len, verify_len = 3, (2, 6, 16, 16), 5, 5
    h_k, h_v, d_k, d_v = dims
    inputs, (state, conv_ring, pending_kv, pending_ab), layer_kw, norm_w = _make_spec_verify_inputs(
        batch,
        22,
        dims,
        device="cpu",
        dtype=torch.float32,
        pend_cap=verify_len,
        seed=4100,
        zero_state=True,
    )
    qkv_full, a_full, b_full, z_full = inputs
    out_truth = _uninterrupted_spec_truth(inputs, dims, layer_kw, norm_w)

    pk, pv, pa, pb = _split_packed_pending(pending_kv, pending_ab, h_k, h_v)
    out_pf = gated_delta_net_reference(
        *_split_qkv_views(qkv_full[:, :prefill_len], *dims),
        a_full[:, :prefill_len],
        b_full[:, :prefill_len],
        norm=Norm.rms(norm_w, eps=1e-6).gated(z_full[:, :prefill_len]),
        state=state,
        conv_state=conv_ring,
        conv_state_pos=torch.zeros(batch, dtype=torch.int32),
        commit=True,
        **layer_kw,
    )
    torch.testing.assert_close(out_pf, out_truth[:, :prefill_len], atol=1e-5, rtol=1e-5)

    cursors, pending_len = [prefill_len] * batch, torch.zeros(batch, dtype=torch.int32)
    pend_kw = _unpack_gdn_kw(
        {"commit": False, "update_pending": True, **layer_kw}, pend=(pk, pv, pa, pb, pending_len)
    )
    for round_acc in ([0, 2, 5], [3, 1, 4], [2, 3, 1]):
        qkv_s, a_s, b_s, z_s = (
            torch.stack([t[b, c : c + verify_len] for b, c in enumerate(cursors)]) for t in inputs
        )
        out_v = gated_delta_net_reference(
            *_split_qkv_views(qkv_s, *dims),
            a_s,
            b_s,
            norm=Norm.rms(norm_w, eps=1e-6).gated(z_s),
            state=state,
            conv_state=conv_ring,
            conv_state_pos=torch.tensor(cursors, dtype=torch.int32),
            **{**pend_kw, "pending_len": pending_len},
        )
        for b, c in enumerate(cursors):
            torch.testing.assert_close(
                out_v[b], out_truth[b, c : c + verify_len], atol=1e-5, rtol=1e-5
            )
            cursors[b] = c + round_acc[b]
        pending_len = torch.tensor(round_acc, dtype=torch.int32)

    # Edge modes: stateless no-g writeback, seq_len=0 no-op, guard slot preservation.
    q0, k0, v0, _, b0 = _make_inputs(
        batch, 3, *dims, device="cpu", dtype=torch.float32, with_g=False, seed=4150
    )
    pk2, pv2, pb2 = (
        torch.zeros(batch, verify_len, h_k, d_k),
        torch.zeros(batch, verify_len, h_v, d_v),
        torch.zeros(batch, verify_len, h_v),
    )
    p2_kw = {
        "pending_key": pk2,
        "pending_value": pv2,
        "pending_g": None,
        "pending_beta": pb2,
        "commit": False,
        "update_pending": True,
    }
    out_nog = gated_delta_net_reference(
        q0, k0, v0, None, b0, state=None, pending_len=torch.zeros(batch, dtype=torch.int32), **p2_kw
    )
    assert out_nog.shape == (batch, 3, h_v, d_v)
    assert torch.equal(pk2[:, :3], k0)
    assert torch.equal(pv2[:, :3], v0)
    assert torch.equal(pb2[:, :3], b0)

    pk2_before = pk2.clone()
    out_empty = gated_delta_net_reference(
        q0[:, :0],
        k0[:, :0],
        v0[:, :0],
        None,
        b0[:, :0],
        state=None,
        pending_len=torch.tensor([1, 2, 0], dtype=torch.int32),
        **p2_kw,
    )
    assert out_empty.shape == (batch, 0, h_v, d_v)
    assert torch.equal(pk2, pk2_before)

    pool = torch.zeros(2, h_v, d_k, d_v)
    pool[0].fill_(3.25)
    gated_delta_net_reference(
        q0,
        k0,
        v0,
        None,
        b0,
        state=pool,
        state_indices=torch.tensor([1, -1, 5], dtype=torch.int32),
        pending_len=torch.tensor([2, 2, 2], dtype=torch.int32),
        **p2_kw,
    )
    assert torch.equal(pool[0], torch.full_like(pool[0], 3.25))


# ---------------------------------------------------------------------------
# Standalone softplus_decay_gates tests
# ---------------------------------------------------------------------------


def test_softplus_decay_gates_validation_meta_and_cpu_rejection() -> None:
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        softplus_decay_gates([1.0], torch.randn(4), torch.randn(4))  # type: ignore[arg-type]
    for match, a, b, al in (
        ("match a shape", torch.randn(2, 4), torch.randn(2, 8), torch.randn(4)),
        ("a_log", torch.randn(2, 4), torch.randn(2, 4), torch.randn(8)),
        (
            "requires a supported CUDA or ROCm GPU",
            torch.randn(2, 4),
            torch.randn(2, 4),
            torch.zeros(4),
        ),
    ):
        with pytest.raises(ValueError, match=match):
            softplus_decay_gates(a, b, al)
    for sh in ((2, 4, 48), (0, 48)):
        ma, mb, mal = (
            _meta(*sh, dtype=torch.float32, grad=True),
            _meta(*sh, dtype=torch.float32, grad=True),
            _meta(48, dtype=torch.float32, grad=True),
        )
        mg, mbeta = softplus_decay_gates(ma, mb, mal, decay_lower_bound=-5.0)
        assert (mg.device.type, mg.shape, mbeta.shape, mg.requires_grad, mbeta.requires_grad) == (
            "meta",
            ma.shape,
            mb.shape,
            True,
            True,
        )
    ma, mal = _meta(2, 4, 48), _meta(48, dtype=torch.float32)
    for match, lb in (("decay_lower_bound must be <= 0", 1.0), ("finite float", float("nan"))):
        with pytest.raises(ValueError, match=match):
            softplus_decay_gates(ma, ma, mal, decay_lower_bound=lb)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
def test_softplus_decay_gates_parity_strided_overflow_and_lower_bound(
    device: str, dtype: torch.dtype, with_bias: bool
) -> None:
    torch.manual_seed(830)
    a = torch.randn(2, 7, 48, device=device, dtype=dtype) * 40.0
    b = torch.randn(2, 7, 48, device=device, dtype=dtype) * 5.0
    a_log = (torch.randn(48, device=device) * 0.5).to(dtype)
    dt_bias = torch.randn(48, device=device, dtype=dtype) if with_bias else None

    p_split = torch.randn(2, 5, 96, device=device, dtype=dtype)
    p_inter = torch.randn(2, 5, 48, 2, device=device, dtype=dtype)
    a_5d = torch.randn(2, 2, 3, 2, 48, device=device, dtype=dtype).transpose(1, 3)
    b_5d = torch.randn(2, 2, 3, 2, 48, device=device, dtype=dtype).transpose(1, 3)

    with torch.inference_mode():
        for ai, bi in (
            (a, b),
            (p_split[..., :48], p_split[..., 48:]),
            (p_inter[..., 0], p_inter[..., 1]),
            (a_5d, b_5d),
            (torch._neg_view(a), torch._neg_view(b)),
        ):
            ga, ba = softplus_decay_gates(ai, bi, a_log, dt_bias)
            gr, br = softplus_decay_gates_reference(ai, bi, a_log, dt_bias)
            assert (ga.dtype, ba.dtype) == (torch.float32, torch.float32)
            assert torch.isfinite(ga).all()
            assert torch.isfinite(ba).all()
            torch.testing.assert_close(ga, gr, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(ba, br, rtol=1e-5, atol=1e-5)

        if dtype is torch.float32 and not with_bias:
            a_neg = torch.tensor([[-30.0, -20.0, -15.0, -10.0, -5.0, 0.0, 25.0]], device=device)
            a_log_pos = torch.tensor([30.0, 20.0, 15.0, 10.0, 5.0, 0.0, 0.0], device=device)
            gt, _ = softplus_decay_gates(a_neg, torch.zeros_like(a_neg), a_log_pos)
            gtr, _ = softplus_decay_gates_reference(a_neg, torch.zeros_like(a_neg), a_log_pos)
            torch.testing.assert_close(gt, gtr, rtol=1e-5, atol=1e-5)

        if with_bias:
            gl, bl = softplus_decay_gates(a, b, a_log, dt_bias, decay_lower_bound=-1.5)
            glr, blr = softplus_decay_gates_reference(a, b, a_log, dt_bias, decay_lower_bound=-1.5)
            torch.testing.assert_close(gl, glr, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(bl, blr, rtol=1e-5, atol=1e-5)
            assert float(gl.min().item()) >= -1.5 - 1e-6


@pytest.mark.parametrize("device", _DEVICES)
def test_softplus_decay_gates_compile_and_autograd(device: str) -> None:
    a_log, dt_bias = torch.randn(48, device=device) * 0.2, torch.randn(48, device=device) * 0.1

    # Use distinct functions so Dynamo doesn't share one code object across default-arg values.
    def _fn_plain(ai: torch.Tensor, bi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return softplus_decay_gates(ai, bi, a_log, dt_bias)

    def _fn_lb(ai: torch.Tensor, bi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return softplus_decay_gates(ai, bi, a_log, dt_bias, decay_lower_bound=-1.5)

    for lb, fn in ((None, _fn_plain), (-1.5, _fn_lb)):
        compiled, counter = _compile_with_counter(fn)
        with torch.no_grad():
            for sh in ((2, 5, 48), (3, 17, 48)):
                ai = torch.randn(sh, device=device, dtype=torch.bfloat16) * (4.0 if lb else 1.0)
                bi = torch.randn(sh, device=device, dtype=torch.bfloat16)
                ga, ba = compiled(ai, bi)
                gr, br = softplus_decay_gates_reference(
                    ai, bi, a_log, dt_bias, decay_lower_bound=lb
                )
                torch.testing.assert_close(ga, gr, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(ba, br, rtol=1e-5, atol=1e-5)
        assert counter.frame_count == 1

    torch.compiler.reset()
    compiled_neg = torch.compile(
        lambda ai, bi: softplus_decay_gates(
            torch._neg_view(ai), torch._neg_view(bi), a_log, dt_bias
        ),
        backend="inductor",
        fullgraph=True,
    )
    with torch.no_grad():
        an = torch.randn(2, 4, 48, device=device, dtype=torch.bfloat16)
        bn = torch.randn(2, 4, 48, device=device, dtype=torch.bfloat16)
        gn, bno = compiled_neg(an, bn)
        gnr, bnr = softplus_decay_gates_reference(-an, -bn, a_log, dt_bias)
        torch.testing.assert_close(gn, gnr, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(bno, bnr, rtol=1e-5, atol=1e-5)

    for sh, dt, lb in (
        ((2, 4, 48), torch.float32, None),
        ((2, 4, 48), torch.float32, -1.5),
        ((0, 48), torch.bfloat16, None),
    ):
        ag = (torch.randn(sh, device=device, dtype=dt) * (4.0 if lb else 1.0)).requires_grad_(True)
        bg = torch.randn(sh, device=device, dtype=dt, requires_grad=True)
        alg = torch.randn(48, device=device, requires_grad=True)
        dtg = torch.randn(48, device=device, requires_grad=True)
        gg, bgo = softplus_decay_gates(ag, bg, alg, dtg, decay_lower_bound=lb)
        assert (gg.requires_grad, bgo.requires_grad) == (True, True)
        (gg.sum() + bgo.sum()).backward()
        assert all(t.grad is not None for t in (ag, bg, alg, dtg))
        if sh[0] == 0:
            assert alg.grad is not None
            assert dtg.grad is not None
            torch.testing.assert_close(alg.grad, torch.zeros_like(alg))
            torch.testing.assert_close(dtg.grad, torch.zeros_like(dtg))


# ---------------------------------------------------------------------------
# Core GDN parity, state dtypes, MTP replay, strided views & numerical edges
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "h_k", "h_v", "d_k", "d_v", "with_g", "use_l2norm", "seq_len"),
    [
        pytest.param(torch.bfloat16, 2, 6, 128, 128, True, True, 1, id="bf16-qwen4-t1"),
        pytest.param(torch.float16, 2, 6, 128, 128, True, True, 63, id="fp16-qwen4-t63"),
        pytest.param(torch.float32, 2, 6, 128, 128, True, True, 137, id="fp32-qwen4-t137"),
        pytest.param(torch.bfloat16, 2, 4, 64, 64, True, True, 4, id="bf16-gqa2-t4"),
        pytest.param(torch.float16, 2, 4, 64, 64, True, True, 64, id="fp16-gqa2-t64"),
        pytest.param(torch.float32, 2, 2, 48, 96, True, True, 1, id="fp32-asym48x96-t1"),
        pytest.param(torch.bfloat16, 2, 2, 48, 96, True, True, 65, id="bf16-asym48x96-t65"),
        pytest.param(torch.float16, 2, 4, 96, 80, True, True, 4, id="fp16-k96v80-t4"),
        pytest.param(torch.float32, 2, 4, 96, 80, True, True, 16, id="fp32-k96v80-t16"),
        pytest.param(torch.bfloat16, 2, 4, 64, 160, False, True, 16, id="bf16-nog-d160-t16"),
        pytest.param(torch.float32, 2, 4, 64, 160, False, True, 65, id="fp32-nog-d160-t65"),
        pytest.param(torch.float16, 2, 2, 64, 64, True, False, 1, id="fp16-nol2-t1"),
        pytest.param(torch.bfloat16, 2, 2, 64, 64, True, False, 64, id="bf16-nol2-t64"),
        pytest.param(torch.float32, 2, 2, 64, 64, True, False, 137, id="fp32-nol2-t137"),
    ],
)
def test_gated_delta_net_matches_reference(
    device: str,
    dtype: torch.dtype,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    with_g: bool,
    use_l2norm: bool,
    seq_len: int,
) -> None:
    q, k, v, g, beta = _make_inputs(
        2,
        seq_len,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=dtype,
        with_g=with_g,
        seed=710 + seq_len + d_k + d_v,
    )
    if not use_l2norm:
        k = k * (d_k**-0.5)
    st = torch.randn((2, h_v, d_k, d_v), device=device) * 0.2
    with torch.inference_mode():
        _assert_gdn_parity((q, k, v, g, beta), use_qk_l2norm=use_l2norm, state=st, commit=True)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seq_len", [4, 70])
def test_gated_delta_net_state_dtypes_and_readonly_commit_false(
    device: str, state_dtype: torch.dtype, seq_len: int
) -> None:
    inp = _make_inputs(
        2, seq_len, 2, 4, 64, 64, device=device, dtype=torch.bfloat16, seed=730 + seq_len
    )
    state = (torch.randn((2, 4, 64, 64), device=device) * 0.2).to(state_dtype)
    state_before = state.clone()
    with torch.inference_mode():
        _assert_gdn_parity(inp, state=state, commit=False)
        assert torch.equal(state, state_before)
        _assert_gdn_parity(inp, state=state, commit=True)
        if state_dtype is torch.float32 and seq_len == 70:
            inp_w = _make_inputs(
                1, 20, 2, 4, 160, 64, device=device, dtype=torch.bfloat16, seed=745
            )
            _assert_gdn_parity(
                inp_w, state=torch.zeros((1, 4, 160, 64), device=device), commit=True
            )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("with_g", [True, False])
@pytest.mark.parametrize("verify_len", [4, 20])
def test_gated_delta_net_mtp_speculative_verify_and_pending_replay(
    device: str, with_g: bool, verify_len: int
) -> None:
    """Verify chunked prefill + multi-step MTP verify/replay matches ground-truth sequence."""
    batch, h_k, h_v, d_k, d_v = 3, 2, 6, 64, 64
    prefill_len, draft1_len, accepted = 67, 4, [2, 0, 4]
    q_all, k_all, v_all, g_all, b_all = _make_inputs(
        batch,
        prefill_len + draft1_len + verify_len,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=torch.float32,
        with_g=with_g,
        seed=750 + verify_len,
    )
    d1 = slice(prefill_len, prefill_len + draft1_len)
    d2 = slice(prefill_len + draft1_len, prefill_len + draft1_len + verify_len)

    def _sl(s: slice) -> _GdnInputs:
        return (
            q_all[:, s],
            k_all[:, s],
            v_all[:, s],
            g_all[:, s] if g_all is not None else None,
            b_all[:, s],
        )

    def _cat_row(t: torch.Tensor, row: int, acc: int) -> torch.Tensor:
        return torch.cat((t[row : row + 1, :prefill_len], t[row : row + 1, d1][:, :acc]), dim=1)

    state = torch.zeros((batch, h_v, d_k, d_v), device=device)
    with torch.inference_mode():
        y_pre = gated_delta_net(*_sl(slice(None, prefill_len)), state=state, commit=True)
        st_after_pre = state.clone()
        _ = gated_delta_net(*_sl(d1), state=state, commit=False)
        assert torch.equal(state, st_after_pre)

        p_len = torch.tensor(accepted, device=device, dtype=torch.int32)
        pend: _PendingPack = (
            k_all[:, d1],
            v_all[:, d1],
            g_all[:, d1] if g_all is not None else None,
            b_all[:, d1],
            p_len,
        )
        y_d2 = gated_delta_net(
            *_sl(d2), state=state, **_unpack_gdn_kw({"commit": False}, pend=pend)
        )

        for b, acc in enumerate(accepted):
            ref_st = torch.zeros((1, h_v, d_k, d_v), device=device)
            ref_pre = gated_delta_net_reference(
                _cat_row(q_all, b, acc),
                _cat_row(k_all, b, acc),
                _cat_row(v_all, b, acc),
                _cat_row(g_all, b, acc) if g_all is not None else None,
                _cat_row(b_all, b, acc),
                state=ref_st,
                commit=True,
            )
            torch.testing.assert_close(
                y_pre[b : b + 1], ref_pre[:, :prefill_len], rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(state[b : b + 1], ref_st, rtol=1e-4, atol=1e-4)
            ref_d2 = gated_delta_net_reference(
                q_all[b : b + 1, d2],
                k_all[b : b + 1, d2],
                v_all[b : b + 1, d2],
                g_all[b : b + 1, d2] if g_all is not None else None,
                b_all[b : b + 1, d2],
                state=ref_st.clone(),
                commit=False,
            )
            torch.testing.assert_close(y_d2[b : b + 1], ref_d2, rtol=1e-4, atol=1e-4)

        y_empty, _ = _assert_gdn_parity(
            _sl(slice(0, 0)), state=state.clone(), pend=pend, commit=False
        )
        assert y_empty.shape == (batch, 0, h_v, d_v)
        _assert_gdn_parity(_sl(d2), state=None, pend=pend, commit=False)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("seq_len", [1, 4, 33])
def test_gated_delta_net_strided_indices_and_invalid_slot_long_seq(
    device: str, seq_len: int
) -> None:
    batch, h_k, h_v, d_k, d_v = 4, 2, 4, 64, 64
    torch.manual_seed(770 + seq_len)
    packed_qkv = torch.randn(
        batch, max(seq_len, 2), 2 * h_k * d_k + h_v * d_v, device=device, dtype=torch.bfloat16
    )[:, :seq_len, :]
    q, k, v = _split_qkv_views(packed_qkv, h_k, h_v, d_k, d_v)
    assert not q.is_contiguous()
    assert not v.is_contiguous()

    packed_ab = torch.randn(batch, seq_len, 2 * h_v, device=device, dtype=torch.bfloat16)
    a_log, dt_bias = torch.randn(h_v, device=device) * 0.2, torch.randn(h_v, device=device) * 0.1
    st_pool = torch.randn((6, h_v, d_k, d_v), device=device) * 0.1
    guard_before = st_pool[[0, 2, 4]].clone()
    indices = torch.tensor([3, -1, 1, 99], device=device, dtype=torch.int32)

    with torch.inference_mode():
        g, beta = softplus_decay_gates(packed_ab[..., :h_v], packed_ab[..., h_v:], a_log, dt_bias)
        _assert_gdn_parity((q, k, v, g, beta), state=st_pool, state_indices=indices)
        assert torch.equal(st_pool[[0, 2, 4]], guard_before)

        zero_pend: _PendingPack = (
            torch.empty((batch, 0, h_k, d_k), device=device, dtype=torch.bfloat16),
            torch.empty((batch, 0, h_v, d_v), device=device, dtype=torch.bfloat16),
            torch.empty((batch, 0, h_v), device=device),
            torch.empty((batch, 0, h_v), device=device),
            torch.zeros((batch,), device=device, dtype=torch.int32),
        )
        _assert_gdn_parity(
            (q, k, v, g, beta),
            state=torch.empty((0, h_v, d_k, d_v), device=device),
            state_indices=indices,
            pend=zero_pend,
        )

        if seq_len == 33:
            inp_l = _make_inputs(3, 20, 2, 4, 32, 32, device=device, dtype=torch.float32, seed=781)
            _, pk, pv, pg, pb = _make_inputs(
                3, 3, 2, 4, 32, 32, device=device, dtype=torch.float32, seed=782
            )
            sp = torch.randn((4, 4, 32, 32), device=device) * 0.1
            sp_guard = sp[[0, 2, 3]].clone()
            _assert_gdn_parity(
                inp_l,
                state=sp,
                state_indices=torch.tensor([-1, 1, 99], device=device, dtype=torch.int32),
                pend=(pk, pv, pg, pb, torch.tensor([2, 3, 1], device=device, dtype=torch.int32)),
                commit=False,
            )
            assert torch.equal(sp[[0, 2, 3]], sp_guard)

            # Large negative hard-reset gate (g=-1e8) preserves local decay in chunked prefill.
            ct = GDN_CHUNK_MIN_SEQ_LEN
            g_r = torch.full((1, ct, 1), -1.0, device=device)
            g_r[:, 0, :] = -1e8
            _assert_gdn_parity(
                (
                    torch.ones((1, ct, 1, 16), device=device),
                    torch.full((1, ct, 1, 16), 16**-0.5, device=device),
                    torch.ones((1, ct, 1, 16), device=device),
                    g_r,
                    torch.full((1, ct, 1), 0.5, device=device),
                ),
                use_qk_l2norm=False,
                scale=1.0,
            )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gated_delta_net_chunked_strong_decay_and_adversarial_keys(
    device: str, dtype: torch.dtype
) -> None:
    """Cover strong negative decay (FP16 exp(G) range) and all-positive keys (WY inverse)."""
    q, k, v, _, beta = _make_inputs(2, 70, 2, 4, 128, 128, device=device, dtype=dtype, seed=785)
    st = torch.randn((2, 4, 128, 128), device=device) * 0.25
    with torch.inference_mode():
        _assert_gdn_parity(
            (q, k, v, torch.full((2, 70, 4), -0.6, device=device), beta), state=st, commit=True
        )

        gen = torch.Generator(device="cpu").manual_seed(786)
        _assert_gdn_parity(
            (
                torch.rand((1, 64, 2, 128), generator=gen).to(device=device, dtype=dtype),
                torch.rand((1, 64, 2, 128), generator=gen).to(device=device, dtype=dtype),
                torch.randn((1, 64, 4, 128), generator=gen).to(device=device, dtype=dtype),
                None,
                torch.ones((1, 64, 4), device=device),
            ),
            use_qk_l2norm=True,
        )

        # FP16 large canceling WY residual: U overflows FP16 before u - ws cancels.
        if dtype is torch.float16:
            ct = GDN_CHUNK_MIN_SEQ_LEN
            q_c = torch.zeros((1, ct, 1, 16), device=device, dtype=torch.float16)
            q_c[:, :, :, 0] = 1.0
            k_c = torch.zeros((1, ct, 1, 16), device=device, dtype=torch.float16)
            k_c[0, 0, 0, 0], k_c[0, 1, 0, 0], k_c[0, 1, 0, 1] = 1.0, 0.5, 0.5
            v_c = torch.zeros((1, ct, 1, 16), device=device, dtype=torch.float16)
            v_c[0, 0, 0, 0], v_c[0, 1, 0, 0] = 49152.0, -49152.0
            st_c = torch.zeros((1, 1, 16, 16), device=device)
            st_c[0, 0, 0, 0], st_c[0, 0, 1, 0] = 49152.0, -32768.0
            o_c, _ = _assert_gdn_parity(
                (q_c, k_c, v_c, None, torch.ones((1, ct, 1), device=device)),
                scale=1.0,
                use_qk_l2norm=False,
                state=st_c,
                commit=True,
                tol=(1e-3, 1e-3),
            )
            assert torch.isfinite(o_c).all()
            assert torch.isfinite(st_c).all()

            # FP16 strong decay + large state: pre_decay_q=True would underflow Q*exp(G) to FP16 0.
            gen_sd = torch.Generator(device="cpu").manual_seed(787)
            q_sd = torch.randn((1, 64, 1, 128), generator=gen_sd).to(
                device=device, dtype=torch.float16
            )
            k_sd = torch.zeros((1, 64, 1, 128), device=device, dtype=torch.float16)
            v_sd = torch.zeros((1, 64, 1, 128), device=device, dtype=torch.float16)
            st_sd = (torch.randn((1, 1, 128, 128), generator=gen_sd) * 5000.0).to(device=device)
            nw_sd = torch.ones((128,), device=device, dtype=torch.float16)
            _assert_gdn_parity(
                (
                    q_sd,
                    k_sd,
                    v_sd,
                    torch.full((1, 64, 1), -0.35, device=device),
                    torch.zeros((1, 64, 1), device=device),
                ),
                use_qk_l2norm=False,
                norm=Norm.rms(nw_sd, eps=1e-6),
                state=st_sd,
                commit=False,
                tol=(2e-2, 2e-2),
            )


# ---------------------------------------------------------------------------
# Fused gates, output RMSNorm (norm_before_gate True/False), split-V & lower bound
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "seq_len", "h_k", "h_v", "d_k", "d_v", "norm_mode", "gate_type", "with_dt_bias"),
    [
        pytest.param(torch.bfloat16, 1, 2, 4, 128, 128, "1d", "silu", True, id="bf16-t1-d128-1d"),
        pytest.param(torch.float16, 4, 2, 4, 128, 128, "1d", "silu", True, id="fp16-t4-d128-1d"),
        pytest.param(torch.float32, 65, 2, 4, 128, 128, "1d", "silu", True, id="fp32-t65-d128-1d"),
        pytest.param(
            torch.bfloat16, 4, 2, 4, 64, 64, "2d-offset", "sigmoid", False, id="bf16-t4-d64-2d"
        ),
        pytest.param(
            torch.float16, 16, 2, 4, 64, 64, "2d-offset", "sigmoid", False, id="fp16-t16-d64-2d"
        ),
        pytest.param(
            torch.float32, 1, 2, 4, 64, 64, "2d-offset", "sigmoid", False, id="fp32-t1-d64-2d"
        ),
        pytest.param(
            torch.bfloat16, 16, 2, 4, 64, 96, "weightless", "silu", True, id="bf16-t16-d96-wl"
        ),
        pytest.param(
            torch.float16, 65, 2, 4, 64, 96, "weightless", "silu", True, id="fp16-t65-d96-wl"
        ),
        pytest.param(
            torch.float32, 4, 2, 4, 64, 96, "weightless", "silu", True, id="fp32-t4-d96-wl"
        ),
        pytest.param(
            torch.bfloat16, 1, 2, 4, 64, 160, "1d-nogate", "silu", True, id="bf16-t1-d160-ng"
        ),
        pytest.param(
            torch.float16, 65, 2, 4, 64, 160, "1d-nogate", "silu", True, id="fp16-t65-d160-ng"
        ),
        pytest.param(
            torch.float32, 16, 2, 4, 64, 160, "1d-nogate", "silu", True, id="fp32-t16-d160-ng"
        ),
    ],
)
def test_gated_delta_net_fused_gates_and_norm_matches_reference(
    device: str,
    dtype: torch.dtype,
    seq_len: int,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    norm_mode: str,
    gate_type: str,
    with_dt_bias: bool,
) -> None:
    batch = 2
    q, k, v, _, _ = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device=device, dtype=dtype, seed=910 + seq_len + d_v
    )
    gen = torch.Generator(device="cpu").manual_seed(920 + seq_len + d_v)
    ab_packed = torch.randn((batch, seq_len, 2 * h_v), generator=gen).to(device=device, dtype=dtype)
    a, b = ab_packed[:, :, :h_v], ab_packed[:, :, h_v:]
    if seq_len >= 4:
        a = a.clone()
        a[0, 0, 0], a[0, 1, 0] = 35.0, -35.0
    a_log = (torch.randn((h_v,), generator=gen) * 0.25).to(device=device)
    dt_bias = (
        (torch.randn((h_v,), generator=gen) * 0.25).to(device=device) if with_dt_bias else None
    )

    nw: torch.Tensor | None
    offset, ng = None, None
    if norm_mode == "1d":
        nw = torch.randn((d_v,), generator=gen).to(device=device, dtype=dtype)
        ng = torch.randn((batch, seq_len, h_v, d_v + 8), generator=gen).to(
            device=device, dtype=dtype
        )[..., :d_v]
    elif norm_mode == "2d-offset":
        nw = (torch.randn((h_v, d_v), generator=gen) * 0.1).to(device=device, dtype=dtype)
        offset = 1.0
        ng = torch.randn((batch, seq_len, h_v, d_v), generator=gen).to(device=device, dtype=dtype)
    elif norm_mode == "weightless":
        nw = None
        ng = torch.randn((batch, seq_len, h_v, d_v), generator=gen).to(device=device, dtype=dtype)
    else:
        nw = torch.randn((d_v,), generator=gen).to(device=device, dtype=dtype)

    gt = "silu" if gate_type == "silu" else "sigmoid"
    base_spec = Norm.rms(nw, eps=1e-5, weight_offset=offset)
    norm_spec = base_spec if ng is None else base_spec.gated(ng, gate_type=gt)
    st = (torch.randn((batch, h_v, d_k, d_v), generator=gen) * 0.2).to(device=device)
    tol = (5e-2, 8e-2) if (dtype is torch.bfloat16 and seq_len >= GDN_CHUNK_MIN_SEQ_LEN) else None
    with torch.inference_mode():
        _assert_gdn_parity(
            (q, k, v, a, b),
            a_log=a_log,
            dt_bias=dt_bias,
            norm=norm_spec,
            state=st,
            commit=True,
            tol=tol,
            state_tol=_gdn_tol(dtype),
        )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("gate_type", ["silu", "sigmoid"])
@pytest.mark.parametrize(
    ("seq_len", "d_v"),
    [
        pytest.param(1, 128, id="decode-d128"),
        pytest.param(4, 128, id="mtp-d128"),
        pytest.param(20, 128, id="chunked-d128"),
        pytest.param(4, 160, id="fallback-d160"),
    ],
)
def test_gated_delta_net_norm_before_gate_false_parity(
    device: str, gate_type: str, seq_len: int, d_v: int
) -> None:
    """Verify Mamba2-style ``norm_before_gate=False`` across decode, MTP, chunked, and split-V."""
    batch, h_k, h_v, d_k = 2, 2, 4, 64
    q, k, v, _, _ = _make_inputs(
        batch,
        seq_len,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=torch.bfloat16,
        seed=4900 + seq_len + d_v + int(gate_type == "sigmoid"),
    )
    gen = torch.Generator(device="cpu").manual_seed(4910 + seq_len + d_v)
    a = torch.randn((batch, seq_len, h_v), generator=gen).to(device=device, dtype=torch.bfloat16)
    b = torch.randn((batch, seq_len, h_v), generator=gen).to(device=device, dtype=torch.bfloat16)
    a_log = (torch.randn((h_v,), generator=gen) * 0.25).to(device=device)
    dt_bias = (torch.randn((h_v,), generator=gen) * 0.25).to(device=device)
    nw = (torch.randn((h_v, d_v), generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16)
    ng = (torch.randn((batch, seq_len, h_v, d_v), generator=gen) * 1.5).to(
        device=device, dtype=torch.bfloat16
    )
    gt = "silu" if gate_type == "silu" else "sigmoid"
    norm_f = Norm.rms(nw, eps=1e-5, weight_offset=1.0).gated(
        ng, gate_type=gt, norm_before_gate=False
    )
    norm_t = Norm.rms(nw, eps=1e-5, weight_offset=1.0).gated(
        ng, gate_type=gt, norm_before_gate=True
    )
    st0 = (torch.randn((batch, h_v, d_k, d_v), generator=gen) * 0.2).to(device=device)
    tol = (5e-2, 8e-2) if seq_len >= 16 else (3e-2, 3e-2)

    with torch.inference_mode():
        actual, _ = _assert_gdn_parity(
            (q, k, v, a, b),
            a_log=a_log,
            dt_bias=dt_bias,
            norm=norm_f,
            state=st0.clone(),
            commit=True,
            tol=tol,
            state_tol=(3e-2, 3e-2),
        )
        norm_first = gated_delta_net_reference(
            q, k, v, a, b, a_log=a_log, dt_bias=dt_bias, norm=norm_t, state=st0.clone(), commit=True
        )
        assert (actual.float() - norm_first.float()).abs().max().item() > 0.1


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(("d_k", "d_v"), [(64, 160), (128, 128)], ids=["splitv-d160", "d128"])
def test_gated_delta_net_split_v_norm_preserves_fp32_before_cast(
    device: str, d_k: int, d_v: int
) -> None:
    """Split-V post-pass RMSNorm must normalize FP32 outputs before casting to query.dtype."""
    torch.manual_seed(911)
    batch, h_k, h_v = 2, 2, 4
    a_log = torch.full((h_v,), -2.0, device=device, dtype=torch.float16)
    dt_bias = torch.zeros(h_v, device=device, dtype=torch.float16)
    nw = torch.randn(h_v, d_v, device=device, dtype=torch.float16) * 0.25

    with torch.inference_mode():
        for seq_len in (1, 4):
            inp = _make_inputs(
                batch, seq_len, h_k, h_v, d_k, d_v, device=device, dtype=torch.float16, seed=912
            )
            st0 = torch.randn(batch, h_v, d_k, d_v, device=device) * 2e5
            ng_c = torch.randn(batch, seq_len, h_v, d_v, device=device, dtype=torch.float16)
            ng_s = torch.randn(batch, seq_len, h_v, d_v * 2, device=device, dtype=torch.float16)[
                ..., ::2
            ]
            for ng in (ng_c, ng_s):
                out, _ = _assert_gdn_parity(
                    inp,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    norm=Norm.rms(nw, eps=1e-5, weight_offset=1.0).gated(ng, gate_type="silu"),
                    state=st0.clone(),
                    commit=True,
                    tol=(1e-2, 1e-2),
                    state_tol=(1e-3, 1e-1),
                )
                assert torch.isfinite(out).all()

        qc, kc, vc, ac, bc = _make_inputs(
            batch, 16, h_k, h_v, d_k, d_v, device=device, dtype=torch.float16, seed=915
        )
        ng_ch = torch.randn(batch, 16, h_v, d_v, device=device, dtype=torch.float16)
        out_c, _ = _assert_gdn_parity(
            (qc, kc, vc + 1.0, ac, bc),
            a_log=a_log,
            dt_bias=dt_bias,
            scale=2e5,
            norm=Norm.rms(nw, eps=1e-5, weight_offset=1.0).gated(ng_ch, gate_type="sigmoid"),
            tol=(2e-2, 2e-2),
        )
        assert torch.isfinite(out_c).all()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(("n_h", "seq_len"), [(1, 1), (1, 65), (3, 4), (3, 22), (3, 65)])
def test_gated_delta_net_decay_lower_bound_parity(device: str, n_h: int, seq_len: int) -> None:
    """Verify ``decay_lower_bound`` clamps log-decay on both fused and precomputed paths."""
    torch.manual_seed(5400 + n_h + seq_len)
    batch, h_k, h_v, d_k, d_v, lb = 2, 2, 4, 128, 64, -1.5
    q, k, v, _, beta = _make_inputs(
        batch,
        seq_len,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=torch.bfloat16,
        n_h=n_h,
        seed=5400 + n_h + seq_len,
    )
    a_raw = torch.full((batch, seq_len, h_v), 8.0, device=device, dtype=torch.bfloat16)
    b_raw = torch.randn(beta.shape, device=device, dtype=torch.bfloat16)
    a_log, dt_bias = torch.full((h_v,), 0.5, device=device), torch.full((h_v,), 0.25, device=device)
    st0 = torch.randn((batch, h_v, d_k, d_v), device=device) * 0.2
    st_act, st_unc = st0.clone(), st0.clone()

    with torch.inference_mode():
        actual, _ = _assert_gdn_parity(
            (q, k, v, a_raw, b_raw),
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=lb,
            state=st_act,
            commit=True,
            tol=(5e-2, 6e-2),
        )
        unc = gated_delta_net_reference(
            q, k, v, a_raw, b_raw, a_log=a_log, dt_bias=dt_bias, state=st_unc, commit=True
        )
        assert (actual - unc).abs().max().item() > 1e-2
        assert (st_act - st_unc).abs().max().item() > 1e-2

        g_pre = torch.full((batch, seq_len, h_v), -8.0, device=device)
        _assert_gdn_parity(
            (q, k, v, g_pre, beta),
            decay_lower_bound=lb,
            state=st0.clone(),
            commit=True,
            tol=(5e-2, 6e-2),
        )


# ---------------------------------------------------------------------------
# Fused Conv1D parity (M=1, prefill->decode, multi-step, strided, ring prefix)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("h_k", "h_v", "d_k", "d_v", "dtype", "ring_size", "kernel_size", "dilation", "with_norm"),
    [
        (16, 32, 128, 128, torch.bfloat16, 4, 4, 1, False),
        (16, 48, 128, 128, torch.bfloat16, 4, 4, 1, True),
        (4, 8, 64, 64, torch.float16, 5, 4, 1, True),
        (2, 4, 48, 48, torch.float32, 10, 4, 3, False),
        (2, 4, 32, 32, torch.bfloat16, 1, 1, 1, False),
        (2, 4, 32, 32, torch.bfloat16, 10, 10, 1, False),
    ],
    ids=[
        "qwen4-35b-16x32-d128-bf16",
        "qwen4-16x48-d128-bf16-norm",
        "d64-fp16-nonpow2-ring5-norm",
        "odd-d48-fp32-dil3-ring10",
        "k1-stateless-ring1",
        "k10-fallback-ring10",
    ],
)
def test_gdn_fused_conv_m1_and_prefill_to_decode_parity(
    device: str,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    dtype: torch.dtype,
    ring_size: int,
    kernel_size: int,
    dilation: int,
    with_norm: bool,
) -> None:
    torch.manual_seed(1900 + h_v + d_k + kernel_size)
    batch, total_t, dims = 2, 24, (h_k, h_v, d_k, d_v)
    c_dim = 2 * h_k * d_k + h_v * d_v
    qkv_full = torch.randn(batch, total_t, c_dim, device=device, dtype=dtype) * 0.3
    a_full = torch.randn(batch, total_t, h_v, device=device, dtype=dtype) * 0.3
    b_full = torch.randn(batch, total_t, h_v, device=device, dtype=dtype) * 0.3
    a_log, dt_bias = torch.randn(h_v, device=device) * 0.2, torch.randn(h_v, device=device) * 0.1
    cw = torch.randn(c_dim, 1, kernel_size, device=device, dtype=dtype) * 0.2
    cb = torch.randn(c_dim, device=device, dtype=dtype) * 0.05
    nw = torch.randn(d_v, device=device, dtype=dtype) * 0.2 if with_norm else None
    z_full = (
        torch.randn(batch, total_t, h_v, d_v, device=device, dtype=dtype) * 0.3
        if with_norm
        else None
    )

    st_pool = torch.zeros(4, h_v, d_k, d_v, device=device)
    cs_pool = torch.zeros(4, ring_size, c_dim, device=device, dtype=dtype)
    st_pool[1].fill_(2.5)
    cs_pool[1].fill_(1.75)
    st_unf, cs_unf = st_pool.clone(), cs_pool.clone()
    slots = torch.tensor([2, -1], device=device, dtype=torch.int32)
    pos = torch.tensor([0, 5], device=device, dtype=torch.int32)
    tol = (1e-4, 1e-4) if dtype is torch.float32 else (2e-2, 2e-2)
    shared = {"a_log": a_log, "dt_bias": dt_bias, "state_indices": slots}

    def _run_unfused(sl: slice, p: torch.Tensor, norm: Norm | None) -> torch.Tensor:
        qkv_c = causal_conv1d(
            qkv_full[:, sl],
            cw,
            cb,
            dilation=dilation,
            activation="silu",
            conv_state=cs_unf,
            conv_state_pos=p,
            state_indices=slots,
        )
        return gated_delta_net(
            *_split_qkv_views(qkv_c, *dims),
            a_full[:, sl],
            b_full[:, sl],
            norm=norm,
            state=st_unf,
            **shared,
        )

    with torch.inference_mode():
        ref_bufs = {"state": st_pool.clone(), "conv_state": cs_pool.clone()}
        n0 = Norm.rms(nw).gated(z_full[:, :20]) if z_full is not None else None
        _assert_gdn_parity(
            (*_split_qkv_views(qkv_full[:, :20], *dims), a_full[:, :20], b_full[:, :20]),
            norm=n0,
            state=st_pool,
            conv=(cw, cb, cs_pool, pos),
            conv_dilation=dilation,
            tol=tol,
            ref_buffers=ref_bufs,
            **shared,
        )
        _run_unfused(slice(0, 20), pos, n0)

        step_pos = pos + 20
        for t in range(20, total_t):
            sl = slice(t, t + 1)
            nt = Norm.rms(nw).gated(z_full[:, sl]) if z_full is not None else None
            out_t, ran = _assert_gdn_parity(
                (*_split_qkv_views(qkv_full[:, sl], *dims), a_full[:, sl], b_full[:, sl]),
                norm=nt,
                state=st_pool,
                conv=(cw, cb, cs_pool, step_pos),
                conv_dilation=dilation,
                tol=tol,
                ref_buffers=ref_bufs,
                launches=True,
                **shared,
            )
            _assert_conv_launches(ran, with_norm=with_norm)
            torch.testing.assert_close(
                out_t, _run_unfused(sl, step_pos, nt), atol=tol[1], rtol=tol[0]
            )
            step_pos = step_pos + 1

        for guard_buf, val in ((st_pool[1], 2.5), (cs_pool[1], 1.75)):
            assert torch.equal(guard_buf, torch.full_like(guard_buf, val))


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_fused_conv_edges_fp32_weights_and_strided_qkv(device: str) -> None:
    """Cover tight-ring fallback, read-only, stateless, no-l2norm, FP32 shiftreg & strided QKV."""
    torch.manual_seed(1975)
    batch, h_k, h_v, d_k, d_v = 2, 4, 8, 64, 64
    c_dim = 2 * h_k * d_k + h_v * d_v
    cw = torch.randn(c_dim, 4, device=device, dtype=torch.bfloat16) * 0.2
    tol = (2e-2, 2e-2)

    with torch.inference_mode():
        # 1. Tight-ring T=3 (ring=4, activation=None) -> 2-launch conv + GDN.
        inp3 = _make_inputs(
            batch, 3, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, with_g=False
        )
        cs4 = torch.randn(batch, 4, c_dim, device=device, dtype=torch.bfloat16) * 0.2
        st = torch.randn(batch, h_v, d_k, d_v, device=device) * 0.1
        pos = torch.tensor([5, 7], device=device, dtype=torch.int32)
        _, l3 = _assert_gdn_parity(
            inp3, state=st, conv=(cw, None, cs4, pos), conv_activation=None, tol=tol, launches=True
        )
        assert l3 == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], l3

        # 2. Read-only M=1 & T=4 leave states untouched; T=4 commit updates both states.
        q4, k4, v4, g4, b4 = _make_inputs(
            batch, 4, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16
        )
        assert g4 is not None
        cs4_b, st_b = cs4.clone(), st.clone()
        for sl in (slice(0, 1), slice(0, 4)):
            inp_sl = (q4[:, sl], k4[:, sl], v4[:, sl], g4[:, sl], b4[:, sl])
            _, l_ro = _assert_gdn_parity(
                inp_sl, state=st, conv=(cw, None, cs4, pos), commit=False, tol=tol, launches=True
            )
            assert l_ro == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], l_ro
            assert torch.equal(cs4, cs4_b)
            assert torch.equal(st, st_b)
        _, l_ov = _assert_gdn_parity(
            (q4, k4, v4, g4, b4),
            state=st,
            conv=(cw, None, cs4, pos),
            commit=True,
            tol=tol,
            launches=True,
        )
        assert l_ov == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], l_ov

        # 3. Stateless conv M=1 & use_qk_l2norm=False + Norm.rms route through causal_conv1d_step.
        inp1 = (q4[:, :1], k4[:, :1], v4[:, :1], g4[:, :1], b4[:, :1])
        _, l_sl = _assert_gdn_parity(inp1, conv_weight=cw, tol=tol, launches=True)
        assert l_sl == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], l_sl
        nw = torch.randn(d_v, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
        _, l_nl2 = _assert_gdn_parity(
            inp1,
            use_qk_l2norm=False,
            norm=Norm.rms(nw, eps=1e-6),
            conv_weight=cw,
            tol=tol,
            launches=True,
        )
        assert l_nl2[:2] == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], l_nl2

        # 4. BF16 QKV with FP32 conv weights (stateless K=4 & stateful K=3).
        cw_fp32, cb_fp32 = (
            torch.randn(c_dim, 4, device=device) * 0.2,
            torch.randn(c_dim, device=device) * 0.05,
        )
        _, l_fp32 = _assert_gdn_parity(
            (q4, k4, v4, g4, b4), conv_weight=cw_fp32, conv_bias=cb_fp32, tol=tol, launches=True
        )
        assert l_fp32 == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], l_fp32
        cs8 = torch.randn(batch, 8, c_dim, device=device, dtype=torch.bfloat16) * 0.2
        _, l_k3 = _assert_gdn_parity(
            (q4, k4, v4, g4, b4),
            state=st.clone(),
            conv=(cw_fp32[:, :3], cb_fp32, cs8, pos),
            tol=tol,
            launches=True,
        )
        assert l_k3 == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], l_k3

        # 5. Non-contiguous last-dim strided Q/K/V across dilation=1 and dilation=2.
        sh_k, sh_v, sd_k, sd_v, s_t = 8, 16, 128, 128, 6
        sc_dim = 2 * sh_k * sd_k + sh_v * sd_v
        scb = torch.randn(sc_dim, device=device, dtype=torch.bfloat16) * 0.05
        sa_log, sdt = torch.randn(sh_v, device=device) * 0.2, torch.randn(sh_v, device=device) * 0.1
        for dil, rsz in ((1, 16), (2, 8)):
            q_s = (
                torch.randn(1, sh_k, sd_k, s_t, device=device, dtype=torch.bfloat16).permute(
                    0, 3, 1, 2
                )
                * 0.2
            )
            k_s = (
                torch.randn(1, sh_k, sd_k, s_t, device=device, dtype=torch.bfloat16).permute(
                    0, 3, 1, 2
                )
                * 0.2
            )
            v_s = (
                torch.randn(1, sh_v, sd_v, s_t, device=device, dtype=torch.bfloat16).permute(
                    0, 3, 1, 2
                )
                * 0.2
            )
            assert (q_s.stride(-1) != 1, v_s.stride(-1) != 1) == (True, True)
            conv_s: _ConvPack = (
                torch.randn(sc_dim, 4, device=device, dtype=torch.bfloat16) * 0.2,
                scb,
                torch.randn(1, rsz, sc_dim, device=device, dtype=torch.bfloat16) * 0.2,
                torch.tensor([2], device=device, dtype=torch.int32),
            )
            _assert_gdn_parity(
                (
                    q_s,
                    k_s,
                    v_s,
                    torch.randn(1, s_t, sh_v, device=device) * 0.3,
                    torch.randn(1, s_t, sh_v, device=device) * 0.3,
                ),
                a_log=sa_log,
                dt_bias=sdt,
                state=torch.randn(1, sh_v, sd_k, sd_v, device=device) * 0.1,
                conv=conv_s,
                conv_dilation=dil,
                commit=True,
                tol=tol,
            )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("seq_len", "dims", "dtype", "ring_size", "kernel_size", "dilation", "with_norm"),
    [
        (6, (16, 32, 128, 128), torch.bfloat16, 16, 4, 1, False),
        (8, (16, 48, 128, 128), torch.bfloat16, 16, 4, 1, True),
        (4, (4, 8, 64, 64), torch.float16, 8, 4, 1, True),
        (6, (16, 32, 128, 128), torch.bfloat16, 4, 4, 1, True),
        (15, (4, 8, 128, 128), torch.bfloat16, 4, 4, 1, False),
        (4, (2, 4, 64, 64), torch.bfloat16, 1, 1, 1, False),
        (5, (2, 4, 64, 64), torch.bfloat16, 2, 2, 1, False),
        (5, (2, 4, 64, 64), torch.bfloat16, 7, 3, 1, False),
        (4, (4, 8, 64, 64), torch.float16, 5, 4, 1, True),
        (4, (2, 4, 64, 64), torch.bfloat16, 5, 5, 1, False),
        (3, (2, 4, 128, 128), torch.bfloat16, 8, 8, 1, False),
        (4, (2, 4, 48, 48), torch.float32, 10, 4, 3, False),
        (3, (2, 4, 64, 300), torch.bfloat16, 8, 4, 1, False),
    ],
    ids=[
        "m6-wide-ring16-qwen35b",
        "m8-wide-ring16-qwen48h-norm",
        "m4-d64-fp16-norm-wide-ring8",
        "m6-tight-ring4-qwen35b-norm",
        "m15-tight-ring4-boundary",
        "m4-k1-stateless",
        "m5-k2-tight-ring2",
        "m5-k3-wide-nonpow2-ring7",
        "m4-d64-fp16-norm-tight-ring5",
        "m4-k5-fallback-ring5",
        "m3-k8-fallback-d128-ring8",
        "m4-odd-d48-fp32-dil3-ring10",
        "m3-wide-dv300-wide-ring8",
    ],
)
def test_gdn_fused_conv_speculative_multi_step_parity(
    device: str,
    seq_len: int,
    dims: tuple[int, int, int, int],
    dtype: torch.dtype,
    ring_size: int,
    kernel_size: int,
    dilation: int,
    with_norm: bool,
) -> None:
    torch.manual_seed(3100 + seq_len * 17 + kernel_size * 7 + dilation)
    h_k, h_v, d_k, d_v = dims
    batch, c_dim = 3, 2 * h_k * d_k + h_v * d_v
    tol = (
        (2e-2, 2e-2)
        if dtype is torch.bfloat16
        else ((1e-2, 1e-2) if dtype is torch.float16 else (2e-4, 2e-4))
    )
    inp = _make_inputs(batch, seq_len, *dims, device=device, dtype=dtype)
    st0 = torch.randn(4, h_v, d_k, d_v, device=device) * 0.1
    cs0 = torch.randn(3, ring_size, c_dim, device=device, dtype=dtype) * 0.2
    cw = torch.randn(c_dim, kernel_size, device=device, dtype=dtype) * 0.2
    cb = torch.randn(c_dim, device=device, dtype=dtype) * 0.05
    cpos = torch.tensor([ring_size + 2, 0, 5], device=device, dtype=torch.int32)
    norm_s = (
        Norm.rms(torch.randn(d_v, device=device, dtype=dtype) * 0.25 + 1.0, eps=1e-6).gated(
            torch.randn(batch, seq_len, h_v, d_v, device=device, dtype=dtype) * 0.3
        )
        if with_norm
        else None
    )
    kw: dict[str, Any] = {
        "a_log": torch.randn(h_v, device=device) * 0.2,
        "dt_bias": torch.randn(h_v, device=device) * 0.1,
        "norm": norm_s,
        "state_indices": torch.tensor([1, 3, -1], device=device, dtype=torch.int32),
        "conv_dilation": dilation,
        "conv_activation": "silu",
    }
    with torch.inference_mode():
        for commit in (False, True):
            st_r, cs_r = st0.clone(), cs0.clone()
            _, ran = _assert_gdn_parity(
                inp,
                state=st_r,
                conv=(cw, cb, cs_r, cpos),
                commit=commit,
                tol=tol,
                launches=True,
                **kw,
            )
            _assert_conv_launches(ran, with_norm=with_norm)
            if not commit:
                assert torch.equal(st_r, st0)
                assert torch.equal(cs_r, cs0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("seq_len", "ring_size"),
    [(4, 8), (6, 16), (5, 9)],
    ids=["v4-ring8", "v6-ring16", "v5-nonpow2-ring9"],
)
def test_gdn_fused_conv_speculative_ring_prefix_preserved(
    device: str, seq_len: int, ring_size: int
) -> None:
    """Fused inline conv commit writes every prefix token 0..V without overwriting prior taps."""
    torch.manual_seed(3700 + seq_len * 13 + ring_size)
    batch, dims, prefill_len = 4, (4, 8, 64, 64), 5
    h_k, h_v, d_k, d_v = dims
    c_dim = 2 * h_k * d_k + h_v * d_v
    x_full = torch.randn(batch, prefill_len + seq_len + 1, c_dim, device=device) * 0.3
    cw, cb = torch.randn(c_dim, 4, device=device) * 0.2, torch.randn(c_dim, device=device) * 0.05
    a_log, dt_bias = torch.randn(h_v, device=device) * 0.2, torch.randn(h_v, device=device) * 0.1
    ring = torch.zeros(batch, ring_size, c_dim, device=device)
    pos = torch.tensor([0, 2, ring_size - 1, 7], device=device, dtype=torch.int32)

    with torch.inference_mode():
        y_conv_full = causal_conv1d(x_full, cw, cb, activation="silu")
        _ = causal_conv1d(
            x_full[:, :prefill_len],
            cw,
            cb,
            activation="silu",
            conv_state=ring,
            conv_state_pos=pos,
            commit=True,
        )
        pos = pos + prefill_len
        q, k, v = _split_qkv_views(x_full[:, prefill_len : prefill_len + seq_len], *dims)
        _, ran = _assert_gdn_parity(
            (
                q,
                k,
                v,
                torch.randn(batch, seq_len, h_v, device=device) * 0.2,
                torch.randn(batch, seq_len, h_v, device=device) * 0.2,
            ),
            a_log=a_log,
            dt_bias=dt_bias,
            state=torch.zeros(batch, h_v, d_k, d_v, device=device),
            conv=(cw, cb, ring, pos),
            commit=True,
            tol=(2e-4, 2e-4),
            launches=True,
        )
        assert ran == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], ran

        accepted = [0, 1, min(2, seq_len), seq_len]
        next_pos = pos + torch.tensor(accepted, device=device, dtype=torch.int32)
        next_tok = torch.stack(
            [x_full[b, prefill_len + acc : prefill_len + acc + 1] for b, acc in enumerate(accepted)]
        )
        y_next = causal_conv1d(
            next_tok,
            cw,
            cb,
            activation="silu",
            conv_state=ring,
            conv_state_pos=next_pos,
            commit=False,
        )
        for b, acc in enumerate(accepted):
            assert ring_size >= 3 + seq_len
            torch.testing.assert_close(
                y_next[b, 0], y_conv_full[b, prefill_len + acc], atol=1e-5, rtol=1e-5
            )


# ---------------------------------------------------------------------------
# Fused speculative verify (update_pending=True) parity & multi-round GPU tests
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _SpecVerifyCase:
    seq_len: int
    dims: tuple[int, int, int, int]
    dtype: torch.dtype
    ring_size: int
    with_conv: bool = True
    with_norm: bool = True
    with_g: bool = True
    use_l2norm: bool = True
    packed_pending: bool = True
    use_state: bool = True


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _SpecVerifyCase(6, (16, 32, 128, 128), torch.bfloat16, 16),
            id="qwen4-bf16-t6-packed-norm",
        ),
        pytest.param(_SpecVerifyCase(1, (4, 8, 128, 128), torch.bfloat16, 8), id="m1-bf16-t1-norm"),
        pytest.param(
            _SpecVerifyCase(4, (4, 8, 128, 128), torch.float16, 11, packed_pending=False),
            id="fp16-t4-nonpow2-ring11-norm",
        ),
        pytest.param(
            _SpecVerifyCase(2, (2, 4, 64, 96), torch.float32, 8, packed_pending=False),
            id="fp32-t2-nonpow2-dv96-norm",
        ),
        pytest.param(
            _SpecVerifyCase(4, (4, 4, 64, 32), torch.bfloat16, 8, packed_pending=False),
            id="gqa1-single-cta-bar-none",
        ),
        pytest.param(
            _SpecVerifyCase(6, (4, 4, 128, 128), torch.bfloat16, 16), id="gqa1-split-v-norm"
        ),
        pytest.param(
            _SpecVerifyCase(
                4,
                (2, 4, 64, 64),
                torch.bfloat16,
                8,
                with_norm=False,
                with_g=False,
                use_l2norm=False,
                packed_pending=False,
            ),
            id="no-g-no-l2norm",
        ),
        pytest.param(
            _SpecVerifyCase(6, (4, 8, 128, 128), torch.bfloat16, 0, with_conv=False),
            id="no-conv-update-pending",
        ),
        pytest.param(
            _SpecVerifyCase(20, (4, 8, 64, 64), torch.bfloat16, 32), id="chunked-fallback-t20"
        ),
        pytest.param(
            _SpecVerifyCase(4, (2, 4, 64, 64), torch.bfloat16, 8, use_state=False),
            id="stateless-update-pending",
        ),
    ],
)
def test_gdn_speculative_verify_fused_parity(device: str, case: _SpecVerifyCase) -> None:
    """Verify fused conv1d + pending replay + GDN + conv commit + pending writeback + norm."""
    h_k, h_v, d_k, d_v = case.dims
    seq_len, dtype, ring_size = case.seq_len, case.dtype, case.ring_size
    torch.manual_seed(4200 + seq_len * 13 + h_v * 7 + d_v)
    batch, pend_cap, c_dim = 3, max(seq_len + 2, 6), 2 * h_k * d_k + h_v * d_v
    tol = (
        (2.5e-2, 2.5e-2)
        if dtype is torch.bfloat16
        else ((1e-2, 1e-2) if dtype is torch.float16 else (2e-4, 2e-4))
    )

    q, k, v, a_raw, b_raw = _make_inputs(
        batch,
        seq_len,
        *case.dims,
        device=device,
        dtype=dtype,
        with_g=case.with_g,
        seed=4300 + seq_len + d_v,
    )
    if not case.use_l2norm:
        k = k * (d_k**-0.5)
    use_idx = seq_len < 16 and (case.use_state or case.with_conv)
    slots = 4 if use_idx else batch
    st0 = torch.randn(slots, h_v, d_k, d_v, device=device) * 0.1 if case.use_state else None
    st_act = st0.clone() if st0 is not None else None
    conv_pack: _ConvPack | None = (
        (
            torch.randn(c_dim, 4, device=device, dtype=dtype) * 0.2,
            torch.randn(c_dim, device=device, dtype=dtype) * 0.05,
            torch.randn(slots, ring_size, c_dim, device=device, dtype=dtype) * 0.2,
            torch.tensor([ring_size + 2, 0, 5], device=device, dtype=torch.int32),
        )
        if case.with_conv
        else None
    )
    pk, pv, pg, pb = _make_pending_buffers(
        batch,
        pend_cap,
        case.dims,
        device=device,
        dtype=dtype,
        with_g=case.with_g,
        packed=case.packed_pending,
    )
    plen = torch.tensor([0, 2, min(4, pend_cap)], device=device, dtype=torch.int32)
    norm_s = (
        Norm.rms(torch.randn(d_v, device=device, dtype=dtype) * 0.2 + 1.0, eps=1e-6).gated(
            torch.randn(batch, seq_len, h_v, d_v, device=device, dtype=dtype) * 0.3
        )
        if case.with_norm
        else None
    )
    with torch.inference_mode():
        _, ran = _assert_gdn_parity(
            (q, k, v, a_raw, b_raw),
            a_log=torch.randn(h_v, device=device) * 0.2 if case.with_g else None,
            dt_bias=torch.randn(h_v, device=device) * 0.1 if case.with_g else None,
            use_qk_l2norm=case.use_l2norm,
            norm=norm_s,
            state=st_act,
            state_indices=torch.tensor([1, -1, 5], device=device, dtype=torch.int32)
            if use_idx
            else None,
            conv=conv_pack,
            pend=(pk, pv, pg, pb, plen),
            commit=False,
            update_pending=True,
            tol=tol,
            launches=True,
        )

    if seq_len < 16 and case.with_conv:
        assert ran[:2] == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], ran
    elif seq_len < 16:
        assert ran[0] == "gdn_recurrent_kernel", ran
    if st_act is not None and st0 is not None and use_idx:
        torch.testing.assert_close(st_act[[0, 2, 3]], st0[[0, 2, 3]])


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_speculative_verify_multi_round(device: str) -> None:
    """Multi-round GPU speculative verify matches uninterrupted truth across both vendors."""
    batch, dims, prefill_len, verify_len = 2, (8, 16, 128, 128), 6, 6
    h_k, h_v, _d_k, _ = dims
    inputs, states, layer_kw, norm_w = _make_spec_verify_inputs(
        batch,
        24,
        dims,
        device=device,
        dtype=torch.bfloat16,
        pend_cap=verify_len,
        seed=4400,
        zero_state=True,
    )
    qkv_full, a_full, b_full, z_full = inputs
    state, conv_ring, pending_kv, pending_ab = states

    with torch.inference_mode():
        out_truth = _uninterrupted_spec_truth(inputs, dims, layer_kw, norm_w)
        pk, pv, pa, pb = _split_packed_pending(pending_kv, pending_ab, h_k, h_v)
        gated_delta_net(
            *_split_qkv_views(qkv_full[:, :prefill_len], *dims),
            a_full[:, :prefill_len],
            b_full[:, :prefill_len],
            norm=Norm.rms(norm_w, eps=1e-6).gated(z_full[:, :prefill_len]),
            state=state,
            conv_state=conv_ring,
            conv_state_pos=torch.zeros(batch, device=device, dtype=torch.int32),
            commit=True,
            **layer_kw,
        )

        cursors, plen = [prefill_len] * batch, torch.zeros(batch, device=device, dtype=torch.int32)
        base_vkw = _unpack_gdn_kw(
            {"commit": False, "update_pending": True, **layer_kw}, pend=(pk, pv, pa, pb, plen)
        )
        for round_acc in ([0, 3], [4, 2], [2, 5]):
            cpos = torch.tensor(cursors, device=device, dtype=torch.int32)
            qkv_s, a_s, b_s, z_s = (
                torch.stack([t[b, c : c + verify_len] for b, c in enumerate(cursors)])
                for t in inputs
            )
            step_kw = {
                **base_vkw,
                "norm": Norm.rms(norm_w, eps=1e-6).gated(z_s),
                "state": state,
                "conv_state": conv_ring,
                "conv_state_pos": cpos,
                "pending_len": plen,
            }
            out_v, ran = record_triton_launches(
                lambda qs=qkv_s, as_=a_s, bs=b_s, kw=step_kw: gated_delta_net(
                    *_split_qkv_views(qs, *dims), as_, bs, **kw
                )
            )
            assert ran[:2] == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], ran
            for b, c in enumerate(cursors):
                torch.testing.assert_close(
                    out_v[b], out_truth[b, c : c + verify_len], atol=3e-2, rtol=3e-2
                )
                cursors[b] = c + round_acc[b]
            plen = torch.tensor(round_acc, device=device, dtype=torch.int32)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("seq_len", "n_h", "d_v", "indexed"),
    [
        pytest.param(16, 1, 128, False, id="gdn-seq16-unindexed"),
        pytest.param(16, 1, 128, True, id="gdn-seq16-indexed"),
        pytest.param(16, 3, 64, False, id="gdp-seq16-unindexed"),
        pytest.param(16, 3, 64, True, id="gdp-seq16-indexed"),
        pytest.param(20, 1, 128, True, id="gdn-seq20-indexed-pending-fused-conv"),
    ],
)
def test_gated_delta_net_speculative_verify_conv_and_recurrent(
    device: str, seq_len: int, n_h: int, d_v: int, indexed: bool
) -> None:
    """Verify 16-token GDN/GDP & indexed pending replay stay on causal_conv1d + recurrent GDN."""
    torch.manual_seed(5900 + seq_len + n_h * 17 + int(indexed))
    batch, h_k, h_v, d_k = 2, 2, 4, 128
    c_dim, num_slots = (1 + n_h) * h_k * d_k + n_h * h_v * d_v, (4 if indexed else batch)
    inp = _make_inputs(
        batch,
        seq_len,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=torch.bfloat16,
        n_h=n_h,
        seed=5901 + n_h,
    )
    _, pk, pv, pg, pb = _make_inputs(
        batch,
        seq_len,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=torch.bfloat16,
        n_h=n_h,
        seed=5902 + n_h,
    )
    conv_pack: _ConvPack = (
        torch.randn((c_dim, 4), device=device, dtype=torch.bfloat16) * 0.2,
        torch.randn((c_dim,), device=device, dtype=torch.bfloat16) * 0.05,
        torch.randn((num_slots, 32, c_dim), device=device, dtype=torch.bfloat16) * 0.2,
        torch.tensor([5, 9], device=device, dtype=torch.int32),
    )
    pend_pack: _PendingPack = (
        pk,
        pv,
        pg,
        pb,
        torch.tensor([3, 2], device=device, dtype=torch.int32),
    )
    with torch.inference_mode():
        _, ran = _assert_gdn_parity(
            inp,
            state=torch.randn((num_slots, h_v, d_k, d_v), device=device) * 0.1,
            state_indices=torch.tensor([2, -1], device=device, dtype=torch.int32)
            if indexed
            else None,
            conv=conv_pack,
            pend=pend_pack,
            commit=False,
            update_pending=True,
            tol=(4e-2, 5e-2),
            state_tol=(3e-2, 3e-2),
            pend_tol=(2e-2, 2e-2),
            pend_gate_tol=(0.0, 0.0),
            launches=True,
        )
    if seq_len <= CONV1D_STEP_MAX_SEQ_LEN:
        assert ran == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], ran
    else:
        assert ran == [
            "causal_conv1d_prefill_kernel",
            "causal_conv1d_commit_state_kernel",
            "gdn_recurrent_kernel",
        ], ran


# ---------------------------------------------------------------------------
# Gated DeltaProduct (5-D n_h > 1) parity, Mistral5 E2E, unfused conv & edges
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "h_k", "h_v", "n_h", "d_k", "d_v", "with_g", "use_l2norm", "seq_len"),
    [
        pytest.param(torch.bfloat16, 4, 4, 3, 128, 64, True, True, 1, id="bf16-m5-t1"),
        pytest.param(torch.float16, 4, 4, 3, 128, 64, True, True, 22, id="fp16-m5-t22"),
        pytest.param(torch.float32, 4, 4, 3, 128, 64, True, True, 65, id="fp32-m5-t65"),
        pytest.param(torch.bfloat16, 2, 6, 3, 64, 96, True, True, 4, id="bf16-gqa3-t4"),
        pytest.param(torch.float16, 2, 6, 3, 64, 96, True, True, 16, id="fp16-gqa3-t16"),
        pytest.param(torch.float32, 2, 4, 2, 96, 80, True, True, 1, id="fp32-nh2-t1"),
        pytest.param(torch.bfloat16, 2, 4, 2, 96, 80, True, True, 22, id="bf16-nh2-t22"),
        pytest.param(torch.float16, 2, 4, 5, 64, 64, True, True, 4, id="fp16-nh5-t4"),
        pytest.param(torch.float32, 2, 4, 5, 64, 64, True, True, 65, id="fp32-nh5-t65"),
        pytest.param(torch.bfloat16, 2, 4, 3, 64, 64, False, True, 4, id="bf16-nog-t4"),
        pytest.param(torch.float32, 2, 4, 3, 64, 64, False, True, 16, id="fp32-nog-t16"),
        pytest.param(torch.float16, 2, 2, 3, 64, 64, True, False, 22, id="fp16-nol2-t22"),
        pytest.param(torch.bfloat16, 2, 2, 3, 160, 64, True, True, 4, id="bf16-dk160-t4"),
        pytest.param(torch.float32, 2, 2, 3, 160, 64, True, True, 22, id="fp32-dk160-t22"),
    ],
)
def test_gated_delta_product_matches_reference(
    device: str,
    dtype: torch.dtype,
    h_k: int,
    h_v: int,
    n_h: int,
    d_k: int,
    d_v: int,
    with_g: bool,
    use_l2norm: bool,
    seq_len: int,
) -> None:
    """Verify multi-step Gated DeltaProduct parity across decode, boundary, and chunked WY."""
    q, k, v, g, beta = _make_inputs(
        2,
        seq_len,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=dtype,
        n_h=n_h,
        with_g=with_g,
        seed=5200 + seq_len + n_h * 17 + d_k + d_v,
    )
    if not use_l2norm:
        k = k * (d_k**-0.5)
    tol = _gdn_tol(dtype)
    if seq_len >= GDN_CHUNK_MIN_SEQ_LEN and dtype is torch.bfloat16:
        tol = (5e-2, 6e-2)
    elif seq_len >= GDN_CHUNK_MIN_SEQ_LEN and dtype is torch.float16:
        tol = (2e-2, 2e-2)
    with torch.inference_mode():
        _, ran = _assert_gdn_parity(
            (q, k, v, g, beta),
            use_qk_l2norm=use_l2norm,
            state=torch.randn((2, h_v, d_k, d_v), device=device) * 0.1,
            commit=True,
            tol=tol,
            launches=True,
        )
    if seq_len < GDN_CHUNK_MIN_SEQ_LEN or d_k > 128:
        assert ran == ["gdn_recurrent_kernel"], ran
    else:
        assert ran == [
            "gdn_prepare_qk_kernel",
            "gdn_chunk_kkt_cumsum_kernel",
            "gdn_chunk_solve_tril_kernel",
            "gdn_chunk_wy_kernel",
            "gdn_chunk_state_scan_kernel",
            "gdn_chunk_output_kernel",
        ], ran


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_product_nh1_strided_and_unfused_zerocopy_conv(device: str) -> None:
    """5-D n_h=1 matches 4-D bit-exact; step-major strided views & unfused zero-copy conv match."""
    batch, h_k, h_v, d_k, d_v, n_h = 2, 2, 4, 64, 64, 3
    conv_ch = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    with torch.inference_mode():
        for seq_len in (4, 22):
            q, k4, v4, g, b3 = _make_inputs(
                batch,
                seq_len,
                h_k,
                h_v,
                d_k,
                d_v,
                device=device,
                dtype=torch.bfloat16,
                seed=5300 + seq_len,
            )
            st0 = torch.randn((batch, h_v, d_k, d_v), device=device) * 0.1
            st_4d, st_5d = st0.clone(), st0.clone()
            out_4d = gated_delta_net(q, k4, v4, g, b3, state=st_4d, commit=True)
            out_5d, l_5d = record_triton_launches(
                lambda q_=q, k_=k4, v_=v4, g_=g, b_=b3, s_=st_5d: gated_delta_net(
                    q_, k_.unsqueeze(3), v_.unsqueeze(3), g_, b_.unsqueeze(3), state=s_, commit=True
                )
            )
            if seq_len < 16:
                assert l_5d == ["gdn_recurrent_kernel"], l_5d
            assert torch.equal(out_4d, out_5d)
            assert torch.equal(st_4d, st_5d)

            kv = torch.randn(
                (batch, seq_len, n_h, h_k, d_k), device=device, dtype=torch.bfloat16
            ).transpose(2, 3)
            vv = torch.randn(
                (batch, seq_len, n_h, h_v, d_v), device=device, dtype=torch.bfloat16
            ).transpose(2, 3)
            bv = torch.sigmoid(torch.randn((batch, seq_len, n_h, h_v), device=device)).transpose(
                2, 3
            )
            assert not kv.is_contiguous()
            assert not vv.is_contiguous()
            assert not bv.is_contiguous()
            _assert_gdn_parity((q, kv, vv, g, bv), state=st0.clone(), commit=True, tol=(5e-2, 6e-2))
            conv_s: _ConvPack = (
                torch.randn((conv_ch, 4), device=device, dtype=torch.bfloat16) * 0.2,
                torch.randn((conv_ch,), device=device, dtype=torch.bfloat16) * 0.05,
                torch.randn((batch, 8, conv_ch), device=device, dtype=torch.bfloat16) * 0.2,
                torch.tensor([1, 5], device=device, dtype=torch.int32),
            )
            _assert_gdn_parity(
                (q, kv, vv, g, bv), state=st0.clone(), conv=conv_s, commit=True, tol=(5e-2, 6e-2)
            )

        # Unfused asymmetric conv fallback (dilation=2, activation=None) + zero-copy data_ptr check.
        qkv = torch.randn((batch, 4, conv_ch), device=device, dtype=torch.bfloat16) * 0.5
        qu, ku, vu = _split_qkv_views(qkv, h_k, h_v, d_k, d_v, n_h=n_h)
        gu = -torch.nn.functional.softplus(torch.randn((batch, 4, h_v), device=device)) * 0.25
        bu = torch.sigmoid(torch.randn((batch, 4, h_v, n_h), device=device))
        conv_u: _ConvPack = (
            torch.randn((conv_ch, 4), device=device, dtype=torch.bfloat16) * 0.2,
            None,
            torch.randn((batch, 7, conv_ch), device=device, dtype=torch.bfloat16) * 0.2,
            torch.tensor([1, 4], device=device, dtype=torch.int32),
        )
        launched, conv_ptrs = [], []
        jit_cls = triton.runtime.JITFunction
        orig_getitem = jit_cls.__getitem__

        def _wrapped(self: object, grid: object) -> object:
            runner = orig_getitem(self, grid)  # type: ignore[arg-type]

            def _launch(*args: object, **kwargs: object) -> object:
                name = getattr(self, "__name__", str(self))
                launched.append(name)
                if (
                    name == "causal_conv1d_step_kernel"
                    and args
                    and isinstance(args[0], torch.Tensor)
                ):
                    conv_ptrs.append(args[0].data_ptr())
                return runner(*args, **kwargs)

            return _launch

        jit_cls.__getitem__ = _wrapped  # type: ignore[method-assign]
        try:
            _assert_gdn_parity(
                (qu, ku, vu, gu, bu),
                state=torch.zeros((batch, h_v, d_k, d_v), device=device),
                conv=conv_u,
                conv_dilation=2,
                conv_activation=None,
                commit=True,
                tol=(4e-2, 4e-2),
            )
        finally:
            jit_cls.__getitem__ = orig_getitem  # type: ignore[method-assign]
        assert launched == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], launched
        assert conv_ptrs == [qkv.data_ptr()]


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_product_edge_paths_parity(device: str) -> None:
    """Cover pending decay clamping, 5-D chunked prefill + pending, and d_v=128 split-V norm."""
    batch, h_k, h_v, n_h, d_k, d_v = 2, 2, 4, 3, 128, 64

    with torch.inference_mode():
        # 1. decay_lower_bound actively binding inside pending replay (n_h=1 & n_h=3).
        for cur_nh in (1, n_h):
            q, k, v, _, beta = _make_inputs(
                batch,
                4,
                h_k,
                h_v,
                d_k,
                d_v,
                device=device,
                dtype=torch.bfloat16,
                n_h=cur_nh,
                seed=5810 + cur_nh,
            )
            _, pk, pv, _, pb = _make_inputs(
                batch,
                3,
                h_k,
                h_v,
                d_k,
                d_v,
                device=device,
                dtype=torch.bfloat16,
                n_h=cur_nh,
                seed=5820 + cur_nh,
            )
            g_mild, pg_deep = (
                torch.full((batch, 4, h_v), -0.1, device=device),
                torch.full((batch, 3, h_v), -10.0, device=device),
            )
            plen = torch.tensor([3, 2], device=device, dtype=torch.int32)
            st0 = torch.randn((batch, h_v, d_k, d_v), device=device) * 0.3
            st_act, st_unc = st0.clone(), st0.clone()
            out_act, _ = _assert_gdn_parity(
                (q, k, v, g_mild, beta),
                decay_lower_bound=-0.3,
                state=st_act,
                pend=(pk, pv, pg_deep, pb, plen),
                commit=False,
                tol=(4e-2, 5e-2),
                state_tol=(4e-2, 4e-2),
            )
            out_unc = gated_delta_net_reference(
                q,
                k,
                v,
                g_mild,
                beta,
                state=st_unc,
                pending_key=pk,
                pending_value=pv,
                pending_g=pg_deep,
                pending_beta=pb,
                pending_len=plen,
                commit=False,
            )
            assert (out_act - out_unc).abs().max().item() > 1e-2
            assert (st_act - st_unc).abs().max().item() > 1e-2

        # 2. 5-D chunked prefill (seq_len=22) combined with pending_* + update_pending=True.
        inp_pf = _make_inputs(
            batch, 22, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, n_h=n_h, seed=5830
        )
        _, pk_pf, pv_pf, pg_pf, pb_pf = _make_inputs(
            batch, 22, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, n_h=n_h, seed=5831
        )
        _assert_gdn_parity(
            inp_pf,
            decay_lower_bound=-4.0,
            state=torch.randn((batch, h_v, d_k, d_v), device=device) * 0.2,
            pend=(
                pk_pf,
                pv_pf,
                pg_pf,
                pb_pf,
                torch.tensor([3, 5], device=device, dtype=torch.int32),
            ),
            commit=False,
            update_pending=True,
            tol=(6e-2, 8e-2),
            state_tol=(4e-2, 4e-2),
            pend_tol=(0.0, 0.0),
        )

        # 3. Multi-step d_v=128 with Norm.rms(norm_before_gate=False) across decode/verify/prefill.
        nw_w = torch.randn((h_v, 128), device=device, dtype=torch.bfloat16) * 0.2 + 1.0
        for seq_w in (1, 4, 22):
            inp_w = _make_inputs(
                batch,
                seq_w,
                h_k,
                h_v,
                d_k,
                128,
                device=device,
                dtype=torch.bfloat16,
                n_h=n_h,
                seed=5840 + seq_w,
            )
            zw = torch.randn((batch, seq_w, h_v, 128), device=device, dtype=torch.bfloat16) * 0.5
            _assert_gdn_parity(
                inp_w,
                norm=Norm.rms(nw_w, eps=1e-5).gated(zw, gate_type="silu", norm_before_gate=False),
                state=torch.randn((batch, h_v, d_k, 128), device=device) * 0.1,
                commit=True,
                tol=(6e-2, 8e-2),
                state_tol=(4e-2, 4e-2),
            )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ring_size", [8, 7])
@pytest.mark.parametrize("kernel_size", [1, 4])
def test_gated_delta_product_mistral5_fused_conv_prefill_decode_mtp_parity(
    device: str, ring_size: int, kernel_size: int
) -> None:
    """End-to-end Mistral 5 Nano GDP flow: prefill -> decode -> MTP verify + pending replay."""
    batch, h_k, h_v, n_h, d_k, d_v = 3, 24, 24, 3, 128, 64
    conv_ch = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    gen = torch.Generator(device="cpu").manual_seed(5500 + ring_size * 10 + kernel_size)
    st_act = torch.zeros((5, h_v, d_k, d_v), device=device)
    cs_act = torch.zeros((5, ring_size, conv_ch), device=device, dtype=torch.bfloat16)
    o_norm_w = (torch.randn((h_v, d_v), generator=gen) * 0.2 + 1.0).to(
        device=device, dtype=torch.bfloat16
    )
    cw = (torch.randn((conv_ch, kernel_size), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    cb = (torch.randn((conv_ch,), generator=gen) * 0.1).to(device=device, dtype=torch.bfloat16)
    common: dict[str, Any] = {
        "a_log": (torch.randn((h_v,), generator=gen) * 0.2).to(device=device),
        "dt_bias": (torch.randn((h_v,), generator=gen) * 0.2).to(device=device),
        "decay_lower_bound": -4.0,
        "state_indices": torch.tensor([3, -1, 1], device=device, dtype=torch.int32),
    }

    def _step(seq_len: int, seed_off: int) -> tuple[_GdnInputs, Norm]:
        g_loc = torch.Generator(device="cpu").manual_seed(5600 + seed_off)
        qkv = (torch.randn((batch, seq_len, conv_ch), generator=g_loc) * 0.5).to(
            device=device, dtype=torch.bfloat16
        )
        q, k, v = _split_qkv_views(qkv, h_k, h_v, d_k, d_v, n_h=n_h)
        a = torch.randn((batch, seq_len, h_v), device=device, dtype=torch.bfloat16) * 0.5
        b = torch.randn((batch, seq_len, h_v, n_h), device=device, dtype=torch.bfloat16) * 0.5
        z = torch.randn((batch, seq_len, h_v, d_v), device=device, dtype=torch.bfloat16) * 0.5
        return (q, k, v, a, b), Norm.rms(o_norm_w, eps=1e-5).gated(
            z, gate_type="silu", norm_before_gate=False
        )

    cpos = torch.zeros((batch,), device=device, dtype=torch.int32)
    ref_bufs = {"state": st_act.clone(), "conv_state": cs_act.clone()}
    with torch.inference_mode():
        # Stage 1: Chunked prefill (T=22 crosses the 64-micro-step boundary).
        inp_pf, norm_pf = _step(22, 1)
        _assert_gdn_parity(
            inp_pf,
            norm=norm_pf,
            state=st_act,
            conv=(cw, cb, cs_act, cpos),
            commit=True,
            tol=(6e-2, 8e-2),
            state_tol=(4e-2, 4e-2),
            ref_buffers=ref_bufs,
            **common,
        )
        cpos = (cpos + 22) % ring_size

        # Stage 2: Single-token fused-conv + fused-gate decode (inline or split-V RMSNorm).
        inp_d, norm_d = _step(1, 2)
        _, ran_d = _assert_gdn_parity(
            inp_d,
            norm=norm_d,
            state=st_act,
            conv=(cw, cb, cs_act, cpos),
            commit=True,
            tol=(4e-2, 5e-2),
            state_tol=(4e-2, 4e-2),
            ref_buffers=ref_bufs,
            launches=True,
            **common,
        )
        assert ran_d in (
            ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"],
            ["causal_conv1d_step_kernel", "gdn_recurrent_kernel", "norm_kernel"],
        ), ran_d
        cpos = (cpos + 1) % ring_size

        # Stage 3: Two back-to-back 4-token MTP speculative verify rounds with update_pending=True.
        t_v = 4
        pk = torch.zeros((batch, t_v, h_k, n_h, d_k), device=device, dtype=torch.bfloat16)
        pv = torch.zeros((batch, t_v, h_v, n_h, d_v), device=device, dtype=torch.bfloat16)
        pg = torch.zeros((batch, t_v, h_v), device=device, dtype=torch.bfloat16)
        pb = torch.zeros((batch, t_v, h_v, n_h), device=device, dtype=torch.bfloat16)
        ref_bufs.update(
            pending_key=pk.clone(),
            pending_value=pv.clone(),
            pending_g=pg.clone(),
            pending_beta=pb.clone(),
        )
        for rnd, plen_vals in enumerate(([0, 0, 0], [3, 2, 4])):
            inp_v, norm_v = _step(t_v, 10 + rnd)
            _, ran_v = _assert_gdn_parity(
                inp_v,
                norm=norm_v,
                state=st_act,
                conv=(cw, cb, cs_act, cpos),
                pend=(pk, pv, pg, pb, torch.tensor(plen_vals, device=device, dtype=torch.int32)),
                commit=False,
                update_pending=True,
                tol=(4e-2, 5e-2),
                state_tol=(4e-2, 4e-2),
                pend_tol=(2e-2, 2e-2),
                pend_gate_tol=(0.0, 0.0),
                ref_buffers=ref_bufs,
                launches=True,
                **common,
            )
            assert ran_v in (
                ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"],
                ["causal_conv1d_step_kernel", "gdn_recurrent_kernel", "norm_kernel"],
            ), ran_v
            cpos = (cpos + torch.tensor([3, 2, 4], device=device, dtype=torch.int32)) % ring_size


# ---------------------------------------------------------------------------
# Consolidated opcheck, torch.compile(fullgraph=True, dynamic=True), & CUDA Graphs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_net_opcheck_all_modes(device: str) -> None:
    """Verify ``torch.library.opcheck`` across base, fused norm, conv, update_pending, and GDP."""
    torch.manual_seed(784)
    inp = _make_inputs(2, 5, 2, 4, 64, 64, device=device, dtype=torch.bfloat16)
    st = torch.zeros((2, 4, 64, 64), device=device)
    a_log, dt_bias = torch.randn(4, device=device) * 0.2, torch.randn(4, device=device) * 0.2
    nw = torch.randn(64, device=device, dtype=torch.bfloat16)
    ng = torch.randn(2, 5, 4, 64, device=device, dtype=torch.bfloat16)

    with torch.inference_mode():
        # 1. Base GDN, fused gates+norm, and norm_before_gate=False.
        _gdn_opcheck(inp, state=st.clone())
        _gdn_opcheck(
            inp,
            state=st.clone(),
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=nw,
            norm_eps=1e-6,
            norm_weight_offset=0.0,
            norm_gate=ng,
        )
        _gdn_opcheck(
            inp,
            state=st.clone(),
            norm_weight=nw,
            norm_eps=1e-5,
            norm_weight_offset=1.0,
            norm_gate=ng,
            norm_before_gate=False,
        )

        # 2. Fused conv1d (full opcheck suite on mutated state + conv_state).
        inp_c = _make_inputs(2, 1, 2, 4, 32, 32, device=device, dtype=torch.bfloat16)
        c_op = 2 * 2 * 32 + 4 * 32
        conv_c: _ConvPack = (
            torch.randn(c_op, 4, device=device, dtype=torch.bfloat16) * 0.2,
            torch.randn(c_op, device=device, dtype=torch.bfloat16) * 0.05,
            torch.zeros(2, 4, c_op, device=device, dtype=torch.bfloat16),
            torch.tensor([0, 3], device=device, dtype=torch.int32),
        )
        _gdn_opcheck(inp_c, full=True, state=torch.zeros(2, 4, 32, 32, device=device), conv=conv_c)

        # 3. Fused speculative verify update_pending=True with packed split views (full suite).
        dims = (4, 8, 64, 64)
        (qkv_s, g_s, b_s, z_s), (st_s, cs_s, pkv_s, pab_s), l_kw, nw_s = _make_spec_verify_inputs(
            2, 4, dims, device=device, dtype=torch.bfloat16, pend_cap=6, seed=4700, zero_state=True
        )
        pk_s, pv_s, pa_s, pb_s = _split_packed_pending(pkv_s, pab_s, 4, 8)
        _gdn_opcheck(
            (*_split_qkv_views(qkv_s, *dims), g_s, b_s),
            full=True,
            state=st_s.clone(),
            pend=(pk_s, pv_s, pa_s, pb_s, torch.tensor([0, 2], device=device, dtype=torch.int32)),
            conv=(
                l_kw["conv_weight"],
                l_kw["conv_bias"],
                cs_s.clone(),
                torch.tensor([0, 3], device=device, dtype=torch.int32),
            ),
            a_log=l_kw["a_log"],
            dt_bias=l_kw["dt_bias"],
            norm_weight=nw_s,
            norm_eps=1e-6,
            norm_weight_offset=0.0,
            norm_gate=z_s,
            commit=False,
            update_pending=True,
        )

        # 4. 5-D Gated DeltaProduct + conv + pending + norm_before_gate=False + decay_lower_bound.
        b_g, h_k, h_v, n_h, d_k, d_v = 2, 4, 4, 3, 128, 64
        c_gdp = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
        qg, kg, vg, _, _ = _make_inputs(
            b_g, 4, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, n_h=n_h, seed=5700
        )
        ag = torch.randn((b_g, 4, h_v), device=device, dtype=torch.bfloat16) * 0.5
        bg = torch.randn((b_g, 4, h_v, n_h), device=device, dtype=torch.bfloat16) * 0.5
        pend_g: _PendingPack = (
            torch.randn((b_g, 4, h_k, n_h, d_k), device=device, dtype=torch.bfloat16) * 0.2,
            torch.randn((b_g, 4, h_v, n_h, d_v), device=device, dtype=torch.bfloat16) * 0.2,
            torch.randn((b_g, 4, h_v), device=device, dtype=torch.bfloat16) * 0.2,
            torch.randn((b_g, 4, h_v, n_h), device=device, dtype=torch.bfloat16) * 0.2,
            torch.tensor([2, 3], device=device, dtype=torch.int32),
        )
        conv_g: _ConvPack = (
            torch.randn((c_gdp, 4), device=device, dtype=torch.bfloat16) * 0.2,
            None,
            torch.randn((b_g, 8, c_gdp), device=device, dtype=torch.bfloat16) * 0.2,
            torch.tensor([2, 5], device=device, dtype=torch.int32),
        )
        _gdn_opcheck(
            (qg, kg, vg, ag, bg),
            state=torch.randn((b_g, h_v, d_k, d_v), device=device) * 0.1,
            pend=pend_g,
            conv=conv_g,
            a_log=torch.randn(h_v, device=device) * 0.2,
            dt_bias=torch.randn(h_v, device=device) * 0.2,
            norm_weight=torch.randn((h_v, d_v), device=device, dtype=torch.bfloat16) * 0.2 + 1.0,
            norm_eps=1e-5,
            norm_weight_offset=0.0,
            norm_gate=torch.randn((b_g, 4, h_v, d_v), device=device, dtype=torch.bfloat16) * 0.5,
            commit=False,
            update_pending=True,
            norm_before_gate=False,
            decay_lower_bound=-4.0,
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_net_compile_fullgraph_dynamic_core_and_gdp(device: str) -> None:
    """Single-frame dynamic ``torch.compile`` across base GDN, fused norm, gate-first, and GDP."""
    torch.manual_seed(790)
    a_log, dt_bias = torch.randn(4, device=device) * 0.2, torch.randn(4, device=device) * 0.2
    nw64 = torch.randn(64, device=device, dtype=torch.bfloat16)
    nw128 = torch.randn(128, device=device, dtype=torch.bfloat16) * 0.2
    nw_g = torch.randn((4, 64), device=device, dtype=torch.bfloat16) * 0.2 + 1.0

    def _check_dyn(
        call_fn: Callable[..., torch.Tensor],
        shapes: tuple[tuple[int, int], ...],
        build_args: Callable[[int, int], tuple[tuple[Any, ...], torch.Tensor]],
        tol: tuple[float, float],
        st_tol: tuple[float, float] = (3e-2, 3e-2),
    ) -> None:
        compiled, counter = _compile_with_counter(lambda *xs: call_fn(gated_delta_net, *xs))
        with torch.no_grad():
            for db, dt in shapes:
                args, st_c = build_args(db, dt)
                st_r = st_c.clone()
                torch.testing.assert_close(
                    compiled(*args, st_c),
                    call_fn(gated_delta_net_reference, *args, st_r),
                    rtol=tol[0],
                    atol=tol[1],
                )
                torch.testing.assert_close(st_c, st_r, rtol=st_tol[0], atol=st_tol[1])
        assert counter.frame_count == 1

    # 1. Base GDN & 2. Fused gates + RMSNorm (batch/seq distinct from h_k=2, h_v=4).
    _check_dyn(
        lambda fn, q, k, v, g, b, st: fn(q, k, v, g, b, state=st, commit=True),
        ((3, 5), (5, 19), (6, 65)),
        lambda db, dt: (
            _make_inputs(db, dt, 2, 4, 64, 64, device=device, dtype=torch.bfloat16, seed=790 + dt),
            torch.zeros((db, 4, 64, 64), device=device),
        ),
        tol=(3e-2, 3e-2),
    )
    _check_dyn(
        lambda fn, q, k, v, a, b, ng, st: fn(
            q,
            k,
            v,
            a,
            b,
            a_log=a_log,
            dt_bias=dt_bias,
            norm=Norm.rms(nw64, eps=1e-6).gated(ng, gate_type="silu"),
            state=st,
            commit=True,
        ),
        ((3, 5), (5, 19), (6, 65)),
        lambda db, dt: (
            (
                *_make_inputs(
                    db, dt, 2, 4, 64, 64, device=device, dtype=torch.bfloat16, seed=820 + dt
                )[:3],
                torch.randn((db, dt, 4), device=device, dtype=torch.bfloat16),
                torch.randn((db, dt, 4), device=device, dtype=torch.bfloat16),
                torch.randn((db, dt, 4, 64), device=device, dtype=torch.bfloat16),
            ),
            torch.zeros((db, 4, 64, 64), device=device),
        ),
        tol=(5e-2, 1e-1),
    )

    # 3. norm_before_gate=False across recurrent & chunked.
    _check_dyn(
        lambda fn, q, k, v, g, b, ng, st: fn(
            q,
            k,
            v,
            g,
            b,
            norm=Norm.rms(nw128, weight_offset=1.0).gated(
                ng, gate_type="silu", norm_before_gate=False
            ),
            state=st,
            commit=True,
        ),
        ((3, 5), (5, 20)),
        lambda db, dt: (
            (
                *_make_inputs(
                    db, dt, 2, 4, 64, 128, device=device, dtype=torch.bfloat16, seed=4960 + dt
                ),
                torch.randn((db, dt, 4, 128), device=device, dtype=torch.bfloat16) * 1.5,
            ),
            torch.zeros((db, 4, 64, 128), device=device),
        ),
        tol=(5e-2, 8e-2),
    )

    # 4. 5-D Gated DeltaProduct + decay_lower_bound + norm_before_gate=False.
    _check_dyn(
        lambda fn, q, k, v, a, b, ng, st: fn(
            q,
            k,
            v,
            a,
            b,
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=-4.0,
            norm=Norm.rms(nw_g, eps=1e-5).gated(ng, gate_type="silu", norm_before_gate=False),
            state=st,
            commit=True,
        ),
        ((5, 7), (3, 22), (2, 65)),
        lambda db, dt: (
            (
                *_make_inputs(
                    db,
                    dt,
                    4,
                    4,
                    128,
                    64,
                    device=device,
                    dtype=torch.bfloat16,
                    n_h=3,
                    seed=5710 + dt,
                )[:3],
                torch.randn((db, dt, 4), device=device, dtype=torch.bfloat16) * 0.5,
                torch.randn((db, dt, 4, 3), device=device, dtype=torch.bfloat16) * 0.5,
                torch.randn((db, dt, 4, 64), device=device, dtype=torch.bfloat16) * 0.5,
            ),
            torch.zeros((db, 4, 128, 64), device=device),
        ),
        tol=(6e-2, 8e-2),
        st_tol=(4e-2, 4e-2),
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_net_compile_fullgraph_dynamic_conv_and_update_pending(device: str) -> None:
    """Single-frame dynamic ``torch.compile`` for fused conv1d and ``update_pending=True``."""
    torch.manual_seed(1999)
    h_k, h_v, d_k, d_v = 8, 16, 128, 128
    c_dim = 2 * h_k * d_k + h_v * d_v
    conv_base: dict[str, Any] = {
        "a_log": torch.randn(h_v, device=device) * 0.2,
        "dt_bias": torch.randn(h_v, device=device) * 0.1,
        "conv_weight": torch.randn(c_dim, 4, device=device, dtype=torch.bfloat16) * 0.2,
        "conv_bias": torch.randn(c_dim, device=device, dtype=torch.bfloat16) * 0.05,
    }

    def _run_conv(
        fn: Callable[..., torch.Tensor],
        q_: torch.Tensor,
        k_: torch.Tensor,
        v_: torch.Tensor,
        a_: torch.Tensor,
        b_: torch.Tensor,
        st_: torch.Tensor,
        cs_: torch.Tensor,
        pos_: torch.Tensor,
    ) -> torch.Tensor:
        return fn(q_, k_, v_, a_, b_, state=st_, conv_state=cs_, conv_state_pos=pos_, **conv_base)

    c_conv, cnt_conv = _compile_with_counter(lambda *xs: _run_conv(gated_delta_net, *xs))
    with torch.inference_mode():
        for idx, (db, dt) in enumerate(((2, 3), (3, 2), (1, 1))):
            qd, kd, vd, gd, bd = _make_inputs(
                db, dt, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16
            )
            assert gd is not None
            st_d = torch.zeros(db, h_v, d_k, d_v, device=device)
            cs_d = torch.zeros(db, 8, c_dim, device=device, dtype=torch.bfloat16)
            pos_d = torch.zeros(db, device=device, dtype=torch.int32)
            st_r, cs_r = st_d.clone(), cs_d.clone()
            dyn_all = (qd, kd, vd, gd, bd, st_d, cs_d, pos_d)
            if idx < 2:
                for t_m in dyn_all:
                    torch._dynamo.mark_dynamic(t_m, 0)
                for t_m in dyn_all[:5]:
                    torch._dynamo.mark_dynamic(t_m, 1)
            torch.testing.assert_close(
                c_conv(*dyn_all),
                _run_conv(gated_delta_net_reference, qd, kd, vd, gd, bd, st_r, cs_r, pos_d),
                atol=2e-2,
                rtol=2e-2,
            )
            assert torch.equal(cs_d, cs_r)
            if idx == 1:
                assert cnt_conv.frame_count == 1

    dims = (4, 8, 64, 64)
    _, _, l_kw, norm_w = _make_spec_verify_inputs(
        2, 4, dims, device=device, dtype=torch.bfloat16, pend_cap=6, seed=4700
    )

    def _run_ver(fn: Callable[..., torch.Tensor], *xs: Any) -> torch.Tensor:
        q_, k_, v_, a_, b_, z_, st_, cs_, cp_, pkv_, pab_, pl_ = xs
        pk_, pv_ = pkv_.split((4, 8), dim=2)
        pg_, pb_ = pab_.split((8, 8), dim=2)
        return fn(
            q_,
            k_,
            v_,
            a_,
            b_,
            norm=Norm.rms(norm_w, eps=1e-6).gated(z_),
            state=st_,
            conv_state=cs_,
            conv_state_pos=cp_,
            pending_key=pk_,
            pending_value=pv_,
            pending_g=pg_,
            pending_beta=pb_,
            pending_len=pl_,
            commit=False,
            update_pending=True,
            **l_kw,
        )

    c_ver, cnt_ver = _compile_with_counter(lambda *xs: _run_ver(gated_delta_net, *xs))
    with torch.inference_mode():
        for idx, (db, dt) in enumerate(((2, 4), (3, 6), (1, 1))):
            (qkv_d, a_d, b_d, z_d), (st_d, cs_d, pkv_d, pab_d), _, _ = _make_spec_verify_inputs(
                db, dt, dims, device=device, dtype=torch.bfloat16, pend_cap=8, seed=4710 + idx
            )
            q_d, k_d, v_d = _split_qkv_views(qkv_d, *dims)
            cp_d = torch.zeros(db, device=device, dtype=torch.int32)
            pl_d = torch.full((db,), 2, device=device, dtype=torch.int32)
            st_r, cs_r, pkv_r, pab_r = st_d.clone(), cs_d.clone(), pkv_d.clone(), pab_d.clone()
            args = (q_d, k_d, v_d, a_d, b_d, z_d, st_d, cs_d, cp_d, pkv_d, pab_d, pl_d)
            if idx < 2:
                for t_m in args:
                    torch._dynamo.mark_dynamic(t_m, 0)
                for t_m in args[:6]:
                    torch._dynamo.mark_dynamic(t_m, 1)
            out_c = c_ver(*args)
            out_r = _run_ver(
                gated_delta_net_reference,
                q_d,
                k_d,
                v_d,
                a_d,
                b_d,
                z_d,
                st_r,
                cs_r,
                cp_d,
                pkv_r,
                pab_r,
                pl_d,
            )
            for act, ref in ((out_c, out_r), (st_d, st_r), (pkv_d, pkv_r), (pab_d, pab_r)):
                torch.testing.assert_close(act, ref, atol=2.5e-2, rtol=2.5e-2)
            assert torch.equal(cs_d, cs_r)
            if idx == 1:
                assert cnt_ver.frame_count == 1


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("seq_len", [4, 70], ids=["recurrent", "chunked"])
def test_gated_delta_net_cudagraph_and_noncurrent_device(seq_len: int) -> None:
    q, k, v, g, beta = _make_inputs(2, seq_len, 2, 6, 128, 128, device="cuda", dtype=torch.bfloat16)
    assert g is not None
    state = torch.zeros((2, 6, 128, 128), device="cuda")
    st_init = torch.randn_like(state) * 0.1

    with torch.inference_mode():
        graph, cg_out, _ = _capture_cudagraph(
            lambda: gated_delta_net(q, k, v, g, beta, state=state, commit=True),
            lambda: state.copy_(st_init),
        )
        q2, k2, v2, g2, b2 = _make_inputs(
            2, seq_len, 2, 6, 128, 128, device="cuda", dtype=torch.bfloat16, seed=811 + seq_len
        )
        assert g2 is not None
        for dst, src in ((q, q2), (k, k2), (v, v2), (g, g2), (beta, b2), (state, st_init)):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        ref_st = st_init.clone()
        torch.testing.assert_close(
            cg_out,
            gated_delta_net_reference(q2, k2, v2, g2, b2, state=ref_st, commit=True),
            rtol=3e-2,
            atol=3e-2,
        )
        torch.testing.assert_close(state, ref_st, rtol=3e-2, atol=3e-2)

    if seq_len == 4 and torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            dev1 = torch.device("cuda", 1)
            inp1 = _make_inputs(
                2, 20, 2, 4, 64, 64, device="cuda:1", dtype=torch.bfloat16, seed=812
            )
            with torch.inference_mode():
                o1, _ = _assert_gdn_parity(
                    inp1, state=torch.zeros((2, 4, 64, 64), device=dev1), commit=True
                )
            assert (torch.cuda.current_device(), o1.device) == (0, dev1)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("seq_len", [1, 4, 20], ids=["decode", "mtp", "chunked"])
def test_gated_delta_net_fused_pending_and_norm_cudagraph(seq_len: int) -> None:
    """Verify CUDA Graph replay for fused pending+norm (and gate-first sigmoid at T=4)."""
    batch, h_k, h_v, d_k, d_v = 2, 2, 4, 128, 128
    q, k, v, _, _ = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device="cuda", dtype=torch.bfloat16, seed=940 + seq_len
    )
    pk, _, pv, _, _ = _make_inputs(
        batch, 3, h_k, h_v, d_k, d_v, device="cuda", dtype=torch.bfloat16, seed=950 + seq_len
    )
    gen = torch.Generator(device="cpu").manual_seed(960 + seq_len)
    a = torch.randn((batch, seq_len, h_v), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    b = torch.randn((batch, seq_len, h_v), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    pa = torch.randn((batch, 3, h_v), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    pb = torch.randn((batch, 3, h_v), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    a_log = (torch.randn((h_v,), generator=gen) * 0.2).to(device="cuda")
    dt_bias = (torch.randn((h_v,), generator=gen) * 0.2).to(device="cuda")
    nw = torch.randn((d_v,), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    ng = torch.randn((batch, seq_len, h_v, d_v), generator=gen).to(
        device="cuda", dtype=torch.bfloat16
    )
    pend: _PendingPack = (pk, pv, pa, pb, torch.tensor([2, 1], device="cuda", dtype=torch.int32))
    slots = torch.tensor([2, -1], device="cuda", dtype=torch.int32)
    st_init = (torch.randn((4, h_v, d_k, d_v), generator=gen) * 0.1).to(device="cuda")
    kw: dict[str, Any] = {
        "a_log": a_log,
        "dt_bias": dt_bias,
        "norm": Norm.rms(nw).gated(ng),
        "state_indices": slots,
        "commit": True,
    }

    with torch.inference_mode():
        st_act = st_init.clone()
        exp_out, _ = _assert_gdn_parity((q, k, v, a, b), state=st_act, pend=pend, **kw)
        torch.testing.assert_close(st_act[[0, 1, 3]], st_init[[0, 1, 3]])

        st_cg = st_init.clone()
        graph, cg_out, _ = _capture_cudagraph(
            lambda: gated_delta_net(q, k, v, a, b, state=st_cg, **_unpack_gdn_kw(kw, pend=pend)),
            lambda: st_cg.copy_(st_init),
        )
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(cg_out, exp_out, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(st_cg, st_act, rtol=3e-2, atol=3e-2)

        if seq_len == 4:
            norm_nbg = Norm.rms(nw, weight_offset=1.0).gated(
                ng, gate_type="sigmoid", norm_before_gate=False
            )
            nbg_kw = {"a_log": a_log, "dt_bias": dt_bias, "norm": norm_nbg, "commit": True}
            st_nbg, st_ref = st_init[:batch].clone(), st_init[:batch].clone()
            g_nbg, o_nbg, _ = _capture_cudagraph(
                lambda: gated_delta_net(q, k, v, a, b, state=st_nbg, **nbg_kw),
                lambda: st_nbg.copy_(st_init[:batch]),
            )
            g_nbg.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(
                o_nbg,
                gated_delta_net_reference(q, k, v, a, b, state=st_ref, **nbg_kw),
                rtol=3e-2,
                atol=3e-2,
            )
            torch.testing.assert_close(st_nbg, st_ref, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_product_cudagraph(device: str) -> None:
    """Verify single-graph CUDA Graph capture & replay for 4-token MTP GDP verify."""
    batch, h_k, h_v, n_h, d_k, d_v = 2, 4, 4, 3, 128, 64
    c_ch = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    q, k, v, _, _ = _make_inputs(
        batch, 4, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, n_h=n_h, seed=5750
    )
    a = torch.randn((batch, 4, h_v), device=device, dtype=torch.bfloat16) * 0.5
    b = torch.randn((batch, 4, h_v, n_h), device=device, dtype=torch.bfloat16) * 0.5
    nw = torch.randn((h_v, d_v), device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    ng = torch.randn((batch, 4, h_v, d_v), device=device, dtype=torch.bfloat16) * 0.5
    kw: dict[str, Any] = {
        "a_log": torch.randn(h_v, device=device) * 0.2,
        "dt_bias": torch.randn(h_v, device=device) * 0.2,
        "decay_lower_bound": -4.0,
        "norm": Norm.rms(nw, eps=1e-5).gated(ng, gate_type="silu", norm_before_gate=False),
        "pending_len": torch.tensor([2, 3], device=device, dtype=torch.int32),
        "commit": False,
        "update_pending": True,
        "conv_weight": torch.randn((c_ch, 4), device=device, dtype=torch.bfloat16) * 0.2,
        "conv_state_pos": torch.tensor([2, 5], device=device, dtype=torch.int32),
    }
    inits = (
        torch.randn((batch, h_v, d_k, d_v), device=device) * 0.1,
        torch.randn((batch, 8, c_ch), device=device, dtype=torch.bfloat16) * 0.2,
        torch.randn((batch, 4, h_k, n_h, d_k), device=device, dtype=torch.bfloat16) * 0.2,
        torch.randn((batch, 4, h_v, n_h, d_v), device=device, dtype=torch.bfloat16) * 0.2,
        torch.randn((batch, 4, h_v), device=device, dtype=torch.bfloat16) * 0.2,
        torch.randn((batch, 4, h_v, n_h), device=device, dtype=torch.bfloat16) * 0.2,
    )
    cg, ref = tuple(t.clone() for t in inits), tuple(t.clone() for t in inits)

    def _call(fn: Callable[..., torch.Tensor], bufs: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return fn(
            q,
            k,
            v,
            a,
            b,
            state=bufs[0],
            conv_state=bufs[1],
            pending_key=bufs[2],
            pending_value=bufs[3],
            pending_g=bufs[4],
            pending_beta=bufs[5],
            **kw,
        )

    def _reset() -> None:
        for d, s in zip(cg, inits, strict=True):
            d.copy_(s)

    with torch.inference_mode():
        graph, cg_out, _ = _capture_cudagraph(lambda: _call(gated_delta_net, cg), _reset)
        graph.replay()
        torch.cuda.synchronize()
        ref_out = _call(gated_delta_net_reference, ref)
        torch.testing.assert_close(cg_out, ref_out, rtol=4e-2, atol=5e-2)
        torch.testing.assert_close(cg[0], ref[0], rtol=4e-2, atol=4e-2)
        assert torch.equal(cg[1], ref[1])
        torch.testing.assert_close(cg[2], ref[2], rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(cg[3], ref[3], rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(("ring_size", "commit"), [(4, False), (4, True), (16, True)])
def test_gdn_fused_conv_speculative_cudagraph_multi_step_replay(
    device: str, ring_size: int, commit: bool
) -> None:
    """Multi-step CUDA Graph replay for speculative fused conv (ring 4 & 16, commit False/True)."""
    torch.manual_seed(3550 + ring_size * 3 + int(commit))
    dims, seq_len = (8, 16, 128, 128), 6
    h_k, h_v, d_k, d_v = dims
    c_dim = 2 * h_k * d_k + h_v * d_v
    norm_w = torch.randn(d_v, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    shared_kw: dict[str, Any] = {
        "a_log": torch.randn(h_v, device=device) * 0.2,
        "dt_bias": torch.randn(h_v, device=device) * 0.1,
        "commit": commit,
        "conv_weight": torch.randn(c_dim, 4, device=device, dtype=torch.bfloat16) * 0.2,
        "conv_bias": torch.randn(c_dim, device=device, dtype=torch.bfloat16) * 0.05,
    }

    with torch.inference_mode():
        static_qkv = torch.zeros(1, seq_len, c_dim, device=device, dtype=torch.bfloat16)
        static_a = torch.zeros(1, seq_len, h_v, device=device)
        static_b = torch.zeros(1, seq_len, h_v, device=device)
        static_z = torch.zeros(1, seq_len, h_v, d_v, device=device, dtype=torch.bfloat16)
        static_st = torch.randn(1, h_v, d_k, d_v, device=device) * 0.1
        static_cs = torch.randn(1, ring_size, c_dim, device=device, dtype=torch.bfloat16) * 0.1
        static_pos = torch.zeros(1, device=device, dtype=torch.int32)
        st_init, cs_init = static_st.clone(), static_cs.clone()

        def _call(
            fn: Callable[..., torch.Tensor], st: torch.Tensor, cs: torch.Tensor
        ) -> torch.Tensor:
            return fn(
                *_split_qkv_views(static_qkv, *dims),
                static_a,
                static_b,
                norm=Norm.rms(norm_w, eps=1e-6).gated(static_z),
                state=st,
                conv_state=cs,
                conv_state_pos=static_pos,
                **shared_kw,
            )

        def _reset() -> None:
            static_st.copy_(st_init)
            static_cs.copy_(cs_init)
            static_pos.zero_()

        graph, static_out, _ = _capture_cudagraph(
            lambda: _call(gated_delta_net, static_st, static_cs), _reset
        )
        ref_st, ref_cs = st_init.clone(), cs_init.clone()
        for step in range(4):
            torch.manual_seed(3600 + step)
            for buf in (static_qkv, static_a, static_b, static_z):
                buf.copy_(torch.randn_like(buf) * 0.25)
            static_pos.fill_(step * seq_len if commit else 0)
            graph.replay()
            torch.testing.assert_close(
                static_out, _call(gated_delta_net_reference, ref_st, ref_cs), atol=2e-2, rtol=2e-2
            )
            if not commit:
                assert torch.equal(static_st, st_init)
                assert torch.equal(static_cs, cs_init)
        torch.testing.assert_close(static_st, ref_st, atol=2e-2, rtol=2e-2)
        assert torch.equal(static_cs, ref_cs)


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_fused_conv_m1_single_graph_replay(device: str) -> None:
    """Verify M=1 single-graph 8-step conv ring replay vs unfused conv + GDN."""
    dims = (8, 16, 128, 128)
    h_k, h_v, d_k, d_v = dims
    c_dim = 2 * h_k * d_k + h_v * d_v
    _, _, layer_kw, _ = _make_spec_verify_inputs(
        1, 1, dims, device=device, dtype=torch.bfloat16, pend_cap=1, seed=2050
    )
    with torch.inference_mode():
        m1_qkv = torch.zeros(1, 1, c_dim, device=device, dtype=torch.bfloat16)
        m1_a = torch.zeros(1, 1, h_v, device=device, dtype=torch.bfloat16)
        m1_b = torch.zeros(1, 1, h_v, device=device, dtype=torch.bfloat16)
        m1_st = torch.zeros(1, h_v, d_k, d_v, device=device)
        m1_cs = torch.zeros(1, 4, c_dim, device=device, dtype=torch.bfloat16)
        m1_pos = torch.zeros(1, device=device, dtype=torch.int32)

        def _reset_m1() -> None:
            for t in (m1_st, m1_cs, m1_pos):
                t.zero_()

        g_m1, o_m1, _ = _capture_cudagraph(
            lambda: gated_delta_net(
                *_split_qkv_views(m1_qkv, *dims),
                m1_a,
                m1_b,
                state=m1_st,
                conv_state=m1_cs,
                conv_state_pos=m1_pos,
                **layer_kw,
            ),
            _reset_m1,
        )
        r_st, r_cs = torch.zeros_like(m1_st), torch.zeros_like(m1_cs)
        for step in range(8):
            torch.manual_seed(2100 + step)
            for buf in (m1_qkv, m1_a, m1_b):
                buf.copy_(torch.randn_like(buf) * 0.3)
            m1_pos.fill_(step)
            g_m1.replay()
            qkv_c = causal_conv1d(
                m1_qkv,
                layer_kw["conv_weight"],
                layer_kw["conv_bias"],
                activation="silu",
                conv_state=r_cs,
                conv_state_pos=m1_pos,
            )
            o_ref = gated_delta_net(
                *_split_qkv_views(qkv_c, *dims),
                m1_a,
                m1_b,
                a_log=layer_kw["a_log"],
                dt_bias=layer_kw["dt_bias"],
                state=r_st,
            )
            torch.testing.assert_close(o_m1, o_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(m1_st, r_st, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_speculative_verify_graph_workspace_cudagraph(device: str) -> None:
    """Verify fused speculative verify in GraphWorkspace + CUDAGraph wraps 4-slot ring cleanly."""
    batch, dims, seq_len = 2, (8, 16, 128, 128), 6
    h_k, h_v, _, _ = dims
    (static_qkv, static_a, static_b, static_z), states, layer_kw, norm_w = _make_spec_verify_inputs(
        batch, seq_len, dims, device=device, dtype=torch.bfloat16, pend_cap=seq_len, seed=4500
    )
    static_state, static_conv, static_pkv, static_pab = states
    shared_kw: dict[str, Any] = {**layer_kw, "commit": False, "update_pending": True}

    with torch.inference_mode():
        static_pos = torch.zeros(batch, device=device, dtype=torch.int32)
        static_plen = torch.zeros(batch, device=device, dtype=torch.int32)
        inits = tuple(t.clone() for t in states)

        def _reset_ws() -> None:
            for dst, src in zip(states, inits, strict=True):
                dst.copy_(src)
            static_pos.zero_()
            static_plen.zero_()

        def _call_ws(
            fn: Callable[..., torch.Tensor],
            st: torch.Tensor,
            cs: torch.Tensor,
            pkv: torch.Tensor,
            pab: torch.Tensor,
        ) -> torch.Tensor:
            pk, pv, pa, pb = _split_packed_pending(pkv, pab, h_k, h_v)
            return fn(
                *_split_qkv_views(static_qkv, *dims),
                static_a,
                static_b,
                norm=Norm.rms(norm_w, eps=1e-6).gated(static_z),
                state=st,
                conv_state=cs,
                conv_state_pos=static_pos,
                pending_key=pk,
                pending_value=pv,
                pending_g=pa,
                pending_beta=pb,
                pending_len=static_plen,
                **shared_kw,
            )

        workspace = GraphWorkspace(device)
        graph, static_out, ran = _capture_cudagraph(
            lambda: _call_ws(gated_delta_net, static_state, static_conv, static_pkv, static_pab),
            _reset_ws,
            workspace=workspace,
            launches=True,
        )
        assert ran[:2] == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], ran

        ref_st, ref_cs, ref_pkv, ref_pab = (src.clone() for src in inits)
        pos_cursor, prev_acc = [0, 3], [0, 0]
        for step in range(10):
            torch.manual_seed(4600 + step)
            for buf in (static_qkv, static_a, static_b, static_z):
                buf.copy_(torch.randn_like(buf) * 0.2)
            static_pos.copy_(torch.tensor(pos_cursor, device=device, dtype=torch.int32))
            static_plen.copy_(torch.tensor(prev_acc, device=device, dtype=torch.int32))
            graph.replay()
            torch.cuda.synchronize()
            ref_out = _call_ws(gated_delta_net_reference, ref_st, ref_cs, ref_pkv, ref_pab)
            for act, ref in (
                (static_out, ref_out),
                (static_state, ref_st),
                (static_pkv, ref_pkv),
                (static_pab, ref_pab),
            ):
                torch.testing.assert_close(act, ref, atol=2.5e-2, rtol=2.5e-2)
            assert torch.equal(static_conv, ref_cs)
            prev_acc = [step % (seq_len + 1), (step * 2 + 1) % (seq_len + 1)]
            pos_cursor = [pos_cursor[0] + prev_acc[0], pos_cursor[1] + prev_acc[1]]
        assert torch.equal(workspace._slab, torch.zeros_like(workspace._slab))


def test_allow_neg_eigval_validation_and_meta_tracing() -> None:
    """Validate allow_neg_eigval type checks and meta tracing without mutating state."""
    q, k, v = _meta(2, 4, 2, 64), _meta(2, 4, 2, 3, 64), _meta(2, 4, 4, 3, 64)
    g, b, a_log = _meta(2, 4, 4), _meta(2, 4, 4, 3), _meta(4, dtype=torch.float32)

    assert gated_delta_net(q, k, v, g, b, a_log=a_log, allow_neg_eigval=True).shape == (2, 4, 4, 64)
    g_m, b_m = softplus_decay_gates(g, b[..., 0], a_log, allow_neg_eigval=True)
    assert g_m.shape == (2, 4, 4)
    assert b_m.shape == (2, 4, 4)

    for bad in (1, 0, None, "true"):
        with pytest.raises(TypeError, match="allow_neg_eigval must be a bool"):
            gated_delta_net(q, k, v, g, b, allow_neg_eigval=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="allow_neg_eigval must be a bool"):
            softplus_decay_gates(g, b[..., 0], a_log, allow_neg_eigval=bad)  # type: ignore[arg-type]

    st_c = torch.randn((1, 4, 64, 64), dtype=torch.float32)
    st_before = st_c.clone()
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        gated_delta_net(
            torch.randn((1, 2, 2, 64), dtype=torch.bfloat16),
            torch.randn((1, 2, 2, 64), dtype=torch.bfloat16),
            torch.randn((1, 2, 4, 64), dtype=torch.bfloat16),
            None,
            torch.randn((1, 2, 4), dtype=torch.float32),
            allow_neg_eigval=True,
            state=st_c,
        )
    assert torch.equal(st_c, st_before)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("n_h", "seq_len"), [(1, 1), (1, 4), (1, 65), (3, 1), (3, 4), (3, 22), (3, 65)]
)
def test_gated_delta_net_allow_neg_eigval_parity(device: str, n_h: int, seq_len: int) -> None:
    """Verify allow_neg_eigval=True (2x beta) on fused, precomputed, and stateless-decay paths."""
    seed = 6100 + n_h * 13 + seq_len
    torch.manual_seed(seed)
    batch, h_k, h_v, d_k, d_v = 2, 2, 4, 128, 64
    q, k, v, _, beta = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, n_h=n_h, seed=seed
    )
    a_raw = torch.randn((batch, seq_len, h_v), device=device, dtype=torch.bfloat16) * 0.5
    b_raw = torch.randn(beta.shape, device=device, dtype=torch.bfloat16) + 1.0
    a_log = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    st0 = torch.randn((batch, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.2

    with torch.inference_mode():
        st_act = st0.clone()
        out_act, launched = _assert_gdn_parity(
            (q, k, v, a_raw, b_raw),
            tol=(5e-2, 6e-2),
            launches=True,
            state=st_act,
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=-4.0,
            allow_neg_eigval=True,
            commit=True,
        )
        if seq_len < GDN_CHUNK_MIN_SEQ_LEN:
            assert launched == ["gdn_recurrent_kernel"], launched
        else:
            assert "gdn_chunk_kkt_cumsum_kernel" in launched, launched
            assert "gdn_chunk_wy_kernel" in launched, launched

        st_1x = st0.clone()
        out_1x = gated_delta_net_reference(
            q, k, v, a_raw, b_raw, a_log=a_log, dt_bias=dt_bias, decay_lower_bound=-4.0, state=st_1x
        )
        assert (out_act - out_1x).abs().max().item() > 1e-2
        assert (st_act - st_1x).abs().max().item() > 1e-2

        g_pre = -torch.rand((batch, seq_len, h_v), device=device, dtype=torch.float32) * 0.5
        for cur_g in (g_pre, None):
            _assert_gdn_parity(
                (q, k, v, cur_g, beta),
                tol=(5e-2, 6e-2),
                state=st0.clone(),
                allow_neg_eigval=True,
            )


@pytest.mark.parametrize("device", _DEVICES)
def test_allow_neg_eigval_conv_pending_and_wy(device: str) -> None:
    """Verify fused conv+pending replay, chunked+pending bridge, and adversarial beta~2 WY."""
    batch, h_k, h_v, n_h, d_k, d_v = 2, 2, 4, 3, 128, 64
    conv_ch = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    torch.manual_seed(6200)

    q, k, v, _, _ = _make_inputs(
        batch, 4, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, n_h=n_h, seed=6201
    )
    a = torch.randn((batch, 4, h_v), device=device, dtype=torch.bfloat16) * 0.5
    b = torch.randn((batch, 4, h_v, n_h), device=device, dtype=torch.bfloat16) + 0.8
    a_log = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    cw = torch.randn((conv_ch, 4), device=device, dtype=torch.bfloat16) * 0.2
    cs = torch.randn((batch, 8, conv_ch), device=device, dtype=torch.bfloat16) * 0.2
    cpos = torch.tensor([1, 3], device=device, dtype=torch.int32)
    st0 = torch.randn((batch, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.2
    pk0 = torch.randn((batch, 4, h_k, n_h, d_k), device=device, dtype=torch.bfloat16) * 0.2
    pv0 = torch.randn((batch, 4, h_v, n_h, d_v), device=device, dtype=torch.bfloat16) * 0.2
    pg0 = torch.randn((batch, 4, h_v), device=device, dtype=torch.bfloat16) * 0.5
    pb0 = torch.randn((batch, 4, h_v, n_h), device=device, dtype=torch.bfloat16) + 0.8
    plen = torch.tensor([2, 3], device=device, dtype=torch.int32)

    with torch.inference_mode():
        # 1. Conv + pending replay + update_pending stores unscaled raw b.
        pb_a = pb0.clone()
        _, launched = _assert_gdn_parity(
            (q, k, v, a, b),
            conv=(cw, None, cs.clone(), cpos),
            pend=(pk0.clone(), pv0.clone(), pg0.clone(), pb_a, plen),
            tol=(5e-2, 6e-2),
            state_tol=(4e-2, 4e-2),
            pend_tol=(2e-2, 2e-2),
            pend_gate_tol=(0.0, 0.0),
            launches=True,
            state=st0.clone(),
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=-4.0,
            allow_neg_eigval=True,
            commit=False,
            update_pending=True,
        )
        assert launched == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], launched
        assert torch.equal(pb_a[:, :4], b)

        # 2. Adversarial Householder reflection (all-positive keys, beta ~ 2.0, g=None) in chunk WY.
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            gen = torch.Generator(device="cpu").manual_seed(6210)
            q_p = torch.rand((1, 64, 2, 64), generator=gen).to(device=device, dtype=dt)
            k_p = torch.rand((1, 64, 2, 64), generator=gen).to(device=device, dtype=dt)
            v_p = torch.randn((1, 64, 4, 64), generator=gen).to(device=device, dtype=dt)
            b_hi = torch.full((1, 64, 4), 0.999, device=device, dtype=torch.float32)
            tol = (6e-2, 8e-2) if dt is torch.bfloat16 else _gdn_tol(dt)
            _assert_gdn_parity((q_p, k_p, v_p, None, b_hi), tol=tol, allow_neg_eigval=True)

        # 3. Chunked prefill + pending replay bridge (seq_len=20, state_indices=None).
        q20, k20, v20, _, _ = _make_inputs(
            batch, 20, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, n_h=n_h, seed=6215
        )
        a20 = torch.randn((batch, 20, h_v), device=device, dtype=torch.bfloat16) * 0.5
        b20 = torch.randn((batch, 20, h_v, n_h), device=device, dtype=torch.bfloat16) + 0.5
        _, bridge_launched = _assert_gdn_parity(
            (q20, k20, v20, a20, b20),
            pend=(pk0, pv0, pg0, pb0, plen),
            tol=(6e-2, 8e-2),
            state_tol=(4e-2, 4e-2),
            launches=True,
            state=st0.clone(),
            a_log=a_log,
            dt_bias=dt_bias,
            allow_neg_eigval=True,
            commit=True,
        )
        assert "gdn_recurrent_kernel" in bridge_launched, bridge_launched
        assert "gdn_chunk_wy_kernel" in bridge_launched, bridge_launched


@pytest.mark.parametrize("device", _DEVICES)
def test_allow_neg_eigval_opcheck_and_compile(device: str) -> None:
    """Verify opcheck and single-graph dynamic torch.compile for allow_neg_eigval=True."""
    batch, h_k, h_v, n_h, d_k, d_v = 2, 2, 4, 3, 128, 64
    torch.manual_seed(6220)
    q, k, v, _, _ = _make_inputs(
        batch, 4, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, n_h=n_h, seed=6221
    )
    a = torch.randn((batch, 4, h_v), device=device, dtype=torch.bfloat16) * 0.5
    b = torch.randn((batch, 4, h_v, n_h), device=device, dtype=torch.bfloat16) + 0.8
    a_log = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    st0 = torch.randn((batch, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.2

    with torch.inference_mode():
        _gdn_opcheck(
            (q, k, v, a, b),
            full=True,
            state=st0.clone(),
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=-4.0,
            allow_neg_eigval=True,
        )
        compiled_gdn, counter = _compile_with_counter(
            lambda q_, k_, v_, a_, b_, st_: gated_delta_net(
                q_,
                k_,
                v_,
                a_,
                b_,
                a_log=a_log,
                dt_bias=dt_bias,
                decay_lower_bound=-4.0,
                allow_neg_eigval=True,
                state=st_,
                commit=True,
            )
        )
        # Keep initial (dyn_b, dyn_t) distinct from h_k=2, n_h=3, h_v=4 to avoid Dynamo duck-sizing.
        for dyn_b, dyn_t in ((5, 7), (7, 22)):
            qd, kd, vd, _, _ = _make_inputs(
                dyn_b, dyn_t, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, n_h=n_h
            )
            ad = torch.randn((dyn_b, dyn_t, h_v), device=device, dtype=torch.bfloat16) * 0.5
            bd = torch.randn((dyn_b, dyn_t, h_v, n_h), device=device, dtype=torch.bfloat16) + 0.5
            st_c = torch.zeros((dyn_b, h_v, d_k, d_v), device=device, dtype=torch.float32)
            st_rf = st_c.clone()
            oc = compiled_gdn(qd, kd, vd, ad, bd, st_c)
            or_ = gated_delta_net_reference(
                qd,
                kd,
                vd,
                ad,
                bd,
                a_log=a_log,
                dt_bias=dt_bias,
                decay_lower_bound=-4.0,
                allow_neg_eigval=True,
                state=st_rf,
                commit=True,
            )
            torch.testing.assert_close(oc, or_, rtol=6e-2, atol=8e-2)
            torch.testing.assert_close(st_c, st_rf, rtol=4e-2, atol=4e-2)
        assert counter.frame_count == 1


@pytest.mark.parametrize("device", _DEVICES)
def test_softplus_decay_gates_allow_neg_eigval(device: str) -> None:
    """Verify standalone softplus_decay_gates(allow_neg_eigval=True) eager, compiled, and grad."""
    batch, h_v = 2, 4
    torch.manual_seed(6230)
    a_log = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    packed_ab = torch.randn((batch, 6, 2 * h_v), device=device, dtype=torch.bfloat16)
    a_view, b_view = packed_ab[..., :h_v], packed_ab[..., h_v:]

    with torch.inference_mode():
        (g_sg, b_sg), sg_launched = record_triton_launches(
            lambda: softplus_decay_gates(
                a_view, b_view, a_log, dt_bias, decay_lower_bound=-4.0, allow_neg_eigval=True
            )
        )
        assert sg_launched == ["softplus_decay_gates_kernel"], sg_launched
        g_ref, b_ref = softplus_decay_gates_reference(
            a_view, b_view, a_log, dt_bias, decay_lower_bound=-4.0, allow_neg_eigval=True
        )
        _, b_1x = softplus_decay_gates(
            a_view, b_view, a_log, dt_bias, decay_lower_bound=-4.0, allow_neg_eigval=False
        )
        torch.testing.assert_close(g_sg, g_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b_sg, b_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b_sg, b_1x * 2.0, rtol=1e-6, atol=1e-6)

        compiled_sg, sg_counter = _compile_with_counter(
            lambda a_, b_: softplus_decay_gates(
                a_, b_, a_log, dt_bias, decay_lower_bound=-4.0, allow_neg_eigval=True
            )
        )
        for dyn_t in (3, 7):
            ad = torch.randn((batch, dyn_t, h_v), device=device, dtype=torch.bfloat16)
            bd = torch.randn((batch, dyn_t, h_v), device=device, dtype=torch.bfloat16)
            gc, bc = compiled_sg(ad, bd)
            gr, br = softplus_decay_gates_reference(
                ad, bd, a_log, dt_bias, decay_lower_bound=-4.0, allow_neg_eigval=True
            )
            torch.testing.assert_close(gc, gr, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(bc, br, rtol=1e-5, atol=1e-5)
        assert sg_counter.frame_count == 1

    a_ag = a_view.detach().float().requires_grad_(True)
    b_ag1 = b_view.detach().float().requires_grad_(True)
    b_ag2 = b_view.detach().float().requires_grad_(True)
    softplus_decay_gates(a_ag, b_ag1, a_log, dt_bias, allow_neg_eigval=False)[1].sum().backward()
    softplus_decay_gates(a_ag, b_ag2, a_log, dt_bias, allow_neg_eigval=True)[1].sum().backward()
    assert b_ag1.grad is not None
    assert b_ag2.grad is not None
    torch.testing.assert_close(b_ag2.grad, b_ag1.grad * 2.0, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@_gpu
def test_gdn_and_empty_gates_unsupported_gpu_preserve_state_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = []
    for batch in (2, 0):
        inp = _make_inputs(batch, 4, 2, 4, 64, 64, device="cuda", dtype=torch.bfloat16)
        state = torch.full((batch, 4, 64, 64), 1.5, device="cuda", dtype=torch.float32)
        cases.append((inp, state, state.clone(), state._version))
    a0 = torch.zeros((0, 4), device="cuda", dtype=torch.bfloat16)
    b0 = torch.zeros((0, 4), device="cuda", dtype=torch.bfloat16)
    a_log = torch.zeros((4,), device="cuda", dtype=torch.float32)
    dt_bias = torch.zeros((4,), device="cuda", dtype=torch.float32)

    mock_cuda_target(monkeypatch, (7, 5))
    for inp, state, state_before, ver_before in cases:
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            gated_delta_net(*inp, state=state)
        assert state._version == ver_before
        assert torch.equal(state, state_before)

    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        softplus_decay_gates(a0, b0, a_log, dt_bias)


@triton.jit
def _pdl_delayed_fill_bf16_kernel(out_ptr, numel, val, delay_ns, block: tl.constexpr):
    """Preceding SM120+ PDL primary that signals dependents before finishing its global store."""
    tl.extra.cuda.gdc_launch_dependents()
    tl.inline_asm_elementwise(
        asm="nanosleep.u32 $1;",
        constraints="=r,r",
        args=[delay_ns],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    offs = tl.program_id(0) * block + tl.arange(0, block)
    tl.store(out_ptr + offs, tl.full((block,), val, dtype=tl.bfloat16), mask=offs < numel)


@pytest.mark.gpu
@pytest.mark.skipif(not sm12x_available(), reason="requires NVIDIA SM120+ PDL hardware")
def test_gpu_conv1d_pdl_waits_for_preceding_pdl_producer() -> None:
    """Primary-only conv1d_step PDL must not launch early behind a preceding PDL producer."""
    dev = torch.device("cuda")
    batch, seq_len, h_k, h_v, d_k, d_v = 1, 4, 8, 16, 128, 128
    c_dim = (2 * h_k + h_v) * d_k
    qkv = torch.zeros((batch, seq_len, c_dim), device=dev, dtype=torch.bfloat16)
    q = qkv[..., : h_k * d_k].view(batch, seq_len, h_k, d_k)
    k = qkv[..., h_k * d_k : 2 * h_k * d_k].view(batch, seq_len, h_k, d_k)
    v = qkv[..., 2 * h_k * d_k :].view(batch, seq_len, h_v, d_v)
    g = torch.full((batch, seq_len, h_v), -0.1, device=dev, dtype=torch.float32)
    beta = torch.full((batch, seq_len, h_v), 0.5, device=dev, dtype=torch.float32)
    cw = torch.full((c_dim, 4), 0.25, device=dev, dtype=torch.bfloat16)
    cb = torch.zeros((c_dim,), device=dev, dtype=torch.bfloat16)
    cs = torch.zeros((batch, 16, c_dim), device=dev, dtype=torch.bfloat16)
    cpos = torch.full((batch,), 4, device=dev, dtype=torch.int32)
    state = torch.zeros((batch, h_v, d_k, d_v), device=dev, dtype=torch.float32)

    qkv_ref = torch.ones_like(qkv)
    ref = gated_delta_net(
        qkv_ref[..., : h_k * d_k].view(batch, seq_len, h_k, d_k),
        qkv_ref[..., h_k * d_k : 2 * h_k * d_k].view(batch, seq_len, h_k, d_k),
        qkv_ref[..., 2 * h_k * d_k :].view(batch, seq_len, h_v, d_v),
        g,
        beta,
        state=state.clone(),
        commit=False,
        conv_weight=cw,
        conv_bias=cb,
        conv_state=cs.clone(),
        conv_state_pos=cpos,
    )
    torch.cuda.synchronize()
    block = 256
    grid = ((qkv.numel() + block - 1) // block,)

    # Warmup compile both kernels before timing-sensitive checks.
    _pdl_delayed_fill_bf16_kernel[grid](qkv, qkv.numel(), 1.0, 1, block=block)
    _ = gated_delta_net(
        q,
        k,
        v,
        g,
        beta,
        state=state,
        commit=False,
        conv_weight=cw,
        conv_bias=cb,
        conv_state=cs,
        conv_state_pos=cpos,
    )
    torch.cuda.synchronize()

    # 1. Eager execution behind delayed PDL producer writing qkv = 1.0.
    for step in range(8):
        qkv.zero_()
        _pdl_delayed_fill_bf16_kernel[grid](qkv, qkv.numel(), 1.0, 500_000, block=block)
        out = gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=state,
            commit=False,
            conv_weight=cw,
            conv_bias=cb,
            conv_state=cs,
            conv_state_pos=cpos,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out, ref, rtol=1e-2, atol=1e-2, msg=f"eager PDL race step {step}"
        )

    # 2. CUDA Graph replay behind delayed PDL producer writing qkv = 1.0.
    graph_out = torch.empty_like(ref)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        qkv.zero_()
        _pdl_delayed_fill_bf16_kernel[grid](qkv, qkv.numel(), 1.0, 500_000, block=block)
        graph_out.copy_(
            gated_delta_net(
                q,
                k,
                v,
                g,
                beta,
                state=state,
                commit=False,
                conv_weight=cw,
                conv_bias=cb,
                conv_state=cs,
                conv_state_pos=cpos,
            )
        )
    for step in range(8):
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            graph_out, ref, rtol=1e-2, atol=1e-2, msg=f"CUDA Graph PDL race step {step}"
        )


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    "state_mode", ["none", "bf16_commit", "fp16_commit", "commit_false", "guard_slots"]
)
def test_gpu_gdn_workspace_bytes_windowed_state_and_guard_slot_parity(state_mode: str) -> None:
    """Windowed GDN carries FP32 state identically across windows, state dtypes, and guard slots."""
    torch.manual_seed(7100)
    dev = torch.device("cuda")
    batch, seq_len, h_k, h_v, d_k, d_v = 3, 135, 2, 4, 64, 64
    q, k, v, g, beta = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device=dev, dtype=torch.bfloat16
    )
    a_log = torch.randn((h_v,), device=dev, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((h_v,), device=dev, dtype=torch.float32) * 0.2
    norm_w = torch.randn((h_v, d_v), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
    norm_g = torch.randn((batch, seq_len, h_v, d_v), device=dev, dtype=torch.bfloat16) * 0.5
    norm_spec = Norm.rms(norm_w, eps=1e-5).gated(norm_g, gate_type="silu", norm_before_gate=False)

    commit = state_mode != "commit_false"
    state_indices: torch.Tensor | None = None
    if state_mode == "none":
        state_base = None
    elif state_mode == "guard_slots":
        state_base = torch.randn((4, h_v, d_k, d_v), device=dev, dtype=torch.bfloat16) * 0.2
        state_indices = torch.tensor([-1, 2, 5], device=dev, dtype=torch.int32)
    else:
        st_dtype = torch.float16 if state_mode == "fp16_commit" else torch.bfloat16
        state_base = torch.randn((batch, h_v, d_k, d_v), device=dev, dtype=st_dtype) * 0.2

    state_unchunked = None if state_base is None else state_base.clone()
    state_windowed = None if state_base is None else state_base.clone()

    with torch.inference_mode():
        ref_out, ref_launches = record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                g,
                beta,
                a_log=a_log,
                dt_bias=dt_bias,
                decay_lower_bound=-4.0,
                allow_neg_eigval=True,
                norm=norm_spec,
                state=state_unchunked,
                state_indices=state_indices,
                commit=commit,
            )
        )
        win_out, win_launches = record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                g,
                beta,
                a_log=a_log,
                dt_bias=dt_bias,
                decay_lower_bound=-4.0,
                allow_neg_eigval=True,
                norm=norm_spec,
                state=state_windowed,
                state_indices=state_indices,
                commit=commit,
                workspace_bytes=1,
            )
        )

    assert ref_launches.count("gdn_chunk_state_scan_kernel") == 1
    assert win_launches.count("gdn_chunk_state_scan_kernel") == 3
    torch.testing.assert_close(win_out, ref_out, rtol=0, atol=0)
    if state_base is not None:
        assert state_windowed is not None
        assert state_unchunked is not None
        torch.testing.assert_close(state_windowed, state_unchunked, rtol=0, atol=0)
        if not commit:
            torch.testing.assert_close(state_windowed, state_base, rtol=0, atol=0)
        if state_mode == "guard_slots":
            for untouched in (0, 1, 3):
                torch.testing.assert_close(
                    state_windowed[untouched], state_base[untouched], rtol=0, atol=0
                )


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("packed_qkv", [True, False])
@pytest.mark.parametrize("ring_mode", ["tight", "full_prefix", "commit_false", "large_dilation"])
def test_gpu_gdn_workspace_bytes_windowed_conv_unfused_norm_and_deltaproduct(
    packed_qkv: bool, ring_mode: str
) -> None:
    """Windowed GDN handles conv1d, rings, large dilation, DeltaProduct, and unfused norm."""
    torch.manual_seed(7200 + int(packed_qkv))
    dev = torch.device("cuda")
    batch, seq_len, h_k, h_v, d_k, d_v, n_h = 2, 135, 2, 4, 64, 128, 2
    q_dim, k_dim, v_dim = h_k * d_k, h_k * n_h * d_k, h_v * n_h * d_v
    conv_ch = q_dim + k_dim + v_dim
    kernel_size = 4
    dilation = 30 if ring_mode == "large_dilation" else 1
    state_len = (kernel_size - 1) * dilation
    ring_size = state_len + seq_len + 4 if ring_mode == "full_prefix" else max(8, state_len + 2)
    commit = ring_mode != "commit_false"

    if packed_qkv:
        qkv = torch.randn((batch, seq_len, conv_ch), device=dev, dtype=torch.bfloat16) * 0.2
        q = qkv[..., :q_dim].view(batch, seq_len, h_k, d_k)
        k = qkv[..., q_dim : q_dim + k_dim].view(batch, seq_len, h_k, n_h, d_k)
        v = qkv[..., q_dim + k_dim :].view(batch, seq_len, h_v, n_h, d_v)
    else:
        q = torch.randn((batch, seq_len, h_k, d_k), device=dev, dtype=torch.bfloat16) * 0.2
        k = torch.randn((batch, seq_len, h_k, n_h, d_k), device=dev, dtype=torch.bfloat16) * 0.2
        v = torch.randn((batch, seq_len, h_v, n_h, d_v), device=dev, dtype=torch.bfloat16) * 0.2
    g = -torch.rand((batch, seq_len, h_v), device=dev, dtype=torch.float32) * 0.3
    beta = torch.rand((batch, seq_len, h_v, n_h), device=dev, dtype=torch.float32) * 0.5
    conv_w = torch.randn((conv_ch, kernel_size), device=dev, dtype=torch.bfloat16) * 0.2
    conv_b = torch.randn((conv_ch,), device=dev, dtype=torch.bfloat16) * 0.05
    conv_state_0 = torch.randn((3, ring_size, conv_ch), device=dev, dtype=torch.bfloat16) * 0.2
    conv_pos = torch.tensor([3, 5], device=dev, dtype=torch.int32)
    state_0 = torch.randn((3, h_v, d_k, d_v), device=dev, dtype=torch.float32) * 0.2
    state_indices = torch.tensor([2, -1], device=dev, dtype=torch.int32)
    # Non-contiguous gate exercises strided norm fallback on batch > 1 when out_block_v < d_v.
    norm_w = torch.randn((d_v,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
    norm_g = torch.randn((batch, seq_len, h_v, d_v * 2), device=dev, dtype=torch.bfloat16)[..., ::2]
    norm_spec = Norm.rms(norm_w, eps=1e-5).gated(norm_g, gate_type="sigmoid")

    st_ref, cs_ref = state_0.clone(), conv_state_0.clone()
    st_win, cs_win = state_0.clone(), conv_state_0.clone()
    common = {
        "norm": norm_spec,
        "state_indices": state_indices,
        "commit": commit,
        "conv_weight": conv_w,
        "conv_bias": conv_b,
        "conv_state_pos": conv_pos,
        "conv_dilation": dilation,
    }
    with torch.inference_mode():
        out_ref = gated_delta_net(q, k, v, g, beta, state=st_ref, conv_state=cs_ref, **common)
        out_win, win_launches = record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                g,
                beta,
                state=st_win,
                conv_state=cs_win,
                workspace_bytes=1,
                **common,
            )
        )
    assert win_launches.count("gdn_chunk_state_scan_kernel") == 3
    torch.testing.assert_close(out_win, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(st_win, st_ref, rtol=0, atol=0)
    torch.testing.assert_close(cs_win, cs_ref, rtol=0, atol=0)
    if not commit:
        torch.testing.assert_close(st_win, state_0, rtol=0, atol=0)
        torch.testing.assert_close(cs_win, conv_state_0, rtol=0, atol=0)


@pytest.mark.gpu
@_gpu
def test_gpu_gdn_workspace_bytes_validation_and_pending() -> None:
    """Verify GDN workspace_bytes validation and multi-window pending replay/updates."""
    torch.manual_seed(7300)
    dev = torch.device("cuda")
    batch, seq_len, h_k, h_v, d_k, d_v = 2, 135, 2, 4, 64, 64
    q, k, v, g, beta = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device=dev, dtype=torch.bfloat16
    )

    st_guard = torch.full((batch, h_v, d_k, d_v), 2.5, device=dev, dtype=torch.float32)
    st_ver = st_guard._version
    for bad in (0, -1024):
        with pytest.raises(ValueError, match="workspace_bytes"):
            gated_delta_net(q, k, v, g, beta, state=st_guard, workspace_bytes=bad)
    with pytest.raises(TypeError, match="workspace_bytes"):
        gated_delta_net(q, k, v, g, beta, state=st_guard, workspace_bytes=True)  # type: ignore[arg-type]
    assert st_guard._version == st_ver
    assert torch.all(st_guard == 2.5)

    p_cap = seq_len + 4
    pk0 = torch.randn((batch, p_cap, h_k, d_k), device=dev, dtype=torch.bfloat16) * 0.2
    pv0 = torch.randn((batch, p_cap, h_v, d_v), device=dev, dtype=torch.bfloat16) * 0.2
    pg0 = -torch.rand((batch, p_cap, h_v), device=dev, dtype=torch.float32) * 0.3
    pb0 = torch.rand((batch, p_cap, h_v), device=dev, dtype=torch.float32) * 0.5
    plen = torch.tensor([3, 1], device=dev, dtype=torch.int32)
    st_p_ref = torch.randn((batch, h_v, d_k, d_v), device=dev, dtype=torch.float32) * 0.2
    st_p_win = st_p_ref.clone()
    pk_r, pv_r, pg_r, pb_r = pk0.clone(), pv0.clone(), pg0.clone(), pb0.clone()
    pk_w, pv_w, pg_w, pb_w = pk0.clone(), pv0.clone(), pg0.clone(), pb0.clone()
    with torch.inference_mode():
        o_pr = gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=st_p_ref,
            pending_key=pk_r,
            pending_value=pv_r,
            pending_g=pg_r,
            pending_beta=pb_r,
            pending_len=plen,
            commit=False,
            update_pending=True,
        )
        o_pw = gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=st_p_win,
            pending_key=pk_w,
            pending_value=pv_w,
            pending_g=pg_w,
            pending_beta=pb_w,
            pending_len=plen,
            commit=False,
            update_pending=True,
            workspace_bytes=1,
        )
    torch.testing.assert_close(o_pw, o_pr, rtol=0, atol=0)
    torch.testing.assert_close(st_p_win, st_p_ref, rtol=0, atol=0)
    for t_w, t_r in ((pk_w, pk_r), (pv_w, pv_r), (pg_w, pg_r), (pb_w, pb_r)):
        torch.testing.assert_close(t_w, t_r, rtol=0, atol=0)


@pytest.mark.gpu
@_gpu
def test_gpu_gdn_workspace_bytes_compile_opcheck_graph_and_vram() -> None:
    """Verify GDN workspace_bytes dynamic compile, opcheck, CUDA Graph replay, and peak VRAM."""
    torch.manual_seed(7301)
    dev = torch.device("cuda")
    batch, seq_len, h_k, h_v, d_k, d_v = 2, 135, 2, 4, 64, 64
    q, k, v, g, beta = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device=dev, dtype=torch.bfloat16
    )

    with torch.inference_mode():
        compiled_fn, counter = _compile_with_counter(
            lambda q_, k_, v_, g_, b_, s_: gated_delta_net(
                q_, k_, v_, g_, b_, state=s_, workspace_bytes=1
            )
        )
        for dyn_b, dyn_t in ((3, 135), (5, 199)):
            dq, dk, dv, dg, db = _make_inputs(
                dyn_b, dyn_t, h_k, h_v, d_k, d_v, device=dev, dtype=torch.bfloat16
            )
            ds_c = torch.zeros((dyn_b, h_v, d_k, d_v), device=dev, dtype=torch.float32)
            ds_e = ds_c.clone()
            oc = compiled_fn(dq, dk, dv, dg, db, ds_c)
            oe = gated_delta_net(dq, dk, dv, dg, db, state=ds_e, workspace_bytes=1)
            torch.testing.assert_close(oc, oe, rtol=0, atol=0)
            torch.testing.assert_close(ds_c, ds_e, rtol=0, atol=0)
        assert counter.frame_count == 1

        torch.library.opcheck(
            torch.ops.piper_kernels.gated_delta_net.default,
            (
                q,
                k,
                v,
                g,
                beta,
                None,
                True,
                1e-6,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                True,
                None,
                None,
                None,
                None,
                None,
                None,
                "silu",
                None,
                None,
                None,
                None,
                1,
                "silu",
                False,
                True,
                None,
                False,
                1,
            ),
        )

        st_cg = torch.zeros((batch, h_v, d_k, d_v), device=dev, dtype=torch.float32)
        _ = gated_delta_net(q, k, v, g, beta, state=st_cg.clone(), workspace_bytes=1)
        cg_out = torch.empty((batch, seq_len, h_v, d_v), device=dev, dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            st_cg.zero_()
            cg_out.copy_(gated_delta_net(q, k, v, g, beta, state=st_cg, workspace_bytes=1))
        graph.replay()
        torch.cuda.synchronize()
        st_exp = torch.zeros_like(st_cg)
        exp_out = gated_delta_net(q, k, v, g, beta, state=st_exp)
        torch.testing.assert_close(cg_out, exp_out, rtol=0, atol=0)
        torch.testing.assert_close(st_cg, st_exp, rtol=0, atol=0)


@pytest.mark.gpu
@_gpu
def test_gpu_gdn_workspace_bytes_peak_vram() -> None:
    """Tight workspace_bytes sharply reduces peak scratch VRAM on long GDN prefill."""
    torch.manual_seed(7302)
    dev = torch.device("cuda")
    long_t, l_hk, l_hv, l_dk, l_dv = 16384, 8, 16, 128, 128
    lq, lk, lv, lg, lb = _make_inputs(
        1, long_t, l_hk, l_hv, l_dk, l_dv, device=dev, dtype=torch.bfloat16
    )
    st_full = torch.zeros((1, l_hv, l_dk, l_dv), device=dev, dtype=torch.float32)
    st_bound = torch.zeros_like(st_full)
    budget = 64 * 1024 * 1024
    with torch.inference_mode():
        _ = gated_delta_net(lq, lk, lv, lg, lb, state=st_full.clone(), workspace_bytes=budget)
        torch.cuda.synchronize()
        base_full = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out_full = gated_delta_net(
            lq, lk, lv, lg, lb, state=st_full, workspace_bytes=4 * 1024 * 1024 * 1024
        )
        torch.cuda.synchronize()
        peak_full = torch.cuda.max_memory_allocated() - base_full
        out_bytes = out_full.numel() * out_full.element_size()

        torch.cuda.synchronize()
        base_bound = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out_bound, bound_launches = record_triton_launches(
            lambda: gated_delta_net(lq, lk, lv, lg, lb, state=st_bound, workspace_bytes=budget)
        )
        torch.cuda.synchronize()
        peak_bound = torch.cuda.max_memory_allocated() - base_bound

    assert bound_launches.count("gdn_chunk_state_scan_kernel") > 4
    torch.testing.assert_close(out_bound, out_full, rtol=0, atol=0)
    torch.testing.assert_close(st_bound, st_full, rtol=0, atol=0)
    assert (peak_bound - out_bytes) < (peak_full - out_bytes) // 4
    assert (peak_bound - out_bytes) < budget + 16 * 1024 * 1024


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    ("case", "d_k", "d_v", "dtype"),
    [
        ("dk1", 1, 64, torch.bfloat16),
        ("dv1", 64, 1, torch.bfloat16),
        ("fp32_k2", 128, 64, torch.float32),
        ("unfused_norm_contig", 64, 192, torch.bfloat16),
        ("unfused_norm_strided", 64, 192, torch.bfloat16),
    ],
)
def test_gpu_gdn_workspace_bytes_edge_shapes_and_unfused_norm(
    case: str, d_k: int, d_v: int, dtype: torch.dtype
) -> None:
    """Windowed GDN matches unchunked across d_k/d_v=1, FP32 k2, strided state, and unfused norm."""
    torch.manual_seed(7350)
    dev = torch.device("cuda")
    batch, seq_len, h_k, h_v = 2, 135, 2, 4
    q, k, v, g, beta = _make_inputs(batch, seq_len, h_k, h_v, d_k, d_v, device=dev, dtype=dtype)
    # Non-contiguous state (stride(2) > d_v) with valid and guard slots.
    st_storage = torch.randn((4, h_v, d_k * 2, d_v), device=dev, dtype=torch.bfloat16) * 0.2
    st_ref = st_storage[:, :, ::2, :].clone()
    st_win = st_ref.clone()
    state_indices = torch.tensor([2, -1], device=dev, dtype=torch.int32)
    norm_spec: Norm | None = None
    if case.startswith("unfused_norm"):
        nw = torch.randn((d_v,), device=dev, dtype=dtype) * 0.2 + 1.0
        if case == "unfused_norm_contig":
            ng = torch.randn((batch, seq_len, h_v, d_v), device=dev, dtype=dtype) * 0.5
        else:
            ng = torch.randn((batch, seq_len, h_v, d_v * 2), device=dev, dtype=dtype)[..., ::2]
        norm_spec = Norm.rms(nw, eps=1e-5).gated(ng, gate_type="silu")

    with torch.inference_mode():
        o_ref = gated_delta_net(
            q, k, v, g, beta, norm=norm_spec, state=st_ref, state_indices=state_indices
        )
        o_win, launches = record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                g,
                beta,
                norm=norm_spec,
                state=st_win,
                state_indices=state_indices,
                workspace_bytes=1,
            )
        )
    assert launches.count("gdn_chunk_state_scan_kernel") == 3
    if case == "unfused_norm_contig":
        assert any("rms_norm" in name or "norm" in name for name in launches)
    torch.testing.assert_close(o_win, o_ref, rtol=0, atol=0)
    torch.testing.assert_close(st_win, st_ref, rtol=0, atol=0)


@pytest.mark.gpu
@_gpu
def test_gpu_gdn_workspace_bytes_unpacked_conv_with_update_pending() -> None:
    """Windowed GDN with unpacked conv1d + update_pending matches unchunked outputs and rings."""
    torch.manual_seed(7360)
    dev = torch.device("cuda")
    batch, seq_len, h_k, h_v, d_k, d_v = 2, 135, 2, 4, 64, 64
    q, k, v, g, beta = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device=dev, dtype=torch.bfloat16
    )
    conv_ch = 2 * h_k * d_k + h_v * d_v
    conv_w = torch.randn((conv_ch, 4), device=dev, dtype=torch.bfloat16) * 0.2
    conv_b = torch.randn((conv_ch,), device=dev, dtype=torch.bfloat16) * 0.05
    conv_state_0 = torch.randn((batch, seq_len + 8, conv_ch), device=dev, dtype=torch.bfloat16)
    conv_pos = torch.tensor([2, 4], device=dev, dtype=torch.int32)
    st_0 = torch.randn((batch, h_v, d_k, d_v), device=dev, dtype=torch.float32) * 0.2
    p_cap = seq_len + 4
    pk0 = torch.zeros((batch, p_cap, h_k, d_k), device=dev, dtype=torch.bfloat16)
    pv0 = torch.zeros((batch, p_cap, h_v, d_v), device=dev, dtype=torch.bfloat16)
    pg0 = torch.zeros((batch, p_cap, h_v), device=dev, dtype=torch.float32)
    pb0 = torch.zeros((batch, p_cap, h_v), device=dev, dtype=torch.float32)
    plen = torch.zeros((batch,), device=dev, dtype=torch.int32)

    st_r, cs_r = st_0.clone(), conv_state_0.clone()
    st_w, cs_w = st_0.clone(), conv_state_0.clone()
    pk_r, pv_r, pg_r, pb_r = pk0.clone(), pv0.clone(), pg0.clone(), pb0.clone()
    pk_w, pv_w, pg_w, pb_w = pk0.clone(), pv0.clone(), pg0.clone(), pb0.clone()
    with torch.inference_mode():
        o_r = gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=st_r,
            pending_key=pk_r,
            pending_value=pv_r,
            pending_g=pg_r,
            pending_beta=pb_r,
            pending_len=plen,
            commit=False,
            update_pending=True,
            conv_weight=conv_w,
            conv_bias=conv_b,
            conv_state=cs_r,
            conv_state_pos=conv_pos,
        )
        o_w = gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=st_w,
            pending_key=pk_w,
            pending_value=pv_w,
            pending_g=pg_w,
            pending_beta=pb_w,
            pending_len=plen,
            commit=False,
            update_pending=True,
            conv_weight=conv_w,
            conv_bias=conv_b,
            conv_state=cs_w,
            conv_state_pos=conv_pos,
            workspace_bytes=1,
        )
    torch.testing.assert_close(o_w, o_r, rtol=0, atol=0)
    torch.testing.assert_close(cs_w, cs_r, rtol=0, atol=0)
    for tw, tr in ((pk_w, pk_r), (pv_w, pv_r), (pg_w, pg_r), (pb_w, pb_r)):
        torch.testing.assert_close(tw, tr, rtol=0, atol=0)


def test_gdn_symint_workspace_bytes_in_fake_tensor_mode() -> None:
    """FakeTensorMode accepts symbolic workspace_bytes on gated_delta_net."""
    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        wb = env.create_unbacked_symint()
        q = torch.empty((2, 135, 2, 64), device="cuda", dtype=torch.bfloat16)
        k = torch.empty((2, 135, 2, 64), device="cuda", dtype=torch.bfloat16)
        v = torch.empty((2, 135, 4, 64), device="cuda", dtype=torch.bfloat16)
        g = torch.empty((2, 135, 4), device="cuda", dtype=torch.float32)
        beta = torch.empty((2, 135, 4), device="cuda", dtype=torch.float32)
        with torch.inference_mode():
            out = gated_delta_net(q, k, v, g, beta, workspace_bytes=wb)
        assert tuple(out.shape) == (2, 135, 4, 64)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("workspace_bytes", [None, 1])
def test_gpu_gdn_pending_without_state_preserves_conv_state_indices_and_commit(
    workspace_bytes: int | None,
) -> None:
    """Chunked GDN with state=None + pending preserves conv_state commit and state_indices."""
    torch.manual_seed(7370)
    dev = torch.device("cuda")
    batch, seq_len, h_k, h_v, d_k, d_v = 3, 135, 2, 4, 64, 64
    q, k, v, g, beta = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device=dev, dtype=torch.bfloat16
    )
    conv_ch = 2 * h_k * d_k + h_v * d_v
    conv_w = torch.randn((conv_ch, 4), device=dev, dtype=torch.bfloat16) * 0.2
    conv_b = torch.randn((conv_ch,), device=dev, dtype=torch.bfloat16) * 0.05
    # Fewer conv_state slots than batch + negative guard slot catches clobbered state_indices.
    conv_state_0 = torch.randn((2, 16, conv_ch), device=dev, dtype=torch.bfloat16) * 0.2
    conv_pos = torch.tensor([3, 5, 7], device=dev, dtype=torch.int32)
    state_indices = torch.tensor([1, -1, 0], device=dev, dtype=torch.int32)
    pk = torch.randn((batch, 4, h_k, d_k), device=dev, dtype=torch.bfloat16) * 0.2
    pv = torch.randn((batch, 4, h_v, d_v), device=dev, dtype=torch.bfloat16) * 0.2
    pg = -torch.rand((batch, 4, h_v), device=dev, dtype=torch.float32) * 0.3
    pb = torch.rand((batch, 4, h_v), device=dev, dtype=torch.float32) * 0.5
    plen = torch.tensor([2, 1, 3], device=dev, dtype=torch.int32)

    cs_gpu = conv_state_0.clone()
    cs_ref = conv_state_0.clone()
    with torch.inference_mode():
        out_gpu = gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=None,
            state_indices=state_indices,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
            commit=True,
            conv_weight=conv_w,
            conv_bias=conv_b,
            conv_state=cs_gpu,
            conv_state_pos=conv_pos,
            workspace_bytes=workspace_bytes,
        )
        out_ref = gated_delta_net_reference(
            q,
            k,
            v,
            g,
            beta,
            state=None,
            state_indices=state_indices,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
            commit=True,
            conv_weight=conv_w,
            conv_bias=conv_b,
            conv_state=cs_ref,
            conv_state_pos=conv_pos,
        )
    torch.testing.assert_close(out_gpu, out_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(cs_gpu, cs_ref, rtol=0, atol=0)
    assert not torch.equal(cs_gpu, conv_state_0)
