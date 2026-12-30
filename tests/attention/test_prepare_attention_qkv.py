"""Public-contract tests for fused ``prepare_attention_qkv`` (QK-Norm + RoPE + KV scatter)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import pytest
import torch
from _accelerators import (
    forbid_device_probes,
    mock_cuda_target,
    rdna4_available,
    sm8x_available,
    sm12x_available,
)
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._tuning import BlockConfig, DispatchThreshold, TraitTable
from piper_kernels.attention import TrellisKVPagePool, prepare_attention_qkv, trellis_attention
from piper_kernels.attention._qkv_prepare import dispatch as qkv_dispatch
from piper_kernels.attention._qkv_prepare._amd import backend as amd_backend
from piper_kernels.attention._qkv_prepare._amd import tuning as amd_tuning
from piper_kernels.attention._qkv_prepare._nvidia import backend as nvidia_backend
from piper_kernels.attention._qkv_prepare._nvidia import tuning as nvidia_tuning
from piper_kernels.attention._qkv_prepare.reference import prepare_attention_qkv_reference
from piper_kernels.ops import Norm

_OPCHECK_UTILS = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
    "test_aot_dispatch_dynamic",
)

_GPU_SUPPORTED = rdna4_available() or sm8x_available() or sm12x_available()
_REQUIRE_GPU = pytest.mark.skipif(
    not _GPU_SUPPORTED,
    reason="prepare_attention_qkv requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU",
)


def _make_cos_sin(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device | str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    angles = torch.randn(shape, generator=gen, dtype=torch.float32)
    return (
        torch.cos(angles).to(dtype=dtype, device=device),
        torch.sin(angles).to(dtype=dtype, device=device),
    )


def _tol_for_dtype(dtype: torch.dtype) -> tuple[float, float]:
    if dtype is torch.float32:
        return 1e-5, 1e-5
    if dtype is torch.float16:
        return 3e-3, 3e-3
    return 2e-2, 2e-2


def _assert_prepare_parity(
    query: torch.Tensor | None,
    key: torch.Tensor | None = None,
    *,
    k_cache: torch.Tensor | None = None,
    v_cache: torch.Tensor | None = None,
    assert_launch: bool = False,
    exact: bool = False,
    as_kwargs: bool = False,
    **kwargs: Any,
) -> Any:
    """Run ``prepare_attention_qkv`` vs canonical ``prepare_attention_qkv_reference``."""
    primary = query if query is not None else key
    assert primary is not None
    atol, rtol = _tol_for_dtype(primary.dtype)
    k_ref = k_cache.clone() if k_cache is not None else None
    v_ref = v_cache.clone() if v_cache is not None else None

    def _invoke(fn: Callable[..., Any], kc: torch.Tensor | None, vc: torch.Tensor | None) -> Any:
        if as_kwargs:
            return fn(query=query, key=key, k_cache=kc, v_cache=vc, **kwargs)
        return fn(query, key, k_cache=kc, v_cache=vc, **kwargs)

    if assert_launch:
        got, launched = record_triton_launches(
            lambda: _invoke(prepare_attention_qkv, k_cache, v_cache)
        )
        assert launched == ["qkv_prepare_kernel"]
    else:
        got = _invoke(prepare_attention_qkv, k_cache, v_cache)
    ref = _invoke(prepare_attention_qkv_reference, k_ref, v_ref)

    if ref is None:
        assert got is None
    elif isinstance(ref, tuple):
        assert isinstance(got, tuple)
        for g_item, r_item in zip(got, ref, strict=True):
            assert g_item.is_contiguous()
            torch.testing.assert_close(g_item, r_item, atol=atol, rtol=rtol)
    else:
        assert isinstance(got, torch.Tensor)
        assert got.is_contiguous()
        if exact:
            assert torch.equal(got, ref)
        else:
            torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)

    if k_cache is not None and k_ref is not None:
        torch.testing.assert_close(k_cache, k_ref, atol=atol, rtol=rtol)
    if v_cache is not None and v_ref is not None:
        assert torch.equal(v_cache, v_ref)
    return got


# ---------------------------------------------------------------------------
# Portable CPU / meta / FakeTensorMode & validation contract tests
# ---------------------------------------------------------------------------


def test_cpu_rejected_before_mutating_caches() -> None:
    q = torch.randn(1, 2, 4, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 2, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 2, 64, dtype=torch.bfloat16)
    cos, sin = _make_cos_sin((2, 64), dtype=torch.bfloat16, device="cpu")
    kc = torch.full((1, 8, 2, 64), 7.5, dtype=torch.bfloat16)
    vc = torch.full((1, 8, 2, 64), -3.25, dtype=torch.bfloat16)
    slots = torch.tensor([[0, 1]], dtype=torch.int32)

    for query in (q, None):
        with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
            prepare_attention_qkv(
                query, k, cos=cos, sin=sin, value=v, k_cache=kc, v_cache=vc, slot_indices=slots
            )
        assert torch.equal(kc, torch.full_like(kc, 7.5))
        assert torch.equal(vc, torch.full_like(vc, -3.25))


def _make_trace_bundle(
    b: int, s: int, cap_or_pages: int, max_pos: int, *, device: str, paged_cap: int | None = None
) -> tuple[torch.Tensor, ...]:
    def _e(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=device)

    kc_shape = (cap_or_pages, paged_cap, 2, 256) if paged_cap else (b, cap_or_pages, 2, 256)
    return (
        _e(b, s, 16, 256),
        _e(b, s, 2, 256),
        _e(b, s, 2, 256),
        _e(256),
        _e(256),
        _e(max_pos, 64, dtype=torch.float32),
        _e(max_pos, 64, dtype=torch.float32),
        _e(b, s, dtype=torch.int32),
        _e(b, s, dtype=torch.int32),
        _e(*kc_shape),
        _e(*kc_shape),
    )


def test_meta_tracing_shapes_and_modes() -> None:
    q, k, v, qw, kw, cos, sin, pos, slots, kc, vc = _make_trace_bundle(
        2, 5, 8, 1024, device="meta", paged_cap=16
    )
    cs_p = {"cos": cos, "sin": sin, "positions": pos}
    pg_kv = {"value": v, "k_cache": kc, "v_cache": vc, "slot_indices": slots, "paged": True}
    with torch.inference_mode():
        q_only = prepare_attention_qkv(q, q_norm=Norm.rms(qw, weight_offset=1.0), **cs_p)
        q_nope = prepare_attention_qkv(
            q, k, q_norm=Norm.rms(eps=1e-5), k_norm=Norm.rms(eps=1e-5), **pg_kv
        )
        q_pre, k_pre = prepare_attention_qkv(
            q, k, q_norm=Norm.rms(qw), k_norm=Norm.rms(kw), return_k=True, **cs_p
        )
        q_pg = prepare_attention_qkv(
            q, k, q_norm=Norm.rms(qw), k_norm=Norm.rms(kw), **cs_p, **pg_kv
        )
        kv_none = prepare_attention_qkv(
            None, k, k_norm=Norm.rms(kw, weight_offset=1.0), **cs_p, **pg_kv
        )
        k_rope = prepare_attention_qkv(
            query=None, key=k, k_norm=Norm.rms(kw, weight_offset=1.0), return_k=True, **cs_p
        )
        k_nope = prepare_attention_qkv(query=None, key=k, k_norm=Norm.rms(), return_k=True)

    assert kv_none is None
    for t in (q_only, q_nope, q_pre, q_pg):
        assert t.device.type == "meta"
        assert tuple(t.shape) == (2, 5, 16, 256)
    for t in (k_pre, k_rope, k_nope):
        assert t.device.type == "meta"
        assert tuple(t.shape) == (2, 5, 2, 256)


def test_fake_tensor_mode_symbolic_shapes() -> None:
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env), torch.inference_mode():
        b, s, cap, max_pos = (shape_env.create_unbacked_symint() for _ in range(4))
        for sym in (b, s, cap, max_pos):
            torch._check(sym >= 1)

        q, k, v, qw, kw, cos, sin, pos, slots, kc, vc = _make_trace_bundle(
            b, s, cap, max_pos, device="cuda"
        )
        cs_p = {"cos": cos, "sin": sin, "positions": pos}
        kv_c = {"value": v, "k_cache": kc, "v_cache": vc, "slot_indices": slots}
        q_out, k_out = prepare_attention_qkv(
            q,
            k,
            q_norm=Norm.rms(qw, eps=1e-6, weight_offset=1.0),
            k_norm=Norm.rms(kw, eps=1e-5, weight_offset=1.0),
            return_k=True,
            **cs_p,
            **kv_c,
        )
        q_nope, k_nope = prepare_attention_qkv(
            q, k, q_norm=Norm.rms(eps=1e-5), k_norm=Norm.rms(eps=1e-5), return_k=True
        )
        kv_none = prepare_attention_qkv(
            None, k, k_norm=Norm.rms(kw, eps=1e-6, weight_offset=1.0), **cs_p, **kv_c
        )
        k_only = prepare_attention_qkv(
            query=None,
            key=k,
            k_norm=Norm.rms(kw, eps=1e-6, weight_offset=1.0),
            return_k=True,
            **cs_p,
        )

    assert kv_none is None
    assert (tuple(q_out.shape), tuple(k_out.shape)) == ((b, s, 16, 256), (b, s, 2, 256))
    assert (tuple(q_nope.shape), tuple(k_nope.shape)) == ((b, s, 16, 256), (b, s, 2, 256))
    assert tuple(k_only.shape) == (b, s, 2, 256)
    assert q_out.dtype is torch.bfloat16
    assert k_only.dtype is torch.bfloat16


def test_dynamic_compile_meta_modes_and_norm_scalars() -> None:
    qw_meta = torch.empty((64,), dtype=torch.bfloat16, device="meta")
    fixed_norm = Norm.rms(qw_meta, eps=1e-5, weight_offset=1.0)
    wl_norm = Norm.rms(eps=1e-5)

    meta_modes: tuple[tuple[Callable[..., torch.Tensor], int, bool], ...] = (
        (lambda q, c, s: prepare_attention_qkv(q, cos=c, sin=s, q_norm=fixed_norm), 8, True),
        (lambda q: prepare_attention_qkv(q, q_norm=wl_norm), 8, False),
        (lambda k, c, s: prepare_attention_qkv(None, k, cos=c, sin=s, return_k=True), 2, True),
    )
    try:
        for fn, heads, uses_rope in meta_modes:
            torch._dynamo.reset()
            counter = CompileCounterWithBackend("eager")
            compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
            with torch.inference_mode():
                for seq_len in (2, 5, 13):
                    x = torch.empty((1, seq_len, heads, 64), dtype=torch.bfloat16, device="meta")
                    torch._dynamo.mark_dynamic(x, 1)
                    if uses_rope:
                        c = torch.empty((seq_len, 32), dtype=torch.bfloat16, device="meta")
                        s = torch.empty((seq_len, 32), dtype=torch.bfloat16, device="meta")
                        torch._dynamo.mark_dynamic(c, 0)
                        torch._dynamo.mark_dynamic(s, 0)
                        out = compiled(x, c, s)
                    else:
                        out = compiled(x)
                    assert tuple(out.shape) == (1, seq_len, heads, 64)
            assert counter.frame_count == 1

        torch._dynamo.reset()

        def fn_scalars(
            q_in: torch.Tensor,
            w_in: torch.Tensor,
            c: torch.Tensor,
            s_in: torch.Tensor,
            eps: float,
            offset: float,
        ) -> torch.Tensor:
            return prepare_attention_qkv(
                q_in, cos=c, sin=s_in, q_norm=Norm.rms(w_in, eps=eps, weight_offset=offset)
            )

        compiled_s = torch.compile(fn_scalars, backend="eager", fullgraph=True, dynamic=True)
        cold_s = torch.compile(fn_scalars, backend="eager", fullgraph=True, dynamic=True)
        q_m = torch.empty((1, 4, 8, 64), dtype=torch.bfloat16, device="meta")
        c_m = torch.empty((4, 32), dtype=torch.bfloat16, device="meta")
        s_m = torch.empty((4, 32), dtype=torch.bfloat16, device="meta")
        exc = (ValueError, RuntimeError, torch._dynamo.exc.TorchDynamoException)
        with torch.inference_mode():
            for bad_eps in (-1.0, math.inf, -math.inf, math.nan):
                with pytest.raises(exc):
                    cold_s(q_m, qw_meta, c_m, s_m, bad_eps, 0.0)
            for eps_val, off_val in ((1e-6, 0.0), (1e-5, 1.0), (0.0, -0.5)):
                assert tuple(compiled_s(q_m, qw_meta, c_m, s_m, eps_val, off_val).shape) == (
                    1,
                    4,
                    8,
                    64,
                )
            for bad_eps in (-1.0, math.inf, -math.inf, math.nan):
                with pytest.raises(exc):
                    compiled_s(q_m, qw_meta, c_m, s_m, bad_eps, 0.0)
            for bad_off in (math.inf, -math.inf, math.nan):
                with pytest.raises(exc):
                    compiled_s(q_m, qw_meta, c_m, s_m, 1e-6, bad_off)
    finally:
        torch._dynamo.reset()


def test_validation_errors_on_meta() -> None:
    def m(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device="meta")

    q, k, v, w = m(2, 4, 8, 64), m(2, 4, 2, 64), m(2, 4, 2, 64), m(64)
    cos, sin = m(4, 32), m(4, 32)
    pos, slots = m(2, 4, dtype=torch.int32), m(2, 4, dtype=torch.int32)
    kc, vc = m(2, 16, 2, 64), m(2, 16, 2, 64)
    cs = {"cos": cos, "sin": sin}

    cases: list[tuple[type[Exception], str, tuple[Any, ...], dict[str, Any]]] = [
        (ValueError, "k_cache or return_k=True", (q, k), cs),
        (ValueError, "even integer", (q,), {"cos": m(4, 33), "sin": m(4, 33)}),
        (ValueError, "key is required", (q,), {**cs, "return_k": True}),
        (ValueError, "slot_indices is required", (q, k), {**cs, "k_cache": kc}),
        (
            ValueError,
            "value and v_cache must either both",
            (q, k),
            {**cs, "value": v, "k_cache": kc, "slot_indices": slots},
        ),
        (
            ValueError,
            "value must match key",
            (q, k),
            {**cs, "value": m(2, 4, 2, 32), "k_cache": kc, "v_cache": vc, "slot_indices": slots},
        ),
        (
            ValueError,
            "paged=True and batch != 1",
            (q, k),
            {
                **cs,
                "k_cache": m(4, 8, 2, 64),
                "slot_indices": m(4, dtype=torch.int32),
                "paged": True,
            },
        ),
        (TypeError, "paged must be a bool", (q,), {**cs, "paged": 1}),
        (ValueError, "contiguous along its last dimension", (m(2, 4, 8, 128)[..., ::2],), cs),
        (
            ValueError,
            "paged k_cache page_tokens must be >= 1",
            (q, k),
            {**cs, "k_cache": m(4, 0, 2, 64), "slot_indices": slots, "paged": True},
        ),
        (ValueError, "at least one of query or key", (None,), cs),
        (ValueError, "k_cache or return_k=True", (None, k), cs),
        (
            ValueError,
            "contiguous along its last dimension",
            (None, m(2, 4, 2, 128)[..., ::2]),
            {**cs, "return_k": True},
        ),
        (ValueError, "key heads must be >= 1", (None, m(2, 4, 0, 64)), {**cs, "return_k": True}),
        (ValueError, "cos and sin must both be provided or both be None", (q,), {"cos": cos}),
        (ValueError, "cos and sin must both be provided or both be None", (q,), {"sin": sin}),
        (ValueError, "positions requires cos and sin", (q,), {"positions": pos}),
        (ValueError, "key is required", (q,), {**cs, "k_norm": Norm.rms(w)}),
        (ValueError, "key is required", (q,), {"k_norm": Norm.rms()}),
        (TypeError, "must be a Norm or None", (q,), {"q_norm": w}),
        (ValueError, r"does not support Norm\.layer", (q,), {"q_norm": Norm.layer(w)}),
        (ValueError, "does not support gated Norm", (q,), {"q_norm": Norm.rms(w).gated(q)}),
        (
            ValueError,
            r"does not support Norm\.layer",
            (q, k),
            {"k_norm": Norm.layer(w), "return_k": True},
        ),
        (
            ValueError,
            "does not support gated Norm",
            (q, k),
            {"k_norm": Norm.rms(w).gated(k), "return_k": True},
        ),
        (ValueError, r"must have shape \(64,\)", (q,), {"q_norm": Norm.rms(m(8, 64))}),
        (
            ValueError,
            "query is required when q_norm is provided",
            (None, k),
            {**cs, "q_norm": Norm.rms(w), "k_cache": kc, "slot_indices": slots},
        ),
        (
            ValueError,
            "query is required when q_norm is provided",
            (None, k),
            {"q_norm": Norm.rms(), "return_k": True},
        ),
    ]
    for exc_type, pattern, args, kwargs in cases:
        with pytest.raises(exc_type, match=pattern):
            prepare_attention_qkv(*args, **kwargs)

    with pytest.raises(ValueError, match="non-negative"):
        torch.ops.piper_kernels.prepare_attention_qkv(q, None, cos, sin, None, w, -1.0)
    with pytest.raises(ValueError, match="weight_offset requires weight"):
        torch.ops.piper_kernels.prepare_attention_qkv(q, None, cos, sin, None, None, 1e-6, 1.0)


def test_autograd_and_aliasing_validation_on_cpu_tensors() -> None:
    cos_f, sin_f = _make_cos_sin((2, 64), dtype=torch.float32, device="cpu")
    q_grad = torch.randn(1, 2, 4, 64, dtype=torch.float32, requires_grad=True)
    k_grad = torch.randn(1, 2, 2, 64, dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        prepare_attention_qkv(q_grad, cos=cos_f, sin=sin_f)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        prepare_attention_qkv(None, k_grad, cos=cos_f, sin=sin_f, return_k=True)

    q_plain = torch.randn(1, 2, 4, 64, dtype=torch.float32)
    with forward_ad.dual_level(), torch.no_grad():
        dual_q = forward_ad.make_dual(q_plain, torch.ones_like(q_plain))
        with pytest.raises(RuntimeError, match=r"is inference-only and does not support autograd"):
            prepare_attention_qkv(dual_q, cos=cos_f, sin=sin_f)

    kv_shared = torch.zeros(1, 8, 2, 64, dtype=torch.bfloat16)
    q_bf = torch.randn(1, 2, 4, 64, dtype=torch.bfloat16)
    k_bf = torch.randn(1, 2, 2, 64, dtype=torch.bfloat16)
    v_bf = torch.randn(1, 2, 2, 64, dtype=torch.bfloat16)
    cos_bf, sin_bf = _make_cos_sin((2, 64), dtype=torch.bfloat16, device="cpu")
    slots = torch.tensor([[0, 1]], dtype=torch.int32)
    k_alias = kv_shared[:, :2]
    cs = {"cos": cos_bf, "sin": sin_bf, "slot_indices": slots}

    with pytest.raises(ValueError, match="k_cache and v_cache must not overlap"):
        prepare_attention_qkv(q_bf, k_bf, value=v_bf, k_cache=kv_shared, v_cache=kv_shared, **cs)
    bad_cache = torch.zeros(512, dtype=torch.bfloat16).as_strided((1, 4, 2, 64), (512, 64, 64, 1))
    with pytest.raises(ValueError, match="self-overlapping strides"):
        prepare_attention_qkv(q_bf, k_bf, k_cache=bad_cache, **cs)
    bcast_cache = torch.zeros(1, 1, 2, 64, dtype=torch.bfloat16).expand(1, 4, 2, 64)
    with pytest.raises(ValueError, match="broadcast or negative strides"):
        prepare_attention_qkv(q_bf, k_bf, k_cache=bcast_cache, **cs)
    for q_arg in (q_bf, None):
        with pytest.raises(ValueError, match="key must not overlap k_cache"):
            prepare_attention_qkv(q_arg, k_alias, k_cache=kv_shared, **cs)
    with torch.inference_mode():
        inf_cache = torch.zeros(1, 8, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="Cannot mutate inference k_cache"):
        prepare_attention_qkv(q_bf, k_bf, k_cache=inf_cache, **cs)


def test_reference_cpu_sanity() -> None:
    torch.manual_seed(42)
    q = torch.randn(2, 3, 4, 16, dtype=torch.float32)
    k = torch.randn(2, 3, 2, 16, dtype=torch.float32)
    v = torch.randn(2, 3, 2, 16, dtype=torch.float32)
    qw, kw = torch.randn(16, dtype=torch.float32), torch.randn(16, dtype=torch.float32)
    cos, sin = _make_cos_sin((32, 8), dtype=torch.float32, device="cpu", seed=1)
    pos = torch.tensor([[0, 5, -1], [3, 35, 7]], dtype=torch.int32)
    kc = torch.full((4, 4, 2, 16), 99.0, dtype=torch.float32)
    vc = torch.full((4, 4, 2, 16), -99.0, dtype=torch.float32)
    slots = torch.tensor([[0, 5, -1], [2, 16, 15]], dtype=torch.int32)
    kn = Norm.rms(kw, weight_offset=1.0)

    q_out, k_out = prepare_attention_qkv_reference(
        q,
        k,
        cos=cos,
        sin=sin,
        value=v,
        q_norm=Norm.rms(qw, weight_offset=1.0),
        k_norm=kn,
        positions=pos,
        k_cache=kc,
        v_cache=vc,
        slot_indices=slots,
        paged=True,
        return_k=True,
    )
    assert q_out.shape == q.shape
    assert k_out.shape == k.shape
    for (p, s), (bi, ti) in (
        ((0, 0), (0, 0)),
        ((1, 1), (0, 1)),
        ((0, 2), (1, 0)),
        ((3, 3), (1, 2)),
    ):
        assert torch.equal(kc[p, s], k_out[bi, ti])
    assert torch.equal(vc[3, 3], v[1, 2])
    assert torch.equal(kc[2, 0], torch.full((2, 16), 99.0))
    assert torch.equal(vc[2, 0], torch.full((2, 16), -99.0))

    kc_kv, vc_kv = torch.full_like(kc, 99.0), torch.full_like(vc, -99.0)
    assert (
        prepare_attention_qkv_reference(
            None,
            k,
            cos=cos,
            sin=sin,
            value=v,
            k_norm=kn,
            positions=pos,
            k_cache=kc_kv,
            v_cache=vc_kv,
            slot_indices=slots,
            paged=True,
        )
        is None
    )
    assert torch.equal(kc_kv, kc)
    assert torch.equal(vc_kv, vc)
    k_only = prepare_attention_qkv_reference(
        query=None, key=k, cos=cos, sin=sin, k_norm=kn, positions=pos, return_k=True
    )
    assert torch.equal(k_only, k_out)

    # Independent cross-check of NoPE + weightless QK-Norm against raw RMS math
    q_wl, k_wl = prepare_attention_qkv_reference(
        q, k, q_norm=Norm.rms(eps=1e-5), k_norm=Norm.rms(eps=1e-5), return_k=True
    )
    for got_wl, src in ((q_wl, q), (k_wl, k)):
        torch.testing.assert_close(
            got_wl,
            src * torch.rsqrt(src.pow(2).mean(dim=-1, keepdim=True) + 1e-5),
            atol=1e-6,
            rtol=1e-6,
        )


# ---------------------------------------------------------------------------
# GPU parity, guard-region, opcheck, compile, and graph tests
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ParityCase:
    batch: int
    seq_len: int
    q_heads: int
    kv_heads: int
    head_dim: int
    rope_dim: int | None = None
    dtype: torch.dtype = torch.bfloat16
    offset: float = 0.0
    use_pos: bool = False
    paged: bool = False
    q_norm_mode: str = "weighted"
    k_norm_mode: str = "weighted"
    use_v: bool = True
    return_k: bool = False
    has_cache: bool = True
    q_eps: float = 1e-6
    k_eps: float = 1e-6


def _pc(
    case_id: str,
    dims: tuple[int, int, int, int, int],
    rope_dim: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    offset: float = 0.0,
    norms: tuple[str, str] = ("weighted", "weighted"),
    flags: str = "",
    eps: tuple[float, float] = (1e-6, 1e-6),
) -> Any:
    fl = set(flags.split(",")) if flags else set()
    return pytest.param(
        _ParityCase(
            *dims,
            rope_dim=rope_dim,
            dtype=dtype,
            offset=offset,
            use_pos="pos" in fl,
            paged="pg" in fl,
            q_norm_mode=norms[0],
            k_norm_mode=norms[1],
            use_v="nov" not in fl,
            return_k="rk" in fl,
            has_cache="nocache" not in fl,
            q_eps=eps[0],
            k_eps=eps[1],
        ),
        id=case_id,
    )


def _make_parity_caches(
    case: _ParityCase, device: torch.device
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if not case.has_cache:
        return None, None, None
    if case.paged:
        page_tokens = 4
        num_pages = max(4, math.ceil((case.batch * case.seq_len + 4) / page_tokens) + 2)
        kc = torch.full(
            (num_pages, page_tokens, case.kv_heads, case.head_dim),
            11.25,
            dtype=case.dtype,
            device=device,
        )
        vc = torch.full_like(kc, -7.75) if case.use_v else None
        flat = torch.arange(case.batch * case.seq_len, device=device, dtype=torch.int32) * 2
        return kc, vc, (flat + 1).reshape(case.batch, case.seq_len)

    kc = torch.full(
        (case.batch, case.seq_len + 8, case.kv_heads, case.head_dim),
        11.25,
        dtype=case.dtype,
        device=device,
    )
    vc = torch.full_like(kc, -7.75) if case.use_v else None
    slots = (
        torch.arange(case.seq_len, device=device, dtype=torch.int32)[None, :].expand(
            case.batch, case.seq_len
        )
        + 2
    ).contiguous()
    return kc, vc, slots


_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_WL, _NO, _WT = ("weightless", "weightless"), ("none", "none"), ("weighted", "weighted")

_PARITY_CASES = [
    _pc("qwen4-m1-decode", (1, 1, 16, 2, 256), 64, _BF16, 1.0, _WT, "pos"),
    _pc("qwen4-mtp4-paged", (1, 4, 16, 2, 256), 64, _BF16, 1.0, _WT, "pos,pg,rk"),
    _pc(
        "muse-global-nope-weightless-paged",
        (2, 4, 32, 2, 128),
        None,
        _BF16,
        0.0,
        _WL,
        "pg,rk",
        (1e-5, 1e-5),
    ),
    _pc(
        "muse-local-rope-weightless-flat",
        (1, 5, 32, 2, 128),
        128,
        _BF16,
        0.0,
        _WL,
        "pos,rk",
        (1e-5, 1e-5),
    ),
    _pc("partial-rope-weightless-fp16", (2, 3, 8, 2, 256), 64, _FP16, 0.0, _WL, "pos,pg,rk"),
    _pc("nope-no-norm-flat", (2, 3, 16, 4, 128), None, _BF16, 0.0, _NO, "rk"),
    _pc(
        "nope-nonpow2-d192-mixed-norm-fp32",
        (2, 5, 6, 2, 192),
        None,
        _FP32,
        1.0,
        ("weightless", "weighted"),
        "pg,rk",
        (1e-5, 1e-4),
    ),
    _pc("nope-wide-d512", (1, 2, 8, 2, 512), None, _BF16, 1.0, ("weighted", "weightless"), "rk"),
    _pc(
        "nope-max-d1024-paged",
        (1, 3, 4, 2, 1024),
        None,
        _BF16,
        1.0,
        ("weightless", "weighted"),
        "pg,rk",
        (1e-5, 1e-6),
    ),
    _pc("nope-prefill-256-d128-paged", (1, 256, 32, 2, 128), None, _BF16, 0.0, _WL, "pg"),
    _pc(
        "nope-unaligned-d10-paged",
        (2, 5, 4, 2, 10),
        None,
        _BF16,
        0.0,
        ("weightless", "weighted"),
        "pg,rk",
    ),
    _pc("nope-tiny-d2", (1, 2, 2, 1, 2), None, _FP32, 0.0, ("weightless", "none"), "rk"),
    _pc("qwen3-fp16-full-rope", (2, 3, 32, 8, 128), 128, _FP16),
    _pc("llama-no-norm-paged", (2, 2, 32, 8, 128), 128, _BF16, 0.0, _NO, "pos,pg"),
    _pc("gemma-d512-full-rope", (1, 2, 8, 2, 512), 512, _BF16, 1.0, _WT, "pos,rk"),
    _pc("nonpow2-d192-r64-fp32", (2, 5, 6, 2, 192), 64, _FP32, 0.0, ("weighted", "none"), "nov,rk"),
    _pc(
        "prefill-512-tokens-per-cta",
        (2, 512, 16, 2, 256),
        64,
        _BF16,
        1.0,
        _WT,
        "pos,nov,rk,nocache",
    ),
    _pc("prefill-256-d128-paged", (1, 256, 32, 8, 128), 128, _BF16, 0.0, _WT, "pos,pg"),
    _pc("max-d1024-r256-paged", (1, 3, 4, 2, 1024), 256, _BF16, 1.0, _WT, "pos,pg,rk"),
    _pc("unaligned-d10-r6-paged", (2, 5, 4, 2, 10), 6, _BF16, 1.0, _WT, "pos,pg,rk"),
    _pc("tiny-d2-rope2", (1, 2, 2, 1, 2), 2, _FP32, 1.0, _WT, "rk"),
]


@_REQUIRE_GPU
@pytest.mark.gpu
@pytest.mark.parametrize("case", _PARITY_CASES)
def test_gpu_parity_against_reference(case: _ParityCase) -> None:
    device = torch.device("cuda")
    torch.manual_seed(123)
    q = torch.randn(
        case.batch, case.seq_len, case.q_heads, case.head_dim, dtype=case.dtype, device=device
    )
    k = torch.randn(
        case.batch, case.seq_len, case.kv_heads, case.head_dim, dtype=case.dtype, device=device
    )
    v = torch.randn_like(k) if case.use_v else None

    def _norm(mode: str, eps: float) -> Norm | None:
        if mode == "none":
            return None
        if mode == "weightless":
            return Norm.rms(eps=eps)
        w = torch.randn(case.head_dim, dtype=case.dtype, device=device) * 0.25
        return Norm.rms(w, eps=eps, weight_offset=case.offset)

    if case.rope_dim is None:
        cos, sin, positions = None, None, None
    elif case.use_pos:
        cos, sin = _make_cos_sin(
            (max(case.seq_len + 16, 64), case.rope_dim), dtype=torch.float32, device=device
        )
        positions = (
            torch.arange(case.seq_len, device=device, dtype=torch.int32)[None, :]
            + torch.arange(case.batch, device=device, dtype=torch.int32)[:, None] * 5
            + 3
        )
    else:
        cos, sin = _make_cos_sin(
            (case.batch, case.seq_len, case.rope_dim), dtype=case.dtype, device=device, seed=9
        )
        positions = None

    kc, vc, slot_indices = _make_parity_caches(case, device)
    with torch.inference_mode():
        _assert_prepare_parity(
            q,
            k,
            cos=cos,
            sin=sin,
            value=v,
            q_norm=_norm(case.q_norm_mode, case.q_eps),
            k_norm=_norm(case.k_norm_mode, case.k_eps),
            positions=positions,
            k_cache=kc,
            v_cache=vc,
            slot_indices=slot_indices,
            paged=case.paged,
            return_k=case.return_k,
        )


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_q_only_and_strided_qkv_qgate_views() -> None:
    """Verify Q-only mode (indexer Q) and strided packed-QKV / interleaved [Q, gate] views."""
    device = torch.device("cuda")
    torch.manual_seed(7)
    batch, seq_len, q_heads, kv_heads, head_dim, cap = 2, 5, 16, 2, 256, 16

    with torch.inference_mode():
        q_view = torch.randn(
            batch, seq_len, q_heads, 2, head_dim, dtype=torch.bfloat16, device=device
        )[:, :, :, 0, :]
        assert not q_view.is_contiguous()
        kv_packed = torch.randn(
            batch, seq_len, 2 * kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        k_view, v_view = kv_packed[:, :, :kv_heads, :], kv_packed[:, :, kv_heads:, :]

        kv_arena = torch.full(
            (2, batch, kv_heads, cap, head_dim), 5.5, dtype=torch.bfloat16, device=device
        )
        kc, vc = kv_arena[0].transpose(1, 2), kv_arena[1].transpose(1, 2)
        assert not kc.is_contiguous()

        qw = torch.randn(head_dim, dtype=torch.float32, device=device) * 0.2
        kw = torch.randn(head_dim, dtype=torch.float32, device=device) * 0.2
        cos, sin = _make_cos_sin((64, 64), dtype=torch.float32, device=device, seed=11)
        pos = torch.arange(seq_len, device=device, dtype=torch.int64)
        slots = torch.tensor([1, 3, -1, 16, 7], dtype=torch.int64, device=device)

        _assert_prepare_parity(
            q_view,
            k_view,
            cos=cos,
            sin=sin,
            value=v_view,
            q_norm=Norm.rms(qw, weight_offset=1.0),
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos,
            k_cache=kc,
            v_cache=vc,
            slot_indices=slots,
        )
        for untouched in (0, 2, 4, 15):
            assert torch.equal(kc[:, untouched], torch.full_like(kc[:, untouched], 5.5))
            assert torch.equal(vc[:, untouched], torch.full_like(vc[:, untouched], 5.5))

        q_idx = torch.randn(batch, seq_len, 4, 128, dtype=torch.bfloat16, device=device)
        q_idx_w = torch.randn(128, dtype=torch.bfloat16, device=device) * 0.2
        c_idx, s_idx = _make_cos_sin((seq_len, 128), dtype=torch.bfloat16, device=device, seed=13)
        _assert_prepare_parity(
            q_idx, cos=c_idx, sin=s_idx, q_norm=Norm.rms(q_idx_w, weight_offset=1.0)
        )
        _assert_prepare_parity(q_view, q_norm=Norm.rms(eps=1e-5))
        _assert_prepare_parity(q_view, exact=True)


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_kv_only_and_independent_norm_modes() -> None:
    """Verify independent Q/K norms, NoPE KV-only, MTP catchup scatter, paged, and empty modes."""
    device = torch.device("cuda")
    torch.manual_seed(2026)

    with torch.inference_mode():
        # 1. Independent Q/K norms (Q weightless eps=0.0, K weighted offset=1.0 eps=1e-4) + launch
        q = torch.randn(2, 4, 8, 128, dtype=torch.float32, device=device) + 0.5
        k = torch.randn(2, 4, 2, 128, dtype=torch.float32, device=device)
        v = torch.randn_like(k)
        kw_f = torch.randn(128, dtype=torch.float32, device=device) * 0.25
        kc_f = torch.full((2, 12, 2, 128), 3.25, dtype=torch.float32, device=device)
        vc_f = torch.full_like(kc_f, -2.5)
        slots_f = torch.tensor([[0, 2, -1, 12], [1, 3, 5, 7]], dtype=torch.int32, device=device)
        _assert_prepare_parity(
            q,
            k,
            value=v,
            q_norm=Norm.rms(eps=0.0),
            k_norm=Norm.rms(kw_f, eps=1e-4, weight_offset=1.0),
            k_cache=kc_f,
            v_cache=vc_f,
            slot_indices=slots_f,
            return_k=True,
            assert_launch=True,
        )

        # 2. KV-only NoPE paged scatter + weightless norm
        kc_pn = torch.full((4, 4, 2, 128), 8.5, dtype=torch.bfloat16, device=device)
        vc_pn = torch.full_like(kc_pn, -4.25)
        _assert_prepare_parity(
            None,
            k.to(torch.bfloat16),
            value=v.to(torch.bfloat16),
            k_norm=Norm.rms(eps=1e-5),
            k_cache=kc_pn,
            v_cache=vc_pn,
            slot_indices=torch.tensor(
                [[0, 5, -1, 16], [2, 7, 11, 15]], dtype=torch.int32, device=device
            ),
            paged=True,
        )

        # 3. Qwen4 MTP KV-only catchup (strided packed KV + transposed arena + guard slots)
        kv_packed = torch.randn(2, 5, 4, 256, dtype=torch.bfloat16, device=device)
        k_view, v_view = kv_packed[:, :, :2, :], kv_packed[:, :, 2:, :]
        kv_arena = torch.full((2, 2, 2, 16, 256), 6.25, dtype=torch.bfloat16, device=device)
        kc, vc = kv_arena[0].transpose(1, 2), kv_arena[1].transpose(1, 2)
        kw = torch.randn(256, dtype=torch.bfloat16, device=device) * 0.25
        cos, sin = _make_cos_sin((64, 64), dtype=torch.float32, device=device, seed=405)
        pos = torch.tensor([[0, 5, -1, 64, 12], [3, 4, 5, 6, 7]], dtype=torch.int32, device=device)
        slots = torch.tensor(
            [[1, 3, -1, 16, 7], [2, 4, 6, 8, 10]], dtype=torch.int32, device=device
        )
        _assert_prepare_parity(
            None,
            k_view,
            cos=cos,
            sin=sin,
            value=v_view,
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos,
            k_cache=kc,
            v_cache=vc,
            slot_indices=slots,
        )
        for untouched in (0, 5, 9, 15):
            assert torch.equal(kc[:, untouched], torch.full_like(kc[:, untouched], 6.25))
            assert torch.equal(vc[:, untouched], torch.full_like(vc[:, untouched], 6.25))

        # 4. Paged KV-only scatter + return_k=True via keyword query=None, key=
        kc_pg = torch.full((8, 4, 2, 256), -4.5, dtype=torch.bfloat16, device=device)
        vc_pg = torch.full_like(kc_pg, 3.5)
        _assert_prepare_parity(
            None,
            k_view,
            cos=cos,
            sin=sin,
            value=v_view,
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos,
            k_cache=kc_pg,
            v_cache=vc_pg,
            slot_indices=torch.tensor(
                [[0, 5, -2, 32, 11], [2, 7, 13, 19, 25]], dtype=torch.int32, device=device
            ),
            paged=True,
            return_k=True,
            as_kwargs=True,
        )

        # 5. Long MTP KV-only prefill (multi-token CTA loop, cache-free return_k=True, FP16)
        k_pre = torch.randn(2, 512, 4, 128, dtype=torch.float16, device=device)
        kw_pre = torch.randn(128, dtype=torch.float16, device=device) * 0.25
        cos_pre, sin_pre = _make_cos_sin((2, 512, 64), dtype=torch.float16, device=device, seed=406)
        _assert_prepare_parity(
            None, k_pre, cos=cos_pre, sin=sin_pre, k_norm=Norm.rms(kw_pre), return_k=True
        )

        # 6. Empty seq_len=0 (NoPE Q+KV, RoPE KV-only scatter & return_k=True)
        q_s0 = torch.empty((2, 0, 4, 64), dtype=torch.bfloat16, device=device)
        k_s0 = torch.empty((2, 0, 2, 64), dtype=torch.bfloat16, device=device)
        c_s0 = torch.empty((0, 32), dtype=torch.bfloat16, device=device)
        q_s0_out, k_s0_out = prepare_attention_qkv(
            q_s0, k_s0, q_norm=Norm.rms(), k_norm=Norm.rms(), return_k=True
        )
        assert (tuple(q_s0_out.shape), tuple(k_s0_out.shape)) == ((2, 0, 4, 64), (2, 0, 2, 64))
        assert (
            prepare_attention_qkv(
                None,
                k_s0,
                cos=c_s0,
                sin=c_s0,
                k_cache=torch.empty((2, 4, 2, 64), dtype=torch.bfloat16, device=device),
                slot_indices=torch.empty((2, 0), dtype=torch.int32, device=device),
            )
            is None
        )
        assert tuple(
            prepare_attention_qkv(None, k_s0, cos=c_s0, sin=c_s0, return_k=True).shape
        ) == (2, 0, 2, 64)


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_oob_positions_empty_tensors_and_zero_caches() -> None:
    device = torch.device("cuda")
    torch.manual_seed(99)
    q = torch.randn(2, 4, 4, 64, dtype=torch.float32, device=device)
    k = torch.randn(2, 4, 2, 64, dtype=torch.float32, device=device)
    v = torch.randn(2, 4, 2, 64, dtype=torch.float32, device=device)
    cos, sin = _make_cos_sin((8, 32), dtype=torch.float32, device=device, seed=5)
    pos = torch.tensor([[-1, 0, 7, 8], [100, 3, -5, 2]], dtype=torch.int32, device=device)
    slots = torch.tensor([[-1, 10, 0, 3], [5, -2, 1, 9]], dtype=torch.int32, device=device)

    with torch.inference_mode():
        _assert_prepare_parity(
            q,
            k,
            cos=cos,
            sin=sin,
            value=v,
            positions=pos,
            k_cache=torch.full((2, 4, 2, 64), 42.0, dtype=torch.float32, device=device),
            v_cache=torch.full((2, 4, 2, 64), -42.0, dtype=torch.float32, device=device),
            slot_indices=slots,
            return_k=True,
        )

        empty_cos = torch.empty((0, 32), dtype=torch.float32, device=device)
        q_zp, k_zp = prepare_attention_qkv(
            q,
            k,
            cos=empty_cos,
            sin=empty_cos,
            positions=pos,
            k_cache=torch.empty((2, 0, 2, 64), dtype=torch.float32, device=device),
            slot_indices=slots,
            return_k=True,
        )
        assert torch.allclose(q_zp, q)
        assert torch.allclose(k_zp, k)
        q_zpg = prepare_attention_qkv(
            q,
            k,
            cos=empty_cos,
            sin=empty_cos,
            positions=pos,
            k_cache=torch.empty((0, 4, 2, 64), dtype=torch.float32, device=device),
            slot_indices=slots,
            paged=True,
        )
        assert torch.allclose(q_zpg, q)

        c_s0 = torch.empty((0, 32), dtype=torch.bfloat16, device=device)
        q_s0_out, k_s0_out = prepare_attention_qkv(
            torch.empty((2, 0, 4, 64), dtype=torch.bfloat16, device=device),
            torch.empty((2, 0, 2, 64), dtype=torch.bfloat16, device=device),
            cos=c_s0,
            sin=c_s0,
            k_cache=torch.empty((2, 4, 2, 64), dtype=torch.bfloat16, device=device),
            slot_indices=torch.empty((2, 0), dtype=torch.int32, device=device),
            return_k=True,
        )
        assert (tuple(q_s0_out.shape), tuple(k_s0_out.shape)) == ((2, 0, 4, 64), (2, 0, 2, 64))


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_opcheck() -> None:
    device = torch.device("cuda")
    q = torch.randn(2, 3, 8, 64, dtype=torch.bfloat16, device=device)
    k = torch.randn(2, 3, 2, 64, dtype=torch.bfloat16, device=device)
    v = torch.randn(2, 3, 2, 64, dtype=torch.bfloat16, device=device)
    qw = torch.randn(64, dtype=torch.bfloat16, device=device)
    kw = torch.randn(64, dtype=torch.bfloat16, device=device)
    cos, sin = _make_cos_sin((32, 32), dtype=torch.float32, device=device, seed=21)
    pos = torch.tensor([[0, 1, 2], [4, 5, 6]], dtype=torch.int32, device=device)
    kc = torch.zeros(2, 16, 2, 64, dtype=torch.bfloat16, device=device)
    vc = torch.zeros(2, 16, 2, 64, dtype=torch.bfloat16, device=device)
    kp = torch.zeros(8, 4, 2, 64, dtype=torch.bfloat16, device=device)
    sl = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32, device=device)

    cases = [
        (q, k, cos, sin, None, qw, 1e-6, 1.0, kw, 1e-6, 1.0, pos, None, None, None, False, True),
        (q, k, cos, sin, v, qw, 1e-6, 1.0, kw, 1e-5, 0.0, pos, kc, vc, sl, False, False),
        (q, k, cos, sin, None, qw, 1e-6, 0.0, kw, 1e-6, 0.0, pos, kp, None, sl, True, True),
        (q, k, None, None, v, None, 1e-5, 0.0, None, 1e-5, 0.0, None, kc, vc, sl, False, True),
        (None, k, cos, sin, v, None, None, None, kw, 1e-6, 1.0, pos, kc, vc, sl, False, False),
        (
            None,
            k,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1e-5,
            0.0,
            None,
            None,
            None,
            None,
            False,
            True,
        ),
    ]
    with torch.inference_mode():
        for op_args in cases:
            torch.library.opcheck(
                torch.ops.piper_kernels.prepare_attention_qkv, op_args, test_utils=_OPCHECK_UTILS
            )


@_REQUIRE_GPU
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["rope_qkv", "nope_weightless", "kv_only"])
def test_gpu_torch_compile_fullgraph_dynamic(mode: str) -> None:
    """Verify fullgraph=True, dynamic=True Inductor compile across RoPE QKV, NoPE, and KV-only."""
    device = torch.device("cuda")
    torch.manual_seed({"rope_qkv": 31, "nope_weightless": 35, "kv_only": 33}[mode])
    qw = torch.randn(256, dtype=torch.bfloat16, device=device) * 0.2
    kw = torch.randn(256, dtype=torch.bfloat16, device=device) * 0.2
    cos, sin = _make_cos_sin((256, 64), dtype=torch.float32, device=device, seed=32)
    kc = torch.zeros(1, 64, 2, 256, dtype=torch.bfloat16, device=device)
    vc = torch.zeros(1, 64, 2, 256, dtype=torch.bfloat16, device=device)

    use_rope = mode != "nope_weightless"
    q_norm = (
        None
        if mode == "kv_only"
        else (Norm.rms(eps=1e-5) if not use_rope else Norm.rms(qw, eps=1e-5, weight_offset=1.0))
    )
    k_norm = (
        Norm.rms(eps=1e-5)
        if not use_rope
        else Norm.rms(kw, eps=1e-5 if mode == "rope_qkv" else 1e-6, weight_offset=1.0)
    )

    def fn(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos: torch.Tensor,
        slots: torch.Tensor,
        k_c: torch.Tensor,
        v_c: torch.Tensor,
    ) -> torch.Tensor:
        c_arg, s_arg, p_arg = (cos, sin, pos) if use_rope else (None, None, None)
        if mode == "kv_only":
            prepare_attention_qkv(
                None,
                k,
                cos=c_arg,
                sin=s_arg,
                value=v,
                k_norm=k_norm,
                positions=p_arg,
                k_cache=k_c,
                v_cache=v_c,
                slot_indices=slots,
            )
            return prepare_attention_qkv(
                query=None,
                key=k,
                cos=c_arg,
                sin=s_arg,
                k_norm=k_norm,
                positions=p_arg,
                return_k=True,
            )
        return prepare_attention_qkv(
            q,
            k,
            cos=c_arg,
            sin=s_arg,
            value=v,
            q_norm=q_norm,
            k_norm=k_norm,
            positions=p_arg,
            k_cache=k_c,
            v_cache=v_c,
            slot_indices=slots,
        )

    counter = CompileCounterWithBackend("inductor")
    torch._dynamo.reset()
    try:
        compiled = torch.compile(fn, fullgraph=True, dynamic=True, backend=counter)
        initial_frames = 0
        with torch.inference_mode():
            for seq_len in (2, 5, 11):
                q = torch.randn(1, seq_len, 16, 256, dtype=torch.bfloat16, device=device)
                k = torch.randn(1, seq_len, 2, 256, dtype=torch.bfloat16, device=device)
                v = torch.randn(1, seq_len, 2, 256, dtype=torch.bfloat16, device=device)
                pos = torch.arange(seq_len, device=device, dtype=torch.int32).unsqueeze(0) + 10
                slots = torch.arange(seq_len, device=device, dtype=torch.int32).unsqueeze(0) + 4
                for t in (q, k, v, pos, slots):
                    torch._dynamo.mark_dynamic(t, 1)
                kc.zero_()
                vc.zero_()
                k_ref, v_ref = kc.clone(), vc.clone()
                got = compiled(q, k, v, pos, slots, kc, vc)
                initial_frames = initial_frames or counter.frame_count
                ref = prepare_attention_qkv_reference(  # type: ignore[call-overload]
                    None if mode == "kv_only" else q,
                    k,
                    cos=cos if use_rope else None,
                    sin=sin if use_rope else None,
                    value=v,
                    q_norm=q_norm,
                    k_norm=k_norm,
                    positions=pos if use_rope else None,
                    k_cache=k_ref,
                    v_cache=v_ref,
                    slot_indices=slots,
                    return_k=(mode == "kv_only"),
                )
                torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(kc, k_ref, atol=2e-2, rtol=2e-2)
                assert torch.equal(vc, v_ref)
        assert initial_frames <= (2 if mode == "kv_only" else 1)
        assert counter.frame_count == initial_frames
        assert counter.op_count >= (2 if mode == "kv_only" else 1)
    finally:
        torch._dynamo.reset()


@_REQUIRE_GPU
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["rope_qkv", "nope_weightless", "kv_only"])
def test_gpu_cudagraph_capture_and_replay(mode: str) -> None:
    """Verify CUDA/HIP Graph capture and replay across RoPE QKV, NoPE, and S=4 KV-only catchup."""
    device = torch.device("cuda")
    torch.manual_seed({"rope_qkv": 55, "nope_weightless": 56, "kv_only": 57}[mode])
    seq_len = 4 if mode == "kv_only" else 1
    q_heads, head_dim = (32, 128) if mode == "nope_weightless" else (16, 256)
    use_rope = mode != "nope_weightless"

    qw = torch.randn(head_dim, dtype=torch.bfloat16, device=device) * 0.2
    kw = torch.randn(head_dim, dtype=torch.bfloat16, device=device) * 0.2
    cos, sin = (
        _make_cos_sin((128, 64), dtype=torch.float32, device=device, seed=56)
        if use_rope
        else (None, None)
    )
    q_buf = (
        None
        if mode == "kv_only"
        else torch.randn(1, seq_len, q_heads, head_dim, dtype=torch.bfloat16, device=device)
    )
    k_buf = torch.randn(1, seq_len, 2, head_dim, dtype=torch.bfloat16, device=device)
    v_buf = torch.randn(1, seq_len, 2, head_dim, dtype=torch.bfloat16, device=device)
    base_idx = torch.arange(seq_len, dtype=torch.int32, device=device).unsqueeze(0)
    pos_buf = base_idx.clone() if use_rope else None
    slot_buf = base_idx.clone()
    kc = torch.zeros(1, 16, 2, head_dim, dtype=torch.bfloat16, device=device)
    vc = torch.zeros(1, 16, 2, head_dim, dtype=torch.bfloat16, device=device)
    call_kw: dict[str, Any] = {
        "cos": cos,
        "sin": sin,
        "value": v_buf,
        "q_norm": (
            None
            if mode == "kv_only"
            else (Norm.rms(qw, weight_offset=1.0) if use_rope else Norm.rms(eps=1e-5))
        ),
        "k_norm": Norm.rms(kw, weight_offset=1.0) if use_rope else Norm.rms(eps=1e-5),
        "positions": pos_buf,
        "slot_indices": slot_buf,
    }

    with torch.inference_mode():
        prepare_attention_qkv(q_buf, k_buf, k_cache=kc, v_cache=vc, **call_kw)  # type: ignore[call-overload]
        torch.cuda.synchronize()
        kc.zero_()
        vc.zero_()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q_out = prepare_attention_qkv(q_buf, k_buf, k_cache=kc, v_cache=vc, **call_kw)  # type: ignore[call-overload]

        k_ref, v_ref = torch.zeros_like(kc), torch.zeros_like(vc)
        for step in range(4 if mode == "rope_qkv" else 3):
            if q_buf is not None:
                q_buf.copy_(torch.randn_like(q_buf))
            k_buf.copy_(torch.randn_like(k_buf))
            v_buf.copy_(torch.randn_like(v_buf))
            if pos_buf is not None:
                pos_buf.copy_(base_idx + step * 5 if mode == "kv_only" else base_idx + step + 10)
            slot_buf.copy_(
                base_idx + step * 4
                if mode == "kv_only"
                else base_idx + step * (3 if mode == "rope_qkv" else 2) + 1
            )
            graph.replay()
            torch.cuda.synchronize()

            q_ref = prepare_attention_qkv_reference(  # type: ignore[call-overload]
                q_buf, k_buf, k_cache=k_ref, v_cache=v_ref, **call_kw
            )
            if q_ref is not None:
                torch.testing.assert_close(q_out, q_ref, atol=2e-2, rtol=2e-2)
            else:
                assert q_out is None
            torch.testing.assert_close(kc, k_ref, atol=2e-2, rtol=2e-2)
            assert torch.equal(vc, v_ref)


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_integration_with_trellis_attention() -> None:
    """Verify Qwen4-shaped prepare_attention_qkv feeds trellis_attention directly."""
    device = torch.device("cuda")
    torch.manual_seed(77)
    pool = TrellisKVPagePool.empty(
        num_pages=2, kv_heads=2, head_dim=256, page_tokens=16, key_bpw=4, value_bpw=4, device=device
    )
    tail_k = torch.zeros(1, 16, 2, 256, dtype=torch.bfloat16, device=device)
    tail_v = torch.zeros(1, 16, 2, 256, dtype=torch.bfloat16, device=device)
    qn = Norm.rms(torch.zeros(256, dtype=torch.bfloat16, device=device), weight_offset=1.0)
    kn = Norm.rms(torch.zeros(256, dtype=torch.bfloat16, device=device), weight_offset=1.0)
    cos, sin = _make_cos_sin((64, 64), dtype=torch.float32, device=device, seed=78)
    num_pages = torch.tensor([0], dtype=torch.int32, device=device)

    with torch.inference_mode():
        for step in range(3):
            pos = torch.tensor([[step]], dtype=torch.int32, device=device)
            q_ready = prepare_attention_qkv(
                torch.randn(1, 1, 16, 256, dtype=torch.bfloat16, device=device),
                torch.randn(1, 1, 2, 256, dtype=torch.bfloat16, device=device),
                cos=cos,
                sin=sin,
                value=torch.randn(1, 1, 2, 256, dtype=torch.bfloat16, device=device),
                q_norm=qn,
                k_norm=kn,
                positions=pos,
                k_cache=tail_k,
                v_cache=tail_v,
                slot_indices=pos,
            )
            attn_out = trellis_attention(
                q_ready,
                pool,
                num_pages=num_pages,
                tail_key=tail_k,
                tail_value=tail_v,
                tail_len=torch.tensor([step + 1], dtype=torch.int32, device=device),
            )
            assert attn_out.shape == (1, 1, 16, 256)
            assert torch.isfinite(attn_out).all()


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_paged_page_tokens_variants_and_long_seq_grid_cap() -> None:
    """Verify page_tokens=1/3/16 and seq_len > 65535 grid capping."""
    device = torch.device("cuda")
    torch.manual_seed(101)

    with torch.inference_mode():
        batch, seq_len = 2, 7
        q = torch.randn(batch, seq_len, 4, 64, dtype=torch.bfloat16, device=device)
        k = torch.randn(batch, seq_len, 2, 64, dtype=torch.bfloat16, device=device)
        v = torch.randn_like(k)
        qn = Norm.rms(
            torch.randn(64, dtype=torch.bfloat16, device=device) * 0.25, weight_offset=1.0
        )
        kn = Norm.rms(
            torch.randn(64, dtype=torch.bfloat16, device=device) * 0.25, weight_offset=1.0
        )
        cos, sin = _make_cos_sin((64, 32), dtype=torch.float32, device=device, seed=102)
        pos = torch.arange(batch * seq_len, device=device, dtype=torch.int32).reshape(
            batch, seq_len
        )

        for page_tokens in (1, 3, 16):
            num_pages = math.ceil((batch * seq_len * 2 + 4) / page_tokens) + 2
            kc = torch.full(
                (num_pages, page_tokens, 2, 64), 9.5, dtype=torch.bfloat16, device=device
            )
            vc = torch.full_like(kc, -6.5)
            slots = (
                torch.arange(batch * seq_len, device=device, dtype=torch.int32) * 2 + 1
            ).reshape(batch, seq_len)
            slots[0, 2] = -1
            slots[1, 5] = num_pages * page_tokens + 3
            _assert_prepare_parity(
                q,
                k,
                cos=cos,
                sin=sin,
                value=v,
                q_norm=qn,
                k_norm=kn,
                positions=pos,
                k_cache=kc,
                v_cache=vc,
                slot_indices=slots,
                paged=True,
            )

        # seq_len > 65535 (CUDA/HIP gridDim.y cap) -> forces multi-token runtime loop
        long_s = 65540
        q_long = torch.randn(1, long_s, 2, 64, dtype=torch.bfloat16, device=device)
        k_long = torch.randn(1, long_s, 1, 64, dtype=torch.bfloat16, device=device)
        v_long = torch.randn_like(k_long)
        cos_l, sin_l = _make_cos_sin((128, 32), dtype=torch.float32, device=device, seed=103)
        pos_l = (torch.arange(long_s, device=device, dtype=torch.int32) % 128).unsqueeze(0)
        kc_l = torch.zeros(1, long_s, 1, 64, dtype=torch.bfloat16, device=device)
        vc_l = torch.zeros_like(kc_l)
        q_long_out = prepare_attention_qkv(
            q_long,
            k_long,
            cos=cos_l,
            sin=sin_l,
            value=v_long,
            q_norm=qn,
            k_norm=kn,
            positions=pos_l,
            k_cache=kc_l,
            v_cache=vc_l,
            slot_indices=torch.arange(long_s, device=device, dtype=torch.int32).unsqueeze(0),
        )
        for sl in (slice(0, 16), slice(65530, 65540)):
            sub_len = sl.stop - sl.start
            k_sub, v_sub = (
                torch.zeros(1, sub_len, 1, 64, dtype=torch.bfloat16, device=device),
                torch.zeros(1, sub_len, 1, 64, dtype=torch.bfloat16, device=device),
            )
            q_sub = prepare_attention_qkv_reference(
                q_long[:, sl],
                k_long[:, sl],
                cos=cos_l,
                sin=sin_l,
                value=v_long[:, sl],
                q_norm=qn,
                k_norm=kn,
                positions=pos_l[:, sl],
                k_cache=k_sub,
                v_cache=v_sub,
                slot_indices=torch.arange(sub_len, device=device, dtype=torch.int32).unsqueeze(0),
            )
            torch.testing.assert_close(q_long_out[:, sl], q_sub, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(kc_l[:, sl], k_sub, atol=2e-2, rtol=2e-2)
            assert torch.equal(vc_l[:, sl], v_sub)


# ---------------------------------------------------------------------------
# Pure-CPU 4-role tuning and planner tests
# ---------------------------------------------------------------------------


def test_nvidia_qkv_prepare_planner_preserves_pdl_and_occupancy_clamp() -> None:
    """Verify NVIDIA SM8x/SM12x tuning tables match PDL, warp, and tokens_per_cta contracts."""
    sm80, sm89 = AcceleratorTarget("cuda", "sm80"), AcceleratorTarget("cuda", "sm89")
    sm120, sm121 = AcceleratorTarget("cuda", "sm120"), AcceleratorTarget("cuda", "sm121")

    for tgt, expect_pdl in ((sm80, False), (sm89, False), (sm120, True), (sm121, True)):
        dec = nvidia_backend.BACKEND.select_plan(
            tgt, total_tokens=16, total_heads=48, head_dim=64, num_multiprocessors=170
        )
        assert (dec.num_warps, dec.tokens_per_cta, dec.use_pdl) == (1, 1, expect_pdl)
        assert (
            nvidia_backend.BACKEND.select_plan(
                tgt, total_tokens=17, total_heads=48, head_dim=64, num_multiprocessors=170
            ).use_pdl
            is False
        )

    plan_cases = [
        (sm80, 200, 48, 64, 170, (1, 4)),
        (sm120, 64, 48, 64, 170, (1, 1)),
        (sm120, 100, 48, 64, 170, (1, 2)),
        (sm120, 200, 48, 64, 170, (1, 4)),
        (sm120, 400, 48, 64, 170, (1, 8)),
        (sm89, 4096, 48, 128, 64, (1, 4)),
        (sm89, 4096, 48, 256, 64, (1, 2)),
        (sm89, 4096, 12, 512, 64, (2, 1)),
        (sm89, 4096, 6, 1024, 64, (4, 1)),
    ]
    for tgt, tokens, heads, hd, mps, expected in plan_cases:
        plan = nvidia_backend.BACKEND.select_plan(
            tgt, total_tokens=tokens, total_heads=heads, head_dim=hd, num_multiprocessors=mps
        )
        assert (plan.num_warps, plan.tokens_per_cta) == expected


def test_amd_qkv_prepare_planner_clamps_tokens_per_cta_by_cu_occupancy() -> None:
    """Verify AMD RDNA4 planner scales occupancy clamping by CUs (2 per WGP) when block_size > 1."""
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    base = amd_tuning.ARCH_TUNINGS["gfx1201"]
    grouped = amd_backend.make_backend(
        replace(
            base,
            prepare=TraitTable(
                traits=("head_dim",),
                entries={
                    **base.prepare.entries,
                    (64,): BlockConfig(block_size=8, num_warps=1),
                },
            ),
        )
    )
    # RX 9070 XT: 32 WGPs * 2 CUs/WGP * 14 CTAs/CU = 896 target CTAs.
    # With 48 heads: 16*48=768 < 896 -> tpc=1; 64*48=3072 -> tpc=2; 256*48=12288 -> tpc=8.
    amd_cases = [
        (gfx1201, 16, 48, 32, 1),
        (gfx1201, 64, 48, 32, 2),
        (gfx1201, 128, 48, 32, 4),
        (gfx1201, 256, 48, 32, 8),
        # RX 9060 XT: 16 WGPs * 2 CUs/WGP * 14 CTAs/CU = 448 target CTAs -> hits tpc=4 at 64 tokens.
        (gfx1200, 64, 48, 16, 4),
    ]
    for tgt, tokens, heads, mps, expected_tpc in amd_cases:
        plan = grouped.select_plan(
            tgt, total_tokens=tokens, total_heads=heads, head_dim=64, num_multiprocessors=mps
        )
        assert (plan.num_warps, plan.tokens_per_cta, plan.use_pdl) == (1, expected_tpc, False)


def test_qkv_prepare_validate_tuning_rejects_invalid_tables() -> None:
    """Verify both NVIDIA and AMD validate_tuning reject physical, ABI, and PDL errors."""
    sm89 = nvidia_tuning.ARCH_TUNINGS["sm89"]
    for bad_limit in (16, None):
        with pytest.raises(ValueError, match="requires PDL"):
            nvidia_tuning.validate_tuning(
                replace(sm89, pdl_max_tokens=DispatchThreshold(limit=bad_limit)),
                arch="sm89",
            )
    with pytest.raises(ValueError, match="block_size"):
        nvidia_tuning.validate_tuning(
            replace(
                sm89,
                prepare=TraitTable(
                    traits=("head_dim",),
                    entries={
                        **sm89.prepare.entries,
                        (64,): BlockConfig(block_size=16, num_warps=1),
                    },
                ),
            ),
            arch="sm89",
        )
    with pytest.raises(ValueError, match="keys mismatch"):
        nvidia_tuning.validate_tuning(
            replace(
                sm89,
                prepare=TraitTable(
                    traits=("head_dim",),
                    entries={(64,): BlockConfig(block_size=1, num_warps=1)},
                ),
            ),
            arch="sm89",
        )

    gfx = amd_tuning.ARCH_TUNINGS["gfx1201"]
    with pytest.raises(ValueError, match="num_warps"):
        amd_tuning.validate_tuning(
            replace(
                gfx,
                prepare=TraitTable(
                    traits=("head_dim",),
                    entries={**gfx.prepare.entries, (64,): BlockConfig(block_size=1, num_warps=16)},
                ),
            ),
            arch="gfx1201",
        )

    cpu = AcceleratorTarget("cpu", "cpu")
    with pytest.raises(ValueError, match="NVIDIA"):
        nvidia_backend.BACKEND.select_plan(cpu, total_tokens=1, total_heads=8, head_dim=64)
    with pytest.raises(ValueError, match="AMD RDNA4"):
        amd_backend.BACKEND.select_plan(cpu, total_tokens=1, total_heads=8, head_dim=64)


@_REQUIRE_GPU
@pytest.mark.gpu
def test_qkv_prepare_dispatch_explicit_target_avoids_host_device_probes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passing explicit target= must never probe host GPU properties or SM count."""
    device = torch.device("cuda")
    q = torch.randn((1, 16, 8, 64), dtype=torch.bfloat16, device=device)
    explicit = (
        AcceleratorTarget("hip", "gfx1201")
        if rdna4_available()
        else AcceleratorTarget("cuda", "sm89")
    )
    forbid_device_probes(monkeypatch, "explicit target must not probe host GPU properties")
    q_out, k_out = qkv_dispatch.prepare_attention_qkv_dispatch(
        q,
        None,
        cos=None,
        sin=None,
        value=None,
        q_norm=None,
        k_norm=None,
        positions=None,
        k_cache=None,
        v_cache=None,
        slot_indices=None,
        paged=False,
        return_k=False,
        target=explicit,
    )
    assert q_out.shape == q.shape
    assert k_out.numel() == 0


@_REQUIRE_GPU
@pytest.mark.gpu
def test_prepare_attention_qkv_unsupported_gpu_preserves_cache_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda")
    cos, sin = _make_cos_sin((2, 64), dtype=torch.bfloat16, device=device)
    cases = []
    for batch in (1, 0):
        q = torch.randn((batch, 2, 4, 64), dtype=torch.bfloat16, device=device)
        k = torch.randn((batch, 2, 2, 64), dtype=torch.bfloat16, device=device)
        v = torch.randn((batch, 2, 2, 64), dtype=torch.bfloat16, device=device)
        kc = torch.full((batch, 8, 2, 64), 7.5, dtype=torch.bfloat16, device=device)
        vc = torch.full((batch, 8, 2, 64), -3.25, dtype=torch.bfloat16, device=device)
        slots = torch.zeros((batch, 2), dtype=torch.int32, device=device)
        cases.append((q, k, v, kc, vc, slots, kc.clone(), vc.clone(), kc._version, vc._version))

    mock_cuda_target(monkeypatch, (7, 5))
    for q, k, v, kc, vc, slots, kc_before, vc_before, kc_ver, vc_ver in cases:
        with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
            prepare_attention_qkv(
                q, k, cos=cos, sin=sin, value=v, k_cache=kc, v_cache=vc, slot_indices=slots
            )
        assert (kc._version, vc._version) == (kc_ver, vc_ver)
        assert torch.equal(kc, kc_before)
        assert torch.equal(vc, vc_before)
