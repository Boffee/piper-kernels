"""Public-contract tests for fused ``prepare_attention_qkv`` (QK-Norm + RoPE + KV scatter)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import pytest
import torch
from _accelerators import rdna4_available, sm8x_available, sm12x_available
from _triton_inspection import record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import (
    TrellisKVPagePool,
    prepare_attention_qkv,
    trellis_attention,
)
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
    return torch.cos(angles).to(dtype=dtype, device=device), torch.sin(angles).to(
        dtype=dtype, device=device
    )


def _tol_for_dtype(dtype: torch.dtype) -> tuple[float, float]:
    if dtype is torch.float32:
        return 1e-5, 1e-5
    if dtype is torch.float16:
        return 3e-3, 3e-3
    return 2e-2, 2e-2


# ---------------------------------------------------------------------------
# Portable CPU / meta / FakeTensorMode & validation contract tests
# ---------------------------------------------------------------------------


def test_cpu_rejected_before_mutating_caches() -> None:
    q = torch.randn(1, 2, 4, 64, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 2, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 2, 64, dtype=torch.bfloat16)
    cos, sin = _make_cos_sin((2, 64), dtype=torch.bfloat16, device="cpu")
    k_cache = torch.full((1, 8, 2, 64), 7.5, dtype=torch.bfloat16)
    v_cache = torch.full((1, 8, 2, 64), -3.25, dtype=torch.bfloat16)
    slots = torch.tensor([[0, 1]], dtype=torch.int32)

    with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
        prepare_attention_qkv(
            q,
            k,
            cos=cos,
            sin=sin,
            value=v,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slots,
        )

    assert torch.equal(k_cache, torch.full_like(k_cache, 7.5))
    assert torch.equal(v_cache, torch.full_like(v_cache, -3.25))

    with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
        prepare_attention_qkv(
            None,
            k,
            cos=cos,
            sin=sin,
            value=v,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slots,
        )

    assert torch.equal(k_cache, torch.full_like(k_cache, 7.5))
    assert torch.equal(v_cache, torch.full_like(v_cache, -3.25))


def test_meta_tracing_shapes_and_modes() -> None:
    q = torch.empty((2, 5, 16, 256), dtype=torch.bfloat16, device="meta")
    k = torch.empty((2, 5, 2, 256), dtype=torch.bfloat16, device="meta")
    v = torch.empty((2, 5, 2, 256), dtype=torch.bfloat16, device="meta")
    qw = torch.empty((256,), dtype=torch.bfloat16, device="meta")
    kw = torch.empty((256,), dtype=torch.bfloat16, device="meta")
    cos = torch.empty((1024, 64), dtype=torch.float32, device="meta")
    sin = torch.empty((1024, 64), dtype=torch.float32, device="meta")
    pos = torch.empty((2, 5), dtype=torch.int32, device="meta")
    k_cache = torch.empty((8, 16, 2, 256), dtype=torch.bfloat16, device="meta")
    v_cache = torch.empty((8, 16, 2, 256), dtype=torch.bfloat16, device="meta")
    slots = torch.empty((2, 5), dtype=torch.int32, device="meta")

    with torch.inference_mode():
        q_only = prepare_attention_qkv(
            q,
            cos=cos,
            sin=sin,
            q_norm=Norm.rms(qw, weight_offset=1.0),
            positions=pos,
        )
        assert q_only.device.type == "meta"
        assert tuple(q_only.shape) == (2, 5, 16, 256)

        q_nope_weightless = prepare_attention_qkv(
            q,
            k,
            value=v,
            q_norm=Norm.rms(eps=1e-5),
            k_norm=Norm.rms(eps=1e-5),
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slots,
            paged=True,
        )
        assert q_nope_weightless.device.type == "meta"
        assert tuple(q_nope_weightless.shape) == (2, 5, 16, 256)

        q_prefill, k_prefill = prepare_attention_qkv(
            q,
            k,
            cos=cos,
            sin=sin,
            q_norm=Norm.rms(qw),
            k_norm=Norm.rms(kw),
            positions=pos,
            return_k=True,
        )
        assert tuple(q_prefill.shape) == (2, 5, 16, 256)
        assert tuple(k_prefill.shape) == (2, 5, 2, 256)

        q_paged = prepare_attention_qkv(
            q,
            k,
            cos=cos,
            sin=sin,
            value=v,
            q_norm=Norm.rms(qw),
            k_norm=Norm.rms(kw),
            positions=pos,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slots,
            paged=True,
        )
        assert tuple(q_paged.shape) == (2, 5, 16, 256)

        kv_scatter = prepare_attention_qkv(
            None,
            k,
            cos=cos,
            sin=sin,
            value=v,
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slots,
            paged=True,
        )
        assert kv_scatter is None

        k_only_out = prepare_attention_qkv(
            query=None,
            key=k,
            cos=cos,
            sin=sin,
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos,
            return_k=True,
        )
        assert k_only_out.device.type == "meta"
        assert tuple(k_only_out.shape) == (2, 5, 2, 256)

        k_only_nope = prepare_attention_qkv(
            query=None,
            key=k,
            k_norm=Norm.rms(),
            return_k=True,
        )
        assert k_only_nope.device.type == "meta"
        assert tuple(k_only_nope.shape) == (2, 5, 2, 256)


def test_fake_tensor_mode_symbolic_shapes() -> None:
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env), torch.inference_mode():
        b = shape_env.create_unbacked_symint()
        s = shape_env.create_unbacked_symint()
        cap = shape_env.create_unbacked_symint()
        max_pos = shape_env.create_unbacked_symint()
        torch._check(b >= 1)
        torch._check(s >= 1)
        torch._check(cap >= 1)
        torch._check(max_pos >= 1)

        q = torch.empty((b, s, 16, 256), dtype=torch.bfloat16, device="cuda")
        k = torch.empty((b, s, 2, 256), dtype=torch.bfloat16, device="cuda")
        v = torch.empty((b, s, 2, 256), dtype=torch.bfloat16, device="cuda")
        qw = torch.empty((256,), dtype=torch.bfloat16, device="cuda")
        kw = torch.empty((256,), dtype=torch.bfloat16, device="cuda")
        cos = torch.empty((max_pos, 64), dtype=torch.float32, device="cuda")
        sin = torch.empty((max_pos, 64), dtype=torch.float32, device="cuda")
        pos = torch.empty((b, s), dtype=torch.int32, device="cuda")
        k_cache = torch.empty((b, cap, 2, 256), dtype=torch.bfloat16, device="cuda")
        v_cache = torch.empty((b, cap, 2, 256), dtype=torch.bfloat16, device="cuda")
        slots = torch.empty((b, s), dtype=torch.int32, device="cuda")

        q_out, k_out = prepare_attention_qkv(
            q,
            k,
            cos=cos,
            sin=sin,
            value=v,
            q_norm=Norm.rms(qw, eps=1e-6, weight_offset=1.0),
            k_norm=Norm.rms(kw, eps=1e-5, weight_offset=1.0),
            positions=pos,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slots,
            return_k=True,
        )
        assert tuple(q_out.shape) == (b, s, 16, 256)
        assert tuple(k_out.shape) == (b, s, 2, 256)
        assert q_out.dtype is torch.bfloat16

        q_nope, k_nope = prepare_attention_qkv(
            q,
            k,
            q_norm=Norm.rms(eps=1e-5),
            k_norm=Norm.rms(eps=1e-5),
            return_k=True,
        )
        assert tuple(q_nope.shape) == (b, s, 16, 256)
        assert tuple(k_nope.shape) == (b, s, 2, 256)

    torch._dynamo.reset()
    counter = CompileCounterWithBackend("eager")
    qw_meta = torch.empty((64,), dtype=torch.bfloat16, device="meta")
    fixed_norm = Norm.rms(qw_meta, eps=1e-5, weight_offset=1.0)

    def fn_dyn_seq(q_in: torch.Tensor, c: torch.Tensor, s_in: torch.Tensor) -> torch.Tensor:
        return prepare_attention_qkv(q_in, cos=c, sin=s_in, q_norm=fixed_norm)

    compiled_seq = torch.compile(fn_dyn_seq, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for seq_len in (2, 5, 13):
            q_meta = torch.empty((1, seq_len, 8, 64), dtype=torch.bfloat16, device="meta")
            c_meta = torch.empty((seq_len, 32), dtype=torch.bfloat16, device="meta")
            s_meta = torch.empty((seq_len, 32), dtype=torch.bfloat16, device="meta")
            for t in (q_meta, c_meta, s_meta):
                torch._dynamo.mark_dynamic(t, 1 if t.ndim == 4 else 0)
            assert tuple(compiled_seq(q_meta, c_meta, s_meta).shape) == (1, seq_len, 8, 64)
    assert counter.frame_count == 1
    torch._dynamo.reset()


def test_nope_and_norm_dynamic_compile_meta() -> None:
    torch._dynamo.reset()
    nope_counter = CompileCounterWithBackend("eager")
    weightless_norm = Norm.rms(eps=1e-5)

    def fn_dyn_nope(q_in: torch.Tensor) -> torch.Tensor:
        return prepare_attention_qkv(q_in, q_norm=weightless_norm)

    compiled_nope = torch.compile(fn_dyn_nope, backend=nope_counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for seq_len in (2, 5, 13):
            q_meta = torch.empty((1, seq_len, 8, 64), dtype=torch.bfloat16, device="meta")
            torch._dynamo.mark_dynamic(q_meta, 1)
            assert tuple(compiled_nope(q_meta).shape) == (1, seq_len, 8, 64)
    assert nope_counter.frame_count == 1

    torch._dynamo.reset()
    qw_meta = torch.empty((64,), dtype=torch.bfloat16, device="meta")

    def fn_dyn_scalars(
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

    compiled_scalars = torch.compile(fn_dyn_scalars, backend="eager", fullgraph=True, dynamic=True)
    cold_scalars = torch.compile(fn_dyn_scalars, backend="eager", fullgraph=True, dynamic=True)
    q_meta = torch.empty((1, 4, 8, 64), dtype=torch.bfloat16, device="meta")
    c_meta = torch.empty((4, 32), dtype=torch.bfloat16, device="meta")
    s_meta = torch.empty((4, 32), dtype=torch.bfloat16, device="meta")
    with torch.inference_mode():
        for bad_eps in (-1.0, math.inf, -math.inf, math.nan):
            with pytest.raises((ValueError, RuntimeError, torch._dynamo.exc.TorchDynamoException)):
                cold_scalars(q_meta, qw_meta, c_meta, s_meta, bad_eps, 0.0)
        for eps_val, off_val in ((1e-6, 0.0), (1e-5, 1.0), (0.0, -0.5)):
            assert tuple(
                compiled_scalars(q_meta, qw_meta, c_meta, s_meta, eps_val, off_val).shape
            ) == (1, 4, 8, 64)
        for bad_eps in (-1.0, math.inf, -math.inf, math.nan):
            with pytest.raises((ValueError, RuntimeError, torch._dynamo.exc.TorchDynamoException)):
                compiled_scalars(q_meta, qw_meta, c_meta, s_meta, bad_eps, 0.0)
        for bad_offset in (math.inf, -math.inf, math.nan):
            with pytest.raises((ValueError, RuntimeError, torch._dynamo.exc.TorchDynamoException)):
                compiled_scalars(q_meta, qw_meta, c_meta, s_meta, 1e-6, bad_offset)
    torch._dynamo.reset()


def test_kv_only_fake_tensor_and_dynamic_compile_meta() -> None:
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env), torch.inference_mode():
        b = shape_env.create_unbacked_symint()
        s = shape_env.create_unbacked_symint()
        cap = shape_env.create_unbacked_symint()
        max_pos = shape_env.create_unbacked_symint()
        torch._check(b >= 1)
        torch._check(s >= 1)
        torch._check(cap >= 1)
        torch._check(max_pos >= 1)

        k = torch.empty((b, s, 2, 256), dtype=torch.bfloat16, device="cuda")
        v = torch.empty((b, s, 2, 256), dtype=torch.bfloat16, device="cuda")
        kw = torch.empty((256,), dtype=torch.bfloat16, device="cuda")
        cos = torch.empty((max_pos, 64), dtype=torch.float32, device="cuda")
        sin = torch.empty((max_pos, 64), dtype=torch.float32, device="cuda")
        pos = torch.empty((b, s), dtype=torch.int32, device="cuda")
        k_cache = torch.empty((b, cap, 2, 256), dtype=torch.bfloat16, device="cuda")
        v_cache = torch.empty((b, cap, 2, 256), dtype=torch.bfloat16, device="cuda")
        slots = torch.empty((b, s), dtype=torch.int32, device="cuda")

        assert (
            prepare_attention_qkv(
                None,
                k,
                cos=cos,
                sin=sin,
                value=v,
                k_norm=Norm.rms(kw, eps=1e-6, weight_offset=1.0),
                positions=pos,
                k_cache=k_cache,
                v_cache=v_cache,
                slot_indices=slots,
            )
            is None
        )
        k_only = prepare_attention_qkv(
            query=None,
            key=k,
            cos=cos,
            sin=sin,
            k_norm=Norm.rms(kw, eps=1e-6, weight_offset=1.0),
            positions=pos,
            return_k=True,
        )
        assert tuple(k_only.shape) == (b, s, 2, 256)
        assert k_only.dtype is torch.bfloat16

    torch._dynamo.reset()
    counter = CompileCounterWithBackend("eager")

    def fn_dyn_kv(k_in: torch.Tensor, c: torch.Tensor, s_in: torch.Tensor) -> torch.Tensor:
        return prepare_attention_qkv(None, k_in, cos=c, sin=s_in, return_k=True)

    compiled_kv = torch.compile(fn_dyn_kv, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for seq_len in (2, 5, 13):
            k_meta = torch.empty((1, seq_len, 2, 64), dtype=torch.bfloat16, device="meta")
            c_meta = torch.empty((seq_len, 32), dtype=torch.bfloat16, device="meta")
            s_meta = torch.empty((seq_len, 32), dtype=torch.bfloat16, device="meta")
            for t in (k_meta, c_meta, s_meta):
                torch._dynamo.mark_dynamic(t, 1 if t.ndim == 4 else 0)
            assert tuple(compiled_kv(k_meta, c_meta, s_meta).shape) == (1, seq_len, 2, 64)
    assert counter.frame_count == 1
    torch._dynamo.reset()


def test_validation_errors_on_meta() -> None:
    q = torch.empty((2, 4, 8, 64), dtype=torch.bfloat16, device="meta")
    k = torch.empty((2, 4, 2, 64), dtype=torch.bfloat16, device="meta")
    v = torch.empty((2, 4, 2, 64), dtype=torch.bfloat16, device="meta")
    cos = torch.empty((4, 32), dtype=torch.bfloat16, device="meta")
    sin = torch.empty((4, 32), dtype=torch.bfloat16, device="meta")
    k_cache = torch.empty((2, 16, 2, 64), dtype=torch.bfloat16, device="meta")
    v_cache = torch.empty((2, 16, 2, 64), dtype=torch.bfloat16, device="meta")
    slots = torch.empty((2, 4), dtype=torch.int32, device="meta")

    with pytest.raises(ValueError, match="k_cache or return_k=True"):
        prepare_attention_qkv(q, k, cos=cos, sin=sin)

    with pytest.raises(ValueError, match="even integer"):
        prepare_attention_qkv(
            q,
            cos=torch.empty((4, 33), dtype=torch.bfloat16, device="meta"),
            sin=torch.empty((4, 33), dtype=torch.bfloat16, device="meta"),
        )

    with pytest.raises(ValueError, match="key is required"):
        prepare_attention_qkv(q, cos=cos, sin=sin, return_k=True)  # type: ignore[call-overload]

    with pytest.raises(ValueError, match="slot_indices is required"):
        prepare_attention_qkv(q, k, cos=cos, sin=sin, k_cache=k_cache)

    with pytest.raises(ValueError, match="value and v_cache must either both"):
        prepare_attention_qkv(q, k, cos=cos, sin=sin, value=v, k_cache=k_cache, slot_indices=slots)

    bad_v = torch.empty((2, 4, 2, 32), dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="value must match key"):
        prepare_attention_qkv(
            q,
            k,
            cos=cos,
            sin=sin,
            value=bad_v,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slots,
        )

    with pytest.raises(ValueError, match="paged=True and batch != 1"):
        prepare_attention_qkv(
            q,
            k,
            cos=cos,
            sin=sin,
            k_cache=torch.empty((4, 8, 2, 64), dtype=torch.bfloat16, device="meta"),
            slot_indices=torch.empty((4,), dtype=torch.int32, device="meta"),
            paged=True,
        )

    with pytest.raises(TypeError, match="paged must be a bool"):
        prepare_attention_qkv(q, cos=cos, sin=sin, paged=1)  # type: ignore[arg-type]

    bad_q = torch.empty((2, 4, 8, 128), dtype=torch.bfloat16, device="meta")[..., ::2]
    with pytest.raises(ValueError, match="contiguous along its last dimension"):
        prepare_attention_qkv(bad_q, cos=cos, sin=sin)

    with pytest.raises(ValueError, match="paged k_cache page_tokens must be >= 1"):
        prepare_attention_qkv(
            q,
            k,
            cos=cos,
            sin=sin,
            k_cache=torch.empty((4, 0, 2, 64), dtype=torch.bfloat16, device="meta"),
            slot_indices=slots,
            paged=True,
        )

    with pytest.raises(ValueError, match="at least one of query or key"):
        prepare_attention_qkv(None, cos=cos, sin=sin)  # type: ignore[call-overload]

    with pytest.raises(ValueError, match="k_cache or return_k=True"):
        prepare_attention_qkv(None, k, cos=cos, sin=sin)

    bad_k = torch.empty((2, 4, 2, 128), dtype=torch.bfloat16, device="meta")[..., ::2]
    with pytest.raises(ValueError, match="contiguous along its last dimension"):
        prepare_attention_qkv(None, bad_k, cos=cos, sin=sin, return_k=True)

    with pytest.raises(ValueError, match="key heads must be >= 1"):
        prepare_attention_qkv(
            None,
            torch.empty((2, 4, 0, 64), dtype=torch.bfloat16, device="meta"),
            cos=cos,
            sin=sin,
            return_k=True,
        )


def test_nope_and_norm_validation_errors_on_meta() -> None:
    q = torch.empty((2, 4, 8, 64), dtype=torch.bfloat16, device="meta")
    k = torch.empty((2, 4, 2, 64), dtype=torch.bfloat16, device="meta")
    w = torch.empty((64,), dtype=torch.bfloat16, device="meta")
    cos = torch.empty((4, 32), dtype=torch.bfloat16, device="meta")
    sin = torch.empty((4, 32), dtype=torch.bfloat16, device="meta")
    pos = torch.empty((2, 4), dtype=torch.int32, device="meta")
    k_cache = torch.empty((2, 16, 2, 64), dtype=torch.bfloat16, device="meta")
    slots = torch.empty((2, 4), dtype=torch.int32, device="meta")

    with pytest.raises(ValueError, match="cos and sin must both be provided or both be None"):
        prepare_attention_qkv(q, cos=cos)

    with pytest.raises(ValueError, match="cos and sin must both be provided or both be None"):
        prepare_attention_qkv(q, sin=sin)

    with pytest.raises(ValueError, match="positions requires cos and sin"):
        prepare_attention_qkv(q, positions=pos)

    with pytest.raises(ValueError, match="key is required"):
        prepare_attention_qkv(q, cos=cos, sin=sin, k_norm=Norm.rms(w))

    with pytest.raises(ValueError, match="key is required"):
        prepare_attention_qkv(q, k_norm=Norm.rms())

    with pytest.raises(TypeError, match="must be a Norm or None"):
        prepare_attention_qkv(q, q_norm=w)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=r"does not support Norm\.layer"):
        prepare_attention_qkv(q, q_norm=Norm.layer(w))

    with pytest.raises(ValueError, match="does not support gated Norm"):
        prepare_attention_qkv(q, q_norm=Norm.rms(w, gate=q))

    with pytest.raises(ValueError, match=r"does not support Norm\.layer"):
        prepare_attention_qkv(q, k, k_norm=Norm.layer(w), return_k=True)

    with pytest.raises(ValueError, match="does not support gated Norm"):
        prepare_attention_qkv(q, k, k_norm=Norm.rms(w, gate=k), return_k=True)

    with pytest.raises(ValueError, match=r"must have shape \(64,\)"):
        prepare_attention_qkv(
            q, q_norm=Norm.rms(torch.empty((8, 64), dtype=torch.bfloat16, device="meta"))
        )

    with pytest.raises(ValueError, match="non-negative"):
        torch.ops.piper_kernels.prepare_attention_qkv(q, None, cos, sin, None, w, -1.0)

    with pytest.raises(ValueError, match="weight_offset requires weight"):
        torch.ops.piper_kernels.prepare_attention_qkv(q, None, cos, sin, None, None, 1e-6, 1.0)

    with pytest.raises(ValueError, match="query is required when q_norm is provided"):
        prepare_attention_qkv(
            None,
            k,
            cos=cos,
            sin=sin,
            q_norm=Norm.rms(w),  # type: ignore[arg-type]
            k_cache=k_cache,
            slot_indices=slots,
        )

    with pytest.raises(ValueError, match="query is required when q_norm is provided"):
        prepare_attention_qkv(
            None,
            k,
            q_norm=Norm.rms(),  # type: ignore[arg-type]
            return_k=True,
        )


def test_autograd_and_aliasing_validation_on_cpu_tensors() -> None:
    cos_f, sin_f = _make_cos_sin((2, 64), dtype=torch.float32, device="cpu")
    q = torch.randn(1, 2, 4, 64, dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        prepare_attention_qkv(q, cos=cos_f, sin=sin_f)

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

    with pytest.raises(ValueError, match="k_cache and v_cache must not overlap"):
        prepare_attention_qkv(
            q_bf,
            k_bf,
            cos=cos_bf,
            sin=sin_bf,
            value=v_bf,
            k_cache=kv_shared,
            v_cache=kv_shared,
            slot_indices=slots,
        )

    base = torch.zeros(512, dtype=torch.bfloat16)
    bad_cache = base.as_strided((1, 4, 2, 64), (512, 64, 64, 1))
    with pytest.raises(ValueError, match="self-overlapping strides"):
        prepare_attention_qkv(
            q_bf, k_bf, cos=cos_bf, sin=sin_bf, k_cache=bad_cache, slot_indices=slots
        )

    bcast_cache = torch.zeros(1, 1, 2, 64, dtype=torch.bfloat16).expand(1, 4, 2, 64)
    with pytest.raises(ValueError, match="broadcast or negative strides"):
        prepare_attention_qkv(
            q_bf, k_bf, cos=cos_bf, sin=sin_bf, k_cache=bcast_cache, slot_indices=slots
        )

    k_alias = kv_shared[:, :2]
    with pytest.raises(ValueError, match="key must not overlap k_cache"):
        prepare_attention_qkv(
            q_bf, k_alias, cos=cos_bf, sin=sin_bf, k_cache=kv_shared, slot_indices=slots
        )

    with torch.inference_mode():
        inf_cache = torch.zeros(1, 8, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="Cannot mutate inference k_cache"):
        prepare_attention_qkv(
            q_bf, k_bf, cos=cos_bf, sin=sin_bf, k_cache=inf_cache, slot_indices=slots
        )

    k_grad = torch.randn(1, 2, 2, 64, dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="does not support autograd"):
        prepare_attention_qkv(None, k_grad, cos=cos_f, sin=sin_f, return_k=True)

    with pytest.raises(ValueError, match="key must not overlap k_cache"):
        prepare_attention_qkv(
            None, k_alias, cos=cos_bf, sin=sin_bf, k_cache=kv_shared, slot_indices=slots
        )


def test_reference_cpu_sanity() -> None:
    torch.manual_seed(42)
    q = torch.randn(2, 3, 4, 16, dtype=torch.float32)
    k = torch.randn(2, 3, 2, 16, dtype=torch.float32)
    v = torch.randn(2, 3, 2, 16, dtype=torch.float32)
    qw = torch.randn(16, dtype=torch.float32)
    kw = torch.randn(16, dtype=torch.float32)
    cos, sin = _make_cos_sin((32, 8), dtype=torch.float32, device="cpu", seed=1)
    pos = torch.tensor([[0, 5, -1], [3, 35, 7]], dtype=torch.int32)
    k_cache = torch.full((4, 4, 2, 16), 99.0, dtype=torch.float32)
    v_cache = torch.full((4, 4, 2, 16), -99.0, dtype=torch.float32)
    slots = torch.tensor([[0, 5, -1], [2, 16, 15]], dtype=torch.int32)

    q_out, k_out = prepare_attention_qkv_reference(
        q,
        k,
        cos=cos,
        sin=sin,
        value=v,
        q_norm=Norm.rms(qw, weight_offset=1.0),
        k_norm=Norm.rms(kw, weight_offset=1.0),
        positions=pos,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_indices=slots,
        paged=True,
        return_k=True,
    )
    assert q_out.shape == q.shape
    assert k_out.shape == k.shape
    assert torch.equal(k_cache[0, 0], k_out[0, 0])
    assert torch.equal(k_cache[1, 1], k_out[0, 1])
    assert torch.equal(k_cache[0, 2], k_out[1, 0])
    assert torch.equal(k_cache[3, 3], k_out[1, 2])
    assert torch.equal(v_cache[3, 3], v[1, 2])
    assert torch.equal(k_cache[2, 0], torch.full((2, 16), 99.0))
    assert torch.equal(v_cache[2, 0], torch.full((2, 16), -99.0))

    # KV-only reference (scatter returning None and return_k=True returning k_out)
    k_cache_kv = torch.full((4, 4, 2, 16), 99.0, dtype=torch.float32)
    v_cache_kv = torch.full((4, 4, 2, 16), -99.0, dtype=torch.float32)
    kv_res = prepare_attention_qkv_reference(
        None,
        k,
        cos=cos,
        sin=sin,
        value=v,
        k_norm=Norm.rms(kw, weight_offset=1.0),
        positions=pos,
        k_cache=k_cache_kv,
        v_cache=v_cache_kv,
        slot_indices=slots,
        paged=True,
    )
    assert kv_res is None
    assert torch.equal(k_cache_kv, k_cache)
    assert torch.equal(v_cache_kv, v_cache)
    k_only_ref = prepare_attention_qkv_reference(
        query=None,
        key=k,
        cos=cos,
        sin=sin,
        k_norm=Norm.rms(kw, weight_offset=1.0),
        positions=pos,
        return_k=True,
    )
    assert torch.equal(k_only_ref, k_out)

    # NoPE + weightless QK-Norm reference sanity
    q_wl, k_wl = prepare_attention_qkv_reference(
        q, k, q_norm=Norm.rms(eps=1e-5), k_norm=Norm.rms(eps=1e-5), return_k=True
    )
    expected_q_wl = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    expected_k_wl = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(q_wl, expected_q_wl, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(k_wl, expected_k_wl, atol=1e-6, rtol=1e-6)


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


def _make_parity_caches(
    case: _ParityCase, device: torch.device
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if not case.has_cache:
        return None, None, None
    if case.paged:
        page_tokens = 4
        num_pages = max(4, math.ceil((case.batch * case.seq_len + 4) / page_tokens) + 2)
        k_cache = torch.full(
            (num_pages, page_tokens, case.kv_heads, case.head_dim),
            11.25,
            dtype=case.dtype,
            device=device,
        )
        v_cache = torch.full_like(k_cache, -7.75) if case.use_v else None
        flat_slots = torch.arange(case.batch * case.seq_len, device=device, dtype=torch.int32) * 2
        return k_cache, v_cache, (flat_slots + 1).reshape(case.batch, case.seq_len)

    cache_cap = case.seq_len + 8
    k_cache = torch.full(
        (case.batch, cache_cap, case.kv_heads, case.head_dim),
        11.25,
        dtype=case.dtype,
        device=device,
    )
    v_cache = torch.full_like(k_cache, -7.75) if case.use_v else None
    slots = (
        torch.arange(case.seq_len, device=device, dtype=torch.int32)[None, :].expand(
            case.batch, case.seq_len
        )
        + 2
    ).contiguous()
    return k_cache, v_cache, slots


@_REQUIRE_GPU
@pytest.mark.gpu
@pytest.mark.parametrize(
    "case",
    [
        # Qwen4-35B-A3B QSA M=1 decode: D=256, rope=64, 1+w norm, positions table, flat tail KV
        pytest.param(
            _ParityCase(1, 1, 16, 2, 256, rope_dim=64, offset=1.0, use_pos=True),
            id="qwen4-m1-decode",
        ),
        # Qwen4-35B-A3B MTP speculative decode (S=4) with paged KV + return_k
        pytest.param(
            _ParityCase(
                1, 4, 16, 2, 256, rope_dim=64, offset=1.0, use_pos=True, paged=True, return_k=True
            ),
            id="qwen4-mtp4-paged",
        ),
        # Muse Glimmer global layer: NoPE + weightless QK-Norm, H_q=32, H_kv=2, D=128, paged KV
        pytest.param(
            _ParityCase(
                2,
                4,
                32,
                2,
                128,
                paged=True,
                q_norm_mode="weightless",
                k_norm_mode="weightless",
                return_k=True,
                q_eps=1e-5,
                k_eps=1e-5,
            ),
            id="muse-global-nope-weightless-paged",
        ),
        # Muse Glimmer local layer: full RoPE + weightless QK-Norm, H_q=32, H_kv=2, D=128, flat KV
        pytest.param(
            _ParityCase(
                1,
                5,
                32,
                2,
                128,
                rope_dim=128,
                use_pos=True,
                q_norm_mode="weightless",
                k_norm_mode="weightless",
                return_k=True,
                q_eps=1e-5,
                k_eps=1e-5,
            ),
            id="muse-local-rope-weightless-flat",
        ),
        # Partial RoPE + weightless QK-Norm (D=256, rope=64)
        pytest.param(
            _ParityCase(
                2,
                3,
                8,
                2,
                256,
                rope_dim=64,
                dtype=torch.float16,
                use_pos=True,
                paged=True,
                q_norm_mode="weightless",
                k_norm_mode="weightless",
                return_k=True,
            ),
            id="partial-rope-weightless-fp16",
        ),
        # NoPE without QK-Norm (pure strided unpack + flat KV scatter)
        pytest.param(
            _ParityCase(2, 3, 16, 4, 128, q_norm_mode="none", k_norm_mode="none", return_k=True),
            id="nope-no-norm-flat",
        ),
        # NoPE with non-power-of-2 D=192 + mixed weightless Q / weighted K + distinct eps
        pytest.param(
            _ParityCase(
                2,
                5,
                6,
                2,
                192,
                dtype=torch.float32,
                offset=1.0,
                paged=True,
                q_norm_mode="weightless",
                return_k=True,
                q_eps=1e-5,
                k_eps=1e-4,
            ),
            id="nope-nonpow2-d192-mixed-norm-fp32",
        ),
        # NoPE wide D=512, max D=1024, and prefill multi-token loop (S=256, D=128)
        pytest.param(
            _ParityCase(1, 2, 8, 2, 512, offset=1.0, k_norm_mode="weightless", return_k=True),
            id="nope-wide-d512",
        ),
        pytest.param(
            _ParityCase(
                1,
                3,
                4,
                2,
                1024,
                offset=1.0,
                paged=True,
                q_norm_mode="weightless",
                return_k=True,
                q_eps=1e-5,
            ),
            id="nope-max-d1024-paged",
        ),
        pytest.param(
            _ParityCase(
                1, 256, 32, 2, 128, paged=True, q_norm_mode="weightless", k_norm_mode="weightless"
            ),
            id="nope-prefill-256-d128-paged",
        ),
        # NoPE unaligned D=10 & tiny D=2 corners
        pytest.param(
            _ParityCase(2, 5, 4, 2, 10, paged=True, q_norm_mode="weightless", return_k=True),
            id="nope-unaligned-d10-paged",
        ),
        pytest.param(
            _ParityCase(
                1,
                2,
                2,
                1,
                2,
                dtype=torch.float32,
                q_norm_mode="weightless",
                k_norm_mode="none",
                return_k=True,
            ),
            id="nope-tiny-d2",
        ),
        # Qwen3 / OLMo full split-half RoPE, w norm, FP16
        pytest.param(
            _ParityCase(2, 3, 32, 8, 128, rope_dim=128, dtype=torch.float16),
            id="qwen3-fp16-full-rope",
        ),
        # Llama / Mistral: no QK-Norm, full RoPE, paged KV
        pytest.param(
            _ParityCase(
                2,
                2,
                32,
                8,
                128,
                rope_dim=128,
                use_pos=True,
                paged=True,
                q_norm_mode="none",
                k_norm_mode="none",
            ),
            id="llama-no-norm-paged",
        ),
        # Gemma-4 wide head_dim=512, 1+w norm, full RoPE
        pytest.param(
            _ParityCase(1, 2, 8, 2, 512, rope_dim=512, offset=1.0, use_pos=True, return_k=True),
            id="gemma-d512-full-rope",
        ),
        # Non-power-of-2 head_dim=192 with partial RoPE=64, Q-norm only, K-cache only, FP32
        pytest.param(
            _ParityCase(
                2,
                5,
                6,
                2,
                192,
                rope_dim=64,
                dtype=torch.float32,
                k_norm_mode="none",
                use_v=False,
                return_k=True,
            ),
            id="nonpow2-d192-r64-fp32",
        ),
        # Large prefill exercising multi-token CTA loop on NVIDIA (cache-free return_k=True)
        pytest.param(
            _ParityCase(
                2,
                512,
                16,
                2,
                256,
                rope_dim=64,
                offset=1.0,
                use_pos=True,
                use_v=False,
                return_k=True,
                has_cache=False,
            ),
            id="prefill-512-tokens-per-cta",
        ),
        # Paged D=128 prefill exercising multi-token CTA loop + V scatter on NVIDIA
        pytest.param(
            _ParityCase(1, 256, 32, 8, 128, rope_dim=128, use_pos=True, paged=True),
            id="prefill-256-d128-paged",
        ),
        # Maximum head_dim=1024 with partial RoPE=256 and paged KV
        pytest.param(
            _ParityCase(
                1, 3, 4, 2, 1024, rope_dim=256, offset=1.0, use_pos=True, paged=True, return_k=True
            ),
            id="max-d1024-r256-paged",
        ),
        # Non-multiple-of-16 head_dim=10, rope_dim=6 (unspecialized alignment path)
        pytest.param(
            _ParityCase(
                2, 5, 4, 2, 10, rope_dim=6, offset=1.0, use_pos=True, paged=True, return_k=True
            ),
            id="unaligned-d10-r6-paged",
        ),
        # Minimum head_dim=2, rope_dim=2 corner
        pytest.param(
            _ParityCase(1, 2, 2, 1, 2, rope_dim=2, dtype=torch.float32, offset=1.0, return_k=True),
            id="tiny-d2-rope2",
        ),
    ],
)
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

    def _build_norm(mode: str, eps: float) -> Norm | None:
        if mode == "none":
            return None
        if mode == "weightless":
            return Norm.rms(eps=eps)
        w = torch.randn(case.head_dim, dtype=case.dtype, device=device) * 0.25
        return Norm.rms(w, eps=eps, weight_offset=case.offset)

    q_norm = _build_norm(case.q_norm_mode, case.q_eps)
    k_norm = _build_norm(case.k_norm_mode, case.k_eps)

    if case.rope_dim is None:
        cos, sin, positions = None, None, None
    elif case.use_pos:
        max_pos = max(case.seq_len + 16, 64)
        cos, sin = _make_cos_sin((max_pos, case.rope_dim), dtype=torch.float32, device=device)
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

    k_cache, v_cache, slot_indices = _make_parity_caches(case, device)
    k_cache_ref = k_cache.clone() if k_cache is not None else None
    v_cache_ref = v_cache.clone() if v_cache is not None else None

    with torch.inference_mode():
        got = prepare_attention_qkv(
            q,
            k,
            cos=cos,
            sin=sin,
            value=v,
            q_norm=q_norm,
            k_norm=k_norm,
            positions=positions,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slot_indices,
            paged=case.paged,
            return_k=case.return_k,
        )
        ref = prepare_attention_qkv_reference(
            q,
            k,
            cos=cos,
            sin=sin,
            value=v,
            q_norm=q_norm,
            k_norm=k_norm,
            positions=positions,
            k_cache=k_cache_ref,
            v_cache=v_cache_ref,
            slot_indices=slot_indices,
            paged=case.paged,
            return_k=case.return_k,
        )

    atol, rtol = _tol_for_dtype(case.dtype)
    if case.return_k:
        assert isinstance(got, tuple)
        assert isinstance(ref, tuple)
        assert got[0].is_contiguous()
        assert got[1].is_contiguous()
        torch.testing.assert_close(got[0], ref[0], atol=atol, rtol=rtol)
        torch.testing.assert_close(got[1], ref[1], atol=atol, rtol=rtol)
    else:
        assert isinstance(got, torch.Tensor)
        assert isinstance(ref, torch.Tensor)
        assert got.is_contiguous()
        torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)

    if k_cache is not None and k_cache_ref is not None:
        torch.testing.assert_close(k_cache, k_cache_ref, atol=atol, rtol=rtol)
    if v_cache is not None and v_cache_ref is not None:
        assert torch.equal(v_cache, v_cache_ref)


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_q_only_and_strided_qkv_qgate_views() -> None:
    """Verify Q-only mode (indexer Q) and strided packed-QKV / interleaved [Q, gate] views."""
    device = torch.device("cuda")
    torch.manual_seed(7)
    batch, seq_len, q_heads, kv_heads, head_dim, cap = 2, 5, 16, 2, 256, 16

    with torch.inference_mode():
        # Qwen4 interleaved [Q, gate] output: [B, S, H_q, 2, D] -> Q slice [..., 0, :].
        q_gate = torch.randn(
            batch, seq_len, q_heads, 2, head_dim, dtype=torch.bfloat16, device=device
        )
        q_view = q_gate[:, :, :, 0, :]
        assert not q_view.is_contiguous()

        kv_packed = torch.randn(
            batch, seq_len, 2 * kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        k_view, v_view = kv_packed[:, :, :kv_heads, :], kv_packed[:, :, kv_heads:, :]

        # Disjoint arena KV cache [2, B, H_kv, cap, D] transposed to token-major [B, cap, H_kv, D].
        kv_arena = torch.full(
            (2, batch, kv_heads, cap, head_dim), 5.5, dtype=torch.bfloat16, device=device
        )
        k_cache, v_cache = kv_arena[0].transpose(1, 2), kv_arena[1].transpose(1, 2)
        assert not k_cache.is_contiguous()
        k_cache_ref, v_cache_ref = k_cache.clone(), v_cache.clone()

        qw = torch.randn(head_dim, dtype=torch.float32, device=device) * 0.2
        kw = torch.randn(head_dim, dtype=torch.float32, device=device) * 0.2
        cos, sin = _make_cos_sin((64, 64), dtype=torch.float32, device=device, seed=11)
        pos = torch.arange(seq_len, device=device, dtype=torch.int64)
        slots = torch.tensor([1, 3, -1, 16, 7], dtype=torch.int64, device=device)

        q_out = prepare_attention_qkv(
            q_view,
            k_view,
            cos=cos,
            sin=sin,
            value=v_view,
            q_norm=Norm.rms(qw, weight_offset=1.0),
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slots,
        )
        q_ref = prepare_attention_qkv_reference(
            q_view,
            k_view,
            cos=cos,
            sin=sin,
            value=v_view,
            q_norm=Norm.rms(qw, weight_offset=1.0),
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos,
            k_cache=k_cache_ref,
            v_cache=v_cache_ref,
            slot_indices=slots,
        )

        # Q-only mode (QSA indexer Q: H_idx=4, D=128)
        q_idx = torch.randn(batch, seq_len, 4, 128, dtype=torch.bfloat16, device=device)
        q_idx_w = torch.randn(128, dtype=torch.bfloat16, device=device) * 0.2
        c_idx, s_idx = _make_cos_sin((seq_len, 128), dtype=torch.bfloat16, device=device, seed=13)
        q_idx_out = prepare_attention_qkv(
            q_idx, cos=c_idx, sin=s_idx, q_norm=Norm.rms(q_idx_w, weight_offset=1.0)
        )
        q_idx_ref = prepare_attention_qkv_reference(
            q_idx, cos=c_idx, sin=s_idx, q_norm=Norm.rms(q_idx_w, weight_offset=1.0)
        )

        # NoPE Q-only strided [Q, gate] unpack + weightless QK-Norm
        q_nope_out = prepare_attention_qkv(q_view, q_norm=Norm.rms(eps=1e-5))
        q_nope_ref = prepare_attention_qkv_reference(q_view, q_norm=Norm.rms(eps=1e-5))

        # NoPE Q-only strided unpack without norm
        q_raw_out = prepare_attention_qkv(q_view)
        q_raw_ref = prepare_attention_qkv_reference(q_view)

    assert q_out.is_contiguous()
    torch.testing.assert_close(q_out, q_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_cache, k_cache_ref, atol=2e-2, rtol=2e-2)
    assert torch.equal(v_cache, v_cache_ref)
    for untouched in (0, 2, 4, 15):
        assert torch.equal(k_cache[:, untouched], torch.full_like(k_cache[:, untouched], 5.5))
        assert torch.equal(v_cache[:, untouched], torch.full_like(v_cache[:, untouched], 5.5))
    torch.testing.assert_close(q_idx_out, q_idx_ref, atol=2e-2, rtol=2e-2)
    assert q_nope_out.is_contiguous()
    torch.testing.assert_close(q_nope_out, q_nope_ref, atol=2e-2, rtol=2e-2)
    assert q_raw_out.is_contiguous()
    assert torch.equal(q_raw_out, q_raw_ref)


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_nope_and_independent_norm_modes() -> None:
    """Verify NoPE KV-only, independent Q/K Norm configs (eps=0.0, offsets), and empty NoPE."""
    device = torch.device("cuda")
    torch.manual_seed(2026)

    with torch.inference_mode():
        # Independent Q/K norms: Q weightless with eps=0.0, K weighted with offset=1.0 & eps=1e-4
        q = torch.randn(2, 4, 8, 128, dtype=torch.float32, device=device) + 0.5
        k = torch.randn(2, 4, 2, 128, dtype=torch.float32, device=device)
        v = torch.randn_like(k)
        kw = torch.randn(128, dtype=torch.float32, device=device) * 0.25
        k_cache = torch.full((2, 12, 2, 128), 3.25, dtype=torch.float32, device=device)
        v_cache = torch.full_like(k_cache, -2.5)
        k_ref, v_ref = k_cache.clone(), v_cache.clone()
        slots = torch.tensor([[0, 2, -1, 12], [1, 3, 5, 7]], dtype=torch.int32, device=device)

        (q_out, k_out), launched = record_triton_launches(
            lambda: prepare_attention_qkv(
                q,
                k,
                value=v,
                q_norm=Norm.rms(eps=0.0),
                k_norm=Norm.rms(kw, eps=1e-4, weight_offset=1.0),
                k_cache=k_cache,
                v_cache=v_cache,
                slot_indices=slots,
                return_k=True,
            )
        )
        assert launched == ["qkv_prepare_kernel"]
        q_ref, k_out_ref = prepare_attention_qkv_reference(
            q,
            k,
            value=v,
            q_norm=Norm.rms(eps=0.0),
            k_norm=Norm.rms(kw, eps=1e-4, weight_offset=1.0),
            k_cache=k_ref,
            v_cache=v_ref,
            slot_indices=slots,
            return_k=True,
        )
        torch.testing.assert_close(q_out, q_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(k_out, k_out_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(k_cache, k_ref, atol=1e-5, rtol=1e-5)
        assert torch.equal(v_cache, v_ref)

        # KV-only NoPE paged scatter + weightless norm
        k_paged = torch.full((4, 4, 2, 128), 8.5, dtype=torch.bfloat16, device=device)
        v_paged = torch.full_like(k_paged, -4.25)
        k_paged_ref, v_paged_ref = k_paged.clone(), v_paged.clone()
        k_bf = k.to(torch.bfloat16)
        v_bf = v.to(torch.bfloat16)
        paged_slots = torch.tensor(
            [[0, 5, -1, 16], [2, 7, 11, 15]], dtype=torch.int32, device=device
        )
        assert (
            prepare_attention_qkv(
                None,
                k_bf,
                value=v_bf,
                k_norm=Norm.rms(eps=1e-5),
                k_cache=k_paged,
                v_cache=v_paged,
                slot_indices=paged_slots,
                paged=True,
            )
            is None
        )
        assert (
            prepare_attention_qkv_reference(
                None,
                k_bf,
                value=v_bf,
                k_norm=Norm.rms(eps=1e-5),
                k_cache=k_paged_ref,
                v_cache=v_paged_ref,
                slot_indices=paged_slots,
                paged=True,
            )
            is None
        )
        torch.testing.assert_close(k_paged, k_paged_ref, atol=2e-2, rtol=2e-2)
        assert torch.equal(v_paged, v_paged_ref)

        # Empty seq_len=0 NoPE
        q_s0 = torch.empty((2, 0, 4, 64), dtype=torch.bfloat16, device=device)
        k_s0 = torch.empty((2, 0, 2, 64), dtype=torch.bfloat16, device=device)
        q_s0_out, k_s0_out = prepare_attention_qkv(
            q_s0, k_s0, q_norm=Norm.rms(), k_norm=Norm.rms(), return_k=True
        )
        assert tuple(q_s0_out.shape) == (2, 0, 4, 64)
        assert tuple(k_s0_out.shape) == (2, 0, 2, 64)


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_kv_only_modes_parity_and_guard_regions() -> None:
    """Verify KV-only mode (query=None) for MTP catchup scatter, paged scatter, and prefill."""
    device = torch.device("cuda")
    torch.manual_seed(404)

    with torch.inference_mode():
        # 1. Qwen4 MTP KV-only catchup: strided packed KV + transposed flat arena + guard slots
        batch, seq_len, kv_heads, head_dim, cap = 2, 5, 2, 256, 16
        kv_packed = torch.randn(
            batch, seq_len, 2 * kv_heads, head_dim, dtype=torch.bfloat16, device=device
        )
        k_view, v_view = kv_packed[:, :, :kv_heads, :], kv_packed[:, :, kv_heads:, :]
        kv_arena = torch.full(
            (2, batch, kv_heads, cap, head_dim), 6.25, dtype=torch.bfloat16, device=device
        )
        k_cache, v_cache = kv_arena[0].transpose(1, 2), kv_arena[1].transpose(1, 2)
        k_cache_ref, v_cache_ref = k_cache.clone(), v_cache.clone()
        kw = torch.randn(head_dim, dtype=torch.bfloat16, device=device) * 0.25
        cos, sin = _make_cos_sin((64, 64), dtype=torch.float32, device=device, seed=405)
        pos = torch.tensor([[0, 5, -1, 64, 12], [3, 4, 5, 6, 7]], dtype=torch.int32, device=device)
        slots = torch.tensor(
            [[1, 3, -1, 16, 7], [2, 4, 6, 8, 10]], dtype=torch.int32, device=device
        )

        got_none = prepare_attention_qkv(
            None,
            k_view,
            cos=cos,
            sin=sin,
            value=v_view,
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slots,
        )
        ref_none = prepare_attention_qkv_reference(
            None,
            k_view,
            cos=cos,
            sin=sin,
            value=v_view,
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos,
            k_cache=k_cache_ref,
            v_cache=v_cache_ref,
            slot_indices=slots,
        )
        assert got_none is None
        assert ref_none is None
        torch.testing.assert_close(k_cache, k_cache_ref, atol=2e-2, rtol=2e-2)
        assert torch.equal(v_cache, v_cache_ref)
        for untouched in (0, 5, 9, 15):
            assert torch.equal(k_cache[:, untouched], torch.full_like(k_cache[:, untouched], 6.25))
            assert torch.equal(v_cache[:, untouched], torch.full_like(v_cache[:, untouched], 6.25))

        # 2. Paged KV-only scatter + return_k=True via keyword query=None, key=
        k_paged = torch.full((8, 4, kv_heads, head_dim), -4.5, dtype=torch.bfloat16, device=device)
        v_paged = torch.full_like(k_paged, 3.5)
        k_paged_ref, v_paged_ref = k_paged.clone(), v_paged.clone()
        paged_slots = torch.tensor(
            [[0, 5, -2, 32, 11], [2, 7, 13, 19, 25]], dtype=torch.int32, device=device
        )
        k_out = prepare_attention_qkv(
            query=None,
            key=k_view,
            cos=cos,
            sin=sin,
            value=v_view,
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos,
            k_cache=k_paged,
            v_cache=v_paged,
            slot_indices=paged_slots,
            paged=True,
            return_k=True,
        )
        k_ref = prepare_attention_qkv_reference(
            query=None,
            key=k_view,
            cos=cos,
            sin=sin,
            value=v_view,
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos,
            k_cache=k_paged_ref,
            v_cache=v_paged_ref,
            slot_indices=paged_slots,
            paged=True,
            return_k=True,
        )
        assert k_out.is_contiguous()
        torch.testing.assert_close(k_out, k_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(k_paged, k_paged_ref, atol=2e-2, rtol=2e-2)
        assert torch.equal(v_paged, v_paged_ref)

        # 3. Long MTP KV-only prefill (multi-token CTA loop, cache-free return_k=True, FP16)
        k_pre = torch.randn(2, 512, 4, 128, dtype=torch.float16, device=device)
        kw_pre = torch.randn(128, dtype=torch.float16, device=device) * 0.25
        cos_pre, sin_pre = _make_cos_sin((2, 512, 64), dtype=torch.float16, device=device, seed=406)
        k_pre_out = prepare_attention_qkv(
            None,
            k_pre,
            cos=cos_pre,
            sin=sin_pre,
            k_norm=Norm.rms(kw_pre),
            return_k=True,
        )
        k_pre_ref = prepare_attention_qkv_reference(
            None,
            k_pre,
            cos=cos_pre,
            sin=sin_pre,
            k_norm=Norm.rms(kw_pre),
            return_k=True,
        )
        assert k_pre_out.is_contiguous()
        torch.testing.assert_close(k_pre_out, k_pre_ref, atol=3e-3, rtol=3e-3)

        # 4. Empty seq_len=0 KV-only (both return_k=False and return_k=True)
        k_s0 = torch.empty((2, 0, 2, 64), dtype=torch.bfloat16, device=device)
        c_s0 = torch.empty((0, 32), dtype=torch.bfloat16, device=device)
        slots_s0 = torch.empty((2, 0), dtype=torch.int32, device=device)
        assert (
            prepare_attention_qkv(
                None,
                k_s0,
                cos=c_s0,
                sin=c_s0,
                k_cache=torch.empty((2, 4, 2, 64), dtype=torch.bfloat16, device=device),
                slot_indices=slots_s0,
            )
            is None
        )
        k_s0_out = prepare_attention_qkv(None, k_s0, cos=c_s0, sin=c_s0, return_k=True)
        assert tuple(k_s0_out.shape) == (2, 0, 2, 64)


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
    k_cache = torch.full((2, 4, 2, 64), 42.0, dtype=torch.float32, device=device)
    v_cache = torch.full((2, 4, 2, 64), -42.0, dtype=torch.float32, device=device)
    k_ref, v_ref = k_cache.clone(), v_cache.clone()

    with torch.inference_mode():
        q_out, k_out = prepare_attention_qkv(
            q,
            k,
            cos=cos,
            sin=sin,
            value=v,
            positions=pos,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slots,
            return_k=True,
        )
        q_ref, k_out_ref = prepare_attention_qkv_reference(
            q,
            k,
            cos=cos,
            sin=sin,
            value=v,
            positions=pos,
            k_cache=k_ref,
            v_cache=v_ref,
            slot_indices=slots,
            return_k=True,
        )
    torch.testing.assert_close(q_out, q_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_out, k_out_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_cache, k_ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(v_cache, v_ref)

    empty_k_flat = torch.empty((2, 0, 2, 64), dtype=torch.float32, device=device)
    empty_k_paged = torch.empty((0, 4, 2, 64), dtype=torch.float32, device=device)
    empty_cos = torch.empty((0, 32), dtype=torch.float32, device=device)
    with torch.inference_mode():
        q_zero_pos, k_zero_pos = prepare_attention_qkv(
            q,
            k,
            cos=empty_cos,
            sin=empty_cos,
            positions=pos,
            k_cache=empty_k_flat,
            slot_indices=slots,
            return_k=True,
        )
        assert torch.allclose(q_zero_pos, q)
        assert torch.allclose(k_zero_pos, k)

        q_zero_paged = prepare_attention_qkv(
            q,
            k,
            cos=empty_cos,
            sin=empty_cos,
            positions=pos,
            k_cache=empty_k_paged,
            slot_indices=slots,
            paged=True,
        )
        assert torch.allclose(q_zero_paged, q)

        q_s0 = torch.empty((2, 0, 4, 64), dtype=torch.bfloat16, device=device)
        k_s0 = torch.empty((2, 0, 2, 64), dtype=torch.bfloat16, device=device)
        c_s0 = torch.empty((0, 32), dtype=torch.bfloat16, device=device)
        slots_s0 = torch.empty((2, 0), dtype=torch.int32, device=device)
        q_s0_out, k_s0_out = prepare_attention_qkv(
            q_s0,
            k_s0,
            cos=c_s0,
            sin=c_s0,
            k_cache=torch.empty((2, 4, 2, 64), dtype=torch.bfloat16, device=device),
            slot_indices=slots_s0,
            return_k=True,
        )
        assert tuple(q_s0_out.shape) == (2, 0, 4, 64)
        assert tuple(k_s0_out.shape) == (2, 0, 2, 64)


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
    k_cache = torch.zeros(2, 16, 2, 64, dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros(2, 16, 2, 64, dtype=torch.bfloat16, device=device)
    slots = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32, device=device)

    k_paged = torch.zeros(8, 4, 2, 64, dtype=torch.bfloat16, device=device)
    cases = [
        (q, k, cos, sin, None, qw, 1e-6, 1.0, kw, 1e-6, 1.0, pos, None, None, None, False, True),
        (
            q,
            k,
            cos,
            sin,
            v,
            qw,
            1e-6,
            1.0,
            kw,
            1e-5,
            0.0,
            pos,
            k_cache,
            v_cache,
            slots,
            False,
            False,
        ),
        (q, k, cos, sin, None, qw, 1e-6, 0.0, kw, 1e-6, 0.0, pos, k_paged, None, slots, True, True),
        # NoPE + weightless QK-Norm with flat KV scatter
        (
            q,
            k,
            None,
            None,
            v,
            None,
            1e-5,
            0.0,
            None,
            1e-5,
            0.0,
            None,
            k_cache,
            v_cache,
            slots,
            False,
            True,
        ),
        (
            None,
            k,
            cos,
            sin,
            v,
            None,
            None,
            None,
            kw,
            1e-6,
            1.0,
            pos,
            k_cache,
            v_cache,
            slots,
            False,
            False,
        ),
        # KV-only NoPE + weightless K-Norm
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
                torch.ops.piper_kernels.prepare_attention_qkv,
                op_args,
                test_utils=_OPCHECK_UTILS,
            )


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_torch_compile_fullgraph_dynamic() -> None:
    device = torch.device("cuda")
    torch.manual_seed(31)
    qw = torch.randn(256, dtype=torch.bfloat16, device=device) * 0.2
    kw = torch.randn(256, dtype=torch.bfloat16, device=device) * 0.2
    cos, sin = _make_cos_sin((256, 64), dtype=torch.float32, device=device, seed=32)
    k_cache = torch.zeros(1, 64, 2, 256, dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros(1, 64, 2, 256, dtype=torch.bfloat16, device=device)

    counter = CompileCounterWithBackend("inductor")
    fixed_q_norm = Norm.rms(qw, eps=1e-5, weight_offset=1.0)
    fixed_k_norm = Norm.rms(kw, eps=1e-5, weight_offset=1.0)

    def fn(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pos: torch.Tensor,
        slots: torch.Tensor,
        kc: torch.Tensor,
        vc: torch.Tensor,
    ) -> torch.Tensor:
        return prepare_attention_qkv(
            q,
            k,
            cos=cos,
            sin=sin,
            value=v,
            q_norm=fixed_q_norm,
            k_norm=fixed_k_norm,
            positions=pos,
            k_cache=kc,
            v_cache=vc,
            slot_indices=slots,
        )

    torch._dynamo.reset()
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

            k_cache.zero_()
            v_cache.zero_()
            k_ref, v_ref = k_cache.clone(), v_cache.clone()

            got = compiled(q, k, v, pos, slots, k_cache, v_cache)
            if initial_frames == 0:
                initial_frames = counter.frame_count
            ref = prepare_attention_qkv_reference(
                q,
                k,
                cos=cos,
                sin=sin,
                value=v,
                q_norm=fixed_q_norm,
                k_norm=fixed_k_norm,
                positions=pos,
                k_cache=k_ref,
                v_cache=v_ref,
                slot_indices=slots,
            )
            torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(k_cache, k_ref, atol=2e-2, rtol=2e-2)
            assert torch.equal(v_cache, v_ref)

    assert initial_frames == 1
    assert counter.frame_count == initial_frames
    assert counter.op_count >= 1
    torch._dynamo.reset()


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_nope_torch_compile_fullgraph_dynamic() -> None:
    """Verify NoPE + weightless QK-Norm compiles in a single Inductor frame under dynamic=True."""
    device = torch.device("cuda")
    torch.manual_seed(35)
    k_cache = torch.zeros(1, 64, 2, 256, dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros(1, 64, 2, 256, dtype=torch.bfloat16, device=device)
    nope_counter = CompileCounterWithBackend("inductor")
    wl_norm = Norm.rms(eps=1e-5)

    def fn_nope(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        slots: torch.Tensor,
        kc: torch.Tensor,
        vc: torch.Tensor,
    ) -> torch.Tensor:
        return prepare_attention_qkv(
            q,
            k,
            value=v,
            q_norm=wl_norm,
            k_norm=wl_norm,
            k_cache=kc,
            v_cache=vc,
            slot_indices=slots,
        )

    torch._dynamo.reset()
    compiled_nope = torch.compile(fn_nope, fullgraph=True, dynamic=True, backend=nope_counter)
    with torch.inference_mode():
        for seq_len in (2, 5, 11):
            q = torch.randn(1, seq_len, 16, 256, dtype=torch.bfloat16, device=device)
            k = torch.randn(1, seq_len, 2, 256, dtype=torch.bfloat16, device=device)
            v = torch.randn(1, seq_len, 2, 256, dtype=torch.bfloat16, device=device)
            slots = torch.arange(seq_len, device=device, dtype=torch.int32).unsqueeze(0) + 4
            for t in (q, k, v, slots):
                torch._dynamo.mark_dynamic(t, 1)

            k_cache.zero_()
            v_cache.zero_()
            k_ref, v_ref = k_cache.clone(), v_cache.clone()

            got = compiled_nope(q, k, v, slots, k_cache, v_cache)
            ref = prepare_attention_qkv_reference(
                q,
                k,
                value=v,
                q_norm=wl_norm,
                k_norm=wl_norm,
                k_cache=k_ref,
                v_cache=v_ref,
                slot_indices=slots,
            )
            torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(k_cache, k_ref, atol=2e-2, rtol=2e-2)
            assert torch.equal(v_cache, v_ref)

    assert nope_counter.frame_count == 1
    assert nope_counter.op_count >= 1
    torch._dynamo.reset()


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_kv_only_torch_compile_fullgraph_dynamic() -> None:
    device = torch.device("cuda")
    torch.manual_seed(33)
    kw = torch.randn(256, dtype=torch.bfloat16, device=device) * 0.2
    cos, sin = _make_cos_sin((256, 64), dtype=torch.float32, device=device, seed=34)
    k_cache = torch.zeros(1, 64, 2, 256, dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros(1, 64, 2, 256, dtype=torch.bfloat16, device=device)

    kv_counter = CompileCounterWithBackend("inductor")
    fixed_k_norm = Norm.rms(kw, weight_offset=1.0)

    def fn_kv_only(
        k: torch.Tensor,
        v: torch.Tensor,
        pos: torch.Tensor,
        slots: torch.Tensor,
        kc: torch.Tensor,
        vc: torch.Tensor,
    ) -> torch.Tensor:
        prepare_attention_qkv(
            None,
            k,
            cos=cos,
            sin=sin,
            value=v,
            k_norm=fixed_k_norm,
            positions=pos,
            k_cache=kc,
            v_cache=vc,
            slot_indices=slots,
        )
        return prepare_attention_qkv(
            query=None,
            key=k,
            cos=cos,
            sin=sin,
            k_norm=fixed_k_norm,
            positions=pos,
            return_k=True,
        )

    torch._dynamo.reset()
    compiled_kv = torch.compile(fn_kv_only, fullgraph=True, dynamic=True, backend=kv_counter)
    kv_initial_frames = 0
    with torch.inference_mode():
        for seq_len in (2, 5, 11):
            k = torch.randn(1, seq_len, 2, 256, dtype=torch.bfloat16, device=device)
            v = torch.randn(1, seq_len, 2, 256, dtype=torch.bfloat16, device=device)
            pos = torch.arange(seq_len, device=device, dtype=torch.int32).unsqueeze(0) + 10
            slots = torch.arange(seq_len, device=device, dtype=torch.int32).unsqueeze(0) + 4
            for t in (k, v, pos, slots):
                torch._dynamo.mark_dynamic(t, 1)

            k_cache.zero_()
            v_cache.zero_()
            k_ref, v_ref = k_cache.clone(), v_cache.clone()

            k_got = compiled_kv(k, v, pos, slots, k_cache, v_cache)
            if kv_initial_frames == 0:
                kv_initial_frames = kv_counter.frame_count
            k_out_ref = prepare_attention_qkv_reference(
                None,
                k,
                cos=cos,
                sin=sin,
                value=v,
                k_norm=fixed_k_norm,
                positions=pos,
                k_cache=k_ref,
                v_cache=v_ref,
                slot_indices=slots,
                return_k=True,
            )
            torch.testing.assert_close(k_got, k_out_ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(k_cache, k_ref, atol=2e-2, rtol=2e-2)
            assert torch.equal(v_cache, v_ref)

    assert kv_initial_frames <= 2
    assert kv_counter.frame_count == kv_initial_frames
    assert kv_counter.op_count >= 2
    torch._dynamo.reset()


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_cudagraph_capture_and_replay() -> None:
    device = torch.device("cuda")
    torch.manual_seed(55)
    qw = torch.randn(256, dtype=torch.bfloat16, device=device) * 0.2
    kw = torch.randn(256, dtype=torch.bfloat16, device=device) * 0.2
    cos, sin = _make_cos_sin((128, 64), dtype=torch.float32, device=device, seed=56)

    q_buf = torch.randn(1, 1, 16, 256, dtype=torch.bfloat16, device=device)
    k_buf = torch.randn(1, 1, 2, 256, dtype=torch.bfloat16, device=device)
    v_buf = torch.randn(1, 1, 2, 256, dtype=torch.bfloat16, device=device)
    pos_buf = torch.tensor([[0]], dtype=torch.int32, device=device)
    slot_buf = torch.tensor([[0]], dtype=torch.int32, device=device)
    k_cache = torch.zeros(1, 16, 2, 256, dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros(1, 16, 2, 256, dtype=torch.bfloat16, device=device)

    with torch.inference_mode():
        _ = prepare_attention_qkv(
            q_buf,
            k_buf,
            cos=cos,
            sin=sin,
            value=v_buf,
            q_norm=Norm.rms(qw, weight_offset=1.0),
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos_buf,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slot_buf,
        )
        torch.cuda.synchronize()
        k_cache.zero_()
        v_cache.zero_()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            q_out_buf = prepare_attention_qkv(
                q_buf,
                k_buf,
                cos=cos,
                sin=sin,
                value=v_buf,
                q_norm=Norm.rms(qw, weight_offset=1.0),
                k_norm=Norm.rms(kw, weight_offset=1.0),
                positions=pos_buf,
                k_cache=k_cache,
                v_cache=v_cache,
                slot_indices=slot_buf,
            )

        k_ref, v_ref = torch.zeros_like(k_cache), torch.zeros_like(v_cache)
        for step in range(4):
            q_buf.copy_(torch.randn_like(q_buf))
            k_buf.copy_(torch.randn_like(k_buf))
            v_buf.copy_(torch.randn_like(v_buf))
            pos_buf.fill_(step + 10)
            slot_buf.fill_(step * 3 + 1)

            graph.replay()
            torch.cuda.synchronize()

            q_ref = prepare_attention_qkv_reference(
                q_buf,
                k_buf,
                cos=cos,
                sin=sin,
                value=v_buf,
                q_norm=Norm.rms(qw, weight_offset=1.0),
                k_norm=Norm.rms(kw, weight_offset=1.0),
                positions=pos_buf,
                k_cache=k_ref,
                v_cache=v_ref,
                slot_indices=slot_buf,
            )
            torch.testing.assert_close(q_out_buf, q_ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(k_cache, k_ref, atol=2e-2, rtol=2e-2)
            assert torch.equal(v_cache, v_ref)


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_nope_cudagraph_capture_and_replay() -> None:
    """Verify NoPE + weightless QK-Norm CUDA/HIP Graph capture and replay."""
    device = torch.device("cuda")
    torch.manual_seed(56)
    q_buf = torch.randn(1, 1, 32, 128, dtype=torch.bfloat16, device=device)
    k_buf = torch.randn(1, 1, 2, 128, dtype=torch.bfloat16, device=device)
    v_buf = torch.randn(1, 1, 2, 128, dtype=torch.bfloat16, device=device)
    slot_buf = torch.tensor([[0]], dtype=torch.int32, device=device)
    k_cache = torch.zeros(1, 16, 2, 128, dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros(1, 16, 2, 128, dtype=torch.bfloat16, device=device)

    with torch.inference_mode():
        _ = prepare_attention_qkv(
            q_buf,
            k_buf,
            value=v_buf,
            q_norm=Norm.rms(eps=1e-5),
            k_norm=Norm.rms(eps=1e-5),
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slot_buf,
        )
        torch.cuda.synchronize()
        k_cache.zero_()
        v_cache.zero_()

        nope_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(nope_graph):
            q_nope_buf = prepare_attention_qkv(
                q_buf,
                k_buf,
                value=v_buf,
                q_norm=Norm.rms(eps=1e-5),
                k_norm=Norm.rms(eps=1e-5),
                k_cache=k_cache,
                v_cache=v_cache,
                slot_indices=slot_buf,
            )

        k_ref, v_ref = torch.zeros_like(k_cache), torch.zeros_like(v_cache)
        for step in range(3):
            q_buf.copy_(torch.randn_like(q_buf))
            k_buf.copy_(torch.randn_like(k_buf))
            v_buf.copy_(torch.randn_like(v_buf))
            slot_buf.fill_(step * 2 + 1)

            nope_graph.replay()
            torch.cuda.synchronize()

            q_ref = prepare_attention_qkv_reference(
                q_buf,
                k_buf,
                value=v_buf,
                q_norm=Norm.rms(eps=1e-5),
                k_norm=Norm.rms(eps=1e-5),
                k_cache=k_ref,
                v_cache=v_ref,
                slot_indices=slot_buf,
            )
            torch.testing.assert_close(q_nope_buf, q_ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(k_cache, k_ref, atol=2e-2, rtol=2e-2)
            assert torch.equal(v_cache, v_ref)


@_REQUIRE_GPU
@pytest.mark.gpu
def test_gpu_kv_only_cudagraph_capture_and_replay() -> None:
    """Verify KV-only MTP catchup (S=4, query=None) CUDA graph capture and replay."""
    device = torch.device("cuda")
    torch.manual_seed(57)
    kw = torch.randn(256, dtype=torch.bfloat16, device=device) * 0.2
    cos, sin = _make_cos_sin((128, 64), dtype=torch.float32, device=device, seed=58)
    k_cache = torch.zeros(1, 16, 2, 256, dtype=torch.bfloat16, device=device)
    v_cache = torch.zeros(1, 16, 2, 256, dtype=torch.bfloat16, device=device)
    k_mtp = torch.randn(1, 4, 2, 256, dtype=torch.bfloat16, device=device)
    v_mtp = torch.randn(1, 4, 2, 256, dtype=torch.bfloat16, device=device)
    pos_mtp = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
    slot_mtp = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)

    with torch.inference_mode():
        prepare_attention_qkv(
            None,
            k_mtp,
            cos=cos,
            sin=sin,
            value=v_mtp,
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos_mtp,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slot_mtp,
        )
        torch.cuda.synchronize()
        k_cache.zero_()
        v_cache.zero_()

        kv_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(kv_graph):
            prepare_attention_qkv(
                None,
                k_mtp,
                cos=cos,
                sin=sin,
                value=v_mtp,
                k_norm=Norm.rms(kw, weight_offset=1.0),
                positions=pos_mtp,
                k_cache=k_cache,
                v_cache=v_cache,
                slot_indices=slot_mtp,
            )

        k_ref, v_ref = torch.zeros_like(k_cache), torch.zeros_like(v_cache)
        for step in range(3):
            k_mtp.copy_(torch.randn_like(k_mtp))
            v_mtp.copy_(torch.randn_like(v_mtp))
            pos_mtp.copy_(torch.arange(4, device=device, dtype=torch.int32).unsqueeze(0) + step * 5)
            slot_mtp.copy_(
                torch.arange(4, device=device, dtype=torch.int32).unsqueeze(0) + step * 4
            )

            kv_graph.replay()
            torch.cuda.synchronize()

            prepare_attention_qkv_reference(
                None,
                k_mtp,
                cos=cos,
                sin=sin,
                value=v_mtp,
                k_norm=Norm.rms(kw, weight_offset=1.0),
                positions=pos_mtp,
                k_cache=k_ref,
                v_cache=v_ref,
                slot_indices=slot_mtp,
            )
            torch.testing.assert_close(k_cache, k_ref, atol=2e-2, rtol=2e-2)
            assert torch.equal(v_cache, v_ref)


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
    qw = torch.zeros(256, dtype=torch.bfloat16, device=device)
    kw = torch.zeros(256, dtype=torch.bfloat16, device=device)
    cos, sin = _make_cos_sin((64, 64), dtype=torch.float32, device=device, seed=78)
    num_pages = torch.tensor([0], dtype=torch.int32, device=device)

    with torch.inference_mode():
        for step in range(3):
            q_raw = torch.randn(1, 1, 16, 256, dtype=torch.bfloat16, device=device)
            k_raw = torch.randn(1, 1, 2, 256, dtype=torch.bfloat16, device=device)
            v_raw = torch.randn(1, 1, 2, 256, dtype=torch.bfloat16, device=device)
            pos = torch.tensor([[step]], dtype=torch.int32, device=device)
            slot = torch.tensor([[step]], dtype=torch.int32, device=device)
            q_ready = prepare_attention_qkv(
                q_raw,
                k_raw,
                cos=cos,
                sin=sin,
                value=v_raw,
                q_norm=Norm.rms(qw, weight_offset=1.0),
                k_norm=Norm.rms(kw, weight_offset=1.0),
                positions=pos,
                k_cache=tail_k,
                v_cache=tail_v,
                slot_indices=slot,
            )
            tail_len = torch.tensor([step + 1], dtype=torch.int32, device=device)
            attn_out = trellis_attention(
                q_ready,
                pool,
                num_pages=num_pages,
                tail_key=tail_k,
                tail_value=tail_v,
                tail_len=tail_len,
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
        # Exercise page_tokens=1, 3 (non-pow2), and 16
        batch, seq_len, q_heads, kv_heads, head_dim, rope_dim = 2, 7, 4, 2, 64, 32
        q = torch.randn(batch, seq_len, q_heads, head_dim, dtype=torch.bfloat16, device=device)
        k = torch.randn(batch, seq_len, kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn_like(k)
        qw = torch.randn(head_dim, dtype=torch.bfloat16, device=device) * 0.25
        kw = torch.randn(head_dim, dtype=torch.bfloat16, device=device) * 0.25
        cos, sin = _make_cos_sin((64, rope_dim), dtype=torch.float32, device=device, seed=102)
        pos = torch.arange(batch * seq_len, device=device, dtype=torch.int32).reshape(
            batch, seq_len
        )

        for page_tokens in (1, 3, 16):
            num_pages = math.ceil((batch * seq_len * 2 + 4) / page_tokens) + 2
            k_cache = torch.full(
                (num_pages, page_tokens, kv_heads, head_dim),
                9.5,
                dtype=torch.bfloat16,
                device=device,
            )
            v_cache = torch.full_like(k_cache, -6.5)
            k_ref, v_ref = k_cache.clone(), v_cache.clone()
            slots = (
                torch.arange(batch * seq_len, device=device, dtype=torch.int32) * 2 + 1
            ).reshape(batch, seq_len)
            slots[0, 2] = -1
            slots[1, 5] = num_pages * page_tokens + 3

            q_out = prepare_attention_qkv(
                q,
                k,
                cos=cos,
                sin=sin,
                value=v,
                q_norm=Norm.rms(qw, weight_offset=1.0),
                k_norm=Norm.rms(kw, weight_offset=1.0),
                positions=pos,
                k_cache=k_cache,
                v_cache=v_cache,
                slot_indices=slots,
                paged=True,
            )
            q_ref = prepare_attention_qkv_reference(
                q,
                k,
                cos=cos,
                sin=sin,
                value=v,
                q_norm=Norm.rms(qw, weight_offset=1.0),
                k_norm=Norm.rms(kw, weight_offset=1.0),
                positions=pos,
                k_cache=k_ref,
                v_cache=v_ref,
                slot_indices=slots,
                paged=True,
            )
            torch.testing.assert_close(q_out, q_ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(k_cache, k_ref, atol=2e-2, rtol=2e-2)
            assert torch.equal(v_cache, v_ref)

        # Exercise seq_len > 65535 (CUDA/HIP gridDim.y cap) -> forces multi-token runtime loop
        long_s = 65540
        q_long = torch.randn(1, long_s, 2, 64, dtype=torch.bfloat16, device=device)
        k_long = torch.randn(1, long_s, 1, 64, dtype=torch.bfloat16, device=device)
        v_long = torch.randn_like(k_long)
        cos_l, sin_l = _make_cos_sin((128, 32), dtype=torch.float32, device=device, seed=103)
        pos_l = (torch.arange(long_s, device=device, dtype=torch.int32) % 128).unsqueeze(0)
        k_cache_l = torch.zeros(1, long_s, 1, 64, dtype=torch.bfloat16, device=device)
        v_cache_l = torch.zeros_like(k_cache_l)
        slots_l = torch.arange(long_s, device=device, dtype=torch.int32).unsqueeze(0)

        q_long_out = prepare_attention_qkv(
            q_long,
            k_long,
            cos=cos_l,
            sin=sin_l,
            value=v_long,
            q_norm=Norm.rms(qw, weight_offset=1.0),
            k_norm=Norm.rms(kw, weight_offset=1.0),
            positions=pos_l,
            k_cache=k_cache_l,
            v_cache=v_cache_l,
            slot_indices=slots_l,
        )
        # Spot-check start, around 65535 boundary, and tail against reference
        for sl in (slice(0, 16), slice(65530, 65540)):
            k_sub_ref = torch.zeros(1, 16, 1, 64, dtype=torch.bfloat16, device=device)
            v_sub_ref = torch.zeros_like(k_sub_ref)
            sub_len = sl.stop - sl.start
            sub_slots = torch.arange(sub_len, device=device, dtype=torch.int32).unsqueeze(0)
            q_sub_ref = prepare_attention_qkv_reference(
                q_long[:, sl],
                k_long[:, sl],
                cos=cos_l,
                sin=sin_l,
                value=v_long[:, sl],
                q_norm=Norm.rms(qw, weight_offset=1.0),
                k_norm=Norm.rms(kw, weight_offset=1.0),
                positions=pos_l[:, sl],
                k_cache=k_sub_ref,
                v_cache=v_sub_ref,
                slot_indices=sub_slots,
            )
            torch.testing.assert_close(q_long_out[:, sl], q_sub_ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(
                k_cache_l[:, sl], k_sub_ref[:, :sub_len], atol=2e-2, rtol=2e-2
            )
            assert torch.equal(v_cache_l[:, sl], v_sub_ref[:, :sub_len])


# ---------------------------------------------------------------------------
# Pure-CPU 4-role tuning, planner, and offline AMDGPU zero-spill tests
# ---------------------------------------------------------------------------


def test_nvidia_qkv_prepare_planner_preserves_pdl_and_occupancy_clamp() -> None:
    """Verify NVIDIA SM8x/SM12x tuning tables match PDL, warp, and tokens_per_cta contracts."""
    sm80 = AcceleratorTarget("cuda", "sm80")
    sm89 = AcceleratorTarget("cuda", "sm89")
    sm120 = AcceleratorTarget("cuda", "sm120")
    sm121 = AcceleratorTarget("cuda", "sm121")

    # SM12x enables PDL on decode/short batches (1..16 tokens); SM8x never enables PDL.
    for tgt, expect_pdl in ((sm80, False), (sm89, False), (sm120, True), (sm121, True)):
        dec = nvidia_backend.BACKEND.select_plan(
            tgt, total_tokens=16, total_heads=48, head_dim=64, num_sms=170
        )
        assert (dec.num_warps, dec.tokens_per_cta, dec.use_pdl) == (1, 1, expect_pdl)
        pref = nvidia_backend.BACKEND.select_plan(
            tgt, total_tokens=17, total_heads=48, head_dim=64, num_sms=170
        )
        assert pref.use_pdl is False

    # Occupancy clamp cascades 8 -> 4 -> 2 -> 1 under min_ctas_per_sm=14 on 170-SM SM80/SM89,
    # while SM120 tunes mid-batch D=64 (<=256 tokens) directly to tokens_per_cta=2.
    assert (
        nvidia_backend.BACKEND.select_plan(
            sm80, total_tokens=200, total_heads=48, head_dim=64, num_sms=170
        ).tokens_per_cta
        == 4
    )
    assert (
        nvidia_backend.BACKEND.select_plan(
            sm120, total_tokens=64, total_heads=48, head_dim=64, num_sms=170
        ).tokens_per_cta
        == 1
    )
    assert (
        nvidia_backend.BACKEND.select_plan(
            sm120, total_tokens=100, total_heads=48, head_dim=64, num_sms=170
        ).tokens_per_cta
        == 2
    )
    assert (
        nvidia_backend.BACKEND.select_plan(
            sm120, total_tokens=200, total_heads=48, head_dim=64, num_sms=170
        ).tokens_per_cta
        == 2
    )
    assert (
        nvidia_backend.BACKEND.select_plan(
            sm120, total_tokens=400, total_heads=48, head_dim=64, num_sms=170
        ).tokens_per_cta
        == 8
    )

    # Head-dim tiers cap tokens_per_cta and select warp counts across D=64..1024.
    assert (
        nvidia_backend.BACKEND.select_plan(
            sm89, total_tokens=4096, total_heads=48, head_dim=128, num_sms=64
        ).tokens_per_cta
        == 4
    )
    assert (
        nvidia_backend.BACKEND.select_plan(
            sm89, total_tokens=4096, total_heads=48, head_dim=256, num_sms=64
        ).tokens_per_cta
        == 2
    )
    p512 = nvidia_backend.BACKEND.select_plan(
        sm89, total_tokens=4096, total_heads=12, head_dim=512, num_sms=64
    )
    assert (p512.num_warps, p512.tokens_per_cta) == (2, 1)
    p1024 = nvidia_backend.BACKEND.select_plan(
        sm89, total_tokens=4096, total_heads=6, head_dim=1024, num_sms=64
    )
    assert (p1024.num_warps, p1024.tokens_per_cta) == (4, 1)


def test_qkv_prepare_validate_tuning_rejects_invalid_tables() -> None:
    """Verify both NVIDIA and AMD validate_tuning reject physical, ABI, and catch-all errors."""
    sm89 = nvidia_tuning.ARCH_TUNINGS["sm89"]
    with pytest.raises(ValueError, match="requires PDL"):
        nvidia_tuning.validate_tuning(
            replace(sm89, prepare=replace(sm89.prepare, pdl_max_tokens=16)), arch="sm89"
        )
    with pytest.raises(ValueError, match="cannot exceed rule max_tokens"):
        nvidia_tuning.validate_tuning(
            replace(
                sm89,
                prepare=replace(
                    sm89.prepare,
                    rules=(
                        nvidia_tuning.PrepareRule(
                            max_head_dim=64,
                            max_tokens=1,
                            cfg=nvidia_tuning.PrepareConfig(num_warps=1, tokens_per_cta=4),
                        ),
                        sm89.prepare.rules[-1],
                    ),
                ),
            ),
            arch="sm89",
        )
    with pytest.raises(ValueError, match="catch-all"):
        nvidia_tuning.validate_tuning(
            replace(
                sm89,
                prepare=replace(
                    sm89.prepare,
                    rules=(
                        nvidia_tuning.PrepareRule(
                            max_head_dim=512, cfg=nvidia_tuning.PrepareConfig(num_warps=2)
                        ),
                    ),
                ),
            ),
            arch="sm89",
        )

    gfx1201 = amd_tuning.ARCH_TUNINGS["gfx1201"]
    with pytest.raises(ValueError, match="num_warps"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                prepare=replace(
                    gfx1201.prepare,
                    rules=(amd_tuning.PrepareRule(cfg=amd_tuning.PrepareConfig(num_warps=16)),),
                ),
            ),
            arch="gfx1201",
        )
    with pytest.raises(ValueError, match="max_head_dim"):
        amd_tuning.validate_tuning(
            replace(
                gfx1201,
                prepare=replace(
                    gfx1201.prepare,
                    rules=(
                        amd_tuning.PrepareRule(
                            max_head_dim=65, cfg=amd_tuning.PrepareConfig(num_warps=1)
                        ),
                        gfx1201.prepare.rules[-1],
                    ),
                ),
            ),
            arch="gfx1201",
        )

    # Unsupported targets raise cleanly from both vendor backends.
    cpu = AcceleratorTarget("cpu", "cpu")
    with pytest.raises(ValueError, match="NVIDIA"):
        nvidia_backend.BACKEND.select_plan(cpu, total_tokens=1, total_heads=8, head_dim=64)
    with pytest.raises(ValueError, match="AMD RDNA4"):
        amd_backend.BACKEND.select_plan(cpu, total_tokens=1, total_heads=8, head_dim=64)
