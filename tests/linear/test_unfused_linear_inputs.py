"""Contract, observation, and parity tests for ``piper_kernels.ops.unfused_linear_inputs``."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from typing import Any

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._validation import is_unfused_linear_inputs
from piper_kernels.attention import (
    SparsePiperConfig,
    TrellisKVPagePool,
    freeze_trellis_kv_pages_,
    projected_attention,
    ring_kv_attention,
    trellis_attention,
)
from piper_kernels.ops import (
    Activation,
    Norm,
    PreparedActivation,
    ffn,
    grouped_dynamic_conv1d,
    hc_prepare,
    linear,
    linear_projections,
    mhc_prepare,
    moe_ffn,
    moe_router,
    norm,
    prepare_input,
    unfused_linear_inputs,
)
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from tests._accelerators import convrot_int8_w8a8_available, trellis_encoder_available

_GPU_SKIP = pytest.mark.skipif(
    not convrot_int8_w8a8_available(), reason="requires supported CUDA or ROCm GPU"
)


class _OpDispatchRecorder(TorchDispatchMode):
    """Record ``piper_kernels::*`` custom ops dispatched beneath ``F.linear``."""

    def __init__(self, native_op_names: list[str]) -> None:
        super().__init__()
        self._native_op_names = native_op_names

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        name = getattr(func, "name", lambda: "")()
        if isinstance(name, str) and name.startswith("piper_kernels::"):
            self._native_op_names.append(name.removeprefix("piper_kernels::").split(".", 1)[0])
        return func(*args, **({} if kwargs is None else kwargs))


class _LinearObserver:
    """Record ``F.linear`` calls via ``TorchFunctionMode`` and dispatched native custom ops."""

    def __init__(self) -> None:
        self.linear_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
        self.native_op_names: list[str] = []
        self._stack: ExitStack | None = None

    def __enter__(self) -> _LinearObserver:
        observer = self

        class _FnMode(TorchFunctionMode):
            def __torch_function__(
                self,
                func: Callable[..., Any],
                types: tuple[type, ...],
                args: tuple[Any, ...] = (),
                kwargs: dict[str, Any] | None = None,
            ) -> Any:
                kw = {} if kwargs is None else kwargs
                if func is F.linear:
                    inp = args[0] if len(args) >= 1 else kw["input"]
                    weight = args[1] if len(args) >= 2 else kw["weight"]
                    bias = args[2] if len(args) >= 3 else kw.get("bias")
                    observer.linear_calls.append((inp, weight, bias))
                return func(*args, **kw)

        stack = ExitStack()
        stack.enter_context(_OpDispatchRecorder(self.native_op_names))
        stack.enter_context(_FnMode())
        self._stack = stack
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None

    def inputs_for(self, weight: torch.Tensor) -> list[torch.Tensor]:
        return [inp for inp, w, _ in self.linear_calls if w is weight]


def _make_int8(
    out_features: int,
    in_features: int,
    *,
    group_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
    static_scale: bool = False,
) -> ConvRotInt8Tensor:
    hp = torch.randn((out_features, in_features), device=device, dtype=dtype) * 0.05
    act_scale = torch.tensor(0.02, device=device, dtype=torch.float32) if static_scale else None
    return ConvRotInt8Tensor.from_hp(hp, group_size=group_size, act_per_tensor_scale=act_scale)


def _make_trellis(
    out_features: int,
    in_features: int,
    *,
    group_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
) -> ConvRotTrellisTensor:
    hp = torch.randn((out_features, in_features), device=device, dtype=dtype) * 0.05
    return ConvRotTrellisTensor.from_hp(hp, group_size=group_size, code_bits=4.0)


# ---------------------------------------------------------------------------
# Context manager, validation, and torch.compile rejection (CPU-safe)
# ---------------------------------------------------------------------------


def test_unfused_linear_inputs_nesting_and_exception_cleanup() -> None:
    assert not is_unfused_linear_inputs()
    with unfused_linear_inputs():
        assert is_unfused_linear_inputs()
        with unfused_linear_inputs(enabled=False):
            assert not is_unfused_linear_inputs()
        assert is_unfused_linear_inputs()

        def _raise_inside() -> None:
            with unfused_linear_inputs():
                assert is_unfused_linear_inputs()
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            _raise_inside()
        assert is_unfused_linear_inputs()
    assert not is_unfused_linear_inputs()


@pytest.mark.parametrize("bad_enabled", [1, 0, "true", None])
def test_unfused_linear_inputs_rejects_non_bool_enabled(bad_enabled: object) -> None:
    with (
        pytest.raises(TypeError, match="enabled must be bool"),
        unfused_linear_inputs(
            bad_enabled  # type: ignore[arg-type]
        ),
    ):
        pass


def test_unfused_linear_inputs_rejects_torch_compile() -> None:
    x = torch.randn((2, 64), dtype=torch.bfloat16)
    w = torch.randn((64, 64), dtype=torch.bfloat16)

    @torch.compile(backend="eager", fullgraph=True)
    def enter_inside(inp: torch.Tensor) -> torch.Tensor:
        with unfused_linear_inputs():
            return linear(inp, w)

    with pytest.raises(RuntimeError, match="eager-only"):
        enter_inside(x)

    @torch.compile(backend="eager", fullgraph=True)
    def run_linear_compiled(inp: torch.Tensor) -> torch.Tensor:
        return linear(inp, w)

    @torch.compile(backend="eager", fullgraph=True)
    def run_prepare_compiled(inp: torch.Tensor) -> PreparedActivation:
        return prepare_input(inp, w)

    @torch.compile(backend="eager", fullgraph=True)
    def run_projections_compiled(inp: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return linear_projections(inp, [w])

    @torch.compile(backend="eager", fullgraph=True)
    def run_ffn_compiled(inp: torch.Tensor) -> torch.Tensor:
        return ffn(inp, w.repeat(2, 1), w)

    @torch.compile(backend="eager", fullgraph=True)
    def run_router_compiled(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return moe_router(inp, w[:4], top_k=2)

    @torch.compile(backend="eager", fullgraph=True)
    def run_hc_compiled(inp: torch.Tensor) -> torch.Tensor:
        return hc_prepare(inp, w[:32], w[:32].T)

    @torch.compile(backend="eager", fullgraph=True)
    def run_mhc_compiled(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return mhc_prepare(inp, torch.randn((8, 64), dtype=torch.float32))

    @torch.compile(backend="eager", fullgraph=True)
    def run_moe_ffn_compiled(inp: torch.Tensor) -> torch.Tensor:
        w3_gu = torch.randn((2, 128, 64), dtype=torch.bfloat16)
        w3_dn = torch.randn((2, 64, 64), dtype=torch.bfloat16)
        ids = torch.zeros((2, 1), dtype=torch.int32)
        wts = torch.ones((2, 1), dtype=torch.float32)
        return moe_ffn(inp, w3_gu, w3_dn, ids, wts)

    @torch.compile(backend="eager", fullgraph=True)
    def run_proj_attn_compiled(inp: torch.Tensor) -> torch.Tensor:
        return projected_attention(inp, w, w, w, w, head_dim=64)

    @torch.compile(backend="eager", fullgraph=True)
    def run_dyn_conv_compiled(inp: torch.Tensor) -> torch.Tensor | PreparedActivation:
        base_k = torch.randn((4, 64), dtype=torch.bfloat16)
        delta_k = torch.randn((1, 2, 4, 4), dtype=torch.bfloat16)
        return grouped_dynamic_conv1d(inp, base_k, delta_k, prepare_for=w)

    @torch.compile(backend="eager", fullgraph=True)
    def run_ring_kv_compiled(q_m: torch.Tensor) -> torch.Tensor | PreparedActivation:
        kv_m = torch.empty((1, 4, 1, 64), device="meta", dtype=torch.bfloat16)
        cl = torch.empty((1,), device="meta", dtype=torch.int32)
        w_m = torch.empty((64, 64), device="meta", dtype=torch.bfloat16)
        return ring_kv_attention(q_m, kv_m, kv_m, cl, prepare_for=w_m)

    pool_m = TrellisKVPagePool.empty(1, 1, 128, page_tokens=64, device="meta")
    pt_m = torch.empty((1, 1), device="meta", dtype=torch.int32)
    np_m = torch.empty((1,), device="meta", dtype=torch.int32)
    w_m_128 = torch.empty((128, 128), device="meta", dtype=torch.bfloat16)

    @torch.compile(backend="eager", fullgraph=True)
    def run_trellis_kv_compiled(q_m: torch.Tensor) -> torch.Tensor | PreparedActivation:
        return trellis_attention(q_m, pool_m, pt_m, np_m, prepare_for=w_m_128)

    # Pre-compile linear in fused mode, then invoke inside unfused_linear_inputs().
    torch.testing.assert_close(run_linear_compiled(x), F.linear(x, w))

    x_hc = torch.randn((2, 2, 32), dtype=torch.bfloat16)
    x_3d = torch.randn((1, 2, 64), dtype=torch.bfloat16)
    q_meta_64 = torch.empty((1, 1, 1, 64), device="meta", dtype=torch.bfloat16)
    q_meta_128 = torch.empty((1, 1, 1, 128), device="meta", dtype=torch.bfloat16)
    with unfused_linear_inputs():
        for compiled_fn, arg in (
            (run_linear_compiled, x),
            (run_prepare_compiled, x),
            (run_projections_compiled, x),
            (run_ffn_compiled, x),
            (run_router_compiled, x),
            (run_moe_ffn_compiled, x),
            (run_proj_attn_compiled, x_3d),
            (run_dyn_conv_compiled, x_3d),
            (run_ring_kv_compiled, q_meta_64),
            (run_trellis_kv_compiled, q_meta_128),
            (run_hc_compiled, x_hc),
            (run_mhc_compiled, x_hc),
        ):
            with pytest.raises(RuntimeError, match="eager-only"):
                compiled_fn(arg)

    @torch.compile(backend="eager", fullgraph=True)
    def disable_inside(inp: torch.Tensor) -> torch.Tensor:
        with unfused_linear_inputs(enabled=False):
            return linear(inp, w)

    # Outer disabled -> enabled=False inside compile is a safe no-op.
    torch.testing.assert_close(disable_inside(x), F.linear(x, w))
    # Outer active -> toggling enabled=False inside compile raises RuntimeError.
    with unfused_linear_inputs(), pytest.raises(RuntimeError, match="eager-only"):
        disable_inside(x)


def test_unfused_linear_inputs_meta_and_fake_tensor_mode() -> None:
    for dev in ("meta", "cpu"):
        with ExitStack() as stack:
            if dev == "cpu":
                stack.enter_context(FakeTensorMode())
            stack.enter_context(unfused_linear_inputs())
            x = torch.empty((2, 64), device=dev, dtype=torch.bfloat16)
            w = torch.empty((64, 64), device=dev, dtype=torch.bfloat16)
            prep = prepare_input(x, w)
            assert prep.format == "unquantized"
            assert linear(prep, w).shape == (2, 64)
            assert ffn(x, torch.empty((128, 64), device=dev, dtype=torch.bfloat16), w).shape == (
                2,
                64,
            )
            if dev == "meta":
                ids, wts = moe_router(
                    x, torch.empty((4, 64), device=dev, dtype=torch.bfloat16), top_k=2
                )
                assert ids.shape == (2, 2)
                assert wts.shape == (2, 2)


def test_unfused_linear_inputs_preserves_device_and_default_format_validation() -> None:
    x_cpu = torch.randn((2, 64), dtype=torch.bfloat16)
    w_cpu = ConvRotInt8Tensor.from_hp(
        torch.randn((64, 64), dtype=torch.bfloat16) * 0.05, group_size=64
    )
    with unfused_linear_inputs(), pytest.raises(ValueError, match="GPU"):
        prepare_input(x_cpu, w_cpu)

    # Outside unfused mode, unquantized PreparedActivation stays rejected by quantized weights.
    unq_prep = PreparedActivation(
        format="unquantized",
        data=x_cpu,
        logical_dtype=torch.bfloat16,
        leading_shape=(2,),
        in_features=64,
    )
    with pytest.raises(ValueError, match="incompatible"):
        linear(unq_prep, w_cpu)


# ---------------------------------------------------------------------------
# Linear, prepare_input, and linear_projections (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU_SKIP
def test_unfused_linear_projections_int8_trellis_and_bf16_siblings() -> None:
    torch.manual_seed(0)
    x = torch.randn((2, 12, 128), device="cuda", dtype=torch.bfloat16)
    nw = torch.randn((128,), device="cuda", dtype=torch.bfloat16)
    res_fused = torch.randn_like(x)
    res_unfused = res_fused.clone()
    norm_out_fused = torch.empty_like(x)
    norm_out_unfused = torch.empty_like(x)
    w_int8_dyn = _make_int8(64, 128)
    w_int8_static = _make_int8(64, 128, static_scale=True)
    has_trellis = trellis_encoder_available()
    w_trellis = _make_trellis(64, 128) if has_trellis else None
    w_bf16 = torch.randn((64, 128), device="cuda", dtype=torch.bfloat16) * 0.05
    b_int8 = torch.randn((64,), device="cuda", dtype=torch.bfloat16) * 0.02
    n_spec = Norm.rms(nw, eps=1e-6)
    specs: list[torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]] = [
        (w_int8_dyn, b_int8),
        w_int8_static,
        *([w_trellis] if w_trellis is not None else []),
        w_bf16,
    ]
    weights = [w_int8_dyn, w_int8_static, *([w_trellis] if w_trellis is not None else []), w_bf16]

    with torch.inference_mode():
        ref_outs = linear_projections(x, specs, residual=res_fused, norm=n_spec)
        expected_normed = norm(x, n_spec, residual=res_unfused.clone())

        obs = _LinearObserver()
        with unfused_linear_inputs(), obs:
            unfused_outs = linear_projections(x, specs, residual=res_unfused, norm=n_spec)
            prep = prepare_input(x, w_int8_dyn, norm=n_spec, norm_out=norm_out_unfused)
            prep_out = linear(prep, w_int8_dyn, b_int8)
        prepare_input(x, w_int8_dyn, norm=n_spec, norm_out=norm_out_fused)

    assert prep.format == "unquantized"
    assert prep.scale is None
    assert prep.data.dtype is torch.bfloat16
    torch.testing.assert_close(norm_out_unfused, norm_out_fused, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(res_unfused, res_fused, rtol=0, atol=0)

    # All mixed siblings saw the exact same post-norm FP tensor object via F.linear.
    sib_inputs = [obs.inputs_for(w)[0] for w in weights]
    assert len({id(t) for t in sib_inputs}) == 1
    assert sib_inputs[0].dtype is torch.bfloat16
    torch.testing.assert_close(sib_inputs[0], expected_normed, rtol=1e-2, atol=1e-2)

    # Native quantized linears ran (never prepared/multi INT8 or unquantized multi-GEMV).
    assert "convrot_int8_linear" in obs.native_op_names
    if has_trellis:
        assert "convrot_trellis_linear" in obs.native_op_names
    assert "convrot_int8_linear_prepared" not in obs.native_op_names
    assert "convrot_int8_linear_projections" not in obs.native_op_names
    assert "convrot_trellis_linear_projections" not in obs.native_op_names
    assert "linear_projections" not in obs.native_op_names

    for actual, expected in zip(unfused_outs, ref_outs, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(
        prep_out, F.linear(norm_out_unfused, w_int8_dyn, b_int8), rtol=0, atol=0
    )


@pytest.mark.gpu
@_GPU_SKIP
@pytest.mark.parametrize("gate_cols", [128, 4])
def test_unfused_linear_projections_input_gate_exposes_post_gate_fp(gate_cols: int) -> None:
    torch.manual_seed(1)
    x = torch.randn((2, 8, 128), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn((2, 8, gate_cols), device="cuda", dtype=torch.bfloat16)
    w = _make_int8(64, 128)

    with torch.inference_mode():
        (ref_out,) = linear_projections(x, [w], input_gate=gate, input_gate_type="sigmoid")
        obs = _LinearObserver()
        with unfused_linear_inputs(), obs:
            (actual_out,) = linear_projections(x, [w], input_gate=gate, input_gate_type="sigmoid")

    seen = obs.inputs_for(w)
    assert len(seen) == 1
    gate_exp = gate.float().repeat_interleave(128 // gate_cols, dim=-1)
    expected_gated = (x.float() * torch.sigmoid(gate_exp)).to(x.dtype)
    torch.testing.assert_close(seen[0], expected_gated, rtol=0, atol=0)
    torch.testing.assert_close(actual_out, ref_out, rtol=2e-2, atol=2e-2)
    assert obs.native_op_names == ["convrot_int8_linear"]


@pytest.mark.gpu
@_GPU_SKIP
def test_unfused_prepare_input_isolates_snapshot_and_supports_activation_sandwich_norm() -> None:
    torch.manual_seed(11)
    rows, hidden, inter, num_experts, top_k = 8, 128, 128, 4, 2
    x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16)
    nw = torch.randn((hidden,), device="cuda", dtype=torch.bfloat16)
    in_nw = torch.randn((hidden,), device="cuda", dtype=torch.bfloat16)
    res_ref = torch.randn_like(x)
    res_u = res_ref.clone()
    buf_ref = torch.empty_like(x)
    buf_u = torch.empty_like(x)
    w_shared_gu = _make_int8(2 * inter, hidden)
    w_shared_dn = _make_int8(hidden, inter)
    w_moe_gu = ConvRotInt8Tensor.from_hp(
        torch.randn((num_experts, 2 * inter, hidden), device="cuda", dtype=torch.bfloat16) * 0.05,
        group_size=64,
    )
    w_moe_dn = ConvRotInt8Tensor.from_hp(
        torch.randn((num_experts, hidden, inter), device="cuda", dtype=torch.bfloat16) * 0.05,
        group_size=64,
    )
    router_w = torch.randn((num_experts, hidden), device="cuda", dtype=torch.bfloat16) * 0.1
    n_spec = Norm.rms(nw, eps=1e-6)
    in_n_spec = Norm.rms(in_nw, eps=1e-6)

    with torch.inference_mode():
        # Shared + routed MoE writing shared FFN into norm_out must not corrupt prep for moe_ffn.
        prep_ref = prepare_input(
            x, w_shared_gu, residual=res_ref, input_norm=in_n_spec, norm=n_spec, norm_out=buf_ref
        )
        ids_ref, wts_ref = moe_router(buf_ref, router_w, top_k=top_k)
        ffn(prep_ref, w_shared_gu, w_shared_dn, out=buf_ref)
        moe_ffn(prep_ref, w_moe_gu, w_moe_dn, ids_ref, wts_ref, out=buf_ref, accumulate=True)

        with unfused_linear_inputs():
            prep_u = prepare_input(
                x, w_shared_gu, residual=res_u, input_norm=in_n_spec, norm=n_spec, norm_out=buf_u
            )
            assert prep_u.format == "unquantized"
            assert prep_u.data is not buf_u
            ids_u, wts_u = moe_router(buf_u, router_w, top_k=top_k)
            ffn(prep_u, w_shared_gu, w_shared_dn, out=buf_u)
            moe_ffn(prep_u, w_moe_gu, w_moe_dn, ids_u, wts_u, out=buf_u, accumulate=True)

            # No-norm prepare_input and 2-D quantized moe_router prepare_for also isolate snapshots.
            x_mut = x.clone()
            prep_no_norm = prepare_input(x_mut, w_shared_gu)
            _, _, prep_router = moe_router(x_mut, router_w, top_k=top_k, prepare_for=w_shared_gu)
            x_mut.zero_()
            out_no_norm = linear(prep_no_norm, w_shared_gu)
            out_router = linear(prep_router, w_shared_gu)

        # linear_projections with SwiGLU activation + sandwich norm.
        x_act = torch.randn((rows, 2 * inter), device="cuda", dtype=torch.bfloat16)
        (act_ref,) = linear_projections(x_act, [w_shared_dn], activation=Activation.swiglu())
        obs_act = _LinearObserver()
        with unfused_linear_inputs(), obs_act:
            (act_u,) = linear_projections(x_act, [w_shared_dn], activation=Activation.swiglu())

    torch.testing.assert_close(buf_u, buf_ref, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(out_no_norm, F.linear(x, w_shared_gu), rtol=0, atol=0)
    torch.testing.assert_close(out_router, F.linear(x, w_shared_gu), rtol=0, atol=0)
    torch.testing.assert_close(
        obs_act.inputs_for(w_shared_dn)[0], Activation.swiglu()(x_act), rtol=1e-2, atol=1e-2
    )
    torch.testing.assert_close(act_u, act_ref, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# FFN (gate_up + down, norm, chunked workspace, residual/out)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU_SKIP
@pytest.mark.parametrize("workspace_bytes", [None, 4096])
def test_unfused_ffn_int8_exposes_both_gate_up_and_down_inputs(
    workspace_bytes: int | None,
) -> None:
    torch.manual_seed(2)
    x = torch.randn((2, 16, 128), device="cuda", dtype=torch.bfloat16)
    nw = torch.randn((128,), device="cuda", dtype=torch.bfloat16)
    res_fused = torch.randn_like(x)
    res_unfused = res_fused.clone()
    w_gu = _make_int8(256, 128)
    w_dn = _make_int8(128, 128)
    act = Activation.swiglu()
    n_spec = Norm.rms(nw, eps=1e-6)

    with torch.inference_mode():
        ref_out = ffn(
            x,
            w_gu,
            w_dn,
            activation=act,
            norm=n_spec,
            residual=res_fused,
            out=res_fused,
            workspace_bytes=workspace_bytes,
        )
        obs = _LinearObserver()
        with unfused_linear_inputs(), obs:
            actual_out = ffn(
                x,
                w_gu,
                w_dn,
                activation=act,
                norm=n_spec,
                residual=res_unfused,
                out=res_unfused,
                workspace_bytes=workspace_bytes,
            )

    assert actual_out is res_unfused
    gu_inputs = obs.inputs_for(w_gu)
    dn_inputs = obs.inputs_for(w_dn)
    assert len(gu_inputs) >= (2 if workspace_bytes is not None else 1)
    assert len(dn_inputs) == len(gu_inputs)

    expected_normed = norm(x, n_spec).reshape(-1, 128)
    observed_gu = torch.cat([t.reshape(-1, 128) for t in gu_inputs], dim=0)
    torch.testing.assert_close(observed_gu, expected_normed, rtol=1e-2, atol=1e-2)

    expected_act = act(F.linear(expected_normed, w_gu))
    observed_dn = torch.cat([t.reshape(-1, 128) for t in dn_inputs], dim=0)
    torch.testing.assert_close(observed_dn, expected_act, rtol=2e-2, atol=2e-2)

    torch.testing.assert_close(actual_out, ref_out, rtol=3e-2, atol=3e-2)
    assert "convrot_int8_linear" in obs.native_op_names
    assert "convrot_int8_linear_prepared" not in obs.native_op_names


@pytest.mark.gpu
@_GPU_SKIP
def test_unfused_ffn_prepared_activation_and_trellis() -> None:
    torch.manual_seed(21)
    x = torch.randn((2, 8, 128), device="cuda", dtype=torch.bfloat16)
    make_w = _make_trellis if trellis_encoder_available() else _make_int8
    w_gu = make_w(256, 128)
    w_dn = make_w(128, 128)

    with torch.inference_mode():
        ref_out = ffn(prepare_input(x, w_gu), w_gu, w_dn)
        obs = _LinearObserver()
        with unfused_linear_inputs(), obs:
            prep = prepare_input(x, w_gu)
            actual_out = ffn(prep, w_gu, w_dn)

    assert obs.inputs_for(w_gu)[0] is prep.data
    assert len(obs.inputs_for(w_dn)) == 1
    if trellis_encoder_available():
        assert "convrot_trellis_linear" in obs.native_op_names
    torch.testing.assert_close(actual_out, ref_out, rtol=3e-2, atol=3e-2)


# ---------------------------------------------------------------------------
# projected_attention (dense streaming/unchunked, sparse, residual, attn_gate)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU_SKIP
@pytest.mark.parametrize("weight_kind", ["int8", "bf16"])
@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("seq_len", [8, 64])
def test_unfused_projected_attention_exposes_normed_qkv_and_post_gate_o(
    weight_kind: str,
    with_residual: bool,
    seq_len: int,
) -> None:
    torch.manual_seed(3)
    batch, hidden, head_dim = 1, 128, 64
    q_heads = hidden // head_dim
    x = torch.randn((batch, seq_len, hidden), device="cuda", dtype=torch.bfloat16)
    nw = torch.randn((hidden,), device="cuda", dtype=torch.bfloat16)
    n_spec = Norm.rms(nw, eps=1e-6)
    res_fused = torch.randn_like(x) if with_residual else None
    res_unfused = None if res_fused is None else res_fused.clone()

    def _w(out_f: int, in_f: int) -> torch.Tensor:
        if weight_kind == "int8":
            return _make_int8(out_f, in_f)
        return torch.randn((out_f, in_f), device="cuda", dtype=torch.bfloat16) * 0.05

    w_q = _w(hidden, hidden)
    w_k = _w(hidden, hidden)
    w_v = _w(hidden, hidden)
    w_o = _w(hidden, hidden)
    w_gate = _w(q_heads, hidden)

    with torch.inference_mode():
        ref_out = projected_attention(
            x,
            w_q,
            w_k,
            w_v,
            w_o,
            head_dim=head_dim,
            norm=n_spec,
            attn_gate_weight=w_gate,
            residual=res_fused,
            out=res_fused,
        )
        obs = _LinearObserver()
        with unfused_linear_inputs(), obs:
            actual_out = projected_attention(
                x,
                w_q,
                w_k,
                w_v,
                w_o,
                head_dim=head_dim,
                norm=n_spec,
                attn_gate_weight=w_gate,
                residual=res_unfused,
                out=res_unfused,
            )

    if res_unfused is not None:
        assert actual_out is res_unfused

    # Every projection (Q, K, V, attn_gate, O) went through F.linear with exact weight identity.
    for w in (w_q, w_k, w_v, w_gate, w_o):
        seen = obs.inputs_for(w)
        assert len(seen) == 1
        assert seen[0].dtype is torch.bfloat16

    # Single-chunk self-attention shares the exact same post-norm tensor across Q, K, V, and gate.
    shared_ids = {id(obs.inputs_for(w)[0]) for w in (w_q, w_k, w_v, w_gate)}
    assert len(shared_ids) == 1
    torch.testing.assert_close(obs.inputs_for(w_q)[0], norm(x, n_spec), rtol=1e-2, atol=1e-2)

    # Verify O input is post-gate FP (finite, correct shape, natively projected).
    o_in = obs.inputs_for(w_o)[0]
    assert o_in.shape == (batch, seq_len, hidden)
    assert torch.isfinite(o_in).all()
    if weight_kind == "int8":
        assert "convrot_int8_linear" in obs.native_op_names
        assert "convrot_int8_linear_prepared" not in obs.native_op_names
        assert "convrot_int8_linear_projections" not in obs.native_op_names
    assert "linear_projections" not in obs.native_op_names
    torch.testing.assert_close(actual_out, ref_out, rtol=3e-2, atol=3e-2)


@pytest.mark.gpu
@_GPU_SKIP
def test_unfused_projected_attention_sparse_and_multi_chunk_streaming() -> None:
    torch.manual_seed(4)
    batch, seq_len, hidden, head_dim = 1, 512, 128, 64
    x = torch.randn((batch, seq_len, hidden), device="cuda", dtype=torch.bfloat16)
    nw = torch.randn((hidden,), device="cuda", dtype=torch.bfloat16)
    w_q = _make_int8(hidden, hidden)
    w_k = _make_int8(hidden, hidden)
    w_v = _make_int8(hidden, hidden)
    w_o = _make_int8(hidden, hidden)
    w_cg = _make_int8(hidden, hidden)
    sparse_cfg = SparsePiperConfig(0.5, routing="minmax")

    with torch.inference_mode():
        ref_out = projected_attention(
            x,
            w_q,
            w_k,
            w_v,
            w_o,
            head_dim=head_dim,
            norm=Norm.rms(nw, eps=1e-6),
            sparse=sparse_cfg,
            sparse_key_blocks=4,
            coarse_gate_weight=w_cg,
            coarse_scale=0.5,
            workspace_bytes=128 * 1024,
        )
        obs = _LinearObserver()
        with unfused_linear_inputs(), obs:
            actual_out = projected_attention(
                x,
                w_q,
                w_k,
                w_v,
                w_o,
                head_dim=head_dim,
                norm=Norm.rms(nw, eps=1e-6),
                sparse=sparse_cfg,
                sparse_key_blocks=4,
                coarse_gate_weight=w_cg,
                coarse_scale=0.5,
                workspace_bytes=128 * 1024,
            )

    expected_normed = norm(x, Norm.rms(nw, eps=1e-6))
    for w in (w_q, w_k, w_v, w_cg):
        chunks = obs.inputs_for(w)
        assert len(chunks) >= 2
        torch.testing.assert_close(torch.cat(chunks, dim=1), expected_normed, rtol=1e-2, atol=1e-2)
    assert len(obs.inputs_for(w_o)) >= 2
    assert "convrot_int8_linear_prepared" not in obs.native_op_names
    assert "convrot_int8_linear_projections" not in obs.native_op_names
    torch.testing.assert_close(actual_out, ref_out, rtol=3e-2, atol=3e-2)


@pytest.mark.gpu
@_GPU_SKIP
def test_unfused_projected_attention_batched_streaming_residual_and_cross_attn() -> None:
    torch.manual_seed(41)
    batch, seq_q, seq_kv, hidden, head_dim = 2, 128, 64, 128, 64
    x_q = torch.randn((batch, seq_q, hidden), device="cuda", dtype=torch.bfloat16)
    x_kv = torch.randn((batch, seq_kv, hidden), device="cuda", dtype=torch.bfloat16)
    res_ref = torch.randn_like(x_q)
    res_u = res_ref.clone()
    w_q = _make_int8(hidden, hidden)
    w_k = _make_int8(hidden, hidden)
    w_v = _make_int8(hidden, hidden)
    w_o = _make_int8(hidden, hidden)

    with torch.inference_mode():
        ref_out = projected_attention(
            x_q,
            w_q,
            w_k,
            w_v,
            w_o,
            kv_input=x_kv,
            head_dim=head_dim,
            residual=res_ref,
            out=res_ref,
            workspace_bytes=64 * 1024,
        )
        obs = _LinearObserver()
        with unfused_linear_inputs(), obs:
            actual_out = projected_attention(
                x_q,
                w_q,
                w_k,
                w_v,
                w_o,
                kv_input=x_kv,
                head_dim=head_dim,
                residual=res_u,
                out=res_u,
                workspace_bytes=64 * 1024,
            )

    assert actual_out is res_u
    assert len(obs.inputs_for(w_q)) >= 2
    assert len(obs.inputs_for(w_o)) >= 2
    assert len(obs.inputs_for(w_k)) >= 1
    assert len(obs.inputs_for(w_v)) == len(obs.inputs_for(w_k))
    assert obs.inputs_for(w_k)[0] is obs.inputs_for(w_v)[0]
    torch.testing.assert_close(actual_out, ref_out, rtol=3e-2, atol=3e-2)


# ---------------------------------------------------------------------------
# All four prepare_for= producers (moe_router, ring_kv, trellis_kv, dynamic_conv)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU_SKIP
def test_unfused_projected_attention_with_prepared_activation_and_trellis() -> None:
    torch.manual_seed(40)
    batch, seq_len, hidden, head_dim = 1, 8, 128, 64
    x = torch.randn((batch, seq_len, hidden), device="cuda", dtype=torch.bfloat16)
    nw = torch.randn((hidden,), device="cuda", dtype=torch.bfloat16)
    n_spec = Norm.rms(nw, eps=1e-6)
    make_w = _make_trellis if trellis_encoder_available() else _make_int8
    w_q = make_w(hidden, hidden)
    w_k = make_w(hidden, hidden)
    w_v = make_w(hidden, hidden)
    w_o = make_w(hidden, hidden)

    with torch.inference_mode():
        ref_out = projected_attention(
            prepare_input(x, w_q, norm=n_spec),
            w_q,
            w_k,
            w_v,
            w_o,
            head_dim=head_dim,
        )
        obs = _LinearObserver()
        with unfused_linear_inputs(), obs:
            prep = prepare_input(x, w_q, norm=n_spec)
            actual_out = projected_attention(prep, w_q, w_k, w_v, w_o, head_dim=head_dim)

    assert prep.format == "unquantized"
    for w in (w_q, w_k, w_v):
        seen = obs.inputs_for(w)
        assert len(seen) == 1
        assert seen[0] is prep.data
    assert len(obs.inputs_for(w_o)) == 1
    if trellis_encoder_available():
        assert "convrot_trellis_linear" in obs.native_op_names
        assert "convrot_trellis_linear_projections" not in obs.native_op_names
    torch.testing.assert_close(actual_out, ref_out, rtol=3e-2, atol=3e-2)


@pytest.mark.gpu
@_GPU_SKIP
def test_unfused_moe_router_prepare_for_feeds_native_int8_moe_ffn() -> None:
    torch.manual_seed(5)
    rows, hidden, inter, num_experts, top_k = 16, 128, 128, 4, 2
    x = torch.randn((rows, hidden), device="cuda", dtype=torch.bfloat16)
    router_w = torch.randn((num_experts, hidden), device="cuda", dtype=torch.bfloat16) * 0.1
    shared_gate_w = torch.randn((1, hidden), device="cuda", dtype=torch.bfloat16) * 0.1
    w_gu = ConvRotInt8Tensor.from_hp(
        torch.randn((num_experts + 1, 2 * inter, hidden), device="cuda", dtype=torch.bfloat16)
        * 0.05,
        group_size=64,
    )
    w_dn = ConvRotInt8Tensor.from_hp(
        torch.randn((num_experts + 1, hidden, inter), device="cuda", dtype=torch.bfloat16) * 0.05,
        group_size=64,
    )

    with torch.inference_mode():
        ids_ref, w_ref, prep_ref = moe_router(
            x,
            router_w,
            top_k=top_k,
            shared_gate_weight=shared_gate_w,
            prepare_for=w_gu,
        )
        assert prep_ref.format == "convrot_int8"
        out_ref = moe_ffn(prep_ref, w_gu, w_dn, ids_ref, w_ref)

        obs = _LinearObserver()
        with unfused_linear_inputs(), obs:
            ids_u, w_u, prep_u = moe_router(
                x,
                router_w,
                top_k=top_k,
                shared_gate_weight=shared_gate_w,
                prepare_for=w_gu,
            )
            assert prep_u.format == "unquantized"
            assert prep_u.scale is None
            torch.testing.assert_close(prep_u.data, x, rtol=0, atol=0)
            out_u = moe_ffn(prep_u, w_gu, w_dn, ids_u, w_u)

    assert len(obs.inputs_for(router_w)) == 1
    assert len(obs.inputs_for(shared_gate_w)) == 1
    assert obs.inputs_for(router_w)[0] is x
    assert obs.inputs_for(shared_gate_w)[0] is x
    assert "moe_router" not in obs.native_op_names
    assert "moe_ffn" in obs.native_op_names
    torch.testing.assert_close(out_u, out_ref, rtol=2e-2, atol=2e-2)

    # Mixed router_w (fp32) + shared_gate_w (bf16) + bias + Trellis 3-D prepare_for.
    router_w_f32 = router_w.float()
    router_bias = torch.randn((num_experts,), device="cuda", dtype=torch.float32) * 0.05
    w_gu_t = (
        ConvRotTrellisTensor.from_hp(
            torch.randn((num_experts + 1, 2 * inter, hidden), device="cuda", dtype=torch.bfloat16)
            * 0.05,
            group_size=64,
            code_bits=4.0,
        )
        if trellis_encoder_available()
        else w_gu
    )
    w_dn_t = (
        ConvRotTrellisTensor.from_hp(
            torch.randn((num_experts + 1, hidden, inter), device="cuda", dtype=torch.bfloat16)
            * 0.05,
            group_size=64,
            code_bits=4.0,
        )
        if trellis_encoder_available()
        else w_dn
    )
    with torch.inference_mode():
        ids_ref2, w_ref2, prep_ref2 = moe_router(
            x,
            router_w_f32,
            top_k=top_k,
            bias=router_bias,
            shared_gate_weight=shared_gate_w,
            prepare_for=w_gu_t,
        )
        out_ref2 = moe_ffn(prep_ref2, w_gu_t, w_dn_t, ids_ref2, w_ref2)
        obs2 = _LinearObserver()
        with unfused_linear_inputs(), obs2:
            ids_u2, w_u2, prep_u2 = moe_router(
                x,
                router_w_f32,
                top_k=top_k,
                bias=router_bias,
                shared_gate_weight=shared_gate_w,
                prepare_for=w_gu_t,
            )
            out_u2 = moe_ffn(prep_u2, w_gu_t, w_dn_t, ids_u2, w_u2)
    assert prep_u2.format == "unquantized"
    assert obs2.inputs_for(router_w_f32)[0].dtype is torch.float32
    assert obs2.inputs_for(shared_gate_w)[0] is x
    torch.testing.assert_close(out_u2, out_ref2, rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
@_GPU_SKIP
def test_unfused_ring_kv_trellis_kv_and_dynamic_conv_prepare_for() -> None:
    torch.manual_seed(6)
    batch, seq_q, heads, head_dim = 1, 2, 2, 128
    hidden = heads * head_dim
    q = torch.randn((batch, seq_q, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((batch, 64, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((batch, 64, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    cache_len = torch.tensor([64], device="cuda", dtype=torch.int32)
    attn_gate = torch.randn((batch, seq_q, heads, 1), device="cuda", dtype=torch.bfloat16)
    w_o = _make_int8(hidden, hidden)

    with torch.inference_mode():
        # ring_kv_attention prepare_for
        ring_ref = linear(
            ring_kv_attention(q, k, v, cache_len, attn_gate=attn_gate, prepare_for=w_o), w_o
        )
        obs_ring = _LinearObserver()
        with unfused_linear_inputs(), obs_ring:
            ring_prep = ring_kv_attention(q, k, v, cache_len, attn_gate=attn_gate, prepare_for=w_o)
            ring_u = linear(ring_prep, w_o)
        assert ring_prep.format == "unquantized"
        assert len(obs_ring.inputs_for(w_o)) == 1
        assert obs_ring.inputs_for(w_o)[0] is ring_prep.data
        torch.testing.assert_close(ring_u, ring_ref, rtol=2e-2, atol=2e-2)

        # trellis_attention prepare_for
        pool = TrellisKVPagePool.empty(2, heads, head_dim, page_tokens=64, device="cuda")
        freeze_trellis_kv_pages_(k, v, pool, torch.tensor([0], device="cuda", dtype=torch.int32))
        page_table = torch.tensor([[0]], device="cuda", dtype=torch.int32)
        num_pages = torch.tensor([1], device="cuda", dtype=torch.int32)
        trellis_ref = linear(
            trellis_attention(q, pool, page_table, num_pages, attn_gate=attn_gate, prepare_for=w_o),
            w_o,
        )
        obs_trellis = _LinearObserver()
        with unfused_linear_inputs(), obs_trellis:
            trellis_prep = trellis_attention(
                q, pool, page_table, num_pages, attn_gate=attn_gate, prepare_for=w_o
            )
            trellis_u = linear(trellis_prep, w_o)
        assert trellis_prep.format == "unquantized"
        assert len(obs_trellis.inputs_for(w_o)) == 1
        assert obs_trellis.inputs_for(w_o)[0] is trellis_prep.data
        torch.testing.assert_close(trellis_u, trellis_ref, rtol=2e-2, atol=2e-2)

        # grouped_dynamic_conv1d prepare_for (with residual + norm)
        conv_x = torch.randn((batch, 8, hidden), device="cuda", dtype=torch.bfloat16)
        base_k = torch.randn((4, hidden), device="cuda", dtype=torch.bfloat16) * 0.1
        delta_k = torch.randn((batch, 8, 4, 4), device="cuda", dtype=torch.bfloat16) * 0.1
        res_ref = torch.randn_like(conv_x)
        res_u = res_ref.clone()
        nw = torch.randn((hidden,), device="cuda", dtype=torch.bfloat16)
        conv_ref = linear(
            grouped_dynamic_conv1d(
                conv_x, base_k, delta_k, residual=res_ref, norm=Norm.rms(nw), prepare_for=w_o
            ),
            w_o,
        )
        obs_conv = _LinearObserver()
        with unfused_linear_inputs(), obs_conv:
            conv_prep = grouped_dynamic_conv1d(
                conv_x, base_k, delta_k, residual=res_u, norm=Norm.rms(nw), prepare_for=w_o
            )
            conv_u = linear(conv_prep, w_o)
        assert conv_prep.format == "unquantized"
        assert len(obs_conv.inputs_for(w_o)) == 1
        assert obs_conv.inputs_for(w_o)[0] is conv_prep.data
        torch.testing.assert_close(res_u, res_ref, rtol=0, atol=0)
        torch.testing.assert_close(conv_u, conv_ref, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# Hyper-Connections (hc_prepare INT8 + BF16, mhc_prepare)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_GPU_SKIP
@pytest.mark.parametrize("weight_kind", ["int8", "int8_fp16", "bf16", "fp32"])
@pytest.mark.parametrize("rows", [1, 4])
def test_unfused_hc_prepare_exposes_down_up_and_inject_inputs(
    weight_kind: str,
    rows: int,
) -> None:
    torch.manual_seed(7)
    num_streams, hidden, rank = 2, 64, 64
    flat_dim = num_streams * hidden
    act_dtype = torch.float16 if weight_kind == "int8_fp16" else torch.bfloat16
    x = torch.randn((rows, num_streams, hidden), device="cuda", dtype=act_dtype)
    res_ref = torch.randn_like(x)
    res_u = res_ref.clone()
    nw = torch.randn((hidden,), device="cuda", dtype=act_dtype)

    def _w(out_f: int, in_f: int) -> torch.Tensor:
        if weight_kind in ("int8", "int8_fp16"):
            return _make_int8(out_f, in_f, dtype=act_dtype)
        w_dtype = torch.float32 if weight_kind == "fp32" else act_dtype
        return torch.randn((out_f, in_f), device="cuda", dtype=w_dtype) * 0.05

    w_down = _w(rank, flat_dim)
    w_up = _w(flat_dim, rank)
    w_inj = _w(num_streams, flat_dim)
    n_spec = Norm.rms(nw, eps=1e-6)

    with torch.inference_mode():
        branch_ref, inj_ref = hc_prepare(
            x,
            w_down,
            w_up,
            inject_weight=w_inj,
            down_scale=0.5,
            residual=res_ref,
            norm=n_spec,
        )
        obs = _LinearObserver()
        with unfused_linear_inputs(), obs:
            branch_u, inj_u = hc_prepare(
                x,
                w_down,
                w_up,
                inject_weight=w_inj,
                down_scale=0.5,
                residual=res_u,
                norm=n_spec,
            )

    expected_w_dtype = torch.float32 if weight_kind == "fp32" else act_dtype
    for w in (w_down, w_up, w_inj):
        seen = obs.inputs_for(w)
        assert len(seen) == 1
        assert seen[0].dtype is expected_w_dtype
    assert obs.inputs_for(w_down)[0] is obs.inputs_for(w_inj)[0]
    if weight_kind in ("int8", "int8_fp16"):
        assert "convrot_int8_linear" in obs.native_op_names
    assert "hc_prepare" not in obs.native_op_names
    torch.testing.assert_close(res_u, res_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(branch_u, branch_ref, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(inj_u, inj_ref, rtol=3e-2, atol=3e-2)


@pytest.mark.gpu
@_GPU_SKIP
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_unfused_mhc_prepare_exposes_normed_input(weight_dtype: torch.dtype) -> None:
    torch.manual_seed(8)
    num_streams, hidden = 4, 64
    flat_dim = num_streams * hidden
    x = torch.randn((3, num_streams, hidden), device="cuda", dtype=torch.bfloat16)
    weight = (
        torch.randn((num_streams * (num_streams + 2), flat_dim), device="cuda", dtype=weight_dtype)
        * 0.05
    )
    bias = (
        torch.randn((num_streams * (num_streams + 2),), device="cuda", dtype=torch.float32) * 0.01
    )

    with torch.inference_mode():
        ref = mhc_prepare(x, weight, bias)
        obs = _LinearObserver()
        with unfused_linear_inputs(), obs:
            actual = mhc_prepare(x, weight, bias)

    seen = obs.inputs_for(weight)
    assert len(seen) == 1
    assert seen[0].shape == (3, flat_dim)
    assert seen[0].dtype is weight_dtype
    x_flat = x.float().reshape(3, flat_dim)
    expected_normed = (x_flat * torch.rsqrt(x_flat.square().mean(dim=-1, keepdim=True) + 1e-6)).to(
        weight_dtype
    )
    torch.testing.assert_close(seen[0], expected_normed, rtol=1e-2, atol=1e-2)
    for a, r in zip(actual, ref, strict=True):
        torch.testing.assert_close(a, r, rtol=1e-2, atol=1e-2)
