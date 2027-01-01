"""Public compile-time SymFloat scalar validation contracts under dynamic=True."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Literal

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    piper_attention_native_available,
    sparse_piper_native_available,
)
from torch._dynamo.testing import CompileCounterWithBackend

from piper_kernels.attention import (
    SparsePiperConfig,
    piper_attention,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.ops import (
    Activation,
    Norm,
    conv3d,
    ffn,
    gated_delta_net,
    prepare_input,
    softplus_decay_gates,
    speculative_verify,
    top_k_top_p_sample,
    vocab_topk,
)
from piper_kernels.weights import ConvRotInt8Tensor

_INVALID_POSITIVE_FLOATS = (0.0, -1.0, math.inf, -math.inf, math.nan)
_COMPILED_COLD_INVALID_POSITIVE_FLOATS = (-1.0,)
_COMPILED_WARM_INVALID_POSITIVE_FLOATS = (0.0, math.nan)
_INVALID_FINITE_FLOATS = (math.inf, -math.inf, math.nan)
_COMPILED_REJECTION_ERRORS = (ValueError, RuntimeError, torch._dynamo.exc.TorchDynamoException)


@pytest.fixture(autouse=True)
def _reset_dynamo() -> Iterator[None]:
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _capture_backend() -> tuple[list[torch.fx.GraphModule], object]:
    graphs: list[torch.fx.GraphModule] = []

    def backend(graph: torch.fx.GraphModule, _example_inputs: list[object]):
        graphs.append(graph)
        return graph.forward

    return graphs, backend


def _assert_rejects_invalid_positive_scalars(
    invoke: Callable[[Callable[..., torch.Tensor], float], torch.Tensor],
    target: Callable[..., torch.Tensor],
    *,
    warm_values: tuple[float, float] = (0.5, 0.25),
    exhaustive_compiled: bool = False,
) -> None:
    """Verify invalid positive floats fail eagerly and under cold/warm dynamic=True compile."""
    for bad_value in _INVALID_POSITIVE_FLOATS:
        with pytest.raises(ValueError, match="finite and positive"):
            invoke(target, bad_value)

    cold_bad = (
        _INVALID_POSITIVE_FLOATS if exhaustive_compiled else _COMPILED_COLD_INVALID_POSITIVE_FLOATS
    )
    warm_bad = (
        _INVALID_POSITIVE_FLOATS if exhaustive_compiled else _COMPILED_WARM_INVALID_POSITIVE_FLOATS
    )

    cold = torch.compile(target, backend="eager", fullgraph=True, dynamic=True)
    for bad_value in cold_bad:
        with pytest.raises(_COMPILED_REJECTION_ERRORS):
            invoke(cold, bad_value)

    warm = torch.compile(target, backend="eager", fullgraph=True, dynamic=True)
    for valid_value in warm_values:
        invoke(warm, valid_value)
    for bad_value in warm_bad:
        with pytest.raises(_COMPILED_REJECTION_ERRORS):
            invoke(warm, bad_value)


@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_coarse_residual_compiles_with_dynamic_scales(
    routing: Literal["mean", "minmax"],
    requires_grad: bool,
) -> None:
    generator = torch.Generator().manual_seed(1201)
    shape = (1, 129, 1, 4)
    base_tensors = [torch.randn(shape, generator=generator) for _ in range(4)]

    graphs, capture = _capture_backend()
    compiled = torch.compile(
        sparse_piper_coarse_residual,
        backend=capture if requires_grad else "eager",
        fullgraph=True,
        dynamic=True,
    )

    outputs: list[torch.Tensor] = []
    for scale in (0.5, 0.25, 0.125):
        eager_tensors = [t.clone().requires_grad_(requires_grad) for t in base_tensors]
        compiled_tensors = [t.clone().requires_grad_(requires_grad) for t in base_tensors]

        expected = sparse_piper_coarse_residual(
            *eager_tensors,
            routing=routing,
            coarse_scale=scale,
        )
        actual = compiled(
            *compiled_tensors,
            routing=routing,
            coarse_scale=scale,
        )
        torch.testing.assert_close(actual, expected)
        outputs.append(actual.detach())

        if requires_grad:
            expected.square().sum().backward()
            actual.square().sum().backward()
            for compiled_tensor, eager_tensor in zip(compiled_tensors, eager_tensors, strict=True):
                assert compiled_tensor.grad is not None
                assert eager_tensor.grad is not None
                assert bool(torch.isfinite(compiled_tensor.grad).all())
                torch.testing.assert_close(compiled_tensor.grad, eager_tensor.grad)

    assert not torch.equal(outputs[0], outputs[1])
    if requires_grad:
        assert len(graphs) == 1


@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_coarse_residual_rejects_invalid_scales_eager_and_dynamic(
    routing: Literal["mean", "minmax"],
    requires_grad: bool,
) -> None:
    shape = (1, 65, 1, 4)
    tensors = [torch.randn(shape, requires_grad=requires_grad) for _ in range(4)]

    _assert_rejects_invalid_positive_scalars(
        lambda fn, scale: fn(*tensors, routing=routing, coarse_scale=scale),
        sparse_piper_coarse_residual,
        exhaustive_compiled=(routing == "mean" and not requires_grad),
    )


@pytest.mark.parametrize("bad_value", [None, 1j, True, False])
def test_coarse_residual_rejects_non_real_scales(bad_value: object) -> None:
    tensors = [torch.randn(1, 65, 1, 4) for _ in range(4)]

    with pytest.raises(TypeError, match="finite and positive"):
        sparse_piper_coarse_residual(*tensors, routing="mean", coarse_scale=bad_value)  # type: ignore[arg-type]


@pytest.mark.gpu
def test_dense_attention_compiles_and_rejects_invalid_dynamic_scales() -> None:
    if not piper_attention_native_available():
        pytest.skip("requires a supported GPU backend for this attention operator")
    attention = piper_attention
    generator = torch.Generator(device="cuda").manual_seed(1202)
    query = torch.randn(1, 2, 1, 64, device="cuda", dtype=torch.float16, generator=generator)
    key = torch.randn(1, 4, 1, 64, device="cuda", dtype=torch.float16, generator=generator)
    value = torch.randn(1, 4, 1, 64, device="cuda", dtype=torch.float16, generator=generator)
    for tensor in (query, key, value):
        torch._dynamo.mark_static(tensor)

    # Eager and cold dynamic=True rejection before warming the graph.
    cold = torch.compile(attention, backend="eager", fullgraph=True, dynamic=True)
    for bad_scale in _INVALID_POSITIVE_FLOATS:
        with pytest.raises(ValueError, match="finite and positive"):
            attention(query, key, value, scale=bad_scale)

        with pytest.raises(_COMPILED_REJECTION_ERRORS):
            cold(query, key, value, scale=bad_scale)

    for bad_value in (1j, True, False):
        with pytest.raises(TypeError, match="finite and positive"):
            attention(query, key, value, scale=bad_value)

    # Dynamic=True compilation across distinct scales, plus warm rejection.
    compiled = torch.compile(attention, backend="eager", fullgraph=True, dynamic=True)

    outputs: list[torch.Tensor] = []
    for scale in (0.5, 0.25, 0.125):
        expected = attention(query, key, value, scale=scale)
        actual = compiled(query, key, value, scale=scale)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        outputs.append(actual)

    assert not torch.equal(outputs[0], outputs[1])

    for bad_scale in _INVALID_POSITIVE_FLOATS:
        with pytest.raises(_COMPILED_REJECTION_ERRORS):
            compiled(query, key, value, scale=bad_scale)


@pytest.mark.gpu
@pytest.mark.skipif(
    not piper_attention_native_available(),
    reason="requires native Piper Attention GPU (NVIDIA SM8x/SM12x or AMD RDNA4)",
)
def test_piper_attention_compiles_single_graph_with_dynamic_window_bounds_and_lse() -> None:
    generator = torch.Generator(device="cuda").manual_seed(1209)
    query = torch.randn(1, 17, 2, 64, device="cuda", dtype=torch.bfloat16, generator=generator)
    key = torch.randn(1, 17, 2, 64, device="cuda", dtype=torch.bfloat16, generator=generator)
    value = torch.randn(1, 17, 2, 64, device="cuda", dtype=torch.bfloat16, generator=generator)
    for tensor in (query, key, value):
        torch._dynamo.mark_static(tensor)

    cold = torch.compile(
        lambda q, k, v, wl: piper_attention(q, k, v, window_left=wl, return_lse=True),
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    for bad_left in (-1, -5):
        with pytest.raises(ValueError, match="nonnegative integer"):
            piper_attention(query, key, value, window_left=bad_left)
        with pytest.raises(_COMPILED_REJECTION_ERRORS):
            cold(query, key, value, bad_left)

    graphs, capture = _capture_backend()
    compiled = torch.compile(
        lambda q, k, v, wl, wr: piper_attention(
            q, k, v, window_left=wl, window_right=wr, return_lse=True
        ),
        backend=capture,
        fullgraph=True,
        dynamic=True,
    )

    outputs: list[torch.Tensor] = []
    for wl, wr in ((0, 0), (2, 1), (8, 4)):
        exp_out, exp_lse = piper_attention(
            query, key, value, window_left=wl, window_right=wr, return_lse=True
        )
        act_out, act_lse = compiled(query, key, value, wl, wr)
        torch.testing.assert_close(act_out, exp_out, atol=0, rtol=0)
        torch.testing.assert_close(act_lse, exp_lse, atol=0, rtol=0)
        outputs.append(act_out)

    assert len(graphs) == 1
    assert not torch.equal(outputs[0], outputs[1])

    for bad_left in (-1, -3):
        with pytest.raises(_COMPILED_REJECTION_ERRORS):
            compiled(query, key, value, bad_left, 1)


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(64),
    reason="requires a native sparse-attention backend",
)
@pytest.mark.parametrize("routing", ["mean", "minmax"])
def test_sparse_piper_attention_compiles_with_dynamic_scales(
    routing: Literal["mean", "minmax"],
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(1203)
    shape = (1, 128, 2, 64)
    query = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator)
    key = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator)
    value = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator)
    config = SparsePiperConfig((0.5, 1.0), routing=routing)

    compiled = torch.compile(sparse_piper_attention, backend="eager", fullgraph=True, dynamic=True)
    outputs: list[torch.Tensor] = []
    for scale in (0.5, 0.25, 0.125):
        expected = sparse_piper_attention(
            query, key, value, config, sparse_key_blocks=2, scale=scale
        )
        actual = compiled(query, key, value, config, sparse_key_blocks=2, scale=scale)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        outputs.append(actual)
    assert not torch.equal(outputs[0], outputs[1])


def test_sparse_piper_attention_rejects_invalid_scales_eager_and_dynamic() -> None:
    shape = (1, 128, 2, 64)
    query = torch.empty(shape, device="meta", dtype=torch.float16)
    key = torch.empty(shape, device="meta", dtype=torch.float16)
    value = torch.empty(shape, device="meta", dtype=torch.float16)
    config = SparsePiperConfig((0.5, 1.0), routing="minmax")

    _assert_rejects_invalid_positive_scalars(
        lambda fn, scale: fn(query, key, value, config, sparse_key_blocks=2, scale=scale),
        sparse_piper_attention,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_conv3d_group_norm_silu_compiles_with_dynamic_epsilon() -> None:
    generator = torch.Generator(device="cuda").manual_seed(1204)
    input_tensor = torch.randn(
        1, 64, 1, 3, 3, dtype=torch.float16, device="cuda", generator=generator
    )
    norm_weight = torch.ones(64, dtype=torch.float32, device="cuda")
    norm_bias = torch.zeros(64, dtype=torch.float32, device="cuda")
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(4, 64, 3, 3, 3, dtype=torch.float16, device="cuda", generator=generator),
        group_size=64,
        act_per_tensor_scale=torch.tensor(0.25, dtype=torch.float32, device="cuda"),
    )

    def run(inp: torch.Tensor, epsilon: float) -> torch.Tensor:
        return conv3d(
            inp,
            weight,
            padding=(0, 0, 0, 0, 2, 0),
            norm_weight=norm_weight,
            norm_bias=norm_bias,
            norm_groups=4,
            norm_eps=epsilon,
            activation="silu",
        )

    compiled = torch.compile(run, backend="eager", fullgraph=True, dynamic=True)
    for epsilon in (1e-5, 1e-4, 1e-3):
        expected = run(input_tensor, epsilon)
        actual = compiled(input_tensor, epsilon)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_conv3d_group_norm_silu_rejects_invalid_epsilon_eager_and_dynamic() -> None:
    input_tensor = torch.randn(1, 64, 1, 3, 3, dtype=torch.float16, device="cuda")
    norm_weight = torch.ones(64, dtype=torch.float32, device="cuda")
    norm_bias = torch.zeros(64, dtype=torch.float32, device="cuda")
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(4, 64, 3, 3, 3, dtype=torch.float16, device="cuda"),
        group_size=64,
        act_per_tensor_scale=torch.tensor(0.25, dtype=torch.float32, device="cuda"),
    )

    def run(inp: torch.Tensor, epsilon: float) -> torch.Tensor:
        return conv3d(
            inp,
            weight,
            padding=(0, 0, 0, 0, 2, 0),
            norm_weight=norm_weight,
            norm_bias=norm_bias,
            norm_groups=4,
            norm_eps=epsilon,
            activation="silu",
        )

    _assert_rejects_invalid_positive_scalars(
        lambda fn, epsilon: fn(input_tensor, epsilon),
        run,
        warm_values=(1e-5, 1e-4),
    )


def test_dense_conv3d_group_norm_silu_dynamic_epsilon_and_rejection() -> None:
    input_tensor = torch.randn(1, 8, 1, 3, 3, dtype=torch.float32)
    norm_weight = torch.ones(8, dtype=torch.float32)
    norm_bias = torch.zeros(8, dtype=torch.float32)
    weight = torch.randn(4, 8, 3, 3, 3, dtype=torch.float32) * 0.1

    def run(inp: torch.Tensor, epsilon: float) -> torch.Tensor:
        return conv3d(
            inp,
            weight,
            padding=(0, 0, 0, 0, 2, 0),
            norm_weight=norm_weight,
            norm_bias=norm_bias,
            norm_groups=4,
            norm_eps=epsilon,
            activation="silu",
        )

    compiled = torch.compile(run, backend="eager", fullgraph=True, dynamic=True)
    for epsilon in (1e-5, 1e-4, 1e-3):
        torch.testing.assert_close(compiled(input_tensor, epsilon), run(input_tensor, epsilon))

    _assert_rejects_invalid_positive_scalars(
        lambda fn, epsilon: fn(input_tensor, epsilon),
        run,
        warm_values=(1e-5, 1e-4),
    )


@pytest.mark.parametrize("bad_value", _INVALID_FINITE_FLOATS)
def test_weight_update_rejects_non_finite_coefficients(bad_value: float) -> None:
    weight = ConvRotInt8Tensor.from_hp(torch.randn(4, 16), group_size=16)
    update = torch.ones(4, 16)
    with pytest.raises(ValueError, match="must be finite"):
        weight.add_(update, alpha=bad_value)


@pytest.mark.parametrize("bad_value", [None, 1j, True, False])
def test_weight_update_rejects_non_real_coefficients(bad_value: object) -> None:
    weight = ConvRotInt8Tensor.from_hp(torch.randn(4, 16), group_size=16)
    update = torch.ones(4, 16)
    with pytest.raises(TypeError, match="must be a real number"):
        weight.add_(update, alpha=bad_value)  # type: ignore[arg-type]


@pytest.mark.parametrize("factory_name", ["relu2", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_ffn_activation_input_softcap_compiles_dynamically_and_rejects_invalid(
    factory_name: Literal["relu2", "gelu", "gelu_tanh"],
    requires_grad: bool,
) -> None:
    """Verify Activation.<factory>(input_softcap=cap) traces into 1 dynamic graph and validates."""
    generator = torch.Generator().manual_seed(1211)
    x_base = torch.randn(2, 5, 16, generator=generator) * 6.0
    gu_base = torch.randn(24, 16, generator=generator) * 0.6
    down_base = torch.randn(16, 24, generator=generator) * 0.4
    factory = getattr(Activation, factory_name)

    def run(inp: torch.Tensor, gu: torch.Tensor, down: torch.Tensor, cap: float) -> torch.Tensor:
        return ffn(inp, gu, down, activation=factory(input_softcap=cap))

    graphs, capture = _capture_backend()
    compiled = torch.compile(run, backend=capture, fullgraph=True, dynamic=True)
    outputs: list[torch.Tensor] = []
    for cap in (4.0, 16.0, 30.0):
        eager_args = [t.clone().requires_grad_(requires_grad) for t in (x_base, gu_base, down_base)]
        comp_args = [t.clone().requires_grad_(requires_grad) for t in (x_base, gu_base, down_base)]
        expected = run(*eager_args, cap)
        actual = compiled(*comp_args, cap)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        outputs.append(actual.detach())
        if requires_grad:
            expected.sum().backward()
            actual.sum().backward()
            for ct, et in zip(comp_args, eager_args, strict=True):
                assert ct.grad is not None
                assert et.grad is not None
                torch.testing.assert_close(ct.grad, et.grad, rtol=1e-5, atol=1e-5)
    assert len(graphs) == 1
    assert not torch.equal(outputs[0], outputs[1])

    if not requires_grad:
        _assert_rejects_invalid_positive_scalars(
            lambda fn, cap: fn(x_base, gu_base, down_base, cap),
            run,
            warm_values=(4.0, 16.0),
        )

        # Also verify meta ConvRot INT8 prepare_input traces in 1 graph across dynamic batch sizes
        # with a fixed Activation and accepts dynamic input_softcap floats under fullgraph=True.
        w_meta = ConvRotInt8Tensor.from_quantized(
            torch.empty((32, 64), device="meta", dtype=torch.int8),
            torch.empty((32, 1), device="meta", dtype=torch.float32),
            group_size=64,
            logical_dtype=torch.bfloat16,
        )
        meta_graphs, meta_capture = _capture_backend()
        fixed_act = factory(input_softcap=16.0)
        compiled_prep_rows = torch.compile(
            lambda inp: prepare_input(inp, w_meta, activation=fixed_act).data,
            backend=meta_capture,
            fullgraph=True,
            dynamic=True,
        )
        for rows in (2, 5, 11):
            out_meta = compiled_prep_rows(
                torch.empty((rows, 64), device="meta", dtype=torch.bfloat16)
            )
            assert out_meta.shape == (rows, 64)
        assert len(meta_graphs) == 1

        x_meta = torch.empty((2, 64), device="meta", dtype=torch.bfloat16)
        compiled_prep_cap = torch.compile(
            lambda inp, cap: prepare_input(inp, w_meta, activation=factory(input_softcap=cap)).data,
            backend="eager",
            fullgraph=True,
            dynamic=True,
        )
        for cap in (4.0, 16.0, 30.0):
            assert compiled_prep_cap(x_meta, cap).shape == (2, 64)


def test_norm_dynamic_scalars_and_captured_config_compile() -> None:
    """Verify Norm traces captured non-default floats in 1 graph and validates dynamic SymFloats."""
    w_meta = ConvRotInt8Tensor.from_quantized(
        torch.empty((32, 64), device="meta", dtype=torch.int8),
        torch.empty((32, 1), device="meta", dtype=torch.float32),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    nw_meta = torch.empty((64,), device="meta", dtype=torch.bfloat16)
    fixed_norm = Norm.rms(nw_meta, eps=1e-5, weight_offset=1.0)

    meta_graphs, meta_capture = _capture_backend()
    compiled_rows = torch.compile(
        lambda inp: prepare_input(inp, w_meta, norm=fixed_norm).data,
        backend=meta_capture,
        fullgraph=True,
        dynamic=True,
    )
    for rows in (2, 5, 11):
        out_meta = compiled_rows(torch.empty((rows, 64), device="meta", dtype=torch.bfloat16))
        assert out_meta.shape == (rows, 64)
    assert len(meta_graphs) == 1

    x_meta = torch.empty((2, 64), device="meta", dtype=torch.bfloat16)

    def run_dyn(inp: torch.Tensor, eps: float, weight_offset: float) -> torch.Tensor:
        return prepare_input(
            inp, w_meta, norm=Norm.rms(nw_meta, eps=eps, weight_offset=weight_offset)
        ).data

    dyn_graphs, dyn_capture = _capture_backend()
    compiled_dyn = torch.compile(run_dyn, backend=dyn_capture, fullgraph=True, dynamic=True)
    for eps, offset in ((1e-6, 0.0), (1e-5, 1.0), (1e-4, 0.5)):
        assert compiled_dyn(x_meta, eps, offset).shape == (2, 64)
    assert len(dyn_graphs) == 1

    for bad_eps in (-1.0, math.inf, -math.inf, math.nan):
        with pytest.raises(_COMPILED_REJECTION_ERRORS):
            compiled_dyn(x_meta, bad_eps, 0.0)
    for bad_offset in _INVALID_FINITE_FLOATS:
        with pytest.raises(_COMPILED_REJECTION_ERRORS):
            compiled_dyn(x_meta, 1e-5, bad_offset)


def test_decay_lower_bound_dynamic_compile_and_rejection() -> None:
    """Verify decay_lower_bound traces cleanly under dynamic=True and rejects >0 or non-finite."""
    q_m = torch.empty((2, 4, 2, 64), device="meta", dtype=torch.bfloat16)
    k_m = torch.empty((2, 4, 2, 3, 64), device="meta", dtype=torch.bfloat16)
    v_m = torch.empty((2, 4, 4, 3, 64), device="meta", dtype=torch.bfloat16)
    g_m = torch.empty((2, 4, 4), device="meta", dtype=torch.float32)
    b_m = torch.empty((2, 4, 4, 3), device="meta", dtype=torch.bfloat16)
    a_log_m = torch.empty((4,), device="meta", dtype=torch.float32)
    dt_bias_m = torch.empty((4,), device="meta", dtype=torch.float32)

    invalid_lbs = (0.5, math.inf, -math.inf, math.nan)

    def run_gdn(lb: float) -> torch.Tensor:
        return gated_delta_net(q_m, k_m, v_m, g_m, b_m, decay_lower_bound=lb)

    def run_sg(lb: float) -> torch.Tensor:
        return softplus_decay_gates(g_m, b_m[..., 0], a_log_m, dt_bias_m, decay_lower_bound=lb)[0]

    for fn in (run_gdn, run_sg):
        for bad_lb in invalid_lbs:
            with pytest.raises(ValueError, match="decay_lower_bound"):
                fn(bad_lb)
        for bad_type in (True, False, 1j):
            with pytest.raises(TypeError, match="decay_lower_bound"):
                fn(bad_type)  # type: ignore[arg-type]

        cold = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)
        with pytest.raises(_COMPILED_REJECTION_ERRORS):
            cold(0.5)

        warm = torch.compile(fn, backend="eager", fullgraph=True, dynamic=True)
        for valid_lb in (0.0, -1.5, -8.0):
            warm(valid_lb)
        for bad_lb in (0.5, math.nan):
            with pytest.raises(_COMPILED_REJECTION_ERRORS):
                warm(bad_lb)

    # Captured non-default decay_lower_bound traces into 1 dynamic graph across (B, T).
    gdn_graphs, gdn_capture = _capture_backend()
    compiled_gdn_bt = torch.compile(
        lambda q_, k_, v_, g_, b_: gated_delta_net(q_, k_, v_, g_, b_, decay_lower_bound=-4.0),
        backend=gdn_capture,
        fullgraph=True,
        dynamic=True,
    )
    for b_sz, t_sz in ((5, 7), (7, 19), (6, 65)):
        out = compiled_gdn_bt(
            torch.empty((b_sz, t_sz, 2, 64), device="meta", dtype=torch.bfloat16),
            torch.empty((b_sz, t_sz, 2, 3, 64), device="meta", dtype=torch.bfloat16),
            torch.empty((b_sz, t_sz, 4, 3, 64), device="meta", dtype=torch.bfloat16),
            torch.empty((b_sz, t_sz, 4), device="meta", dtype=torch.float32),
            torch.empty((b_sz, t_sz, 4, 3), device="meta", dtype=torch.bfloat16),
        )
        assert out.shape == (b_sz, t_sz, 4, 64)
    assert len(gdn_graphs) == 1

    sg_graphs, sg_capture = _capture_backend()
    compiled_sg_bt = torch.compile(
        lambda a_, b_: softplus_decay_gates(a_, b_, a_log_m, dt_bias_m, decay_lower_bound=-4.0)[0],
        backend=sg_capture,
        fullgraph=True,
        dynamic=True,
    )
    for b_sz, t_sz in ((5, 7), (7, 19), (6, 65)):
        out = compiled_sg_bt(
            torch.empty((b_sz, t_sz, 4), device="meta", dtype=torch.bfloat16),
            torch.empty((b_sz, t_sz, 4), device="meta", dtype=torch.bfloat16),
        )
        assert out.shape == (b_sz, t_sz, 4)
    assert len(sg_graphs) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not convrot_int8_w8a8_available(), reason="requires native ConvRot INT8 GPU")
def test_norm_captured_non_default_floats_single_frame_inductor_gpu() -> None:
    """Verify non-default Norm configs compile in 1 Inductor frame under dynamic=True."""
    device = "cuda"
    w_i8 = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 0.05, group_size=64
    )
    nw = torch.ones(128, device=device, dtype=torch.bfloat16)
    fixed_norm = Norm.rms(nw, eps=1e-5, weight_offset=1.0)

    with torch.inference_mode():
        cc_cap = CompileCounterWithBackend("inductor")
        compiled_cap = torch.compile(
            lambda inp: prepare_input(inp, w_i8, norm=fixed_norm).data,
            backend=cc_cap,
            fullgraph=True,
            dynamic=True,
        )
        for rows in (2, 5, 9):
            out = compiled_cap(torch.randn(rows, 128, device=device, dtype=torch.bfloat16))
            assert out.shape == (rows, 128)
        assert cc_cap.frame_count == 1

        cc_arg = CompileCounterWithBackend("inductor")
        compiled_arg = torch.compile(
            lambda inp, norm_cfg: prepare_input(inp, w_i8, norm=norm_cfg).data,
            backend=cc_arg,
            fullgraph=True,
            dynamic=True,
        )
        for rows in (2, 5, 9):
            out = compiled_arg(
                torch.randn(rows, 128, device=device, dtype=torch.bfloat16), fixed_norm
            )
            assert out.shape == (rows, 128)
        assert cc_arg.frame_count == 1

        in_nw = torch.ones(128, device=device, dtype=torch.bfloat16)
        fixed_in_norm = Norm.rms(in_nw, eps=1e-5, weight_offset=1.0)
        cc_sandwich = CompileCounterWithBackend("inductor")
        compiled_sandwich = torch.compile(
            lambda inp, res: (
                prepare_input(
                    inp, w_i8, residual=res, input_norm=fixed_in_norm, norm=fixed_norm
                ).data
            ),
            backend=cc_sandwich,
            fullgraph=True,
            dynamic=True,
        )
        for rows in (2, 5, 9):
            out = compiled_sandwich(
                torch.randn(rows, 128, device=device, dtype=torch.bfloat16),
                torch.randn(rows, 128, device=device, dtype=torch.bfloat16),
            )
            assert out.shape == (rows, 128)
        assert cc_sandwich.frame_count == 1

        gnw = torch.ones(64, device=device, dtype=torch.bfloat16)
        fixed_gdn_norm = Norm.rms(gnw, eps=1e-5, weight_offset=1.0)
        cc_gdn = CompileCounterWithBackend("inductor")
        compiled_gdn = torch.compile(
            lambda q, k, v, g, beta, st: gated_delta_net(
                q, k, v, g, beta, norm=fixed_gdn_norm, state=st, commit=True
            ),
            backend=cc_gdn,
            fullgraph=True,
            dynamic=True,
        )
        for batch, seq in ((3, 5), (5, 19)):
            st = torch.zeros(batch, 4, 64, 64, device=device, dtype=torch.float32)
            out_gdn = compiled_gdn(
                torch.randn(batch, seq, 2, 64, device=device, dtype=torch.bfloat16),
                torch.randn(batch, seq, 2, 64, device=device, dtype=torch.bfloat16),
                torch.randn(batch, seq, 4, 64, device=device, dtype=torch.bfloat16),
                -torch.rand(batch, seq, 4, device=device, dtype=torch.float32),
                torch.rand(batch, seq, 4, device=device, dtype=torch.bfloat16),
                st,
            )
            assert out_gdn.shape == (batch, seq, 4, 64)
        assert cc_gdn.frame_count == 1

        cc_gdp = CompileCounterWithBackend("inductor")
        compiled_gdp = torch.compile(
            lambda q, k, v, g, beta, st: gated_delta_net(
                q, k, v, g, beta, decay_lower_bound=-4.0, norm=fixed_gdn_norm, state=st, commit=True
            ),
            backend=cc_gdp,
            fullgraph=True,
            dynamic=True,
        )
        for batch, seq in ((5, 7), (7, 22)):
            st = torch.zeros(batch, 4, 64, 64, device=device, dtype=torch.float32)
            out_gdp = compiled_gdp(
                torch.randn(batch, seq, 2, 64, device=device, dtype=torch.bfloat16),
                torch.randn(batch, seq, 2, 3, 64, device=device, dtype=torch.bfloat16),
                torch.randn(batch, seq, 4, 3, 64, device=device, dtype=torch.bfloat16),
                -torch.rand(batch, seq, 4, device=device, dtype=torch.float32) * 8.0,
                torch.rand(batch, seq, 4, 3, device=device, dtype=torch.bfloat16),
                st,
            )
            assert out_gdp.shape == (batch, seq, 4, 64)
        assert cc_gdp.frame_count == 1


def test_sampling_logit_transforms_dynamic_compile_and_rejection() -> None:
    """Verify sampling logit_scale/logit_softcap compile dynamically and reject invalid scalars."""
    logits_m = torch.empty((2, 64), device="meta", dtype=torch.bfloat16)
    tlog_m = torch.empty((2, 4, 64), device="meta", dtype=torch.bfloat16)
    dt_m = torch.empty((2, 3), device="meta", dtype=torch.int64)

    for kw_name in ("logit_scale", "logit_softcap"):
        for bad_value in _INVALID_POSITIVE_FLOATS:
            with pytest.raises(ValueError, match="finite and positive"):
                top_k_top_p_sample(logits_m, **{kw_name: bad_value})
            with pytest.raises(ValueError, match="finite and positive"):
                vocab_topk(logits_m, 8, **{kw_name: bad_value})
            with pytest.raises(ValueError, match="finite and positive"):
                speculative_verify(tlog_m, dt_m, **{kw_name: bad_value})

    _assert_rejects_invalid_positive_scalars(
        lambda fn, val: fn(logits_m, logit_scale=val),
        top_k_top_p_sample,
        warm_values=(0.5, 30.0),
    )
    _assert_rejects_invalid_positive_scalars(
        lambda fn, val: fn(logits_m, logit_softcap=val),
        top_k_top_p_sample,
        warm_values=(0.5, 30.0),
    )
    _assert_rejects_invalid_positive_scalars(
        lambda fn, val: fn(logits_m, 8, logit_scale=val)[0],
        vocab_topk,
        warm_values=(0.5, 30.0),
    )
    _assert_rejects_invalid_positive_scalars(
        lambda fn, val: fn(tlog_m, dt_m, logit_softcap=val)[0],
        speculative_verify,
        warm_values=(0.5, 30.0),
    )

    # Captured non-default logit_scale + logit_softcap compile into 1 dynamic graph across shapes.
    for fn, make_args in (
        (
            lambda x: top_k_top_p_sample(x, top_k=16, logit_scale=0.5, logit_softcap=30.0),
            lambda b, v: (torch.empty((b, v), device="meta", dtype=torch.bfloat16),),
        ),
        (
            lambda x: vocab_topk(x, 16, logit_scale=0.5, logit_softcap=30.0)[0],
            lambda b, v: (torch.empty((b, v), device="meta", dtype=torch.bfloat16),),
        ),
        (
            lambda tl, dt: speculative_verify(
                tl, dt, block_verification=True, logit_scale=0.5, logit_softcap=30.0
            )[0],
            lambda b, v: (
                torch.empty((b, 4, v), device="meta", dtype=torch.bfloat16),
                torch.empty((b, 3), device="meta", dtype=torch.int64),
            ),
        ),
    ):
        graphs, capture = _capture_backend()
        compiled = torch.compile(fn, backend=capture, fullgraph=True, dynamic=True)
        for b_sz, v_sz in ((2, 128), (5, 256), (9, 512)):
            out = compiled(*make_args(b_sz, v_sz))
            assert out.shape[0] == b_sz
        assert len(graphs) == 1
