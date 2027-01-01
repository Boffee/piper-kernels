"""Contract, parity, autograd, and compile tests for callable ``piper_kernels.ops.Activation``."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
import torch
from _accelerators import rdna4_available, sm80_plus_available
from _trellis_fixtures import make_trellis_2d
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad, gradcheck
from torch.nn import functional as F  # noqa: N812

from piper_kernels.ops import Activation, ffn, moe_ffn, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor

_COMPILED_REJECTION_ERRORS = (ValueError, RuntimeError, torch._dynamo.exc.TorchDynamoException)
_MOE_GPU_AVAILABLE = sm80_plus_available() or rdna4_available()


@pytest.fixture(autouse=True)
def _reset_dynamo() -> Iterator[None]:
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _calc_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if x.dtype is torch.float64 else torch.float32


def _oracle_swiglu(
    *,
    up_first: bool = False,
    gate_bound: float | None = None,
    up_bound: float | None = None,
    gate_alpha: float = 1.0,
    up_bias: float = 0.0,
) -> Callable[[torch.Tensor], torch.Tensor]:
    def _fn(x: torch.Tensor) -> torch.Tensor:
        first, second = x.to(dtype=_calc_dtype(x)).chunk(2, dim=-1)
        up, gate = (first, second) if up_first else (second, first)
        if gate_bound is not None:
            gate = gate.clamp(max=gate_bound)
        if up_bound is not None:
            up = up.clamp(min=-up_bound, max=up_bound)
        out = (up + up_bias) * (gate * torch.sigmoid(gate_alpha * gate))
        return out.to(dtype=x.dtype)

    return _fn


def _oracle_gelu(*, input_softcap: float | None = None) -> Callable[[torch.Tensor], torch.Tensor]:
    def _fn(x: torch.Tensor) -> torch.Tensor:
        vals = x.to(dtype=_calc_dtype(x))
        if input_softcap is not None:
            vals = input_softcap * torch.tanh(vals / input_softcap)
        return F.gelu(vals, approximate="none").to(dtype=x.dtype)

    return _fn


def _oracle_gelu_tanh(
    *, input_softcap: float | None = None
) -> Callable[[torch.Tensor], torch.Tensor]:
    def _fn(x: torch.Tensor) -> torch.Tensor:
        vals = x.to(dtype=_calc_dtype(x))
        if input_softcap is not None:
            vals = input_softcap * torch.tanh(vals / input_softcap)
        return F.gelu(vals, approximate="tanh").to(dtype=x.dtype)

    return _fn


def _oracle_relu2(*, input_softcap: float | None = None) -> Callable[[torch.Tensor], torch.Tensor]:
    def _fn(x: torch.Tensor) -> torch.Tensor:
        vals = x.to(dtype=_calc_dtype(x))
        if input_softcap is not None:
            vals = input_softcap * torch.tanh(vals / input_softcap)
        r = F.relu(vals)
        return (r * r).to(dtype=x.dtype)

    return _fn


_ACTIVATION_CASES: tuple[tuple[Activation, Callable[[torch.Tensor], torch.Tensor]], ...] = (
    (Activation.swiglu(), _oracle_swiglu()),
    (Activation.swiglu(up_first=True), _oracle_swiglu(up_first=True)),
    (
        Activation.swiglu(gate_bound=2.0, up_bound=1.5, gate_alpha=1.702, up_bias=1.0),
        _oracle_swiglu(gate_bound=2.0, up_bound=1.5, gate_alpha=1.702, up_bias=1.0),
    ),
    (
        Activation.swiglu(up_first=True, gate_bound=1.5),
        _oracle_swiglu(up_first=True, gate_bound=1.5),
    ),
    (
        Activation.swiglu(up_bound=1.5, up_bias=0.5),
        _oracle_swiglu(up_bound=1.5, up_bias=0.5),
    ),
    (Activation.gelu(), _oracle_gelu()),
    (Activation.gelu(input_softcap=4.0), _oracle_gelu(input_softcap=4.0)),
    (Activation.gelu_tanh(), _oracle_gelu_tanh()),
    (Activation.gelu_tanh(input_softcap=4.0), _oracle_gelu_tanh(input_softcap=4.0)),
    (Activation.relu2(), _oracle_relu2()),
    (Activation.relu2(input_softcap=4.0), _oracle_relu2(input_softcap=4.0)),
)
_ALL_ACTIVATIONS: tuple[Activation, ...] = tuple(act for act, _ in _ACTIVATION_CASES)
_CASE_IDS: tuple[str, ...] = tuple(repr(act) for act in _ALL_ACTIVATIONS)


@pytest.mark.parametrize(("act", "oracle"), _ACTIVATION_CASES, ids=_CASE_IDS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_activation_call_parity_all_variants_and_dtypes(
    act: Activation,
    oracle: Callable[[torch.Tensor], torch.Tensor],
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(9060)
    x = torch.randn(2, 5, 16, dtype=dtype) * 5.0
    actual = act(x)
    expected = oracle(x)
    assert actual.dtype is dtype
    expected_shape = (2, 5, 8) if act.is_gated else (2, 5, 16)
    assert actual.shape == expected_shape
    if dtype in (torch.float16, torch.bfloat16):
        tol = 0.0
    elif dtype is torch.float32:
        tol = 1e-6
    else:
        tol = 1e-12
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


def test_activation_call_preserves_float64_precision_and_range() -> None:
    x = torch.tensor([[1.0 + 1e-12, 2.0 + 1e-12]], dtype=torch.float64)
    actual = Activation.swiglu()(x)
    expected = _oracle_swiglu()(x)
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)

    # Values well past FP32 max (~3.4e38) must stay finite in float64.
    huge = torch.tensor([1e50], dtype=torch.float64)
    assert torch.isfinite(Activation.relu2()(huge)).all()
    assert torch.isfinite(
        Activation.swiglu()(torch.tensor([[1e50, 1e50]], dtype=torch.float64))
    ).all()


@pytest.mark.parametrize("act", _ALL_ACTIVATIONS, ids=_CASE_IDS)
def test_activation_call_matches_unquantized_ffn_and_prepare_input(act: Activation) -> None:
    torch.manual_seed(9061)
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16) * 2.0
    gu_out = 24 if act.is_gated else 12
    gu_w = torch.randn(gu_out, 16, dtype=torch.bfloat16) * 0.5
    dn_w = torch.randn(16, 12, dtype=torch.bfloat16) * 0.2
    mid = F.linear(x, gu_w)
    activated = act(mid)

    # Confirm bounds/softcaps actively alter outputs vs plain baselines.
    plain_map = {
        "swiglu": Activation.swiglu(),
        "gelu": Activation.gelu(),
        "gelu_tanh": Activation.gelu_tanh(),
        "relu2": Activation.relu2(),
    }
    plain = plain_map[act.name]
    if act != plain:
        assert (activated.float() - plain(mid).float()).abs().max().item() > 0.1

    torch.testing.assert_close(
        F.linear(activated, dn_w),
        ffn(x, gu_w, dn_w, activation=act),
        rtol=0.0,
        atol=0.0,
    )
    prepared = prepare_input(mid, dn_w, activation=act)
    torch.testing.assert_close(activated, prepared.data, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("act", "oracle"),
    [
        (Activation.swiglu(), _oracle_swiglu()),
        (Activation.gelu(), _oracle_gelu()),
        (Activation.gelu_tanh(), _oracle_gelu_tanh()),
        (Activation.relu2(), _oracle_relu2()),
    ],
    ids=["swiglu", "gelu", "gelu_tanh", "relu2"],
)
def test_activation_call_shapes_views_empty_meta_and_fake(
    act: Activation,
    oracle: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    torch.manual_seed(9062)
    for shape in ((8,), (3, 8), (2, 3, 8), (0, 8), (2, 0), (0, 0)):
        x = torch.randn(shape, dtype=torch.float32)
        out = act(x)
        expected_last = shape[-1] // 2 if act.is_gated else shape[-1]
        assert out.shape == (*shape[:-1], expected_last)
        torch.testing.assert_close(out, oracle(x), rtol=1e-6, atol=1e-6)

    # Non-contiguous strided slice and true negated view (is_neg() == True).
    base = torch.randn(4, 16, dtype=torch.bfloat16)
    neg_view = torch._neg_view(base)
    assert neg_view.is_neg()
    for view in (base[:, ::2], neg_view):
        torch.testing.assert_close(act(view), oracle(view), rtol=0.0, atol=0.0)

    # Unary activations also accept 0-D scalars.
    if not act.is_gated:
        scalar = torch.tensor(1.75, dtype=torch.bfloat16)
        torch.testing.assert_close(act(scalar), oracle(scalar), rtol=0.0, atol=0.0)

    # Meta device and FakeTensorMode.
    meta_x = torch.empty((2, 6), device="meta", dtype=torch.bfloat16)
    meta_out = act(meta_x)
    assert meta_out.device.type == "meta"
    assert meta_out.dtype is torch.bfloat16
    assert meta_out.shape == ((2, 3) if act.is_gated else (2, 6))

    with FakeTensorMode():
        fake_x = torch.empty((2, 6), dtype=torch.float16)
        fake_out = act(fake_x)
        assert fake_out.dtype is torch.float16
        assert fake_out.shape == ((2, 3) if act.is_gated else (2, 6))


@pytest.mark.parametrize(
    "act",
    [
        Activation.swiglu(gate_bound=2.0, up_bound=1.5, gate_alpha=1.702, up_bias=1.0),
        Activation.gelu(input_softcap=4.0),
        Activation.gelu_tanh(input_softcap=4.0),
        Activation.relu2(input_softcap=4.0),
    ],
    ids=repr,
)
def test_activation_call_disables_autocast_and_supports_inference_mode(act: Activation) -> None:
    torch.manual_seed(9063)
    x = torch.randn(4, 16, dtype=torch.float32) * 5.0
    expected = act(x)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        under_autocast = act(x)
    assert under_autocast.dtype is torch.float32
    torch.testing.assert_close(under_autocast, expected, rtol=0.0, atol=0.0)

    with torch.inference_mode():
        inferred = act(x.clone())
    assert inferred.dtype is torch.float32
    torch.testing.assert_close(inferred, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("act", "oracle"),
    [
        (Activation.swiglu(), _oracle_swiglu()),
        (
            Activation.swiglu(
                up_first=True, gate_bound=2.0, up_bound=1.5, gate_alpha=1.702, up_bias=1.0
            ),
            _oracle_swiglu(
                up_first=True, gate_bound=2.0, up_bound=1.5, gate_alpha=1.702, up_bias=1.0
            ),
        ),
        (Activation.gelu(input_softcap=4.0), _oracle_gelu(input_softcap=4.0)),
        (Activation.gelu_tanh(input_softcap=4.0), _oracle_gelu_tanh(input_softcap=4.0)),
        (Activation.relu2(input_softcap=4.0), _oracle_relu2(input_softcap=4.0)),
    ],
    ids=["swiglu", "swiglu_clamped_affine", "gelu_softcap", "gelu_tanh_softcap", "relu2_softcap"],
)
def test_activation_call_reverse_forward_and_gradcheck(
    act: Activation,
    oracle: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    torch.manual_seed(9064)
    # Include values well beyond bounds (2.0 / 1.5) and softcap (4.0) while avoiding kinks.
    base = torch.randn(3, 12, dtype=torch.float32) * 5.0

    x_act = base.clone().requires_grad_(True)
    x_ref = base.clone().requires_grad_(True)
    act(x_act).square().sum().backward()
    oracle(x_ref).square().sum().backward()
    assert x_act.grad is not None
    assert x_ref.grad is not None
    torch.testing.assert_close(x_act.grad, x_ref.grad, rtol=1e-6, atol=1e-6)

    tangent = torch.randn_like(base)
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(base, tangent)
        _, jvp_act = forward_ad.unpack_dual(act(dual))
        _, jvp_ref = forward_ad.unpack_dual(oracle(dual))
    assert jvp_act is not None
    assert jvp_ref is not None
    torch.testing.assert_close(jvp_act, jvp_ref, rtol=1e-6, atol=1e-6)

    # True FP64 finite-difference gradcheck (stay away from clamp/relu non-differentiable kinks).
    x64 = torch.tensor(
        [[-3.2, 0.7, 3.1, -0.8, 5.2, -2.6, 0.4, 2.9]], dtype=torch.float64, requires_grad=True
    )
    assert gradcheck(act, (x64,), eps=1e-6, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("act", _ALL_ACTIVATIONS, ids=_CASE_IDS)
def test_activation_call_compiles_fullgraph_dynamic(act: Activation) -> None:
    counter = CompileCounterWithBackend("eager")

    def fn(x: torch.Tensor) -> torch.Tensor:
        return act(x)

    compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
    torch.manual_seed(9065)
    for shape in ((2, 16), (5, 24), (3, 12)):
        x = torch.randn(shape, dtype=torch.bfloat16) * 4.0
        torch.testing.assert_close(compiled(x), act(x), rtol=0.0, atol=0.0)
    assert counter.frame_count == 1


@pytest.mark.parametrize(
    "act",
    [
        Activation.swiglu(gate_bound=2.0, up_bound=1.5, gate_alpha=1.702, up_bias=1.0),
        Activation.gelu(input_softcap=4.0),
        Activation.gelu_tanh(input_softcap=4.0),
        Activation.relu2(input_softcap=4.0),
    ],
    ids=repr,
)
def test_activation_call_compiles_inductor_one_frame(act: Activation) -> None:
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(act, backend=counter, fullgraph=True, dynamic=True)
    torch.manual_seed(9068)
    for shape in ((2, 16), (5, 24), (3, 12)):
        x = torch.randn(shape, dtype=torch.float32) * 4.0
        torch.testing.assert_close(compiled(x), act(x), rtol=1e-5, atol=1e-5)
    assert counter.frame_count == 1


def test_activation_call_dynamic_scalar_construction_compiles_one_frame() -> None:
    counter = CompileCounterWithBackend("eager")

    def swiglu_fn(
        x: torch.Tensor, gate_bound: float, up_bound: float, gate_alpha: float, up_bias: float
    ) -> torch.Tensor:
        return Activation.swiglu(
            gate_bound=gate_bound, up_bound=up_bound, gate_alpha=gate_alpha, up_bias=up_bias
        )(x)

    compiled_swiglu = torch.compile(swiglu_fn, backend=counter, fullgraph=True, dynamic=True)
    torch.manual_seed(9066)
    x = torch.randn(3, 16, dtype=torch.float32) * 5.0
    for params in ((2.0, 1.5, 1.702, 1.0), (4.0, 3.0, 1.25, 0.25), (3.0, 2.5, 2.0, -0.5)):
        torch.testing.assert_close(
            compiled_swiglu(x, *params), swiglu_fn(x, *params), rtol=1e-6, atol=1e-6
        )
    assert counter.frame_count == 1

    for factory in (Activation.gelu, Activation.gelu_tanh, Activation.relu2):
        softcap_counter = CompileCounterWithBackend("eager")

        def unary_fn(
            t: torch.Tensor, softcap: float, _factory: Callable[..., Activation] = factory
        ) -> torch.Tensor:
            return _factory(input_softcap=softcap)(t)

        compiled_unary = torch.compile(
            unary_fn, backend=softcap_counter, fullgraph=True, dynamic=True
        )
        for cap in (4.0, 8.0, 16.0):
            torch.testing.assert_close(
                compiled_unary(x, cap), unary_fn(x, cap), rtol=1e-6, atol=1e-6
            )
        assert softcap_counter.frame_count == 1


def test_activation_call_validation_errors_eager_and_compiled() -> None:
    act_swiglu = Activation.swiglu()
    act_relu2 = Activation.relu2()

    for bad in ([1.0, 2.0], None, 1.5, "abc"):
        with pytest.raises(TypeError, match=r"Activation input must be a torch\.Tensor"):
            act_swiglu(bad)  # type: ignore[arg-type]

    # QuantizedWeight subclasses must fail fast with TypeError at the boundary.
    int8_weight = ConvRotInt8Tensor.from_hp(
        torch.randn(16, 16, dtype=torch.bfloat16), group_size=16
    )
    trellis_weight = make_trellis_2d(16, 16, group_size=16, block_size=16, device="cpu")
    for qw in (int8_weight, trellis_weight):
        for act in (act_swiglu, act_relu2):
            with pytest.raises(TypeError, match=r"unquantized torch\.Tensor"):
                act(qw)

    sparse = torch.ones((2, 2)).to_sparse()
    with pytest.raises(ValueError, match="strided layout"):
        act_relu2(sparse)

    for bad_dtype in (torch.int32, torch.int64, torch.bool, torch.complex64, torch.float8_e4m3fn):
        tensor = torch.empty((2, 4), dtype=bad_dtype)
        with pytest.raises(ValueError, match="float16, bfloat16, float32, or float64"):
            act_relu2(tensor)

    with pytest.raises(ValueError, match="at least 1-D"):
        act_swiglu(torch.tensor(1.0))

    for bad_shape in ((3,), (2, 5)):
        with pytest.raises(ValueError, match="last dimension must be even"):
            act_swiglu(torch.randn(bad_shape))

    compiled = torch.compile(act_swiglu, backend="eager", fullgraph=True, dynamic=True)
    with pytest.raises(_COMPILED_REJECTION_ERRORS):
        compiled(torch.randn(2, 5))

    warm = torch.compile(act_swiglu, backend="eager", fullgraph=True, dynamic=True)
    for width in (4, 8):
        warm(torch.randn(2, width))
    with pytest.raises(_COMPILED_REJECTION_ERRORS):
        warm(torch.randn(2, 7))


def test_activation_gelu_exact_differs_from_gelu_tanh() -> None:
    x = torch.tensor([-2.0, -1.5, 1.5, 2.0], dtype=torch.float32)
    exact = Activation.gelu()(x)
    approx = Activation.gelu_tanh()(x)
    torch.testing.assert_close(exact, F.gelu(x, approximate="none"), rtol=1e-6, atol=1e-6)
    assert float((exact - approx).abs().max().item()) > 1e-4


@pytest.mark.gpu
@pytest.mark.skipif(not _MOE_GPU_AVAILABLE, reason="requires NVIDIA SM80+ or AMD RDNA4 GPU")
@pytest.mark.parametrize(
    "act",
    [
        Activation.swiglu(),
        Activation.swiglu(
            up_first=True, gate_bound=2.0, up_bound=1.5, gate_alpha=1.702, up_bias=1.0
        ),
        Activation.relu2(input_softcap=4.0),
        Activation.gelu(),
        Activation.gelu(input_softcap=4.0),
        Activation.gelu_tanh(input_softcap=4.0),
    ],
    ids=repr,
)
def test_activation_call_gpu_matches_unquantized_moe_ffn(act: Activation) -> None:
    torch.manual_seed(9067)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    rows, num_experts, top_k, hidden, inter = 64, 8, 2, 64, 32
    gu_out = 2 * inter if act.is_gated else inter
    x = torch.randn(rows, hidden, device=device, dtype=dtype) * 2.0
    gu_w = torch.randn(num_experts, gu_out, hidden, device=device, dtype=dtype) * 0.2
    dn_w = torch.randn(num_experts, hidden, inter, device=device, dtype=dtype) * 0.05
    logits = torch.randn(rows, num_experts, device=device, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(logits, top_k, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1)

    fused = moe_ffn(x, gu_w, dn_w, topk_ids.to(torch.int32), topk_weights, activation=act)

    # Confirm bounds/softcap are actively exercised against Triton moe_activate_kernel.
    plain_map = {
        "swiglu": Activation.swiglu(),
        "gelu": Activation.gelu(),
        "gelu_tanh": Activation.gelu_tanh(),
        "relu2": Activation.relu2(),
    }
    plain = plain_map[act.name]
    if act != plain:
        plain_fused = moe_ffn(
            x, gu_w, dn_w, topk_ids.to(torch.int32), topk_weights, activation=plain
        )
        assert (fused.float() - plain_fused.float()).abs().max().item() > 0.1

    # Emulate piper-engine's per-expert unfused calibration path using act(mid).
    out = torch.zeros((rows, hidden), device=device, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=dtype):
        for slot in range(num_experts):
            hits = torch.nonzero(topk_ids == slot, as_tuple=False)
            if hits.shape[0] == 0:
                continue
            hit_rows, hit_ks = hits[:, 0], hits[:, 1]
            mid = F.linear(x.index_select(0, hit_rows), gu_w[slot])
            activated = act(mid)
            assert activated.dtype is dtype
            expert_out = F.linear(activated, dn_w[slot])
            out.index_add_(0, hit_rows, expert_out.float() * topk_weights[hit_rows, hit_ks, None])
    torch.testing.assert_close(out.to(dtype), fused, rtol=3e-2, atol=3e-2)
