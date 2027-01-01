"""Contract and parity tests for ``piper_kernels.attention.projected_attention``."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import pytest
import torch
from _accelerators import mock_cuda_target, sparse_piper_native_available
from _oracles import make_rope
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._dynamo.utils import counters
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn import functional
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.attention import SparsePiperConfig, projected_attention
from piper_kernels.attention._projected.reference import run_general_projected_attention
from piper_kernels.attention._projected.validation import (
    SparseSpec,
    WeightsSpec,
    validate_projected_attention,
)
from piper_kernels.ops import Norm, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor, QuantizedWeight
from piper_kernels.weights.trellis import TrellisLayout

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")


class _CapturePiperOps(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        name = str(func)
        if name.startswith("piper_kernels."):
            self.ops.append(name)
        return func(*args, **(kwargs or {}))


def _cpu_sdpa_oracle(  # noqa: PLR0913
    x: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    o_w: torch.Tensor,
    *,
    head_dim: int,
    kv_input: torch.Tensor | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    v_bias: torch.Tensor | None = None,
    o_bias: torch.Tensor | None = None,
    q_norm: Norm | None = None,
    k_norm: Norm | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    kv_cos: torch.Tensor | None = None,
    kv_sin: torch.Tensor | None = None,
    scale: float | None = None,
    is_causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
    residual: torch.Tensor | None = None,
    residual_gate: torch.Tensor | None = None,
    residual_gate_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent FP32 PyTorch oracle for cross-checking ``reference.py`` on CPU."""

    def _xform(
        t: torch.Tensor,
        spec: Norm | None,
        c: torch.Tensor | None,
        s: torch.Tensor | None,
    ) -> torch.Tensor:
        out = t.float()
        if spec is not None:
            nw = None if spec._weight is None else spec._weight.float() + spec._weight_offset_value
            if spec.name == "layer":
                nb = None if spec._bias is None else spec._bias.float()
                out = functional.layer_norm(out, (head_dim,), nw, nb, spec._eps_value)
            else:
                out = functional.rms_norm(out, (head_dim,), nw, spec._eps_value)
        if c is not None:
            assert s is not None
            rd = c.shape[1]
            rot = out[..., :rd]
            a, b_half = rot.chunk(2, dim=-1)
            applied = (
                rot * c.float()[None, :, None, :]
                + torch.cat((-b_half, a), dim=-1) * s.float()[None, :, None, :]
            )
            out = applied if rd == head_dim else torch.cat((applied, out[..., rd:]), dim=-1)
        return out

    kv_src = x if kv_input is None else kv_input
    k_cos = (cos if kv_cos is None else kv_cos) if kv_input is None else kv_cos
    k_sin = (sin if kv_sin is None else kv_sin) if kv_input is None else kv_sin
    b, sq, _ = x.shape
    sk, qh, kvh = kv_src.shape[1], q_w.shape[0] // head_dim, k_w.shape[0] // head_dim

    def _fl(src: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        return functional.linear(src.float(), w.float(), None if bias is None else bias.float())

    q = _xform(_fl(x, q_w, q_bias).view(b, sq, qh, head_dim), q_norm, cos, sin)
    k = _xform(_fl(kv_src, k_w, k_bias).view(b, sk, kvh, head_dim), k_norm, k_cos, k_sin)
    v = _fl(kv_src, v_w, v_bias).view(b, sk, kvh, head_dim)
    if qh != kvh:
        k, v = k.repeat_interleave(qh // kvh, dim=2), v.repeat_interleave(qh // kvh, dim=2)
    scores = torch.einsum("bshd,bthd->bhst", q, k) * (head_dim**-0.5 if scale is None else scale)
    if is_causal or window_left is not None or window_right is not None:
        qp, kp = (
            torch.arange(sq, device=x.device)[:, None],
            torch.arange(sk, device=x.device)[None, :],
        )
        eff_r = 0 if is_causal else window_right
        mask = torch.ones((sq, sk), dtype=torch.bool, device=x.device)
        if window_left is not None:
            mask &= kp >= qp - window_left
        if eff_r is not None:
            mask &= kp <= qp + eff_r
        scores = scores.masked_fill(~mask[None, None], -math.inf)
    attended = torch.einsum("bhst,bthd->bshd", scores.softmax(dim=-1), v).reshape(
        b, sq, qh * head_dim
    )
    out = _fl(attended, o_w, o_bias)
    if residual is not None:
        if residual_gate is None:
            out = residual.float() + out
        elif residual_gate_indices is not None:
            out = residual.float() + out * residual_gate.float()[
                residual_gate_indices.long()
            ].view_as(out)
        else:
            out = residual.float() + out * residual_gate.float()
    return out.to(dtype=x.dtype)


def _make_dense_weights(
    in_features: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    out_features: int,
    *,
    kv_in_features: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
    with_bias: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    kv_in = in_features if kv_in_features is None else kv_in_features
    scale = 0.25 / math.sqrt(in_features)
    qw = (torch.randn(q_heads * head_dim, in_features, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    kw = (torch.randn(kv_heads * head_dim, kv_in, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    vw = (torch.randn(kv_heads * head_dim, kv_in, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    ow = (torch.randn(out_features, q_heads * head_dim, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    if not with_bias:
        return qw, kw, vw, ow, None, None, None, None
    qb = (torch.randn(q_heads * head_dim, generator=gen) * 0.05).to(device=device, dtype=dtype)
    kb = (torch.randn(kv_heads * head_dim, generator=gen) * 0.05).to(device=device, dtype=dtype)
    vb = (torch.randn(kv_heads * head_dim, generator=gen) * 0.05).to(device=device, dtype=dtype)
    ob = (torch.randn(out_features, generator=gen) * 0.05).to(device=device, dtype=dtype)
    return qw, kw, vw, ow, qb, kb, vb, ob


def _quantize_int8(weight: torch.Tensor, *, group_size: int = 64) -> ConvRotInt8Tensor:
    return ConvRotInt8Tensor.from_hp(weight, group_size=group_size)


def _quantize_trellis(
    weight: torch.Tensor,
    *,
    block_size: int = 64,
    group_size: int = 64,
    code_bits: float = 4.0,
    seed: int = 0,
) -> tuple[ConvRotTrellisTensor, torch.Tensor]:
    """Return ``(trellis_weight, dense_reference)`` on both NVIDIA CUDA and AMD ROCm."""
    if torch.version.hip is None:
        return (
            ConvRotTrellisTensor.from_hp(
                weight, block_size=block_size, group_size=group_size, code_bits=code_bits
            ),
            weight,
        )
    out_features, in_features = weight.shape
    blocks_per_row = in_features // block_size
    bpb = TrellisLayout.from_code_bits(block_size, code_bits).bytes_per_block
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
    trellis = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=weight.dtype,
    )
    return trellis, trellis.dequantize()


@dataclass(frozen=True, slots=True)
class _AttnFixture:
    qw: torch.Tensor
    kw: torch.Tensor
    vw: torch.Tensor
    ow: torch.Tensor
    qw_hp: torch.Tensor
    kw_hp: torch.Tensor
    vw_hp: torch.Tensor
    ow_hp: torch.Tensor
    qb: torch.Tensor | None
    kb: torch.Tensor | None
    vb: torch.Tensor | None
    ob: torch.Tensor | None
    qn: torch.Tensor | None
    kn: torch.Tensor | None
    head_dim: int

    def call(self, x: Any, *, dense: bool = False, **kwargs: Any) -> torch.Tensor:
        ws = (
            (self.qw_hp, self.kw_hp, self.vw_hp, self.ow_hp)
            if dense
            else (
                self.qw,
                self.kw,
                self.vw,
                self.ow,
            )
        )
        kw: dict[str, Any] = {
            "head_dim": self.head_dim,
            "q_bias": self.qb,
            "k_bias": self.kb,
            "v_bias": self.vb,
            "o_bias": self.ob,
        }
        if "q_norm" not in kwargs and self.qn is not None:
            kw["q_norm"] = Norm.rms(self.qn, eps=1e-5)
        if "k_norm" not in kwargs and self.kn is not None:
            kw["k_norm"] = Norm.rms(self.kn, eps=1e-5)
        kw.update(kwargs)
        return projected_attention(x, *ws, **kw)

    def sdpa_ref(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        def _f(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.float()

        def _fnorm(spec: Norm | None, fallback: torch.Tensor | None) -> Norm | None:
            if spec is not None:
                w = _f(spec._weight)
                b = _f(spec._bias)
                return (
                    Norm.layer(w, b, eps=spec._eps_opt, weight_offset=spec._weight_offset_opt)
                    if spec.name == "layer"
                    else Norm.rms(w, eps=spec._eps_opt, weight_offset=spec._weight_offset_opt)
                )
            return None if fallback is None else Norm.rms(_f(fallback), eps=1e-5)

        kw = {
            k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
            for k, v in kwargs.items()
        }
        q_norm_arg = _fnorm(kw.pop("q_norm", None), None if "q_norm" in kwargs else self.qn)
        k_norm_arg = _fnorm(kw.pop("k_norm", None), None if "k_norm" in kwargs else self.kn)
        out = projected_attention(
            x.float(),
            self.qw_hp.float(),
            self.kw_hp.float(),
            self.vw_hp.float(),
            self.ow_hp.float(),
            head_dim=self.head_dim,
            q_bias=_f(self.qb),
            k_bias=_f(self.kb),
            v_bias=_f(self.vb),
            o_bias=_f(self.ob),
            q_norm=q_norm_arg,
            k_norm=k_norm_arg,
            attention="sdpa",
            **kw,
        )
        return out.to(dtype=x.dtype)

    def general_ref(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Invoke canonical ``reference.run_general_projected_attention`` on this fixture."""
        plan = validate_projected_attention(
            x,
            WeightsSpec(self.qw, self.kw, self.vw, self.ow, self.qb, self.kb, self.vb, self.ob),
            SparseSpec(
                config=kwargs.get("sparse"),
                key_blocks=kwargs.get("sparse_key_blocks"),
                query_blocks=None,
                block_lengths=kwargs.get("block_lengths"),
                force_block_indices=None,
                force_block_counts=None,
                coarse_gate=None,
                coarse_gate_weight=kwargs.get("coarse_gate_weight"),
                coarse_gate_bias=kwargs.get("coarse_gate_bias"),
                coarse_scale=kwargs.get("coarse_scale"),
                coarse_key_blocks=None,
            ),
            head_dim=self.head_dim,
            kv_input=None,
            q_norm=None if self.qn is None else Norm.rms(self.qn, eps=1e-5),
            k_norm=None if self.kn is None else Norm.rms(self.kn, eps=1e-5),
            cos=kwargs.get("cos"),
            sin=kwargs.get("sin"),
            kv_cos=None,
            kv_sin=None,
            scale=None,
            attention="piper",
            is_causal=False,
            window_left=None,
            window_right=None,
            residual=kwargs.get("residual"),
            residual_gate=kwargs.get("residual_gate"),
            residual_gate_indices=kwargs.get("residual_gate_indices"),
            python_indexing=True,
            out=None,
            workspace_bytes=None,
            sinks=None,
            attn_gate=None,
        )
        return run_general_projected_attention(x, plan)


def _make_fixture(  # noqa: PLR0913
    in_features: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    out_features: int | None = None,
    *,
    kind: Literal["dense", "int8", "trellis"] = "int8",
    kv_in_features: int | None = None,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 0,
    with_bias: bool = True,
    with_norm: bool = True,
) -> _AttnFixture:
    out_dim = in_features if out_features is None else out_features
    qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob = _make_dense_weights(
        in_features,
        q_heads,
        kv_heads,
        head_dim,
        out_dim,
        kv_in_features=kv_in_features,
        device=device,
        dtype=dtype,
        seed=seed,
        with_bias=with_bias,
    )
    if kind == "int8":
        qw, kw, vw, ow = (_quantize_int8(w) for w in (qw_hp, kw_hp, vw_hp, ow_hp))
    elif kind == "trellis":
        (qw, qw_hp), (kw, kw_hp), (vw, vw_hp), (ow, ow_hp) = (
            _quantize_trellis(w, group_size=64, code_bits=4.0, seed=seed + 10 + i)
            for i, w in enumerate((qw_hp, kw_hp, vw_hp, ow_hp))
        )
    else:
        qw, kw, vw, ow = qw_hp, kw_hp, vw_hp, ow_hp
    qn = torch.randn(head_dim, device=device, dtype=dtype) * 0.1 + 1.0 if with_norm else None
    kn = torch.randn(head_dim, device=device, dtype=dtype) * 0.1 + 1.0 if with_norm else None
    return _AttnFixture(
        qw, kw, vw, ow, qw_hp, kw_hp, vw_hp, ow_hp, qb, kb, vb, ob, qn, kn, head_dim
    )


def _make_force_blocks(
    query_blocks: int, sparse_key_blocks: int, *, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    cap = min(2, sparse_key_blocks)
    ids = torch.zeros((query_blocks, cap), dtype=torch.int32, device=device)
    counts = torch.ones((query_blocks,), dtype=torch.int32, device=device)
    for qb in range(query_blocks):
        ids[qb, 0] = qb % sparse_key_blocks
    return ids, counts


def _assert_close_cos(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    cos_min: float | None = None,
    rtol: float | None = 8e-2,
    atol: float | None = 8e-2,
) -> None:
    if cos_min is not None:
        sim = functional.cosine_similarity(
            actual.float().flatten(), expected.float().flatten(), dim=0
        )
        assert sim.item() > cos_min
    if rtol is not None or atol is not None:
        assert rtol is not None
        assert atol is not None
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _assert_block_parity(
    actual: torch.Tensor,
    expected: torch.Tensor,
    block_lengths: torch.Tensor,
    *,
    cos_min: float | None = 0.99,
    rtol: float = 1e-1,
    atol: float = 1e-1,
) -> None:
    for blk, valid in enumerate(block_lengths.tolist()):
        sl = slice(blk * 64, blk * 64 + valid)
        _assert_close_cos(actual[:, sl], expected[:, sl], cos_min=cos_min, rtol=rtol, atol=atol)


def _assert_dynamic_compile(
    fn: Callable[..., torch.Tensor],
    eager_fn: Callable[..., torch.Tensor],
    backend_name: str,
    calls: Sequence[tuple[tuple[Any, ...], tuple[Any, ...]]],
    *,
    rtol: float = 1e-2,
    atol: float = 1e-2,
    ptr_arg_idx: int | None = None,
    check_no_recompile: bool = True,
    reset: bool = False,
) -> None:
    counter = CompileCounterWithBackend(backend_name)
    if reset:
        torch._dynamo.reset()
    try:
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        warmup_compiles = 0
        with torch.inference_mode():
            for idx, (c_args, e_args) in enumerate(calls):
                expected = eager_fn(*e_args)
                actual = compiled(*c_args)
                if ptr_arg_idx is not None:
                    assert actual.data_ptr() == c_args[ptr_arg_idx].data_ptr()
                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
                if idx == 0:
                    warmup_compiles = counter.frame_count
        if check_no_recompile:
            assert warmup_compiles >= 1
            assert counter.frame_count == warmup_compiles
    finally:
        if reset:
            torch._dynamo.reset()


# ---------------------------------------------------------------------------
# CPU Dense, Autograd, Residual, Meta & Validation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "head_dim", "is_causal", "rotary_fraction", "norm_mode"),
    [
        (4, 4, 32, False, 0.0, "none"),
        (4, 4, 32, True, 0.5, "weightless"),
        (4, 4, 32, False, 1.0, "affine"),
        (4, 2, 32, True, 0.0, "affine"),
        (4, 2, 32, False, 0.5, "none"),
        (4, 2, 32, True, 1.0, "weightless"),
        (4, 4, 64, False, 0.0, "weightless"),
        (4, 4, 64, True, 0.5, "affine"),
        (4, 4, 64, True, 1.0, "none"),
        (4, 2, 64, False, 0.0, "affine"),
        (4, 2, 64, True, 0.5, "weightless"),
        (4, 2, 64, False, 1.0, "none"),
    ],
)
def test_dense_self_attention_cpu_parity(
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    is_causal: bool,
    rotary_fraction: float,
    norm_mode: str,
) -> None:
    batch, seq, dim = 2, 11, 64
    torch.manual_seed(17)
    x = torch.randn(batch, seq, dim, dtype=torch.float32)
    qw, kw, vw, ow, qb, kb, vb, ob = _make_dense_weights(
        dim, q_heads, kv_heads, head_dim, dim, with_bias=True, seed=19
    )
    if norm_mode == "affine":
        q_norm: Norm | None = Norm.rms(torch.randn(head_dim) * 0.2 + 1.0, eps=1e-5)
        k_norm: Norm | None = Norm.rms(torch.randn(head_dim) * 0.2 + 1.0, eps=1e-5)
    elif norm_mode == "weightless":
        q_norm = k_norm = Norm.rms(eps=1e-5)
    else:
        q_norm = k_norm = None
    cos, sin = (
        (None, None) if rotary_fraction == 0.0 else make_rope(seq, int(head_dim * rotary_fraction))
    )
    common: dict[str, Any] = {
        "head_dim": head_dim,
        "q_bias": qb,
        "k_bias": kb,
        "v_bias": vb,
        "o_bias": ob,
        "q_norm": q_norm,
        "k_norm": k_norm,
        "cos": cos,
        "sin": sin,
        "is_causal": is_causal,
    }
    actual = projected_attention(x, qw, kw, vw, ow, attention="sdpa", **common)
    expected = _cpu_sdpa_oracle(x, qw, kw, vw, ow, **common)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_dense_cross_attention_and_sliding_window_cpu() -> None:
    torch.manual_seed(3)
    x, kv = torch.randn(2, 9, 48), torch.randn(2, 13, 32)
    qw, kw, vw, ow, qb, kb, vb, ob = _make_dense_weights(
        48, 4, 2, 16, 40, kv_in_features=32, with_bias=True, seed=5
    )
    cos, sin = make_rope(9, 16)
    kv_cos, kv_sin = make_rope(13, 16)
    common: dict[str, Any] = {
        "head_dim": 16,
        "kv_input": kv,
        "q_bias": qb,
        "k_bias": kb,
        "v_bias": vb,
        "o_bias": ob,
        "q_norm": Norm.rms(eps=1e-5),
        "k_norm": Norm.rms(eps=1e-5),
        "cos": cos,
        "sin": sin,
        "kv_cos": kv_cos,
        "kv_sin": kv_sin,
        "window_left": 3,
        "window_right": 2,
        "scale": 0.35,
    }
    actual = projected_attention(x, qw, kw, vw, ow, attention="sdpa", **common)
    expected = _cpu_sdpa_oracle(x, qw, kw, vw, ow, **common)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("gate_kind", "out_mode"),
    [
        ("none", "alloc"),
        ("none", "inplace_residual"),
        ("none", "distinct_out"),
        ("none", "alias_input"),
        ("1d", "inplace_residual"),
        ("b1h", "distinct_out"),
        ("bsh", "alloc"),
        ("indexed_py", "inplace_residual"),
        ("indexed_raw", "alias_input"),
    ],
)
def test_dense_residual_and_out_contracts_cpu(gate_kind: str, out_mode: str) -> None:
    torch.manual_seed(29)
    b, s, h = 2, 7, 32
    x = torch.randn(b, s, h)
    qw, kw, vw, ow, qb, kb, vb, ob = _make_dense_weights(h, 4, 4, 8, h, with_bias=True, seed=31)
    cos, sin = make_rope(s, 8)
    residual = x.clone() if out_mode == "alias_input" else torch.randn(b, s, h)
    gate: torch.Tensor | None = None
    gate_indices: torch.Tensor | None = None
    py_idx = True
    if gate_kind == "1d":
        gate = torch.randn(h)
    elif gate_kind == "b1h":
        gate = torch.randn(b, 1, h)
    elif gate_kind == "bsh":
        gate = torch.randn(b, s, h)
    elif gate_kind == "indexed_py":
        gate = torch.randn(3, h)
        gate_indices = torch.tensor(
            [-1 if i % 3 == 0 else i % 3 for i in range(b * s)], dtype=torch.int32
        )
    elif gate_kind == "indexed_raw":
        gate = torch.randn(3, h)
        gate_indices = torch.tensor([i % 3 for i in range(b * s)], dtype=torch.int32)
        py_idx = False

    common: dict[str, Any] = {
        "head_dim": 8,
        "q_bias": qb,
        "k_bias": kb,
        "v_bias": vb,
        "o_bias": ob,
        "q_norm": Norm.rms(eps=1e-5),
        "k_norm": Norm.rms(eps=1e-5),
        "cos": cos,
        "sin": sin,
        "residual_gate": gate,
        "residual_gate_indices": gate_indices,
    }
    expected = _cpu_sdpa_oracle(x.clone(), qw, kw, vw, ow, residual=residual.clone(), **common)
    if out_mode == "alloc":
        res_arg, out_arg = residual.clone(), None
    elif out_mode == "inplace_residual":
        res_arg = out_arg = residual.clone()
    elif out_mode == "distinct_out":
        res_arg, out_arg = residual.clone(), torch.empty_like(residual)
    else:
        res_arg = out_arg = x
    ptr_before = None if out_arg is None else out_arg.data_ptr()
    actual = projected_attention(
        x,
        qw,
        kw,
        vw,
        ow,
        attention="sdpa",
        residual=res_arg,
        python_indexing=py_idx,
        out=out_arg,
        **common,
    )
    if out_arg is not None:
        assert actual is out_arg
        assert actual.data_ptr() == ptr_before
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_dense_autograd_cpu() -> None:
    torch.manual_seed(41)
    b, s, h = 2, 6, 32
    x = torch.randn(b, s, h, requires_grad=True)
    qw, kw, vw, ow, qb, kb, vb, ob = _make_dense_weights(h, 4, 2, 8, h, with_bias=True, seed=43)
    qn = (torch.randn(8) * 0.1 + 1.0).requires_grad_(True)
    kn = (torch.randn(8) * 0.1 + 1.0).requires_grad_(True)
    kb_ln = (torch.randn(8) * 0.1).requires_grad_(True)
    res = torch.randn(b, s, h, requires_grad=True)
    gate = torch.randn(b, 1, h, requires_grad=True)
    leaves = [
        t for t in (x, qw, kw, vw, ow, qb, kb, vb, ob, qn, kn, kb_ln, res, gate) if t is not None
    ]
    for t in leaves:
        t.requires_grad_(True)
    cos, sin = make_rope(s, 8)
    grad_out = torch.randn(b, s, h)
    common: dict[str, Any] = {
        "head_dim": 8,
        "q_bias": qb,
        "k_bias": kb,
        "v_bias": vb,
        "o_bias": ob,
        "q_norm": Norm.rms(qn, eps=1e-5),
        "k_norm": Norm.layer(kn, kb_ln, eps=1e-5),
        "cos": cos,
        "sin": sin,
        "is_causal": True,
        "residual": res,
        "residual_gate": gate,
    }
    projected_attention(x, qw, kw, vw, ow, attention="sdpa", **common).backward(grad_out)
    grads_actual = [t.grad.clone() for t in leaves if t.grad is not None]
    for t in leaves:
        t.grad = None
    _cpu_sdpa_oracle(x, qw, kw, vw, ow, **common).backward(grad_out)
    grads_ref = [t.grad.clone() for t in leaves if t.grad is not None]
    assert len(grads_actual) == len(leaves)
    for ga, gr in zip(grads_actual, grads_ref, strict=True):
        torch.testing.assert_close(ga, gr, rtol=1e-4, atol=1e-4)


def test_dense_prepared_input_and_fp32_bias_cpu() -> None:
    torch.manual_seed(53)
    x = torch.randn(2, 8, 32, dtype=torch.bfloat16)
    qw, kw, vw, ow, _, _, _, _ = _make_dense_weights(32, 4, 4, 8, 32, dtype=torch.bfloat16, seed=55)
    o_bias_f32 = torch.randn(32, dtype=torch.float32) * 0.05
    cos, sin = make_rope(8, 8)
    opts: dict[str, Any] = {
        "head_dim": 8,
        "o_bias": o_bias_f32,
        "q_norm": Norm.rms(eps=1e-5),
        "k_norm": Norm.rms(eps=1e-5),
        "cos": cos,
        "sin": sin,
        "attention": "sdpa",
    }
    torch.testing.assert_close(
        projected_attention(prepare_input(x, qw), qw, kw, vw, ow, **opts),
        projected_attention(x, qw, kw, vw, ow, **opts),
        rtol=1e-2,
        atol=1e-2,
    )


def test_meta_and_eager_compile_cpu() -> None:
    x_m = torch.empty(2, 128, 256, dtype=torch.bfloat16, device="meta")
    qw_m = ConvRotInt8Tensor.from_quantized(
        torch.empty(256, 256, dtype=torch.int8, device="meta"),
        torch.empty(256, 1, dtype=torch.float32, device="meta"),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    dm = torch.empty(256, 256, dtype=torch.bfloat16, device="meta")
    c_m = torch.empty(128, 64, dtype=torch.float32, device="meta")
    s_m = torch.empty(128, 64, dtype=torch.float32, device="meta")

    for out in (
        projected_attention(
            x_m,
            qw_m,
            qw_m,
            qw_m,
            qw_m,
            head_dim=64,
            q_norm=Norm.rms(eps=1e-5),
            k_norm=Norm.rms(eps=1e-5),
            cos=c_m,
            sin=s_m,
        ),
        projected_attention(
            x_m,
            dm,
            dm,
            dm,
            dm,
            head_dim=64,
            q_norm=Norm.rms(eps=1e-5),
            k_norm=Norm.rms(eps=1e-5),
            cos=c_m,
            sin=s_m,
            attention="piper",
        ),
        projected_attention(x_m, dm, dm, dm, dm, head_dim=32, attention="sdpa"),
    ):
        assert out.shape == (2, 128, 256)
        assert out.device.type == "meta"
        assert out.dtype is torch.bfloat16

    with FakeTensorMode():
        xf_c = torch.empty(2, 64, 256, dtype=torch.bfloat16, device="cuda")
        wf_c = torch.empty(256, 256, dtype=torch.bfloat16, device="cuda")
        out_fc = projected_attention(xf_c, wf_c, wf_c, wf_c, wf_c, head_dim=64, attention="piper")
        assert out_fc.shape == (2, 64, 256)
        assert out_fc.device.type == "cuda"
        xf_cpu = torch.empty(2, 64, 256, dtype=torch.bfloat16, device="cpu")
        wf_cpu = torch.empty(256, 256, dtype=torch.bfloat16, device="cpu")
        with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
            projected_attention(
                xf_cpu, wf_cpu, wf_cpu, wf_cpu, wf_cpu, head_dim=64, attention="piper"
            )

    qw, kw, vw, ow, _, _, _, _ = _make_dense_weights(32, 4, 2, 8, 32, seed=61)

    @torch.compile(backend="eager", fullgraph=True, dynamic=True)
    def fn(inp: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return projected_attention(
            inp,
            qw,
            kw,
            vw,
            ow,
            head_dim=8,
            q_norm=Norm.rms(eps=1e-5),
            k_norm=Norm.rms(eps=1e-5),
            cos=c,
            sin=s,
            attention="sdpa",
        )

    for seq in (6, 10):
        inp = torch.randn(2, seq, 32)
        c, s = make_rope(seq, 8)
        torch.testing.assert_close(
            fn(inp, c, s),
            projected_attention(
                inp,
                qw,
                kw,
                vw,
                ow,
                head_dim=8,
                q_norm=Norm.rms(eps=1e-5),
                k_norm=Norm.rms(eps=1e-5),
                cos=c,
                sin=s,
                attention="sdpa",
            ),
        )


def test_validation_errors_and_backend_contracts_cpu() -> None:
    x = torch.randn(2, 8, 32)
    qw, kw, vw, ow, _, _, _, _ = _make_dense_weights(32, 4, 2, 8, 32, seed=71)
    cos, sin = make_rope(8, 8)
    sparse = SparsePiperConfig([0.5] * 4)
    x_sp = torch.randn(1, 64, 128)
    qw_sp, kw_sp, vw_sp, ow_sp, _, _, _, _ = _make_dense_weights(128, 2, 1, 64, 128, seed=72)
    sparse2 = SparsePiperConfig([0.5] * 2)
    ws = (qw, kw, vw, ow)

    cases: list[tuple[type[Exception], str, tuple[Any, ...], dict[str, Any]]] = [
        (ValueError, "3-D", (x[0], *ws), {"head_dim": 8, "attention": "sdpa"}),
        (ValueError, "head_dim", (x, *ws), {"head_dim": 0, "attention": "sdpa"}),
        (ValueError, "multiples of head_dim", (x, *ws), {"head_dim": 12, "attention": "sdpa"}),
        (
            ValueError,
            "dtype",
            (x, qw.to(torch.bfloat16), kw, vw, ow),
            {"head_dim": 8, "attention": "sdpa"},
        ),
        (ValueError, "cos and sin", (x, *ws), {"head_dim": 8, "cos": cos, "attention": "sdpa"}),
        (
            ValueError,
            "rotary_dim",
            (x, *ws),
            {"head_dim": 8, "cos": cos[:, :3], "sin": sin[:, :3], "attention": "sdpa"},
        ),
        (
            ValueError,
            "SparsePiperConfig",
            (x, *ws),
            {"head_dim": 8, "sparse_key_blocks": 1, "attention": "sdpa"},
        ),
        (
            ValueError,
            "non-causal full-range",
            (x, *ws),
            {"head_dim": 8, "sparse": sparse, "sparse_key_blocks": 1, "is_causal": True},
        ),
        (
            ValueError,
            "self-attention only",
            (x, *ws),
            {"head_dim": 8, "sparse": sparse, "sparse_key_blocks": 1, "kv_input": x},
        ),
        (
            ValueError,
            "coarse_gate must be a strided",
            (x_sp, qw_sp, kw_sp, vw_sp, ow_sp),
            {
                "head_dim": 64,
                "sparse": sparse2,
                "sparse_key_blocks": 1,
                "coarse_gate": torch.zeros(1, 64, 1, 64),
                "coarse_scale": 0.1,
            },
        ),
        (
            ValueError,
            "at most one",
            (x_sp, qw_sp, qw_sp, qw_sp, ow_sp),
            {
                "head_dim": 64,
                "sparse": sparse2,
                "sparse_key_blocks": 1,
                "coarse_gate": torch.zeros(1, 64, 2, 64),
                "coarse_gate_weight": qw_sp,
                "coarse_scale": 0.1,
            },
        ),
        (
            ValueError,
            "residual_gate",
            (x, *ws),
            {"head_dim": 8, "attention": "sdpa", "residual_gate": torch.ones(32)},
        ),
        (
            ValueError,
            "workspace_bytes",
            (x, *ws),
            {"head_dim": 8, "attention": "sdpa", "workspace_bytes": 0},
        ),
        (
            TypeError,
            "workspace_bytes",
            (x, *ws),
            {"head_dim": 8, "attention": "sdpa", "workspace_bytes": True},
        ),
        (TypeError, "attention must be a string", (x, *ws), {"head_dim": 8, "attention": None}),
        (ValueError, "'auto', 'piper', or 'sdpa'", (x, *ws), {"head_dim": 8, "attention": "flash"}),
        (
            ValueError,
            "cannot be combined with attention='sdpa'",
            (x, *ws),
            {"head_dim": 8, "attention": "sdpa", "sparse": sparse, "sparse_key_blocks": 1},
        ),
        (
            TypeError,
            "q_norm must be a Norm or None",
            (x, *ws),
            {"head_dim": 8, "attention": "sdpa", "q_norm": torch.ones(8)},
        ),
        (
            ValueError,
            "does not support gated Norm",
            (x, *ws),
            {"head_dim": 8, "attention": "sdpa", "q_norm": Norm.rms().gated(torch.ones(8))},
        ),
        (
            ValueError,
            "does not support modulated Norm",
            (x, *ws),
            {"head_dim": 8, "attention": "sdpa", "k_norm": Norm.layer().modulated(torch.ones(8))},
        ),
    ]
    for exc_type, pattern, args, kwargs in cases:
        with pytest.raises(exc_type, match=pattern):
            projected_attention(*args, **kwargs)

    # LayerNorm and weight_offset Q/K norms match CPU oracle on the general SDPA path.
    qn_ln = Norm.layer(torch.randn(8) * 0.2 + 1.0, torch.randn(8) * 0.1, eps=1e-5)
    kn_off = Norm.rms(torch.randn(8) * 0.2, eps=1e-5, weight_offset=1.0)
    torch.testing.assert_close(
        projected_attention(
            x, *ws, head_dim=8, q_norm=qn_ln, k_norm=kn_off, cos=cos, sin=sin, attention="sdpa"
        ),
        _cpu_sdpa_oracle(x, *ws, head_dim=8, q_norm=qn_ln, k_norm=kn_off, cos=cos, sin=sin),
        rtol=1e-4,
        atol=1e-4,
    )

    # Explicit attention="piper" rejects FP32, unsupported head_dim, and CPU before mutating out.
    x_fp32, w_fp32 = torch.randn(1, 8, 128), torch.randn(128, 128)
    x_bf32, w_bf32 = (
        torch.randn(1, 8, 64, dtype=torch.bfloat16),
        torch.randn(64, 64, dtype=torch.bfloat16),
    )
    x_bf64, w_bf64 = (
        torch.randn(1, 8, 128, dtype=torch.bfloat16),
        torch.randn(128, 128, dtype=torch.bfloat16),
    )
    out_sentinel = torch.full_like(x_bf64, 5.0)
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        projected_attention(x_fp32, w_fp32, w_fp32, w_fp32, w_fp32, head_dim=64, attention="piper")
    with pytest.raises(ValueError, match="head_dim 64, 128, or 256"):
        projected_attention(x_bf32, w_bf32, w_bf32, w_bf32, w_bf32, head_dim=32, attention="piper")
    with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
        projected_attention(
            x_bf64,
            w_bf64,
            w_bf64,
            w_bf64,
            w_bf64,
            head_dim=64,
            attention="piper",
            out=out_sentinel,
        )
    assert torch.equal(out_sentinel, torch.full_like(x_bf64, 5.0))
    # Default attention="auto" resolves FP32, head_dim=32, and CPU cleanly to SDPA.
    torch.testing.assert_close(
        projected_attention(x_fp32, w_fp32, w_fp32, w_fp32, w_fp32, head_dim=64),
        projected_attention(x_fp32, w_fp32, w_fp32, w_fp32, w_fp32, head_dim=64, attention="sdpa"),
    )
    torch.testing.assert_close(
        projected_attention(x_bf32, w_bf32, w_bf32, w_bf32, w_bf32, head_dim=32),
        projected_attention(x_bf32, w_bf32, w_bf32, w_bf32, w_bf32, head_dim=32, attention="sdpa"),
    )
    torch.testing.assert_close(
        projected_attention(x_bf64, w_bf64, w_bf64, w_bf64, w_bf64, head_dim=64),
        projected_attention(x_bf64, w_bf64, w_bf64, w_bf64, w_bf64, head_dim=64, attention="sdpa"),
    )


def test_validation_quantized_autograd_and_mutation_safety_cpu() -> None:
    x = torch.randn(2, 8, 32)
    qw, kw, vw, ow, _, _, _, _ = _make_dense_weights(32, 4, 2, 8, 32, seed=71)
    x_sp = torch.randn(1, 64, 128)
    qw_sp, kw_sp, vw_sp, ow_sp, _, _, _, _ = _make_dense_weights(128, 2, 1, 64, 128, seed=72)
    sparse2 = SparsePiperConfig([0.5] * 2)

    class _UnsupportedQuantizedWeight(QuantizedWeight):
        def __new__(cls):
            return torch.Tensor._make_wrapper_subclass(
                cls, (32, 32), dtype=torch.float32, requires_grad=False
            )

    with pytest.raises(TypeError, match="_UnsupportedQuantizedWeight"):
        projected_attention(
            x, _UnsupportedQuantizedWeight(), kw, vw, ow, head_dim=8, attention="sdpa"
        )

    int8_x = torch.randn(1, 8, 128, dtype=torch.bfloat16)
    int8_w = ConvRotInt8Tensor.from_quantized(
        torch.zeros(128, 128, dtype=torch.int8),
        torch.ones(128, 1, dtype=torch.float32),
        group_size=64,
        logical_dtype=torch.bfloat16,
    )
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        projected_attention(int8_x, int8_w, int8_w, int8_w, int8_w, head_dim=64, attention="sdpa")
    with pytest.raises(ValueError, match="Quantized projected_attention requires"):
        projected_attention(int8_x, int8_w, int8_w, int8_w, int8_w, head_dim=64)
    with pytest.raises(ValueError, match="NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
        projected_attention(int8_x, int8_w, int8_w, int8_w, int8_w, head_dim=64, attention="piper")

    x_grad, out_buf = x.clone().requires_grad_(True), torch.zeros_like(x)
    with pytest.raises(RuntimeError, match="out="):
        projected_attention(x_grad, qw, kw, vw, ow, head_dim=8, attention="sdpa", out=out_buf)
    assert torch.equal(out_buf, torch.zeros_like(x))
    x_mg = torch.empty(1, 8, 128, dtype=torch.bfloat16, device="meta", requires_grad=True)
    w_m = torch.empty(128, 128, dtype=torch.bfloat16, device="meta")
    with pytest.raises(RuntimeError, match="autograd"):
        projected_attention(x_mg, w_m, w_m, w_m, w_m, head_dim=64, attention="piper")
    assert projected_attention(x_mg, w_m, w_m, w_m, w_m, head_dim=64).shape == (1, 8, 128)
    with pytest.raises(RuntimeError, match="autograd"):
        projected_attention(
            x_sp.clone().requires_grad_(True),
            qw_sp,
            kw_sp,
            vw_sp,
            ow_sp,
            head_dim=64,
            sparse=sparse2,
            sparse_key_blocks=1,
        )

    out_sentinel = torch.full_like(x_sp, 7.0)
    with pytest.raises(ValueError, match="force_block_indices"):
        projected_attention(
            x_sp,
            qw_sp,
            kw_sp,
            vw_sp,
            ow_sp,
            head_dim=64,
            sparse=sparse2,
            sparse_key_blocks=1,
            force_block_indices=torch.zeros(1, 1, dtype=torch.int32),
            out=out_sentinel,
        )
    assert torch.equal(out_sentinel, torch.full_like(x_sp, 7.0))

    with pytest.raises(TypeError):
        projected_attention(x, qw, kw, vw, ow, head_dim=8, attention="sdpa", prepared_input=x)  # type: ignore[call-arg]
    bad_prep = prepare_input(torch.randn(1, 8, 32, dtype=torch.bfloat16), qw.to(torch.bfloat16))
    with pytest.raises(ValueError, match="dtype"):
        projected_attention(bad_prep, qw, kw, vw, ow, head_dim=8, attention="sdpa")
    with pytest.raises(ValueError, match="3-D"):
        projected_attention(
            prepare_input(torch.randn(8, 32), qw), qw, kw, vw, ow, head_dim=8, attention="sdpa"
        )


def test_windowed_dense_fp64_and_fully_masked_autograd_cpu() -> None:
    x64 = torch.full((1, 1, 16), 1e40, dtype=torch.float64)
    zeros, eye = torch.zeros((16, 16), dtype=torch.float64), torch.eye(16, dtype=torch.float64)
    y64 = projected_attention(
        x64,
        zeros,
        zeros,
        eye,
        eye,
        head_dim=8,
        attention="sdpa",
        window_left=0,
        window_right=0,
    )
    assert torch.isfinite(y64).all()
    torch.testing.assert_close(y64, x64, rtol=1e-12, atol=0.0)
    qn64 = Norm.layer(torch.ones(8, dtype=torch.float64), torch.zeros(8, dtype=torch.float64))
    kn64 = Norm.rms(torch.ones(8, dtype=torch.float64), eps=1e-6)
    y64_n = projected_attention(
        x64, eye, eye, eye, eye, head_dim=8, q_norm=qn64, k_norm=kn64, attention="sdpa"
    )
    assert y64_n.dtype is torch.float64
    assert torch.isfinite(y64_n).all()

    torch.manual_seed(89)
    q_in = torch.randn(1, 2, 16, requires_grad=True)
    kv_in = torch.randn(1, 1, 16, requires_grad=True)
    qw, kw, vw, ow, _, _, _, _ = _make_dense_weights(16, 2, 2, 8, 16, seed=91)
    for w in (qw, kw, vw, ow):
        w.requires_grad_(True)
    out = projected_attention(
        q_in,
        qw,
        kw,
        vw,
        ow,
        head_dim=8,
        kv_input=kv_in,
        attention="sdpa",
        window_left=0,
        window_right=0,
    )
    assert torch.equal(out[:, 1, :], torch.zeros_like(out[:, 1, :]))
    out.sum().backward()
    for tensor in (q_in, kv_in, qw, kw, vw, ow):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


# ---------------------------------------------------------------------------
# Live GPU Tests (ConvRot INT8 Dense & Sparse Fast Paths, General & Compile)
# ---------------------------------------------------------------------------


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("head_dim", "q_heads", "kv_heads", "dtype", "is_causal"),
    [
        (64, 4, 4, torch.bfloat16, False),
        (64, 4, 4, torch.float16, True),
        (64, 4, 2, torch.bfloat16, True),
        (64, 4, 2, torch.float16, False),
        (128, 4, 4, torch.bfloat16, False),
        (128, 4, 4, torch.float16, True),
    ],
)
def test_gpu_convrot_int8_dense_fast_path_parity(
    head_dim: int, q_heads: int, kv_heads: int, dtype: torch.dtype, is_causal: bool
) -> None:
    torch.manual_seed(101)
    dim = q_heads * head_dim
    x = torch.randn(2, 256, dim, device="cuda", dtype=dtype) * 0.5
    fix = _make_fixture(dim, q_heads, kv_heads, head_dim, dtype=dtype, seed=103)
    cos, sin = make_rope(256, head_dim, device="cuda", dtype=torch.float32)

    actual = fix.call(x, cos=cos, sin=sin, is_causal=is_causal, workspace_bytes=1)
    expected = fix.sdpa_ref(x, cos=cos, sin=sin, is_causal=is_causal)
    _assert_close_cos(actual, expected, cos_min=0.995, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
def test_gpu_convrot_int8_dense_cross_attn_and_residuals() -> None:
    torch.manual_seed(121)
    b, sq, sk, dim, kv_dim = 2, 256, 192, 512, 256
    x = torch.randn(b, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    kv = torch.randn(b, sk, kv_dim, device="cuda", dtype=torch.bfloat16) * 0.5
    fix = _make_fixture(dim, 4, 2, 128, kv_in_features=kv_dim, seed=123, with_norm=False)
    cos, sin = make_rope(sq, 64, device="cuda")
    kv_cos, kv_sin = make_rope(sk, 64, device="cuda")
    common: dict[str, Any] = {
        "kv_input": kv,
        "q_norm": Norm.rms(eps=1e-5),
        "k_norm": Norm.rms(eps=1e-5),
        "cos": cos,
        "sin": sin,
        "kv_cos": kv_cos,
        "kv_sin": kv_sin,
    }

    # 1) Cross-attn + partial RoPE + weightless QK-Norm + fused indexed residual
    residual = torch.randn(b, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    gate = torch.randn(4, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    gate_idx = torch.arange(b * sq, device="cuda", dtype=torch.int32) % 4
    expected = fix.sdpa_ref(
        x,
        residual=residual.clone(),
        residual_gate=gate,
        residual_gate_indices=gate_idx,
        **common,
    )
    res_buf = residual.clone()
    ptr_before = res_buf.data_ptr()
    actual = fix.call(
        x,
        residual=res_buf,
        residual_gate=gate,
        residual_gate_indices=gate_idx,
        out=res_buf,
        workspace_bytes=1,
        **common,
    )
    assert actual is res_buf
    assert actual.data_ptr() == ptr_before
    torch.testing.assert_close(actual, expected, rtol=8e-2, atol=8e-2)

    # 2) Aliasing safety: residual=x, out=x with broadcast [B, 1, H] gate + PreparedActivation
    norm_w = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0
    prep = prepare_input(x, fix.qw, norm=Norm.rms(norm_w, eps=1e-5))
    b1h_gate = torch.randn(b, 1, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    normed = functional.rms_norm(x.float(), (dim,), norm_w.float(), 1e-5).to(dtype=torch.bfloat16)
    expected_alias = fix.sdpa_ref(normed, residual=x.clone(), residual_gate=b1h_gate, **common)
    alias_buf = x.clone()
    alias_ptr = alias_buf.data_ptr()
    actual_alias = fix.call(
        prep, residual=alias_buf, residual_gate=b1h_gate, out=alias_buf, **common
    )
    assert actual_alias is alias_buf
    assert actual_alias.data_ptr() == alias_ptr
    torch.testing.assert_close(actual_alias, expected_alias, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("is_sparse", [False, True], ids=["dense", "sparse"])
def test_gpu_convrot_int8_dispatches_fused_residual_add(is_sparse: bool) -> None:
    """Verify dense & sparse ``projected_attention`` hit fused residual-add and match reference."""
    torch.manual_seed(241 if is_sparse else 141)
    b, s, dim, head_dim = 1, 256, 512, 128
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    residual = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    gate = torch.randn(2, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    gate_idx = torch.arange(b * s, device="cuda", dtype=torch.int32) % 2
    fix = _make_fixture(dim, 4, 4, head_dim, seed=243 if is_sparse else 143)
    cos, sin = make_rope(s, head_dim, device="cuda")

    sp_kw: dict[str, Any] = {}
    block_lengths: torch.Tensor | None = None
    if is_sparse:
        cgw = _quantize_int8(
            torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * (0.2 / math.sqrt(dim))
        )
        cgb = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.05
        block_lengths = torch.tensor([64, 60, 64, 58], dtype=torch.int32, device="cuda")
        sp_kw = {
            "sparse": SparsePiperConfig([0.5, 0.5, 0.75, 0.75], routing="minmax"),
            "sparse_key_blocks": 4,
            "block_lengths": block_lengths,
            "coarse_gate_weight": cgw,
            "coarse_gate_bias": cgb,
            "coarse_scale": 0.25,
        }

    with torch.no_grad():
        ref_out = fix.general_ref(
            x,
            cos=cos,
            sin=sin,
            residual=residual.clone(),
            residual_gate=gate,
            residual_gate_indices=gate_idx,
            **sp_kw,
        )
        with _CapturePiperOps() as cap:
            direct_out = fix.call(
                x,
                cos=cos,
                sin=sin,
                residual=residual.clone(),
                residual_gate=gate,
                residual_gate_indices=gate_idx,
                **sp_kw,
            )
    assert any("convrot_int8_piper_projected_query_attention_residual_add" in op for op in cap.ops)
    if block_lengths is not None:
        _assert_block_parity(direct_out, ref_out, block_lengths, cos_min=None, rtol=5e-2, atol=5e-2)
    else:
        torch.testing.assert_close(direct_out, ref_out, rtol=3e-2, atol=3e-2)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128])
def test_gpu_convrot_int8_dense_k64_window_short_and_cross_attention(head_dim: int) -> None:
    """Verify unified K64 dense ConvRot fast path covers windows, S<64, and cross-attention."""
    torch.manual_seed(149 + head_dim)
    dim = 4 * head_dim
    fix = _make_fixture(dim, 4, 2, head_dim, seed=151 + head_dim)

    # 1) Sliding window + causal + multi-chunk (workspace_bytes=1) must stay on fused K64 op.
    x_win = torch.randn(1, 193, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    c_win, s_win = make_rope(193, head_dim, device="cuda")
    for is_causal, wl, wr in ((False, 32, 16), (True, 48, None), (False, 0, 0)):
        kw = {
            "cos": c_win,
            "sin": s_win,
            "is_causal": is_causal,
            "window_left": wl,
            "window_right": wr,
        }
        with _CapturePiperOps() as cap:
            actual = fix.call(x_win, workspace_bytes=1, **kw)
        assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap.ops)
        assert not any(op.endswith("piper_attention.default") for op in cap.ops)
        torch.testing.assert_close(actual, fix.sdpa_ref(x_win, **kw), rtol=8e-2, atol=8e-2)

    # 2) Short sequences S < 64 (self-attn & cross-attn) hit the fused K64 op cleanly.
    for sq, sk in ((1, 1), (17, 17), (63, 63), (19, 85), (77, 29)):
        xq = torch.randn(2, sq, dim, device="cuda", dtype=torch.bfloat16) * 0.5
        xk = (
            None if sq == sk else torch.randn(2, sk, dim, device="cuda", dtype=torch.bfloat16) * 0.5
        )
        cq, sq_sin = make_rope(sq, head_dim, device="cuda")
        ck, sk_sin = (None, None) if sq == sk else make_rope(sk, head_dim, device="cuda")
        kw = {
            "kv_input": xk,
            "cos": cq,
            "sin": sq_sin,
            "kv_cos": ck,
            "kv_sin": sk_sin,
            "is_causal": (sq == sk == 17),
        }
        with _CapturePiperOps() as cap:
            actual = fix.call(xq, **kw)
        assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap.ops)
        torch.testing.assert_close(actual, fix.sdpa_ref(xq, **kw), rtol=8e-2, atol=8e-2)

    # 3) Dynamic torch.compile over short and windowed dense fused K64 shapes.
    def _run(inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
        return fix.call(inp, cos=c, sin=sn, window_left=16, window_right=8, workspace_bytes=1)

    calls = []
    for seq in (17, 129):
        args = (
            torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.5,
            *make_rope(seq, head_dim, device="cuda"),
        )
        calls.append((args, args))
    _assert_dynamic_compile(
        _run, _run, "inductor" if head_dim == 128 else "eager", calls, check_no_recompile=False
    )


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("routing", "head_dim", "coarse_mode"),
    [
        ("minmax", 64, "none_mha"),
        ("minmax", 64, "tensor_gqa"),
        ("minmax", 64, "fused_weight"),
        ("minmax", 128, "none_gqa"),
        ("minmax", 128, "tensor"),
        ("minmax", 128, "fused_weight_gqa"),
        ("mean", 64, "none_gqa"),
        ("mean", 64, "fused_weight_gqa"),
        ("mean", 128, "none_mha"),
        ("mean", 128, "tensor_gqa"),
        ("mean", 128, "fused_weight"),
    ],
)
def test_gpu_convrot_int8_sparse_fast_path_parity(
    routing: Literal["mean", "minmax"], head_dim: int, coarse_mode: str
) -> None:
    torch.manual_seed(201)
    b, s, q_heads = 2, 256, 4
    kv_heads = 2 if coarse_mode.endswith("_gqa") else 4
    dim = q_heads * head_dim
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    fix = _make_fixture(dim, q_heads, kv_heads, head_dim, seed=203)
    cos, sin = make_rope(s, head_dim, device="cuda")
    sparse = SparsePiperConfig([0.5] * q_heads, routing=routing)
    force_ids, force_counts = _make_force_blocks(s // 64, 4, device="cuda")

    cg_t = cg_w = cg_b = cg_hp = None
    coarse_scale: float | None = None
    if coarse_mode in ("tensor", "tensor_gqa"):
        cg_t = torch.randn(b, s, q_heads, head_dim, device="cuda", dtype=torch.bfloat16) * 0.3
        coarse_scale = 0.25
    elif coarse_mode in ("fused_weight", "fused_weight_gqa"):
        cg_hp = torch.randn(dim, dim, device="cuda", dtype=torch.bfloat16) * (0.2 / math.sqrt(dim))
        cg_w = _quantize_int8(cg_hp)
        cg_b = torch.randn(dim, device="cuda", dtype=torch.bfloat16) * 0.05
        coarse_scale = 0.25

    residual = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.3
    gate = torch.randn(2, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    gate_idx = torch.arange(b * s, device="cuda", dtype=torch.int32) % 2
    res_buf = residual.clone()
    ptr_before = res_buf.data_ptr()
    common: dict[str, Any] = {
        "cos": cos,
        "sin": sin,
        "sparse": sparse,
        "sparse_key_blocks": 4,
        "force_block_indices": force_ids,
        "force_block_counts": force_counts,
        "coarse_scale": coarse_scale,
        "residual_gate": gate,
        "residual_gate_indices": gate_idx,
    }
    with _CapturePiperOps() as cap:
        actual = fix.call(
            x,
            coarse_gate=cg_t,
            coarse_gate_weight=cg_w,
            coarse_gate_bias=cg_b,
            residual=res_buf,
            out=res_buf,
            workspace_bytes=1,
            **common,
        )
    assert actual is res_buf
    assert actual.data_ptr() == ptr_before
    assert (
        sum("convrot_int8_piper_projected_query_attention_residual_add" in op for op in cap.ops)
        == 1
    )
    assert not any(op.endswith("sparse_piper_attention.default") for op in cap.ops)

    ref_cg = (
        cg_t
        if cg_t is not None
        else (
            None
            if cg_hp is None
            else functional.linear(x, cg_hp, cg_b).view(b, s, q_heads, head_dim)
        )
    )
    expected = fix.call(x, dense=True, coarse_gate=ref_cg, residual=residual.clone(), **common)
    _assert_close_cos(actual, expected, cos_min=0.99, rtol=1e-1, atol=1e-1)


@_gpu
@pytest.mark.gpu
def test_gpu_general_paths_trellis_mixed_sliding_and_no_rope() -> None:
    torch.manual_seed(301)
    x = torch.randn(1, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    cos, sin = make_rope(128, 64, device="cuda")

    # 1) ConvRotTrellisTensor weights (general GPU path + eager compile)
    fix_t = _make_fixture(256, 4, 4, 64, kind="trellis", seed=303, with_norm=False)
    kw: dict[str, Any] = {
        "q_norm": Norm.rms(eps=1e-5),
        "k_norm": Norm.rms(eps=1e-5),
        "cos": cos,
        "sin": sin,
    }
    out_t = fix_t.call(x, **kw)
    _assert_close_cos(out_t, fix_t.sdpa_ref(x, **kw), cos_min=0.99, rtol=None, atol=None)
    compiled_t = torch.compile(
        lambda inp: fix_t.call(inp, **kw),
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    torch.testing.assert_close(compiled_t(x), out_t, rtol=0, atol=0)

    # 2) Mixed ConvRotInt8 + dense weights + sliding window + no RoPE
    fix_d = _make_fixture(256, 4, 4, 64, kind="dense", seed=303, with_bias=False, with_norm=False)
    out_mixed = projected_attention(
        x,
        _quantize_int8(fix_d.qw),
        _quantize_int8(fix_d.kw),
        fix_d.vw,
        fix_d.ow,
        head_dim=64,
        window_left=16,
        window_right=8,
    )
    torch.testing.assert_close(
        out_mixed,
        fix_d.sdpa_ref(x, window_left=16, window_right=8),
        rtol=8e-2,
        atol=8e-2,
    )

    # 3) ConvRot INT8 fast-path (differing eps, non-zero weight_offset, mixed weighted/weightless,
    #    single-side/no norm, no RoPE) vs general fallbacks (LayerNorm, zero eps).
    fix_i8 = _make_fixture(256, 4, 4, 64, seed=307, with_bias=False, with_norm=False)
    nw = torch.randn(64, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    nb = torch.randn(64, device="cuda", dtype=torch.bfloat16) * 0.1
    for qn_fast, kn_fast, use_rope in (
        (Norm.rms(nw, eps=1e-5), Norm.rms(eps=1e-6), True),
        (Norm.rms(nw, eps=1e-5, weight_offset=0.5), Norm.rms(nw, eps=1e-5), True),
        (Norm.rms(nw, eps=1e-5), None, True),
        (None, Norm.rms(eps=1e-5), False),
        (None, None, False),
    ):
        rope_kw = {"cos": cos, "sin": sin} if use_rope else {}
        with torch.no_grad(), _CapturePiperOps() as cap_fast:
            out_fast = fix_i8.call(x, q_norm=qn_fast, k_norm=kn_fast, **rope_kw)
        assert any(
            "convrot_int8_piper_projected_query_attention_output" in op for op in cap_fast.ops
        )
        _assert_close_cos(
            out_fast,
            fix_i8.sdpa_ref(x, q_norm=qn_fast, k_norm=kn_fast, **rope_kw),
            cos_min=0.99,
            rtol=8e-2,
            atol=8e-2,
        )
    for qn_fb, kn_fb in (
        (Norm.layer(nw, nb, eps=1e-5), Norm.layer(nw, nb, eps=1e-5)),
        (Norm.rms(nw, eps=0.0), Norm.rms(nw, eps=1e-5)),
    ):
        with torch.no_grad(), _CapturePiperOps() as cap_fb:
            out_fb = fix_i8.call(x, q_norm=qn_fb, k_norm=kn_fb, cos=cos, sin=sin)
        assert not any("convrot_int8_piper" in op for op in cap_fb.ops)
        _assert_close_cos(
            out_fb,
            fix_i8.sdpa_ref(x, q_norm=qn_fb, k_norm=kn_fb, cos=cos, sin=sin),
            cos_min=0.99,
            rtol=8e-2,
            atol=8e-2,
        )


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128])
def test_gpu_convrot_int8_optional_norm_and_rope_fast_path_and_compile(head_dim: int) -> None:
    """Verify optional norm and RoPE stay on fused ConvRot INT8 across dense/cross/sparse."""
    torch.manual_seed(331 + head_dim)
    dim = 4 * head_dim
    fix = _make_fixture(dim, 4, 2, head_dim, seed=337 + head_dim, with_norm=False)
    x = torch.randn(1, 128, dim, device="cuda", dtype=torch.bfloat16) * 0.4
    kv = torch.randn(1, 96, dim, device="cuda", dtype=torch.bfloat16) * 0.4
    nw = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    cos_q, sin_q = make_rope(128, head_dim, device="cuda")
    cos_k, sin_k = make_rope(96, head_dim, device="cuda")
    res = torch.randn_like(x) * 0.2

    # 1) Dense self-attention + fused in-place residual add, causal, sinks, attn_gate,
    #    and asymmetric self-attention RoPE (cos=None, kv_cos!=None).
    out_res = res.clone()
    with torch.no_grad(), _CapturePiperOps() as cap_res:
        got_res = fix.call(x, residual=res, out=out_res)
    assert got_res is out_res
    assert any(
        "convrot_int8_piper_projected_query_attention_residual_add_" in op for op in cap_res.ops
    )
    _assert_close_cos(got_res, fix.sdpa_ref(x, residual=res), cos_min=0.99, rtol=8e-2, atol=8e-2)
    sinks = torch.randn(4, device="cuda", dtype=torch.float32) * 0.2
    attn_gate = torch.randn(1, 128, 4, 1, device="cuda", dtype=torch.bfloat16)
    for self_kw in (
        {"is_causal": True, "sinks": sinks, "attn_gate": attn_gate},
        {"kv_cos": cos_q, "kv_sin": sin_q},
    ):
        with torch.no_grad(), _CapturePiperOps() as cap_self:
            got_self = fix.call(x, **self_kw)
        assert any("convrot_int8_piper_projected_query_attention" in op for op in cap_self.ops)
        _assert_close_cos(got_self, fix.sdpa_ref(x, **self_kw), cos_min=0.99, rtol=8e-2, atol=8e-2)

    # 2) Cross-attention with asymmetric RoPE (Q-only, K-only, neither) and single-side norm.
    for kw in (
        {"kv_input": kv, "cos": cos_q, "sin": sin_q, "q_norm": Norm.rms(nw, eps=1e-5)},
        {"kv_input": kv, "kv_cos": cos_k, "kv_sin": sin_k, "k_norm": Norm.rms(nw, eps=1e-5)},
        {"kv_input": kv},
    ):
        with torch.no_grad(), _CapturePiperOps() as cap_x:
            got_x = fix.call(x, **kw)
        assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap_x.ops)
        _assert_close_cos(got_x, fix.sdpa_ref(x, **kw), cos_min=0.99, rtol=8e-2, atol=8e-2)

    # 3) Sparse attention (minmax & mean) with no norm and no RoPE stays on fused fast path.
    x_sp = torch.randn(1, 192, dim, device="cuda", dtype=torch.bfloat16) * 0.4
    bl = torch.tensor([64, 48, 52], device="cuda", dtype=torch.int32)
    cg = torch.randn(1, 192, 4, head_dim, device="cuda", dtype=torch.bfloat16) * 0.2
    for routing, qn, kn in (
        ("minmax", None, None),
        ("mean", Norm.rms(nw, eps=1e-5), None),
    ):
        sp = SparsePiperConfig([0.5, 0.75, 0.5, 1.0], routing=routing)
        sp_kw: dict[str, Any] = {
            "q_norm": qn,
            "k_norm": kn,
            "sparse": sp,
            "sparse_key_blocks": 3,
            "block_lengths": bl,
            "coarse_gate": cg,
            "coarse_scale": head_dim**-0.5,
        }
        with torch.no_grad(), _CapturePiperOps() as cap_sp:
            got_sp = fix.call(x_sp, **sp_kw)
        assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap_sp.ops)
        with torch.no_grad():
            ref_sp = fix.call(x_sp, dense=True, **sp_kw)
        _assert_block_parity(got_sp, ref_sp, bl)

    # 4) Dynamic fullgraph torch.compile (inductor) without norm or RoPE across dense & sparse.
    if head_dim == 128:
        sp_dyn = SparsePiperConfig([0.5] * 4, routing="minmax")
        for sp_kw in ({}, {"sparse": sp_dyn, "sparse_key_blocks": 2}):

            def _run_no_transform(inp: torch.Tensor, _sp: dict[str, Any] = sp_kw) -> torch.Tensor:
                return fix.call(inp, workspace_bytes=1, **_sp)

            calls = [
                ((torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.4,),) * 2
                for b, s in ((2, 128), (3, 256))
            ]
            _assert_dynamic_compile(
                _run_no_transform, _run_no_transform, "inductor", calls, reset=True
            )


@_gpu
@pytest.mark.gpu
def test_gpu_torch_compile_dynamic_dense_and_sparse() -> None:
    torch.manual_seed(351)
    fix = _make_fixture(256, 4, 4, 64, seed=353)
    sparse = SparsePiperConfig([0.5] * 4, routing="minmax")

    for sp_kw in ({}, {"sparse": sparse, "sparse_key_blocks": 2}):

        def _run(
            inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor, _sp: dict[str, Any] = sp_kw
        ) -> torch.Tensor:
            return fix.call(inp, cos=c, sin=sn, workspace_bytes=1, **_sp)

        calls = []
        for seq in (128, 256):
            args = (
                torch.randn(1, seq, 256, device="cuda", dtype=torch.bfloat16) * 0.5,
                *make_rope(seq, 64, device="cuda"),
            )
            calls.append((args, args))
        _assert_dynamic_compile(_run, _run, "inductor", calls, check_no_recompile=False)


@_gpu
@pytest.mark.gpu
def test_gpu_convrot_int8_noncontiguous_residual_and_sparse_out_mutation_safety() -> None:
    torch.manual_seed(401)
    b, s, dim, head_dim = 1, 128, 256, 64
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.5
    fix = _make_fixture(dim, 4, 4, head_dim, seed=403, with_bias=False, with_norm=False)
    ones = torch.ones(head_dim, device="cuda", dtype=torch.bfloat16)
    cos, sin = make_rope(s, head_dim, device="cuda")
    sparse = SparsePiperConfig([0.5] * 4, routing="minmax")
    strided_res = (torch.randn(b, s * 2, dim, device="cuda", dtype=torch.bfloat16) * 0.3)[:, ::2, :]
    assert not strided_res.is_contiguous()
    kw = {
        "q_norm": Norm.rms(ones, eps=1e-5),
        "k_norm": Norm.rms(ones, eps=1e-5),
        "cos": cos,
        "sin": sin,
    }

    with torch.no_grad():
        for sp_kw in ({}, {"sparse": sparse, "sparse_key_blocks": 2}):
            torch.testing.assert_close(
                fix.call(x, residual=strided_res, **kw, **sp_kw),
                fix.call(x, residual=strided_res.contiguous(), **kw, **sp_kw),
                rtol=1e-2,
                atol=1e-2,
            )

        out_sentinel = torch.full((b, s, dim), 9.0, device="cuda", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="block lengths"):
            fix.call(
                x,
                sparse=sparse,
                sparse_key_blocks=1,
                block_lengths=torch.tensor([64], dtype=torch.int32, device="cuda"),
                residual=strided_res.contiguous(),
                out=out_sentinel,
                **kw,
            )
        assert torch.equal(
            out_sentinel, torch.full((b, s, dim), 9.0, device="cuda", dtype=torch.bfloat16)
        )


@_gpu
@pytest.mark.gpu
def test_gpu_fp32_broadcast_gate_no_narrowing() -> None:
    torch.manual_seed(431)
    # FP32 broadcast gate > FP16 max (65504) on FP16 ConvRot INT8 fast path stays finite.
    x16 = torch.zeros(1, 128, 256, device="cuda", dtype=torch.float16)
    fix16 = _make_fixture(
        256, 4, 4, 64, dtype=torch.float16, seed=433, with_bias=False, with_norm=False
    )
    ones16 = torch.ones(64, device="cuda", dtype=torch.float16)
    cos, sin = make_rope(128, 64, device="cuda")
    res16 = torch.full((1, 128, 256), 2.0, device="cuda", dtype=torch.float16)
    gate32 = torch.full((256,), 100000.0, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        got16 = fix16.call(
            x16,
            q_norm=Norm.rms(ones16, eps=1e-5),
            k_norm=Norm.rms(ones16, eps=1e-5),
            cos=cos,
            sin=sin,
            residual=res16,
            residual_gate=gate32,
        )
    assert torch.isfinite(got16).all()
    torch.testing.assert_close(got16, res16, rtol=0.0, atol=0.0)


@_gpu
@pytest.mark.gpu
def test_gpu_convrot_int8_head_group_split_with_shared_prepare_and_residual() -> None:
    """Manual head-group splitting with shared prepare_input + residual=out matches single call."""
    torch.manual_seed(439)
    b, s, dim, head_dim = 1, 192, 512, 128
    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.4
    fix = _make_fixture(dim, 4, 2, head_dim, seed=441)
    cos, sin = make_rope(s, head_dim, device="cuda")
    q_norm = Norm.rms(fix.qn, eps=1e-5)
    k_norm = Norm.rms(fix.kn, eps=1e-5)

    assert isinstance(fix.qw, ConvRotInt8Tensor)
    assert isinstance(fix.kw, ConvRotInt8Tensor)
    assert isinstance(fix.vw, ConvRotInt8Tensor)
    assert isinstance(fix.ow, ConvRotInt8Tensor)
    assert fix.qb is not None
    assert fix.kb is not None
    assert fix.vb is not None
    assert fix.ob is not None

    def _slice_rows(w: ConvRotInt8Tensor, lo: int, hi: int) -> ConvRotInt8Tensor:
        return ConvRotInt8Tensor.from_quantized(
            w.qdata[lo:hi], w.scale[lo:hi], group_size=w.group_size, logical_dtype=w.dtype
        )

    def _slice_cols(w: ConvRotInt8Tensor, lo: int, hi: int) -> ConvRotInt8Tensor:
        return ConvRotInt8Tensor.from_quantized(
            w.qdata[:, lo:hi].contiguous(),
            w.scale,
            group_size=w.group_size,
            logical_dtype=w.dtype,
        )

    q_half, kv_half = 2 * head_dim, head_dim
    with torch.no_grad():
        single = fix.call(x, q_norm=q_norm, k_norm=k_norm, cos=cos, sin=sin, is_causal=True)
        prepared = prepare_input(x, fix.qw)
        out = projected_attention(
            prepared,
            _slice_rows(fix.qw, 0, q_half),
            _slice_rows(fix.kw, 0, kv_half),
            _slice_rows(fix.vw, 0, kv_half),
            _slice_cols(fix.ow, 0, q_half),
            head_dim=head_dim,
            q_bias=fix.qb[:q_half],
            k_bias=fix.kb[:kv_half],
            v_bias=fix.vb[:kv_half],
            o_bias=fix.ob,
            q_norm=q_norm,
            k_norm=k_norm,
            cos=cos,
            sin=sin,
            is_causal=True,
        )
        out2 = projected_attention(
            prepared,
            _slice_rows(fix.qw, q_half, dim),
            _slice_rows(fix.kw, kv_half, 2 * kv_half),
            _slice_rows(fix.vw, kv_half, 2 * kv_half),
            _slice_cols(fix.ow, q_half, dim),
            head_dim=head_dim,
            q_bias=fix.qb[q_half:],
            k_bias=fix.kb[kv_half:],
            v_bias=fix.vb[kv_half:],
            q_norm=q_norm,
            k_norm=k_norm,
            cos=cos,
            sin=sin,
            is_causal=True,
            residual=out,
            out=out,
        )
    assert out2 is out
    torch.testing.assert_close(out2, single, rtol=2e-2, atol=2e-2)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128])
def test_gpu_convrot_int8_qk_norm_weight_offset_fast_path_parity(
    head_dim: int,
) -> None:
    """Non-zero Q/K RMSNorm weight_offset stays on fused int8_piper across dense and sparse."""
    torch.manual_seed(451 + head_dim)
    dim = 4 * head_dim
    x = torch.randn(1, 192, dim, device="cuda", dtype=torch.bfloat16) * 0.4
    fix = _make_fixture(dim, 4, 2, head_dim, seed=453 + head_dim, with_norm=False)
    cos, sin = make_rope(192, head_dim, device="cuda")
    # Non-contiguous BF16, FP16, and FP32 weights with weight_offset=1.0 (Qwen3.5 / Gemma pattern).
    qw = (torch.randn(2 * head_dim, device="cuda", dtype=torch.bfloat16) * 0.2)[::2]
    kw = (torch.randn(2 * head_dim, device="cuda", dtype=torch.float16) * 0.2)[::2]
    qw_f32 = (torch.randn(2 * head_dim, device="cuda", dtype=torch.float32) * 0.2)[::2]
    qn_off = Norm.rms(qw, eps=1e-6, weight_offset=1.0)
    kn_off = Norm.rms(kw, eps=1e-5, weight_offset=1.0)

    # 1) Dense fast path launches fused int8_piper kernels (not general fallback) and matches SDPA.
    with torch.no_grad():
        for q_spec, k_spec in (
            (qn_off, kn_off),
            (Norm.rms(qw_f32, eps=1e-6, weight_offset=-0.5), Norm.rms(kw, eps=1e-5)),
            (qn_off, None),
        ):
            with _CapturePiperOps() as cap_ops, capture_triton_launches() as launched:
                got = fix.call(
                    x,
                    q_norm=q_spec,
                    k_norm=k_spec,
                    cos=cos,
                    sin=sin,
                    is_causal=True,
                    workspace_bytes=1,
                )
                torch.cuda.synchronize()
            assert any(
                "convrot_int8_piper_projected_query_attention_output" in op for op in cap_ops.ops
            )
            assert any("int8_piper_project_query" in name for name in launched), launched
            assert any("int8_piper_project_key" in name for name in launched), launched
            _assert_close_cos(
                got,
                fix.sdpa_ref(x, q_norm=q_spec, k_norm=k_spec, cos=cos, sin=sin, is_causal=True),
                cos_min=0.995,
                rtol=8e-2,
                atol=8e-2,
            )

        # 2) Sparse fast path with weight_offset=1.0 hits fused int8_piper and matches general ref.
        sp = SparsePiperConfig([0.5, 0.5, 1.0, 1.0], routing="minmax")
        with _CapturePiperOps() as cap_sp, capture_triton_launches() as launched_sp:
            got_sp = fix.call(
                x,
                q_norm=qn_off,
                k_norm=kn_off,
                cos=cos,
                sin=sin,
                sparse=sp,
                sparse_key_blocks=3,
                workspace_bytes=1,
            )
            torch.cuda.synchronize()
        assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap_sp.ops)
        assert any("int8_piper_project_query" in name for name in launched_sp), launched_sp
        assert any("int8_piper_project_key" in name for name in launched_sp), launched_sp
        ref_sp = projected_attention(
            x,
            fix.qw_hp,
            fix.kw_hp,
            fix.vw_hp,
            fix.ow_hp,
            head_dim=head_dim,
            q_bias=fix.qb,
            k_bias=fix.kb,
            v_bias=fix.vb,
            o_bias=fix.ob,
            q_norm=qn_off,
            k_norm=kn_off,
            cos=cos,
            sin=sin,
            sparse=sp,
            sparse_key_blocks=3,
        )
        _assert_close_cos(got_sp, ref_sp, cos_min=0.995, rtol=8e-2, atol=8e-2)

        # 3) Fused in-place residual-add op also preserves weight_offset=1.0 on the fast path.
        res_buf = torch.randn_like(x) * 0.2
        ref_res = fix.sdpa_ref(
            x, q_norm=qn_off, k_norm=kn_off, cos=cos, sin=sin, residual=res_buf.clone()
        )
        with _CapturePiperOps() as cap_res:
            got_res = fix.call(
                x, q_norm=qn_off, k_norm=kn_off, cos=cos, sin=sin, residual=res_buf, out=res_buf
            )
        assert got_res is res_buf
        assert any(
            "convrot_int8_piper_projected_query_attention_residual_add_" in op for op in cap_res.ops
        )
        _assert_close_cos(got_res, ref_res, cos_min=0.995, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128])
def test_gpu_convrot_int8_qk_norm_weight_offset_compile_and_cudagraph(
    head_dim: int,
) -> None:
    """Fused Q/K weight_offset compiles cleanly (captured 1-frame + SymFloat) and replays graphs."""
    torch.manual_seed(461 + head_dim)
    dim = 4 * head_dim
    fix = _make_fixture(dim, 4, 2, head_dim, seed=463 + head_dim, with_norm=False)
    qw = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16) * 0.2
    kw = torch.randn(head_dim, device="cuda", dtype=torch.float16) * 0.2
    qn_off = Norm.rms(qw, eps=1e-6, weight_offset=1.0)
    kn_off = Norm.rms(kw, eps=1e-5, weight_offset=1.0)

    # 1) Captured weight_offset=1.0 compiles in 1 dynamic Inductor frame across varying seqs.
    def _run_captured(inp: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return fix.call(inp, q_norm=qn_off, k_norm=kn_off, cos=c, sin=s, workspace_bytes=1)

    calls_captured = [
        (
            (
                torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.4,
                *make_rope(seq, head_dim, device="cuda"),
            ),
        )
        * 2
        for seq in (136, 192)
    ]
    _assert_dynamic_compile(_run_captured, _run_captured, "inductor", calls_captured, reset=True)

    # 2) Dynamic float weight_offset traces guard-free in 1 eager frame (locking _unpack_fast_norm)
    #    and runs fullgraph=True, dynamic=True under Inductor across 0.0, 1.0, and -0.5.
    def _run_sym_offset(
        inp: torch.Tensor, c: torch.Tensor, s: torch.Tensor, offset: float
    ) -> torch.Tensor:
        return fix.call(
            inp,
            q_norm=Norm.rms(qw, eps=1e-6, weight_offset=offset),
            k_norm=Norm.rms(kw, eps=1e-5, weight_offset=offset),
            cos=c,
            sin=s,
            workspace_bytes=1,
        )

    calls_sym = [
        (
            (
                torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.4,
                *make_rope(seq, head_dim, device="cuda"),
                off,
            ),
        )
        * 2
        for seq, off in ((136, 0.0), (192, 1.0), (160, -0.5))
    ]
    _assert_dynamic_compile(_run_sym_offset, _run_sym_offset, "eager", calls_sym, reset=True)
    _assert_dynamic_compile(
        _run_sym_offset,
        _run_sym_offset,
        "inductor",
        calls_sym,
        check_no_recompile=False,
        reset=True,
    )

    # 3) Explicit CUDA Graph capture & replay (including in-place input & norm weight mutation).
    x_buf = torch.randn(1, 192, dim, device="cuda", dtype=torch.bfloat16) * 0.4
    cos, sin = make_rope(192, head_dim, device="cuda")
    qw_buf = qw.clone()
    kw_buf = kw.clone()
    qn_g = Norm.rms(qw_buf, eps=1e-6, weight_offset=1.0)
    kn_g = Norm.rms(kw_buf, eps=1e-5, weight_offset=1.0)
    out_buf = torch.empty_like(x_buf)

    with torch.inference_mode():
        fix.call(x_buf, q_norm=qn_g, k_norm=kn_g, cos=cos, sin=sin, out=out_buf)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fix.call(x_buf, q_norm=qn_g, k_norm=kn_g, cos=cos, sin=sin, out=out_buf)

        x_buf.copy_(torch.randn_like(x_buf) * 0.4)
        qw_buf.copy_(torch.randn_like(qw_buf) * 0.3)
        kw_buf.copy_(torch.randn_like(kw_buf) * 0.3)
        out_buf.zero_()
        graph.replay()
        expected_replay = fix.call(x_buf, q_norm=qn_g, k_norm=kn_g, cos=cos, sin=sin)
        torch.testing.assert_close(out_buf, expected_replay, rtol=0, atol=0)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(("head_dim", "dtype"), [(64, torch.bfloat16), (128, torch.float16)])
def test_gpu_dense_weights_explicit_attention_backends(head_dim: int, dtype: torch.dtype) -> None:
    """Dense weights explicitly dispatch Piper Attention by default and SDPA on request."""
    torch.manual_seed(461)
    dim = 4 * head_dim
    x = torch.randn(2, 128, dim, device="cuda", dtype=dtype) * 0.5
    residual = torch.randn(2, 128, dim, device="cuda", dtype=dtype) * 0.3
    fix = _make_fixture(dim, 4, 2, head_dim, kind="dense", dtype=dtype, seed=463)
    cos, sin = make_rope(128, head_dim, device="cuda")
    ref_sdpa = fix.sdpa_ref(x, cos=cos, sin=sin, residual=residual.clone())

    with torch.no_grad():
        res_p = residual.clone()
        with _CapturePiperOps() as cap_p:
            out_p = fix.call(x, cos=cos, sin=sin, residual=res_p, out=res_p)
        assert out_p is res_p
        assert any("piper_attention" in op for op in cap_p.ops)
        _assert_close_cos(out_p, ref_sdpa, cos_min=0.995, rtol=8e-2, atol=8e-2)

        res_s = residual.clone()
        with _CapturePiperOps() as cap_s:
            out_s = fix.call(x, cos=cos, sin=sin, attention="sdpa", residual=res_s, out=res_s)
        assert out_s is res_s
        assert not any("piper_attention" in op or "_piper_" in op for op in cap_s.ops)
        assert any("prepare_attention_qkv" in op for op in cap_s.ops)
        torch.testing.assert_close(out_s, ref_sdpa, rtol=2e-2, atol=2e-2)

    out_sentinel = torch.full_like(x, 3.0)
    with pytest.raises(RuntimeError, match="autograd"):
        fix.call(x.clone().requires_grad_(True), out=out_sentinel)
    assert torch.equal(out_sentinel, torch.full_like(x, 3.0))

    def _run(inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
        return fix.call(inp, cos=c, sin=sn, attention="piper")

    calls = [
        (
            (
                torch.randn(1, seq, dim, device="cuda", dtype=dtype) * 0.5,
                *make_rope(seq, head_dim, device="cuda"),
            ),
        )
        * 2
        for seq in (96, 160)
    ]
    _assert_dynamic_compile(
        _run, _run, "inductor" if head_dim == 64 else "eager", calls, check_no_recompile=False
    )


@_gpu
@pytest.mark.gpu
def test_gpu_quantized_weights_explicit_sdpa_backend() -> None:
    """Explicit attention='sdpa' bypasses fused Piper fast paths while keeping quantized linears."""
    torch.manual_seed(491)
    x = torch.randn(1, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    residual = torch.randn(1, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.3
    fix = _make_fixture(256, 4, 4, 64, seed=493)
    cos, sin = make_rope(128, 64, device="cuda")
    ref_sdpa = fix.sdpa_ref(x, cos=cos, sin=sin, residual=residual.clone())

    with torch.no_grad():
        # 1) Homogeneous ConvRotInt8 + attention="sdpa" bypasses fused Piper attention kernels.
        res_buf = residual.clone()
        with _CapturePiperOps() as cap_i8:
            out_i8 = fix.call(x, cos=cos, sin=sin, attention="sdpa", residual=res_buf, out=res_buf)
        assert out_i8 is res_buf
        assert cap_i8.ops
        assert not any("piper_attention" in op or "_piper_" in op for op in cap_i8.ops)
        _assert_close_cos(out_i8, ref_sdpa, cos_min=0.998, rtol=5e-2, atol=5e-2)

        # 2) ConvRotInt8 + attention="auto"/"sdpa" supports non-Piper head_dim (e.g. 32);
        #    explicit attention="piper" still rejects it strictly.
        x_d32 = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        fix32 = _make_fixture(128, 4, 4, 32, seed=497, with_bias=False, with_norm=False)
        with pytest.raises(ValueError, match="head_dim 64, 128, or 256"):
            fix32.call(x_d32, attention="piper")
        torch.testing.assert_close(
            fix32.call(x_d32),
            fix32.call(x_d32, attention="sdpa"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            fix32.call(x_d32, attention="sdpa"),
            fix32.sdpa_ref(x_d32),
            rtol=5e-2,
            atol=5e-2,
        )

        # 3) ConvRotInt8 + attention="sdpa" compiles dynamically with fullgraph=True.
        def _run_sdpa(inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
            return fix.call(inp, cos=c, sin=sn, attention="sdpa")

        calls = [
            (
                (
                    torch.randn(1, seq, 256, device="cuda", dtype=torch.bfloat16) * 0.5,
                    *make_rope(seq, 64, device="cuda"),
                ),
            )
            * 2
            for seq in (96, 160)
        ]
        _assert_dynamic_compile(_run_sdpa, _run_sdpa, "eager", calls, check_no_recompile=False)

        # 4) ConvRotTrellisTensor + attention="sdpa" uses Trellis linears + SDPA.
        fix_t = _make_fixture(256, 4, 4, 64, kind="trellis", seed=493, with_norm=False)
        ref_t = (
            ref_sdpa
            if torch.version.hip is None
            else fix_t.sdpa_ref(
                x,
                q_norm=Norm.rms(fix.qn, eps=1e-5),
                k_norm=Norm.rms(fix.kn, eps=1e-5),
                cos=cos,
                sin=sin,
                residual=residual,
            )
        )
        with _CapturePiperOps() as cap_t:
            out_t = fix_t.call(
                x,
                q_norm=Norm.rms(fix.qn, eps=1e-5),
                k_norm=Norm.rms(fix.kn, eps=1e-5),
                cos=cos,
                sin=sin,
                attention="sdpa",
                residual=residual.clone(),
            )
        assert not any("piper_attention" in op for op in cap_t.ops)
        _assert_close_cos(out_t, ref_t, cos_min=0.99, rtol=None, atol=None)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("weight_kind", "backend"),
    [
        ("int8", "piper"),
        ("int8", "sdpa"),
        ("trellis", "piper"),
        ("trellis", "sdpa"),
    ],
)
def test_gpu_quantized_projected_attention_out_compiles_without_recompiles(
    weight_kind: Literal["int8", "trellis"],
    backend: Literal["piper", "sdpa"],
) -> None:
    """Quantized projected_attention(..., out=...) compiles once under dynamic Inductor."""
    torch.manual_seed(503)
    fix = _make_fixture(256, 4, 4, 64, kind=weight_kind, seed=505)

    def _run(
        inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor, res_out: torch.Tensor
    ) -> torch.Tensor:
        return fix.call(
            inp,
            cos=c,
            sin=sn,
            attention=backend,
            residual=res_out,
            out=res_out,
        )

    calls = []
    for seq in (192, 320):
        inp = torch.randn(1, seq, 256, device="cuda", dtype=torch.bfloat16) * 0.5
        c, sn = make_rope(seq, 64, device="cuda")
        res = torch.randn(1, seq, 256, device="cuda", dtype=torch.bfloat16) * 0.3
        calls.append(((inp, c, sn, res.clone()), (inp, c, sn, res.clone())))
    _assert_dynamic_compile(
        _run,
        _run,
        "inductor" if (weight_kind, backend) == ("int8", "piper") else "eager",
        calls,
        ptr_arg_idx=3,
    )


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(("weight_kind", "routing"), [("int8", "minmax"), ("dense", "mean")])
def test_gpu_sparse_vsa_projected_attention_out_inductor_single_compile(
    weight_kind: Literal["int8", "dense"], routing: Literal["mean", "minmax"]
) -> None:
    """Dense and ConvRot INT8 sparse+VSA projected_attention compile once under Inductor."""
    if not sparse_piper_native_available():
        pytest.skip("requires native Sparse Piper GPU support")
    torch.manual_seed(509)
    fix = _make_fixture(256, 2, 2, 128, kind=weight_kind, seed=511, with_bias=False)
    gw_hp = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) * 0.05
    gw = _quantize_int8(gw_hp) if weight_kind == "int8" else gw_hp
    s60, s100 = (
        SparsePiperConfig((0.6, 0.6), routing=routing),
        SparsePiperConfig((1.0, 1.0), routing=routing),
    )

    def _run(
        inp: torch.Tensor, sparse: SparsePiperConfig, bl: torch.Tensor, res_out: torch.Tensor
    ) -> torch.Tensor:
        return fix.call(
            inp,
            sparse=sparse,
            sparse_key_blocks=2,
            sparse_query_blocks=2,
            block_lengths=bl,
            coarse_gate_weight=gw,
            coarse_scale=128**-0.5,
            residual=res_out,
            out=res_out,
        )

    calls = []
    for sparse, bl_vals in ((s60, [64, 17, 51]), (s100, [64, 33, 45]), (s60, [64, 48, 20, 31])):
        bl = torch.tensor(bl_vals, dtype=torch.int32, device="cuda")
        seq = len(bl_vals) * 64
        inp = torch.randn(1, seq, 256, device="cuda", dtype=torch.bfloat16) * 0.5
        res = torch.randn(1, seq, 256, device="cuda", dtype=torch.bfloat16) * 0.3
        calls.append(((inp, sparse, bl, res.clone()), (inp, sparse, bl, res.clone())))
    _assert_dynamic_compile(
        _run,
        _run,
        "inductor" if weight_kind == "int8" else "eager",
        calls,
        rtol=2e-2,
        atol=2e-2,
        ptr_arg_idx=3,
    )


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("head_dim", "q_heads", "kv_heads", "out_dim", "gate_last_dim"),
    [
        (64, 4, 1, 256, 1),  # MQA + output buffer reuse + scalar attn_gate
        (128, 4, 2, 384, 128),  # GQA + narrow output (no reuse) + elementwise attn_gate
        (128, 6, 2, 768, 1),  # Non-power-of-2 GQA (3:1, QSA-style) + output reuse
    ],
)
def test_gpu_convrot_int8_sparse_gqa_output_op_and_dynamic_compile(
    head_dim: int, q_heads: int, kv_heads: int, out_dim: int, gate_last_dim: int
) -> None:
    """Verify fused ConvRot INT8 sparse GQA/MQA dispatches fast path and compiles dynamically."""
    torch.manual_seed(361)
    q_width = q_heads * head_dim
    fix = _make_fixture(q_width, q_heads, kv_heads, head_dim, out_features=out_dim, seed=363)
    cgw_hp = torch.randn(q_width, q_width, device="cuda", dtype=torch.bfloat16) * (
        0.2 / math.sqrt(q_width)
    )
    cgw = _quantize_int8(cgw_hp)
    cgb = torch.randn(q_width, device="cuda", dtype=torch.bfloat16) * 0.05
    sinks = torch.randn(q_heads, device="cuda", dtype=torch.float32) * 0.25
    ratios = (*(0.5 if i % 2 == 0 else 0.75 for i in range(q_heads - 1)), 1.0)
    sparse = SparsePiperConfig(ratios, routing="minmax")

    # 1) Eager dispatch verification + parity against dense reference (non-residual output op)
    x_e = torch.randn(1, 192, q_width, device="cuda", dtype=torch.bfloat16) * 0.5
    cos_e, sin_e = make_rope(192, head_dim, device="cuda")
    ag_e = torch.randn(1, 192, q_heads, gate_last_dim, device="cuda", dtype=torch.bfloat16) * 0.5
    bl_e = torch.tensor([64, 41, 53], dtype=torch.int32, device="cuda")
    sp_e: dict[str, Any] = {
        "cos": cos_e,
        "sin": sin_e,
        "sparse": sparse,
        "sparse_key_blocks": 3,
        "block_lengths": bl_e,
        "coarse_scale": 0.25,
        "sinks": sinks,
        "attn_gate": ag_e,
    }
    with torch.no_grad(), _CapturePiperOps() as cap:
        actual_e = fix.call(
            x_e, coarse_gate_weight=cgw, coarse_gate_bias=cgb, workspace_bytes=1, **sp_e
        )
    assert any("convrot_int8_piper_projected_query_attention_output" in op for op in cap.ops)
    assert not any(op.endswith("sparse_piper_attention.default") for op in cap.ops)
    with torch.no_grad():
        ref_e = fix.call(
            x_e,
            dense=True,
            coarse_gate=functional.linear(x_e, cgw_hp, cgb).view(1, 192, q_heads, head_dim),
            **sp_e,
        )
    _assert_block_parity(actual_e, ref_e, bl_e)

    # 2) torch.compile(fullgraph=True, dynamic=True) single-compile invariance across seq lengths
    def _run(
        inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor, ag: torch.Tensor
    ) -> torch.Tensor:
        return fix.call(
            inp,
            cos=c,
            sin=sn,
            sparse=sparse,
            sparse_key_blocks=2,
            coarse_gate_weight=cgw,
            coarse_gate_bias=cgb,
            coarse_scale=0.25,
            workspace_bytes=1,
            sinks=sinks,
            attn_gate=ag,
        )

    calls = []
    for seq in (192, 193, 256):
        args = (
            torch.randn(1, seq, q_width, device="cuda", dtype=torch.bfloat16) * 0.5,
            *make_rope(seq, head_dim, device="cuda"),
            torch.randn(1, seq, q_heads, gate_last_dim, device="cuda", dtype=torch.bfloat16) * 0.5,
        )
        calls.append((args, args))
    _assert_dynamic_compile(
        _run,
        _run,
        "inductor" if (head_dim == 128 and q_heads == 4) else "eager",
        calls,
        rtol=2e-2,
        atol=2e-2,
    )


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("use_sparse", [False, True])
def test_gpu_torch_compile_dynamic_auto_workspace_bytes_varying_batch_and_seq(
    use_sparse: bool,
) -> None:
    """Auto workspace_bytes=None resolves workspace chunks inside the op without recompiles."""
    torch.manual_seed(421)
    fix = _make_fixture(256, 4, 4, 64, seed=423, with_norm=False)
    ones = torch.ones(64, device="cuda", dtype=torch.bfloat16)
    sparse = SparsePiperConfig([0.5] * 4, routing="minmax") if use_sparse else None
    sp_kw = {"sparse": sparse, "sparse_key_blocks": 2 if use_sparse else None}

    norm_ones = Norm.rms(ones, eps=1e-5)

    def _compiled(
        inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor, res: torch.Tensor
    ) -> torch.Tensor:
        return fix.call(
            inp, q_norm=norm_ones, k_norm=norm_ones, cos=c, sin=sn, residual=res, **sp_kw
        )

    def _eager(
        inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor, res: torch.Tensor
    ) -> torch.Tensor:
        return fix.call(
            inp,
            q_norm=norm_ones,
            k_norm=norm_ones,
            cos=c,
            sin=sn,
            residual=res,
            workspace_bytes=1,
            **sp_kw,
        )

    calls = []
    for batch, seq in ((2, 192), (5, 320)):
        args = (
            torch.randn(batch, seq, 256, device="cuda", dtype=torch.bfloat16) * 0.4,
            *make_rope(seq, 64, device="cuda"),
            torch.randn(batch, seq, 256, device="cuda", dtype=torch.bfloat16) * 0.2,
        )
        calls.append((args, args))
    _assert_dynamic_compile(_compiled, _eager, "inductor" if use_sparse else "eager", calls)


@_gpu
@pytest.mark.gpu
def test_gpu_prepared_trellis_general_batches_qkv_projections() -> None:
    """Verify prepared self-attention batches Trellis Q/K/V into one multi-projection launch."""
    torch.manual_seed(611)
    x = torch.randn(1, 2, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    fix = _make_fixture(256, 4, 4, 64, kind="trellis", seed=613, with_bias=False, with_norm=False)
    prep = prepare_input(x, fix.qw)

    with torch.inference_mode():
        expected = fix.call(x, attention="sdpa")
        actual = fix.call(prep, attention="sdpa")
        torch.cuda.synchronize()
        assert torch.equal(actual, expected)
        with capture_triton_launches() as launched:
            actual2 = fix.call(prep, attention="sdpa")
            torch.cuda.synchronize()

    assert torch.equal(actual2, expected)
    assert sum("multi" in name for name in launched) == 1, launched
    assert sum("rotate_quantize" in name for name in launched) == 1, launched


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("weight_kind", ["dense", "int8"])
def test_gpu_sparse_d256_projected_attention_parity_and_dynamic_compile(
    weight_kind: Literal["dense", "int8"],
) -> None:
    """D=256 sparse projected_attention runs via the general sparse path and compiles once."""
    if not sparse_piper_native_available(256):
        pytest.skip("requires D256 native sparse-attention backend")
    torch.manual_seed(641)
    fix = _make_fixture(1024, 4, 2, 256, kind=weight_kind, seed=643)
    sinks = torch.randn(4, device="cuda", dtype=torch.float32) * 0.2
    sparse = SparsePiperConfig((0.5, 0.75, 0.5, 1.0), routing="minmax")

    x = torch.randn(1, 192, 1024, device="cuda", dtype=torch.bfloat16) * 0.4
    cos, sin = make_rope(192, 256, device="cuda")
    bl = torch.tensor([64, 48, 52], dtype=torch.int32, device="cuda")
    cg = torch.randn(1, 192, 4, 256, device="cuda", dtype=torch.bfloat16) * 0.2
    sp_kw: dict[str, Any] = {
        "cos": cos,
        "sin": sin,
        "sparse": sparse,
        "sparse_key_blocks": 3,
        "block_lengths": bl,
        "coarse_gate": cg,
        "coarse_scale": 256**-0.5,
        "sinks": sinks,
    }
    with torch.inference_mode(), _CapturePiperOps() as cap:
        actual = fix.call(x, **sp_kw)
    assert any(op.endswith("sparse_piper_attention.default") for op in cap.ops), cap.ops
    assert not any("convrot_int8_piper_projected_query" in op for op in cap.ops), cap.ops
    with torch.inference_mode():
        expected = fix.call(x, dense=True, **sp_kw)
    _assert_block_parity(actual, expected, bl)

    def _run(inp: torch.Tensor, c: torch.Tensor, sn: torch.Tensor) -> torch.Tensor:
        return fix.call(inp, cos=c, sin=sn, sparse=sparse, sparse_key_blocks=2, sinks=sinks)

    calls = [
        (
            (
                torch.randn(1, seq, 1024, device="cuda", dtype=torch.bfloat16) * 0.4,
                *make_rope(seq, 256, device="cuda"),
            ),
        )
        * 2
        for seq in (192, 256)
    ]
    _assert_dynamic_compile(
        _run, _run, "inductor" if weight_kind == "int8" else "eager", calls, reset=True
    )


def test_projected_attention_symint_workspace_bytes_in_fake_tensor_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FakeTensorMode accepts symbolic workspace_bytes on projected_attention."""
    mock_cuda_target(monkeypatch)
    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        wb = env.create_unbacked_symint()
        x = torch.empty((1, 64, 256), device="cuda", dtype=torch.bfloat16)
        wq = torch.empty((256, 256), device="cuda", dtype=torch.bfloat16)
        wk = torch.empty((256, 256), device="cuda", dtype=torch.bfloat16)
        wv = torch.empty((256, 256), device="cuda", dtype=torch.bfloat16)
        wo = torch.empty((256, 256), device="cuda", dtype=torch.bfloat16)
        cos = torch.empty((64, 32), device="cuda", dtype=torch.bfloat16)
        sin = torch.empty((64, 32), device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            out = projected_attention(
                x, wq, wk, wv, wo, head_dim=64, cos=cos, sin=sin, workspace_bytes=wb
            )
        assert tuple(out.shape) == (1, 64, 256)

        i8_w = [
            ConvRotInt8Tensor(
                torch.empty((256, 256), device="cuda", dtype=torch.int8),
                torch.empty((256, 1), device="cuda", dtype=torch.float32),
                group_size=64,
            )
            for _ in range(4)
        ]
        norm = Norm.rms(
            torch.empty((64,), device="cuda", dtype=torch.bfloat16), eps=1e-5, weight_offset=1.0
        )
        with torch.inference_mode():
            out_i8 = projected_attention(
                x,
                *i8_w,
                head_dim=64,
                q_norm=norm,
                k_norm=norm,
                cos=cos,
                sin=sin,
                workspace_bytes=wb,
            )
        assert tuple(out_i8.shape) == (1, 64, 256)


@_gpu
@pytest.mark.gpu
def test_gpu_convrot_int8_dynamic_compile_accepts_symbolic_scalar_args() -> None:
    """Passing scale/window scalars as dynamic compiled args guards into opaque configs cleanly."""
    torch.manual_seed(671)
    fix = _make_fixture(256, 4, 4, 64, seed=673)

    def _run(
        inp: torch.Tensor,
        c: torch.Tensor,
        sn: torch.Tensor,
        scale: float,
        window_left: int,
    ) -> torch.Tensor:
        return fix.call(
            inp,
            cos=c,
            sin=sn,
            scale=scale,
            window_left=window_left,
            window_right=4,
            workspace_bytes=1,
        )

    calls = [
        (
            (
                torch.randn(1, seq, 256, device="cuda", dtype=torch.bfloat16) * 0.4,
                *make_rope(seq, 64, device="cuda"),
                scale,
                wl,
            ),
        )
        * 2
        for seq, scale, wl in ((128, 0.125, 16), (192, 0.25, 8))
    ]
    with (
        torch._inductor.utils.fresh_inductor_cache(),
        torch._inductor.config.patch(fx_graph_cache=True),
    ):
        counters["inductor"].clear()
        _assert_dynamic_compile(_run, _run, "inductor", calls, check_no_recompile=False)
        assert counters["inductor"]["fxgraph_cache_pickle_error"] == 0
        # Reloading after a compiler reset must hit the pickled FxGraphCache entries.
        torch.compiler.reset()
        counters["inductor"].clear()
        _assert_dynamic_compile(_run, _run, "inductor", calls, check_no_recompile=False)
        assert counters["inductor"]["fxgraph_cache_pickle_error"] == 0
        assert counters["inductor"]["fxgraph_cache_hit"] >= 2
