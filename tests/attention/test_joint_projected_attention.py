"""Contract, parity, streaming, compile, and CUDA-graph tests for ``joint_projected_attention``."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from _accelerators import (
    forbid_device_probes,
    trellis_encoder_available,
)
from _oracles import apply_core_norm, apply_grouped_norm_reference, make_rope
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn import functional
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels.attention import (
    AttentionStream,
    SparsePiperConfig,
    joint_projected_attention,
    projected_attention,
    sparse_piper_attention,
    sparse_piper_coarse_residual,
)
from piper_kernels.ops import Norm, prepare_input, unfused_linear_inputs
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


def _make_stream_weights(
    in_features: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    out_features: int,
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 0,
    with_bias: bool = False,
    weight_kind: str = "dense",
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
    scale = 0.25 / math.sqrt(in_features)
    qw = (torch.randn(q_heads * head_dim, in_features, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    kw = (torch.randn(kv_heads * head_dim, in_features, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    vw = (torch.randn(kv_heads * head_dim, in_features, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    ow = (torch.randn(out_features, q_heads * head_dim, generator=gen) * scale).to(
        device=device, dtype=dtype
    )
    if weight_kind == "int8":
        qw = ConvRotInt8Tensor.from_hp(qw, group_size=64)
        kw = ConvRotInt8Tensor.from_hp(kw, group_size=64)
        vw = ConvRotInt8Tensor.from_hp(vw, group_size=64)
        ow = ConvRotInt8Tensor.from_hp(ow, group_size=64)
    elif weight_kind == "trellis":
        qw = _to_trellis(qw, seed=seed + 1)
        kw = _to_trellis(kw, seed=seed + 2)
        vw = _to_trellis(vw, seed=seed + 3)
        ow = _to_trellis(ow, seed=seed + 4)
    if not with_bias:
        return qw, kw, vw, ow, None, None, None, None
    qb = (torch.randn(q_heads * head_dim, generator=gen) * 0.05).to(device=device, dtype=dtype)
    kb = (torch.randn(kv_heads * head_dim, generator=gen) * 0.05).to(device=device, dtype=dtype)
    vb = (torch.randn(kv_heads * head_dim, generator=gen) * 0.05).to(device=device, dtype=dtype)
    ob = (torch.randn(out_features, generator=gen) * 0.05).to(device=device, dtype=dtype)
    return qw, kw, vw, ow, qb, kb, vb, ob


def _to_trellis(weight: torch.Tensor, *, seed: int = 0) -> ConvRotTrellisTensor:
    if trellis_encoder_available():
        return ConvRotTrellisTensor.from_hp(weight, block_size=64, group_size=64, code_bits=4.0)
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
        group_size=64,
        logical_dtype=weight.dtype,
    )


def _dequant_fp32(w: torch.Tensor) -> torch.Tensor:
    return (w.dequantize() if isinstance(w, QuantizedWeight) else w).float()


def _apply_qk_ref(
    t: torch.Tensor,
    norm: Norm | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
) -> torch.Tensor:
    out = t.float()
    if norm is not None:
        out = apply_core_norm(out, norm)
    if cos is not None:
        assert sin is not None
        rdim = cos.shape[1]
        rotary = out[..., :rdim]
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        applied = rotary * cos.float()[None, :, None, :] + rotated * sin.float()[None, :, None, :]
        out = applied if rdim == out.shape[-1] else torch.cat((applied, out[..., rdim:]), dim=-1)
    return out


def _project_stream_inputs_fp32(
    stream: AttentionStream,
    *,
    raw_input: torch.Tensor,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute FP32 reference (q, k, v, attn_gate, coarse_gate) for one active stream."""
    if stream.norm is not None:
        grouped = stream.norm._affine_ref is not None and stream.norm._affine_ref.ndim == 2
        x_f32 = apply_grouped_norm_reference(raw_input, stream.norm, grouped_in_row=grouped).float()
    else:
        x_f32 = raw_input.float()
    b, s_len, _ = x_f32.shape
    q_heads = stream.q_weight.shape[0] // head_dim
    kv_heads = stream.k_weight.shape[0] // head_dim
    q = functional.linear(
        x_f32,
        _dequant_fp32(stream.q_weight),
        None if stream.q_bias is None else stream.q_bias.float(),
    ).view(b, s_len, q_heads, head_dim)
    k = functional.linear(
        x_f32,
        _dequant_fp32(stream.k_weight),
        None if stream.k_bias is None else stream.k_bias.float(),
    ).view(b, s_len, kv_heads, head_dim)
    v = functional.linear(
        x_f32,
        _dequant_fp32(stream.v_weight),
        None if stream.v_bias is None else stream.v_bias.float(),
    ).view(b, s_len, kv_heads, head_dim)
    q = _apply_qk_ref(q, stream.q_norm, stream.cos, stream.sin)
    k = _apply_qk_ref(k, stream.k_norm, stream.cos, stream.sin)

    if stream.attn_gate_weight is not None:
        ag = functional.linear(
            x_f32,
            _dequant_fp32(stream.attn_gate_weight),
            None if stream.attn_gate_bias is None else stream.attn_gate_bias.float(),
        )
        attn_gate: torch.Tensor | None = ag.view(b, s_len, q_heads, -1)
    elif stream.attn_gate is not None:
        attn_gate = stream.attn_gate.float()
    else:
        attn_gate = None

    if stream.coarse_gate_weight is not None:
        coarse_gate: torch.Tensor | None = functional.linear(
            x_f32,
            _dequant_fp32(stream.coarse_gate_weight),
            None if stream.coarse_gate_bias is None else stream.coarse_gate_bias.float(),
        ).view(b, s_len, q_heads, head_dim)
    elif stream.coarse_gate is not None:
        coarse_gate = stream.coarse_gate.float()
    else:
        coarse_gate = None

    return q, k, v, attn_gate, coarse_gate


def _finalize_stream_output_ref(
    attended_f32: torch.Tensor,
    stream: AttentionStream,
    attn_gate_f32: torch.Tensor | None,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    b, s_len, q_heads, head_dim = attended_f32.shape
    merged = attended_f32
    if attn_gate_f32 is not None:
        merged = merged * torch.sigmoid(attn_gate_f32)
    merged_3d = merged.reshape(b, s_len, q_heads * head_dim)
    out = functional.linear(
        merged_3d,
        _dequant_fp32(stream.o_weight),
        None if stream.o_bias is None else stream.o_bias.float(),
    )
    if stream.residual is not None:
        if stream.residual_gate is None:
            out = stream.residual.float() + out
        elif stream.residual_gate_indices is not None:
            idx = stream.residual_gate_indices.long()
            if not stream.python_indexing:
                assert (idx >= 0).all()
            out = stream.residual.float() + out * stream.residual_gate.float()[idx].view_as(out)
        else:
            out = stream.residual.float() + out * stream.residual_gate.float()
    return out.to(dtype=dtype)


def _joint_sdpa_oracle(
    streams: list[AttentionStream],
    *,
    raw_inputs: list[torch.Tensor] | None = None,
    head_dim: int,
    scale: float | None = None,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Independent FP32 dense joint-attention oracle over concatenated stream Q/K/V."""
    eff_scale = head_dim**-0.5 if scale is None else scale
    resolved_inputs = (
        raw_inputs if raw_inputs is not None else [s.input for s in streams]  # type: ignore[misc]
    )
    dtype = resolved_inputs[0].dtype
    device = resolved_inputs[0].device
    batch = resolved_inputs[0].shape[0]

    active_idx = [i for i, x in enumerate(resolved_inputs) if x.shape[1] > 0]
    qs, ks, vs, ags = [], [], [], []
    for idx in active_idx:
        q, k, v, ag, _ = _project_stream_inputs_fp32(
            streams[idx], raw_input=resolved_inputs[idx], head_dim=head_dim
        )
        qs.append(q)
        ks.append(k)
        vs.append(v)
        ags.append(ag)

    q_all = torch.cat(qs, dim=1)
    k_all = torch.cat(ks, dim=1)
    v_all = torch.cat(vs, dim=1)
    q_heads, kv_heads = q_all.shape[2], k_all.shape[2]
    if q_heads != kv_heads:
        rep = q_heads // kv_heads
        k_all = k_all.repeat_interleave(rep, dim=2)
        v_all = v_all.repeat_interleave(rep, dim=2)

    # Manual FP32 softmax so sinks are handled cleanly.
    scores = torch.einsum("bqhd,bkhd->bhqk", q_all, k_all) * eff_scale
    if sinks is not None:
        sink_col = sinks.float().view(1, q_heads, 1, 1).expand(batch, q_heads, scores.shape[2], 1)
        probs = torch.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)[..., :-1]
    else:
        probs = torch.softmax(scores, dim=-1)
    attended_all = torch.einsum("bhqk,bkhd->bqhd", probs, v_all)
    splits = torch.split(attended_all, [resolved_inputs[i].shape[1] for i in active_idx], dim=1)

    outputs: list[torch.Tensor | None] = [None] * len(streams)
    for k_i, idx in enumerate(active_idx):
        outputs[idx] = _finalize_stream_output_ref(splits[k_i], streams[idx], ags[k_i], dtype=dtype)
    for idx, s in enumerate(streams):
        if outputs[idx] is None:
            outputs[idx] = torch.empty((batch, 0, s.o_weight.shape[0]), device=device, dtype=dtype)
    return tuple(o for o in outputs if o is not None)


def _joint_sparse_reference(  # noqa: PLR0913
    streams: list[AttentionStream],
    *,
    head_dim: int,
    sparse: SparsePiperConfig,
    sparse_key_blocks: int,
    sparse_query_blocks: int | None = None,
    block_lengths: torch.Tensor | None = None,
    force_block_indices: torch.Tensor | None = None,
    force_block_counts: torch.Tensor | None = None,
    coarse_scale: float | None = None,
    coarse_key_blocks: int | None = None,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Reference built from public sparse_piper_attention + sparse_piper_coarse_residual."""
    raw_inputs = [s.input for s in streams]
    assert all(isinstance(x, torch.Tensor) for x in raw_inputs)
    dtype = raw_inputs[0].dtype  # type: ignore[union-attr]
    device = raw_inputs[0].device  # type: ignore[union-attr]
    batch = raw_inputs[0].shape[0]  # type: ignore[union-attr]
    active_idx = [i for i, x in enumerate(raw_inputs) if x.shape[1] > 0]  # type: ignore[union-attr]

    qs, ks, vs, ags, cgs = [], [], [], [], []
    for idx in active_idx:
        q, k, v, ag, cg = _project_stream_inputs_fp32(
            streams[idx],
            raw_input=raw_inputs[idx],  # type: ignore[arg-type]
            head_dim=head_dim,
        )
        qs.append(q.to(dtype=dtype))
        ks.append(k.to(dtype=dtype))
        vs.append(v.to(dtype=dtype))
        ags.append(ag)
        cgs.append(None if cg is None else cg.to(dtype=dtype))

    q_all = torch.cat(qs, dim=1)
    k_all = torch.cat(ks, dim=1)
    v_all = torch.cat(vs, dim=1)
    attended_all = sparse_piper_attention(
        q_all,
        k_all,
        v_all,
        sparse,
        sparse_key_blocks=sparse_key_blocks,
        sparse_query_blocks=sparse_query_blocks,
        block_lengths=block_lengths,
        force_block_indices=force_block_indices,
        force_block_counts=force_block_counts,
        sinks=sinks,
    )
    sizes = [raw_inputs[i].shape[1] for i in active_idx]  # type: ignore[union-attr]
    att_splits = list(torch.split(attended_all, sizes, dim=1))
    if any(g is not None for g in cgs):
        assert coarse_scale is not None
        gate_all = torch.cat(
            [
                g
                if g is not None
                else torch.zeros(
                    (batch, sizes[k_i], q_all.shape[2], head_dim), device=device, dtype=dtype
                )
                for k_i, g in enumerate(cgs)
            ],
            dim=1,
        )
        coarse_all = sparse_piper_coarse_residual(
            q_all,
            k_all,
            v_all,
            gate_all,
            routing=sparse.routing,
            coarse_scale=coarse_scale,
            coarse_key_blocks=coarse_key_blocks,
            block_lengths=block_lengths,
        )
        coarse_splits = torch.split(coarse_all, sizes, dim=1)
        for k_i, g in enumerate(cgs):
            if g is not None:
                att_splits[k_i] = (att_splits[k_i].float() + coarse_splits[k_i].float()).to(
                    dtype=dtype
                )

    outputs: list[torch.Tensor | None] = [None] * len(streams)
    for k_i, idx in enumerate(active_idx):
        outputs[idx] = _finalize_stream_output_ref(
            att_splits[k_i].float(), streams[idx], ags[k_i], dtype=dtype
        )
    for idx, s in enumerate(streams):
        if outputs[idx] is None:
            outputs[idx] = torch.empty((batch, 0, s.o_weight.shape[0]), device=device, dtype=dtype)
    return tuple(o for o in outputs if o is not None)


def _assert_close_cos(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    cos_min: float = 0.995,
    rtol: float = 6e-2,
    atol: float = 6e-2,
) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype is expected.dtype
    assert torch.isfinite(actual).all()
    if actual.numel() == 0:
        return
    a = actual.float().reshape(-1)
    e = expected.float().reshape(-1)
    cos = float(functional.cosine_similarity(a.unsqueeze(0), e.unsqueeze(0)).item())
    assert cos >= cos_min, f"cosine similarity {cos:.6f} < {cos_min}"
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def _assert_block_parity(
    actual: torch.Tensor,
    expected: torch.Tensor,
    block_lengths: torch.Tensor,
    *,
    cos_min: float = 0.995,
    rtol: float = 7e-2,
    atol: float = 7e-2,
) -> None:
    valid_slices = [
        actual[:, i * 64 : i * 64 + int(bl)] for i, bl in enumerate(block_lengths.tolist())
    ]
    exp_slices = [
        expected[:, i * 64 : i * 64 + int(bl)] for i, bl in enumerate(block_lengths.tolist())
    ]
    _assert_close_cos(
        torch.cat(valid_slices, dim=1),
        torch.cat(exp_slices, dim=1),
        cos_min=cos_min,
        rtol=rtol,
        atol=atol,
    )


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("case", "seqs", "head_dim", "q_heads", "kv_heads", "dtype", "kinds"),
    [
        ("unaligned_2stream_d64", (77, 193), 64, 4, 2, torch.bfloat16, ("dense", "int8")),
        ("subtile_2stream_d128_fp16", (10, 20), 128, 4, 2, torch.float16, ("int8", "dense")),
        ("odd_19tiles_d128_k128", (1000, 177), 128, 4, 2, torch.bfloat16, ("int8", "dense")),
        (
            "mixed_3stream_d256",
            (64, 128, 64),
            256,
            4,
            2,
            torch.bfloat16,
            ("dense", "int8", "trellis"),
        ),
    ],
)
def test_gpu_dense_multistream_streaming_parity_and_kernel_dispatch(
    case: str,
    seqs: tuple[int, ...],
    head_dim: int,
    q_heads: int,
    kv_heads: int,
    dtype: torch.dtype,
    kinds: tuple[str, ...],
) -> None:
    """Dense multi-stream uses unified zero-copy streaming across formats and D=64/128/256."""
    torch.manual_seed(101 + head_dim + len(seqs))
    batch = 2 if case == "unaligned_2stream_d64" else 1
    dims = (256, 384, 512)
    streams: list[AttentionStream] = []
    for idx, (seq, kind) in enumerate(zip(seqs, kinds, strict=True)):
        in_f = dims[idx]
        out_f = dims[(idx + 1) % len(dims)]
        x = torch.randn(batch, seq, in_f, device="cuda", dtype=dtype) * 0.4
        qw, kw, vw, ow, qb, kb, vb, ob = _make_stream_weights(
            in_f,
            q_heads,
            kv_heads,
            head_dim,
            out_f,
            dtype=dtype,
            seed=200 + idx * 17 + head_dim,
            with_bias=True,
            weight_kind=kind,
        )
        cos, sin = make_rope(seq, head_dim if idx % 2 == 0 else head_dim // 2, device="cuda")
        q_norm = Norm.rms(
            torch.ones(head_dim, device="cuda", dtype=dtype) * 0.8,
            eps=1e-5,
            weight_offset=0.2 if idx == 0 else None,
        )
        k_norm = Norm.rms(torch.ones(head_dim, device="cuda", dtype=dtype) * 0.9, eps=1e-5)
        streams.append(
            AttentionStream(
                x,
                qw,
                kw,
                vw,
                ow,
                q_bias=qb,
                k_bias=kb,
                v_bias=vb,
                o_bias=ob,
                q_norm=q_norm,
                k_norm=k_norm,
                cos=cos,
                sin=sin,
            )
        )

    with (
        torch.inference_mode(),
        _CapturePiperOps() as captured_ops,
        capture_triton_launches() as launched,
    ):
        outs = joint_projected_attention(streams, head_dim=head_dim, workspace_bytes=1)
        torch.cuda.synchronize()

    assert len(outs) == len(streams)
    # Streaming engine launched unified Piper prep + attention directly without falling back to
    # unchunked piper_attention custom_op or separate qkv_prepare_kernel.
    assert not any("piper_attention" in op for op in captured_ops.ops), captured_ops.ops
    assert any("piper_prepare_key" in name for name in launched), launched
    assert any("piper_prepare_value" in name for name in launched), launched
    assert any("piper_prepare_query" in name for name in launched), launched
    assert any("piper_attention_" in name for name in launched), launched
    assert not any("qkv_prepare_kernel" in name for name in launched), launched

    refs = _joint_sdpa_oracle(streams, head_dim=head_dim)
    for got, ref in zip(outs, refs, strict=True):
        _assert_close_cos(got, ref, cos_min=0.992, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
def test_gpu_dense_tiny_batch_unchunked_parity() -> None:
    """Tiny batch (B * total_seq <= 16) executes through the unchunked path and matches oracle."""
    torch.manual_seed(141)
    head_dim = 64
    s0_x = torch.randn(1, 5, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    s1_x = torch.randn(1, 7, 192, device="cuda", dtype=torch.bfloat16) * 0.4
    w0 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=142, weight_kind="int8")
    w1 = _make_stream_weights(192, 4, 2, head_dim, 192, seed=143, weight_kind="dense")
    streams = [
        AttentionStream(s0_x, w0[0], w0[1], w0[2], w0[3]),
        AttentionStream(s1_x, w1[0], w1[1], w1[2], w1[3]),
    ]
    with torch.inference_mode(), _CapturePiperOps() as captured_ops:
        outs = joint_projected_attention(streams, head_dim=head_dim)
    assert any("piper_attention" in op for op in captured_ops.ops), captured_ops.ops
    refs = _joint_sdpa_oracle(streams, head_dim=head_dim)
    for got, ref in zip(outs, refs, strict=True):
        _assert_close_cos(got, ref, cos_min=0.993, rtol=7e-2, atol=7e-2)


@_gpu
@pytest.mark.gpu
def test_gpu_dense_rich_per_stream_features_and_unfused_context() -> None:
    """Per-stream norms, LayerNorm fallback, gates, PreparedActivation, residuals, and sinks."""
    torch.manual_seed(301)
    b, head_dim, q_heads, kv_heads = 2, 64, 4, 2
    seqs = (77, 130, 64)
    dims = (256, 256, 256)
    raw_xs = [
        torch.randn(b, seq, dim, device="cuda", dtype=torch.bfloat16) * 0.35
        for seq, dim in zip(seqs, dims, strict=True)
    ]

    # Stream 0: ConvRot INT8 + modulated RMSNorm (weight_offset) + attn_gate + indexed residual.
    w0 = _make_stream_weights(256, q_heads, kv_heads, head_dim, 256, seed=310, weight_kind="int8")
    norm0 = Norm.rms(
        torch.randn(256, device="cuda", dtype=torch.bfloat16) * 0.1,
        eps=1e-5,
        weight_offset=1.0,
    ).modulated(
        torch.randn(b, seqs[0], 256, device="cuda", dtype=torch.bfloat16) * 0.15,
        torch.randn(b, seqs[0], 256, device="cuda", dtype=torch.bfloat16) * 0.1,
        scale_offset=1.0,
    )
    ag0 = torch.randn(b, seqs[0], q_heads, 1, device="cuda", dtype=torch.bfloat16)
    res0 = torch.randn(b, seqs[0], 256, device="cuda", dtype=torch.bfloat16) * 0.3
    res0_gate = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16) * 0.5
    res0_idx = torch.randint(-3, 3, (b * seqs[0],), device="cuda", dtype=torch.int32)
    out0 = res0.clone()

    # Stream 1: dense + 2-D grouped LayerNorm + Q/K LayerNorm + attn_gate_weight + out is input.
    w1 = _make_stream_weights(
        256, q_heads, kv_heads, head_dim, 256, seed=320, with_bias=True, weight_kind="dense"
    )
    norm1 = Norm.layer(
        torch.ones(4, 64, device="cuda", dtype=torch.bfloat16),
        torch.zeros(4, 64, device="cuda", dtype=torch.bfloat16),
        eps=1e-5,
    )
    ag1_w = torch.randn(q_heads * head_dim, 256, device="cuda", dtype=torch.bfloat16) * 0.05
    ag1_b = torch.randn(q_heads * head_dim, device="cuda", dtype=torch.bfloat16) * 0.05
    x1_inplace = raw_xs[1].clone()

    # Stream 2: PreparedActivation + ConvRot INT8 + residual with broadcast gate.
    w2 = _make_stream_weights(256, q_heads, kv_heads, head_dim, 256, seed=330, weight_kind="int8")
    prep2 = prepare_input(raw_xs[2], w2[0])
    res2 = torch.randn(b, seqs[2], 256, device="cuda", dtype=torch.bfloat16) * 0.3
    res2_gate = torch.randn(1, seqs[2], 256, device="cuda", dtype=torch.bfloat16) * 0.5

    sinks = torch.randn(q_heads, device="cuda", dtype=torch.float32) * 0.4
    cos0, sin0 = make_rope(seqs[0], head_dim, device="cuda")
    cos1, sin1 = make_rope(seqs[1], head_dim // 2, device="cuda")

    streams = [
        AttentionStream(
            raw_xs[0],
            w0[0],
            w0[1],
            w0[2],
            w0[3],
            norm=norm0,
            cos=cos0,
            sin=sin0,
            attn_gate=ag0,
            residual=out0,
            residual_gate=res0_gate,
            residual_gate_indices=res0_idx,
            python_indexing=True,
            out=out0,
        ),
        AttentionStream(
            x1_inplace,
            w1[0],
            w1[1],
            w1[2],
            w1[3],
            q_bias=w1[4],
            k_bias=w1[5],
            v_bias=w1[6],
            o_bias=w1[7],
            norm=norm1,
            q_norm=Norm.layer(torch.ones(head_dim, device="cuda", dtype=torch.bfloat16), eps=1e-5),
            k_norm=Norm.rms(None, eps=1e-5),
            cos=cos1,
            sin=sin1,
            attn_gate_weight=ag1_w,
            attn_gate_bias=ag1_b,
            out=x1_inplace,
        ),
        AttentionStream(
            prep2,
            w2[0],
            w2[1],
            w2[2],
            w2[3],
            residual=res2,
            residual_gate=res2_gate,
        ),
    ]
    # Compute reference before in-place mutations overwrite out0/x1_inplace.
    ref_streams = [
        AttentionStream(
            raw_xs[0],
            w0[0],
            w0[1],
            w0[2],
            w0[3],
            norm=norm0,
            cos=cos0,
            sin=sin0,
            attn_gate=ag0,
            residual=res0.clone(),
            residual_gate=res0_gate,
            residual_gate_indices=res0_idx,
            python_indexing=True,
        ),
        AttentionStream(
            raw_xs[1],
            w1[0],
            w1[1],
            w1[2],
            w1[3],
            q_bias=w1[4],
            k_bias=w1[5],
            v_bias=w1[6],
            o_bias=w1[7],
            norm=norm1,
            q_norm=Norm.layer(torch.ones(head_dim, device="cuda", dtype=torch.bfloat16), eps=1e-5),
            k_norm=Norm.rms(None, eps=1e-5),
            cos=cos1,
            sin=sin1,
            attn_gate_weight=ag1_w,
            attn_gate_bias=ag1_b,
        ),
        AttentionStream(
            raw_xs[2],
            w2[0],
            w2[1],
            w2[2],
            w2[3],
            residual=res2,
            residual_gate=res2_gate,
        ),
    ]
    refs = _joint_sdpa_oracle(ref_streams, raw_inputs=raw_xs, head_dim=head_dim, sinks=sinks)

    with torch.inference_mode():
        outs = joint_projected_attention(streams, head_dim=head_dim, sinks=sinks, workspace_bytes=1)
    assert outs[0] is out0
    assert outs[1] is x1_inplace
    for got, ref in zip(outs, refs, strict=True):
        _assert_close_cos(got, ref, cos_min=0.992, rtol=8e-2, atol=8e-2)

    # Also verify unfused_linear_inputs() context matches reference cleanly.
    with torch.inference_mode(), unfused_linear_inputs():
        outs_unfused = joint_projected_attention(
            ref_streams, head_dim=head_dim, sinks=sinks, workspace_bytes=1
        )
    for got, ref in zip(outs_unfused, refs, strict=True):
        _assert_close_cos(got, ref, cos_min=0.992, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
def test_gpu_single_stream_matches_projected_attention_exact() -> None:
    """1-stream joint_projected_attention matches projected_attention bit-for-bit."""
    torch.manual_seed(401)
    head_dim = 128
    x = torch.randn(1, 192, 512, device="cuda", dtype=torch.bfloat16) * 0.4
    w = _make_stream_weights(512, 4, 2, head_dim, 512, seed=402, with_bias=True, weight_kind="int8")
    cos, sin = make_rope(192, head_dim, device="cuda")
    qn = Norm.rms(torch.ones(head_dim, device="cuda", dtype=torch.bfloat16), eps=1e-5)
    kn = Norm.rms(torch.ones(head_dim, device="cuda", dtype=torch.bfloat16), eps=1e-5)
    cg_w = ConvRotInt8Tensor.from_hp(
        torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.02, group_size=64
    )
    sp = SparsePiperConfig([0.5, 0.5, 1.0, 1.0], routing="mean")

    with torch.inference_mode():
        dense_single = projected_attention(
            x,
            w[0],
            w[1],
            w[2],
            w[3],
            head_dim=head_dim,
            q_bias=w[4],
            k_bias=w[5],
            v_bias=w[6],
            o_bias=w[7],
            q_norm=qn,
            k_norm=kn,
            cos=cos,
            sin=sin,
        )
        (dense_joint,) = joint_projected_attention(
            [
                AttentionStream(
                    x,
                    w[0],
                    w[1],
                    w[2],
                    w[3],
                    q_bias=w[4],
                    k_bias=w[5],
                    v_bias=w[6],
                    o_bias=w[7],
                    q_norm=qn,
                    k_norm=kn,
                    cos=cos,
                    sin=sin,
                )
            ],
            head_dim=head_dim,
        )
        torch.testing.assert_close(dense_joint, dense_single, rtol=0.0, atol=0.0)

        sp_single = projected_attention(
            x,
            w[0],
            w[1],
            w[2],
            w[3],
            head_dim=head_dim,
            q_bias=w[4],
            k_bias=w[5],
            v_bias=w[6],
            o_bias=w[7],
            q_norm=qn,
            k_norm=kn,
            cos=cos,
            sin=sin,
            sparse=sp,
            sparse_key_blocks=3,
            coarse_gate_weight=cg_w,
            coarse_scale=head_dim**-0.5,
        )
        (sp_joint,) = joint_projected_attention(
            [
                AttentionStream(
                    x,
                    w[0],
                    w[1],
                    w[2],
                    w[3],
                    q_bias=w[4],
                    k_bias=w[5],
                    v_bias=w[6],
                    o_bias=w[7],
                    q_norm=qn,
                    k_norm=kn,
                    cos=cos,
                    sin=sin,
                    coarse_gate_weight=cg_w,
                )
            ],
            head_dim=head_dim,
            sparse=sp,
            sparse_key_blocks=3,
            coarse_scale=head_dim**-0.5,
        )
        torch.testing.assert_close(sp_joint, sp_single, rtol=0.0, atol=0.0)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("routing", "head_dim"),
    [("minmax", 64), ("mean", 128), ("minmax", 256)],
)
def test_gpu_sparse_3stream_partial_coarse_block_lengths_and_force_blocks(
    routing: str,
    head_dim: int,
) -> None:
    """3-stream MAGI-2 sparse: partial coarse, block_lengths, dense suffix, and force blocks."""
    torch.manual_seed(501 + head_dim)
    b, q_heads, kv_heads = 1, 4, 2
    seqs = (128, 64, 128)  # 5 blocks total: video(2), audio(1), text(2)
    in_dims = (4 * head_dim, 2 * head_dim, 4 * head_dim)
    out_dims = (4 * head_dim, 2 * head_dim, 2 * head_dim)
    kinds = ("int8", "dense", "int8")
    xs = [
        torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * 0.4
        for s, d in zip(seqs, in_dims, strict=True)
    ]
    ws = [
        _make_stream_weights(
            in_d,
            q_heads,
            kv_heads,
            head_dim,
            out_d,
            seed=510 + idx * 13 + head_dim,
            weight_kind=kind,
        )
        for idx, (in_d, out_d, kind) in enumerate(zip(in_dims, out_dims, kinds, strict=True))
    ]
    cg_w0 = ConvRotInt8Tensor.from_hp(
        torch.randn(q_heads * head_dim, in_dims[0], device="cuda", dtype=torch.bfloat16) * 0.03,
        group_size=64,
    )
    cg_1 = torch.randn(b, seqs[1], q_heads, head_dim, device="cuda", dtype=torch.bfloat16) * 0.2
    # Stream 2 (text) intentionally has NO coarse gate (partial-stream coarse gating!).
    streams = [
        AttentionStream(
            xs[0],
            ws[0][0],
            ws[0][1],
            ws[0][2],
            ws[0][3],
            cos=make_rope(seqs[0], head_dim, device="cuda")[0],
            sin=make_rope(seqs[0], head_dim, device="cuda")[1],
            coarse_gate_weight=cg_w0,
        ),
        AttentionStream(
            xs[1],
            ws[1][0],
            ws[1][1],
            ws[1][2],
            ws[1][3],
            coarse_gate=cg_1,
        ),
        AttentionStream(
            xs[2],
            ws[2][0],
            ws[2][1],
            ws[2][2],
            ws[2][3],
        ),
    ]
    sp = SparsePiperConfig([0.5, 0.5, 1.0, 1.0], routing=routing)  # type: ignore[arg-type]
    bl = torch.tensor([64, 52, 40, 64, 48], dtype=torch.int32, device="cuda")
    force_idx = torch.tensor([[0], [1], [0], [2], [0]], dtype=torch.int32, device="cuda")
    force_cnt = torch.ones((5,), dtype=torch.int32, device="cuda")
    sinks = torch.randn(q_heads, device="cuda", dtype=torch.float32) * 0.3

    with torch.inference_mode(), capture_triton_launches() as launched:
        outs = joint_projected_attention(
            streams,
            head_dim=head_dim,
            sparse=sp,
            sparse_key_blocks=3,
            sparse_query_blocks=3,
            block_lengths=bl,
            force_block_indices=force_idx,
            force_block_counts=force_cnt,
            coarse_scale=head_dim**-0.5,
            sinks=sinks,
            workspace_bytes=1,
        )
        torch.cuda.synchronize()
    assert any("piper_attention_" in name for name in launched), launched
    assert not any("qkv_prepare_kernel" in name for name in launched), launched

    refs = _joint_sparse_reference(
        streams,
        head_dim=head_dim,
        sparse=sp,
        sparse_key_blocks=3,
        sparse_query_blocks=3,
        block_lengths=bl,
        force_block_indices=force_idx,
        force_block_counts=force_cnt,
        coarse_scale=head_dim**-0.5,
        sinks=sinks,
    )
    bl_slices = (bl[0:2], bl[2:3], bl[3:5])
    for got, ref, stream_bl in zip(outs, refs, bl_slices, strict=True):
        _assert_block_parity(got, ref, stream_bl)


@_gpu
@pytest.mark.gpu
def test_gpu_sparse_zero_ratio_partial_coarse_and_coarse_fallback() -> None:
    """Zero-ratio sparse with partial coarse + coarse_key_blocks < sparse_key_blocks fallback."""
    torch.manual_seed(561)
    b, head_dim, q_heads, kv_heads = 1, 64, 4, 2
    x0 = torch.randn(b, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    x1 = torch.randn(b, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    w0 = _make_stream_weights(256, q_heads, kv_heads, head_dim, 256, seed=562, weight_kind="dense")
    w1 = _make_stream_weights(256, q_heads, kv_heads, head_dim, 256, seed=563, weight_kind="dense")
    cg0 = torch.randn(b, 128, q_heads, head_dim, device="cuda", dtype=torch.bfloat16) * 0.2
    streams = [
        AttentionStream(x0, w0[0], w0[1], w0[2], w0[3], coarse_gate=cg0),
        AttentionStream(x1, w1[0], w1[1], w1[2], w1[3]),  # no coarse gate
    ]

    # 1) ratio=0.0 with per-query force routes and partial coarse gate on streaming path.
    sp_zero = SparsePiperConfig(0.0, routing="minmax")
    f_idx = torch.tensor([[[[0, 1], [1, 2], [0, 2], [1, 3]]]], dtype=torch.int32, device="cuda")
    f_cnt = torch.full((1, 1, 4), 2, dtype=torch.int32, device="cuda")
    with torch.inference_mode():
        outs_z = joint_projected_attention(
            streams,
            head_dim=head_dim,
            sparse=sp_zero,
            sparse_key_blocks=4,
            force_block_indices=f_idx,
            force_block_counts=f_cnt,
            coarse_scale=head_dim**-0.5,
        )
        refs_z = _joint_sparse_reference(
            streams,
            head_dim=head_dim,
            sparse=sp_zero,
            sparse_key_blocks=4,
            force_block_indices=f_idx,
            force_block_counts=f_cnt,
            coarse_scale=head_dim**-0.5,
        )
    for got, ref in zip(outs_z, refs_z, strict=True):
        _assert_close_cos(got, ref, cos_min=0.998, rtol=4e-2, atol=4e-2)

    # 2) coarse_key_blocks < sparse_key_blocks cleanly routes to unchunked fallback.
    sp_half = SparsePiperConfig(0.5, routing="mean")
    with torch.inference_mode():
        outs_fb = joint_projected_attention(
            streams,
            head_dim=head_dim,
            sparse=sp_half,
            sparse_key_blocks=4,
            coarse_key_blocks=2,
            coarse_scale=head_dim**-0.5,
        )
        refs_fb = _joint_sparse_reference(
            streams,
            head_dim=head_dim,
            sparse=sp_half,
            sparse_key_blocks=4,
            coarse_key_blocks=2,
            coarse_scale=head_dim**-0.5,
        )
    for got, ref in zip(outs_fb, refs_fb, strict=True):
        _assert_close_cos(got, ref, cos_min=0.999, rtol=2e-2, atol=2e-2)

    # 3) Full-keep ratio=1.0 with partial coarse gate and coarse_key_blocks > sparse_key_blocks.
    sp_full = SparsePiperConfig(1.0, routing="minmax")
    with torch.inference_mode():
        outs_full = joint_projected_attention(
            streams,
            head_dim=head_dim,
            sparse=sp_full,
            sparse_key_blocks=2,
            coarse_key_blocks=4,
            coarse_scale=head_dim**-0.5,
        )
        refs_full = _joint_sparse_reference(
            streams,
            head_dim=head_dim,
            sparse=sp_full,
            sparse_key_blocks=2,
            coarse_key_blocks=4,
            coarse_scale=head_dim**-0.5,
        )
    for got, ref in zip(outs_full, refs_full, strict=True):
        _assert_close_cos(got, ref, cos_min=0.998, rtol=4e-2, atol=4e-2)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("sparse_query_blocks", [None, 2])
def test_gpu_sparse_ragged_and_short_trailing_stream(
    sparse_query_blocks: int | None,
) -> None:
    """Sparse streaming handles compact trailing streams (<64, >64 ragged, and gated ragged)."""
    torch.manual_seed(581)
    head_dim = 64
    sp = SparsePiperConfig(0.5, routing="minmax")
    for s0, s1 in ((128, 13), (64, 193)):
        x0 = torch.randn(2, s0, 256, device="cuda", dtype=torch.bfloat16) * 0.4
        x1 = torch.randn(2, s1, 256, device="cuda", dtype=torch.bfloat16) * 0.4
        w0 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=582, weight_kind="dense")
        w1 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=583, weight_kind="dense")
        cg1 = torch.randn(2, s1, 4, head_dim, device="cuda", dtype=torch.bfloat16) * 0.2
        streams = [
            AttentionStream(x0, w0[0], w0[1], w0[2], w0[3]),
            AttentionStream(x1, w1[0], w1[1], w1[2], w1[3], coarse_gate=cg1),
        ]
        with torch.inference_mode():
            outs = joint_projected_attention(
                streams,
                head_dim=head_dim,
                sparse=sp,
                sparse_key_blocks=2,
                sparse_query_blocks=sparse_query_blocks,
                coarse_scale=head_dim**-0.5,
                workspace_bytes=1,
            )
            refs = _joint_sparse_reference(
                streams,
                head_dim=head_dim,
                sparse=sp,
                sparse_key_blocks=2,
                sparse_query_blocks=sparse_query_blocks,
                coarse_scale=head_dim**-0.5,
            )
        for got, ref in zip(outs, refs, strict=True):
            _assert_close_cos(got, ref, cos_min=0.996, rtol=5e-2, atol=5e-2)


class _CountPooledValueCasts(TorchDispatchMode):
    """Count BF16 -> FP32 4-D casts matching ``value_mean[:, :, :blocks].float()``."""

    def __init__(self, batch: int, kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.sig = (batch, kv_heads, head_dim)
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        kw = kwargs or {}
        if (
            func is torch.ops.aten._to_copy.default
            and args
            and isinstance(args[0], torch.Tensor)
            and args[0].dtype is torch.bfloat16
            and args[0].ndim == 4
            and (args[0].shape[0], args[0].shape[1], args[0].shape[3]) == self.sig
            and kw.get("dtype") is torch.float32
        ):
            self.count += 1
        return func(*args, **kw)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("empty_pos", [0, 1, 2])
def test_gpu_empty_streams_dense_and_sparse(empty_pos: int) -> None:
    """Empty streams (S_i == 0) in any position skip compute cleanly in dense and sparse modes."""
    torch.manual_seed(601 + empty_pos)
    b, head_dim = 2, 64
    seqs = [64, 128, 64]
    seqs[empty_pos] = 0
    ws = [
        _make_stream_weights(256, 4, 2, head_dim, 128 + idx * 64, seed=610 + idx)
        for idx in range(3)
    ]
    xs = [torch.randn(b, s, 256, device="cuda", dtype=torch.bfloat16) * 0.4 for s in seqs]
    empty_out = torch.empty((b, 0, ws[empty_pos][3].shape[0]), device="cuda", dtype=torch.bfloat16)
    empty_cos, empty_sin = make_rope(0, head_dim, device="cuda")

    dense_streams = [
        AttentionStream(
            xs[i],
            ws[i][0],
            ws[i][1],
            ws[i][2],
            ws[i][3],
            norm=Norm.rms(torch.ones(256, device="cuda", dtype=torch.bfloat16), eps=1e-5),
            cos=empty_cos if i == empty_pos else None,
            sin=empty_sin if i == empty_pos else None,
            attn_gate=torch.empty((b, 0, 4, 1), device="cuda", dtype=torch.bfloat16)
            if i == empty_pos
            else None,
            out=empty_out if i == empty_pos else None,
        )
        for i in range(3)
    ]
    with torch.inference_mode():
        outs_d = joint_projected_attention(dense_streams, head_dim=head_dim)
        refs_d = _joint_sdpa_oracle(dense_streams, head_dim=head_dim)
    assert outs_d[empty_pos] is empty_out
    for i in range(3):
        _assert_close_cos(outs_d[i], refs_d[i], cos_min=0.995, rtol=5e-2, atol=5e-2)

    # Sparse where ONLY the empty stream has a coarse_gate: verify no pooled_value is allocated
    # (for both ratio=0.5 and ratio=0.0!).
    total_blocks = sum(s for s in seqs) // 64
    sp = SparsePiperConfig(0.5, routing="minmax")
    sparse_streams = [
        AttentionStream(
            xs[i],
            ws[i][0],
            ws[i][1],
            ws[i][2],
            ws[i][3],
            coarse_gate=torch.empty((b, 0, 4, head_dim), device="cuda", dtype=torch.bfloat16)
            if i == empty_pos
            else None,
        )
        for i in range(3)
    ]
    with torch.inference_mode(), _CountPooledValueCasts(b, 2, head_dim) as casts:
        outs_s = joint_projected_attention(
            sparse_streams,
            head_dim=head_dim,
            sparse=sp,
            sparse_key_blocks=2,
            coarse_scale=head_dim**-0.5,
        )
    assert casts.count == 0
    with torch.inference_mode():
        refs_s = _joint_sparse_reference(
            sparse_streams,
            head_dim=head_dim,
            sparse=sp,
            sparse_key_blocks=2,
            coarse_scale=head_dim**-0.5,
        )
    assert outs_s[empty_pos].shape == (b, 0, ws[empty_pos][3].shape[0])
    for i in range(3):
        _assert_close_cos(outs_s[i], refs_s[i], cos_min=0.997, rtol=4e-2, atol=4e-2)

    # Also verify ratio=0.0 with empty-only coarse_gate skips pooled_value allocation.
    sp_zero = SparsePiperConfig(0.0, routing="minmax")
    f_idx = torch.zeros((b, 1, total_blocks, 1), dtype=torch.int32, device="cuda")
    f_cnt = torch.ones((b, 1, total_blocks), dtype=torch.int32, device="cuda")
    with torch.inference_mode(), _CountPooledValueCasts(b, 2, head_dim) as casts_z:
        outs_z = joint_projected_attention(
            sparse_streams,
            head_dim=head_dim,
            sparse=sp_zero,
            sparse_key_blocks=2,
            force_block_indices=f_idx,
            force_block_counts=f_cnt,
            coarse_scale=head_dim**-0.5,
        )
    assert casts_z.count == 0
    assert outs_z[empty_pos].shape == (b, 0, ws[empty_pos][3].shape[0])


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("seq_len", [8, 77])
def test_gpu_cross_stream_out_aliasing_and_swap_safety(seq_len: int) -> None:
    """Simultaneous cross-stream out/residual swaps and out/input aliasing never clobber reads."""
    torch.manual_seed(651 + seq_len)
    head_dim = 64
    x0 = torch.randn(1, seq_len, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    x1 = torch.randn(1, seq_len, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    r0_orig = torch.randn(1, seq_len, 256, device="cuda", dtype=torch.bfloat16) * 0.3
    r1_orig = torch.randn(1, seq_len, 256, device="cuda", dtype=torch.bfloat16) * 0.3
    w0 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=652, weight_kind="int8")
    w1 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=653, weight_kind="dense")

    ref_streams = [
        AttentionStream(x0, w0[0], w0[1], w0[2], w0[3], residual=r0_orig.clone()),
        AttentionStream(x1, w1[0], w1[1], w1[2], w1[3], residual=r1_orig.clone()),
    ]
    with torch.inference_mode():
        ref0, ref1 = joint_projected_attention(ref_streams, head_dim=head_dim)

    # 1) Simultaneous swap: s0.out is s1.residual AND s1.out is s0.residual!
    buf0, buf1 = r0_orig.clone(), r1_orig.clone()
    swap_streams = [
        AttentionStream(x0, w0[0], w0[1], w0[2], w0[3], residual=buf0, out=buf1),
        AttentionStream(x1, w1[0], w1[1], w1[2], w1[3], residual=buf1, out=buf0),
    ]
    with torch.inference_mode():
        got0, got1 = joint_projected_attention(swap_streams, head_dim=head_dim)
    assert got0 is buf1
    assert got1 is buf0
    torch.testing.assert_close(got0, ref0, rtol=0.0, atol=0.0)
    torch.testing.assert_close(got1, ref1, rtol=0.0, atol=0.0)

    # 2) s0.out aliases s1.input (must not overwrite x1 before s1 reads it).
    x1_buf = x1.clone()
    alias_streams = [
        AttentionStream(x0, w0[0], w0[1], w0[2], w0[3], residual=r0_orig, out=x1_buf),
        AttentionStream(x1_buf, w1[0], w1[1], w1[2], w1[3], residual=r1_orig),
    ]
    with torch.inference_mode():
        a0, a1 = joint_projected_attention(alias_streams, head_dim=head_dim)
    assert a0 is x1_buf
    torch.testing.assert_close(a0, ref0, rtol=0.0, atol=0.0)
    torch.testing.assert_close(a1, ref1, rtol=0.0, atol=0.0)

    # 3) Partial out/residual overlap within one stream.
    with torch.inference_mode():
        shared = torch.randn(1, seq_len + 1, 256, device="cuda", dtype=torch.bfloat16) * 0.3
        expected_partial_streams = [
            AttentionStream(x0, w0[0], w0[1], w0[2], w0[3], residual=shared[:, 1:].clone()),
            AttentionStream(x1, w1[0], w1[1], w1[2], w1[3]),
        ]
        exp_p0, exp_p1 = joint_projected_attention(expected_partial_streams, head_dim=head_dim)
        got_p0, got_p1 = joint_projected_attention(
            [
                AttentionStream(
                    x0, w0[0], w0[1], w0[2], w0[3], residual=shared[:, 1:], out=shared[:, :-1]
                ),
                AttentionStream(x1, w1[0], w1[1], w1[2], w1[3]),
            ],
            head_dim=head_dim,
        )
    torch.testing.assert_close(got_p0, exp_p0, rtol=0.0, atol=0.0)
    torch.testing.assert_close(got_p1, exp_p1, rtol=0.0, atol=0.0)

    # 4) Non-contiguous strided out preserves guard slots, and direct-out bumps _version.
    with torch.no_grad():
        strided_parent = torch.full(
            (1, seq_len * 2, 256), 4.25, device="cuda", dtype=torch.bfloat16
        )
        strided_out = strided_parent[:, ::2, :]
        direct_out1 = torch.empty((1, seq_len, 256), device="cuda", dtype=torch.bfloat16)
        v_before = direct_out1._version
        so0, so1 = joint_projected_attention(
            [
                AttentionStream(x0, w0[0], w0[1], w0[2], w0[3], residual=r0_orig, out=strided_out),
                AttentionStream(x1, w1[0], w1[1], w1[2], w1[3], residual=r1_orig, out=direct_out1),
            ],
            head_dim=head_dim,
        )
    assert so0 is strided_out
    assert so1 is direct_out1
    assert direct_out1._version > v_before
    assert torch.all(strided_parent[:, 1::2, :] == 4.25)
    torch.testing.assert_close(so0, ref0, rtol=0.0, atol=0.0)
    torch.testing.assert_close(so1, ref1, rtol=0.0, atol=0.0)


@_gpu
@pytest.mark.gpu
def test_gpu_sparse_cross_stream_aliasing_and_chunked_reuse_target() -> None:
    """Sparse streaming swap safety + batch>1 chunked reuse_target (out_features > q_width)."""
    torch.manual_seed(681)
    head_dim = 64
    sp = SparsePiperConfig(0.5, routing="minmax")

    # 1) Cross-stream out/residual simultaneous swap on sparse streaming path.
    x0 = torch.randn(1, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    x1 = torch.randn(1, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    r0 = torch.randn(1, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.3
    r1 = torch.randn(1, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.3
    w0 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=682, weight_kind="int8")
    w1 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=683, weight_kind="dense")
    with torch.inference_mode():
        ref0, ref1 = joint_projected_attention(
            [
                AttentionStream(x0, w0[0], w0[1], w0[2], w0[3], residual=r0.clone()),
                AttentionStream(x1, w1[0], w1[1], w1[2], w1[3], residual=r1.clone()),
            ],
            head_dim=head_dim,
            sparse=sp,
            sparse_key_blocks=4,
        )
        buf0, buf1 = r0.clone(), r1.clone()
        got0, got1 = joint_projected_attention(
            [
                AttentionStream(x0, w0[0], w0[1], w0[2], w0[3], residual=buf0, out=buf1),
                AttentionStream(x1, w1[0], w1[1], w1[2], w1[3], residual=buf1, out=buf0),
            ],
            head_dim=head_dim,
            sparse=sp,
            sparse_key_blocks=4,
        )
    assert got0 is buf1
    assert got1 is buf0
    torch.testing.assert_close(got0, ref0, rtol=0.0, atol=0.0)
    torch.testing.assert_close(got1, ref1, rtol=0.0, atol=0.0)

    # 2) batch=2 chunked reuse_target with out_features > q_width and in-place out is x0.
    bx0 = torch.randn(2, 192, 384, device="cuda", dtype=torch.bfloat16) * 0.4
    bx1 = torch.randn(2, 128, 384, device="cuda", dtype=torch.bfloat16) * 0.4
    bw0 = _make_stream_weights(384, 4, 2, head_dim, 384, seed=684, weight_kind="int8")
    bw1 = _make_stream_weights(384, 4, 2, head_dim, 384, seed=685, weight_kind="int8")
    with torch.inference_mode():
        bx0_in = bx0.clone()
        b_ref = _joint_sdpa_oracle(
            [
                AttentionStream(bx0, bw0[0], bw0[1], bw0[2], bw0[3]),
                AttentionStream(bx1, bw1[0], bw1[1], bw1[2], bw1[3]),
            ],
            head_dim=head_dim,
        )
        b_out0, b_out1 = joint_projected_attention(
            [
                AttentionStream(bx0_in, bw0[0], bw0[1], bw0[2], bw0[3], out=bx0_in),
                AttentionStream(bx1, bw1[0], bw1[1], bw1[2], bw1[3]),
            ],
            head_dim=head_dim,
            workspace_bytes=1,
        )
    assert b_out0 is bx0_in
    _assert_close_cos(b_out0, b_ref[0], cos_min=0.993, rtol=8e-2, atol=8e-2)
    _assert_close_cos(b_out1, b_ref[1], cos_min=0.993, rtol=8e-2, atol=8e-2)


@_gpu
@pytest.mark.gpu
def test_gpu_dynamic_compile_fullgraph_dense_sparse_and_packed_out() -> None:
    """torch.compile(fullgraph=True, dynamic=True) traces dense, packed-out, and sparse 3-stream."""
    torch.manual_seed(701)
    head_dim = 64
    w0 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=702, weight_kind="int8")
    w1 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=703, weight_kind="dense")
    w2 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=704, weight_kind="int8")
    cg_w0 = ConvRotInt8Tensor.from_hp(
        torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) * 0.03, group_size=64
    )
    sp = SparsePiperConfig(0.5, routing="minmax")

    # 1) Dense 2-stream unaligned with disjoint packed `out` slices.
    def _dense_packed(
        x0: torch.Tensor, x1: torch.Tensor, packed_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s0 = x0.shape[1]
        o0, o1 = joint_projected_attention(
            [
                AttentionStream(x0, w0[0], w0[1], w0[2], w0[3], out=packed_out[:, :s0]),
                AttentionStream(x1, w1[0], w1[1], w1[2], w1[3], out=packed_out[:, s0:]),
            ],
            head_dim=head_dim,
        )
        return o0, o1

    torch.compiler.reset()
    counter = CompileCounterWithBackend("eager")
    compiled_dense = torch.compile(_dense_packed, backend=counter, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for s0, s1 in ((77, 193), (95, 130)):
            x0 = torch.randn(1, s0, 256, device="cuda", dtype=torch.bfloat16) * 0.4
            x1 = torch.randn(1, s1, 256, device="cuda", dtype=torch.bfloat16) * 0.4
            packed_c = torch.empty((1, s0 + s1, 256), device="cuda", dtype=torch.bfloat16)
            packed_e = torch.empty_like(packed_c)
            c0, c1 = compiled_dense(x0, x1, packed_c)
            e0, e1 = _dense_packed(x0, x1, packed_e)
            _assert_close_cos(c0, e0, cos_min=0.998, rtol=3e-2, atol=3e-2)
            _assert_close_cos(c1, e1, cos_min=0.998, rtol=3e-2, atol=3e-2)
    assert counter.frame_count == 1

    # 2) Sparse 3-stream with partial coarse gate.
    def _sparse_3stream(
        x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        o0, o1, o2 = joint_projected_attention(
            [
                AttentionStream(x0, w0[0], w0[1], w0[2], w0[3], coarse_gate_weight=cg_w0),
                AttentionStream(x1, w1[0], w1[1], w1[2], w1[3]),
                AttentionStream(x2, w2[0], w2[1], w2[2], w2[3]),
            ],
            head_dim=head_dim,
            sparse=sp,
            sparse_key_blocks=3,
            coarse_scale=head_dim**-0.5,
        )
        return o0, o1, o2

    torch.compiler.reset()
    counter_sp = CompileCounterWithBackend("inductor")
    compiled_sp = torch.compile(_sparse_3stream, backend=counter_sp, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for s0, s1, s2 in ((192, 320, 384), (320, 192, 448)):
            x0 = torch.randn(1, s0, 256, device="cuda", dtype=torch.bfloat16) * 0.4
            x1 = torch.randn(1, s1, 256, device="cuda", dtype=torch.bfloat16) * 0.4
            x2 = torch.randn(1, s2, 256, device="cuda", dtype=torch.bfloat16) * 0.4
            c_outs = compiled_sp(x0, x1, x2)
            e_outs = _sparse_3stream(x0, x1, x2)
            for c_o, e_o in zip(c_outs, e_outs, strict=True):
                _assert_close_cos(c_o, e_o, cos_min=0.998, rtol=3e-2, atol=3e-2)
    assert counter_sp.frame_count == 1


@_gpu
@pytest.mark.gpu
def test_gpu_dynamic_compile_empty_stream_packed_residual_and_sparse_block_lengths() -> None:
    """Dynamic compile handles empty streams, packed residual==out, block_lengths, force blocks."""
    torch.manual_seed(721)
    head_dim = 64
    w0 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=722, weight_kind="int8")
    w1 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=723, weight_kind="dense")
    w2 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=724, weight_kind="int8")
    sp = SparsePiperConfig(0.5, routing="minmax")

    def _dense_empty_and_res(
        x0: torch.Tensor, x_empty: torch.Tensor, x1: torch.Tensor, buf: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s0 = x0.shape[1]
        return joint_projected_attention(
            [
                AttentionStream(
                    x0, w0[0], w0[1], w0[2], w0[3], residual=buf[:, :s0], out=buf[:, :s0]
                ),
                AttentionStream(x_empty, w1[0], w1[1], w1[2], w1[3]),
                AttentionStream(
                    x1, w2[0], w2[1], w2[2], w2[3], residual=buf[:, s0:], out=buf[:, s0:]
                ),
            ],
            head_dim=head_dim,
        )

    torch.compiler.reset()
    counter_empty = CompileCounterWithBackend("eager")
    compiled_empty = torch.compile(
        _dense_empty_and_res, backend=counter_empty, fullgraph=True, dynamic=True
    )
    with torch.inference_mode():
        for s0, s1 in ((77, 130), (95, 193)):
            x0 = torch.randn(1, s0, 256, device="cuda", dtype=torch.bfloat16) * 0.4
            xe = torch.empty((1, 0, 256), device="cuda", dtype=torch.bfloat16)
            x1 = torch.randn(1, s1, 256, device="cuda", dtype=torch.bfloat16) * 0.4
            buf_c = torch.randn(1, s0 + s1, 256, device="cuda", dtype=torch.bfloat16) * 0.2
            buf_e = buf_c.clone()
            c0, ce, c1 = compiled_empty(x0, xe, x1, buf_c)
            e0, ee, e1 = _dense_empty_and_res(x0, xe, x1, buf_e)
            assert ce.shape == ee.shape == (1, 0, 256)
            _assert_close_cos(c0, e0, cos_min=0.998, rtol=3e-2, atol=3e-2)
            _assert_close_cos(c1, e1, cos_min=0.998, rtol=3e-2, atol=3e-2)
    assert counter_empty.frame_count == 1

    def _sparse_bl_force(
        x0: torch.Tensor,
        x1: torch.Tensor,
        bl: torch.Tensor,
        f_idx: torch.Tensor,
        f_cnt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        o0, o1 = joint_projected_attention(
            [
                AttentionStream(x0, w0[0], w0[1], w0[2], w0[3]),
                AttentionStream(x1, w1[0], w1[1], w1[2], w1[3]),
            ],
            head_dim=head_dim,
            sparse=sp,
            sparse_key_blocks=3,
            sparse_query_blocks=3,
            block_lengths=bl,
            force_block_indices=f_idx,
            force_block_counts=f_cnt,
        )
        return o0, o1

    torch.compiler.reset()
    counter_bl = CompileCounterWithBackend("eager")
    compiled_bl = torch.compile(_sparse_bl_force, backend=counter_bl, fullgraph=True, dynamic=True)
    with torch.inference_mode():
        for s0, s1 in ((192, 320), (320, 192)):
            n_blks = (s0 + s1) // 64
            x0 = torch.randn(1, s0, 256, device="cuda", dtype=torch.bfloat16) * 0.4
            x1 = torch.randn(1, s1, 256, device="cuda", dtype=torch.bfloat16) * 0.4
            bl = torch.full((n_blks,), 52, dtype=torch.int32, device="cuda")
            f_idx = torch.zeros((n_blks, 1), dtype=torch.int32, device="cuda")
            f_cnt = torch.ones((n_blks,), dtype=torch.int32, device="cuda")
            c0, c1 = compiled_bl(x0, x1, bl, f_idx, f_cnt)
            e0, e1 = _sparse_bl_force(x0, x1, bl, f_idx, f_cnt)
            _assert_block_parity(c0, e0, bl[: s0 // 64], cos_min=0.998, rtol=3e-2, atol=3e-2)
            _assert_block_parity(c1, e1, bl[s0 // 64 :], cos_min=0.998, rtol=3e-2, atol=3e-2)
    assert counter_bl.frame_count == 1


@_gpu
@pytest.mark.gpu
def test_gpu_cudagraph_capture_and_replay_dense_unaligned_and_sparse() -> None:
    """Explicit CUDA graph capture and replay works for streaming dense unaligned and sparse."""
    torch.manual_seed(751)
    head_dim = 64
    w0 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=752, weight_kind="int8")
    w1 = _make_stream_weights(256, 4, 2, head_dim, 256, seed=753, weight_kind="dense")
    cg_w0 = ConvRotInt8Tensor.from_hp(
        torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) * 0.03, group_size=64
    )

    # 1) Dense unaligned 2-stream (77 + 193) exercises K64 block_lengths inside CUDA graph.
    x0 = torch.randn(1, 77, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    x1 = torch.randn(1, 193, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    o0 = torch.empty_like(x0)
    o1 = torch.empty_like(x1)
    streams_d = [
        AttentionStream(x0, w0[0], w0[1], w0[2], w0[3], out=o0),
        AttentionStream(x1, w1[0], w1[1], w1[2], w1[3], out=o1),
    ]
    with torch.inference_mode():
        # Warmup outside capture.
        joint_projected_attention(streams_d, head_dim=head_dim)
        torch.cuda.synchronize()
        g_dense = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_dense):
            joint_projected_attention(streams_d, head_dim=head_dim)
        x0.copy_(torch.randn_like(x0) * 0.4)
        x1.copy_(torch.randn_like(x1) * 0.4)
        g_dense.replay()
        torch.cuda.synchronize()
        ref0, ref1 = _joint_sdpa_oracle(streams_d, head_dim=head_dim)
    _assert_close_cos(o0, ref0, cos_min=0.994, rtol=7e-2, atol=7e-2)
    _assert_close_cos(o1, ref1, cos_min=0.994, rtol=7e-2, atol=7e-2)

    # 2) Sparse 2-stream (128 + 64) with partial coarse gate.
    sx0 = torch.randn(1, 128, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    sx1 = torch.randn(1, 64, 256, device="cuda", dtype=torch.bfloat16) * 0.4
    so0 = torch.empty_like(sx0)
    so1 = torch.empty_like(sx1)
    sp = SparsePiperConfig(0.5, routing="minmax")
    streams_s = [
        AttentionStream(sx0, w0[0], w0[1], w0[2], w0[3], coarse_gate_weight=cg_w0, out=so0),
        AttentionStream(sx1, w1[0], w1[1], w1[2], w1[3], out=so1),
    ]
    with torch.inference_mode():
        joint_projected_attention(
            streams_s,
            head_dim=head_dim,
            sparse=sp,
            sparse_key_blocks=3,
            coarse_scale=head_dim**-0.5,
        )
        torch.cuda.synchronize()
        g_sparse = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sparse):
            joint_projected_attention(
                streams_s,
                head_dim=head_dim,
                sparse=sp,
                sparse_key_blocks=3,
                coarse_scale=head_dim**-0.5,
            )
        sx0.copy_(torch.randn_like(sx0) * 0.4)
        sx1.copy_(torch.randn_like(sx1) * 0.4)
        g_sparse.replay()
        torch.cuda.synchronize()
        sref0, sref1 = _joint_sparse_reference(
            streams_s,
            head_dim=head_dim,
            sparse=sp,
            sparse_key_blocks=3,
            coarse_scale=head_dim**-0.5,
        )
    _assert_close_cos(so0, sref0, cos_min=0.996, rtol=5e-2, atol=5e-2)
    _assert_close_cos(so1, sref1, cos_min=0.996, rtol=5e-2, atol=5e-2)


def test_fake_tensor_and_meta_dispatch_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """FakeTensorMode (symbolic shapes/workspace_bytes) and meta device need zero GPU probes."""
    forbid_device_probes(monkeypatch)
    # 1) meta device dense & sparse (including empty stream).
    m_x0 = torch.empty((2, 77, 256), device="meta", dtype=torch.bfloat16)
    m_x1 = torch.empty((2, 0, 128), device="meta", dtype=torch.bfloat16)
    m_x2 = torch.empty((2, 128, 384), device="meta", dtype=torch.bfloat16)
    m_w0 = _make_stream_weights(256, 4, 2, 64, 192, device="meta")
    m_w1 = _make_stream_weights(128, 4, 2, 64, 64, device="meta")
    m_w2 = _make_stream_weights(384, 4, 2, 64, 320, device="meta")
    with torch.inference_mode():
        o0, o1, o2 = joint_projected_attention(
            [
                AttentionStream(m_x0, m_w0[0], m_w0[1], m_w0[2], m_w0[3]),
                AttentionStream(m_x1, m_w1[0], m_w1[1], m_w1[2], m_w1[3]),
                AttentionStream(m_x2, m_w2[0], m_w2[1], m_w2[2], m_w2[3]),
            ],
            head_dim=64,
        )
    assert (o0.shape, o1.shape, o2.shape) == ((2, 77, 192), (2, 0, 64), (2, 128, 320))
    assert o0.device.type == "meta"

    # 1b) meta device sparse (aligned streams + empty stream + partial coarse gate).
    ms_x0 = torch.empty((2, 128, 256), device="meta", dtype=torch.bfloat16)
    ms_cg = torch.empty((2, 128, 4, 64), device="meta", dtype=torch.bfloat16)
    with torch.inference_mode():
        so0, so1, so2 = joint_projected_attention(
            [
                AttentionStream(ms_x0, m_w0[0], m_w0[1], m_w0[2], m_w0[3], coarse_gate=ms_cg),
                AttentionStream(m_x1, m_w1[0], m_w1[1], m_w1[2], m_w1[3]),
                AttentionStream(m_x2, m_w2[0], m_w2[1], m_w2[2], m_w2[3]),
            ],
            head_dim=64,
            sparse=SparsePiperConfig(0.5, routing="minmax"),
            sparse_key_blocks=3,
            coarse_scale=0.125,
        )
    assert (so0.shape, so1.shape, so2.shape) == ((2, 128, 192), (2, 0, 64), (2, 128, 320))
    assert so0.device.type == "meta"

    # 2) FakeTensorMode with unbacked SymInt batch, stream lengths, and workspace_bytes.
    env = ShapeEnv()
    with FakeTensorMode(shape_env=env):
        wb = env.create_unbacked_symint()
        sb = env.create_unbacked_symint()
        s0_sym = env.create_unbacked_symint()
        s1_sym = env.create_unbacked_symint()
        torch._check(sb >= 1)
        torch._check(s0_sym >= 1)
        torch._check(s1_sym >= 1)
        fx0_d = torch.empty((sb, s0_sym, 256), device="cuda", dtype=torch.bfloat16)
        fx1_d = torch.empty((sb, s1_sym, 256), device="cuda", dtype=torch.bfloat16)
        fw0 = [
            ConvRotInt8Tensor(
                torch.empty((256, 256), device="cuda", dtype=torch.int8),
                torch.empty((256, 1), device="cuda", dtype=torch.float32),
                group_size=64,
            )
            for _ in range(4)
        ]
        fw1 = [torch.empty((256, 256), device="cuda", dtype=torch.bfloat16) for _ in range(4)]
        with torch.inference_mode():
            fd0, fd1 = joint_projected_attention(
                [
                    AttentionStream(fx0_d, *fw0),
                    AttentionStream(fx1_d, *fw1),
                ],
                head_dim=64,
                workspace_bytes=wb,
            )
        assert (tuple(fd0.shape), tuple(fd1.shape)) == ((sb, s0_sym, 256), (sb, s1_sym, 256))

        fx0 = torch.empty((1, 128, 256), device="cuda", dtype=torch.bfloat16)
        fx1 = torch.empty((1, 64, 256), device="cuda", dtype=torch.bfloat16)
        cg = torch.empty((1, 128, 4, 64), device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            fo0, fo1 = joint_projected_attention(
                [
                    AttentionStream(fx0, *fw0, coarse_gate=cg),
                    AttentionStream(fx1, *fw1),
                ],
                head_dim=64,
                sparse=SparsePiperConfig(0.5, routing="minmax"),
                sparse_key_blocks=3,
                coarse_scale=0.125,
                workspace_bytes=wb,
            )
        assert (tuple(fo0.shape), tuple(fo1.shape)) == ((1, 128, 256), (1, 64, 256))


def _meta_stream(
    *,
    batch: int = 1,
    seq: int = 64,
    in_f: int = 256,
    q_heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 64,
    out_f: int = 256,
    device: str = "meta",
    dtype: torch.dtype = torch.bfloat16,
    **kwargs: Any,
) -> AttentionStream:
    x = torch.empty((batch, seq, in_f), device=device, dtype=dtype)
    qw = torch.empty((q_heads * head_dim, in_f), device=device, dtype=dtype)
    kw = torch.empty((kv_heads * head_dim, in_f), device=device, dtype=dtype)
    vw = torch.empty((kv_heads * head_dim, in_f), device=device, dtype=dtype)
    ow = torch.empty((out_f, q_heads * head_dim), device=device, dtype=dtype)
    return AttentionStream(x, qw, kw, vw, ow, **kwargs)


def test_validation_streams_and_sparse_rules_cpu() -> None:
    """Stream container, shape/dtype/device mismatches, and sparse alignment rules fail closed."""
    with pytest.raises(TypeError, match="sequence of AttentionStream"):
        joint_projected_attention("not_streams", head_dim=64)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one AttentionStream"):
        joint_projected_attention([], head_dim=64)
    with pytest.raises(TypeError, match=r"streams\[0\] must be AttentionStream"):
        joint_projected_attention([object()], head_dim=64)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="at least one nonempty stream"):
        joint_projected_attention([_meta_stream(seq=0), _meta_stream(seq=0)], head_dim=64)

    with pytest.raises(ValueError, match="must match stream 0 batch"):
        joint_projected_attention([_meta_stream(batch=1), _meta_stream(batch=2)], head_dim=64)
    with pytest.raises(ValueError, match="must match stream 0 batch"):
        joint_projected_attention(
            [_meta_stream(dtype=torch.bfloat16), _meta_stream(dtype=torch.float16)], head_dim=64
        )
    with pytest.raises(ValueError, match="head counts"):
        joint_projected_attention([_meta_stream(q_heads=4), _meta_stream(q_heads=8)], head_dim=64)
    with pytest.raises(ValueError, match="supported NVIDIA SM8x/SM12x or AMD RDNA4 GPU"):
        joint_projected_attention([_meta_stream(device="cpu")], head_dim=64)
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        joint_projected_attention([_meta_stream(dtype=torch.float32)], head_dim=64)
    with pytest.raises(ValueError, match="head_dim 64, 128, or 256"):
        joint_projected_attention([_meta_stream(head_dim=32)], head_dim=32)

    sp = SparsePiperConfig(0.5, routing="minmax")
    with pytest.raises(ValueError, match="at least 64 sequence rows"):
        joint_projected_attention(
            [_meta_stream(seq=0), _meta_stream(seq=48)],
            head_dim=64,
            sparse=sp,
            sparse_key_blocks=1,
        )
    with pytest.raises(ValueError, match="K64-aligned"):
        joint_projected_attention(
            [_meta_stream(seq=77), _meta_stream(seq=64)],
            head_dim=64,
            sparse=sp,
            sparse_key_blocks=2,
        )
    bl = torch.empty((3,), device="meta", dtype=torch.int32)
    with pytest.raises(ValueError, match="K64-aligned"):
        joint_projected_attention(
            [_meta_stream(seq=128), _meta_stream(seq=13)],
            head_dim=64,
            sparse=sp,
            sparse_key_blocks=2,
            block_lengths=bl,
        )
    cg = torch.empty((1, 64, 4, 64), device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="coarse_scale"):
        joint_projected_attention(
            [_meta_stream(seq=64, coarse_gate=cg), _meta_stream(seq=64)],
            head_dim=64,
            sparse=sp,
            sparse_key_blocks=2,
        )
    with pytest.raises(ValueError, match="require coarse_gate or coarse_gate_weight"):
        joint_projected_attention(
            [_meta_stream(seq=64), _meta_stream(seq=64)],
            head_dim=64,
            sparse=sp,
            sparse_key_blocks=2,
            coarse_scale=0.125,
        )
    with pytest.raises(ValueError, match="require a SparsePiperConfig"):
        joint_projected_attention([_meta_stream(seq=64, coarse_gate=cg)], head_dim=64)


def test_validation_out_overlap_autograd_and_mutation_safety_cpu() -> None:
    """Overlapping outs, autograd/forward-AD, and bad strides reject before mutating sibling out."""
    shared_out = torch.empty((1, 128, 256), device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="stream out buffers must not overlap"):
        joint_projected_attention(
            [
                _meta_stream(seq=64, out=shared_out[:, :64]),
                _meta_stream(seq=64, out=shared_out[:, 32:96]),
            ],
            head_dim=64,
        )
    with pytest.raises(ValueError, match="stream out buffers must not overlap"):
        joint_projected_attention(
            [
                _meta_stream(seq=64, out=shared_out[:, :64]),
                _meta_stream(seq=64, out=shared_out[:, :64]),
            ],
            head_dim=64,
        )

    grad_x = torch.empty((1, 64, 256), device="meta", dtype=torch.bfloat16, requires_grad=True)
    s0 = _meta_stream(seq=64)
    s1_grad = AttentionStream(grad_x, s0.q_weight, s0.k_weight, s0.v_weight, s0.o_weight)
    with pytest.raises(RuntimeError, match="inference-only"):
        joint_projected_attention([s0, s1_grad], head_dim=64)

    with forward_ad.dual_level():
        dual_x = forward_ad.make_dual(
            torch.empty((1, 64, 256), device="meta", dtype=torch.bfloat16),
            torch.empty((1, 64, 256), device="meta", dtype=torch.bfloat16),
        )
        s1_dual = AttentionStream(dual_x, s0.q_weight, s0.k_weight, s0.v_weight, s0.o_weight)
        with pytest.raises(RuntimeError, match="inference-only"):
            joint_projected_attention([s0, s1_dual], head_dim=64)

    if torch.cuda.is_available():
        sentinel0 = torch.full((1, 64, 256), 7.5, device="cuda", dtype=torch.bfloat16)
        bad_overlap_out1 = torch.empty((1, 1, 256), device="cuda", dtype=torch.bfloat16).expand(
            1, 64, 256
        )
        with pytest.raises(ValueError, match=r"non-overlapping|broadcast or self-overlapping"):
            joint_projected_attention(
                [
                    _meta_stream(device="cuda", out=sentinel0),
                    _meta_stream(device="cuda", out=bad_overlap_out1),
                ],
                head_dim=64,
            )
        assert torch.all(sentinel0 == 7.5)
