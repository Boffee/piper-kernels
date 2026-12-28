"""AMD RDNA4 GPU tests for ``ConvRotTrellisTensor`` W8A8 linear execution."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import pytest
import torch
import triton
from _accelerators import rdna4_available, sm80_plus_available
from _trellis_fixtures import decode_trellis_to_int8
from _triton_inspection import capture_triton_launches, record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import GraphWorkspace, linear, linear_projections, prepare_input
from piper_kernels.ops._linear.convrot.trellis import reference as trellis_reference
from piper_kernels.ops._linear.convrot.trellis._amd import tuning as amd_tuning
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

from ._helpers import (
    assert_gpu_small_batch_matches,
    convrot_int8_mark,
    gpu_mark,
    make_trellis_inputs,
    make_weight,
    plan_amd_gemm,
    rdna4_mark,
    tolerance,
    variable_row_widths,
)

pytestmark = [pytest.mark.gpu, gpu_mark]
_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_K_GEMV = "trellis_int8_dot4_gemv_amd_kernel"
_K_LDS = "trellis_int8_dot4_lds_gemv_amd_kernel"
_K_SPLITK = "trellis_int8_dot4_splitk_gemv_amd_kernel"
_K_MULTI_LDS = "trellis_int8_dot4_multi_lds_gemv_amd_kernel"
_K_GEMM = "trellis_w8a8_gemm_amd_kernel"
_K_MULTI_GEMM = "trellis_w8a8_multi_gemm_amd_kernel"


def _spec_params(rows: Iterable[tuple[Any, ...]]) -> list[object]:
    return [pytest.param(row[1:], id=row[0]) for row in rows]


def _decode_int8(w: ConvRotTrellisTensor) -> ConvRotInt8Tensor:
    return decode_trellis_to_int8(
        w.bitstreams,
        w.block_scales,
        w.scale,
        w.row_offsets,
        block_size=w.block_size,
        group_size=w.group_size,
        logical_dtype=w.dtype,
    )


def _make_gpu_trellis_and_int8(
    out_f: int,
    in_f: int,
    *,
    bs: int = 256,
    gs: int = 256,
    dtype: torch.dtype = _BF16,
    bpb: int | None = None,
    row_widths: list[int] | None = None,
    extreme_scales: bool = False,
    decode: bool = True,
    seed: int = 101,
) -> tuple[
    ConvRotTrellisTensor,
    ConvRotInt8Tensor | None,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    bs_t, sc, scale, off = make_trellis_inputs(
        out_f, in_f, block_size=bs, bytes_per_block=bpb, row_widths=row_widths, seed=seed
    )
    if extreme_scales:
        sc[0, 0], sc[-1, -1] = 0, 255
    gpu = (bs_t.cuda(), sc.cuda(), scale.cuda(), off.cuda())
    w = ConvRotTrellisTensor.from_quantized(*gpu, block_size=bs, group_size=gs, logical_dtype=dtype)
    w_i8 = (
        decode_trellis_to_int8(*gpu, block_size=bs, group_size=gs, logical_dtype=dtype)
        if decode
        else None
    )
    return w, w_i8, (bs_t, sc, scale, off)


def _make_var_weight(
    out_f: int, in_f: int, *, dtype: torch.dtype = _BF16, seed: int
) -> ConvRotTrellisTensor:
    return make_weight(
        out_f,
        in_f,
        block_size=256,
        group_size=256,
        dtype=dtype,
        device="cuda",
        row_widths=variable_row_widths(out_f, 256),
        seed=seed,
    )


def _make_var_pair(
    out_f: int, in_f: int, *, dtype: torch.dtype = _BF16, seed: int
) -> tuple[ConvRotTrellisTensor, ConvRotInt8Tensor]:
    w = _make_var_weight(out_f, in_f, dtype=dtype, seed=seed)
    return w, _decode_int8(w)


def _bias_variants(
    out_f: int, dtype: torch.dtype, *, scale: float = 1.0
) -> list[torch.Tensor | None]:
    bs: list[torch.Tensor | None] = [None, torch.randn(out_f, dtype=dtype, device="cuda") * scale]
    if dtype is not _FP32:
        bs.append(torch.randn(out_f, dtype=_FP32, device="cuda") * scale)
    return bs


def _assert_int8_parity(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype) -> None:
    if dtype is _FP32 and not sm80_plus_available(actual.device):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    else:
        assert torch.equal(actual, expected)


def _slice_trellis_rows(w: ConvRotTrellisTensor, start: int, end: int) -> ConvRotTrellisTensor:
    assert w.row_offsets is not None
    plan = w.row_slice_plan(start, end, cpu_slots={"row_offsets": w.row_offsets.cpu()})
    tensors, _ = w.as_storage()
    slots = {
        k: (
            tensors[k]
            if sp is None
            else tensors[k].reshape(-1).narrow(0, sp.offset, math.prod(sp.shape)).view(sp.shape)
        )
        for k, sp in plan.slots.items()
    }
    sliced = ConvRotTrellisTensor.from_storage(slots, plan.metadata)
    assert sliced.row_offsets is not None
    assert int(sliced.row_offsets[0].item()) > 0
    return sliced


def _assert_dynamic_compile_single_graph(
    fn: Callable[[torch.Tensor], torch.Tensor],
    row_counts: Sequence[int],
    *,
    in_f: int,
    exact: bool = True,
) -> None:
    def _check(got: torch.Tensor, exp: torch.Tensor) -> None:
        if exact:
            assert torch.equal(got, exp)
        else:
            torch.testing.assert_close(got, exp, rtol=1e-2, atol=1e-2)

    torch.compiler.reset()
    try:
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        for rows in row_counts:
            x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.1
            torch._dynamo.mark_dynamic(x, 0)
            _check(compiled(x), fn(x))
        assert counter.frame_count == 1
        x1 = torch.randn(1, in_f, dtype=_BF16, device="cuda") * 0.1
        _check(compiled(x1), fn(x1))
    finally:
        torch.compiler.reset()


def _assert_hip_graph_replay(
    fn: Callable[[torch.Tensor], torch.Tensor],
    ref_fn: Callable[[torch.Tensor], torch.Tensor],
    rows: int,
    out_f: int,
    in_f: int,
    *,
    seed_base: int,
) -> None:
    static_x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.1
    static_out = torch.full((rows, out_f), float("nan"), dtype=_BF16, device="cuda")
    fn(static_x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out.copy_(fn(static_x))
    for step in range(2):
        torch.manual_seed(seed_base + step)
        static_x.copy_(torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.1)
        static_out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(static_out, ref_fn(static_x))


@pytest.mark.parametrize(
    "spec",
    _spec_params(
        (
            ("m1-n1-bs16-6bpw-fp16", 1, 1, 64, 16, 16, 12, False, _FP16),
            ("m2-n63-bs64-6bpw-bf16", 2, 63, 256, 64, 64, 48, False, _BF16),
            ("m3-n65-bs128-gs256-45bpw-fp16", 3, 65, 512, 128, 256, 72, False, _FP16),
            ("m1-n65-bs256-2bpw-onewin-bf16", 1, 65, 512, 256, 64, 64, False, _BF16),
            ("m2-n65-bs256-25bpw-win64-bf16", 2, 65, 512, 256, 64, 80, False, _BF16),
            ("m4-n65-bs256-3bpw-win64-fp16", 4, 65, 512, 256, 64, 96, False, _FP16),
            ("m1-n65-bs256-35bpw-b32-bf16", 1, 65, 512, 256, 64, 112, False, _BF16),
            ("m1-n65-bs256-4bpw-w128-bf16", 1, 65, 512, 256, 64, 128, False, _BF16),
            ("m1-n65-bs256-45bpw-b64-bf16", 1, 65, 512, 256, 64, 144, False, _BF16),
            ("m2-n65-bs256-5bpw-b64-bf16", 2, 65, 512, 256, 64, 160, False, _BF16),
            ("m1-n65-bs256-55bpw-b64-fp16", 1, 65, 512, 256, 64, 176, False, _FP16),
            ("m4-n129-bs256-gs64-6bpw-bf16", 4, 129, 512, 256, 64, 192, False, _BF16),
            ("m6-n129-bs256-gs64-6bpw-bf16", 6, 129, 512, 256, 64, 192, False, _BF16),
            ("m2-n77-bs32-var-bf16", 2, 77, 512, 32, 16, None, True, _BF16),
            ("m3-n65-bs128-var-fp16", 3, 65, 512, 128, 16, None, True, _FP16),
            ("m4-n129-bs256-var-bf16", 4, 129, 512, 256, 256, None, True, _BF16),
            ("m6-n129-bs256-var-fp32", 6, 129, 512, 256, 256, None, True, _FP32),
            ("m1-n65-bs128-bpb96-6bpw-bf16", 1, 65, 512, 128, 64, 96, False, _BF16),
        )
    ),
)
def test_gpu_rdna4_int8_gemv_edge_cases_match_reference(
    spec: tuple[int, int, int, int, int, int | None, bool, torch.dtype],
) -> None:
    rows, out_f, in_f, bs, gs, bpb, var_rows, dtype = spec
    has_w8a8 = rdna4_available() or sm80_plus_available()
    weight, w_int8, cpu_parts = _make_gpu_trellis_and_int8(
        out_f,
        in_f,
        bs=bs,
        gs=gs,
        dtype=dtype,
        bpb=bpb,
        row_widths=variable_row_widths(out_f, bs) if var_rows else None,
        extreme_scales=True,
        decode=has_w8a8,
        seed=560 + rows + out_f + bs,
    )
    torch.manual_seed(570 + rows)
    x = torch.randn(rows, in_f, dtype=dtype, device="cuda") * 0.1
    rtol, atol = tolerance(dtype)
    for b in _bias_variants(out_f, dtype):
        actual, launched = record_triton_launches(lambda b=b: F.linear(x, weight, b))
        if has_w8a8:
            if rdna4_available():
                assert _K_GEMV in launched
            assert w_int8 is not None
            _assert_int8_parity(actual, F.linear(x, w_int8, b), dtype)
        expected = trellis_reference.linear_w8a8(
            x.cpu(), *cpu_parts, None if b is None else b.cpu(), bs, gs
        )
        torch.testing.assert_close(actual.cpu(), expected, rtol=rtol, atol=atol)


def test_gpu_rdna4_int8_gemv_extreme_magnitudes_spike_and_overflow() -> None:
    for mode, rows, out_f, in_f, dtype in (
        ("zeros", 2, 65, 512, _BF16),
        ("tiny", 2, 129, 512, _BF16),
        ("large", 2, 129, 512, _BF16),
        ("spike", 1, 65, 65536, _FP16),
    ):
        w, _, _ = _make_gpu_trellis_and_int8(
            out_f,
            in_f,
            dtype=dtype,
            bpb=144,
            extreme_scales=True,
            decode=False,
            seed=580 + rows + out_f,
        )
        torch.manual_seed(590 + rows)
        bias = torch.randn(out_f, dtype=dtype, device="cuda") * (1e3 if mode == "large" else 0.1)
        if mode in ("tiny", "large"):
            x = torch.randn(rows, in_f, dtype=dtype, device="cuda") * (
                1e-6 if mode == "tiny" else 1e4
            )
        else:
            x = torch.zeros(rows, in_f, dtype=dtype, device="cuda")
            if mode == "spike":
                x[:, ::256] = 1.0
        assert_gpu_small_batch_matches(x, w, bias, atol_scale=1e4 if mode == "large" else 1.0)

    # Large unbiased BF16 inputs avoid intermediate overflow (bs=16 repro and bs=256 wide block).
    for rows, out_f, in_f, bs, gs, bpb in ((1, 1, 16, 16, 16, 12), (2, 3, 256, 256, 256, 144)):
        bpr = in_f // bs
        w = ConvRotTrellisTensor.from_quantized(
            torch.full((out_f * bpr * bpb,), 0x44, dtype=torch.uint8, device="cuda"),
            torch.full((out_f, bpr), 0xF0, dtype=torch.uint8, device="cuda"),
            torch.ones((out_f, 1), dtype=_FP32, device="cuda"),
            torch.arange(out_f + 1, dtype=torch.int32, device="cuda") * bpb,
            block_size=bs,
            group_size=gs,
            logical_dtype=_BF16,
        )
        assert_gpu_small_batch_matches(
            torch.full((rows, in_f), float(2**114), dtype=_BF16, device="cuda"), w, None
        )


@convrot_int8_mark
@pytest.mark.parametrize(
    "spec",
    _spec_params(
        (
            ("m5-n1-bs64-bf16", 5, 1, 64, 36, False, _BF16),
            ("m16-n63-bs64-6bpw-fp16", 16, 63, 64, 48, False, _FP16),
            ("m17-n77-bs128-fp32", 17, 77, 128, 72, False, _FP32),
            ("m32-n129-bs128-6bpw-bf16", 32, 129, 128, 96, False, _BF16),
            ("m33-n63-bs64-fp16", 33, 63, 64, 40, False, _FP16),
            ("m64-n77-bs128-5bpw-bf16", 64, 77, 128, 80, False, _BF16),
            ("m5-n129-bs256-2bpw-bf16", 5, 129, 256, 64, False, _BF16),
            ("m5-n129-bs256-fp32", 5, 129, 256, 144, False, _FP32),
            ("m32-n77-bs256-5bpw-bf16", 32, 77, 256, 160, False, _BF16),
            ("m32-n77-bs256-6bpw-fp16", 32, 77, 256, 192, False, _FP16),
            ("m64-n129-bs256-6bpw-bf16", 64, 129, 256, 192, False, _BF16),
            ("m16-n1-bs256-bf16", 16, 1, 256, 144, False, _BF16),
            ("m17-n129-bs64-fp16", 17, 129, 64, 36, False, _FP16),
            ("m33-n1-bs128-6bpw-fp32", 33, 1, 128, 96, False, _FP32),
            ("m65-n65-bs64-6bpw-bf16", 65, 65, 64, 48, False, _BF16),
            ("m129-n129-bs128-fp16", 129, 129, 128, 72, False, _FP16),
            ("m200-n129-bs256-bf16", 200, 129, 256, 144, False, _BF16),
            ("m256-n77-bs256-6bpw-fp32", 256, 77, 256, 192, False, _FP32),
            ("m512-n129-bs256-bf16", 512, 129, 256, 144, False, _BF16),
            ("m16-n77-bs256-var-bf16", 16, 77, 256, None, True, _BF16),
            ("m32-n129-bs128-var-fp16", 32, 129, 128, None, True, _FP16),
            ("m64-n77-bs64-var-bf16", 64, 77, 64, None, True, _BF16),
            ("m128-n129-bs256-var-bf16", 128, 129, 256, None, True, _BF16),
            ("m256-n77-bs64-var-fp16", 256, 77, 64, None, True, _FP16),
            ("m300-n128-bs256-var-bf16", 300, 128, 256, None, True, _BF16),
            ("m384-n129-bs256-var-bf16", 384, 129, 256, None, True, _BF16),
            ("m384-n77-bs64-var-fp16", 384, 77, 64, None, True, _FP16),
            ("m512-n129-bs256-var-bf16", 512, 129, 256, None, True, _BF16),
        )
    ),
)
def test_gpu_rdna4_gluon_w8a8_edge_cases_match_int8(
    spec: tuple[int, int, int, int | None, bool, torch.dtype],
) -> None:
    rows, out_f, bs, bpb, var_rows, dtype = spec
    in_f = bs * 3
    w_trellis, w_int8, _ = _make_gpu_trellis_and_int8(
        out_f,
        in_f,
        bs=bs,
        gs=256 if bs == 256 else 64,
        dtype=dtype,
        bpb=bpb,
        row_widths=variable_row_widths(out_f, bs) if var_rows else None,
        extreme_scales=True,
        seed=750 + rows + out_f + bs,
    )
    assert w_int8 is not None
    torch.manual_seed(760 + rows)
    x = torch.randn(rows, in_f, dtype=dtype, device="cuda") * 0.05
    for b in _bias_variants(out_f, dtype):
        assert torch.equal(F.linear(x, w_trellis, b), F.linear(x, w_int8, b))


@convrot_int8_mark
@pytest.mark.parametrize(
    "spec",
    _spec_params(
        (
            ("m32-bs256-bpr1-4b-aligned", 32, 128, 256, 1),
            ("m64-bs128-bpr1-4b-aligned", 64, 128, 128, 1),
            ("m64-bs64-bpr1-4b-aligned", 64, 128, 64, 1),
            ("m128-bs256-bpr2-4b-aligned", 128, 128, 256, 2),
            ("m512-n4096-bs256-halfbpw-4b-aligned", 512, 4096, 256, 2),
        )
    ),
)
def test_gpu_rdna4_gluon_w8a8_4b_aligned_and_single_block_match_int8(
    spec: tuple[int, int, int, int],
) -> None:
    """Verify bit-exact parity for 4B-aligned non-8B bitstreams, bpr=1, and half-integer bpw."""
    rows, out_f, bs, bpr = spec
    in_f, gs = bs * bpr, (256 if bs == 256 else 64)
    half_widths = {256: (80, 112, 144, 176), 128: (40, 56, 72, 88), 64: (20, 28, 36, 44)}[bs]
    bs_t, sc, scale, off = make_trellis_inputs(
        out_f,
        in_f,
        block_size=bs,
        row_widths=[half_widths[i % 4] for i in range(out_f)],
        seed=880 + rows + bs + bpr,
    )
    gpu_bs = torch.zeros(bs_t.numel() + 4, dtype=torch.uint8, device="cuda")[4:]
    assert gpu_bs.data_ptr() % 8 == 4
    gpu_bs.copy_(bs_t)
    gpu = (gpu_bs, sc.cuda(), scale.cuda(), off.cuda())
    w_t = ConvRotTrellisTensor.from_quantized(
        *gpu, block_size=bs, group_size=gs, logical_dtype=_BF16
    )
    w_i8 = decode_trellis_to_int8(*gpu, block_size=bs, group_size=gs, logical_dtype=_BF16)
    torch.manual_seed(890 + rows)
    x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.05
    assert torch.equal(F.linear(x, w_t), F.linear(x, w_i8))


@convrot_int8_mark
@pytest.mark.parametrize(
    "spec",
    _spec_params(
        (
            ("m16-n256-k2048-narrow-bf16", 16, 256, 2048, 256, 128, False, _BF16),
            ("m16-n256-k2304-empty-tail-bf16", 16, 256, 2304, 256, 128, False, _BF16),
            ("m48-n256-k4096-narrow-var-bf16", 48, 256, 4096, 256, None, True, _BF16),
            ("m48-n256-k4352-empty-tail-var-bf16", 48, 256, 4352, 256, None, True, _BF16),
            ("m64-n256-k2048-narrow-fp16", 64, 256, 2048, 256, 144, False, _FP16),
            ("m16-n4096-k4096-bf16", 16, 4096, 4096, 256, 128, False, _BF16),
            ("m16-n2048-w1-bf16", 16, 2048, 8192, 256, 144, False, _BF16),
            ("m19-n1797-w2-fp16", 19, 1797, 8192, 256, 192, False, _FP16),
            ("m32-n2048-w1-fp32", 32, 2048, 8192, 256, 144, False, _FP32),
            ("m16-n2048-var-bf16", 16, 2048, 10240, 256, None, True, _BF16),
            ("m32-n1921-var-fp16", 32, 1921, 10240, 256, None, True, _FP16),
        )
    ),
)
def test_gpu_rdna4_gluon_w8a8_splitk_matches_int8(
    spec: tuple[int, int, int, int, int | None, bool, torch.dtype],
) -> None:
    rows, out_f, in_f, bs, bpb, var_rows, dtype = spec
    w_t, w_i8, _ = _make_gpu_trellis_and_int8(
        out_f,
        in_f,
        bs=bs,
        dtype=dtype,
        bpb=bpb,
        row_widths=variable_row_widths(out_f, bs) if var_rows else None,
        extreme_scales=True,
        seed=810 + rows + out_f,
    )
    assert w_i8 is not None
    torch.manual_seed(820 + rows)
    x = torch.randn(rows, in_f, dtype=dtype, device="cuda") * 0.05
    for b in _bias_variants(out_f, dtype):
        F.linear(x, w_t, b)
        with capture_triton_launches() as launched:
            actual = F.linear(x, w_t, b)
        assert torch.equal(actual, F.linear(x, w_i8, b))
        if rdna4_available():
            assert _K_GEMM in launched
            assert "int8_splitk_reduce_kernel" not in launched
            if out_f <= 256:
                num_wgps = torch.cuda.get_device_properties(x.device).multi_processor_count
                planned = plan_amd_gemm(
                    AcceleratorTarget.from_device(x.device),
                    num_wgps,
                    rows,
                    out_features=out_f,
                    in_features=in_f,
                    block_size=bs,
                    stream_bytes=w_t.bitstreams.numel(),
                )
                assert planned is not None
                assert planned.split_k > 1


@rdna4_mark
@pytest.mark.parametrize("rows", [1, 16])
def test_rdna4_wide_k_trellis_linear_uses_split_k_preparation(rows: int) -> None:
    torch.manual_seed(1409 + rows)
    out_f, (rtol, atol) = 128, tolerance(_BF16)
    for in_f, expect_split_k in ((18944, False), (36864, True)):
        w = make_weight(
            out_f, in_f, block_size=256, group_size=64, dtype=_BF16, device="cuda", seed=1410 + in_f
        )
        decoded = _decode_int8(w)
        x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.1
        bias = torch.randn(out_f, dtype=_BF16, device="cuda") * 0.05
        actual, launched = record_triton_launches(lambda x=x, w=w, b=bias: F.linear(x, w, b))
        assert ("convrot_int8_rotate_quantize_split_k_kernel" in launched) is expect_split_k
        assert ("convrot_int8_rotate_quantize_rows_kernel" in launched) is (not expect_split_k)
        if expect_split_k:
            assert "convrot_int8_quantize_split_k_rows_kernel" in launched
        torch.testing.assert_close(actual, F.linear(x, decoded, bias), rtol=rtol, atol=atol)


@rdna4_mark
@pytest.mark.parametrize(
    "spec",
    _spec_params(
        (
            ("unpadded-1024x512-m1-fast-bpr2", 1024, 512, 1, _K_GEMV, 1024),
            ("padded-2048x512-m1-fast-bpr2", 2048, 512, 1, _K_GEMV, 2304),
            ("padded-2048x512-m4-gemv", 2048, 512, 4, _K_GEMV, 2304),
            ("shallow-2048x512-above-gemv-wmma", 2048, 512, None, _K_GEMM, None),
            ("padded-4096x2048-m1-lds-gemv", 4096, 2048, 1, _K_LDS, 260),
            ("padded-4096x2048-m6-lds-gemv", 4096, 2048, 6, _K_LDS, 260),
            ("unpadded-6144x2048-m1-lds-gemv", 6144, 2048, 1, _K_LDS, 384),
            ("unpadded-6144x2048-m6-lds-gemv", 6144, 2048, 6, _K_LDS, 384),
        )
    ),
)
def test_gpu_rdna4_padded_grid_dispatch_and_int8_parity(
    monkeypatch: pytest.MonkeyPatch, spec: tuple[int, int, int | None, str, int | None]
) -> None:
    out_f, in_f, rows_opt, expected_k, expected_grid_n = spec
    if rows_opt is None:
        arch = amd_tuning.resolve_arch_tuning(AcceleratorTarget.from_device(torch.device("cuda")))
        assert arch is not None
        rows = arch.gemv_max_rows.limit + 1
    else:
        rows = rows_opt
    w, decoded = _make_var_pair(out_f, in_f, seed=1420 + out_f + rows)
    torch.manual_seed(1430 + rows)
    x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.1
    bias = torch.randn(out_f, dtype=_BF16, device="cuda") * 0.05

    captured_grids: list[tuple[str, tuple[int, ...]]] = []
    orig_run: Any = triton.runtime.JITFunction.run

    def _recording_run(self: object, *args: object, grid: object, **kwargs: object) -> object:
        name = getattr(getattr(self, "fn", None), "__name__", "")
        if isinstance(grid, tuple):
            captured_grids.append((str(name), tuple(int(g) for g in grid)))
        return orig_run(self, *args, grid=grid, **kwargs)

    monkeypatch.setattr(triton.runtime.JITFunction, "run", _recording_run)
    actual, launched = record_triton_launches(lambda: F.linear(x, w, bias))
    assert expected_k in launched
    if expected_grid_n is not None:
        gemv_grids = [g for name, g in captured_grids if name == expected_k]
        assert gemv_grids
        assert gemv_grids[-1][0] == expected_grid_n
    assert torch.equal(actual, F.linear(x, decoded, bias))


@rdna4_mark
@pytest.mark.parametrize(
    "spec",
    _spec_params(
        (
            ("wgp-scaled-256x8192-m1-bf16", 256, 8192, 1, _BF16, None),
            ("wgp-scaled-256x8192-m3-bf16", 256, 8192, 3, _BF16, None),
            ("wgp-scaled-256x8192-m5-bf16", 256, 8192, 5, _BF16, None),
            ("wgp-scaled-256x8192-m6-fp16", 256, 8192, 6, _FP16, None),
            ("wgp-scaled-256x8192-m6-fp32", 256, 8192, 6, _FP32, None),
            ("wgp-scaled-256x4096-m1-fp16", 256, 4096, 1, _FP16, None),
            ("wgp-scaled-256x4096-m4-fp32", 256, 4096, 4, _FP32, None),
            ("lds-512x4096-m1-bf16", 512, 4096, 1, _BF16, _K_LDS),
            ("wgp-scaled-256x3072-bpw3-bf16", 256, 3072, 1, _BF16, None),
            ("splitk-odd-n17-k2048-m2", 17, 2048, 2, _BF16, _K_SPLITK),
            ("splitk-64x14336-wk16-m1-bf16", 64, 14336, 1, _BF16, _K_SPLITK),
            ("splitk-128x8192-m3-bf16", 128, 8192, 3, _BF16, _K_SPLITK),
            ("splitk-128x8192-m6-bf16", 128, 8192, 6, _BF16, _K_SPLITK),
            ("lds-r1-768x4096-m1-bf16", 768, 4096, 1, _BF16, _K_LDS),
            ("lds-r1-768x4096-m3-bf16", 768, 4096, 3, _BF16, _K_LDS),
            ("lds-r1-768x4096-m4-fp16", 768, 4096, 4, _FP16, _K_LDS),
            ("lds-r1-768x4096-m5-bf16", 768, 4096, 5, _BF16, _K_LDS),
            ("lds-r1-768x4096-m6-bf16", 768, 4096, 6, _BF16, _K_LDS),
            ("lds-r1-768x4096-m6-fp16", 768, 4096, 6, _FP16, _K_LDS),
            ("lds-r1-768x4096-m6-fp32", 768, 4096, 6, _FP32, _K_LDS),
            ("lds-r2-odd-n2051-k1024-bf16", 2051, 1024, 1, _BF16, _K_LDS),
            ("lds-r1-odd-n765-k1024-m6-bf16", 765, 1024, 6, _BF16, _K_LDS),
            ("lds-r2-1024x3072-bpr12-bf16", 1024, 3072, 1, _BF16, _K_LDS),
            ("lds-r2-4096x4096-m1-bf16", 4096, 4096, 1, _BF16, _K_LDS),
            ("lds-r2-8192x2048-m1-fp32", 8192, 2048, 1, _FP32, _K_LDS),
            ("lds-r2-6144x2048-m6-bf16", 6144, 2048, 6, _BF16, _K_LDS),
            ("lds-r2-2048x8192-bpr32-m1-bf16", 2048, 8192, 1, _BF16, _K_LDS),
            ("lds-r2-2048x6144-bpr24-m1-bf16", 2048, 6144, 1, _BF16, _K_LDS),
            ("lds-bpr3-odd-n765-k768-m1", 765, 768, 1, _BF16, _K_LDS),
            ("lds-bpr10-k2560-m4", 2048, 2560, 4, _BF16, _K_LDS),
            ("lds-bpr15-odd-n1029-k3840-m6", 1029, 3840, 6, _FP16, _K_LDS),
            ("lds-bpr21-k5376-m4", 1024, 5376, 4, _BF16, _K_LDS),
            ("lds-bpr26-k6656-m1", 4640, 6656, 1, _BF16, _K_LDS),
            ("lds-bpr26-odd-n10001-r2-m1", 10001, 6656, 1, _BF16, _K_LDS),
            ("wave-bpr26-odd-n1029-m6", 1029, 6656, 6, _FP16, _K_GEMV),
            ("lds-large-n20480-k2560-m1", 20480, 2560, 1, _BF16, _K_LDS),
            ("lds-tiled-bpr33-rem1-k8448-m1", 1024, 8448, 1, _BF16, _K_LDS),
            ("lds-tiled-bpr49-h2-rem1-k12544-m1", 1024, 12544, 1, _BF16, _K_LDS),
            ("lds-tiled-bpr51-h2-k13056-m1", 1024, 13056, 1, _BF16, _K_LDS),
            ("lds-tiled-bpr56-k14336-m4", 1024, 14336, 4, _BF16, _K_LDS),
            ("lds-tiled-bpr64-rem0-k16384-m1", 1024, 16384, 1, _BF16, _K_LDS),
            ("lds-tiled-bpr78-odd-n1029-k19968-m1", 1029, 19968, 1, _BF16, _K_LDS),
            ("lds-tiled-bpr78-k19968-m4-fp32", 1024, 19968, 4, _FP32, _K_LDS),
            ("wave-bpr78-k19968-m6", 1024, 19968, 6, _BF16, _K_GEMV),
            ("splitk-gen-bpr26-n128-m1", 128, 6656, 1, _BF16, _K_SPLITK),
            ("splitk-gen-bpr78-n128-m4", 128, 19968, 4, _BF16, _K_SPLITK),
            ("splitk-gen-bpr78-n256-m6", 256, 19968, 6, _BF16, _K_SPLITK),
        )
    ),
)
def test_gpu_rdna4_multiwarp_prepared_gemv_bit_exact_parity(
    spec: tuple[int, int, int, torch.dtype, str | None],
) -> None:
    out_f, in_f, rows, dtype, expected_k_opt = spec
    w, decoded = _make_var_pair(out_f, in_f, dtype=dtype, seed=1600 + out_f + in_f + rows)
    torch.manual_seed(1620 + rows)
    x = torch.randn(rows, in_f, dtype=dtype, device="cuda") * 0.1
    prepared = prepare_input(x, w)
    if expected_k_opt is None:
        num_wgps = torch.cuda.get_device_properties(x.device).multi_processor_count
        lds_ok = amd_tuning.lds_gemv_supported(in_f // 256, rows)
        expected_k = _K_LDS if (lds_ok and out_f >= num_wgps * 12) else _K_SPLITK
    else:
        expected_k = expected_k_opt

    for bias in _bias_variants(out_f, dtype, scale=0.05):
        actual, launched = record_triton_launches(lambda b=bias: linear(prepared, w, b))
        assert launched == [expected_k], launched
        _assert_int8_parity(actual, F.linear(x, decoded, bias), dtype)


@rdna4_mark
def test_gpu_rdna4_multiwarp_prepared_edge_cases_and_fallback() -> None:
    # 1. Non-zero row_offsets[0] slice invariance on Split-K, whole-LDS (bpr=26), and tiled LDS.
    for out_f, in_f, expected_k, sl_start, sl_end in (
        (128, 8192, _K_SPLITK, 13, 109),
        (128, 6656, _K_SPLITK, 11, 97),
        (2048, 4096, _K_LDS, 19, 1061),
        (2048, 6656, _K_LDS, 17, 1043),
        (1024, 19968, _K_LDS, 15, 783),
    ):
        w, decoded = _make_var_pair(out_f, in_f, seed=1650 + out_f)
        bias = torch.randn(out_f, dtype=_BF16, device="cuda") * 0.05
        x = torch.randn(2, in_f, dtype=_BF16, device="cuda") * 0.1
        prep = prepare_input(x, w)
        ref = F.linear(x, decoded, bias)

        full_out, full_launched = record_triton_launches(
            lambda p=prep, w=w, b=bias: linear(p, w, b)
        )
        assert full_launched == [expected_k]
        assert torch.equal(full_out, ref)
        sliced = _slice_trellis_rows(w, sl_start, sl_end)
        sl_out, sl_launched = record_triton_launches(
            lambda p=prep, s=sliced, b=bias[sl_start:sl_end]: linear(p, s, b)
        )
        assert sl_launched == [expected_k]
        assert torch.equal(sl_out, ref[:, sl_start:sl_end])

    # 2. 4B-aligned bitstream falls back to 1-warp GEMV; 2B-aligned block_scales stays on Split-K.
    for out_f, in_f, shift_bs, offset, mod, expected_k, seed in (
        (256, 4096, True, 4, 8, _K_GEMV, 1688),
        (128, 8192, False, 2, 4, _K_SPLITK, 1689),
    ):
        base = _make_var_weight(out_f, in_f, seed=seed)
        src = base.bitstreams if shift_bs else base.block_scales
        shifted = torch.zeros(src.numel() + offset, dtype=torch.uint8, device="cuda")[
            offset:
        ].view_as(src)
        shifted.copy_(src)
        assert shifted.data_ptr() % mod == offset
        w_mis = ConvRotTrellisTensor.from_quantized(
            shifted if shift_bs else base.bitstreams,
            base.block_scales if shift_bs else shifted,
            base.scale,
            base.row_offsets,
            block_size=256,
            group_size=256,
            logical_dtype=_BF16,
        )
        prep = prepare_input(torch.randn(1, in_f, dtype=_BF16, device="cuda") * 0.1, w_mis)
        out_m, launched_m = record_triton_launches(lambda p=prep, w=w_mis: linear(p, w))
        assert launched_m == [expected_k]
        assert torch.equal(out_m, linear(prep, base))

    # 3. Native uniform row_offsets=None parity across whole-LDS, tiled-LDS, and Split-K.
    for out_f, in_f, rows_u, expected_k in (
        (1029, 6656, 4, _K_LDS),
        (1024, 19968, 4, _K_LDS),
        (128, 19968, 4, _K_SPLITK),
    ):
        w_u = make_weight(
            out_f,
            in_f,
            block_size=256,
            group_size=256,
            dtype=_BF16,
            device="cuda",
            bytes_per_block=128,
            uniform_2d=True,
            seed=1695 + out_f + in_f,
        )
        assert w_u.row_offsets is None
        x_u = torch.randn(rows_u, in_f, dtype=_BF16, device="cuda") * 0.1
        prep_u = prepare_input(x_u, w_u)
        out_u, launched_u = record_triton_launches(lambda p=prep_u, w=w_u: linear(p, w))
        assert launched_u == [expected_k]
        assert torch.equal(out_u, F.linear(x_u, _decode_int8(w_u)))


@rdna4_mark
def test_gpu_rdna4_multiwarp_multi_proj_compile_and_hip_graph() -> None:
    # 1. Sibling linear_projections (multi-LDS): mixed biases and odd sizes across M=1..8.
    for ns, in_f, rows, bias_flags in (
        ((4096, 512, 512), 2048, 1, (True, False, True)),
        ((517, 1031, 259), 2048, 1, (True, False, False)),
        ((4096, 4096, 2048), 2048, 1, (False, True, False)),
        ((2048, 2048), 4096, 3, (True, True)),
        ((4096, 512, 512), 2048, 5, (True, False, True)),
        ((4096, 4096, 2048), 2048, 6, (False, True, False)),
        ((2048, 2048), 4096, 8, (True, True)),
        ((10240, 10240), 6656, 1, (True, False)),
        ((2048, 2048), 6656, 4, (True, True)),
        ((1024, 1029), 19968, 1, (False, True)),
        ((1024, 1024), 19968, 4, (True, True)),
    ):
        pairs = [_make_var_pair(n_i, in_f, seed=1700 + in_f + n_i + i) for i, n_i in enumerate(ns)]
        bs: list[torch.Tensor | None] = [
            (torch.randn(n_i, dtype=_BF16, device="cuda") * 0.05 if flag else None)
            for n_i, flag in zip(ns, bias_flags, strict=True)
        ]
        x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.1
        projs = [(w, b_i) for (w, _), b_i in zip(pairs, bs, strict=True)]
        outs, launched = record_triton_launches(lambda x=x, ps=projs: linear_projections(x, ps))
        assert _K_MULTI_LDS in launched, launched
        for out, (_, dec), b_i in zip(outs, pairs, bs, strict=True):
            assert torch.equal(out, F.linear(x, dec, b_i))

    # 2. Dynamic compile across M=1,2,4,6 and HIP graph replay on Split-K & LDS at M=1,6.
    w_sk, dec_sk = _make_var_pair(256, 8192, seed=1750)
    w_lds, dec_lds = _make_var_pair(2048, 4096, seed=1751)
    bias_lds = torch.randn(2048, dtype=_BF16, device="cuda") * 0.05

    def _prep_lds(t: torch.Tensor) -> torch.Tensor:
        return linear(prepare_input(t, w_lds), w_lds, bias_lds)

    _assert_dynamic_compile_single_graph(_prep_lds, (2, 4, 6), in_f=4096)
    for rows_g in (1, 6):
        for w_g, dec_g, bias_g, in_f in (
            (w_sk, dec_sk, None, 8192),
            (w_lds, dec_lds, bias_lds, 4096),
        ):

            def _run_prep(
                t: torch.Tensor, w: ConvRotTrellisTensor = w_g, b: torch.Tensor | None = bias_g
            ) -> torch.Tensor:
                return linear(prepare_input(t, w), w, b)

            def _run_ref(
                t: torch.Tensor, d: ConvRotInt8Tensor = dec_g, b: torch.Tensor | None = bias_g
            ) -> torch.Tensor:
                return F.linear(t, d, b)

            _assert_hip_graph_replay(
                _run_prep, _run_ref, rows_g, w_g.shape[0], in_f, seed_base=1770 + in_f + rows_g * 10
            )


@rdna4_mark
def test_gpu_rdna4_padded_grid_compile_and_hip_graph() -> None:
    out_f, in_f = 2048, 512
    w = _make_var_weight(out_f, in_f, seed=1450)
    bias = torch.randn(out_f, dtype=_BF16, device="cuda") * 0.05

    def _lin(t: torch.Tensor) -> torch.Tensor:
        return F.linear(t, w, bias)

    _assert_dynamic_compile_single_graph(_lin, (2, 4, 8), in_f=in_f, exact=False)
    _assert_hip_graph_replay(_lin, _lin, 1, out_f, in_f, seed_base=1460)


@rdna4_mark
def test_gpu_rdna4_gluon_w8a8_compile_and_hip_graph() -> None:
    """Verify dynamic compile across GEMV/Split-K/GEMM tiles and HIP Graph replay."""
    w_narrow, dec_narrow = _make_var_pair(256, 4096, seed=1810)
    bias_narrow = torch.randn(256, dtype=_BF16, device="cuda") * 0.05

    def _narrow_prep(t: torch.Tensor) -> torch.Tensor:
        return linear(prepare_input(t, w_narrow), w_narrow, bias_narrow)

    _assert_dynamic_compile_single_graph(_narrow_prep, (4, 16, 48, 128, 256, 512), in_f=4096)
    _assert_hip_graph_replay(
        _narrow_prep,
        lambda t: F.linear(t, dec_narrow, bias_narrow),
        48,
        256,
        4096,
        seed_base=1820,
    )

    w_uni = make_weight(
        2048,
        4096,
        block_size=256,
        group_size=256,
        dtype=_BF16,
        device="cuda",
        bytes_per_block=144,
        uniform_2d=True,
        seed=1830,
    )
    dec_uni = _decode_int8(w_uni)
    bias_uni = torch.randn(2048, dtype=_BF16, device="cuda") * 0.05
    # Exercise (64, 64), (128, 64), and (256, 64) palette tiles live on GPU + HIP Graph replay.
    for rows_uni in (64, 128):
        x_uni = torch.randn(rows_uni, 4096, dtype=_BF16, device="cuda") * 0.1
        actual_uni, launched_uni = record_triton_launches(
            lambda x=x_uni: linear(prepare_input(x, w_uni), w_uni, bias_uni)
        )
        assert _K_GEMM in launched_uni
        assert torch.equal(actual_uni, F.linear(x_uni, dec_uni, bias_uni))
    _assert_hip_graph_replay(
        lambda t: linear(prepare_input(t, w_uni), w_uni, bias_uni),
        lambda t: F.linear(t, dec_uni, bias_uni),
        256,
        2048,
        4096,
        seed_base=1840,
    )


@rdna4_mark
def test_gpu_rdna4_gluon_w8a8_k_stagger_bit_exact() -> None:
    """Verify bit-exact parity across all RDNA4 K-stagger bucket tiers, block sizes, and Split-K."""
    # Covers k_shift=0 (<8*step), 8/16/32-bucket (K=2048..8448), odd n_blks, num_stages=1/2
    # (M=16/64/256/512), k_chunks=1/2/4 (512x128 uses bk=64), Split-K (M=16, N=4096 -> sk=2,
    # bps=9/17 -> 8/16 buckets), uniform 2-D, and variable-row across bs=64/128/256.
    cases: tuple[tuple[int, int, int, int, bool, int], ...] = (
        (7, 1031, 1024, 256, False, 1899),
        (8, 2048, 2048, 256, True, 1900),
        (16, 1031, 1024, 256, False, 1901),
        (64, 1031, 2304, 256, False, 1902),
        (64, 1024, 2304, 256, True, 1903),
        (16, 4096, 4352, 256, False, 1904),
        (256, 517, 4352, 256, True, 1905),
        (16, 4096, 8448, 256, False, 1906),
        (64, 1024, 8192, 256, True, 1907),
        (512, 4096, 2048, 256, False, 1908),
        (512, 4096, 2304, 256, True, 1909),
        (768, 2048, 2048, 256, False, 1916),
        (1024, 2048, 2048, 256, True, 1917),
        (64, 517, 2176, 128, False, 1910),
        (256, 1031, 2176, 128, False, 1911),
        (64, 517, 4224, 128, True, 1912),
        (64, 517, 2048, 64, False, 1913),
        (256, 1031, 2048, 64, True, 1914),
        (64, 517, 4160, 64, True, 1915),
    )
    arch = amd_tuning.resolve_arch_tuning(AcceleratorTarget.from_device(torch.device("cuda")))
    assert arch is not None
    for rows, out_f, in_f, bs, uniform_2d, seed in cases:
        if arch.gemv_max_rows.allows(rows) or not arch.gemm_max_rows.allows(rows):
            continue
        gs = 256 if bs == 256 else 64
        if uniform_2d:
            w = make_weight(
                out_f,
                in_f,
                block_size=bs,
                group_size=gs,
                dtype=_BF16,
                device="cuda",
                bytes_per_block=bs // 2,
                uniform_2d=True,
                seed=seed,
            )
        else:
            w = make_weight(
                out_f,
                in_f,
                block_size=bs,
                group_size=gs,
                dtype=_BF16,
                device="cuda",
                row_widths=variable_row_widths(out_f, bs),
                seed=seed,
            )
        dec = _decode_int8(w)
        torch.manual_seed(seed + 100)
        x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.1
        bias = torch.randn(out_f, dtype=_BF16, device="cuda") * 0.05
        actual, launched = record_triton_launches(
            lambda x=x, w=w, b=bias: linear(prepare_input(x, w), w, b)
        )
        assert _K_GEMM in launched, f"expected {_K_GEMM} for {(rows, out_f, in_f, bs)}: {launched}"
        assert torch.equal(actual, F.linear(x, dec, bias)), (
            f"bit-exact mismatch for {(rows, out_f, in_f, bs, uniform_2d)}"
        )


@rdna4_mark
def test_gpu_rdna4_multi_gemm_parity_compile_and_hip_graph() -> None:
    """Verify RDNA4 fused Trellis multi-GEMM parity, dynamic compile, and Split-K HIP Graph."""
    arch = amd_tuning.resolve_arch_tuning(AcceleratorTarget.from_device(torch.device("cuda")))
    assert arch is not None
    # Covers Split-K, unsplit + accumulator_seed (2048x2 x 4096 @ M=64), uniform/var, odd N,
    # mixed bias, and gfx1201 non-LDS M=8 -> multi-GEMM (gated by gemv_max_rows on gfx1200).
    p4_rows = (8, 16) if arch.gemv_max_rows.limit < 8 else (9, 16)
    for ns, in_f, bs, uniform_2d, bias_flags, rows_list in (
        ((517, 131, 259), 2048, 256, False, (True, False, True), (9, 16, 33)),
        ((256, 512, 128, 384), 2048, 128, True, (False, True, False, True), p4_rows),
        ((256, 256), 8192, 256, False, (True, False), (9, 16, 64)),
        ((2048, 2048), 4096, 256, False, (True, False), (64,)),
    ):
        gs = 256 if bs == 256 else 64
        pairs = []
        for i, nf in enumerate(ns):
            w = make_weight(
                nf,
                in_f,
                block_size=bs,
                group_size=gs,
                dtype=_BF16,
                device="cuda",
                bytes_per_block=(bs // 2) if uniform_2d else None,
                row_widths=None if uniform_2d else variable_row_widths(nf, bs),
                uniform_2d=uniform_2d,
                seed=1950 + i * 29 + nf,
            )
            pairs.append((w, _decode_int8(w)))
        bs_list: list[torch.Tensor | None] = [
            (torch.randn(nf, dtype=_BF16, device="cuda") * 0.05 if flag else None)
            for nf, flag in zip(ns, bias_flags, strict=True)
        ]
        projs = [(w, b_i) for (w, _), b_i in zip(pairs, bs_list, strict=True)]
        for rows in rows_list:
            x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.1
            outs, launched = record_triton_launches(lambda x=x, ps=projs: linear_projections(x, ps))
            assert launched.count(_K_MULTI_GEMM) == 1, (ns, rows, launched)
            assert _K_GEMM not in launched, (ns, rows, launched)
            for out, (_, dec), b_i in zip(outs, pairs, bs_list, strict=True):
                assert torch.equal(out, F.linear(x, dec, b_i)), (ns, rows)

    # Dynamic compile across GEMV -> multi-GEMM and Split-K HIP Graph multi-step replay.
    pairs_g = [_make_var_pair(256, 8192, seed=1990 + i) for i in range(2)]
    ws_g = [w for w, _ in pairs_g]
    bs_g: list[torch.Tensor | None] = [torch.randn(256, dtype=_BF16, device="cuda") * 0.05, None]
    projs_g = list(zip(ws_g, bs_g, strict=True))

    counter = CompileCounterWithBackend("eager")
    compiled = torch.compile(
        lambda t: linear_projections(t, projs_g), backend=counter, fullgraph=True, dynamic=True
    )
    with torch.inference_mode():
        for rows in (3, 6, 9, 16, 32, 1):
            x_d = torch.randn(rows, 8192, dtype=_BF16, device="cuda") * 0.1
            outs_c, launched_c = record_triton_launches(lambda t=x_d: compiled(t))
            if rows > arch.gemv_max_rows.limit:
                assert _K_MULTI_GEMM in launched_c, (rows, launched_c)
            for out_c, (_, dec), b_i in zip(outs_c, pairs_g, bs_g, strict=True):
                assert torch.equal(out_c, F.linear(x_d, dec, b_i)), rows
            if rows == 32:
                assert counter.frame_count == 1

    x_buf = torch.randn(16, 8192, dtype=_BF16, device="cuda") * 0.1
    _ = linear_projections(x_buf, projs_g)
    torch.cuda.synchronize()
    workspace = GraphWorkspace(x_buf.device)
    graph = torch.cuda.CUDAGraph()
    with workspace, torch.cuda.graph(graph):
        cg_outs = linear_projections(x_buf, projs_g)
    for step in range(4):
        torch.manual_seed(2010 + step)
        x_buf.copy_(torch.randn(16, 8192, dtype=_BF16, device="cuda") * 0.1)
        graph.replay()
        torch.cuda.synchronize()
        for cg_out, (_, dec), b_i in zip(cg_outs, pairs_g, bs_g, strict=True):
            assert torch.equal(cg_out, F.linear(x_buf, dec, b_i)), step
