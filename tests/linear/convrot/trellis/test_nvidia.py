"""Cross-vendor and NVIDIA GPU linear and CUDA-graph tests for ``ConvRotTrellisTensor``."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from typing import Any

import pytest
import torch
from _accelerators import (
    convrot_int8_w8a8_available,
    exact_sm120_available,
    rdna4_available,
    sm80_plus_available,
)
from _trellis_fixtures import decode_trellis_to_int8
from _triton_inspection import capture_triton_launches, record_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import GraphWorkspace, Norm, linear, linear_projections, prepare_input
from piper_kernels.ops._linear.convrot.trellis import reference as trellis_reference
from piper_kernels.ops._linear.convrot.trellis._nvidia import tuning as nvidia_tuning
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

from ._helpers import (
    assert_gpu_small_batch_matches,
    convrot_int8_mark,
    gpu_mark,
    make_trellis_inputs,
    make_weight,
    multi_gpu_mark,
    plan_nvidia_gemm,
    plan_nvidia_gemv,
    sm80_plus_mark,
    tolerance,
    variable_row_widths,
)

pytestmark = [pytest.mark.gpu, gpu_mark]
_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_GEMM_KERNEL = "trellis_w8a8_gemm_nvidia_kernel"
_MULTI_GEMM_KERNEL = "trellis_w8a8_multi_gemm_nvidia_kernel"
_GEMV_KERNEL = "trellis_dp4a_w8a8_gemv_nvidia_kernel"


def _spec_params(rows: Iterable[tuple[Any, ...]]) -> list[object]:
    return [pytest.param(row[1:], id=row[0]) for row in rows]


def _gpu_weight(
    out_f: int,
    in_f: int,
    *,
    bs: int = 256,
    gs: int = 256,
    dtype: torch.dtype = _BF16,
    bpb: int | None = None,
    var: bool = False,
    device: str = "cuda",
    seed: int = 101,
) -> ConvRotTrellisTensor:
    return make_weight(
        out_f,
        in_f,
        block_size=bs,
        group_size=gs,
        dtype=dtype,
        device=device,
        bytes_per_block=bpb,
        row_widths=variable_row_widths(out_f, bs) if var else None,
        seed=seed,
    )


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


def _cpu_trellis_ref(
    x: torch.Tensor, w: ConvRotTrellisTensor, bias: torch.Tensor | None
) -> torch.Tensor:
    assert w.row_offsets is not None
    return trellis_reference.linear_w8a8(
        x.cpu(),
        w.bitstreams.cpu(),
        w.block_scales.cpu(),
        w.scale.cpu(),
        w.row_offsets.cpu(),
        None if bias is None else bias.cpu(),
        w.block_size,
        w.group_size,
    )


def _make_gpu_trellis_and_int8(
    out_f: int,
    in_f: int,
    *,
    bs: int,
    gs: int,
    dtype: torch.dtype = _BF16,
    bpb: int | None = None,
    row_widths: list[int] | None = None,
    extreme_scales: bool = False,
    seed: int = 101,
) -> tuple[
    ConvRotTrellisTensor,
    ConvRotInt8Tensor,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    bs_t, sc, scale, off = make_trellis_inputs(
        out_f, in_f, block_size=bs, bytes_per_block=bpb, row_widths=row_widths, seed=seed
    )
    if extreme_scales:
        sc[0, 0], sc[-1, -1] = 0, 255
    gpu = (bs_t.cuda(), sc.cuda(), scale.cuda(), off.cuda())
    return (
        ConvRotTrellisTensor.from_quantized(
            *gpu, block_size=bs, group_size=gs, logical_dtype=dtype
        ),
        decode_trellis_to_int8(*gpu, block_size=bs, group_size=gs, logical_dtype=dtype),
        (bs_t, sc, scale, off),
    )


def _slice_trellis_rows(
    w: ConvRotTrellisTensor, start: int, end: int, cpu_row_offsets: torch.Tensor
) -> ConvRotTrellisTensor:
    plan = w.row_slice_plan(start, end, cpu_slots={"row_offsets": cpu_row_offsets})
    tensors, _ = w.as_storage()
    slots = {
        name: (
            tensors[name]
            if span is None
            else tensors[name]
            .reshape(-1)
            .narrow(0, span.offset, math.prod(span.shape))
            .view(span.shape)
        )
        for name, span in plan.slots.items()
    }
    sliced = ConvRotTrellisTensor.from_storage(slots, plan.metadata)
    assert sliced.row_offsets is not None
    assert int(sliced.row_offsets[0].item()) > 0
    return sliced


def _assert_nvidia_splitk_launch(
    launched: list[str],
    device: torch.device,
    rows: int,
    *,
    out_features: int,
    in_features: int,
    block_size: int,
    stream_bytes: int,
    require_splitk: bool = False,
    gemm: bool = False,
) -> None:
    if not exact_sm120_available():
        return
    planned = (plan_nvidia_gemm if gemm else plan_nvidia_gemv)(
        AcceleratorTarget.from_device(device),
        int(torch.cuda.get_device_properties(device).multi_processor_count),
        rows,
        out_features=out_features,
        in_features=in_features,
        block_size=block_size,
        stream_bytes=stream_bytes,
    )
    assert not require_splitk or (planned is not None and planned.split_k > 1)
    assert "int8_splitk_reduce_kernel" not in launched


def _assert_close_or_eq(got: torch.Tensor, exp: torch.Tensor, *, exact: bool) -> None:
    if exact:
        assert torch.equal(got, exp)
    else:
        torch.testing.assert_close(got, exp, rtol=1e-2, atol=1e-2)


def _assert_dynamic_compile_single_graph(
    w: ConvRotTrellisTensor,
    ref_w: ConvRotInt8Tensor | ConvRotTrellisTensor,
    bias: torch.Tensor,
    row_counts: Sequence[int],
    *,
    in_f: int,
    exact: bool = True,
    input_scale: float = 0.05,
) -> None:
    torch.compiler.reset()
    try:
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(
            lambda inp: F.linear(inp, w, bias), backend=counter, fullgraph=True, dynamic=True
        )
        for rows in row_counts:
            x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * input_scale
            torch._dynamo.mark_dynamic(x, 0)
            _assert_close_or_eq(compiled(x), F.linear(x, ref_w, bias), exact=exact)
        assert counter.frame_count == 1
        x1 = torch.randn(1, in_f, dtype=_BF16, device="cuda") * input_scale
        _assert_close_or_eq(compiled(x1), F.linear(x1, ref_w, bias), exact=exact)
    finally:
        torch.compiler.reset()


def _assert_cuda_graph_linear_replay(
    w: ConvRotTrellisTensor,
    ref_w: ConvRotInt8Tensor | ConvRotTrellisTensor,
    bias: torch.Tensor,
    rows: int,
    in_f: int,
    *,
    seed_base: int,
    steps: int = 1,
    exact: bool = True,
    input_scale: float = 0.05,
    on_warmup: Callable[[list[str]], None] | None = None,
) -> None:
    static_x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * input_scale
    static_out = torch.full((rows, w.shape[0]), float("nan"), dtype=_BF16, device="cuda")
    if on_warmup is not None:
        on_warmup(record_triton_launches(lambda: F.linear(static_x, w, bias))[1])
    else:
        F.linear(static_x, w, bias)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out.copy_(F.linear(static_x, w, bias))
    for step in range(steps):
        torch.manual_seed(seed_base + step)
        static_x.copy_(torch.randn(rows, in_f, dtype=_BF16, device="cuda") * input_scale)
        graph.replay()
        _assert_close_or_eq(static_out, F.linear(static_x, ref_w, bias), exact=exact)


def _assert_misaligned_bitstream_rejected(
    out_f: int, in_f: int, *, bs: int, gs: int, bpb: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bs_t, sc, scale, off = make_trellis_inputs(
        out_f, in_f, block_size=bs, bytes_per_block=bpb, seed=seed
    )
    raw = torch.zeros(bs_t.numel() + 16, dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="storage offset must be 4-byte aligned"):
        ConvRotTrellisTensor.from_quantized(
            raw[1 : 1 + bs_t.numel()],
            sc.cuda(),
            scale.cuda(),
            off.cuda(),
            block_size=bs,
            group_size=gs,
            logical_dtype=_BF16,
        )
    return bs_t, sc, scale, off


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
@pytest.mark.parametrize("block_size", [256, 128], ids=["bs256", "bs128"])
def test_gpu_dequantize_matches_cpu_reference(variable_rows: bool, block_size: int) -> None:
    row_widths = variable_row_widths(16, block_size) if variable_rows else None
    w_t, w_i8, cpu_parts = _make_gpu_trellis_and_int8(
        16, block_size * 4, bs=block_size, gs=16, row_widths=row_widths, seed=303
    )
    w_cpu = ConvRotTrellisTensor.from_quantized(*cpu_parts, block_size=block_size, group_size=16)
    torch.testing.assert_close(
        w_t.dequantize(_FP32).cpu(), w_cpu.dequantize(_FP32), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(
        w_t.t().dequantize(_FP32).cpu(), w_cpu.t().dequantize(_FP32), rtol=1e-5, atol=1e-5
    )
    torch.testing.assert_close(w_t.dequantize(_FP32), w_i8.dequantize(_FP32), rtol=0, atol=0)


@pytest.mark.parametrize(
    "spec",
    [
        (77, _BF16, 1, None, 400),
        (77, _FP16, 1, _FP32, 400),
        (77, _FP32, 2, None, 400),
        (77, _BF16, 2, _FP32, 400),
        (77, _FP16, 3, None, 400),
        (77, _FP32, 3, _FP32, 400),
        (77, _BF16, 4, _FP32, 400),
        (77, _FP16, 4, None, 400),
        (128, _BF16, 1, _BF16, 420),
        (128, _FP16, 2, _FP16, 420),
        (128, _FP32, 3, _FP32, 420),
        (128, _BF16, 4, _BF16, 420),
        (128, _FP16, 1, _FP16, 420),
        (128, _FP32, 4, _FP32, 420),
    ],
)
def test_gpu_small_batch_w8a8_gemv_matches_reference(
    spec: tuple[int, torch.dtype, int, torch.dtype | None, int],
) -> None:
    out_f, dtype, rows, bias_dt, seed_base = spec
    w = _gpu_weight(out_f, 512, dtype=dtype, bpb=144, seed=seed_base + rows)
    torch.manual_seed(seed_base + rows)
    x = torch.randn(rows, 512, dtype=dtype, device="cuda") * 0.1
    bias = None if bias_dt is None else torch.randn(out_f, dtype=bias_dt, device="cuda")
    assert_gpu_small_batch_matches(x, w, bias)


@pytest.mark.parametrize(
    "spec",
    _spec_params(
        (
            ("aligned-m1-2.0bpw", 256, 512, 256, 256, 64, False, 1),
            ("aligned-m4-2.0bpw", 256, 512, 256, 256, 64, False, 4),
            ("aligned-m1-6.0bpw", 256, 512, 256, 256, 192, False, 1),
            ("aligned-m4-6.0bpw", 256, 512, 256, 256, 192, False, 4),
            ("aligned-m4-bs128-var", 192, 2688, 128, 16, None, True, 4),
            ("aligned-m4-bs256-var-large-n", 4101, 256, 256, 64, None, True, 4),
            ("aligned-m4-splitk-n64-k65536", 64, 65536, 256, 256, 144, False, 4),
            ("strided-2.0bpw", 128, 512, 256, 256, 64, False, None),
            ("strided-3.5bpw-tail", 301, 512, 256, 64, 112, False, None),
            ("strided-5.5bpw", 128, 512, 256, 256, 176, False, None),
            ("strided-bs128-variable", 96, 2688, 128, 16, None, True, None),
            ("strided-bs16-4bpw", 64, 64, 16, 16, 8, False, None),
            ("strided-bs16", 64, 64, 16, 16, 12, False, None),
            ("strided-splitk-n64-k65536", 64, 65536, 256, 256, 144, False, None),
        )
    ),
)
def test_gpu_gemv_rates_var_nonpow2_and_splitk(
    spec: tuple[int, int, int, int, int | None, bool, int | None],
) -> None:
    out_f, in_f, bs, gs, bpb, var_rows, rows = spec
    w = _gpu_weight(
        out_f, in_f, bs=bs, gs=gs, bpb=bpb, var=var_rows, seed=501 if rows is None else 520 + rows
    )
    if rows is not None:
        assert w.bitstreams.numel() % 4 == 0
        torch.manual_seed(520 + rows)
        assert_gpu_small_batch_matches(
            torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.05,
            w,
            torch.randn(out_f, dtype=_BF16, device="cuda"),
        )
        return
    torch.manual_seed(502)
    x_full = torch.randn(4, 2 * in_f, dtype=_BF16, device="cuda")[..., ::2] * 0.05
    bias = torch.randn(out_f, dtype=_BF16, device="cuda")
    for active_bias in (bias, None) if in_f >= 65536 else (bias,):
        for x in (x_full[0], x_full.view(2, 2, in_f)):
            assert_gpu_small_batch_matches(x, w, active_bias)


def test_gpu_xmul4_false_tail_and_splitk_odd_n() -> None:
    rtol, atol = tolerance(_BF16)
    bs_x, sc_x, scale_x, off_x = _assert_misaligned_bitstream_rejected(
        77, 256, bs=16, gs=16, bpb=12, seed=540
    )
    w_odd = ConvRotTrellisTensor.from_quantized(
        bs_x.cuda(),
        sc_x.cuda(),
        scale_x.cuda(),
        off_x.cuda(),
        block_size=16,
        group_size=16,
        logical_dtype=_BF16,
    )
    bias_x = torch.randn(77, dtype=_BF16, device="cuda")
    for rows in (1, 4):
        torch.manual_seed(541 + rows)
        assert_gpu_small_batch_matches(
            torch.randn(rows, 256, dtype=_BF16, device="cuda") * 0.1, w_odd, bias_x
        )

    w_tail = _gpu_weight(77, 16, bs=16, gs=16, bpb=12, seed=545)
    assert w_tail.bitstreams.numel() % 4 == 0
    bias_tail = torch.randn(77, dtype=_BF16, device="cuda")
    for rows in (1, 4, 8):
        torch.manual_seed(546 + rows)
        x = torch.randn(rows, 16, dtype=_BF16, device="cuda") * 0.1
        torch.testing.assert_close(
            F.linear(x, w_tail, bias_tail).cpu(),
            _cpu_trellis_ref(x, w_tail, bias_tail),
            rtol=max(rtol, 2e-2),
            atol=max(atol, 5e-3),
        )

    w_sk = _gpu_weight(65, 65536, bpb=144, seed=550)
    torch.manual_seed(551)
    x_sk, bias_sk = (
        torch.randn(8, 65536, dtype=_BF16, device="cuda") * 0.05,
        torch.randn(65, dtype=_BF16, device="cuda"),
    )
    if convrot_int8_w8a8_available(x_sk.device):
        assert torch.equal(
            F.linear(x_sk, w_sk, bias_sk), F.linear(x_sk, _decode_int8(w_sk), bias_sk)
        )


@convrot_int8_mark
@pytest.mark.parametrize(
    ("rows", "variable_rows", "dtype"),
    [
        (5, False, _BF16),
        (5, True, _FP16),
        (8, False, _FP32),
        (8, True, _BF16),
        (9, False, _FP16),
        (9, True, _FP32),
        (16, False, _BF16),
        (16, True, _FP16),
        (32, False, _FP32),
        (64, True, _BF16),
    ],
)
def test_gpu_large_batch_w8a8_prefill_matches_int8(
    rows: int, variable_rows: bool, dtype: torch.dtype
) -> None:
    bs, out_f, in_f, gs = (128, 160, 384, 16) if variable_rows else (256, 320, 512, 256)
    w_t, w_i8, _ = _make_gpu_trellis_and_int8(
        out_f,
        in_f,
        bs=bs,
        gs=gs,
        dtype=dtype,
        row_widths=variable_row_widths(out_f, bs) if variable_rows else None,
        seed=600 + rows,
    )
    torch.manual_seed(600 + rows)
    x, bias = (
        torch.randn(rows, in_f, dtype=dtype, device="cuda") * 0.1,
        torch.randn(out_f, dtype=_FP32, device="cuda"),
    )
    rtol, atol = tolerance(dtype)
    for active_bias in (None, bias):
        actual = F.linear(x, w_t, active_bias)
        assert torch.equal(actual, F.linear(x, w_i8, active_bias))
        torch.testing.assert_close(
            actual.cpu(),
            _cpu_trellis_ref(x, w_t, active_bias),
            rtol=max(rtol, 2e-2),
            atol=max(atol, 5e-3),
        )


@convrot_int8_mark
@pytest.mark.parametrize(
    "spec",
    _spec_params(
        (
            ("m16-32mib", 16, 9000, 4096),
            ("m1024-64mib", 1024, 9000, 4096),
            ("m256-widek", 256, 4096, 8448),
            ("m512-64mib-sm120", 512, 8192, 8192),
        )
    ),
)
@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
def test_gpu_large_batch_w8a8_multi_chunk_matches_int8(
    spec: tuple[int, int, int], variable_rows: bool
) -> None:
    rows, out_f, in_f = spec
    w_t, w_i8, _ = _make_gpu_trellis_and_int8(
        out_f,
        in_f,
        bs=256,
        gs=256,
        row_widths=variable_row_widths(out_f, 256) if variable_rows else None,
        seed=707 + rows,
    )
    torch.manual_seed(708 + rows)
    x, bias = (
        torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.05,
        torch.randn(out_f, dtype=_BF16, device="cuda"),
    )
    assert torch.equal(F.linear(x, w_t, bias), F.linear(x, w_i8, bias))


def _run_sm80_trellis_kernel_case(
    spec: tuple[int, int, int, int, int | None, bool, torch.dtype, bool], *, gemm: bool
) -> None:
    rows, out_f, in_f, bs, bpb, var_rows, dtype, splitk = spec
    row_widths = (
        variable_row_widths(out_f, bs, max_bytes=None if gemm else bpb) if var_rows else None
    )
    w_seed = (900 if gemm else 970) + rows + bs + int(splitk) + int(var_rows) * (17 if gemm else 31)
    w_t, w_i8, (_, _, _, row_offsets) = _make_gpu_trellis_and_int8(
        out_f,
        in_f,
        bs=bs,
        gs=256 if bs == 256 else 64,
        dtype=dtype,
        bpb=bpb if gemm or not var_rows else None,
        row_widths=row_widths,
        extreme_scales=True,
        seed=w_seed,
    )
    torch.manual_seed(910 + rows if gemm else 980 + rows + bs)
    x = torch.randn(rows, in_f, dtype=dtype, device="cuda") * 0.05
    b_scale = 1.0 if gemm else 0.05
    biases: list[torch.Tensor | None] = [
        None,
        torch.randn(out_f, dtype=dtype, device="cuda") * b_scale,
    ]
    if dtype is not _FP32:
        biases.append(torch.randn(out_f, dtype=_FP32, device="cuda") * b_scale)

    kname = _GEMM_KERNEL if gemm else _GEMV_KERNEL
    expect_k = True
    if gemm:
        nv_arch = nvidia_tuning.resolve_arch_tuning(AcceleratorTarget.from_device(x.device))
        assert nv_arch is not None
        expect_k = nv_arch.gemm_max_rows.allows(rows)

    for b in biases:
        actual, launched = record_triton_launches(lambda b_=b: F.linear(x, w_t, b_))
        assert (kname in launched) is expect_k
        _assert_nvidia_splitk_launch(
            launched,
            x.device,
            rows,
            out_features=out_f,
            in_features=in_f,
            block_size=bs,
            stream_bytes=int(w_t.bitstreams.numel()),
            require_splitk=splitk,
            gemm=gemm,
        )
        assert torch.equal(actual, F.linear(x, w_i8, b))

    if gemm and var_rows and rows == 32 and bs == 256 and not splitk:
        start, end, b_slice = 13, 91, biases[1]
    elif not gemm and var_rows and rows == 1 and bs == 256 and not splitk and out_f >= 64:
        start, end, b_slice = 13, 59, biases[-1]
    else:
        return
    assert b_slice is not None
    sliced = _slice_trellis_rows(w_t, start, end, row_offsets)
    sliced_out, sliced_launched = record_triton_launches(
        lambda: F.linear(x, sliced, b_slice[start:end])
    )
    assert kname in sliced_launched
    assert torch.equal(sliced_out, F.linear(x, w_i8, b_slice)[:, start:end])


_SM80_GEMM_CASES = (
    ("m9-oddn-bs64-1blk-w2-bf16", 9, 77, 64, 64, 48, False, _BF16, False),
    ("m9-oddn-bs64-2blk-bf16", 9, 77, 128, 64, 40, False, _BF16, False),
    ("m16-oddn-bs64-bf16", 16, 77, 192, 64, 40, False, _BF16, False),
    ("m9-oddn-bs128-1blk-w2-bf16", 9, 77, 128, 128, 96, False, _BF16, False),
    ("m16-oddn-bs128-w2-fp16", 16, 65, 512, 128, 96, False, _FP16, False),
    ("m32-oddn-bs256-bf16", 32, 129, 768, 256, 144, False, _BF16, False),
    ("m9-oddn-bs256-1blk-bf16", 9, 77, 256, 256, 144, False, _BF16, False),
    ("m33-oddn-bs256-6bpw-fp16", 33, 65, 768, 256, 192, False, _FP16, False),
    ("m64-oddn-bs128-bf16", 64, 129, 512, 128, 72, False, _BF16, False),
    ("m65-14336x4096-bs256", 65, 14336, 4096, 256, 144, False, _BF16, False),
    ("m128-14336x4096-bs128-w2", 128, 14336, 4096, 128, 96, False, _FP16, False),
    ("m192-4096x4096-bs64-multi-mtile", 192, 4096, 4096, 64, 40, False, _BF16, False),
    ("m192-4096x4096-bs128-multi-mtile", 192, 4096, 4096, 128, 96, False, _BF16, False),
    ("m192-4096x4096-bs256-multi-mtile", 192, 4096, 4096, 256, 144, False, _BF16, False),
    ("m256-bs256-w2-multi-mtile-splitk", 256, 2048, 4096, 256, 192, False, _FP16, True),
    ("m16-1024x4352-splitk-empty-tails", 16, 1024, 4352, 256, 144, False, _BF16, True),
    ("m32-2048x4096-bs256-splitk", 32, 2048, 4096, 256, 144, False, _BF16, True),
    ("m32-4096x4096-bs256", 32, 4096, 4096, 256, 144, False, _BF16, False),
    ("m64-2048x4096-splitk", 64, 2048, 4096, 256, 144, False, _BF16, True),
    ("m48-2048x4096-bs256", 48, 2048, 4096, 256, 192, False, _BF16, False),
    ("m96-2048x8448-splitk", 96, 2048, 8448, 256, 144, False, _BF16, True),
    ("m128-512x4096-bs256-splitk", 128, 512, 4096, 256, 144, False, _BF16, True),
    ("m128-4096x4096-bs64-splitk", 128, 4096, 4096, 64, 40, False, _BF16, True),
    ("m256-512x4096-bs256-splitk", 256, 512, 4096, 256, 144, False, _BF16, True),
    ("m256-12288x2048-bs256", 256, 12288, 2048, 256, 192, False, _BF16, False),
    ("m256-16384x2048-bs256", 256, 16384, 2048, 256, 192, False, _BF16, False),
    ("m9-oddn-bs64-var-bf16", 9, 77, 192, 64, None, True, _BF16, False),
    ("m16-oddn-bs128-var-fp16", 16, 65, 512, 128, None, True, _FP16, False),
    ("m32-oddn-bs256-var-bf16", 32, 129, 768, 256, None, True, _BF16, False),
    ("m64-256x4096-bs256-var-splitk", 64, 256, 4096, 256, None, True, _BF16, True),
    ("m64-2048x4096-bs256-var-splitk", 64, 2048, 4096, 256, None, True, _BF16, True),
    ("m128-4096x4096-bs128-var-splitk", 128, 4096, 4096, 128, None, True, _FP16, True),
    ("m256-2048x4096-bs256-var-splitk", 256, 2048, 4096, 256, None, True, _BF16, True),
)

_SM80_GEMV_CASES = (
    ("m1-oddn-bs64-1blk-bf16", 1, 77, 64, 64, 40, False, _BF16, False),
    ("m2-oddn-bs64-5blk-w2-fp16", 2, 77, 320, 64, 48, False, _FP16, False),
    ("m8-bs64-w2-warps_k2-bf16", 8, 1024, 16384, 64, 48, False, _BF16, False),
    ("m1-oddn-bs128-fp32", 1, 77, 384, 128, 72, False, _FP32, False),
    ("m5-bs128-w2-warps_k2-fp16", 5, 1024, 4096, 128, 96, False, _FP16, False),
    ("m1-oddn-bs256-bf16", 1, 65, 512, 256, 144, False, _BF16, False),
    ("m1-bs256-onewin-64", 1, 28672, 1024, 256, 64, False, _BF16, False),
    ("m4-bs256-wholeblk-80-warps_k4", 4, 1024, 8192, 256, 80, False, _BF16, False),
    ("m1-oddn-bs256-wholeblk-80-5blk", 1, 2049, 1280, 256, 80, False, _BF16, False),
    ("m1-bs256-warps_k2-2048x4096-unsplit", 1, 2048, 4096, 256, 128, False, _BF16, False),
    ("m1-bs256-warps_n2-4096x4096-unsplit", 1, 4096, 4096, 256, 128, False, _BF16, False),
    ("m4-bs256-wholeblk-128-warps_k4", 4, 1024, 8192, 256, 128, False, _FP16, False),
    ("m3-bs256-warps_k4-fp16", 3, 1024, 8192, 256, 144, False, _FP16, False),
    ("m4-bs256-w2-warps_k4-fp32", 4, 1024, 8192, 256, 192, False, _FP32, False),
    ("m8-256x4352-splitk-empty-tails", 8, 256, 4352, 256, 144, False, _BF16, True),
    ("m1-oddn-bs64-var", 1, 77, 512, 64, None, True, _BF16, False),
    ("m4-bs64-var-warps_k4", 4, 1024, 4096, 64, None, True, _FP16, False),
    ("m1-n2049-bs128-var", 1, 2049, 512, 128, None, True, _BF16, False),
    ("m8-bs128-var-warps_k2", 8, 1024, 4096, 128, None, True, _FP16, False),
    ("m1-oddn-bs256-var", 1, 77, 512, 256, None, True, _BF16, False),
    ("m1-oddn-bs256-var-wholeblk-5blk", 1, 77, 1280, 256, 128, True, _BF16, False),
    ("m1-bs256-var-256x8192-warps_k8", 1, 256, 8192, 256, None, True, _BF16, False),
    ("m1-bs256-var-64x16384-warps_k16", 1, 64, 16384, 256, None, True, _BF16, False),
    ("m1-bs256-var-256x7168-nonpow2k", 1, 256, 7168, 256, None, True, _BF16, False),
    ("m1-bs256-var-1blk", 1, 77, 256, 256, None, True, _BF16, False),
    ("m1-bs256-var-3blk-odd", 1, 77, 768, 256, None, True, _BF16, False),
    ("m2-bs256-var-5blk-odd", 2, 77, 1280, 256, None, True, _FP16, False),
    ("m2-bs256-var-64x65536-warps_k8-splitk", 2, 64, 65536, 256, None, True, _BF16, True),
    ("m2-bs256-var-4096x2048-warps_n2", 2, 4096, 2048, 256, None, True, _BF16, False),
    ("m4-bs256-var-wholeblk-warps_k4", 4, 1024, 8192, 256, 128, True, _FP16, False),
    ("m8-bs256-var-splitk-empty-tails", 8, 256, 4352, 256, None, True, _BF16, True),
)


@sm80_plus_mark
@pytest.mark.parametrize("spec", _spec_params(_SM80_GEMM_CASES))
def test_gpu_sm120_gluon_w8a8_launches_and_matches_int8(
    spec: tuple[int, int, int, int, int | None, bool, torch.dtype, bool],
) -> None:
    _run_sm80_trellis_kernel_case(spec, gemm=True)


@sm80_plus_mark
@pytest.mark.parametrize("spec", _spec_params(_SM80_GEMV_CASES))
def test_gpu_sm120_w8a8_gemv_launches_and_matches_int8(
    spec: tuple[int, int, int, int, int | None, bool, torch.dtype, bool],
) -> None:
    _run_sm80_trellis_kernel_case(spec, gemm=False)


def _fb(
    cid: str,
    shape: tuple[int, int, int, int],
    forbidden: str,
    *,
    gs: int = 256,
    bpb: int | None = None,
    var: bool = False,
    bias: bool = False,
    req: str | None = None,
) -> object:
    return pytest.param((*shape, gs, bpb, var, bias, forbidden, req), id=cid)


@sm80_plus_mark
@pytest.mark.parametrize(
    "spec",
    [
        _fb("gemm-m16-bs32-variable", (16, 160, 512, 32), _GEMM_KERNEL, gs=16, var=True),
        _fb("gemm-m16-bs32", (16, 128, 512, 32), _GEMM_KERNEL, gs=16),
        _fb("gemm-over-max", (-1, 2048, 8448, 256), _GEMM_KERNEL, bpb=144),
        _fb("gemm-over-max-var", (-1, 2048, 8448, 256), _GEMM_KERNEL, var=True),
        _fb("gemm-over-max-bs64", (-1, 4096, 4096, 64), _GEMM_KERNEL, gs=64, bpb=40),
        _fb("gemm-over-max-bs128", (-1, 4096, 4096, 128), _GEMM_KERNEL, gs=64, bpb=96),
        _fb("gemv-variable-bs32", (2, 64, 512, 32), _GEMV_KERNEL, gs=16, var=True, bias=True),
        _fb("gemv-bs32", (2, 64, 512, 32), _GEMV_KERNEL, gs=16, bias=True),
        _fb("gemv-m9-handoff", (9, 64, 512, 256), _GEMV_KERNEL, bpb=144, req=_GEMM_KERNEL),
    ],
)
def test_gpu_sm120_ineligible_fallbacks(
    spec: tuple[int, int, int, int, int, int | None, bool, bool, str, str | None],
) -> None:
    rows, out_f, in_f, bs, gs, bpb, use_var, use_bias, forbidden, required = spec
    if rows < 0:
        nv_arch = nvidia_tuning.resolve_arch_tuning(
            AcceleratorTarget.from_device(torch.device("cuda"))
        )
        assert nv_arch is not None
        if nv_arch.gemm_max_rows.limit is None:
            pytest.skip("gemm_max_rows is unbounded on this arch")
        rows = nv_arch.gemm_max_rows.limit + 1
    w = _gpu_weight(out_f, in_f, bs=bs, gs=gs, bpb=bpb, var=use_var, seed=930 + rows + bs)
    x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.05
    bias = torch.randn(out_f, dtype=_BF16, device="cuda") * 0.05 if use_bias else None
    out, launched = record_triton_launches(lambda: F.linear(x, w, bias))
    assert forbidden not in launched
    if required is not None:
        assert required in launched
    assert torch.equal(out, F.linear(x, _decode_int8(w), bias))


@sm80_plus_mark
def test_gpu_sm120_gluon_w8a8_compile_and_cuda_graph() -> None:
    w_dyn = _gpu_weight(2048, 8448, bpb=144, seed=940)
    w_dyn_i8, bias_dyn = _decode_int8(w_dyn), torch.randn(2048, dtype=_BF16, device="cuda")
    _assert_dynamic_compile_single_graph(
        w_dyn, w_dyn_i8, bias_dyn, (3, 4, 5, 8, 9, 16, 32, 48, 64, 96, 128, 192, 256), in_f=8448
    )
    w_tiny = _gpu_weight(256, 2048, var=True, seed=942)
    _assert_dynamic_compile_single_graph(
        w_tiny,
        _decode_int8(w_tiny),
        torch.randn(256, dtype=_BF16, device="cuda"),
        (16, 48, 64, 128, 256),
        in_f=2048,
    )
    w_var = _gpu_weight(2048, 8448, var=True, seed=945)
    for var_rows, (w_g, w_g_i8) in enumerate(((w_dyn, w_dyn_i8), (w_var, _decode_int8(w_var)))):
        for rows in (16, 96, 192):
            _assert_cuda_graph_linear_replay(
                w_g, w_g_i8, bias_dyn, rows, 8448, seed_base=950 + rows + var_rows
            )


@sm80_plus_mark
def test_gpu_sm120_misaligned_bitstream_rejected() -> None:
    _assert_misaligned_bitstream_rejected(4096, 4096, bs=256, gs=256, bpb=144, seed=960)


@sm80_plus_mark
def test_gpu_sm80_plus_trellis_gemm_halfwarp_mixed_bpw_single_block_and_4b_fallback() -> None:
    """Verify bs=256 half-warp GEMM across all 11 rates, 1-block K, 4B fallback, & truncated OOB."""
    # 1. Mixed 1..6 bpw across CTA tiles covering all 11 valid bs=256 widths (32..192 step 16):
    #    CTA 0 (rows 0..63) all <=3 or 4 bpw (win64, incl. 1.5/2.5 bpw), CTA 1 (rows 64..127)
    #    mixes 1..6 bpw incl. 3.5 bpw (112, is_whole=True with 4shfl), CTA 2+ pure 4 bpw + odd tail.
    row_widths = (
        [32, 48, 64, 80, 96, 128, 80, 48] * 8
        + [32, 112, 128, 144, 160, 176, 192, 64] * 8
        + [128] * 69
    )
    for in_f in (256, 768, 2048):
        w, w_i8, _ = _make_gpu_trellis_and_int8(
            len(row_widths), in_f, bs=256, gs=256, row_widths=row_widths, seed=1410 + in_f
        )
        bias = torch.randn(len(row_widths), dtype=_BF16, device="cuda") * 0.05
        for rows in (16, 64, 128):
            torch.manual_seed(1420 + in_f + rows)
            x = torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.05
            out, launched = record_triton_launches(lambda x_=x, w_=w, b_=bias: F.linear(x_, w_, b_))
            assert _GEMM_KERNEL in launched, (in_f, rows, launched)
            assert torch.equal(out, F.linear(x, w_i8, bias)), (in_f, rows)

    # 2. Uniform 2-D bs=256 across win64 (2.5/4.0 bpw), whole-block 4shfl (3.5 bpw), and 6.0 bpw.
    for bpb in (80, 112, 128, 192):
        w_u = make_weight(
            131,
            768,
            block_size=256,
            group_size=256,
            dtype=_BF16,
            device="cuda",
            bytes_per_block=bpb,
            uniform_2d=True,
            seed=1425 + bpb,
        )
        w_u_i8 = _decode_int8(w_u)
        x32 = torch.randn(32, 768, dtype=_BF16, device="cuda") * 0.05
        out_u, launched_u = record_triton_launches(lambda x_=x32, w_=w_u: F.linear(x_, w_))
        assert _GEMM_KERNEL in launched_u, (bpb, launched_u)
        assert torch.equal(out_u, F.linear(x32, w_u_i8)), bpb

    # 3. 4B-not-8B bitstream base pointer falls back cleanly out of bs=256 v2.u32 GEMM.
    bs_t, sc, scale, off = make_trellis_inputs(
        128, 512, block_size=256, bytes_per_block=128, seed=1430
    )
    raw = torch.zeros(bs_t.numel() + 16, dtype=torch.uint8, device="cuda")
    bs_4b = raw[4 : 4 + bs_t.numel()]
    bs_4b.copy_(bs_t.cuda())
    assert bs_4b.data_ptr() % 8 == 4
    w_4b = ConvRotTrellisTensor.from_quantized(
        bs_4b,
        sc.cuda(),
        scale.cuda(),
        off.cuda(),
        block_size=256,
        group_size=256,
        logical_dtype=_BF16,
    )
    w_4b_i8 = _decode_int8(w_4b)
    x32 = torch.randn(32, 512, dtype=_BF16, device="cuda") * 0.05
    out_4b, launched_4b = record_triton_launches(lambda: F.linear(x32, w_4b))
    assert _GEMM_KERNEL not in launched_4b
    assert torch.equal(out_4b, F.linear(x32, w_4b_i8))
    outs_m4b, launched_m4b = record_triton_launches(lambda: linear_projections(x32, (w_4b, w_4b)))
    assert _MULTI_GEMM_KERNEL not in launched_m4b
    assert all(torch.equal(o, out_4b) for o in outs_m4b)

    # 4. Truncated / sub-minimum bs=256 variable-row stream inside _GEMM_KERNEL across invalid
    #    16 B/blk (< stored_bytes_bounds(256)[0] == 32), all_win64 (128 B/blk), and 4-shuffle
    #    doff (192 B/blk): must pin unsafe rows (step_p=0) and zero-output them without OOB reads.
    bpr = 256
    in_f = bpr * 256
    q_trunc = torch.zeros(64 * bpr * 32, dtype=torch.uint8, device="cuda")
    x16 = torch.randn(16, in_f, dtype=_BF16, device="cuda") * 0.05
    for bpb_claim, safe_rows in ((16, 0), (128, 16), (192, 10)):
        w_trunc = ConvRotTrellisTensor(
            q_trunc,
            torch.ones((64, bpr), dtype=torch.uint8, device="cuda"),
            torch.ones((64, 1), dtype=_FP32, device="cuda"),
            256,
            256,
            _BF16,
            row_offsets=torch.arange(0, 65, dtype=torch.int32, device="cuda") * bpb_claim,
        )
        out_t, launched_t = record_triton_launches(lambda w_=w_trunc: F.linear(x16, w_))
        assert _GEMM_KERNEL in launched_t
        torch.cuda.synchronize()
        assert torch.equal(out_t[:, safe_rows:], torch.zeros_like(out_t[:, safe_rows:]))


def _gemv_warmup_checker(
    w: ConvRotTrellisTensor, rows: int, out_f: int, in_f: int, bs: int, req_sk: bool
) -> Callable[[list[str]], None]:
    sb = int(w.bitstreams.numel())

    def check(launched: list[str]) -> None:
        assert _GEMV_KERNEL in launched
        _assert_nvidia_splitk_launch(
            launched,
            w.device,
            rows,
            out_features=out_f,
            in_features=in_f,
            block_size=bs,
            stream_bytes=sb,
            require_splitk=req_sk,
        )

    return check


@sm80_plus_mark
def test_gpu_sm120_w8a8_gemv_compile_and_cuda_graph() -> None:
    w_dyn = _gpu_weight(512, 512, bpb=144, seed=1020)
    _assert_dynamic_compile_single_graph(
        w_dyn,
        _decode_int8(w_dyn),
        torch.randn(512, dtype=_BF16, device="cuda") * 0.05,
        (2, 3, 4, 8, 9),
        in_f=512,
    )

    for out_f, in_f, bs, bpb, var_rows, expect_sk in (
        (512, 512, 256, 144, False, False),
        (256, 8192, 256, None, True, False),
        (256, 7168, 256, None, True, False),
        (2048, 4096, 256, 128, False, False),
        (4096, 2048, 256, None, True, False),
        (1024, 8192, 256, 144, False, False),
        (512, 512, 256, None, True, False),
        (1024, 8192, 256, None, True, False),
        (64, 65536, 256, None, True, True),
    ):
        w_g = _gpu_weight(
            out_f, in_f, bs=bs, bpb=bpb, var=var_rows, seed=1030 + out_f + int(var_rows)
        )
        w_g_i8, bias_g = _decode_int8(w_g), torch.randn(out_f, dtype=_BF16, device="cuda") * 0.05
        for rows in (1, 4, 8):
            _assert_cuda_graph_linear_replay(
                w_g,
                w_g_i8,
                bias_g,
                rows,
                in_f,
                seed_base=1040 + out_f + rows + int(var_rows),
                on_warmup=_gemv_warmup_checker(w_g, rows, out_f, in_f, bs, expect_sk and rows >= 4),
            )

    # Multi-projection GEMV exercises intra-CTA warps_k (low total_n) and warps_n=2 (med total_n).
    for ns, in_f in (((256, 256, 256), 4096), ((2048, 2048), 2048)):
        ws = [_gpu_weight(nf, in_f, var=True, seed=1060 + i * 17 + nf) for i, nf in enumerate(ns)]
        bs_list = [torch.randn(nf, dtype=_BF16, device="cuda") * 0.05 for nf in ns]
        x_m = torch.randn(1, in_f, dtype=_BF16, device="cuda") * 0.05
        prep, specs = prepare_input(x_m, ws[0]), list(zip(ws, bs_list, strict=True))
        outs, launched = record_triton_launches(lambda x_=x_m, s_=specs: linear_projections(x_, s_))
        assert "trellis_dp4a_w8a8_multi_gemv_nvidia_kernel" in launched
        for out_a, w_i, b_i in zip(outs, ws, bs_list, strict=True):
            assert torch.equal(out_a, linear(prep, w_i, bias=b_i))

        norm, static_xm = (
            Norm.rms(torch.randn(in_f, dtype=_BF16, device="cuda") * 0.5 + 1.0),
            x_m.clone(),
        )
        _ = linear_projections(static_xm, specs, norm=norm)
        torch.cuda.synchronize()
        mg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(mg):
            cg_outs = linear_projections(static_xm, specs, norm=norm)
        torch.manual_seed(1070 + in_f + sum(ns))
        static_xm.copy_(torch.randn(1, in_f, dtype=_BF16, device="cuda") * 0.05)
        mg.replay()
        torch.cuda.synchronize()
        ref_prep = prepare_input(static_xm, ws[0], norm=norm)
        for cg_out, w_i, b_i in zip(cg_outs, ws, bs_list, strict=True):
            assert torch.equal(cg_out, linear(ref_prep, w_i, bias=b_i))


@pytest.mark.parametrize("use_explicit_pool", [False, True], ids=["unpooled", "pooled"])
@pytest.mark.parametrize(
    "spec",
    _spec_params(
        (
            ("gemv-m1-sk", 1, 128, 32768, 128),
            ("gemv-m4-sk", 4, 128, 32768, 128),
            ("gemm-m32-sk", 32, 1024, 16384, 256),
        )
    ),
)
def test_gpu_trellis_splitk_single_launch_graph_replay(
    use_explicit_pool: bool, spec: tuple[int, int, int, int]
) -> None:
    """Verify fused Trellis Split-K GEMV/GEMM matches INT8 across CUDA/HIP Graph replays."""
    if not (rdna4_available() or sm80_plus_available()):
        pytest.skip("requires RDNA4 or SM80+ GPU")
    rows, out_f, in_f, bs = spec
    w_t, w_i8, _ = _make_gpu_trellis_and_int8(out_f, in_f, bs=bs, gs=256, seed=910 + rows + out_f)
    torch.manual_seed(920 + rows)
    x_buf, bias = (
        (torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.05).clone(),
        torch.randn(out_f, dtype=_BF16, device="cuda") * 0.05,
    )

    _ = F.linear(x_buf, w_t, bias)
    with capture_triton_launches() as launched:
        eager_out = F.linear(x_buf, w_t, bias)
    if rdna4_available():
        assert (
            "trellis_int8_dot4_gemv_amd_kernel" if rows <= 8 else "trellis_w8a8_gemm_amd_kernel"
        ) in launched
    elif sm80_plus_available():
        assert (_GEMV_KERNEL if rows <= 8 else _GEMM_KERNEL) in launched
    assert "int8_splitk_reduce_kernel" not in launched
    torch.testing.assert_close(eager_out, F.linear(x_buf, w_i8, bias), rtol=1e-2, atol=1e-2)

    graph = torch.cuda.CUDAGraph()
    # Keep the explicit GraphWorkspace alive across graph.replay() calls.
    workspace = GraphWorkspace(x_buf.device) if use_explicit_pool else nullcontext()
    with workspace, torch.cuda.graph(graph):
        out_buf = F.linear(x_buf, w_t, bias)
    for step in range(4):
        x_buf.copy_(torch.randn(rows, in_f, dtype=_BF16, device="cuda") * 0.05)
        graph.replay()
        torch.testing.assert_close(
            out_buf, F.linear(x_buf, w_i8, bias), rtol=1e-2, atol=1e-2, msg=f"step {step}"
        )


def test_gpu_truncated_variable_bounds_clamp_safely() -> None:
    for num_bytes in (0, 4):
        trunc = ConvRotTrellisTensor.from_quantized(
            torch.zeros(num_bytes, dtype=torch.uint8, device="cuda"),
            torch.zeros(1, 1, dtype=torch.uint8, device="cuda"),
            torch.ones(1, 1, dtype=_FP32, device="cuda"),
            torch.tensor([0, 8], dtype=torch.int32, device="cuda"),
            block_size=16,
            group_size=16,
        )
        for rows in (1, 16):
            assert F.linear(torch.ones(rows, 16, dtype=_BF16, device="cuda"), trunc).shape == (
                rows,
                1,
            )
            torch.cuda.synchronize()


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
def test_gpu_pin_memory_h2d_copy_and_direct_zero_k(variable_rows: bool) -> None:
    row_widths = variable_row_widths(16, 128) if variable_rows else None
    pinned = make_weight(
        16, 256, block_size=128, group_size=64, dtype=_BF16, row_widths=row_widths, seed=820
    ).pin_memory()
    assert pinned.is_pinned() is True
    gpu_dst = make_weight(
        16,
        256,
        block_size=128,
        group_size=64,
        dtype=_BF16,
        device="cuda",
        row_widths=list(reversed(row_widths)) if row_widths is not None else None,
        seed=821,
    )
    gpu_dst.copy_(pinned, non_blocking=True)
    torch.cuda.synchronize()
    assert gpu_dst.is_pinned() is False
    assert torch.equal(gpu_dst.bitstreams.cpu(), pinned.bitstreams)
    assert torch.equal(
        gpu_dst.block_scales.view(torch.uint8).cpu(), pinned.block_scales.view(torch.uint8)
    )
    assert torch.equal(gpu_dst.scale.cpu(), pinned.scale)
    if variable_rows:
        assert gpu_dst.row_offsets is not None
        assert pinned.row_offsets is not None
        assert torch.equal(gpu_dst.row_offsets.cpu(), pinned.row_offsets)
    torch.testing.assert_close(
        gpu_dst.dequantize(_FP32).cpu(), pinned.dequantize(_FP32), rtol=1e-6, atol=1e-6
    )

    if not variable_rows:
        empty_w = _gpu_weight(8, 0, bs=128, gs=64, seed=822)
        bias = torch.randn(8, dtype=_FP32, device="cuda")
        for rows in (1, 16):
            x = torch.zeros(rows, 0, dtype=_BF16, device="cuda")
            for active_bias, expected in (
                (None, torch.zeros(rows, 8, dtype=_BF16, device="cuda")),
                (bias, bias.to(_BF16).expand(rows, 8)),
            ):
                actual = torch.ops.piper_kernels.convrot_trellis_linear.default(
                    x,
                    empty_w.bitstreams,
                    empty_w.block_scales,
                    empty_w.scale,
                    empty_w.row_offsets,
                    active_bias,
                    empty_w.block_size,
                    empty_w.group_size,
                )
                assert torch.equal(actual, expected)


@pytest.mark.parametrize("variable_rows", [False, True], ids=["uniform", "variable"])
def test_gpu_torch_compile_dynamic_single_graph(variable_rows: bool) -> None:
    w = _gpu_weight(128, 512, var=variable_rows, seed=901)
    _assert_dynamic_compile_single_graph(
        w,
        w,
        torch.randn(128, dtype=_BF16, device="cuda"),
        (3, 4, 5, 8, 9, 16, 32),
        in_f=512,
        exact=False,
        input_scale=0.1,
    )


@pytest.mark.parametrize(
    "spec",
    _spec_params(
        (
            ("uniform-gemv-m1", False, 1),
            ("variable-gemv-m1", True, 1),
            ("uniform-gemv-m4", False, 4),
            ("variable-prefill-m32", True, 32),
            ("uniform-prefill-m64", False, 64),
            ("variable-prefill-m128", True, 128),
        )
    ),
)
def test_gpu_cuda_graph_capture_and_replay(spec: tuple[bool, int]) -> None:
    var, rows = spec
    w = _gpu_weight(128, 512, var=var, seed=950 + rows)
    _assert_cuda_graph_linear_replay(
        w,
        w,
        torch.randn(128, dtype=_BF16, device="cuda"),
        rows,
        512,
        seed_base=960,
        steps=2,
        exact=False,
        input_scale=0.1,
    )


@multi_gpu_mark
def test_gpu_executes_cleanly_on_non_current_device() -> None:
    torch.cuda.set_device(0)
    w = _gpu_weight(96, 512, var=True, device="cuda:1", seed=990)
    bias = torch.randn(96, dtype=_BF16, device="cuda:1")
    assert w.dequantize().device == torch.device("cuda:1")
    assert torch.cuda.current_device() == 0

    rtol, atol = tolerance(_BF16)
    for rows in (1, 16):
        x = torch.randn(rows, 512, dtype=_BF16, device="cuda:1") * 0.1
        out = F.linear(x, w, bias)
        assert out.device == torch.device("cuda:1")
        assert torch.cuda.current_device() == 0
        torch.testing.assert_close(out.cpu(), _cpu_trellis_ref(x, w, bias), rtol=rtol, atol=atol)

    if convrot_int8_w8a8_available(w.device):
        uniform_w = _gpu_weight(96, 512, device="cuda:1", seed=991)
        torch.manual_seed(992)
        x_u = torch.randn(16, 512, dtype=_BF16, device="cuda:1") * 0.1
        out_u = F.linear(x_u, uniform_w, bias)
        assert out_u.device == torch.device("cuda:1")
        assert torch.cuda.current_device() == 0
        assert torch.equal(out_u, F.linear(x_u, _decode_int8(uniform_w), bias))


@sm80_plus_mark
def test_gpu_nvidia_multi_gemm_parity_and_chunking() -> None:
    """Regression for #842: fused Trellis multi-GEMM parity across Split-K, unsplit, and chunks."""
    # 1. Bit-exact parity across #842 Qwen4 shapes, 2..4 siblings, odd N, mixed bias, uniform/var,
    #    block sizes 64/128/256, dtypes, Split-K, empty-split, and unsplit tiles.
    cases = (
        (
            "qkv-bs256-var-mixed",
            (517, 131, 259),
            2048,
            256,
            True,
            _BF16,
            (True, False, True),
            (9, 16, 33),
        ),
        ("gdn-bs256-var", (2048, 2048), 2048, 256, True, _BF16, (False, False), (9, 16)),
        (
            "p4-bs128-unif-fp16",
            (256, 512, 128, 384),
            2048,
            128,
            False,
            _FP16,
            (False, True, False, True),
            (12, 32),
        ),
        ("p2-bs64-var-fp32", (512, 256), 1024, 64, True, _FP32, (True, True), (12, 24)),
        ("narrow-splitk-var", (256, 256), 8192, 256, True, _BF16, (True, False), (9, 16, 64)),
        ("empty-split-bpr5", (256, 256), 1280, 256, True, _BF16, (True, False), (9,)),
        ("unsplit-odd-mixed", (4097, 4099), 2048, 256, True, _BF16, (True, False), (16,)),
    )
    for label, ns, in_f, bs, var, dtype, bias_flags, rows_list in cases:
        gs = 256 if bs == 256 else 64
        ws = [
            make_weight(
                nf,
                in_f,
                block_size=bs,
                group_size=gs,
                dtype=dtype,
                device="cuda",
                bytes_per_block=None if var else (bs // 2),
                row_widths=variable_row_widths(nf, bs) if var else None,
                uniform_2d=not var,
                seed=1200 + i * 31 + nf,
            )
            for i, nf in enumerate(ns)
        ]
        biases: list[torch.Tensor | None] = [
            (torch.randn(nf, dtype=dtype, device="cuda") * 0.05 if flag else None)
            for nf, flag in zip(ns, bias_flags, strict=True)
        ]
        specs = list(zip(ws, biases, strict=True))
        for rows in rows_list:
            torch.manual_seed(1250 + rows + in_f)
            x = torch.randn(rows, in_f, dtype=dtype, device="cuda") * 0.05
            prep = prepare_input(x, ws[0])
            outs, launched = record_triton_launches(
                lambda p=prep, s=specs: linear_projections(p, s)
            )
            assert launched.count(_MULTI_GEMM_KERNEL) == 1, (label, rows, launched)
            assert _GEMM_KERNEL not in launched, (label, rows, launched)
            for out_a, w_i, b_i in zip(outs, ws, biases, strict=True):
                assert torch.equal(out_a, linear(prep, w_i, bias=b_i)), (label, rows)

    # 2. 5 siblings split into one 4-proj multi-GEMM + one single GEMM; mixed uniform + variable
    #    splits cleanly into two multi-GEMM launches by row_offsets kind.
    ws_five = [_gpu_weight(128, 1024, var=True, seed=1300 + i) for i in range(5)]
    x16 = torch.randn(16, 1024, dtype=_BF16, device="cuda") * 0.05
    prep16 = prepare_input(x16, ws_five[0])
    outs5, launched5 = record_triton_launches(lambda: linear_projections(prep16, ws_five))
    assert launched5.count(_MULTI_GEMM_KERNEL) == 1, launched5
    assert launched5.count(_GEMM_KERNEL) == 1, launched5
    for out_i, w_i in zip(outs5, ws_five, strict=True):
        assert torch.equal(out_i, linear(prep16, w_i))

    ws_mixed = [
        make_weight(
            128,
            1024,
            block_size=256,
            group_size=256,
            dtype=_BF16,
            device="cuda",
            bytes_per_block=128,
            uniform_2d=True,
            seed=1310,
        ),
        _gpu_weight(192, 1024, var=True, seed=1311),
        make_weight(
            128,
            1024,
            block_size=256,
            group_size=256,
            dtype=_BF16,
            device="cuda",
            bytes_per_block=128,
            uniform_2d=True,
            seed=1312,
        ),
        _gpu_weight(192, 1024, var=True, seed=1313),
    ]
    outs_mix, launched_mix = record_triton_launches(lambda: linear_projections(prep16, ws_mixed))
    assert launched_mix.count(_MULTI_GEMM_KERNEL) == 2, launched_mix
    for out_i, w_i in zip(outs_mix, ws_mixed, strict=True):
        assert torch.equal(out_i, linear(prep16, w_i))


@sm80_plus_mark
def test_gpu_nvidia_multi_gemm_compile_and_graph() -> None:
    """Verify dynamic torch.compile across GEMV->multi-GEMM and Split-K CUDA Graph replay."""
    # 1. torch.compile(fullgraph=True, dynamic=True) stays 1 frame across GEMV -> multi-GEMM.
    ws_dyn = [_gpu_weight(256, 2048, var=True, seed=1320 + i) for i in range(3)]
    norm_dyn = Norm.rms(torch.randn(2048, dtype=_BF16, device="cuda") * 0.5 + 1.0)
    counter = CompileCounterWithBackend("eager")
    compiled = torch.compile(
        lambda t: linear_projections(t, ws_dyn, norm=norm_dyn),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    with torch.inference_mode():
        for rows in (3, 8, 9, 16, 32, 64, 1):
            x_d = torch.randn(rows, 2048, dtype=_BF16, device="cuda") * 0.05
            outs_c, launched_c = record_triton_launches(lambda t=x_d: compiled(t))
            expected_k = (
                "trellis_dp4a_w8a8_multi_gemv_nvidia_kernel" if rows <= 8 else _MULTI_GEMM_KERNEL
            )
            assert expected_k in launched_c, (rows, launched_c)
            ref_prep = prepare_input(x_d, ws_dyn[0], norm=norm_dyn)
            for out_c, w_i in zip(outs_c, ws_dyn, strict=True):
                assert torch.equal(out_c, linear(ref_prep, w_i)), rows
            if rows == 64:
                assert counter.frame_count == 1

    # 2. CUDA Graph multi-step replay for Split-K multi-GEMM (verifies done_cnt resets cleanly).
    ws_sk = [_gpu_weight(256, 8192, var=True, seed=1340 + i) for i in range(2)]
    bs_sk = [torch.randn(256, dtype=_BF16, device="cuda") * 0.05, None]
    specs_sk = list(zip(ws_sk, bs_sk, strict=True))
    norm_sk = Norm.rms(torch.randn(8192, dtype=_BF16, device="cuda") * 0.5 + 1.0)
    x_buf = torch.randn(16, 8192, dtype=_BF16, device="cuda") * 0.05
    _ = linear_projections(x_buf, specs_sk, norm=norm_sk)
    torch.cuda.synchronize()
    workspace = GraphWorkspace(x_buf.device)
    graph = torch.cuda.CUDAGraph()
    with workspace, torch.cuda.graph(graph):
        cg_outs = linear_projections(x_buf, specs_sk, norm=norm_sk)
    for step in range(4):
        torch.manual_seed(1360 + step)
        x_buf.copy_(torch.randn(16, 8192, dtype=_BF16, device="cuda") * 0.05)
        graph.replay()
        torch.cuda.synchronize()
        ref_prep = prepare_input(x_buf, ws_sk[0], norm=norm_sk)
        for cg_out, w_i, b_i in zip(cg_outs, ws_sk, bs_sk, strict=True):
            assert torch.equal(cg_out, linear(ref_prep, w_i, bias=b_i)), step
