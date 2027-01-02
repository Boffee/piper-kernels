"""Residual GEMMs preserve projection rounding and chunk storage ownership."""

from dataclasses import replace

import pytest
import torch
from _accelerators import (
    exact_sm120_available,
    forbid_triton_driver,
    mock_cuda_target,
    rdna4_available,
    sm8x_available,
)
from _triton_inspection import capture_triton_launch_metadata, capture_triton_launches

from piper_kernels import _residual
from piper_kernels._triton.targets import AcceleratorTarget, device_multiprocessor_count
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend_mod
from piper_kernels.ops._linear.convrot.int8.contracts import ResidualOperands

amd_backend = amd_backend_mod.BACKEND

_gpu_nvidia = pytest.mark.skipif(
    not (exact_sm120_available() or sm8x_available()),
    reason="requires NVIDIA SM8x or SM120",
)
_gpu_rdna4 = pytest.mark.skipif(
    not rdna4_available(),
    reason="requires AMD RDNA4 GPU",
)


def _expected_gluon_residual_kernel_name() -> str:
    return (
        "int8_tma_residual_gemm_nvidia_kernel"
        if exact_sm120_available()
        else "int8_async_copy_residual_gemm_nvidia_kernel"
    )


def _case(dtype, rows, width, features, kind, bias_dtype, *, seed: int = 301):
    torch.manual_seed(seed)
    start = 17
    total = start + rows + 9
    qdata = torch.randint(-127, 128, (rows, width), device="cuda", dtype=torch.int8)
    weight = torch.randint(-127, 128, (features, width), device="cuda", dtype=torch.int8)
    scales = torch.rand(rows, device="cuda") * 0.02
    weight_scales = torch.rand(features, 1, device="cuda") * 0.03
    bias = None if bias_dtype is None else torch.randn(features, device="cuda", dtype=bias_dtype)
    base = torch.randn(2, total, features, device="cuda", dtype=dtype)
    # Process the second batch to exercise both batch and window offsets.
    start += total
    indices = torch.randint(-3, 3, (2 * total,), device="cuda", dtype=torch.int64)
    gate = torch.randn(3, 3 * features, device="cuda", dtype=dtype)[:, features : 2 * features]
    reusable = None
    if kind == "two":
        previous_gate = torch.randn(5, 2 * features, device="cuda", dtype=dtype)[:, :features]
        reusable = _residual.ReusableUpdate(torch.randn_like(base), previous_gate)
    residual = _residual.ResidualAdd(base, gate, indices, True, reusable)
    _residual.validate_residual_add(base, residual, features)
    return (qdata, scales, weight, weight_scales, bias, dtype), residual, start


def _clone_residual(residual):
    return replace(
        residual,
        base=residual.base.clone(),
        reusable=None
        if residual.reusable is None
        else replace(residual.reusable, update=residual.reusable.update.clone()),
    )


def _verify_residual_projection(
    args,
    residual,
    start: int,
    *,
    require_exact_residual: bool,
) -> list[str]:
    original_base = residual.base.clone()
    original_output = residual.output.clone()
    qdata, scales, weight, weight_scales, bias, dtype = args
    rows, features = qdata.shape[0], weight.shape[0]
    backend = int8_dispatch.require_linear_backend(qdata)
    # Double precision supplies an independent oracle for integer accumulation,
    # dequantization, and the residual arithmetic before the final storage cast.
    projection = (qdata.double() @ weight.double().T) * scales.double()[:, None]
    projection *= weight_scales.double().T
    if bias is not None:
        projection += bias.double()
    materialized = backend.linear_prepared(*args)
    torch.testing.assert_close(
        materialized,
        projection.to(dtype),
        atol=2e-5,
        rtol=max(2e-5, 2 * torch.finfo(dtype).eps),
    )
    reference = _clone_residual(residual)
    expected = reference.output
    _residual.apply_residual_add_triton(materialized, reference, start)
    wanted = original_base.view(-1, features)[start : start + rows].double()
    if residual.reusable is not None:
        previous = original_output.view(-1, features)[start : start + rows].double()
        previous *= residual.reusable.gate[residual.gate_indices[start : start + rows]].double()
        wanted += previous
    wanted = (
        wanted
        + materialized.double()
        * residual.gate[residual.gate_indices[start : start + rows]].double()
    ).to(dtype)
    with capture_triton_launches() as launched:
        actual = backend.linear_prepared_residual(*args[:-1], residual, row_offset=start)
    assert actual.data_ptr() == residual.output.view(-1, features)[start:].data_ptr()
    torch.testing.assert_close(actual, wanted, atol=2e-5, rtol=max(2e-5, torch.finfo(dtype).eps))
    if require_exact_residual:
        torch.testing.assert_close(residual.output, expected, atol=0, rtol=0)
    actual_rows = residual.output.view(-1, features)
    original_rows = original_output.view(-1, features)
    torch.testing.assert_close(actual_rows[:start], original_rows[:start], rtol=0, atol=0)
    torch.testing.assert_close(
        actual_rows[start + rows :], original_rows[start + rows :], rtol=0, atol=0
    )
    if residual.reusable is not None:
        torch.testing.assert_close(residual.base, original_base, rtol=0, atol=0)
    return launched


def _verify_projection_rounding(dtype: torch.dtype, *, rows: int, features: int) -> list[str]:
    qdata = torch.ones((rows, 128), device="cuda", dtype=torch.int8)
    weight = torch.ones((features, 128), device="cuda", dtype=torch.int8)
    scale = torch.ones(rows, device="cuda")
    weight_scale = torch.full((features, 1), 1.0002 / 128, device="cuda")
    backend = int8_dispatch.require_linear_backend(qdata)
    # A unit gate keeps the product exact, so only projection rounding decides the sum.
    residual = _residual.ResidualAdd(
        torch.full((rows, features), -1.0, device="cuda", dtype=dtype),
        torch.ones(1, features, device="cuda", dtype=dtype),
        torch.zeros(rows, device="cuda", dtype=torch.int64),
        False,
    )
    args = (qdata, scale, weight, weight_scale, None, dtype)
    rounded = backend.linear_prepared(*args)
    assert torch.equal(rounded, torch.ones_like(rounded))
    with capture_triton_launches() as launched:
        actual = backend.linear_prepared_residual(*args[:-1], residual)
    torch.testing.assert_close(actual, torch.zeros_like(actual), atol=0, rtol=0)
    return launched


def _verify_fallback_residual_semantics(
    backend,
    args,
    residual,
    start: int,
    projection,
    reference,
) -> None:
    rows, features = projection.shape
    scratch = torch.full((rows, features + 8), float("nan"), device="cuda", dtype=args[-1])[:, 4:-4]
    output = residual.output.view(-1, features)[start : start + rows]
    with capture_triton_launches() as launched:
        actual = backend.linear_prepared_residual(
            *args[:-1],
            residual,
            row_offset=start,
            projection_scratch=scratch,
        )
    assert actual.data_ptr() == output.data_ptr()
    torch.testing.assert_close(residual.output, reference.output, rtol=0, atol=0)
    assert "residual_add_kernel" in launched
    assert torch.equal(scratch, projection)


@pytest.mark.gpu
@_gpu_nvidia
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("rows", "width", "features", "kind", "bias_dtype"),
    [
        (64, 256, 128, "gated", None),
        (64, 256, 128, "two", None),
        (129, 192, 97, "gated", torch.float32),
        (129, 192, 97, "two", torch.float16),
        (32, 128, 64, "gated", torch.bfloat16),
        (1024, 256, 2560, "gated", None),
        (1024, 256, 2560, "two", torch.float32),
        (2305, 272, 1025, "two", torch.float16),
    ],
)
def test_residual_projection_preserves_math_and_storage(
    dtype, rows, width, features, kind, bias_dtype
):
    args, residual, start = _case(dtype, rows, width, features, kind, bias_dtype)
    qdata, _, weight, _, _, _ = args
    dispatch = int8_dispatch.require_linear_backend(qdata)
    plan = dispatch.default_execution_plan(weight, rows=rows)
    expected_gluon = (
        plan.gemm_kernel in ("gluon_tma", "gluon_async_copy") and dtype is not torch.float32
    )
    gluon_kernel_name = _expected_gluon_residual_kernel_name()
    launched = _verify_residual_projection(
        args, residual, start, require_exact_residual=dtype is not torch.float32
    )
    if expected_gluon:
        assert launched == [gluon_kernel_name]
    else:
        assert gluon_kernel_name not in launched
    if dtype is torch.float32 or (not exact_sm120_available() and not expected_gluon):
        assert "residual_add_kernel" in launched
    else:
        assert "residual_add_kernel" not in launched


@pytest.mark.gpu
@_gpu_nvidia
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_residual_preserves_projection_rounding(dtype):
    _verify_projection_rounding(dtype, rows=64, features=64)


@pytest.mark.gpu
@_gpu_nvidia
@pytest.mark.parametrize("kind", ["gated", "two"])
def test_backend_fallback_keeps_residual_semantics(kind, monkeypatch):
    args, residual, start = _case(torch.bfloat16, 129, 192, 97, kind, torch.float32)
    dispatch = int8_dispatch.require_linear_backend(args[0])
    mock_cuda_target(monkeypatch, (8, 0))
    reference = _clone_residual(residual)
    projection = dispatch.linear_prepared(*args)
    _residual.apply_residual_add_triton(projection, reference, start)
    _verify_fallback_residual_semantics(dispatch, args, residual, start, projection, reference)


@pytest.mark.gpu
@_gpu_nvidia
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("case", ["offset", "width_tail", "non_contiguous"])
def test_sm120_tma_residual_falls_back_to_triton_for_unaligned_operands(dtype, case):
    features = 2560
    rows = 128 * max(2, device_multiprocessor_count(torch.device("cuda")) // 10)
    width = 264 if case == "width_tail" else 256
    args, residual, start = _case(dtype, rows, width, features, "two", torch.float32)
    qdata, scales, weight, weight_scales, bias, _ = args
    dispatch = int8_dispatch.require_linear_backend(qdata)
    assert dispatch.default_execution_plan(weight, rows=rows).gemm_kernel in (
        "gluon_tma",
        "gluon_async_copy",
    )
    if case == "offset":
        storage = torch.randint(-127, 128, (rows * width + 8,), device="cuda", dtype=torch.int8)
        storage[8:].copy_(qdata.reshape(-1))
        qdata = storage[8:].view(rows, width)
    elif case == "non_contiguous":
        weight_storage = torch.randint(
            -127, 128, (features, width + 16), device="cuda", dtype=torch.int8
        )
        weight = weight_storage[:, :width]
    original_base = residual.base.clone()
    reference = _clone_residual(residual)
    materialized = dispatch.linear_prepared(qdata, scales, weight, weight_scales, bias, dtype)
    _residual.apply_residual_add_triton(materialized, reference, start)
    with capture_triton_launches() as launched:
        actual = dispatch.linear_prepared_residual(
            qdata, scales, weight, weight_scales, bias, residual, row_offset=start
        )
    assert actual.data_ptr() == residual.output.view(-1, features)[start:].data_ptr()
    torch.testing.assert_close(residual.output, reference.output, atol=0, rtol=0)
    torch.testing.assert_close(residual.base, original_base, atol=0, rtol=0)
    assert "int8_tma_residual_gemm_nvidia_kernel" not in launched
    assert "int8_async_copy_residual_gemm_nvidia_kernel" not in launched
    if exact_sm120_available():
        assert "residual_add_kernel" not in launched
        assert "int8_residual_gemm_kernel" in launched
    else:
        assert "residual_add_kernel" in launched


@pytest.mark.gpu
@_gpu_nvidia
def test_sm120_tma_residual_compiles_once_across_row_counts_and_offsets():
    width, features = 256, 2560
    m1 = max(2, device_multiprocessor_count(torch.device("cuda")) // 10)
    torch.manual_seed(704)
    weight = torch.randint(-127, 128, (features, width), device="cuda", dtype=torch.int8)
    weight_scales = torch.rand(features, 1, device="cuda") * 0.03
    bias = torch.randn(features, device="cuda", dtype=torch.float32)
    dispatch = int8_dispatch.require_linear_backend(weight)
    with capture_triton_launch_metadata() as launches:
        for rows, row_offset in (
            (128 * m1, 0),
            (128 * (m1 - 1) + 1, 17),
            (128 * (2 * m1), 1024),
            (128 * (2 * m1 - 1) + 1, 4096),
        ):
            total = row_offset + rows + 9
            qdata = torch.randint(-127, 128, (rows, width), device="cuda", dtype=torch.int8)
            scales = torch.rand(rows, device="cuda") * 0.02
            base = torch.randn(total, features, device="cuda", dtype=torch.bfloat16)
            indices = torch.randint(-3, 3, (total,), device="cuda", dtype=torch.int64)
            gate = torch.randn(3, 3 * features, device="cuda", dtype=torch.bfloat16)[
                :, features : 2 * features
            ]
            previous_gate = torch.randn(5, 2 * features, device="cuda", dtype=torch.bfloat16)[
                :, :features
            ]
            residual = _residual.ResidualAdd(
                base,
                gate,
                indices,
                True,
                _residual.ReusableUpdate(torch.randn_like(base), previous_gate),
            )
            _residual.validate_residual_add(base, residual, features)
            dispatch.linear_prepared_residual(
                qdata, scales, weight, weight_scales, bias, residual, row_offset=row_offset
            )
    gluon_name = _expected_gluon_residual_kernel_name()
    assert all(meta["name"] == gluon_name for meta in launches)
    gluon_functions = {meta["function"] for meta in launches}
    assert len(gluon_functions) == 1
    assert len(launches) == 4


@pytest.mark.gpu
@_gpu_nvidia
def test_sm120_tma_residual_supports_cuda_graph_capture_and_replay():
    width, features = 256, 2560
    rows = 128 * max(2, device_multiprocessor_count(torch.device("cuda")) // 10)
    args, residual, start = _case(torch.bfloat16, rows, width, features, "two", torch.float32)
    qdata, scales, weight, weight_scales, bias, dtype = args
    dispatch = int8_dispatch.require_linear_backend(qdata)
    initial_base = residual.base.clone()
    initial_update = residual.reusable.update.clone()
    with capture_triton_launches() as launched:
        dispatch.linear_prepared_residual(
            qdata, scales, weight, weight_scales, bias, residual, row_offset=start
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dispatch.linear_prepared_residual(
                qdata, scales, weight, weight_scales, bias, residual, row_offset=start
            )
    gluon_name = _expected_gluon_residual_kernel_name()
    assert launched.count(gluon_name) == 2
    qdata.random_(-127, 128)
    residual.base.copy_(initial_base)
    residual.reusable.update.copy_(initial_update)
    reference = _clone_residual(residual)
    materialized = dispatch.linear_prepared(qdata, scales, weight, weight_scales, bias, dtype)
    _residual.apply_residual_add_triton(materialized, reference, start)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(residual.output, reference.output, atol=0, rtol=0)
    actual_rows = residual.output.view(-1, features)
    initial_rows = initial_update.view(-1, features)
    torch.testing.assert_close(actual_rows[:start], initial_rows[:start], rtol=0, atol=0)
    torch.testing.assert_close(
        actual_rows[start + rows :], initial_rows[start + rows :], rtol=0, atol=0
    )
    torch.testing.assert_close(residual.base, initial_base, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("arch", "dtype", "tile", "rows", "width", "features", "expected"),
    [
        ("gfx1201", torch.float16, (32, 32, 256, 4, 1), 16, 256, 256, True),
        ("gfx1201", torch.float16, (64, 64, 256, 8, 1), 64, 256, 512, True),
        ("gfx1201", torch.float16, (64, 256, 64, 8, 1), 64, 256, 512, True),
        ("gfx1201", torch.float16, (128, 64, 64, 8, 1), 129, 256, 512, True),
        ("gfx1201", torch.float16, (128, 256, 64, 8, 1), 64, 256, 512, True),
        ("gfx1201", torch.bfloat16, (128, 256, 64, 8, 1), 129, 256, 512, True),
        ("gfx1201", torch.bfloat16, (128, 128, 128, 8, 1), 1025, 8192, 2048, True),
        ("gfx1200", torch.bfloat16, (128, 256, 64, 8, 1), 129, 256, 512, True),
        ("gfx1100", torch.bfloat16, (128, 256, 64, 8, 1), 129, 256, 512, False),
        ("gfx1201", torch.float32, (128, 256, 64, 8, 1), 129, 256, 512, False),
        ("gfx1201", torch.bfloat16, (32, 32, 256, 4, 2), 16, 256, 256, False),
        ("gfx1201", torch.bfloat16, (16, 32, 256, 8, 1), 16, 256, 256, False),
        ("gfx1201", torch.bfloat16, (128, 512, 64, 8, 1), 129, 256, 512, False),
        ("gfx1201", torch.bfloat16, (128, 256, 64, 8, 1), 129, 256, 335, False),
        ("gfx1201", torch.bfloat16, (128, 256, 64, 8, 1), 129, 224, 512, False),
        ("gfx1201", torch.bfloat16, (128, 128, 128, 8, 1), 300000, 8192, 2048, False),
    ],
)
def test_rdna4_residual_epilogue_selection_boundaries(
    arch, dtype, tile, rows, width, features, expected
):
    block_m, block_n, block_k, num_warps, split_k = tile
    target = AcceleratorTarget("hip", arch)
    plan_target = target if target.is_supported else AcceleratorTarget("hip", "gfx1201")
    plan = replace(
        amd_backend.select_execution_plan(
            plan_target, in_features=width, rows=rows, out_features=features
        ),
        gemm_block_m=block_m,
        gemm_block_n=block_n,
        gemm_block_k=block_k,
        gemm_num_warps=num_warps,
        gemm_num_stages=2,
        gemm_group_m=8 if block_m >= 64 else 0,
        gemm_split_k=split_k,
    )
    operands = ResidualOperands(
        input_qdata=torch.empty((rows, width), device="meta", dtype=torch.int8),
        input_scale=torch.empty((rows,), device="meta", dtype=torch.float32),
        weight_qdata=torch.empty((features, width), device="meta", dtype=torch.int8),
        weight_scale=torch.empty((features, 1), device="meta", dtype=torch.float32),
        bias=None,
        output=torch.empty((rows, features), device="meta", dtype=dtype),
        residual_add=_residual.ResidualAdd(
            torch.empty((rows, features), device="meta", dtype=dtype),
            torch.empty((1, features), device="meta", dtype=dtype),
            torch.empty((rows,), device="meta", dtype=torch.int64),
            False,
        ),
        row_offset=0,
    )
    if expected:
        with (
            forbid_triton_driver("accepted residual"),
            pytest.raises(AssertionError, match="accepted residual"),
        ):
            amd_backend.try_launch_prepared_residual(operands, execution_plan=plan, target=target)
    else:
        with forbid_triton_driver("rejected residual launched"):
            assert (
                amd_backend.try_launch_prepared_residual(
                    operands, execution_plan=plan, target=target
                )
                is False
            )


@pytest.mark.gpu
@_gpu_rdna4
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("rows", "width", "features", "kind", "bias_dtype", "aligned"),
    [
        (16, 256, 256, "gated", torch.bfloat16, True),
        (48, 256, 256, "two", torch.float32, True),
        (64, 256, 512, "gated", None, True),
        (129, 256, 4096, "gated", None, True),
        (129, 256, 4096, "two", torch.float32, True),
        (1025, 8192, 2048, "two", torch.bfloat16, True),
        (129, 192, 335, "gated", torch.float16, False),
    ],
)
def test_amd_residual_projection_preserves_math_and_storage(
    dtype, rows, width, features, kind, bias_dtype, aligned
):
    args, residual, start = _case(dtype, rows, width, features, kind, bias_dtype, seed=307)
    fused = aligned and dtype in (torch.float16, torch.bfloat16)
    launched = _verify_residual_projection(args, residual, start, require_exact_residual=fused)
    if fused:
        assert "int8_residual_gemm_amd_kernel" in launched
        assert "residual_add_kernel" not in launched
    else:
        assert "residual_add_kernel" in launched


@pytest.mark.gpu
@_gpu_rdna4
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_amd_fused_residual_preserves_projection_rounding(dtype):
    launched = _verify_projection_rounding(dtype, rows=256, features=4096)
    assert "int8_residual_gemm_amd_kernel" in launched
    assert "residual_add_kernel" not in launched


@pytest.mark.gpu
@_gpu_rdna4
@pytest.mark.parametrize("kind", ["gated", "two"])
def test_amd_backend_fallback_keeps_residual_semantics(kind):
    args, residual, start = _case(torch.bfloat16, 129, 224, 4096, kind, torch.float32, seed=307)
    amd = int8_dispatch.require_linear_backend(args[0])
    reference = _clone_residual(residual)
    projection = amd.linear_prepared(*args)
    _residual.apply_residual_add_triton(projection, reference, start)
    _verify_fallback_residual_semantics(amd, args, residual, start, projection, reference)
