"""SM89 and SM120 project dense D128 heads with Gluon kernels, and other shapes with Triton."""

import sys
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import triton
from _accelerators import exact_sm120_available, mock_cuda_target, sm89_available
from _nvidia_resources import PROJECTION_SPILL_STORE_BUDGET_BYTES, compile_with_spill_stores
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

from piper_kernels._triton._nvidia import tma as gluon_tma
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._projected.convrot.int8_piper import (
    _launch,
    validation,
)
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import backend as nv_backend
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import kernels as nv_kernels
from piper_kernels.attention._projected.convrot.int8_piper._nvidia import launch as nv_launch
from piper_kernels.attention._projected.convrot.int8_piper.contracts import (
    DenseKeyOperands,
    DenseProjectionInputs,
    DenseQueryOperands,
    DenseValueOperands,
)

from .test_query import _launch_query_projection

_SM120_TARGET = AcceleratorTarget("cuda", "sm120")
_CUDA_ARCHS = [(8, 9), (12, 0)]
# Only Q and K produce Q/K scales, so V runs once.
_OPERATION_GRANULARITIES = [
    ("query", "per_warp"),
    ("query", "per_thread"),
    ("key", "per_warp"),
    ("key", "per_thread"),
    ("value", "per_warp"),
]
# Each kernel varies only the constexprs it reads: Q its scale granularity.
_COMPILE_VARIANTS = [
    *(("query", variant) for variant in ("full_tiles", "masked_tail", "per_warp")),
    ("query", "bias_without_norm"),
    *(("key", variant) for variant in ("full_tiles", "masked_tail", "bias_without_norm")),
    *(("value", variant) for variant in ("full_tiles", "masked_tail", "bias_without_norm")),
]
_NVIDIA_DENSE_PROJECTION = exact_sm120_available() or sm89_available()


def _operands(
    device, *, batch=2, sequence=193, heads=3, input_features=256, head_dim=128, rotary_dim=96
):
    angles = torch.rand((sequence, rotary_dim), device=device).mul_(2 * torch.pi)
    return (
        torch.randint(
            -127, 128, (batch, sequence, input_features), device=device, dtype=torch.int8
        ),
        torch.rand((batch, sequence), device=device).mul_(0.01).add_(0.001),
        torch.randint(
            -127, 128, (heads * head_dim, input_features), device=device, dtype=torch.int8
        ),
        torch.rand((heads * head_dim, 1), device=device).mul_(0.01).add_(0.001),
        torch.rand(head_dim, device=device).add_(0.5).bfloat16(),
        angles.cos(),
        angles.sin(),
    )


def _outputs(operation, device, *, rows, batch=2, heads=3, head_dim=128, granularity="per_thread"):
    """Allocate sentinel-filled outputs, so unwritten elements compare equal."""
    shape = (batch, rows, heads, head_dim)
    with torch.device(device):
        if operation == "query":
            outputs = validation.allocate_query_outputs(
                torch.empty(0, dtype=torch.int8), shape, granularity
            )
        elif operation == "key":
            outputs = validation.allocate_key_outputs(
                torch.empty(0, dtype=torch.int8), shape, granularity
            )
        else:
            outputs = validation.allocate_value_outputs(torch.empty(0, dtype=torch.int8), shape)
    for tensor in outputs:
        tensor.fill_(99 if tensor.dtype is torch.int8 else -7.0)
    return outputs


def _nv_plan_for(
    input_qdata: torch.Tensor,
    weight_qdata: torch.Tensor,
    *,
    operation: str,
    head_dim: int,
    rotary_dim: int = 0,
    target: AcceleratorTarget | None = None,
):
    resolved_target = (
        AcceleratorTarget.from_device(input_qdata.device) if target is None else target
    )
    return nv_backend.BACKEND.plan_projection(
        resolved_target,
        DenseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=input_qdata.shape[2],
            heads=weight_qdata.shape[0] // head_dim,
            rotary_dim=rotary_dim,
            operands_aligned=nv_launch.check_operands_aligned(input_qdata, weight_qdata),
        ),
    )


def _run_nv(
    operation,
    operands,
    out,
    *,
    bias=None,
    window=(64, 129),
    causal=False,
    plan=None,
    triton_only=False,
):
    input_qdata, input_scale, weight_qdata, weight_scale, norm_weight, cos, sin = operands
    if operation == "query":
        q_ops = DenseQueryOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            norm_weight=norm_weight,
            cos=cos,
            sin=sin,
            norm_epsilon=1e-5,
            softmax_scale=out[0].shape[3] ** -0.5,
            out=out,
            bias=bias,
            chunk_start=window[0],
            chunk_rows=window[1],
        )
        if triton_only:
            assert plan is not None
            _launch.launch_triton_query(q_ops, plan)
        else:
            nv_backend.BACKEND.project_query(q_ops, plan=plan)
    elif operation == "key":
        k_ops = DenseKeyOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            norm_weight=norm_weight,
            cos=cos,
            sin=sin,
            norm_epsilon=1e-5,
            out=out,
            bias=bias,
        )
        if triton_only:
            assert plan is not None
            _launch.launch_triton_key(k_ops, plan)
        else:
            nv_backend.BACKEND.project_key(k_ops, plan=plan)
    else:
        v_ops = DenseValueOperands(
            input_qdata=input_qdata,
            input_scale=input_scale,
            weight_qdata=weight_qdata,
            weight_scale=weight_scale,
            is_causal=causal,
            out=out,
            bias=bias,
        )
        if triton_only:
            assert plan is not None
            _launch.launch_triton_value(v_ops, plan)
        else:
            nv_backend.BACKEND.project_value(v_ops, plan=plan)


@pytest.mark.parametrize(
    ("head_dim", "input_features", "rotary_dim", "supported"),
    [
        (128, 256, 96, True),
        (128, 320, 32, True),
        (128, 256, 128, True),
        # Feature-bit RoPE needs rotary widths in multiples of 32.
        (128, 256, 48, False),
        # cp.async copies whole K64 slices.
        (128, 272, 96, False),
        (64, 256, 32, False),
    ],
)
@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize("capability", _CUDA_ARCHS, ids=["sm89", "sm120"])
def test_every_target_uses_gluon_only_for_supported_projections(
    monkeypatch, capability, operation, head_dim, input_features, rotary_dim, supported
):
    mock_cuda_target(monkeypatch, capability)
    with FakeTensorMode():
        operands = _operands(
            "cuda:0", input_features=input_features, head_dim=head_dim, rotary_dim=rotary_dim
        )
        plan = _nv_plan_for(
            operands[0],
            operands[2],
            operation=operation,
            head_dim=head_dim,
            rotary_dim=0 if operation == "value" else rotary_dim,
        )
        triton_fallback = _nv_plan_for(
            operands[0],
            _operands("cuda:0", input_features=input_features, head_dim=128)[2],
            operation=operation,
            head_dim=64,
            rotary_dim=0,
        )
    # V has no RoPE, so only its head and input widths matter.
    uses_gluon = supported or (
        operation == "value" and head_dim == 128 and input_features % 64 == 0
    )
    expected_kernel = (
        ("gluon_tma" if capability == (12, 0) else "gluon_async_copy") if uses_gluon else "triton"
    )
    assert plan.kernel == expected_kernel
    if not uses_gluon and head_dim == 128:
        assert plan == triton_fallback


@pytest.mark.parametrize("capability", _CUDA_ARCHS, ids=["sm89", "sm120"])
@pytest.mark.parametrize("operand_index", [0, 2], ids=["input", "weight"])
def test_execution_plan_requires_contiguous_operands(monkeypatch, capability, operand_index):
    mock_cuda_target(monkeypatch, capability)
    with FakeTensorMode():
        operands = list(_operands("cuda:0", batch=1, sequence=192, heads=2))
        operands[0] = operands[0][:, ::2, :] if operand_index == 0 else operands[0]
        operands[2] = operands[2][::2, :] if operand_index == 2 else operands[2]
        assert not operands[operand_index].is_contiguous()
        plan = _nv_plan_for(
            operands[0],
            operands[2],
            operation="query",
            head_dim=128,
            rotary_dim=96,
        )
    assert plan.kernel == "triton"


@pytest.mark.parametrize("operation", ["query", "key", "value"])
@pytest.mark.parametrize(
    ("capability", "heads_per_program", "num_warps"),
    # SM120's two-head tiles exceed SM89's shared memory.
    [((8, 9), 1, 4), ((12, 0), 2, 8)],
)
def test_unaligned_operands_use_the_target_triton_schedule(
    monkeypatch, operation, capability, heads_per_program, num_warps
):
    mock_cuda_target(monkeypatch, capability)
    with FakeTensorMode():
        unaligned = torch.empty((2, 193, 5376 + 8), device="cuda:0", dtype=torch.int8)[..., :5376]
        weight = torch.empty((384, 5376), device="cuda:0", dtype=torch.int8)
        plan = _nv_plan_for(
            unaligned,
            weight,
            operation=operation,
            head_dim=128,
            rotary_dim=0 if operation == "value" else 96,
        )
    assert plan.kernel == "triton"
    assert (plan.heads_per_program, plan.num_warps, plan.block_k) == (
        heads_per_program,
        num_warps,
        128,
    )


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (9, 0), (10, 0)])
def test_other_nvidia_targets_have_no_dense_projection_policy(monkeypatch, capability):
    mock_cuda_target(monkeypatch, capability)
    with FakeTensorMode():
        x = torch.empty((1, 128, 256), device="cuda:0", dtype=torch.int8)
        w = torch.empty((256, 256), device="cuda:0", dtype=torch.int8)
        with pytest.raises(ValueError, match="no NVIDIA tuning"):
            _nv_plan_for(x, w, operation="value", head_dim=128)


@pytest.mark.gpu
@pytest.mark.skipif(not _NVIDIA_DENSE_PROJECTION, reason="requires NVIDIA SM89 or exact SM120")
@pytest.mark.parametrize(("operation", "granularity"), _OPERATION_GRANULARITIES)
def test_public_ops_dispatch_gluon_and_triton_kernels_on_hardware(operation, granularity):
    def run_op(operands):
        if operation == "query":
            return _launch_query_projection(
                *operands, 1e-5, 128**-0.5, head_dim=128, qk_quantization=granularity
            )
        if operation == "key":
            return torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
                *operands, 1e-5, head_dim=128, qk_quantization=granularity
            )
        return torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
            *operands[:4], head_dim=128, is_causal=False
        )

    def trace_kernels(operands):
        # Warm up so JIT compilation does not mix compile hooks with launch trace.
        run_op(operands)
        torch.cuda.synchronize()
        names = []

        def hook(meta) -> None:
            names.append(meta.get().get("name"))

        triton.knobs.runtime.launch_enter_hook.add(hook)
        try:
            run_op(operands)
            torch.cuda.synchronize()
        finally:
            triton.knobs.runtime.launch_enter_hook.remove(hook)
        return names

    # Full tiles (384 rows) plus one masked tail (64 rows) -> 2 Gluon launches for seq=448.
    aligned_ops = _operands("cuda", batch=2, sequence=448, input_features=256, rotary_dim=96)
    gluon_launches = trace_kernels(aligned_ops)
    expected_gluon = f"int8_piper_project_{operation}_nvidia_kernel"
    expected_triton = f"int8_piper_project_{operation}_kernel"
    assert gluon_launches.count(expected_gluon) == 2
    assert expected_triton not in gluon_launches
    if operation == "key":
        assert "piper_quantize_key_k1024_kernel" in gluon_launches
    elif operation == "value":
        assert "int8_piper_project_prepared_chunk_means_kernel" in gluon_launches

    # Unaligned input_features=272 falls back cleanly to Triton projection kernels.
    unaligned_ops = _operands("cuda", batch=2, sequence=193, input_features=272, rotary_dim=96)
    triton_launches = trace_kernels(unaligned_ops)
    assert triton_launches.count(expected_triton) == 2
    assert expected_gluon not in triton_launches


@pytest.mark.parametrize("operation", ["query", "key", "value"])
def test_sm120_tma_launches_use_descriptors_and_skip_empty_batches(monkeypatch, operation):
    kernel_attr = f"int8_piper_project_{operation}_nvidia_kernel"
    kernel = MagicMock()
    monkeypatch.setattr(nv_launch, kernel_attr, kernel)
    monkeypatch.setattr(torch.cuda, "device", lambda _device=None: nullcontext())
    monkeypatch.setattr(nv_launch, "project_value_chunk_means", Mock())
    monkeypatch.setattr(nv_launch.piper_quantization, "prepare_chunk_centered_key", Mock())
    descriptors = [object(), object()]
    descriptor_builder = Mock(side_effect=descriptors)
    monkeypatch.setattr(gluon_tma, "build_matrix_descriptor", descriptor_builder)
    tma_plan = nv_backend.BACKEND.plan_projection(
        _SM120_TARGET,
        DenseProjectionInputs(
            operation=operation,
            head_dim=128,
            input_features=256,
            heads=3,
            rotary_dim=96,
            operands_aligned=True,
        ),
    )
    assert tma_plan.kernel == "gluon_tma"
    with FakeTensorMode():
        operands = _operands("cuda:1", batch=1, sequence=128)
        out = _outputs(operation, "cuda:1", rows=128, batch=1)
        _run_nv(operation, operands, out, window=(0, 128), plan=tma_plan)
    assert descriptor_builder.call_count == 2
    kernel.__getitem__.return_value.assert_called_once()
    call = kernel.__getitem__.return_value.call_args
    assert call.args[0] is descriptors[0]
    assert call.args[2] is descriptors[1]

    descriptor_builder.reset_mock()
    kernel.reset_mock()
    with FakeTensorMode():
        empty_operands = _operands("cuda:1", batch=0, sequence=128)
        empty_out = _outputs(operation, "cuda:1", rows=128, batch=0)
        _run_nv(operation, empty_operands, empty_out, window=(0, 128), plan=tma_plan)
    descriptor_builder.assert_not_called()
    kernel.__getitem__.assert_not_called()


# Register allocation depends on the specialized input width, and small widths can
# hide spills that production widths show, so kernels compile at H3's 5376 features.
_INPUT_FEATURES = 5376

_POINTER_TYPES = {
    "input_ptr": "*i8",
    "weight_ptr": "*i8",
    "query_ptr": "*i8",
    "value_ptr": "*i8",
    "stored_ptr": "*bf16",
    "norm_weight_ptr": "*bf16",
    "bias_ptr": "*bf16",
}
_TMA_DESCRIPTOR_SIGNATURE = (
    f"tensordesc<i8[128,64],{gl.NVMMASharedLayout.get_default_for([128, 64], gl.int8)!r}>"
)


def _compile_dense_kernel(architecture, operation, variant, *, input_features, use_tma):
    function = getattr(nv_kernels, f"int8_piper_project_{operation}_nvidia_kernel")
    constants = {
        "input_features": input_features,
        "heads": 3,
        "rotary_dim": 96,
        "norm_epsilon": 1e-5,
        "softmax_scale": 128**-0.5,
        "per_thread_scales": variant != "per_warp",
        "is_causal": variant == "causal",
        "mask_rows": variant != "full_tiles",
    }
    constants = {name: value for name, value in constants.items() if name in function.arg_names}
    signature, attributes = {}, {}
    for index, name in enumerate(function.arg_names):
        if name in constants:
            continue
        omitted_bias = name == "bias_ptr" and variant != "bias_without_norm"
        omitted_norm = name == "norm_weight_ptr" and variant == "bias_without_norm"
        if omitted_bias or omitted_norm:
            constants[name], signature[name] = None, "constexpr"
        elif use_tma and name in ("input_ptr", "weight_ptr"):
            signature[name] = _TMA_DESCRIPTOR_SIGNATURE
        elif name.endswith("_ptr"):
            signature[name] = _POINTER_TYPES.get(name, "*fp32")
            # Launches specialize PyTorch's 16-byte-aligned allocations; cp.async relies on it.
            attributes[(index,)] = [["tt.divisibility", 16]]
        else:
            signature[name] = "i32"
    compiled, spill_stores = compile_with_spill_stores(
        GluonASTSource(function, signature, constexprs=constants, attrs=attributes),
        GPUTarget("cuda", architecture, 32),
        {"num_warps": 4},
    )
    assert compiled.asm["cubin"]
    # Two programs share each SM's 99 KiB of shared memory.
    assert compiled.metadata.shared <= 99 * 1024 // 2
    assert spill_stores <= PROJECTION_SPILL_STORE_BUDGET_BYTES
    truncations = [line for line in compiled.asm["ttgir"].splitlines() if "arith.truncf" in line]
    # K rounds its transformed rows to BF16 for the centered encoder; Q and V stay FP32.
    assert bool(truncations) is (operation == "key")
    if operation == "key":
        assert all("f32" in line and "bf16" in line for line in truncations)


_SM120_TMA_COMPILE_CASES = [
    *(
        pytest.param(
            _INPUT_FEATURES, operation, variant, id=f"k{_INPUT_FEATURES}-{operation}-{variant}"
        )
        for operation, variant in _COMPILE_VARIANTS
    ),
    # Non-multiple-of-3-stage K-loop smoke coverage at 4096 without doubling all 10 variants.
    pytest.param(4096, "query", "per_warp", id="k4096-query-per_warp-smoke"),
    pytest.param(4096, "key", "masked_tail", id="k4096-key-masked_tail-smoke"),
    pytest.param(4096, "value", "bias_without_norm", id="k4096-value-bias_without_norm-smoke"),
]


# SM120 always dispatches TMA (gluon_tma) in production and is covered below.
@pytest.mark.skipif(sys.platform != "linux", reason="offline compiler coverage on Linux")
@pytest.mark.parametrize(("operation", "variant"), _COMPILE_VARIANTS)
def test_gluon_kernels_compile_for_two_programs_per_sm(operation, variant):
    _compile_dense_kernel(89, operation, variant, input_features=_INPUT_FEATURES, use_tma=False)


@pytest.mark.skipif(sys.platform != "linux", reason="offline compiler coverage on Linux")
@pytest.mark.parametrize(("input_features", "operation", "variant"), _SM120_TMA_COMPILE_CASES)
def test_sm120_tma_kernels_compile_for_two_programs_per_sm(input_features, operation, variant):
    _compile_dense_kernel(120, operation, variant, input_features=input_features, use_tma=True)


def _assert_matches(operation, actual, expected):
    if operation == "value":
        # V shares the Triton projection and per-token quantization arithmetic.
        for left, right in zip(actual, expected, strict=True):
            assert torch.equal(left, right)
        return
    codes = (actual[0].to(torch.int16) - expected[0].to(torch.int16)).abs()
    assert int(codes.max()) <= 1
    assert float((codes > 0).float().mean()) < 1e-4
    # K scales come from BF16 K storage, where 1-ulp FP32 differences can cross a rounding
    # boundary, as between dense and sparse K.
    torch.testing.assert_close(
        actual[1], expected[1], rtol=3e-3 if operation == "key" else 1e-5, atol=0
    )
    if operation == "key":
        torch.testing.assert_close(actual[2], expected[2], rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not _NVIDIA_DENSE_PROJECTION, reason="requires NVIDIA SM89 or exact SM120")
@pytest.mark.parametrize(("operation", "granularity"), _OPERATION_GRANULARITIES)
@pytest.mark.parametrize(
    "case",
    [
        # Five K64 slices do not fill whole three-stage rounds; the Q window starts mid-sequence.
        {"batch": 2, "sequence": 1000, "input_features": 320, "window": (128, 700)},
        # The last 128-row tile ends 64 rows past the padded storage.
        {"batch": 1, "sequence": 4160, "rotary_dim": 64, "window": (0, 4160), "causal": True},
        {"batch": 2, "sequence": 1024, "rotary_dim": 128, "bias": True, "window": (896, 128)},
        {"batch": 1, "sequence": 200, "rotary_dim": 32, "affine": False, "window": (0, 77)},
    ],
)
def test_gluon_projections_match_the_triton_launchers(operation, granularity, case):
    torch.manual_seed(1113)
    batch, sequence = case["batch"], case["sequence"]
    operands = _operands(
        "cuda",
        batch=batch,
        sequence=sequence,
        input_features=case.get("input_features", 256),
        rotary_dim=case.get("rotary_dim", 96),
    )
    if not case.get("affine", True):
        operands = (*operands[:4], None, *operands[5:])
    options = {
        "bias": torch.randn(3 * 128, device="cuda").bfloat16() if case.get("bias") else None,
        "window": case["window"],
        "causal": case.get("causal", False),
    }
    rows = case["window"][1] if operation == "query" else sequence
    allocation = {"rows": rows, "batch": batch, "granularity": granularity}
    expected = _outputs(operation, "cuda", **allocation)
    actual = _outputs(operation, "cuda", **allocation)
    base_plan = _nv_plan_for(
        operands[0],
        operands[2],
        operation=operation,
        head_dim=128,
        rotary_dim=0 if operation == "value" else case.get("rotary_dim", 96),
    )
    triton_plan = replace(
        base_plan,
        kernel="triton",
        block_m=64,
        heads_per_program=1,
        num_warps=4,
        block_k=128,
    )

    _run_nv(operation, operands, expected, plan=triton_plan, triton_only=True, **options)
    _run_nv(operation, operands, actual, **options)

    _assert_matches(operation, actual, expected)


@pytest.mark.gpu
@pytest.mark.skipif(not exact_sm120_available(), reason="requires exact NVIDIA SM120")
@pytest.mark.parametrize(("operation", "granularity"), _OPERATION_GRANULARITIES)
@pytest.mark.parametrize("input_features", [64, 128, 192, 320, 4096, 5376])
def test_sm120_tma_projections_match_async_copy(operation, granularity, input_features):
    torch.manual_seed(1913 + input_features)
    batch, sequence, heads = 2, 193, 3
    operands = _operands(
        "cuda", batch=batch, sequence=sequence, heads=heads, input_features=input_features
    )
    window = (64, 129)
    rows = window[1] if operation == "query" else sequence
    allocation = {"rows": rows, "batch": batch, "heads": heads, "granularity": granularity}
    plan = _nv_plan_for(operands[0], operands[2], operation=operation, head_dim=128, rotary_dim=96)
    assert plan.kernel == "gluon_tma"
    actual = _outputs(operation, "cuda", **allocation)
    expected = _outputs(operation, "cuda", **allocation)
    _run_nv(operation, operands, actual, window=window, plan=plan)
    _run_nv(
        operation,
        operands,
        expected,
        window=window,
        plan=replace(plan, kernel="gluon_async_copy"),
    )
    if operation == "query":
        assert torch.equal(actual[0].view(torch.uint8), expected[0].view(torch.uint8))
        # Triton's default FP fusion can shift an epilogue FMA by 1 ULP at small K.
        assert int((actual[1].view(torch.int32) - expected[1].view(torch.int32)).abs().max()) <= 1
    else:
        for left, right in zip(actual, expected, strict=True):
            assert torch.equal(left.view(torch.uint8), right.view(torch.uint8))
