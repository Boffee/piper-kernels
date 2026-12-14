"""K1024 and V1024 centering and dense per-token V remain intact under projection fusion."""

import pytest
import torch
from _accelerators import forbid_device_probes
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import piper_attention
from piper_kernels.attention._kernels.qk_quantization.int8.sage import dispatch as quantization
from piper_kernels.attention._piper import dispatch
from piper_kernels.attention._piper import validation as piper_validation
from piper_kernels.attention._piper._nvidia import launch as nvidia
from piper_kernels.attention._projected.convrot.int8_piper import ops, validation
from piper_kernels.attention._projected.convrot.int8_piper.reference import (
    reference_project_value,
    reference_qk_transform,
    unpack_amd_value_codes,
)

from .test_query import _NATIVE, _operands, _qk_quantization

_ = ops


def _key_reference(operands, bias, head_dim):
    x, xs, w, ws, norm, cos, sin = operands
    return reference_qk_transform(
        x, xs, w, ws, norm, cos, sin, 1e-6, head_dim=head_dim, bias=bias
    ).float()


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("sequence", [1, 65, 193, 1025])
@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("granularity", ["per_warp", "per_thread"])
def test_key_uses_chunked_post_transform_mean(head_dim, sequence, affine, granularity):
    operands = _operands("cuda", sequence=sequence, head_dim=head_dim, affine=affine)
    bias = torch.randn(3 * head_dim, device="cuda")
    actual, scales, centers = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
        *operands, 1e-6, bias, head_dim=head_dim, qk_quantization=granularity
    )
    reference = _key_reference(operands, bias, head_dim).bfloat16()
    expected, expected_scale, expected_center = dispatch.prepare_chunk_centered_key(
        reference,
        grouped=granularity == "per_warp",
        storage_key_length=actual.shape[2],
    )
    assert (actual.int() - expected.int()).abs().max() <= 1
    torch.testing.assert_close(
        scales[:, :, : expected_scale.shape[2]],
        expected_scale,
        atol=2e-7,
        rtol=1e-3 if granularity == "per_thread" else 3e-5,
    )
    torch.testing.assert_close(centers, expected_center, atol=2e-4, rtol=1e-3)
    assert torch.count_nonzero(actual[:, :, sequence:]) == 0


@pytest.mark.gpu
@_NATIVE
def test_key_storage_preserves_values_above_fp16_range():
    operands = _operands("cuda", sequence=65, head_dim=64)
    operands[4].fill_(131072)
    reference = _key_reference(operands, None, 64).bfloat16()
    assert reference.abs().max() > torch.finfo(torch.float16).max
    actual, scales, centers = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
        *operands, 1e-6, head_dim=64, qk_quantization="per_warp"
    )
    expected, expected_scales, expected_centers = dispatch.prepare_chunk_centered_key(
        reference, grouped=True, storage_key_length=actual.shape[2]
    )
    assert torch.isfinite(scales).all()
    assert torch.isfinite(centers).all()
    assert (actual.short() - expected.short()).abs().max() <= 1
    torch.testing.assert_close(scales, expected_scales, atol=2e-7, rtol=3e-5)
    torch.testing.assert_close(centers, expected_centers, atol=1e-2, rtol=1e-3)


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("sequence", [1, 65, 193, 1025])
@pytest.mark.parametrize("causal", [False, True])
def test_value_uses_per_token_scales_and_correct_centering(head_dim, sequence, causal):
    operands = _operands("cuda", sequence=sequence, head_dim=head_dim)
    bias = torch.randn(3 * head_dim, device="cuda")
    codes, multipliers, mean = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
        *operands[:4],
        bias,
        head_dim=head_dim,
        is_causal=causal,
    )
    expected_codes_bhds, expected_multipliers, expected_means = reference_project_value(
        *operands[:4], head_dim=head_dim, bias=bias, packed_amd=False
    )
    expected_codes = expected_codes_bhds.transpose(2, 3)[:, :, :sequence]
    torch.testing.assert_close(mean, expected_means, atol=3e-5, rtol=3e-5)
    if torch.version.hip is not None:
        codes = unpack_amd_value_codes(codes, 3, head_dim).transpose(2, 3)
    scales = expected_multipliers[:, :, :sequence] / 255.0
    decoded_actual = (
        codes[:, :, :, :sequence].transpose(2, 3).float()
        * (multipliers[:, :, :sequence] / 255)[..., None]
    )
    decoded_expected = expected_codes.float() * scales[..., None]
    assert ((decoded_actual - decoded_expected).abs() <= scales[..., None] * 1.02 + 2e-5).all()
    if sequence > 1 and sequence % 1024 != 1:
        assert (
            codes[:, :, :, :sequence].transpose(2, 3).int() - expected_codes.int()
        ).abs().max() <= 1
    torch.testing.assert_close(
        multipliers[:, :, :sequence],
        expected_multipliers[:, :, :sequence],
        atol=2e-5,
        rtol=3e-5,
    )
    assert torch.count_nonzero(codes[:, :, :, sequence:]) == 0


@pytest.mark.gpu
@_NATIVE
def test_causal_value_does_not_reduce_or_depend_on_future_rows():
    operands = _operands("cuda", sequence=1057)
    first = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
        *operands[:4], head_dim=64, is_causal=True
    )
    operands[0][:, 1024:].zero_()
    second = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
        *operands[:4], head_dim=64, is_causal=True
    )
    torch.testing.assert_close(first[1][:, :, :1024], second[1][:, :, :1024], atol=0, rtol=0)
    torch.testing.assert_close(first[2][:, :, :1], second[2][:, :, :1], atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not AcceleratorTarget.from_device(torch.device("cuda")).is_nvidia_cuda,
    reason="NVIDIA native comparison",
)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sequence", [65, 1025])
def test_padded_quantized_boundary_matches_native_dense(head_dim, causal, dtype, sequence):
    torch.manual_seed(333)
    q = torch.randn(2, 4, sequence, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(
        2, 2, sequence if causal else sequence + 17, head_dim, device="cuda", dtype=dtype
    )
    v = torch.randn_like(k)
    target = AcceleratorTarget.from_device(q.device)
    if not dispatch.supports_quantized_query(target):
        pytest.skip("requires native quantized-Q Piper")
    grouped = dispatch.select_qk_quantization(target) == "per_warp"
    plan = dispatch.select_execution_plan(target, head_dim=head_dim, is_causal=causal)
    context = nvidia.prepare_context(k, v, is_causal=causal, execution_plan=plan)
    qdata, qs = quantization.prepare_query(
        q, head_dim**-0.5, grouped=grouped, storage_query_length=(sequence + 63) // 64 * 64
    )
    quantized_context = dispatch.prepare_quantized_context(
        context.key,
        context.key_scale,
        context.key_center,
        context.value,
        context.value_scale_multiplier,
        context.value_mean,
        key_length=k.shape[2],
        is_causal=causal,
    )
    actual = torch.empty((2, 4, sequence, head_dim), device="cuda", dtype=dtype)
    dispatch.launch_quantized_attention_into(quantized_context, qdata, qs, actual)
    expected = piper_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal
    ).transpose(1, 2)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("batch", [0, 2])
def test_context_fake_paths_do_not_probe_hardware(monkeypatch, batch):
    forbid_device_probes(monkeypatch, "fake execution must not probe hardware")
    with FakeTensorMode():
        operands = list(_operands("cuda:0"))
        operands[0] = torch.empty((batch, 65, 272), device="cuda:0", dtype=torch.int8)
        operands[1] = torch.empty((batch, 65), device="cuda:0")
        k, ks, kc = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
            *operands, 1e-6, head_dim=64, qk_quantization="per_warp"
        )
        v, mult, mean = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
            *operands[:4], head_dim=64, is_causal=True
        )
        piper_validation.validate_quantized_context(
            k,
            ks,
            kc,
            v,
            mult,
            mean,
            query_shape=(batch, 6, 65, 64),
            query_device=k.device,
            key_length=65,
            is_causal=True,
            output_dtype=torch.bfloat16,
        )


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("causal", [False, True])
def test_zero_projection_retains_usable_scales_and_opcheck(causal):
    operands = _operands("cuda", sequence=65)
    operands[0].zero_()
    k, ks, kc = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
        *operands, 1e-6, head_dim=64, qk_quantization="per_warp"
    )
    v, mult, mean = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
        *operands[:4], head_dim=64, is_causal=causal
    )
    assert torch.count_nonzero(k) == 0
    assert torch.count_nonzero(kc) == 0
    assert torch.count_nonzero(v) == 0
    assert torch.count_nonzero(mean) == 0
    assert (ks > 0).all()
    assert (mult > 0).all()
    torch.library.opcheck(
        torch.ops.piper_kernels.convrot_int8_piper_project_key.default,
        (*operands, 1e-6),
        kwargs={"head_dim": 64, "qk_quantization": "per_warp"},
    )
    torch.library.opcheck(
        torch.ops.piper_kernels.convrot_int8_piper_project_value.default,
        tuple(operands[:4]),
        kwargs={"head_dim": 64, "is_causal": causal},
    )


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("granularity", ["per_warp", "per_thread"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_key_chunk_does_not_depend_on_future_chunks(granularity, head_dim):
    operands = _operands("cuda", sequence=1057, head_dim=head_dim)
    first = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
        *operands, 1e-6, head_dim=head_dim, qk_quantization=granularity
    )
    operands[0][:, 1024:].zero_()
    second = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
        *operands, 1e-6, head_dim=head_dim, qk_quantization=granularity
    )
    scale_count = 16 if granularity == "per_warp" else 1024
    torch.testing.assert_close(first[0][:, :, :1024], second[0][:, :, :1024], atol=0, rtol=0)
    torch.testing.assert_close(
        first[1][:, :, :scale_count], second[1][:, :, :scale_count], atol=0, rtol=0
    )
    torch.testing.assert_close(first[2][:, :, :1], second[2][:, :, :1], atol=0, rtol=0)


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("input_features", [256, 272])
@pytest.mark.parametrize("constant_value", [2.0**100, -(2.0**100)])
def test_value_bounds_large_constant_chunk_scale(input_features, constant_value):
    input_qdata = torch.zeros((1, 1088, input_features), device="cuda", dtype=torch.int8)
    input_scale = torch.ones((1, 1088), device="cuda", dtype=torch.float32)
    weight_qdata = torch.zeros((2 * 128, input_features), device="cuda", dtype=torch.int8)
    weight_qdata[:, 0] = 1
    input_qdata[:, 1024:, 0] = 1
    weight_scale = torch.ones((2 * 128, 1), device="cuda", dtype=torch.float32)
    bias = torch.full((2 * 128,), constant_value, device="cuda", dtype=torch.bfloat16)

    v, multipliers, mean = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
        input_qdata,
        input_scale,
        weight_qdata,
        weight_scale,
        bias=bias,
        head_dim=128,
        is_causal=False,
    )

    assert not bool(v.any())
    torch.testing.assert_close(mean, torch.full_like(mean, constant_value), atol=0, rtol=0)
    assert bool((multipliers >= abs(constant_value) * (2.0**-80) * 255.0).all())
    if torch.version.hip is None and torch.cuda.get_device_capability(v.device) in (
        (8, 9),
        (12, 0),
    ):
        granularity = _qk_quantization(v.device)
        q = torch.zeros((1, 2, 1088, 128), device="cuda", dtype=torch.bfloat16)
        qdata, qs = quantization.prepare_query(
            q, 128**-0.5, grouped=granularity == "per_warp", storage_query_length=1088
        )
        k_int8 = torch.zeros((1, 2, 1088, 128), device="cuda", dtype=torch.int8)
        k_scales = torch.ones(
            (1, 2, 1088 // 64 if granularity == "per_warp" else 1088),
            device="cuda",
            dtype=torch.float32,
        )
        k_center = torch.zeros((1, 2, 2, 128), device="cuda", dtype=torch.float32)
        quantized_context = dispatch.prepare_quantized_context(
            k_int8,
            k_scales,
            k_center,
            v,
            multipliers,
            mean,
            key_length=1088,
            is_causal=False,
        )
        out = torch.empty((1, 2, 1088, 128), device="cuda", dtype=torch.bfloat16)
        dispatch.launch_quantized_attention_into(quantized_context, qdata, qs, out)
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, torch.full_like(out, constant_value), atol=0, rtol=0)


class _MetadataOnly(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        raise AssertionError(f"validation performed a tensor operation: {func}")


class _OutputOnly(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func is torch.ops.aten.new_empty.default
        return func(*args, **(kwargs or {}))


def _inputs(*, batch=2, device="cpu"):
    x = torch.empty(batch, 65, 256, device=device, dtype=torch.int8)
    xs = torch.empty(batch, 65, device=device)
    w = torch.empty(128, 256, device=device, dtype=torch.int8)
    ws = torch.empty(128, 1, device=device)
    return [x, xs, w, ws]


def _native_inputs(*, batch=2, device="cpu"):
    q = torch.empty(batch, 4, 128, 64, device=device, dtype=torch.int8)
    qs = torch.empty(batch, 4, 4, device=device)
    k = torch.empty(batch, 2, 128, 64, device=device, dtype=torch.int8)
    ks = torch.empty(batch, 2, 2, device=device)
    kc = torch.empty(batch, 2, 1, 64, device=device)
    v = torch.empty(batch, 2, 64, 128, device=device, dtype=torch.int8)
    mult, mean = (
        torch.empty(batch, 2, 128, device=device),
        torch.empty(batch, 2, 1, 64, device=device),
    )
    return [q, qs, k, ks, kc, v, mult, mean, 65, 97, False, torch.bfloat16]


@pytest.mark.parametrize(
    "invalid",
    [
        "input_dtype",
        "scale_shape",
        "weight_shape",
        "weight_dtype",
        "weight_scale",
        "bias",
        "stride",
        "device",
        "heads",
        "causal",
        "grad",
    ],
)
def test_value_rejects_bad_metadata_without_tensor_operations(invalid):
    operands = _inputs()
    bias, head_dim, causal = None, 64, False
    if invalid == "input_dtype":
        operands[0] = operands[0].float()
    elif invalid == "scale_shape":
        operands[1] = torch.empty(2, 64)
    elif invalid == "weight_shape":
        operands[2] = torch.empty(128, 255, dtype=torch.int8)
    elif invalid == "weight_dtype":
        operands[2] = operands[2].float()
    elif invalid == "weight_scale":
        operands[3] = operands[3].half()
    elif invalid == "bias":
        bias = torch.empty(64)
    elif invalid == "stride":
        operands[0] = torch.empty(2, 65, 512, dtype=torch.int8)[..., ::2]
    elif invalid == "device":
        operands[1] = operands[1].to("meta")
    elif invalid == "heads":
        head_dim = 32
    elif invalid == "causal":
        causal = 1
    elif invalid == "grad":
        operands[3].requires_grad_()
    with _MetadataOnly(), pytest.raises((ValueError, TypeError, RuntimeError)):
        validation.validate_value_inputs(*operands, bias, head_dim, causal)


def _validate_native_context(operands):
    piper_validation.validate_quantized_context(
        *operands[2:8],
        query_shape=(operands[0].shape[0], operands[0].shape[1], operands[8], operands[0].shape[3]),
        query_device=operands[0].device,
        key_length=operands[9],
        is_causal=operands[10],
        output_dtype=operands[11],
    )


@pytest.mark.parametrize(
    "invalid",
    [
        "key_dtype",
        "key_shape",
        "scale_shape",
        "key_center_shape",
        "value_shape",
        "mult_dtype",
        "mean_shape",
        "stride",
        "device",
        "length",
        "causal",
        "output_dtype",
        "grad",
    ],
)
def test_quantized_context_rejects_bad_metadata_without_tensor_operations(invalid):  # noqa: PLR0912
    operands = _native_inputs()
    if invalid == "key_dtype":
        operands[2] = operands[2].float()
    elif invalid == "key_shape":
        operands[2] = torch.empty(2, 3, 128, 64, dtype=torch.int8)
    elif invalid == "scale_shape":
        operands[3] = torch.empty(2, 2, 3)
    elif invalid == "key_center_shape":
        operands[4] = torch.empty(2, 2, 2, 64)
    elif invalid == "value_shape":
        operands[5] = operands[5].transpose(2, 3).contiguous()
    elif invalid == "mult_dtype":
        operands[6] = operands[6].half()
    elif invalid == "mean_shape":
        operands[7] = torch.empty(1)
    elif invalid == "stride":
        operands[6] = torch.empty(2, 2, 256)[..., ::2]
    elif invalid == "device":
        operands[3] = operands[3].to("meta")
    elif invalid == "length":
        operands[9] = 0
    elif invalid == "causal":
        operands[10] = True
    elif invalid == "output_dtype":
        operands[11] = torch.float32
    elif invalid == "grad":
        operands[6].requires_grad_()
    with _MetadataOnly(), pytest.raises((ValueError, TypeError, RuntimeError)):
        _validate_native_context(operands)


@pytest.mark.parametrize("number", [0.0, -1.0, float("nan"), float("inf")])
def test_tensor_contents_remain_caller_preconditions(number):
    operands = _native_inputs()
    for index in (1, 3, 4, 6, 7):
        operands[index].fill_(number)
    with _MetadataOnly():
        _validate_native_context(operands)
    projection = _inputs()
    projection[1].fill_(number)
    projection[3].fill_(number)
    with _MetadataOnly():
        assert validation.validate_value_inputs(*projection, None, 64, False) == (2, 65, 2, 64)


@pytest.mark.parametrize("batch", [0, 2])
def test_fake_outputs_only_and_empty_execution_skips_target(monkeypatch, batch):
    forbid_device_probes(monkeypatch, "metadata path probed hardware")
    with FakeTensorMode():
        operands = _inputs(batch=batch, device="cuda:0")
        cos = torch.empty(65, 48, device="cuda:0")
        norm = torch.empty(64, device="cuda:0", requires_grad=True)
        with torch.no_grad(), _OutputOnly():
            prepared_key = ops._project_key_op_fake(
                *operands, norm, cos, cos, 1e-5, head_dim=64, qk_quantization="per_warp"
            )
            prepared_value = ops._project_value_op_fake(*operands, head_dim=64, is_causal=False)
            assert prepared_key[0].shape == (batch, 2, 128, 64)
            assert prepared_key[2].shape == (batch, 2, 1, 64)
            assert prepared_value[0].shape == (batch, 2, 64, 128)
            assert prepared_value[2].shape == (batch, 2, 1, 64)
        if batch == 0:
            with torch.no_grad():
                assert (
                    ops.project_key_op._init_fn(
                        *operands, norm, cos, cos, 1e-5, head_dim=64, qk_quantization="per_warp"
                    )[0].numel()
                    == 0
                )
                assert (
                    ops.project_value_op._init_fn(*operands, head_dim=64, is_causal=False)[
                        0
                    ].numel()
                    == 0
                )
