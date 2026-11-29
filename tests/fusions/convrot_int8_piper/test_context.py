"""K1024 and V1024 centering and dense per-token V remain intact under projection fusion."""

import math

import pytest
import torch
from _accelerators import forbid_device_probes
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812

from piper_kernels import piper_attention
from piper_kernels.attention.kernels.qk_quantization.int8.sage import triton as quantization
from piper_kernels.fusions.convrot_int8_piper import key, output, value

from .test_query import _NATIVE, _operands, _qk_quantization

_ = (key, output, value)


def _hadamard_matrix(head_dim, device):
    indices = torch.arange(head_dim, device=device)
    masks = torch.tensor(quantization.SIGNED_HADAMARD_MASK, device=device, dtype=torch.int64)
    signs = 2 * ((masks[indices // 32] >> (indices % 32)) & 1) - 1
    bit_products = indices[:, None] & indices[None, :]
    parity = torch.zeros_like(bit_products)
    for bit in range(head_dim.bit_length() - 1):
        parity ^= (bit_products >> bit) & 1
    return ((1 - 2 * parity).float() * signs[:, None]) / math.sqrt(head_dim)


def _prepare_chunk_centered_key_ref(k, *, grouped, storage_key_length):
    rotated = k.float() @ _hadamard_matrix(k.shape[-1], k.device)
    batch, heads, seq, head_dim = rotated.shape
    chunks = (seq + 1023) // 1024
    centers = []
    centered = rotated.clone()
    for chunk in range(chunks):
        start = chunk * 1024
        end = min(start + 1024, seq)
        mean = rotated[:, :, start:end].mean(2, keepdim=True)
        centers.append(mean)
        centered[:, :, start:end] -= mean
    key_center = torch.cat(centers, dim=2)
    padded = F.pad(centered, (0, 0, 0, storage_key_length - seq))
    if grouped:
        groups = padded.reshape(batch, heads, storage_key_length // 64, 64, head_dim)
        scales = groups.abs().amax((-1, -2)) / 127 + 1e-7
        scales[:, :, (seq + 63) // 64 :] = 0
        normalized = groups / scales[..., None, None]
    else:
        groups = padded.reshape(batch, heads, storage_key_length // 64, 8, 4, 2, head_dim)
        group_max = groups.abs().amax((-1, -2, -4), keepdim=True)
        scales = torch.where(group_max > 0, group_max / 127 + 1e-7, 0.0)
        normalized = torch.where(scales > 0, groups / scales, 0.0)
        scales = (
            scales.expand(-1, -1, -1, 8, -1, 2, 1).reshape(batch, heads, storage_key_length).clone()
        )
    codes = torch.trunc(normalized + 0.5 * normalized.sign()).clamp(-127, 127).to(torch.int8)
    return codes.reshape_as(padded), scales, key_center


def _prepare_kv_ref(k, v, *, grouped, storage_key_length):
    k_codes, k_scales, k_center = _prepare_chunk_centered_key_ref(
        k, grouped=grouped, storage_key_length=storage_key_length
    )
    vf = v.float()
    seq = vf.shape[2]
    chunks = (seq + 1023) // 1024
    v_means = []
    v_centered = vf.clone()
    for chunk in range(chunks):
        start = chunk * 1024
        end = min(start + 1024, seq)
        mean = vf[:, :, start:end].mean(2, keepdim=True)
        v_means.append(mean)
        v_centered[:, :, start:end] -= mean
    v_mean = torch.cat(v_means, dim=2)
    v_pad = F.pad(v_centered, (0, 0, 0, storage_key_length - seq))
    v_scale = v_pad.abs().amax(-1) / 127 + 1e-7
    v_scale[:, :, seq:] = 0
    v_norm = v_pad / v_scale[..., None]
    v_codes = (
        torch.trunc(v_norm + 0.5 * v_norm.sign()).clamp(-127, 127).to(torch.int8).transpose(2, 3)
    ).contiguous()
    mult = v_scale * 255
    logs = v_scale.clamp(min=1e-30).log2().half().float()
    logs[:, :, seq:] = 0
    return k_codes, k_scales, k_center, v_codes, mult, logs, v_mean


def _projected(operands, bias, head_dim):
    x, xs, w, ws = operands[:4]
    batch, sequence, _ = x.shape
    projected = (x.double() @ w.double().T) * xs.double()[..., None] * ws.double()[:, 0]
    if bias is not None:
        projected += bias.double()
    return projected.reshape(batch, sequence, -1, head_dim)


def _key_reference(operands, bias, head_dim):
    projected = _projected(operands, bias, head_dim)
    norm, cos, sin = operands[4:]
    normalized = projected * torch.rsqrt(projected.square().mean(-1, keepdim=True) + 1e-6)
    if norm is not None:
        normalized *= norm.double()
    rotary = normalized[..., : cos.shape[1]]
    first, second = rotary.chunk(2, -1)
    rotated = torch.cat((-second, first), -1)
    rotary = rotary * cos.double()[None, :, None] + rotated * sin.double()[None, :, None]
    return torch.cat((rotary, normalized[..., cos.shape[1] :]), -1).transpose(1, 2).float()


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
    expected, expected_scale, expected_center = _prepare_chunk_centered_key_ref(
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
    expected, expected_scales, expected_centers = _prepare_chunk_centered_key_ref(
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
    codes, multipliers, logs, mean = (
        torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
            *operands[:4],
            bias,
            head_dim=head_dim,
            is_causal=causal,
        )
    )
    reference = _projected(operands, bias, head_dim).transpose(1, 2).float()
    chunk_count = (sequence + 1023) // 1024
    for chunk in range(chunk_count):
        start = chunk * 1024
        end = min(start + 1024, sequence)
        expected_mean = reference[:, :, start:end].mean(2)
        torch.testing.assert_close(mean[:, :, chunk], expected_mean, atol=3e-5, rtol=3e-5)
        reference[:, :, start:end] -= expected_mean[:, :, None]
    scales = reference.abs().amax(-1) / 127 + 1e-7
    normalized = reference / scales[..., None]
    expected_codes = (
        torch.trunc(normalized + 0.5 * normalized.sign()).clamp(-127, 127).to(torch.int8)
    )
    if torch.version.hip is not None:
        # Unpack the RDNA4 tile permutation for the independent reference.
        packed = codes.view(2, 3, -1, head_dim, 64)
        token = torch.arange(64, device=codes.device)
        permutation = (token & ~24) | ((token & 8) << 1) | ((token & 16) >> 1)
        codes = (
            packed[..., permutation]
            .permute(0, 1, 2, 4, 3)
            .reshape(2, 3, -1, head_dim)
            .transpose(2, 3)
        )
    decoded = (
        codes[:, :, :, :sequence].transpose(2, 3).float()
        * (multipliers[:, :, :sequence] / 255)[..., None]
    )
    assert ((decoded - reference).abs() <= scales[..., None] * 0.51 + 2e-5).all()
    if sequence > 1 and sequence % 1024 != 1:
        assert (
            codes[:, :, :, :sequence].transpose(2, 3).int() - expected_codes.int()
        ).abs().max() <= 1
    torch.testing.assert_close(multipliers[:, :, :sequence], scales * 255, atol=2e-5, rtol=3e-5)
    expected_logs = (multipliers[:, :, :sequence] / 255).log2()
    if torch.version.hip is None:
        expected_logs = expected_logs.half().float()
    torch.testing.assert_close(logs[:, :, :sequence], expected_logs, atol=0.002, rtol=1e-5)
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
    for index in (1, 2):
        torch.testing.assert_close(
            first[index][:, :, :1024], second[index][:, :, :1024], atol=0, rtol=0
        )
    torch.testing.assert_close(first[3][:, :, :1], second[3][:, :, :1], atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA native comparison",
)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sequence", [65, 1025])
def test_padded_quantized_boundary_matches_native_dense(head_dim, causal, dtype, sequence):
    if torch.cuda.get_device_capability() not in ((8, 9), (12, 0)):
        pytest.skip("requires native quantized-Q Piper")
    torch.manual_seed(333)
    q = torch.randn(2, 4, sequence, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(
        2, 2, sequence if causal else sequence + 17, head_dim, device="cuda", dtype=dtype
    )
    v = torch.randn_like(k)
    grouped = _qk_quantization("cuda") == "per_warp"
    qdata, qs = quantization.prepare_query(
        q, head_dim**-0.5, grouped=grouped, storage_query_length=(sequence + 63) // 64 * 64
    )
    storage = (k.shape[2] + 63) // 64 * 64
    k_codes, k_scales, k_center, v_codes, mult, logs, v_mean = _prepare_kv_ref(
        k, v, grouped=grouped, storage_key_length=storage
    )
    actual = torch.ops.piper_kernels.piper_attention_from_quantized.default(
        qdata,
        qs,
        k_codes,
        k_scales,
        k_center,
        v_codes,
        mult,
        logs,
        v_mean,
        sequence,
        k.shape[2],
        causal,
        dtype,
    )
    # Trailing padded rows beyond key_length must not affect output at all.
    k_dirty = k_codes.clone()
    v_dirty = v_codes.clone()
    k_dirty[:, :, k.shape[2] :] = 99
    v_dirty[:, :, :, k.shape[2] :] = -99
    with_dirty_padding = torch.ops.piper_kernels.piper_attention_from_quantized.default(
        qdata,
        qs,
        k_dirty,
        k_scales,
        k_center,
        v_dirty,
        mult,
        logs,
        v_mean,
        sequence,
        k.shape[2],
        causal,
        dtype,
    )
    torch.testing.assert_close(actual, with_dirty_padding, atol=0, rtol=0)

    expected = piper_attention(q, k, v, is_causal=causal)
    torch.testing.assert_close(actual, expected, atol=8e-2, rtol=2e-2)
    assert torch.linalg.vector_norm(
        actual.float() - expected.float()
    ) <= 5e-3 * torch.linalg.vector_norm(expected.float())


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
        v, mult, logs, mean = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
            *operands[:4], head_dim=64, is_causal=True
        )
        q = torch.empty((batch, 6, 128, 64), device="cuda:0", dtype=torch.int8)
        qs = torch.empty((batch, 6, 4), device="cuda:0")
        out = torch.ops.piper_kernels.piper_attention_from_quantized.default(
            q, qs, k, ks, kc, v, mult, logs, mean, 65, 65, True, torch.bfloat16
        )
        assert out.shape == (batch, 6, 65, 64)
        assert out.dtype is torch.bfloat16


@pytest.mark.gpu
@_NATIVE
@pytest.mark.parametrize("causal", [False, True])
def test_zero_projection_retains_usable_scales_and_opcheck(causal):
    operands = _operands("cuda", sequence=65)
    operands[0].zero_()
    k, ks, kc = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
        *operands, 1e-6, head_dim=64, qk_quantization="per_warp"
    )
    v, mult, logs, mean = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
        *operands[:4], head_dim=64, is_causal=causal
    )
    assert torch.count_nonzero(k) == 0
    assert torch.count_nonzero(kc) == 0
    assert torch.count_nonzero(v) == 0
    assert torch.count_nonzero(mean) == 0
    assert (ks > 0).all()
    assert (mult > 0).all()
    assert torch.isfinite(logs).all()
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

    v, multipliers, logs, mean = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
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
    assert torch.isfinite(logs).all()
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
        out = torch.ops.piper_kernels.piper_attention_from_quantized.default(
            qdata,
            qs,
            k_int8,
            k_scales,
            k_center,
            v,
            multipliers,
            logs,
            mean,
            1088,
            1088,
            False,
            torch.bfloat16,
        )
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, torch.full_like(out, constant_value), atol=0, rtol=0)
