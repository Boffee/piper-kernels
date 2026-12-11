"""Tests for trellis encoding."""

import math
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from piper_kernels.ops import moe_ffn
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor
from piper_kernels.weights.trellis import (
    TrellisHessian,
    TrellisLayout,
    resolve_block_size,
    supported_code_bits,
)
from piper_kernels.weights.trellis._reference import compute_states
from trellis_format._encoding_vectors import ENCODER_VECTORS, EncoderVector, build_rows


def _encoder_mod() -> ModuleType:
    from piper_kernels.weights.trellis import _encoder  # noqa: PLC0415

    return _encoder


_nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="trellis encoding requires an NVIDIA GPU",
)


def _decode_trellis_to_int8(
    bitstreams: torch.Tensor,
    block_scales: torch.Tensor,
    scale: torch.Tensor,
    row_offsets: torch.Tensor,
    *,
    block_size: int,
    group_size: int,
    logical_dtype: torch.dtype = torch.bfloat16,
) -> ConvRotInt8Tensor:
    trellis = ConvRotTrellisTensor.from_quantized(
        bitstreams,
        block_scales,
        scale,
        row_offsets,
        block_size=block_size,
        group_size=group_size,
        logical_dtype=logical_dtype,
    )
    target = trellis.empty_active(ConvRotInt8Tensor, device=trellis.device)
    assert isinstance(target, ConvRotInt8Tensor)
    trellis.transcode_into(target)
    return target


@pytest.mark.parametrize(
    "layout",
    [
        TrellisLayout(256, 256),
        TrellisLayout(256, 384),
        TrellisLayout(256, 512),
        TrellisLayout(256, 640),
        TrellisLayout(256, 1152),
        TrellisLayout(128, 128),
        TrellisLayout(128, 576),
        TrellisLayout(64, 64),
        TrellisLayout(64, 288),
        TrellisLayout(32, 32),
        TrellisLayout(16, 32),
        TrellisLayout(16, 96),
    ],
    ids=str,
)
def test_pack_states_inverts_the_decoder_windows(layout: TrellisLayout) -> None:
    pack_states = _encoder_mod().pack_states

    generator = torch.Generator().manual_seed(0)
    bitstreams = torch.randint(
        0, 256, (5, layout.bytes_per_block), dtype=torch.uint8, generator=generator
    )

    assert torch.equal(pack_states(compute_states(bitstreams, layout), layout), bitstreams)


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize("vector", ENCODER_VECTORS, ids=lambda v: f"{v.cols}x{v.block_bits}")
def test_encoder_meets_sqnr_across_vectors(vector: EncoderVector) -> None:
    encode_matrix = _encoder_mod().encode_matrix

    rows = build_rows(vector.rows, vector.cols, vector.seed).cuda()
    layout = TrellisLayout(resolve_block_size(vector.cols), vector.block_bits)
    bitstreams, block_scales, scale = encode_matrix(rows, layout)
    row_offsets = (
        torch.arange(rows.shape[0] + 1, dtype=torch.int32, device=rows.device)
        * layout.bytes_per_block
    )

    decoded = _decode_trellis_to_int8(
        bitstreams.reshape(-1),
        block_scales,
        scale,
        row_offsets,
        block_size=layout.block_size,
        group_size=16,
    )
    assert _sqnr_db(rows, decoded.qdata.float() * decoded.scale) > vector.min_sqnr_db


def _sqnr_db(reference: torch.Tensor, approximation: torch.Tensor) -> float:
    noise = (reference.double() - approximation.double()).square().sum()
    return float(10 * torch.log10(reference.double().square().sum() / noise))


@pytest.mark.parametrize(
    ("code_bits", "min_sqnr_db"),
    [(1.0, 5.2), (1.5, 8.0), (2.0, 10.5), (2.5, 12.5), (3.5, 18.5), (4.5, 24.5), (5.5, 30.0)],
)
@pytest.mark.gpu
@_nvidia
def test_from_hp_round_trips_through_int8_decode(code_bits: float, min_sqnr_db: float) -> None:
    weight = (torch.randn(48, 1024, generator=torch.Generator().manual_seed(1)) * 0.02).cuda()
    weight = weight.to(torch.bfloat16)

    encoded = ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=code_bits)
    decoded = _decode_trellis_to_int8(
        encoded.bitstreams,
        encoded.block_scales,
        encoded.scale,
        encoded.row_offsets,
        block_size=encoded.block_size,
        group_size=256,
    )

    layout = TrellisLayout.from_code_bits(256, code_bits)
    assert encoded.block_size == layout.block_size == 256
    assert encoded.dtype == torch.bfloat16
    assert encoded.bitstreams.shape == (48 * 4 * layout.bytes_per_block,)
    assert encoded.bitstreams.dtype == torch.uint8
    assert encoded.block_scales.shape == (48, 4)
    assert encoded.block_scales.dtype == torch.uint8
    assert encoded.scale.shape == (48, 1)
    assert encoded.scale.dtype == torch.float32
    assert encoded.row_offsets.shape == (49,)
    assert encoded.row_offsets.dtype == torch.int32
    assert torch.equal(
        encoded.row_offsets.cpu(),
        torch.arange(49, dtype=torch.int32) * layout.bytes_per_block,
    )
    assert decoded.dtype == torch.bfloat16
    assert _sqnr_db(weight, decoded.dequantize(torch.float32)) > min_sqnr_db
    assert _sqnr_db(weight, encoded.dequantize(torch.float32)) > min_sqnr_db


@pytest.mark.gpu
@_nvidia
def test_from_hp_encodes_outlier_rows() -> None:
    generator = torch.Generator().manual_seed(2)
    heterogeneous = torch.randn(8, 512, generator=generator) * 0.02
    heterogeneous[:, 0:64] *= 4.0
    heterogeneous[:, 256:320] *= 4.0
    heterogeneous_cuda = heterogeneous.cuda()

    heterogeneous_encoded = ConvRotTrellisTensor.from_hp(
        heterogeneous_cuda, group_size=64, code_bits=4.5
    )
    heterogeneous_decoded = _decode_trellis_to_int8(
        heterogeneous_encoded.bitstreams,
        heterogeneous_encoded.block_scales,
        heterogeneous_encoded.scale,
        heterogeneous_encoded.row_offsets,
        block_size=heterogeneous_encoded.block_size,
        group_size=64,
    ).dequantize(torch.float32)
    assert _sqnr_db(heterogeneous_cuda, heterogeneous_decoded) > 22.0

    h4_row = torch.tensor((1.0, 1.0, 1.0, -1.0)) / 2.0
    h256_row = h4_row
    for _ in range(3):
        h256_row = torch.kron(h256_row, h4_row)
    spike_row = torch.randn(4, 512, generator=generator) * 0.02
    spike_row[:, :256] += 10.0 * 0.02 * h256_row
    spike_cuda = spike_row.cuda()

    spike_encoded = ConvRotTrellisTensor.from_hp(spike_cuda, group_size=256, code_bits=4.5)
    spike_decoded = _decode_trellis_to_int8(
        spike_encoded.bitstreams,
        spike_encoded.block_scales,
        spike_encoded.scale,
        spike_encoded.row_offsets,
        block_size=spike_encoded.block_size,
        group_size=256,
    ).dequantize(torch.float32)
    assert _sqnr_db(spike_cuda, spike_decoded) > 20.5


@pytest.mark.gpu
@_nvidia
def test_row_encodings_are_independent_of_neighboring_rows() -> None:
    # At group size 16 a lone impulse spreads over 16 of the block's 256 weights.
    # Its peak seed exceeds its RMS seed, while a constant row has just one seed.
    flat = torch.full((1, 256), 0.02, device="cuda")
    impulse = torch.zeros_like(flat)
    impulse[0, 0] = 1
    flat_encoded, impulse_encoded = (
        ConvRotTrellisTensor.from_hp(row, group_size=16, code_bits=4.0) for row in (flat, impulse)
    )
    separate = (flat_encoded, impulse_encoded, flat_encoded)
    mixed = ConvRotTrellisTensor.from_hp(
        torch.cat((flat, impulse, flat)), group_size=16, code_bits=4.0
    )

    assert torch.equal(mixed.bitstreams, torch.cat([s.bitstreams for s in separate]))
    assert torch.equal(mixed.block_scales, torch.cat([s.block_scales for s in separate]))
    assert torch.equal(mixed.scale, torch.cat([s.scale for s in separate]))


@pytest.mark.gpu
@_nvidia
def test_from_hp_encodes_zero_rows_and_no_rows() -> None:
    weight = torch.zeros(3, 256, device="cuda")

    encoded = ConvRotTrellisTensor.from_hp(weight, group_size=16, code_bits=4.0)
    decoded = _decode_trellis_to_int8(
        encoded.bitstreams,
        encoded.block_scales,
        encoded.scale,
        encoded.row_offsets,
        block_size=encoded.block_size,
        group_size=16,
    ).dequantize(torch.float32)
    empty = ConvRotTrellisTensor.from_hp(weight[:0], group_size=16, code_bits=4.0)
    empty_var = ConvRotTrellisTensor.from_hp(
        weight[:0], group_size=16, code_bits=torch.empty((0,), dtype=torch.float32)
    )

    assert bool(torch.isfinite(encoded.scale).all())
    assert float(decoded.abs().max()) < 1e-5
    for item in (empty, empty_var):
        assert item.bitstreams.shape == (0,)
        assert item.row_offsets.shape == (1,)
        assert int(item.row_offsets[0].item()) == 0
        assert item.scale.shape == (0, 1)


@pytest.mark.gpu
@_nvidia
def test_from_hp_rejects_non_finite_weights() -> None:
    weight = torch.zeros(2, 256, device="cuda")
    weight[1, 7] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=4.0)
    with pytest.raises(ValueError, match="finite"):
        ConvRotTrellisTensor.from_hp(
            weight, group_size=256, code_bits=torch.tensor([2.5, 4.5], dtype=torch.float32)
        )


@pytest.mark.gpu
@_nvidia
def test_from_hp_encodes_large_finite_weights_without_overflow() -> None:
    weight = (torch.randn(8, 512, generator=torch.Generator().manual_seed(3)) * 1e20).cuda()

    encoded = ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=4.5)
    decoded = _decode_trellis_to_int8(
        encoded.bitstreams,
        encoded.block_scales,
        encoded.scale,
        encoded.row_offsets,
        block_size=encoded.block_size,
        group_size=256,
    ).dequantize(torch.float32)

    assert bool(torch.isfinite(encoded.scale).all())
    assert bool(torch.isfinite(encoded.block_scales.float()).all())
    assert bool(torch.isfinite(decoded).all())
    assert _sqnr_db(weight, decoded) > 24.5


@pytest.mark.parametrize(
    ("cols", "block_size", "code_bits"),
    [
        (512, None, 1.0),
        (512, None, 1.5),
        (512, None, 2.0),
        (512, None, 4.5),
        (512, 128, 1.5),
        (512, 128, 4.5),
        (512, 64, 1.0),
        (512, 64, 3.5),
        (384, None, 1.0),
        (384, None, 1.5),
        (384, None, 2.0),
        (384, None, 2.5),
        (384, None, 3.0),
        (384, None, 4.5),
        (384, None, 6.0),
        (384, 64, 4.5),
    ],
)
@pytest.mark.gpu
@_nvidia
def test_from_hp_explicit_block_size_and_uniform_tensor_code_bits(
    cols: int, block_size: int | None, code_bits: float
) -> None:
    weight = (torch.randn(4, cols, generator=torch.Generator().manual_seed(cols)) * 0.02).cuda()
    weight = weight.to(torch.bfloat16)

    scalar_enc = ConvRotTrellisTensor.from_hp(
        weight, group_size=64, code_bits=code_bits, block_size=block_size
    )
    tensor_enc = ConvRotTrellisTensor.from_hp(
        weight,
        group_size=64,
        code_bits=torch.full((4,), code_bits, dtype=torch.float32),
        block_size=block_size,
    )

    expected_block = resolve_block_size(cols) if block_size is None else block_size
    expected_layout = TrellisLayout.from_code_bits(expected_block, code_bits)
    assert scalar_enc.block_size == expected_block
    assert scalar_enc.block_scales.shape == (4, cols // expected_block)
    assert scalar_enc.bitstreams.shape == (
        4 * (cols // expected_block) * expected_layout.bytes_per_block,
    )
    assert torch.equal(scalar_enc.bitstreams, tensor_enc.bitstreams)
    assert torch.equal(scalar_enc.block_scales, tensor_enc.block_scales)
    assert torch.equal(scalar_enc.scale, tensor_enc.scale)
    assert torch.equal(scalar_enc.row_offsets, tensor_enc.row_offsets)


@pytest.mark.parametrize(
    ("weight", "group_size", "code_bits", "block_size", "message"),
    [
        (torch.zeros(2, 256), 256, 4.5, None, "NVIDIA CUDA device"),
        (torch.zeros(2, 256, 3, 1), 256, 4.5, None, "2-D or 3-D"),
        (torch.zeros(2, 256, dtype=torch.float64), 256, 4.5, None, "float64"),
        (torch.zeros(2, 320), 256, 4.5, None, "not divisible by group size 256"),
        (torch.zeros(2, 256), 32, 4.5, None, "group size must be one of"),
        (torch.zeros(2, 256), 256, 0.5, None, "code_bits for block size 256"),
        (torch.zeros(2, 256), 256, 4.3, None, "code_bits for block size 256"),
        (torch.zeros(2, 256), 256, 1.0, 16, "code_bits for block size 16"),
        (torch.zeros(2, 256), 256, 2.5, 16, "code_bits for block size 16"),
        (torch.zeros(2, 256), 256, 1.5, 32, "code_bits for block size 32"),
        (torch.zeros(2, 256), 256, 3.5, 32, "code_bits for block size 32"),
        (torch.zeros(2, 320), 64, 4.0, 128, "positive multiple of block_size 128"),
        (torch.zeros(2, 0), 64, 4.0, 64, "positive multiple of block_size 64"),
        (torch.zeros(2, 0), 64, 4.0, None, "positive multiple of 16"),
    ],
)
def test_from_hp_validates_its_arguments(
    weight: torch.Tensor,
    group_size: int,
    code_bits: float,
    block_size: int | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        ConvRotTrellisTensor.from_hp(
            weight, group_size=group_size, code_bits=code_bits, block_size=block_size
        )


@pytest.mark.parametrize(
    ("weight_shape", "code_bits", "block_size", "exc", "message"),
    [
        ((4, 256), True, None, TypeError, "code_bits must be a real number or torch.Tensor"),
        ((4, 256), "4.5", None, TypeError, "code_bits must be a real number or torch.Tensor"),
        ((4, 256), torch.tensor(4.5), None, ValueError, r"must have shape \(4,\)"),
        ((4, 256), torch.full((3,), 4.5), None, ValueError, r"must have shape \(4,\)"),
        ((4, 256), torch.full((4, 1), 4.5), None, ValueError, r"must have shape \(4,\)"),
        ((2, 4, 256), torch.full((4,), 4.5), None, ValueError, r"must have shape \(2, 4\)"),
        (
            (4, 256),
            torch.ones((4,), dtype=torch.bool),
            None,
            ValueError,
            "real numeric dtype",
        ),
        (
            (4, 256),
            torch.full((4,), 4.0 + 0j, dtype=torch.complex64),
            None,
            ValueError,
            "real numeric dtype",
        ),
        (
            (4, 256),
            torch.empty((4,), device="meta"),
            None,
            ValueError,
            "meta device",
        ),
        (
            (4, 256),
            torch.tensor([4.0, float("nan"), 4.0, 4.0]),
            None,
            ValueError,
            "must be finite",
        ),
        (
            (4, 256),
            torch.tensor([4.0, float("inf"), 4.0, 4.0]),
            None,
            ValueError,
            "must be finite",
        ),
        (
            (4, 256),
            torch.tensor([2.0, 4.3, 4.5, 6.0]),
            None,
            ValueError,
            "code_bits for block size 256",
        ),
        (
            (4, 256),
            torch.tensor([2, 3, 4, 6], dtype=torch.int32),
            16,
            ValueError,
            "code_bits for block size 16",
        ),
        (
            (4, 256),
            torch.tensor([2, 7, 4, 6], dtype=torch.int32),
            None,
            ValueError,
            "code_bits for block size 256",
        ),
    ],
)
def test_from_hp_validates_code_bits_tensor_arguments(
    weight_shape: tuple[int, ...],
    code_bits: object,
    block_size: int | None,
    exc: type[Exception],
    message: str,
) -> None:
    weight = torch.zeros(weight_shape)
    with pytest.raises(exc, match=message):
        ConvRotTrellisTensor.from_hp(
            weight,
            group_size=256,
            code_bits=code_bits,  # type: ignore[arg-type]
            block_size=block_size,
        )


def _regular_hadamard_block(size: int, dtype: torch.dtype) -> torch.Tensor:
    h4 = torch.tensor(
        ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1)),
        dtype=dtype,
    )
    mat = h4
    cur = 4
    while cur < size:
        mat = torch.kron(mat, h4)
        cur *= 4
    return mat / math.sqrt(size)


def _rotate_groups_ref(value: torch.Tensor, group_size: int) -> torch.Tensor:
    mat = _regular_hadamard_block(group_size, value.dtype).to(value.device)
    features = value.shape[-1]
    return torch.matmul(value.reshape(-1, features // group_size, group_size), mat).reshape(
        value.shape
    )


def _correlated_hessian(
    cols: int,
    *,
    num_samples: int = 2048,
    seed: int = 11,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    chunks = [torch.randn((num_samples, 256), generator=generator)]
    for _ in range(1, (cols + 255) // 256):
        chunks.append(
            0.85 * chunks[-1] + 0.52 * torch.randn((num_samples, 256), generator=generator)
        )
    activations = torch.cat(chunks, dim=1)[:, :cols].to(device=device)
    hessian = (activations.T @ activations) / num_samples
    return hessian, activations


@pytest.mark.parametrize(("group_size", "cols"), [(16, 512), (64, 448), (256, 512)])
def test_trellis_hessian_structure_and_factorization_identity(group_size: int, cols: int) -> None:
    generator = torch.Generator().manual_seed(group_size + cols)
    x = torch.randn(cols + 64, cols, generator=generator, dtype=torch.float64)
    hessian = (x.T @ x) / x.shape[0]
    factor = TrellisHessian.from_hessian(hessian.float(), group_size=group_size, damping=0.01)

    expected_block = resolve_block_size(cols)
    assert factor.group_size == group_size
    assert factor.block_size == expected_block
    assert factor.damping == pytest.approx(0.01)
    assert factor.feedback.dtype is torch.float32
    assert factor.feedback.is_contiguous()
    assert factor.feedback.shape == (cols, cols)
    assert factor.to("cpu") is factor

    eye_block = torch.eye(expected_block, dtype=torch.float32)
    blocks = cols // expected_block
    for b in range(blocks):
        s, e = b * expected_block, (b + 1) * expected_block
        torch.testing.assert_close(factor.feedback[s:e, s:e], eye_block, atol=1e-6, rtol=1e-6)
        if e < cols:
            assert float(factor.feedback[s:e, e:].abs().max()) == 0.0

    # Verify feedback[e:, s:e] @ L[s:e, s:e] == L[e:, s:e] and algebraic update cancellation.
    h_rot = _rotate_groups_ref(_rotate_groups_ref(hessian, group_size).t(), group_size)
    h_rot = 0.5 * (h_rot + h_rot.t())
    h_rot.diagonal().add_(factor.damping * float(h_rot.diagonal().mean().item()))
    l_chol = torch.linalg.cholesky(h_rot).float()
    for b in range(blocks - 1):
        s, e = b * expected_block, (b + 1) * expected_block
        torch.testing.assert_close(
            factor.feedback[e:, s:e] @ l_chol[s:e, s:e], l_chol[e:, s:e], atol=1e-4, rtol=1e-4
        )

    w_orig = torch.randn(12, cols, generator=generator, dtype=torch.float32)
    w_work = w_orig.clone()
    w_targets = torch.empty_like(w_orig)
    w_hat = torch.empty_like(w_orig)
    for b in range(blocks - 1, -1, -1):
        s, e = b * expected_block, (b + 1) * expected_block
        w_targets[:, s:e] = w_work[:, s:e]
        w_hat[:, s:e] = w_targets[:, s:e] if b < blocks - 1 else (w_targets[:, s:e] * 0.9)
        if b > 0:
            w_work[:, :s].addmm_(w_orig[:, s:e] - w_hat[:, s:e], factor.feedback[s:e, :s])
    torch.testing.assert_close(
        (w_orig - w_hat) @ factor.feedback, w_targets - w_hat, atol=1e-4, rtol=1e-4
    )


def test_trellis_hessian_scale_invariance_psd_and_zero_fallback() -> None:
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(64, 512, generator=generator)
    psd = (x.T @ x) / x.shape[0]
    spd = psd + 0.1 * torch.eye(512)

    base = TrellisHessian.from_hessian(spd, group_size=64, damping=0.01)
    scaled = TrellisHessian.from_hessian(spd * 100.0, group_size=64, damping=0.01)
    torch.testing.assert_close(base.feedback, scaled.feedback, atol=1e-5, rtol=1e-5)

    assert TrellisHessian(torch.eye(256), group_size=256, block_size=256).damping == pytest.approx(
        0.1
    )
    default_factor = TrellisHessian.from_hessian(spd, group_size=64)
    explicit_default = TrellisHessian.from_hessian(spd, group_size=64, damping=0.1)
    assert default_factor.damping == pytest.approx(0.1)
    assert torch.equal(default_factor.feedback, explicit_default.feedback)

    # Undamped rank-deficient PSD matrix fails Cholesky; positive damping retries cleanly.
    with pytest.raises(ValueError, match="not positive definite"):
        TrellisHessian.from_hessian(psd, group_size=64, damping=0.0)
    slightly_indef = psd - 2e-5 * float(psd.diagonal().mean().item()) * torch.eye(512)
    escalated = TrellisHessian.from_hessian(slightly_indef, group_size=64, damping=1e-5)
    assert escalated.damping > 1e-5

    zeros = TrellisHessian.from_hessian(torch.zeros(256, 256), group_size=256, damping=0.01)
    assert zeros.damping == pytest.approx(0.01)
    torch.testing.assert_close(zeros.feedback, torch.eye(256))

    huge = torch.eye(256, dtype=torch.float64) * 1e308
    huge_ref = huge.clone()
    huge_factor = TrellisHessian.from_hessian(huge, group_size=256)
    torch.testing.assert_close(huge_factor.feedback, torch.eye(256))
    assert torch.equal(huge, huge_ref)

    tiny = torch.eye(256, dtype=torch.float64) * 1e-200
    tiny_factor = TrellisHessian.from_hessian(tiny, group_size=256)
    torch.testing.assert_close(tiny_factor.feedback, torch.eye(256))

    eye_256 = torch.eye(256, dtype=torch.float64)
    ill_spd = torch.zeros((512, 512), dtype=torch.float64)
    ill_spd[:256, :256] = 1e-80 * eye_256
    ill_spd[256:, :256] = 1e-40 * eye_256
    ill_spd[:256, 256:] = 1e-40 * eye_256
    ill_spd[256:, 256:] = 2.0 * eye_256
    with pytest.raises(ValueError, match="overflowed float32"):
        TrellisHessian.from_hessian(ill_spd, group_size=256, damping=0.0)


def test_trellis_hessian_validation() -> None:
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        TrellisHessian.from_hessian("invalid", group_size=64)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        TrellisHessian("invalid", group_size=64, block_size=256)  # type: ignore[arg-type]

    valid_h = torch.eye(256)
    meta_h = torch.empty((256, 256), device="meta")
    with pytest.raises(ValueError, match="meta"):
        TrellisHessian.from_hessian(meta_h, group_size=64)
    with pytest.raises(ValueError, match="meta"):
        TrellisHessian.from_hessian(valid_h, group_size=64, device="meta")
    with pytest.raises(ValueError, match="meta"):
        TrellisHessian(meta_h, group_size=64, block_size=256)
    with pytest.raises(ValueError, match="group size"):
        TrellisHessian.from_hessian(valid_h, group_size=32)
    with pytest.raises(ValueError, match="power of two in"):
        TrellisHessian.from_hessian(valid_h, group_size=64, block_size=512)
    with pytest.raises(ValueError, match="divisible by group size"):
        TrellisHessian.from_hessian(torch.eye(320), group_size=256)
    with pytest.raises(ValueError, match="divisible by block size"):
        TrellisHessian.from_hessian(torch.eye(320), group_size=64, block_size=128)
    with pytest.raises(ValueError, match="square 2-D"):
        TrellisHessian.from_hessian(torch.ones(256, 128), group_size=64)
    with pytest.raises(ValueError, match="floating-point dtype"):
        TrellisHessian.from_hessian(torch.ones(256, 256, dtype=torch.int8), group_size=64)
    with pytest.raises(ValueError, match="non-negative"):
        TrellisHessian.from_hessian(valid_h, group_size=64, damping=-0.01)
    with pytest.raises(TypeError, match="real scalar"):
        TrellisHessian.from_hessian(valid_h, group_size=64, damping=True)
    with pytest.raises(ValueError, match="finite"):
        TrellisHessian.from_hessian(torch.full((256, 256), float("nan")), group_size=64)
    with pytest.raises(ValueError, match="not positive definite"):
        TrellisHessian.from_hessian(-torch.eye(256), group_size=64, damping=0.01)

    with pytest.raises(ValueError, match="contiguous float32"):
        TrellisHessian(torch.eye(256, dtype=torch.float64), group_size=64, block_size=256)
    with pytest.raises(ValueError, match="contiguous float32"):
        TrellisHessian(torch.eye(256).t(), group_size=64, block_size=256)


def test_from_hp_hessian_validation() -> None:
    valid_h = torch.eye(256)
    weight = torch.zeros(4, 256)
    factor = TrellisHessian.from_hessian(valid_h, group_size=256, block_size=256)
    with pytest.raises(ValueError, match="hessian_damping requires hessian"):
        ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=4.5, hessian_damping=0.01)
    with pytest.raises(ValueError, match="cannot be passed with a pre-factored"):
        ConvRotTrellisTensor.from_hp(
            weight, group_size=256, code_bits=4.5, hessian=factor, hessian_damping=0.01
        )
    with pytest.raises(TypeError, match=r"torch\.Tensor, TrellisHessian, or None"):
        ConvRotTrellisTensor.from_hp(
            weight,
            group_size=256,
            code_bits=4.5,
            hessian="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match=r"trellis Hessian shape .* does not match"):
        ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=4.5, hessian=torch.eye(512))
    wrong_group = TrellisHessian.from_hessian(valid_h, group_size=64, block_size=256)
    with pytest.raises(ValueError, match="group_size 64 does not match 256"):
        ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=4.5, hessian=wrong_group)
    wrong_block = TrellisHessian.from_hessian(valid_h, group_size=256, block_size=128)
    with pytest.raises(ValueError, match="block_size 128 does not match 256"):
        ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=4.5, hessian=wrong_block)
    with pytest.raises(ValueError, match="meta"):
        ConvRotTrellisTensor.from_hp(
            weight,
            group_size=256,
            code_bits=4.5,
            hessian=torch.empty((256, 256), device="meta"),
        )


@pytest.mark.parametrize(
    ("code_bits", "min_gain_db"),
    [(1.0, 0.8), (1.5, 1.2), (2.0, 1.5), (2.5, 2.0), (4.0, 2.0)],
)
@pytest.mark.gpu
@_nvidia
def test_from_hp_ldlq_improves_correlated_output_sqnr(code_bits: float, min_gain_db: float) -> None:
    cols, group_size = 1024, 256
    hessian_cpu, activations_cpu = _correlated_hessian(cols, seed=40 + int(code_bits * 10))
    hessian = hessian_cpu.cuda()
    activations = activations_cpu.cuda()
    weight = (torch.randn(128, cols, generator=torch.Generator().manual_seed(5)) * 0.02).cuda()
    weight = weight.to(torch.bfloat16)

    datafree = ConvRotTrellisTensor.from_hp(weight, group_size=group_size, code_bits=code_bits)
    pre_factored = TrellisHessian.from_hessian(hessian, group_size=group_size)
    assert pre_factored.damping == pytest.approx(0.1)
    ldlq_pre = ConvRotTrellisTensor.from_hp(
        weight, group_size=group_size, code_bits=code_bits, hessian=pre_factored
    )
    ldlq_raw = ConvRotTrellisTensor.from_hp(
        weight, group_size=group_size, code_bits=code_bits, hessian=hessian
    )
    ldlq_cpu_h = ConvRotTrellisTensor.from_hp(
        weight, group_size=group_size, code_bits=code_bits, hessian=hessian_cpu
    )

    for other in (ldlq_raw, ldlq_cpu_h):
        assert torch.equal(ldlq_pre.bitstreams, other.bitstreams)
        assert torch.equal(ldlq_pre.block_scales, other.block_scales)
        assert torch.equal(ldlq_pre.scale, other.scale)
        assert torch.equal(ldlq_pre.row_offsets, other.row_offsets)

    ref_out = F.linear(activations, weight.float())
    df_w = _decode_trellis_to_int8(
        datafree.bitstreams,
        datafree.block_scales,
        datafree.scale,
        datafree.row_offsets,
        block_size=datafree.block_size,
        group_size=group_size,
    ).dequantize(torch.float32)
    ldlq_w = _decode_trellis_to_int8(
        ldlq_pre.bitstreams,
        ldlq_pre.block_scales,
        ldlq_pre.scale,
        ldlq_pre.row_offsets,
        block_size=ldlq_pre.block_size,
        group_size=group_size,
    ).dequantize(torch.float32)

    df_sqnr = _sqnr_db(ref_out, F.linear(activations, df_w))
    ldlq_sqnr = _sqnr_db(ref_out, F.linear(activations, ldlq_w))
    assert ldlq_sqnr - df_sqnr > min_gain_db


@pytest.mark.gpu
@_nvidia
def test_from_hp_ldlq_variable_rows_mixed_rates() -> None:
    cols, group_size = 1024, 256
    blocks = cols // 256
    hessian_cpu, activations_cpu = _correlated_hessian(cols, seed=99)
    activations = activations_cpu.cuda()
    weight = (
        torch.randn(32, cols, generator=torch.Generator().manual_seed(101), dtype=torch.bfloat16)
        * 0.02
    ).cuda()
    factor = TrellisHessian.from_hessian(hessian_cpu, group_size=group_size, device="cuda")

    # Interleaved mixed code_bits across rows (including 1.0 & 1.5 bpw), passed on CPU and GPU.
    rate_list = [
        1.0 if i % 4 == 0 else (1.5 if i % 4 == 1 else (3.5 if i % 4 == 2 else 5.0))
        for i in range(32)
    ]
    rates_cpu = torch.tensor(rate_list, dtype=torch.float32)
    rates_gpu = rates_cpu.to(device="cuda", dtype=torch.bfloat16)

    df_direct = ConvRotTrellisTensor.from_hp(weight, group_size=group_size, code_bits=rates_cpu)
    h_direct = ConvRotTrellisTensor.from_hp(
        weight, group_size=group_size, code_bits=rates_cpu, hessian=factor
    )
    h_direct_gpu_rates = ConvRotTrellisTensor.from_hp(
        weight, group_size=group_size, code_bits=rates_gpu, hessian=factor
    )
    assert torch.equal(h_direct.bitstreams, h_direct_gpu_rates.bitstreams)
    assert torch.equal(h_direct.block_scales, h_direct_gpu_rates.block_scales)
    assert torch.equal(h_direct.scale, h_direct_gpu_rates.scale)
    assert torch.equal(h_direct.row_offsets, h_direct_gpu_rates.row_offsets)

    expected_widths = [TrellisLayout.from_code_bits(256, r).bytes_per_block for r in rate_list]
    expected_offsets = torch.zeros(len(rate_list) + 1, dtype=torch.int32)
    expected_offsets[1:] = torch.tensor(expected_widths, dtype=torch.int32).cumsum(0)
    assert torch.equal(h_direct.row_offsets.cpu(), expected_offsets)
    assert h_direct.bitstreams.numel() == blocks * sum(expected_widths)

    # Bit-exact parity against per-row uniform encoding for every row.
    for r_idx, rate in enumerate(rate_list):
        single = ConvRotTrellisTensor.from_hp(
            weight[r_idx : r_idx + 1], group_size=group_size, code_bits=rate, hessian=factor
        )
        byte_start = int(expected_offsets[r_idx].item()) * blocks
        byte_end = int(expected_offsets[r_idx + 1].item()) * blocks
        assert torch.equal(h_direct.bitstreams[byte_start:byte_end], single.bitstreams)
        assert torch.equal(h_direct.block_scales[r_idx : r_idx + 1], single.block_scales)
        torch.testing.assert_close(
            h_direct.scale[r_idx : r_idx + 1], single.scale, rtol=1e-6, atol=1e-9
        )

    df_int8 = _decode_trellis_to_int8(
        df_direct.bitstreams,
        df_direct.block_scales,
        df_direct.scale,
        df_direct.row_offsets,
        block_size=256,
        group_size=group_size,
    )
    h_int8 = _decode_trellis_to_int8(
        h_direct.bitstreams,
        h_direct.block_scales,
        h_direct.scale,
        h_direct.row_offsets,
        block_size=256,
        group_size=group_size,
    )
    torch.testing.assert_close(
        h_direct.dequantize(torch.float32).cpu(),
        h_direct.cpu().dequantize(torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    assert _sqnr_db(h_direct.dequantize(torch.float32), h_int8.dequantize(torch.float32)) > 25.0

    x_bf16 = activations[:16].to(torch.bfloat16)
    ref_out = F.linear(x_bf16, weight)
    df_out = F.linear(x_bf16, df_int8)
    h_out = F.linear(x_bf16, h_direct)
    assert _sqnr_db(ref_out, h_out) - _sqnr_db(ref_out, df_out) > 1.5
    ref_low_m = F.linear(x_bf16[:4], weight)
    df_low_m = F.linear(x_bf16[:4], df_int8)
    h_low_m = F.linear(x_bf16[:4], h_direct)
    assert _sqnr_db(ref_low_m, h_low_m) - _sqnr_db(ref_low_m, df_low_m) > 1.5


@pytest.mark.gpu
@_nvidia
def test_from_hp_3d_variable_rows_and_shared_hessian() -> None:
    num_slots, out_features, in_features = 3, 24, 512
    blocks = in_features // 128
    weight = (
        torch.randn(
            num_slots,
            out_features,
            in_features,
            generator=torch.Generator().manual_seed(303),
            dtype=torch.bfloat16,
        )
        * 0.02
    ).cuda()
    # Different row rate profiles AND different total byte sizes across slots.
    rates = torch.empty((num_slots, out_features), dtype=torch.float32)
    rates[0] = torch.tensor([2.0 if r % 2 == 0 else 3.5 for r in range(out_features)])
    rates[1] = torch.tensor([4.5 if r < 12 else 6.0 for r in range(out_features)])
    rates[2] = torch.tensor([2.5, 3.0, 4.0, 5.5] * (out_features // 4))

    hessian_cpu, _ = _correlated_hessian(in_features, seed=304)
    factor = TrellisHessian.from_hessian(hessian_cpu, group_size=64, block_size=128, device="cuda")

    stacked_df = ConvRotTrellisTensor.from_hp(
        weight, group_size=64, code_bits=rates, block_size=128
    )
    stacked_h = ConvRotTrellisTensor.from_hp(
        weight, group_size=64, code_bits=rates, block_size=128, hessian=factor
    )
    stacked_raw_h = ConvRotTrellisTensor.from_hp(
        weight, group_size=64, code_bits=rates.cuda(), block_size=128, hessian=hessian_cpu
    )
    assert torch.equal(stacked_h.bitstreams, stacked_raw_h.bitstreams)
    assert torch.equal(stacked_h.block_scales, stacked_raw_h.block_scales)
    assert torch.equal(stacked_h.scale, stacked_raw_h.scale)
    assert torch.equal(stacked_h.row_offsets, stacked_raw_h.row_offsets)
    assert stacked_h.slot_offsets is not None
    assert stacked_raw_h.slot_offsets is not None
    assert torch.equal(stacked_h.slot_offsets, stacked_raw_h.slot_offsets)

    # Bit-exact parity against per-slot 2-D encoding (both data-free and with shared Hessian).
    cursor = 0
    for s in range(num_slots):
        per_slot_df = ConvRotTrellisTensor.from_hp(
            weight[s], group_size=64, code_bits=rates[s], block_size=128
        )
        per_slot_h = ConvRotTrellisTensor.from_hp(
            weight[s], group_size=64, code_bits=rates[s], block_size=128, hessian=factor
        )
        nbytes = per_slot_h.bitstreams.numel()
        assert stacked_df.slot_offsets is not None
        assert int(stacked_df.slot_offsets[s].item()) == cursor
        assert int(stacked_h.slot_offsets[s].item()) == cursor
        assert torch.equal(stacked_df.bitstreams[cursor : cursor + nbytes], per_slot_df.bitstreams)
        assert torch.equal(stacked_df.block_scales[s], per_slot_df.block_scales)
        assert torch.equal(stacked_df.scale[s], per_slot_df.scale)
        assert torch.equal(stacked_df.row_offsets[s], per_slot_df.row_offsets)
        assert torch.equal(stacked_h.bitstreams[cursor : cursor + nbytes], per_slot_h.bitstreams)
        assert torch.equal(stacked_h.block_scales[s], per_slot_h.block_scales)
        assert torch.equal(stacked_h.scale[s], per_slot_h.scale)
        assert torch.equal(stacked_h.row_offsets[s], per_slot_h.row_offsets)
        cursor += nbytes
    assert stacked_h.bitstreams.numel() == cursor
    assert stacked_h.block_scales.shape == (num_slots, out_features, blocks)

    # End-to-end MoE execution using variable-row 3-D encoded weights (int32 integer rates too).
    w_up = (
        torch.randn(2, 128, 256, generator=torch.Generator().manual_seed(305), dtype=torch.bfloat16)
        * 0.02
    ).cuda()
    w_dn = (
        torch.randn(2, 256, 64, generator=torch.Generator().manual_seed(306), dtype=torch.bfloat16)
        * 0.02
    ).cuda()
    up_rates = torch.tensor(
        [[4 if r < 64 else 5 for r in range(128)], [3 if r % 2 == 0 else 6 for r in range(128)]],
        dtype=torch.int32,
    )
    dn_rates = torch.tensor(
        [
            [3.5 if r < 128 else 4.5 for r in range(256)],
            [4.0 if r % 2 == 0 else 5.0 for r in range(256)],
        ],
        dtype=torch.float32,
    )
    t_up = ConvRotTrellisTensor.from_hp(w_up, group_size=64, code_bits=up_rates)
    t_dn = ConvRotTrellisTensor.from_hp(w_dn, group_size=64, code_bits=dn_rates)
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], device="cuda", dtype=torch.int64)
    probs = torch.full((4, 2), 0.5, device="cuda", dtype=torch.bfloat16)
    out = moe_ffn(x, t_up, t_dn, ids, probs)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


@pytest.mark.gpu
@_nvidia
def test_from_hp_ldlq_edge_cases() -> None:
    # Single block (K == 256) has no earlier blocks, so Block-LDLQ matches data-free bit-exactly.
    w_single = (
        torch.randn(8, 256, generator=torch.Generator().manual_seed(201), dtype=torch.bfloat16)
        * 0.02
    ).cuda()
    h_single, _ = _correlated_hessian(256, seed=202, device="cuda")
    s_df = ConvRotTrellisTensor.from_hp(w_single, group_size=256, code_bits=3.5)
    s_h = ConvRotTrellisTensor.from_hp(w_single, group_size=256, code_bits=3.5, hessian=h_single)
    assert torch.equal(s_df.bitstreams, s_h.bitstreams)
    assert torch.equal(s_df.block_scales, s_h.block_scales)
    assert torch.equal(s_df.scale, s_h.scale)

    # Empty, all-zero, large finite weights, row-independence, and non-pow2 width (448 -> 64).
    h512 = _correlated_hessian(512, seed=203)[0].cuda()
    factor_512 = TrellisHessian.from_hessian(h512, group_size=64)
    empty = ConvRotTrellisTensor.from_hp(
        torch.empty((0, 512), device="cuda", dtype=torch.bfloat16),
        group_size=64,
        code_bits=3.5,
        hessian=factor_512,
    )
    assert empty.bitstreams.shape == (0,)
    assert empty.row_offsets.shape == (1,)

    zero_s = ConvRotTrellisTensor.from_hp(
        torch.zeros((4, 512), device="cuda"),
        group_size=64,
        code_bits=3.5,
        hessian=factor_512,
    )
    zero_dec = _decode_trellis_to_int8(
        zero_s.bitstreams,
        zero_s.block_scales,
        zero_s.scale,
        zero_s.row_offsets,
        block_size=256,
        group_size=64,
    ).dequantize(torch.float32)
    assert bool(torch.isfinite(zero_s.scale).all())
    assert float(zero_dec.abs().max()) < 1e-5

    large_w = (torch.randn(8, 512, generator=torch.Generator().manual_seed(204)) * 1e20).cuda()
    large_s = ConvRotTrellisTensor.from_hp(
        large_w, group_size=64, code_bits=4.5, hessian=factor_512
    )
    large_dec = _decode_trellis_to_int8(
        large_s.bitstreams,
        large_s.block_scales,
        large_s.scale,
        large_s.row_offsets,
        block_size=256,
        group_size=64,
    ).dequantize(torch.float32)
    assert bool(torch.isfinite(large_dec).all())
    assert _sqnr_db(large_w, large_dec) > 22.0

    flat = torch.full((1, 512), 0.02, device="cuda")
    impulse = torch.zeros_like(flat)
    impulse[0, 0] = 1.0
    s_flat = ConvRotTrellisTensor.from_hp(flat, group_size=64, code_bits=3.5, hessian=factor_512)
    s_imp = ConvRotTrellisTensor.from_hp(impulse, group_size=64, code_bits=3.5, hessian=factor_512)
    s_cat = ConvRotTrellisTensor.from_hp(
        torch.cat((flat, impulse, flat), dim=0),
        group_size=64,
        code_bits=3.5,
        hessian=factor_512,
    )
    assert torch.equal(
        s_cat.bitstreams, torch.cat((s_flat.bitstreams, s_imp.bitstreams, s_flat.bitstreams))
    )
    assert torch.equal(
        s_cat.block_scales,
        torch.cat((s_flat.block_scales, s_imp.block_scales, s_flat.block_scales)),
    )
    torch.testing.assert_close(
        s_cat.scale, torch.cat((s_flat.scale, s_imp.scale, s_flat.scale)), rtol=1e-6, atol=1e-9
    )

    # Width divisible by 64 but not 256 (448 -> block_size 64) and CPU-to-GPU factor movement.
    h448_cpu, x448_cpu = _correlated_hessian(448, seed=205)
    f448_cpu = TrellisHessian.from_hessian(h448_cpu, group_size=64)
    w448 = (torch.randn(16, 448, generator=torch.Generator().manual_seed(206)) * 0.02).cuda()
    with pytest.raises(ValueError, match="does not match weight device"):
        ConvRotTrellisTensor.from_hp(w448, group_size=64, code_bits=3.5, hessian=f448_cpu)
    f448_gpu = f448_cpu.to("cuda")
    assert f448_gpu.to("cuda") is f448_gpu
    assert f448_gpu.to(f448_gpu.feedback.device) is f448_gpu
    s448 = ConvRotTrellisTensor.from_hp(w448, group_size=64, code_bits=3.5, hessian=f448_gpu)
    assert s448.block_size == 64
    w448_dec = _decode_trellis_to_int8(
        s448.bitstreams,
        s448.block_scales,
        s448.scale,
        s448.row_offsets,
        block_size=64,
        group_size=64,
    ).dequantize(torch.float32)
    x448 = x448_cpu.cuda()
    assert _sqnr_db(F.linear(x448, w448), F.linear(x448, w448_dec)) > 20.0


@pytest.mark.gpu
@_nvidia
def test_from_hp_ldlq_autograd_and_multichunk() -> None:
    # Autograd / no_grad safety when feedback or weights carry requires_grad=True.
    h768 = _correlated_hessian(768, seed=207)[0].cuda()
    f768 = TrellisHessian.from_hessian(h768, group_size=256)
    f768_grad = TrellisHessian(
        f768.feedback.clone().requires_grad_(True),
        group_size=256,
        block_size=256,
        damping=f768.damping,
    )
    w768_grad = (
        (torch.randn(8, 768, generator=torch.Generator().manual_seed(208)) * 0.02)
        .cuda()
        .to(torch.bfloat16)
        .requires_grad_(True)
    )
    s_clean = ConvRotTrellisTensor.from_hp(w768_grad, group_size=256, code_bits=3.5, hessian=f768)
    s_grad = ConvRotTrellisTensor.from_hp(
        w768_grad, group_size=256, code_bits=3.5, hessian=f768_grad
    )
    assert not s_grad.scale.requires_grad
    assert torch.equal(s_grad.bitstreams, s_clean.bitstreams)
    assert torch.equal(s_grad.block_scales, s_clean.block_scales)
    assert torch.equal(s_grad.scale, s_clean.scale)

    # Multi-chunk Block-LDLQ (> 4096 rows) matches encoding the tail chunk directly.
    h512_chunk, x512_chunk = _correlated_hessian(512, seed=209, device="cuda")
    factor_chunk = TrellisHessian.from_hessian(h512_chunk, group_size=256)
    w_big = (
        torch.randn(4100, 512, generator=torch.Generator().manual_seed(210), dtype=torch.bfloat16)
        * 0.02
    ).cuda()
    s_big = ConvRotTrellisTensor.from_hp(w_big, group_size=256, code_bits=3.5, hessian=factor_chunk)
    assert s_big.bitstreams.shape == (4100 * 2 * 112,)
    assert s_big.row_offsets.shape == (4101,)
    s_tail_h = ConvRotTrellisTensor.from_hp(
        w_big[4096:], group_size=256, code_bits=3.5, hessian=factor_chunk
    )
    s_tail_df = ConvRotTrellisTensor.from_hp(w_big[4096:], group_size=256, code_bits=3.5)
    tail_byte_start = int(s_big.row_offsets[4096].item()) * 2
    tail_row_offsets = s_big.row_offsets[4096:] - s_big.row_offsets[4096]
    assert torch.equal(s_big.bitstreams[tail_byte_start:], s_tail_h.bitstreams)
    assert torch.equal(s_big.block_scales[4096:], s_tail_h.block_scales)
    assert torch.equal(tail_row_offsets, s_tail_h.row_offsets)
    torch.testing.assert_close(s_big.scale[4096:], s_tail_h.scale, rtol=1e-6, atol=1e-9)

    tail_h_dec = _decode_trellis_to_int8(
        s_big.bitstreams[tail_byte_start:],
        s_big.block_scales[4096:],
        s_big.scale[4096:],
        tail_row_offsets,
        block_size=256,
        group_size=256,
    ).dequantize(torch.float32)
    tail_df_dec = _decode_trellis_to_int8(
        s_tail_df.bitstreams,
        s_tail_df.block_scales,
        s_tail_df.scale,
        s_tail_df.row_offsets,
        block_size=256,
        group_size=256,
    ).dequantize(torch.float32)
    ref_tail_out = F.linear(x512_chunk, w_big[4096:].float())
    assert _sqnr_db(ref_tail_out, F.linear(x512_chunk, tail_h_dec)) > _sqnr_db(
        ref_tail_out, F.linear(x512_chunk, tail_df_dec)
    )


@pytest.mark.gpu
@_nvidia
@pytest.mark.parametrize(
    "layout",
    [
        TrellisLayout(256, 256),
        TrellisLayout(256, 384),
        TrellisLayout(256, 512),
        TrellisLayout(256, 640),
        TrellisLayout(256, 768),
        TrellisLayout(256, 896),
        TrellisLayout(256, 1024),
        TrellisLayout(256, 1152),
        TrellisLayout(256, 1280),
        TrellisLayout(256, 1408),
        TrellisLayout(256, 1536),
        TrellisLayout(128, 128),
        TrellisLayout(128, 576),
        TrellisLayout(64, 64),
        TrellisLayout(64, 288),
        TrellisLayout(32, 32),
        TrellisLayout(16, 32),
        TrellisLayout(16, 96),
    ],
    ids=str,
)
def test_gpu_pack_states_matches_cpu_and_scatter_layouts(layout: TrellisLayout) -> None:
    enc = _encoder_mod()
    pack_states = enc.pack_states
    pack_states_into = enc.pack_states_into

    gen = torch.Generator().manual_seed(91)
    n_rows, blocks_per_row = 7, 3
    n_blocks = n_rows * blocks_per_row
    bitstreams = torch.randint(
        0, 256, (n_blocks, layout.bytes_per_block), dtype=torch.uint8, generator=gen
    )
    states_cpu = compute_states(bitstreams, layout)
    states_gpu = states_cpu.cuda()

    # Contiguous GPU pack_states matches CPU reference bit-exactly.
    got_contig = pack_states(states_gpu, layout)
    assert torch.equal(got_contig.cpu(), bitstreams)

    # 1-D byte-start scatter (both all-blocks-at-once and per-column offset modes).
    bpb = layout.bytes_per_block
    row_stride = blocks_per_row * bpb + 16  # non-contiguous gap between rows
    row_starts = torch.arange(n_rows, dtype=torch.int64, device="cuda") * row_stride + 8
    flat_all = torch.zeros((n_rows * row_stride + 32,), dtype=torch.uint8, device="cuda")
    pack_states_into(
        states_gpu,
        layout,
        flat_all,
        row_starts,
        blocks_per_row=blocks_per_row,
    )
    flat_col = torch.zeros_like(flat_all)
    for col in range(blocks_per_row):
        pack_states_into(
            states_gpu[col::blocks_per_row],
            layout,
            flat_col,
            row_starts,
            block_byte_offset=col * bpb,
        )
    assert torch.equal(flat_all, flat_col)
    for r in range(n_rows):
        off = int(row_starts[r].item())
        expected_row = bitstreams[r * blocks_per_row : (r + 1) * blocks_per_row].reshape(-1)
        assert torch.equal(flat_all[off : off + blocks_per_row * bpb].cpu(), expected_row)


@pytest.mark.gpu
@_nvidia
def test_from_hp_variable_all_rates_and_multichunk_parity() -> None:
    """All 11 rungs concurrently (1.0..6.0 bpw butterfly + SMEM) and multi-chunk parity."""
    rungs = supported_code_bits(256)
    rows, cols = 96, 512
    weight = (
        torch.randn(rows, cols, generator=torch.Generator().manual_seed(404), dtype=torch.bfloat16)
        * 0.02
    ).cuda()
    rates = torch.tensor([rungs[r % len(rungs)] for r in range(rows)], dtype=torch.float32)
    hessian_cpu, _ = _correlated_hessian(cols, seed=405)
    factor = TrellisHessian.from_hessian(hessian_cpu, group_size=256, block_size=256, device="cuda")

    # Single-chunk 9-rate DataFree & Block-LDLQ match per-rate uniform encoding bit-exactly.
    var_df = ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=rates)
    var_h = ConvRotTrellisTensor.from_hp(weight, group_size=256, code_bits=rates, hessian=factor)
    blocks = cols // 256
    for rung in rungs:
        idx = torch.nonzero(rates == rung, as_tuple=False).reshape(-1)
        idx_gpu = idx.cuda()
        ref_df = ConvRotTrellisTensor.from_hp(
            weight.index_select(0, idx_gpu), group_size=256, code_bits=rung
        )
        ref_h = ConvRotTrellisTensor.from_hp(
            weight.index_select(0, idx_gpu), group_size=256, code_bits=rung, hessian=factor
        )
        bpb = TrellisLayout.from_code_bits(256, rung).bytes_per_block
        row_bytes = bpb * blocks
        for pos, row_i in enumerate(idx.tolist()):
            start = int(var_df.row_offsets[row_i].item()) * blocks
            assert torch.equal(
                var_df.bitstreams[start : start + row_bytes],
                ref_df.bitstreams[pos * row_bytes : (pos + 1) * row_bytes],
            )
            assert torch.equal(var_df.block_scales[row_i], ref_df.block_scales[pos])
            assert torch.equal(var_df.scale[row_i], ref_df.scale[pos])
            assert torch.equal(
                var_h.bitstreams[start : start + row_bytes],
                ref_h.bitstreams[pos * row_bytes : (pos + 1) * row_bytes],
            )
            assert torch.equal(var_h.block_scales[row_i], ref_h.block_scales[pos])
            assert torch.equal(var_h.scale[row_i], ref_h.scale[pos])

    # Real multi-chunk rate-grouped packing on 3-D stacked weights (> 4096 rows at K=4096).
    mc_slots, mc_out, mc_in = 3, 1368, 4096
    mc_total = mc_slots * mc_out
    mc_blocks = mc_in // 256
    w_mc = (
        torch.randn(
            mc_slots,
            mc_out,
            mc_in,
            generator=torch.Generator().manual_seed(406),
            dtype=torch.bfloat16,
        )
        * 0.02
    ).cuda()
    r_mc = torch.tensor([rungs[i % len(rungs)] for i in range(mc_total)], dtype=torch.float32).view(
        mc_slots, mc_out
    )
    mc_enc = ConvRotTrellisTensor.from_hp(w_mc, group_size=256, code_bits=r_mc)
    assert mc_enc.slot_offsets is not None
    # Verify sampled rows from every slot and rate rung match single-row uniform encoding bit-exact.
    for slot_i in range(mc_slots):
        slot_base = int(mc_enc.slot_offsets[slot_i].item())
        for row_i in range(len(rungs)):
            rung = float(r_mc[slot_i, row_i].item())
            ref_row = ConvRotTrellisTensor.from_hp(
                w_mc[slot_i, row_i : row_i + 1], group_size=256, code_bits=rung
            )
            start = slot_base + int(mc_enc.row_offsets[slot_i, row_i].item()) * mc_blocks
            end = slot_base + int(mc_enc.row_offsets[slot_i, row_i + 1].item()) * mc_blocks
            assert torch.equal(mc_enc.bitstreams[start:end], ref_row.bitstreams)
            assert torch.equal(mc_enc.block_scales[slot_i, row_i], ref_row.block_scales[0])
            assert torch.equal(mc_enc.scale[slot_i, row_i], ref_row.scale[0])

    # Non-finite rejection still fires inside the multi-chunk path.
    bad = w_mc.clone()
    bad[-1, -1, 5] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        ConvRotTrellisTensor.from_hp(bad, group_size=256, code_bits=r_mc)
