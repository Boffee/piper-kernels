"""RDNA4 fused projections against independent FP64 math at H3 dimensions."""

import math
import sys
from dataclasses import replace

import pytest
import torch
from _accelerators import ensure_convrot_int8_linear_ops, mock_rocm_target, rdna4_available
from _triton_inspection import capture_triton_launch_metadata, capture_triton_launches

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import SparsePiperConfig
from piper_kernels.attention._projected.convrot.int8_piper import (
    contracts,
    dispatch,
    ops,
    validation,
)
from piper_kernels.attention._projected.convrot.int8_piper._amd import (
    backend as amd_backend,
)
from piper_kernels.attention._projected.convrot.int8_piper.reference import (
    reconstruct_key_center,
)

from .test_attention import _run_sparse_piper_attention_from_quantized

_ = ops
_RDNA4_TARGET = AcceleratorTarget("hip", "gfx1201")
_GLUON_ROTARY_DIMS: dict[int, tuple[int, ...]] = {
    64: (0, 32, 48, 64),
    128: (0, 32, 64, 96, 128),
}
_MINMAX_ROUTING = 0
_MEAN_ROUTING = 1
_TILE_ROWS = 64
_SIGNED_HADAMARD_MASK = (0xF62B39F3, 0x802576E6, 0x910D4CFD, 0x4F877B5A)


def _padded_sequence_length(rows: int) -> int:
    return ((rows + _TILE_ROWS - 1) // _TILE_ROWS) * _TILE_ROWS


def assert_int8_codes_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Allow at most one INT8 code of rounding difference."""
    assert int((actual.short() - expected.short()).abs().max()) <= 1


def _rotate_fp64(values: torch.Tensor) -> torch.Tensor:
    head_dim = values.shape[-1]
    offsets = torch.arange(head_dim, device=values.device)
    words = torch.tensor(_SIGNED_HADAMARD_MASK, device=values.device, dtype=torch.int64)
    result = values * (2 * ((words[offsets // 32] >> (offsets % 32)) & 1) - 1)
    for level in range(head_dim.bit_length() - 1):
        distance = 1 << level
        low, high = result.reshape(*result.shape[:-1], -1, 2, distance).unbind(-2)
        result = torch.stack((low + high, low - high), dim=-2).flatten(-3)
    return result / math.sqrt(head_dim)


def _encode_fp64(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = values.abs().amax(-1) / 127 + 1e-7
    codes = (values / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
    return codes, scale


def check_qk_sample_fp64(projected, output, head, start, rows, norm, cos, sin, *, is_query):
    """Check raw summaries and per-token Q or tile-mean-centered K64 encoding against FP64 math."""
    head_dim = projected.shape[-1]
    rotary = cos.shape[1]
    projected = projected * torch.rsqrt(projected.square().mean(-1, keepdim=True) + 1e-5)
    if norm is not None:
        projected *= norm.double()
    first, second = projected[:, :rotary].chunk(2, dim=-1)
    rotated_rope = torch.cat((-second, first), -1)
    projected[:, :rotary] = (
        projected[:, :rotary] * cos[start : start + rows].double()
        + rotated_rope * sin[start : start + rows].double()
    )
    maximum, minimum = projected.amax(0), projected.amin(0)
    summary = maximum + minimum if is_query else maximum
    summary_index = 2 if is_query else 4
    torch.testing.assert_close(
        output[summary_index][0, head, start // _TILE_ROWS].double(), summary, rtol=3e-5, atol=3e-5
    )
    if not is_query:
        torch.testing.assert_close(
            output[5][0, head, start // _TILE_ROWS].double(), minimum, rtol=3e-5, atol=3e-5
        )
    rotated = _rotate_fp64(projected)
    if not is_query:
        rotated_center = rotated.mean(0)
        tile = start // _TILE_ROWS
        reconstructed_center = reconstruct_key_center(
            output[2][0, head, tile], output[3][0, head, tile], dtype=torch.float64
        )
        torch.testing.assert_close(reconstructed_center, rotated_center, rtol=2e-4, atol=2e-4)
        rotated = rotated - rotated_center
    padded = rotated.new_zeros((_TILE_ROWS, head_dim), dtype=torch.float64)
    padded[:rows] = rotated
    codes, expected_scale = _encode_fp64(padded)
    assert_int8_codes_close(output[0][0, head, start : start + _TILE_ROWS], codes)
    if is_query:
        expected_scale *= head_dim**-0.5 * math.log2(math.e)
        expected_scale[rows:] = 0
    torch.testing.assert_close(
        output[1][0, head, start : start + _TILE_ROWS].double(),
        expected_scale,
        rtol=3e-5,
        atol=1e-7,
    )


def check_value_sample_fp64(projected, output, head, start, rows):
    """Check a tile-centered V64 block, per-token scale multiplier, and BF16 tile mean."""
    value_mean = projected.mean(0).bfloat16().double()
    torch.testing.assert_close(
        output[2][0, head, start // _TILE_ROWS].double(), value_mean, rtol=1.6e-2, atol=2e-4
    )
    centered = projected.new_zeros((_TILE_ROWS, projected.shape[-1]), dtype=torch.float64)
    centered[:rows] = projected - value_mean
    codes, expected_scale = _encode_fp64(centered)
    expected_scale = torch.maximum(expected_scale, value_mean.abs().amax() * (2.0**-80))
    stored = output[0][0, head, start // _TILE_ROWS]
    actual = stored.reshape(-1, 2, 2, 2, 8).transpose(-3, -2).reshape(-1, 64).T
    assert_int8_codes_close(actual, codes)
    torch.testing.assert_close(
        output[1][0, head, start : start + _TILE_ROWS].double(),
        expected_scale * 255,
        rtol=3e-5,
        atol=1e-5,
    )


def _amd_plan(
    input_qdata,
    weight_qdata,
    *,
    operation,
    head_dim,
    rotary_dim=0,
):
    assert input_qdata.is_contiguous()
    assert weight_qdata.is_contiguous()
    return amd_backend.BACKEND.plan_projection(
        _RDNA4_TARGET,
        contracts.SparseProjectionInputs(
            operation=operation,
            head_dim=head_dim,
            input_features=input_qdata.shape[2],
            heads=weight_qdata.shape[0] // head_dim,
            rotary_dim=rotary_dim,
            operands_aligned=amd_backend.check_operands_aligned(
                input_qdata,
                weight_qdata,
                storage_sequence_length=_padded_sequence_length(input_qdata.shape[1]),
                rotary_dim=rotary_dim,
                head_dim=head_dim,
            ),
        ),
    )


@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201", "gfx1100", "gfx942", "gfx9999"])
def test_amd_projection_support_is_limited_to_linux_and_windows_rdna4(monkeypatch, platform, arch):
    monkeypatch.setattr(sys, "platform", platform)
    mock_rocm_target(monkeypatch, arch)
    expected = platform in ("linux", "win32") and arch in ("gfx1200", "gfx1201")
    with torch._subclasses.fake_tensor.FakeTensorMode():
        operand = torch.empty((1,), device="cuda:0")
        assert (dispatch.select_projection_backend(operand, head_dim=128) is not None) is expected
        assert (dispatch.select_output_backend(operand) is not None) is expected


def _assert_projection_matches(operation, actual, expected, *, allow_empty_nan=False):
    assert_int8_codes_close(actual[0], expected[0])
    if operation == "key":
        torch.testing.assert_close(actual[1], expected[1], rtol=3e-5, atol=2e-5)
        actual_center = reconstruct_key_center(actual[2], actual[3])
        expected_center = reconstruct_key_center(expected[2], expected[3])
        torch.testing.assert_close(actual_center, expected_center, rtol=2e-4, atol=2e-4)
        tail = zip(actual[4:], expected[4:], strict=True)
    else:
        tail = zip(actual[1:], expected[1:], strict=True)
    for actual_metadata, expected_metadata in tail:
        rtol = 1.6e-2 if expected_metadata.dtype is torch.bfloat16 else 3e-5
        if not allow_empty_nan and expected_metadata.numel() > 0:
            assert not bool(actual_metadata.isnan().any())
        torch.testing.assert_close(
            actual_metadata,
            expected_metadata,
            rtol=rtol,
            atol=2e-4,
            equal_nan=allow_empty_nan,
        )


def _filled_outputs(
    operation,
    device,
    *,
    batch,
    heads,
    storage,
    head_dim,
    routing_mode=_MINMAX_ROUTING,
):
    tiles = storage // _TILE_ROWS
    if operation == "query":
        return (
            torch.full((batch, heads, storage, head_dim), 99, device=device, dtype=torch.int8),
            torch.full((batch, heads, storage), -7.0, device=device, dtype=torch.float32),
            torch.full((batch, heads, tiles, head_dim), -7.0, device=device, dtype=torch.float32),
        )
    if operation == "key":
        return (
            torch.full((batch, heads, storage, head_dim), 99, device=device, dtype=torch.int8),
            torch.full((batch, heads, storage), -7.0, device=device, dtype=torch.float32),
            torch.full((batch, heads, tiles, 2, head_dim), 99, device=device, dtype=torch.int8),
            torch.full((batch, heads, tiles, 2), -7.0, device=device, dtype=torch.float32),
            torch.full((batch, heads, tiles, head_dim), -7.0, device=device, dtype=torch.float32),
            torch.full(
                (batch, heads, 0 if routing_mode == _MEAN_ROUTING else tiles, head_dim),
                -7.0,
                device=device,
                dtype=torch.float32,
            ),
        )
    return (
        torch.full(
            (batch, heads, tiles, head_dim, _TILE_ROWS),
            99,
            device=device,
            dtype=torch.int8,
        ),
        torch.full((batch, heads, storage), -7.0, device=device, dtype=torch.float32),
        torch.full((batch, heads, tiles, head_dim), -7.0, device=device, dtype=torch.bfloat16),
    )


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires Linux RDNA4 ROCm")
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize(("width", "heads"), [(272, 3), (256, 4)])
def test_grouped_order_preserves_complete_outputs_with_partial_groups_and_query_window(
    head_dim, width, heads
):
    torch.manual_seed(137)
    batch, sequence = 2, 1217
    rotary_dim = head_dim * 3 // 4
    qdata = torch.randint(-128, 128, (batch, sequence, width), device="cuda", dtype=torch.int8)
    scale = torch.rand((batch, sequence), device="cuda") * 0.01 + 0.001
    weight = torch.randint(-128, 128, (heads * head_dim, width), device="cuda", dtype=torch.int8)
    weight_scale = torch.rand((heads * head_dim, 1), device="cuda") * 0.01 + 0.001
    norm = torch.rand(head_dim, dtype=torch.bfloat16, device="cuda") + 0.5
    angles = torch.rand((sequence, rotary_dim), device="cuda")
    cos, sin = angles.cos(), angles.sin()
    plans = {
        operation: amd_backend.BACKEND.plan_projection(
            _RDNA4_TARGET,
            contracts.SparseProjectionInputs(
                operation=operation,
                head_dim=head_dim,
                input_features=width,
                heads=heads,
                rotary_dim=0 if operation == "value" else rotary_dim,
                operands_aligned=True,
            ),
        )
        for operation in ("query", "key", "value")
    }

    def run(*, grouped: bool):
        def _resolve(operation):
            plan = plans[operation]
            return replace(plan, group_m=(plan.group_m or 8) if grouped else 0)

        q_out = validation.allocate_query_storage(qdata, batch, heads, 1089, head_dim)
        amd_backend.BACKEND.project_query(
            contracts.SparseQueryOperands(
                input_qdata=qdata,
                input_scale=scale,
                weight_qdata=weight,
                weight_scale=weight_scale,
                norm_weight=norm,
                cos=cos,
                sin=sin,
                norm_epsilon=1e-5,
                softmax_scale=head_dim**-0.5,
                routing_mode=_MINMAX_ROUTING,
                block_lengths=None,
                chunk_start=128,
                chunk_rows=1089,
                out=q_out,
            ),
            plan=_resolve("query"),
        )
        k_out = validation.allocate_key_storage(
            qdata, batch, heads, sequence, head_dim, _MINMAX_ROUTING
        )
        amd_backend.BACKEND.project_key(
            contracts.SparseKeyOperands(
                input_qdata=qdata,
                input_scale=scale,
                weight_qdata=weight,
                weight_scale=weight_scale,
                norm_weight=norm,
                cos=cos,
                sin=sin,
                norm_epsilon=1e-5,
                routing_mode=_MINMAX_ROUTING,
                block_lengths=None,
                out=k_out,
            ),
            plan=_resolve("key"),
        )
        v_out = validation.allocate_value_storage(qdata, batch, heads, sequence, head_dim)
        amd_backend.BACKEND.project_value(
            contracts.SparseValueOperands(
                input_qdata=qdata,
                input_scale=scale,
                weight_qdata=weight,
                weight_scale=weight_scale,
                block_lengths=None,
                out=v_out,
            ),
            plan=_resolve("value"),
        )
        return q_out, k_out, v_out

    actual = run(grouped=True)
    expected = run(grouped=False)
    for operation, left, right in zip(("query", "key", "value"), actual, expected, strict=True):
        _assert_projection_matches(operation, left, right)


@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires Linux RDNA4 ROCm")
@pytest.mark.parametrize("sequence", [193, 8192, 100_000])
@pytest.mark.parametrize(("width", "heads", "head_dim"), [(2048, 32, 64), (5376, 56, 128)])
@pytest.mark.parametrize("affine", [True, False])
def test_h3_projections_match_sampled_fp64_math_through_100k(
    sequence, width, heads, head_dim, affine
):
    # H3 VAE decoder and diffusion transformer projection dimensions.
    # Execute every row; verify complete first/middle/last K64 blocks and heads.
    torch.manual_seed(731)
    rotary = head_dim * 3 // 4
    qdata = torch.randint(-128, 128, (1, sequence, width), device="cuda", dtype=torch.int8)
    scale = torch.rand((1, sequence), device="cuda") * 0.01 + 0.001
    weights = [
        torch.randint(-128, 128, (heads * head_dim, width), device="cuda", dtype=torch.int8)
        for _ in range(3)
    ]
    scales = [torch.rand((heads * head_dim, 1), device="cuda") * 0.01 + 0.001 for _ in range(3)]
    norm = torch.rand(head_dim, dtype=torch.bfloat16, device="cuda") + 0.5 if affine else None
    angles = torch.rand((sequence, rotary), device="cuda")
    cos, sin = angles.cos(), angles.sin()
    # Exercise device guards while using a non-default current stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        q = dispatch.launch_query_projection_range(
            qdata,
            scale,
            weights[0],
            scales[0],
            norm,
            cos,
            sin,
            1e-5,
            head_dim**-0.5,
            0,
            head_dim=head_dim,
        )
        k = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
            qdata,
            scale,
            weights[1],
            scales[1],
            ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=0, head_dim=head_dim),
            norm_weight=norm,
            cos=cos,
            sin=sin,
        )
        v = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
            qdata,
            scale,
            weights[2],
            scales[2],
            head_dim=head_dim,
        )
    stream.synchronize()
    assert dispatch.select_output_backend(q[0]) is not None

    storage = (sequence + 63) // 64 * 64
    for head in (0, heads // 2, heads - 1):
        columns = slice(head * head_dim, (head + 1) * head_dim)
        for start in sorted({0, (sequence // 2) // 64 * 64, (sequence - 1) // 64 * 64}):
            rows = min(64, sequence - start)
            for index, projected_operands in enumerate((q, k, v)):
                projected = (
                    qdata[0, start : start + rows].double() @ weights[index][columns].double().T
                )
                projected *= scale[0, start : start + rows, None].double()
                projected *= scales[index][columns, 0].double()
                if index < 2:
                    check_qk_sample_fp64(
                        projected,
                        projected_operands,
                        head,
                        start,
                        rows,
                        norm,
                        cos,
                        sin,
                        is_query=index == 0,
                    )
                else:
                    check_value_sample_fp64(projected, projected_operands, head, start, rows)
    assert q[0].shape == (1, heads, storage, head_dim)
    assert k[0].shape == (1, heads, storage, head_dim)
    assert v[0].shape == (1, heads, storage // _TILE_ROWS, head_dim, _TILE_ROWS)


@pytest.mark.usefixtures("large_device_memory")
@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires Linux RDNA4 ROCm")
@pytest.mark.parametrize("sequence", [193, 8193, 100_000])
@pytest.mark.parametrize(("width", "heads", "head_dim"), [(2048, 32, 64), (5376, 56, 128)])
@torch.no_grad()
def test_h3_chunked_output_matches_materialized_boundary_with_bounded_workspace(
    sequence, width, heads, head_dim
):
    torch.manual_seed(733)
    alloc_attn = width < heads * head_dim
    workspace_bytes = 4096 * 2 * heads * head_dim * (2 if alloc_attn else 1)
    chunk_rows = dispatch.select_workspace_query_chunk_rows(
        (1, sequence, heads, head_dim),
        alignment=64,
        output_dtype=torch.bfloat16,
        allocates_attention_buffer=alloc_attn,
        has_projected_auxiliary=False,
        overlap_streams=False,
        balance=True,
        workspace_bytes=workspace_bytes,
    )
    qdata = torch.randint(-128, 128, (1, sequence, width), device="cuda", dtype=torch.int8)
    scale = torch.rand((1, sequence), device="cuda") * 0.01 + 0.001
    weights = [
        torch.randint(-128, 128, (heads * head_dim, width), device="cuda", dtype=torch.int8)
        for _ in range(3)
    ]
    scales = [torch.rand((heads * head_dim, 1), device="cuda") * 0.01 + 0.001 for _ in weights]
    norm = torch.rand(head_dim, dtype=torch.bfloat16, device="cuda") + 0.5
    angles = torch.rand((sequence, head_dim * 3 // 4), device="cuda") * (2 * torch.pi)
    cos, sin = angles.cos(), angles.sin()
    query_args = qdata, scale, weights[0], scales[0], norm, cos, sin, 1e-5, head_dim**-0.5
    q = dispatch.launch_query_projection_range(*query_args, 0, head_dim=head_dim)
    k = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
        qdata,
        scale,
        weights[1],
        scales[1],
        ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=0, head_dim=head_dim),
        norm_weight=norm,
        cos=cos,
        sin=sin,
    )
    v = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
        qdata,
        scale,
        weights[2],
        scales[2],
        head_dim=head_dim,
    )
    sparse_attention = SparsePiperConfig((0.25,) * heads)
    attention = _run_sparse_piper_attention_from_quantized(
        q,
        k,
        v,
        sparse_attention,
        logical_sequence_length=sequence,
        sparse_key_blocks=sequence // 64,
    )
    out_weight = torch.randint(
        -128, 128, (width, heads * head_dim), device="cuda", dtype=torch.int8
    )
    out_scale = torch.rand((width, 1), device="cuda") * 0.01 + 0.001
    bias = torch.randn(width, device="cuda", dtype=torch.float32)
    projection_args = out_weight, out_scale, bias, 256
    ensure_convrot_int8_linear_ops()
    expected = torch.ops.piper_kernels.convrot_int8_linear.default(
        attention.flatten(2), *projection_args, None
    )
    del q, attention
    torch.cuda.synchronize()

    # Reuse the bounded attention slot across many windows on a caller's side stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with capture_triton_launches() as launched:
        with torch.cuda.stream(stream):
            actual = (
                torch.ops.piper_kernels.convrot_int8_piper_projected_query_attention_output.default(
                    qdata,
                    scale,
                    weights[0],
                    scales[0],
                    *k[:4],
                    *v,
                    out_weight,
                    out_scale,
                    ops.AttentionOutputConfig(
                        softmax_scale=head_dim**-0.5,
                        group_size=256,
                        query_norm_epsilon=1e-5,
                        routing_mode=0,
                    ),
                    sparse_attention._ratio_profile,
                    sequence,
                    sequence // 64,
                    workspace_bytes=workspace_bytes,
                    query_norm_weight=norm,
                    cos=cos,
                    sin=sin,
                    key_summary=k[4],
                    key_aux=k[5],
                    bias=bias,
                )
            )
        stream.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    expected_windows = len(range(0, sequence, chunk_rows))
    assert sum("query" not in name and "piper_attention" in name for name in launched) == (
        expected_windows
    )
    assert sum("query" in name for name in launched) >= expected_windows
    assert actual.shape == expected.shape == (1, sequence, width)
    assert actual.is_contiguous()
    # Bound comparison workspace too; every output row participates in the check.
    error, energy = 0.0, 0.0
    for start in range(0, sequence, chunk_rows):
        left = actual[:, start : start + chunk_rows].float()
        right = expected[:, start : start + chunk_rows].float()
        assert bool(torch.isfinite(left).all())
        error += float((left - right).square().sum())
        energy += float(right.square().sum())
    assert (error / max(energy, 1e-30)) ** 0.5 < 0.015
    if sequence == 100_000:
        # Only the final output grows with S; V is already in its final format.
        assert peak < actual.numel() * actual.element_size() + 512 * 1024**2


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires Linux RDNA4 ROCm")
@pytest.mark.parametrize(
    ("head_dim", "rotary_dim"),
    [(hd, rd) for hd, dims in _GLUON_ROTARY_DIMS.items() for rd in dims],
)
@pytest.mark.parametrize("variant", ["full_minmax", "window_mean_block_lengths"])
def test_amd_gluon_projections_match_triton_across_rotary_and_edge_modes(
    head_dim, rotary_dim, variant
):
    torch.manual_seed(907)
    batch, sequence = 2, 205
    width = 192 if head_dim == 64 else 256
    heads = 4 if head_dim == 64 else 3
    qdata = torch.randint(-128, 128, (batch, sequence, width), device="cuda", dtype=torch.int8)
    scale = torch.rand((batch, sequence), device="cuda") * 0.01 + 0.001
    weights = [
        torch.randint(-128, 128, (heads * head_dim, width), device="cuda", dtype=torch.int8)
        for _ in range(3)
    ]
    scales = [torch.rand((heads * head_dim, 1), device="cuda") * 0.01 + 0.001 for _ in range(3)]
    windowed = variant == "window_mean_block_lengths"
    has_norm = not (windowed and rotary_dim in (0, 64))
    bias = (
        torch.randn((heads * head_dim,), device="cuda", dtype=torch.bfloat16) if windowed else None
    )
    norm = (
        torch.rand(head_dim, dtype=torch.bfloat16, device="cuda") + 0.5
        if (not windowed and has_norm)
        else None
    )
    norm_epsilon = 1e-5 if has_norm else None
    routing_mode = _MEAN_ROUTING if windowed else _MINMAX_ROUTING
    angles = (
        torch.rand((sequence, rotary_dim), device="cuda") * (2 * torch.pi)
        if rotary_dim > 0
        else None
    )
    cos, sin = (angles.cos(), angles.sin()) if angles is not None else (None, None)
    block_lengths = (
        torch.tensor([64, 0, 17, 13], device="cuda", dtype=torch.int32) if windowed else None
    )
    chunk_start, chunk_rows = (64, 141) if windowed else (0, sequence)
    storage_q = _padded_sequence_length(chunk_rows)
    storage_kv = _padded_sequence_length(sequence)

    triton_q = amd_backend.BACKEND.plan_projection(
        _RDNA4_TARGET,
        contracts.SparseProjectionInputs(
            operation="query",
            head_dim=head_dim,
            input_features=272,
            heads=heads,
            rotary_dim=rotary_dim,
            operands_aligned=False,
        ),
    )
    triton_k = amd_backend.BACKEND.plan_projection(
        _RDNA4_TARGET,
        contracts.SparseProjectionInputs(
            operation="key",
            head_dim=head_dim,
            input_features=272,
            heads=heads,
            rotary_dim=rotary_dim,
            operands_aligned=False,
        ),
    )
    triton_v = amd_backend.BACKEND.plan_projection(
        _RDNA4_TARGET,
        contracts.SparseProjectionInputs(
            operation="value",
            head_dim=head_dim,
            input_features=272,
            heads=heads,
            operands_aligned=False,
        ),
    )
    assert triton_q.kernel == "triton"
    assert triton_k.kernel == "triton"
    assert triton_v.kernel == "triton"
    assert (
        _amd_plan(
            qdata,
            weights[0],
            operation="query",
            head_dim=head_dim,
            rotary_dim=rotary_dim,
        ).kernel
        == "gluon"
    )
    assert (
        _amd_plan(
            qdata,
            weights[1],
            operation="key",
            head_dim=head_dim,
            rotary_dim=rotary_dim,
        ).kernel
        == "gluon"
    )
    assert (
        _amd_plan(
            qdata,
            weights[2],
            operation="value",
            head_dim=head_dim,
        ).kernel
        == "gluon"
    )

    q_actual = _filled_outputs(
        "query", "cuda", batch=batch, heads=heads, storage=storage_q, head_dim=head_dim
    )
    q_expected = _filled_outputs(
        "query", "cuda", batch=batch, heads=heads, storage=storage_q, head_dim=head_dim
    )
    q_ops = contracts.SparseQueryOperands(
        input_qdata=qdata,
        input_scale=scale,
        weight_qdata=weights[0],
        weight_scale=scales[0],
        norm_weight=norm,
        cos=cos,
        sin=sin,
        norm_epsilon=norm_epsilon,
        softmax_scale=head_dim**-0.5,
        routing_mode=routing_mode,
        block_lengths=block_lengths,
        chunk_start=chunk_start,
        chunk_rows=chunk_rows,
        out=q_actual,
        bias=bias,
    )
    amd_backend.BACKEND.project_query(q_ops)
    amd_backend.BACKEND.project_query(replace(q_ops, out=q_expected), plan=triton_q)
    _assert_projection_matches("query", q_actual, q_expected, allow_empty_nan=windowed)

    k_actual = _filled_outputs(
        "key",
        "cuda",
        batch=batch,
        heads=heads,
        storage=storage_kv,
        head_dim=head_dim,
        routing_mode=routing_mode,
    )
    k_expected = _filled_outputs(
        "key",
        "cuda",
        batch=batch,
        heads=heads,
        storage=storage_kv,
        head_dim=head_dim,
        routing_mode=routing_mode,
    )
    k_ops = contracts.SparseKeyOperands(
        input_qdata=qdata,
        input_scale=scale,
        weight_qdata=weights[1],
        weight_scale=scales[1],
        norm_weight=norm,
        cos=cos,
        sin=sin,
        norm_epsilon=norm_epsilon,
        routing_mode=routing_mode,
        block_lengths=block_lengths,
        out=k_actual,
        bias=bias,
    )
    amd_backend.BACKEND.project_key(k_ops)
    amd_backend.BACKEND.project_key(replace(k_ops, out=k_expected), plan=triton_k)
    _assert_projection_matches("key", k_actual, k_expected, allow_empty_nan=windowed)

    if rotary_dim == _GLUON_ROTARY_DIMS[head_dim][0]:
        v_actual = _filled_outputs(
            "value", "cuda", batch=batch, heads=heads, storage=storage_kv, head_dim=head_dim
        )
        v_expected = _filled_outputs(
            "value", "cuda", batch=batch, heads=heads, storage=storage_kv, head_dim=head_dim
        )
        v_ops = contracts.SparseValueOperands(
            input_qdata=qdata,
            input_scale=scale,
            weight_qdata=weights[2],
            weight_scale=scales[2],
            block_lengths=block_lengths,
            out=v_actual,
            bias=bias,
        )
        amd_backend.BACKEND.project_value(v_ops)
        amd_backend.BACKEND.project_value(replace(v_ops, out=v_expected), plan=triton_v)
        _assert_projection_matches("value", v_actual, v_expected)


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires Linux RDNA4 ROCm")
@pytest.mark.parametrize(("head_dim", "heads", "rotary_dim"), [(64, 4, 48), (128, 3, 96)])
def test_amd_gluon_public_window_bias_and_partial_kv_contracts(head_dim, heads, rotary_dim):
    torch.manual_seed(911)
    batch, sequence, width = 2, 256, 256
    qdata = torch.randint(-128, 128, (batch, sequence, width), device="cuda", dtype=torch.int8)
    scale = torch.rand((batch, sequence), device="cuda") * 0.01 + 0.001
    weights = [
        torch.randint(-128, 128, (heads * head_dim, width), device="cuda", dtype=torch.int8)
        for _ in range(3)
    ]
    scales = [torch.rand((heads * head_dim, 1), device="cuda") * 0.01 + 0.001 for _ in range(3)]
    norm = torch.rand(head_dim, dtype=torch.bfloat16, device="cuda") + 0.5
    angles = torch.rand((sequence, rotary_dim), device="cuda") * (2 * torch.pi)
    cos, sin = angles.cos(), angles.sin()
    bias_f32 = torch.randn((heads * head_dim,), device="cuda", dtype=torch.float32)

    # Empty-tile padding equivalence: chunk_rows=77 vs chunk_rows=128 with shortened block_lengths.
    q_tail = dispatch.launch_query_projection_range(
        qdata,
        scale,
        weights[0],
        scales[0],
        norm,
        cos,
        sin,
        1e-5,
        head_dim**-0.5,
        _MINMAX_ROUTING,
        chunk_start=64,
        chunk_rows=77,
        bias=bias_f32,
    )
    short_lengths = torch.tensor([64, 64, 13, 0], device="cuda", dtype=torch.int32)
    q_masked = dispatch.launch_query_projection_range(
        qdata,
        scale,
        weights[0],
        scales[0],
        norm,
        cos,
        sin,
        1e-5,
        head_dim**-0.5,
        _MINMAX_ROUTING,
        short_lengths,
        chunk_start=64,
        chunk_rows=128,
        bias=bias_f32,
    )
    for left, right in zip(q_tail, q_masked, strict=True):
        assert torch.equal(left, right)

    # Partial K/V launches preserve block_m=128 overlap and match full launches bitwise.
    seq_kv = 384
    qk_data = torch.randint(-128, 128, (1, seq_kv, width), device="cuda", dtype=torch.int8)
    kv_scale = torch.rand((1, seq_kv), device="cuda") * 0.01 + 0.001
    kv_angles = torch.rand((seq_kv, rotary_dim), device="cuda") * (2 * torch.pi)
    k_cos, k_sin = kv_angles.cos(), kv_angles.sin()
    assert (
        _amd_plan(
            qk_data, weights[1], operation="key", head_dim=head_dim, rotary_dim=rotary_dim
        ).block_m
        == 128
    )
    assert _amd_plan(qk_data, weights[2], operation="value", head_dim=head_dim).block_m == 128

    k_full = _filled_outputs("key", "cuda", batch=1, heads=heads, storage=seq_kv, head_dim=head_dim)
    k_split = _filled_outputs(
        "key", "cuda", batch=1, heads=heads, storage=seq_kv, head_dim=head_dim
    )
    k_base = contracts.SparseKeyOperands(
        input_qdata=qk_data,
        input_scale=kv_scale,
        weight_qdata=weights[1],
        weight_scale=scales[1],
        norm_weight=norm,
        cos=k_cos,
        sin=k_sin,
        norm_epsilon=1e-5,
        routing_mode=0,
        block_lengths=None,
        out=k_full,
    )
    amd_backend.BACKEND.project_key(k_base)
    amd_backend.BACKEND.project_key(
        replace(k_base, out=k_split, start_row_block=0, num_row_blocks=1)
    )
    amd_backend.BACKEND.project_key(
        replace(k_base, out=k_split, start_row_block=1, num_row_blocks=None)
    )
    for left, right in zip(k_full, k_split, strict=True):
        assert torch.equal(left, right)

    v_full = _filled_outputs(
        "value", "cuda", batch=1, heads=heads, storage=seq_kv, head_dim=head_dim
    )
    v_split = _filled_outputs(
        "value", "cuda", batch=1, heads=heads, storage=seq_kv, head_dim=head_dim
    )
    v_base = contracts.SparseValueOperands(
        input_qdata=qk_data,
        input_scale=kv_scale,
        weight_qdata=weights[2],
        weight_scale=scales[2],
        block_lengths=None,
        out=v_full,
        bias=bias_f32,
    )
    amd_backend.BACKEND.project_value(v_base)
    amd_backend.BACKEND.project_value(
        replace(v_base, out=v_split, start_row_block=1, num_row_blocks=2)
    )
    amd_backend.BACKEND.project_value(
        replace(v_base, out=v_split, start_row_block=0, num_row_blocks=1)
    )
    for left, right in zip(v_full, v_split, strict=True):
        assert torch.equal(left, right)

    seq_oversized = 192
    oversized_storage = seq_oversized + 128
    active_tiles = seq_oversized // _TILE_ROWS
    v_in = qk_data[:, :seq_oversized].contiguous()
    v_in_scale = kv_scale[:, :seq_oversized].contiguous()
    v_exact = _filled_outputs(
        "value", "cuda", batch=1, heads=heads, storage=seq_oversized, head_dim=head_dim
    )
    v_oversized = _filled_outputs(
        "value", "cuda", batch=1, heads=heads, storage=oversized_storage, head_dim=head_dim
    )
    v_over_base = contracts.SparseValueOperands(
        input_qdata=v_in,
        input_scale=v_in_scale,
        weight_qdata=weights[2],
        weight_scale=scales[2],
        block_lengths=None,
        out=v_exact,
        bias=bias_f32,
    )
    amd_backend.BACKEND.project_value(v_over_base)
    amd_backend.BACKEND.project_value(replace(v_over_base, out=v_oversized))
    for index, (actual_tensor, expected_tensor) in enumerate(
        zip(v_oversized, v_exact, strict=True)
    ):
        active_limit = seq_oversized if index == 1 else active_tiles
        assert torch.equal(actual_tensor[:, :, :active_limit], expected_tensor)
        sentinel = 99 if actual_tensor.dtype is torch.int8 else -7.0
        assert torch.all(actual_tensor[:, :, active_limit:] == sentinel)


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires Linux RDNA4 ROCm")
def test_amd_triton_fallbacks_cover_odd_d64_heads_unaligned_width_and_rotary():
    torch.manual_seed(919)
    cases = [
        # Sequence length, width, head count, head width, rotary width.
        (137, 256, 3, 64, 48),
        (137, 272, 4, 64, 48),
        (137, 256, 4, 64, 16),
        (137, 272, 3, 128, 96),
    ]
    for sequence, width, heads, head_dim, rotary_dim in cases:
        qdata = torch.randint(-128, 128, (1, sequence, width), device="cuda", dtype=torch.int8)
        scale = torch.rand((1, sequence), device="cuda") * 0.01 + 0.001
        w = torch.randint(-128, 128, (heads * head_dim, width), device="cuda", dtype=torch.int8)
        ws = torch.rand((heads * head_dim, 1), device="cuda") * 0.01 + 0.001
        norm = torch.rand(head_dim, dtype=torch.bfloat16, device="cuda") + 0.5
        angles = torch.rand((sequence, rotary_dim), device="cuda")
        cos, sin = angles.cos(), angles.sin()
        expect_v_gluon = width % 64 == 0 and (head_dim == 128 or heads % 2 == 0)
        expect_k_gluon = (
            width % 64 == 0
            and (head_dim == 128 or heads % 2 == 0)
            and rotary_dim in _GLUON_ROTARY_DIMS[head_dim]
        )
        assert _amd_plan(
            qdata, w, operation="key", head_dim=head_dim, rotary_dim=rotary_dim
        ).kernel == ("gluon" if expect_k_gluon else "triton")
        assert _amd_plan(qdata, w, operation="value", head_dim=head_dim).kernel == (
            "gluon" if expect_v_gluon else "triton"
        )
        q_out = dispatch.launch_query_projection_range(
            qdata, scale, w, ws, norm, cos, sin, 1e-5, head_dim**-0.5, 0, head_dim=head_dim
        )
        k_out = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
            qdata,
            scale,
            w,
            ws,
            ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=0, head_dim=head_dim),
            norm_weight=norm,
            cos=cos,
            sin=sin,
        )
        v_out = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
            qdata, scale, w, ws, head_dim=head_dim
        )
        assert torch.isfinite(q_out[1]).all()
        assert torch.isfinite(k_out[1]).all()
        assert torch.isfinite(v_out[1]).all()


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires Linux RDNA4 ROCm")
def test_amd_gluon_accumulator_seed_gates_on_target_and_grid_size():
    """Verify gfx1201 seeds full-grid K>=4096 Gluon launches; gfx1200 and small grids stay 0."""
    torch.manual_seed(929)
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    gfx1200 = AcceleratorTarget("hip", "gfx1200")
    width, head_dim = 4096, 128

    def _run(seq: int, heads: int, target: AcceleratorTarget):
        qdata = torch.randint(-64, 64, (1, seq, width), device="cuda", dtype=torch.int8)
        scale = torch.rand((1, seq), device="cuda") * 0.01 + 0.001
        w = torch.randint(-64, 64, (heads * head_dim, width), device="cuda", dtype=torch.int8)
        ws = torch.rand((heads * head_dim, 1), device="cuda") * 0.01 + 0.001
        out = _filled_outputs("value", "cuda", batch=1, heads=heads, storage=seq, head_dim=head_dim)
        operands = contracts.SparseValueOperands(
            input_qdata=qdata,
            input_scale=scale,
            weight_qdata=w,
            weight_scale=ws,
            block_lengths=None,
            out=out,
            bias=None,
        )
        with capture_triton_launch_metadata() as records:
            amd_backend.BACKEND.project_value(operands, target=target)
        assert len(records) == 1
        assert records[0]["name"] == "int8_piper_project_value_amd_kernel"
        return out, records[0]["function"]

    # Full grid (seq=512 -> 4 row blocks * 16 col blocks = 64 tiles >= 64):
    # gfx1201 compiles with accumulator_seed=0x155555, gfx1200 stays unseeded (0), bit-exact output.
    q_full = torch.randint(-64, 64, (1, 512, width), device="cuda", dtype=torch.int8)
    s_full = torch.rand((1, 512), device="cuda") * 0.01 + 0.001
    w_full = torch.randint(-64, 64, (16 * head_dim, width), device="cuda", dtype=torch.int8)
    ws_full = torch.rand((16 * head_dim, 1), device="cuda") * 0.01 + 0.001
    out_1201 = _filled_outputs("value", "cuda", batch=1, heads=16, storage=512, head_dim=head_dim)
    out_1200 = _filled_outputs("value", "cuda", batch=1, heads=16, storage=512, head_dim=head_dim)
    base_full = contracts.SparseValueOperands(q_full, s_full, w_full, ws_full, None, out_1201, None)
    with capture_triton_launch_metadata() as rec_1201:
        amd_backend.BACKEND.project_value(base_full, target=gfx1201)
    with capture_triton_launch_metadata() as rec_1200:
        amd_backend.BACKEND.project_value(replace(base_full, out=out_1200), target=gfx1200)
    assert rec_1201[0]["function"] != rec_1200[0]["function"]
    for a, b in zip(out_1201, out_1200, strict=True):
        assert torch.equal(a, b)

    # Small grid (seq=128 -> 1 row block * 4 col blocks = 4 tiles < 64):
    # both gfx1201 and gfx1200 share the exact same unseeded (accumulator_seed=0) specialization.
    _, fn_small_1201 = _run(128, 4, gfx1201)
    _, fn_small_1200 = _run(128, 4, gfx1200)
    assert fn_small_1201 == fn_small_1200
