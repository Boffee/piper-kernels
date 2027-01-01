"""Tests for fused ConvRot INT8 sparse-Piper query, key, and value projections."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from _accelerators import ensure_convrot_int8_linear_ops
from _accelerators import sparse_piper_native_available as projection_available

from piper_kernels.attention._projected.convrot.int8_piper import (
    contracts as projection_contracts,
)
from piper_kernels.attention._projected.convrot.int8_piper import (
    dispatch as projection_dispatch,
)
from piper_kernels.attention._projected.convrot.int8_piper import ops as projection_ops
from piper_kernels.attention._projected.convrot.int8_piper.reference import (
    pack_value_storage,
    reconstruct_key_center,
    reference_project_key,
    reference_project_query,
    reference_project_value,
)

_MINMAX, _MEAN = 0, 1
_REQUIRE_PROJ = pytest.mark.skipif(
    not projection_available(), reason="requires fused sparse projection support"
)
_D64_MARK = pytest.mark.skipif(
    not projection_available(64), reason="requires D64 fused sparse projection support"
)

# NVIDIA projects 256 input features with Gluon and 272 with the shared Triton launchers.
_QK_CONTRACT_CASES = [
    pytest.param(64, 64, True, None, 256, marks=_D64_MARK),
    pytest.param(65, 64, False, torch.bfloat16, 256, marks=_D64_MARK),
    pytest.param(64, 64, True, torch.float16, 272, marks=_D64_MARK),
    pytest.param(65, 64, False, torch.float32, 272, marks=_D64_MARK),
    (64, 128, True, None, 256),
    (65, 128, True, torch.bfloat16, 256),
    (64, 128, False, torch.float16, 256),
    (65, 128, False, torch.float32, 256),
    (64, 128, False, None, 272),
    (65, 128, True, torch.float32, 272),
    (64, 128, True, torch.float16, 272),
    (65, 128, False, torch.bfloat16, 272),
]


def _padded_len(rows: int) -> int:
    return ((rows + 63) // 64) * 64


@dataclass(frozen=True, slots=True)
class _ValueOperands:
    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return self.input_qdata, self.input_scale, self.weight_qdata, self.weight_scale


@dataclass(frozen=True, slots=True)
class _QKOperands(_ValueOperands):
    norm_weight: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return (*super().as_tuple(), self.norm_weight, self.cos, self.sin)


def _rand_v(
    *,
    batch: int = 1,
    seq: int = 64,
    width: int = 272,
    heads: int = 2,
    d: int = 128,
    seed: int = 193,
    low: int = -127,
) -> _ValueOperands:
    torch.manual_seed(seed)
    return _ValueOperands(
        torch.randint(low, 128, (batch, seq, width), device="cuda", dtype=torch.int8),
        torch.rand((batch, seq), device="cuda", dtype=torch.float32).mul_(0.01).add_(0.001),
        torch.randint(low, 128, (heads * d, width), device="cuda", dtype=torch.int8),
        torch.rand((heads * d, 1), device="cuda", dtype=torch.float32).mul_(0.01).add_(0.001),
    )


def _rand_qk(
    *,
    batch: int = 1,
    seq: int = 64,
    width: int = 272,
    heads: int = 2,
    d: int = 128,
    seed: int = 191,
    low: int = -127,
) -> _QKOperands:
    base = _rand_v(batch=batch, seq=seq, width=width, heads=heads, d=d, seed=seed, low=low)
    norm = torch.rand((d,), device="cuda", dtype=torch.float32).add_(0.5).bfloat16()
    ang = torch.rand((seq, d * 3 // 4), device="cuda", dtype=torch.float32).mul_(2 * torch.pi)
    return _QKOperands(*base.as_tuple(), norm, ang.cos().contiguous(), ang.sin().contiguous())


def _qk_contract_setup(
    seq: int, d: int, affine: bool, bias_dtype: torch.dtype | None, width: int, seed: int
) -> tuple[_QKOperands, torch.Tensor | None]:
    ops = _rand_qk(seq=seq, width=width, d=d, seed=seed)
    bias = torch.randn(2 * d, device="cuda", dtype=bias_dtype) if bias_dtype is not None else None
    if not affine:
        ops.norm_weight.fill_(1)
    return ops, bias


def _assert_equal_all(left: tuple[torch.Tensor, ...], right: tuple[torch.Tensor, ...]) -> None:
    assert all(torch.equal(a, b) for a, b in zip(left, right, strict=True))


# ---------------------------------------------------------------------------
# Query & Key Projection Contracts, Routing, Padding, Sharding, and Graphs
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize(("seq", "d", "affine", "bias_dtype", "width"), _QK_CONTRACT_CASES)
def test_fused_query_projection_matches_the_fp32_composed_contract(
    width: int, bias_dtype: torch.dtype | None, affine: bool, seq: int, d: int
) -> None:
    ops, bias = _qk_contract_setup(seq, d, affine, bias_dtype, width, seed=191)
    actual_q, actual_sc, actual_sum = projection_dispatch.launch_query_projection_range(
        *ops.as_tuple()[:4],
        ops.norm_weight if affine else None,
        *ops.as_tuple()[5:],
        1e-6,
        d**-0.5,
        _MINMAX,
        head_dim=d,
        bias=bias,
    )
    exp_q, exp_sc, exp_sum = reference_project_query(
        *ops.as_tuple(),
        head_dim=d,
        norm_epsilon=1e-6,
        softmax_scale=d**-0.5,
        routing_mode=_MINMAX,
        bias=bias,
    )
    plen = _padded_len(seq)
    assert (actual_q.shape, actual_q.dtype) == ((1, 2, plen, d), torch.int8)
    assert (actual_sc.shape, actual_sc.dtype) == ((1, 2, plen), torch.float32)
    assert (actual_sum.shape, actual_sum.dtype) == ((1, 2, plen // 64, d), torch.float32)
    assert int((actual_q.to(torch.int16) - exp_q).abs().max()) <= 1
    torch.testing.assert_close(actual_sc, exp_sc, atol=1e-5, rtol=2e-3)
    torch.testing.assert_close(actual_sum, exp_sum, atol=0.125, rtol=0.01)


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize(("seq", "d", "affine", "bias_dtype", "width"), _QK_CONTRACT_CASES)
def test_fused_key_projection_matches_the_tile_centered_contract(
    width: int, bias_dtype: torch.dtype | None, affine: bool, seq: int, d: int
) -> None:
    ops, bias = _qk_contract_setup(seq, d, affine, bias_dtype, width, seed=197)
    ak, asc, ac, acs, amax, amin = projection_ops.project_key_op(
        *ops.as_tuple()[:4],
        projection_ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=_MINMAX, head_dim=d),
        norm_weight=ops.norm_weight if affine else None,
        cos=ops.cos,
        sin=ops.sin,
        bias=bias,
    )
    ek, esc, ec, ecs, emax, emin = reference_project_key(
        *ops.as_tuple(), head_dim=d, norm_epsilon=1e-5, routing_mode=_MINMAX, bias=bias
    )
    plen, tiles = _padded_len(seq), _padded_len(seq) // 64
    assert [t.shape for t in (ak, asc, ac, acs, amax, amin)] == [
        (1, 2, plen, d),
        (1, 2, plen),
        (1, 2, tiles, 2, d),
        (1, 2, tiles, 2),
        (1, 2, tiles, d),
        (1, 2, tiles, d),
    ]
    assert [t.dtype for t in (ak, asc, ac, acs)] == [
        torch.int8,
        torch.float32,
        torch.int8,
        torch.float32,
    ]
    exp_scale = esc[..., None]
    assert int((ak.to(torch.int16) - ek).abs().masked_fill(~(exp_scale > 1e-6), 0).max()) <= 1
    dequant_diff = (ak.float() * asc[..., None] - ek.float() * exp_scale).abs()
    assert torch.all(dequant_diff <= torch.clamp(exp_scale * 1.05, min=1e-5))
    torch.testing.assert_close(asc, esc, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(
        reconstruct_key_center(ac, acs), reconstruct_key_center(ec, ecs), atol=1e-4, rtol=2e-4
    )
    torch.testing.assert_close(amax, emax, atol=0.125, rtol=0.01)
    torch.testing.assert_close(amin, emin, atol=0.125, rtol=0.01)


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize("kind", ["query", "key"])
@pytest.mark.parametrize("seq", [64, 65])
def test_mean_pool_qk_projections_emit_exact_valid_prefix_means(kind: str, seq: int) -> None:
    ops = _rand_qk(seq=seq, seed=191 if kind == "query" else 197)
    if kind == "query":
        aq, asc, actual_mean = projection_dispatch.launch_query_projection_range(
            *ops.as_tuple(), 1e-6, 128**-0.5, _MEAN
        )
        expected = reference_project_query(
            *ops.as_tuple(),
            head_dim=128,
            norm_epsilon=1e-6,
            softmax_scale=128**-0.5,
            routing_mode=_MEAN,
        )[2]
        assert (aq.dtype, asc.dtype) == (torch.int8, torch.float32)
    else:
        ak, asc, ac, acs, actual_mean, aux = projection_ops.project_key_op(
            *ops.as_tuple()[:4],
            projection_ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=_MEAN),
            norm_weight=ops.norm_weight,
            cos=ops.cos,
            sin=ops.sin,
        )
        expected = reference_project_key(
            *ops.as_tuple(), head_dim=128, norm_epsilon=1e-5, routing_mode=_MEAN
        )[4]
        assert [t.dtype for t in (ak, asc, ac, acs)] == [
            torch.int8,
            torch.float32,
            torch.int8,
            torch.float32,
        ]
        assert aux.numel() == 0
    torch.testing.assert_close(actual_mean, expected, atol=0.015625, rtol=0.01)


@pytest.mark.gpu
@_REQUIRE_PROJ
def test_fused_qkv_projections_support_multi_block_batches_and_odd_heads() -> None:
    q_res = projection_dispatch.launch_query_projection_range(
        *_rand_qk(seq=128, width=256, heads=3, seed=191).as_tuple(), 1e-6, 128**-0.5, _MINMAX
    )
    assert [t.shape for t in q_res] == [(1, 3, 128, 128), (1, 3, 128), (1, 3, 2, 128)]

    # S=192 is K64-aligned with a half-M128 tail whose nonexistent rows must not read past RoPE.
    k_ops = _rand_qk(batch=2, seq=192, width=256, heads=3, seed=197)
    k_res = projection_ops.project_key_op(
        *k_ops.as_tuple()[:4],
        projection_ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=_MINMAX),
        norm_weight=k_ops.norm_weight,
        cos=k_ops.cos,
        sin=k_ops.sin,
    )
    assert [t.shape for t in k_res] == [
        (2, 3, 192, 128),
        (2, 3, 192),
        (2, 3, 3, 2, 128),
        (2, 3, 3, 2),
        (2, 3, 3, 128),
        (2, 3, 3, 128),
    ]

    v_res = projection_ops.project_value_op(
        *_rand_v(batch=2, seq=192, width=256, heads=3, seed=193).as_tuple()
    )
    assert [t.shape for t in v_res] == [(2, 3, 3, 128, 64), (2, 3, 192), (2, 3, 3, 128)]
    assert v_res[2].dtype is torch.bfloat16


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize("routing", [_MEAN, _MINMAX])
def test_query_projection_range_uses_local_storage_and_global_rope_positions(routing: int) -> None:
    ops = _rand_qk(seq=193, seed=191)
    start, rows = 64, 65
    actual = projection_dispatch.launch_query_projection_range(
        *ops.as_tuple(), 1e-6, 128**-0.5, routing, chunk_start=start, chunk_rows=rows
    )
    expected = projection_dispatch.launch_query_projection_range(
        ops.input_qdata[:, start : start + rows],
        ops.input_scale[:, start : start + rows],
        ops.weight_qdata,
        ops.weight_scale,
        ops.norm_weight,
        ops.cos[start : start + rows],
        ops.sin[start : start + rows],
        1e-6,
        128**-0.5,
        routing,
    )
    _assert_equal_all(actual, expected)


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize("kind", ["query", "key"])
@pytest.mark.parametrize("routing", [_MEAN, _MINMAX])
@pytest.mark.parametrize("width", [256, 272])
def test_fused_qk_projections_ignore_internal_padding(kind: str, routing: int, width: int) -> None:
    ops = _rand_qk(seq=192, width=width, seed=191 if kind == "query" else 197)
    blens = torch.tensor([64, 17, 51], device="cuda", dtype=torch.int32)
    valid = (torch.arange(192, device="cuda") % 64) < blens.repeat_interleave(64)
    bad_q, bad_s = ops.input_qdata.clone(), ops.input_scale.clone()
    bad_q[:, ~valid], bad_s[:, ~valid] = 127, 100

    if kind == "query":
        tail = (*ops.as_tuple()[2:], 1e-6, 128**-0.5, routing, blens)
        expected = projection_dispatch.launch_query_projection_range(
            ops.input_qdata, ops.input_scale, *tail
        )
        actual = projection_dispatch.launch_query_projection_range(bad_q, bad_s, *tail)
        _assert_equal_all(actual, expected)
    else:
        key_cfg = projection_ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=routing)
        key_kw = {
            "norm_weight": ops.norm_weight,
            "cos": ops.cos,
            "sin": ops.sin,
            "block_lengths": blens,
        }
        expected = projection_ops.project_key_op(
            ops.input_qdata, ops.input_scale, ops.weight_qdata, ops.weight_scale, key_cfg, **key_kw
        )
        actual = projection_ops.project_key_op(
            bad_q, bad_s, ops.weight_qdata, ops.weight_scale, key_cfg, **key_kw
        )
        _assert_equal_all(actual, expected)
        ref_k, ref_sc, *_ = reference_project_key(
            *ops.as_tuple(),
            head_dim=128,
            norm_epsilon=1e-5,
            routing_mode=routing,
            block_lengths=blens,
        )
        assert (
            int(
                (actual[0].short() - ref_k.short())
                .abs()
                .masked_fill(~((ref_sc > 1e-6)[..., None]), 0)
                .max()
            )
            <= 1
        )
        torch.testing.assert_close(actual[1], ref_sc, atol=1e-6, rtol=3e-4)


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize(
    ("routing", "d", "rows", "lengths"),
    [
        (_MINMAX, 64, 31, (64, 17, 51)),
        (_MINMAX, 64, 64, (64, 64, 64)),
        (_MEAN, 64, 77, (64, 17, 51)),
        (_MINMAX, 128, 32, (64, 17, 51)),
        (_MINMAX, 128, 33, (64, 64, 64)),
        (_MINMAX, 128, 77, (64, 17, 51)),
        (_MEAN, 128, 31, (64, 64, 64)),
        (_MEAN, 128, 64, (64, 17, 51)),
        (_MEAN, 128, 128, (64, 17, 51)),
    ],
)
def test_query_window_intersects_block_lengths(
    routing: int, d: int, rows: int, lengths: tuple[int, ...]
) -> None:
    ops = _rand_qk(seq=192, d=d, seed=191)
    start = 64
    actual = projection_dispatch.launch_query_projection_range(
        *ops.as_tuple(),
        1e-6,
        d**-0.5,
        routing,
        torch.tensor(lengths, device="cuda", dtype=torch.int32),
        chunk_start=start,
        chunk_rows=rows,
    )
    eff = list(lengths)
    if rows % 64:
        final_blk = (start + rows) // 64
        eff[final_blk] = min(eff[final_blk], rows % 64)
    expected = projection_dispatch.launch_query_projection_range(
        *ops.as_tuple(),
        1e-6,
        d**-0.5,
        routing,
        torch.tensor(eff, device="cuda", dtype=torch.int32),
        chunk_start=start,
        chunk_rows=_padded_len(rows),
    )
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert (
        torch.count_nonzero(actual[0][:, :, rows:]),
        torch.count_nonzero(actual[1][:, :, rows:]),
    ) == (0, 0)


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize("routing", [_MEAN, _MINMAX])
@pytest.mark.parametrize("seq", [65, 193])
def test_constant_transformed_keys_are_centered_to_fp32_roundoff(routing: int, seq: int) -> None:
    ops = _rand_qk(seq=seq, seed=197)
    ops.input_qdata[:, 1:] = ops.input_qdata[:, :1].clone()
    ops.input_scale[:, 1:] = ops.input_scale[:, :1].clone()
    ops.cos.fill_(1)
    ops.sin.zero_()
    key, scale, _, _, summary, _ = projection_ops.project_key_op(
        *ops.as_tuple()[:4],
        projection_ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=routing),
        norm_weight=ops.norm_weight,
        cos=ops.cos,
        sin=ops.sin,
    )
    bound = 4 * torch.finfo(torch.float32).eps * key.shape[-1] ** 0.5 * summary.abs().max()
    assert (key.float() * scale[..., None]).abs().max() <= bound
    assert (scale > 0).all()
    assert torch.count_nonzero(summary) > 0


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("seq", [65, 192, 1025])
def test_sparse_keys_are_token_shard_invariant_and_cuda_graph_compatible(d: int, seq: int) -> None:
    if not projection_available(d):
        pytest.skip("requires sparse fused projections at this width")
    ops = _rand_qk(batch=2, seq=seq, heads=3, d=d, seed=197)
    bias = torch.randn(3 * d, device="cuda")
    key_cfg = projection_ops.KeyProjectionConfig(
        norm_epsilon=1e-5, routing_mode=_MINMAX, head_dim=d
    )
    sparse = projection_ops.project_key_op(
        *ops.as_tuple()[:4],
        key_cfg,
        norm_weight=ops.norm_weight,
        cos=ops.cos,
        sin=ops.sin,
        bias=bias,
    )
    # Leading K64-aligned token shards must produce identical outputs without global reductions.
    prows = (seq // 64) * 64
    ptiles = prows // 64
    sharded = projection_ops.project_key_op(
        ops.input_qdata[:, :prows].contiguous(),
        ops.input_scale[:, :prows].contiguous(),
        ops.weight_qdata,
        ops.weight_scale,
        key_cfg,
        norm_weight=ops.norm_weight,
        cos=ops.cos[:prows].contiguous(),
        sin=ops.sin[:prows].contiguous(),
        bias=bias,
    )
    assert torch.equal(sharded[0], sparse[0][:, :, :prows])
    assert torch.equal(sharded[1], sparse[1][:, :, :prows])
    assert torch.equal(sharded[2], sparse[2][:, :, :ptiles])
    assert torch.equal(sharded[3], sparse[3][:, :, :ptiles])

    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        replayed = projection_ops.project_key_op(
            *ops.as_tuple()[:4],
            key_cfg,
            norm_weight=ops.norm_weight,
            cos=ops.cos,
            sin=ops.sin,
            bias=bias,
        )
    graph.replay()
    for actual, expected in zip(replayed, sparse, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# Value Projection Contracts, Means, Bounds, opcheck, Compile, and Dense Mode
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize(
    ("seq", "d", "bias_dtype", "width"),
    [
        pytest.param(64, 64, None, 256, marks=_D64_MARK),
        pytest.param(65, 64, torch.bfloat16, 256, marks=_D64_MARK),
        pytest.param(64, 64, torch.float16, 272, marks=_D64_MARK),
        pytest.param(65, 64, torch.float32, 272, marks=_D64_MARK),
        (64, 128, None, 256),
        (65, 128, torch.bfloat16, 256),
        (64, 128, torch.float16, 256),
        (65, 128, torch.float32, 256),
        (64, 128, None, 272),
        (65, 128, None, 272),
        (65, 128, torch.float32, 272),
        (192, 128, None, 272),
    ],
)
def test_fused_value_projection_matches_the_fp32_composed_contract(
    width: int, bias_dtype: torch.dtype | None, seq: int, d: int
) -> None:
    ops = _rand_v(seq=seq, width=width, d=d, seed=193)
    bias = torch.randn(2 * d, device="cuda", dtype=bias_dtype) if bias_dtype is not None else None
    av, asc, amean = projection_ops.project_value_op(*ops.as_tuple(), head_dim=d, bias=bias)
    ev, esc, emean = reference_project_value(
        *ops.as_tuple(), head_dim=d, packed_amd=torch.version.hip is not None, bias=bias
    )
    plen = _padded_len(seq)
    assert [t.shape for t in (av, asc, amean)] == [
        (1, 2, plen // 64, d, 64),
        (1, 2, plen),
        (1, 2, plen // 64, d),
    ]
    assert [t.dtype for t in (av, asc, amean)] == [torch.int8, torch.float32, torch.bfloat16]
    assert int((av.to(torch.int16) - ev).abs().max()) <= 1
    torch.testing.assert_close(asc, esc, atol=2e-4, rtol=2e-5)
    torch.testing.assert_close(amean.float(), emean.float(), atol=2e-4, rtol=1.6e-2)


@pytest.mark.gpu
@_REQUIRE_PROJ
def test_fused_value_tile_means_padding_error_floor_and_constant_scale() -> None:
    ensure_convrot_int8_linear_ops()
    # 1. Tile means respect internal block lengths and zero out packed padding.
    for width in (256, 272):
        ops = _rand_v(seq=128, width=width, seed=193)
        blens = torch.tensor([64, 17], device="cuda", dtype=torch.int32)
        actual = projection_ops.project_value_op(*ops.as_tuple(), blens)
        proj = torch.ops.piper_kernels.convrot_int8_linear_prepared(
            *ops.as_tuple(), None, torch.float32
        ).view(1, 128, 2, 128)
        exp = torch.stack((proj[:, :64].mean(dim=1), proj[:, 64:81].mean(dim=1)), dim=2)
        torch.testing.assert_close(actual[2].float(), exp, atol=2e-4, rtol=1.6e-2)
        valid = (torch.arange(128, device="cuda") % 64) < blens.repeat_interleave(64)
        pad_codes = (~valid)[None, None, :, None].expand(1, 2, 128, 128).to(torch.int8)
        assert not bool(
            actual[0][
                pack_value_storage(pad_codes, packed_amd=torch.version.hip is not None).bool()
            ].any()
        )

    # 2. Value tile mean stays below 5% of tile INT8 error floor.
    err_ops = _rand_v(seq=192, width=256, heads=3, seed=193)
    _, v_sc, v_mean = projection_ops.project_value_op(*err_ops.as_tuple())
    mat = torch.ops.piper_kernels.convrot_int8_linear_prepared(
        *err_ops.as_tuple(), None, torch.bfloat16
    ).view(1, 192, 3, 128)
    exact_mean = mat.float().unflatten(1, (3, 64)).mean(dim=2).permute(0, 2, 1, 3)
    tile_scale = v_sc.unflatten(2, (3, 64)).amax(dim=-1) / 255.0
    assert bool(((v_mean.float() - exact_mean).abs() <= tile_scale[..., None] * 0.05).all())

    # 3. Large constant bias bounds tile scale cleanly for both signs and widths.
    for width in (256, 272):
        for const in (2.0**100, -(2.0**100)):
            val, sc_mul, mean = projection_ops.project_value_op(
                torch.zeros((1, 128, width), device="cuda", dtype=torch.int8),
                torch.ones((1, 128), device="cuda", dtype=torch.float32),
                torch.zeros((256, width), device="cuda", dtype=torch.int8),
                torch.ones((256, 1), device="cuda", dtype=torch.float32),
                bias=torch.full((256,), const, device="cuda", dtype=torch.bfloat16),
            )
            assert not bool(val.any())
            torch.testing.assert_close(mean, torch.full_like(mean, const), atol=0, rtol=0)
            assert bool((sc_mul >= abs(const) * (2.0**-80) * 255.0).all())


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize("d", [pytest.param(64, marks=_D64_MARK), 128])
@pytest.mark.parametrize("width", [256, 272])
@pytest.mark.parametrize(
    ("with_norm", "with_rope", "emit_summaries"),
    [
        (False, True, True),
        (True, False, True),
        (False, False, True),
        (False, False, False),
    ],
)
def test_fused_qk_projections_support_optional_norm_and_rope(
    d: int, width: int, with_norm: bool, with_rope: bool, emit_summaries: bool
) -> None:
    seq = 65
    ops = _rand_qk(seq=seq, width=width, d=d, seed=211 + d + width)
    bias = torch.randn(2 * d, device="cuda", dtype=torch.bfloat16)
    norm_w = ops.norm_weight if with_norm else None
    norm_eps = 1e-5 if with_norm else None
    cos = ops.cos if with_rope else None
    sin = ops.sin if with_rope else None
    routing = _MEAN if emit_summaries and not with_norm else _MINMAX

    aq, aq_sc, aq_sum = projection_dispatch.launch_query_projection_range(
        *ops.as_tuple()[:4],
        norm_w,
        cos,
        sin,
        norm_eps,
        d**-0.5,
        routing,
        head_dim=d,
        bias=bias,
        emit_summaries=emit_summaries,
    )
    eq, eq_sc, eq_sum = reference_project_query(
        *ops.as_tuple()[:4],
        norm_w,
        cos,
        sin,
        head_dim=d,
        norm_epsilon=norm_eps,
        softmax_scale=d**-0.5,
        routing_mode=routing,
        bias=bias,
        emit_summaries=emit_summaries,
    )
    assert int((aq.to(torch.int16) - eq).abs().max()) <= 1
    torch.testing.assert_close(aq_sc, eq_sc, atol=1e-5, rtol=2e-3)
    if emit_summaries:
        torch.testing.assert_close(aq_sum, eq_sum, atol=0.125, rtol=0.01)
    else:
        assert aq_sum.numel() == 0

    ak, ak_sc, ac, acs, amax, amin = projection_ops.project_key_op(
        *ops.as_tuple()[:4],
        projection_ops.KeyProjectionConfig(
            norm_epsilon=norm_eps,
            routing_mode=routing,
            head_dim=d,
            emit_summaries=emit_summaries,
        ),
        norm_weight=norm_w,
        cos=cos,
        sin=sin,
        bias=bias,
    )
    ek, ek_sc, ec, ecs, emax, emin = reference_project_key(
        *ops.as_tuple()[:4],
        norm_w,
        cos,
        sin,
        head_dim=d,
        norm_epsilon=norm_eps,
        routing_mode=routing,
        bias=bias,
        emit_summaries=emit_summaries,
    )
    exp_scale = ek_sc[..., None]
    assert int((ak.to(torch.int16) - ek).abs().masked_fill(~(exp_scale > 1e-6), 0).max()) <= 1
    torch.testing.assert_close(ak_sc, ek_sc, atol=1e-5, rtol=2e-4)
    torch.testing.assert_close(
        reconstruct_key_center(ac, acs), reconstruct_key_center(ec, ecs), atol=1e-4, rtol=2e-4
    )
    if emit_summaries:
        torch.testing.assert_close(amax, emax, atol=0.125, rtol=0.01)
        if routing == _MINMAX:
            torch.testing.assert_close(amin, emin, atol=0.125, rtol=0.01)
        else:
            assert amin.numel() == 0
    else:
        assert (amax.numel(), amin.numel()) == (0, 0)


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize("with_bias", [False, True])
def test_kv_projection_custom_ops_pass_opcheck(with_bias: bool) -> None:
    k_ops, v_ops = _rand_qk(seed=197), _rand_v(seed=193)
    bias = torch.randn(256, device="cuda") if with_bias else None
    for routing in (_MINMAX, _MEAN):
        res = torch.library.opcheck(
            projection_ops.project_key_op,
            (
                *k_ops.as_tuple()[:4],
                projection_ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=routing),
            ),
            kwargs={
                "norm_weight": k_ops.norm_weight,
                "cos": k_ops.cos,
                "sin": k_ops.sin,
                "bias": bias,
            },
        )
        assert set(res.values()) == {"SUCCESS"}
    res_no_transform = torch.library.opcheck(
        projection_ops.project_key_op,
        (
            *k_ops.as_tuple()[:4],
            projection_ops.KeyProjectionConfig(
                norm_epsilon=None, routing_mode=_MINMAX, head_dim=128
            ),
        ),
        kwargs={"bias": bias},
    )
    assert set(res_no_transform.values()) == {"SUCCESS"}
    for v_args in (
        v_ops.as_tuple(),
        (*v_ops.as_tuple(), torch.tensor([64], device="cuda", dtype=torch.int32)),
    ):
        res = torch.library.opcheck(projection_ops.project_value_op, v_args, kwargs={"bias": bias})
        assert set(res.values()) == {"SUCCESS"}


@pytest.mark.gpu
@_REQUIRE_PROJ
def test_kv_projections_run_under_fullgraph_compile() -> None:
    # Avoid seq == head_dim (128) on the first call so Dynamo does not unify seq and
    # norm_weight.shape[0] into one SymInt and specialize seq == 128 in resolve_head_dim.
    k_ops_1, k_ops_2 = _rand_qk(seq=192, seed=197), _rand_qk(seq=320, seed=211)
    v_ops_1, v_ops_2 = _rand_v(seq=192, seed=193), _rand_v(seq=320, seed=223)

    def _run_key(
        *args: torch.Tensor, config: projection_ops.KeyProjectionConfig
    ) -> tuple[torch.Tensor, ...]:
        return projection_ops.project_key_op(
            *args[:4],
            config,
            norm_weight=args[4],
            cos=args[5],
            sin=args[6],
        )

    def _run_value(*args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return projection_ops.project_value_op(*args)

    cfg_minmax_1 = projection_ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=_MINMAX)
    cfg_minmax_2 = projection_ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=_MINMAX)
    cfg_mean = projection_ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=_MEAN)

    torch.compiler.reset()
    try:
        k_counter = torch._dynamo.testing.CompileCounterWithBackend("inductor")
        compiled_key = torch.compile(_run_key, backend=k_counter, fullgraph=True, dynamic=True)
        _assert_equal_all(
            compiled_key(*k_ops_1.as_tuple(), config=cfg_minmax_1),
            _run_key(*k_ops_1.as_tuple(), config=cfg_minmax_1),
        )
        assert k_counter.frame_count == 1
        # Distinct equal-value KeyProjectionConfig reuses the compiled graph across lengths.
        _assert_equal_all(
            compiled_key(*k_ops_2.as_tuple(), config=cfg_minmax_2),
            _run_key(*k_ops_2.as_tuple(), config=cfg_minmax_2),
        )
        assert k_counter.frame_count == 1
        # Changing a field on KeyProjectionConfig guards and recompiles cleanly.
        _assert_equal_all(
            compiled_key(*k_ops_1.as_tuple(), config=cfg_mean),
            _run_key(*k_ops_1.as_tuple(), config=cfg_mean),
        )
        assert k_counter.frame_count == 2

        v_counter = torch._dynamo.testing.CompileCounterWithBackend("inductor")
        compiled_value = torch.compile(_run_value, backend=v_counter, fullgraph=True, dynamic=True)
        _assert_equal_all(
            compiled_value(*v_ops_1.as_tuple()),
            _run_value(*v_ops_1.as_tuple()),
        )
        _assert_equal_all(
            compiled_value(*v_ops_2.as_tuple()),
            _run_value(*v_ops_2.as_tuple()),
        )
        assert v_counter.frame_count == 1
    finally:
        torch.compiler.reset()


def test_kv_projection_fake_kernels_propagate_shapes() -> None:
    def _me(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, device="meta", dtype=dtype)

    k_res = projection_ops.project_key_op(
        _me((2, 128, 272), torch.int8),
        _me((2, 128), torch.float32),
        _me((384, 272), torch.int8),
        _me((384, 1), torch.float32),
        projection_ops.KeyProjectionConfig(norm_epsilon=1e-5, routing_mode=_MINMAX),
        norm_weight=_me((128,), torch.bfloat16),
        cos=_me((128, 96), torch.float32),
        sin=_me((128, 96), torch.float32),
    )
    assert [t.shape for t in k_res] == [
        (2, 3, 128, 128),
        (2, 3, 128),
        (2, 3, 2, 2, 128),
        (2, 3, 2, 2),
        (2, 3, 2, 128),
        (2, 3, 2, 128),
    ]
    assert (k_res[0].dtype, k_res[1].dtype, k_res[4].dtype) == (
        torch.int8,
        torch.float32,
        torch.float32,
    )

    for d in (64, 128):
        v_res = projection_ops.project_value_op(
            _me((2, 128, 272), torch.int8),
            _me((2, 128), torch.float32),
            _me((3 * d, 272), torch.int8),
            _me((3 * d, 1), torch.float32),
            head_dim=d,
        )
        assert [t.shape for t in v_res] == [(2, 3, 2, d, 64), (2, 3, 128), (2, 3, 2, d)]
        assert [t.dtype for t in v_res] == [torch.int8, torch.float32, torch.bfloat16]


def test_value_projection_fake_kernel_validates_inputs() -> None:
    def _me(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(shape, device="meta", dtype=dtype)

    x = _me((2, 128, 256), torch.int8)
    xs = _me((2, 128), torch.float32)
    w = _me((256, 256), torch.int8)
    ws = _me((256, 1), torch.float32)

    with pytest.raises(ValueError, match="head_dim=64 or 128"):
        projection_ops.project_value_op(
            x, xs, _me((192, 256), torch.int8), _me((192, 1), torch.float32), head_dim=96
        )
    with pytest.raises(ValueError, match="input scale"):
        projection_ops.project_value_op(x, _me((2, 64), torch.float32), w, ws, head_dim=128)
    with pytest.raises(ValueError, match="weight scale"):
        projection_ops.project_value_op(x, xs, w, _me((256,), torch.float32), head_dim=128)
    with pytest.raises(ValueError, match="bias"):
        projection_ops.project_value_op(
            x, xs, w, ws, head_dim=128, bias=_me((128,), torch.bfloat16)
        )
    with pytest.raises(ValueError, match="block lengths"):
        projection_ops.project_value_op(
            x, xs, w, ws, block_lengths=_me((3,), torch.int32), head_dim=128
        )
    with pytest.raises(ValueError, match="weight must map"):
        projection_ops.project_value_op(x, xs, _me((256, 128), torch.int8), ws, head_dim=128)


@pytest.mark.gpu
@_REQUIRE_PROJ
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("seq", [1, 17, 63, 128, 193])
def test_dense_no_summary_projections_match_sparse_and_handle_empty_batch(d: int, seq: int) -> None:
    """Verify dense ``emit_summaries=False`` Q/K/V parity, short sequences, and ``B=0``."""
    if not projection_available(d):
        pytest.skip("requires fused sparse projection support at this head_dim")
    heads, width = 4, 256
    ops = _rand_qk(batch=2, seq=seq, width=width, heads=heads, d=d, seed=937 + d + seq, low=-128)
    bias = torch.randn(heads * d, dtype=torch.bfloat16, device="cuda")
    qdata, scale, w, ws, norm, cos, sin = ops.as_tuple()

    def _run_qk(emit: bool) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        q_out = projection_dispatch.launch_query_projection_range(
            *ops.as_tuple(), 1e-5, d**-0.5, 0, head_dim=d, bias=bias, emit_summaries=emit
        )
        k_out = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
            *ops.as_tuple()[:4],
            projection_ops.KeyProjectionConfig(
                norm_epsilon=1e-5, routing_mode=0, head_dim=d, emit_summaries=emit
            ),
            norm_weight=ops.norm_weight,
            cos=ops.cos,
            sin=ops.sin,
            bias=bias,
        )
        return q_out, k_out

    q_dense, k_dense = _run_qk(False)
    v_dense = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
        qdata, scale, w, ws, None, d, bias
    )
    assert (q_dense[2].shape, k_dense[4].shape, k_dense[5].shape) == ((0,), (0,), (0,))
    assert all(
        torch.isfinite(t.float()).all()
        for t in (q_dense[1], k_dense[1], k_dense[3], v_dense[1], v_dense[2])
    )
    assert torch.count_nonzero(q_dense[1][:, :, seq:]) == 0

    if seq >= 64:
        q_sparse, k_sparse = _run_qk(True)
        assert int((q_dense[0].to(torch.int16) - q_sparse[0].to(torch.int16)).abs().max()) <= 1
        torch.testing.assert_close(q_dense[1], q_sparse[1], rtol=1e-6, atol=1e-8)
        for idx in (0, 2):
            assert (
                int((k_dense[idx].to(torch.int16) - k_sparse[idx].to(torch.int16)).abs().max()) <= 1
            )
        for idx in (1, 3):
            torch.testing.assert_close(k_dense[idx], k_sparse[idx], rtol=1e-6, atol=1e-8)

    if seq == 17:
        eq = torch.empty((0, seq, width), device="cuda", dtype=torch.int8)
        es = torch.empty((0, seq), device="cuda", dtype=torch.float32)
        k0 = torch.ops.piper_kernels.convrot_int8_piper_project_key.default(
            eq,
            es,
            w,
            ws,
            projection_ops.KeyProjectionConfig(
                norm_epsilon=1e-5, routing_mode=0, head_dim=d, emit_summaries=False
            ),
            norm_weight=norm,
            cos=cos,
            sin=sin,
            bias=bias,
        )
        v0 = torch.ops.piper_kernels.convrot_int8_piper_project_value.default(
            eq, es, w, ws, None, d, bias
        )
        w_o = torch.randint(-128, 128, (width, heads * d), device="cuda", dtype=torch.int8)
        w_os = torch.rand((width, 1), device="cuda") * 0.01 + 0.001
        out_cfg = projection_ops.AttentionOutputConfig(
            softmax_scale=d**-0.5,
            group_size=64,
            query_norm_epsilon=1e-5,
            output_dtype=torch.bfloat16,
            is_dense=True,
        )
        shared = (
            eq,
            es,
            w,
            ws,
            *k0[:4],
            *v0,
            w_o,
            w_os,
            out_cfg,
            projection_contracts.DENSE_RATIO_PROFILE,
            seq,
        )
        shared_kw = {"query_norm_weight": norm, "cos": cos, "sin": sin}
        out0 = projection_ops.projected_query_attention_output_op(*shared, **shared_kw)
        assert (out0.shape, out0.dtype) == ((0, seq, width), torch.bfloat16)
        base0 = torch.empty((0, seq, width), device="cuda", dtype=torch.bfloat16)
        projection_ops.projected_query_attention_residual_add_op(
            base0,
            torch.ones((1, width), device="cuda", dtype=torch.bfloat16),
            torch.zeros((0,), device="cuda", dtype=torch.int64),
            *shared,
            **shared_kw,
        )
        assert base0.shape == (0, seq, width)
