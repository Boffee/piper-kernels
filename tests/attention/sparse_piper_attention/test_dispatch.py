"""Public sparse Piper Attention contract tests."""

import copy
import pickle

import pytest
import torch
from _accelerators import sparse_piper_native_available
from _compile_capture import TargetCapturePass

import piper_kernels
from piper_kernels.attention import SparsePiperConfig, sparse_piper_attention
from piper_kernels.attention._piper.reference import reference_sparse_piper_attention


def _inputs(
    device: str = "cpu",
    sequence_length: int = 3 * 64,
    head_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(52)
    shape = (1, sequence_length, 2, head_dim)
    query = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
    key = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
    value = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
    return query, key, value


def test_public_api_exports_sparse_attention_backend() -> None:
    assert piper_kernels.attention.SparsePiperConfig is SparsePiperConfig
    assert piper_kernels.attention.sparse_piper_attention is sparse_piper_attention
    assert not hasattr(piper_kernels.attention, "SparsePiperAttention")
    assert not hasattr(piper_kernels, "SparsePiperConfig")
    assert not hasattr(piper_kernels, "sparse_piper_attention")
    assert not issubclass(SparsePiperConfig, torch.nn.Module)


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("ratio", [0.5, 1.0])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_attention_preserves_dtype_and_accuracy(head_dim, ratio, dtype):
    if not sparse_piper_native_available(head_dim):
        pytest.skip("requires a native sparse-attention backend")
    operands = tuple(tensor.to(dtype) for tensor in _inputs("cuda", 193, head_dim))
    config = SparsePiperConfig((ratio, ratio))
    actual = sparse_piper_attention(*operands, config, sparse_key_blocks=3)
    assert actual.dtype is dtype
    assert actual.shape == operands[0].shape
    assert torch.isfinite(actual).all()
    expected = reference_sparse_piper_attention(
        *(tensor.cpu() for tensor in operands),
        head_keep_ratios=(ratio, ratio),
        sparse_key_blocks=3,
    )
    relative_error = (actual.cpu().float() - expected.float()).norm() / expected.float().norm()
    assert relative_error < 0.03

    # An intermediate store in a narrower dtype (BF16 for FP16; FP16 or BF16
    # for FP32) rounds this value to 1, while 2^-12 stays well above RDNA4's
    # two-term BF16 value_mean WMMA rounding (~1.5e-5) and INT8 V residual step.
    increment = 2**-10 if dtype is torch.float16 else 2**-12
    constant = torch.full_like(operands[2], 1 + increment)
    zeros = torch.zeros_like(operands[0])
    actual = sparse_piper_attention(zeros, zeros, constant, config, sparse_key_blocks=3)
    tolerance = 2e-5 if dtype is torch.float32 else 0
    torch.testing.assert_close(actual, constant, atol=tolerance, rtol=0)


def test_sparse_attention_rejects_mixed_activation_dtypes():
    query, key, value = _inputs()
    with pytest.raises(ValueError, match="share float16, bfloat16, or float32"):
        sparse_piper_attention(
            query.half(), key, value, SparsePiperConfig((1.0, 1.0)), sparse_key_blocks=3
        )


def test_config_is_immutable_copyable_value_object() -> None:
    config = SparsePiperConfig((0.75, 0.25, 1.0, 0.5))
    same = SparsePiperConfig([0.75, 0.25, 1.0, 0.5], routing="minmax")
    different_routing = SparsePiperConfig((0.75, 0.25, 1.0, 0.5), routing="mean")
    scalar = SparsePiperConfig(0.5)
    vector_one = SparsePiperConfig((0.5,))

    assert not isinstance(config, torch.nn.Module)
    assert config.head_keep_ratios == (0.75, 0.25, 1.0, 0.5)
    assert config._ratio_profile.units == (750_000, 250_000, 1_000_000, 500_000)
    assert config.routing == "minmax"
    assert config == same
    assert hash(config) == hash(same)
    assert config != different_routing
    assert scalar != vector_one
    assert "SparsePiperConfig" in repr(config)
    assert "0.5" in repr(scalar)
    assert copy.copy(config) == config
    assert copy.deepcopy(config) == config
    assert pickle.loads(pickle.dumps(config)) == config

    class Holder(torch.nn.Module):
        def __init__(self, cfg: SparsePiperConfig) -> None:
            super().__init__()
            self.sparse = cfg

    copied_holder = copy.deepcopy(Holder(config))
    assert copied_holder.sparse == config

    with pytest.raises(AttributeError):
        config.routing = "mean"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        config.head_keep_ratios = (1.0,)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        config._routing = "mean"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        config.unknown = 1  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        del config.routing  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del config._routing  # type: ignore[misc]


def test_routing_policy_is_validated_at_construction() -> None:
    with pytest.raises(ValueError, match="'mean' or 'minmax'"):
        SparsePiperConfig((1.0,), routing="unknown")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_config",
    [0.5, (0.5, 1.0), torch.empty((2,), device="meta", dtype=torch.float32)],
)
def test_sparse_attention_requires_sparse_piper_config(bad_config: object) -> None:
    q = torch.empty((1, 128, 2, 64), device="meta", dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="SparsePiperConfig"):
        sparse_piper_attention(q, q, q, bad_config, sparse_key_blocks=2)  # type: ignore[arg-type]


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(),
    reason="requires a native sparse-attention backend",
)
@pytest.mark.parametrize("routing", ["mean", "minmax"])
def test_dense_suffix_is_included_for_prefix_and_suffix_queries(routing: str) -> None:
    shape = (1, 3 * 64, 2, 128)
    query = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    key = torch.zeros_like(query)
    value = torch.empty_like(query)
    value[:, :64] = 1
    value[:, 64:128] = 2
    value[:, 128:] = 10
    config = SparsePiperConfig((0.5, 1.0), routing=routing)

    with torch.no_grad():
        output = sparse_piper_attention(query, key, value, config, sparse_key_blocks=2)

    expected_by_head = torch.tensor([5.5, 13 / 3], dtype=torch.bfloat16, device="cuda")
    assert output.shape == query.shape
    torch.testing.assert_close(
        output, expected_by_head[None, None, :, None].expand_as(output), atol=0.04, rtol=0
    )


@pytest.mark.gpu
@pytest.mark.parametrize("sparse_query_blocks", [0, 2, 3])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_dense_query_suffix_bypasses_sparse_routes(
    head_dim: int,
    sparse_query_blocks: int,
) -> None:
    if not sparse_piper_native_available(head_dim):
        pytest.skip("requires a native sparse-attention backend")
    shape = (1, 3 * 64, 1, head_dim)
    query = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    key = torch.zeros_like(query)
    value = torch.empty_like(query)
    value[:, :64] = 1
    value[:, 64:128] = 3
    value[:, 128:] = 10
    config = SparsePiperConfig((0.5,))

    with torch.no_grad():
        output = sparse_piper_attention(
            query,
            key,
            value,
            config,
            sparse_key_blocks=2,
            sparse_query_blocks=sparse_query_blocks,
        )

    expected = torch.full_like(output, (1 + 3 + 10) / 3)
    expected[:, : sparse_query_blocks * 64] = 5.5
    torch.testing.assert_close(output, expected, atol=0.015625, rtol=0)


@pytest.mark.parametrize("sparse_query_blocks", [-1, 4, True, 1.5])
def test_sparse_query_block_boundary_is_validated(sparse_query_blocks: object) -> None:
    query, key, value = _inputs()
    config = SparsePiperConfig((0.5, 1.0))

    with pytest.raises((TypeError, ValueError), match="sparse_query_blocks"):
        sparse_piper_attention(
            query,
            key,
            value,
            config,
            sparse_key_blocks=2,
            sparse_query_blocks=sparse_query_blocks,  # type: ignore[arg-type]
        )


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(),
    reason="requires a native sparse-attention backend",
)
def test_backend_accepts_sparse_prefix_length_changes_without_derived_state() -> None:
    query, key, value = _inputs("cuda")
    config = SparsePiperConfig((0.5, 0.5))

    with torch.no_grad():
        one_block = sparse_piper_attention(query, key, value, config, sparse_key_blocks=1)
        two_blocks = sparse_piper_attention(query, key, value, config, sparse_key_blocks=2)

    assert one_block.shape == two_blocks.shape == query.shape


@pytest.mark.gpu
@pytest.mark.parametrize("sequence_length", [64, 65, 127, 128, 129, 181, 191, 192, 193])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_public_contract_accepts_ragged_logical_lengths(
    sequence_length: int, head_dim: int
) -> None:
    if not sparse_piper_native_available(head_dim):
        pytest.skip("requires a native sparse-attention backend")
    query, key, value = _inputs("cuda", sequence_length=sequence_length, head_dim=head_dim)
    config = SparsePiperConfig((0.5, 1.0))

    with torch.no_grad():
        output = sparse_piper_attention(
            query,
            key,
            value,
            config,
            sparse_key_blocks=sequence_length // 64,
        )

    assert output.shape == query.shape
    assert output.is_contiguous()
    assert torch.isfinite(output).all()


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(),
    reason="requires a native sparse-attention backend",
)
def test_partial_dense_suffix_attends_only_valid_rows() -> None:
    sequence_length = 65
    shape = (1, sequence_length, 2, 128)
    query = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    key = torch.zeros_like(query)
    value = torch.ones_like(query)
    value[:, -1] = 10
    config = SparsePiperConfig((1.0, 1.0))

    with torch.no_grad():
        output = sparse_piper_attention(query, key, value, config, sparse_key_blocks=1)

    expected = torch.full_like(output, (64 + 10) / sequence_length)
    torch.testing.assert_close(output, expected, atol=0.015625, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("routing", ["mean", "minmax"])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_internal_block_lengths_make_padded_values_unobservable(
    routing: str,
    head_dim: int,
) -> None:
    if not sparse_piper_native_available(head_dim):
        pytest.skip("requires a native sparse-attention backend")
    query, key, value = _inputs(device="cuda", head_dim=head_dim)
    block_lengths = torch.tensor([64, 17, 51], device="cuda", dtype=torch.int32)
    valid_rows = torch.arange(query.shape[1], device="cuda") % 64
    valid_rows = valid_rows < block_lengths.repeat_interleave(64)
    corrupted = [tensor.clone() for tensor in (query, key, value)]
    for tensor in corrupted:
        tensor[:, ~valid_rows] = torch.randn_like(tensor[:, ~valid_rows]).mul_(100)
    config = SparsePiperConfig((0.5, 1.0), routing=routing)

    with torch.no_grad():
        expected = sparse_piper_attention(
            query,
            key,
            value,
            config,
            sparse_key_blocks=2,
            block_lengths=block_lengths,
        )
        actual = sparse_piper_attention(
            *corrupted,
            config,
            sparse_key_blocks=2,
            block_lengths=block_lengths,
        )

    assert actual.shape == query.shape
    torch.testing.assert_close(actual[:, valid_rows], expected[:, valid_rows], atol=0, rtol=0)


@pytest.mark.parametrize(
    "block_lengths",
    [
        torch.tensor([64, 64], dtype=torch.int32),
        torch.tensor([64, 64, 64], dtype=torch.int64),
    ],
)
def test_internal_block_lengths_reject_invalid_metadata(block_lengths: torch.Tensor) -> None:
    query, key, value = _inputs()
    config = SparsePiperConfig((0.5, 1.0))

    with pytest.raises(ValueError, match="block lengths"):
        sparse_piper_attention(
            query,
            key,
            value,
            config,
            sparse_key_blocks=2,
            block_lengths=block_lengths,
        )


def test_contract_rejects_sparse_prefix_larger_than_the_sequence() -> None:
    query, key, value = _inputs()
    config = SparsePiperConfig((0.5, 0.5))

    with pytest.raises(ValueError, match="sparse_key_blocks"):
        sparse_piper_attention(query, key, value, config, sparse_key_blocks=4)


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(),
    reason="requires a native sparse-attention backend",
)
def test_native_path_returns_contiguous_bshd_for_noncontiguous_inputs() -> None:
    query_ref, key_ref, value_ref = _inputs("cuda", sequence_length=193)
    query, key, value = (
        tensor.transpose(1, 2).contiguous().transpose(1, 2)
        for tensor in (query_ref, key_ref, value_ref)
    )
    config = SparsePiperConfig((0.5, 1.0))

    with torch.no_grad():
        output = sparse_piper_attention(query, key, value, config, sparse_key_blocks=3)
        expected = sparse_piper_attention(
            query_ref, key_ref, value_ref, config, sparse_key_blocks=3
        )

    assert not query.is_contiguous()
    assert output.is_contiguous()
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("sequence_length", [192, 193])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_native_custom_op_passes_opcheck(sequence_length: int, head_dim: int) -> None:
    if not sparse_piper_native_available(head_dim):
        pytest.skip("requires a native sparse-attention backend")
    query, key, value = _inputs("cuda", sequence_length, head_dim)
    config = SparsePiperConfig((0.5, 1.0))
    result = torch.library.opcheck(
        torch.ops.piper_kernels.sparse_piper_attention.default,
        (
            query,
            key,
            value,
            config._ratio_profile,
            sequence_length // 64,
            head_dim**-0.5,
            config._routing_mode,
        ),
    )

    assert set(result.values()) == {"SUCCESS"}


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("sparse_key_blocks", "ratios"),
    [(1, (1.0, 1.0)), (2, (0.5, 1.0)), (3, (1 / 3, 2 / 3))],
)
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_native_matches_the_portable_quantized_reference(
    head_dim: int,
    sparse_key_blocks: int,
    ratios: tuple[float, float],
) -> None:
    if not sparse_piper_native_available(head_dim):
        pytest.skip("requires a native sparse-attention backend")
    query, key, value = _inputs(head_dim=head_dim)
    config = SparsePiperConfig(ratios)

    with torch.no_grad():
        reference = reference_sparse_piper_attention(
            query,
            key,
            value,
            head_keep_ratios=ratios,
            sparse_key_blocks=sparse_key_blocks,
        )
        actual = sparse_piper_attention(
            query.cuda(),
            key.cuda(),
            value.cuda(),
            config,
            sparse_key_blocks=sparse_key_blocks,
        )

    assert actual.shape == query.shape
    assert actual.is_contiguous()
    assert torch.isfinite(actual).all()
    relative_l2 = (actual.cpu().float() - reference.float()).norm() / reference.float().norm()
    assert relative_l2 < 0.015


@pytest.mark.gpu
@pytest.mark.parametrize("sequence_length", [64, 65, 127, 128, 129, 181, 191, 192, 193])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_native_ragged_lengths_match_the_portable_reference(
    sequence_length: int, head_dim: int
) -> None:
    if not sparse_piper_native_available(head_dim):
        pytest.skip("requires a native sparse-attention backend")
    query, key, value = _inputs(sequence_length=sequence_length, head_dim=head_dim)
    config = SparsePiperConfig((0.5, 1.0))
    sparse_key_blocks = sequence_length // 64

    with torch.no_grad():
        expected = reference_sparse_piper_attention(
            query,
            key,
            value,
            head_keep_ratios=(0.5, 1.0),
            sparse_key_blocks=sparse_key_blocks,
        )
        actual = sparse_piper_attention(
            query.cuda(),
            key.cuda(),
            value.cuda(),
            config,
            sparse_key_blocks=sparse_key_blocks,
        ).cpu()

    relative_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert actual.shape == query.shape
    assert actual.is_contiguous()
    assert torch.isfinite(actual).all()
    assert relative_l2 < 0.015


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("routing", ["mean", "minmax"])
def test_operator_is_opaque_to_a_full_compile_graph(head_dim: int, routing: str) -> None:
    if not sparse_piper_native_available(head_dim):
        pytest.skip("requires a native sparse-attention backend")
    config = SparsePiperConfig((0.5, 1.0), routing=routing)

    def run(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return sparse_piper_attention(query, key, value, config, sparse_key_blocks=3)

    compiled = torch.compile(run, fullgraph=True, dynamic=True)
    with torch.no_grad():
        for sequence_length in (193, 256):
            query, key, value = _inputs("cuda", sequence_length=sequence_length, head_dim=head_dim)
            expected = run(query, key, value)
            actual = compiled(query, key, value)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(),
    reason="requires a native sparse-attention backend",
)
@pytest.mark.parametrize("forced", [False, True])
def test_compiled_attention_reuses_ratio_profiles(forced: bool) -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sparse = SparsePiperConfig((0.5, 0.5))

        def forward(self, query, key, value, **force_blocks):
            return sparse_piper_attention(
                query,
                key,
                value,
                self.sparse,
                sparse_key_blocks=3,
                scale=128**-0.5,
                **force_blocks,
            )

    model = Model()
    operands = _inputs("cuda")
    force_blocks = (
        {
            "force_block_indices": torch.full((3, 1), 2, device="cuda", dtype=torch.int32),
            "force_block_counts": torch.ones(3, device="cuda", dtype=torch.int32),
        }
        if forced
        else {}
    )
    captures = []

    def capture(graph, _inputs):
        captures.append(graph)
        return graph.forward

    torch._dynamo.reset()
    compiled = torch.compile(model, backend=capture, fullgraph=True, dynamic=True)
    ratios = [index / 16 for index in range(1, 13)] + [1.0, 0.0625, 0.5]
    with torch.no_grad():
        for ratio in ratios:
            model.sparse = SparsePiperConfig((ratio, 1.0))
            torch.testing.assert_close(
                compiled(*operands, **force_blocks),
                model(*operands, **force_blocks),
                atol=0,
                rtol=0,
            )
    assert len(captures) == 1

    # Passing distinct SparsePiperConfig instances directly as function args also compiles once.
    arg_captures = []

    def capture_arg(graph, _inputs):
        arg_captures.append(graph)
        return graph.forward

    torch._dynamo.reset()
    compiled_fn = torch.compile(
        sparse_piper_attention, backend=capture_arg, fullgraph=True, dynamic=True
    )
    with torch.no_grad():
        for ratio in ratios:
            cfg = SparsePiperConfig((ratio, 1.0))
            torch.testing.assert_close(
                compiled_fn(*operands, cfg, sparse_key_blocks=3, scale=128**-0.5, **force_blocks),
                sparse_piper_attention(
                    *operands, cfg, sparse_key_blocks=3, scale=128**-0.5, **force_blocks
                ),
                atol=0,
                rtol=0,
            )
    assert len(arg_captures) == 1


@pytest.mark.gpu
@pytest.mark.skipif(
    not sparse_piper_native_available(),
    reason="requires a native sparse-attention backend",
)
@pytest.mark.parametrize("forced", [False, True])
def test_automatic_cuda_graphs_do_not_replay_an_earlier_ratio_profile(forced: bool) -> None:
    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sparse = SparsePiperConfig((0.125, 0.25))

        def forward(self, query, key, value, **force_blocks):
            return sparse_piper_attention(
                query,
                key,
                value,
                self.sparse,
                sparse_key_blocks=12,
                scale=128**-0.5,
                **force_blocks,
            )

    model = Model().eval()
    operands = _inputs("cuda", sequence_length=1024)
    force_blocks = (
        {
            "force_block_indices": torch.full((16, 1), 11, device="cuda", dtype=torch.int32),
            "force_block_counts": torch.ones(16, device="cuda", dtype=torch.int32),
        }
        if forced
        else {}
    )
    capture = TargetCapturePass()
    compiled = torch.compile(
        model,
        fullgraph=True,
        options={"triton.cudagraphs": True, "post_grad_custom_pre_pass": capture},
    )
    # Warm up and capture before changing profiles, then revisit the original.
    profiles = [(0.125, 0.25)] * 4 + [(0.75, 0.875)] * 3 + [(0.125, 0.25)] * 2
    with torch.no_grad():
        for profile in profiles:
            model.sparse = SparsePiperConfig(profile)
            torch.compiler.cudagraph_mark_step_begin()
            actual = compiled(*operands, **force_blocks).clone()
            torch.testing.assert_close(actual, model(*operands, **force_blocks), rtol=0, atol=0)
    assert capture.calls == 1


@pytest.mark.gpu
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("constant_value", [2.0**100, -(2.0**100)])
def test_native_restores_large_constant_value(head_dim: int, constant_value: float) -> None:
    if not sparse_piper_native_available(head_dim):
        pytest.skip("requires a native sparse-attention backend")
    query = torch.zeros((1, 128, 1, head_dim), dtype=torch.bfloat16, device="cuda")
    key = torch.zeros_like(query)
    value = torch.full_like(query, constant_value)
    actual = sparse_piper_attention(
        query, key, value, SparsePiperConfig((1.0,)), sparse_key_blocks=2
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, value, atol=0, rtol=0)
