"""Projection transform grammar, head-width validation, and metadata guards."""

import operator

import pytest
import torch
from _accelerators import ensure_nvfp4_linear_ops, mock_cuda_target
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels import SparsePiperAttention, compile_options
from piper_kernels.fusions.convrot_int8_piper import key as _dense_key  # noqa: F401
from piper_kernels.fusions.convrot_int8_piper import query as _dense_query  # noqa: F401
from piper_kernels.fusions.convrot_int8_sparse_piper import key as int8_key
from piper_kernels.fusions.convrot_int8_sparse_piper import query as int8_query
from piper_kernels.fusions.nvfp4_sparse_piper import key as nvfp4_key
from piper_kernels.fusions.nvfp4_sparse_piper import query as nvfp4_query

_ = (int8_key, int8_query, nvfp4_key, nvfp4_query)
_ACTIVATION_DTYPES = (torch.float16, torch.bfloat16)
_NORM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SLICE_END = torch.iinfo(torch.int64).max


def _nvfp4_scale_shape(rows: int, features: int) -> tuple[int, int]:
    return ((rows + 127) // 128 * 32, (features + 63) // 64 * 16)


def _fold_attention_graph(graph: torch.fx.Graph) -> None:
    passes = compile_options(linear=False, attention=True)["post_grad_custom_pre_pass"]
    assert isinstance(passes, tuple)
    for compiler_pass in passes:
        compiler_pass(graph, is_inference=True)


def _node(graph: torch.fx.Graph, target, args, value):
    node = graph.call_function(target, args=args)
    node.meta["val"] = value
    return node


def _placeholder(graph: torch.fx.Graph, name: str, value) -> torch.fx.Node:
    node = graph.placeholder(name)
    node.meta["val"] = value
    return node


def _build_norm_rope(
    graph: torch.fx.Graph,
    projected: torch.fx.Node,
    norm: torch.fx.Node | None,
    cos: torch.fx.Node,
    sin: torch.fx.Node,
    *,
    dtype: torch.dtype,
    rotary_spec: tuple[int | None, int],
    norm_epsilon: float,
    head_shape: tuple[int, int],
    escape_norm: bool = False,
) -> torch.fx.Node:
    rotary_dim, half_rotary_dim = rotary_spec
    heads, head_dim = head_shape
    device = "cuda:0"
    full_rotary = rotary_dim is None
    eff_rotary = head_dim if full_rotary else rotary_dim
    assert isinstance(eff_rotary, int)
    cos_val = cos.meta["val"]
    sin_val = sin.meta["val"]
    cos_shape = tuple(cos_val.shape)
    sin_shape = tuple(sin_val.shape)
    rot_shape = (1, 192, heads, eff_rotary)
    half_shape = (1, 192, heads, half_rotary_dim)

    shaped = _node(
        graph,
        torch.ops.aten.reshape.default,
        (projected, (1, 192, heads, head_dim)),
        torch.empty((1, 192, heads, head_dim), device=device, dtype=dtype),
    )
    promoted = _node(
        graph,
        torch.ops.prims.convert_element_type.default,
        (shaped, torch.float32),
        torch.empty((1, 192, heads, head_dim), device=device, dtype=torch.float32),
    )
    squared = _node(
        graph,
        torch.ops.aten.pow.Tensor_Scalar,
        (promoted, 2),
        torch.empty((1, 192, heads, head_dim), device=device, dtype=torch.float32),
    )
    mean = _node(
        graph,
        torch.ops.aten.mean.dim,
        (squared, [3], True),
        torch.empty((1, 192, heads, 1), device=device, dtype=torch.float32),
    )
    variance = _node(
        graph,
        torch.ops.aten.add.Scalar,
        (mean, norm_epsilon),
        torch.empty((1, 192, heads, 1), device=device, dtype=torch.float32),
    )
    inverse_rms = _node(
        graph,
        torch.ops.aten.rsqrt.default,
        (variance,),
        torch.empty((1, 192, heads, 1), device=device, dtype=torch.float32),
    )
    normalized = _node(
        graph,
        torch.ops.aten.mul.Tensor,
        (promoted, inverse_rms),
        torch.empty((1, 192, heads, head_dim), device=device, dtype=torch.float32),
    )
    if escape_norm:
        _node(
            graph,
            torch.ops.aten.neg.default,
            (normalized,),
            torch.empty((1, 192, heads, head_dim), device=device, dtype=torch.float32),
        )
    scaled = (
        _node(
            graph,
            torch.ops.aten.mul.Tensor,
            (normalized, norm),
            torch.empty((1, 192, heads, head_dim), device=device, dtype=torch.float32),
        )
        if norm is not None
        else normalized
    )
    rounded = _node(
        graph,
        torch.ops.prims.convert_element_type.default,
        (scaled, dtype),
        torch.empty((1, 192, heads, head_dim), device=device, dtype=dtype),
    )
    rotary = (
        rounded
        if full_rotary
        else _node(
            graph,
            torch.ops.aten.slice.Tensor,
            (rounded, 3, 0, eff_rotary),
            torch.empty(rot_shape, device=device, dtype=dtype),
        )
    )
    split = _node(
        graph,
        torch.ops.aten.split.Tensor,
        (rotary, half_rotary_dim, -1),
        (
            torch.empty(half_shape, device=device, dtype=dtype),
            torch.empty(half_shape, device=device, dtype=dtype),
        ),
    )
    first = _node(
        graph, operator.getitem, (split, 0), torch.empty(half_shape, device=device, dtype=dtype)
    )
    second = _node(
        graph, operator.getitem, (split, 1), torch.empty(half_shape, device=device, dtype=dtype)
    )

    def table_view(table: torch.fx.Node, shape: tuple[int, ...]) -> torch.fx.Node:
        converted = _node(
            graph,
            torch.ops.prims.convert_element_type.default,
            (table, dtype),
            torch.empty(shape, device=device, dtype=dtype),
        )
        u0 = _node(
            graph,
            torch.ops.aten.unsqueeze.default,
            (converted, 0),
            torch.empty((1, *shape), device=device, dtype=dtype),
        )
        return _node(
            graph,
            torch.ops.aten.unsqueeze.default,
            (u0, 2),
            torch.empty((1, shape[0], 1, shape[1]), device=device, dtype=dtype),
        )

    direct = _node(
        graph,
        torch.ops.aten.mul.Tensor,
        (rotary, table_view(cos, cos_shape)),
        torch.empty(rot_shape, device=device, dtype=dtype),
    )
    negated = _node(
        graph,
        torch.ops.aten.neg.default,
        (second,),
        torch.empty(half_shape, device=device, dtype=dtype),
    )
    rotated = _node(
        graph,
        torch.ops.aten.cat.default,
        ([negated, first], -1),
        torch.empty(rot_shape, device=device, dtype=dtype),
    )
    rotated = _node(
        graph,
        torch.ops.aten.mul.Tensor,
        (rotated, table_view(sin, sin_shape)),
        torch.empty(rot_shape, device=device, dtype=dtype),
    )
    rot_out = _node(
        graph,
        torch.ops.aten.add.Tensor,
        (direct, rotated),
        torch.empty(rot_shape, device=device, dtype=dtype),
    )
    if full_rotary:
        return rot_out
    tail = _node(
        graph,
        torch.ops.aten.slice.Tensor,
        (rounded, 3, eff_rotary, _SLICE_END),
        torch.empty((1, 192, heads, head_dim - eff_rotary), device=device, dtype=dtype),
    )
    return _node(
        graph,
        torch.ops.aten.cat.default,
        ([rot_out, tail], -1),
        torch.empty((1, 192, heads, head_dim), device=device, dtype=dtype),
    )


def _nvfp4_sparse_graph(
    dtype: torch.dtype,
    *,
    affine: bool = True,
    rotary_dim: int | None = 96,
    half_rotary_dim: int | None = 48,
    norm_epsilon: float = 1e-5,
    norm_spec: tuple[tuple[int, ...], torch.dtype, str, tuple[int, ...] | None] | None = None,
    cos_spec: tuple[tuple[int, ...], torch.dtype, str, tuple[int, ...] | None] | None = None,
    sin_spec: tuple[tuple[int, ...], torch.dtype, str, tuple[int, ...] | None] | None = None,
    escape_norm: bool = False,
) -> torch.fx.Graph:
    """Build a complete fake NVFP4 sparse-attention FX graph exercising Q/K/V folding."""
    ensure_nvfp4_linear_ops()
    graph = torch.fx.Graph()
    device = "cuda:0"
    heads, head_dim = 2, 128
    eff_rotary = head_dim if rotary_dim is None else rotary_dim
    eff_half = head_dim // 2 if half_rotary_dim is None else half_rotary_dim

    def _from_spec(
        spec: tuple[tuple[int, ...], torch.dtype, str, tuple[int, ...] | None] | None,
        default_shape: tuple[int, ...],
        default_dtype: torch.dtype,
    ) -> torch.Tensor:
        if spec is None:
            return torch.empty(default_shape, device=device, dtype=default_dtype)
        shape, tensor_dtype, spec_device, stride = spec
        if stride is None:
            return torch.empty(shape, device=spec_device, dtype=tensor_dtype)
        return torch.empty_strided(shape, stride, device=spec_device, dtype=tensor_dtype)

    with FakeTensorMode():
        hidden = _placeholder(
            graph, "hidden", torch.empty((1, 192, 256), device=device, dtype=dtype)
        )
        projections = []
        for prefix in ("q", "k", "v"):
            wq = _placeholder(
                graph,
                f"{prefix}_wq",
                torch.empty((heads * head_dim, 128), device=device, dtype=torch.uint8),
            )
            ws = _placeholder(
                graph,
                f"{prefix}_ws",
                torch.empty(
                    _nvfp4_scale_shape(heads * head_dim, 256),
                    device=device,
                    dtype=torch.float8_e4m3fn,
                ),
            )
            wgs = _placeholder(
                graph, f"{prefix}_wgs", torch.empty((), device=device, dtype=torch.float32)
            )
            proj = _node(
                graph,
                torch.ops.piper_kernels.nvfp4_linear.default,
                (hidden, wq, ws, wgs, None, None, True, False),
                torch.empty((1, 192, heads * head_dim), device=device, dtype=dtype),
            )
            projections.append(proj)

        q_norm = (
            _placeholder(graph, "q_norm", _from_spec(norm_spec, (head_dim,), torch.float32))
            if affine
            else None
        )
        k_norm = (
            _placeholder(
                graph, "k_norm", torch.empty((head_dim,), device=device, dtype=torch.float32)
            )
            if affine
            else None
        )
        cos = _placeholder(graph, "cos", _from_spec(cos_spec, (192, eff_rotary), torch.float32))
        sin = _placeholder(graph, "sin", _from_spec(sin_spec, (192, eff_rotary), torch.float32))

        query_out = _build_norm_rope(
            graph,
            projections[0],
            q_norm,
            cos,
            sin,
            dtype=dtype,
            rotary_spec=(rotary_dim, eff_half),
            norm_epsilon=norm_epsilon,
            head_shape=(heads, head_dim),
            escape_norm=escape_norm,
        )
        key_out = _build_norm_rope(
            graph,
            projections[1],
            k_norm,
            cos,
            sin,
            dtype=dtype,
            rotary_spec=(rotary_dim, eff_half),
            norm_epsilon=norm_epsilon,
            head_shape=(heads, head_dim),
        )
        value_out = _node(
            graph,
            torch.ops.aten.reshape.default,
            (projections[2], (1, 192, heads, head_dim)),
            torch.empty((1, 192, heads, head_dim), device=device, dtype=dtype),
        )
        profile = _placeholder(graph, "profile", SparsePiperAttention((0.5, 1.0))._ratio_profile)
        attn = _node(
            graph,
            torch.ops.piper_kernels.sparse_piper_attention.default,
            (query_out, key_out, value_out, profile, 2, head_dim**-0.5, 0),
            torch.empty((1, 192, heads, head_dim), device=device, dtype=dtype),
        )
        graph.output(attn)
    return graph


@pytest.mark.parametrize("dtype", _ACTIVATION_DTYPES)
@pytest.mark.parametrize("affine", [False, True])
def test_transform_matcher_captures_every_dtype_and_norm(monkeypatch, dtype, affine):
    mock_cuda_target(monkeypatch, (12, 0))
    graph = _nvfp4_sparse_graph(dtype, affine=affine)
    _fold_attention_graph(graph)
    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert targets.count(torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default) == 1
    query_node = next(
        node
        for node in graph.nodes
        if node.target is torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default
    )
    assert (query_node.args[7] is not None) is affine


def test_transform_matcher_rejects_an_escaping_normalized_intermediate(monkeypatch):
    mock_cuda_target(monkeypatch, (12, 0))
    graph = _nvfp4_sparse_graph(torch.bfloat16, affine=True, escape_norm=True)
    _fold_attention_graph(graph)
    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default not in targets


@pytest.mark.parametrize("dtype", _ACTIVATION_DTYPES)
@pytest.mark.parametrize("affine", [False, True])
def test_transform_matcher_supports_canonical_full_rope(monkeypatch, dtype, affine):
    mock_cuda_target(monkeypatch, (12, 0))
    graph = _nvfp4_sparse_graph(dtype, affine=affine, rotary_dim=None, half_rotary_dim=64)
    _fold_attention_graph(graph)
    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert targets.count(torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default) == 1


@pytest.mark.parametrize("dtype", [None, *_NORM_DTYPES])
def test_rmsnorm_guard_accepts_metadata_without_tensor_contents(monkeypatch, dtype):
    mock_cuda_target(monkeypatch, (12, 0))
    norm_spec = None if dtype is None else ((128,), dtype, "cuda:0", None)
    graph = _nvfp4_sparse_graph(torch.bfloat16, affine=dtype is not None, norm_spec=norm_spec)
    _fold_attention_graph(graph)
    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default in targets


@pytest.mark.parametrize("epsilon", [True, 0, -1, float("inf"), float("nan")])
def test_rmsnorm_guard_rejects_invalid_python_epsilon(monkeypatch, epsilon):
    mock_cuda_target(monkeypatch, (12, 0))
    graph = _nvfp4_sparse_graph(torch.bfloat16, affine=False, norm_epsilon=epsilon)
    _fold_attention_graph(graph)
    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default not in targets


@pytest.mark.parametrize("invalid", ["dtype", "width", "stride", "device"])
def test_rmsnorm_guard_rejects_invalid_weight_metadata(monkeypatch, invalid):
    mock_cuda_target(monkeypatch, (12, 0))
    spec_map = {
        "dtype": ((128,), torch.int8, "cuda:0", None),
        "width": ((64,), torch.float32, "cuda:0", None),
        "stride": ((128,), torch.float32, "cuda:0", (2,)),
        "device": ((128,), torch.float32, "cpu", None),
    }
    graph = _nvfp4_sparse_graph(torch.bfloat16, affine=True, norm_spec=spec_map[invalid])
    _fold_attention_graph(graph)
    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default not in targets


@pytest.mark.parametrize(
    ("rotary_dim", "half_rotary_dim", "valid"),
    [
        (96, 48, True),
        (128, 64, True),
        (2, 1, True),
        (0, 0, False),
        (129, 65, False),
        (95, 48, False),
        (96, 47, False),
    ],
)
def test_rope_guard_preserves_static_width_checks(monkeypatch, rotary_dim, half_rotary_dim, valid):
    mock_cuda_target(monkeypatch, (12, 0))
    if not valid:
        # Trace valid split structure paired with mismatched rotary table width so compiler rejects.
        cos_spec = ((192, 94), torch.float32, "cuda:0", None)
        graph = _nvfp4_sparse_graph(
            torch.bfloat16,
            affine=True,
            rotary_dim=96,
            half_rotary_dim=48,
            cos_spec=cos_spec,
            sin_spec=cos_spec,
        )
    else:
        cos_spec = ((192, rotary_dim), torch.float32, "cuda:0", None)
        graph = _nvfp4_sparse_graph(
            torch.bfloat16,
            affine=True,
            rotary_dim=None if rotary_dim == 128 else rotary_dim,
            half_rotary_dim=half_rotary_dim,
            cos_spec=cos_spec,
            sin_spec=cos_spec,
        )
    _fold_attention_graph(graph)
    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert (torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default in targets) is valid


@pytest.mark.parametrize("invalid", ["dtype", "rows", "width", "stride", "device"])
def test_rope_guard_rejects_invalid_table_metadata(monkeypatch, invalid):
    mock_cuda_target(monkeypatch, (12, 0))
    cos_map = {
        "dtype": ((192, 96), torch.bfloat16, "cuda:0", None),
        "rows": ((193, 96), torch.float32, "cuda:0", None),
        "width": ((192, 94), torch.float32, "cuda:0", None),
        "stride": ((192, 96), torch.float32, "cuda:0", (192, 2)),
        "device": ((192, 96), torch.float32, "cpu", None),
    }
    graph = _nvfp4_sparse_graph(
        torch.bfloat16,
        affine=True,
        cos_spec=cos_map[invalid],
        sin_spec=((192, 96), torch.float32, "cuda:0", None),
    )
    _fold_attention_graph(graph)
    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default not in targets


def test_rope_guard_preserves_symbolic_dimensions_without_adding_shape_guards():
    shape_env = ShapeEnv()
    mode = FakeTensorMode(shape_env=shape_env)
    sym_table = mode.from_tensor(torch.empty((192, 96), dtype=torch.float32), static_shapes=False)
    sym_iq = mode.from_tensor(torch.empty((1, 192, 256), dtype=torch.int8), static_shapes=False)
    sym_is = mode.from_tensor(torch.empty((1, 192), dtype=torch.float32), static_shapes=False)
    sequence, width = sym_table.shape
    assert isinstance(sequence, torch.SymInt)
    assert isinstance(width, torch.SymInt)
    with mode:
        w = torch.empty((256, 256), dtype=torch.int8)
        ws = torch.empty((256, 1), dtype=torch.float32)
        nw = torch.empty((128,), dtype=torch.bfloat16)
        guards_before = tuple(shape_env.guards)
        out = torch.ops.piper_kernels.convrot_int8_sparse_piper_project_query.default(
            sym_iq,
            sym_is,
            w,
            ws,
            nw,
            sym_table,
            sym_table,
            1e-5,
            128**-0.5,
            0,
        )
    assert out[0].shape[:2] == (1, 2)
    assert tuple(shape_env.guards) == guards_before


@pytest.mark.parametrize("head_dim", [64, 128])
def test_head_width_can_be_inferred_only_from_an_affine_norm(head_dim):
    rows, heads, width = 65, 2, 256
    with FakeTensorMode():
        iq = torch.empty((1, rows, width), dtype=torch.int8)
        is_ = torch.empty((1, rows), dtype=torch.float32)
        w = torch.empty((heads * head_dim, width), dtype=torch.int8)
        ws = torch.empty((heads * head_dim, 1), dtype=torch.float32)
        norm = torch.empty(head_dim, dtype=torch.bfloat16)
        cos = torch.empty((rows, head_dim // 2), dtype=torch.float32)
        sin = torch.empty_like(cos)
        op = torch.ops.piper_kernels.convrot_int8_piper_project_query.default
        inferred = op(
            iq, is_, w, ws, norm, cos, sin, 1e-5, 0.1, head_dim=None, qk_quantization="per_warp"
        )
        explicit_with_norm = op(
            iq, is_, w, ws, norm, cos, sin, 1e-5, 0.1, head_dim=head_dim, qk_quantization="per_warp"
        )
        explicit_weightless = op(
            iq, is_, w, ws, None, cos, sin, 1e-5, 0.1, head_dim=head_dim, qk_quantization="per_warp"
        )
    assert (
        inferred[0].shape[-1]
        == explicit_with_norm[0].shape[-1]
        == explicit_weightless[0].shape[-1]
        == head_dim
    )


@pytest.mark.parametrize(
    ("shape", "head_dim", "exc", "message"),
    [
        (None, None, ValueError, "explicit head_dim"),
        (None, True, ValueError, "head_dim=64 or 128"),
        (None, 32, ValueError, "head_dim=64 or 128"),
        (None, 64.0, (ValueError, RuntimeError), "Expected a value of type"),
        ((64,), 128, ValueError, "must match head_dim"),
        ((2, 64), 64, ValueError, "must match head_dim"),
        ((2, 64), None, ValueError, "head_dim=64 or 128"),
    ],
)
def test_invalid_or_ambiguous_head_width_is_rejected(shape, head_dim, exc, message):
    rows, width = 65, 256
    with FakeTensorMode():
        iq = torch.empty((1, rows, width), dtype=torch.int8)
        is_ = torch.empty((1, rows), dtype=torch.float32)
        resolved = 128 if head_dim in (None, True, 32, 64.0) else int(head_dim)
        w = torch.empty((2 * resolved, width), dtype=torch.int8)
        ws = torch.empty((2 * resolved, 1), dtype=torch.float32)
        norm = torch.empty(shape, dtype=torch.bfloat16) if shape is not None else None
        cos = torch.empty((rows, resolved // 2), dtype=torch.float32)
        sin = torch.empty_like(cos)
        with pytest.raises(exc, match=message):
            torch.ops.piper_kernels.convrot_int8_piper_project_query.default(
                iq,
                is_,
                w,
                ws,
                norm,
                cos,
                sin,
                1e-5,
                0.1,
                head_dim=head_dim,
                qk_quantization="per_warp",
            )


@pytest.mark.parametrize("family", ["int8", "nvfp4"])
@pytest.mark.parametrize("operation", ["query", "key"])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_weightless_projection_fake_kernel_keeps_the_explicit_head_width(
    family, operation, head_dim
):
    rows, heads, width = 193, 2, 256
    with torch.device("meta"):
        if family == "int8":
            prepared = (
                torch.empty((1, rows, width), dtype=torch.int8),
                torch.empty((1, rows), dtype=torch.float32),
                torch.empty((heads * head_dim, width), dtype=torch.int8),
                torch.empty((heads * head_dim, 1), dtype=torch.float32),
            )
            op = (
                torch.ops.piper_kernels.convrot_int8_sparse_piper_project_query.default
                if operation == "query"
                else torch.ops.piper_kernels.convrot_int8_sparse_piper_project_key.default
            )
        else:
            prepared = (
                torch.empty((rows, width // 2), dtype=torch.uint8),
                torch.empty((64, 64), dtype=torch.float8_e4m3fn),
                torch.empty((), dtype=torch.float32),
                torch.empty((heads * head_dim, width // 2), dtype=torch.uint8),
                torch.empty((64, 64), dtype=torch.float8_e4m3fn),
                None,
                None,
            )
            op = (
                torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default
                if operation == "query"
                else torch.ops.piper_kernels.nvfp4_sparse_piper_project_key.default
            )
        cos = torch.empty((rows, head_dim // 2), dtype=torch.float32)
        sin = torch.empty_like(cos)
    policy = (head_dim**-0.5,) if operation == "query" else ()
    policy += (128, 0) if family == "nvfp4" else (0,)
    args = (*prepared, None, cos, sin, 1e-5, *policy)
    with pytest.raises(ValueError, match="explicit head_dim"):
        op(*args)
    output = op(*args, head_dim=head_dim)
    assert output[0].shape == (1, heads, 256, head_dim)
    assert output[0].dtype is torch.int8
    if operation == "key":
        assert output[2].shape == (1, heads, 4, 2, head_dim)
        assert output[4].shape == (1, heads, 4, head_dim)
    else:
        assert output[2].shape == (1, heads, 4, head_dim)


def test_symbolic_head_width_is_validated_during_fake_execution():
    rows, heads, width = 65, 2, 256
    mode = FakeTensorMode(shape_env=ShapeEnv())
    norm = mode.from_tensor(torch.empty(128, dtype=torch.bfloat16), static_shapes=False)
    head_dim = norm.shape[0]
    assert isinstance(head_dim, torch.SymInt)
    with mode:
        iq = torch.empty((1, rows, width), dtype=torch.int8)
        is_ = torch.empty((1, rows), dtype=torch.float32)
        w = torch.empty((heads * 128, width), dtype=torch.int8)
        ws = torch.empty((heads * 128, 1), dtype=torch.float32)
        cos = torch.empty((rows, 64), dtype=torch.float32)
        sin = torch.empty_like(cos)
        op = torch.ops.piper_kernels.convrot_int8_piper_project_query.default
        inferred = op(
            iq, is_, w, ws, norm, cos, sin, 1e-5, 0.1, head_dim=None, qk_quantization="per_warp"
        )
        explicit = op(
            iq,
            is_,
            w,
            ws,
            None,
            cos,
            sin,
            1e-5,
            0.1,
            head_dim=int(head_dim),
            qk_quantization="per_warp",
        )
    assert inferred[0].shape[-1] == 128
    assert explicit[0].shape[-1] == 128
