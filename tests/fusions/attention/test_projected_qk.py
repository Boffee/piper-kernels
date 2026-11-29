"""Projection transform grammar, head-width validation, and metadata guards."""

import operator

import pytest
import torch
from _accelerators import ensure_nvfp4_linear_ops, mock_cuda_target
from _oracles import nvfp4_scale_shape
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels import SparsePiperAttention, compile_options
from piper_kernels.fusions.attention import _projected_qk_compile, _validation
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


def _unit_transform_graph(dtype, affine, *, full_rotary=False):
    def transform(features, weight, cos, sin):
        projected = torch.ops.aten.clone.default(features)
        shaped = torch.ops.aten.reshape.default(projected, (1, 192, 2, 128))
        promoted = (
            torch.ops.prims.convert_element_type.default(shaped, torch.float32)
            if dtype is not torch.float32
            else shaped
        )
        squared = torch.ops.aten.pow.Tensor_Scalar(promoted, 2)
        mean = torch.ops.aten.mean.dim(squared, [3], True)
        variance = torch.ops.aten.add.Scalar(mean, 1e-5)
        inverse_rms = torch.ops.aten.rsqrt.default(variance)
        normalized = torch.ops.aten.mul.Tensor(promoted, inverse_rms)
        scaled = torch.ops.aten.mul.Tensor(normalized, weight) if affine else normalized
        rounded = (
            torch.ops.prims.convert_element_type.default(scaled, dtype)
            if dtype is not torch.float32
            else scaled
        )
        rotary = rounded if full_rotary else torch.ops.aten.slice.Tensor(rounded, 3, 0, 96)
        first, second = torch.ops.aten.split.Tensor(rotary, 64 if full_rotary else 48, -1)
        cos_table = (
            torch.ops.prims.convert_element_type.default(cos, dtype)
            if dtype is not torch.float32
            else cos
        )
        cos_table = torch.ops.aten.unsqueeze.default(cos_table, 0)
        cos_table = torch.ops.aten.unsqueeze.default(cos_table, 2)
        direct = torch.ops.aten.mul.Tensor(rotary, cos_table)
        rotated = torch.ops.aten.cat.default([torch.ops.aten.neg.default(second), first], -1)
        sin_table = (
            torch.ops.prims.convert_element_type.default(sin, dtype)
            if dtype is not torch.float32
            else sin
        )
        sin_table = torch.ops.aten.unsqueeze.default(sin_table, 0)
        sin_table = torch.ops.aten.unsqueeze.default(sin_table, 2)
        rotated = torch.ops.aten.mul.Tensor(rotated, sin_table)
        result = torch.ops.aten.add.Tensor(direct, rotated)
        if full_rotary:
            return result
        tail = torch.ops.aten.slice.Tensor(rounded, 3, 96, _SLICE_END)
        return torch.ops.aten.cat.default([result, tail], -1)

    return torch.fx.symbolic_trace(transform).graph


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
                    nvfp4_scale_shape(heads * head_dim, 256),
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


def _meta_placeholder(graph: torch.fx.Graph, name: str, value: object) -> torch.fx.Node:
    node = graph.placeholder(name)
    node.meta["val"] = value
    return node


@pytest.mark.parametrize("dtype", _NORM_DTYPES)
@pytest.mark.parametrize("affine", [False, True])
def test_transform_matcher_captures_every_dtype_and_norm(dtype, affine):
    graph = _unit_transform_graph(dtype, affine)
    output = next(node for node in reversed(graph.nodes) if node.op == "call_function")
    projected = next(node for node in graph.nodes if node.target is torch.ops.aten.clone.default)
    match = _projected_qk_compile.match_normalized_rope(output)
    assert isinstance(match, _projected_qk_compile.NormalizedRopeMatch)
    assert match.projection_node is projected
    assert match.shape == (1, 192, 2, 128)
    assert match.rotary_dim == 96
    assert match.half_rotary_dim == 48
    assert match.norm_epsilon == 1e-5
    assert (match.norm_weight is not None) is affine
    assert match.activation_dtype is (None if dtype is torch.float32 else dtype)


def test_transform_matcher_rejects_an_escaping_normalized_intermediate():
    graph = _unit_transform_graph(torch.bfloat16, True)
    output = next(node for node in reversed(graph.nodes) if node.op == "call_function")
    normalization = next(node for node in graph.nodes if node.target is torch.ops.aten.mul.Tensor)
    graph.call_function(torch.ops.aten.neg.default, (normalization,))
    assert _projected_qk_compile.match_normalized_rope(output) is None


@pytest.mark.parametrize("dtype", _NORM_DTYPES)
@pytest.mark.parametrize("affine", [False, True])
def test_transform_matcher_supports_canonical_full_rope(dtype, affine):
    graph = _unit_transform_graph(dtype, affine, full_rotary=True)
    output = next(node for node in reversed(graph.nodes) if node.op == "call_function")
    projected = next(node for node in graph.nodes if node.target is torch.ops.aten.clone.default)
    match = _projected_qk_compile.match_normalized_rope(output)
    assert isinstance(match, _projected_qk_compile.NormalizedRopeMatch)
    assert match.projection_node is projected
    assert match.rotary_dim is None
    assert match.half_rotary_dim == 64
    assert (match.norm_weight is not None) is affine
    assert match.activation_dtype is (None if dtype is torch.float32 else dtype)


@pytest.mark.parametrize("dtype", _ACTIVATION_DTYPES)
@pytest.mark.parametrize("affine", [False, True])
def test_nvfp4_sparse_graph_folds_norm_rope(monkeypatch, dtype, affine):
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


def test_nvfp4_sparse_graph_rejects_escaping_normalized_intermediate(monkeypatch):
    mock_cuda_target(monkeypatch, (12, 0))
    graph = _nvfp4_sparse_graph(torch.bfloat16, affine=True, escape_norm=True)
    _fold_attention_graph(graph)
    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default not in targets


@pytest.mark.parametrize("dtype", _ACTIVATION_DTYPES)
@pytest.mark.parametrize("affine", [False, True])
def test_nvfp4_sparse_graph_supports_canonical_full_rope(monkeypatch, dtype, affine):
    mock_cuda_target(monkeypatch, (12, 0))
    graph = _nvfp4_sparse_graph(dtype, affine=affine, rotary_dim=None, half_rotary_dim=64)
    _fold_attention_graph(graph)
    targets = [node.target for node in graph.nodes if node.op == "call_function"]
    assert targets.count(torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default) == 1


@pytest.mark.parametrize("dtype", [None, *_NORM_DTYPES])
def test_rmsnorm_guard_accepts_metadata_without_tensor_contents(monkeypatch, dtype):
    graph = torch.fx.Graph()
    weight = (
        _meta_placeholder(graph, "weight", torch.empty(128, device="meta", dtype=dtype))
        if dtype is not None
        else None
    )
    assert _projected_qk_compile.valid_rmsnorm(
        weight,
        1e-5,
        head_dim=128,
        device=torch.device("meta"),
        supported_dtypes=_NORM_DTYPES,
    )
    mock_cuda_target(monkeypatch, (12, 0))
    norm_spec = None if dtype is None else ((128,), dtype, "cuda:0", None)
    fx_graph = _nvfp4_sparse_graph(torch.bfloat16, affine=dtype is not None, norm_spec=norm_spec)
    _fold_attention_graph(fx_graph)
    targets = [node.target for node in fx_graph.nodes if node.op == "call_function"]
    assert torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default in targets


@pytest.mark.parametrize("epsilon", [True, 0, -1, float("inf"), float("nan"), None])
def test_rmsnorm_guard_rejects_invalid_python_epsilon(monkeypatch, epsilon):
    assert not _projected_qk_compile.valid_rmsnorm(
        None,
        epsilon,  # type: ignore[arg-type]
        head_dim=128,
        device=torch.device("meta"),
        supported_dtypes=_NORM_DTYPES,
    )
    if epsilon is not None:
        mock_cuda_target(monkeypatch, (12, 0))
        graph = _nvfp4_sparse_graph(torch.bfloat16, affine=False, norm_epsilon=epsilon)
        _fold_attention_graph(graph)
        targets = [node.target for node in graph.nodes if node.op == "call_function"]
        assert torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default not in targets


@pytest.mark.parametrize("invalid", ["dtype", "width", "stride", "device", "missing", "node"])
def test_rmsnorm_guard_rejects_invalid_weight_metadata(monkeypatch, invalid):
    graph = torch.fx.Graph()
    with torch.device("meta"):
        tensor = torch.empty(128)
        if invalid == "dtype":
            tensor = tensor.to(torch.int8)
        elif invalid == "width":
            tensor = torch.empty(64)
        elif invalid == "stride":
            tensor = torch.empty(256)[::2]
    node = _meta_placeholder(graph, "weight", None if invalid == "missing" else tensor)
    assert not _projected_qk_compile.valid_rmsnorm(
        object() if invalid == "node" else node,  # type: ignore[arg-type]
        1e-5,
        head_dim=128,
        device=torch.device("cpu" if invalid == "device" else "meta"),
        supported_dtypes=_NORM_DTYPES,
    )
    if invalid in ("dtype", "width", "stride", "device"):
        mock_cuda_target(monkeypatch, (12, 0))
        spec_map = {
            "dtype": ((128,), torch.int8, "cuda:0", None),
            "width": ((64,), torch.float32, "cuda:0", None),
            "stride": ((128,), torch.float32, "cuda:0", (2,)),
            "device": ((128,), torch.float32, "cpu", None),
        }
        fx_graph = _nvfp4_sparse_graph(torch.bfloat16, affine=True, norm_spec=spec_map[invalid])
        _fold_attention_graph(fx_graph)
        targets = [n.target for n in fx_graph.nodes if n.op == "call_function"]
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
        (True, 1, False),
    ],
)
def test_rope_guard_preserves_static_width_checks(monkeypatch, rotary_dim, half_rotary_dim, valid):
    graph = torch.fx.Graph()
    width = int(rotary_dim)
    cos = _meta_placeholder(graph, "cos", torch.empty((192, width), device="meta"))
    sin = _meta_placeholder(graph, "sin", torch.empty((192, width), device="meta"))
    assert (
        _projected_qk_compile.valid_rope_tables(
            cos,
            sin,
            rotary_dim,
            half_rotary_dim,
            sequence_length=192,
            head_dim=128,
            device=torch.device("meta"),
        )
        is valid
    )
    if not isinstance(rotary_dim, bool) and valid:
        mock_cuda_target(monkeypatch, (12, 0))
        cos_spec = ((192, rotary_dim), torch.float32, "cuda:0", None)
        fx_graph = _nvfp4_sparse_graph(
            torch.bfloat16,
            affine=True,
            rotary_dim=None if rotary_dim == 128 else rotary_dim,
            half_rotary_dim=half_rotary_dim,
            cos_spec=cos_spec,
            sin_spec=cos_spec,
        )
        _fold_attention_graph(fx_graph)
        targets = [node.target for node in fx_graph.nodes if node.op == "call_function"]
        assert torch.ops.piper_kernels.nvfp4_sparse_piper_project_query.default in targets


@pytest.mark.parametrize(
    "invalid", ["dtype", "rows", "width", "stride", "rank", "device", "missing"]
)
def test_rope_guard_rejects_invalid_table_metadata(monkeypatch, invalid):
    graph = torch.fx.Graph()
    with torch.device("meta"):
        table = torch.empty((192, 96))
        if invalid == "dtype":
            table = table.to(torch.bfloat16)
        elif invalid == "rows":
            table = torch.empty((193, 96))
        elif invalid == "width":
            table = torch.empty((192, 94))
        elif invalid == "stride":
            table = torch.empty((192, 192))[:, ::2]
        elif invalid == "rank":
            table = torch.empty(192)
    cos = _meta_placeholder(graph, "cos", None if invalid == "missing" else table)
    sin = _meta_placeholder(graph, "sin", torch.empty((192, 96), device="meta"))
    assert not _projected_qk_compile.valid_rope_tables(
        cos,
        sin,
        96,
        48,
        sequence_length=192,
        head_dim=128,
        device=torch.device("cpu" if invalid == "device" else "meta"),
    )
    if invalid in ("dtype", "rows", "width", "stride", "device"):
        mock_cuda_target(monkeypatch, (12, 0))
        cos_map = {
            "dtype": ((192, 96), torch.bfloat16, "cuda:0", None),
            "rows": ((193, 96), torch.float32, "cuda:0", None),
            "width": ((192, 94), torch.float32, "cuda:0", None),
            "stride": ((192, 96), torch.float32, "cuda:0", (192, 2)),
            "device": ((192, 96), torch.float32, "cpu", None),
        }
        fx_graph = _nvfp4_sparse_graph(
            torch.bfloat16,
            affine=True,
            cos_spec=cos_map[invalid],
            sin_spec=((192, 96), torch.float32, "cuda:0", None),
        )
        _fold_attention_graph(fx_graph)
        targets = [node.target for node in fx_graph.nodes if node.op == "call_function"]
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
    graph = torch.fx.Graph()
    cos = _meta_placeholder(graph, "cos", sym_table)
    sin = _meta_placeholder(graph, "sin", sym_table)
    width_node = _meta_placeholder(graph, "width", width)
    half_width_node = _meta_placeholder(graph, "half_width", (width + 1) // 2)
    guards_before = tuple(shape_env.guards)
    assert _projected_qk_compile.valid_rope_tables(
        cos,
        sin,
        width_node,
        half_width_node,
        sequence_length=sequence,
        head_dim=128,
        device=sym_table.device,
    )
    assert tuple(shape_env.guards) == guards_before
    assert _projected_qk_compile.integer_scalar_argument(width_node) is width_node
    with mode:
        w = torch.empty((256, 256), dtype=torch.int8)
        ws = torch.empty((256, 1), dtype=torch.float32)
        nw = torch.empty((128,), dtype=torch.bfloat16)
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
    norm_only = torch.empty(head_dim)
    assert _validation.resolve_head_dim(norm_only, None) == head_dim
    assert _validation.resolve_head_dim(norm_only, head_dim) == head_dim
    assert _validation.resolve_head_dim(None, head_dim) == head_dim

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
    norm_only = torch.empty(shape) if shape is not None else None
    val_msg = "head_dim=64 or 128" if isinstance(head_dim, float) else message
    with pytest.raises(ValueError, match=val_msg):
        _validation.resolve_head_dim(norm_only, head_dim)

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
    assert _validation.resolve_head_dim(norm, None) == 128
    assert _validation.resolve_head_dim(None, head_dim) == 128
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
    assert inferred[0].shape[-1] == 128
