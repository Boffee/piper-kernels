"""A copy-back residual block adds its gated updates into its input in place."""

import pytest
import torch
from _accelerators import ensure_convrot_int8_linear_ops
from _compile_capture import FunctionalTargetCapturePass, TargetCapturePass
from torch._dynamo.utils import ReinplaceCounters
from torch.nn import functional as F  # noqa: N812

from piper_kernels import compile_options, piper_attention
from piper_kernels.ffn import ffn
from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

from ..convrot_int8_piper.test_compile import _available
from ..convrot_int8_sparse_piper._helpers import output_available as _sparse_output_available
from ..convrot_int8_sparse_piper.test_compile import _SparseProjectionAttentionOutput

_ATTENTION_OUTPUT_OP = "convrot_int8_piper_projected_query_attention_output"
_ATTENTION_RESIDUAL_ADD_OP = "convrot_int8_piper_projected_query_attention_residual_add_"
_SPARSE_ATTENTION_OUTPUT_OP = "convrot_int8_sparse_piper_projected_query_attention_output"
_SPARSE_ATTENTION_RESIDUAL_ADD_OP = (
    "convrot_int8_sparse_piper_projected_query_attention_residual_add_"
)
_FFN_OP = "convrot_int8_ffn"
_FFN_UPDATE_OP = "convrot_int8_ffn_update_"
_RESIDUAL_ADD_OP = "residual_add_"


def _target_count(capture: TargetCapturePass, op_name: str) -> int:
    packet = getattr(torch.ops.piper_kernels, op_name, None)
    return 0 if packet is None else capture.targets.count(packet.default)


class _Ffn(torch.nn.Module):
    input_features = 256
    intermediate_features = 512
    output_features = 256

    def __init__(self, *, activation_fn: str = "swiglu") -> None:
        super().__init__()
        self.activation_fn = activation_fn
        gate_up_rows = (
            self.intermediate_features
            if activation_fn == "gelu_tanh"
            else 2 * self.intermediate_features
        )
        self.gate_up = torch.nn.Parameter(
            ConvRotInt8Tensor.from_quantized(
                torch.randint(
                    -127,
                    128,
                    (gate_up_rows, self.input_features),
                    device="cuda",
                    dtype=torch.int8,
                ),
                torch.rand((gate_up_rows, 1), device="cuda").mul_(0.002).add_(0.0005),
                group_size=64,
                logical_dtype=torch.bfloat16,
            ),
            requires_grad=False,
        )
        self.down = torch.nn.Parameter(
            ConvRotInt8Tensor.from_quantized(
                torch.randint(
                    -127,
                    128,
                    (self.output_features, self.intermediate_features),
                    device="cuda",
                    dtype=torch.int8,
                ),
                torch.rand((self.output_features, 1), device="cuda").mul_(0.002).add_(0.0005),
                group_size=64,
                logical_dtype=torch.bfloat16,
            ),
            requires_grad=False,
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return ffn(hidden, self.gate_up, self.down, activation_fn=self.activation_fn)  # type: ignore[arg-type]


class _ResidualBlock(torch.nn.Module):
    """Gated self-attention, then a gated SwiGLU FFN, over one hidden stream.

    A nonzero ``input_skip`` also adds that multiple of the original input to the FFN
    input, read after the attention update through the row view attention normalization
    read. ``cross_update`` adds a third gated update, from an unfused linear, between
    the attention and FFN updates.
    """

    width = 256
    heads = 4
    kv_heads = 2
    head_dim = 64
    rotary_dim = 48

    def __init__(self, *, input_skip: float = 0.0, cross_update: bool = False) -> None:
        super().__init__()
        self.input_skip = input_skip
        torch.manual_seed(1201)
        for name, rows, columns in (
            ("query", self.heads * self.head_dim, self.width),
            ("key", self.kv_heads * self.head_dim, self.width),
            ("value", self.kv_heads * self.head_dim, self.width),
            ("output", self.width, self.heads * self.head_dim),
        ):
            self.register_buffer(
                f"{name}_weight",
                torch.randint(-127, 128, (rows, columns), device="cuda", dtype=torch.int8),
            )
            self.register_buffer(
                f"{name}_scale",
                torch.rand((rows, 1), device="cuda").mul_(0.002).add_(0.0005),
            )
        self.register_buffer(
            "norm", torch.rand(self.head_dim, device="cuda", dtype=torch.bfloat16).add_(0.5)
        )
        modulation = torch.randn(3, 6 * self.width, device="cuda", dtype=torch.bfloat16)
        # Keep the large random FFN from dominating, so the attention update matters.
        modulation[:, 5 * self.width :].mul_(0.01)
        self.register_buffer("modulation", modulation.mul_(0.1))
        self.ffn = _Ffn()
        self.cross = None
        if cross_update:
            self.cross = torch.nn.Linear(
                self.width, self.width, bias=False, device="cuda", dtype=torch.bfloat16
            )
            self.cross.weight.requires_grad_(False)

    def _heads(self, projected, heads, cos, sin):
        shaped = projected.view(projected.shape[0], projected.shape[1], heads, self.head_dim)
        normalized = F.rms_norm(shaped, (self.head_dim,), self.norm, 1e-5)
        rotary = normalized[..., : self.rotary_dim]
        first, second = rotary.chunk(2, dim=-1)
        rotary = (
            rotary * cos.to(projected.dtype)[None, :, None, :]
            + torch.cat((-second, first), dim=-1) * sin.to(projected.dtype)[None, :, None, :]
        )
        return torch.cat((rotary, normalized[..., self.rotary_dim :]), dim=-1).transpose(1, 2)

    def forward(self, hidden, cos, sin, gate_indices):
        shift, scale, attention_gate, ffn_shift, ffn_scale, ffn_gate = self.modulation.split(
            self.width, dim=-1
        )
        rows = hidden.view(-1, self.width)
        normalized = F.rms_norm(rows, (self.width,), eps=1e-6).view(hidden.shape)
        normalized = normalized * (1 + scale[gate_indices]) + shift[gate_indices]
        ensure_convrot_int8_linear_ops()
        linear = torch.ops.piper_kernels.convrot_int8_linear
        query = self._heads(
            linear(normalized, self.query_weight, self.query_scale, None, 256, None, None),
            self.heads,
            cos,
            sin,
        )
        key = self._heads(
            linear(normalized, self.key_weight, self.key_scale, None, 256, None, None),
            self.kv_heads,
            cos,
            sin,
        )
        value = linear(normalized, self.value_weight, self.value_scale, None, 256, None, None)
        value = value.view(hidden.shape[0], hidden.shape[1], self.kv_heads, self.head_dim)
        attended = piper_attention(query, key, value.transpose(1, 2), scale=0.125)
        merged = attended.transpose(1, 2).reshape(hidden.shape[0], hidden.shape[1], -1)
        attention = linear(merged, self.output_weight, self.output_scale, None, 64, None, None)
        residual = hidden + attention_gate[gate_indices] * attention
        if self.cross is not None:
            residual = residual + attention_gate[gate_indices] * self.cross(normalized)
        ffn_source = residual
        if self.input_skip:
            ffn_source = residual + (rows * self.input_skip).view(residual.shape)
        ffn_input = F.rms_norm(ffn_source, (self.width,), eps=1e-6)
        ffn_input = ffn_input * (1 + ffn_scale[gate_indices]) + ffn_shift[gate_indices]
        return residual + ffn_gate[gate_indices] * self.ffn(ffn_input)


class _SparseAttention(_SparseProjectionAttentionOutput):
    """Sparse Piper attention whose output projection returns to the residual width."""

    output_features = 256


class _SparseResidualBlock(torch.nn.Module):
    """The gated residual block with sparse Piper attention over a fixed 192-token layout."""

    width = _SparseAttention.input_features
    sequence_length = _SparseAttention.sequence_length

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(1301)
        self.attention = _SparseAttention()
        modulation = torch.randn(3, 6 * self.width, device="cuda", dtype=torch.bfloat16)
        modulation[:, 5 * self.width :].mul_(0.01)
        self.register_buffer("modulation", modulation.mul_(0.1))
        self.ffn = _Ffn()

    def forward(self, hidden, gate_indices):
        shift, scale, attention_gate, ffn_shift, ffn_scale, ffn_gate = self.modulation.split(
            self.width, dim=-1
        )
        normalized = F.rms_norm(hidden, (self.width,), eps=1e-6)
        normalized = normalized * (1 + scale[gate_indices]) + shift[gate_indices]
        residual = hidden + attention_gate[gate_indices] * self.attention(normalized)
        ffn_input = F.rms_norm(residual, (self.width,), eps=1e-6)
        ffn_input = ffn_input * (1 + ffn_scale[gate_indices]) + ffn_shift[gate_indices]
        return residual + ffn_gate[gate_indices] * self.ffn(ffn_input)


def _options(capture, *, fuse_output=True, residual_updates_first=False):
    if residual_updates_first:
        options = compile_options(
            compile_options(residual_updates=True),
            attention=True,
            attention_output=fuse_output,
        )
    else:
        options = compile_options(attention=True, attention_output=fuse_output)
        options = compile_options(options, residual_updates=True)
    return capture.wrap_options(options)


def _inputs(model, sequence):
    hidden = torch.randn(1, sequence, model.width, device="cuda", dtype=torch.bfloat16)
    angles = torch.rand(sequence, model.rotary_dim, device="cuda") * (2 * torch.pi)
    gate_indices = torch.randint(0, 3, (sequence,), device="cuda")
    return hidden, angles.cos(), angles.sin(), gate_indices


def _compile_copy_back(model, options):
    def copy_back(hidden, cos, sin, gate_indices):
        return hidden.copy_(model(hidden, cos, sin, gate_indices))

    torch._dynamo.reset()
    return torch.compile(copy_back, fullgraph=True, dynamic=True, options=options)


def _relative_l2(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def _assert_updates_input_in_place(model, compiled):
    ReinplaceCounters.clear()
    with torch.no_grad():
        for sequence in (65, 300):
            hidden, cos, sin, gate_indices = _inputs(model, sequence)
            expected = model(hidden.clone(), cos, sin, gate_indices)
            result = compiled(hidden, cos, sin, gate_indices)

            assert result.data_ptr() == hidden.data_ptr()
            assert _relative_l2(hidden, expected) < 0.01
    # Inductor added every update into the input instead of copying it first.
    assert ReinplaceCounters.get_total_missed() == 0


@pytest.mark.gpu
@pytest.mark.skipif(not _available(), reason="requires dense fused projection support")
@pytest.mark.parametrize("residual_updates_first", [False, True], ids=["last", "first"])
def test_copy_back_block_updates_its_input_in_place(residual_updates_first):
    model = _ResidualBlock()
    capture = FunctionalTargetCapturePass()
    compiled = _compile_copy_back(
        model, _options(capture, residual_updates_first=residual_updates_first)
    )
    _assert_updates_input_in_place(model, compiled)

    # Dense attention adds in two head slices; see convrot_int8_piper/test_head_slices.py.
    assert _target_count(capture, _ATTENTION_RESIDUAL_ADD_OP) == 2
    assert _target_count(capture, _FFN_OP) == 1
    assert _target_count(capture, _ATTENTION_OUTPUT_OP) == 0
    assert _target_count(capture, _FFN_UPDATE_OP) == 0
    assert _target_count(capture, _RESIDUAL_ADD_OP) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not _sparse_output_available(), reason="requires fused sparse output support")
def test_sparse_attention_output_is_computed_inside_its_residual_add():
    model = _SparseResidualBlock()
    capture = FunctionalTargetCapturePass()
    options = compile_options(attention=True)
    hidden = torch.randn(1, model.sequence_length, model.width, device="cuda", dtype=torch.bfloat16)
    gate_indices = torch.randint(0, 3, (model.sequence_length,), device="cuda")
    torch._dynamo.reset()
    with torch.no_grad():
        # The sparse fusions alone differ from eager by about 2% here, so compare
        # against them without the rewrite.
        expected = torch.compile(model, fullgraph=True, options=options)(
            hidden.clone(), gate_indices
        )
    torch._dynamo.reset()

    def copy_back(hidden, gate_indices):
        return hidden.copy_(model(hidden, gate_indices))

    compiled = torch.compile(
        copy_back,
        fullgraph=True,
        options=capture.wrap_options(compile_options(options, residual_updates=True)),
    )
    ReinplaceCounters.clear()
    with torch.no_grad():
        result = compiled(hidden, gate_indices)

    assert result.data_ptr() == hidden.data_ptr()
    assert _relative_l2(hidden, expected) < 0.01
    assert ReinplaceCounters.get_total_missed() == 0
    # Half the output projection's input is not a whole ConvRot group, so the add runs
    # as one slice; see convrot_int8_sparse_piper/test_head_slices.py.
    assert _target_count(capture, _SPARSE_ATTENTION_RESIDUAL_ADD_OP) == 1
    assert _target_count(capture, _FFN_OP) == 1
    assert _target_count(capture, _SPARSE_ATTENTION_OUTPUT_OP) == 0
    assert _target_count(capture, _FFN_UPDATE_OP) == 0
    assert _target_count(capture, _RESIDUAL_ADD_OP) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not _available(), reason="requires dense fused projection support")
def test_unfused_attention_output_stays_materialized_before_its_add():
    model = _ResidualBlock()
    capture = FunctionalTargetCapturePass()
    compiled = _compile_copy_back(model, _options(capture, fuse_output=False))

    _assert_updates_input_in_place(model, compiled)

    assert _target_count(capture, _RESIDUAL_ADD_OP) == 2
    assert _target_count(capture, _FFN_OP) == 1
    assert _target_count(capture, _ATTENTION_RESIDUAL_ADD_OP) == 0
    assert _target_count(capture, _FFN_UPDATE_OP) == 0


@pytest.mark.gpu
@pytest.mark.skipif(not _available(), reason="requires dense fused projection support")
def test_every_gated_update_on_the_path_to_the_copy_adds_in_place():
    model = _ResidualBlock(cross_update=True)
    capture = FunctionalTargetCapturePass()
    compiled = _compile_copy_back(model, _options(capture))

    _assert_updates_input_in_place(model, compiled)

    assert _target_count(capture, _ATTENTION_RESIDUAL_ADD_OP) == 2
    assert _target_count(capture, _RESIDUAL_ADD_OP) == 2
    assert _target_count(capture, _FFN_OP) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_ffn_output_read_elsewhere_stays_materialized_before_its_add():
    torch.manual_seed(1401)
    ffn_mod = _Ffn(activation_fn="gelu_tanh")
    capture = FunctionalTargetCapturePass()
    options = compile_options(residual_updates=True)

    def model(base, update, ffn_input, update_gate, ffn_gate, gate_indices):
        ffn_out = ffn_mod(ffn_input)
        output = base + update_gate[gate_indices] * update + ffn_gate[gate_indices] * ffn_out
        return output, ffn_out

    def copy_back(base, *operands):
        output, ffn_out = model(base, *operands)
        return base.copy_(output), ffn_out

    torch._dynamo.reset()
    compiled = torch.compile(
        copy_back, fullgraph=True, dynamic=True, options=capture.wrap_options(options)
    )
    rows = 129
    base = torch.randn(1, rows, ffn_mod.output_features, device="cuda", dtype=torch.bfloat16)
    update = torch.randn_like(base) * 0.1
    ffn_input = torch.randn(1, rows, ffn_mod.input_features, device="cuda", dtype=torch.bfloat16)
    update_gate = torch.randn(3, ffn_mod.output_features, device="cuda", dtype=torch.bfloat16) * 0.1
    ffn_gate = torch.randn(3, ffn_mod.output_features, device="cuda", dtype=torch.bfloat16) * 0.1
    gate_indices = torch.randint(0, 3, (rows,), device="cuda")
    operands = (update, ffn_input, update_gate, ffn_gate, gate_indices)
    with torch.no_grad():
        expected, expected_ffn = model(base.clone(), *operands)
        result, ffn_out = compiled(base, *operands)

    assert result.data_ptr() == base.data_ptr()
    assert _relative_l2(base, expected) < 0.01
    assert _relative_l2(ffn_out, expected_ffn) < 0.01
    assert _target_count(capture, _RESIDUAL_ADD_OP) == 2
    assert _target_count(capture, _FFN_UPDATE_OP) == 0
    assert _target_count(capture, _FFN_OP) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not _available(), reason="requires dense fused projection support")
def test_input_read_after_an_update_is_copied_instead_of_overwritten():
    model = _ResidualBlock(input_skip=16.0)
    # Let the FFN, whose input mostly reads the original input, shape the result.
    model.modulation[:, 5 * model.width :].mul_(100)
    capture = FunctionalTargetCapturePass()
    compiled = _compile_copy_back(model, _options(capture))
    ReinplaceCounters.clear()
    with torch.no_grad():
        hidden, cos, sin, gate_indices = _inputs(model, 300)
        expected = model(hidden.clone(), cos, sin, gate_indices)
        result = compiled(hidden, cos, sin, gate_indices)

    assert result.data_ptr() == hidden.data_ptr()
    # The compiled block is within 2% of eager; reading the updated input would be 6% off.
    assert _relative_l2(hidden, expected) < 0.03
    # Inductor copies the input before the attention add, then adds into that copy.
    assert ReinplaceCounters.get_total_missed() == 1
    assert _target_count(capture, _ATTENTION_RESIDUAL_ADD_OP) == 2
    assert _target_count(capture, _FFN_OP) == 1
    assert _target_count(capture, _RESIDUAL_ADD_OP) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not _available(), reason="requires dense fused projection support")
def test_block_without_copy_back_keeps_its_input():
    model = _ResidualBlock()
    torch._dynamo.reset()
    capture = TargetCapturePass()
    compiled = torch.compile(model, fullgraph=True, dynamic=True, options=_options(capture))
    with torch.no_grad():
        hidden, cos, sin, gate_indices = _inputs(model, 65)
        original = hidden.clone()
        compiled(hidden, cos, sin, gate_indices)

    torch.testing.assert_close(hidden, original, atol=0, rtol=0)
    assert _target_count(capture, _ATTENTION_RESIDUAL_ADD_OP) == 0
    assert _target_count(capture, _ATTENTION_OUTPUT_OP) == 1
    assert _target_count(capture, _FFN_OP) == 1
    assert _target_count(capture, _FFN_UPDATE_OP) == 0


def test_compile_options_merge_residual_updates_and_disable_buffer_reuse():
    options = compile_options(attention_output=True)
    combined = compile_options(options, residual_updates=True)

    passes = combined["post_grad_custom_pre_pass"]
    assert isinstance(passes, tuple)
    assert len(passes) == 1
    assert combined["allow_buffer_reuse"] is False
    # Repeated composition merges flags into the same unified pass without duplicating it.
    later = compile_options(compile_options(combined, linear=True), residual_updates=True)
    later_passes = later["post_grad_custom_pre_pass"]
    assert isinstance(later_passes, tuple)
    assert len(later_passes) == 1
    assert later == compile_options(linear=True, attention_output=True, residual_updates=True)
