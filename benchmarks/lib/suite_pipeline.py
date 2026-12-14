"""Complete ConvRot INT8 projection/attention/output pipeline comparisons.

Compares materialized ConvRot INT8 projections + standalone Piper attention against
the direct ``projected_attention`` fast path that bounds query/output scratch.
Quality checks sample the materialized output outside timing, without retaining a
second full output or constructing quadratic FP references.
"""

from __future__ import annotations

import uuid
from functools import partial
from typing import Any, cast

import torch
from torch._inductor.custom_graph_pass import CustomInferenceAwareGraphPass
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import SparsePiperAttention, piper_attention, projected_attention

from .cases import PipelineCase
from .inputs import normal_tensor, sample_indices
from .providers import Implementation, Operation
from .quality import QualityCheck, measure_quality, validate_output_metadata

# Resolve native fusion backends only after device and shape support checks.
# ruff: noqa: PLC0415

_GROUP_SIZE = 64


def _projection(
    inputs: int, outputs: int, *, dtype: torch.dtype, device: torch.device, seed: int
) -> torch.nn.Linear:
    """Create identical packed weights on every device, without a dense GPU copy."""
    from piper_kernels.weights import ConvRotInt8Tensor

    generator = torch.Generator(device="cpu").manual_seed(seed)
    qdata = torch.randint(-128, 128, (outputs, inputs), dtype=torch.int8, generator=generator)
    scale = (torch.rand((outputs, 1), generator=generator) + 0.5) / (64 * inputs**0.5)
    weight = ConvRotInt8Tensor.from_quantized(
        qdata.to(device), scale.to(device), group_size=_GROUP_SIZE, logical_dtype=dtype
    )
    layer = torch.nn.Linear(inputs, outputs, bias=False, device="meta", dtype=dtype)
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    return layer


class Pipeline(torch.nn.Module):
    """The same model-shaped operation for dense and block-sparse attention."""

    query_norm: torch.Tensor
    key_norm: torch.Tensor

    def __init__(self, case: PipelineCase, device: torch.device) -> None:
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = case.heads, case.kv_heads, case.head_dim
        self.rotary_dim, self.dtype = case.rotary_dim, getattr(torch, case.dtype)
        self.keep_ratio = case.keep_ratio
        self.query = _projection(
            case.width,
            case.heads * case.head_dim,
            dtype=self.dtype,
            device=device,
            seed=case.seed + 1,
        )
        self.key = _projection(
            case.width,
            case.kv_heads * case.head_dim,
            dtype=self.dtype,
            device=device,
            seed=case.seed + 2,
        )
        self.value = _projection(
            case.width,
            case.kv_heads * case.head_dim,
            dtype=self.dtype,
            device=device,
            seed=case.seed + 3,
        )
        self.output = _projection(
            case.heads * case.head_dim,
            case.width,
            dtype=self.dtype,
            device=device,
            seed=case.seed + 4,
        )
        for offset, name in enumerate(("query_norm", "key_norm"), start=5):
            self.register_buffer(
                name,
                normal_tensor(
                    (case.head_dim,),
                    dtype=self.dtype,
                    device=device,
                    seed=case.seed + offset,
                    scale=0.1,
                )
                + 1,
            )
        self.sparse = (
            None
            if case.keep_ratio is None
            else SparsePiperAttention((case.keep_ratio,) * case.heads, routing="minmax")
        )

    def _norm_rope(
        self,
        projected: torch.Tensor,
        norm: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        heads: int,
    ) -> torch.Tensor:
        batch, sequence, _ = projected.shape
        normalized = F.rms_norm(
            projected.view(batch, sequence, heads, self.head_dim), (self.head_dim,), norm, 1e-5
        )
        rotary = normalized[..., : self.rotary_dim]
        first, second = rotary.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        rotary = rotary * cos.to(self.dtype)[None, :, None, :]
        rotary = rotary + rotated * sin.to(self.dtype)[None, :, None, :]
        return torch.cat((rotary, normalized[..., self.rotary_dim :]), dim=-1)

    def forward(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Materialized ConvRot INT8 Q/K/V projections + standalone attention + O projection."""
        batch, sequence, _ = hidden.shape
        q = self._norm_rope(self.query(hidden), self.query_norm, cos, sin, self.heads)
        k = self._norm_rope(self.key(hidden), self.key_norm, cos, sin, self.kv_heads)
        v = self.value(hidden).view(batch, sequence, self.kv_heads, self.head_dim)
        if self.sparse is None:
            attended = piper_attention(q, k, v)
        else:
            attended = self.sparse(
                q,
                k,
                v,
                sparse_key_blocks=sequence // 64,
            )
        return self.output(attended.reshape(batch, sequence, self.heads * self.head_dim))

    def fused(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Direct fused ``projected_attention`` path with bounded query/output scratch."""
        return projected_attention(
            hidden,
            self.query.weight,
            self.key.weight,
            self.value.weight,
            self.output.weight,
            head_dim=self.head_dim,
            q_norm_weight=self.query_norm,
            k_norm_weight=self.key_norm,
            cos=cos,
            sin=sin,
            sparse=self.sparse,
            sparse_key_blocks=None if self.sparse is None else hidden.shape[1] // 64,
        )


class CaptureFusion(CustomInferenceAwareGraphPass):
    """Require the advertised direct fused projection/output ops, and report the window."""

    def __init__(self, *, sparse: bool) -> None:
        family = "convrot_int8_sparse_piper" if sparse else "convrot_int8_piper"
        self.prefix = f"piper_kernels.{family}"
        self.output_target = f"{self.prefix}_projected_query_attention_output.default"
        self.calls = 0
        self.targets: list[str] = []
        self.query_chunk_rows: int | None = None
        self._uuid = uuid.uuid4().bytes

    def __call__(self, graph: torch.fx.Graph, is_inference: bool) -> None:
        assert is_inference
        self.calls += 1
        self.targets = [str(node.target) for node in graph.nodes if node.op == "call_function"]
        for node in graph.nodes:
            if str(node.target) != self.output_target:
                continue
            # FX targets expose their schema dynamically; contain that introspection here.
            schema = node.target._schema
            index = next(
                i
                for i, argument in enumerate(schema.arguments)
                if argument.name == "query_chunk_rows"
            )
            rows = (
                node.args[index]
                if index < len(node.args)
                else node.kwargs.get("query_chunk_rows", schema.arguments[index].default_value)
            )
            assert rows is None or isinstance(rows, int)
            self.query_chunk_rows = rows

    def uuid(self) -> bytes:
        return self._uuid

    def check(self) -> None:
        assert self.calls == 1, f"expected one compiled graph, got {self.calls}"
        assert self.targets.count(self.output_target) == 1, self.targets
        for name in ("key", "value"):
            assert self.targets.count(f"{self.prefix}_project_{name}.default") == 1, self.targets


def _unsupported_reason(case: PipelineCase, device: torch.device) -> str | None:  # noqa: PLR0911
    if device.type != "cuda" or not torch.cuda.is_available():
        return "requires native projection and attention backends on a supported accelerator"
    if case.dtype not in ("float16", "bfloat16"):
        return "pipeline projections require FP16 or BF16"
    if case.head_dim not in (64, 128) or case.width % _GROUP_SIZE:
        return "requires D64/D128 and hidden width divisible by the rotation group size 64"
    if case.rotary_dim % 2 or not 0 < case.rotary_dim <= case.head_dim:
        return "rotary dimension must be positive, even, and at most head dimension"
    if case.keep_ratio is not None and (case.sequence < 64 or case.sequence // 64 > 65536):
        return "sparse pipeline requires 1 through 65536 complete K64 prefix blocks"
    from piper_kernels.ops._linear.convrot.int8._amd.tuning import (
        resolve_arch_tuning as resolve_amd_linear,
    )
    from piper_kernels.ops._linear.convrot.int8._nvidia.tuning import (
        resolve_arch_tuning as resolve_nv_linear,
    )

    target = AcceleratorTarget.from_device(device)
    has_linear = (resolve_nv_linear(target) or resolve_amd_linear(target)) is not None
    if case.keep_ratio is not None:
        from piper_kernels.attention._projected.convrot.int8_sparse_piper._amd.tuning import (
            resolve_arch_tuning as resolve_amd_sparse_proj,
        )
        from piper_kernels.attention._projected.convrot.int8_sparse_piper._nvidia.tuning import (
            resolve_arch_tuning as resolve_nv_sparse_proj,
        )
        from piper_kernels.attention._sparse_piper._amd.tuning import (
            resolve_arch_tuning as resolve_amd_sparse_attn,
        )
        from piper_kernels.attention._sparse_piper._nvidia.tuning import (
            resolve_arch_tuning as resolve_nv_sparse_attn,
        )

        if (resolve_nv_sparse_proj(target) or resolve_amd_sparse_proj(target)) is None:
            return "native projection backend is unavailable for this device/head dimension"
        has_sparse_attn = (
            resolve_nv_sparse_attn(target) or resolve_amd_sparse_attn(target)
        ) is not None
        if not (has_sparse_attn and has_linear):
            return "native sparse attention/output backend is unavailable"
        return None

    from piper_kernels.attention._piper._amd.tuning import (
        resolve_arch_tuning as resolve_amd_dense_attn,
    )
    from piper_kernels.attention._piper._nvidia.tuning import (
        resolve_arch_tuning as resolve_nv_dense_attn,
    )
    from piper_kernels.attention._projected.convrot.int8_piper._amd.tuning import (
        resolve_arch_tuning as resolve_amd_dense_proj,
    )
    from piper_kernels.attention._projected.convrot.int8_piper._nvidia.tuning import (
        resolve_arch_tuning as resolve_nv_dense_proj,
    )

    if (resolve_nv_dense_proj(target) or resolve_amd_dense_proj(target)) is None:
        return "native projection backend is unavailable for this device/head dimension"
    has_dense_attn = (resolve_nv_dense_attn(target) or resolve_amd_dense_attn(target)) is not None
    if not (has_dense_attn and has_linear):
        return "native dense attention/output backend is unavailable"
    return None


@torch.no_grad()
def _build(case: PipelineCase, device: torch.device, *, fused: bool) -> Operation:
    model = Pipeline(case, device).eval()
    hidden = normal_tensor(
        (case.batch, case.sequence, case.width),
        dtype=model.dtype,
        device=device,
        seed=case.seed,
    )
    # Compute the rotary constants once on CPU so cross-vendor inputs agree exactly.
    angles = normal_tensor(
        (case.sequence, case.rotary_dim),
        dtype=torch.float32,
        device=torch.device("cpu"),
        seed=case.seed + 7,
    )
    cos, sin = angles.cos().to(device), angles.sin().to(device)
    rows = sample_indices(case.sequence, device=device)
    reference = model(hidden, cos, sin).index_select(1, rows).cpu()
    configuration: dict[str, Any] = {
        "weight_format": "convrot_int8",
        "group_size": _GROUP_SIZE,
        "input_source": "cpu_seeded_synthetic_activations_and_packed_weights",
        "scope": "input preparation + QKV + RMSNorm/RoPE + attention + output projection",
        "routing": "minmax" if case.keep_ratio is not None else None,
        "keep_ratio": case.keep_ratio,
        "is_causal": False,
        "rotary_dim": case.rotary_dim,
        "compile_time_included": False,
        "compiled": fused,
        "quality_rows": rows.cpu().tolist(),
    }
    capture: CaptureFusion | None = None
    if fused:
        capture = CaptureFusion(sparse=case.keep_ratio is not None)
        options: dict[str, Any] = {"post_grad_custom_pre_pass": capture}
        torch.compiler.reset()
        compiled = torch.compile(model.fused, fullgraph=True, options=cast(Any, options))
        run = partial(compiled, hidden, cos, sin)
        run()
        capture.check()
        configuration.update(
            graph_targets=capture.targets,
            compile_calls=capture.calls,
            query_chunk_rows=capture.query_chunk_rows,
        )
    else:
        run = partial(model, hidden, cos, sin)

    def check(actual: torch.Tensor) -> QualityCheck:
        validate_output_metadata(actual, hidden.shape, model.dtype)
        if capture is not None:
            capture.check()
        return QualityCheck(
            metrics=measure_quality(actual.index_select(1, rows).cpu(), reference),
            reference="materialized ConvRot INT8 pipeline",
            sample_count=reference.numel(),
            total_count=actual.numel(),
            relative_l2_limit=0.05,
        )

    return Operation(run=run, check=check, configuration=configuration)


def implementations(case: PipelineCase, device: torch.device) -> list[Implementation]:
    """List native providers without constructing their resident inputs or weights."""
    reason = _unsupported_reason(case, device)
    fused_reason = reason
    if reason is None and case.keep_ratio is not None and case.heads != case.kv_heads:
        fused_reason = "sparse projected_attention fast path requires equal Q/KV heads"
    return [
        Implementation(
            "convrot_int8_materialized",
            partial(_build, case, device, fused=False),
            reason,
            configuration={"compiled": False},
        ),
        Implementation(
            "convrot_int8_fused",
            partial(_build, case, device, fused=True),
            fused_reason,
            configuration={"compiled": True},
        ),
    ]
