"""Complete ConvRot INT8 projection/attention/output pipeline comparisons.

Compares materialized ConvRot INT8 projections + standalone Piper attention against
the direct streaming ``projected_attention`` path that bounds query/output scratch.
Quality checks sample the materialized output outside timing, without retaining a
second full output or constructing quadratic FP references.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import torch
from torch.nn import functional as F  # noqa: N812

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import (
    SparsePiperConfig,
    piper_attention,
    projected_attention,
    sparse_piper_attention,
)
from piper_kernels.ops import Norm

from .cases import PipelineCase
from .inputs import normal_tensor, sample_indices
from .providers import Implementation, Operation, supports_native_backend
from .quality import QualityCheck, measure_quality, validate_output_metadata

# Lazily import quantized weight wrappers only when building resident models.
# ruff: noqa: PLC0415

_GROUP_SIZE = 64


def _projection(
    inputs: int, outputs: int, *, dtype: torch.dtype, device: torch.device, seed: int
) -> torch.nn.Linear:
    """Create identical packed weights on every device, without an unquantized GPU copy."""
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
            else SparsePiperConfig((case.keep_ratio,) * case.heads, routing="minmax")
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
            attended = sparse_piper_attention(
                q,
                k,
                v,
                self.sparse,
                sparse_key_blocks=sequence // 64,
            )
        return self.output(attended.reshape(batch, sequence, self.heads * self.head_dim))

    def fused(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Direct streaming ``projected_attention`` path with bounded query/output scratch."""
        return projected_attention(
            hidden,
            self.query.weight,
            self.key.weight,
            self.value.weight,
            self.output.weight,
            head_dim=self.head_dim,
            q_norm=Norm.rms(self.query_norm, eps=1e-5),
            k_norm=Norm.rms(self.key_norm, eps=1e-5),
            cos=cos,
            sin=sin,
            sparse=self.sparse,
            sparse_key_blocks=None if self.sparse is None else hidden.shape[1] // 64,
        )


def _unsupported_reason(case: PipelineCase, device: torch.device) -> str | None:  # noqa: PLR0911
    if device.type != "cuda" or not torch.cuda.is_available():
        return "requires native projection and attention backends on a supported accelerator"
    if case.dtype not in ("float16", "bfloat16"):
        return "pipeline projections require FP16 or BF16"
    if case.head_dim not in (64, 128, 256) or case.width % _GROUP_SIZE:
        return "requires D64/D128/D256 and hidden width divisible by the rotation group size 64"
    if case.rotary_dim % 2 or not 0 < case.rotary_dim <= case.head_dim:
        return "rotary dimension must be positive, even, and at most head dimension"
    if case.keep_ratio is not None and (case.sequence < 64 or case.sequence // 64 > 65536):
        return "sparse pipeline requires 1 through 65536 complete K64 prefix blocks"

    target = AcceleratorTarget.from_device(device)
    has_linear = supports_native_backend("convrot_int8_linear", target)
    if case.keep_ratio is not None:
        if not (supports_native_backend("sparse_piper", target) and has_linear):
            return "native sparse attention/output backend is unavailable"
        return None
    if not (supports_native_backend("piper", target) and has_linear):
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
        "compiled": False,
        "quality_rows": rows.cpu().tolist(),
    }
    run = partial(model.fused if fused else model, hidden, cos, sin)

    def check(actual: torch.Tensor) -> QualityCheck:
        validate_output_metadata(actual, hidden.shape, model.dtype)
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
            reason,
            configuration={"compiled": False},
        ),
    ]
