"""Unified phase-ordered Inductor compiler pipeline for Piper Kernels.

Public callers configure compilation through :func:`piper_kernels.compile_options`,
which installs at most one post-grad pass (:class:`_PiperPostGradPass`) without
mutating caller options or duplicating passes across repeated calls. The pass
hashes both the package source tree and its active configuration tuple into
``uuid()``, and imports rewrite modules lazily inside ``__call__`` only when
matching operators appear in the FX graph.
"""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch._inductor.custom_graph_pass import (
    CustomInferenceAwareGraphPass,
    CustomPassBase,
)

from piper_kernels._source_hash import package_source_digest

_POST_GRAD_PRE_PASS = "post_grad_custom_pre_pass"

_SEMANTIC_LINEAR_OPS = frozenset(
    {
        "piper_kernels::convrot_int8_linear",
    }
)
_DENSE_ATTN_OPS = frozenset(
    {
        "piper_kernels::piper_attention",
        "piper_kernels::piper_attention_from_quantized_query",
    }
)
_DENSE_OUT_OPS = frozenset(
    {
        "piper_kernels::piper_attention_from_quantized",
        "piper_kernels::convrot_int8_piper_projected_query_attention_output",
    }
)
_SPARSE_ATTN_OPS = frozenset(
    {
        "piper_kernels::sparse_piper_attention",
        "piper_kernels::sparse_piper_attention_from_quantized",
    }
)
_SPARSE_INT8_OPS = _SPARSE_ATTN_OPS | frozenset(
    {
        "piper_kernels::convrot_int8_sparse_piper_project_key",
        "piper_kernels::convrot_int8_sparse_piper_projected_query_attention_output",
    }
)


def _graph_op_names(graph: torch.fx.Graph) -> set[str]:
    return {
        node.target._schema.name
        for node in graph.nodes
        if node.op == "call_function" and isinstance(node.target, torch._ops.OpOverload)
    }


def compute_compile_pass_uuid(
    compiler_pass: CustomPassBase,
    *,
    config: object = None,
) -> bytes:
    """Return the Inductor FX cache key for a Piper pass and its active config."""
    pass_class = type(compiler_pass)
    hasher = hashlib.sha256(_compute_package_source_hash())
    hasher.update(f"{pass_class.__module__}.{pass_class.__qualname__}".encode())
    effective_config = (
        config if config is not None else getattr(compiler_pass, "_config_key", lambda: None)()
    )
    if effective_config is not None:
        hasher.update(b"\0")
        hasher.update(repr(effective_config).encode())
    return hasher.digest()


@functools.cache
def _compute_package_source_hash() -> bytes:
    """Hash every package module's name and source once per process."""
    return package_source_digest(Path(__file__).parent)


@dataclass(frozen=True)
class _PiperPostGradPass(CustomInferenceAwareGraphPass):
    """Single phase-ordered post-grad Inductor pass covering remaining Piper rewrites.

    Phase 0: residual updates; Phase 1: ConvRot INT8 attention;
    Phase 2: opt-in dense attention output.
    """

    attention: bool = False
    attention_output: bool = False
    residual_updates: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "attention", self.attention or self.attention_output)

    def _config_key(self) -> tuple[bool, bool, bool]:
        return (
            self.attention,
            self.attention_output,
            self.residual_updates,
        )

    def merge(
        self,
        *,
        attention: bool = False,
        attention_output: bool = False,
        residual_updates: bool = False,
    ) -> _PiperPostGradPass:
        return _PiperPostGradPass(
            attention=self.attention or attention,
            attention_output=self.attention_output or attention_output,
            residual_updates=self.residual_updates or residual_updates,
        )

    def _run_phase1(
        self,
        graph: torch.fx.Graph,
        op_names: set[str],
        *,
        normalize_inputs: bool,
    ) -> bool:
        if not self.attention:
            return False
        changed = False
        if (op_names & _DENSE_ATTN_OPS) and "piper_kernels::convrot_int8_linear" in op_names:
            from piper_kernels.fusions.convrot_int8_piper._compile import (  # noqa: PLC0415
                fold_attention_projections,
            )

            changed = (
                fold_attention_projections(graph, normalize_inputs=normalize_inputs) or changed
            )
        if (op_names & _SPARSE_INT8_OPS) and any(
            name.startswith("piper_kernels::convrot_int8_") for name in op_names
        ):
            from piper_kernels.fusions.convrot_int8_sparse_piper._compile import (  # noqa: PLC0415
                fold_sparse_attention,
            )

            changed = fold_sparse_attention(graph, normalize_inputs=normalize_inputs) or changed
        return changed

    def _run_phase2(self, graph: torch.fx.Graph, op_names: set[str]) -> None:
        if self.attention_output and (op_names & _DENSE_OUT_OPS):
            from piper_kernels.fusions.convrot_int8_piper._compile import (  # noqa: PLC0415
                fold_attention_output,
            )

            fold_attention_output(graph)

    def __call__(self, graph: torch.fx.Graph, is_inference: bool) -> None:
        if not is_inference:
            return
        op_names = _graph_op_names(graph)
        if self.residual_updates and "aten::copy_" in op_names:
            from piper_kernels.fusions.residual_updates._compile import (  # noqa: PLC0415
                fold_residual_updates,
            )

            fold_residual_updates(graph)
        normalized = False
        if self.attention and (op_names & _SEMANTIC_LINEAR_OPS):
            from piper_kernels.linear._compile_fx import coalesce_input_casts  # noqa: PLC0415
            from piper_kernels.linear._projection_views import (  # noqa: PLC0415
                normalize_projection_views,
            )

            norm_changed = normalize_projection_views(graph)
            norm_changed = coalesce_input_casts(graph) or norm_changed
            if norm_changed:
                op_names = _graph_op_names(graph)
            normalized = True
        if self._run_phase1(graph, op_names, normalize_inputs=not normalized):
            op_names = _graph_op_names(graph)
        self._run_phase2(graph, op_names)

    def uuid(self) -> bytes:
        return compute_compile_pass_uuid(self)


def _install_or_merge(
    combined: dict[str, object],
    option_key: str,
    merge_fn: Callable[[_PiperPostGradPass | None], _PiperPostGradPass | None],
) -> _PiperPostGradPass | None:
    raw = combined.get(option_key)
    passes = () if raw is None else tuple(raw) if isinstance(raw, (list, tuple)) else (raw,)
    existing_index = next(
        (idx for idx, item in enumerate(passes) if isinstance(item, _PiperPostGradPass)), None
    )
    existing = passes[existing_index] if existing_index is not None else None
    assert existing is None or isinstance(existing, _PiperPostGradPass)
    merged = merge_fn(existing)
    if merged is None:
        return None
    if existing_index is None:
        combined[option_key] = (*passes, merged)
    else:
        combined[option_key] = tuple(
            merged if idx == existing_index else item
            for idx, item in enumerate(passes)
            if idx == existing_index or not isinstance(item, _PiperPostGradPass)
        )
    return merged


def compile_options(
    options: Mapping[str, object] | None = None,
    *,
    attention: bool = False,
    attention_output: bool = False,
    residual_updates: bool = False,
) -> dict[str, object]:
    """Return Inductor compile options with Piper Kernels' unified compiler pipeline.

    Repeated calls merge (union) enabled flags into one phase-ordered post-grad
    pass without mutating ``options`` or duplicating passes, preserving unrelated
    caller passes and options.
    """
    flags = {
        "attention": attention,
        "attention_output": attention_output,
        "residual_updates": residual_updates,
    }
    for name, value in flags.items():
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be boolean")

    combined = dict(options) if options is not None else {}
    has_post = attention or attention_output or residual_updates
    merged_post = _install_or_merge(
        combined,
        _POST_GRAD_PRE_PASS,
        lambda existing: (
            existing.merge(
                attention=attention,
                attention_output=attention_output,
                residual_updates=residual_updates,
            )
            if existing is not None
            else (
                _PiperPostGradPass(
                    attention=attention,
                    attention_output=attention_output,
                    residual_updates=residual_updates,
                )
                if has_post
                else None
            )
        ),
    )
    if merged_post is not None and merged_post.residual_updates:
        combined["allow_buffer_reuse"] = False
    return combined


__all__ = [
    "_PiperPostGradPass",
    "compile_options",
    "compute_compile_pass_uuid",
]
