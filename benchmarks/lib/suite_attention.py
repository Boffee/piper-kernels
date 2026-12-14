"""Full-call attention adapters and bounded references for the common case catalog."""

from __future__ import annotations

from functools import partial
from typing import Protocol

import torch

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention import SparsePiperAttention, piper_attention
from piper_kernels.attention._piper._amd.tuning import (
    resolve_arch_tuning as resolve_amd_piper_tuning,
)
from piper_kernels.attention._piper._nvidia.tuning import (
    resolve_arch_tuning as resolve_nvidia_piper_tuning,
)
from piper_kernels.attention._sparse_piper import dispatch as sparse_dispatch
from piper_kernels.attention._sparse_piper._amd.tuning import (
    resolve_arch_tuning as resolve_amd_sparse_tuning,
)
from piper_kernels.attention._sparse_piper._budget import (
    _normalize_head_keep_ratios,
    _resolve_route_layout,
)
from piper_kernels.attention._sparse_piper._nvidia.tuning import (
    resolve_arch_tuning as resolve_nvidia_sparse_tuning,
)
from piper_kernels.attention._sparse_piper._routing import packed_routes_from_sequences
from piper_kernels.attention._sparse_piper.contracts import routing_mode_from_name

from .attention import (
    AttentionConfig,
    AttentionInputs,
    AttentionShape,
    attention_dtype,
    make_attention_inputs,
    run_sdpa,
)
from .cases import AttentionCase
from .inputs import sample_indices
from .providers import Implementation, Operation
from .quality import QualityCheck, measure_quality, validate_output_metadata
from .sparse_piper import reference_prepared_query


def supports_piper(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` has a native dense Piper Attention backend."""
    return (resolve_nvidia_piper_tuning(target) or resolve_amd_piper_tuning(target)) is not None


def supports_sparse_piper(target: AcceleratorTarget) -> bool:
    """Return whether ``target`` has a native block-sparse Piper Attention backend."""
    return (resolve_nvidia_sparse_tuning(target) or resolve_amd_sparse_tuning(target)) is not None


def make_inputs(case: AttentionCase, device: torch.device) -> AttentionInputs:
    """Generate the same head-major Q/K/V values for every provider and device."""
    return make_attention_inputs(
        AttentionShape(
            case.batch, case.heads, case.sequence, case.sequence, case.head_dim, case.kv_heads
        ),
        config=AttentionConfig(attention_dtype(case.dtype), seed=case.seed),
        device=device,
    )


def sampled_dense_reference(
    inputs: AttentionInputs,
    rows: torch.Tensor,
    *,
    causal: bool = False,
    window_left: int | None = None,
    window_right: int | None = None,
) -> torch.Tensor:
    """Evaluate sampled queries against all keys in FP32, one head at a time.

    Sampling the sequence before attention would change the softmax and could
    hide errors in long-context cases. The causal/window mask uses original row indices.
    """
    query, key, value = inputs
    batch, heads, _, width = query.shape
    reference = torch.empty((batch, heads, rows.numel(), width), device=query.device)
    key_positions = torch.arange(key.shape[2], device=key.device)
    eff_right = 0 if causal else window_right
    for b in range(batch):
        for head in range(heads):
            kv_head = head // (heads // key.shape[1])
            q = query[b, head].index_select(0, rows).float()
            scores = (q @ key[b, kv_head].float().T) * width**-0.5
            if window_left is not None:
                scores.masked_fill_(
                    key_positions[None, :] < rows[:, None] - window_left, -torch.inf
                )
            if eff_right is not None:
                scores.masked_fill_(key_positions[None, :] > rows[:, None] + eff_right, -torch.inf)
            reference[b, head] = scores.softmax(dim=-1) @ value[b, kv_head].float()
    return reference


def _dense_operation(case: AttentionCase, device: torch.device, name: str) -> Operation:
    inputs = make_inputs(case, device)
    config = AttentionConfig(
        attention_dtype(case.dtype),
        is_causal=case.causal,
        seed=case.seed,
        window_left=case.window_left,
        window_right=case.window_right,
    )
    if name == "pytorch-sdpa":
        run = partial(run_sdpa, inputs, config)
        limit = 0.01
        layout = "BHSD"
        expected_shape = inputs[0].shape
    else:
        bshd_inputs = tuple(tensor.transpose(1, 2).contiguous() for tensor in inputs)
        kwargs: dict[str, object] = {"is_causal": case.causal}
        if case.window_left is not None:
            kwargs["window_left"] = case.window_left
        if case.window_right is not None:
            kwargs["window_right"] = case.window_right
        run = partial(piper_attention, *bshd_inputs, **kwargs)
        # A synthetic-input approximation gate, not a model-quality guarantee.
        limit = 0.06
        layout = "BSHD"
        expected_shape = bshd_inputs[0].shape

    def check(output: torch.Tensor) -> QualityCheck:
        validate_output_metadata(output, expected_shape, inputs[0].dtype)
        rows = sample_indices(case.sequence, device=device)
        expected = sampled_dense_reference(
            inputs,
            rows,
            causal=case.causal,
            window_left=case.window_left,
            window_right=case.window_right,
        )
        output_bhsd = output if layout == "BHSD" else output.transpose(1, 2)
        actual = output_bhsd.index_select(2, rows).float()
        return QualityCheck(
            metrics=measure_quality(actual, expected),
            reference="fp32_attention_full_kv_sampled_queries",
            sample_count=actual.numel(),
            total_count=output.numel(),
            relative_l2_limit=limit,
        )

    return Operation(run=run, check=check, configuration={"layout": layout})


class _PackedRoutes(Protocol):
    @property
    def indices(self) -> torch.Tensor: ...
    @property
    def route_head_offsets(self) -> torch.Tensor: ...


def _selected_key_rows(
    routes: _PackedRoutes, *, head: int, batch: int, block: int, sequence: int
) -> torch.Tensor:
    """Resolve the actual sparse support, including a dense ragged suffix."""
    device = routes.indices.device
    if routes.indices.shape[-1]:
        start, stop = routes.route_head_offsets[head : head + 2].tolist()
        tiles = routes.indices[batch, block, start:stop].long()
    else:
        tiles = torch.arange(sequence // 64, device=device)
    prefix = (tiles[:, None] * 64 + torch.arange(64, device=device)).flatten()
    return torch.cat((prefix, torch.arange(sequence // 64 * 64, sequence, device=device)))


def _sparse_operation(case: AttentionCase, device: torch.device) -> Operation:
    assert case.keep_ratio is not None
    ratios = (case.keep_ratio,) * case.heads
    inputs = make_inputs(case, device)
    query, key, value = inputs
    query_bshd = query.transpose(1, 2).contiguous()
    key_bshd = key.transpose(1, 2).contiguous()
    value_bshd = value.transpose(1, 2).contiguous()
    attention = SparsePiperAttention(ratios, routing="minmax")
    blocks = case.sequence // 64

    def run() -> torch.Tensor:
        return attention(query_bshd, key_bshd, value_bshd, sparse_key_blocks=blocks)

    def check(output: torch.Tensor) -> QualityCheck:
        validate_output_metadata(output, query_bshd.shape, query.dtype)
        output_bhsd = output.transpose(1, 2)
        backend = sparse_dispatch.require_attention_backend(query)
        layout = _resolve_route_layout(_normalize_head_keep_ratios(ratios), blocks, device)
        routes = packed_routes_from_sequences(
            query,
            key[:, :, : blocks * 64],
            layout,
            routing_mode_from_name("minmax"),
            skip_dense_routing=sparse_dispatch.skip_dense_routing_for(query, backend=backend),
        )
        prepared = backend.prepare(
            query,
            case.head_dim**-0.5,
            sparse_key_blocks=blocks,
            combined_key=key,
            combined_value=value,
        ).with_routes(
            routes.indices,
            routes.head_keep_blocks,
            routes.route_head_offsets,
            bind=backend.bind_context,
        )
        actual_samples, quantized_samples, floating_samples = [], [], []
        for b in range(case.batch):
            for head in sorted({0, case.heads // 2, case.heads - 1}):
                kv_head = head // (case.heads // case.kv_heads)
                query_blocks = (case.sequence + 63) // 64
                for block in sorted({0, query_blocks // 2, query_blocks - 1}):
                    start, stop = block * 64, min((block + 1) * 64, case.sequence)
                    actual_samples.append(output_bhsd[b, head, start:stop].float())
                    quantized_samples.append(
                        reference_prepared_query(
                            prepared, b, head, block, output_dtype=output.dtype
                        ).float()
                    )
                    indices = _selected_key_rows(
                        routes, head=head, batch=b, block=block, sequence=case.sequence
                    )
                    q = query[b, head, start:stop].float()
                    k = key[b, kv_head].index_select(0, indices).float()
                    v = value[b, kv_head].index_select(0, indices).float()
                    probabilities = ((q @ k.T) * case.head_dim**-0.5).softmax(dim=-1)
                    floating_samples.append(probabilities @ v)
        actual = torch.cat(actual_samples)
        return QualityCheck(
            metrics=measure_quality(actual, torch.cat(quantized_samples)),
            reference="fp64_quantized_sparse_full_selected_kv_sampled_query_blocks",
            sample_count=actual.numel(),
            total_count=output.numel(),
            relative_l2_limit=0.015,
            comparisons={
                "fp32_same_sparse_routes": measure_quality(actual, torch.cat(floating_samples))
            },
        )

    return Operation(
        run=run,
        check=check,
        configuration={"layout": "BSHD", "routing": "minmax", "sparse_key_blocks": blocks},
    )


def implementations(case: AttentionCase, device: torch.device) -> list[Implementation]:
    """Enumerate native providers explicitly; portable fallbacks are not performance entries."""
    target = AcceleratorTarget.from_device(device)
    if case.keep_ratio is not None:
        reason = None
        if case.causal:
            reason = "Sparse Piper supports non-causal self-attention only"
        elif case.sequence < 64:
            reason = "Sparse Piper requires at least one complete K64 block"
        elif not supports_sparse_piper(target):
            reason = "No native sparse Piper backend for this device and installation"
        return [
            Implementation(
                "sparse_piper_attention", partial(_sparse_operation, case, device), reason
            )
        ]

    piper_reason = (
        None
        if supports_piper(target)
        else "No native Piper backend for this device and installation"
    )
    has_window = case.window_left is not None or case.window_right is not None
    sdpa_reason = (
        "PyTorch SDPA dense benchmark path does not implement sliding-window masks"
        if has_window
        else None
    )
    return [
        Implementation(
            "pytorch-sdpa", partial(_dense_operation, case, device, "pytorch-sdpa"), sdpa_reason
        ),
        Implementation(
            "piper_attention",
            partial(_dense_operation, case, device, "piper_attention"),
            piper_reason,
        ),
    ]
