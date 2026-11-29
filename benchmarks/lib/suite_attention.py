"""Full-call attention adapters and bounded references for the common case catalog."""

from __future__ import annotations

import importlib.util
import sys
from functools import partial

import torch

from piper_kernels import SparsePiperAttention, piper_attention, sage_attention_2pp

from .attention import (
    AttentionConfig,
    AttentionInputs,
    AttentionShape,
    attention_dtype,
    make_attention_inputs,
    run_sdpa,
)
from .cases import AttentionCase
from .environment import hip_architecture, is_hip_runtime
from .inputs import sample_indices
from .providers import Implementation, Operation
from .quality import QualityCheck, measure_quality, validate_output_metadata
from .sparse_piper import reference_sampled_sparse_query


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
    elif name == "piper_attention":
        kwargs: dict[str, object] = {"is_causal": case.causal}
        if case.window_left is not None:
            kwargs["window_left"] = case.window_left
        if case.window_right is not None:
            kwargs["window_right"] = case.window_right
        run = partial(piper_attention, *inputs, **kwargs)
        # A synthetic-input approximation gate, not a model-quality guarantee.
        limit = 0.06
    else:
        run = partial(sage_attention_2pp, *inputs, is_causal=case.causal)
        # A synthetic-input approximation gate, not a model-quality guarantee.
        limit = 0.06

    def check(output: torch.Tensor) -> QualityCheck:
        validate_output_metadata(output, inputs[0].shape, inputs[0].dtype)
        rows = sample_indices(case.sequence, device=device)
        expected = sampled_dense_reference(
            inputs,
            rows,
            causal=case.causal,
            window_left=case.window_left,
            window_right=case.window_right,
        )
        actual = output.index_select(2, rows).float()
        return QualityCheck(
            metrics=measure_quality(actual, expected),
            reference="fp32_attention_full_kv_sampled_queries",
            sample_count=actual.numel(),
            total_count=output.numel(),
            relative_l2_limit=limit,
        )

    return Operation(run=run, check=check, configuration={"layout": "BHSD"})


def _has_triton() -> bool:
    return importlib.util.find_spec("triton") is not None


def _supports_piper(device: torch.device) -> bool:
    if device.type != "cuda" or not _has_triton():
        return False
    if is_hip_runtime():
        return sys.platform in ("linux", "win32") and hip_architecture(device) in (
            "gfx1200",
            "gfx1201",
        )
    major, _minor = torch.cuda.get_device_capability(device)
    return major in (8, 12)


def _supports_sparse_piper(device: torch.device) -> bool:
    if device.type != "cuda" or not _has_triton():
        return False
    if is_hip_runtime():
        return hip_architecture(device) in ("gfx1200", "gfx1201")
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) == (12, 0) or major == 8


def supports_sage(device: torch.device) -> bool:
    """Return whether native SageAttention2++ FP8 MMA execution is supported on ``device``."""
    if device.type != "cuda" or not _has_triton():
        return False
    if is_hip_runtime():
        return False
    return torch.cuda.get_device_capability(device) >= (8, 9)


def _sparse_operation(case: AttentionCase, device: torch.device) -> Operation:
    assert case.keep_ratio is not None
    ratios = (case.keep_ratio,) * case.heads
    inputs = make_inputs(case, device)
    query, key, value = inputs
    sequence_major = tuple(tensor.transpose(1, 2) for tensor in inputs)
    attention = SparsePiperAttention(ratios, routing="minmax")
    blocks = case.sequence // 64
    head_keep_blocks = attention.resolve_head_keep_blocks(blocks)

    def run() -> torch.Tensor:
        return attention(*sequence_major, sparse_key_blocks=blocks)

    def check(output: torch.Tensor) -> QualityCheck:
        validate_output_metadata(output, sequence_major[0].shape, query.dtype)
        total_tiles = (case.sequence + 63) // 64
        suffix_tiles = torch.arange(blocks, total_tiles, device=device)
        suffix_rows = torch.arange(blocks * 64, case.sequence, device=device)
        sample_heads = sorted({0, case.heads // 2, case.heads - 1})
        sample_blocks = sorted({0, total_tiles // 2, total_tiles - 1})
        kv_heads_per_group = case.heads // case.kv_heads
        actual_samples, quantized_samples, floating_samples = [], [], []
        for b in range(case.batch):
            k_extrema: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            for head in sample_heads:
                kv_head = head // kv_heads_per_group
                keep = head_keep_blocks[head]
                if keep < blocks and kv_head not in k_extrema:
                    k_prefix = key[b, kv_head, : blocks * 64].unflatten(0, (blocks, 64)).float()
                    k_extrema[kv_head] = (k_prefix.amax(dim=1), k_prefix.amin(dim=1))
                for block in sample_blocks:
                    start, stop = block * 64, min((block + 1) * 64, case.sequence)
                    actual_samples.append(output[b, start:stop, head].float())
                    if keep == blocks:
                        selected_prefix = torch.arange(blocks, device=device)
                    else:
                        k_max, k_min = k_extrema[kv_head]
                        q_slice = query[b, head, start:stop].float()
                        q_summary = q_slice.amax(dim=0) + q_slice.amin(dim=0)
                        scores = torch.maximum(k_max @ q_summary, k_min @ q_summary)
                        selected_prefix = (
                            torch.argsort(scores, descending=True, stable=True)[:keep].sort().values
                        )
                    tiles = torch.cat((selected_prefix, suffix_tiles))
                    quantized_samples.append(
                        reference_sampled_sparse_query(
                            query[b, head, start:stop],
                            key[b, kv_head],
                            value[b, kv_head],
                            tiles,
                            scale=case.head_dim**-0.5,
                            output_dtype=output.dtype,
                        ).float()
                    )
                    prefix_rows = (
                        selected_prefix[:, None] * 64 + torch.arange(64, device=device)
                    ).flatten()
                    indices = torch.cat((prefix_rows, suffix_rows))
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
    if case.keep_ratio is not None:
        reason = None
        if case.causal:
            reason = "Sparse Piper supports non-causal self-attention only"
        elif case.sequence < 64:
            reason = "Sparse Piper requires at least one complete K64 block"
        elif not _supports_sparse_piper(device):
            reason = "No native sparse Piper backend for this device and installation"
        return [
            Implementation(
                "sparse_piper_attention", partial(_sparse_operation, case, device), reason
            )
        ]

    piper_reason = (
        None
        if _supports_piper(device)
        else "No native Piper backend for this device and installation"
    )
    sage_reason = (
        None if supports_sage(device) else "Native Sage requires NVIDIA FP8 tensor cores and Triton"
    )
    if case.heads != case.kv_heads:
        sage_reason = "Sage requires equal query and key/value head counts"
    has_window = case.window_left is not None or case.window_right is not None
    sdpa_reason = (
        "PyTorch SDPA dense benchmark path does not implement sliding-window masks"
        if has_window
        else None
    )
    if has_window:
        sage_reason = "SageAttention2++ does not support sliding windows"
    return [
        Implementation(
            "pytorch-sdpa", partial(_dense_operation, case, device, "pytorch-sdpa"), sdpa_reason
        ),
        Implementation(
            "piper_attention",
            partial(_dense_operation, case, device, "piper_attention"),
            piper_reason,
        ),
        Implementation(
            "sage_attention_2pp",
            partial(_dense_operation, case, device, "sage_attention_2pp"),
            sage_reason,
        ),
    ]
