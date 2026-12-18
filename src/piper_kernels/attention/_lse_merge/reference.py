"""Differentiable PyTorch implementation and oracle for multi-wave attention LSE merging."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence

import torch


def reference_merge_attention_lse(
    outputs: Sequence[torch.Tensor],
    lses: Sequence[torch.Tensor],
    *,
    sinks: torch.Tensor | None,
    ref_shape: tuple[int, ...],
    ref_dtype: torch.dtype,
    ref_device: torch.device,
    acc_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch implementation for multi-wave attention LSE merging."""
    ref_lse_shape = ref_shape[:-1]
    autocast_ctx = (
        torch.amp.autocast(device_type=ref_device.type, enabled=False)
        if torch.amp.is_autocast_available(ref_device.type)
        else contextlib.nullcontext()
    )
    with autocast_ctx:
        num_waves = len(outputs)
        out_stack = torch.stack([out.to(acc_dtype) for out in outputs], dim=0)
        lse_stack = torch.stack([lse.to(acc_dtype) for lse in lses], dim=0)
        lse_all = (
            lse_stack
            if sinks is None
            else torch.cat((lse_stack, sinks.to(acc_dtype).expand(ref_lse_shape).unsqueeze(0)), 0)
        )
        all_nan = torch.isnan(lse_all) | torch.isposinf(lse_all)
        valid = (lse_all != -float("inf")) & (~all_nan)
        has_nan = all_nan.any(dim=0)
        has_any = valid.any(dim=0)
        active = has_any & (~has_nan)
        max_lse = torch.where(valid, lse_all, -float("inf")).amax(dim=0)
        safe_max = torch.where(active, max_lse, 0.0)
        weights = torch.where(
            valid,
            torch.exp(torch.where(valid, lse_all - safe_max.unsqueeze(0), 0.0)),
            0.0,
        )
        safe_denom = torch.where(active, weights.sum(dim=0), 1.0)
        wave_weights = torch.where(active.unsqueeze(0), weights[:num_waves] / safe_denom, 0.0)
        safe_out = torch.where(valid[:num_waves].unsqueeze(-1), out_stack, 0.0)
        merged_out = torch.where(
            has_nan.unsqueeze(-1),
            float("nan"),
            torch.where(
                valid[:num_waves].any(dim=0).unsqueeze(-1),
                (wave_weights.unsqueeze(-1) * safe_out).sum(dim=0),
                0.0,
            ),
        )
        merged_lse = torch.where(
            has_nan,
            float("nan"),
            torch.where(has_any, safe_max + torch.log(safe_denom), -float("inf")),
        )
        return merged_out.to(ref_dtype), merged_lse


__all__ = ["reference_merge_attention_lse"]
