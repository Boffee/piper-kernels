"""Persistent pooled indexer key cache container."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .validation import validate_cache_empty_args, validate_cache_tensors


@dataclass(frozen=True, slots=True)
class SparseIndexerKeyCache:
    """Caller-owned persistent cache of compressed block-pooled indexer keys and open tails.

    Stores:
    - ``pooled_keys``: ``[batch, max_blocks, head_dim]`` compressed complete-block keys in
      ``float16``, ``bfloat16``, ``float32``, or symmetric per-block ``int8``.
    - ``num_tokens``: contiguous 1-D ``int32`` ``[batch]`` committed token count per sequence.
      Committed complete blocks equal ``num_tokens // k_group`` and committed open-group tail
      lengths equal ``num_tokens % k_group``.
    - ``tail_keys``: optional ``[batch, k_group - 1, head_dim]`` raw (un-normed, un-rotated)
      floating-point keys of the currently open partial group when ``k_group > 1``.
    - ``tail_cos`` / ``tail_sin``: optional ``[batch, rope_dim]`` group-start rotary embeddings
      for the currently open partial group when ``k_group > 1`` and RoPE is enabled.
    - ``key_scales``: required ``[batch, max_blocks]`` ``float32`` per-block dequantization
      scales when ``pooled_keys.dtype is torch.int8`` (``None`` for floating-point caches).

    Allocation and wrapping are supported on CPU (for host staging), ``meta``, and GPU.
    """

    pooled_keys: torch.Tensor
    num_tokens: torch.Tensor
    k_group: int
    tail_keys: torch.Tensor | None = None
    tail_cos: torch.Tensor | None = None
    tail_sin: torch.Tensor | None = None
    key_scales: torch.Tensor | None = None

    def __post_init__(self) -> None:
        validate_cache_tensors(
            self.pooled_keys,
            self.num_tokens,
            k_group=self.k_group,
            tail_keys=self.tail_keys,
            tail_cos=self.tail_cos,
            tail_sin=self.tail_sin,
            key_scales=self.key_scales,
        )

    @classmethod
    def empty(
        cls,
        batch_size: int,
        max_blocks: int,
        head_dim: int,
        *,
        k_group: int = 4,
        rope_dim: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        tail_dtype: torch.dtype | None = None,
        rope_dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> SparseIndexerKeyCache:
        """Allocate a zero-initialized ``SparseIndexerKeyCache``."""
        (
            resolved_batch,
            resolved_blocks,
            resolved_d,
            resolved_k_group,
            resolved_rope,
            resolved_tail_dtype,
            resolved_rope_dtype,
            target_device,
        ) = validate_cache_empty_args(
            batch_size,
            max_blocks,
            head_dim,
            k_group=k_group,
            rope_dim=rope_dim,
            dtype=dtype,
            tail_dtype=tail_dtype,
            rope_dtype=rope_dtype,
            device=device,
        )
        is_int8 = dtype is torch.int8
        pooled_keys = torch.empty(
            (resolved_batch, resolved_blocks, resolved_d), dtype=dtype, device=target_device
        )
        key_scales = (
            torch.empty(
                (resolved_batch, resolved_blocks), dtype=torch.float32, device=target_device
            )
            if is_int8
            else None
        )
        num_tokens = torch.zeros((resolved_batch,), dtype=torch.int32, device=target_device)
        tail_keys = (
            torch.zeros(
                (resolved_batch, resolved_k_group - 1, resolved_d),
                dtype=resolved_tail_dtype,
                device=target_device,
            )
            if resolved_k_group > 1
            else None
        )
        tail_cos: torch.Tensor | None = None
        tail_sin: torch.Tensor | None = None
        if resolved_rope is not None and resolved_k_group > 1:
            tail_cos = torch.zeros(
                (resolved_batch, resolved_rope), dtype=resolved_rope_dtype, device=target_device
            )
            tail_sin = torch.zeros(
                (resolved_batch, resolved_rope), dtype=resolved_rope_dtype, device=target_device
            )

        return cls(
            pooled_keys=pooled_keys,
            num_tokens=num_tokens,
            k_group=resolved_k_group,
            tail_keys=tail_keys,
            tail_cos=tail_cos,
            tail_sin=tail_sin,
            key_scales=key_scales,
        )

    @classmethod
    def from_tensors(
        cls,
        pooled_keys: torch.Tensor,
        num_tokens: torch.Tensor,
        *,
        k_group: int = 4,
        tail_keys: torch.Tensor | None = None,
        tail_cos: torch.Tensor | None = None,
        tail_sin: torch.Tensor | None = None,
        key_scales: torch.Tensor | None = None,
    ) -> SparseIndexerKeyCache:
        """Wrap caller-owned tensors zero-copy as a validated ``SparseIndexerKeyCache``."""
        return cls(
            pooled_keys=pooled_keys,
            num_tokens=num_tokens,
            k_group=k_group,
            tail_keys=tail_keys,
            tail_cos=tail_cos,
            tail_sin=tail_sin,
            key_scales=key_scales,
        )

    @property
    def batch_size(self) -> int:
        return int(self.pooled_keys.shape[0])

    @property
    def max_blocks(self) -> int:
        return int(self.pooled_keys.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.pooled_keys.shape[2])

    @property
    def rope_dim(self) -> int | None:
        return None if self.tail_cos is None else int(self.tail_cos.shape[1])

    @property
    def dtype(self) -> torch.dtype:
        return self.pooled_keys.dtype

    @property
    def device(self) -> torch.device:
        return self.pooled_keys.device

    @property
    def num_blocks(self) -> torch.Tensor:
        """Return committed complete block counts ``num_tokens // k_group`` as ``int32[B]``."""
        return torch.div(self.num_tokens, self.k_group, rounding_mode="floor").to(torch.int32)

    @property
    def tail_lengths(self) -> torch.Tensor:
        """Return committed open-group tail lengths ``num_tokens % k_group`` as ``int32[B]``."""
        return torch.remainder(self.num_tokens, self.k_group).to(torch.int32)

    def reset_(self) -> None:
        """Reset committed token counters to zero in place (CUDA/HIP Graph safe)."""
        self.num_tokens.zero_()
