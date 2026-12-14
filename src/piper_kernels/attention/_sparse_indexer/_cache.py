"""Persistent pooled indexer key cache container and storage specifications."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .validation import (
    validate_cache_slice_bounds,
    validate_cache_spec_args,
    validate_cache_tensors,
)

_UNINIT_CACHE_FIELDS = frozenset({"pooled_keys", "key_scales"})


def sparse_indexer_storage_specs(
    batch_size: int,
    max_blocks: int,
    head_dim: int,
    *,
    k_group: int = 4,
    rope_dim: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    tail_dtype: torch.dtype | None = None,
    rope_dtype: torch.dtype | None = None,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return buffer shapes and dtypes required to allocate a ``SparseIndexerKeyCache``.

    Every entry shares leading dimension ``batch_size`` and omits inactive optional fields
    (``tail_*`` when ``k_group == 1`` or ``rope_dim is None``; ``key_scales`` when ``dtype``
    is floating-point), so caller-managed slabs (such as ``piper_loader.PageCache``) can be
    wrapped directly with ``SparseIndexerKeyCache.from_tensors(**views, k_group=k_group)``.
    Remember to call :meth:`SparseIndexerKeyCache.reset_` after fresh uninitialized allocations.
    """
    (
        resolved_batch,
        resolved_blocks,
        resolved_d,
        resolved_k_group,
        resolved_rope,
        resolved_tail_dtype,
        resolved_rope_dtype,
    ) = validate_cache_spec_args(
        batch_size,
        max_blocks,
        head_dim,
        k_group=k_group,
        rope_dim=rope_dim,
        dtype=dtype,
        tail_dtype=tail_dtype,
        rope_dtype=rope_dtype,
    )
    specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        "pooled_keys": ((resolved_batch, resolved_blocks, resolved_d), dtype),
        "num_tokens": ((resolved_batch,), torch.int32),
    }
    if resolved_k_group > 1:
        specs["tail_keys"] = (
            (resolved_batch, resolved_k_group - 1, resolved_d),
            resolved_tail_dtype,
        )
        if resolved_rope is not None:
            specs["tail_cos"] = ((resolved_batch, resolved_rope), resolved_rope_dtype)
            specs["tail_sin"] = ((resolved_batch, resolved_rope), resolved_rope_dtype)
    if dtype is torch.int8:
        specs["key_scales"] = ((resolved_batch, resolved_blocks), torch.float32)
    return specs


@dataclass(frozen=True, slots=True)
class SparseIndexerKeyCache:
    """Caller-owned persistent cache of compressed block-pooled indexer keys and open tails.

    Stores:
    - ``pooled_keys``: ``[batch, max_blocks, head_dim]`` compressed complete-block keys in
      ``float16``, ``bfloat16``, ``float32``, or symmetric per-block ``int8``.
    - ``num_tokens``: non-overlapping strided 1-D ``int32`` ``[batch]`` committed token count per
      sequence. Committed complete blocks equal ``num_tokens // k_group`` and committed
      open-group tail lengths equal ``num_tokens % k_group``.
    - ``tail_keys``: optional ``[batch, k_group - 1, head_dim]`` raw (un-normed, un-rotated)
      floating-point keys of the currently open partial group when ``k_group > 1``.
    - ``tail_cos`` / ``tail_sin``: optional ``[batch, rope_dim]`` group-start rotary embeddings
      for the currently open partial group when ``k_group > 1`` and RoPE is enabled.
    - ``key_scales``: required ``[batch, max_blocks]`` ``float32`` per-block dequantization
      scales when ``pooled_keys.dtype is torch.int8`` (``None`` for floating-point caches).

    Allocation and wrapping are supported on CPU (for host staging), ``meta``, and GPU,
    including interleaved per-slot shared arena views (such as ``piper_loader.PageCache``).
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
    def storage_specs(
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
    ) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """Return buffer shapes and dtypes required to allocate a ``SparseIndexerKeyCache``."""
        return sparse_indexer_storage_specs(
            batch_size,
            max_blocks,
            head_dim,
            k_group=k_group,
            rope_dim=rope_dim,
            dtype=dtype,
            tail_dtype=tail_dtype,
            rope_dtype=rope_dtype,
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
        specs = sparse_indexer_storage_specs(
            batch_size,
            max_blocks,
            head_dim,
            k_group=k_group,
            rope_dim=rope_dim,
            dtype=dtype,
            tail_dtype=tail_dtype,
            rope_dtype=rope_dtype,
        )
        if device is not None and not isinstance(device, (torch.device, str)):
            raise TypeError(f"device must be torch.device, str, or None, got {device!r}")
        target_device = torch.device("cpu" if device is None else device)
        buffers = {
            name: (torch.empty if name in _UNINIT_CACHE_FIELDS else torch.zeros)(
                shape, dtype=field_dtype, device=target_device
            )
            for name, (shape, field_dtype) in specs.items()
        }
        return cls(
            pooled_keys=buffers["pooled_keys"],
            num_tokens=buffers["num_tokens"],
            k_group=k_group,
            tail_keys=buffers.get("tail_keys"),
            tail_cos=buffers.get("tail_cos"),
            tail_sin=buffers.get("tail_sin"),
            key_scales=buffers.get("key_scales"),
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

    def tensors(self) -> dict[str, torch.Tensor]:
        """Return active backing tensors keyed by ``storage_specs`` / ``from_tensors`` names."""
        out: dict[str, torch.Tensor] = {
            "pooled_keys": self.pooled_keys,
            "num_tokens": self.num_tokens,
        }
        if self.tail_keys is not None:
            out["tail_keys"] = self.tail_keys
        if self.tail_cos is not None:
            out["tail_cos"] = self.tail_cos
        if self.tail_sin is not None:
            out["tail_sin"] = self.tail_sin
        if self.key_scales is not None:
            out["key_scales"] = self.key_scales
        return out

    def slice(self, start: int, end: int) -> SparseIndexerKeyCache:
        """Return a zero-copy batch-dimension ``[start:end]`` view of every active cache buffer."""
        resolved_start, resolved_end = validate_cache_slice_bounds(
            start, end, batch=self.pooled_keys.shape[0]
        )
        row_slice = slice(resolved_start, resolved_end)
        return type(self)(
            pooled_keys=self.pooled_keys[row_slice],
            num_tokens=self.num_tokens[row_slice],
            k_group=self.k_group,
            tail_keys=None if self.tail_keys is None else self.tail_keys[row_slice],
            tail_cos=None if self.tail_cos is None else self.tail_cos[row_slice],
            tail_sin=None if self.tail_sin is None else self.tail_sin[row_slice],
            key_scales=None if self.key_scales is None else self.key_scales[row_slice],
        )

    def reset_(self) -> None:
        """Reset committed token counters to zero in place (CUDA/HIP Graph safe)."""
        self.num_tokens.zero_()
