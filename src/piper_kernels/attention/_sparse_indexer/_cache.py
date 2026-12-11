"""Persistent pooled indexer key cache container and metadata validation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._validation import validate_nonnegative_int

type _SymInt = int | torch.SymInt

_SUPPORTED_KEY_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SUPPORTED_POOLED_DTYPES = (*_SUPPORTED_KEY_DTYPES, torch.int8)
_MAX_HEAD_DIM = 256
_INT64_MAX = (1 << 63) - 1


def _require_positive_int(
    value: object,
    *,
    name: str,
    maximum: int = _INT64_MAX,
    allow_symint: bool = False,
) -> _SymInt:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    if isinstance(value, torch.SymInt):
        if not allow_symint:
            raise TypeError(f"{name} must be a concrete Python integer, got SymInt")
        torch._check(value >= 1, lambda: f"{name} must be >= 1")
        torch._check(value <= maximum, lambda: f"{name} must be <= {maximum}")
        return value
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1 or value > maximum:
        raise ValueError(f"{name} must be in [1, {maximum}], got {value}")
    return value


def _require_strided_tensor(tensor: object, *, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.layout is not torch.strided:
        raise ValueError(f"{name} must use strided layout")
    if not torch.compiler.is_compiling() and (tensor.is_neg() or tensor.is_conj()):
        raise ValueError(f"{name} must not use negated or conjugated views")
    return tensor


def _check_last_dim_contiguous(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.ndim > 0 and tensor.shape[-1] > 1 and tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must have a contiguous last dimension, got stride(-1)={tensor.stride(-1)}"
        )


def _check_no_internal_overlap(tensor: torch.Tensor, *, name: str) -> None:
    """Reject aliased/broadcast views (stride 0 on non-singleton dims or overlapping outer dims)."""
    if tensor.numel() == 0 or torch.compiler.is_compiling():
        return
    if any(isinstance(d, torch.SymInt) for d in tensor.shape) or any(
        isinstance(s, torch.SymInt) for s in tensor.stride()
    ):
        return
    # Sort non-singleton dimensions by stride ascending and verify each step clears prior span.
    active = sorted(
        ((int(s), int(d)) for d, s in zip(tensor.shape, tensor.stride(), strict=True) if d > 1),
        key=lambda item: item[0],
    )
    min_next_stride = 1
    for stride_val, dim_size in active:
        if stride_val < min_next_stride:
            raise ValueError(f"{name} must not have overlapping internal strides")
        min_next_stride = stride_val * dim_size


def _tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively test whether two concrete strided tensors share overlapping storage bytes."""
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    if (
        torch.compiler.is_compiling()
        or isinstance(a, FakeTensor)
        or isinstance(b, FakeTensor)
        or a.device.type == "meta"
    ):
        return False
    pa = a.untyped_storage().data_ptr()
    pb = b.untyped_storage().data_ptr()
    if pa == 0 or pb == 0 or pa != pb:
        return False
    ea = a.element_size()
    eb = b.element_size()
    a_start = a.storage_offset() * ea
    b_start = b.storage_offset() * eb
    a_span = sum((s - 1) * st for s, st in zip(a.shape, a.stride(), strict=True) if s > 0) * ea + ea
    b_span = sum((s - 1) * st for s, st in zip(b.shape, b.stride(), strict=True) if s > 0) * eb + eb
    return bool(a_start < b_start + b_span and b_start < a_start + a_span)


def _check_disjoint_tensors(named_tensors: tuple[tuple[str, torch.Tensor | None], ...]) -> None:
    present = [(name, tensor) for name, tensor in named_tensors if tensor is not None]
    for i in range(len(present)):
        name_a, tensor_a = present[i]
        for j in range(i + 1, len(present)):
            name_b, tensor_b = present[j]
            if _tensors_may_overlap(tensor_a, tensor_b):
                raise ValueError(f"{name_a} and {name_b} must not overlap in storage")


def _validate_key_scales(
    key_scales: torch.Tensor | None,
    *,
    is_int8: bool,
    batch: _SymInt,
    max_blocks: _SymInt,
    device: torch.device,
) -> None:
    if not is_int8:
        if key_scales is not None:
            raise ValueError("key_scales is only valid when pooled_keys has dtype int8")
        return
    if key_scales is None:
        raise ValueError("key_scales is required when pooled_keys has dtype int8")
    checked = _require_strided_tensor(key_scales, name="key_scales")
    if checked.device != device:
        raise ValueError(f"key_scales must be on {device}, got {checked.device}")
    if checked.dtype is not torch.float32:
        raise ValueError(f"key_scales must have dtype float32, got {checked.dtype}")
    expected_shape = (batch, max_blocks)
    if tuple(checked.shape) != expected_shape:
        raise ValueError(f"key_scales must have shape {expected_shape}, got {tuple(checked.shape)}")
    _check_last_dim_contiguous(checked, name="key_scales")
    _check_no_internal_overlap(checked, name="key_scales")


def _check_tail_device_dtype(
    checked: torch.Tensor,
    *,
    device: torch.device,
    pooled_dtype: torch.dtype,
) -> None:
    if checked.device != device:
        raise ValueError(f"tail_keys must be on {device}, got {checked.device}")
    if pooled_dtype is torch.int8:
        if checked.dtype not in _SUPPORTED_KEY_DTYPES:
            raise ValueError(
                "tail_keys must have dtype float16, bfloat16, or float32 when pooled_keys "
                f"is int8, got {checked.dtype}"
            )
    elif checked.dtype is not pooled_dtype:
        raise ValueError(
            f"tail_keys must match pooled_keys device ({device}) and dtype ({pooled_dtype}), "
            f"got {checked.device}, {checked.dtype}"
        )


def _validate_tail_keys(
    tail_keys: torch.Tensor | None,
    *,
    k_group: int,
    batch: _SymInt,
    head_dim: _SymInt,
    device: torch.device,
    pooled_dtype: torch.dtype,
) -> None:
    if k_group > 1:
        if tail_keys is None:
            raise ValueError("tail_keys is required when k_group > 1")
        checked = _require_strided_tensor(tail_keys, name="tail_keys")
        _check_tail_device_dtype(checked, device=device, pooled_dtype=pooled_dtype)
        expected_tail = (batch, k_group - 1, head_dim)
        if tuple(checked.shape) != expected_tail:
            raise ValueError(
                f"tail_keys must have shape {expected_tail}, got {tuple(checked.shape)}"
            )
        _check_last_dim_contiguous(checked, name="tail_keys")
        _check_no_internal_overlap(checked, name="tail_keys")
    elif tail_keys is not None:
        checked = _require_strided_tensor(tail_keys, name="tail_keys")
        _check_tail_device_dtype(checked, device=device, pooled_dtype=pooled_dtype)
        if tuple(checked.shape) != (batch, 0, head_dim):
            raise ValueError(
                f"tail_keys must have shape ({batch}, 0, {head_dim}) when k_group == 1, "
                f"got {tuple(checked.shape)}"
            )


def _validate_tail_rope(
    tail_cos: torch.Tensor | None,
    tail_sin: torch.Tensor | None,
    *,
    batch: _SymInt,
    head_dim: _SymInt,
    device: torch.device,
) -> None:
    if (tail_cos is None) != (tail_sin is None):
        raise ValueError("tail_cos and tail_sin must both be provided or both omitted")
    if tail_cos is None or tail_sin is None:
        return
    cos = _require_strided_tensor(tail_cos, name="tail_cos")
    sin = _require_strided_tensor(tail_sin, name="tail_sin")
    if cos.device != device or sin.device != device:
        raise ValueError(f"tail_cos and tail_sin must be on {device}")
    if cos.dtype not in _SUPPORTED_KEY_DTYPES or sin.dtype is not cos.dtype:
        raise ValueError(
            f"tail_cos and tail_sin must share dtype in float16/bfloat16/float32, "
            f"got {cos.dtype} and {sin.dtype}"
        )
    if cos.ndim != 2 or cos.shape[0] != batch:
        raise ValueError(f"tail_cos must have shape [{batch}, rope_dim], got {tuple(cos.shape)}")
    if tuple(sin.shape) != tuple(cos.shape):
        raise ValueError(
            f"tail_sin shape {tuple(sin.shape)} must match tail_cos {tuple(cos.shape)}"
        )
    rope_dim = cos.shape[1]
    if not isinstance(rope_dim, torch.SymInt) and (
        rope_dim < 2 or rope_dim % 2 != 0 or rope_dim > head_dim
    ):
        raise ValueError(f"rope_dim must be an even integer in [2, {head_dim}], got {rope_dim}")
    _check_last_dim_contiguous(cos, name="tail_cos")
    _check_last_dim_contiguous(sin, name="tail_sin")
    _check_no_internal_overlap(cos, name="tail_cos")
    _check_no_internal_overlap(sin, name="tail_sin")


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
        k_group = _require_positive_int(self.k_group, name="k_group")
        assert isinstance(k_group, int)
        pooled = _require_strided_tensor(self.pooled_keys, name="pooled_keys")
        num_tokens = _require_strided_tensor(self.num_tokens, name="num_tokens")

        if pooled.ndim != 3:
            raise ValueError(
                f"pooled_keys must have shape [batch, max_blocks, head_dim], "
                f"got {tuple(pooled.shape)}"
            )
        if pooled.dtype not in _SUPPORTED_POOLED_DTYPES:
            raise ValueError(
                f"pooled_keys dtype must be float16, bfloat16, float32, or int8, got {pooled.dtype}"
            )
        _check_last_dim_contiguous(pooled, name="pooled_keys")
        _check_no_internal_overlap(pooled, name="pooled_keys")

        batch, max_blocks, head_dim = pooled.shape
        if not isinstance(head_dim, torch.SymInt) and (head_dim < 1 or head_dim > _MAX_HEAD_DIM):
            raise ValueError(
                f"pooled_keys head_dim must be in [1, {_MAX_HEAD_DIM}], got {head_dim}"
            )

        device = pooled.device
        if num_tokens.device != device:
            raise ValueError(f"num_tokens must be on {device}, got {num_tokens.device}")
        if num_tokens.dtype is not torch.int32:
            raise ValueError(f"num_tokens must have dtype int32, got {num_tokens.dtype}")
        if num_tokens.ndim != 1 or num_tokens.shape[0] != batch:
            raise ValueError(
                f"num_tokens must have shape ({batch},), got {tuple(num_tokens.shape)}"
            )
        if not num_tokens.is_contiguous():
            raise ValueError("num_tokens must be contiguous")

        _validate_key_scales(
            self.key_scales,
            is_int8=pooled.dtype is torch.int8,
            batch=batch,
            max_blocks=max_blocks,
            device=device,
        )
        _validate_tail_keys(
            self.tail_keys,
            k_group=k_group,
            batch=batch,
            head_dim=head_dim,
            device=device,
            pooled_dtype=pooled.dtype,
        )
        _validate_tail_rope(
            self.tail_cos,
            self.tail_sin,
            batch=batch,
            head_dim=head_dim,
            device=device,
        )
        _check_disjoint_tensors(
            (
                ("pooled_keys", pooled),
                ("num_tokens", num_tokens),
                ("tail_keys", self.tail_keys),
                ("tail_cos", self.tail_cos),
                ("tail_sin", self.tail_sin),
                ("key_scales", self.key_scales),
            )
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
        batch_size = validate_nonnegative_int(
            batch_size, "SparseIndexerKeyCache batch_size must be a nonnegative integer"
        )
        max_blocks = validate_nonnegative_int(
            max_blocks, "SparseIndexerKeyCache max_blocks must be a nonnegative integer"
        )
        resolved_d = _require_positive_int(head_dim, name="head_dim", maximum=_MAX_HEAD_DIM)
        assert isinstance(resolved_d, int)
        resolved_k_group = _require_positive_int(k_group, name="k_group")
        assert isinstance(resolved_k_group, int)
        if dtype not in _SUPPORTED_POOLED_DTYPES:
            raise ValueError(f"dtype must be float16, bfloat16, float32, or int8, got {dtype}")
        is_int8 = dtype is torch.int8
        if is_int8:
            resolved_tail_dtype = torch.bfloat16 if tail_dtype is None else tail_dtype
            if resolved_tail_dtype not in _SUPPORTED_KEY_DTYPES:
                raise ValueError(
                    f"tail_dtype must be float16, bfloat16, or float32, got {resolved_tail_dtype}"
                )
        else:
            if tail_dtype is not None and tail_dtype is not dtype:
                raise ValueError(
                    f"tail_dtype ({tail_dtype}) must match floating-point dtype ({dtype})"
                )
            resolved_tail_dtype = dtype
        resolved_rope_dtype = resolved_tail_dtype if rope_dtype is None else rope_dtype
        if resolved_rope_dtype not in _SUPPORTED_KEY_DTYPES:
            raise ValueError(
                f"rope_dtype must be float16, bfloat16, or float32, got {resolved_rope_dtype}"
            )

        if device is not None and not isinstance(device, (torch.device, str)):
            raise TypeError(f"device must be torch.device, str, or None, got {device!r}")
        target_device = torch.device("cpu" if device is None else device)
        pooled_keys = torch.empty(
            (batch_size, max_blocks, resolved_d), dtype=dtype, device=target_device
        )
        key_scales = (
            torch.empty((batch_size, max_blocks), dtype=torch.float32, device=target_device)
            if is_int8
            else None
        )
        num_tokens = torch.zeros((batch_size,), dtype=torch.int32, device=target_device)
        tail_keys = (
            torch.zeros(
                (batch_size, resolved_k_group - 1, resolved_d),
                dtype=resolved_tail_dtype,
                device=target_device,
            )
            if resolved_k_group > 1
            else None
        )
        tail_cos: torch.Tensor | None = None
        tail_sin: torch.Tensor | None = None
        if rope_dim is not None and resolved_k_group > 1:
            resolved_rope = _require_positive_int(rope_dim, name="rope_dim", maximum=resolved_d)
            assert isinstance(resolved_rope, int)
            if resolved_rope < 2 or resolved_rope % 2 != 0:
                raise ValueError(
                    f"rope_dim must be an even integer in [2, {resolved_d}], got {resolved_rope}"
                )
            tail_cos = torch.zeros(
                (batch_size, resolved_rope), dtype=resolved_rope_dtype, device=target_device
            )
            tail_sin = torch.zeros(
                (batch_size, resolved_rope), dtype=resolved_rope_dtype, device=target_device
            )
        elif rope_dim is not None:
            resolved_rope = _require_positive_int(rope_dim, name="rope_dim", maximum=resolved_d)
            assert isinstance(resolved_rope, int)
            if resolved_rope < 2 or resolved_rope % 2 != 0:
                raise ValueError(
                    f"rope_dim must be an even integer in [2, {resolved_d}], got {resolved_rope}"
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
