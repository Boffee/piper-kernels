"""Pure-Python compile-safe metadata validation for sparse indexer ops and key caches."""

from __future__ import annotations

import torch

from piper_kernels._rms_norm.validation import Norm, validate_norm_instance
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    INT64_MAX,
    require_int_in_range,
    require_strided,
    tensors_may_overlap,
    validate_nonnegative_int,
    validate_positive_finite_float,
)

type _SymInt = int | torch.SymInt

SUPPORTED_KEY_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)
SUPPORTED_POOLED_DTYPES: tuple[torch.dtype, ...] = (*SUPPORTED_KEY_DTYPES, torch.int8)
MAX_HEAD_DIM = 256


def require_bool(value: object, *, name: str) -> bool:
    """Validate that ``value`` is a Python ``bool``."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def normalize_optional_window(value: int | None, *, name: str) -> int:
    """Normalize an optional nonnegative window bound to ``-1`` (unlimited) or ``>= 0``."""
    if value is None:
        return -1
    return validate_nonnegative_int(value, f"{name} must be a nonnegative integer or None")


def _require_positive_int(
    value: object,
    *,
    name: str,
    maximum: int = INT64_MAX,
    allow_symint: bool = False,
) -> int:
    return require_int_in_range(
        value,
        name=name,
        minimum=1,
        maximum=maximum,
        allow_symint=allow_symint,
    )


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


def _check_disjoint_tensors(named_tensors: tuple[tuple[str, torch.Tensor | None], ...]) -> None:
    present = [(name, tensor) for name, tensor in named_tensors if tensor is not None]
    for i in range(len(present)):
        name_a, tensor_a = present[i]
        for j in range(i + 1, len(present)):
            name_b, tensor_b = present[j]
            if tensors_may_overlap(tensor_a, tensor_b):
                raise ValueError(f"{name_a} and {name_b} must not overlap in storage")


def _check_mutable_tensor(tensor: torch.Tensor, *, name: str) -> None:
    if (
        not torch.compiler.is_compiling()
        and tensor.is_inference()
        and not torch.is_inference_mode_enabled()
    ):
        raise RuntimeError(
            f"Inplace update to inference tensor {name} outside InferenceMode is not allowed."
        )


def _validate_int32_1d(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    length: _SymInt,
    require_contiguous: bool = True,
) -> None:
    require_strided(tensor, name=name)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype is not torch.int32:
        raise ValueError(f"{name} must have dtype int32, got {tensor.dtype}")
    if tensor.ndim != 1 or tensor.shape[0] != length:
        raise ValueError(f"{name} must have shape ({length},), got {tuple(tensor.shape)}")
    if require_contiguous and not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_key_scales(
    key_scales: torch.Tensor | None,
    *,
    is_int8: bool,
    batch: _SymInt,
    max_blocks: _SymInt,
    device: torch.device,
    key_name: str = "pooled_keys",
    require_no_overlap: bool = True,
) -> None:
    if not is_int8:
        if key_scales is not None:
            raise ValueError(f"key_scales is only valid when {key_name} has dtype int8")
        return
    if key_scales is None:
        raise ValueError(f"key_scales is required when {key_name} has dtype int8")
    checked = require_strided(key_scales, name="key_scales")
    if checked.device != device:
        raise ValueError(f"key_scales must be on {device}, got {checked.device}")
    if checked.dtype is not torch.float32:
        raise ValueError(f"key_scales must have dtype float32, got {checked.dtype}")
    expected_shape = (batch, max_blocks)
    if tuple(checked.shape) != expected_shape:
        raise ValueError(f"key_scales must have shape {expected_shape}, got {tuple(checked.shape)}")
    _check_last_dim_contiguous(checked, name="key_scales")
    if require_no_overlap:
        _check_no_internal_overlap(checked, name="key_scales")


def _validate_rope_pair(
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    cos_name: str,
    sin_name: str,
    batch_choices: tuple[_SymInt, ...],
    dim1: _SymInt,
    head_dim: _SymInt,
    device: torch.device,
    require_no_overlap: bool,
) -> _SymInt | None:
    if (cos is None) != (sin is None):
        raise ValueError(f"{cos_name} and {sin_name} must both be provided or both omitted")
    if cos is None or sin is None:
        return None
    checked_cos = require_strided(cos, name=cos_name)
    checked_sin = require_strided(sin, name=sin_name)
    if checked_cos.device != device or checked_sin.device != device:
        raise ValueError(f"{cos_name} and {sin_name} must be on {device}")
    if checked_cos.dtype not in SUPPORTED_KEY_DTYPES or checked_sin.dtype is not checked_cos.dtype:
        raise ValueError(
            f"{cos_name} and {sin_name} must share dtype in float16/bfloat16/float32, "
            f"got {checked_cos.dtype} and {checked_sin.dtype}"
        )
    if (
        checked_cos.ndim != 3
        or checked_cos.shape[0] not in batch_choices
        or checked_cos.shape[1] != dim1
    ):
        batch_desc = (
            f"{batch_choices[0]}"
            if len(batch_choices) == 1
            else f"{batch_choices[0]} or {batch_choices[1]}"
        )
        raise ValueError(
            f"{cos_name} must have shape [{batch_desc}, {dim1}, rope_dim], "
            f"got {tuple(checked_cos.shape)}"
        )
    if tuple(checked_sin.shape) != tuple(checked_cos.shape):
        raise ValueError(
            f"{sin_name} shape {tuple(checked_sin.shape)} must match "
            f"{cos_name} {tuple(checked_cos.shape)}"
        )
    rope_dim = checked_cos.shape[2]
    if not isinstance(rope_dim, torch.SymInt) and (
        rope_dim < 2 or rope_dim % 2 != 0 or rope_dim > head_dim
    ):
        raise ValueError(f"rope_dim must be an even integer in [2, {head_dim}], got {rope_dim}")
    _check_last_dim_contiguous(checked_cos, name=cos_name)
    _check_last_dim_contiguous(checked_sin, name=sin_name)
    if require_no_overlap:
        _check_no_internal_overlap(checked_cos, name=cos_name)
        _check_no_internal_overlap(checked_sin, name=sin_name)
    return rope_dim


def _check_tail_device_dtype(
    checked: torch.Tensor,
    *,
    device: torch.device,
    pooled_dtype: torch.dtype,
) -> None:
    if checked.device != device:
        raise ValueError(f"tail_keys must be on {device}, got {checked.device}")
    if pooled_dtype is torch.int8:
        if checked.dtype not in SUPPORTED_KEY_DTYPES:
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
    block_tokens: int,
    batch: _SymInt,
    head_dim: _SymInt,
    device: torch.device,
    pooled_dtype: torch.dtype,
) -> int:
    if block_tokens > 1:
        if tail_keys is None:
            raise ValueError("tail_keys is required when block_tokens > 1")
        checked = require_strided(tail_keys, name="tail_keys")
        _check_tail_device_dtype(checked, device=device, pooled_dtype=pooled_dtype)
        if checked.ndim != 3 or checked.shape[0] != batch or checked.shape[2] != head_dim:
            raise ValueError(
                f"tail_keys must have shape ({batch}, tail_ring_size, {head_dim}), "
                f"got {tuple(checked.shape)}"
            )
        ring_size = checked.shape[1]
        if not isinstance(ring_size, torch.SymInt) and (
            ring_size < block_tokens or ring_size % block_tokens != 0
        ):
            raise ValueError(
                f"tail_keys ring size must be a positive multiple of block_tokens "
                f"({block_tokens}), got {ring_size}"
            )
        _check_last_dim_contiguous(checked, name="tail_keys")
        _check_no_internal_overlap(checked, name="tail_keys")
        return int(ring_size) if not isinstance(ring_size, torch.SymInt) else ring_size
    if tail_keys is not None:
        checked = require_strided(tail_keys, name="tail_keys")
        _check_tail_device_dtype(checked, device=device, pooled_dtype=pooled_dtype)
        if tuple(checked.shape) != (batch, 0, head_dim):
            raise ValueError(
                f"tail_keys must have shape ({batch}, 0, {head_dim}) when block_tokens == 1, "
                f"got {tuple(checked.shape)}"
            )
    return 0


def validate_cache_tensors(
    pooled_keys: torch.Tensor,
    *,
    block_tokens: int,
    tail_keys: torch.Tensor | None,
    tail_cos: torch.Tensor | None,
    tail_sin: torch.Tensor | None,
    key_scales: torch.Tensor | None,
) -> None:
    """Validate all storage, layout, dtype, and aliasing invariants for a key cache."""
    resolved_block_tokens = _require_positive_int(block_tokens, name="block_tokens")
    assert isinstance(resolved_block_tokens, int)
    pooled = require_strided(pooled_keys, name="pooled_keys")

    if pooled.ndim != 3:
        raise ValueError(
            f"pooled_keys must have shape [batch, max_blocks, head_dim], got {tuple(pooled.shape)}"
        )
    if pooled.dtype not in SUPPORTED_POOLED_DTYPES:
        raise ValueError(
            f"pooled_keys dtype must be float16, bfloat16, float32, or int8, got {pooled.dtype}"
        )
    _check_last_dim_contiguous(pooled, name="pooled_keys")
    _check_no_internal_overlap(pooled, name="pooled_keys")

    batch, max_blocks, head_dim = pooled.shape
    if not isinstance(head_dim, torch.SymInt) and (head_dim < 1 or head_dim > MAX_HEAD_DIM):
        raise ValueError(f"pooled_keys head_dim must be in [1, {MAX_HEAD_DIM}], got {head_dim}")

    device = pooled.device
    _validate_key_scales(
        key_scales,
        is_int8=pooled.dtype is torch.int8,
        batch=batch,
        max_blocks=max_blocks,
        device=device,
    )
    tail_ring_size = _validate_tail_keys(
        tail_keys,
        block_tokens=resolved_block_tokens,
        batch=batch,
        head_dim=head_dim,
        device=device,
        pooled_dtype=pooled.dtype,
    )
    _validate_rope_pair(
        tail_cos,
        tail_sin,
        cos_name="tail_cos",
        sin_name="tail_sin",
        batch_choices=(batch,),
        dim1=tail_ring_size // resolved_block_tokens if resolved_block_tokens > 1 else 0,
        head_dim=head_dim,
        device=device,
        require_no_overlap=True,
    )
    _check_disjoint_tensors(
        (
            ("pooled_keys", pooled),
            ("tail_keys", tail_keys),
            ("tail_cos", tail_cos),
            ("tail_sin", tail_sin),
            ("key_scales", key_scales),
        )
    )


def validate_cache_spec_args(
    batch_size: int,
    max_blocks: int,
    head_dim: int,
    *,
    block_tokens: int,
    tail_ring_size: int | None,
    rope_dim: int | None,
    dtype: torch.dtype,
    tail_dtype: torch.dtype | None,
    rope_dtype: torch.dtype | None,
) -> tuple[int, int, int, int, int, int | None, torch.dtype, torch.dtype]:
    """Validate arguments to ``sparse_indexer_storage_specs`` / ``SparseIndexerKeyCache.empty``."""
    resolved_batch = validate_nonnegative_int(
        batch_size, "SparseIndexerKeyCache batch_size must be a nonnegative integer"
    )
    resolved_blocks = validate_nonnegative_int(
        max_blocks, "SparseIndexerKeyCache max_blocks must be a nonnegative integer"
    )
    resolved_d = _require_positive_int(head_dim, name="head_dim", maximum=MAX_HEAD_DIM)
    assert isinstance(resolved_d, int)
    resolved_block_tokens = _require_positive_int(block_tokens, name="block_tokens")
    assert isinstance(resolved_block_tokens, int)

    if tail_ring_size is None:
        resolved_ring_size = resolved_block_tokens if resolved_block_tokens > 1 else 0
    else:
        checked_ring = _require_positive_int(tail_ring_size, name="tail_ring_size")
        assert isinstance(checked_ring, int)
        if resolved_block_tokens > 1 and (
            checked_ring < resolved_block_tokens or checked_ring % resolved_block_tokens != 0
        ):
            raise ValueError(
                f"tail_ring_size must be a positive multiple of block_tokens "
                f"({resolved_block_tokens}), got {checked_ring}"
            )
        resolved_ring_size = checked_ring if resolved_block_tokens > 1 else 0

    if dtype not in SUPPORTED_POOLED_DTYPES:
        raise ValueError(f"dtype must be float16, bfloat16, float32, or int8, got {dtype}")
    if dtype is torch.int8:
        resolved_tail_dtype = torch.bfloat16 if tail_dtype is None else tail_dtype
        if resolved_tail_dtype not in SUPPORTED_KEY_DTYPES:
            raise ValueError(
                f"tail_dtype must be float16, bfloat16, or float32, got {resolved_tail_dtype}"
            )
    else:
        if tail_dtype is not None and tail_dtype is not dtype:
            raise ValueError(f"tail_dtype ({tail_dtype}) must match floating-point dtype ({dtype})")
        resolved_tail_dtype = dtype

    resolved_rope_dtype = resolved_tail_dtype if rope_dtype is None else rope_dtype
    if resolved_rope_dtype not in SUPPORTED_KEY_DTYPES:
        raise ValueError(
            f"rope_dtype must be float16, bfloat16, or float32, got {resolved_rope_dtype}"
        )

    resolved_rope: int | None = None
    if rope_dim is not None:
        checked_rope = _require_positive_int(rope_dim, name="rope_dim", maximum=resolved_d)
        assert isinstance(checked_rope, int)
        if checked_rope < 2 or checked_rope % 2 != 0:
            raise ValueError(
                f"rope_dim must be an even integer in [2, {resolved_d}], got {checked_rope}"
            )
        resolved_rope = checked_rope

    return (
        resolved_batch,
        resolved_blocks,
        resolved_d,
        resolved_block_tokens,
        resolved_ring_size,
        resolved_rope,
        resolved_tail_dtype,
        resolved_rope_dtype,
    )


def validate_cache_slice_bounds(
    start: int,
    end: int,
    *,
    batch: _SymInt,
) -> tuple[int, int]:
    """Validate batch-dimension ``[start:end]`` bounds for ``SparseIndexerKeyCache.slice``."""
    resolved_start = validate_nonnegative_int(
        start, "SparseIndexerKeyCache.slice start must be a nonnegative integer"
    )
    resolved_end = validate_nonnegative_int(
        end, "SparseIndexerKeyCache.slice end must be a nonnegative integer"
    )
    if (
        torch.compiler.is_compiling()
        or isinstance(resolved_start, torch.SymInt)
        or isinstance(resolved_end, torch.SymInt)
        or isinstance(batch, torch.SymInt)
    ):
        torch._check(
            resolved_start <= resolved_end,
            lambda: "SparseIndexerKeyCache.slice requires start <= end",
        )
        torch._check(
            resolved_end <= batch,
            lambda: "SparseIndexerKeyCache.slice end must be <= batch_size",
        )
    else:
        if resolved_start > resolved_end:
            raise ValueError(
                f"SparseIndexerKeyCache.slice requires start <= end, "
                f"got start={resolved_start}, end={resolved_end}"
            )
        if resolved_end > batch:
            raise ValueError(
                f"SparseIndexerKeyCache.slice end ({resolved_end}) exceeds batch_size ({batch})"
            )
    return resolved_start, resolved_end


def supports_sparse_indexer_target(device: torch.device) -> bool:
    """Return True when ``device``'s accelerator target supports native sparse indexer kernels."""
    return device.type == "cuda" and AcceleratorTarget.from_device(device).is_supported


def require_supported_sparse_indexer_device(
    device: torch.device,
    *,
    operator: str,
    check_target: bool,
) -> None:
    """Reject CPU and unsupported GPU targets before allocating or mutating."""
    if device.type not in ("cuda", "meta") or (
        check_target and device.type == "cuda" and not supports_sparse_indexer_target(device)
    ):
        raise ValueError(f"{operator} requires a supported CUDA or ROCm GPU, got {device}")


def validate_topk_inputs(  # noqa: C901, PLR0912, PLR0913, PLR0915, PLR0917
    query: torch.Tensor,
    key: torch.Tensor,
    top_k: int,
    head_weights: torch.Tensor | None,
    block_tokens: _SymInt,
    scale: float | None,
    is_causal: bool,
    window_left: _SymInt,
    window_right: _SymInt,
    query_offsets: torch.Tensor | None,
    query_offset_scalar: int,
    num_key_blocks: torch.Tensor | None,
    return_open_tail: bool,
    key_scales: torch.Tensor | None,
    *,
    check_target: bool,
) -> float:
    """Validate all metadata, shapes, dtypes, and scalar controls for ``sparse_indexer_topk``."""
    require_strided(query, name="query")
    require_strided(key, name="key")
    if query.ndim != 4:
        raise ValueError(
            f"query must have shape [batch, seq_q, h_idx, d_idx], got {tuple(query.shape)}"
        )
    if query.dtype not in SUPPORTED_KEY_DTYPES:
        raise ValueError(f"query dtype must be float16, bfloat16, or float32, got {query.dtype}")
    _check_last_dim_contiguous(query, name="query")

    batch, seq_q, h_idx, d_idx = query.shape
    device = query.device
    if isinstance(h_idx, torch.SymInt):
        torch._check(h_idx >= 1, lambda: "query h_idx must be >= 1")
    elif h_idx < 1:
        raise ValueError(f"query h_idx must be >= 1, got {h_idx}")
    if isinstance(d_idx, torch.SymInt):
        torch._check(d_idx >= 1, lambda: "query d_idx must be >= 1")
        torch._check(d_idx <= MAX_HEAD_DIM, lambda: f"query d_idx must be <= {MAX_HEAD_DIM}")
    elif d_idx < 1 or d_idx > MAX_HEAD_DIM:
        raise ValueError(f"query d_idx must be in [1, {MAX_HEAD_DIM}], got {d_idx}")

    if key.ndim != 3:
        raise ValueError(f"key must have shape [batch, k_blocks, d_idx], got {tuple(key.shape)}")
    if key.device != device:
        raise ValueError(f"key must match query device ({device}), got {key.device}")
    if key.shape[0] != batch or key.shape[2] != d_idx:
        raise ValueError(
            f"key shape {tuple(key.shape)} must match query batch ({batch}) and d_idx ({d_idx})"
        )
    is_int8_key = key.dtype is torch.int8
    if not is_int8_key and key.dtype is not query.dtype:
        raise ValueError(
            f"key must match query device ({device}) and dtype ({query.dtype}), "
            f"got {key.device}, {key.dtype}"
        )
    _validate_key_scales(
        key_scales,
        is_int8=is_int8_key,
        batch=batch,
        max_blocks=key.shape[1],
        device=device,
        key_name="key",
        require_no_overlap=False,
    )
    _check_last_dim_contiguous(key, name="key")

    if head_weights is not None:
        require_strided(head_weights, name="head_weights")
        if head_weights.device != device:
            raise ValueError(f"head_weights must be on {device}, got {head_weights.device}")
        if head_weights.dtype not in SUPPORTED_KEY_DTYPES:
            raise ValueError(
                f"head_weights dtype must be float16, bfloat16, or float32, "
                f"got {head_weights.dtype}"
            )
        if tuple(head_weights.shape) != (batch, seq_q, h_idx):
            raise ValueError(
                f"head_weights must have shape {(batch, seq_q, h_idx)}, "
                f"got {tuple(head_weights.shape)}"
            )

    validate_nonnegative_int(top_k, "sparse_indexer_topk top_k must be a nonnegative integer")
    _require_positive_int(block_tokens, name="block_tokens", allow_symint=True)
    require_bool(is_causal, name="is_causal")
    require_bool(return_open_tail, name="return_open_tail")

    for bound_name, bound_val in (("window_left", window_left), ("window_right", window_right)):
        if isinstance(bound_val, bool):
            raise TypeError(f"{bound_name} must be an integer, got bool")
        if isinstance(bound_val, torch.SymInt):
            torch._check(bound_val >= -1, lambda name=bound_name: f"{name} must be >= -1")
            torch._check(
                bound_val <= INT64_MAX,
                lambda name=bound_name: f"{name} must be <= {INT64_MAX}",
            )
        elif not isinstance(bound_val, int):
            raise TypeError(f"{bound_name} must be an integer, got {type(bound_val).__name__}")
        elif bound_val < -1 or bound_val > INT64_MAX:
            raise ValueError(f"{bound_name} must be >= -1, got {bound_val}")

    validate_nonnegative_int(
        query_offset_scalar,
        "sparse_indexer_topk query_offset must be a nonnegative integer",
    )
    if query_offsets is not None:
        _validate_int32_1d(query_offsets, name="query_offset", device=device, length=batch)
    if num_key_blocks is not None:
        _validate_int32_1d(num_key_blocks, name="num_key_blocks", device=device, length=batch)

    resolved_scale = (
        float(d_idx) ** -0.5
        if scale is None
        else validate_positive_finite_float(
            scale, "sparse_indexer_topk scale must be finite and positive"
        )
    )

    require_supported_sparse_indexer_device(
        device, operator="sparse_indexer_topk", check_target=check_target
    )
    return resolved_scale


def _validate_norm_1d(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    head_dim: int,
) -> None:
    require_strided(tensor, name=name)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in SUPPORTED_KEY_DTYPES:
        raise ValueError(f"{name} dtype must be float16, bfloat16, or float32, got {tensor.dtype}")
    if tensor.ndim != 1 or tensor.shape[0] != head_dim:
        raise ValueError(f"{name} must have shape ({head_dim},), got {tuple(tensor.shape)}")
    _check_last_dim_contiguous(tensor, name=name)


def validate_update_keys_inputs(  # noqa: C901, PLR0912, PLR0913, PLR0915
    raw_keys: torch.Tensor,
    *,
    pooled_keys: torch.Tensor,
    block_tokens: int,
    tail_keys: torch.Tensor | None,
    tail_cos: torch.Tensor | None,
    tail_sin: torch.Tensor | None,
    key_scales: torch.Tensor | None,
    start_pos: int | torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    norm: Norm | None,
) -> tuple[torch.Tensor | None, int, Norm | None]:
    """Validate all inputs, storage disjointness, and mutability for key compression updates."""
    require_strided(raw_keys, name="raw_keys")

    resolved_norm = (
        None
        if norm is None
        else validate_norm_instance(
            norm,
            operator="update_sparse_indexer_keys_",
            allowed_names=("rms", "layer"),
            allow_gate=False,
        )
    )
    norm_weight = None if resolved_norm is None else resolved_norm._weight
    norm_bias = None if resolved_norm is None else resolved_norm._bias

    device = pooled_keys.device
    batch = int(pooled_keys.shape[0])
    head_dim = int(pooled_keys.shape[2])
    cache_dtype = pooled_keys.dtype

    if raw_keys.ndim != 3:
        raise ValueError(
            f"raw_keys must have shape [batch, seq_len, head_dim], got {tuple(raw_keys.shape)}"
        )
    if raw_keys.device != device:
        raise ValueError(f"raw_keys must match cache device ({device}), got {raw_keys.device}")
    if cache_dtype is torch.int8:
        if raw_keys.dtype not in SUPPORTED_KEY_DTYPES:
            raise ValueError(
                "raw_keys must have dtype float16, bfloat16, or float32 when cache.dtype is "
                f"int8, got {raw_keys.dtype}"
            )
        if tail_keys is not None and raw_keys.dtype is not tail_keys.dtype:
            raise ValueError(
                f"raw_keys dtype ({raw_keys.dtype}) must match cache.tail_keys dtype "
                f"({tail_keys.dtype})"
            )
    elif raw_keys.dtype is not cache_dtype:
        raise ValueError(
            f"raw_keys must match cache device ({device}) and dtype ({cache_dtype}), "
            f"got {raw_keys.device}, {raw_keys.dtype}"
        )
    if raw_keys.shape[0] != batch or raw_keys.shape[2] != head_dim:
        raise ValueError(
            f"raw_keys shape {tuple(raw_keys.shape)} must match cache batch ({batch}) and "
            f"head_dim ({head_dim})"
        )
    _check_last_dim_contiguous(raw_keys, name="raw_keys")
    seq_len = raw_keys.shape[1]

    start_pos_tensor: torch.Tensor | None = None
    start_pos_scalar = 0
    if isinstance(start_pos, torch.Tensor):
        _validate_int32_1d(
            start_pos, name="start_pos", device=device, length=batch, require_contiguous=False
        )
        start_pos_tensor = start_pos
    else:
        start_pos_scalar = validate_nonnegative_int(
            start_pos,
            "update_sparse_indexer_keys_ start_pos must be a nonnegative integer or int32 Tensor",
        )

    rope_dim = _validate_rope_pair(
        cos,
        sin,
        cos_name="cos",
        sin_name="sin",
        batch_choices=(1, batch),
        dim1=seq_len,
        head_dim=head_dim,
        device=device,
        require_no_overlap=False,
    )
    if rope_dim is not None and cos is not None and block_tokens > 1:
        if tail_cos is None or tail_sin is None:
            raise ValueError(
                "cache.tail_cos and cache.tail_sin are required when cos/sin are provided "
                "with block_tokens > 1"
            )
        cache_rope_dim = int(tail_cos.shape[2])
        if tail_cos.shape[2] != rope_dim:
            raise ValueError(
                f"cos rope_dim ({rope_dim}) must match cache.rope_dim ({cache_rope_dim})"
            )
        if tail_cos.dtype is not cos.dtype:
            raise ValueError(
                f"cos dtype ({cos.dtype}) must match cache.tail_cos dtype ({tail_cos.dtype})"
            )

    if norm_weight is not None:
        _validate_norm_1d(norm_weight, name="norm.weight", device=device, head_dim=head_dim)
    if norm_bias is not None:
        _validate_norm_1d(norm_bias, name="norm.bias", device=device, head_dim=head_dim)

    mutated: list[tuple[str, torch.Tensor]] = [("cache.pooled_keys", pooled_keys)]
    if key_scales is not None:
        mutated.append(("cache.key_scales", key_scales))
    if block_tokens > 1 and tail_keys is not None:
        mutated.append(("cache.tail_keys", tail_keys))
        if cos is not None and tail_cos is not None and tail_sin is not None:
            mutated.append(("cache.tail_cos", tail_cos))
            mutated.append(("cache.tail_sin", tail_sin))

    for mut_name, mut_tensor in mutated:
        _check_mutable_tensor(mut_tensor, name=mut_name)
        for in_name, in_tensor in (
            ("raw_keys", raw_keys),
            ("start_pos", start_pos_tensor),
            ("cos", cos),
            ("sin", sin),
            ("norm.weight", norm_weight),
            ("norm.bias", norm_bias),
        ):
            if in_tensor is not None and tensors_may_overlap(in_tensor, mut_tensor):
                raise ValueError(f"{in_name} must not overlap {mut_name} in storage")

    return start_pos_tensor, start_pos_scalar, resolved_norm


__all__ = [
    "MAX_HEAD_DIM",
    "SUPPORTED_KEY_DTYPES",
    "SUPPORTED_POOLED_DTYPES",
    "normalize_optional_window",
    "require_bool",
    "require_supported_sparse_indexer_device",
    "supports_sparse_indexer_target",
    "validate_cache_slice_bounds",
    "validate_cache_spec_args",
    "validate_cache_tensors",
    "validate_topk_inputs",
    "validate_update_keys_inputs",
]
