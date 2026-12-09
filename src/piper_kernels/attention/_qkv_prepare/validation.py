"""Pure-Python metadata, layout, aliasing, and target validation for ``prepare_attention_qkv``.

Kept free of Triton imports so CPU/meta validation and policy tests stay portable.
"""

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    check_tensor_mutability,
    reject_autograd,
    require_strided,
    spans_overlap,
    strided_byte_span,
    validate_finite_float,
    validate_positive_finite_float,
)

from .policy import MAX_HEAD_DIM, supports_target

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INDEX_DTYPES = (torch.int32, torch.int64)
_SUPPORTED_DEVICE_INDICES: set[int] = set()


def is_fake_or_compiling(tensors: tuple[torch.Tensor, ...]) -> bool:
    """Return whether validation is running under Dynamo compilation or FakeTensor tracing."""
    return torch.compiler.is_compiling() or any(isinstance(t, FakeTensor) for t in tensors)


def supports_qkv_prepare_target(device: torch.device) -> bool:
    """Return True when ``device``'s accelerator target supports ``prepare_attention_qkv``."""
    if device.type != "cuda":
        return False
    idx = int(device.index) if device.index is not None else torch.cuda.current_device()
    if idx in _SUPPORTED_DEVICE_INDICES:
        return True
    ok = supports_target(AcceleratorTarget.from_device(device))
    if ok:
        _SUPPORTED_DEVICE_INDICES.add(idx)
    return ok


def _require_bool(value: object, *, name: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")


def _is_symbolic(tensor: torch.Tensor) -> bool:
    return torch.compiler.is_compiling() or isinstance(tensor, FakeTensor)


def _check_last_dim_contiguous(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.shape[-1] <= 1:
        return
    if _is_symbolic(tensor):
        torch._check(
            tensor.stride(-1) == 1,
            lambda: f"{name} must be contiguous along its last dimension",
        )
    elif tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must be contiguous along its last dimension, got stride {tensor.stride()}"
        )


def _check_nonnegative_strides(tensor: torch.Tensor, *, name: str) -> None:
    if _is_symbolic(tensor) or tensor.numel() == 0:
        return
    if any(
        size > 1 and stride < 0 for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
    ):
        raise ValueError(f"{name} must not use negative strides, got {tensor.stride()}")


def _check_mutable_cache_layout(tensor: torch.Tensor, *, name: str) -> None:
    _check_last_dim_contiguous(tensor, name=name)
    if not torch.compiler.is_compiling():
        check_tensor_mutability(tensor, name=name)
    if _is_symbolic(tensor) or tensor.numel() == 0:
        return
    active = [
        (int(size), int(stride))
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        if size > 1
    ]
    if any(stride <= 0 for _, stride in active):
        raise ValueError(
            f"{name} must not use broadcast or negative strides, got {tensor.stride()}"
        )
    active.sort(key=lambda pair: (pair[1], pair[0]))
    max_offset = 0
    for size, stride in active:
        if stride <= max_offset:
            raise ValueError(
                f"{name} must not have self-overlapping strides, got {tensor.stride()}"
            )
        max_offset += (size - 1) * stride


def _validate_norm_weight(
    weight: torch.Tensor, *, name: str, head_dim: int | torch.SymInt, device: torch.device
) -> None:
    require_strided(weight, name=name, allow_neg_conj=False)
    if weight.device != device:
        raise ValueError(f"{name} must be on {device}, got {weight.device}")
    if weight.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"{name} dtype must be float16, bfloat16, or float32, got {weight.dtype}")
    if weight.ndim != 1 or weight.shape[0] != head_dim:
        raise ValueError(f"{name} must have shape ({head_dim},), got {tuple(weight.shape)}")
    _check_last_dim_contiguous(weight, name=name)


def _validate_batch_seq_indices(
    tensor: torch.Tensor,
    *,
    name: str,
    batch: int | torch.SymInt,
    seq_len: int | torch.SymInt,
    device: torch.device,
    allow_batch_broadcast: bool,
) -> None:
    require_strided(tensor, name=name, allow_neg_conj=False)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype not in _INDEX_DTYPES:
        raise ValueError(f"{name} dtype must be int32 or int64, got {tensor.dtype}")
    _check_nonnegative_strides(tensor, name=name)
    if tensor.ndim == 1:
        if not allow_batch_broadcast and batch != 1:
            raise ValueError(
                f"{name} must have 2-D shape ({batch}, {seq_len}) when paged=True and batch != 1, "
                f"got {tuple(tensor.shape)}"
            )
        if tensor.shape[0] != seq_len:
            raise ValueError(f"{name} must have shape ({seq_len},), got {tuple(tensor.shape)}")
        return
    if tensor.ndim == 2:
        b_ok = (tensor.shape[0] == batch) or (allow_batch_broadcast and tensor.shape[0] == 1)
        if not b_ok or tensor.shape[1] != seq_len:
            expected_b = f"1 or {batch}" if allow_batch_broadcast else f"{batch}"
            raise ValueError(
                f"{name} must have shape ({expected_b}, {seq_len}), got {tuple(tensor.shape)}"
            )
        return
    raise ValueError(f"{name} must be 1-D or 2-D, got {tensor.ndim}-D")


def _validate_rope_inputs(  # noqa: PLR0912
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor | None,
    *,
    batch: int | torch.SymInt,
    seq_len: int | torch.SymInt,
    head_dim: int | torch.SymInt,
    device: torch.device,
) -> None:
    require_strided(cos, name="cos", allow_neg_conj=False)
    require_strided(sin, name="sin", allow_neg_conj=False)
    if cos.device != device or sin.device != device:
        raise ValueError(f"cos and sin must be on {device}, got {cos.device} and {sin.device}")
    if cos.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"cos/sin dtype must be float16, bfloat16, or float32, got {cos.dtype}")
    if sin.dtype is not cos.dtype:
        raise ValueError(f"sin dtype ({sin.dtype}) must match cos dtype ({cos.dtype})")
    if tuple(cos.shape) != tuple(sin.shape):
        raise ValueError(f"sin shape {tuple(sin.shape)} must match cos shape {tuple(cos.shape)}")
    _check_last_dim_contiguous(cos, name="cos")
    _check_last_dim_contiguous(sin, name="sin")
    _check_nonnegative_strides(cos, name="cos")
    _check_nonnegative_strides(sin, name="sin")

    rope_dim = cos.shape[-1]
    if isinstance(rope_dim, torch.SymInt) or torch.compiler.is_compiling():
        torch._check(rope_dim >= 2, lambda: "RoPE dimension must be >= 2")
        torch._check(rope_dim <= head_dim, lambda: "RoPE dimension must be <= head_dim")
        torch._check(rope_dim % 2 == 0, lambda: "RoPE dimension must be even")
    elif rope_dim < 2 or rope_dim > head_dim or rope_dim % 2 != 0:
        raise ValueError(
            f"RoPE dimension must be an even integer in [2, {head_dim}], got {rope_dim}"
        )

    if positions is None:
        if cos.ndim == 2:
            if cos.shape[0] != seq_len:
                raise ValueError(
                    f"2-D cos/sin must have shape ({seq_len}, {rope_dim}), got {tuple(cos.shape)}"
                )
        elif cos.ndim == 3:
            if cos.shape[0] not in (1, batch) or cos.shape[1] != seq_len:
                raise ValueError(
                    f"3-D cos/sin must have shape (1 or {batch}, {seq_len}, {rope_dim}), "
                    f"got {tuple(cos.shape)}"
                )
        else:
            raise ValueError(f"cos/sin must be 2-D or 3-D when positions is None, got {cos.ndim}-D")
    else:
        if cos.ndim != 2:
            raise ValueError(
                f"cos/sin must be 2-D (max_pos, rope_dim) when positions is provided, "
                f"got {cos.ndim}-D"
            )
        _validate_batch_seq_indices(
            positions,
            name="positions",
            batch=batch,
            seq_len=seq_len,
            device=device,
            allow_batch_broadcast=True,
        )


def _validate_cache_inputs(  # noqa: PLR0912
    *,
    key: torch.Tensor,
    value: torch.Tensor | None,
    k_cache: torch.Tensor | None,
    v_cache: torch.Tensor | None,
    slot_indices: torch.Tensor | None,
    paged: bool,
    read_inputs: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    if k_cache is None:
        if v_cache is not None or value is not None or slot_indices is not None or paged:
            raise ValueError("value, v_cache, slot_indices, and paged=True require k_cache")
        return
    if slot_indices is None:
        raise ValueError("slot_indices is required when k_cache is provided")

    batch, seq_len, kv_heads, head_dim = key.shape
    device = key.device
    require_strided(k_cache, name="k_cache", allow_neg_conj=False)
    if k_cache.device != device or k_cache.dtype is not key.dtype:
        raise ValueError(f"k_cache must match key device ({device}) and dtype ({key.dtype})")
    if k_cache.ndim != 4 or tuple(k_cache.shape[2:]) != (kv_heads, head_dim):
        raise ValueError(
            f"k_cache must be 4-D with trailing dims ({kv_heads}, {head_dim}), "
            f"got {tuple(k_cache.shape)}"
        )
    if paged:
        if isinstance(k_cache.shape[1], torch.SymInt) or torch.compiler.is_compiling():
            torch._check(k_cache.shape[1] >= 1, lambda: "paged k_cache page_tokens must be >= 1")
        elif k_cache.shape[1] < 1:
            raise ValueError(f"paged k_cache page_tokens must be >= 1, got {k_cache.shape[1]}")
    elif k_cache.shape[0] != batch:
        raise ValueError(
            f"flat k_cache batch dim ({k_cache.shape[0]}) must match key batch ({batch})"
        )
    _check_mutable_cache_layout(k_cache, name="k_cache")
    _validate_batch_seq_indices(
        slot_indices,
        name="slot_indices",
        batch=batch,
        seq_len=seq_len,
        device=device,
        allow_batch_broadcast=not paged,
    )

    if (value is None) != (v_cache is None):
        raise ValueError("value and v_cache must either both be provided or both be None")
    if value is not None and v_cache is not None:
        require_strided(value, name="value", allow_neg_conj=False)
        require_strided(v_cache, name="v_cache", allow_neg_conj=False)
        if (
            value.device != device
            or value.dtype is not key.dtype
            or tuple(value.shape) != tuple(key.shape)
        ):
            raise ValueError(
                f"value must match key device ({device}), dtype ({key.dtype}), and shape "
                f"{tuple(key.shape)}, got {value.device}, {value.dtype}, {tuple(value.shape)}"
            )
        if (
            v_cache.device != device
            or v_cache.dtype is not key.dtype
            or tuple(v_cache.shape) != tuple(k_cache.shape)
        ):
            raise ValueError(
                f"v_cache must match k_cache device ({device}), dtype ({key.dtype}), and shape "
                f"{tuple(k_cache.shape)}"
            )
        _check_last_dim_contiguous(value, name="value")
        _check_nonnegative_strides(value, name="value")
        _check_mutable_cache_layout(v_cache, name="v_cache")

    if not torch.compiler.is_compiling():
        k_span = strided_byte_span(k_cache)
        mutated: list[tuple[str, tuple[int, int, int] | None]] = [("k_cache", k_span)]
        if v_cache is not None:
            v_span = strided_byte_span(v_cache)
            mutated.append(("v_cache", v_span))
            if spans_overlap(k_span, v_span):
                raise ValueError("k_cache and v_cache must not overlap in storage")
        for in_name, in_tensor in read_inputs:
            if in_tensor is None:
                continue
            in_span = strided_byte_span(in_tensor)
            if in_span is None:
                continue
            for mut_name, mut_span in mutated:
                if spans_overlap(in_span, mut_span):
                    raise ValueError(f"{in_name} must not overlap {mut_name} in storage")


def _validate_4d_head_tensor(
    tensor: torch.Tensor, *, name: str, heads_name: str
) -> tuple[int | torch.SymInt, int | torch.SymInt, int | torch.SymInt, int | torch.SymInt]:
    require_strided(tensor, name=name, allow_neg_conj=False)
    if tensor.ndim != 4 or tensor.dtype not in _FLOAT_DTYPES:
        raise ValueError(
            f"{name} must be a 4-D float16/bfloat16/float32 tensor, "
            f"got {tensor.ndim}-D {tensor.dtype}"
        )
    batch, seq_len, heads, head_dim = tensor.shape
    if isinstance(heads, torch.SymInt) or torch.compiler.is_compiling():
        torch._check(heads >= 1, lambda: f"{heads_name} must be >= 1")
    elif heads < 1:
        raise ValueError(f"{heads_name} must be >= 1, got {heads}")
    if isinstance(head_dim, torch.SymInt) or torch.compiler.is_compiling():
        torch._check(head_dim >= 2, lambda: "head_dim must be >= 2")
        torch._check(head_dim <= MAX_HEAD_DIM, lambda: f"head_dim must be <= {MAX_HEAD_DIM}")
    elif head_dim < 2 or head_dim > MAX_HEAD_DIM:
        raise ValueError(f"head_dim must be in [2, {MAX_HEAD_DIM}], got {head_dim}")
    _check_last_dim_contiguous(tensor, name=name)
    _check_nonnegative_strides(tensor, name=name)
    return batch, seq_len, heads, head_dim


def validate_prepare_attention_qkv_inputs(  # noqa: PLR0912, PLR0913, PLR0917
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    value: torch.Tensor | None,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    norm_eps: float,
    norm_weight_offset: float,
    positions: torch.Tensor | None,
    k_cache: torch.Tensor | None,
    v_cache: torch.Tensor | None,
    slot_indices: torch.Tensor | None,
    paged: bool,
    return_k: bool,
    *,
    check_target: bool,
) -> tuple[float, float]:
    """Validate all metadata for ``prepare_attention_qkv`` before mutating any cache."""
    _require_bool(paged, name="paged")
    _require_bool(return_k, name="return_k")
    if query is None and key is None:
        raise ValueError("prepare_attention_qkv requires at least one of query or key")

    if query is not None:
        batch, seq_len, _q_heads, head_dim = _validate_4d_head_tensor(
            query, name="query", heads_name="query heads"
        )
        device = query.device
        dtype = query.dtype
    else:
        assert key is not None
        if q_norm_weight is not None:
            raise ValueError("query is required when q_norm_weight is provided")
        batch, seq_len, _kv_heads, head_dim = _validate_4d_head_tensor(
            key, name="key", heads_name="key heads"
        )
        device = key.device
        dtype = key.dtype

    resolved_eps = validate_positive_finite_float(
        norm_eps, "norm_eps must be a positive finite float"
    )
    resolved_offset = validate_finite_float(
        norm_weight_offset, "norm_weight_offset must be a finite float"
    )

    if q_norm_weight is not None:
        _validate_norm_weight(q_norm_weight, name="q_norm_weight", head_dim=head_dim, device=device)

    if key is None:
        if any(x is not None for x in (k_norm_weight, value, k_cache, v_cache, slot_indices)) or (
            paged or return_k
        ):
            raise ValueError("key is required for k_norm_weight, KV scatter, or return_k=True")
    else:
        if query is not None:
            require_strided(key, name="key", allow_neg_conj=False)
            if key.device != device or key.dtype is not dtype or key.ndim != 4:
                raise ValueError(f"key must be a 4-D {dtype} tensor on {device}")
            if key.shape[0] != batch or key.shape[1] != seq_len or key.shape[3] != head_dim:
                raise ValueError(
                    f"key shape {tuple(key.shape)} must match "
                    f"({batch}, {seq_len}, H_kv, {head_dim})"
                )
            kv_heads = key.shape[2]
            if isinstance(kv_heads, torch.SymInt) or torch.compiler.is_compiling():
                torch._check(kv_heads >= 1, lambda: "key heads must be >= 1")
            elif kv_heads < 1:
                raise ValueError(f"key heads must be >= 1, got {kv_heads}")
            _check_last_dim_contiguous(key, name="key")
            _check_nonnegative_strides(key, name="key")
        if k_norm_weight is not None:
            _validate_norm_weight(
                k_norm_weight, name="k_norm_weight", head_dim=head_dim, device=device
            )
        if k_cache is None and not return_k:
            raise ValueError(
                "prepare_attention_qkv requires k_cache or return_k=True when key is provided"
            )

    _validate_rope_inputs(
        cos, sin, positions, batch=batch, seq_len=seq_len, head_dim=head_dim, device=device
    )

    reject_autograd(
        query,
        key,
        cos,
        sin,
        value,
        q_norm_weight,
        k_norm_weight,
        positions,
        k_cache,
        v_cache,
        slot_indices,
        operator="prepare_attention_qkv",
    )

    if key is not None:
        _validate_cache_inputs(
            key=key,
            value=value,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_indices=slot_indices,
            paged=paged,
            read_inputs=(
                ("query", query),
                ("key", key),
                ("cos", cos),
                ("sin", sin),
                ("value", value),
                ("q_norm_weight", q_norm_weight),
                ("k_norm_weight", k_norm_weight),
                ("positions", positions),
                ("slot_indices", slot_indices),
            ),
        )

    if device.type not in ("cuda", "meta") or (
        check_target and device.type == "cuda" and not supports_qkv_prepare_target(device)
    ):
        raise ValueError(
            f"prepare_attention_qkv requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )

    return resolved_eps, resolved_offset


__all__ = [
    "is_fake_or_compiling",
    "supports_qkv_prepare_target",
    "validate_prepare_attention_qkv_inputs",
]
