"""Pure-Python boundary validation for Trellis V=1 L=11 KV freeze and decode operators.

Kept free of Triton imports so CPU/meta validation stays portable.
"""

from __future__ import annotations

import torch
from torch._guards import detect_fake_mode
from torch.autograd import forward_ad

from piper_kernels._validation import validate_positive_finite_float
from piper_kernels.attention._validation import validate_attention_gate
from piper_kernels.weights._convrot._prepare import validate_convrot_prep_args

from ._overlap import _input_overlaps_pool_tensor, _SymInt
from ._pool import (
    _require_bool,
    _require_int,
    _require_tensor,
    _require_tensors,
    _validate_trellis_pool_tensors,
    supports_trellis_kv,
)

INT64_MAX = (1 << 63) - 1
_SUPPORTED_KEY_DTYPES = (torch.float16, torch.bfloat16)
_SINK_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_TRELLIS_POOL_FIELD_NAMES = (
    "key_bitstreams",
    "key_scale",
    "value_bitstreams",
    "value_scale",
)

require_bool = _require_bool
require_int = _require_int
require_tensor = _require_tensor
require_tensors = _require_tensors


def is_fake_or_compiling(tensors: tuple[torch.Tensor, ...]) -> bool:
    """Return whether validation is running under Dynamo compilation or FakeTensor tracing."""
    return torch.compiler.is_compiling() or detect_fake_mode(tensors) is not None


def reject_autograd(
    *tensors: torch.Tensor | None,
    operator: str,
) -> None:
    """Reject reverse-mode and forward-mode autograd tensors for inference-only Trellis KV ops."""
    has_reverse_grad = torch.is_grad_enabled() and any(
        isinstance(tensor, torch.Tensor) and tensor.requires_grad for tensor in tensors
    )
    has_forward_grad = any(
        isinstance(tensor, torch.Tensor) and forward_ad.unpack_dual(tensor).tangent is not None
        for tensor in tensors
    )
    if has_reverse_grad or has_forward_grad:
        raise RuntimeError(f"{operator} is inference-only and does not support autograd")


def normalize_window_arg(value: int | None, *, name: str) -> _SymInt:
    """Normalize an optional sliding-window bound to ``-1`` (unbounded) or a non-negative int."""
    if value is None:
        return -1
    return require_int(value, name=name, minimum=0, maximum=INT64_MAX, allow_symint=True)


def _validate_strided_tensor(
    tensor: object,
    *,
    name: str,
    device: torch.device,
    dtype: torch.dtype | tuple[torch.dtype, ...],
    dtype_label: str,
    ndim: int | None = None,
    ndim_desc: str | None = None,
    last_dim_contiguous: bool = False,
) -> torch.Tensor:
    checked = require_tensor(tensor, name=name)
    if checked.device != device:
        raise ValueError(f"{name} must be on {device}, got {checked.device}")
    valid_dtype = checked.dtype in dtype if isinstance(dtype, tuple) else checked.dtype is dtype
    if not valid_dtype:
        raise ValueError(f"{name} must use {dtype_label}, got {checked.dtype}")
    if checked.layout is not torch.strided:
        raise ValueError(f"{name} must use strided layout")
    if checked.is_neg() or checked.is_conj():
        raise ValueError(f"{name} must not use negated or conjugated views")
    if ndim is not None and checked.ndim != ndim:
        desc = f"{ndim} dims" if ndim_desc is None else ndim_desc
        raise ValueError(f"{name} must have {desc}, got {tuple(checked.shape)}")
    if last_dim_contiguous and checked.stride(-1) != 1:
        raise ValueError(f"{name} head dimension must be contiguous")
    return checked


def _validate_int32_1d(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    length: _SymInt,
) -> None:
    _validate_strided_tensor(
        tensor,
        name=name,
        device=device,
        dtype=torch.int32,
        dtype_label="int32",
    )
    if tuple(tensor.shape) != (length,):
        raise ValueError(f"{name} must have shape ({length},), got {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _validate_freeze_kv_input(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    kv_heads: _SymInt,
    head_dim: _SymInt,
    num_new: _SymInt,
    tokens_per_slot: _SymInt,
) -> None:
    _validate_strided_tensor(
        tensor,
        name=name,
        device=device,
        dtype=_SUPPORTED_KEY_DTYPES,
        dtype_label="float16 or bfloat16",
        ndim=4,
        ndim_desc=f"shape [num_new, {tokens_per_slot}, kv_heads, head_dim]",
        last_dim_contiguous=True,
    )
    expected_shape = (num_new, tokens_per_slot, kv_heads, head_dim)
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}")


def _validate_freeze_common(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_ids: torch.Tensor,
    *,
    pool_field_names: tuple[str, ...],
    pool_tensors: tuple[torch.Tensor, ...],
    device: torch.device,
    kv_heads: _SymInt,
    head_dim: _SymInt,
    tokens_per_slot: _SymInt,
    ids_name: str,
) -> None:
    if not torch.is_inference_mode_enabled():
        for pool_name, pool_tensor in zip(pool_field_names, pool_tensors, strict=True):
            if pool_tensor.is_inference():
                raise RuntimeError(
                    f"Inplace update to inference tensor {pool_name} outside InferenceMode "
                    "is not allowed."
                )

    require_tensors((("key", key), ("value", value), (ids_name, slot_ids)))
    if key.ndim != 4:
        raise ValueError(
            f"key must have shape [num_new, {tokens_per_slot}, kv_heads, head_dim], "
            f"got {tuple(key.shape)}"
        )

    num_new = key.shape[0]
    _validate_freeze_kv_input(
        key,
        name="key",
        device=device,
        kv_heads=kv_heads,
        head_dim=head_dim,
        num_new=num_new,
        tokens_per_slot=tokens_per_slot,
    )
    _validate_freeze_kv_input(
        value,
        name="value",
        device=device,
        kv_heads=kv_heads,
        head_dim=head_dim,
        num_new=num_new,
        tokens_per_slot=tokens_per_slot,
    )
    if value.dtype is not key.dtype:
        raise ValueError(f"key ({key.dtype}) and value ({value.dtype}) must share a dtype")
    _validate_int32_1d(slot_ids, name=ids_name, device=device, length=num_new)

    if not torch.compiler.is_compiling():
        for read_name, read_tensor in (("key", key), ("value", value), (ids_name, slot_ids)):
            for pool_name, pool_tensor in zip(pool_field_names, pool_tensors, strict=True):
                if _input_overlaps_pool_tensor(read_tensor, pool_tensor):
                    raise ValueError(f"{read_name} must not overlap {pool_name} in storage")


def validate_trellis_freeze_before_mutating(
    key: torch.Tensor,
    value: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_scale: torch.Tensor,
    page_ids: torch.Tensor,
    *,
    check_target: bool,
) -> tuple[_SymInt, _SymInt]:
    """Validate all inputs and storage disjointness before mutating ``TrellisKVPagePool``."""
    require_tensors((("key", key), ("value", value), ("page_ids", page_ids)))
    if key.ndim != 4:
        raise ValueError(
            f"key must have shape [num_new, page_tokens, kv_heads, head_dim], "
            f"got {tuple(key.shape)}"
        )
    head_dim = key.shape[-1]
    _, kv_heads, page_tokens, key_bpw, value_bpw = _validate_trellis_pool_tensors(
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        head_dim=head_dim,
    )
    device = key_bitstreams.device
    _validate_freeze_common(
        key,
        value,
        page_ids,
        pool_field_names=_TRELLIS_POOL_FIELD_NAMES,
        pool_tensors=(
            key_bitstreams,
            key_scale,
            value_bitstreams,
            value_scale,
        ),
        device=device,
        kv_heads=kv_heads,
        head_dim=head_dim,
        tokens_per_slot=page_tokens,
        ids_name="page_ids",
    )
    if device.type not in ("cuda", "meta"):
        raise ValueError(
            f"freeze_trellis_kv_pages_ requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )
    if check_target and device.type == "cuda" and not supports_trellis_kv(device):
        raise ValueError(
            f"freeze_trellis_kv_pages_ requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )

    return key_bpw, value_bpw


def _validate_decode_query(
    query: torch.Tensor,
    *,
    device: torch.device,
    kv_heads: _SymInt,
    head_dim: _SymInt,
) -> _SymInt:
    _validate_strided_tensor(
        query,
        name="query",
        device=device,
        dtype=_SUPPORTED_KEY_DTYPES,
        dtype_label="float16 or bfloat16",
        ndim=4,
        ndim_desc="4 dims [batch, seq_q, q_heads, head_dim]",
        last_dim_contiguous=True,
    )

    batch, seq_q, q_heads, q_head_dim = query.shape
    if batch < 0:
        raise ValueError(f"query batch must be >= 0, got {batch}")
    if q_heads < 1 or q_heads % kv_heads != 0:
        raise ValueError(
            f"query heads ({q_heads}) must be positive and divisible by kv_heads ({kv_heads})"
        )
    if seq_q < 1:
        raise ValueError(f"query sequence length must be >= 1, got {seq_q}")
    if q_head_dim != head_dim:
        raise ValueError(f"query head_dim ({q_head_dim}) must match pool head_dim ({head_dim})")
    return batch


def _validate_decode_tail_kv(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    batch: _SymInt,
    kv_heads: _SymInt,
    head_dim: _SymInt,
) -> None:
    _validate_strided_tensor(
        tensor,
        name=name,
        device=device,
        dtype=dtype,
        dtype_label=f"query dtype ({dtype})",
        ndim=4,
        ndim_desc="4 dims [batch, tail_cap, kv_heads, head_dim]",
        last_dim_contiguous=True,
    )
    if tensor.shape[0] != batch or tensor.shape[2] != kv_heads or tensor.shape[3] != head_dim:
        raise ValueError(
            f"{name} must have batch={batch}, kv_heads={kv_heads}, head_dim={head_dim}, "
            f"got {tuple(tensor.shape)}"
        )


def _validate_decode_tail(
    tail_key: torch.Tensor | None,
    tail_value: torch.Tensor | None,
    tail_len: torch.Tensor | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
    batch: _SymInt,
    kv_heads: _SymInt,
    head_dim: _SymInt,
) -> None:
    present = (tail_key is not None, tail_value is not None, tail_len is not None)
    if any(present) and not all(present):
        raise ValueError(
            "tail_key, tail_value, and tail_len must all be provided together or all omitted"
        )
    if not all(present):
        return
    assert tail_key is not None
    assert tail_value is not None
    assert tail_len is not None

    for name, tensor in (("tail_key", tail_key), ("tail_value", tail_value)):
        _validate_decode_tail_kv(
            tensor,
            name=name,
            device=device,
            dtype=dtype,
            batch=batch,
            kv_heads=kv_heads,
            head_dim=head_dim,
        )
    if tail_value.shape[1] != tail_key.shape[1]:
        raise ValueError(
            f"tail_value length ({tail_value.shape[1]}) must match tail_key ({tail_key.shape[1]})"
        )
    require_tensor(tail_len, name="tail_len")
    _validate_int32_1d(tail_len, name="tail_len", device=device, length=batch)


def _validate_page_table(
    page_table: torch.Tensor | None,
    *,
    device: torch.device,
    batch: _SymInt,
) -> None:
    if page_table is None:
        return
    _validate_strided_tensor(
        page_table,
        name="page_table",
        device=device,
        dtype=torch.int32,
        dtype_label="int32",
    )
    if page_table.ndim != 2 or page_table.shape[0] != batch:
        raise ValueError(
            f"page_table must have shape [{batch}, max_pages], got {tuple(page_table.shape)}"
        )


def _validate_sparse_blocks(  # noqa: PLR0912
    block_indices: torch.Tensor | None,
    num_blocks: torch.Tensor | None,
    *,
    device: torch.device,
    batch: _SymInt,
    kv_heads: _SymInt,
    seq_q: _SymInt,
) -> None:
    if (block_indices is None) != (num_blocks is None):
        raise ValueError("block_indices and num_blocks must both be provided or both omitted")
    if block_indices is None:
        return
    assert num_blocks is not None
    _validate_strided_tensor(
        block_indices,
        name="block_indices",
        device=device,
        dtype=torch.int32,
        dtype_label="int32",
        last_dim_contiguous=True,
    )
    _validate_strided_tensor(
        num_blocks,
        name="num_blocks",
        device=device,
        dtype=torch.int32,
        dtype_label="int32",
    )
    if num_blocks.ndim == 1:
        if tuple(num_blocks.shape) != (batch,):
            raise ValueError(
                f"num_blocks must have shape ({batch},), got {tuple(num_blocks.shape)}"
            )
        if not num_blocks.is_contiguous():
            raise ValueError("num_blocks must be contiguous")
        if block_indices.ndim == 2:
            if block_indices.shape[0] != batch:
                raise ValueError(
                    f"2-D block_indices must have shape [{batch}, max_blocks], "
                    f"got {tuple(block_indices.shape)}"
                )
        elif block_indices.ndim == 3:
            if block_indices.shape[0] != batch or block_indices.shape[1] != kv_heads:
                raise ValueError(
                    f"3-D block_indices must have shape [{batch}, {kv_heads}, max_blocks], "
                    f"got {tuple(block_indices.shape)}"
                )
        else:
            raise ValueError(
                "block_indices with 1-D num_blocks must have 2 dims [batch, max_blocks] or "
                f"3 dims [batch, kv_heads, max_blocks], got {tuple(block_indices.shape)}"
            )
    elif num_blocks.ndim == 2:
        if tuple(num_blocks.shape) != (batch, seq_q):
            raise ValueError(
                f"2-D num_blocks must have shape ({batch}, {seq_q}), got {tuple(num_blocks.shape)}"
            )
        if num_blocks.stride(-1) != 1:
            raise ValueError("2-D num_blocks last dimension must be contiguous")
        if block_indices.ndim == 3:
            if block_indices.shape[0] != batch or block_indices.shape[1] != seq_q:
                raise ValueError(
                    f"3-D per-query block_indices must have shape [{batch}, {seq_q}, max_blocks], "
                    f"got {tuple(block_indices.shape)}"
                )
        elif block_indices.ndim == 4:
            if (
                block_indices.shape[0] != batch
                or block_indices.shape[1] != seq_q
                or block_indices.shape[2] != kv_heads
            ):
                raise ValueError(
                    "4-D per-query block_indices must have shape "
                    f"[{batch}, {seq_q}, {kv_heads}, max_blocks], got {tuple(block_indices.shape)}"
                )
        else:
            raise ValueError(
                "block_indices with 2-D num_blocks must have 3 dims [batch, seq_q, max_blocks] or "
                f"4 dims [batch, seq_q, kv_heads, max_blocks], got {tuple(block_indices.shape)}"
            )
    else:
        raise ValueError(
            f"num_blocks must have 1 dim [batch] or 2 dims [batch, seq_q], "
            f"got {tuple(num_blocks.shape)}"
        )


def _validate_sinks(
    sinks: torch.Tensor | None,
    *,
    device: torch.device,
    q_heads: _SymInt,
) -> None:
    if sinks is None:
        return
    _validate_strided_tensor(
        sinks,
        name="sinks",
        device=device,
        dtype=_SINK_DTYPES,
        dtype_label="float16, bfloat16, or float32",
        ndim=1,
        ndim_desc="1 dim [q_heads]",
    )
    if sinks.shape[0] != q_heads:
        raise ValueError(f"sinks must have shape ({q_heads},), got {tuple(sinks.shape)}")


def validate_trellis_decode_inputs(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_scale: torch.Tensor,
    page_table: torch.Tensor | None,
    num_pages: torch.Tensor | None,
    block_indices: torch.Tensor | None,
    num_blocks: torch.Tensor | None,
    tail_key: torch.Tensor | None,
    tail_value: torch.Tensor | None,
    tail_len: torch.Tensor | None,
    sinks: torch.Tensor | None,
    scale: float | None,
    is_causal: bool,
    active_pages_hint: _SymInt,
    window_left: _SymInt,
    window_right: _SymInt,
    query_offsets: torch.Tensor | None,
    query_offset_scalar: _SymInt,
    attn_gate: torch.Tensor | None = None,
    convrot_group_size: _SymInt = 0,
    convrot_input_scale: torch.Tensor | None = None,
    *,
    check_target: bool,
) -> tuple[_SymInt, _SymInt, float]:
    """Validate all inputs for ``trellis_attention_decode`` and return ``(k_bpw, v_bpw, scale)``."""
    require_tensor(query, name="query")
    if query.ndim != 4:
        raise ValueError(
            f"query must have 4 dims [batch, seq_q, q_heads, head_dim], got {tuple(query.shape)}"
        )
    head_dim = query.shape[-1]
    _, kv_heads, _, key_bpw, value_bpw = _validate_trellis_pool_tensors(
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        head_dim=head_dim,
        check_disjoint=False,
    )
    device = key_bitstreams.device
    batch = _validate_decode_query(query, device=device, kv_heads=kv_heads, head_dim=head_dim)
    seq_q = query.shape[1]
    _validate_page_table(page_table, device=device, batch=batch)
    _validate_sparse_blocks(
        block_indices,
        num_blocks,
        device=device,
        batch=batch,
        kv_heads=kv_heads,
        seq_q=seq_q,
    )
    if block_indices is None:
        if num_pages is None:
            raise ValueError("num_pages is required when block_indices is None")
        require_tensor(num_pages, name="num_pages")
        _validate_int32_1d(num_pages, name="num_pages", device=device, length=batch)
    elif num_pages is not None:
        require_tensor(num_pages, name="num_pages")
        _validate_int32_1d(num_pages, name="num_pages", device=device, length=batch)

    _validate_decode_tail(
        tail_key,
        tail_value,
        tail_len,
        device=device,
        dtype=query.dtype,
        batch=batch,
        kv_heads=kv_heads,
        head_dim=head_dim,
    )
    if block_indices is not None and tail_key is not None and num_pages is None:
        raise ValueError(
            "num_pages is required when combining sparse block_indices with a live tail"
        )
    _validate_sinks(sinks, device=device, q_heads=query.shape[2])
    validate_attention_gate(
        "trellis_attention_decode",
        attn_gate,
        batch=batch,
        sequence=seq_q,
        heads=query.shape[2],
        head_dim=head_dim,
        device=device,
        check_autograd=False,
    )
    validate_convrot_prep_args(
        convrot_group_size,
        convrot_input_scale,
        operator="trellis_attention_decode",
        in_features=query.shape[2] * head_dim,
        device=device,
        in_features_label="q_heads * head_dim",
    )

    resolved_scale = (
        float(query.shape[-1]) ** -0.5
        if scale is None
        else validate_positive_finite_float(
            scale,
            "trellis_attention_decode scale must be finite and positive",
        )
    )
    require_bool(is_causal, name="is_causal")
    require_int(
        active_pages_hint,
        name="active_pages_hint",
        minimum=0,
        maximum=INT64_MAX,
        allow_symint=True,
    )
    require_int(
        window_left,
        name="window_left",
        minimum=-1,
        maximum=INT64_MAX,
        allow_symint=True,
    )
    require_int(
        window_right,
        name="window_right",
        minimum=-1,
        maximum=INT64_MAX,
        allow_symint=True,
    )
    require_int(
        query_offset_scalar,
        name="query_offset",
        minimum=-1,
        maximum=INT64_MAX,
        allow_symint=True,
    )
    has_scalar_offset = (
        True if isinstance(query_offset_scalar, torch.SymInt) else query_offset_scalar >= 0
    )
    if query_offsets is not None:
        if has_scalar_offset:
            raise ValueError("query_offsets and query_offset_scalar must not both be set")
        _validate_int32_1d(query_offsets, name="query_offset", device=device, length=batch)
    if (query_offsets is not None or has_scalar_offset) and block_indices is None:
        raise ValueError(
            "query_offset is only supported in sparse mode (when block_indices is provided)"
        )

    if device.type not in ("cuda", "meta"):
        raise ValueError(
            f"trellis_attention_decode requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )
    if check_target and device.type == "cuda" and not supports_trellis_kv(device):
        raise ValueError(
            f"trellis_attention_decode requires an NVIDIA SM8x/SM12x or AMD RDNA4 GPU, got {device}"
        )
    return key_bpw, value_bpw, resolved_scale


__all__ = [
    "INT64_MAX",
    "is_fake_or_compiling",
    "normalize_window_arg",
    "reject_autograd",
    "require_bool",
    "require_int",
    "require_tensor",
    "require_tensors",
    "validate_trellis_decode_inputs",
    "validate_trellis_freeze_before_mutating",
]
