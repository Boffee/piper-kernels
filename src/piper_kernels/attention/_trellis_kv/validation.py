"""Pure-Python boundary validation for Trellis V=1 L=11 KV freeze and attention operators.

Kept free of Triton imports so CPU/meta validation stays portable.
"""

from __future__ import annotations

import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels._validation import (
    INT64_MAX,
    require_int_in_range,
    tensors_may_overlap,
    validate_positive_finite_float,
)
from piper_kernels.attention._validation import validate_attention_gate
from piper_kernels.weights._convrot._prepare import validate_convrot_prep_args

from ._overlap import _SymInt
from ._pool import (
    TRELLIS_KV_SUPPORTED_BLOCK_TOKENS,
    _require_bool,
    _require_tensor,
    _require_tensors,
    _validate_trellis_pool_tensors,
)

_SUPPORTED_KEY_DTYPES = (torch.float16, torch.bfloat16)
_SINK_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_TRELLIS_POOL_FIELD_NAMES = (
    "key_bitstreams",
    "key_scale",
    "value_bitstreams",
    "value_scale",
)


def supports_trellis_kv_target(device: torch.device) -> bool:
    """Return True when ``device``'s accelerator target supports Trellis KV kernels."""
    return device.type == "cuda" and AcceleratorTarget.from_device(device).is_supported


def _require_supported_trellis_kv_device(
    device: torch.device,
    *,
    op_name: str,
    check_target: bool,
) -> None:
    if device.type not in ("cuda", "meta") or (
        check_target and device.type == "cuda" and not supports_trellis_kv_target(device)
    ):
        raise ValueError(f"{op_name} requires a supported CUDA or ROCm GPU, got {device}")


require_bool = _require_bool
require_int = require_int_in_range
require_tensor = _require_tensor
require_tensors = _require_tensors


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
    pool_tensors = (key_bitstreams, key_scale, value_bitstreams, value_scale)
    if not torch.is_inference_mode_enabled():
        for pool_name, pool_tensor in zip(_TRELLIS_POOL_FIELD_NAMES, pool_tensors, strict=True):
            if pool_tensor.is_inference():
                raise RuntimeError(
                    f"Inplace update to inference tensor {pool_name} outside InferenceMode "
                    "is not allowed."
                )

    num_new = key.shape[0]
    _validate_freeze_kv_input(
        key,
        name="key",
        device=device,
        kv_heads=kv_heads,
        head_dim=head_dim,
        num_new=num_new,
        tokens_per_slot=page_tokens,
    )
    _validate_freeze_kv_input(
        value,
        name="value",
        device=device,
        kv_heads=kv_heads,
        head_dim=head_dim,
        num_new=num_new,
        tokens_per_slot=page_tokens,
    )
    if value.dtype is not key.dtype:
        raise ValueError(f"key ({key.dtype}) and value ({value.dtype}) must share a dtype")
    _validate_int32_1d(page_ids, name="page_ids", device=device, length=num_new)

    if not torch.compiler.is_compiling():
        for read_name, read_tensor in (("key", key), ("value", value), ("page_ids", page_ids)):
            for pool_name, pool_tensor in zip(_TRELLIS_POOL_FIELD_NAMES, pool_tensors, strict=True):
                if tensors_may_overlap(read_tensor, pool_tensor):
                    raise ValueError(f"{read_name} must not overlap {pool_name} in storage")

    _require_supported_trellis_kv_device(
        device, op_name="freeze_trellis_kv_pages_", check_target=check_target
    )

    return key_bpw, value_bpw


def _validate_attention_query(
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


def _validate_attention_tail_kv(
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


def _validate_attention_tail(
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
        _validate_attention_tail_kv(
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


def _validate_block_tokens(block_tokens: _SymInt, *, page_tokens: _SymInt) -> None:
    require_int(block_tokens, name="block_tokens", minimum=1, maximum=32, allow_symint=True)
    if block_tokens not in TRELLIS_KV_SUPPORTED_BLOCK_TOKENS:
        supported = ", ".join(map(str, TRELLIS_KV_SUPPORTED_BLOCK_TOKENS))
        raise ValueError(f"block_tokens must be one of {supported}, got {block_tokens}")
    if page_tokens % block_tokens != 0:
        raise ValueError(f"block_tokens ({block_tokens}) must divide page_tokens ({page_tokens})")


def _dim_matches_or_one(dim: _SymInt, expected: _SymInt) -> bool:
    if statically_known_true(dim == 1) or statically_known_true(dim == expected):
        return True
    return bool(dim in (expected, 1))


def _validate_sparse_blocks(
    block_indices: torch.Tensor | None,
    num_blocks: torch.Tensor | None,
    *,
    device: torch.device,
    batch: _SymInt,
    kv_heads: _SymInt,
    seq_q: _SymInt,
) -> None:
    if block_indices is None:
        if num_blocks is not None:
            raise ValueError("num_blocks requires block_indices")
        return
    _validate_strided_tensor(
        block_indices,
        name="block_indices",
        device=device,
        dtype=torch.int32,
        dtype_label="int32",
        last_dim_contiguous=True,
    )
    if block_indices.ndim not in (3, 4):
        raise ValueError(
            "block_indices must have 3 dims [batch, seq_q_or_1, max_blocks] or "
            "4 dims [batch, seq_q_or_1, kv_heads_or_1, max_blocks], "
            f"got {tuple(block_indices.shape)}"
        )
    q_b = block_indices.shape[1]
    if block_indices.ndim == 3:
        if block_indices.shape[0] != batch or not _dim_matches_or_one(q_b, seq_q):
            raise ValueError(
                f"3-D block_indices must have shape [{batch}, {seq_q} or 1, max_blocks], "
                f"got {tuple(block_indices.shape)}"
            )
    elif (
        block_indices.shape[0] != batch
        or not _dim_matches_or_one(q_b, seq_q)
        or not _dim_matches_or_one(block_indices.shape[2], kv_heads)
    ):
        raise ValueError(
            "4-D block_indices must have shape "
            f"[{batch}, {seq_q} or 1, {kv_heads} or 1, max_blocks], "
            f"got {tuple(block_indices.shape)}"
        )

    if num_blocks is not None:
        _validate_strided_tensor(
            num_blocks,
            name="num_blocks",
            device=device,
            dtype=torch.int32,
            dtype_label="int32",
            ndim=2,
            ndim_desc=f"2 dims [{batch}, {q_b}]",
        )
        if num_blocks.shape[0] != batch or num_blocks.shape[1] != q_b:
            raise ValueError(
                f"num_blocks must have shape ({batch}, {q_b}) matching block_indices.shape[:2], "
                f"got {tuple(num_blocks.shape)}"
            )
        if num_blocks.stride(-1) != 1:
            raise ValueError("num_blocks last dimension must be contiguous")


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


def validate_trellis_attention_inputs(  # noqa: PLR0913, PLR0917
    query: torch.Tensor,
    key_bitstreams: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_scale: torch.Tensor,
    page_table: torch.Tensor | None,
    num_pages: torch.Tensor | None,
    block_indices: torch.Tensor | None,
    num_blocks: torch.Tensor | None,
    block_tokens: _SymInt,
    tail_key: torch.Tensor | None,
    tail_value: torch.Tensor | None,
    tail_len: torch.Tensor | None,
    sinks: torch.Tensor | None,
    scale: float | None,
    is_causal: bool,
    window_left: _SymInt,
    window_right: _SymInt,
    query_offsets: torch.Tensor | None,
    query_offset_scalar: _SymInt,
    attn_gate: torch.Tensor | None = None,
    convrot_group_size: _SymInt = 0,
    convrot_input_scale: torch.Tensor | None = None,
    *,
    check_target: bool,
    scalars_validated: bool = False,
) -> tuple[_SymInt, _SymInt, float]:
    """Validate all inputs for ``trellis_attention`` and return ``(k_bpw, v_bpw, scale)``."""
    require_tensor(query, name="query")
    if query.ndim != 4:
        raise ValueError(
            f"query must have 4 dims [batch, seq_q, q_heads, head_dim], got {tuple(query.shape)}"
        )
    head_dim = query.shape[-1]
    _, kv_heads, page_tokens, key_bpw, value_bpw = _validate_trellis_pool_tensors(
        key_bitstreams,
        key_scale,
        value_bitstreams,
        value_scale,
        head_dim=head_dim,
        check_disjoint=False,
    )
    _validate_block_tokens(block_tokens, page_tokens=page_tokens)
    device = key_bitstreams.device
    batch = _validate_attention_query(query, device=device, kv_heads=kv_heads, head_dim=head_dim)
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
    if block_indices is None and num_pages is None:
        raise ValueError("num_pages is required when block_indices is None")
    if num_pages is not None:
        require_tensor(num_pages, name="num_pages")
        _validate_int32_1d(num_pages, name="num_pages", device=device, length=batch)

    _validate_attention_tail(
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
        "trellis_attention",
        attn_gate,
        batch=batch,
        sequence=seq_q,
        heads=query.shape[2],
        head_dim=head_dim,
        device=device,
        check_autograd=False,
    )
    if not scalars_validated:
        validate_convrot_prep_args(
            convrot_group_size,
            convrot_input_scale,
            operator="trellis_attention",
            in_features=query.shape[2] * head_dim,
            device=device,
            in_features_label="q_heads * head_dim",
        )
        resolved_scale = (
            float(query.shape[-1]) ** -0.5
            if scale is None
            else validate_positive_finite_float(
                scale,
                "trellis_attention scale must be finite and positive",
            )
        )
        require_bool(is_causal, name="is_causal")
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
    else:
        resolved_scale = float(query.shape[-1]) ** -0.5 if scale is None else scale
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

    _require_supported_trellis_kv_device(
        device, op_name="trellis_attention", check_target=check_target
    )
    return key_bpw, value_bpw, resolved_scale


__all__ = [
    "normalize_window_arg",
    "require_bool",
    "require_int",
    "require_tensor",
    "require_tensors",
    "supports_trellis_kv_target",
    "validate_trellis_attention_inputs",
    "validate_trellis_freeze_before_mutating",
]
