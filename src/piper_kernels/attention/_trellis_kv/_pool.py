"""Paged uncentered Trellis V=1 L=11 KV storage specification, pool container, and validation."""

from __future__ import annotations

import sys
from dataclasses import dataclass

import torch

from piper_kernels._triton import runtime
from piper_kernels._triton.targets import GFX120X_ARCHITECTURES, AcceleratorTarget
from piper_kernels.attention._piper._kv_overlap import (
    _slot_spans_overlap,
    _SymInt,
    _validate_slot_strided,
)
from piper_kernels.attention._piper._kv_pool import (
    _require_int,
    _require_tensors,
)

TRELLIS_KV_STATE_BITS = 11
TRELLIS_KV_SUPPORTED_HEAD_DIMS = (128, 256)
TRELLIS_KV_SUPPORTED_BPW = (2, 3, 4, 5, 6)
TRELLIS_KV_SUPPORTED_PAGE_TOKENS = (16, 32, 64)
TRELLIS_KV_DEFAULT_PAGE_TOKENS = 64
TRELLIS_KV_SPARSE_BLOCK_TOKENS = 4

# Trellis V=1 L=11 Fix8+Rnd codebook constants (shared across encode, decode, and reference).
TRELLIS_KV_LCG_M1 = 0x009E3779
TRELLIS_KV_CODE_OFFSET = 510
TRELLIS_KV_CODE_DIVISOR = 147.800537109375
TRELLIS_KV_MB_FIXED = 63
TRELLIS_KV_INV_CODE_SCALE = 256.0 / (TRELLIS_KV_CODE_DIVISOR * TRELLIS_KV_MB_FIXED)

# SHA-256("piper-kernels/signed-hadamard/v1") frozen as eight uint32 sign masks (D128 uses 0..3).
SIGNED_HADAMARD_MASK_256 = (
    0xF62B39F3,
    0x802576E6,
    0x910D4CFD,
    0x4F877B5A,
    0x259AFA6F,
    0xA414A619,
    0xA645CCC0,
    0x60F53CF1,
)

_TRELLIS_POOL_FIELD_NAMES = (
    "key_bitstreams",
    "key_seeds",
    "key_scale",
    "value_bitstreams",
    "value_seeds",
    "value_scale",
)


def supports_rdna4_trellis_kv(device: torch.device) -> bool:
    """Return True when ``device`` is a supported AMD RDNA4 (gfx1200/gfx1201) GPU on Linux."""
    if device.type != "cuda" or sys.platform == "win32":
        return False
    if not runtime.supports_device(device):
        return False
    target = AcceleratorTarget.from_device(device)
    return target.backend == "hip" and target.architecture in GFX120X_ARCHITECTURES


def _validate_rate_and_dims(
    head_dim: _SymInt,
    page_tokens: _SymInt,
    key_bpw: int,
    value_bpw: int,
) -> None:
    _require_int(head_dim, name="head_dim", minimum=1, allow_symint=True)
    if head_dim not in TRELLIS_KV_SUPPORTED_HEAD_DIMS:
        supported = ", ".join(map(str, TRELLIS_KV_SUPPORTED_HEAD_DIMS))
        raise ValueError(f"head_dim must be one of {supported}, got {head_dim}")
    _require_int(page_tokens, name="page_tokens", minimum=1, allow_symint=True)
    if page_tokens not in TRELLIS_KV_SUPPORTED_PAGE_TOKENS:
        supported = ", ".join(map(str, TRELLIS_KV_SUPPORTED_PAGE_TOKENS))
        raise ValueError(f"page_tokens must be one of {supported}, got {page_tokens}")
    for name, bpw in (("key_bpw", key_bpw), ("value_bpw", value_bpw)):
        _require_int(bpw, name=name, minimum=1)
        if bpw not in TRELLIS_KV_SUPPORTED_BPW:
            supported = ", ".join(map(str, TRELLIS_KV_SUPPORTED_BPW))
            raise ValueError(f"{name} must be one of {supported}, got {bpw}")


def trellis_kv_storage_specs(
    num_pages: int,
    kv_heads: int,
    head_dim: int,
    *,
    page_tokens: int = TRELLIS_KV_DEFAULT_PAGE_TOKENS,
    key_bpw: int = 4,
    value_bpw: int = 4,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Return buffer shapes and dtypes required to allocate a ``TrellisKVPagePool``.

    Args:
        num_pages: Number of fixed-size KV pages (``>= 0``).
        kv_heads: Number of KV heads per page (``>= 1``).
        head_dim: Head feature width (``128`` or ``256``).
        page_tokens: Tokens stored per page (``16``, ``32``, or ``64``; default ``64``).
        key_bpw: Key Trellis rate in bits per weight (``2..6``; default ``4``).
        value_bpw: Value Trellis rate in bits per weight (``2..6``; default ``4``).

    Returns:
        Mapping from the 6 ``TrellisKVPagePool`` field names to ``(shape, dtype)`` tuples.
    """
    _require_int(num_pages, name="num_pages", minimum=0)
    _require_int(kv_heads, name="kv_heads", minimum=1)
    _validate_rate_and_dims(head_dim, page_tokens, key_bpw, value_bpw)

    key_wpb = (key_bpw * head_dim) // 32
    value_wpb = (value_bpw * head_dim) // 32
    return {
        "key_bitstreams": ((num_pages, kv_heads, page_tokens, key_wpb), torch.uint32),
        "key_seeds": ((num_pages, kv_heads, page_tokens), torch.uint16),
        "key_scale": ((num_pages, kv_heads, page_tokens), torch.float32),
        "value_bitstreams": ((num_pages, kv_heads, page_tokens, value_wpb), torch.uint32),
        "value_seeds": ((num_pages, kv_heads, page_tokens), torch.uint16),
        "value_scale": ((num_pages, kv_heads, page_tokens), torch.float32),
    }


def _infer_bpw(words_per_block: _SymInt, head_dim: _SymInt, *, name: str) -> _SymInt:
    if head_dim not in TRELLIS_KV_SUPPORTED_HEAD_DIMS:
        supported = ", ".join(map(str, TRELLIS_KV_SUPPORTED_HEAD_DIMS))
        raise ValueError(f"head_dim must be one of {supported}, got {head_dim}")
    bits = words_per_block * 32
    if bits % head_dim != 0:
        raise ValueError(
            f"{name} words_per_block ({words_per_block}) does not correspond to an integer "
            f"bpw for head_dim={head_dim}"
        )
    bpw = bits // head_dim
    if bpw not in TRELLIS_KV_SUPPORTED_BPW:
        supported = ", ".join(map(str, TRELLIS_KV_SUPPORTED_BPW))
        raise ValueError(
            f"{name} implies bpw={bpw}, which must be one of {supported} (head_dim={head_dim})"
        )
    return bpw


def _validate_trellis_pool_tensors(  # noqa: PLR0912
    key_bitstreams: torch.Tensor,
    key_seeds: torch.Tensor,
    key_scale: torch.Tensor,
    value_bitstreams: torch.Tensor,
    value_seeds: torch.Tensor,
    value_scale: torch.Tensor,
    *,
    head_dim: _SymInt,
    check_disjoint: bool = True,
) -> tuple[_SymInt, _SymInt, _SymInt, _SymInt, _SymInt]:
    """Validate all 6 Trellis KV page-pool tensors.

    Returns ``(num_pages, kv_heads, page_tokens, key_bpw, value_bpw)``.
    """
    _require_int(head_dim, name="head_dim", minimum=1, allow_symint=True)
    if head_dim not in TRELLIS_KV_SUPPORTED_HEAD_DIMS:
        supported = ", ".join(map(str, TRELLIS_KV_SUPPORTED_HEAD_DIMS))
        raise ValueError(f"head_dim must be one of {supported}, got {head_dim}")

    tensors = (
        ("key_bitstreams", key_bitstreams),
        ("key_seeds", key_seeds),
        ("key_scale", key_scale),
        ("value_bitstreams", value_bitstreams),
        ("value_seeds", value_seeds),
        ("value_scale", value_scale),
    )
    _require_tensors(tensors)
    device = key_bitstreams.device
    for name, tensor in tensors[1:]:
        if tensor.device != device:
            raise ValueError(
                f"TrellisKVPagePool buffers must share device {device}, "
                f"got {name} on {tensor.device}"
            )

    expected_dtypes = (
        ("key_bitstreams", key_bitstreams, torch.uint32),
        ("key_seeds", key_seeds, torch.uint16),
        ("key_scale", key_scale, torch.float32),
        ("value_bitstreams", value_bitstreams, torch.uint32),
        ("value_seeds", value_seeds, torch.uint16),
        ("value_scale", value_scale, torch.float32),
    )
    for name, tensor, expected_dtype in expected_dtypes:
        if tensor.dtype is not expected_dtype:
            raise ValueError(f"{name} must use {expected_dtype}, got {tensor.dtype}")

    if key_bitstreams.ndim != 4:
        raise ValueError(
            "key_bitstreams must have 4 dims [num_pages, kv_heads, page_tokens, key_wpb], "
            f"got {tuple(key_bitstreams.shape)}"
        )
    if value_bitstreams.ndim != 4:
        raise ValueError(
            "value_bitstreams must have 4 dims [num_pages, kv_heads, page_tokens, value_wpb], "
            f"got {tuple(value_bitstreams.shape)}"
        )

    num_pages, kv_heads, page_tokens, key_wpb = key_bitstreams.shape
    if num_pages < 0:
        raise ValueError(f"num_pages must be >= 0, got {num_pages}")
    if kv_heads < 1:
        raise ValueError(f"kv_heads must be >= 1, got {kv_heads}")
    if page_tokens not in TRELLIS_KV_SUPPORTED_PAGE_TOKENS:
        supported = ", ".join(map(str, TRELLIS_KV_SUPPORTED_PAGE_TOKENS))
        raise ValueError(f"page_tokens must be one of {supported}, got {page_tokens}")

    value_wpb = value_bitstreams.shape[3]
    key_bpw = _infer_bpw(key_wpb, head_dim, name="key_bitstreams")
    value_bpw = _infer_bpw(value_wpb, head_dim, name="value_bitstreams")

    expected_shapes = (
        ("key_seeds", key_seeds, (num_pages, kv_heads, page_tokens)),
        ("key_scale", key_scale, (num_pages, kv_heads, page_tokens)),
        ("value_bitstreams", value_bitstreams, (num_pages, kv_heads, page_tokens, value_wpb)),
        ("value_seeds", value_seeds, (num_pages, kv_heads, page_tokens)),
        ("value_scale", value_scale, (num_pages, kv_heads, page_tokens)),
    )
    for name, tensor, expected in expected_shapes:
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name} must have shape {expected}, got {tuple(tensor.shape)}")

    for name, tensor in tensors:
        _validate_slot_strided(tensor, name=name)

    if check_disjoint and not torch.compiler.is_compiling():
        for i, (name_a, tensor_a) in enumerate(tensors):
            for name_b, tensor_b in tensors[i + 1 :]:
                if _slot_spans_overlap(tensor_a, tensor_b):
                    raise ValueError(
                        f"TrellisKVPagePool buffers {name_a} and {name_b} must not overlap "
                        "in storage"
                    )

    return num_pages, kv_heads, page_tokens, key_bpw, value_bpw


@dataclass(frozen=True, slots=True)
class TrellisKVPagePool:
    """Uncentered token-major paged Trellis V=1 L=11 KV pool (2-6 bpw, D=128/256).

    Each page holds ``page_tokens`` (``16``, ``32``, or ``64``) independently encoded
    tokens per KV head with zero cross-page or chunk-mean coupling:
    - ``key_bitstreams``: ``[num_pages, kv_heads, page_tokens, key_wpb]`` (``uint32``).
    - ``key_seeds``: ``[num_pages, kv_heads, page_tokens]`` (``uint16``).
    - ``key_scale``: ``[num_pages, kv_heads, page_tokens]`` (``float32``).
    - ``value_bitstreams``: ``[num_pages, kv_heads, page_tokens, value_wpb]`` (``uint32``).
    - ``value_seeds``: ``[num_pages, kv_heads, page_tokens]`` (``uint16``).
    - ``value_scale``: ``[num_pages, kv_heads, page_tokens]`` (``float32``).
    - ``head_dim``: Feature width per head (``128`` or ``256``).

    Token-major packing (``[page_tokens, WPB]``) puts every 4-token sparse micro-block
    into contiguous 128-byte-aligned cache lines at ``D=256`` across all ``2..6 bpw``
    rates while maintaining full coalescing for dense paged decode.
    """

    key_bitstreams: torch.Tensor
    key_seeds: torch.Tensor
    key_scale: torch.Tensor
    value_bitstreams: torch.Tensor
    value_seeds: torch.Tensor
    value_scale: torch.Tensor
    head_dim: int

    def __post_init__(self) -> None:
        _validate_trellis_pool_tensors(
            self.key_bitstreams,
            self.key_seeds,
            self.key_scale,
            self.value_bitstreams,
            self.value_seeds,
            self.value_scale,
            head_dim=self.head_dim,
        )

    @property
    def num_pages(self) -> _SymInt:
        """Number of KV pages addressed along dimension 0."""
        return self.key_bitstreams.shape[0]

    @property
    def kv_heads(self) -> _SymInt:
        """Number of KV heads stored per page."""
        return self.key_bitstreams.shape[1]

    @property
    def page_tokens(self) -> _SymInt:
        """Number of tokens stored per page (16, 32, or 64)."""
        return self.key_bitstreams.shape[2]

    @property
    def key_bpw(self) -> _SymInt:
        """Key Trellis quantization rate in bits per weight (2..6)."""
        return (self.key_bitstreams.shape[3] * 32) // self.head_dim

    @property
    def value_bpw(self) -> _SymInt:
        """Value Trellis quantization rate in bits per weight (2..6)."""
        return (self.value_bitstreams.shape[3] * 32) // self.head_dim

    @property
    def device(self) -> torch.device:
        """PyTorch device owning the pool buffers."""
        return self.key_bitstreams.device

    def buffers(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Return the 6 underlying pool tensors in canonical custom-op order."""
        return (
            self.key_bitstreams,
            self.key_seeds,
            self.key_scale,
            self.value_bitstreams,
            self.value_seeds,
            self.value_scale,
        )

    @classmethod
    def storage_specs(
        cls,
        num_pages: int,
        kv_heads: int,
        head_dim: int,
        *,
        page_tokens: int = TRELLIS_KV_DEFAULT_PAGE_TOKENS,
        key_bpw: int = 4,
        value_bpw: int = 4,
    ) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
        """Return buffer shapes and dtypes required to allocate a ``TrellisKVPagePool``."""
        return trellis_kv_storage_specs(
            num_pages,
            kv_heads,
            head_dim,
            page_tokens=page_tokens,
            key_bpw=key_bpw,
            value_bpw=value_bpw,
        )

    @classmethod
    def from_tensors(
        cls,
        key_bitstreams: torch.Tensor,
        key_seeds: torch.Tensor,
        key_scale: torch.Tensor,
        value_bitstreams: torch.Tensor,
        value_seeds: torch.Tensor,
        value_scale: torch.Tensor,
        *,
        head_dim: int,
    ) -> TrellisKVPagePool:
        """Wrap and validate pre-allocated persistent Trellis KV page buffers without copying."""
        return cls(
            key_bitstreams=key_bitstreams,
            key_seeds=key_seeds,
            key_scale=key_scale,
            value_bitstreams=value_bitstreams,
            value_seeds=value_seeds,
            value_scale=value_scale,
            head_dim=head_dim,
        )

    @classmethod
    def empty(
        cls,
        num_pages: int,
        kv_heads: int,
        head_dim: int,
        *,
        page_tokens: int = TRELLIS_KV_DEFAULT_PAGE_TOKENS,
        key_bpw: int = 4,
        value_bpw: int = 4,
        device: torch.device | str | None = None,
    ) -> TrellisKVPagePool:
        """Allocate uninitialized persistent Trellis KV page buffers on ``device``."""
        if device is not None and not isinstance(device, (torch.device, str)):
            raise TypeError(f"device must be torch.device, str, or None, got {device!r}")
        resolved_device = torch.device("cpu" if device is None else device)
        specs = trellis_kv_storage_specs(
            num_pages,
            kv_heads,
            head_dim,
            page_tokens=page_tokens,
            key_bpw=key_bpw,
            value_bpw=value_bpw,
        )
        return cls(
            key_bitstreams=torch.empty(
                specs["key_bitstreams"][0],
                device=resolved_device,
                dtype=specs["key_bitstreams"][1],
            ),
            key_seeds=torch.empty(
                specs["key_seeds"][0],
                device=resolved_device,
                dtype=specs["key_seeds"][1],
            ),
            key_scale=torch.empty(
                specs["key_scale"][0],
                device=resolved_device,
                dtype=specs["key_scale"][1],
            ),
            value_bitstreams=torch.empty(
                specs["value_bitstreams"][0],
                device=resolved_device,
                dtype=specs["value_bitstreams"][1],
            ),
            value_seeds=torch.empty(
                specs["value_seeds"][0],
                device=resolved_device,
                dtype=specs["value_seeds"][1],
            ),
            value_scale=torch.empty(
                specs["value_scale"][0],
                device=resolved_device,
                dtype=specs["value_scale"][1],
            ),
            head_dim=head_dim,
        )


__all__ = [
    "SIGNED_HADAMARD_MASK_256",
    "TRELLIS_KV_CODE_DIVISOR",
    "TRELLIS_KV_CODE_OFFSET",
    "TRELLIS_KV_DEFAULT_PAGE_TOKENS",
    "TRELLIS_KV_INV_CODE_SCALE",
    "TRELLIS_KV_LCG_M1",
    "TRELLIS_KV_MB_FIXED",
    "TRELLIS_KV_SPARSE_BLOCK_TOKENS",
    "TRELLIS_KV_STATE_BITS",
    "TRELLIS_KV_SUPPORTED_BPW",
    "TRELLIS_KV_SUPPORTED_HEAD_DIMS",
    "TRELLIS_KV_SUPPORTED_PAGE_TOKENS",
    "TrellisKVPagePool",
    "supports_rdna4_trellis_kv",
    "trellis_kv_storage_specs",
]
