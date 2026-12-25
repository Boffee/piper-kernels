"""Shared Triton-free contracts, ABI constants, and backend protocol for recurrent ops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

SHARED_STAGES: frozenset[str] = frozenset(
    {
        "conv1d_step",
        "conv1d_prefill",
        "gdn_recurrent",
        "split_v_norm_max_seq_len",
        "gdn_chunk_wy",
        "gdn_chunk_scan",
        "gdn_chunk_output",
    }
)

CONV1D_STEP_MAX_SEQ_LEN = 16
GDN_CHUNK_SIZE = 64
# Keep speculative verification (up to 16 tokens + 1 anchor) on fused recurrent; chunked wins >= 20.
GDN_CHUNK_MIN_SEQ_LEN = 20
GDN_CHUNK_MAX_DK = 128
GDN_RECURRENT_MAX_DK = 256
GDN_FUSED_CONV_MAX_K = 4

# Fixed launch constants for untuned chunked prefill utility kernels (prepare_qk, solve_tril).
GDN_CHUNK_PREP_BLOCK_T = 16
GDN_CHUNK_PREP_WARPS = 4
GDN_CHUNK_TRIL_WARPS = 2

type GdnDtypeKey = Literal["float16", "bfloat16", "float32"]
type GdnPrecisionKey = Literal["float32", "bfloat16"]

GDN_RECURRENT_HEAD_DIMS: tuple[int, ...] = (64, 128, 256)
GDN_CHUNK_HEAD_DIMS: tuple[int, ...] = (64, 128)
GDN_CHUNK_DTYPES: tuple[GdnDtypeKey, ...] = ("float32", "bfloat16", "float16")
GDN_CHUNK_PRECISION_DTYPES: tuple[GdnPrecisionKey, ...] = ("float32", "bfloat16")


@dataclass(frozen=True, slots=True)
class CausalConv1dInputs:
    """CPU shape summary for ``causal_conv1d`` launch planning."""

    channels: int
    seq_len: int = 1
    batch: int = 1


@dataclass(frozen=True, slots=True)
class CausalConv1dPlan:
    """Resolved tiling and warp schedule for ``causal_conv1d`` kernels."""

    block_c: int
    step_warps: int
    prefill_block_c: int
    prefill_block_t: int
    prefill_warps: int


@dataclass(frozen=True, slots=True)
class GdnRecurrentInputs:
    """Launch-shape summary for recurrent GDN schedule planning."""

    block_k: int
    d_v: int
    has_rms_norm: bool = False
    seq_len: int = 1
    parallel_heads: int = 1


@dataclass(frozen=True, slots=True)
class GdnRecurrentPlan:
    """Target-aware launch schedule for fused recurrent GDN decode."""

    block_v: int
    num_warps: int
    lds_only_fences: bool = False
    fuse_norm_split_v: bool = False


@dataclass(frozen=True, slots=True)
class GdnChunkInputs:
    """Launch-shape summary for chunked GDN prefill schedule planning."""

    dtype: GdnDtypeKey
    block_k: int
    d_v: int


@dataclass(frozen=True, slots=True)
class GdnChunkPlan:
    """Target-aware launch schedule for chunked GDN prefill kernels."""

    wy_block_d: int = 64
    wy_warps: int = 8
    wy_stages: int = 1
    scan_block_v: int = 16
    scan_warps: int = 4
    scan_stages: int = 1
    out_pre_decay_q: bool = False
    out_block_k: int = 64
    out_block_v: int = 64
    out_warps: int = 8
    out_stages: int = 1
    lds_only_fences: bool = False


class RecurrentBackend(Protocol):
    """Vendor planner protocol resolving CPU recurrent shapes into launch plans."""

    def plan_conv1d(
        self,
        target: AcceleratorTarget,
        inputs: CausalConv1dInputs,
        *,
        num_sms: int = 0,
    ) -> CausalConv1dPlan: ...

    def plan_gdn_recurrent(
        self,
        target: AcceleratorTarget,
        inputs: GdnRecurrentInputs,
        *,
        num_sms: int = 0,
    ) -> GdnRecurrentPlan: ...

    def plan_gdn_chunk(
        self,
        target: AcceleratorTarget,
        inputs: GdnChunkInputs,
    ) -> GdnChunkPlan: ...


__all__ = [
    "CONV1D_STEP_MAX_SEQ_LEN",
    "GDN_CHUNK_DTYPES",
    "GDN_CHUNK_HEAD_DIMS",
    "GDN_CHUNK_MAX_DK",
    "GDN_CHUNK_MIN_SEQ_LEN",
    "GDN_CHUNK_PRECISION_DTYPES",
    "GDN_CHUNK_PREP_BLOCK_T",
    "GDN_CHUNK_PREP_WARPS",
    "GDN_CHUNK_SIZE",
    "GDN_CHUNK_TRIL_WARPS",
    "GDN_FUSED_CONV_MAX_K",
    "GDN_RECURRENT_HEAD_DIMS",
    "GDN_RECURRENT_MAX_DK",
    "SHARED_STAGES",
    "CausalConv1dInputs",
    "CausalConv1dPlan",
    "GdnChunkInputs",
    "GdnChunkPlan",
    "GdnDtypeKey",
    "GdnPrecisionKey",
    "GdnRecurrentInputs",
    "GdnRecurrentPlan",
    "RecurrentBackend",
]
