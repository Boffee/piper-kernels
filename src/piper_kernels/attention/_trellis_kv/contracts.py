"""Leaf backend 1-shot plan contracts and shared constants for Trellis V=1 L=11 KV ops."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    import torch

TRELLIS_KV_STATE_BITS = 11
TRELLIS_KV_SUPPORTED_BLOCK_TOKENS = (1, 2, 4, 8, 16, 32)

# Rate-adaptive 2-sided QTIP Algorithm 4 wrap-overlap spans (even, <= D // 2) for circular L=11.
TRELLIS_KV_CIRCULAR_OVERLAP_SPANS: dict[int, int] = {2: 20, 3: 16, 4: 16, 5: 12, 6: 12}

# Trellis V=1 L=11 Fix8+Rnd codebook constants (shared across encode, decode, and reference).
TRELLIS_KV_CODE_HASH_MULTIPLIER = 0x009E3779
TRELLIS_KV_CODE_OFFSET = 510
TRELLIS_KV_CODE_DIVISOR = 147.800537109375
TRELLIS_KV_MB_FIXED = 63
TRELLIS_KV_INV_CODE_SCALE = 256.0 / (TRELLIS_KV_CODE_DIVISOR * TRELLIS_KV_MB_FIXED)
TRELLIS_KV_CSCALE = 0.5

EMPTY_KWARGS: Mapping[str, object] = MappingProxyType({})
SHARED_STAGES: frozenset[str] = frozenset(
    {
        "encoder",
        "sparse_union",
        "frozen_d128",
        "frozen_d256",
        "tail_d128",
        "tail_d256",
        "reduce",
        "fused_tail_max_cap",
    }
)
SPLIT_K_WORKSPACE_BYTES = 64 * 1024 * 1024
FUSED_TAIL_MAX_SEQ_Q = 8
SPARSE_UNION_HASH_MAX_RATIO = 5
SPARSE_UNION_SHARED_MIN_ROWS = 17


@dataclass(frozen=True, slots=True)
class EncoderOperands:
    """Validated runtime GPU tensors and geometry for one fused Trellis KV Viterbi encode."""

    w_pairs_u64: torch.Tensor
    q0_h2: torch.Tensor
    x_rot_t: torch.Tensor
    x_rms: torch.Tensor
    page_ids: torch.Tensor
    bitstreams: torch.Tensor
    scales: torch.Tensor
    bs_s0: int
    sc_s0: int
    num_groups: int
    total_tokens: int
    num_pool_pages: int
    kv_heads: int
    page_tokens: int
    head_dim: int
    is_value: bool
    v_bitstreams: torch.Tensor | None = None
    v_scales: torch.Tensor | None = None
    v_bs_s0: int = 0
    v_sc_s0: int = 0


@dataclass(frozen=True, slots=True)
class EncoderPlan:
    """1-shot backend plan for one Trellis KV page-freeze call."""

    rht_num_warps: int
    grid_ctas: int
    num_warps: int
    run_fused: Callable[[EncoderOperands], None]
    launch: object = None


@dataclass(frozen=True, slots=True)
class AttentionInputs:
    """Pure shape and mode facts describing one Trellis KV attention call (zero tensors)."""

    batch: int
    seq_q: int
    q_heads: int
    kv_heads: int
    head_dim: int
    page_tokens: int
    max_pages: int
    max_blocks: int
    tail_cap: int
    has_frozen: bool
    has_tail: bool
    is_sparse: bool
    sparse_per_query: bool
    has_sparse_window: bool
    frozen_left: int
    needs_rot_buf: bool
    block_tokens: int = 1


@dataclass(frozen=True, slots=True)
class FrozenPassPlan:
    """Resolved frozen-KV Gluon kernel, M-tile block size, and compiler/PDL launch kwargs."""

    kernel: Any
    block_m: int
    kwargs: Mapping[str, object] = EMPTY_KWARGS


@dataclass(frozen=True, slots=True)
class HashUnionPlan:
    """Resolved vendor LDS/SMEM hash-table sparse block union kernel and launch kwargs."""

    kernel: Any
    kwargs: Mapping[str, object] = EMPTY_KWARGS


@dataclass(frozen=True, slots=True)
class AttentionPlan:
    """Complete 1-shot execution plan for one Trellis KV attention call."""

    accel_backend: Literal["cuda", "hip"]
    # Shared derived geometry
    gqa: int
    total_tokens: int
    total_rows: int
    blks_per_page: int
    max_valid_blk: int
    pack_gqa_tail: bool
    h_eff_tail: int
    use_per_query_frozen: bool
    pack_gqa_frozen: bool
    h_eff_frozen: int
    # Frozen stage + sparse union geometry
    use_sparse_union: bool
    frozen_group_q: int
    n_union_groups: int
    u_cap: int
    m_pad: int
    m_out: int
    m_pad_per_q: int
    m_out_per_q: int
    m_blocks: int
    eff_split_k: int
    frozen_pass: FrozenPassPlan | None
    fallback_pass: FrozenPassPlan | None
    hash_union: HashUnionPlan | None
    bitonic_union_pad: int
    bitonic_union_warps: int
    # Live-tail stage
    use_fused_small_tail: bool
    tail_block_m: int
    tail_block_n: int
    tail_num_warps: int
    tail_num_stages: int
    m_pad_tail: int
    m_blocks_tail: int
    tail_split_k: int
    # Reduce + ConvRot quant stage
    reduce_block_s: int
    reduce_num_warps: int
    use_last_cta_quant: bool
    pdl_epilogue_max_tokens: int = 0
    # Optional vendor-only compiler/PDL extras and optional 2-stage pre-reduce
    prep_kwargs: Mapping[str, object] = EMPTY_KWARGS
    tail_kwargs: Mapping[str, object] = EMPTY_KWARGS
    reduce_kwargs: Mapping[str, object] = EMPTY_KWARGS
    run_pre_reduce: (
        Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, int]] | None
    ) = None


class TrellisKVBackend(Protocol):
    """Single vendor front-door contract consumed by shared Trellis KV dispatch."""

    def plan_encoder(
        self,
        device: torch.device,
        *,
        bpw: int,
        head_dim: int,
        total_tokens: int,
        fuse_kv: bool,
    ) -> EncoderPlan: ...

    def plan_attention(
        self,
        device: torch.device,
        inputs: AttentionInputs,
    ) -> AttentionPlan: ...


__all__ = [
    "EMPTY_KWARGS",
    "FUSED_TAIL_MAX_SEQ_Q",
    "SHARED_STAGES",
    "SPARSE_UNION_HASH_MAX_RATIO",
    "SPARSE_UNION_SHARED_MIN_ROWS",
    "SPLIT_K_WORKSPACE_BYTES",
    "TRELLIS_KV_CIRCULAR_OVERLAP_SPANS",
    "TRELLIS_KV_CODE_DIVISOR",
    "TRELLIS_KV_CODE_HASH_MULTIPLIER",
    "TRELLIS_KV_CODE_OFFSET",
    "TRELLIS_KV_CSCALE",
    "TRELLIS_KV_INV_CODE_SCALE",
    "TRELLIS_KV_MB_FIXED",
    "TRELLIS_KV_STATE_BITS",
    "TRELLIS_KV_SUPPORTED_BLOCK_TOKENS",
    "AttentionInputs",
    "AttentionPlan",
    "EncoderOperands",
    "EncoderPlan",
    "FrozenPassPlan",
    "HashUnionPlan",
    "TrellisKVBackend",
]
