"""Shared Triton-free contracts and ABI constants for ``sparse_indexer``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

from piper_kernels._triton.targets import AcceleratorTarget

SHARED_STAGES: frozenset[str] = frozenset({"score", "score_hist", "radix_scan", "radix_finalize"})

type ScoreDtypeKey = Literal["int8", "bfloat16", "float32"]

SCORE_DTYPES: tuple[ScoreDtypeKey, ...] = ("int8", "bfloat16", "float32")
SCORE_HIST_HEAD_DIMS: tuple[int, ...] = (128, 256)
RADIX_FINALIZE_REG_CAPS: tuple[int, ...] = (2048, 4096)

# Maximum top_k handled by Stage 3 in-register tl.sort on compacted candidates.
PARALLEL_HIST_MAX_TOP_K = 2048
# Default maximum K_blocks handled by single-tile 4x8-bit LDS radix (0 workspace) for
# small-top_k decode where fused score+hist parallel already wins above 8K.
SINGLE_TILE_MAX_K = 8192
# Maximum K_blocks handled by 2-half register-resident single-tile 4x8-bit LDS radix.
SINGLE_TILE_TWO_HALF_MAX_K = 16384


def hist_workspace_stride(hist_bits: int) -> int:
    """Return int32 row stride ``(1 << hist_bits) + 2`` for parallel radix histogram workspace."""
    return (1 << hist_bits) + 2


@dataclass(frozen=True, slots=True)
class SparseIndexerScoreInputs:
    """CPU shape and dtype metadata needed to plan sparse indexer score launches."""

    q_chunk: int
    k_blocks: int
    h_idx: int
    d_idx: int
    is_int8: bool = False
    is_fp32: bool = False
    batch: int = 1

    @property
    def dtype_key(self) -> ScoreDtypeKey:
        """Return the canonical ``TraitTable`` dtype key (16-bit floats share ``"bfloat16"``)."""
        if self.is_int8:
            return "int8"
        return "float32" if self.is_fp32 else "bfloat16"

    @property
    def key_element_size(self) -> int:
        """Return pooled key element size in bytes (1 for int8, 4 for float32, else 2)."""
        if self.is_int8:
            return 1
        return 4 if self.is_fp32 else 2


@dataclass(frozen=True, slots=True)
class SparseIndexerRadixInputs:
    """CPU shape metadata needed to plan sparse indexer radix top-k launches."""

    max_chunk_rows: int
    k_blocks: int
    top_k: int
    q_chunk: int = 1
    d_idx: int = 128


@dataclass(frozen=True, slots=True)
class SparseIndexerScorePlan:
    """Resolved launch plan for ``sparse_indexer_score_kernel``."""

    block_q: int
    block_h: int
    block_k: int
    block_d: int
    num_warps: int
    num_stages: int
    swap_grid: bool
    q_subs: int = 1


@dataclass(frozen=True, slots=True)
class SparseIndexerRadixPlan:
    """Resolved launch plan for sparse indexer radix top-k selection.

    ``num_splits == 1`` selects single-tile 4x8-bit LDS radix (``block_n`` up to 16384,
    0 workspace); ``num_splits >= 2`` selects parallel LDS-atomic radix (with ``cand_cap == 0``
    skipping Stage 2 filter for ``top_k > PARALLEL_HIST_MAX_TOP_K``).
    """

    num_splits: int
    cand_cap: int
    block_n: int
    finalize_block_n: int
    finalize_reg_cap: int
    hist_warps: int
    filter_warps: int
    finalize_warps: int
    single_tile_warps: int
    hist_bits: int = 11
    fused_score_hist_splits: int = 0
    fused_score_hist_max_h: int = 0
    fused_score_hist_block_k: int = 128
    fused_score_hist_warps: int = 4
    fused_score_hist_stages: int = 2
    fuse_hist_in_score: bool = True
    use_pdl: bool = False
    lds_only_fences: bool = False

    @property
    def use_parallel_hist(self) -> bool:
        """Return ``True`` when the plan runs parallel histogram + finalize stages."""
        return self.num_splits >= 2


class SparseIndexerBackend(Protocol):
    """Vendor planner protocol resolving score and radix launch plans."""

    def plan_score(
        self,
        target: AcceleratorTarget,
        inputs: SparseIndexerScoreInputs,
        *,
        num_sms: int = 0,
    ) -> SparseIndexerScorePlan: ...

    def plan_radix(
        self,
        target: AcceleratorTarget,
        inputs: SparseIndexerRadixInputs,
        *,
        num_sms: int = 0,
    ) -> SparseIndexerRadixPlan: ...


__all__ = [
    "PARALLEL_HIST_MAX_TOP_K",
    "RADIX_FINALIZE_REG_CAPS",
    "SCORE_DTYPES",
    "SCORE_HIST_HEAD_DIMS",
    "SHARED_STAGES",
    "SINGLE_TILE_MAX_K",
    "SINGLE_TILE_TWO_HALF_MAX_K",
    "ScoreDtypeKey",
    "SparseIndexerBackend",
    "SparseIndexerRadixInputs",
    "SparseIndexerRadixPlan",
    "SparseIndexerScoreInputs",
    "SparseIndexerScorePlan",
    "hist_workspace_stride",
]
