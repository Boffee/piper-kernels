"""Pure-CPU contracts, operand dataclasses, plans, and protocols for sparse ConvRot projections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.attention._piper._budget import _SparsePiperRatioProfile
from piper_kernels.attention._piper.contracts import MEAN_ROUTING

if TYPE_CHECKING:
    import torch

type ProjectionOperation = Literal["query", "key", "value"]

SHARED_STAGES: frozenset[str] = frozenset({"query", "key", "value"})
HEAD_DIM_VALUES: tuple[int, ...] = (64, 128)
TILE_ROWS = 64
DENSE_RATIO_PROFILE = _SparsePiperRatioProfile(())


def resolve_row_block_launches(
    sequence_rows: int,
    block_m: int,
    *,
    start_row_block: int = 0,
    num_row_blocks: int | None = None,
) -> tuple[tuple[int, int, bool], ...]:
    """Return ``(row_blocks, row_block_offset, aligned_rows)`` launches for full or partial runs."""
    full_row_blocks = sequence_rows // block_m
    if start_row_block != 0 or num_row_blocks is not None:
        if start_row_block < 0:
            raise ValueError("start_row_block must be non-negative")
        if num_row_blocks is None:
            if sequence_rows % block_m != 0:
                raise ValueError("partial row-block launches require full block_m alignment")
            block_count = full_row_blocks - start_row_block
        else:
            block_count = num_row_blocks
        if block_count < 0 or start_row_block + block_count > full_row_blocks:
            raise ValueError(
                "partial row-block range must stay within full block_m blocks of sequence_length"
            )
        return ((block_count, start_row_block, True),) if block_count > 0 else ()

    launches: list[tuple[int, int, bool]] = []
    if full_row_blocks:
        launches.append((full_row_blocks, 0, True))
    if sequence_rows % block_m:
        launches.append((1, full_row_blocks, False))
    return tuple(launches)


type QueryOutput = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
type KeyOutput = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]
type ValueOutput = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True, slots=True)
class SparseProjectionInputs:
    """Pure-CPU shape and alignment inputs for sparse Q/K/V projection planning."""

    operation: ProjectionOperation
    head_dim: int
    input_features: int
    heads: int
    rotary_dim: int = 0
    operands_aligned: bool = False


@dataclass(frozen=True, slots=True)
class SparseQueryOperands:
    """Validated runtime tensor operands for one sparse query-window projection."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    norm_weight: torch.Tensor | None
    cos: torch.Tensor | None
    sin: torch.Tensor | None
    norm_epsilon: float | None
    softmax_scale: float
    routing_mode: int
    block_lengths: torch.Tensor | None
    chunk_start: int
    chunk_rows: int
    out: QueryOutput
    bias: torch.Tensor | None = None
    emit_summaries: bool = True


@dataclass(frozen=True, slots=True)
class SparseKeyOperands:
    """Validated runtime tensor operands for one sparse key projection."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    norm_weight: torch.Tensor | None
    cos: torch.Tensor | None
    sin: torch.Tensor | None
    norm_epsilon: float | None
    routing_mode: int
    block_lengths: torch.Tensor | None
    out: KeyOutput
    bias: torch.Tensor | None = None
    start_row_block: int = 0
    num_row_blocks: int | None = None
    emit_summaries: bool = True


@dataclass(frozen=True, slots=True)
class SparseValueOperands:
    """Validated runtime tensor operands for one sparse value projection."""

    input_qdata: torch.Tensor
    input_scale: torch.Tensor
    weight_qdata: torch.Tensor
    weight_scale: torch.Tensor
    block_lengths: torch.Tensor | None
    out: ValueOutput
    bias: torch.Tensor | None = None
    start_row_block: int = 0
    num_row_blocks: int | None = None


@dataclass(frozen=True, slots=True)
class SparseProjectionPlan:
    """Resolved vendor kernel choice and launch geometry for one sparse projection."""

    kernel: str
    block_m: int
    block_k: int
    heads_per_program: int
    num_warps: int
    num_stages: int
    group_m: int = 0
    round_rsqrt_to_nearest: bool = False
    lds_only_fences: bool = False
    packed_value_layout: bool = False
    waves_per_eu: str | None = None

    @property
    def uses_gluon(self) -> bool:
        """Return whether this plan dispatches to a vendor Gluon kernel."""
        return self.kernel != "triton"

    def iter_row_block_launches(
        self,
        batch: int,
        sequence_rows: int,
        input_features: int,
        heads: int,
        *,
        start_row_block: int = 0,
        num_row_blocks: int | None = None,
    ) -> tuple[tuple[tuple[int, int, int], int, bool, bool], ...]:
        """Return ``(grid, row_block_offset, aligned_rows, aligned_projection)`` launches."""
        head_blocks = (heads + self.heads_per_program - 1) // self.heads_per_program
        aligned_shape = input_features % self.block_k == 0 and heads % self.heads_per_program == 0
        return tuple(
            (
                (row_blocks, head_blocks, batch),
                row_block_offset,
                aligned_rows,
                aligned_rows and aligned_shape,
            )
            for row_blocks, row_block_offset, aligned_rows in resolve_row_block_launches(
                sequence_rows,
                self.block_m,
                start_row_block=start_row_block,
                num_row_blocks=num_row_blocks,
            )
        )


class SparseProjectionBackend(Protocol):
    """Consume validated prepared inputs and fill caller-owned sparse Q/K/V storage.

    INT8 projection accumulates in INT32. Intermediate precision, compute tiles,
    fusion boundaries, launch counts, and device primitives belong to the
    implementation, not query-chunk orchestration. They do not change per-token
    Q/K/V quantization, K64/V64 centering, or 64-row routing summaries.
    """

    @property
    def overlap_streams(self) -> bool:
        """Whether multi-chunk attention and output projection should overlap on side streams."""
        ...

    def plan_projection(
        self,
        target: AcceleratorTarget,
        inputs: SparseProjectionInputs,
    ) -> SparseProjectionPlan:
        """Resolve ``inputs`` into a complete vendor ``SparseProjectionPlan``."""
        ...

    def project_query(
        self,
        operands: SparseQueryOperands,
        *,
        plan: SparseProjectionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Fill ``(Q[B,H,S,D], scales[B,H,S], summaries[B,H,S/64,D])``, D=64 or 128."""
        ...

    def project_key(
        self,
        operands: SparseKeyOperands,
        *,
        plan: SparseProjectionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Fill ``(K, scales[B,H,S], center, center_scales, summaries, auxiliary)``, D=64 or 128."""
        ...

    def project_value(
        self,
        operands: SparseValueOperands,
        *,
        plan: SparseProjectionPlan | None = None,
        target: AcceleratorTarget | None = None,
    ) -> None:
        """Fill ``(V[B,H,T,D,64], multipliers[B,H,S], value_mean[B,H,T,D])``, D=64 or 128."""
        ...


__all__ = [
    "DENSE_RATIO_PROFILE",
    "HEAD_DIM_VALUES",
    "MEAN_ROUTING",
    "SHARED_STAGES",
    "TILE_ROWS",
    "KeyOutput",
    "ProjectionOperation",
    "QueryOutput",
    "SparseKeyOperands",
    "SparseProjectionBackend",
    "SparseProjectionInputs",
    "SparseProjectionPlan",
    "SparseQueryOperands",
    "SparseValueOperands",
    "ValueOutput",
    "resolve_row_block_launches",
]
