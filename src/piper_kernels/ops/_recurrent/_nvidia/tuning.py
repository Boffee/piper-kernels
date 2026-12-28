"""NVIDIA SM8x/SM12x V2 closed-vocabulary tuning schema and loader for recurrent ops."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from piper_kernels._triton.targets import SUPPORTED_NVIDIA_ARCHITECTURES, AcceleratorTarget
from piper_kernels._tuning import (
    BlockConfig,
    BlockSpec,
    DispatchThreshold,
    LeafConfig,
    ThresholdSpec,
    TileConfig,
    TileSpec,
    TraitTable,
    TraitTableSpec,
    TraitValue,
    TuningSchema,
)

from ..contracts import (
    GDN_CHUNK_DTYPES,
    GDN_CHUNK_HEAD_DIMS,
    GDN_CHUNK_MIN_SEQ_LEN,
    GDN_CHUNK_PRECISION_DTYPES,
    GDN_CHUNK_SIZE,
    GDN_RECURRENT_HEAD_DIMS,
)


@dataclass(frozen=True, slots=True)
class NvidiaArchTuning:
    """Complete per-GPU NVIDIA V2 tuning table for recurrent operators."""

    conv1d_step: BlockConfig
    conv1d_prefill: TileConfig
    gdn_recurrent: TraitTable[BlockConfig]
    split_v_norm_max_seq_len: DispatchThreshold
    gdn_chunk_wy: TraitTable[BlockConfig]
    gdn_chunk_scan: TraitTable[BlockConfig]
    gdn_chunk_output: TraitTable[TileConfig]


def _check_recurrent_entry(key: tuple[TraitValue, ...], cfg: LeafConfig, _arch: str | None) -> None:
    assert isinstance(cfg, BlockConfig)
    (head_dim,) = key
    if head_dim == 128 and cfg.block_size > 32:
        raise ValueError(
            f"gdn_recurrent[head_dim=128] requires block_size <= 32 on NVIDIA, got {cfg.block_size}"
        )
    if head_dim == 256 and cfg.block_size > 16:
        raise ValueError(
            f"gdn_recurrent[head_dim=256] requires block_size <= 16 on NVIDIA, got {cfg.block_size}"
        )


def _check_chunk_scan_entry(
    key: tuple[TraitValue, ...], cfg: LeafConfig, _arch: str | None
) -> None:
    assert isinstance(cfg, BlockConfig)
    dtype_key, _head_dim = key
    if dtype_key == "float32" and cfg.num_stages > 1:
        raise ValueError(
            f"gdn_chunk_scan[float32] requires num_stages=1 on NVIDIA, got {cfg.num_stages}"
        )


def _check_chunk_output_entry(
    key: tuple[TraitValue, ...], cfg: LeafConfig, _arch: str | None
) -> None:
    assert isinstance(cfg, TileConfig)
    (dtype_key,) = key
    if dtype_key != "bfloat16" and cfg.variant is not None:
        raise ValueError(
            f"gdn_chunk_output[{dtype_key}] requires variant=None "
            f"(pre_decay_q is only safe for BF16 exponent range), got {cfg.variant!r}"
        )
    if dtype_key == "float32":
        if cfg.block_n > 64 or cfg.num_stages > 1:
            raise ValueError(
                "gdn_chunk_output[float32] requires block_n<=64, num_stages=1, "
                f"got {(cfg.block_n, cfg.num_stages)}"
            )
    else:
        if cfg.block_n < 64:
            raise ValueError(
                f"gdn_chunk_output[{dtype_key}] requires block_n>=64, got {cfg.block_n}"
            )
        if cfg.num_stages < 2:
            raise ValueError(
                f"gdn_chunk_output[{dtype_key}] requires num_stages>=2, got {cfg.num_stages}"
            )


SCHEMA: TuningSchema[NvidiaArchTuning] = TuningSchema(
    arch_type=NvidiaArchTuning,
    supported_archs=SUPPORTED_NVIDIA_ARCHITECTURES,
    stages={
        "conv1d_step": BlockSpec(
            block_size_values=(64, 128),
            num_warps_values=(2, 4),
        ),
        "conv1d_prefill": TileSpec(
            block_m_values=(16, 32),
            block_n_values=(64, 128),
            block_k_values=(0,),
            num_warps_values=(2, 4, 8),
            num_stages_values=(1,),
        ),
        "gdn_recurrent": TraitTableSpec(
            traits=("head_dim",),
            keys=tuple((hd,) for hd in GDN_RECURRENT_HEAD_DIMS),
            leaf=BlockSpec(
                block_size_values=(16, 32, 64),
                num_warps_values=(2, 4, 8),
            ),
            key_check=_check_recurrent_entry,
        ),
        "split_v_norm_max_seq_len": ThresholdSpec(
            min_limit=0,
            max_limit=GDN_CHUNK_MIN_SEQ_LEN - 1,
        ),
        "gdn_chunk_wy": TraitTableSpec(
            traits=("dtype",),
            keys=tuple((dt,) for dt in GDN_CHUNK_PRECISION_DTYPES),
            leaf=BlockSpec(
                block_size_values=(64,),
                num_warps_values=(4, 8),
            ),
        ),
        "gdn_chunk_scan": TraitTableSpec(
            traits=("dtype", "head_dim"),
            keys=tuple((dt, hd) for dt in GDN_CHUNK_PRECISION_DTYPES for hd in GDN_CHUNK_HEAD_DIMS),
            leaf=BlockSpec(
                block_size_values=(16, 32),
                num_warps_values=(4, 8),
                num_stages_values=(1, 2),
            ),
            key_check=_check_chunk_scan_entry,
        ),
        "gdn_chunk_output": TraitTableSpec(
            traits=("dtype",),
            keys=tuple((dt,) for dt in GDN_CHUNK_DTYPES),
            leaf=TileSpec(
                block_m_values=(GDN_CHUNK_SIZE,),
                block_n_values=(32, 64, 128),
                block_k_values=(32, 64),
                num_warps_values=(4, 8),
                num_stages_values=(1, 2, 3),
                variant_values=(None, "pre_decay_q"),
            ),
            key_check=_check_chunk_output_entry,
        ),
    },
)


def validate_tuning(tuning: NvidiaArchTuning, *, arch: str | None = None) -> None:
    """Validate physical, ABI, and completeness invariants for an NVIDIA recurrent table."""
    SCHEMA.validate(tuning, arch=arch)


TUNING_DATA_PATH = Path(__file__).with_name("tuning.json")
VENDOR_STAGES: frozenset[str] = frozenset()
ARCH_TUNINGS: Mapping[str, NvidiaArchTuning] = SCHEMA.load(TUNING_DATA_PATH)


def resolve_arch_tuning(target: AcceleratorTarget) -> NvidiaArchTuning | None:
    """Resolve the per-GPU NVIDIA tuning table for ``target``, or ``None`` if unsupported."""
    return target.resolve_tuning(ARCH_TUNINGS)


__all__ = [
    "ARCH_TUNINGS",
    "SCHEMA",
    "TUNING_DATA_PATH",
    "VENDOR_STAGES",
    "NvidiaArchTuning",
    "resolve_arch_tuning",
    "validate_tuning",
]
