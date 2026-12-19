"""AMD RDNA4 Model C autotuning stages for recurrent ops (causal conv1d and Gated DeltaNet)."""

from __future__ import annotations

from piper_kernels.ops._recurrent._amd import backend as amd_backend
from piper_kernels.ops._recurrent._amd import tuning as amd_tuning
from piper_kernels.ops._recurrent._tuning import Conv1dConfig, GdnChunkConfig

from ..engine import CandidateFamily, Guard, Refine, VendorPlugin
from ._harness import (
    GDN_CHUNK_FP32_FAMILY,
    GdnChunkShape,
    GdnRecurrentShape,
    GdnWorkloadSpec,
    register_conv1d_stage,
    register_gdn_chunk_stage,
    register_gdn_recurrent_stage,
    resolve_max_n_h,
    resolve_max_seq_len,
)

_AMD = VendorPlugin(("hip",), amd_tuning, amd_tuning.resolve_arch_tuning, amd_backend.make_backend)

_AMD_GDN_RECURRENT_SHAPES: tuple[GdnRecurrentShape, ...] = (
    (64, 32, True, None, None),
    (64, 64, True, None, None),
    (64, 128, True, None, None),
    (64, 128, False, None, None),
    (128, 32, True, None, None),
    (128, 64, True, 1, None),
    (128, 64, True, None, None),
    (128, 128, True, 1, None),
    (128, 128, True, None, None),
    (128, 128, False, 3, None),
    (128, 128, False, None, None),
    (256, 128, False, None, None),
)

_AMD_GDN_CHUNK_DTYPE_ORDER: tuple[str, ...] = ("float32", "bfloat16")
_AMD_GDN_CHUNK_SHAPES: tuple[GdnChunkShape, ...] = (
    ("float32", 128, 32, None),
    ("float32", 128, 128, None),
    ("bfloat16", 64, 64, None),
    ("bfloat16", 64, 128, None),
    ("bfloat16", 128, 64, 1),
    ("bfloat16", 128, 64, None),
    ("bfloat16", 128, 128, 1),
    ("bfloat16", 128, 128, None),
)


def _amd_gdn_recurrent_specs(shape: GdnRecurrentShape) -> tuple[GdnWorkloadSpec, ...]:
    block_k, d_v, has_rms_norm, max_seq_len, max_n_h = shape
    return (
        GdnWorkloadSpec(
            batch=1,
            seq_len=resolve_max_seq_len(max_seq_len),
            h_k=8 if d_v <= 64 else 16,
            h_v=24 if d_v <= 64 else 32,
            d_k=block_k,
            d_v=d_v,
            n_h=resolve_max_n_h(max_n_h),
            has_state=False,
            commit=True,
            has_rms_norm=has_rms_norm,
            has_conv=True,
        ),
    )


CONV1D = register_conv1d_stage(
    _AMD,
    description=(
        "Tune AMD RDNA4 causal_conv1d channel tiles, step warps, and prefill block_t/warps "
        "across narrow (C=256) and wide (C=1024) channel tiers."
    ),
    space=(
        CandidateFamily(
            Conv1dConfig,
            axes={
                "block_c": (64, 128),
                "step_warps": (2, 4),
                "prefill_block_t": (16, 32),
                "prefill_warps": Refine((2, 4, 8), coarse=4),
            },
        ),
    ),
)

GDN_RECURRENT = register_gdn_recurrent_stage(
    _AMD,
    description=(
        "Tune AMD RDNA4 recurrent GDN decode (block_v, num_warps, fuse_norm_split_v) across "
        "block_k, d_v, has_rms_norm, short/multi-step seq_len, and multi-step GDP."
    ),
    shapes=_AMD_GDN_RECURRENT_SHAPES,
    workloads_for_shape=_amd_gdn_recurrent_specs,
    seed_base=350,
)

GDN_CHUNK = register_gdn_chunk_stage(
    _AMD,
    description=(
        "Tune AMD RDNA4 chunked GDN prefill prep, WY, scan, and output tiling/warps "
        "across FP32 and 16-bit (BF16/FP16) buckets and single/multi-step n_h."
    ),
    shapes=_AMD_GDN_CHUNK_SHAPES,
    dtype_order=_AMD_GDN_CHUNK_DTYPE_ORDER,
    space=(
        GDN_CHUNK_FP32_FAMILY,
        CandidateFamily(
            GdnChunkConfig,
            name="GdnChunkConfig[rdna4_16bit]",
            when=Guard(
                "RDNA4 16-bit chunked prefill tunes WY, scan, and output tiles/warps",
                lambda _t, s: s[0] != "float32",
            ),
            axes={
                "prep_block_t": Refine((8, 16), coarse=8),
                "tril_warps": 2,
                "wy_block_d": (64, 128),
                "wy_warps": Refine((4, 8), coarse=8),
                "scan_block_v": (16, 32, 64),
                "scan_warps": (4, 8),
                "scan_stages": 1,
                "out_pre_decay_q": False,
                "out_block_k": Refine((32, 64), coarse=64),
                "out_block_v": (64, 128),
                "out_warps": (4, 8),
                "out_stages": 1,
            },
        ),
    ),
    probe_fp16_with_bf16=True,
)

__all__ = ["CONV1D", "GDN_CHUNK", "GDN_RECURRENT"]
