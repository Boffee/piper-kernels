"""NVIDIA Model C autotuning stages for recurrent ops (``causal_conv1d``, ``gated_delta_net``)."""

from __future__ import annotations

from dataclasses import replace

from piper_kernels.ops._recurrent._nvidia import backend as nv_backend
from piper_kernels.ops._recurrent._nvidia import tuning as nv_tuning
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

_NV = VendorPlugin(("cuda",), nv_tuning, nv_tuning.resolve_arch_tuning, nv_backend.make_backend)

_NV_GDN_RECURRENT_SHAPES: tuple[GdnRecurrentShape, ...] = (
    (64, 32, True, 1, None),
    (64, 64, True, 1, 1),
    (64, 64, True, 1, None),
    (64, 64, True, None, None),
    (64, 128, True, 1, None),
    (64, 128, True, None, None),
    (64, 128, False, None, None),
    (128, 64, True, 1, 1),
    (128, 64, True, 1, None),
    (128, 64, True, None, 1),
    (128, 64, True, None, None),
    (128, 128, True, 1, 1),
    (128, 128, True, 1, None),
    (128, 128, True, None, 1),
    (128, 128, True, None, None),
    (128, 128, False, None, None),
    (256, 128, True, 1, None),
    (256, 128, True, None, None),
    (256, 128, False, None, None),
)

_NV_GDN_CHUNK_DTYPE_ORDER: tuple[str, ...] = ("float32", "bfloat16", "float16")
_NV_GDN_CHUNK_SHAPES: tuple[GdnChunkShape, ...] = (
    ("float32", 128, 128, None),
    ("bfloat16", 64, 64, 1),
    ("bfloat16", 64, 64, None),
    ("bfloat16", 64, 128, 1),
    ("bfloat16", 64, 128, None),
    ("bfloat16", 128, 64, 1),
    ("bfloat16", 128, 64, None),
    ("bfloat16", 128, 128, 1),
    ("bfloat16", 128, 128, None),
    ("float16", 64, 128, 1),
    ("float16", 64, 128, None),
    ("float16", 128, 128, 1),
    ("float16", 128, 128, None),
)


def _nv_gdn_recurrent_specs(shape: GdnRecurrentShape) -> tuple[GdnWorkloadSpec, ...]:
    block_k, d_v, has_rms_norm, max_seq_len, max_n_h = shape
    seq_len = resolve_max_seq_len(max_seq_len)
    n_h = resolve_max_n_h(max_n_h)
    h_k, h_v = (16, 32) if d_v >= 128 else (8, 24)
    single = GdnWorkloadSpec(
        batch=1,
        seq_len=seq_len,
        h_k=h_k,
        h_v=h_v,
        d_k=block_k,
        d_v=d_v,
        n_h=n_h,
        has_state=True,
        commit=True,
        has_rms_norm=has_rms_norm,
        has_conv=True,
    )
    return (single, replace(single, batch=8 if seq_len == 1 else 4))


CONV1D = register_conv1d_stage(
    _NV,
    description=(
        "Tune NVIDIA causal_conv1d channel tiles, step warps, and prefill block_t/warps "
        "across narrow (C=256) and wide (C=1024) channel tiers."
    ),
    space=(
        CandidateFamily(
            Conv1dConfig,
            axes={
                "block_c": (64, 128),
                "step_warps": (2, 4),
                "prefill_block_t": (16, 32, 64),
                "prefill_warps": Refine((2, 4, 8), coarse=4),
            },
        ),
    ),
)

GDN_RECURRENT = register_gdn_recurrent_stage(
    _NV,
    description=(
        "Tune NVIDIA recurrent GDN decode (block_v, num_warps, fuse_norm_split_v) across "
        "block_k, d_v, has_rms_norm, M=1/multi-step, and n_h=1/multi-step GDP."
    ),
    shapes=_NV_GDN_RECURRENT_SHAPES,
    workloads_for_shape=_nv_gdn_recurrent_specs,
    seed_base=300,
    use_cuda_graph=True,
)

GDN_CHUNK = register_gdn_chunk_stage(
    _NV,
    description=(
        "Tune NVIDIA chunked GDN prefill prep, WY, scan, and output tiling/staging rules "
        "across FP32, BF16, and FP16 and single/multi-step n_h."
    ),
    shapes=_NV_GDN_CHUNK_SHAPES,
    dtype_order=_NV_GDN_CHUNK_DTYPE_ORDER,
    space=(
        GDN_CHUNK_FP32_FAMILY,
        CandidateFamily(
            GdnChunkConfig,
            name="GdnChunkConfig[16bit]",
            when=Guard(
                "16-bit chunked prefill tunes scan/output tiling, pre-decayed Q, and stages",
                lambda _t, s: s[0] != "float32",
            ),
            axes={
                "prep_block_t": Refine((8, 16), coarse=16),
                "tril_warps": 2,
                "wy_block_d": 64,
                "wy_warps": Refine((4, 8), coarse=8),
                "scan_block_v": (16, 32),
                "scan_warps": Refine((4, 8), coarse=4),
                "scan_stages": (1, 2),
                "out_pre_decay_q": (False, True),
                "out_block_k": (32, 64),
                "out_block_v": (64, 128),
                "out_warps": Refine((4, 8), coarse=8),
                "out_stages": (2, 3),
            },
        ),
    ),
)

__all__ = ["CONV1D", "GDN_CHUNK", "GDN_RECURRENT"]
