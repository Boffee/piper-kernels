"""Offline 7-target zero-spill compilation tests for ``ring_kv_attention``."""

from __future__ import annotations

import functools
import sys

import pytest
import torch
from _compile_matrix import arch_covering_params
from _compile_resources import compile_and_assert_zero_spills, cuda_target, hip_target
from triton.backends.compiler import GPUTarget

from piper_kernels.attention._ring_kv import dispatch as _ring_kv_dispatch

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="offline compiler coverage on Linux"
)

type _AttnCase = tuple[
    int,
    int,
    int,
    bool,
    torch.dtype,
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
]
type _ReduceCase = tuple[
    int, int, bool, torch.dtype, int | None, bool, bool, bool, bool, torch.dtype | None
]

_DTYPE_TAGS = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}


def _attn_case_id(target: GPUTarget, case: _AttnCase) -> str:
    d, m, gqa, pack, dt, extra, wl, wr, partials, lse, wide = case
    flags = (
        ("p" if pack else "")
        + ("e" if extra else "")
        + ("l" if wl else "")
        + ("r" if wr else "")
        + ("P" if partials else "d")
        + ("L" if lse else "")
        + ("W" if wide else "")
    )
    return f"{target.backend}-{target.arch}-d{d}-m{m}-g{gqa}-{_DTYPE_TAGS[dt]}-{flags}"


def _reduce_case_id(target: GPUTarget, case: _ReduceCase) -> str:
    d, gqa, pack, dt, bs, lse, sinks, gate, scalar_g, gdt = case
    g_tag = ""
    if gate:
        g_tag = ("Gs" if scalar_g else "Gd") + ("" if gdt is None else _DTYPE_TAGS[gdt])
    s_tag = "s1" if bs == 1 else "sN"
    flags = (
        f"{s_tag}-" + ("p" if pack else "") + ("L" if lse else "") + ("S" if sinks else "") + g_tag
    )
    return f"{target.backend}-{target.arch}-d{d}-g{gqa}-{_DTYPE_TAGS[dt]}-{flags}"


# Cover D=64/128/256, BF16/FP16, pack_gqa, direct output + LSE, and Split-KV/epilogue partials
# (bm=16 decode, bm=32 draft, bm=64 wide prefill) with DFlash2 and SWA window bounds.
_ATTN_CORE: tuple[_AttnCase, ...] = (
    (64, 16, 4, True, torch.float16, True, True, True, False, True, False),
    (64, 32, 8, True, torch.bfloat16, True, True, True, False, True, False),
    (64, 64, 1, False, torch.bfloat16, False, True, False, True, False, False),
    (128, 16, 16, True, torch.bfloat16, False, True, True, True, False, False),
    (128, 32, 16, True, torch.bfloat16, True, True, False, True, False, False),
    (128, 128, 16, True, torch.bfloat16, True, True, True, False, True, False),
    (128, 64, 1, False, torch.float16, False, True, True, True, False, True),
    (256, 32, 4, True, torch.bfloat16, True, True, False, True, False, False),
    (256, 16, 4, True, torch.bfloat16, True, True, True, False, True, False),
    (256, 64, 1, False, torch.float16, False, True, True, True, False, False),
)

_REDUCE_CORE: tuple[_ReduceCase, ...] = (
    (64, 4, True, torch.float16, None, True, True, True, True, None),
    (128, 16, True, torch.bfloat16, 1, True, True, True, False, torch.float32),
    (128, 16, True, torch.bfloat16, None, True, True, True, False, torch.float32),
    (128, 1, False, torch.bfloat16, None, False, False, False, True, None),
    (256, 4, True, torch.bfloat16, 1, True, True, True, False, torch.float32),
    (256, 4, True, torch.bfloat16, None, True, True, True, False, torch.float32),
)

_ATTN_COMPILE_CASES = [
    *arch_covering_params(
        _ATTN_CORE,
        primary=cuda_target(120),
        split=(cuda_target(89), cuda_target(80)),
        both=(1, 5, 8),
        canaries=(
            (cuda_target(86), _ATTN_CORE[5]),
            (cuda_target(86), _ATTN_CORE[8]),
            (cuda_target(121), _ATTN_CORE[5]),
            (cuda_target(121), _ATTN_CORE[8]),
        ),
        id_fn=_attn_case_id,
    ),
    *arch_covering_params(
        _ATTN_CORE,
        primary=hip_target("gfx1201"),
        canaries=(
            (hip_target("gfx1200"), _ATTN_CORE[5]),
            (hip_target("gfx1200"), _ATTN_CORE[8]),
        ),
        id_fn=_attn_case_id,
    ),
]

_REDUCE_COMPILE_CASES = [
    *arch_covering_params(
        _REDUCE_CORE,
        primary=cuda_target(120),
        split=(cuda_target(89), cuda_target(80)),
        both=(2, 5),
        canaries=(
            (cuda_target(86), _REDUCE_CORE[4]),
            (cuda_target(86), _REDUCE_CORE[5]),
            (cuda_target(121), _REDUCE_CORE[5]),
        ),
        id_fn=_reduce_case_id,
    ),
    *arch_covering_params(
        _REDUCE_CORE,
        primary=hip_target("gfx1201"),
        canaries=(
            (hip_target("gfx1200"), _REDUCE_CORE[4]),
            (hip_target("gfx1200"), _REDUCE_CORE[5]),
        ),
        id_fn=_reduce_case_id,
    ),
]

_STRICT_COMPILE_FN = functools.partial(
    compile_and_assert_zero_spills,
    max_sgpr_spills=0,
    check_global_scratch=True,
)


@pytest.mark.parametrize(
    (
        "target",
        "head_dim",
        "m_real",
        "gqa",
        "pack_gqa",
        "float_dtype",
        "has_extra",
        "has_left",
        "has_right",
        "emit_partials",
        "store_lse",
        "prefer_wide_m",
    ),
    _ATTN_COMPILE_CASES,
)
def test_ring_kv_attention_compile_zero_spills(  # noqa: PLR0913, PLR0917 - parametrized probe
    target: GPUTarget,
    head_dim: int,
    m_real: int,
    gqa: int,
    pack_gqa: bool,
    float_dtype: torch.dtype,
    has_extra: bool,
    has_left: bool,
    has_right: bool,
    emit_partials: bool,
    store_lse: bool,
    prefer_wide_m: bool,
) -> None:
    _ring_kv_dispatch.compile_ring_kv_attention_kernel(
        target,
        head_dim=head_dim,
        m_real=m_real,
        gqa=gqa,
        pack_gqa=pack_gqa,
        float_dtype=float_dtype,
        has_extra=has_extra,
        has_left=has_left,
        has_right=has_right,
        emit_partials=emit_partials,
        store_lse=store_lse,
        prefer_wide_m=prefer_wide_m,
        compile_fn=_STRICT_COMPILE_FN,
    )


@pytest.mark.parametrize(
    (
        "target",
        "head_dim",
        "gqa",
        "pack_gqa",
        "float_dtype",
        "block_s",
        "store_lse",
        "has_sinks",
        "has_gate",
        "gate_is_scalar",
        "gate_dtype",
    ),
    _REDUCE_COMPILE_CASES,
)
def test_ring_kv_split_reduce_compile_zero_spills(  # noqa: PLR0913, PLR0917 - parametrized probe
    target: GPUTarget,
    head_dim: int,
    gqa: int,
    pack_gqa: bool,
    float_dtype: torch.dtype,
    block_s: int | None,
    store_lse: bool,
    has_sinks: bool,
    has_gate: bool,
    gate_is_scalar: bool,
    gate_dtype: torch.dtype | None,
) -> None:
    _ring_kv_dispatch.compile_ring_kv_split_reduce_kernel(
        target,
        head_dim=head_dim,
        gqa=gqa,
        pack_gqa=pack_gqa,
        float_dtype=float_dtype,
        block_s=block_s,
        store_lse=store_lse,
        has_sinks=has_sinks,
        has_gate=has_gate,
        gate_is_scalar=gate_is_scalar,
        gate_dtype=gate_dtype,
        compile_fn=_STRICT_COMPILE_FN,
    )
