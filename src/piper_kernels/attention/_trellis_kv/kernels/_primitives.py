"""Shared Triton JIT Hadamard rotation, tail-bound, and LSE helpers for Trellis KV."""

# Triton JIT kernels use wide pointer signatures.
# pyright: reportArgumentType=false, reportAssignmentType=false, reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportUnboundVariable=false

from __future__ import annotations

import triton
import triton.language as tl

LOG2E: tl.constexpr = tl.constexpr(1.4426950408889634)
LN2: tl.constexpr = tl.constexpr(0.6931471805599453)


@triton.jit
def _signed_hadamard_signs(d, head_dim: tl.constexpr):
    """Deterministic SHA-256('piper-kernels/signed-hadamard/v1') sign vector for D=128 or D=256."""
    word_idx = d >> 5
    bit_idx = d & 31
    w = tl.where(word_idx == 0, 0xF62B39F3, 0x802576E6)
    w = tl.where(word_idx == 2, 0x910D4CFD, w)
    w = tl.where(word_idx == 3, 0x4F877B5A, w)
    if head_dim == 256:
        w = tl.where(word_idx == 4, 0x259AFA6F, w)
        w = tl.where(word_idx == 5, 0xA414A619, w)
        w = tl.where(word_idx == 6, 0xA645CCC0, w)
        w = tl.where(word_idx == 7, 0x60F53CF1, w)
    return tl.where(((w >> bit_idx) & 1) != 0, 1.0, -1.0)


@triton.jit
def _wht_inreg_rows(x, rows: tl.constexpr, head_dim: tl.constexpr):
    """Normalized in-register Walsh-Hadamard transform along D (128 or 256)."""
    x = tl.reshape(x, (rows, head_dim // 2, 2))
    a, b = tl.split(x)
    x = tl.join(a + b, a - b)

    x = tl.reshape(x, (rows, head_dim // 4, 2, 2))
    x = tl.trans(x, (0, 1, 3, 2))
    a, b = tl.split(x)
    x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

    x = tl.reshape(x, (rows, head_dim // 8, 2, 4))
    x = tl.trans(x, (0, 1, 3, 2))
    a, b = tl.split(x)
    x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

    x = tl.reshape(x, (rows, head_dim // 16, 2, 8))
    x = tl.trans(x, (0, 1, 3, 2))
    a, b = tl.split(x)
    x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

    x = tl.reshape(x, (rows, head_dim // 32, 2, 16))
    x = tl.trans(x, (0, 1, 3, 2))
    a, b = tl.split(x)
    x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

    x = tl.reshape(x, (rows, head_dim // 64, 2, 32))
    x = tl.trans(x, (0, 1, 3, 2))
    a, b = tl.split(x)
    x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

    if head_dim == 128:
        x = tl.reshape(x, (rows, 2, 64))
        x = tl.trans(x, (0, 2, 1))
        a, b = tl.split(x)
        x = tl.trans(tl.join(a + b, a - b), (0, 2, 1))
        return tl.reshape(x, (rows, 128)) * 0.08838834764831845
    else:
        x = tl.reshape(x, (rows, 2, 2, 64))
        x = tl.trans(x, (0, 1, 3, 2))
        a, b = tl.split(x)
        x = tl.trans(tl.join(a + b, a - b), (0, 1, 3, 2))

        x = tl.reshape(x, (rows, 2, 128))
        x = tl.trans(x, (0, 2, 1))
        a, b = tl.split(x)
        x = tl.trans(tl.join(a + b, a - b), (0, 2, 1))
        return tl.reshape(x, (rows, 256)) * 0.0625


@triton.jit
def _clamp_tail_bound(
    active_tail64,
    seq_q64,
    q_idx64,
    bound,
    window_span,
    sign: tl.constexpr,
):
    """Return overflow-safe clamped tail key bound ``active_tail - seq_q + q_idx + SIGN * eff``."""
    zero64 = tl.zeros((), dtype=tl.int64)
    eff = tl.minimum(zero64 + bound, window_span)
    raw = active_tail64 - seq_q64 + q_idx64 + (eff if sign > 0 else -eff)
    return tl.maximum(-1, tl.minimum(raw, active_tail64)).to(tl.int32), eff


@triton.jit
def _finalize_lse(m_i, l_i):
    """Return ``(inv_l, lse_log2)`` with ``0.0`` / ``-inf`` when ``l_i <= 0``."""
    has_any = l_i > 0.0
    safe_l = tl.maximum(l_i, 1e-30)
    inv_l = tl.where(has_any, 1.0 / safe_l, 0.0)
    lse = tl.where(has_any, m_i + tl.math.log2(safe_l), -float("inf"))
    return inv_l, lse
