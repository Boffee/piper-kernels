"""NVIDIA SM80+/SM12x persistent FP16x2 Viterbi interface for Trellis v4 (V=2, L=18).

TODO(trellis-v4): Port the persistent Gluon FP16x2 Viterbi search and traceback kernels
for Trellis v4 (see ``src/piper_kernels/trellis/README.md`` for the frozen wire format
and SM12x handoff contract):

- ``VECTOR_DIM = 2``, ``STATE_BITS = 18`` (coarse ``L_coarse in {14, 16}`` + final ``L = 18``),
  per-step widths ``k_t in [4..12]`` (4 bits = 2.0 bpw .. 12 bits = 6.0 bpw).
- ``w_norm_h`` has shape ``[N, T, 2]`` (``torch.float16``) holding ``(w / p2) * FP16_SCALE``
  for each V=2 weight pair ``(w0, w1)`` in reverse walk order.
- ``scale_codes`` has shape ``[N]`` (``torch.uint8``) holding ``m_b in [1, 63]``; each
  18-bit state ``s`` decodes to canonical integer pair ``(q0, q1)`` via chained 24-bit
  hash ``h0 = (0x009E3779 * s) & 0xFFFFFFFF``, ``h1 = (0x006B43A9 * (h0 & 0xFFFFFF)) & 0xFFFFFFFF``,
  ``n_i = byte_sum(h_i) - 510``, ``q_i = (n_i * m_b + 128) >> 8`` in ``[-126, 126]``.
- Step distortion is ``(w0_h - q0 * FP16_SCALE)^2 + (w1_h - q1 * FP16_SCALE)^2``.
- With ``cost_only=True``, return minimum final costs ``[N]`` (``torch.float16``).
- Otherwise trace back steps ``write_bp_from..T-1`` and return 18-bit states
  ``[N, T - write_bp_from]`` (``torch.int64``).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

FP16_SCALE = 0.03125
"""Exact 2^-5 multiplier for normalized weights and decoded INT8 codes in FP16."""

SHARED_NEED = 96 * 1024 + 128
"""Opt-in shared memory per CTA budget for persistent Viterbi kernels."""


def _supports_properties(capability: tuple[int, int], shared_optin: int) -> bool:
    """Whether an NVIDIA device with ``(capability, shared_optin)`` meets hardware requirements."""
    return capability >= (8, 0) and shared_optin >= SHARED_NEED


def supports_device(device: torch.device) -> bool:
    """Whether ``run_viterbi`` runs on ``device``.

    Returns ``False`` until the Trellis v4 (V=2, L=18) NVIDIA persistent Viterbi port lands.
    """
    del device
    return False


def run_viterbi(
    state_bits: int,
    step_widths: Sequence[int],
    w_norm_h: torch.Tensor,
    scale_codes: torch.Tensor,
    overlap: torch.Tensor | None = None,
    *,
    cost_only: bool = False,
    write_bp_from: int = 0,
) -> torch.Tensor:
    """Run FP16x2 V=2 Viterbi over ``w_norm_h [N, T, 2]`` and ``scale_codes [N]``.

    Raises ``NotImplementedError`` until the parallel NVIDIA SM12x Trellis v4 port lands.
    """
    del state_bits, step_widths, w_norm_h, scale_codes, overlap, cost_only, write_bp_from
    raise NotImplementedError(
        "Trellis v4 (V=2, L=18) NVIDIA persistent Viterbi is pending the parallel SM12x port; "
        "see src/piper_kernels/trellis/README.md for the frozen contract."
    )


__all__ = ["FP16_SCALE", "SHARED_NEED", "run_viterbi", "supports_device"]
