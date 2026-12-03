"""Trellis-coded weight storage and encoding API.

The package README specifies the format. Encode a weight with
``TrellisStorage.from_hp`` and wrap or transcode it with
``piper_kernels.weights.ConvRotTrellisTensor``.
"""

from __future__ import annotations

from ._layout import TrellisLayout, resolve_block_size, resolve_layout
from ._storage import TrellisHessian, TrellisStorage

__all__ = [
    "TrellisHessian",
    "TrellisLayout",
    "TrellisStorage",
    "resolve_block_size",
    "resolve_layout",
]
