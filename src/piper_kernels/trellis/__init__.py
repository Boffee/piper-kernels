"""Trellis-coded weight storage.

The package README specifies the format. Encode a weight with
``TrellisStorage.from_hp`` and wrap or transcode it with
``piper_kernels.weights.convrot.trellis.ConvRotTrellisTensor``.
"""

from ._layout import TrellisLayout, resolve_block_size, resolve_layout
from ._storage import TrellisHessian, TrellisStorage

__all__ = [
    "TrellisHessian",
    "TrellisLayout",
    "TrellisStorage",
    "resolve_block_size",
    "resolve_layout",
]
