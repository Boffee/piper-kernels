"""AMD gfx1200/gfx1201 Trellis V=1 L=11 uncentered paged & sparse KV backend.

Three-pillar vendor layout:
- ``tuning/``: pure Triton-free per-architecture tuning tables (``gfx1200``, ``gfx1201``).
- ``backend.py``: single host bridge resolving ``tuning/`` and launching ``kernels/``.
- ``kernels/``: pure Gluon GPU compute and ISA kernels (zero ``tuning/`` imports).
"""

from __future__ import annotations

from . import backend, kernels, tuning
from .backend import BACKEND

__all__ = [
    "BACKEND",
    "backend",
    "kernels",
    "tuning",
]
