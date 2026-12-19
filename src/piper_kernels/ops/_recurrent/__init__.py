"""Reusable recurrent and sequence operators (causal conv1d, Gated DeltaNet/DeltaProduct, gates).

- ``ops.py``: public entrypoints (``causal_conv1d``, ``gated_delta_net``, ``softplus_decay_gates``)
- ``validation.py``: compile-safe scalar/tensor metadata, shape, dtype, aliasing, and device checks
- ``contracts.py``: Triton-free ABI constants, plan dataclasses, and backend protocol
- ``_tuning.py``: shared conv1d and chunked GDN tuning schemas, rule matchers, and invariants
- ``_nvidia/`` & ``_amd/``: per-GPU declarative ``tuning.json`` tables and 1-shot planners
- ``dispatch.py``: shared host scratch allocation, vendor routing, and ``device_context`` launches
- ``reference.py``: exact FP32 PyTorch reference implementations
- ``kernels/``: pure Triton JIT conv1d, recurrent GDN, chunked GDN, and gate compute kernels
"""

from __future__ import annotations

from .ops import causal_conv1d, gated_delta_net, softplus_decay_gates

__all__ = [
    "causal_conv1d",
    "gated_delta_net",
    "softplus_decay_gates",
]
