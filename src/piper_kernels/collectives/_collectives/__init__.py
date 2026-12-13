"""Internal tuning-free role layout for GPU-driven Triton collectives.

Module map:
- ``ops.py``: Public front doors, capability/spec dataclasses, and ``CollectiveMailbox``.
- ``validation.py``: Pure-Python target probing, mailbox contracts, and operand validation.
- ``dispatch.py``: Host chunking, warmup, and ``device_context`` kernel launch orchestration.
- ``kernels.py``: Pure cross-accelerator ``@triton.jit`` compute kernels.
- ``reference.py``: Portable FP32-accumulated PyTorch reference oracles for parity testing.
"""

from __future__ import annotations

from .ops import (
    CollectiveCapabilities,
    CollectiveMailbox,
    CollectiveMailboxSpecs,
    CollectiveOp,
    CollectiveTransport,
    all_gather,
    all_reduce,
    barrier,
    collective_capabilities,
    collective_mailbox_specs,
    reduce_scatter,
)

__all__ = [
    "CollectiveCapabilities",
    "CollectiveMailbox",
    "CollectiveMailboxSpecs",
    "CollectiveOp",
    "CollectiveTransport",
    "all_gather",
    "all_reduce",
    "barrier",
    "collective_capabilities",
    "collective_mailbox_specs",
    "reduce_scatter",
]
