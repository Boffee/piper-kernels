"""Circular ring-buffer + ephemeral suffix FlashAttention (``ring_kv_attention``).

4-role V2 tuned package layout:
- ``ops.py``: public API, ``torch.library.custom_op``, fake/autograd/view registrations.
- ``validation.py``: Triton-free input, window, sink, gate, and ConvRot validation.
- ``contracts.py`` / ``_planning.py``: Triton-free inputs, plans, and L0 Split-KV WaveSchedule
  planning.
- ``_nvidia/`` / ``_amd/``: vendor V2 ``tuning.json``, closed-vocabulary ``tuning.py`` schemas, and
  1-shot ``backend.py`` planners.
- ``dispatch.py``: host orchestration, vendor routing, and Triton launches.
- ``kernels.py``: pure shared Triton GPU kernels (main attention + Split-KV reduce/epilogue).
- ``reference.py``: exact pure-PyTorch FP32 reference oracle for parity tests.
"""

from __future__ import annotations

from .ops import ring_kv_attention

__all__ = ["ring_kv_attention"]
