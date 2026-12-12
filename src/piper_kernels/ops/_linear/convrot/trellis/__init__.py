"""ConvRot Trellis linear operator package.

Layout:
- ``ops.py``: ``torch.library.custom_op`` schemas, fake impls, and ``F.linear`` / ATen dispatch.
- ``validation.py``: pure-Python operand, storage, and dispatch boundary validation.
- ``contracts.py``: 1-shot backend plan/input contracts and shared scratch constants.
- ``dispatch.py``: shared host orchestration and chunked scratch-decode fallback.
- ``_compile.py``: offline multi-target ISA compilation via vendor backends.
- ``reference.py``: portable PyTorch math reference for parity testing.
- ``_amd/`` & ``_nvidia/``: 4-role vendor packages (``tuning.py``+``tuning.json``,
  ``backend.py``, ``launch.py``, pure GPU ``kernels/``).
"""
