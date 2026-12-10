"""ConvRot Trellis linear operator package.

Layout:
- ``contracts.py``: 1-shot backend plan/input contracts and shared scratch constants.
- ``dispatch.py``: shared host orchestration and chunked scratch-decode fallback.
- ``_compile.py``: offline multi-target ISA compilation via vendor backends.
- ``_ops.py`` / ``_functional.py`` / ``reference.py``: custom-op schemas, dispatch, reference.
- ``_amd/`` & ``_nvidia/``: 4-role vendor packages (``tuning.py``+``tuning.json``,
  ``backend.py``, ``launch.py``, pure GPU ``kernels/``).
"""
