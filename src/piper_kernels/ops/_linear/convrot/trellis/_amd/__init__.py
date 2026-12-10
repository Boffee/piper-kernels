"""AMD gfx1200/gfx1201 ConvRot Trellis linear backend.

Four-role vendor layout (docstring-only package root; import submodules directly):
- ``tuning.py`` + ``tuning.json``: Triton-free typed tuning schema, invariants, and JSON tables.
- ``backend.py``: pure 1-shot CPU-testable planner bridging ``tuning`` to ``launch``/``kernels``.
- ``launch.py``: thin mechanical GPU kernel launcher and offline ISA compiler.
- ``kernels/``: pure Gluon GPU compute kernels (zero ``torch``, ``device_context``, or ``tuning``).
"""
