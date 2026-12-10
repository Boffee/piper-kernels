"""NVIDIA SM8x/SM12x Trellis V=1 L=11 uncentered paged & sparse KV backend.

Four-role vendor layout (docstring-only package root; import submodules directly):
- ``tuning.py`` + ``tuning.json``: Triton-free typed tuning schema, invariants, and JSON tables.
- ``backend.py``: pure 1-shot CPU-testable planner bridging ``tuning`` to ``launch``/``kernels``.
- ``launch.py``: thin mechanical scratchpad allocation and GPU kernel launch wrapper.
- ``kernels/``: pure Gluon GPU compute and PTX ISA kernels (zero ``torch`` or ``tuning`` imports).
"""
