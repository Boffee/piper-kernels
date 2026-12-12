"""ConvRot INT8 linear operator package.

Module layout:
- ``ops.py``: ``torch.library.custom_op`` schemas, fake impls, and ``F.linear`` / ATen dispatch.
- ``validation.py``: pure-Python operand, storage, and dispatch boundary validation.
- ``contracts.py``: 1-shot vendor-neutral plan/input/operand dataclasses and stage vocabulary.
- ``dispatch.py``: shared host orchestration and NVIDIA/AMD backend routing.
- ``kernels/``: pure GPU shared Triton GEMM, Split-K, and multi-projection kernels.
- ``reference.py``: portable PyTorch math oracle for parity testing.
- ``_nvidia/``, ``_amd/``: 4-role vendor packages (``tuning.py`` + ``tuning.json``,
  ``backend.py``, ``launch.py``, pure GPU ``kernels/``).
"""
