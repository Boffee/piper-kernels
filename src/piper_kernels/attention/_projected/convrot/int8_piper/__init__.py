"""ConvRot INT8 projection fusion for dense Piper Attention (import submodules directly).

Module layout:
- ``ops.py``: ``torch.library.custom_op`` registrations and fake implementations.
- ``validation.py``: Pure-Python Q/K/V/output/residual validation and output allocation.
- ``contracts.py``: Triton-free operand bundles, 1-shot plan dataclasses, and backend protocol.
- ``dispatch.py``: Shared orchestration, query-window scheduling, and lazy vendor routing.
- ``_launch.py``: Shared Triton host launchers wrapped in ``device_context``.
- ``kernels.py``: Pure shared ``@triton.jit`` Q/K/V and V1024 chunk-mean kernels.
- ``reference.py``: Portable FP32/FP64 math oracle for dense Q/K/V projections.
- ``_nvidia/``, ``_amd/``: 4-role vendor packages (``tuning.py`` + ``tuning.json``,
  ``backend.py``, ``launch.py``, and pure GPU ``kernels/``).
"""
