"""ConvRot INT8 static-scale 3x3x3 Conv3D operator package.

Module layout:
- ``ops.py``: ``torch.library.custom_op`` schema, fake impl, and ``F.conv3d`` / ATen dispatch.
- ``validation.py``: pure-Python argument, storage, layout, and GroupNorm boundary checks.
- ``contracts.py``: Triton-free plan/input/operand dataclasses, stage vocabulary, and shape math.
- ``dispatch.py``: shared host target routing, buffer allocation, and kernel launches.
- ``kernels.py``: pure Triton preparation, GroupNorm+SiLU, and Conv3D GPU kernels.
- ``reference.py``: portable PyTorch math reference for parity testing.
- ``_nvidia/``, ``_amd/``: declarative JSON tuning tables and 1-shot vendor planners.
"""
