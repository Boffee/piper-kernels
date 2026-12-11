"""ConvRot INT8 static-scale 3x3x3 Conv3D operator package.

Module layout:
- ``contracts.py``: Triton-free plan/input/operand dataclasses, stage vocabulary, and shape math.
- ``dispatch.py``: shared host target routing, buffer allocation, and kernel launches.
- ``kernels.py``: pure Triton preparation, GroupNorm+SiLU, and Conv3D GPU kernels.
- ``_ops.py``: ``torch.library.custom_op`` schema, fake implementation, and validation.
- ``_functional.py``: PyTorch ``F.conv3d`` / ATen dispatch for ``ConvRotInt8Tensor``.
- ``reference.py``: portable PyTorch math reference for parity testing.
- ``_nvidia/``, ``_amd/``: declarative JSON tuning tables and 1-shot vendor planners.
"""
