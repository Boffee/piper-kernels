"""Storage identity for sharing prepared projection inputs."""

import torch
from torch._subclasses.fake_tensor import FakeTensor


def same_tensor_storage(left: torch.Tensor | None, right: torch.Tensor | None) -> bool:
    if left is right:
        return True
    if left is None or right is None:
        return False
    if (
        left.device.type == "meta"
        or right.device.type == "meta"
        or isinstance(left, FakeTensor)
        or isinstance(right, FakeTensor)
        or torch.compiler.is_compiling()
    ):
        return False
    return bool(
        left.shape == right.shape
        and left.stride() == right.stride()
        and left.dtype is right.dtype
        and left.device == right.device
        and left.storage_offset() == right.storage_offset()
        and left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
    )
