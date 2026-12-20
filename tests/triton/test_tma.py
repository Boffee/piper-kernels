"""Tests for host-side NVIDIA INT8 Gluon TMA descriptor construction."""

from __future__ import annotations

import pytest
import torch
from triton.experimental.gluon import language as gl

from piper_kernels._triton._nvidia.tma import build_matrix_descriptor


@pytest.mark.parametrize("block_rows", [4, 8, 128, 256])
def test_build_matrix_descriptor_layout_matches_gluon_default(block_rows: int) -> None:
    matrix = torch.empty((2, 128, 64), dtype=torch.int8)
    descriptor = build_matrix_descriptor(matrix, block_rows=block_rows)
    assert descriptor.shape == [256, 64]
    assert descriptor.block_shape == [block_rows, 64]
    assert descriptor.layout == gl.NVMMASharedLayout.get_default_for([block_rows, 64], gl.int8)


def test_build_matrix_descriptor_rejects_non_contiguous_input() -> None:
    matrix = torch.empty((64, 128), dtype=torch.int8).t()
    with pytest.raises(ValueError, match="contiguous"):
        build_matrix_descriptor(matrix)
