"""Fused ConvRot INT8 dense and sparse projected-attention subfeatures.

Internal storage & buffering invariants for ``int8_piper/``:

- **Fused K64/V64 storage:** Q and K use 64-token-padded INT8 storage with per-token FP32
  scales (Q folds softmax scale and ``log2(e)``), K stores 2-term residual INT8 rotated
  K64 centers (``[B, H, T, 2, D]``) and FP32 scales, and V uses 5-D tile-packed
  ``[B, H, S_pad // 64, D, 64]`` INT8 storage with linear inner 64-token lanes on NVIDIA
  and bit3<->bit4 WMMA-swizzled lanes on AMD RDNA4.
- **Bounded query windows & residual safety:** K/V stay global while Q and O-proj prep
  chunk under ``workspace_bytes`` (default 512 MiB, capped at 8192 rows, 128-aligned dense /
  64-aligned sparse). Unwritten
  output rows may serve as chunk scratch only when no fused residual add is active and
  ``head_slices == 1`` (with output width >= merged attention width); whenever a fused
  residual path is active (whether ``out`` is ``None``, distinct, or ``residual``) or
  ``head_slices > 1``, the target holds live data so attention always uses separate window
  buffers (up to 2 for overlap).
- **Head slicing:** ``head_slices > 1`` runs K/V/O sequentially per slice, letting each slice
  use the full ``workspace_bytes`` budget against its narrower head count and rounding sparse
  keep budgets across all heads first.
"""
