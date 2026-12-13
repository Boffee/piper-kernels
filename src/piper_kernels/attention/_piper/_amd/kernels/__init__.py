"""Pure AMD RDNA4 Gluon kernels for dense Piper Attention."""

from .attention import dense_piper_attention_amd_kernel

__all__ = ["dense_piper_attention_amd_kernel"]
