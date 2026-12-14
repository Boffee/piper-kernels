"""Pure AMD RDNA4 Gluon kernels for dense Piper Attention."""

from .attention import piper_attention_amd_kernel

__all__ = ["piper_attention_amd_kernel"]
