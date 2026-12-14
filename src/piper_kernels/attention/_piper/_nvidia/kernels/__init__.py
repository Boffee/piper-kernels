"""Pure NVIDIA SM8x/SM12x Gluon kernels for dense Piper Attention."""

from .attention import piper_attention_nvidia_kernel

__all__ = ["piper_attention_nvidia_kernel"]
