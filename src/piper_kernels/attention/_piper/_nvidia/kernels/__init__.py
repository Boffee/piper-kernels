"""Pure NVIDIA SM80+/SM12x Gluon kernel for dense Piper Attention."""

from .attention import piper_attention_nvidia_kernel

__all__ = ["piper_attention_nvidia_kernel"]
