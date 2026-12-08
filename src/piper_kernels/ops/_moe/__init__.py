"""Internal quantized MoE FFN operators over 3-D expert-major slot weights."""

from ._functional import moe_ffn

__all__ = [
    "moe_ffn",
]
