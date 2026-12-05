"""Internal quantized MoE FFN operators over 3-D expert-major slot weights."""

from ._functional import MoEActivation, moe_ffn

__all__ = [
    "MoEActivation",
    "moe_ffn",
]
