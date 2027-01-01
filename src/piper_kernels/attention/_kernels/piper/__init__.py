"""Shared vendor-neutral Piper Attention constants (Triton-free)."""

LOG2_255 = 7.994353436858858
# Pad the analytical maximum to the next effective FP32 constant so the
# lowered expression remains an upper bound after integer-to-FP32 rounding.
VALUE_LOG_BOUND_CORRECTION = 0.086085

SUPPORTED_HEAD_DIMS = (64, 128, 256)

# All 256 bits of SHA-256("piper-kernels/signed-hadamard/v1"), frozen as eight
# compact big-endian uint32 bit masks. D64 uses the first 2 words, D128 the
# first 4 words, and D256 all 8 words — deterministic without allocating a sign tensor.
SIGNED_HADAMARD_MASK = (
    0xF62B39F3,
    0x802576E6,
    0x910D4CFD,
    0x4F877B5A,
    0x259AFA6F,
    0xA414A619,
    0xA645CCC0,
    0x60F53CF1,
)
