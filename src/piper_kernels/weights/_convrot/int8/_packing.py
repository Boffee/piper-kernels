"""Chunk planning for single-pass rowwise ConvRot INT8 preparation."""

MAX_FUSED_PREPARATION_WIDTH = 32768


def fused_preparation_chunks(in_features: int) -> tuple[int, int] | None:
    """Return ``(chunk_count, chunk_size)`` for single-pass row preparation.

    Supports ``1 <= in_features <= 32768`` using ``1..8`` equal power-of-two
    chunks of ``256..4096`` elements (``num_warps == chunk_size // 256``),
    keeping every tuned NVIDIA SM80+ and AMD RDNA4 launch in 32-lane registers
    with ``<= 64 B`` shared memory/LDS and zero spills.
    """
    if in_features <= 0 or in_features > MAX_FUSED_PREPARATION_WIDTH:
        return None
    if in_features <= 4096:
        return 1, max(256, 1 << (in_features - 1).bit_length())
    if in_features <= 6144:
        return 3, 2048
    return (in_features + 4095) // 4096, 4096


def fused_preparation_warps(chunk_size: int) -> int:
    """Return concrete 32-lane launch warp count ``chunk_size // 256``."""
    if chunk_size <= 256:
        return 1
    if chunk_size <= 512:
        return 2
    if chunk_size <= 1024:
        return 4
    if chunk_size <= 2048:
        return 8
    return 16
