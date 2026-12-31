"""Owning partitions of already quantized Piper weights for checkpoint loading."""

from __future__ import annotations

from piper_kernels.weights._dispatch import QuantizedWeight
from piper_kernels.weights._storage import require_untransposed


def _validate_partition(weight: QuantizedWeight, dim: int, start: int, length: int) -> int:
    if not isinstance(weight, QuantizedWeight):
        raise TypeError("shard_quantized_weight requires a Piper quantized weight")
    if weight.ndim != 2:
        raise NotImplementedError("quantized weight sharding requires a 2-D weight")
    require_untransposed(weight, "sharding")
    if any(type(value) is not int for value in (dim, start, length)):
        raise TypeError("shard dim, start, and length must be concrete integers")
    if dim not in (-2, -1, 0, 1):
        raise IndexError("shard dimension out of range for a 2-D weight")
    dim %= 2
    if start < 0 or length <= 0 or start + length > weight.shape[dim]:
        raise ValueError("shard must be a nonempty partition within the weight")
    names, _ = weight.__tensor_flatten__()
    if any(not getattr(weight, name).is_contiguous() for name in names):
        raise NotImplementedError("quantized weight sharding requires contiguous storage")
    return dim


def shard_quantized_weight[Weight: QuantizedWeight](
    weight: Weight, *, dim: int, start: int, length: int
) -> Weight:
    """Copy one aligned row or input-channel partition without requantization.

    Accepts contiguous, untransposed 2-D ``ConvRotInt8Tensor``,
    ``ConvRotTrellisTensor``, ``Fp8Tensor``, ``Mxfp4Tensor``, and
    ``Mxfp8Tensor`` weights on CPU, CUDA, or ``meta`` (variable-row Trellis
    requires materialized ``row_offsets``). ``dim`` is 0 (output rows) or 1
    (input channels), with negative dimensions also accepted. ``start`` must
    be nonnegative and ``length`` positive. Input partitions must align to
    Trellis's ``block_size``, ConvRot groups, MXFP's 32-element block size,
    or FP8's column block width ``block_k`` (when column-blocked).

    The result owns its tensor storage and retains the concrete wrapper,
    scales, rotation, and rate layout configuration. Trellis ``dim=1``
    bitstreams are repacked from each row's selected blocks. No
    high-precision weight is materialized. This is a copy operation; ordinary
    slice/narrow views remain unsupported.
    """
    dim = _validate_partition(weight, dim, start, length)
    return weight._shard(dim, start, length)


__all__ = ["shard_quantized_weight"]
