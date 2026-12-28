"""Pre-factored Block-LDLQ Hessian feedback and intra-block Schur factors for Trellis v4."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._validation import validate_finite_float
from piper_kernels.weights._convrot._rotation import rotate_groups
from piper_kernels.weights._convrot.validation import validate_group_size

from ._layout import resolve_block_size, validate_block_size

_DEFAULT_HESSIAN_DAMPING = 0.1
_HESSIAN_DAMPING_MULTIPLIERS = (1.0, 2.0, 5.0, 10.0, 25.0)
_SUPPORTED_HESSIAN_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_MAX_FACTOR_FP64_BYTES = 128 << 20


def _validate_damping(damping: float) -> float:
    validated = validate_finite_float(
        damping,
        "trellis Hessian damping must be finite and non-negative",
        type_message="trellis Hessian damping must be a real scalar",
    )
    if validated < 0.0:
        raise ValueError(f"trellis Hessian damping must be non-negative, got {damping}")
    return validated


def max_factor_chunk_slots(cols: int) -> int:
    """Maximum Hessian slots factored per FP64 batch under the factorization VRAM budget."""
    return max(1, _MAX_FACTOR_FP64_BYTES // max(1, cols * cols * 8))


def _validate_tensor_base(tensor: object, *, label: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{label} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.layout is not torch.strided:
        raise ValueError(f"{label} must use strided layout")
    if tensor.device.type == "meta":
        raise ValueError(f"{label} cannot reside on a meta device")
    return tensor


def _validate_f32_contiguous(tensor: object, *, label: str) -> torch.Tensor:
    t = _validate_tensor_base(tensor, label=label)
    if t.dtype is not torch.float32 or not t.is_contiguous():
        raise ValueError(
            f"{label} must be a contiguous float32 tensor, "
            f"got {t.dtype} (contiguous={t.is_contiguous()})"
        )
    return t


def _validate_square_dims(
    tensor: torch.Tensor, *, label: str, group_size: int, block_size: int | None
) -> int:
    if (
        tensor.ndim not in (2, 3)
        or tensor.shape[-2] != tensor.shape[-1]
        or tensor.shape[-1] <= 0
        or (tensor.ndim == 3 and tensor.shape[0] <= 0)
    ):
        raise ValueError(
            f"{label} must be a non-empty square 2-D [in, in] or 3-D [slots, in, in] "
            f"matrix, got {tuple(tensor.shape)}"
        )
    cols = tensor.shape[-1]
    resolved_block = (
        resolve_block_size(cols) if block_size is None else validate_block_size(block_size)
    )
    if cols % group_size:
        raise ValueError(f"{label} width {cols} is not divisible by group size {group_size}")
    if cols % resolved_block:
        raise ValueError(f"{label} width {cols} is not divisible by block size {resolved_block}")
    return resolved_block


def _validate_raw_hessian(hessian: object, *, group_size: int, block_size: int | None) -> int:
    h = _validate_tensor_base(hessian, label="trellis Hessian")
    validate_group_size(group_size)
    if h.dtype not in _SUPPORTED_HESSIAN_DTYPES:
        raise ValueError(
            "trellis Hessian must have floating-point dtype float16, bfloat16, float32, or "
            f"float64, got {h.dtype}"
        )
    return _validate_square_dims(
        h, label="trellis Hessian", group_size=group_size, block_size=block_size
    )


def _cholesky_with_damping_retry(
    h_rot: torch.Tensor,
    diag_orig: torch.Tensor,
    mean_diag: torch.Tensor,
    damping: float,
) -> tuple[torch.Tensor, float]:
    """Batched FP64 Cholesky with per-slot damping escalation up to ``25x``."""
    multipliers = (0.0,) if damping == 0.0 else _HESSIAN_DAMPING_MULTIPLIERS
    if multipliers[0] > 0.0:
        h_rot.diagonal(dim1=-2, dim2=-1).copy_(
            diag_orig + (damping * multipliers[0]) * mean_diag[:, None]
        )
    l_chol, info = torch.linalg.cholesky_ex(h_rot)
    used_damping = damping
    for mult in multipliers[1:]:
        bad = torch.nonzero(info != 0, as_tuple=False).reshape(-1)
        if bad.numel() == 0:
            return l_chol, used_damping
        cand = damping * mult
        h_sub = h_rot.index_select(0, bad)
        h_sub.diagonal(dim1=-2, dim2=-1).copy_(
            diag_orig.index_select(0, bad) + cand * mean_diag.index_select(0, bad)[:, None]
        )
        l_sub, info_sub = torch.linalg.cholesky_ex(h_sub)
        ok_local = info_sub == 0
        if bool(ok_local.any()):
            ok_slots = bad[ok_local]
            l_chol.index_copy_(0, ok_slots, l_sub[ok_local])
            info.index_fill_(0, ok_slots, 0)
            used_damping = max(used_damping, cand)
    if bool((info != 0).any()):
        raise ValueError("trellis Hessian is not positive definite")
    return l_chol, used_damping


def _factorize_batch_fp64(
    h_batch: torch.Tensor,
    *,
    group_size: int,
    block_size: int,
    damping: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Factor a batched ``[B, K, K]`` FP64 Hessian into ``(feedback, block_factors, damping)``."""
    if not bool(torch.isfinite(h_batch).all()):
        raise ValueError("trellis Hessian must be finite")
    batch, cols, _ = h_batch.shape
    blocks = cols // block_size
    device = h_batch.device

    h_scales = h_batch.abs().amax(dim=(-2, -1))
    zero_mask = h_scales == 0.0
    if bool(zero_mask.any()) and damping == 0.0:
        raise ValueError("trellis Hessian is not positive definite")

    safe_scales = torch.where(zero_mask, torch.ones_like(h_scales), h_scales)
    h_n = h_batch / safe_scales[:, None, None]
    h_n = h_n.add(h_n.transpose(-1, -2)).mul_(0.5)
    half_rot = rotate_groups(h_n, group_size)
    del h_n
    h_rot = rotate_groups(half_rot.transpose(-1, -2), group_size)
    del half_rot
    h_rot = h_rot.add(h_rot.transpose(-1, -2)).mul_(0.5)

    diag_orig = h_rot.diagonal(dim1=-2, dim2=-1).clone()
    pos_mask = diag_orig > 0.0
    pos_counts = pos_mask.sum(dim=-1)
    if bool(((pos_counts == 0) & ~zero_mask).any()):
        raise ValueError("trellis Hessian is not positive definite")
    mean_diag = torch.where(pos_mask, diag_orig, 0.0).sum(dim=-1) / pos_counts.clamp_min(1)

    if bool(zero_mask.any()):
        h_rot[zero_mask] = torch.eye(cols, dtype=torch.float64, device=device)
        diag_orig[zero_mask] = 1.0
        mean_diag[zero_mask] = 0.0

    l_chol, used_damping = _cholesky_with_damping_retry(h_rot, diag_orig, mean_diag, damping)
    del h_rot, diag_orig

    block_factors = torch.empty(
        (batch, blocks, block_size, block_size), dtype=torch.float32, device=device
    )
    eye_t = torch.eye(block_size, dtype=torch.float64, device=device)
    for b in range(blocks):
        s, e = b * block_size, (b + 1) * block_size
        l_bb = l_chol[:, s:e, s:e].clone()
        block_factors[:, b].copy_(l_bb.to(torch.float32))
        if e < cols:
            l_chol[:, e:, s:e].copy_(
                torch.linalg.solve_triangular(l_bb, l_chol[:, e:, s:e], upper=False, left=False)
            )
        l_chol[:, s:e, s:e].copy_(eye_t)
    feedback = l_chol.to(torch.float32).contiguous()
    del l_chol
    if not bool(torch.isfinite(feedback).all()) or not bool(torch.isfinite(block_factors).all()):
        raise ValueError("trellis Hessian feedback overflowed float32; increase damping")
    return feedback, block_factors, used_damping


@torch.no_grad()
def factorize_rotated_hessian(
    hessian: torch.Tensor,
    *,
    group_size: int,
    block_size: int,
    damping: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Rotate raw ``[in, in]`` or ``[slots, in, in]`` Hessian into Block-LDLQ & Schur factors.

    Returns ``(feedback, block_factors, used_damping)`` where ``L = feedback @
    block_diag(block_factors)`` satisfies ``L @ L^T = H_damped`` (normalized per matrix).
    """
    is_2d = hessian.ndim == 2
    detached = hessian.detach().unsqueeze(0) if is_2d else hessian.detach()
    num_slots, cols, _ = detached.shape
    chunk_slots = min(num_slots, max_factor_chunk_slots(cols))

    def _factor_slice(chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        # Transfer in source dtype before casting to FP64 so host H2D avoids doubling bandwidth.
        transferred = chunk.to(device=device)
        h_f64 = transferred.to(torch.float64)
        del transferred
        return _factorize_batch_fp64(
            h_f64, group_size=group_size, block_size=block_size, damping=damping
        )

    if num_slots <= chunk_slots:
        fb, bf, used_damping = _factor_slice(detached)
        return (fb.squeeze(0), bf.squeeze(0), used_damping) if is_2d else (fb, bf, used_damping)

    blocks = cols // block_size
    feedback_out = torch.empty((num_slots, cols, cols), dtype=torch.float32, device=device)
    block_factors_out = torch.empty(
        (num_slots, blocks, block_size, block_size), dtype=torch.float32, device=device
    )
    used_damping = damping
    for start in range(0, num_slots, chunk_slots):
        end = min(num_slots, start + chunk_slots)
        fb_c, bf_c, chunk_damping = _factor_slice(detached[start:end])
        feedback_out[start:end].copy_(fb_c)
        block_factors_out[start:end].copy_(bf_c)
        del fb_c, bf_c
        used_damping = max(used_damping, chunk_damping)
    return feedback_out, block_factors_out, used_damping


def _validate_slot_and_width(
    shape: tuple[int, ...], *, num_slots: int | None, in_features: int, label: str
) -> None:
    is_slotted = len(shape) == 3
    if is_slotted:
        if num_slots is None:
            raise ValueError(f"3-D per-slot {label} requires a 3-D weight")
        if shape[0] != num_slots:
            raise ValueError(
                f"{label} slot count {shape[0]} does not match weight slots {num_slots}"
            )
    if shape[-2:] != (in_features, in_features):
        expected = (
            (num_slots, in_features, in_features) if is_slotted else (in_features, in_features)
        )
        raise ValueError(f"{label} shape {shape} does not match {expected}")


@dataclass(frozen=True, slots=True)
class TrellisHessian:
    """Pre-factored Block-LDLQ feedback and intra-block Schur factors in the ConvRot basis.

    Stores the float32 block unit-lower-triangular ``feedback`` (``[in, in]`` or
    ``[num_slots, in, in]``) whose strict block-lower entries equal
    ``L[e:, s:e] @ L[s:e, s:e]^{-1}`` for the damped Cholesky factor
    ``L @ L^T = M^T H M + damping * mean_diag * I``, alongside optional diagonal Cholesky
    blocks ``block_factors`` (``[blocks, block_size, block_size]`` or
    ``[num_slots, blocks, block_size, block_size]``) storing ``L[s:e, s:e]`` so
    ``L = feedback @ block_diag(block_factors)`` drives both intra-block Schur-metric
    ``block_scales`` refitting (``||(w - q) L_bb||^2``) and closed-form H-optimal
    ``scale`` refitting. Build one with :meth:`from_hessian` and reuse it across weights
    sharing the same input covariance.
    """

    feedback: torch.Tensor
    group_size: int
    block_size: int
    damping: float = _DEFAULT_HESSIAN_DAMPING
    block_factors: torch.Tensor | None = None

    def __post_init__(self) -> None:
        validate_group_size(self.group_size)
        validate_block_size(self.block_size)
        _validate_damping(self.damping)
        fb = _validate_f32_contiguous(self.feedback, label="trellis Hessian feedback")
        _validate_square_dims(
            fb,
            label="trellis Hessian feedback",
            group_size=self.group_size,
            block_size=self.block_size,
        )
        if self.block_factors is not None:
            bf = _validate_f32_contiguous(self.block_factors, label="trellis Hessian block_factors")
            if bf.device != fb.device:
                raise ValueError(
                    f"trellis Hessian block_factors device {bf.device} does not match "
                    f"feedback device {fb.device}"
                )
            blocks = fb.shape[-1] // self.block_size
            expected = (
                (fb.shape[0], blocks, self.block_size, self.block_size)
                if fb.ndim == 3
                else (blocks, self.block_size, self.block_size)
            )
            if tuple(bf.shape) != expected:
                raise ValueError(
                    f"trellis Hessian block_factors shape {tuple(bf.shape)} does not match "
                    f"{expected}"
                )

    @classmethod
    def from_hessian(
        cls,
        hessian: torch.Tensor,
        *,
        group_size: int,
        block_size: int | None = None,
        damping: float = _DEFAULT_HESSIAN_DAMPING,
        device: torch.device | str | None = None,
    ) -> TrellisHessian:
        """Rotate and Cholesky-factor a 2-D ``[in, in]`` or 3-D ``[slots, in, in]`` Hessian.

        Each matrix is symmetrized, rotated in float64 into the ConvRot ``group_size``
        basis, damped relative to its positive diagonal mean (retried up to ``25x`` if
        ill-conditioned), and factored into the block unit-lower-triangular float32
        ``feedback`` matrix and diagonal ``block_factors`` for ``block_size`` (defaulting
        to ``resolve_block_size(in)``).
        """
        validated_damping = _validate_damping(damping)
        resolved_block = _validate_raw_hessian(
            hessian, group_size=group_size, block_size=block_size
        )
        target_device = hessian.device if device is None else torch.device(device)
        if target_device.type == "meta":
            raise ValueError("trellis Hessian cannot factorize onto a meta device")
        feedback, block_factors, used_damping = factorize_rotated_hessian(
            hessian,
            group_size=group_size,
            block_size=resolved_block,
            damping=validated_damping,
            device=target_device,
        )
        return cls(
            feedback=feedback,
            group_size=group_size,
            block_size=resolved_block,
            damping=used_damping,
            block_factors=block_factors,
        )

    def to(self, device: torch.device | str) -> TrellisHessian:
        """Return a view or copy whose tensors reside on ``device``."""
        with torch.no_grad():
            target = torch.device(device)
            moved_fb = self.feedback.to(device=target)
            moved_bf = None if self.block_factors is None else self.block_factors.to(device=target)
            if moved_fb is self.feedback and moved_bf is self.block_factors:
                return self
            return TrellisHessian(
                feedback=moved_fb.contiguous(),
                group_size=self.group_size,
                block_size=self.block_size,
                damping=self.damping,
                block_factors=None if moved_bf is None else moved_bf.contiguous(),
            )


def validate_hessian_argument(
    hessian: torch.Tensor | TrellisHessian | None,
    hessian_damping: float | None,
    *,
    in_features: int,
    group_size: int,
    block_size: int,
    weight_device: torch.device,
    num_slots: int | None = None,
) -> float | None:
    """Validate optional ``hessian`` and ``hessian_damping`` arguments for Trellis encoding."""
    if hessian is None:
        if hessian_damping is not None:
            raise ValueError("hessian_damping requires hessian")
        return None
    if isinstance(hessian, TrellisHessian):
        if hessian_damping is not None:
            raise ValueError("hessian_damping cannot be passed with a pre-factored TrellisHessian")
        if hessian.group_size != group_size:
            raise ValueError(
                f"TrellisHessian group_size {hessian.group_size} does not match {group_size}"
            )
        if hessian.block_size != block_size:
            raise ValueError(
                f"TrellisHessian block_size {hessian.block_size} does not match {block_size}"
            )
        _validate_slot_and_width(
            tuple(hessian.feedback.shape),
            num_slots=num_slots,
            in_features=in_features,
            label="TrellisHessian",
        )
        if hessian.feedback.device != weight_device:
            raise ValueError(
                f"TrellisHessian feedback device {hessian.feedback.device} does not match "
                f"weight device {weight_device}"
            )
        return None
    if isinstance(hessian, torch.Tensor):
        damping = (
            _DEFAULT_HESSIAN_DAMPING
            if hessian_damping is None
            else _validate_damping(hessian_damping)
        )
        _validate_raw_hessian(hessian, group_size=group_size, block_size=block_size)
        _validate_slot_and_width(
            tuple(hessian.shape),
            num_slots=num_slots,
            in_features=in_features,
            label="trellis Hessian",
        )
        return damping
    raise TypeError(
        "trellis hessian must be a torch.Tensor, TrellisHessian, or None, "
        f"got {type(hessian).__name__}"
    )


__all__ = [
    "TrellisHessian",
    "factorize_rotated_hessian",
    "max_factor_chunk_slots",
    "validate_hessian_argument",
]
