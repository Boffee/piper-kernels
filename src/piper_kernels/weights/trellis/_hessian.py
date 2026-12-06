"""Pre-factored Block-LDLQ Hessian feedback matrix for Trellis v4 encoding."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piper_kernels._validation import validate_finite_float
from piper_kernels.weights._convrot._rotation import rotate_groups, validate_group_size

from ._layout import resolve_block_size, validate_block_size

_DEFAULT_HESSIAN_DAMPING = 0.1
_HESSIAN_DAMPING_MULTIPLIERS = (1.0, 2.0, 5.0, 10.0, 25.0)
_SUPPORTED_HESSIAN_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate_damping(damping: float) -> float:
    validated = validate_finite_float(
        damping,
        "trellis Hessian damping must be finite and non-negative",
        type_message="trellis Hessian damping must be a real scalar",
    )
    if validated < 0.0:
        raise ValueError(f"trellis Hessian damping must be non-negative, got {damping}")
    return validated


def _validate_raw_hessian(hessian: torch.Tensor, *, group_size: int, block_size: int | None) -> int:
    if not isinstance(hessian, torch.Tensor):
        raise TypeError(f"trellis Hessian must be a torch.Tensor, got {type(hessian).__name__}")
    validate_group_size(group_size)
    if hessian.layout is not torch.strided:
        raise ValueError("trellis Hessian must use strided layout")
    if hessian.device.type == "meta":
        raise ValueError("trellis Hessian cannot factorize a meta tensor without values")
    if hessian.dtype not in _SUPPORTED_HESSIAN_DTYPES:
        raise ValueError(
            "trellis Hessian must have floating-point dtype float16, bfloat16, float32, or "
            f"float64, got {hessian.dtype}"
        )
    if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1] or hessian.shape[0] <= 0:
        raise ValueError(
            "trellis Hessian must be a non-empty square 2-D matrix [in, in], "
            f"got {tuple(hessian.shape)}"
        )
    cols = hessian.shape[0]
    resolved_block = (
        resolve_block_size(cols) if block_size is None else validate_block_size(block_size)
    )
    if cols % group_size:
        raise ValueError(
            f"trellis Hessian width {cols} is not divisible by group size {group_size}"
        )
    if cols % resolved_block:
        raise ValueError(
            f"trellis Hessian width {cols} is not divisible by block size {resolved_block}"
        )
    return resolved_block


@torch.no_grad()
def factorize_rotated_hessian(
    hessian: torch.Tensor,
    *,
    group_size: int,
    block_size: int,
    damping: float,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Rotate raw ``[in, in]`` Hessian, damp, Cholesky-factor, and invert block diagonals."""
    # Transfer in source dtype before casting to FP64 so host H2D avoids doubling bandwidth.
    transferred = hessian.detach().to(device=device)
    h_f64 = transferred.to(torch.float64)
    del transferred
    if not bool(torch.isfinite(h_f64).all()):
        raise ValueError("trellis Hessian must be finite")
    h_scale = float(h_f64.abs().max().item())
    if h_scale == 0.0:
        if damping > 0.0:
            return torch.eye(h_f64.shape[0], dtype=torch.float32, device=device), damping
        raise ValueError("trellis Hessian is not positive definite")
    h_f64 = h_f64 / h_scale

    h_f64 = h_f64.add(h_f64.t()).mul_(0.5)
    half_rot = rotate_groups(h_f64, group_size)
    del h_f64
    h_rot = rotate_groups(half_rot.t().contiguous(), group_size)
    del half_rot
    h_rot = h_rot.add(h_rot.t()).mul_(0.5)

    cols = h_rot.shape[0]
    diag = h_rot.diagonal()
    pos = diag[diag > 0]
    if pos.numel() == 0:
        raise ValueError("trellis Hessian is not positive definite")

    mean_diag = float(pos.mean().item())
    diag_orig = diag.clone()
    l_chol: torch.Tensor | None = None
    used_damping = damping
    multipliers = (0.0,) if damping == 0.0 else _HESSIAN_DAMPING_MULTIPLIERS
    for mult in multipliers:
        cand = damping * mult
        if cand > 0.0:
            h_rot.diagonal().copy_(diag_orig + cand * mean_diag)
        cand_chol, info = torch.linalg.cholesky_ex(h_rot)
        if int(info.item()) == 0:
            l_chol = cand_chol
            used_damping = cand
            break
    del h_rot, diag_orig
    if l_chol is None:
        raise ValueError("trellis Hessian is not positive definite")

    eye_t = torch.eye(block_size, dtype=torch.float64, device=device)
    for s in range(0, cols, block_size):
        e = s + block_size
        l_bb = l_chol[s:e, s:e].clone()
        if e < cols:
            l_chol[e:, s:e].copy_(
                torch.linalg.solve_triangular(l_bb, l_chol[e:, s:e], upper=False, left=False)
            )
        l_chol[s:e, s:e].copy_(eye_t)
    feedback = l_chol.to(torch.float32).contiguous()
    del l_chol
    if not bool(torch.isfinite(feedback).all()):
        raise ValueError("trellis Hessian feedback overflowed float32; increase damping")
    return feedback, used_damping


@dataclass(frozen=True, slots=True)
class TrellisHessian:
    """Pre-factored Block-LDLQ feedback matrix in the ConvRot basis.

    Stores the float32 block unit-lower-triangular matrix ``feedback`` (``[in, in]``)
    whose strict block-lower entries equal ``L[e:, s:e] @ L[s:e, s:e]^{-1}`` for the
    damped Cholesky factor ``L @ L^T = M^T H M + damping * mean_diag * I``, alongside
    the ``group_size``, ``block_size``, and applied ``damping``. Build one with
    :meth:`from_hessian` and reuse it across weights sharing the same input covariance.
    """

    feedback: torch.Tensor
    group_size: int
    block_size: int
    damping: float = _DEFAULT_HESSIAN_DAMPING

    def __post_init__(self) -> None:
        validate_group_size(self.group_size)
        validate_block_size(self.block_size)
        _validate_damping(self.damping)
        fb = self.feedback
        if not isinstance(fb, torch.Tensor):
            raise TypeError(
                f"trellis Hessian feedback must be a torch.Tensor, got {type(fb).__name__}"
            )
        if fb.layout is not torch.strided:
            raise ValueError("trellis Hessian feedback must use strided layout")
        if fb.device.type == "meta":
            raise ValueError("trellis Hessian feedback cannot reside on a meta device")
        if fb.dtype is not torch.float32 or not fb.is_contiguous():
            raise ValueError(
                "trellis Hessian feedback must be a contiguous float32 tensor, "
                f"got {fb.dtype} (contiguous={fb.is_contiguous()})"
            )
        if fb.ndim != 2 or fb.shape[0] != fb.shape[1] or fb.shape[0] <= 0:
            raise ValueError(
                "trellis Hessian feedback must be a non-empty square 2-D matrix [in, in], "
                f"got {tuple(fb.shape)}"
            )
        if fb.shape[0] % self.group_size or fb.shape[0] % self.block_size:
            raise ValueError(
                f"trellis Hessian feedback width {fb.shape[0]} must be divisible by "
                f"group_size {self.group_size} and block_size {self.block_size}"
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
        """Rotate and Cholesky-factor an unrotated second-moment matrix ``H [in, in]``.

        ``hessian`` is symmetrized, rotated in float64 into the ConvRot ``group_size``
        basis, damped relative to its positive diagonal mean (retried up to ``25x`` if
        ill-conditioned), and converted into the block unit-lower-triangular float32
        feedback matrix for ``block_size`` (defaulting to ``resolve_block_size(in)``).
        """
        validated_damping = _validate_damping(damping)
        resolved_block = _validate_raw_hessian(
            hessian, group_size=group_size, block_size=block_size
        )
        target_device = hessian.device if device is None else torch.device(device)
        if target_device.type == "meta":
            raise ValueError("trellis Hessian cannot factorize onto a meta device")
        feedback, used_damping = factorize_rotated_hessian(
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
        )

    def to(self, device: torch.device | str) -> TrellisHessian:
        """Return a view or copy whose ``feedback`` resides on ``device``."""
        with torch.no_grad():
            target = torch.device(device)
            moved = self.feedback.to(device=target)
            if moved is self.feedback:
                return self
            return TrellisHessian(
                feedback=moved.contiguous(),
                group_size=self.group_size,
                block_size=self.block_size,
                damping=self.damping,
            )


def validate_hessian_argument(
    hessian: torch.Tensor | TrellisHessian | None,
    hessian_damping: float | None,
    *,
    in_features: int,
    group_size: int,
    block_size: int,
    weight_device: torch.device,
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
        if tuple(hessian.feedback.shape) != (in_features, in_features):
            raise ValueError(
                f"TrellisHessian shape {tuple(hessian.feedback.shape)} does not match "
                f"{(in_features, in_features)}"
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
        if hessian.shape[0] != in_features:
            raise ValueError(
                f"trellis Hessian shape {tuple(hessian.shape)} does not match "
                f"{(in_features, in_features)}"
            )
        return damping
    raise TypeError(
        "trellis hessian must be a torch.Tensor, TrellisHessian, or None, "
        f"got {type(hessian).__name__}"
    )


__all__ = ["TrellisHessian", "factorize_rotated_hessian", "validate_hessian_argument"]
