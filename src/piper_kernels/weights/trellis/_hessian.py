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
_MAX_FACTOR_FP32_BYTES = 64 << 20
_INPLACE_TILE = 2048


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
    """Maximum Hessian slots factored per FP32 batch under the factorization VRAM budget."""
    return max(1, _MAX_FACTOR_FP32_BYTES // max(1, cols * cols * 4))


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


def _symmetrize_inplace(h: torch.Tensor, *, tile: int = _INPLACE_TILE) -> None:
    """Replace ``h`` (``[B, K, K]``) with ``0.5 * (h + h^T)`` in-place via tiled scratch."""
    cols = h.shape[-1]
    for r in range(0, cols, tile):
        r_end = min(cols, r + tile)
        diag_block = h[:, r:r_end, r:r_end]
        diag_block.copy_((diag_block + diag_block.transpose(-1, -2)).mul_(0.5))
        for c in range(r_end, cols, tile):
            c_end = min(cols, c + tile)
            upper = h[:, r:r_end, c:c_end]
            lower = h[:, c:c_end, r:r_end]
            avg = (upper + lower.transpose(-1, -2)).mul_(0.5)
            upper.copy_(avg)
            lower.copy_(avg.transpose(-1, -2))


def _transpose_inplace(h: torch.Tensor, *, tile: int = _INPLACE_TILE) -> None:
    """Transpose square ``h`` (``[B, K, K]``) in-place via tiled scratch."""
    cols = h.shape[-1]
    for r in range(0, cols, tile):
        r_end = min(cols, r + tile)
        diag_block = h[:, r:r_end, r:r_end]
        diag_block.copy_(diag_block.transpose(-1, -2).contiguous())
        for c in range(r_end, cols, tile):
            c_end = min(cols, c + tile)
            upper = h[:, r:r_end, c:c_end]
            lower = h[:, c:c_end, r:r_end]
            saved = upper.clone()
            upper.copy_(lower.transpose(-1, -2))
            lower.copy_(saved.transpose(-1, -2))


def _rotate_last_dim_inplace(
    h: torch.Tensor, group_size: int, *, tile: int = _INPLACE_TILE
) -> None:
    """Apply ConvRot ``rotate_groups`` along the last dim of ``[B, K, K]`` in row chunks."""
    cols = h.shape[-1]
    for r in range(0, cols, tile):
        r_end = min(cols, r + tile)
        h[:, r:r_end, :].copy_(rotate_groups(h[:, r:r_end, :], group_size))


def _make_contiguous_inplace(h: torch.Tensor) -> torch.Tensor:
    """Make square ``[B, K, K]`` C-contiguous in-place when column-major (Cholesky output)."""
    if h.is_contiguous():
        return h
    if h.transpose(-1, -2).is_contiguous():
        c_view = h.transpose(-1, -2)
        _transpose_inplace(c_view)
        return c_view
    return h.contiguous()


def _cholesky_failed(l_c: torch.Tensor, info: torch.Tensor) -> torch.Tensor:
    """Flag failed Cholesky slots, catching CUDA ``B == 1`` last-pivot ``info == 0`` NaNs."""
    diag = l_c.diagonal(dim1=-2, dim2=-1)
    return (info != 0) | ~(torch.isfinite(diag) & (diag > 0.0)).all(dim=-1)


def _equilibrate_unit_diag_inplace(h: torch.Tensor, scale: torch.Tensor) -> None:
    """Multiply ``h`` on both axes by ``scale`` and set its diagonal to ``1.0`` in-place."""
    h.mul_(scale[:, :, None]).mul_(scale[:, None, :])
    h.diagonal(dim1=-2, dim2=-1).fill_(1.0)


def _retry_cholesky_partial(
    h_rot: torch.Tensor,
    try_slots: torch.Tensor,
    ratio: torch.Tensor,
    s_base: torch.Tensor,
    s_cand: torch.Tensor,
    l_c: torch.Tensor | None,
    s_final: torch.Tensor,
    failed: torch.Tensor,
) -> tuple[torch.Tensor | None, bool]:
    """Rescale failing 3-D slots, run in-place Cholesky on the subset, and merge successes."""
    h_sub = h_rot.index_select(0, try_slots)
    _equilibrate_unit_diag_inplace(h_sub, ratio)
    h_rot.index_copy_(0, try_slots, h_sub)
    s_base.index_copy_(0, try_slots, s_cand)
    _transpose_inplace(h_sub)
    h_sub_col = h_sub.transpose(-1, -2)
    info_sub = torch.empty(try_slots.numel(), dtype=torch.int32, device=h_rot.device)
    torch.linalg.cholesky_ex(h_sub_col, out=(h_sub_col, info_sub))
    ok_local = ~_cholesky_failed(h_sub_col, info_sub)
    recovered = bool(ok_local.any())
    if recovered:
        l_c = torch.empty_like(h_rot) if l_c is None else l_c
        ok_slots = try_slots[ok_local]
        l_c.index_copy_(0, ok_slots, h_sub_col[ok_local])
        s_final.index_copy_(0, ok_slots, s_cand[ok_local])
        failed[ok_slots] = False
    del h_sub, h_sub_col
    return l_c, recovered


def _cholesky_with_damping_retry(
    h_rot: torch.Tensor,
    diag_orig: torch.Tensor,
    mean_diag: torch.Tensor,
    damping: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Diagonally equilibrated batched FP32 Cholesky with per-slot damping escalation up to ``25x``.

    Scales ``H_damped = H_rot + damping * mean_diag * I`` to unit diagonal ``C = S^-1 H_damped
    S^-1`` before Cholesky so cross-channel scale disparity does not degrade FP32 pivots,
    returning ``(l_c, s_final, used_damping)`` where ``L = diag(s_final) @ l_c``.
    """
    batch = h_rot.shape[0]
    multipliers = (0.0,) if damping == 0.0 else _HESSIAN_DAMPING_MULTIPLIERS
    diag0 = diag_orig + (damping * multipliers[0]) * mean_diag[:, None]
    valid0 = (torch.isfinite(diag0) & (diag0 > 0.0)).all(dim=-1)
    s_base = torch.where(valid0[:, None], diag0.clamp_min(0.0).sqrt(), torch.ones_like(diag0))
    s_final = s_base.clone()
    l_c: torch.Tensor | None = None
    if bool(valid0.any()):
        inv_s0 = 1.0 / s_base
        h_rot.mul_(inv_s0[:, :, None]).mul_(inv_s0[:, None, :])
        h_rot.diagonal(dim1=-2, dim2=-1).copy_(
            torch.where(valid0[:, None], torch.ones_like(diag0), diag0)
        )
        l_try, info = torch.linalg.cholesky_ex(h_rot)
        l_c = l_try
        failed = ~valid0 | _cholesky_failed(l_try, info)
        del l_try
    else:
        failed = torch.ones(batch, dtype=torch.bool, device=h_rot.device)

    used_damping = damping
    for mult in multipliers[1:]:
        bad = torch.nonzero(failed, as_tuple=False).reshape(-1)
        if bad.numel() == 0:
            break
        cand = damping * mult
        diag_cand = diag_orig.index_select(0, bad) + cand * mean_diag.index_select(0, bad)[:, None]
        cand_ok = (torch.isfinite(diag_cand) & (diag_cand > 0.0)).all(dim=-1)
        if not bool(cand_ok.any()):
            continue
        try_slots = bad[cand_ok]
        s_cand = diag_cand[cand_ok].sqrt()
        ratio = s_base.index_select(0, try_slots) / s_cand
        if try_slots.numel() == batch:
            # All slots retry (always true for 2-D): rescale h_rot in-place to keep 2x peak.
            l_c = None
            _equilibrate_unit_diag_inplace(h_rot, ratio)
            s_base = s_cand
            l_try, info = torch.linalg.cholesky_ex(h_rot)
            l_c = l_try
            ok_local = ~_cholesky_failed(l_try, info)
            del l_try
            if bool(ok_local.any()):
                s_final[ok_local] = s_cand[ok_local]
                failed[ok_local] = False
                used_damping = max(used_damping, cand)
            continue
        l_c, recovered = _retry_cholesky_partial(
            h_rot, try_slots, ratio, s_base, s_cand, l_c, s_final, failed
        )
        if recovered:
            used_damping = max(used_damping, cand)

    if bool(failed.any()) or l_c is None:
        raise ValueError("trellis Hessian is not positive definite")
    return l_c, s_final, used_damping


def _all_finite(tensor: torch.Tensor) -> bool:
    """Zero-allocation finiteness check using NaN-propagating min/max reductions."""
    return bool(torch.isfinite(tensor.amin())) and bool(torch.isfinite(tensor.amax()))


def _resolve_scales_and_zero_mask(
    tensor: torch.Tensor, *, damping: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate finiteness and return per-slot ``(safe_scales, zero_mask)`` without copying."""
    mins = tensor.amin(dim=(-2, -1))
    maxs = tensor.amax(dim=(-2, -1))
    if not bool(torch.isfinite(mins).all()) or not bool(torch.isfinite(maxs).all()):
        raise ValueError("trellis Hessian must be finite")
    h_scales = torch.maximum(mins.abs(), maxs.abs())
    zero_mask = h_scales == 0.0
    if bool(zero_mask.any()) and damping == 0.0:
        raise ValueError("trellis Hessian is not positive definite")
    return torch.where(zero_mask, torch.ones_like(h_scales), h_scales), zero_mask


def _normalize_chunk_fp32(
    chunk: torch.Tensor, *, device: torch.device, damping: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale-normalize ``[B, K, K]`` (in float64 for float64 inputs, float32 otherwise)."""
    h_batch = torch.empty(chunk.shape, dtype=torch.float32, device=device)
    if chunk.dtype is torch.float64:
        safe_scales, zero_mask = _resolve_scales_and_zero_mask(chunk, damping=damping)
        scales_dev = safe_scales.to(device=device)
        same_device = chunk.device == device
        cols = chunk.shape[-1]
        for r in range(0, cols, _INPLACE_TILE):
            r_end = min(cols, r + _INPLACE_TILE)
            tile = chunk[:, r:r_end, :].to(device=device)
            if same_device:
                tile = tile / scales_dev[:, None, None]
            else:
                tile.div_(scales_dev[:, None, None])
            h_batch[:, r:r_end, :].copy_(tile)
            del tile
        return h_batch, zero_mask.to(device=device)

    h_batch.copy_(chunk)
    safe_scales, zero_mask = _resolve_scales_and_zero_mask(h_batch, damping=damping)
    h_batch.div_(safe_scales[:, None, None])
    return h_batch, zero_mask


def _factorize_batch_fp32(
    chunk: torch.Tensor,
    *,
    device: torch.device,
    group_size: int,
    block_size: int,
    damping: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Scale-normalize, rotate, and factor ``[B, K, K]`` into FP32 ``(feedback, block_factors)``."""
    h_batch, zero_mask = _normalize_chunk_fp32(chunk, device=device, damping=damping)
    batch, cols, _ = h_batch.shape
    blocks = cols // block_size

    _symmetrize_inplace(h_batch)
    _rotate_last_dim_inplace(h_batch, group_size)
    _transpose_inplace(h_batch)
    _rotate_last_dim_inplace(h_batch, group_size)
    _symmetrize_inplace(h_batch)

    diag_orig = h_batch.diagonal(dim1=-2, dim2=-1).clone()
    pos_mask = diag_orig > 0.0
    pos_counts = pos_mask.sum(dim=-1)
    if bool(((pos_counts == 0) & ~zero_mask).any()):
        raise ValueError("trellis Hessian is not positive definite")
    mean_diag = torch.where(pos_mask, diag_orig, 0.0).sum(dim=-1) / pos_counts.clamp_min(1)

    if bool(zero_mask.any()):
        h_batch[zero_mask] = 0.0
        h_batch.diagonal(dim1=-2, dim2=-1)[zero_mask] = 1.0
        diag_orig[zero_mask] = 1.0
        mean_diag[zero_mask] = 0.0

    l_c, s_final, used_damping = _cholesky_with_damping_retry(
        h_batch, diag_orig, mean_diag, damping
    )
    del h_batch, diag_orig

    block_factors = torch.empty(
        (batch, blocks, block_size, block_size), dtype=torch.float32, device=device
    )
    eye_t = torch.eye(block_size, dtype=torch.float32, device=device)
    for b in range(blocks):
        s, e = b * block_size, (b + 1) * block_size
        l_c_bb = l_c[:, s:e, s:e].clone()
        block_factors[:, b].copy_(l_c_bb * s_final[:, s:e, None])
        if e < cols:
            solved = torch.linalg.solve_triangular(l_c_bb, l_c[:, e:, s:e], upper=False, left=False)
            solved.mul_(s_final[:, e:, None] / s_final[:, None, s:e])
            l_c[:, e:, s:e].copy_(solved)
        l_c[:, s:e, s:e].copy_(eye_t)
    feedback = _make_contiguous_inplace(l_c)
    if not _all_finite(feedback) or not _all_finite(block_factors):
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

    if num_slots <= chunk_slots:
        fb, bf, used_damping = _factorize_batch_fp32(
            detached,
            device=device,
            group_size=group_size,
            block_size=block_size,
            damping=damping,
        )
        return (fb.squeeze(0), bf.squeeze(0), used_damping) if is_2d else (fb, bf, used_damping)

    blocks = cols // block_size
    feedback_out = torch.empty((num_slots, cols, cols), dtype=torch.float32, device=device)
    block_factors_out = torch.empty(
        (num_slots, blocks, block_size, block_size), dtype=torch.float32, device=device
    )
    used_damping = damping
    for start in range(0, num_slots, chunk_slots):
        end = min(num_slots, start + chunk_slots)
        fb_c, bf_c, chunk_damping = _factorize_batch_fp32(
            detached[start:end],
            device=device,
            group_size=group_size,
            block_size=block_size,
            damping=damping,
        )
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

        Each matrix is scale-normalized (in float64 for float64 inputs, float32 otherwise),
        symmetrized and rotated in float32 into the ConvRot ``group_size`` basis, damped
        relative to its positive diagonal mean (retried up to ``25x`` if ill-conditioned),
        diagonally equilibrated for Cholesky stability, and factored into the block
        unit-lower-triangular float32 ``feedback`` matrix and diagonal ``block_factors``
        for ``block_size`` (defaulting to ``resolve_block_size(in)``).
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
