"""Residual operand validation and zero-scratch eager Triton residual updates."""

import gc
from dataclasses import replace

import pytest
import torch
from _triton_inspection import capture_triton_launches

from piper_kernels._residual import (
    ResidualAdd,
    ReusableUpdate,
    apply_optional_residual,
    validate_residual_add,
)

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")


def _residual():
    base = torch.empty(2, 7, 16, device="meta", dtype=torch.bfloat16)
    gate = torch.empty(3, 48, device="meta", dtype=base.dtype)[:, 16:32]
    indices = torch.empty(14, device="meta", dtype=torch.int64)
    return ResidualAdd(base, gate, indices, python_indexing=False)


@pytest.mark.parametrize("reusable", [False, True])
def test_residual_validates_without_tensor_contents(reusable):
    residual = _residual()
    if reusable:
        update = ReusableUpdate(torch.empty_like(residual.base), residual.gate)
        residual = replace(residual, reusable=update)
    validate_residual_add(residual.base, residual, 16)
    assert residual.output is (residual.reusable.update if reusable else residual.base)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: replace(r, gate_indices=r.gate_indices[:7]), "indices must be"),
        (lambda r: replace(r, gate_indices=r.gate_indices.float()), "indices must be"),
        (lambda r: replace(r, gate=r.gate[:, ::2]), "gates must be"),
        (lambda r: replace(r, gate=r.gate.float()), "gates must be"),
        (lambda r: replace(r, base=r.base[:, :-1]), "base must be"),
        (
            lambda r: replace(r, reusable=ReusableUpdate(r.base.float(), r.gate)),
            "reusable update must be",
        ),
        (
            lambda r: replace(r, reusable=ReusableUpdate(torch.empty_like(r.base), r.gate.float())),
            "gates must be",
        ),
    ],
)
def test_residual_rejects_invalid_operand_metadata(change, message):
    residual = _residual()
    with pytest.raises(ValueError, match=message):
        validate_residual_add(residual.base, change(residual), 16)


def _ref_optional_residual(
    proj: torch.Tensor,
    res: torch.Tensor,
    gate: torch.Tensor | None,
    idx: torch.Tensor | None,
    python_indexing: bool,
) -> torch.Tensor:
    if gate is None:
        return (res.float() + proj.float()).to(proj.dtype)
    if idx is not None:
        eff = torch.where(idx < 0, idx + gate.shape[0], idx) if python_indexing else idx
        selected = gate.index_select(0, eff).reshape(proj.shape)
        return (res.float() + selected.float() * proj.float()).to(proj.dtype)
    return (res.float() + gate.float() * proj.float()).to(proj.dtype)


@_gpu
@pytest.mark.gpu
@pytest.mark.parametrize(
    ("gate_kind", "python_indexing"),
    [
        ("none", False),
        ("1d", False),
        ("b1d", False),
        ("bsd", False),
        ("indexed", False),
        ("indexed", True),
    ],
)
@pytest.mark.parametrize("out_mode", ["none", "disjoint", "is_residual", "all_same"])
def test_apply_optional_residual_uses_triton_and_matches_reference(
    gate_kind: str,
    python_indexing: bool,
    out_mode: str,
) -> None:
    """Eager GPU apply_optional_residual dispatches to Triton with exact FP32 parity."""
    torch.manual_seed(42)
    b, s, d = 2, 33, 64
    proj = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * 0.4
    res = proj.clone() if out_mode == "all_same" else torch.randn_like(proj) * 0.4
    gate: torch.Tensor | None = None
    idx: torch.Tensor | None = None
    if gate_kind == "1d":
        gate = torch.randn(d, device="cuda", dtype=torch.bfloat16) * 0.5
    elif gate_kind == "b1d":
        gate = torch.randn(b, 1, d, device="cuda", dtype=torch.bfloat16) * 0.5
    elif gate_kind == "bsd":
        gate = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * 0.5
    elif gate_kind == "indexed":
        gate = torch.randn(5, d, device="cuda", dtype=torch.bfloat16) * 0.5
        idx = torch.arange(b * s, device="cuda", dtype=torch.int32) % 5
        if python_indexing:
            idx = idx - 5

    expected = _ref_optional_residual(proj, res, gate, idx, python_indexing)
    if out_mode == "none":
        res_arg, proj_arg, out_arg = res.clone(), proj.clone(), None
    elif out_mode == "disjoint":
        res_arg, proj_arg, out_arg = res.clone(), proj.clone(), torch.empty_like(proj)
    elif out_mode == "is_residual":
        res_arg = res.clone()
        proj_arg, out_arg = proj.clone(), res_arg
    else:
        res_arg = res.clone()
        proj_arg = out_arg = res_arg

    with torch.inference_mode(), capture_triton_launches() as launched:
        got = apply_optional_residual(
            proj_arg,
            residual=res_arg,
            residual_gate=gate,
            residual_gate_indices=idx,
            python_indexing=python_indexing,
            out=out_arg,
        )
        torch.cuda.synchronize()
    assert launched == ["residual_add_kernel"], launched
    if out_arg is not None:
        assert got is out_arg
    torch.testing.assert_close(got, expected, rtol=1e-2, atol=1e-2)


@_gpu
@pytest.mark.gpu
def test_apply_optional_residual_aliasing_fallbacks_version_and_zero_fp32_scratch() -> None:
    """Verify safe fallbacks for non-identical aliasing/mixed-dtype/autograd and 0 FP32 scratch."""
    torch.manual_seed(43)
    b, s, d = 2, 17, 64
    proj = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16) * 0.4
    res = torch.randn_like(proj) * 0.4
    expected = _ref_optional_residual(proj, res, None, None, False)

    # 1) out is projection (different from residual) must NOT clobber projection.
    proj_inplace = proj.clone()
    with torch.inference_mode():
        got = apply_optional_residual(
            proj_inplace,
            residual=res,
            residual_gate=None,
            residual_gate_indices=None,
            python_indexing=False,
            out=proj_inplace,
        )
    assert got is proj_inplace
    torch.testing.assert_close(got, expected, rtol=0, atol=0)

    # 2) Partial/offset storage overlap between out and residual must stay exact.
    backing = torch.randn(b, s + 1, d, device="cuda", dtype=torch.bfloat16) * 0.4
    res_part = backing[:, :s]
    out_part = backing[:, 1 : s + 1]
    exp_part = _ref_optional_residual(proj, res_part.clone(), None, None, False)
    with torch.inference_mode():
        got_part = apply_optional_residual(
            proj,
            residual=res_part,
            residual_gate=None,
            residual_gate_indices=None,
            python_indexing=False,
            out=out_part,
        )
    assert got_part is out_part
    torch.testing.assert_close(got_part, exp_part, rtol=0, atol=0)

    # 3) Mixed-dtype FP32 gate and scalar-broadcast (B, S, 1) gate fall back safely.
    for gate in (
        torch.randn(b, s, d, device="cuda", dtype=torch.float32) * 0.5,
        torch.randn(b, s, 1, device="cuda", dtype=torch.bfloat16) * 0.5,
    ):
        exp_g = _ref_optional_residual(proj, res, gate, None, False)
        out_g = res.clone()
        with torch.inference_mode():
            got_g = apply_optional_residual(
                proj,
                residual=out_g,
                residual_gate=gate,
                residual_gate_indices=None,
                python_indexing=False,
                out=out_g,
            )
        torch.testing.assert_close(got_g, exp_g, rtol=0, atol=0)

    # 4) In-place Triton update bumps autograd version counter; grad-tracked path keeps backward.
    buf = torch.randn(b, s, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    loss = (buf * buf).sum()
    v0 = buf._version
    with torch.no_grad():
        apply_optional_residual(
            proj,
            residual=buf.detach(),
            residual_gate=None,
            residual_gate_indices=None,
            python_indexing=False,
            out=buf.detach(),
        )
    assert buf._version > v0
    with pytest.raises(RuntimeError, match="inplace operation"):
        loss.backward()

    p_grad = proj.detach().clone().requires_grad_(True)
    r_grad = res.detach().clone().requires_grad_(True)
    y_grad = apply_optional_residual(
        p_grad,
        residual=r_grad,
        residual_gate=None,
        residual_gate_indices=None,
        python_indexing=False,
        out=None,
    )
    y_grad.sum().backward()
    assert p_grad.grad is not None
    assert r_grad.grad is not None

    # 5) Zero-feature tensors must succeed cleanly without view(-1, 0) crashes.
    p0 = torch.empty(b, s, 0, device="cuda", dtype=torch.bfloat16)
    r0 = torch.empty_like(p0)
    with torch.inference_mode():
        got0 = apply_optional_residual(
            p0,
            residual=r0,
            residual_gate=None,
            residual_gate_indices=None,
            python_indexing=False,
            out=r0,
        )
    assert got0 is r0
    assert got0.shape == (b, s, 0)

    # 6) Mutating an inference tensor outside inference_mode must raise before mutating.
    with torch.inference_mode():
        inf_buf = torch.ones(b, s, d, device="cuda", dtype=torch.bfloat16)
    before_inf = inf_buf.clone()
    with pytest.raises(RuntimeError, match="InferenceMode"):
        apply_optional_residual(
            proj,
            residual=inf_buf,
            residual_gate=None,
            residual_gate_indices=None,
            python_indexing=False,
            out=inf_buf,
        )
    assert torch.equal(inf_buf, before_inf)


@_gpu
@pytest.mark.gpu
def test_apply_optional_residual_zero_fp32_scratch_vram() -> None:
    """Verify eager Triton residual update stays well below 1x BF16 chunk size (vs 3x FP32)."""
    big_p = torch.randn(1, 8192, 4096, device="cuda", dtype=torch.bfloat16)
    big_r = torch.randn_like(big_p)
    chunk_bytes = big_p.numel() * big_p.element_size()  # 67 MB
    with torch.inference_mode():
        apply_optional_residual(
            big_p,
            residual=big_r,
            residual_gate=None,
            residual_gate_indices=None,
            python_indexing=False,
            out=big_r,
        )
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        apply_optional_residual(
            big_p,
            residual=big_r,
            residual_gate=None,
            residual_gate_indices=None,
            python_indexing=False,
            out=big_r,
        )
        torch.cuda.synchronize()
        extra = torch.cuda.max_memory_allocated() - base
    assert extra < chunk_bytes // 8, f"expected near-zero scratch, got {extra / 1e6:.2f} MB"
