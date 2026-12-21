"""Contract, parity, compile, opcheck, and GPU-graph tests for ``grouped_dynamic_conv1d``."""

from __future__ import annotations

import pytest
import torch
from _accelerators import mock_cuda_target, rdna4_available, sm80_plus_available
from _triton_inspection import capture_triton_launches
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import forward_ad

from piper_kernels.ops import Norm, grouped_dynamic_conv1d, rms_norm
from piper_kernels.ops._dynamic_conv.reference import grouped_dynamic_conv1d_reference

_GPU_REQUIRED_SKIP = pytest.mark.skipif(
    not (sm80_plus_available() or rdna4_available()),
    reason="Supported CUDA or ROCm GPU required",
)


def _GPU_REQUIRED(fn):  # noqa: N802
    return pytest.mark.gpu(_GPU_REQUIRED_SKIP(fn))


def _gpu_device() -> torch.device:
    return torch.device("cuda")


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype is torch.float32:
        return 1e-5, 1e-5
    if dtype is torch.float16:
        return 3e-3, 3e-3
    return 1.6e-2, 1.6e-2


def _make_inputs(
    shape: tuple[int, ...],
    *,
    kernel_size: int,
    group_size: int,
    dtype: torch.dtype,
    device: torch.device | str,
    param_dtype: torch.dtype | None = None,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    channels = shape[-1]
    num_groups = channels // group_size
    p_dtype = dtype if param_dtype is None else param_dtype
    x = (torch.randn(shape, generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=dtype)
    base = (torch.randn((kernel_size, channels), generator=g, dtype=torch.float32) * 0.25).to(
        device=device, dtype=p_dtype
    )
    base[0] = base[0] + 1.0
    delta = (
        torch.randn((*shape[:-1], kernel_size, num_groups), generator=g, dtype=torch.float32) * 0.2
    ).to(device=device, dtype=p_dtype)
    return x, base, delta


# ---------------------------------------------------------------------------
# Pure-CPU validation, meta, FakeTensor, and safety contract tests
# ---------------------------------------------------------------------------


def test_grouped_dynamic_conv1d_cpu_rejected_without_mutating_residual() -> None:
    x, base, delta = _make_inputs(
        (16, 64), kernel_size=2, group_size=16, dtype=torch.bfloat16, device="cpu"
    )
    res = torch.full_like(x, 3.5)
    res_orig = res.clone()

    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        grouped_dynamic_conv1d(x, base, delta, block_size=16)

    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        grouped_dynamic_conv1d(x, base, delta, block_size=16, residual=res)
    assert torch.equal(res, res_orig)


def test_grouped_dynamic_conv1d_validation_errors_on_meta() -> None:
    x = torch.empty((16, 64), dtype=torch.bfloat16, device="meta")
    base = torch.empty((2, 64), dtype=torch.bfloat16, device="meta")
    delta = torch.empty((16, 2, 4), dtype=torch.bfloat16, device="meta")

    with pytest.raises(ValueError, match="block_size is required"):
        grouped_dynamic_conv1d(x, base, delta)
    with pytest.raises(ValueError, match="block_size must be >= 1"):
        grouped_dynamic_conv1d(x, base, delta, block_size=0)
    with pytest.raises(TypeError, match="block_size must be an integer"):
        grouped_dynamic_conv1d(x, base, delta, block_size=True)
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        grouped_dynamic_conv1d(x[0], base, delta[0], block_size=1)
    with pytest.raises(ValueError, match="input dtype"):
        grouped_dynamic_conv1d(x.to(torch.float64), base, delta, block_size=16)
    with pytest.raises(ValueError, match="base_kernel must be 2-D"):
        grouped_dynamic_conv1d(x, base.unsqueeze(0), delta, block_size=16)
    with pytest.raises(ValueError, match="base_kernel shape"):
        grouped_dynamic_conv1d(
            x,
            base,
            torch.empty((16, 3, 4), dtype=torch.bfloat16, device="meta"),
            block_size=16,
        )
    with pytest.raises(ValueError, match="divisible by"):
        grouped_dynamic_conv1d(
            x,
            base,
            torch.empty((16, 2, 6), dtype=torch.bfloat16, device="meta"),
            block_size=16,
        )
    with pytest.raises(ValueError, match=r"does not support Norm\.layer"):
        grouped_dynamic_conv1d(x, base, delta, block_size=16, norm=Norm.layer())
    with pytest.raises(ValueError, match="does not support gated Norm"):
        grouped_dynamic_conv1d(
            x,
            base,
            delta,
            block_size=16,
            norm=Norm.rms(gate=torch.empty_like(x)),
        )
    with pytest.raises(ValueError, match="weight"):
        grouped_dynamic_conv1d(
            x,
            base,
            delta,
            block_size=16,
            norm=Norm.rms(torch.empty((32,), dtype=torch.bfloat16, device="meta")),
        )
    with pytest.raises(ValueError, match=r"norm\.weight must be 1-D"):
        grouped_dynamic_conv1d(
            x,
            base,
            delta,
            block_size=16,
            norm=Norm.rms(torch.empty((16, 64), dtype=torch.bfloat16, device="meta")),
        )
    with pytest.raises(ValueError, match="residual shape"):
        grouped_dynamic_conv1d(
            x,
            base,
            delta,
            block_size=16,
            residual=torch.empty((8, 64), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(ValueError, match="norm_weight requires norm_eps"):
        torch.ops.piper_kernels.grouped_dynamic_conv1d(
            x,
            base,
            delta,
            16,
            torch.empty((64,), dtype=torch.bfloat16, device="meta"),
            None,
            0.0,
        )
    with pytest.raises(ValueError, match="norm_weight_offset requires norm_eps"):
        torch.ops.piper_kernels.grouped_dynamic_conv1d(
            x,
            base,
            delta,
            16,
            None,
            None,
            1.0,
        )


def test_grouped_dynamic_conv1d_rejects_autograd_and_aliasing() -> None:
    x = torch.randn((16, 64), dtype=torch.bfloat16, device="meta", requires_grad=True)
    base = torch.empty((2, 64), dtype=torch.bfloat16, device="meta")
    delta = torch.empty((16, 2, 4), dtype=torch.bfloat16, device="meta")
    with pytest.raises(RuntimeError, match="inference-only"):
        grouped_dynamic_conv1d(x, base, delta, block_size=16)

    x_plain = torch.empty((16, 64), dtype=torch.bfloat16, device="meta")
    with forward_ad.dual_level():
        dual_x = forward_ad.make_dual(x_plain, torch.empty_like(x_plain))
        with pytest.raises(RuntimeError, match="inference-only"):
            grouped_dynamic_conv1d(dual_x, base, delta, block_size=16)

    # Aliasing between residual and input/norm.weight is rejected eagerly before mutating.
    with FakeTensorMode():
        fx = torch.empty((16, 64), dtype=torch.bfloat16, device="cuda")
        fbase = torch.empty((2, 64), dtype=torch.bfloat16, device="cuda")
        fdelta = torch.empty((16, 2, 4), dtype=torch.bfloat16, device="cuda")
        with pytest.raises(ValueError, match="residual must be disjoint from input"):
            grouped_dynamic_conv1d(fx, fbase, fdelta, block_size=16, residual=fx)
        with pytest.raises(ValueError, match="broadcast or negative strides"):
            grouped_dynamic_conv1d(
                fx,
                fbase,
                fdelta,
                block_size=16,
                residual=torch.empty((1, 64), dtype=torch.bfloat16, device="cuda").expand(16, 64),
            )


def test_grouped_dynamic_conv1d_meta_and_fake_tensor_modes() -> None:
    for shape, bs in (((32, 128), 16), ((2, 16, 128), None), ((2, 3, 8, 128), 4)):
        x = torch.empty(shape, dtype=torch.bfloat16, device="meta")
        base = torch.empty((2, 128), dtype=torch.float32, device="meta")
        delta = torch.empty((*shape[:-1], 2, 8), dtype=torch.bfloat16, device="meta")
        res = torch.empty_like(x)
        w = torch.empty((128,), dtype=torch.bfloat16, device="meta")

        out_plain = grouped_dynamic_conv1d(x, base, delta, block_size=bs)
        assert out_plain.shape == shape
        assert out_plain.dtype == torch.bfloat16

        out_nobase = grouped_dynamic_conv1d(x, None, delta, block_size=bs)
        assert out_nobase.shape == shape
        assert out_nobase.dtype == torch.bfloat16

        out_norm = grouped_dynamic_conv1d(x, base, delta, block_size=bs, norm=Norm.rms(w))
        assert out_norm.shape == shape
        assert out_norm.dtype == torch.bfloat16

        out_res = grouped_dynamic_conv1d(x, base, delta, block_size=bs, residual=res)
        assert out_res is res

        out_both = grouped_dynamic_conv1d(
            x, base, delta, block_size=bs, residual=res, norm=Norm.rms(w, weight_offset=1.0)
        )
        assert out_both.shape == shape
        assert out_both is not res

    with FakeTensorMode():
        fx = torch.empty((32, 6656), dtype=torch.bfloat16, device="cuda")
        fbase = torch.empty((2, 6656), dtype=torch.bfloat16, device="cuda")
        fdelta = torch.empty((32, 2, 416), dtype=torch.bfloat16, device="cuda")
        fres = torch.empty_like(fx)
        fw = torch.empty((6656,), dtype=torch.bfloat16, device="cuda")
        assert grouped_dynamic_conv1d(fx, fbase, fdelta, block_size=16).shape == fx.shape
        out = grouped_dynamic_conv1d(
            fx, fbase, fdelta, block_size=16, residual=fres, norm=Norm.rms(fw)
        )
        assert out.shape == fx.shape
        assert out is not fres


# ---------------------------------------------------------------------------
# GPU numerical parity, layout, epilogue, opcheck, compile, and graph tests
# ---------------------------------------------------------------------------


@_GPU_REQUIRED
@pytest.mark.parametrize(
    ("shape", "block_size", "kernel_size", "group_size", "dtype"),
    [
        # Muse Glimmer 1.5 DFlash2 drafter (H=6656, group_size=16, block_size=16, K=2)
        ((16, 6656), 16, 2, 16, torch.bfloat16),
        ((64, 6656), 16, 2, 16, torch.float16),
        ((2, 16, 6656), None, 2, 16, torch.float32),
        # Qwen4-35B DFlash2 drafter shapes
        ((24, 4096), 8, 2, 16, torch.bfloat16),
        ((3, 16, 2048), 8, 2, 16, torch.float16),
        # Edge shapes: partial tail block, K=1, K=4, K=10 (dynamic loop), non-pow2 group_size,
        # group_size=1, num_groups=1, wide two-pass norm (C=8193 tail & C=10240), empty seq_len=0
        ((23, 192), 16, 2, 12, torch.float32),
        ((16, 128), 16, 1, 16, torch.bfloat16),
        ((20, 256), 8, 4, 1, torch.float16),
        ((20, 128), 16, 10, 128, torch.float32),
        ((16, 8193), 8, 2, 8193, torch.bfloat16),
        ((2, 16, 10240), None, 2, 16, torch.float16),
        ((0, 128), 16, 2, 16, torch.float32),
    ],
)
def test_grouped_dynamic_conv1d_gpu_matches_reference_all_modes(
    shape: tuple[int, ...],
    block_size: int | None,
    kernel_size: int,
    group_size: int,
    dtype: torch.dtype,
) -> None:
    device = _gpu_device()
    x, base, delta = _make_inputs(
        shape, kernel_size=kernel_size, group_size=group_size, dtype=dtype, device=device, seed=7
    )
    atol, rtol = _tol(dtype)
    w = (torch.randn((shape[-1],), dtype=torch.float32) * 0.25 + 1.0).to(device=device, dtype=dtype)
    norm_spec = Norm.rms(w, eps=1e-5, weight_offset=0.5)

    # 1. Plain stateless conv
    with capture_triton_launches() as launched:
        y = grouped_dynamic_conv1d(x, base, delta, block_size=block_size)
    y_ref = grouped_dynamic_conv1d_reference(x, base, delta, block_size=block_size)
    torch.testing.assert_close(y, y_ref, atol=atol, rtol=rtol)
    if x.numel() > 0:
        assert launched == ["dynamic_conv1d_kernel"]

    # 2. Stateless conv + fused RMSNorm
    with capture_triton_launches() as launched:
        y_n = grouped_dynamic_conv1d(x, base, delta, block_size=block_size, norm=norm_spec)
    y_n_ref = grouped_dynamic_conv1d_reference(
        x, base, delta, block_size=block_size, norm=norm_spec
    )
    torch.testing.assert_close(y_n, y_n_ref, atol=atol, rtol=rtol)
    if x.numel() > 0:
        assert launched == ["dynamic_conv1d_norm_kernel"]

    # 3. Conv + in-place residual (no norm)
    res_init = (torch.randn(shape, dtype=torch.float32) * 0.3).to(device=device, dtype=dtype)
    res_gpu = res_init.clone()
    res_ref = res_init.clone()
    with capture_triton_launches() as launched:
        y_r = grouped_dynamic_conv1d(x, base, delta, block_size=block_size, residual=res_gpu)
    y_r_ref = grouped_dynamic_conv1d_reference(
        x, base, delta, block_size=block_size, residual=res_ref
    )
    assert y_r is res_gpu
    torch.testing.assert_close(res_gpu, res_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_r, y_r_ref, atol=atol, rtol=rtol)
    if x.numel() > 0:
        assert launched == ["dynamic_conv1d_kernel"]

    # 4. Conv + in-place residual + fused RMSNorm (SGLang finish_add_norm fast path)
    res_gpu2 = res_init.clone()
    res_ref2 = res_init.clone()
    with capture_triton_launches() as launched:
        y_rn = grouped_dynamic_conv1d(
            x, base, delta, block_size=block_size, residual=res_gpu2, norm=norm_spec
        )
    y_rn_ref = grouped_dynamic_conv1d_reference(
        x, base, delta, block_size=block_size, residual=res_ref2, norm=norm_spec
    )
    assert y_rn is not res_gpu2
    torch.testing.assert_close(res_gpu2, res_ref2, atol=atol, rtol=rtol)
    torch.testing.assert_close(y_rn, y_rn_ref, atol=atol, rtol=rtol)
    if x.numel() > 0:
        assert launched == ["dynamic_conv1d_norm_kernel"]


@_GPU_REQUIRED
def test_grouped_dynamic_conv1d_zero_copy_pre_post_slices_unweighted_and_guard_regions() -> None:
    device = _gpu_device()
    dtype = torch.bfloat16
    t, c, k, g_size = 32, 512, 2, 16
    num_groups = c // g_size
    x = torch.randn((t, c), device=device, dtype=dtype)
    base_both = torch.randn((2, k, c), device=device, dtype=torch.float32) * 0.2
    base_both[:, 0] += 1.0
    # Fused [T, 2, K, G] projection sliced into non-contiguous pre/post views (zero copy).
    proj = torch.randn((t, 2, k, num_groups), device=device, dtype=dtype) * 0.2
    pre_delta = proj[:, 0]
    post_delta = proj[:, 1]
    assert not pre_delta.is_contiguous()
    assert not post_delta.is_contiguous()

    with capture_triton_launches() as launched:
        y_pre = grouped_dynamic_conv1d(x, base_both[0], pre_delta, block_size=16)
    assert launched == ["dynamic_conv1d_kernel"]
    torch.testing.assert_close(
        y_pre,
        grouped_dynamic_conv1d_reference(x, base_both[0], pre_delta, block_size=16),
        atol=1.6e-2,
        rtol=1.6e-2,
    )

    # Pure dynamic conv (base_kernel=None) matches reference across conv + residual + norm.
    res_nb = torch.randn((t, c), device=device, dtype=dtype) * 0.2
    res_nb_ref = res_nb.clone()
    out_nb = grouped_dynamic_conv1d(
        x, None, pre_delta, block_size=16, residual=res_nb, norm=Norm.rms()
    )
    out_nb_ref = grouped_dynamic_conv1d_reference(
        x, None, pre_delta, block_size=16, residual=res_nb_ref, norm=Norm.rms()
    )
    torch.testing.assert_close(res_nb, res_nb_ref, atol=1.6e-2, rtol=1.6e-2)
    torch.testing.assert_close(out_nb, out_nb_ref, atol=1.6e-2, rtol=1.6e-2)

    # Guard-region check: non-contiguous strided residual slice inside a sentinel-padded arena.
    arena = torch.full((t + 4, c + 32), -99.0, device=device, dtype=dtype)
    res_slice = arena[2 : 2 + t, 16 : 16 + c]
    res_slice.copy_(torch.randn((t, c), device=device, dtype=dtype) * 0.3)
    res_ref = res_slice.clone()

    # Unweighted RMSNorm (weight=None) + strided residual slice.
    out_fused = grouped_dynamic_conv1d(
        y_pre, base_both[1], post_delta, block_size=16, residual=res_slice, norm=Norm.rms()
    )
    out_unfused = rms_norm(
        grouped_dynamic_conv1d(y_pre, base_both[1], post_delta, block_size=16),
        residual=res_ref,
    )
    torch.testing.assert_close(res_slice, res_ref, atol=1.6e-2, rtol=1.6e-2)
    torch.testing.assert_close(out_fused, out_unfused, atol=1.6e-2, rtol=1.6e-2)
    # Surrounding guard regions must remain bit-for-bit untouched.
    assert torch.all(arena[:2] == -99.0)
    assert torch.all(arena[2 + t :] == -99.0)
    assert torch.all(arena[:, :16] == -99.0)
    assert torch.all(arena[:, 16 + c :] == -99.0)


@_GPU_REQUIRED
def test_grouped_dynamic_conv1d_non_collapsible_4d_strided_residual() -> None:
    device = _gpu_device()
    x_raw, base, delta_raw = _make_inputs(
        (2, 3, 8, 64), kernel_size=2, group_size=16, dtype=torch.bfloat16, device=device, seed=11
    )
    # Transposing dims (0, 1) produces non-collapsible 4-D outer batch strides.
    x = x_raw.transpose(0, 1)
    delta = delta_raw.transpose(0, 1)
    res_raw = torch.randn((2, 3, 8, 64), device=device, dtype=torch.bfloat16) * 0.25
    res = res_raw.transpose(0, 1)
    res_ref = res.clone()
    w_wide = torch.randn((128,), device=device, dtype=torch.float32) * 0.2 + 1.0
    norm = Norm.rms(w_wide[::2])

    out = grouped_dynamic_conv1d(x, base, delta, block_size=4, residual=res, norm=norm)
    out_ref = grouped_dynamic_conv1d_reference(
        x, base, delta, block_size=4, residual=res_ref, norm=norm
    )
    torch.testing.assert_close(res, res_ref, atol=1.6e-2, rtol=1.6e-2)
    torch.testing.assert_close(out, out_ref, atol=1.6e-2, rtol=1.6e-2)

    # Non-unit inner strides on x, base, delta, residual, and norm.weight + interleaved guards.
    x_str = torch.randn((16, 128), device=device, dtype=torch.bfloat16)[:, ::2]
    b_str = torch.randn((2, 128), device=device, dtype=torch.float32)[:, ::2]
    d_str = torch.randn((16, 4, 2), device=device, dtype=torch.bfloat16).transpose(-1, -2)
    r_arena = torch.full((16, 128), -77.0, device=device, dtype=torch.bfloat16)
    r_str = r_arena[:, ::2]
    r_str.copy_(torch.randn((16, 64), device=device, dtype=torch.bfloat16) * 0.2)
    r_str_ref = r_str.clone()
    norm_str = Norm.rms(w_wide[::2], weight_offset=0.5)
    out_str = grouped_dynamic_conv1d(
        x_str, b_str, d_str, block_size=8, residual=r_str, norm=norm_str
    )
    out_str_ref = grouped_dynamic_conv1d_reference(
        x_str, b_str, d_str, block_size=8, residual=r_str_ref, norm=norm_str
    )
    torch.testing.assert_close(r_str, r_str_ref, atol=1.6e-2, rtol=1.6e-2)
    torch.testing.assert_close(out_str, out_str_ref, atol=1.6e-2, rtol=1.6e-2)
    assert torch.all(r_arena[:, 1::2] == -77.0)

    # Block boundaries must isolate NaN/Inf from earlier blocks.
    x_nan = torch.randn((32, 64), device=device, dtype=torch.bfloat16)
    x_nan[:16] = float("nan")
    d_nan = torch.randn((32, 4, 4), device=device, dtype=torch.bfloat16)
    b_nan = torch.randn((4, 64), device=device, dtype=torch.bfloat16)
    y_nan = grouped_dynamic_conv1d(x_nan, b_nan, d_nan, block_size=16, norm=Norm.rms())
    assert torch.isfinite(y_nan[16:]).all()


@_GPU_REQUIRED
def test_grouped_dynamic_conv1d_opcheck_and_compile() -> None:
    device = _gpu_device()
    dtype = torch.bfloat16
    x, base, delta = _make_inputs(
        (32, 256), kernel_size=2, group_size=16, dtype=dtype, device=device, seed=19
    )
    w = torch.ones((256,), device=device, dtype=dtype)
    res = torch.randn_like(x) * 0.2

    # 1. torch.library.opcheck on both custom_ops (stateless + in-place residual, norm, no-base)
    torch.library.opcheck(
        torch.ops.piper_kernels.grouped_dynamic_conv1d,
        (x, base, delta, 16, w, 1e-6, 0.0),
    )
    torch.library.opcheck(
        torch.ops.piper_kernels.grouped_dynamic_conv1d,
        (x, None, delta, 16, None, None, 0.0),
    )
    torch.library.opcheck(
        torch.ops.piper_kernels.grouped_dynamic_conv1d_residual_,
        (x, base, delta, res.clone(), 16, None, None, 0.0),
    )
    torch.library.opcheck(
        torch.ops.piper_kernels.grouped_dynamic_conv1d_residual_,
        (x, base, delta, res.clone(), 16, w, 1e-6, 0.0),
    )

    # 2. torch.compile(fullgraph=True, dynamic=True) across varying sequence lengths & block_size
    norm_spec = Norm.rms(w, eps=1e-5, weight_offset=0.5)
    torch.compiler.reset()
    counter = CompileCounterWithBackend("inductor")

    def _step(
        inp: torch.Tensor,
        b0: torch.Tensor,
        d0: torch.Tensor,
        b1: torch.Tensor,
        d1: torch.Tensor,
        resid_rn: torch.Tensor,
        resid_only: torch.Tensor,
        bs: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pre = grouped_dynamic_conv1d(inp, b0, d0, block_size=bs)
        y_rn = grouped_dynamic_conv1d(pre, b1, d1, block_size=bs, residual=resid_rn, norm=norm_spec)
        y_r = grouped_dynamic_conv1d(y_rn, None, d1, block_size=bs, residual=resid_only)
        return y_rn, y_r

    _compiled_step = torch.compile(_step, backend=counter, fullgraph=True, dynamic=True)

    with torch.inference_mode():
        for tokens, bs in ((20, 8), (32, 16), (48, 12)):
            xi, b0, d0 = _make_inputs(
                (tokens, 256), kernel_size=2, group_size=16, dtype=dtype, device=device, seed=tokens
            )
            _, b1, d1 = _make_inputs(
                (tokens, 256),
                kernel_size=2,
                group_size=16,
                dtype=dtype,
                device=device,
                seed=tokens + 1,
            )
            ri_comp = torch.randn_like(xi) * 0.2
            ri_eager = ri_comp.clone()
            ro_comp = torch.randn_like(xi) * 0.2
            ro_eager = ro_comp.clone()
            y_comp, y_ro_comp = _compiled_step(xi, b0, d0, b1, d1, ri_comp, ro_comp, bs)
            pre_eager = grouped_dynamic_conv1d(xi, b0, d0, block_size=bs)
            y_eager = grouped_dynamic_conv1d(
                pre_eager, b1, d1, block_size=bs, residual=ri_eager, norm=norm_spec
            )
            y_ro_eager = grouped_dynamic_conv1d(y_eager, None, d1, block_size=bs, residual=ro_eager)
            torch.testing.assert_close(ri_comp, ri_eager, atol=0.0, rtol=0.0)
            torch.testing.assert_close(y_comp, y_eager, atol=0.0, rtol=0.0)
            torch.testing.assert_close(ro_comp, ro_eager, atol=0.0, rtol=0.0)
            torch.testing.assert_close(y_ro_comp, y_ro_eager, atol=0.0, rtol=0.0)
    assert counter.frame_count == 1


@_GPU_REQUIRED
def test_grouped_dynamic_conv1d_gpu_graph_capture_and_replay() -> None:
    device = _gpu_device()
    dtype = torch.bfloat16
    x, base, delta = _make_inputs(
        (32, 256), kernel_size=2, group_size=16, dtype=dtype, device=device, seed=19
    )
    w = torch.ones((256,), device=device, dtype=dtype)
    res = torch.randn_like(x) * 0.2
    norm_spec = Norm.rms(w, eps=1e-5, weight_offset=0.5)

    gx = x.clone()
    gdelta = delta.clone()
    gres = res.clone()
    # Warm up Triton compilation outside capture.
    _ = grouped_dynamic_conv1d(
        gx, base, gdelta, block_size=16, residual=gres.clone(), norm=norm_spec
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout = grouped_dynamic_conv1d(
            gx, base, gdelta, block_size=16, residual=gres, norm=norm_spec
        )

    # Replay with freshly copied inputs and verify bit-exact match against eager.
    x_new, _, d_new = _make_inputs(
        (32, 256), kernel_size=2, group_size=16, dtype=dtype, device=device, seed=99
    )
    res_new = torch.randn_like(x_new) * 0.3
    gx.copy_(x_new)
    gdelta.copy_(d_new)
    gres.copy_(res_new)
    graph.replay()
    torch.cuda.synchronize(device)

    res_eager = res_new.clone()
    out_eager = grouped_dynamic_conv1d(
        x_new, base, d_new, block_size=16, residual=res_eager, norm=norm_spec
    )
    torch.testing.assert_close(gres, res_eager, atol=0.0, rtol=0.0)
    torch.testing.assert_close(gout, out_eager, atol=0.0, rtol=0.0)


@_GPU_REQUIRED
def test_grouped_dynamic_conv1d_unsupported_gpu_preserves_residual_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = _gpu_device()
    cases = []
    for shape in ((2, 8, 64), (0, 8, 64)):
        x, base, delta = _make_inputs(
            shape, kernel_size=2, group_size=16, dtype=torch.bfloat16, device=device
        )
        res = torch.full(shape, 3.5, device=device, dtype=torch.bfloat16)
        cases.append((x, base, delta, res, res.clone(), res._version))

    mock_cuda_target(monkeypatch, (7, 5))
    for x, base, delta, res, res_before, ver_before in cases:
        with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
            grouped_dynamic_conv1d(x, base, delta, block_size=8, residual=res)
        assert res._version == ver_before
        assert torch.equal(res, res_before)
