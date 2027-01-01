"""AMD support boundaries and on-device coverage of the shared INT8 contract."""

from __future__ import annotations

import sys
import traceback
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from _accelerators import (
    ensure_convrot_int8_linear_ops,
    forbid_triton_driver,
    mock_rocm_target,
    mock_triton_driver,
    rdna4_available,
)
from _compile_capture import TargetCapturePass
from _oracles import apply_activation, dynamic_quantize_rows, rotate_groups
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F  # noqa: N812
from torch.utils._python_dispatch import TorchDispatchMode

from piper_kernels._triton._amd.accumulator_seed import gfx1201_int8_accumulator_seed
from piper_kernels._triton.grid import warp32_num_warps
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import Activation, linear_projections
from piper_kernels.ops._linear.convrot.int8 import dispatch as int8_dispatch
from piper_kernels.ops._linear.convrot.int8 import reference
from piper_kernels.ops._linear.convrot.int8._amd import backend as amd_backend_mod
from piper_kernels.ops._linear.convrot.int8._amd import tuning as amd_tuning
from piper_kernels.ops._linear.convrot.int8.contracts import GemmOperands, LinearExecutionPlan
from piper_kernels.weights import ConvRotInt8Tensor
from piper_kernels.weights._convrot.int8.dispatch import fused_preparation_chunks

amd_backend = amd_backend_mod.BACKEND
_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32
_K_SPLITK = "convrot_int8_rotate_quantize_split_k_kernel"
_K_SPLITK_ROWS = "convrot_int8_quantize_split_k_rows_kernel"
_K_STREAM = "convrot_int8_rotate_quantize_streaming_rows_kernel"
_K_ROWS = "convrot_int8_rotate_quantize_rows_kernel"

pytestmark = pytest.mark.skipif(
    sys.platform not in ("linux", "win32"), reason="requires Linux or Windows ROCm"
)
_gpu = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="requires a supported ROCm GPU",
)


def _routes_updates_to_triton(rows: int = 2, width: int = 256) -> bool:
    ops = (
        torch.ops.piper_kernels.convrot_int8_add_.default,
        torch.ops.piper_kernels.convrot_int8_addmm_.default,
    )
    seen: list[object] = []

    class RecordOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in ops:
                seen.append(func)
            return func(*args, **(kwargs or {}))

    with FakeTensorMode():
        w = ConvRotInt8Tensor.from_quantized(
            torch.empty(rows, width, dtype=torch.int8, device="cuda"),
            torch.ones(rows, 1, dtype=_FP32, device="cuda"),
            group_size=64,
            logical_dtype=_BF16,
        )
        with RecordOps():
            w.add_(torch.empty(rows, width, dtype=_BF16, device="cuda"))
            w.addmm_(
                torch.empty(rows, 4, dtype=_BF16, device="cuda"),
                torch.empty(4, width, dtype=_BF16, device="cuda"),
            )
    return seen == list(ops)


def _act_cfg(act: str | None, up_first: bool = False) -> Activation | None:
    if act is None:
        return None
    return Activation.swiglu(up_first=up_first) if act == "swiglu" else Activation.gelu_tanh()


def _make_weights(
    cols: int,
    width: int,
    count: int,
    sf: float = 0.01,
    bdt: torch.dtype = _FP32,
    zero: bool = False,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    bfn = torch.zeros if zero else torch.randn
    return [
        (
            torch.randint(-127, 128, (cols, width), device="cuda", dtype=torch.int8),
            torch.rand(cols, device="cuda") * sf,
            bfn(cols, device="cuda", dtype=bdt),
        )
        for _ in range(count)
    ]


def _assert_rot_match(
    q: torch.Tensor, s: torch.Tensor, value: torch.Tensor, gs: int, act: str | None
) -> None:
    rotated = rotate_groups(apply_activation(value, act).float(), gs)
    _, exp_s = dynamic_quantize_rows(rotated)
    assert ((q.float() * s[..., None] - rotated).abs() <= 0.51 * s[..., None] + 1e-7).all()
    torch.testing.assert_close(s, exp_s.squeeze(-1), rtol=3e-7 if act is None else 2e-5, atol=1e-7)


def _assert_wide_k_ref(
    q: torch.Tensor,
    s: torch.Tensor,
    val: torch.Tensor,
    gs: int,
    act: str | None = None,
    up_first: bool = False,
    scale: torch.Tensor | None = None,
) -> None:
    eq, es = reference.prepare_input(
        apply_activation(val.float(), act, up_first=up_first), gs, scale
    )
    assert (q.short() - eq.short()).abs().max().item() <= 1
    torch.testing.assert_close(s, es, rtol=3e-7 if act is None else 2e-5, atol=1e-7)


def _device_streaming_rows() -> int:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = getattr(props, "gcnArchName", "").split(":", 1)[0].lower()
    return max(256, (4 if arch.startswith(("gfx11", "gfx12")) else 2) * props.multi_processor_count)


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_amd_selection_and_independent_auxiliary_support(
    monkeypatch: pytest.MonkeyPatch, arch: str, platform: str
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    mock_rocm_target(monkeypatch, arch)
    mock_triton_driver(monkeypatch, backend="hip", arch=arch)
    val = SimpleNamespace(device=torch.device("cuda"), shape=(2, 256), numel=lambda: 512)
    assert (int8_dispatch.select_linear_backend(val) is not None) is (
        platform in ("linux", "win32")
    )
    assert _routes_updates_to_triton()


def test_amd_policy_and_dispatch_reject_unvalidated_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_hip = (
        AcceleratorTarget("hip", a) for a in ("gfx942", "gfx1036", "gfx1100", "gfx1151", "gfx9999")
    )
    for t in (
        AcceleratorTarget("hip"),
        *bad_hip,
        AcceleratorTarget("cuda", "sm120"),
        AcceleratorTarget("cpu"),
    ):
        assert amd_tuning.resolve_arch_tuning(t) is None
        with pytest.raises(ValueError, match="no optimized tuning"):
            amd_backend.select_execution_plan(t, in_features=256)

    mock_rocm_target(monkeypatch, "gfx1036")
    val = SimpleNamespace(device=torch.device("cuda"), shape=(2, 256), numel=lambda: 512)
    assert int8_dispatch.select_linear_backend(val) is None
    with pytest.raises(ValueError, match="optimized linear is unavailable"):
        int8_dispatch.require_linear_backend(val)
    assert _routes_updates_to_triton()


def test_rdna4_preparation_matmul_and_seed_policies() -> None:
    t1, t0, sel = (
        AcceleratorTarget("hip", "gfx1201"),
        AcceleratorTarget("hip", "gfx1200"),
        amd_backend.select_execution_plan,
    )
    widths = (256, 2048, 4096, 5376, 8192, 9216, 12288, 16384, 32768, 49152)
    for w, exp_warps in zip(widths, (1, 8, 16, 8, 16, 16, 16, 16, 16, None), strict=True):
        p = sel(t1, in_features=w)
        fused = fused_preparation_chunks(w)
        assert p.fuse_rotation_quantization is (w <= 32768)
        if exp_warps is None:
            assert fused is None
        else:
            assert fused is not None
            chunks, chunk = fused
            warps = warp32_num_warps(chunk)
            assert warps == exp_warps
            assert 1 <= chunks <= 8
            assert 256 <= chunk <= 4096
            assert (warps & (warps - 1)) == 0
        assert min(p.gemm_block_m, p.gemm_block_n, p.gemm_block_k) > 0
        assert p.gemm_num_stages >= 1

    # 2-term occupancy-wave selection scales smoothly from short batches to 128-row swizzled tiles.
    small = sel(t1, in_features=16384, rows=1, out_features=512)
    assert (small.gemm_block_m, small.gemm_block_n, small.gemm_group_m) == (32, 32, 0)
    assert small.gemm_split_k > 1
    wide = sel(t1, in_features=5376, rows=1, out_features=4096)
    assert (wide.gemm_block_m, wide.gemm_block_n, wide.gemm_group_m) == (32, 64, 0)
    medium = sel(t1, in_features=5376, rows=256, out_features=1024)
    assert (medium.gemm_block_m, medium.gemm_group_m) == (64, 8)
    prefill = sel(t1, in_features=5376, rows=512, out_features=2048)
    assert (prefill.gemm_block_m, prefill.gemm_group_m) == (128, 8)
    large = sel(t1, in_features=5376, rows=4096, out_features=14336)
    assert (large.gemm_block_m, large.gemm_group_m) == (128, 8)
    assert large.gemm_block_n in (128, 256)
    # Physical WGP scaling: num_sms=32 stays on 64-row at 256x1024; 16 WGPs (or gfx1200) promotes.
    assert sel(t1, in_features=5376, rows=256, out_features=1024, num_sms=32) == medium
    half_gpu = sel(t1, in_features=5376, rows=256, out_features=1024, num_sms=16)
    assert (half_gpu.gemm_block_m, half_gpu.gemm_group_m) == (128, 8)
    assert sel(t0, in_features=5376, rows=256, out_features=1024) == half_gpu

    seed = gfx1201_int8_accumulator_seed(t1, 4096, 64)
    last_safe = (2**31 - 1 - seed) // (128 * 128)
    assert seed > 0
    assert (
        gfx1201_int8_accumulator_seed(t1, 4096, 63),
        gfx1201_int8_accumulator_seed(t1, last_safe, 64),
        gfx1201_int8_accumulator_seed(t1, last_safe + 1, 64),
        gfx1201_int8_accumulator_seed(t0, 4096, 64),
    ) == (0, seed, 0, 0)


def test_rdna4_paired_and_swiglu_selection_boundaries() -> None:
    sel = amd_backend.select_execution_plan
    for arch, dt, r, n, k, stride, override_plan, exp in (
        ("gfx1201", _BF16, 4096, 14336, 5376, 28672, None, True),
        ("gfx1201", _FP32, 4096, 14336, 5376, 28672, None, True),
        ("gfx1201", _BF16, 2816, 16384, 6144, 32768, None, True),
        ("gfx1201", _BF16, 20480, 8192, 2048, 16384, None, True),
        ("gfx1201", _BF16, 20480, 14336, 5376, 28672, None, True),
        ("gfx1201", _BF16, 4096, 14336, 5376, 28672, {"gemm_block_n": 128}, True),
        (
            "gfx1201",
            _BF16,
            4096,
            14336,
            5376,
            28672,
            {"gemm_block_m": 64, "gemm_block_n": 128, "gemm_num_warps": 8},
            True,
        ),
        (
            "gfx1201",
            _BF16,
            32,
            14336,
            4096,
            28672,
            {"gemm_block_m": 32, "gemm_block_n": 64, "gemm_block_k": 256, "gemm_num_warps": 4},
            True,
        ),
        ("gfx1201", _BF16, 40960, 14336, 5376, 28672, None, False),
        ("gfx1201", _FP32, 20480, 14336, 5376, 28672, None, False),
        ("gfx1200", _BF16, 4096, 14336, 5376, 28672, None, True),
        # Generalized paired half_n = block_n // 2 = 64 accepts n=320 and rejects n=288.
        ("gfx1201", _BF16, 4096, 320, 512, 640, None, True),
        ("gfx1201", _BF16, 4096, 288, 512, 576, None, False),
        ("gfx1201", _BF16, 4096, 512, 224, 1024, None, False),
        ("gfx1201", _BF16, 100000, 14336, 5376, 28672, None, False),
        # WMMA tile-per-warp floor: (block_m // 16) * (half_n // 16) >= num_warps.
        (
            "gfx1201",
            _BF16,
            64,
            14336,
            4096,
            28672,
            {"gemm_block_m": 64, "gemm_block_n": 32, "gemm_block_k": 256, "gemm_num_warps": 8},
            False,
        ),
        (
            "gfx1201",
            _BF16,
            16,
            14336,
            4096,
            28672,
            {"gemm_block_m": 16, "gemm_block_n": 64, "gemm_block_k": 256, "gemm_num_warps": 4},
            False,
        ),
        (
            "gfx1201",
            _BF16,
            4096,
            14336,
            5376,
            28672,
            {"gemm_group_m": 0, "gemm_split_k": 2},
            False,
        ),
    ):
        t = AcceleratorTarget("hip", arch)
        p = sel(t, in_features=k, rows=r, out_features=n)
        p = replace(p, **override_plan) if override_plan else p
        w = torch.empty((n, k), device="meta", dtype=torch.int8)
        ws = torch.empty((n, 1), device="meta", dtype=_FP32)
        operands = GemmOperands(
            input_qdata=torch.empty((r, k), device="meta", dtype=torch.int8),
            input_scale=torch.empty((r,), device="meta", dtype=_FP32),
            weight_qdata=w,
            weight_scale=ws,
            bias=None,
            output=torch.empty((r, stride), device="meta", dtype=dt),
            second_weight=w,
            second_scale=ws,
            second_bias=None,
            paired=True,
        )
        with (
            forbid_triton_driver("paired dispatch"),
            pytest.raises(AssertionError, match="paired dispatch") as exc_info,
        ):
            amd_backend.launch_prepared_linear(
                operands, logical_dtype=dt, execution_plan=p, target=t
            )
        frames = [frame.name for frame in traceback.extract_tb(exc_info.value.__traceback__)]
        assert ("launch_paired_gemm" in frames) is exp
        assert ("launch_shared_gemm" in frames) is (not exp)
        assert amd_backend.supports_swiglu_epilogue(
            t, p, dt, in_features=k, out_features=n, rows=r, output_row_stride=stride
        ) is (exp and dt is not _FP32)

    swiglu_cases: tuple[tuple[str, torch.dtype, int | None, int, int, bool], ...] = (
        ("gfx1201", _BF16, None, 14336, 5376, True),
        ("gfx1201", _FP16, None, 16384, 6144, True),
        ("gfx1201", _BF16, 200000, 14336, 5376, False),
        ("gfx1201", _FP32, None, 14336, 5376, False),
        ("gfx1200", _BF16, None, 14336, 5376, True),
        ("gfx1201", _BF16, 4096, 288, 512, False),
        ("gfx1201", _BF16, 4096, 512, 224, False),
    )
    for arch, dt, r, n, k, exp in swiglu_cases:
        t = AcceleratorTarget("hip", arch)
        p = sel(t, in_features=k, rows=4096 if r is None else r, out_features=n)
        assert (
            amd_backend.supports_swiglu_epilogue(t, p, dt, in_features=k, out_features=n, rows=r)
            is exp
        )


@pytest.mark.gpu
@_gpu
def test_amd_projection_recovers_integer_sum_before_fp32_rounding() -> None:
    a = torch.zeros(1024, 4096, device="cuda", dtype=torch.int8)
    b = torch.zeros(2048, 4096, device="cuda", dtype=torch.int8)
    a[:, :2048], b[:, :2048], a[:, 2048], b[:, 2048] = -128, -64, 1, -1
    out = int8_dispatch.require_linear_backend(a).linear_prepared(
        a, torch.ones(1024, device="cuda"), b, torch.ones(2048, device="cuda"), None, _FP32
    )
    assert torch.equal(out, torch.full_like(out, 2**24 - 1))


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize(
    "shape",
    [
        (1023, 256, 335),
        (1024, 256, 335),
        (1025, 256, 335),
        (2049, 256, 335),
        (1025, 4096, 1024),
        (1025, 8192, 2049),
    ],
)
@pytest.mark.parametrize("paired", [False, True])
def test_amd_projection_crosses_cache_group_and_tail_boundaries(
    shape: tuple[int, int, int], paired: bool
) -> None:
    rows, width, cols = shape
    torch.manual_seed(893)
    q = torch.randint(-127, 128, (rows, width), device="cuda", dtype=torch.int8)
    scale = torch.rand(rows, device="cuda") * 0.01
    ws = _make_weights(cols, width, 2 if paired else 1, zero=True)
    exp = [
        (
            torch._int_mm(q, F.pad(w, (0, 0, 0, (-cols) % 8)).T)[:, :cols].float()
            * scale[:, None]
            * s[None, :]
            + b
        ).bfloat16()
        for w, s, b in ws
    ]
    total = cols * len(ws)
    buf = torch.full((rows, total + 7), float("nan"), device="cuda", dtype=_BF16)
    out = buf[:, :total]
    actual = int8_dispatch.require_linear_backend(q).linear_prepared(
        q, scale, *ws[0], _BF16, out=out, second_projection=ws[1] if paired else None
    )
    assert actual is out
    assert torch.equal(actual, torch.cat(exp, dim=-1))
    assert buf[:, total:].isnan().all()


@pytest.mark.gpu
@_gpu
def test_amd_preparation_public_linear_and_scale_boundaries() -> None:
    ensure_convrot_int8_linear_ops()
    prep_op = torch.ops.piper_kernels.convrot_int8_prepare_input

    # 1. Noncontiguous 3D prepare_input with explicit out storage across widths & activations.
    for dt, width, act in (
        (_BF16, 256, None),
        (_FP16, 2048, "gelu_tanh"),
        (_FP32, 4096, "swiglu"),
        (_BF16, 5376, "gelu_tanh"),
        (_FP16, 8192, "swiglu"),
        (_BF16, 9216, None),
        (_FP32, 9216, "gelu_tanh"),
        (_BF16, 12288, "swiglu"),
        (_FP16, 16384, None),
        (_BF16, 32768, "gelu_tanh"),
        (_FP32, 32768, "swiglu"),
    ):
        torch.manual_seed(721)
        val = torch.randn(2, 3, width * (4 if act == "swiglu" else 2), device="cuda", dtype=dt)[
            ..., ::2
        ]
        out = (
            torch.full((2, 3, width), 77, device="cuda", dtype=torch.int8),
            torch.full((2, 3), -77.0, device="cuda"),
        )
        actual = int8_dispatch.require_linear_backend(val).prepare_input(
            val, 256, activation=_act_cfg(act), out=out
        )
        assert actual is out
        _assert_rot_match(actual[0], actual[1], val, 256, act)

    # 2. Public linear_projections across group sizes, dtypes, and activations.
    for gs, dt, act in (
        (16, _BF16, None),
        (16, _FP16, "swiglu"),
        (64, _BF16, "gelu_tanh"),
        (64, _FP32, None),
        (256, _BF16, "swiglu"),
        (256, _FP16, "gelu_tanh"),
        (256, _FP32, "swiglu"),
    ):
        torch.manual_seed(83)
        k, n = 3 * gs, 79
        qd = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
        sc, b = (
            torch.rand(n, 1, device="cuda") * 0.01,
            torch.randn(n * 2, device="cuda", dtype=_FP32)[::2],
        )
        val = torch.randn(129, k * (2 if act == "swiglu" else 1), device="cuda", dtype=dt)
        w = ConvRotInt8Tensor.from_quantized(qd, sc, group_size=gs, logical_dtype=dt)
        (got,) = linear_projections(val, [(w, b)], activation=_act_cfg(act))
        prepared = prep_op(val, gs, act)
        torch.testing.assert_close(
            got,
            reference.linear_prepared(*prepared, qd, sc, dt, b),
            rtol=2 * torch.finfo(dt).eps,
            atol=1e-6,
        )
        _assert_rot_match(prepared[0], prepared[1], val, gs, act)

    # 3. Zero/tiny scales and scalar reciprocal FP32 ULP rounding.
    for dt, width, mag in (
        (_BF16, 256, 0.0),
        (_FP16, 256, 1e-6),
        (_FP32, 9216, 1e-31),
        (_BF16, 9216, 0.0),
        (_FP16, 16384, 1e-31),
        (_FP32, 16384, 1e-6),
        (_BF16, 32768, 1e-31),
        (_FP16, 32768, 0.0),
    ):
        val = torch.zeros(2, width, device="cuda", dtype=dt)
        val[:, 0] = mag
        got = prep_op(val, 256)
        eq, es = dynamic_quantize_rows(rotate_groups(val.float(), 256))
        assert torch.equal(got[0], eq)
        torch.testing.assert_close(got[1], es.squeeze(-1), rtol=0, atol=0)
    for width in (256, 9216, 16384, 32768):
        val = torch.full((2, width), 3.25, dtype=_BF16, device="cuda")
        got, exp = prep_op(val, 256), reference.prepare_input(val, 256)
        assert torch.equal(got[0], exp[0])
        assert torch.equal(got[1], exp[1])


@pytest.mark.gpu
@_gpu
def test_amd_compiled_shared_preparation() -> None:
    ensure_convrot_int8_linear_ops()
    torch.manual_seed(294)
    w0 = ConvRotInt8Tensor.from_hp(torch.randn(79, 256, device="cuda", dtype=_BF16), group_size=256)
    w1 = ConvRotInt8Tensor.from_hp(torch.randn(63, 256, device="cuda", dtype=_BF16), group_size=256)
    val = torch.randn(17, 256, device="cuda", dtype=_BF16)

    def project(inp: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return linear_projections(inp, [w0, w1])

    expected = project(val)
    torch.compiler.reset()
    try:
        cap = TargetCapturePass()
        call = torch.compile(project, fullgraph=True, options={"post_grad_custom_pre_pass": cap})
        call(val)
        with capture_triton_launches() as launched:
            actual = call(val)
        assert cap.targets.count(torch.ops.piper_kernels.convrot_int8_prepare_input.default) == 1
        assert (
            cap.targets.count(torch.ops.piper_kernels.convrot_int8_linear_projections.default) == 1
        )
        assert any("quantize" in name for name in launched)
        for got, ref in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
    finally:
        torch.compiler.reset()


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("rows", [1, 32, 33, 63, 64, 65, 128])
@pytest.mark.parametrize("paired", [False, True])
def test_amd_short_batch_projections_match_reference(rows: int, paired: bool) -> None:
    ensure_convrot_int8_linear_ops()
    torch.manual_seed(913 + rows)
    x = torch.randn((rows, 512), device="cuda", dtype=_BF16)
    q, s = torch.ops.piper_kernels.convrot_int8_prepare_input(x, 256)
    ws = _make_weights(320, 512, 2 if paired else 1, sf=0.02, bdt=_BF16)
    actual = int8_dispatch.require_linear_backend(q).linear_prepared(
        q, s, *ws[0], _BF16, second_projection=ws[1] if paired else None
    )
    exp = torch.cat([reference.linear_prepared(q, s, w, sw, _BF16, b) for w, sw, b in ws], dim=-1)
    rtol = 2 * torch.finfo(_BF16).eps
    torch.testing.assert_close(actual, exp, rtol=rtol, atol=1e-5)
    if not paired:
        w = ConvRotInt8Tensor.from_quantized(
            ws[0][0], ws[0][1][:, None], group_size=256, logical_dtype=_BF16
        )
        torch.testing.assert_close(F.linear(x, w, ws[0][2]), exp, rtol=rtol, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires AMD RDNA4 GPU")
@pytest.mark.parametrize(
    "spec",
    [
        (32, 256, 2048, True),
        (64, 256, 2048, True),
        (64, 256, 2560, False),
        (96, 256, 2048, True),
        (128, 256, 2048, True),
        (1024, 8192, 2048, True),
        (1024, 256, 288, False),
        (1024, 192, 2048, False),
    ],
)
def test_rdna4_swiglu_fallback_boundaries_match_reference(
    spec: tuple[int, int, int, bool],
) -> None:
    rows, width, cols, exp_fused = spec
    torch.manual_seed(917 + rows)
    q, s = (
        torch.randint(-127, 128, (rows, width), device="cuda", dtype=torch.int8),
        torch.rand(rows, device="cuda") * (0.01 / (width / 256) ** 0.5),
    )
    ws = _make_weights(cols, width, 2)
    amd = int8_dispatch.require_linear_backend(q)
    assert amd.supports_prepared_swiglu(ws[0][0], ws[1][0], _BF16, rows=rows) is exp_fused
    up, gate = amd.linear_prepared(q, s, *ws[0], _BF16, second_projection=ws[1]).chunk(2, dim=-1)
    exp = (up.float() * F.silu(gate.float())).to(_BF16)
    got = amd.linear_prepared_swiglu(q, s, *ws[0], ws[1], _BF16)
    rtol, atol = (
        (2 * torch.finfo(_BF16).eps, torch.finfo(_BF16).smallest_normal) if exp_fused else (0, 0)
    )
    torch.testing.assert_close(got, exp, rtol=rtol, atol=atol)


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires AMD RDNA4 GPU")
@pytest.mark.parametrize(
    ("tile", "rows"),
    [
        ((32, 64, 256, 4, 3, 0), 31),
        ((64, 64, 256, 8, 3, 8), 97),
        ((64, 128, 128, 4, 3, 8), 97),
        ((128, 128, 128, 8, 2, 8), 193),
        ((128, 256, 64, 8, 2, 8), 193),
    ],
)
def test_rdna4_generalized_paired_tiles_match_reference(
    tile: tuple[int, int, int, int, int, int], rows: int
) -> None:
    """Verify generalized (block_m, half_n, block_k, group_m) paired & SwiGLU parity on RDNA4."""
    bm, bn, bk, warps, stages, gm = tile
    width, cols = 512, 512
    torch.manual_seed(951 + rows + bm + bn)
    q = torch.randint(-127, 128, (rows, width), device="cuda", dtype=torch.int8)
    s = torch.rand(rows, device="cuda") * 0.01
    ws = _make_weights(cols, width, 2, sf=0.02, bdt=_BF16)
    target = AcceleratorTarget.from_device(q.device)
    plan = LinearExecutionPlan(
        fuse_rotation_quantization=True,
        gemm_block_m=bm,
        gemm_block_n=bn,
        gemm_block_k=bk,
        gemm_num_warps=warps,
        gemm_num_stages=stages,
        gemm_group_m=gm,
    )
    amd = int8_dispatch.require_linear_backend(q)
    with capture_triton_launches() as launched_paired:
        got_paired = amd.execute_prepared_linear(
            q, s, *ws[0], _BF16, plan, second_projection=ws[1], target=target
        )
    assert launched_paired == ["int8_paired_gemm_amd_kernel"]
    w0, sw0, b0 = ws[0]
    w1, sw1, b1 = ws[1]
    ref0 = reference.linear_prepared(q, s, w0, sw0, _BF16, b0)
    ref1 = reference.linear_prepared(q, s, w1, sw1, _BF16, b1)
    rtol = 2 * torch.finfo(_BF16).eps
    torch.testing.assert_close(got_paired, torch.cat((ref0, ref1), dim=-1), rtol=rtol, atol=1e-5)

    with capture_triton_launches() as launched_swiglu:
        got_swiglu = amd.linear_prepared_swiglu(
            q, s, *ws[0], ws[1], _BF16, execution_plan=plan, target=target
        )
    assert launched_swiglu == ["int8_paired_gemm_amd_kernel"]
    ref_swiglu = (ref0.float() * F.silu(ref1.float())).to(_BF16)
    torch.testing.assert_close(
        got_swiglu, ref_swiglu, rtol=rtol, atol=torch.finfo(_BF16).smallest_normal
    )


def _run_guarded_wide_k(
    x: torch.Tensor,
    gs: int,
    sentinel: int,
    exp_launches: list[str],
    act: str | None = None,
    up_first: bool = False,
    scale: torch.Tensor | None = None,
) -> None:
    rows, width = x.shape[0], x.shape[1] // (2 if act == "swiglu" else 1)
    q_buf = torch.full((rows * width + 7,), sentinel, device="cuda", dtype=torch.int8)
    s_buf = torch.full((rows + 7,), -float(sentinel), device="cuda", dtype=_FP32)
    out = (q_buf[3:-4].reshape(rows, width), s_buf[3:-4].reshape(rows))
    with capture_triton_launches() as launched:
        actual = int8_dispatch.require_linear_backend(x).prepare_input(
            x, gs, scale, activation=_act_cfg(act, up_first), out=out
        )
    assert actual is out
    assert _K_ROWS not in launched
    assert launched == exp_launches
    _assert_wide_k_ref(actual[0], actual[1], x, gs, act, up_first, scale)
    assert (q_buf[:3] == sentinel).all()
    assert (q_buf[-4:] == sentinel).all()
    assert (s_buf[:3] == -float(sentinel)).all()
    assert (s_buf[-4:] == -float(sentinel)).all()


@pytest.mark.gpu
@_gpu
def test_amd_wide_k_split_k_streaming_chunked_and_overflow() -> None:
    ensure_convrot_int8_linear_ops()
    prep = torch.ops.piper_kernels.convrot_int8_prepare_input
    stream_rows = _device_streaming_rows()

    # 1. Small-batch Split-K across dtypes, activations, up_first, static scales, and guards.
    for width, gs, act, up_first, static, dt in (
        (35328, 64, None, False, False, _BF16),
        (35328, 256, None, False, True, _FP16),
        (40960, 64, None, False, True, _BF16),
        (35328, 64, "gelu_tanh", False, True, _FP16),
        (35328, 256, "gelu_tanh", False, False, _BF16),
        (40960, 64, "gelu_tanh", False, False, _FP16),
        (35328, 64, "swiglu", False, False, _BF16),
        (35328, 256, "swiglu", False, True, _FP16),
        (40960, 64, "swiglu", True, False, _BF16),
        (35328, 64, "swiglu", True, True, _FP16),
    ):
        torch.manual_seed(1103 + width + gs)
        x = torch.randn(3, width * (2 if act == "swiglu" else 1), device="cuda", dtype=dt)
        sc = torch.tensor(0.035, device="cuda", dtype=_FP32) if static else None
        exp_k = [_K_SPLITK] if static else [_K_SPLITK, _K_SPLITK_ROWS]
        _run_guarded_wide_k(x, gs, 77, exp_k, act, up_first, sc)

    # 2. Streaming-K (40960 & guarded 35328 up_first) and multi-chunk Split-K (16 x 589824).
    torch.manual_seed(1207)
    val = torch.randn(stream_rows, 2 * 40960, device="cuda", dtype=_BF16)
    with capture_triton_launches() as launched:
        q, s = prep(val, 64, "swiglu")
    assert launched == [_K_STREAM]
    _assert_wide_k_ref(q, s, val, 64, "swiglu")

    sx = torch.randn(stream_rows, 2 * 35328, device="cuda", dtype=_BF16)
    _run_guarded_wide_k(sx, 64, 55, [_K_STREAM], "swiglu", True)

    chunk_x = torch.randn(16, 589824, device="cuda", dtype=_BF16)
    with capture_triton_launches() as launched:
        cq, cs = prep(chunk_x, 256)
    assert launched.count(_K_SPLITK) >= 2
    assert launched.count(_K_SPLITK_ROWS) >= 2
    _assert_wide_k_ref(cq, cs, chunk_x, 256)

    # 3. Large-magnitude BF16 inputs avoid intermediate overflow on Split-K and Streaming-K.
    for static in (False, True):
        sc = torch.tensor(1e36, device="cuda", dtype=_FP32) if static else None
        for rows in (2, stream_rows):
            big = torch.full((rows, 35328), 1e38, dtype=_BF16, device="cuda")
            aq, as_ = prep(big, 256, None, sc)
            eq, es = reference.prepare_input(big, 256, sc)
            assert as_.isfinite().all()
            assert torch.equal(aq, eq)
            assert torch.equal(as_, es)


@pytest.mark.gpu
@_gpu
def test_amd_wide_k_compile_cudagraph_and_end_to_end_linear() -> None:
    ensure_convrot_int8_linear_ops()
    torch.manual_seed(1208)
    gs, width, stream_rows = 64, 35328, _device_streaming_rows()
    prep = torch.ops.piper_kernels.convrot_int8_prepare_input

    def _run(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return prep(t, gs)

    replay: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    torch.compiler.reset()
    try:
        for batch_rows in (8, stream_rows):
            x = torch.randn(batch_rows, width, device="cuda", dtype=_BF16)
            eq, es = _run(x)
            cq, cs = torch.compile(_run, fullgraph=True)(x)
            assert torch.equal(cq, eq)
            assert torch.equal(cs, es)

            static_x = x.clone()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cg_q, cg_s = _run(static_x)
            rx = torch.randn_like(static_x)
            static_x.copy_(rx)
            graph.replay()
            torch.cuda.synchronize()
            rq, rs = _run(rx)
            assert torch.equal(cg_q, rq)
            assert torch.equal(cg_s, rs)
            replay = (rx, rq, rs)
    finally:
        torch.compiler.reset()

    assert replay is not None
    rx, rq, rs = replay
    wq = torch.randint(-127, 128, (96, width), device="cuda", dtype=torch.int8)
    ws = torch.rand(96, 1, device="cuda", dtype=_FP32) * 0.01
    bias = torch.randn(96, device="cuda", dtype=_BF16)
    rtol = 2 * torch.finfo(_BF16).eps

    for sc, req_k, forbid_ks in (
        (None, _K_STREAM, ()),
        (torch.tensor(0.035, device="cuda", dtype=_FP32), _K_SPLITK, (_K_SPLITK_ROWS, _K_STREAM)),
    ):
        w = ConvRotInt8Tensor.from_quantized(
            wq, ws, group_size=gs, logical_dtype=_BF16, act_per_tensor_scale=sc
        )
        with capture_triton_launches() as launched:
            out = F.linear(rx, w, bias)
        assert req_k in launched
        for fk in forbid_ks:
            assert fk not in launched
        pq, ps = (rq, rs) if sc is None else prep(rx, gs, None, sc)
        torch.testing.assert_close(
            out, reference.linear_prepared(pq, ps, wq, ws, _BF16, bias), rtol=rtol, atol=1e-5
        )
