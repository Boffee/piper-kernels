"""Contract, parity, compile, opcheck, and graph-capture tests for ``moe_router``."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from _trellis_fixtures import make_trellis_3d
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import (
    GraphWorkspace,
    MoERouterScoring,
    PreparedActivation,
    ffn,
    linear,
    moe_ffn,
    moe_router,
    prepare_input,
    rms_norm,
)
from piper_kernels.ops._moe_router.contracts import MoERouterInputs
from piper_kernels.ops._moe_router.dispatch import select_moe_router_plan
from piper_kernels.ops._moe_router.reference import (
    moe_router_reference,
    moe_router_topk_reference,
)
from piper_kernels.weights import ConvRotInt8Tensor, ConvRotTrellisTensor

# ---------------------------------------------------------------------------
# Portable CPU / meta / FakeTensor reference and contract tests
# ---------------------------------------------------------------------------


def test_reference_softmax_and_sigmoid_identities() -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 32, generator=g, dtype=torch.bfloat16)
    w = torch.randn(16, 32, generator=g, dtype=torch.float32)
    bias = torch.randn(16, generator=g, dtype=torch.float32)
    corr = torch.randn(16, generator=g, dtype=torch.float32) * 0.25

    # Softmax + renormalize=True sums to scaling_factor.
    ids_sm, w_sm = moe_router_reference(
        x, w, top_k=4, bias=bias, scoring="softmax", renormalize=True, scaling_factor=2.5
    )
    assert ids_sm.shape == (6, 4)
    assert ids_sm.dtype is torch.int32
    assert w_sm.shape == (6, 4)
    assert w_sm.dtype is torch.float32
    torch.testing.assert_close(w_sm.sum(dim=-1), torch.full((6,), 2.5))

    # Softmax + renormalize=False sums to strictly less than 1 when top_k < E.
    _, w_no_renorm = moe_router_reference(
        x, w, top_k=4, bias=bias, scoring="softmax", renormalize=False
    )
    assert bool((w_no_renorm.sum(dim=-1) < 1.0).all())

    # Sigmoid + correction_bias picks with biased scores, weights with unbiased scores.
    logits = x.float() @ w.float().T + bias
    scores = torch.sigmoid(logits)
    _, expected_ids = torch.topk(scores + corr, 4, dim=-1, sorted=True)
    expected_w = torch.gather(scores, -1, expected_ids)
    expected_w = expected_w / expected_w.sum(dim=-1, keepdim=True) * 1.75
    ids_sig, w_sig = moe_router_reference(
        x,
        w,
        top_k=4,
        bias=bias,
        scoring="sigmoid",
        renormalize=True,
        correction_bias=corr,
        scaling_factor=1.75,
    )
    assert torch.equal(ids_sig, expected_ids.to(torch.int32))
    torch.testing.assert_close(w_sig, expected_w)


def test_reference_extreme_logits_ties_and_empty() -> None:
    # Extreme sigmoid logits above fp32 saturation (> 17) still select by raw logit order.
    logits = torch.tensor([[20.0, 35.0, 25.0, 30.0]], dtype=torch.float32)
    ids, weights = moe_router_topk_reference(logits, top_k=2, scoring="sigmoid", renormalize=False)
    assert ids.tolist() == [[1, 3]]
    torch.testing.assert_close(weights, torch.ones((1, 2), dtype=torch.float32))

    # Very negative sigmoid logits with renormalize=True stay finite (no 0/0 NaN).
    neg_logits = torch.full((2, 8), -1000.0, dtype=torch.float32)
    ids_neg, w_neg = moe_router_topk_reference(
        neg_logits, top_k=3, scoring="sigmoid", renormalize=True
    )
    assert ids_neg.tolist() == [[0, 1, 2], [0, 1, 2]]
    assert bool(torch.isfinite(w_neg).all())

    # All-equal logits break ties deterministically by lowest expert index.
    zeros = torch.zeros(3, 12, dtype=torch.float32)
    ids_z, w_z = moe_router_topk_reference(zeros, top_k=4, scoring="softmax", renormalize=True)
    assert ids_z.tolist() == [[0, 1, 2, 3]] * 3
    torch.testing.assert_close(w_z, torch.full((3, 4), 0.25))

    # Empty batch and 1-D input shapes.
    w = torch.randn(8, 16, dtype=torch.float32)
    ids_empty, w_empty = moe_router_reference(torch.empty(2, 0, 16), w, top_k=2)
    assert ids_empty.shape == (2, 0, 2)
    assert w_empty.shape == (2, 0, 2)

    ids_1d, w_1d = moe_router_reference(torch.randn(16), w, top_k=3)
    assert ids_1d.shape == (3,)
    assert w_1d.shape == (3,)


def test_reference_shared_experts() -> None:
    g = torch.Generator().manual_seed(7)
    x = torch.randn(5, 32, generator=g, dtype=torch.bfloat16)
    w = torch.randn(16, 32, generator=g, dtype=torch.float32) * 0.2
    sw1 = torch.randn(1, 32, generator=g, dtype=torch.bfloat16) * 0.2
    sw3 = torch.randn(3, 32, generator=g, dtype=torch.float32) * 0.2

    # Ungated shared experts keep weight 1.0 unaffected by renormalize or scaling_factor.
    ids_u, wts_u = moe_router_reference(x, w, top_k=4, scaling_factor=2.5, num_shared_experts=2)
    assert ids_u.shape == (5, 6)
    assert wts_u.shape == (5, 6)
    assert ids_u[:, 4:].tolist() == [[16, 17]] * 5
    torch.testing.assert_close(wts_u[:, :4].sum(dim=-1), torch.full((5,), 2.5))
    torch.testing.assert_close(wts_u[:, 4:], torch.ones((5, 2), dtype=torch.float32))

    # Single sigmoid-gated shared expert auto-infers num_shared_experts=1.
    ids_g1, wts_g1 = moe_router_reference(x, w, top_k=4, shared_gate_weight=sw1)
    expected_g1 = torch.sigmoid(x.float() @ sw1.float().T)
    assert ids_g1.shape == (5, 5)
    assert ids_g1[:, 4].tolist() == [16] * 5
    torch.testing.assert_close(wts_g1[:, 4:], expected_g1)

    # 1-row shared_gate_weight broadcasts across num_shared_experts=4 slices.
    ids_gb, wts_gb = moe_router_reference(
        x, w, top_k=4, num_shared_experts=4, shared_gate_weight=sw1
    )
    assert ids_gb.shape == (5, 8)
    assert ids_gb[:, 4:].tolist() == [[16, 17, 18, 19]] * 5
    torch.testing.assert_close(wts_gb[:, 4:], expected_g1.expand(5, 4))

    # Independently gated shared experts ([3, H]).
    ids_g3, wts_g3 = moe_router_reference(x, w, top_k=4, shared_gate_weight=sw3)
    expected_g3 = torch.sigmoid(x.float() @ sw3.float().T)
    assert ids_g3.shape == (5, 7)
    assert ids_g3[:, 4:].tolist() == [[16, 17, 18]] * 5
    torch.testing.assert_close(wts_g3[:, 4:], expected_g3)

    # Empty batch and 1-D input preserve total_k = top_k + num_shared_experts.
    ids_empty, wts_empty = moe_router_reference(
        torch.empty(2, 0, 32, dtype=torch.bfloat16), w, top_k=4, shared_gate_weight=sw1
    )
    assert ids_empty.shape == (2, 0, 5)
    assert wts_empty.shape == (2, 0, 5)
    ids_1d, wts_1d = moe_router_reference(x[0], w, top_k=4, num_shared_experts=2)
    assert ids_1d.shape == (6,)
    assert wts_1d.shape == (6,)
    assert ids_1d[4:].tolist() == [16, 17]


def test_meta_and_faketensor_contracts() -> None:
    # Eager meta tensors (both public API and direct custom_op).
    x_meta = torch.empty((2, 5, 64), dtype=torch.bfloat16, device="meta")
    w_meta = torch.empty((32, 64), dtype=torch.float32, device="meta")
    b_meta = torch.empty((32,), dtype=torch.float32, device="meta")
    c_meta = torch.empty((32,), dtype=torch.bfloat16, device="meta")

    ids_m, wts_m = moe_router(
        x_meta,
        w_meta,
        top_k=4,
        bias=b_meta,
        scoring="sigmoid",
        renormalize=True,
        correction_bias=c_meta,
        scaling_factor=2.0,
    )
    assert ids_m.device.type == "meta"
    assert ids_m.dtype is torch.int32
    assert ids_m.shape == (2, 5, 4)
    assert wts_m.device.type == "meta"
    assert wts_m.dtype is torch.float32
    assert wts_m.shape == (2, 5, 4)

    ids_op, wts_op, q_op, sc_op = torch.ops.piper_kernels.moe_router.default(
        x_meta, w_meta, 4, b_meta, "sigmoid", True, c_meta, 2.0
    )
    assert ids_op.shape == (2, 5, 4)
    assert ids_op.dtype is torch.int32
    assert wts_op.shape == (2, 5, 4)
    assert wts_op.dtype is torch.float32
    assert q_op.shape == (0,)
    assert sc_op.shape == (0,)

    sw_meta = torch.empty((1, 64), dtype=torch.bfloat16, device="meta")
    ids_ms, wts_ms = moe_router(
        x_meta,
        w_meta,
        top_k=4,
        num_shared_experts=3,
        shared_gate_weight=sw_meta,
    )
    assert ids_ms.shape == (2, 5, 7)
    assert wts_ms.shape == (2, 5, 7)
    ids_ops, wts_ops, q_ops, sc_ops = torch.ops.piper_kernels.moe_router.default(
        x_meta, w_meta, 4, None, "softmax", True, None, 1.0, None, sw_meta
    )
    assert ids_ops.shape == (2, 5, 5)
    assert wts_ops.shape == (2, 5, 5)
    assert q_ops.shape == (0,)
    assert sc_ops.shape == (0,)

    # FakeTensorMode on cuda with symbolic leading dimension (no GPU driver required).
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_m = shape_env.create_unbacked_symint()
        torch._check(sym_m >= 1)
        x_fake = torch.empty((sym_m, 64), dtype=torch.bfloat16, device="cuda")
        w_fake = torch.empty((16, 64), dtype=torch.float32, device="cuda")
        sw_fake = torch.empty((1, 64), dtype=torch.bfloat16, device="cuda")
        ids_f, wts_f = moe_router(x_fake, w_fake, top_k=4, scoring="softmax")
        assert ids_f.device.type == "cuda"
        assert ids_f.dtype is torch.int32
        assert wts_f.dtype is torch.float32
        assert ids_f.shape == (sym_m, 4)
        assert wts_f.shape == (sym_m, 4)
        ids_fs, wts_fs = moe_router(
            x_fake, w_fake, top_k=4, num_shared_experts=2, shared_gate_weight=sw_fake
        )
        assert ids_fs.shape == (sym_m, 6)
        assert wts_fs.shape == (sym_m, 6)


def test_prepare_for_meta_and_faketensor_contracts() -> None:
    x_meta = torch.empty((2, 5, 64), dtype=torch.bfloat16, device="meta")
    w_meta = torch.empty((32, 64), dtype=torch.float32, device="meta")
    sw_meta = torch.empty((1, 64), dtype=torch.bfloat16, device="meta")

    ids_ops, wts_ops, q_ops, sc_ops = torch.ops.piper_kernels.moe_router.default(
        x_meta, w_meta, 4, None, "softmax", True, None, 1.0, None, sw_meta, 64, None
    )
    assert ids_ops.shape == (2, 5, 5)
    assert wts_ops.shape == (2, 5, 5)
    assert q_ops.shape == (2, 5, 64)
    assert q_ops.dtype is torch.int8
    assert sc_ops.shape == (2, 5)
    assert sc_ops.dtype is torch.float32

    dense_3d_meta = torch.empty((4, 16, 64), dtype=torch.bfloat16, device="meta")
    ids_md, wts_md, prep_md = moe_router(x_meta, w_meta, top_k=4, prepare_for=dense_3d_meta)
    assert ids_md.shape == (2, 5, 4)
    assert wts_md.shape == (2, 5, 4)
    assert isinstance(prep_md, PreparedActivation)
    assert prep_md.format == "unquantized"
    assert prep_md.data.shape == (2, 5, 64)

    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        sym_m = shape_env.create_unbacked_symint()
        torch._check(sym_m >= 1)
        x_fake = torch.empty((sym_m, 64), dtype=torch.bfloat16, device="cuda")
        w_fake = torch.empty((16, 64), dtype=torch.float32, device="cuda")
        sw_fake = torch.empty((1, 64), dtype=torch.bfloat16, device="cuda")
        ids_fp, wts_fp, q_fp, sc_fp = torch.ops.piper_kernels.moe_router.default(
            x_fake, w_fake, 4, None, "softmax", True, None, 1.0, None, sw_fake, 64, None
        )
        assert ids_fp.shape == (sym_m, 5)
        assert wts_fp.shape == (sym_m, 5)
        assert q_fp.shape == (sym_m, 64)
        assert q_fp.dtype is torch.int8
        assert sc_fp.shape == (sym_m,)
        assert sc_fp.dtype is torch.float32


def test_device_and_autograd_error_contracts() -> None:
    x_cpu = torch.randn(4, 16, dtype=torch.bfloat16)
    w_cpu = torch.randn(8, 16, dtype=torch.bfloat16)

    # Rejects CPU before executing.
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        moe_router(x_cpu, w_cpu, top_k=2)
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        torch.ops.piper_kernels.moe_router.default(x_cpu, w_cpu, 2)

    # Rejects CPU FakeTensors too.
    with FakeTensorMode():
        x_fake_cpu = torch.empty((4, 16), dtype=torch.bfloat16, device="cpu")
        w_fake_cpu = torch.empty((8, 16), dtype=torch.bfloat16, device="cpu")
        with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
            moe_router(x_fake_cpu, w_fake_cpu, top_k=2)

    # Autograd rejection under grad mode, allowed under inference_mode.
    x_grad = torch.empty((4, 16), dtype=torch.float32, device="meta", requires_grad=True)
    w_grad = torch.empty((8, 16), dtype=torch.float32, device="meta")
    with pytest.raises(RuntimeError, match="autograd"):
        moe_router(x_grad, w_grad, top_k=2)
    sw_grad = torch.empty((1, 16), dtype=torch.float32, device="meta", requires_grad=True)
    with pytest.raises(RuntimeError, match="autograd"):
        moe_router(
            torch.empty((4, 16), dtype=torch.float32, device="meta"),
            w_grad,
            top_k=2,
            shared_gate_weight=sw_grad,
        )
    with torch.inference_mode():
        ids_ok, wts_ok = moe_router(x_grad, w_grad, top_k=2, shared_gate_weight=sw_grad)
        assert ids_ok.shape == (4, 3)
        assert wts_ok.shape == (4, 3)


def test_shape_dtype_and_scalar_validation() -> None:
    x_m = torch.empty((4, 16), dtype=torch.bfloat16, device="meta")
    w_m = torch.empty((8, 16), dtype=torch.bfloat16, device="meta")

    # Shape, dtype, and scalar argument validation.
    with pytest.raises(ValueError, match="input must have shape"):
        moe_router(torch.empty((), dtype=torch.bfloat16, device="meta"), w_m, top_k=2)
    with pytest.raises(ValueError, match="input must be float16"):
        moe_router(torch.empty((4, 16), dtype=torch.float64, device="meta"), w_m, top_k=2)
    with pytest.raises(ValueError, match="weight must be 2-D"):
        moe_router(x_m, torch.empty((1, 8, 16), dtype=torch.bfloat16, device="meta"), top_k=2)
    with pytest.raises(ValueError, match="weight hidden_size"):
        moe_router(x_m, torch.empty((8, 32), dtype=torch.bfloat16, device="meta"), top_k=2)
    with pytest.raises(ValueError, match="weight dtype"):
        moe_router(x_m, torch.empty((8, 16), dtype=torch.float16, device="meta"), top_k=2)
    with pytest.raises(ValueError, match="weight dtype"):
        moe_router(
            torch.empty((4, 16), dtype=torch.float32, device="meta"),
            torch.empty((8, 16), dtype=torch.bfloat16, device="meta"),
            top_k=2,
        )
    with pytest.raises(ValueError, match="top_k must be in"):
        moe_router(x_m, w_m, top_k=0)
    with pytest.raises(ValueError, match="top_k must be in"):
        moe_router(x_m, w_m, top_k=9)
    with pytest.raises(TypeError, match="top_k must be an integer"):
        moe_router(x_m, w_m, top_k=True)
    with pytest.raises(ValueError, match="scoring must be one of"):
        moe_router(x_m, w_m, top_k=2, scoring="relu")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="scoring must be a str"):
        moe_router(x_m, w_m, top_k=2, scoring=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="renormalize must be a bool"):
        moe_router(x_m, w_m, top_k=2, renormalize=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="scaling_factor must be a finite float"):
        moe_router(x_m, w_m, top_k=2, scaling_factor=float("nan"))
    with pytest.raises(ValueError, match="scaling_factor must be a finite float"):
        moe_router(x_m, w_m, top_k=2, scaling_factor=float("inf"))
    with pytest.raises(ValueError, match="bias length"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            bias=torch.empty((7,), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(ValueError, match="correction_bias dtype"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            correction_bias=torch.empty((8,), dtype=torch.float16, device="meta"),
        )


def test_shared_expert_validation() -> None:
    x_m = torch.empty((4, 16), dtype=torch.bfloat16, device="meta")
    w_m = torch.empty((8, 16), dtype=torch.bfloat16, device="meta")
    with pytest.raises(TypeError, match="num_shared_experts must be an integer"):
        moe_router(x_m, w_m, top_k=2, num_shared_experts=True)
    with pytest.raises(ValueError, match="num_shared_experts must be >= 0"):
        moe_router(x_m, w_m, top_k=2, num_shared_experts=-1)
    with pytest.raises(ValueError, match="shared_gate_weight must be 2-D"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            shared_gate_weight=torch.empty((16,), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(ValueError, match="shared_gate_weight hidden_size"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            shared_gate_weight=torch.empty((1, 32), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(ValueError, match="shared_gate_weight dtype"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            shared_gate_weight=torch.empty((1, 16), dtype=torch.float16, device="meta"),
        )
    with pytest.raises(ValueError, match="num_shared_experts must be >= 1"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            num_shared_experts=0,
            shared_gate_weight=torch.empty((1, 16), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(ValueError, match="must match shared_gate_weight rows"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            num_shared_experts=3,
            shared_gate_weight=torch.empty((2, 16), dtype=torch.bfloat16, device="meta"),
        )


def test_prepare_for_validation_and_reference() -> None:
    x_m = torch.empty((4, 64), dtype=torch.bfloat16, device="meta")
    w_m = torch.empty((8, 64), dtype=torch.bfloat16, device="meta")

    with pytest.raises(TypeError, match=r"prepare_for must be a torch\.Tensor"):
        moe_router(x_m, w_m, top_k=2, prepare_for="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"2-D .* or 3-D"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            prepare_for=torch.empty((64,), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(ValueError, match="3-D prepare_for weight requires input"):
        moe_router(
            torch.empty((64,), dtype=torch.bfloat16, device="meta"),
            w_m,
            top_k=2,
            prepare_for=torch.empty((4, 32, 64), dtype=torch.bfloat16, device="meta"),
        )
    with pytest.raises(ValueError, match="prepare_for weight must be on"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            prepare_for=torch.empty((4, 32, 64), dtype=torch.bfloat16, device="cpu"),
        )
    with pytest.raises(ValueError, match="prepare_for weight dtype"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            prepare_for=torch.empty((4, 32, 64), dtype=torch.float16, device="meta"),
        )
    with pytest.raises(ValueError, match="prepare_for weight hidden_size"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            prepare_for=torch.empty((4, 32, 32), dtype=torch.bfloat16, device="meta"),
        )
    non_contig_3d = torch.empty((4, 64, 32), dtype=torch.bfloat16, device="meta").transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous per expert slot"):
        moe_router(x_m, w_m, top_k=2, prepare_for=non_contig_3d)
    with pytest.raises(RuntimeError, match="autograd"):
        moe_router(
            x_m,
            w_m,
            top_k=2,
            prepare_for=torch.empty(
                (16, 64), dtype=torch.bfloat16, device="meta", requires_grad=True
            ),
        )
    with pytest.raises(ValueError, match="convrot_input_scale requires convrot_group_size"):
        torch.ops.piper_kernels.moe_router.default(
            x_m,
            w_m,
            2,
            None,
            "softmax",
            True,
            None,
            1.0,
            None,
            None,
            0,
            torch.empty((), dtype=torch.float32, device="meta"),
        )
    with pytest.raises(ValueError, match="divisible by convrot_group_size"):
        torch.ops.piper_kernels.moe_router.default(
            torch.empty((4, 48), dtype=torch.bfloat16, device="meta"),
            torch.empty((8, 48), dtype=torch.bfloat16, device="meta"),
            2,
            None,
            "softmax",
            True,
            None,
            1.0,
            None,
            None,
            64,
            None,
        )

    # Portable CPU reference with 3-D ConvRotInt8Tensor & 2-D static scale & empty input.
    g = torch.Generator().manual_seed(17)
    x_cpu = torch.randn(3, 64, generator=g, dtype=torch.bfloat16)
    w_cpu = torch.randn(8, 64, generator=g, dtype=torch.bfloat16) * 0.1
    q3_cpu = ConvRotInt8Tensor.from_hp(
        torch.randn(4, 32, 64, generator=g, dtype=torch.bfloat16) * 0.1, group_size=64
    )
    ids_r, wts_r, prep_r = moe_router_reference(x_cpu, w_cpu, top_k=2, prepare_for=q3_cpu)
    assert ids_r.shape == (3, 2)
    assert wts_r.shape == (3, 2)
    assert prep_r.format == "convrot_int8"
    assert prep_r.data.shape == (3, 64)
    assert prep_r.data.dtype is torch.int8
    assert prep_r.scale is not None
    assert prep_r.scale.shape == (3,)

    ids_e, wts_e, prep_e = moe_router_reference(
        torch.empty(0, 64, dtype=torch.bfloat16), w_cpu, top_k=2, prepare_for=q3_cpu
    )
    assert ids_e.shape == (0, 2)
    assert wts_e.shape == (0, 2)
    assert prep_e.data.shape == (0, 64)
    assert prep_e.scale is not None
    assert prep_e.scale.shape == (0,)

    # Non-empty 3-D unquantized prepare_for in reference must own an independent snapshot.
    dense_3d_cpu = torch.randn(4, 32, 64, generator=g, dtype=torch.bfloat16) * 0.1
    x_mut = x_cpu.clone()
    _, _, prep_d_ref = moe_router_reference(x_mut, w_cpu, top_k=2, prepare_for=dense_3d_cpu)
    assert prep_d_ref.format == "unquantized"
    assert prep_d_ref.scale is None
    assert prep_d_ref.data.is_contiguous()
    assert prep_d_ref.data.data_ptr() != x_mut.data_ptr()
    x_mut.zero_()
    assert torch.equal(prep_d_ref.data, x_cpu)


# ---------------------------------------------------------------------------
# GPU parity, layout, autocast, opcheck, torch.compile, and CUDA Graph tests
# ---------------------------------------------------------------------------


def _make_well_conditioned_inputs(
    m: int,
    num_experts: int,
    hidden_size: int,
    *,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(m, hidden_size, generator=g, dtype=torch.float32).to(
        device=device, dtype=input_dtype
    )
    w = (
        torch.randn(num_experts, hidden_size, generator=g, dtype=torch.float32)
        * (hidden_size**-0.5)
    ).to(device=device, dtype=weight_dtype)
    return x, w


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("m", "num_experts", "hidden_size", "top_k"),
    [
        pytest.param(0, 16, 64, 4, id="empty-m0"),
        pytest.param(1, 256, 2048, 8, id="decode-m1-qwen4"),
        pytest.param(2, 160, 512, 6, id="mtp-m2-nonpow2-e160"),
        pytest.param(4, 256, 2048, 8, id="mtp-m4-qwen4"),
        pytest.param(4, 384, 1024, 8, id="mtp-m4-nonpow2-e384"),
        pytest.param(7, 17, 13, 3, id="gemv-m7-odd-dims"),
        pytest.param(8, 512, 2048, 8, id="gemv-m8-e512"),
        pytest.param(9, 64, 127, 4, id="blas-m9-odd-h"),
        pytest.param(33, 256, 2048, 8, id="blas-m33-qwen4"),
        pytest.param(256, 128, 256, 1, id="blas-m256-topk1"),
        pytest.param(4, 8, 64, 8, id="gemv-topk-eq-e"),
        pytest.param(16, 1024, 128, 16, id="blas-e1024-k16"),
        pytest.param(4, 2048, 64, 32, id="gemv-e2048-k32"),
        pytest.param(4, 2500, 64, 8, id="large-e2500-overflow"),
        pytest.param(4, 128, 64, 70, id="large-k70-overflow"),
    ],
)
def test_gpu_parity_shapes(m: int, num_experts: int, hidden_size: int, top_k: int) -> None:
    device = torch.device("cuda")
    x, w = _make_well_conditioned_inputs(
        m,
        num_experts,
        hidden_size,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=100 + m + num_experts,
        device=device,
    )
    ids, weights = moe_router(x, w, top_k=top_k, scoring="softmax", renormalize=True)
    ref_ids, ref_weights = moe_router_reference(
        x, w, top_k=top_k, scoring="softmax", renormalize=True
    )
    assert ids.dtype is torch.int32
    assert weights.dtype is torch.float32
    assert ids.shape == (m, top_k)
    assert weights.shape == (m, top_k)
    if m > 0:
        assert torch.equal(ids, ref_ids)
        torch.testing.assert_close(weights, ref_weights, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("m", "input_dtype", "weight_dtype", "scoring", "renormalize", "use_bias", "use_corr"),
    [
        pytest.param(
            1, torch.bfloat16, torch.bfloat16, "softmax", True, False, False, id="m1-bf16-sm-renorm"
        ),
        pytest.param(
            1,
            torch.float16,
            torch.float16,
            "sigmoid",
            False,
            True,
            True,
            id="m1-fp16-sig-bias-corr",
        ),
        pytest.param(
            1, torch.float32, torch.float32, "softmax", False, True, False, id="m1-fp32-sm-bias"
        ),
        pytest.param(
            1,
            torch.bfloat16,
            torch.float32,
            "sigmoid",
            True,
            False,
            True,
            id="m1-bf16fp32-sig-corr",
        ),
        pytest.param(
            1, torch.float16, torch.float32, "softmax", True, True, True, id="m1-fp16fp32-sm-all"
        ),
        pytest.param(
            4, torch.bfloat16, torch.bfloat16, "sigmoid", True, True, True, id="m4-bf16-sig-all"
        ),
        pytest.param(
            4, torch.float16, torch.float16, "softmax", True, False, True, id="m4-fp16-sm-corr"
        ),
        pytest.param(
            4, torch.float32, torch.float32, "sigmoid", False, False, False, id="m4-fp32-sig-plain"
        ),
        pytest.param(
            4,
            torch.bfloat16,
            torch.float32,
            "softmax",
            False,
            True,
            False,
            id="m4-bf16fp32-sm-bias",
        ),
        pytest.param(
            4,
            torch.float16,
            torch.float32,
            "sigmoid",
            True,
            False,
            False,
            id="m4-fp16fp32-sig-renorm",
        ),
        pytest.param(
            72,
            torch.bfloat16,
            torch.bfloat16,
            "softmax",
            False,
            True,
            True,
            id="m72-bf16-sm-bias-corr",
        ),
        pytest.param(
            72,
            torch.float16,
            torch.float16,
            "sigmoid",
            True,
            False,
            False,
            id="m72-fp16-sig-renorm",
        ),
        pytest.param(
            72, torch.float32, torch.float32, "softmax", True, False, True, id="m72-fp32-sm-corr"
        ),
        pytest.param(
            72,
            torch.bfloat16,
            torch.float32,
            "sigmoid",
            False,
            True,
            True,
            id="m72-bf16fp32-sig-bias-corr",
        ),
    ],
)
def test_gpu_parity_modes_and_dtypes(
    m: int,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    scoring: MoERouterScoring,
    renormalize: bool,
    use_bias: bool,
    use_corr: bool,
) -> None:
    device = torch.device("cuda")
    num_experts, hidden_size, top_k = 64, 256, 6
    x, w = _make_well_conditioned_inputs(
        m,
        num_experts,
        hidden_size,
        input_dtype=input_dtype,
        weight_dtype=weight_dtype,
        seed=42 + m,
        device=device,
    )
    g = torch.Generator(device="cpu").manual_seed(77)
    bias = (
        (torch.randn(num_experts, generator=g) * 0.2).to(device=device, dtype=weight_dtype)
        if use_bias
        else None
    )
    corr = (
        (torch.randn(num_experts, generator=g) * 0.1).to(device=device, dtype=torch.float32)
        if use_corr
        else None
    )
    scaling_factor = 2.5 if scoring == "sigmoid" else 1.0

    ids, weights = moe_router(
        x,
        w,
        top_k=top_k,
        bias=bias,
        scoring=scoring,
        renormalize=renormalize,
        correction_bias=corr,
        scaling_factor=scaling_factor,
    )
    ref_ids, ref_weights = moe_router_reference(
        x,
        w,
        top_k=top_k,
        bias=bias,
        scoring=scoring,
        renormalize=renormalize,
        correction_bias=corr,
        scaling_factor=scaling_factor,
    )
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_ranks_strided_views_ties_and_autocast() -> None:
    device = torch.device("cuda")

    # 1-D input [H] and 3-D input [B, T, H].
    x_1d = torch.randn(128, device=device, dtype=torch.bfloat16)
    w = torch.randn(32, 128, device=device, dtype=torch.float32) * 0.1
    ids_1d, wts_1d = moe_router(x_1d, w, top_k=4)
    ref_ids_1d, ref_wts_1d = moe_router_reference(x_1d, w, top_k=4)
    assert ids_1d.shape == (4,)
    assert torch.equal(ids_1d, ref_ids_1d)
    torch.testing.assert_close(wts_1d, ref_wts_1d, atol=1e-4, rtol=1e-4)

    x_3d = torch.randn(2, 3, 128, device=device, dtype=torch.bfloat16)
    ids_3d, wts_3d = moe_router(x_3d, w, top_k=4, scaling_factor=0.0)
    assert ids_3d.shape == (2, 3, 4)
    assert bool((wts_3d == 0.0).all())

    # Strided/sliced non-contiguous input, weight, bias, corr, and shared_gate (TC & BLAS).
    for m in (4, 24, 72):
        x_base = torch.randn(m * 2, 160, device=device, dtype=torch.bfloat16)
        w_base = torch.randn(64, 160, device=device, dtype=torch.bfloat16) * 0.1
        sw_base = torch.randn(4, 160, device=device, dtype=torch.float32) * 0.1
        b_base = torch.randn(64, device=device, dtype=torch.float32) * 0.1
        c_base = torch.randn(64, device=device, dtype=torch.float32) * 0.1
        x_view = x_base[::2, 10:138]
        w_view = w_base[1::2, 10:138]
        sw_view = sw_base[::2, 10:138]
        b_view = b_base[1::2]
        c_view = c_base[::2]
        assert not x_view.is_contiguous()
        assert not w_view.is_contiguous()
        ids, wts = moe_router(
            x_view,
            w_view,
            top_k=4,
            bias=b_view,
            scoring="sigmoid",
            correction_bias=c_view,
            shared_gate_weight=sw_view,
        )
        ref_ids, ref_wts = moe_router_reference(
            x_view,
            w_view,
            top_k=4,
            bias=b_view,
            scoring="sigmoid",
            correction_bias=c_view,
            shared_gate_weight=sw_view,
        )
        assert torch.equal(ids, ref_ids)
        torch.testing.assert_close(wts, ref_wts, atol=2e-4, rtol=2e-4)

    # Deterministic tie-breaking on all-zeros.
    x_zero = torch.zeros(3, 64, device=device, dtype=torch.bfloat16)
    w_zero = torch.zeros(16, 64, device=device, dtype=torch.bfloat16)
    ids_z, wts_z = moe_router(x_zero, w_zero, top_k=5)
    assert ids_z.tolist() == [[0, 1, 2, 3, 4]] * 3
    torch.testing.assert_close(wts_z, torch.full((3, 5), 0.2, device=device))

    # Autocast must not downcast FP32 router weights on either small-batch SIMT or BLAS paths.
    for m_ac in (20, 40):
        x_ac = torch.randn(m_ac, 128, device=device, dtype=torch.bfloat16)
        w_ac = torch.randn(32, 128, device=device, dtype=torch.float32) * 0.1
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ids_ac, wts_ac = moe_router(x_ac, w_ac, top_k=4)
        ref_ids_ac, ref_wts_ac = moe_router_reference(x_ac, w_ac, top_k=4)
        assert torch.equal(ids_ac, ref_ids_ac)
        torch.testing.assert_close(wts_ac, ref_wts_ac, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_opcheck() -> None:
    device = torch.device("cuda")
    op = torch.ops.piper_kernels.moe_router.default
    for m in (1, 4, 40):
        x, w = _make_well_conditioned_inputs(
            m,
            32,
            64,
            input_dtype=torch.bfloat16,
            weight_dtype=torch.float32,
            seed=9 + m,
            device=device,
        )
        bias = torch.randn(32, device=device, dtype=torch.float32) * 0.1
        corr = torch.randn(32, device=device, dtype=torch.float32) * 0.1
        torch.library.opcheck(op, (x, w, 4, None, "softmax", True, None, 1.0))
        torch.library.opcheck(op, (x, w, 4, bias, "sigmoid", True, corr, 2.0))
        sw = torch.randn(1, 64, device=device, dtype=torch.bfloat16) * 0.1
        torch.library.opcheck(op, (x, w, 4, None, "softmax", True, None, 1.0, 2, None))
        torch.library.opcheck(op, (x, w, 4, bias, "sigmoid", True, corr, 2.0, 2, sw))
        # Also verify opcheck with ConvRot activation preparation (dynamic & static scale).
        w_bf16 = w.to(torch.bfloat16)
        static_sc = torch.tensor(0.05, device=device, dtype=torch.float32)
        torch.library.opcheck(op, (x, w_bf16, 4, None, "softmax", True, None, 1.0, 1, sw, 64, None))
        torch.library.opcheck(
            op, (x, w_bf16, 4, bias, "sigmoid", True, corr, 2.0, 1, sw, 16, static_sc)
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("m", "weight_dtype", "shared_dtype"),
    [
        pytest.param(0, torch.bfloat16, torch.bfloat16, id="m0-bf16-bf16"),
        pytest.param(1, torch.bfloat16, torch.bfloat16, id="m1-bf16-bf16"),
        pytest.param(1, torch.float32, torch.bfloat16, id="m1-fp32-bf16"),
        pytest.param(4, torch.bfloat16, torch.bfloat16, id="m4-bf16-bf16-overflow"),
        pytest.param(4, torch.bfloat16, torch.float32, id="m4-bf16-fp32"),
        pytest.param(12, torch.float32, torch.bfloat16, id="m12-fp32-bf16"),
        pytest.param(24, torch.bfloat16, torch.float32, id="m24-bf16-fp32"),
        pytest.param(72, torch.bfloat16, torch.bfloat16, id="m72-bf16-bf16"),
        pytest.param(72, torch.float32, torch.float32, id="m72-fp32-fp32-blas"),
    ],
)
def test_gpu_parity_shared_experts(
    m: int, weight_dtype: torch.dtype, shared_dtype: torch.dtype
) -> None:
    device = torch.device("cuda")
    num_experts, hidden_size, top_k = 256, 256, 8
    x, w = _make_well_conditioned_inputs(
        m,
        num_experts,
        hidden_size,
        input_dtype=torch.bfloat16,
        weight_dtype=weight_dtype,
        seed=201 + m,
        device=device,
    )
    g = torch.Generator(device="cpu").manual_seed(301 + m)
    sw1 = (torch.randn(1, hidden_size, generator=g) * (hidden_size**-0.5)).to(
        device=device, dtype=shared_dtype
    )
    # Non-contiguous strided multi-gate shared weights.
    sw_base = (torch.randn(6, hidden_size + 16, generator=g) * (hidden_size**-0.5)).to(
        device=device, dtype=shared_dtype
    )
    sw3 = sw_base[::2, 8 : 8 + hidden_size]

    cases: list[dict[str, object]] = [
        {"num_shared_experts": 1, "scaling_factor": 2.5},
        {"num_shared_experts": 2, "scoring": "sigmoid", "scaling_factor": 1.5},
        {"shared_gate_weight": sw1},
        {"num_shared_experts": 4, "shared_gate_weight": sw1},
        {"shared_gate_weight": sw3},
    ]
    if m == 4 and weight_dtype is torch.bfloat16 and shared_dtype is torch.bfloat16:
        # Exercise reference fallback when num_shared_experts > _TRITON_MAX_SHARED (64).
        cases.append({"num_shared_experts": 70, "shared_gate_weight": sw1})
    if m == 72 and weight_dtype is torch.float32 and shared_dtype is torch.float32:
        # Exercise BLAS shared-gate path (> _SHARED_GATE_TRITON_MAX_GATES) under autocast.
        sw10 = (torch.randn(10, hidden_size, generator=g) * (hidden_size**-0.5)).to(
            device=device, dtype=shared_dtype
        )
        cases.append({"shared_gate_weight": sw10})

    for kwargs in cases:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(m == 72)):
            ids, wts = moe_router(x, w, top_k=top_k, **kwargs)  # type: ignore[arg-type]
        ref_ids, ref_wts = moe_router_reference(
            x,
            w,
            top_k=top_k,
            **kwargs,  # type: ignore[arg-type]
        )
        assert ids.shape == ref_ids.shape
        assert wts.shape == ref_wts.shape
        if m > 0:
            assert torch.equal(ids, ref_ids)
            torch.testing.assert_close(wts, ref_wts, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_torch_compile_fullgraph_dynamic() -> None:
    device = torch.device("cuda")
    captured_ops: list[object] = []

    def inspect_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]) -> object:
        captured_ops.extend(node.target for node in gm.graph.nodes if node.op == "call_function")
        return gm.forward

    def fn(
        x: torch.Tensor, w: torch.Tensor, corr: torch.Tensor, sw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return moe_router(
            x,
            w,
            top_k=4,
            scoring="sigmoid",
            renormalize=True,
            correction_bias=corr,
            scaling_factor=1.5,
            shared_gate_weight=sw,
        )

    w = torch.randn(64, 128, device=device, dtype=torch.float32) * 0.1
    corr = torch.randn(64, device=device, dtype=torch.float32) * 0.05
    sw = torch.randn(1, 128, device=device, dtype=torch.bfloat16) * 0.1

    compiled_inspect = torch.compile(fn, fullgraph=True, dynamic=True, backend=inspect_backend)
    x_init = torch.randn(4, 128, device=device, dtype=torch.bfloat16)
    ids_i, wts_i = compiled_inspect(x_init, w, corr, sw)
    assert torch.ops.piper_kernels.moe_router.default in captured_ops
    ref_ids_i, ref_wts_i = moe_router_reference(
        x_init,
        w,
        top_k=4,
        scoring="sigmoid",
        renormalize=True,
        correction_bias=corr,
        scaling_factor=1.5,
        shared_gate_weight=sw,
    )
    assert torch.equal(ids_i, ref_ids_i)
    torch.testing.assert_close(wts_i, ref_wts_i, atol=1e-4, rtol=1e-4)

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for m in (1, 4, 16, 48):
        x = torch.randn(m, 128, device=device, dtype=torch.bfloat16)
        ids, wts = compiled(x, w, corr, sw)
        ref_ids, ref_wts = moe_router_reference(
            x,
            w,
            top_k=4,
            scoring="sigmoid",
            renormalize=True,
            correction_bias=corr,
            scaling_factor=1.5,
            shared_gate_weight=sw,
        )
        assert torch.equal(ids, ref_ids)
        torch.testing.assert_close(wts, ref_wts, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("m", [1, 4, 72], ids=["graph-m1", "graph-m4", "graph-m72"])
def test_gpu_cuda_graph_capture_and_replay(m: int) -> None:
    device = torch.device("cuda")
    x_buf, w = _make_well_conditioned_inputs(
        m,
        64,
        256,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=31 + m,
        device=device,
    )
    sw = torch.randn(1, 256, device=device, dtype=torch.bfloat16) * 0.1
    # Warm up Triton compilation before graph capture.
    _ = moe_router(x_buf, w, top_k=4, scoring="softmax", renormalize=True, shared_gate_weight=sw)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids_out, wts_out = moe_router(
            x_buf, w, top_k=4, scoring="softmax", renormalize=True, shared_gate_weight=sw
        )
    torch.cuda.synchronize()

    # Overwrite input buffer with new activations and replay graph.
    x_new, _ = _make_well_conditioned_inputs(
        m,
        64,
        256,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=99 + m,
        device=device,
    )
    x_buf.copy_(x_new)
    graph.replay()
    torch.cuda.synchronize()

    ref_ids, ref_wts = moe_router_reference(
        x_new, w, top_k=4, scoring="softmax", renormalize=True, shared_gate_weight=sw
    )
    assert torch.equal(ids_out, ref_ids)
    torch.testing.assert_close(wts_out, ref_wts, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_composes_directly_with_moe_ffn() -> None:
    device = torch.device("cuda")
    m, num_experts, hidden_size, inter_size, top_k = 4, 8, 64, 32, 2
    x = torch.randn(m, hidden_size, device=device, dtype=torch.bfloat16)
    w_router = torch.randn(num_experts, hidden_size, device=device, dtype=torch.bfloat16) * 0.1
    gate_up = (
        torch.randn(num_experts, inter_size * 2, hidden_size, device=device, dtype=torch.bfloat16)
        * 0.05
    )
    down = (
        torch.randn(num_experts, hidden_size, inter_size, device=device, dtype=torch.bfloat16)
        * 0.05
    )

    topk_ids, topk_weights = moe_router(x, w_router, top_k=top_k)
    out = moe_ffn(x, gate_up, down, topk_ids, topk_weights)
    assert out.shape == (m, hidden_size)
    assert out.dtype is torch.bfloat16
    assert bool(torch.isfinite(out).all())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_folded_shared_expert_matches_unfolded_ffn_and_offload_waves() -> None:
    """Folded router+moe_ffn matches separate routed+shared ffn, including 2-wave offloading."""
    device = torch.device("cuda")
    torch.manual_seed(515)
    m, num_experts, hidden_size, inter_size, top_k = 4, 8, 64, 32, 2
    x = torch.randn(m, hidden_size, device=device, dtype=torch.bfloat16)
    w_router = torch.randn(num_experts, hidden_size, device=device, dtype=torch.float32) * 0.15
    w_sg = torch.randn(1, hidden_size, device=device, dtype=torch.bfloat16) * 0.15

    routed_gu = (
        torch.randn(num_experts, inter_size * 2, hidden_size, device=device, dtype=torch.bfloat16)
        * 0.05
    )
    routed_dn = (
        torch.randn(num_experts, hidden_size, inter_size, device=device, dtype=torch.bfloat16)
        * 0.05
    )
    shared_gu = torch.randn(inter_size * 2, hidden_size, device=device, dtype=torch.bfloat16) * 0.05
    shared_dn = torch.randn(hidden_size, inter_size, device=device, dtype=torch.bfloat16) * 0.05

    stacked_gu = torch.cat((routed_gu, shared_gu.unsqueeze(0)), dim=0)
    stacked_dn = torch.cat((routed_dn, shared_dn.unsqueeze(0)), dim=0)

    # 1. Unfolded baseline: separate routed moe_ffn + sigmoid-gated standalone ffn.
    routed_ids, routed_wts = moe_router(x, w_router, top_k=top_k)
    routed_out = moe_ffn(x, routed_gu, routed_dn, routed_ids, routed_wts)
    gate_val = torch.sigmoid(torch.nn.functional.linear(x.float(), w_sg.float()))
    shared_out = (ffn(x, shared_gu, shared_dn).float() * gate_val).to(x.dtype)
    expected = (routed_out.float() + shared_out.float()).to(x.dtype)

    # 2. Folded single-pass: shared expert appended as slot num_experts.
    folded_ids, folded_wts = moe_router(x, w_router, top_k=top_k, shared_gate_weight=w_sg)
    folded_out = moe_ffn(x, stacked_gu, stacked_dn, folded_ids, folded_wts)
    torch.testing.assert_close(folded_out, expected, atol=2e-2, rtol=2e-2)

    # 3. Simulated 2-wave RAM offloading via expert_to_slot:
    # Wave 1 holds routed [0..3] + pinned shared expert [8]; Wave 2 streams routed [4..7]
    # with expert_to_slot[8] = -1 so the shared expert executes exactly once.
    wave1_gu = torch.cat((routed_gu[:4], shared_gu.unsqueeze(0)), dim=0)
    wave1_dn = torch.cat((routed_dn[:4], shared_dn.unsqueeze(0)), dim=0)
    wave1_map = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1, 4], device=device, dtype=torch.int32)

    wave2_gu = routed_gu[4:]
    wave2_dn = routed_dn[4:]
    wave2_map = torch.tensor([-1, -1, -1, -1, 0, 1, 2, 3, -1], device=device, dtype=torch.int32)

    wave_out = torch.empty_like(x)
    moe_ffn(
        x,
        wave1_gu,
        wave1_dn,
        folded_ids,
        folded_wts,
        out=wave_out,
        expert_to_slot=wave1_map,
        accumulate=False,
    )
    moe_ffn(
        x,
        wave2_gu,
        wave2_dn,
        folded_ids,
        folded_wts,
        out=wave_out,
        expert_to_slot=wave2_map,
        accumulate=True,
    )
    torch.testing.assert_close(wave_out, expected, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# M=1 single-kernel Split-K launch, edge-case, graph replay, and stream tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_m1_launches_single_splitk_kernel() -> None:
    device = torch.device("cuda")
    x1 = torch.randn(1, 2048, device=device, dtype=torch.bfloat16)
    x4 = torch.randn(4, 2048, device=device, dtype=torch.bfloat16)
    x8 = torch.randn(8, 2048, device=device, dtype=torch.bfloat16)
    x12 = torch.randn(12, 2048, device=device, dtype=torch.bfloat16)
    x32 = torch.randn(32, 2048, device=device, dtype=torch.bfloat16)
    is_hip = torch.version.hip is not None
    is_sm8x = not is_hip and torch.cuda.get_device_capability(device)[0] < 12
    w = torch.randn(256, 2048, device=device, dtype=torch.bfloat16) * (2048**-0.5)
    sw1 = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * (2048**-0.5)
    sw3 = torch.randn(3, 2048, device=device, dtype=torch.float32) * (2048**-0.5)
    corr = torch.randn(256, device=device, dtype=torch.float32) * 0.1

    m1_calls = [
        lambda: moe_router(x1, w, top_k=8),
        lambda: moe_router(x1, w, top_k=8, shared_gate_weight=sw1),
        lambda: moe_router(x1, w, top_k=8, shared_gate_weight=sw3),
        lambda: moe_router(x1, w, top_k=8, scoring="sigmoid", correction_bias=corr),
    ]

    def _run_and_capture(fn: Any) -> tuple[tuple[torch.Tensor, torch.Tensor], list[str]]:
        fn()
        torch.cuda.synchronize()
        with capture_triton_launches() as launched:
            out = fn()
            torch.cuda.synchronize()
        return out, launched

    for fn in m1_calls:
        _, launched = _run_and_capture(fn)
        assert launched == ["moe_router_splitk_simt_kernel"]

    # Multi-token same-dtype BF16: AMD keeps L2-resident small batches (M<=8, M*(E+SG)*H<=3.2M,
    # e.g. x4 here) on 1-launch fused SIMT and switches to 2-stage WMMA above; SM8x keeps M<=4
    # (routed-only) and M<=8 (shared-gate) on 2-stage SIMT; SM12x uses 2-stage TC from M>=2.
    for xm in (x4, x8, x12, x32):
        for sw in (None, sw1, sw3):
            (ids_mt, wts_mt), launched_mt = _run_and_capture(
                lambda xm=xm, sw=sw: moe_router(xm, w, top_k=8, shared_gate_weight=sw)
            )
            sm8x_simt = is_sm8x and xm.shape[0] <= (8 if sw is not None else 4)
            expected = (
                ["moe_router_splitk_simt_kernel"]
                if (is_hip and xm.shape[0] == 4)
                else [
                    "moe_router_splitk_simt_kernel" if sm8x_simt else "moe_router_splitk_tc_kernel",
                    "moe_router_reduce_topk_kernel",
                ]
            )
            assert launched_mt == expected
            ref_ids_mt, ref_wts_mt = moe_router_reference(xm, w, top_k=8, shared_gate_weight=sw)
            assert torch.equal(ids_mt, ref_ids_mt)
            torch.testing.assert_close(wts_mt, ref_wts_mt, atol=2e-4, rtol=2e-4)

    # FP32 router weights use 2-stage Split-K SIMT + Stage-2 reduce/top-k.
    w_fp32 = w.float()
    _, launched_simt = _run_and_capture(
        lambda: moe_router(x8, w_fp32, top_k=8, shared_gate_weight=sw1)
    )
    assert launched_simt == ["moe_router_splitk_simt_kernel", "moe_router_reduce_topk_kernel"]

    # M=2 (1-launch fused SIMT on AMD/SM12x, 2-stage SIMT on SM8x) and large-batch BLAS.
    blas_m = 256 if (not is_hip and not is_sm8x) else 128
    for rows, exp_launch in (
        (
            2,
            ["moe_router_splitk_simt_kernel", "moe_router_reduce_topk_kernel"]
            if is_sm8x
            else ["moe_router_splitk_simt_kernel"],
        ),
        (blas_m, ["moe_router_reduce_topk_kernel"]),
    ):
        xr = torch.randn(rows, 2048, device=device, dtype=torch.bfloat16)
        for sw in (None, sw1, sw3):
            (ids_r, wts_r), launched_r = _run_and_capture(
                lambda xr=xr, sw=sw: moe_router(xr, w, top_k=8, shared_gate_weight=sw)
            )
            assert launched_r == exp_launch
            ref_ids_r, ref_wts_r = moe_router_reference(xr, w, top_k=8, shared_gate_weight=sw)
            assert torch.equal(ids_r, ref_ids_r)
            torch.testing.assert_close(wts_r, ref_wts_r, atol=2e-4, rtol=2e-4)

    # Strided-K (stride(1) == 2) input and shared_gate on SIMT/TC (M=4, 12) and BLAS (M=72) paths.
    for m in (4, 12, 72):
        x_kbase = torch.randn(m, 140, device=device, dtype=torch.bfloat16)
        w_kbase = torch.randn(32, 140, device=device, dtype=torch.bfloat16) * 0.1
        sw_kbase = torch.randn(2, 140, device=device, dtype=torch.bfloat16) * 0.1
        x_kview = x_kbase[:, 1:129:2]
        w_kview = w_kbase[:, 1:129:2]
        sw_kview = sw_kbase[:, 1:129:2]
        assert x_kview.stride(1) == 2
        assert sw_kview.stride(1) == 2
        ids_k, wts_k = moe_router(x_kview, w_kview, top_k=4, shared_gate_weight=sw_kview)
        ref_ids_k, ref_wts_k = moe_router_reference(
            x_kview, w_kview, top_k=4, shared_gate_weight=sw_kview
        )
        assert torch.equal(ids_k, ref_ids_k)
        torch.testing.assert_close(wts_k, ref_wts_k, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_m1_edge_cases_ties_and_strided_k() -> None:
    device = torch.device("cuda")

    # Single expert (E=1, top_k=1) across SIMT (M=1), TC (M=4), and BLAS (M=128).
    w_e1 = torch.randn(1, 64, device=device, dtype=torch.bfloat16) * 0.1
    for m_e1 in (1, 4, 128):
        x_e1 = torch.randn(m_e1, 64, device=device, dtype=torch.bfloat16)
        ids_e1, wts_e1 = moe_router(x_e1, w_e1, top_k=1)
        assert ids_e1.tolist() == [[0]] * m_e1
        torch.testing.assert_close(wts_e1, torch.ones((m_e1, 1), device=device))

    # Non-contiguous K stride (exercises k_contiguous=False), odd dims, bias + corr + multi-sg.
    x_base = torch.randn(2, 50, device=device, dtype=torch.bfloat16)
    w_base = torch.randn(34, 50, device=device, dtype=torch.float32) * 0.1
    sw_base = torch.randn(6, 50, device=device, dtype=torch.bfloat16) * 0.1
    x_strided = x_base[0:1, 1:27:2]
    w_strided = w_base[::2, 1:27:2]
    sw_strided = sw_base[::2, 1:27:2]
    b_odd = torch.randn(17, device=device, dtype=torch.float32) * 0.1
    c_odd = torch.randn(17, device=device, dtype=torch.float32) * 0.1
    assert x_strided.stride(1) == 2
    assert w_strided.stride(1) == 2
    for scoring in ("softmax", "sigmoid"):
        ids_s, wts_s = moe_router(
            x_strided,
            w_strided,
            top_k=3,
            bias=b_odd,
            scoring=scoring,
            renormalize=True,
            correction_bias=c_odd,
            scaling_factor=1.75,
            shared_gate_weight=sw_strided,
        )
        ref_ids_s, ref_wts_s = moe_router_reference(
            x_strided,
            w_strided,
            top_k=3,
            bias=b_odd,
            scoring=scoring,
            renormalize=True,
            correction_bias=c_odd,
            scaling_factor=1.75,
            shared_gate_weight=sw_strided,
        )
        assert torch.equal(ids_s, ref_ids_s)
        torch.testing.assert_close(wts_s, ref_wts_s, atol=2e-4, rtol=2e-4)

    # Single-CTA (E=1, split_k=1), multi-split K (E=64, H=4096), and large E=2048 (num_warps=8).
    for num_experts, hidden_size, top_k in ((1, 128, 1), (64, 4096, 8), (2048, 256, 32)):
        x_t, w_t = _make_well_conditioned_inputs(
            1,
            num_experts,
            hidden_size,
            input_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            seed=700 + num_experts,
            device=device,
        )
        ids_t, wts_t = moe_router(x_t, w_t, top_k=top_k)
        ref_ids_t, ref_wts_t = moe_router_reference(x_t, w_t, top_k=top_k)
        assert torch.equal(ids_t, ref_ids_t)
        torch.testing.assert_close(wts_t, ref_wts_t, atol=2e-4, rtol=2e-4)

    # Signed-zero tie-breaking and extreme negative sigmoid logits stay finite and deterministic.
    x_zero = torch.zeros(1, 128, device=device, dtype=torch.float32)
    w_signed_zero = torch.full((32, 128), -0.0, device=device, dtype=torch.float32)
    w_signed_zero[5:] = 0.0
    ids_sz, wts_sz = moe_router(x_zero, w_signed_zero, top_k=6)
    assert ids_sz.tolist() == [[0, 1, 2, 3, 4, 5]]
    torch.testing.assert_close(wts_sz, torch.full((1, 6), 1.0 / 6.0, device=device))

    x_neg = torch.ones(1, 64, device=device, dtype=torch.float32)
    w_neg = torch.full((16, 64), -20.0, device=device, dtype=torch.float32)
    ids_neg, wts_neg = moe_router(x_neg, w_neg, top_k=4, scoring="sigmoid", renormalize=True)
    assert ids_neg.tolist() == [[0, 1, 2, 3]]
    assert bool(torch.isfinite(wts_neg).all())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_m1_repeated_graph_replays_and_concurrent_streams() -> None:
    device = torch.device("cuda")
    x_buf, w = _make_well_conditioned_inputs(
        1,
        256,
        2048,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=811,
        device=device,
    )
    sw = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * (2048**-0.5)
    _ = moe_router(x_buf, w, top_k=8, shared_gate_weight=sw)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids_out, wts_out = moe_router(x_buf, w, top_k=8, shared_gate_weight=sw)
    torch.cuda.synchronize()

    # 20 distinct inputs replayed through the same graph verify atomic counter reset & L2 freshness.
    for step in range(20):
        x_step, _ = _make_well_conditioned_inputs(
            1,
            256,
            2048,
            input_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            seed=900 + step,
            device=device,
        )
        x_buf.copy_(x_step)
        graph.replay()
        torch.cuda.synchronize()
        ref_ids, ref_wts = moe_router_reference(x_step, w, top_k=8, shared_gate_weight=sw)
        assert torch.equal(ids_out, ref_ids)
        torch.testing.assert_close(wts_out, ref_wts, atol=2e-4, rtol=2e-4)

    # Concurrent streams verify per-stream atomic counter isolation with zero cross-stream races.
    s1 = torch.cuda.Stream(device=device)
    s2 = torch.cuda.Stream(device=device)
    x_a, w_a = _make_well_conditioned_inputs(
        1,
        64,
        4096,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=1001,
        device=device,
    )
    x_b, w_b = _make_well_conditioned_inputs(
        1,
        64,
        4096,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=1002,
        device=device,
    )
    ref_ids_a, ref_wts_a = moe_router_reference(x_a, w_a, top_k=8)
    ref_ids_b, ref_wts_b = moe_router_reference(x_b, w_b, top_k=8)
    # Warm up compilation on default stream before overlapping launches.
    moe_router(x_a, w_a, top_k=8)
    torch.cuda.synchronize()

    results_a: list[tuple[torch.Tensor, torch.Tensor]] = []
    results_b: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(20):
        with torch.cuda.stream(s1):
            results_a.append(moe_router(x_a, w_a, top_k=8))
        with torch.cuda.stream(s2):
            results_b.append(moe_router(x_b, w_b, top_k=8))
    torch.cuda.synchronize()

    for ids_a, wts_a in results_a:
        assert torch.equal(ids_a, ref_ids_a)
        torch.testing.assert_close(wts_a, ref_wts_a, atol=2e-4, rtol=2e-4)
    for ids_b, wts_b in results_b:
        assert torch.equal(ids_b, ref_ids_b)
        torch.testing.assert_close(wts_b, ref_wts_b, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_m1_graph_counter_isolation_across_many_calls() -> None:
    """Captured graphs keep exclusive counters across >256 later calls and concurrent replay."""
    device = torch.device("cuda")
    x1, w1 = _make_well_conditioned_inputs(
        1,
        256,
        2048,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=1101,
        device=device,
    )
    x2, w2 = _make_well_conditioned_inputs(
        1,
        256,
        2048,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=1102,
        device=device,
    )
    sw1 = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * (2048**-0.5)
    sw2 = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * (2048**-0.5)
    moe_router(x1, w1, top_k=8, shared_gate_weight=sw1)
    torch.cuda.synchronize()
    moe_router(x1, w1, top_k=8, shared_gate_weight=sw1)
    torch.cuda.synchronize()

    graph1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph1):
        ids_out1, wts_out1 = moe_router(x1, w1, top_k=8, shared_gate_weight=sw1)
    torch.cuda.synchronize()

    # Run >256 intervening eager calls so a wrapping counter ring would collide with graph1.
    for _ in range(300):
        moe_router(x2, w2, top_k=8, shared_gate_weight=sw2)
    torch.cuda.synchronize()

    graph2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph2):
        ids_out2, wts_out2 = moe_router(x2, w2, top_k=8, shared_gate_weight=sw2)
    torch.cuda.synchronize()

    s1, s2, s3 = (
        torch.cuda.Stream(device=device),
        torch.cuda.Stream(device=device),
        torch.cuda.Stream(device=device),
    )
    ref_ids1, ref_wts1 = moe_router_reference(x1, w1, top_k=8, shared_gate_weight=sw1)
    ref_ids2, ref_wts2 = moe_router_reference(x2, w2, top_k=8, shared_gate_weight=sw2)
    eager_results: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(20):
        with torch.cuda.stream(s1):
            graph1.replay()
        with torch.cuda.stream(s2):
            graph2.replay()
        with torch.cuda.stream(s3):
            eager_results.append(moe_router(x1, w1, top_k=8, shared_gate_weight=sw1))
    torch.cuda.synchronize()

    assert torch.equal(ids_out1, ref_ids1)
    torch.testing.assert_close(wts_out1, ref_wts1, atol=2e-4, rtol=2e-4)
    assert torch.equal(ids_out2, ref_ids2)
    torch.testing.assert_close(wts_out2, ref_wts2, atol=2e-4, rtol=2e-4)
    for ids_e, wts_e in eager_results:
        assert torch.equal(ids_e, ref_ids1)
        torch.testing.assert_close(wts_e, ref_wts1, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_m1_busy_stream_init_and_inference_mode_graph() -> None:
    """Eager streams stay independent under busy-stream init and inference_mode graph capture."""
    device = torch.device("cuda")
    x, w = _make_well_conditioned_inputs(
        1,
        256,
        2048,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=1201,
        device=device,
    )
    sw = torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * (2048**-0.5)
    busy_a = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
    busy_b = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
    ref_ids, ref_wts = moe_router_reference(x, w, top_k=8, shared_gate_weight=sw)

    # Warm up Triton kernel compilation before overlapping streams.
    moe_router(x, w, top_k=8, shared_gate_weight=sw)
    torch.cuda.synchronize()

    s_busy = torch.cuda.Stream(device=device)
    s_peer = torch.cuda.Stream(device=device)
    s_cap = torch.cuda.Stream(device=device)
    with torch.cuda.stream(s_busy):
        _ = busy_a @ busy_b
        ids_busy, wts_busy = moe_router(x, w, top_k=8, shared_gate_weight=sw)
    with torch.cuda.stream(s_peer):
        ids_peer, wts_peer = moe_router(x, w, top_k=8, shared_gate_weight=sw)

    raw_graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s_cap):
        raw_graph.capture_begin(capture_error_mode="thread_local")
        ids_raw, wts_raw = moe_router(x, w, top_k=8, shared_gate_weight=sw)
        raw_graph.capture_end()
        raw_graph.replay()
    torch.cuda.synchronize()

    for ids_out, wts_out in ((ids_busy, wts_busy), (ids_peer, wts_peer), (ids_raw, wts_raw)):
        assert torch.equal(ids_out, ref_ids)
        torch.testing.assert_close(wts_out, ref_wts, atol=2e-4, rtol=2e-4)

    with torch.inference_mode():
        moe_router(x, w, top_k=8, shared_gate_weight=sw)
        inf_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(inf_graph):
            ids_inf, wts_inf = moe_router(x, w, top_k=8, shared_gate_weight=sw)
        inf_graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(ids_inf, ref_ids)
    torch.testing.assert_close(wts_inf, ref_wts, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("num_experts", "hidden_size", "top_k", "weight_dtype", "scoring", "has_corr", "has_sg1"),
    [
        pytest.param(64, 2048, 8, torch.bfloat16, "softmax", False, True, id="e64-h2048-sg1"),
        pytest.param(256, 2048, 8, torch.bfloat16, "softmax", False, True, id="e256-h2048-sg1"),
        pytest.param(256, 2048, 8, torch.float32, "softmax", False, True, id="e256-h2048-fp32-sg1"),
        pytest.param(256, 4096, 8, torch.bfloat16, "softmax", False, True, id="e256-h4096-sg1"),
        pytest.param(255, 3072, 8, torch.bfloat16, "softmax", False, True, id="odd-e255-h3072-sg1"),
        pytest.param(175, 2050, 6, torch.float32, "softmax", False, True, id="odd-e175-h2050-fp32"),
        pytest.param(512, 2048, 10, torch.bfloat16, "softmax", False, True, id="e512-h2048-sg1"),
        pytest.param(1024, 2048, 8, torch.bfloat16, "softmax", False, True, id="e1024-h2048-sg1"),
        pytest.param(2048, 2048, 16, torch.bfloat16, "softmax", False, True, id="e2048-h2048-sg1"),
        pytest.param(256, 7168, 8, torch.bfloat16, "sigmoid", True, False, id="e256-h7168-sig"),
    ],
)
def test_gpu_m1_wide_k_and_paired_shared_gate_regimes(
    num_experts: int,
    hidden_size: int,
    top_k: int,
    weight_dtype: torch.dtype,
    scoring: MoERouterScoring,
    has_corr: bool,
    has_sg1: bool,
) -> None:
    """Verify M=1 Split-K parity and single-kernel launch across wide-K and paired-N regimes."""
    device = torch.device("cuda")
    x, w = _make_well_conditioned_inputs(
        1,
        num_experts,
        hidden_size,
        input_dtype=torch.bfloat16,
        weight_dtype=weight_dtype,
        seed=1300 + num_experts + hidden_size,
        device=device,
    )
    g = torch.Generator(device="cpu").manual_seed(1400 + num_experts)
    sw = (
        (torch.randn(1, hidden_size, generator=g) * (hidden_size**-0.5)).to(
            device=device, dtype=torch.bfloat16
        )
        if has_sg1
        else None
    )
    corr = (
        (torch.randn(num_experts, generator=g) * 0.1).to(device=device, dtype=torch.float32)
        if has_corr
        else None
    )
    # Warm up compilation, then verify fused Split-K SIMT (E<=1024) or 2-stage (E>1024) parity.
    moe_router(x, w, top_k=top_k, scoring=scoring, correction_bias=corr, shared_gate_weight=sw)
    torch.cuda.synchronize()
    with capture_triton_launches() as launched:
        ids, wts = moe_router(
            x, w, top_k=top_k, scoring=scoring, correction_bias=corr, shared_gate_weight=sw
        )
        torch.cuda.synchronize()
    expected = (
        ["moe_router_splitk_simt_kernel"]
        if num_experts <= 1024
        else ["moe_router_splitk_simt_kernel", "moe_router_reduce_topk_kernel"]
    )
    assert launched == expected

    ref_ids, ref_wts = moe_router_reference(
        x, w, top_k=top_k, scoring=scoring, correction_bias=corr, shared_gate_weight=sw
    )
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(wts, ref_wts, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_m1_paired_shared_gate_torch_compile_dynamic() -> None:
    """Verify fullgraph dynamic torch.compile across odd-E paired M=1 and multi-token decode."""
    device = torch.device("cuda")
    num_experts, hidden_size, top_k = 255, 2048, 8
    _, w = _make_well_conditioned_inputs(
        1,
        num_experts,
        hidden_size,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=1501,
        device=device,
    )
    g = torch.Generator(device="cpu").manual_seed(1502)
    sw = (torch.randn(1, hidden_size, generator=g) * (hidden_size**-0.5)).to(
        device=device, dtype=torch.bfloat16
    )

    def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return moe_router(x, w, top_k=top_k, shared_gate_weight=sw)

    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
    for m in (1, 2, 3, 4, 6, 8, 9, 12, 16, 32, 64, 128):
        x, _ = _make_well_conditioned_inputs(
            m,
            num_experts,
            hidden_size,
            input_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            seed=1510 + m,
            device=device,
        )
        ids, wts = compiled(x)
        ref_ids, ref_wts = moe_router_reference(x, w, top_k=top_k, shared_gate_weight=sw)
        assert torch.equal(ids, ref_ids)
        torch.testing.assert_close(wts, ref_wts, atol=2e-4, rtol=2e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("weight_dtype", "m"),
    [
        pytest.param(torch.bfloat16, 3, id="bf16-tc-m3"),
        pytest.param(torch.bfloat16, 16, id="bf16-tc-m16"),
        pytest.param(torch.float32, 6, id="fp32-simt-m6"),
        pytest.param(torch.float32, 16, id="fp32-simt-m16"),
    ],
)
def test_gpu_small_batch_pdl_chained_graph_replay(
    weight_dtype: torch.dtype,
    m: int,
) -> None:
    """Verify PDL producer (rms_norm) -> Split-K moe_router CUDA Graph chaining has zero races."""
    device = torch.device("cuda")
    num_experts, hidden_size, top_k = 256, 2048, 8
    x_buf, w = _make_well_conditioned_inputs(
        m,
        num_experts,
        hidden_size,
        input_dtype=torch.bfloat16,
        weight_dtype=weight_dtype,
        seed=1600 + m,
        device=device,
    )
    g = torch.Generator(device="cpu").manual_seed(1650 + m)
    norm_w = (torch.randn(hidden_size, generator=g) * 0.2 + 1.0).to(
        device=device, dtype=torch.bfloat16
    )
    sw = (torch.randn(1, hidden_size, generator=g) * (hidden_size**-0.5)).to(
        device=device, dtype=weight_dtype
    )
    bias = (torch.randn(num_experts, generator=g) * 0.1).to(device=device, dtype=torch.float32)
    corr = (torch.randn(num_experts, generator=g) * 0.1).to(device=device, dtype=torch.float32)

    def chain(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normed = rms_norm(inp, norm_w, eps=1e-6)
        return moe_router(
            normed,
            w,
            top_k=top_k,
            bias=bias,
            scoring="sigmoid",
            renormalize=True,
            correction_bias=corr,
            shared_gate_weight=sw,
        )

    _ = chain(x_buf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids_out, wts_out = chain(x_buf)
    torch.cuda.synchronize()

    for step in range(8):
        x_step, _ = _make_well_conditioned_inputs(
            m,
            num_experts,
            hidden_size,
            input_dtype=torch.bfloat16,
            weight_dtype=weight_dtype,
            seed=1700 + step * 17 + m,
            device=device,
        )
        x_buf.copy_(x_step)
        graph.replay()
        torch.cuda.synchronize()
        normed_ref = rms_norm(x_step, norm_w, eps=1e-6)
        ref_ids, ref_wts = moe_router_reference(
            normed_ref,
            w,
            top_k=top_k,
            bias=bias,
            scoring="sigmoid",
            renormalize=True,
            correction_bias=corr,
            shared_gate_weight=sw,
        )
        assert torch.equal(ids_out, ref_ids)
        torch.testing.assert_close(wts_out, ref_wts, atol=2e-4, rtol=2e-4)


# ---------------------------------------------------------------------------
# Piggybacked ConvRot INT8 activation preparation (prepare_for=) tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize(
    ("m", "hidden_size", "group_size"),
    [
        pytest.param(0, 256, 16, id="m0-h256-g16"),
        pytest.param(1, 256, 16, id="m1-h256-g16"),
        pytest.param(1, 2048, 256, id="m1-h2048-g256"),
        pytest.param(1, 7168, 256, id="m1-h7168-g256"),
        pytest.param(4, 3072, 256, id="m4-h3072-g256"),
        pytest.param(4, 4096, 256, id="m4-h4096-g256"),
        pytest.param(8, 2048, 256, id="m8-h2048-g256"),
        pytest.param(32, 3072, 256, id="m32-h3072-g256"),
        pytest.param(32, 7168, 256, id="m32-h7168-g256"),
        pytest.param(128, 4096, 256, id="m128-h4096-g256"),
    ],
)
def test_gpu_prepare_for_parity_and_launches(m: int, hidden_size: int, group_size: int) -> None:
    """Verify bit-exact prepare_for parity vs prepare_input and zero extra Triton launches."""
    device = torch.device("cuda")
    num_experts, top_k = 64, 4
    x, w = _make_well_conditioned_inputs(
        m,
        num_experts,
        hidden_size,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=1800 + m + hidden_size,
        device=device,
    )
    g = torch.Generator(device="cpu").manual_seed(1850 + hidden_size)
    sw = (torch.randn(1, hidden_size, generator=g) * (hidden_size**-0.5)).to(
        device=device, dtype=torch.bfloat16
    )
    hp_gate_up = (torch.randn(4, 32, hidden_size, generator=g) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    q_gate_up = ConvRotInt8Tensor.from_hp(hp_gate_up, group_size=group_size)

    # Warm up compilation, then capture launches for quantized prepare_for.
    _ = moe_router(x, w, top_k=top_k, shared_gate_weight=sw, prepare_for=q_gate_up)
    torch.cuda.synchronize()
    with capture_triton_launches() as launched:
        ids, wts, prep = moe_router(x, w, top_k=top_k, shared_gate_weight=sw, prepare_for=q_gate_up)
        torch.cuda.synchronize()

    ref_ids, ref_wts, ref_prep = moe_router_reference(
        x, w, top_k=top_k, shared_gate_weight=sw, prepare_for=q_gate_up
    )
    assert ids.shape == ref_ids.shape
    assert wts.shape == ref_wts.shape
    assert prep.format == "convrot_int8"
    assert prep.group_size == group_size
    assert prep.data.shape == (m, hidden_size)
    assert prep.scale is not None
    assert prep.scale.shape == (m,)
    if m > 0:
        expected_prep = prepare_input(x, q_gate_up)
        assert torch.equal(ids, ref_ids)
        torch.testing.assert_close(wts, ref_wts, atol=2e-4, rtol=2e-4)
        assert torch.equal(prep.data, expected_prep.data)
        assert expected_prep.scale is not None
        torch.testing.assert_close(prep.scale, expected_prep.scale, atol=0.0, rtol=0.0)
        assert ref_prep.scale is not None
        torch.testing.assert_close(prep.scale, ref_prep.scale, atol=1e-5, rtol=1e-5)
        is_hip = torch.version.hip is not None
        is_sm8x = not is_hip and torch.cuda.get_device_capability(device)[0] < 12
        amd_fused_simt = is_hip and (
            m == 1 or (m <= 8 and m * (num_experts + 1) * hidden_size <= 3_200_000)
        )
        tc_max_rows = 128 if (not is_hip and not is_sm8x) else 64
        if m == 1 or amd_fused_simt:
            assert launched == ["moe_router_splitk_simt_kernel"]
        elif is_sm8x and m <= 8:
            assert launched == ["moe_router_splitk_simt_kernel", "moe_router_reduce_topk_kernel"]
        elif m <= tc_max_rows:
            assert launched == ["moe_router_splitk_tc_kernel", "moe_router_reduce_topk_kernel"]
        else:
            assert launched == ["moe_router_reduce_topk_kernel"]

    # Unquantized 3-D prepare_for returns format="unquantized" with zero extra rotation.
    ids_d, wts_d, prep_d = moe_router(
        x, w, top_k=top_k, shared_gate_weight=sw, prepare_for=hp_gate_up
    )
    assert prep_d.format == "unquantized"
    assert prep_d.scale is None
    assert prep_d.group_size == 0
    if m > 0:
        assert torch.equal(ids_d, ids)
        assert torch.equal(wts_d, wts)
        assert torch.equal(prep_d.data, x.contiguous())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_prepare_for_edge_cases_static_scale_strided_and_overflow() -> None:
    """Verify static scale, 1-D/3-D inputs, FP32 router weights, strided-K, E=2048, and overflow."""
    device = torch.device("cuda")
    torch.manual_seed(1901)

    # 1. 2-D ConvRotInt8Tensor with static act_per_tensor_scale on 1-D [H] and 3-D [B, T, H] inputs.
    w_router = torch.randn(32, 256, device=device, dtype=torch.float32) * 0.1
    static_scale = torch.tensor(0.08, device=device, dtype=torch.float32)
    w_2d_static = ConvRotInt8Tensor.from_hp(
        torch.randn(64, 256, device=device, dtype=torch.bfloat16) * 0.05,
        group_size=64,
        act_per_tensor_scale=static_scale,
    )
    for shape in ((256,), (2, 3, 256), (72, 256)):
        x_t = torch.randn(*shape, device=device, dtype=torch.bfloat16)
        ids_t, wts_t, prep_t = moe_router(x_t, w_router, top_k=4, prepare_for=w_2d_static)
        ref_ids_t, ref_wts_t = moe_router_reference(x_t, w_router, top_k=4)
        exp_prep_t = prepare_input(x_t, w_2d_static)
        assert torch.equal(ids_t, ref_ids_t)
        torch.testing.assert_close(wts_t, ref_wts_t, atol=2e-4, rtol=2e-4)
        assert prep_t.input_scale_source is static_scale
        assert torch.equal(prep_t.data, exp_prep_t.data)
        assert prep_t.scale is not None
        assert exp_prep_t.scale is not None
        torch.testing.assert_close(prep_t.scale, exp_prep_t.scale, atol=0.0, rtol=0.0)

    # 2. Strided-K (stride(1) == 2) across SIMT (M=1), TC (M=4), and BLAS (M=72).
    w_bf16 = torch.randn(32, 128, device=device, dtype=torch.bfloat16) * 0.1
    q_3d = ConvRotInt8Tensor.from_hp(
        torch.randn(4, 32, 128, device=device, dtype=torch.bfloat16) * 0.05, group_size=64
    )
    for m in (1, 4, 72):
        x_strided = torch.randn(m, 260, device=device, dtype=torch.bfloat16)[:, 1:257:2]
        assert x_strided.stride(1) == 2
        ids_s, wts_s, prep_s = moe_router(x_strided, w_bf16, top_k=4, prepare_for=q_3d)
        exp_prep_s = prepare_input(x_strided, q_3d)
        ref_ids_s, ref_wts_s = moe_router_reference(x_strided, w_bf16, top_k=4)
        assert torch.equal(ids_s, ref_ids_s)
        torch.testing.assert_close(wts_s, ref_wts_s, atol=2e-4, rtol=2e-4)
        assert torch.equal(prep_s.data, exp_prep_s.data)
        assert prep_s.scale is not None
        assert exp_prep_s.scale is not None
        torch.testing.assert_close(prep_s.scale, exp_prep_s.scale, atol=0.0, rtol=0.0)

    # 3. E=2048 (Stage-2 num_warps=8, prep_block_size=2048) on BLAS (M=72) & E=2500 overflow.
    for e_cnt, m_cnt in ((2048, 72), (2500, 4)):
        x_lg, w_lg = _make_well_conditioned_inputs(
            m_cnt,
            e_cnt,
            256,
            input_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            seed=1950 + e_cnt,
            device=device,
        )
        q_lg = ConvRotInt8Tensor.from_hp(
            torch.randn(2, 32, 256, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
        )
        ids_lg, wts_lg, prep_lg = moe_router(x_lg, w_lg, top_k=8, prepare_for=q_lg)
        exp_prep_lg = prepare_input(x_lg, q_lg)
        ref_ids_lg, ref_wts_lg = moe_router_reference(x_lg, w_lg, top_k=8)
        assert torch.equal(ids_lg, ref_ids_lg)
        torch.testing.assert_close(wts_lg, ref_wts_lg, atol=2e-4, rtol=2e-4)
        assert torch.equal(prep_lg.data, exp_prep_lg.data)
        assert prep_lg.scale is not None
        assert exp_prep_lg.scale is not None
        torch.testing.assert_close(prep_lg.scale, exp_prep_lg.scale, atol=0.0, rtol=0.0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_prepare_for_preserves_fp32_range() -> None:
    """Verify near-FLT_MAX BF16/FP32 activations stay finite across SIMT, TC, and Stage-2 prep."""
    device = torch.device("cuda")
    torch.manual_seed(1960)
    for hi_dtype in (torch.bfloat16, torch.float32):
        w_zero = torch.zeros(32, 256, device=device, dtype=hi_dtype)
        for gs in (16, 64, 256):
            q_hi = ConvRotInt8Tensor.from_hp(
                torch.randn(2, 16, 256, device=device, dtype=hi_dtype) * 0.05, group_size=gs
            )
            for m_hi in (1, 4, 72):
                x_hi = torch.full((m_hi, 256), 1e38, device=device, dtype=hi_dtype)
                ids_hi, wts_hi, prep_hi = moe_router(x_hi, w_zero, top_k=4, prepare_for=q_hi)
                ref_ids_hi, ref_wts_hi, ref_prep_hi = moe_router_reference(
                    x_hi, w_zero, top_k=4, prepare_for=q_hi
                )
                assert torch.equal(ids_hi, ref_ids_hi)
                torch.testing.assert_close(wts_hi, ref_wts_hi, atol=1e-5, rtol=1e-5)
                assert prep_hi.scale is not None
                assert ref_prep_hi.scale is not None
                assert bool(torch.isfinite(prep_hi.scale).all())
                assert torch.equal(prep_hi.data, ref_prep_hi.data)
                torch.testing.assert_close(prep_hi.scale, ref_prep_hi.scale, atol=0.0, rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_prepare_for_wide_hidden_fallback() -> None:
    """Verify hidden_size > 8192 uses the split_rotate_quantize fallback cleanly."""
    device = torch.device("cuda")
    torch.manual_seed(1975)
    static_scale = torch.tensor(0.08, device=device, dtype=torch.float32)
    w_wide = torch.randn(32, 9216, device=device, dtype=torch.bfloat16) * 0.05
    q_wide_dyn = ConvRotInt8Tensor.from_hp(
        torch.randn(2, 32, 9216, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    q_wide_stat = ConvRotInt8Tensor.from_hp(
        torch.randn(32, 9216, device=device, dtype=torch.bfloat16) * 0.05,
        group_size=256,
        act_per_tensor_scale=static_scale,
    )
    for m_wide, q_wide in ((4, q_wide_dyn), (72, q_wide_stat)):
        x_wide = torch.randn(m_wide, 9216, device=device, dtype=torch.bfloat16)
        ids_w, wts_w, prep_w = moe_router(x_wide, w_wide, top_k=4, prepare_for=q_wide)
        exp_prep_w = prepare_input(x_wide, q_wide)
        ref_ids_w, ref_wts_w = moe_router_reference(x_wide, w_wide, top_k=4)
        assert torch.equal(ids_w, ref_ids_w)
        torch.testing.assert_close(wts_w, ref_wts_w, atol=2e-4, rtol=2e-4)
        assert torch.equal(prep_w.data, exp_prep_w.data)
        assert prep_w.scale is not None
        assert exp_prep_w.scale is not None
        torch.testing.assert_close(prep_w.scale, exp_prep_w.scale, atol=0.0, rtol=0.0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_prepare_for_composes_with_moe_ffn_and_linear() -> None:
    """Verify moe_router(..., prepare_for=) feeds ConvRotInt8/Trellis moe_ffn & linear directly."""
    device = torch.device("cuda")
    torch.manual_seed(2001)
    m, num_experts, hidden_size, inter_size, top_k = 4, 8, 256, 256, 2
    x = torch.randn(m, hidden_size, device=device, dtype=torch.bfloat16)
    w_router = torch.randn(num_experts, hidden_size, device=device, dtype=torch.bfloat16) * 0.1
    sw = torch.randn(1, hidden_size, device=device, dtype=torch.bfloat16) * 0.1
    hp_gu = (
        torch.randn(
            num_experts + 1, inter_size * 2, hidden_size, device=device, dtype=torch.bfloat16
        )
        * 0.05
    )
    hp_dn = (
        torch.randn(num_experts + 1, hidden_size, inter_size, device=device, dtype=torch.bfloat16)
        * 0.05
    )

    def _make_synthetic_trellis_3d(out_features: int, in_features: int) -> ConvRotTrellisTensor:
        return make_trellis_3d(
            num_experts + 1,
            out_features,
            in_features,
            block_size=256,
            group_size=256,
            dtype=torch.bfloat16,
            device=device,
            block_scale_range=(1, 120),
            seed=2001 + out_features,
        )

    for gu_q, dn_q in (
        (
            ConvRotInt8Tensor.from_hp(hp_gu, group_size=256),
            ConvRotInt8Tensor.from_hp(hp_dn, group_size=256),
        ),
        (
            _make_synthetic_trellis_3d(inter_size * 2, hidden_size),
            _make_synthetic_trellis_3d(hidden_size, inter_size),
        ),
    ):
        ids_fused, wts_fused, prep_fused = moe_router(
            x, w_router, top_k=top_k, shared_gate_weight=sw, prepare_for=gu_q
        )
        out_fused = moe_ffn(prep_fused, gu_q, dn_q, ids_fused, wts_fused)

        ids_sep, wts_sep = moe_router(x, w_router, top_k=top_k, shared_gate_weight=sw)
        prep_sep = prepare_input(x, gu_q)
        out_sep = moe_ffn(prep_sep, gu_q, dn_q, ids_sep, wts_sep)
        assert torch.equal(out_fused, out_sep)

    # 2-D sibling projection via linear(prepared_x, w_2d).
    w_2d = ConvRotInt8Tensor.from_hp(
        torch.randn(128, hidden_size, device=device, dtype=torch.bfloat16) * 0.05, group_size=256
    )
    _, _, prep_2d = moe_router(x, w_router, top_k=top_k, prepare_for=w_2d)
    assert torch.equal(linear(prep_2d, w_2d), linear(prepare_input(x, w_2d), w_2d))

    # 3-D unquantized prepare_for owns an independent snapshot for out=x safety in moe_ffn.
    _, _, prep_unquantized_3d = moe_router(x, w_router, top_k=top_k, prepare_for=hp_gu)
    assert prep_unquantized_3d.format == "unquantized"
    assert prep_unquantized_3d.scale is None
    assert prep_unquantized_3d.data.is_contiguous()
    assert prep_unquantized_3d.data.data_ptr() != x.data_ptr()
    assert torch.equal(prep_unquantized_3d.data, x)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_gpu_prepare_for_compile_and_pdl_graph_replay() -> None:
    """Verify dynamic fullgraph compile and rms_norm -> moe_router(prepare_for=) graph replay."""
    device = torch.device("cuda")
    num_experts, hidden_size, top_k = 64, 2048, 4
    _, w = _make_well_conditioned_inputs(
        1,
        num_experts,
        hidden_size,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=2101,
        device=device,
    )
    g = torch.Generator(device="cpu").manual_seed(2102)
    sw = (torch.randn(1, hidden_size, generator=g) * (hidden_size**-0.5)).to(
        device=device, dtype=torch.bfloat16
    )
    norm_w = (torch.randn(hidden_size, generator=g) * 0.2 + 1.0).to(
        device=device, dtype=torch.bfloat16
    )
    q_gu = ConvRotInt8Tensor.from_hp(
        (torch.randn(2, 32, hidden_size, generator=g) * 0.05).to(
            device=device, dtype=torch.bfloat16
        ),
        group_size=256,
    )

    def compiled_fn(
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids, wts, prep = moe_router(x, w, top_k=top_k, shared_gate_weight=sw, prepare_for=q_gu)
        assert prep.scale is not None
        return ids, wts, prep.data, prep.scale

    compiled = torch.compile(compiled_fn, fullgraph=True, dynamic=True)
    for m in (1, 4, 6, 16, 64, 128):
        xm, _ = _make_well_conditioned_inputs(
            m,
            num_experts,
            hidden_size,
            input_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            seed=2110 + m,
            device=device,
        )
        ids_c, wts_c, q_c, sc_c = compiled(xm)
        ref_ids_c, ref_wts_c = moe_router_reference(xm, w, top_k=top_k, shared_gate_weight=sw)
        exp_prep_c = prepare_input(xm, q_gu)
        assert torch.equal(ids_c, ref_ids_c)
        torch.testing.assert_close(wts_c, ref_wts_c, atol=2e-4, rtol=2e-4)
        assert torch.equal(q_c, exp_prep_c.data)
        assert exp_prep_c.scale is not None
        torch.testing.assert_close(sc_c, exp_prep_c.scale, atol=0.0, rtol=0.0)

    # CUDA/HIP Graph replay: rms_norm -> moe_router(..., prepare_for=q_gu) across M=1 and M=6.
    for m in (1, 6):
        x_buf = torch.randn(m, hidden_size, device=device, dtype=torch.bfloat16)

        def chain(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, PreparedActivation]:
            normed = rms_norm(inp, norm_w, eps=1e-6)
            return moe_router(normed, w, top_k=top_k, shared_gate_weight=sw, prepare_for=q_gu)

        _ = chain(x_buf)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ids_g, wts_g, prep_g = chain(x_buf)
        torch.cuda.synchronize()

        for step in range(6):
            x_step, _ = _make_well_conditioned_inputs(
                m,
                num_experts,
                hidden_size,
                input_dtype=torch.bfloat16,
                weight_dtype=torch.bfloat16,
                seed=2200 + step * 13 + m,
                device=device,
            )
            x_buf.copy_(x_step)
            graph.replay()
            torch.cuda.synchronize()
            normed_ref = rms_norm(x_step, norm_w, eps=1e-6)
            ref_ids_g, ref_wts_g = moe_router_reference(
                normed_ref, w, top_k=top_k, shared_gate_weight=sw
            )
            exp_prep_g = prepare_input(normed_ref, q_gu)
            assert torch.equal(ids_g, ref_ids_g)
            torch.testing.assert_close(wts_g, ref_wts_g, atol=2e-4, rtol=2e-4)
            assert torch.equal(prep_g.data, exp_prep_g.data)
            assert prep_g.scale is not None
            assert exp_prep_g.scale is not None
            torch.testing.assert_close(prep_g.scale, exp_prep_g.scale, atol=0.0, rtol=0.0)


def test_select_moe_router_plan_fused_simt_policy() -> None:
    """Verify pure-CPU single-launch fused SIMT planning across NVIDIA and AMD targets."""
    qwen4_m1 = MoERouterInputs(
        rows=1, num_experts=256, hidden_size=2048, top_k=8, num_shared_experts=1, num_shared_gates=1
    )
    qwen4_m4 = MoERouterInputs(
        rows=4, num_experts=256, hidden_size=2048, top_k=8, num_shared_experts=1, num_shared_gates=1
    )
    qwen4_m8 = MoERouterInputs(
        rows=8, num_experts=256, hidden_size=2048, top_k=8, num_shared_experts=1, num_shared_gates=1
    )
    dsv3_m2 = MoERouterInputs(rows=2, num_experts=256, hidden_size=7168, top_k=8)
    e1024_m1 = MoERouterInputs(rows=1, num_experts=1024, hidden_size=2048, top_k=32)
    large_e_m1 = MoERouterInputs(rows=1, num_experts=2048, hidden_size=2048, top_k=64)
    large_e_m4 = MoERouterInputs(rows=4, num_experts=2048, hidden_size=256, top_k=64)

    for arch in ("sm80", "sm86", "sm89", "sm120", "sm121"):
        tgt = AcceleratorTarget("cuda", arch)
        for inp in (qwen4_m1, e1024_m1):
            plan = select_moe_router_plan(tgt, inp)
            assert plan.splitk is not None
            assert (
                plan.splitk.mode,
                plan.splitk.block_m,
                plan.splitk.num_warps,
                plan.fuse_topk,
            ) == (
                "simt",
                1,
                4,
                True,
            )

        # E=2048 requires 8-warp Stage-2 top-k (> 4-warp SIMT), so keep it 2-stage.
        p_big = select_moe_router_plan(tgt, large_e_m1)
        assert p_big.splitk is not None
        assert p_big.topk is not None
        assert (p_big.fuse_topk, p_big.splitk.num_warps, p_big.topk.num_warps) == (False, 4, 8)

        p4 = select_moe_router_plan(tgt, qwen4_m4)
        assert p4.splitk is not None
        assert p4.fuse_topk is False

    for arch in ("gfx1200", "gfx1201"):
        tgt = AcceleratorTarget("hip", arch)
        # M=1 (E<=1024) and L2-resident small batches (M=4, 2.11M elems <= 3.2M) stay 1-launch SIMT.
        for inp in (qwen4_m1, qwen4_m4, e1024_m1):
            plan = select_moe_router_plan(tgt, inp)
            assert plan.splitk is not None
            assert (
                plan.splitk.mode,
                plan.splitk.block_m,
                plan.splitk.num_warps,
                plan.fuse_topk,
            ) == (
                "simt",
                1,
                4,
                True,
            )

        # Larger footprint (M=8 Qwen4, M=2 DSv3) or E=2048 M=4 switches to 2-stage TC.
        for inp in (qwen4_m8, dsv3_m2, large_e_m4):
            plan = select_moe_router_plan(tgt, inp)
            assert plan.splitk is not None
            assert (plan.splitk.mode, plan.fuse_topk) == ("tc", False)

        # E=2048 M=1 needs 8-warp top-k (> 4-warp SIMT), so keep it 2-stage (4w SIMT + 8w Stage 2).
        p_big = select_moe_router_plan(tgt, large_e_m1)
        assert p_big.splitk is not None
        assert p_big.topk is not None
        assert (p_big.fuse_topk, p_big.splitk.num_warps, p_big.topk.num_warps) == (False, 4, 8)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
@pytest.mark.parametrize("m", [1, 4], ids=["m1", "m4"])
def test_gpu_fused_simt_graph_workspace_replays(m: int) -> None:
    """Verify GraphWorkspace-pooled 1-launch fused SIMT across 20 replays and multi-row decode."""
    device = torch.device("cuda")
    hidden_size, num_experts, top_k = 2048, 256, 8
    x_buf, w = _make_well_conditioned_inputs(
        m,
        num_experts,
        hidden_size,
        input_dtype=torch.bfloat16,
        weight_dtype=torch.bfloat16,
        seed=2300 + m,
        device=device,
    )
    g = torch.Generator(device="cpu").manual_seed(2310 + m)
    sw = (torch.randn(1, hidden_size, generator=g) * (hidden_size**-0.5)).to(
        device=device, dtype=torch.bfloat16
    )
    corr = (torch.randn(num_experts, generator=g) * 0.1).to(device=device, dtype=torch.float32)
    hp_gu = (torch.randn(4, 32, hidden_size, generator=g) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    q_gu = ConvRotInt8Tensor.from_hp(hp_gu, group_size=64)

    _ = moe_router(
        x_buf,
        w,
        top_k=top_k,
        scoring="sigmoid",
        correction_bias=corr,
        shared_gate_weight=sw,
        prepare_for=q_gu,
    )
    torch.cuda.synchronize()

    workspace = GraphWorkspace(device)
    graph = torch.cuda.CUDAGraph()
    with workspace, torch.cuda.graph(graph), capture_triton_launches() as launched:
        ids_out, wts_out, prep_out = moe_router(
            x_buf,
            w,
            top_k=top_k,
            scoring="sigmoid",
            correction_bias=corr,
            shared_gate_weight=sw,
            prepare_for=q_gu,
        )
    torch.cuda.synchronize()

    if m == 1 or torch.version.hip is not None:
        assert launched == ["moe_router_splitk_simt_kernel"]
    else:
        assert len(launched) == 2

    for step in range(20):
        x_step, _ = _make_well_conditioned_inputs(
            m,
            num_experts,
            hidden_size,
            input_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            seed=2400 + step * 7 + m,
            device=device,
        )
        x_buf.copy_(x_step)
        graph.replay()
        torch.cuda.synchronize()
        ref_ids, ref_wts = moe_router_reference(
            x_step, w, top_k=top_k, scoring="sigmoid", correction_bias=corr, shared_gate_weight=sw
        )
        exp_prep = prepare_input(x_step, q_gu)
        assert torch.equal(ids_out, ref_ids)
        torch.testing.assert_close(wts_out, ref_wts, atol=2e-4, rtol=2e-4)
        assert torch.equal(prep_out.data, exp_prep.data)
        assert prep_out.scale is not None
        assert exp_prep.scale is not None
        torch.testing.assert_close(prep_out.scale, exp_prep.scale, atol=0.0, rtol=0.0)
