"""Contract tests for quantized-weight in-place updates."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor


def test_updates_register_and_trace_under_faketensor() -> None:
    rows = 8
    group_size = 16
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(rows, 64, dtype=torch.bfloat16),
        group_size=group_size,
    )

    with FakeTensorMode() as fake_mode:
        fake_weight = fake_mode.from_tensor(weight).to("cuda")
        fake_update = torch.empty((rows, 64), device="cuda", dtype=torch.bfloat16)
        fake_mat1 = torch.empty((rows, 2), device="cuda", dtype=torch.bfloat16)
        fake_mat2 = torch.empty((2, 64), device="cuda", dtype=torch.bfloat16)
        add_graph = make_fx(lambda u: fake_weight.add_(u, beta=0.5, alpha=0.25, rounding_seed=7))(
            fake_update
        )
        addmm_graph = make_fx(
            lambda a, b: fake_weight.addmm_(a, b, beta=0.5, alpha=0.25, rounding_seed=7)
        )(fake_mat1, fake_mat2)

    add_op = torch.ops.piper_kernels.convrot_int8_add_.default
    addmm_op = torch.ops.piper_kernels.convrot_int8_addmm_.default
    assert any(node.target is add_op for node in add_graph.graph.nodes)
    assert any(node.target is addmm_op for node in addmm_graph.graph.nodes)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm GPU")
def test_updates_pass_opcheck() -> None:
    rows = 8
    group_size = 16
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(rows, 64, dtype=torch.bfloat16, device="cuda"),
        group_size=group_size,
    )
    update_tensor = torch.ones(rows, 64, dtype=torch.bfloat16, device="cuda")
    mat1 = torch.ones(rows, 2, dtype=torch.bfloat16, device="cuda")
    mat2 = torch.ones(2, 64, dtype=torch.bfloat16, device="cuda")

    weight.add_(update_tensor, alpha=0.25)
    weight.addmm_(mat1, mat2, alpha=0.25)

    add_op = torch.ops.piper_kernels.convrot_int8_add_.default
    addmm_op = torch.ops.piper_kernels.convrot_int8_addmm_.default
    opcheck_cases = (
        (add_op, (weight.qdata, weight.scale, update_tensor, 16, 0.25, 123), {"beta": 0.5}),
        (addmm_op, (weight.qdata, weight.scale, mat1, mat2, 16, 0.5, 0.25, 123), {}),
    )
    for op, args, kwargs in opcheck_cases:
        result = torch.library.opcheck(
            op,
            args,
            kwargs=kwargs,
            test_utils=("test_faketensor", "test_aot_dispatch_dynamic"),
        )
        assert set(result.values()) == {"SUCCESS"}
