"""Contract tests for quantized-weight in-place updates."""

from __future__ import annotations

from _accelerators import run_without_triton


def test_updates_register_opcheck_and_trace_under_faketensor_without_triton() -> None:
    script = """
    import sys

    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    from piper_kernels.weights.convrot.int8 import ConvRotInt8Tensor

    rows = 8
    group_size = 16
    weight = ConvRotInt8Tensor.from_hp(
        torch.randn(rows, 64, dtype=torch.bfloat16),
        group_size=group_size,
    )

    update_tensor = torch.ones(rows, 64, dtype=torch.bfloat16)
    mat1 = torch.ones(rows, 2, dtype=torch.bfloat16)
    mat2 = torch.ones(2, 64, dtype=torch.bfloat16)

    # Trigger lazy registration of the update custom ops through public weight methods.
    weight.add_(update_tensor, alpha=0.25)
    weight.addmm_(mat1, mat2, alpha=0.25)
    assert "triton" not in sys.modules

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

    assert any(node.target is add_op for node in add_graph.graph.nodes)
    assert any(node.target is addmm_op for node in addmm_graph.graph.nodes)
    """
    run_without_triton(script)
