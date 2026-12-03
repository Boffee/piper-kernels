"""Contract, offline ISA/spill, single-GPU, and 2-GPU tests for PR 2 collective ops.

Covers ``reduce_scatter``, ``all_gather``, ``broadcast``, and ``all_to_all`` (equal
and static unequal splits), plus mixed-collective CUDA/HIP Graph capture across all 6
collective operators sharing one ``CollectiveMailbox``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

import pytest
import torch
from _accelerators import mock_cuda_target
from torch._subclasses.fake_tensor import FakeTensorMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels.collectives import (
    CollectiveMailbox,
    CollectiveTransport,
    all_gather,
    all_reduce,
    all_to_all,
    barrier,
    broadcast,
    collective_mailbox_specs,
    reduce_scatter,
)
from piper_kernels.collectives import _triton as collective_triton
from piper_kernels.collectives._reference import (
    all_gather_reference,
    all_reduce_reference,
    all_to_all_reference,
    broadcast_reference,
    reduce_scatter_reference,
)
from piper_kernels.ops import (
    MoEWeights,
    linear_prepared,
    linear_projections,
    prepare_input,
    rms_norm,
)
from piper_kernels.weights import ConvRotInt8Tensor

from ._helpers import (
    HIP_ONLY,
    REQUIRES_GPU,
    REQUIRES_MULTI_GPU,
    SUPPORTED_GPUS,
    assert_compiled_zero_spills_and_isa,
    chunked_collective_ast_source,
    create_same_device_mailboxes,
    multi_gpu_mailboxes,
    run_parallel,
    tolerance,
)


def _fake_mailbox(world_size: int = 2, rank: int = 0) -> CollectiveMailbox:
    specs = collective_mailbox_specs(world_size, transport="host_mapped")
    dev = torch.device("cuda", 0)
    return CollectiveMailbox(
        rank=rank,
        device=dev,
        data_ptrs=torch.empty(world_size, dtype=torch.int64, device=dev),
        flag_ptrs=torch.empty(world_size, dtype=torch.int64, device=dev),
        state=torch.empty(specs.state_shape, dtype=torch.int64, device=dev),
        specs=specs,
        allow_unvalidated=True,
    )


def _sample_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if dtype is torch.bool:
        return (torch.randint(0, 2, shape, generator=gen, dtype=torch.int8) != 0).to(device)
    if dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        low = 0 if dtype is torch.uint8 else -64
        high = 127 if dtype is torch.uint8 else 64
        return torch.randint(low, high, shape, generator=gen, dtype=dtype).to(device)
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    return torch.randn(shape, generator=gen, dtype=dtype).to(device)


# ---------------------------------------------------------------------------
# Portable reference & boundary validation tests (FakeTensor / CPU)
# ---------------------------------------------------------------------------


def test_reference_oracles_basic_and_errors() -> None:
    torch.manual_seed(7)
    xs = [torch.randn((4, 6), dtype=torch.bfloat16) for _ in range(2)]
    rs0 = reduce_scatter_reference(xs, dim=0)
    assert len(rs0) == 2
    assert tuple(rs0[0].shape) == (2, 6)
    torch.testing.assert_close(torch.cat(rs0, dim=0), all_reduce_reference(xs))

    rs_neg = reduce_scatter_reference(xs, dim=-1)
    assert tuple(rs_neg[0].shape) == (4, 3)
    torch.testing.assert_close(torch.cat(rs_neg, dim=-1), all_reduce_reference(xs))

    ag = all_gather_reference(xs, dim=-1)
    assert tuple(ag.shape) == (4, 12)
    assert torch.equal(ag, torch.cat(xs, dim=-1))

    bc = broadcast_reference(xs, src=1)
    assert torch.equal(bc, xs[1])
    assert bc.data_ptr() != xs[1].data_ptr()

    a2a_eq = all_to_all_reference(xs)
    assert torch.equal(a2a_eq[0], torch.cat([xs[0][:2], xs[1][:2]], dim=0))
    assert torch.equal(a2a_eq[1], torch.cat([xs[0][2:], xs[1][2:]], dim=0))

    uneq_xs = [
        torch.arange(6, dtype=torch.int32).reshape(3, 2),
        torch.arange(10, 20, dtype=torch.int32).reshape(5, 2),
    ]
    a2a_uneq = all_to_all_reference(uneq_xs, input_split_sizes=[[1, 2], [4, 1]])
    assert tuple(a2a_uneq[0].shape) == (5, 2)
    assert tuple(a2a_uneq[1].shape) == (3, 2)
    assert torch.equal(a2a_uneq[0], torch.cat([uneq_xs[0][:1], uneq_xs[1][:4]], dim=0))
    assert torch.equal(a2a_uneq[1], torch.cat([uneq_xs[0][1:], uneq_xs[1][4:]], dim=0))

    with pytest.raises(ValueError, match="divisible"):
        reduce_scatter_reference([torch.randn(3), torch.randn(3)], dim=0)
    with pytest.raises(ValueError, match="src must be"):
        broadcast_reference(xs, src=2)
    with pytest.raises(ValueError, match="split sum"):
        all_to_all_reference(uneq_xs, input_split_sizes=[[1, 1], [4, 1]])


def test_pr2_ops_validation_with_fake_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = torch.device("cuda", 0)
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        mb = _fake_mailbox(world_size=2, rank=0)
        x = torch.empty((4, 8), dtype=torch.bfloat16, device=dev)

        # reduce_scatter validation
        with pytest.raises(ValueError, match="divisible"):
            reduce_scatter(torch.empty((3, 8), dtype=torch.bfloat16, device=dev), mb)
        with pytest.raises(ValueError, match="out of range"):
            reduce_scatter(x, mb, dim=2)
        with pytest.raises(ValueError, match="dtype"):
            reduce_scatter(torch.empty((4, 8), dtype=torch.int32, device=dev), mb)
        with pytest.raises(ValueError, match="out must have shape"):
            reduce_scatter(x, mb, out=torch.empty((4, 8), dtype=torch.bfloat16, device=dev))
        with pytest.raises(RuntimeError, match="does not support autograd"):
            reduce_scatter(
                torch.empty((4, 8), dtype=torch.bfloat16, device=dev, requires_grad=True), mb
            )
        rs_empty = reduce_scatter(torch.empty((0, 8), dtype=torch.bfloat16, device=dev), mb)
        assert tuple(rs_empty.shape) == (0, 8)

        # all_gather validation
        with pytest.raises(ValueError, match="at least 1 dimension"):
            all_gather(torch.empty((), dtype=torch.bfloat16, device=dev), mb)
        with pytest.raises(ValueError, match="not supported for byte-copy"):
            all_gather(torch.empty((4, 8), dtype=torch.complex64, device=dev), mb)
        with pytest.raises(ValueError, match="out must have shape"):
            all_gather(x, mb, dim=-1, out=torch.empty((8, 8), dtype=torch.bfloat16, device=dev))
        ag_empty = all_gather(torch.empty((0, 8), dtype=torch.int8, device=dev), mb, dim=0)
        assert tuple(ag_empty.shape) == (0, 8)

        # broadcast validation
        with pytest.raises(ValueError, match="src must be"):
            broadcast(x, mb, src=2)
        with pytest.raises(TypeError, match="src must be an integer"):
            broadcast(x, mb, src=True)
        with pytest.raises(ValueError, match="not supported for byte-copy"):
            broadcast(torch.empty((4,), dtype=torch.complex128, device=dev), mb)
        bc_empty = broadcast(torch.empty((0, 8), dtype=torch.int64, device=dev), mb, src=1)
        assert tuple(bc_empty.shape) == (0, 8)

        # all_to_all validation
        with pytest.raises(ValueError, match="at least 1 dimension"):
            all_to_all(torch.empty((), dtype=torch.bfloat16, device=dev), mb)
        with pytest.raises(ValueError, match="divisible by world_size"):
            all_to_all(torch.empty((3, 8), dtype=torch.bfloat16, device=dev), mb)
        with pytest.raises(ValueError, match="input_split_sizes must have length 2"):
            all_to_all(x, mb, input_split_sizes=[4], output_split_sizes=[2, 2])
        with pytest.raises(ValueError, match=r"sum\(input_split_sizes\)"):
            all_to_all(x, mb, input_split_sizes=[1, 1], output_split_sizes=[1, 1])
        with pytest.raises(ValueError, match="self split mismatch"):
            all_to_all(x, mb, input_split_sizes=[1, 3], output_split_sizes=[2, 2])
        with pytest.raises(ValueError, match="out must have shape"):
            all_to_all(
                x,
                mb,
                input_split_sizes=[1, 3],
                output_split_sizes=[1, 5],
                out=torch.empty((4, 8), dtype=torch.bfloat16, device=dev),
            )
        a2a_empty = all_to_all(torch.empty((0, 8), dtype=torch.bfloat16, device=dev), mb)
        assert tuple(a2a_empty.shape) == (0, 8)


# ---------------------------------------------------------------------------
# Offline Triton compilation, zero-spill, 128-bit vector, & zero-RMW tests
# ---------------------------------------------------------------------------

_OFFLINE_TARGETS = [
    *[GPUTarget("cuda", arch, 32) for arch in (75, 80, 120)],
    pytest.param(GPUTarget("hip", "gfx942", 64), marks=HIP_ONLY),
    pytest.param(GPUTarget("hip", "gfx1201", 32), marks=HIP_ONLY),
]


@pytest.mark.parametrize(
    ("op_kind", "transport", "world_size", "rank", "poll_n", "ptr_sig", "is_vec16", "extra"),
    [
        pytest.param(
            "reduce_scatter",
            "p2p_push",
            4,
            3,
            4,
            "*bf16",
            True,
            {"block_elems": 1024, "vec_elems": 8, "is_outer_1": True},
            id="rs-p2p-w4-r3-o1-bf16",
        ),
        pytest.param(
            "reduce_scatter",
            "host_mapped",
            4,
            2,
            4,
            "*fp32",
            True,
            {"block_elems": 512, "vec_elems": 4, "is_outer_1": False},
            id="rs-host-w4-r2-o0-fp32",
        ),
        pytest.param(
            "reduce_scatter",
            "host_mapped",
            8,
            7,
            8,
            "*fp16",
            False,
            {"block_elems": 1024, "vec_elems": 8, "is_outer_1": True},
            id="rs-host-w8-r7-o1-unaligned",
        ),
        pytest.param(
            "all_gather",
            "p2p_push",
            4,
            3,
            4,
            "*i32",
            True,
            {"is_outer_1": True, "skip_self_copy": False},
            id="ag-p2p-w4-r3-o1",
        ),
        pytest.param(
            "all_gather",
            "host_mapped",
            4,
            1,
            4,
            "*i32",
            True,
            {"is_outer_1": False, "skip_self_copy": False},
            id="ag-host-w4-r1-o0",
        ),
        pytest.param(
            "all_gather",
            "p2p_push",
            2,
            1,
            1,
            "*u8",
            False,
            {"is_outer_1": True, "skip_self_copy": True},
            id="ag-p2p-w2-r1-unaligned-inplace",
        ),
        pytest.param(
            "all_gather",
            "host_mapped",
            2,
            1,
            1,
            "*u8",
            False,
            {"is_outer_1": False, "skip_self_copy": False},
            id="ag-host-w2-r1-o0-unaligned",
        ),
        pytest.param(
            "broadcast",
            "p2p_push",
            4,
            0,
            4,
            "*i32",
            True,
            {"src_rank": 0, "is_inplace": True},
            id="bc-p2p-w4-src-inplace",
        ),
        pytest.param(
            "broadcast",
            "host_mapped",
            4,
            2,
            4,
            "*i32",
            True,
            {"src_rank": 0, "is_inplace": False},
            id="bc-host-w4-recv",
        ),
        pytest.param(
            "broadcast",
            "host_mapped",
            2,
            0,
            1,
            "*u8",
            False,
            {"src_rank": 1, "is_inplace": False},
            id="bc-host-w2-unaligned",
        ),
    ],
)
@pytest.mark.parametrize("target", _OFFLINE_TARGETS, ids=lambda t: f"{t.backend}-{t.arch}")
def test_chunked_collective_kernel_compiles_zero_spills(
    target: GPUTarget,
    op_kind: str,
    transport: CollectiveTransport,
    world_size: int,
    rank: int,
    poll_n: int,
    ptr_sig: str,
    is_vec16: bool,
    extra: dict[str, object],
) -> None:
    overrides = dict(extra)
    block_elems = int(overrides.pop("block_elems", 512))  # type: ignore[arg-type]
    vec_elems = int(overrides.pop("vec_elems", 4 if is_vec16 else 1))  # type: ignore[arg-type]
    source = chunked_collective_ast_source(
        op_kind=op_kind,
        ptr_sig=ptr_sig,
        transport=transport,
        world_size=world_size,
        rank=rank,
        poll_n=poll_n,
        block_elems=block_elems,
        vec_elems=vec_elems,
        is_vec16=is_vec16,
        **overrides,
    )
    assert_compiled_zero_spills_and_isa(source, target, num_warps=4, expect_vec16=is_vec16)


@pytest.mark.parametrize(
    ("transport", "world_size", "rank", "poll_n", "is_unequal", "is_vec16"),
    [
        pytest.param("p2p_push", 4, 3, 4, False, True, id="p2p-w4-r3-equal"),
        pytest.param("p2p_push", 4, 3, 4, True, True, id="p2p-w4-r3-unequal"),
        pytest.param("host_mapped", 8, 7, 8, True, True, id="host-w8-r7-unequal"),
        pytest.param("host_mapped", 2, 1, 1, True, False, id="host-w2-r1-unequal-unaligned"),
    ],
)
@pytest.mark.parametrize("target", _OFFLINE_TARGETS, ids=lambda t: f"{t.backend}-{t.arch}")
def test_all_to_all_kernel_compiles_zero_spills(
    target: GPUTarget,
    transport: CollectiveTransport,
    world_size: int,
    rank: int,
    poll_n: int,
    is_unequal: bool,
    is_vec16: bool,
) -> None:
    ptr_sig = "*i32" if is_vec16 else "*u8"
    sig = {
        "in_ptr": ptr_sig,
        "out_ptr": ptr_sig,
        "data_ptrs_ptr": "*i64",
        "flag_ptrs_ptr": "*i64",
        "state_ptr": "*i64",
        **{f"s{i}": "i32" for i in range(8)},
        **{f"r{i}": "i32" for i in range(8)},
        "slot_units": "i32",
        "eff_slot_units": "i32",
        "local_num_chunks": "i32",
        "num_blocks": "i32",
        "timeout_ns": "i64",
        "rank": "constexpr",
        "world_size": "constexpr",
        "poll_n": "constexpr",
        "num_slots": "constexpr",
        "flag_row_stride": "constexpr",
        "block_elems": "constexpr",
        "vec_elems": "constexpr",
        "is_p2p_push": "constexpr",
        "is_vec16": "constexpr",
        "is_unequal": "constexpr",
        "is_inplace": "constexpr",
        "single_block": "constexpr",
    }
    constexprs: dict[str, object] = {
        "rank": rank,
        "world_size": world_size,
        "poll_n": poll_n,
        "num_slots": 2,
        "flag_row_stride": 16,
        "block_elems": 512,
        "vec_elems": 4 if is_vec16 else 1,
        "is_p2p_push": transport == "p2p_push",
        "is_vec16": is_vec16,
        "is_unequal": is_unequal,
        "is_inplace": False,
        "single_block": False,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(5)}
    source = ASTSource(collective_triton.all_to_all_kernel, sig, constexprs=constexprs, attrs=attrs)
    assert_compiled_zero_spills_and_isa(source, target, num_warps=4, expect_vec16=is_vec16)


@pytest.mark.parametrize(
    ("transport", "world_size", "rank", "poll_n", "block_k", "num_warps", "is_vec16", "dtype_sig"),
    [
        pytest.param("p2p_push", 2, 0, 1, 4096, 8, True, "*bf16", id="p2p-w2-k4096-bf16"),
        pytest.param("host_mapped", 4, 3, 4, 8192, 16, True, "*bf16", id="host-w4-k8192-bf16"),
        pytest.param("p2p_push", 2, 1, 1, 2048, 8, False, "*fp16", id="p2p-w2-k2048-unaligned"),
    ],
)
@pytest.mark.parametrize("target", _OFFLINE_TARGETS, ids=lambda t: f"{t.backend}-{t.arch}")
def test_all_reduce_fused_rows_kernel_compiles_zero_spills(
    target: GPUTarget,
    transport: CollectiveTransport,
    world_size: int,
    rank: int,
    poll_n: int,
    block_k: int,
    num_warps: int,
    is_vec16: bool,
    dtype_sig: str,
) -> None:
    sig = {
        "x_ptr": dtype_sig,
        "res_ptr": dtype_sig,
        "w_ptr": dtype_sig,
        "gate_ptr": dtype_sig,
        "out_ptr": dtype_sig,
        "data_ptrs_ptr": "*i64",
        "flag_ptrs_ptr": "*i64",
        "state_ptr": "*i64",
        "rows": "i32",
        "row_units": "i32",
        "slot_units": "i32",
        "row_slot_units": "i32",
        "sr_row": "i64",
        "sw": "i64",
        "sg_row": "i64",
        "eps": "fp32",
        "weight_offset": "fp32",
        "timeout_ns": "i64",
    }
    constexprs: dict[str, object] = {
        "rank": rank,
        "world_size": world_size,
        "poll_n": poll_n,
        "num_slots": 2,
        "flag_row_stride": 16,
        "block_k": block_k,
        "vec_elems": 8,
        "is_p2p_push": transport == "p2p_push",
        "is_vec16": is_vec16,
        "has_residual": True,
        "has_rms_norm": True,
        "has_norm_weight": True,
        "has_norm_weight_offset": True,
        "w_is_unit_stride": True,
        "has_norm_gate": True,
        "gate_is_sigmoid": False,
        "store_out": True,
        "single_block": False,
    }
    attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 4, 5, 6, 7)}
    source = ASTSource(
        collective_triton.all_reduce_fused_rows_kernel, sig, constexprs=constexprs, attrs=attrs
    )
    assert_compiled_zero_spills_and_isa(source, target, num_warps=num_warps, expect_vec16=is_vec16)


# ---------------------------------------------------------------------------
# Live single-GPU concurrent-stream tests (parity, edge cases, timeout)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_reduce_scatter_same_device_matches_reference(
    transport: CollectiveTransport,
    world_size: int,
    dtype: torch.dtype,
) -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    # Small slot_bytes (2 KiB) exercises both single-chunk and multi-chunk streaming.
    mailboxes, _db, _fb, states = create_same_device_mailboxes(
        device, world_size, transport=transport, slot_bytes=2048, num_slots=2, max_blocks=2
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(world_size)]
    rtol, atol = tolerance(dtype)

    cases = [
        ((world_size, 576), 0, False),  # dim=0, outer=1
        ((1, world_size * 384), -1, False),  # dim=-1, outer=1 (decode)
        ((4, world_size * 256), -1, False),  # dim=-1, outer=4 (strided batched)
        ((world_size * 4, 384), 0, True),  # dim=0, multi-chunk, in-place rank shard
    ]
    for idx, (shape, dim, inplace_shard) in enumerate(cases):
        inputs = [
            _sample_tensor(shape, dtype, device, 1000 + idx * 31 + r) for r in range(world_size)
        ]
        expected = reduce_scatter_reference(inputs, dim=dim)
        outs: list[torch.Tensor | None] = [None] * world_size

        def _run(
            r: int,
            *,
            _inputs: list[torch.Tensor] = inputs,
            _outs: list[torch.Tensor | None] = outs,
            _dim: int = dim,
            _inplace: bool = inplace_shard,
        ) -> None:
            with (
                torch.cuda.device(device),
                torch.cuda.stream(streams[r]),
                torch.no_grad(),
            ):
                if _inplace:
                    shard_rows = _inputs[r].shape[0] // world_size
                    out_arg = _inputs[r][r * shard_rows : (r + 1) * shard_rows]
                else:
                    out_arg = None
                _outs[r] = reduce_scatter(_inputs[r], mailboxes[r], dim=_dim, out=out_arg)
            streams[r].synchronize()

        run_parallel(_run, world_size)
        for r in range(world_size):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            torch.testing.assert_close(out_r, expected[r], rtol=rtol, atol=atol)
        assert all(int(s[0].item()) == int(states[0][0].item()) for s in states)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_reduce_scatter_canonical_rank_order_exact_for_three_ranks(
    transport: CollectiveTransport,
) -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, _states = create_same_device_mailboxes(
        device, 3, transport=transport, slot_bytes=2048, num_slots=2, max_blocks=2
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(3)]
    for shape, dim in [((3, 64), 0), ((4, 3 * 128), -1)]:
        inputs = [
            torch.full(shape, 16777216.0, dtype=torch.float32, device=device),
            torch.full(shape, -16777216.0, dtype=torch.float32, device=device),
            torch.full(shape, 1.0, dtype=torch.float32, device=device),
        ]
        expected = reduce_scatter_reference(inputs, dim=dim)
        outs: list[torch.Tensor | None] = [None, None, None]

        def _run(
            r: int,
            *,
            _inputs: list[torch.Tensor] = inputs,
            _outs: list[torch.Tensor | None] = outs,
            _dim: int = dim,
        ) -> None:
            with (
                torch.cuda.device(device),
                torch.cuda.stream(streams[r]),
                torch.inference_mode(),
            ):
                _outs[r] = reduce_scatter(_inputs[r], mailboxes[r], dim=_dim)
            streams[r].synchronize()

        run_parallel(_run, 3)
        for r in range(3):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            assert torch.equal(out_r, expected[r])


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_all_gather_same_device_matches_reference(
    transport: CollectiveTransport,
    world_size: int,
) -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, states = create_same_device_mailboxes(
        device, world_size, transport=transport, slot_bytes=2048, num_slots=2, max_blocks=2
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(world_size)]

    cases = [
        ((1, 576), torch.bfloat16, 0, False),
        ((1, 576), torch.float32, -1, False),
        ((4, 192), torch.int8, -1, False),  # outer > 1, 1-byte dtype
        ((3, 31), torch.bool, 0, False),  # unaligned byte size, bool
        ((2, 512), torch.int64, 0, True),  # multi-chunk, in-place self-shard (skip_self_copy)
        ((2, 128), torch.float8_e4m3fn, -1, False),  # fp8 outer > 1
    ]
    for idx, (shape, dtype, dim, inplace_self) in enumerate(cases):
        if inplace_self:
            out_shape = (shape[0] * world_size, *shape[1:])
            out_bufs = [
                torch.empty(out_shape, dtype=dtype, device=device) for _ in range(world_size)
            ]
            inputs = []
            for r in range(world_size):
                shard = _sample_tensor(shape, dtype, device, 2000 + idx * 31 + r)
                out_bufs[r][r * shape[0] : (r + 1) * shape[0]].copy_(shard)
                inputs.append(out_bufs[r][r * shape[0] : (r + 1) * shape[0]])
        else:
            out_bufs = [None] * world_size
            inputs = [
                _sample_tensor(shape, dtype, device, 2000 + idx * 31 + r) for r in range(world_size)
            ]
        expected = all_gather_reference(inputs, dim=dim)
        outs: list[torch.Tensor | None] = [None] * world_size

        def _run(
            r: int,
            *,
            _inputs: list[torch.Tensor] = inputs,
            _out_bufs: list[torch.Tensor | None] = out_bufs,
            _outs: list[torch.Tensor | None] = outs,
            _dim: int = dim,
        ) -> None:
            with (
                torch.cuda.device(device),
                torch.cuda.stream(streams[r]),
                torch.inference_mode(),
            ):
                _outs[r] = all_gather(_inputs[r], mailboxes[r], dim=_dim, out=_out_bufs[r])
            streams[r].synchronize()

        run_parallel(_run, world_size)
        for r in range(world_size):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            if inplace_self:
                assert out_bufs[r] is not None
                assert out_r.data_ptr() == out_bufs[r].data_ptr()
            assert torch.equal(out_r.view(torch.uint8), expected.view(torch.uint8))
        assert all(int(s[0].item()) == int(states[0][0].item()) for s in states)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_broadcast_same_device_matches_reference(
    transport: CollectiveTransport,
    world_size: int,
) -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, states = create_same_device_mailboxes(
        device, world_size, transport=transport, slot_bytes=2048, num_slots=2, max_blocks=2
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(world_size)]

    cases = [
        ((), torch.int64, 0, False),  # 0-D scalar token ID
        ((1, 577), torch.bfloat16, world_size - 1, True),  # unaligned in-place from non-zero src
        ((2, 2048), torch.float32, 1, False),  # multi-chunk out-of-place
        ((13,), torch.bool, 0, True),  # small bool in-place
    ]
    for idx, (shape, dtype, src_rank, inplace) in enumerate(cases):
        inputs = [
            _sample_tensor(shape, dtype, device, 3000 + idx * 31 + r) for r in range(world_size)
        ]
        expected = broadcast_reference(inputs, src=src_rank)
        outs: list[torch.Tensor | None] = [None] * world_size

        def _run(
            r: int,
            *,
            _inputs: list[torch.Tensor] = inputs,
            _outs: list[torch.Tensor | None] = outs,
            _src: int = src_rank,
            _inplace: bool = inplace,
        ) -> None:
            with (
                torch.cuda.device(device),
                torch.cuda.stream(streams[r]),
                torch.inference_mode(),
            ):
                out_arg = _inputs[r] if _inplace else None
                _outs[r] = broadcast(_inputs[r], mailboxes[r], src=_src, out=out_arg)
            streams[r].synchronize()

        run_parallel(_run, world_size)
        for r in range(world_size):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            if inplace:
                assert out_r.data_ptr() == inputs[r].data_ptr()
            assert torch.equal(out_r, expected)
        assert all(int(s[0].item()) == int(states[0][0].item()) for s in states)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_all_to_all_equal_and_unequal_matches_reference(
    transport: CollectiveTransport,
    world_size: int,
) -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, states = create_same_device_mailboxes(
        device, world_size, transport=transport, slot_bytes=1024, num_slots=2, max_blocks=4
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(world_size)]

    # 1. Equal splits (out-of-place and in-place, aligned and unaligned, multi-chunk).
    eq_cases = [
        ((world_size * 2, 128), torch.bfloat16, False),
        ((world_size * 4, 256), torch.float32, True),  # multi-chunk in-place
        ((world_size * 3, 5), torch.int8, False),  # unaligned 5-byte rows
    ]
    for idx, (shape, dtype, inplace) in enumerate(eq_cases):
        inputs = [
            _sample_tensor(shape, dtype, device, 4000 + idx * 31 + r) for r in range(world_size)
        ]
        expected = all_to_all_reference(inputs)
        outs: list[torch.Tensor | None] = [None] * world_size

        def _run_eq(
            r: int,
            *,
            _inputs: list[torch.Tensor] = inputs,
            _outs: list[torch.Tensor | None] = outs,
            _inplace: bool = inplace,
        ) -> None:
            with (
                torch.cuda.device(device),
                torch.cuda.stream(streams[r]),
                torch.inference_mode(),
            ):
                out_arg = _inputs[r] if _inplace else None
                _outs[r] = all_to_all(_inputs[r], mailboxes[r], out=out_arg)
            streams[r].synchronize()

        run_parallel(_run_eq, world_size)
        for r in range(world_size):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            if inplace:
                assert out_r.data_ptr() == inputs[r].data_ptr()
            assert torch.equal(out_r, expected[r])
        assert all(int(s[0].item()) == int(states[0][0].item()) for s in states)

    # 2. Asymmetric multi-chunk unequal splits (including zero-row senders/receivers).
    # Rank 0 sends a large multi-chunk payload to rank (W-1), while middle ranks send/recv
    # zero or tiny slices, testing chunk-0 global_num_chunks agreement across multi-CTA grids.
    split_matrix: list[list[int]] = []
    for src in range(world_size):
        row = [0] * world_size
        if src == 0:
            row[world_size - 1] = 15  # 15 * 256 bytes = 3840 bytes (multi-chunk)
            row[0] = 2
        elif src == world_size - 1:
            row[0] = 3
            row[world_size - 1] = 1
        elif src == 1:
            row[src] = 0  # completely empty sender when world_size >= 3!
        else:
            row[0] = 1
            row[src] = 1
        split_matrix.append(row)

    out_split_matrix = [
        [split_matrix[src][dst] for src in range(world_size)] for dst in range(world_size)
    ]

    for dtype, cols in [(torch.bfloat16, 128), (torch.int64, 3)]:  # aligned 256B and unaligned 24B
        uneq_inputs = [
            _sample_tensor((sum(split_matrix[r]), cols), dtype, device, 5000 + r)
            for r in range(world_size)
        ]
        expected_uneq = all_to_all_reference(uneq_inputs, input_split_sizes=split_matrix)
        outs_uneq: list[torch.Tensor | None] = [None] * world_size

        def _run_uneq(
            r: int,
            *,
            _inputs: list[torch.Tensor] = uneq_inputs,
            _outs: list[torch.Tensor | None] = outs_uneq,
        ) -> None:
            with (
                torch.cuda.device(device),
                torch.cuda.stream(streams[r]),
                torch.inference_mode(),
            ):
                _outs[r] = all_to_all(
                    _inputs[r],
                    mailboxes[r],
                    input_split_sizes=split_matrix[r],
                    output_split_sizes=out_split_matrix[r],
                )
            streams[r].synchronize()

        run_parallel(_run_uneq, world_size)
        for r in range(world_size):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs_uneq[r]
            assert out_r is not None
            assert torch.equal(out_r, expected_uneq[r])
        assert all(int(s[0].item()) == int(states[0][0].item()) for s in states)


def _misaligned_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous copy shifted by one element so ``data_ptr() % 16 != 0``."""
    backing = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device)
    view = backing[1 : 1 + tensor.numel()].view(tensor.shape)
    view.copy_(tensor)
    assert view.data_ptr() % 16 != 0
    return view


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_byte_copy_collectives_mixed_rank_alignment_multi_cta(
    transport: CollectiveTransport,
) -> None:
    """Mixed aligned (``*i32``) and unaligned (``*u8``) ranks must share 2048B CTA ownership."""
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    # slot_bytes=16384 and max_blocks=4 force multi-CTA grids (num_blocks=4) on >= 8 KiB payloads.
    mailboxes, _db, _fb, states = create_same_device_mailboxes(
        device, 2, transport=transport, slot_bytes=16384, num_slots=2, max_blocks=4
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]

    def _run_pair(fn: Callable[[int], torch.Tensor], expected: list[torch.Tensor]) -> None:
        outs: list[torch.Tensor | None] = [None, None]

        def _worker(r: int) -> None:
            with torch.cuda.device(device), torch.cuda.stream(streams[r]), torch.inference_mode():
                outs[r] = fn(r)
            streams[r].synchronize()

        run_parallel(_worker, 2)
        for r in range(2):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            assert torch.equal(out_r, expected[r])

    # 1. all_gather outer=1 and outer>1: rank 0 aligned (is_vec16=True), rank 1 misaligned (False).
    #    40 KiB/rank (> 2 * slot_bytes) exercises both multi-CTA tiles and ring-slot wraparound.
    for shape, dim, seed in [((1, 20480), 0, 8100), ((4, 5120), -1, 8110)]:
        ag_inputs = [
            _sample_tensor(shape, torch.bfloat16, device, seed),
            _misaligned_view(_sample_tensor(shape, torch.bfloat16, device, seed + 1)),
        ]
        exp_ag = all_gather_reference(ag_inputs, dim=dim)
        _run_pair(
            lambda r, xs=ag_inputs, d=dim: all_gather(xs[r], mailboxes[r], dim=d), [exp_ag] * 2
        )

    # 2. broadcast both directions: aligned->misaligned and misaligned->aligned (40 KiB, 4 CTAs).
    for src_rank in (0, 1):
        bc_inputs = [
            _sample_tensor((20480,), torch.bfloat16, device, 8200 + src_rank * 2),
            _misaligned_view(_sample_tensor((20480,), torch.bfloat16, device, 8201 + src_rank * 2)),
        ]
        exp_bc = broadcast_reference(bc_inputs, src=src_rank)
        _run_pair(
            lambda r, xs=bc_inputs, s=src_rank: broadcast(xs[r], mailboxes[r], src=s),
            [exp_bc] * 2,
        )

    # 3. all_to_all equal splits: rank 0 aligned (40 KiB/peer), rank 1 misaligned.
    eq_inputs = [
        _sample_tensor((2, 20480), torch.bfloat16, device, 8300),
        _misaligned_view(_sample_tensor((2, 20480), torch.bfloat16, device, 8301)),
    ]
    _run_pair(lambda r: all_to_all(eq_inputs[r], mailboxes[r]), all_to_all_reference(eq_inputs))

    # 4. all_to_all unequal with aligned pointers where rank 0 has all 16B-aligned splits
    #    (is_vec16=True) while rank 1 has an 8B self-split (is_vec16=False) and 40 KiB exchange.
    uneq_splits = [[2, 5120], [5120, 1]]
    uneq_inputs = [
        _sample_tensor((sum(uneq_splits[r]), 1), torch.int64, device, 8400 + r) for r in range(2)
    ]
    _run_pair(
        lambda r: all_to_all(
            uneq_inputs[r],
            mailboxes[r],
            input_split_sizes=uneq_splits[r],
            output_split_sizes=uneq_splits[r],
        ),
        all_to_all_reference(uneq_inputs, input_split_sizes=uneq_splits),
    )

    # 5. all_to_all unequal with an empty non-4B-storage-offset slice on rank 0 (storage_offset=2).
    empty_in_splits = [[0, 0], [1024, 0]]
    empty_out_splits = [[0, 1024], [0, 0]]
    empty_inputs = [
        torch.empty((4, 1), dtype=torch.bfloat16, device=device)[1:1],
        _sample_tensor((1024, 1), torch.bfloat16, device, 8500),
    ]
    _run_pair(
        lambda r: all_to_all(
            empty_inputs[r],
            mailboxes[r],
            input_split_sizes=empty_in_splits[r],
            output_split_sizes=empty_out_splits[r],
        ),
        all_to_all_reference(empty_inputs, input_split_sizes=empty_in_splits),
    )
    assert int(states[0][0].item()) == int(states[1][0].item())


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_byte_copy_collectives_singleton_non_unit_stride(
    transport: CollectiveTransport,
) -> None:
    """Contiguous singleton views with stride > 1 must work without copying caller-owned out."""
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    mailboxes, _db, _fb, states = create_same_device_mailboxes(
        device, 2, transport=transport, slot_bytes=4096, num_slots=2, max_blocks=2
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]

    def _run_pair(fn: Callable[[int], torch.Tensor]) -> list[torch.Tensor]:
        outs: list[torch.Tensor | None] = [None, None]

        def _worker(r: int) -> None:
            with torch.cuda.device(device), torch.cuda.stream(streams[r]), torch.no_grad():
                outs[r] = fn(r)
            streams[r].synchronize()

        run_parallel(_worker, 2)
        results: list[torch.Tensor] = []
        for r in range(2):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            results.append(out_r)
        return results

    # 1-element slice with stride 2 (still reports is_contiguous() == True).
    src_backings = [
        torch.tensor([11.5, -1.0], device=device),
        torch.tensor([23.25, -2.0], device=device),
    ]
    singletons = [b[::2] for b in src_backings]
    assert all(s.is_contiguous() and s.stride() == (2,) for s in singletons)

    # 1. all_gather with singleton non-unit-stride inputs.
    ag_outs = _run_pair(lambda r: all_gather(singletons[r], mailboxes[r], dim=0))
    exp_ag = all_gather_reference(singletons, dim=0)
    for out_r in ag_outs:
        assert torch.equal(out_r, exp_ag)

    # 2. broadcast with singleton input and caller-owned singleton non-unit-stride out (must alias).
    bc_backings = [torch.tensor([99.0, 77.0], device=device) for _ in range(2)]
    bc_out_views = [b[::2] for b in bc_backings]
    bc_outs = _run_pair(
        lambda r: broadcast(singletons[r], mailboxes[r], src=1, out=bc_out_views[r])
    )
    exp_bc = broadcast_reference(singletons, src=1)
    for r in range(2):
        assert bc_outs[r].data_ptr() == bc_out_views[r].data_ptr()
        assert torch.equal(bc_outs[r], exp_bc)
        assert float(bc_backings[r][0].item()) == float(exp_bc[0].item())
        assert float(bc_backings[r][1].item()) == 77.0

    # 3. all_to_all unequal with singleton non-unit-stride input and caller-owned singleton out.
    in_splits = [[0, 1], [1, 0]]
    out_splits = [[0, 1], [1, 0]]
    a2a_backings = [torch.tensor([-5.0, 88.0], device=device) for _ in range(2)]
    a2a_out_views = [b[::2] for b in a2a_backings]
    a2a_outs = _run_pair(
        lambda r: all_to_all(
            singletons[r],
            mailboxes[r],
            input_split_sizes=in_splits[r],
            output_split_sizes=out_splits[r],
            out=a2a_out_views[r],
        )
    )
    exp_a2a = all_to_all_reference(singletons, input_split_sizes=in_splits)
    for r in range(2):
        assert a2a_outs[r].data_ptr() == a2a_out_views[r].data_ptr()
        assert torch.equal(a2a_outs[r], exp_a2a[r])
        assert float(a2a_backings[r][1].item()) == 88.0
    assert int(states[0][0].item()) == int(states[1][0].item())


@pytest.mark.gpu
@REQUIRES_GPU
def test_pr2_ops_aliasing_version_and_timeout_guards() -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    mailboxes, _db, flag_bufs, states = create_same_device_mailboxes(
        device, 2, transport="p2p_push", slot_bytes=4096, max_blocks=2, timeout_ns=0
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]

    # Aliasing rejections fail before mutating storage.
    buf = torch.arange(16, dtype=torch.float32, device=device).reshape(4, 4)
    buf_orig = buf.clone()
    with pytest.raises(ValueError, match="own rank shard"):
        reduce_scatter(buf, mailboxes[0], out=buf[2:4])  # rank 0 passing rank 1's shard
    with pytest.raises(ValueError, match="own rank shard"):
        all_gather(buf[2:4], mailboxes[0], out=buf)  # rank 0 aliasing rank 1's shard
    with pytest.raises(ValueError, match="disjoint from tensor"):
        broadcast(buf[:2], mailboxes[0], out=buf[1:3])
    with pytest.raises(ValueError, match="disjoint from tensor when input and output splits"):
        all_to_all(
            buf, mailboxes[0], input_split_sizes=[2, 2], output_split_sizes=[2, 1], out=buf[:3]
        )
    assert torch.equal(buf, buf_orig)

    # Autograd version-counter increment prevents silent backward corruption on out=.
    w = torch.randn((2, 8), dtype=torch.float32, device=device, requires_grad=True)
    out_t = torch.randn((2, 8), dtype=torch.float32, device=device)
    loss = (w * out_t).sum()
    ver0 = out_t._version
    rs_in = [torch.randn((4, 8), dtype=torch.float32, device=device) for _ in range(2)]

    def _run_rs(r: int) -> None:
        with torch.cuda.device(device), torch.cuda.stream(streams[r]):
            reduce_scatter(
                rs_in[r], mailboxes[r], out=out_t if r == 0 else None, timeout_ns=2_000_000_000
            )
        streams[r].synchronize()

    run_parallel(_run_rs, 2)
    assert out_t._version > ver0
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()

    # Timeout poison-latch across all 4 new ops leaves caller-owned out untouched.
    for fn in (
        lambda out: reduce_scatter(
            torch.ones((4, 8), dtype=torch.float32, device=device), mailboxes[0], out=out
        ),
        lambda out: all_gather(
            torch.ones((1, 8), dtype=torch.float32, device=device), mailboxes[0], out=out
        ),
        lambda out: broadcast(
            torch.ones((2, 8), dtype=torch.float32, device=device), mailboxes[0], src=1, out=out
        ),
        lambda out: all_to_all(
            torch.ones((2, 8), dtype=torch.float32, device=device), mailboxes[0], out=out
        ),
    ):
        for fb in flag_bufs:
            fb.zero_()
        states[0].zero_()
        sentinel = torch.full((2, 8), 5.5, dtype=torch.float32, device=device)
        out_probe = sentinel.clone()
        with torch.inference_mode():
            fn(out_probe)
        torch.cuda.synchronize(device)
        assert int(mailboxes[0].status.item()) == 1
        assert torch.equal(out_probe, sentinel)


# ---------------------------------------------------------------------------
# Live 2-physical-GPU mixed-collective parity + multi-replay CUDA/HIP Graph
# ---------------------------------------------------------------------------


def _assert_mixed_outputs(
    mailboxes: list[CollectiveMailbox],
    cpu_inputs: tuple[
        list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]
    ],
    gpu_outputs: tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
    ],
    a2a_in_splits: list[list[int]],
) -> None:
    bc_cpu, ar_cpu, rs_cpu, a2a_cpu = cpu_inputs
    bc_out, ar_out, rs_out, ag_out, a2a_out = gpu_outputs
    exp_bc = broadcast_reference(bc_cpu, src=1)
    exp_ar = all_reduce_reference(ar_cpu)
    exp_rs = reduce_scatter_reference(rs_cpu, dim=0)
    exp_ag = all_gather_reference(exp_rs, dim=0)
    exp_a2a = all_to_all_reference(a2a_cpu, input_split_sizes=a2a_in_splits)
    for r in range(2):
        assert int(mailboxes[r].status.item()) == 0
        assert torch.equal(bc_out[r].cpu(), exp_bc)
        torch.testing.assert_close(ar_out[r].cpu(), exp_ar, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(rs_out[r].cpu(), exp_rs[r], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(ag_out[r].cpu(), exp_ag, rtol=1e-2, atol=1e-2)
        assert torch.equal(a2a_out[r].cpu(), exp_a2a[r])


@pytest.mark.gpu
@REQUIRES_MULTI_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_mixed_collectives_two_physical_gpus_and_graph_replay(
    transport: CollectiveTransport,
) -> None:
    devs = [torch.device("cuda", SUPPORTED_GPUS[0]), torch.device("cuda", SUPPORTED_GPUS[1])]
    # Use 64 KiB slots so the multi-chunk and single-chunk paths both run across real GPUs.
    with multi_gpu_mailboxes(devs, transport, slot_bytes=64 * 1024, num_slots=2) as mailboxes:
        streams = [torch.cuda.Stream(device=d) for d in devs]

        # Static graph buffers for all 6 collectives chained on one mailbox.
        bc_in = [_sample_tensor((1, 1024), torch.int32, d, 6000 + r) for r, d in enumerate(devs)]
        bc_out = [torch.empty_like(t) for t in bc_in]

        ar_in = [_sample_tensor((1, 2304), torch.bfloat16, d, 6100 + r) for r, d in enumerate(devs)]
        ar_out = [torch.empty_like(t) for t in ar_in]

        rs_in = [_sample_tensor((2, 2304), torch.bfloat16, d, 6200 + r) for r, d in enumerate(devs)]
        rs_out = [torch.empty((1, 2304), dtype=torch.bfloat16, device=d) for d in devs]

        ag_out = [torch.empty((2, 2304), dtype=torch.bfloat16, device=d) for d in devs]

        a2a_in_splits = [[1, 3], [2, 1]]
        a2a_out_splits = [[1, 2], [3, 1]]
        a2a_in = [
            _sample_tensor((sum(a2a_in_splits[r]), 512), torch.bfloat16, d, 6300 + r)
            for r, d in enumerate(devs)
        ]
        a2a_out = [
            torch.empty((sum(a2a_out_splits[r]), 512), dtype=torch.bfloat16, device=d)
            for r, d in enumerate(devs)
        ]

        def _chain(r: int) -> None:
            broadcast(bc_in[r], mailboxes[r], src=1, out=bc_out[r])
            all_reduce(ar_in[r], mailboxes[r], out=ar_out[r])
            reduce_scatter(rs_in[r], mailboxes[r], dim=0, out=rs_out[r])
            all_gather(rs_out[r], mailboxes[r], dim=0, out=ag_out[r])
            all_to_all(
                a2a_in[r],
                mailboxes[r],
                input_split_sizes=a2a_in_splits[r],
                output_split_sizes=a2a_out_splits[r],
                out=a2a_out[r],
            )
            barrier(mailboxes[r])

        # Eager warmup (compiles all 6 Triton kernels cleanly before graph capture).
        def _warmup(r: int) -> None:
            with torch.cuda.device(devs[r]), torch.cuda.stream(streams[r]), torch.inference_mode():
                _chain(r)
            streams[r].synchronize()

        run_parallel(_warmup, 2)

        graphs = [torch.cuda.CUDAGraph() for _ in range(2)]
        for r in range(2):
            with (
                torch.cuda.device(devs[r]),
                torch.cuda.graph(graphs[r], stream=streams[r]),
                torch.inference_mode(),
            ):
                _chain(r)

        start_bar = threading.Barrier(2)
        cpu = torch.device("cpu")
        for step in range(30):
            bc_cpu = [
                _sample_tensor((1, 1024), torch.int32, cpu, 7000 + step * 4 + r) for r in range(2)
            ]
            ar_cpu = [
                _sample_tensor((1, 2304), torch.bfloat16, cpu, 7100 + step * 4 + r)
                for r in range(2)
            ]
            rs_cpu = [
                _sample_tensor((2, 2304), torch.bfloat16, cpu, 7200 + step * 4 + r)
                for r in range(2)
            ]
            a2a_cpu = [
                _sample_tensor(
                    (sum(a2a_in_splits[r]), 512), torch.bfloat16, cpu, 7300 + step * 4 + r
                )
                for r in range(2)
            ]
            for r in range(2):
                bc_in[r].copy_(bc_cpu[r])
                ar_in[r].copy_(ar_cpu[r])
                rs_in[r].copy_(rs_cpu[r])
                a2a_in[r].copy_(a2a_cpu[r])
                torch.cuda.synchronize(devs[r])

            def _replay(r: int) -> None:
                start_bar.wait()
                with torch.cuda.device(devs[r]), torch.cuda.stream(streams[r]):
                    graphs[r].replay()
                streams[r].synchronize()

            run_parallel(_replay, 2, preload=False)

            if step in (0, 14, 29):
                _assert_mixed_outputs(
                    mailboxes,
                    (bc_cpu, ar_cpu, rs_cpu, a2a_cpu),
                    (bc_out, ar_out, rs_out, ag_out, a2a_out),
                    a2a_in_splits,
                )

        # Both GPUs must have identical final monotonic step count (1 warmup + 30 replays) * 6 ops.
        assert int(mailboxes[0].state[0].item()) == 31 * 6
        assert int(mailboxes[1].state[0].item()) == 31 * 6


def test_fused_all_reduce_and_prepare_validation_with_fake_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = torch.device("cuda", 0)
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        mb = _fake_mailbox(world_size=2, rank=0)
        x = torch.empty((2, 64), dtype=torch.bfloat16, device=dev)
        res = torch.empty_like(x)
        w = torch.empty((64,), dtype=torch.bfloat16, device=dev)
        proj = torch.empty((32, 64), dtype=torch.bfloat16, device=dev)

        # all_reduce fused residual / norm_* validation
        with pytest.raises(ValueError, match="ndim >= 1"):
            all_reduce(torch.empty((), dtype=torch.bfloat16, device=dev), mb, norm_eps=1e-5)
        with pytest.raises(ValueError, match="norm_weight_offset requires norm_weight"):
            all_reduce(x, mb, norm_weight_offset=1.0)
        with pytest.raises(ValueError, match="norm_eps must be non-negative"):
            all_reduce(x, mb, norm_eps=-1e-5)
        with pytest.raises(ValueError, match="norm_gate_type"):
            all_reduce(x, mb, norm_weight=w, norm_gate_type="gelu")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="must have shape"):
            all_reduce(x, mb, norm_weight=torch.empty((32,), dtype=torch.bfloat16, device=dev))
        with pytest.raises(ValueError, match="disjoint from residual"):
            all_reduce(x, mb, residual=res, norm_weight=w, out=res)
        ar_empty = all_reduce(
            torch.empty((0, 64), dtype=torch.bfloat16, device=dev),
            mb,
            residual=torch.empty((0, 64), dtype=torch.bfloat16, device=dev),
            norm_weight=w,
        )
        assert tuple(ar_empty.shape) == (0, 64)

        # prepare_input / linear_projections norm_out & mailbox validation
        with pytest.raises(ValueError, match="norm_out requires at least one norm_"):
            prepare_input(x, proj, norm_out=torch.empty_like(x))
        with pytest.raises(ValueError, match="collective_timeout_ns requires mailbox"):
            prepare_input(x, proj, collective_timeout_ns=1000)
        with pytest.raises(ValueError, match="collective_timeout_ns requires mailbox"):
            linear_projections(x, [proj], collective_timeout_ns=1000)
        with pytest.raises(ValueError, match="must be contiguous"):
            prepare_input(x.t(), torch.empty((32, 2), dtype=torch.bfloat16, device=dev), mailbox=mb)
        with pytest.raises(ValueError, match="disjoint from residual"):
            prepare_input(x, proj, residual=res, norm_weight=w, norm_out=res)
        prep_empty = prepare_input(
            torch.empty((0, 64), dtype=torch.bfloat16, device=dev),
            proj,
            residual=torch.empty((0, 64), dtype=torch.bfloat16, device=dev),
            norm_weight=w,
            norm_out=torch.empty((0, 64), dtype=torch.bfloat16, device=dev),
            mailbox=mb,
        )
        assert tuple(prep_empty.data.shape) == (0, 64)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
@pytest.mark.parametrize("world_size", [2, 3])
def test_fused_all_reduce_residual_rms_norm_same_device(
    transport: CollectiveTransport,
    world_size: int,
) -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    # max_blocks=2 exercises both fused 1-CTA/row (rows<=2) and prefill fallback (rows=4).
    mailboxes, _db, flag_bufs, states = create_same_device_mailboxes(
        device, world_size, transport=transport, slot_bytes=64 * 1024, num_slots=2, max_blocks=2
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(world_size)]

    # Each tuple specifies shape, dtype, residual/norm flags, offset, gate type, and aliasing.
    cases = [
        ((1, 2304), torch.bfloat16, True, True, 1.0, "silu", False, False),
        ((2, 5120), torch.bfloat16, True, True, 0.0, "sigmoid", False, False),
        ((1, 1024), torch.bfloat16, False, True, 0.0, None, False, False),
        ((1, 577), torch.float16, True, False, 0.0, "silu", True, False),
        ((2, 512), torch.float32, True, True, 0.0, None, False, True),
        ((4, 1024), torch.bfloat16, True, True, 0.5, "silu", False, False),  # rows > max_blocks
    ]
    for idx, (
        shape,
        dtype,
        with_res,
        with_norm,
        offset,
        gate_type,
        out_is_res,
        res_is_in,
    ) in enumerate(cases):
        rtol, atol = tolerance(dtype)
        inputs = [
            _sample_tensor(shape, dtype, device, 9000 + idx * 17 + r) for r in range(world_size)
        ]
        orig_inputs = [x.clone() for x in inputs]
        res_base = _sample_tensor(shape, dtype, device, 9100 + idx) if with_res else None
        residuals: list[torch.Tensor | None] = [
            (inputs[r] if res_is_in else (None if res_base is None else res_base.clone()))
            for r in range(world_size)
        ]
        res_versions_before = [None if res is None else res._version for res in residuals]
        nw = _sample_tensor((shape[-1],), dtype, device, 9200 + idx) if with_norm else None
        gate = (
            _sample_tensor(shape, dtype, device, 9300 + idx)
            if (with_norm and gate_type is not None)
            else None
        )
        outs: list[torch.Tensor | None] = [None] * world_size

        def _run(
            r: int,
            *,
            _xs: list[torch.Tensor] = inputs,
            _rs: list[torch.Tensor | None] = residuals,
            _outs: list[torch.Tensor | None] = outs,
            _nw: torch.Tensor | None = nw,
            _gate: torch.Tensor | None = gate,
            _with_norm: bool = with_norm,
            _offset: float = offset,
            _gate_type: str | None = gate_type,
            _out_is_res: bool = out_is_res,
        ) -> None:
            with torch.cuda.device(device), torch.cuda.stream(streams[r]), torch.no_grad():
                out_arg = _rs[r] if _out_is_res else None
                _outs[r] = all_reduce(
                    _xs[r],
                    mailboxes[r],
                    out=out_arg,
                    residual=_rs[r],
                    norm_weight=_nw,
                    norm_eps=1e-5 if _with_norm else None,
                    norm_weight_offset=_offset if (_with_norm and _nw is not None) else None,
                    norm_gate=_gate,
                    norm_gate_type="sigmoid" if _gate_type == "sigmoid" else "silu",
                )
            streams[r].synchronize()

        run_parallel(_run, world_size)
        ref_reduced = all_reduce_reference(orig_inputs)
        for r in range(world_size):
            assert int(mailboxes[r].status.item()) == 0
            out_r = outs[r]
            assert out_r is not None
            res_init = orig_inputs[r] if res_is_in else res_base
            exp_out = all_reduce_reference(
                orig_inputs,
                residual=res_init,
                norm_weight=nw,
                norm_eps=1e-5 if with_norm else None,
                norm_weight_offset=offset if (with_norm and nw is not None) else None,
                norm_gate=gate,
                norm_gate_type="sigmoid" if gate_type == "sigmoid" else "silu",
            )
            torch.testing.assert_close(out_r, exp_out, rtol=rtol, atol=atol)
            if with_res:
                res_r = residuals[r]
                assert res_r is not None
                assert res_init is not None
                before_v = res_versions_before[r]
                assert before_v is not None
                assert res_r._version > before_v
                exp_res = (res_init.float() + ref_reduced.float()).to(dtype)
                torch.testing.assert_close(res_r, exp_res, rtol=rtol, atol=atol)
                if out_is_res:
                    assert out_r.data_ptr() == res_r.data_ptr()

    # Timeout on fused path leaves residual and caller-owned out completely untouched.
    for fb in flag_bufs:
        fb.zero_()
    states[0].zero_()
    res_sentinel = torch.full((1, 256), 3.25, dtype=torch.bfloat16, device=device)
    out_sentinel = torch.full((1, 256), -7.5, dtype=torch.bfloat16, device=device)
    res_probe = res_sentinel.clone()
    out_probe = out_sentinel.clone()
    with torch.inference_mode():
        all_reduce(
            torch.ones((1, 256), dtype=torch.bfloat16, device=device),
            mailboxes[0],
            out=out_probe,
            residual=res_probe,
            norm_weight=torch.ones((256,), dtype=torch.bfloat16, device=device),
            timeout_ns=0,
        )
    torch.cuda.synchronize(device)
    assert int(mailboxes[0].status.item()) == 1
    assert torch.equal(res_probe, res_sentinel)
    assert torch.equal(out_probe, out_sentinel)


def _verify_prepare_mailbox_case(
    *,
    device: torch.device,
    mailboxes: list[CollectiveMailbox],
    streams: list[torch.cuda.Stream],
    rows: int,
    hidden: int,
    weight_obj: ConvRotInt8Tensor | MoEWeights,
    nw: torch.Tensor,
) -> None:
    xs = [_sample_tensor((rows, hidden), torch.bfloat16, device, 9600 + rows + r) for r in range(2)]
    res0 = _sample_tensor((rows, hidden), torch.bfloat16, device, 9610 + rows)
    res_ranks = [res0.clone() for _ in range(2)]
    norm_outs = [torch.empty_like(res0) for _ in range(2)]
    res_versions = [t._version for t in res_ranks]
    norm_versions = [t._version for t in norm_outs]
    preps: list[object] = [None, None]

    def _run_prep(r: int) -> None:
        with torch.cuda.device(device), torch.cuda.stream(streams[r]), torch.no_grad():
            preps[r] = prepare_input(
                xs[r],
                weight_obj,
                residual=res_ranks[r],
                norm_weight=nw,
                norm_eps=1e-5,
                norm_weight_offset=1.0,
                norm_out=norm_outs[r],
                mailbox=mailboxes[r],
            )
        streams[r].synchronize()

    run_parallel(_run_prep, 2)
    ref_reduced = all_reduce_reference(xs)
    ref_res_norm = res0.clone()
    ref_res_prep = res0.clone()
    with torch.inference_mode():
        ref_norm = rms_norm(ref_reduced, nw, eps=1e-5, weight_offset=1.0, residual=ref_res_norm)
        ref_prep = prepare_input(
            ref_reduced,
            weight_obj,
            residual=ref_res_prep,
            norm_weight=nw,
            norm_eps=1e-5,
            norm_weight_offset=1.0,
        )
    for r in range(2):
        assert int(mailboxes[r].status.item()) == 0
        assert res_ranks[r]._version > res_versions[r]
        assert norm_outs[r]._version > norm_versions[r]
        torch.testing.assert_close(res_ranks[r], ref_res_norm, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(norm_outs[r], ref_norm, rtol=1e-2, atol=1e-2)
        prep_r = preps[r]
        assert prep_r is not None
        if isinstance(weight_obj, ConvRotInt8Tensor):
            torch.testing.assert_close(
                linear_prepared(prep_r, weight_obj),  # type: ignore[arg-type]
                linear_prepared(ref_prep, weight_obj),
                rtol=2e-2,
                atol=2e-2,
            )
        else:
            torch.testing.assert_close(
                prep_r.scale,  # type: ignore[attr-defined]
                ref_prep.scale,
                rtol=1e-2,
                atol=1e-2,
            )


def _verify_linear_projections_mailbox_case(
    *,
    device: torch.device,
    mailboxes: list[CollectiveMailbox],
    streams: list[torch.cuda.Stream],
    hidden: int,
    specs: list[torch.Tensor],
    nw: torch.Tensor,
) -> None:
    xs = [
        _sample_tensor((1, hidden), torch.bfloat16, device, 9700 + len(specs) + r) for r in range(2)
    ]
    res0 = _sample_tensor((1, hidden), torch.bfloat16, device, 9710 + len(specs))
    res_ranks = [res0.clone() for _ in range(2)]
    outs_lp: list[tuple[torch.Tensor, ...] | None] = [None, None]

    def _run_lp(r: int) -> None:
        with torch.cuda.device(device), torch.cuda.stream(streams[r]), torch.no_grad():
            outs_lp[r] = linear_projections(
                xs[r],
                specs,
                residual=res_ranks[r],
                norm_weight=nw,
                norm_eps=1e-5,
                mailbox=mailboxes[r],
            )
        streams[r].synchronize()

    run_parallel(_run_lp, 2)
    ref_reduced = all_reduce_reference(xs)
    ref_res = res0.clone()
    with torch.inference_mode():
        ref_outs = linear_projections(
            ref_reduced, specs, residual=ref_res, norm_weight=nw, norm_eps=1e-5
        )
    for r in range(2):
        assert int(mailboxes[r].status.item()) == 0
        torch.testing.assert_close(res_ranks[r], ref_res, rtol=1e-2, atol=1e-2)
        out_r = outs_lp[r]
        assert out_r is not None
        assert len(out_r) == len(ref_outs)
        for got_t, exp_t in zip(out_r, ref_outs, strict=True):
            torch.testing.assert_close(got_t, exp_t, rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_prepare_input_and_linear_projections_with_mailbox_same_device(
    transport: CollectiveTransport,
) -> None:
    device = torch.device("cuda", SUPPORTED_GPUS[0])
    # max_blocks=2 tests both fused 1-CTA/row (rows=1..2) and prefill fallback (rows=4).
    mailboxes, _db, flag_bufs, states = create_same_device_mailboxes(
        device, 2, transport=transport, slot_bytes=64 * 1024, num_slots=2, max_blocks=2
    )
    streams = [torch.cuda.Stream(device=device) for _ in range(2)]

    hidden = 2304
    w1 = ConvRotInt8Tensor.from_hp(
        _sample_tensor((64, hidden), torch.bfloat16, device, 9500), group_size=256
    )
    w2 = ConvRotInt8Tensor.from_hp(
        _sample_tensor((48, hidden), torch.bfloat16, device, 9501), group_size=256
    )
    w_dense = _sample_tensor((32, hidden), torch.bfloat16, device, 9502)
    moe_w = MoEWeights.from_hp(
        _sample_tensor((2, 512, hidden), torch.bfloat16, device, 9503),
        _sample_tensor((2, hidden, 256), torch.bfloat16, device, 9504),
        weight_format="convrot_int8",
        group_size=256,
    )
    nw = _sample_tensor((hidden,), torch.bfloat16, device, 9505)

    for rows, weight_obj in [(2, w1), (2, moe_w), (4, w1)]:
        _verify_prepare_mailbox_case(
            device=device,
            mailboxes=mailboxes,
            streams=streams,
            rows=rows,
            hidden=hidden,
            weight_obj=weight_obj,
            nw=nw,
        )

    for specs in ([w1, w2], [w_dense, w1], []):
        _verify_linear_projections_mailbox_case(
            device=device,
            mailboxes=mailboxes,
            streams=streams,
            hidden=hidden,
            specs=specs,
            nw=nw,
        )

    # Timeout on fused ConvRot collective prepare_input leaves residual and norm_out untouched.
    for fb in flag_bufs:
        fb.zero_()
    states[0].zero_()
    res_sentinel = torch.full((1, hidden), 2.5, dtype=torch.bfloat16, device=device)
    norm_sentinel = torch.full((1, hidden), -4.5, dtype=torch.bfloat16, device=device)
    res_probe = res_sentinel.clone()
    norm_probe = norm_sentinel.clone()
    with torch.inference_mode():
        prepare_input(
            torch.ones((1, hidden), dtype=torch.bfloat16, device=device),
            w1,
            residual=res_probe,
            norm_weight=nw,
            norm_out=norm_probe,
            mailbox=mailboxes[0],
            collective_timeout_ns=0,
        )
    torch.cuda.synchronize(device)
    assert int(mailboxes[0].status.item()) == 1
    assert torch.equal(res_probe, res_sentinel)
    assert torch.equal(norm_probe, norm_sentinel)


def _assert_fused_chain_outputs(
    *,
    step_inputs: tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor], torch.Tensor],
    nw_cpu: torch.Tensor,
    weights_ref: tuple[ConvRotInt8Tensor, ConvRotInt8Tensor],
    mailboxes: list[CollectiveMailbox],
    outputs: dict[str, list[torch.Tensor]],
) -> None:
    ar_cpu, ar_res_cpu, prep_cpu, prep_res_cpu = step_inputs
    w1_ref, w2_ref = weights_ref
    exp_ar_norm = all_reduce_reference(
        ar_cpu, residual=ar_res_cpu, norm_weight=nw_cpu, norm_eps=1e-5
    )
    exp_router = all_reduce_reference(
        prep_cpu, residual=prep_res_cpu, norm_weight=nw_cpu, norm_eps=1e-5
    )
    ref_dev = w1_ref.device
    nw_dev = nw_cpu.to(ref_dev)
    with torch.inference_mode():
        prep_res_dev = prep_res_cpu.to(ref_dev).clone()
        exp_y1 = linear_prepared(
            prepare_input(
                all_reduce_reference(prep_cpu).to(ref_dev),
                w1_ref,
                residual=prep_res_dev,
                norm_weight=nw_dev,
                norm_eps=1e-5,
            ),
            w1_ref,
        ).cpu()
        exp_y2 = linear_prepared(
            prepare_input(
                all_reduce_reference([exp_ar_norm, exp_ar_norm]).to(ref_dev),
                w2_ref,
                residual=prep_res_dev.clone(),
                norm_weight=nw_dev,
                norm_eps=1e-5,
            ),
            w2_ref,
        ).cpu()
    for r in range(2):
        assert int(mailboxes[r].status.item()) == 0
        torch.testing.assert_close(outputs["ar"][r].cpu(), exp_ar_norm, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(outputs["router"][r].cpu(), exp_router, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(outputs["y1"][r].cpu(), exp_y1, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(outputs["y2"][r].cpu(), exp_y2, rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
@REQUIRES_MULTI_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_fused_all_reduce_and_prepare_two_physical_gpus_and_graph_replay(
    transport: CollectiveTransport,
) -> None:
    devs = [torch.device("cuda", SUPPORTED_GPUS[0]), torch.device("cuda", SUPPORTED_GPUS[1])]
    hidden, cpu = 2304, torch.device("cpu")
    with multi_gpu_mailboxes(devs, transport, slot_bytes=64 * 1024, num_slots=2) as mailboxes:
        streams = [torch.cuda.Stream(device=d) for d in devs]
        nw_cpu = _sample_tensor((hidden,), torch.bfloat16, cpu, 9800)
        nws = [nw_cpu.to(d) for d in devs]
        w1_hp = _sample_tensor((64, hidden), torch.bfloat16, cpu, 9801)
        w2_hp = _sample_tensor((48, hidden), torch.bfloat16, cpu, 9802)
        w1s = [ConvRotInt8Tensor.from_hp(w1_hp.to(d), group_size=256) for d in devs]
        w2s = [ConvRotInt8Tensor.from_hp(w2_hp.to(d), group_size=256) for d in devs]

        ar_in = [
            _sample_tensor((1, hidden), torch.bfloat16, d, 9810 + r) for r, d in enumerate(devs)
        ]
        ar_res = [_sample_tensor((1, hidden), torch.bfloat16, d, 9820) for d in devs]
        prep_in = [
            _sample_tensor((1, hidden), torch.bfloat16, d, 9830 + r) for r, d in enumerate(devs)
        ]
        prep_res = [_sample_tensor((1, hidden), torch.bfloat16, d, 9840) for d in devs]
        outputs = {
            "ar": [torch.empty_like(t) for t in ar_in],
            "router": [torch.empty_like(t) for t in prep_in],
            "y1": [torch.empty((1, 64), dtype=torch.bfloat16, device=d) for d in devs],
            "y2": [torch.empty((1, 48), dtype=torch.bfloat16, device=d) for d in devs],
        }

        def _chain(r: int) -> None:
            all_reduce(
                ar_in[r],
                mailboxes[r],
                out=outputs["ar"][r],
                residual=ar_res[r],
                norm_weight=nws[r],
                norm_eps=1e-5,
            )
            prep = prepare_input(
                prep_in[r],
                w1s[r],
                residual=prep_res[r],
                norm_weight=nws[r],
                norm_eps=1e-5,
                norm_out=outputs["router"][r],
                mailbox=mailboxes[r],
            )
            outputs["y1"][r].copy_(linear_prepared(prep, w1s[r]))
            _y1, y2 = linear_projections(
                outputs["ar"][r],
                [w1s[r], w2s[r]],
                residual=prep_res[r],
                norm_weight=nws[r],
                norm_eps=1e-5,
                mailbox=mailboxes[r],
            )
            outputs["y2"][r].copy_(y2)

        def _warmup(r: int) -> None:
            with torch.cuda.device(devs[r]), torch.cuda.stream(streams[r]), torch.inference_mode():
                _chain(r)
            streams[r].synchronize()

        run_parallel(_warmup, 2)
        graphs = [torch.cuda.CUDAGraph() for _ in range(2)]
        for r in range(2):
            with (
                torch.cuda.device(devs[r]),
                torch.cuda.graph(graphs[r], stream=streams[r]),
                torch.inference_mode(),
            ):
                _chain(r)

        start_bar = threading.Barrier(2)

        def _replay(r: int) -> None:
            start_bar.wait()
            with torch.cuda.device(devs[r]), torch.cuda.stream(streams[r]):
                graphs[r].replay()
            streams[r].synchronize()

        for step in range(20):
            step_inputs = (
                [
                    _sample_tensor((1, hidden), torch.bfloat16, cpu, 9900 + step * 4 + r)
                    for r in range(2)
                ],
                _sample_tensor((1, hidden), torch.bfloat16, cpu, 9910 + step),
                [
                    _sample_tensor((1, hidden), torch.bfloat16, cpu, 9920 + step * 4 + r)
                    for r in range(2)
                ],
                _sample_tensor((1, hidden), torch.bfloat16, cpu, 9930 + step),
            )
            for r in range(2):
                ar_in[r].copy_(step_inputs[0][r])
                ar_res[r].copy_(step_inputs[1])
                prep_in[r].copy_(step_inputs[2][r])
                prep_res[r].copy_(step_inputs[3])
                torch.cuda.synchronize(devs[r])
            run_parallel(_replay, 2, preload=False)
            if step in (0, 19):
                _assert_fused_chain_outputs(
                    step_inputs=step_inputs,
                    nw_cpu=nw_cpu,
                    weights_ref=(w1s[0], w2s[0]),
                    mailboxes=mailboxes,
                    outputs=outputs,
                )

        # (1 warmup + 20 replays) * 3 collectives per chain = 63 monotonic steps on both GPUs.
        assert int(mailboxes[0].state[0].item()) == 21 * 3
        assert int(mailboxes[1].state[0].item()) == 21 * 3
