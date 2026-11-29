"""Tests for distributed peer exchange, chunk sizing, and KV all-gather overlap."""

from __future__ import annotations

import gc
import operator
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
from _accelerators import mock_cuda_target
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from piper_kernels._distributed import _comm as distributed_comm
from piper_kernels._distributed import _peer_exchange as peer_exchange
from piper_kernels.attention.kernels.sparse_piper.layout import ValueFormat
from piper_kernels.fusions.convrot_int8_projection._plan import ProjectionExecutionPlan
from piper_kernels.fusions.convrot_int8_sparse_piper import (
    _backend as fusion_backend,
)
from piper_kernels.fusions.convrot_int8_sparse_piper import (
    key as key_ops,
)
from piper_kernels.fusions.convrot_int8_sparse_piper import (
    kv_gather,
)
from piper_kernels.fusions.convrot_int8_sparse_piper import (
    value as value_ops,
)
from piper_kernels.fusions.convrot_int8_sparse_piper._nvidia import gluon as nvidia_dispatch
from piper_kernels.linear.convrot.int8 import _backend as convrot_linear_backend

from ._distributed_helpers import (
    DEVICE,
    add_sequence_all_gather,
    fake_distributed_group,
    fake_triton_device,
    has_c10d_collectives,
    run_post_grad_pass,
    sparse_value_format,
)

_ = (fake_triton_device, kv_gather)
_ops = torch.ops.piper_kernels
_aten = torch.ops.aten


def test_peer_exchange_world_size_3_keeps_zero_buffer_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_sources: list[list[torch.Tensor]] = []

    class _FakeWork:
        def __init__(self, zero_tensor: torch.Tensor) -> None:
            self.zero_tensor = zero_tensor
            self.waited = False

        def wait(self) -> bool:
            assert int(self.zero_tensor.abs().sum().item()) == 0
            self.waited = True
            return True

    def fake_reduce_scatter(
        _output: torch.Tensor,
        sources: list[torch.Tensor],
        **_kwargs: object,
    ) -> _FakeWork:
        recorded_sources.append(list(sources))
        return _FakeWork(sources[1])

    monkeypatch.setattr(dist, "reduce_scatter", fake_reduce_scatter)

    output = torch.empty((1, 64, 128), dtype=torch.bfloat16)
    with fake_distributed_group(rank=1, world_size=3) as pg:
        work, offset, rows, _recv, keepalive = peer_exchange.run_peer_attention_exchange(
            pg,
            output,
            heads=1,
            head_dim=128,
            comm_chunk_rows=64,
            run_attention=lambda *_args: None,
            peer_projector=lambda _a, buf, _s, _r: buf.zero_(),
            apply_received=lambda *_args: None,
            reuse_direct_receive=True,
        )
    gc.collect()
    assert offset == 0
    assert rows == 64
    assert len(recorded_sources) == 1
    zero_buf = recorded_sources[0][1]
    assert len(keepalive) == 3
    assert any(
        tensor.untyped_storage().data_ptr() == zero_buf.untyped_storage().data_ptr()
        for tensor in keepalive
    )
    assert work.wait()
    assert work.waited


@pytest.mark.parametrize("world_size", [2, 3])
@pytest.mark.parametrize("reuse_direct_receive", [True, False])
def test_peer_exchange_multi_chunk_ping_pong(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    reuse_direct_receive: bool,
) -> None:
    events: list[tuple[Any, ...]] = []
    recv_ptrs: list[int] = []

    class _FakeWork:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.waited = False

        def wait(self) -> bool:
            self.waited = True
            events.append(("wait", self.idx))
            return True

    issued: list[tuple[_FakeWork, torch.Tensor | None]] = []

    def fake_exchange(
        *args: Any,
        **_kwargs: Any,
    ) -> _FakeWork:
        idx = len(issued)
        work = _FakeWork(idx)
        recv_tensor = args[0][1] if world_size == 2 else args[0]
        assert isinstance(recv_tensor, torch.Tensor)
        recv_ptrs.append(recv_tensor.untyped_storage().data_ptr())
        events.append(("start", idx))
        zero_or_send = args[1] if world_size == 3 else None
        buf = zero_or_send[0] if isinstance(zero_or_send, list) else None
        issued.append((work, buf))
        return work

    monkeypatch.setattr(dist, "all_gather" if world_size == 2 else "reduce_scatter", fake_exchange)

    output = torch.empty((1, 192, 128), dtype=torch.bfloat16)

    def record_apply(_tensor: torch.Tensor, off: int, cnt: int) -> None:
        events.append(("apply", off, cnt))

    with fake_distributed_group(rank=0, world_size=world_size) as pg:
        work, offset, rows, recv, keepalive = peer_exchange.run_peer_attention_exchange(
            pg,
            output,
            heads=1,
            head_dim=128,
            comm_chunk_rows=64,
            run_attention=lambda *_args: None,
            peer_projector=lambda _a, buf, _s, _r: buf.zero_(),
            apply_received=record_apply,
            reuse_direct_receive=reuse_direct_receive,
        )
        gc.collect()
        assert len(issued) == 3
        assert [w.waited for w, _ in issued[:2]] == [True, True]
        assert not issued[2][0].waited
        assert (offset, rows) == (128, 64)
        assert len(keepalive) == (1 if world_size == 2 else 3)
        work.wait()
        assert issued[2][0].waited
        record_apply(recv, offset, rows)

        assert len(set(recv_ptrs)) == 1
        assert recv.untyped_storage().data_ptr() == recv_ptrs[0]
        assert (recv_ptrs[0] == output.untyped_storage().data_ptr()) is reuse_direct_receive
        assert events == [
            ("start", 0),
            ("wait", 0),
            ("apply", 0, 64),
            ("start", 1),
            ("wait", 1),
            ("apply", 64, 64),
            ("start", 2),
            ("wait", 2),
            ("apply", 128, 64),
        ]

        # Exception on chunk 1 drains in-flight chunk 0 collective before unwinding.
        issued.clear()
        calls = 0

        def fail_on_second_chunk(_start: int, _rows: int, _attention_chunk: torch.Tensor) -> None:
            nonlocal calls
            calls += 1
            if calls > world_size - 1:
                raise RuntimeError("injected chunk failure")

        with pytest.raises(RuntimeError, match="injected chunk failure"):
            peer_exchange.run_peer_attention_exchange(
                pg,
                output,
                heads=1,
                head_dim=128,
                comm_chunk_rows=64,
                run_attention=fail_on_second_chunk,
                peer_projector=lambda _a, buf, _s, _r: buf.zero_(),
                apply_received=lambda *_args: None,
                reuse_direct_receive=reuse_direct_receive,
            )
        assert len(issued) == 1
        assert issued[0][0].waited


@pytest.mark.parametrize(
    (
        "local_seq",
        "query_chunk_rows",
        "tile_rows",
        "batch",
        "output_features",
        "element_size",
        "world_size",
        "reuse_direct_receive",
    ),
    [
        (8192, 8192, 64, 1, 5376, 2, 2, False),
        (8448, 8192, 128, 1, 6144, 2, 2, False),
        (10240, 8192, 64, 1, 5376, 2, 2, False),
        (55296, 8192, 64, 1, 5376, 2, 2, False),
        (27648, 8192, 64, 1, 5376, 2, 4, False),
        (13824, 8192, 64, 1, 5376, 2, 8, False),
        (10240, 8192, 64, 4, 5376, 2, 2, False),
        (16384, 8192, 64, 1, 12288, 2, 2, False),
        (16384, 8192, 64, 1, 12288, 2, 2, True),
        (16384, 8192, 64, 1, 5376, 4, 2, False),
        (128, 64, 64, 1, 512, 2, 2, False),
    ],
)
def test_choose_distributed_chunk_rows_bounds_comm_workspace(
    local_seq: int,
    query_chunk_rows: int,
    tile_rows: int,
    batch: int,
    output_features: int,
    element_size: int,
    world_size: int,
    reuse_direct_receive: bool,
) -> None:
    rows = peer_exchange.choose_distributed_chunk_rows(
        local_seq,
        query_chunk_rows,
        tile_rows=tile_rows,
        batch=batch,
        output_features=output_features,
        element_size=element_size,
        world_size=world_size,
        reuse_direct_receive=reuse_direct_receive,
    )
    limit = 256 * 1024 * 1024
    peer_count = max(1, world_size - 1)
    fixed_buffers = (0 if reuse_direct_receive else 1) + (0 if world_size <= 2 else 1)
    row_bytes = batch * output_features * element_size

    assert tile_rows <= rows <= min(local_seq, query_chunk_rows)
    assert rows % tile_rows == 0
    buffers = (
        (peer_count + fixed_buffers) if rows == local_seq else (2 * peer_count + fixed_buffers)
    )
    assert rows * row_bytes * buffers <= limit

    budget_rows = limit // (row_bytes * (2 * peer_count + fixed_buffers))
    cap = max(tile_rows, (min(local_seq, query_chunk_rows, budget_rows) // tile_rows) * tile_rows)
    expected_chunks = (local_seq + cap - 1) // cap
    actual_chunks = (local_seq + rows - 1) // rows
    assert actual_chunks == expected_chunks
    balanced = (local_seq + expected_chunks - 1) // expected_chunks
    assert rows == local_seq or rows <= balanced + tile_rows - 1


def test_choose_distributed_chunk_rows_boundaries_and_scaling() -> None:
    assert (
        peer_exchange.choose_distributed_chunk_rows(
            32,
            64,
            tile_rows=64,
            batch=1,
            output_features=512,
            element_size=2,
            world_size=2,
        )
        == 32
    )
    unaligned = peer_exchange.choose_distributed_chunk_rows(
        150,
        256,
        tile_rows=64,
        batch=1,
        output_features=512,
        element_size=2,
        world_size=2,
    )
    assert unaligned % 64 == 0
    assert 64 <= unaligned <= 150
    assert (
        peer_exchange.choose_distributed_chunk_rows(
            1024,
            8192,
            tile_rows=64,
            batch=1,
            output_features=512,
            element_size=2,
            world_size=2,
            max_comm_bytes=1,
        )
        == 64
    )

    wide_with_recv = peer_exchange.choose_distributed_chunk_rows(
        16384,
        8192,
        tile_rows=64,
        batch=1,
        output_features=12288,
        element_size=2,
        world_size=2,
        reuse_direct_receive=False,
    )
    wide_direct_recv = peer_exchange.choose_distributed_chunk_rows(
        16384,
        8192,
        tile_rows=64,
        batch=1,
        output_features=12288,
        element_size=2,
        world_size=2,
        reuse_direct_receive=True,
    )
    assert wide_direct_recv > wide_with_recv

    world_2, world_4, world_8 = (
        peer_exchange.choose_distributed_chunk_rows(
            27648,
            8192,
            tile_rows=64,
            batch=1,
            output_features=5376,
            element_size=2,
            world_size=ws,
        )
        for ws in (2, 4, 8)
    )
    assert world_2 > world_4 > world_8

    batch_1, batch_4 = (
        peer_exchange.choose_distributed_chunk_rows(
            10240,
            8192,
            tile_rows=64,
            batch=bs,
            output_features=5376,
            element_size=2,
            world_size=2,
        )
        for bs in (1, 4)
    )
    assert batch_1 > batch_4

    bf16_rows, fp32_rows = (
        peer_exchange.choose_distributed_chunk_rows(
            16384,
            8192,
            tile_rows=64,
            batch=1,
            output_features=5376,
            element_size=elem,
            world_size=2,
        )
        for elem in (2, 4)
    )
    assert bf16_rows > fp32_rows


def test_partial_kv_launch_validation() -> None:
    plan = ProjectionExecutionPlan(
        block_k=64,
        heads_per_program=1,
        num_warps=4,
        num_stages=2,
        block_m=64,
    )
    launches = plan.iter_row_block_launches(
        1,
        256,
        128,
        2,
        start_row_block=1,
        num_row_blocks=None,
    )
    assert launches == (((3, 2, 1), 1, True, True),)

    with pytest.raises(ValueError, match="full block_m alignment"):
        plan.iter_row_block_launches(
            1,
            200,
            128,
            2,
            start_row_block=1,
            num_row_blocks=None,
        )
    for bad_start, bad_count, expected_match in [
        (-1, 1, "non-negative"),
        (0, -1, "full block_m blocks"),
        (2, 3, "full block_m blocks"),
    ]:
        with pytest.raises(ValueError, match=expected_match):
            plan.iter_row_block_launches(
                1,
                256,
                128,
                2,
                start_row_block=bad_start,
                num_row_blocks=bad_count,
            )


def test_kv_gather_fake_validation() -> None:
    with FakeTensorMode():
        x_local = torch.empty((1, 64, 128), device=DEVICE, dtype=torch.bfloat16)
        kw = torch.empty((256, 128), device=DEVICE, dtype=torch.int8)
        ks = torch.empty((256, 1), device=DEVICE, dtype=torch.float32)
        kn = torch.empty((128,), device=DEVICE, dtype=torch.bfloat16)
        cos = torch.empty((128, 64), device=DEVICE, dtype=torch.float32)
        sin = torch.empty((128, 64), device=DEVICE, dtype=torch.float32)
        vw = torch.empty((256, 128), device=DEVICE, dtype=torch.int8)
        vs = torch.empty((256, 1), device=DEVICE, dtype=torch.float32)

        with pytest.raises(ValueError, match="routing"):
            _ops.convrot_int8_sparse_piper_prepare_gather_project_kv.default(
                x_local,
                2,
                "tp_0",
                64,
                None,
                kw,
                ks,
                kn,
                cos,
                sin,
                1e-5,
                99,
                None,
                None,
                None,
                vw,
                vs,
                None,
                128,
                None,
                0,
            )
        with pytest.raises(ValueError, match="comm_group_size"):
            _ops.convrot_int8_sparse_piper_prepare_gather_project_kv.default(
                x_local,
                True,
                "tp_0",
                64,
                None,
                kw,
                ks,
                kn,
                cos,
                sin,
                1e-5,
                0,
                None,
                None,
                None,
                vw,
                vs,
                None,
                128,
                None,
                0,
            )


def _kv_gather_operands(device: str | torch.device = "cpu") -> tuple[Any, ...]:
    x_local = torch.empty((1, 128, 128), device=device, dtype=torch.bfloat16)
    kw = torch.empty((256, 128), device=device, dtype=torch.int8)
    ks = torch.empty((256, 1), device=device, dtype=torch.float32)
    kn = torch.empty((128,), device=device, dtype=torch.bfloat16)
    cos = torch.empty((256, 64), device=device, dtype=torch.float32)
    sin = torch.empty((256, 64), device=device, dtype=torch.float32)
    vw = torch.empty((256, 128), device=device, dtype=torch.int8)
    vs = torch.empty((256, 1), device=device, dtype=torch.float32)
    return x_local, kw, ks, kn, cos, sin, vw, vs


def test_kv_gather_pre_collective_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_comm(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("collective started despite invalid metadata")

    monkeypatch.setattr(dist, "all_gather_into_tensor", fail_comm)
    x_local, kw, ks, kn, cos, sin, vw, vs = _kv_gather_operands("cpu")
    with fake_distributed_group(rank=1, world_size=2) as pg:
        with pytest.raises(ValueError, match="contiguous"):
            _ops.convrot_int8_sparse_piper_prepare_gather_project_kv.default(
                x_local.transpose(1, 2),
                2,
                pg.group_name,
                64,
                None,
                kw,
                ks,
                kn,
                cos,
                sin,
                1e-5,
                0,
                None,
                None,
                None,
                vw,
                vs,
                None,
                128,
                None,
                int(ValueFormat.TRANSPOSED),
            )
        with pytest.raises(ValueError, match="expected 4"):
            _ops.convrot_int8_sparse_piper_prepare_gather_project_kv.default(
                x_local,
                4,
                pg.group_name,
                64,
                None,
                kw,
                ks,
                kn,
                cos,
                sin,
                1e-5,
                0,
                None,
                None,
                None,
                vw,
                vs,
                None,
                128,
                None,
                int(ValueFormat.TRANSPOSED),
            )


@pytest.mark.gpu
def test_kv_gather_pre_collective_weight_validation_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.cuda.device_count() < 1:
        pytest.skip("requires at least 1 CUDA/ROCm GPU")
    monkeypatch.setattr(
        dist,
        "all_gather_into_tensor",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("collective ran")),
    )
    x_local, kw, ks, kn, cos, sin, _vw, vs = _kv_gather_operands("cuda")
    bad_vw = torch.empty((256, 64), device="cuda", dtype=torch.int8)
    with (
        fake_distributed_group(rank=1, world_size=2) as pg,
        pytest.raises(ValueError, match="complete"),
    ):
        _ops.convrot_int8_sparse_piper_prepare_gather_project_kv.default(
            x_local,
            2,
            pg.group_name,
            64,
            None,
            kw,
            ks,
            kn,
            cos,
            sin,
            1e-5,
            0,
            None,
            None,
            None,
            bad_vw,
            vs,
            None,
            128,
            None,
            int(sparse_value_format()),
        )


def test_kv_gather_overlap_and_fallback_order(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[object, ...]] = []
    state: dict[str, Any] = {"block_size": 64, "raise_own_key": False}

    class _FakeGroup:
        def rank(self) -> int:
            return 1

        def size(self) -> int:
            return 2

    class _FakeWork:
        def wait(self) -> bool:
            events.append(("wait_work",))
            return True

    def fake_prepare_input(
        _x: torch.Tensor, _gs: int, input_scale: torch.Tensor | None = None, *, out: Any = None
    ) -> Any:
        del input_scale
        events.append(("prepare_input",))
        if out is not None:
            out[0].zero_()
            out[1].fill_(1.0)
        return out

    def fake_project_key(
        *_a: Any,
        out: Any,
        start_row_block: int = 0,
        num_row_blocks: int | None = None,
        **_kw: Any,
    ) -> None:
        del out
        events.append(("project_key", start_row_block, num_row_blocks))
        if state["raise_own_key"] and start_row_block != 0:
            raise RuntimeError("own key launch failure")

    def fake_project_value(
        *_a: Any,
        out: Any,
        start_row_block: int = 0,
        num_row_blocks: int | None = None,
        **_kw: Any,
    ) -> None:
        del out
        events.append(("project_value", start_row_block, num_row_blocks))

    linear_stub = SimpleNamespace(prepare_input=fake_prepare_input)
    kv_backend = SimpleNamespace(
        partial_row_block_size=lambda *_a, **_kw: state["block_size"],
        project_key=fake_project_key,
        project_value=fake_project_value,
    )
    monkeypatch.setattr(distributed_comm, "resolve_process_group", lambda _name: _FakeGroup())
    monkeypatch.setattr(
        distributed_comm,
        "start_coalesced_all_gather",
        lambda _pg, _out, _in: events.append(("start_coalesced_all_gather",)) or (_FakeWork(),),
    )
    monkeypatch.setattr(convrot_linear_backend, "require_linear_backend", lambda _t: linear_stub)
    monkeypatch.setattr(fusion_backend, "require_projection_backend", lambda *_a, **_kw: kv_backend)

    x_local, kw, ks, kn, cos, sin, vw, vs = _kv_gather_operands("cpu")

    def _run_gather() -> None:
        _ops.convrot_int8_sparse_piper_prepare_gather_project_kv.default(
            x_local,
            2,
            "tp_0",
            64,
            None,
            kw,
            ks,
            kn,
            cos,
            sin,
            1e-5,
            0,
            None,
            None,
            None,
            vw,
            vs,
            None,
            128,
            None,
            int(ValueFormat.TRANSPOSED),
        )

    # Overlapped order: prepare -> start_all_gather -> own K/V -> wait -> peer K/V.
    _run_gather()
    assert events == [
        ("prepare_input",),
        ("start_coalesced_all_gather",),
        ("project_key", 2, 2),
        ("project_value", 2, 2),
        ("wait_work",),
        ("project_key", 0, 2),
        ("project_value", 0, 2),
    ]

    # Non-overlapped Gluon order (`partial_row_block_size` -> None): wait before K/V.
    events.clear()
    state["block_size"] = None
    _run_gather()
    assert events == [
        ("prepare_input",),
        ("start_coalesced_all_gather",),
        ("wait_work",),
        ("project_key", 0, None),
        ("project_value", 0, None),
    ]

    # Exceptions during in-flight own projection still drain collectives before unwinding.
    events.clear()
    state["block_size"] = 64
    state["raise_own_key"] = True
    with pytest.raises(RuntimeError, match="own key launch failure"):
        _run_gather()
    assert ("wait_work",) in events


def test_nvidia_partial_kv_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("triton")
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():
        qdata = torch.empty((1, 128, 128), device="cuda:0", dtype=torch.int8)
        scale = torch.empty((1, 128), device="cuda:0", dtype=torch.float32)
        weight = torch.empty((256, 128), device="cuda:0", dtype=torch.int8)
        weight_scale = torch.empty((256, 1), device="cuda:0", dtype=torch.float32)
        cos = torch.empty((128, 64), device="cuda:0", dtype=torch.float32)
        sin = torch.empty((128, 64), device="cuda:0", dtype=torch.float32)
        k_out = key_ops.allocate_key_output(qdata, 1, 2, 128, 128, 0)
        v_out = value_ops.allocate_value_output(qdata, 1, 2, 128, 128, ValueFormat.TRANSPOSED)
        triton_qdata = torch.empty((1, 128, 144), device="cuda:0", dtype=torch.int8)
        triton_weight = torch.empty((256, 144), device="cuda:0", dtype=torch.int8)

        sm120_key_plan = nvidia_dispatch.default_execution_plan(
            qdata, weight, operation="key", head_dim=128, rotary_dim=64
        )
        sm120_value_plan = nvidia_dispatch.default_execution_plan(
            qdata, weight, operation="value", head_dim=128
        )

        assert (
            nvidia_dispatch.partial_row_block_size(
                qdata, weight, operation="key", head_dim=128, rotary_dim=64
            )
            == 128
        )
        assert (
            nvidia_dispatch.partial_row_block_size(
                qdata,
                weight,
                operation="value",
                head_dim=128,
                value_format=ValueFormat.TRANSPOSED,
            )
            == 128
        )
        # Non-transposed AMD_WMMA falls back to Triton with the same 128-row block height.
        assert (
            nvidia_dispatch.partial_row_block_size(
                qdata,
                weight,
                operation="value",
                head_dim=128,
                value_format=ValueFormat.AMD_WMMA,
            )
            == 128
        )
        # Out-of-bounds partial ranges on Gluon plans raise from resolve_row_block_launches.
        with pytest.raises(ValueError, match="partial row-block range"):
            nvidia_dispatch.project_key(
                qdata,
                scale,
                weight,
                weight_scale,
                None,
                cos,
                sin,
                1e-5,
                0,
                None,
                out=k_out,
                execution_plan=sm120_key_plan,
                start_row_block=1,
                num_row_blocks=1,
            )
        with pytest.raises(ValueError, match="partial row-block range"):
            nvidia_dispatch.project_value(
                qdata,
                scale,
                weight,
                weight_scale,
                None,
                value_format=ValueFormat.TRANSPOSED,
                out=v_out,
                execution_plan=sm120_value_plan,
                start_row_block=1,
                num_row_blocks=1,
            )

        mock_cuda_target(monkeypatch, (8, 9))
        assert (
            nvidia_dispatch.partial_row_block_size(
                triton_qdata, triton_weight, operation="key", head_dim=128, rotary_dim=64
            )
            == 64
        )
        assert (
            nvidia_dispatch.partial_row_block_size(
                triton_qdata,
                triton_weight,
                operation="value",
                head_dim=128,
                value_format=ValueFormat.TRANSPOSED,
            )
            == 64
        )


def _sentinel_clone(tensors: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    filled = tuple(torch.empty_like(t) for t in tensors)
    for tensor in filled:
        if tensor.dtype is torch.int8:
            tensor.fill_(17)
        elif tensor.dtype is torch.bfloat16:
            tensor.fill_(-7.5)
        else:
            tensor.fill_(-99.0)
    return filled


def _assert_dim2_partial(
    part: torch.Tensor,
    ref: torch.Tensor,
    start: int,
    end: int,
    sentinel: int | float,
) -> None:
    assert torch.equal(part[:, :, start:end], ref[:, :, start:end])
    assert torch.all(part[:, :, :start] == sentinel)
    assert torch.all(part[:, :, end:] == sentinel)


@pytest.mark.gpu
def test_partial_kv_launch_preserves_guard_blocks() -> None:
    if torch.cuda.device_count() < 1:
        pytest.skip("requires at least 1 CUDA/ROCm GPU")
    device = DEVICE
    batch, heads, head_dim, input_features, rotary_dim = 1, 2, 128, 128, 64
    probe_q = torch.empty((batch, 64, input_features), device=device, dtype=torch.int8)
    probe_w = torch.empty((heads * head_dim, input_features), device=device, dtype=torch.int8)
    key_backend = fusion_backend.require_projection_backend(probe_q, head_dim=head_dim)
    value_backend = fusion_backend.require_projection_backend(probe_q, head_dim=head_dim)
    key_block_m = key_backend.partial_row_block_size(
        probe_q, probe_w, operation="key", head_dim=head_dim, rotary_dim=rotary_dim
    )
    value_format = sparse_value_format()
    value_block_m = value_backend.partial_row_block_size(
        probe_q, probe_w, operation="value", head_dim=head_dim, value_format=value_format
    )
    if key_block_m is None or value_block_m is None:
        pytest.skip("backend uses whole-sequence Gluon projection instead of partial row blocks")

    seq = 4 * max(key_block_m, value_block_m)
    torch.manual_seed(321)
    x_qdata = torch.randint(
        -127, 128, (batch, seq, input_features), device=device, dtype=torch.int8
    )
    x_scale = torch.rand((batch, seq), device=device, dtype=torch.float32).add_(0.1)
    k_w = torch.randint(
        -127, 128, (heads * head_dim, input_features), device=device, dtype=torch.int8
    )
    v_w = torch.randint(
        -127, 128, (heads * head_dim, input_features), device=device, dtype=torch.int8
    )
    k_s = torch.rand((heads * head_dim, 1), device=device, dtype=torch.float32).add_(0.01)
    v_s = torch.rand((heads * head_dim, 1), device=device, dtype=torch.float32).add_(0.01)
    k_norm = torch.rand((head_dim,), device=device, dtype=torch.bfloat16).add_(0.5)
    angles = torch.rand((seq, rotary_dim), device=device, dtype=torch.float32) * (2 * torch.pi)
    cos, sin = angles.cos().contiguous(), angles.sin().contiguous()

    # Include minmax routing (`routing_mode=1`) so `key_aux` is non-empty and guard-checked.
    ref_k = key_ops.allocate_key_output(x_qdata, batch, heads, seq, head_dim, 1)
    ref_v = value_ops.allocate_value_output(x_qdata, batch, heads, seq, head_dim, value_format)
    key_backend.project_key(x_qdata, x_scale, k_w, k_s, k_norm, cos, sin, 1e-5, 1, None, out=ref_k)
    value_backend.project_value(
        x_qdata, x_scale, v_w, v_s, None, value_format=value_format, out=ref_v
    )

    part_k, part_v = _sentinel_clone(ref_k), _sentinel_clone(ref_v)
    k_total, v_total = seq // key_block_m, seq // value_block_m
    k_ptr, v_ptr = part_k[0].data_ptr(), part_v[0].data_ptr()
    key_backend.project_key(
        x_qdata,
        x_scale,
        k_w,
        k_s,
        k_norm,
        cos,
        sin,
        1e-5,
        1,
        None,
        out=part_k,
        start_row_block=1,
        num_row_blocks=k_total - 2,
    )
    value_backend.project_value(
        x_qdata,
        x_scale,
        v_w,
        v_s,
        None,
        value_format=value_format,
        out=part_v,
        start_row_block=1,
        num_row_blocks=v_total - 2,
    )
    assert part_k[0].data_ptr() == k_ptr
    assert part_v[0].data_ptr() == v_ptr

    k_row_start, k_row_end = key_block_m, (k_total - 1) * key_block_m
    _assert_dim2_partial(part_k[0], ref_k[0], k_row_start, k_row_end, 17)
    for idx, sentinel in [(1, -99.0), (2, 17), (3, -99.0), (4, -99.0), (5, -99.0)]:
        _assert_dim2_partial(part_k[idx], ref_k[idx], k_row_start // 64, k_row_end // 64, sentinel)

    v_row_start, v_row_end = value_block_m, (v_total - 1) * value_block_m
    if value_format is ValueFormat.AMD_WMMA:
        _assert_dim2_partial(part_v[0], ref_v[0], v_row_start // 64, v_row_end // 64, 17)
    else:
        assert torch.equal(
            part_v[0][:, :, :, v_row_start:v_row_end], ref_v[0][:, :, :, v_row_start:v_row_end]
        )
        assert torch.all(part_v[0][:, :, :, :v_row_start] == 17)
        assert torch.all(part_v[0][:, :, :, v_row_end:] == 17)
    for idx, sentinel in [(1, -99.0), (2, -7.5)]:
        _assert_dim2_partial(part_v[idx], ref_v[idx], v_row_start // 64, v_row_end // 64, sentinel)


def _make_kv_fx_graph(include_value: bool) -> torch.fx.Graph:
    shape_env = ShapeEnv()
    graph = torch.fx.Graph()
    t_local = shape_env.create_unbacked_symint()
    x_local = graph.placeholder("x_local")
    x_val = torch.empty((1, t_local, 128), device=DEVICE, dtype=torch.bfloat16)
    x_local.meta["val"] = x_val
    t_node = graph.call_function(_aten.sym_size.int, args=(x_local, 1))
    t_node.meta["val"] = x_val.shape[1]
    full_t = graph.call_function(operator.mul, args=(t_node, 2))
    full_t.meta["val"] = x_val.shape[1] * 2

    ag_out, _ = add_sequence_all_gather(
        graph, x_local, batch=1, local_seq=x_val.shape[1], full_seq_arg=full_t, hidden=128
    )
    sym_seq = graph.call_function(_aten.sym_size.int, args=(ag_out, 1))
    sym_seq.meta["val"] = x_val.shape[1] * 2
    specs = {
        "cos": torch.empty((1024, 96), device=DEVICE, dtype=torch.float32),
        "sin": torch.empty((1024, 96), device=DEVICE, dtype=torch.float32),
        "kw": torch.empty((256, 128), device=DEVICE, dtype=torch.int8),
        "ks": torch.empty((256, 2), device=DEVICE, dtype=torch.float32),
        "kn": torch.empty((128,), device=DEVICE, dtype=torch.bfloat16),
        "vw": torch.empty((256, 128), device=DEVICE, dtype=torch.int8),
        "vs": torch.empty((256, 2), device=DEVICE, dtype=torch.float32),
    }
    p_nodes = {name: graph.placeholder(name) for name in specs}
    for name, val in specs.items():
        p_nodes[name].meta["val"] = val

    cos_s = graph.call_function(_aten.slice.Tensor, args=(p_nodes["cos"], 0, 0, sym_seq))
    cos_s.meta["val"] = torch.empty((x_val.shape[1] * 2, 96), device=DEVICE)
    sin_s = graph.call_function(_aten.slice.Tensor, args=(p_nodes["sin"], 0, 0, sym_seq))
    sin_s.meta["val"] = torch.empty((x_val.shape[1] * 2, 96), device=DEVICE)

    prep = graph.call_function(
        _ops.convrot_int8_prepare_input.default, kwargs={"input": ag_out, "group_size": 64}
    )
    q_val = torch.empty((1, x_val.shape[1] * 2, 128), device=DEVICE, dtype=torch.int8)
    s_val = torch.empty((1, x_val.shape[1] * 2), device=DEVICE, dtype=torch.float32)
    prep.meta["val"] = (q_val, s_val)
    q_item = graph.call_function(operator.getitem, args=(prep, 0))
    q_item.meta["val"] = q_val
    s_item = graph.call_function(operator.getitem, args=(prep, 1))
    s_item.meta["val"] = s_val

    k_node = graph.call_function(
        _ops.convrot_int8_sparse_piper_project_key.default,
        args=(q_item, s_item, p_nodes["kw"], p_nodes["ks"], p_nodes["kn"], cos_s, sin_s, 1e-5, 0),
    )
    k_val = (
        torch.empty((1, 2, 128, 128), device=DEVICE, dtype=torch.int8),
        torch.empty((1, 2, 2), device=DEVICE, dtype=torch.float32),
        torch.empty((1, 2, 2, 2, 128), device=DEVICE, dtype=torch.int8),
        torch.empty((1, 2, 2, 2), device=DEVICE, dtype=torch.float32),
        torch.empty((1, 2, 2, 128), device=DEVICE, dtype=torch.float32),
        torch.empty((1, 2, 2, 128), device=DEVICE, dtype=torch.float32),
    )
    k_node.meta["val"] = k_val
    k0 = graph.call_function(operator.getitem, args=(k_node, 0))
    k0.meta["val"] = k_val[0]

    outs: list[torch.fx.Node] = [q_item, s_item, k0]
    if include_value:
        v_node = graph.call_function(
            _ops.convrot_int8_sparse_piper_project_value.default,
            args=(q_item, s_item, p_nodes["vw"], p_nodes["vs"]),
        )
        v_val = (
            torch.empty((1, 2, 128, 128), device=DEVICE, dtype=torch.int8),
            torch.empty((1, 2, 2, 1), device=DEVICE, dtype=torch.float32),
            torch.empty((1, 2, 2, 128), device=DEVICE, dtype=torch.bfloat16),
        )
        v_node.meta["val"] = v_val
        v0 = graph.call_function(operator.getitem, args=(v_node, 0))
        v0.meta["val"] = v_val[0]
        outs.append(v0)
    graph.output(tuple(outs))
    return graph


@pytest.mark.parametrize("include_value", [True, False])
def test_fold_prepare_gather_project_kv_fx(
    fake_triton_device: None,
    include_value: bool,
) -> None:
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        graph = _make_kv_fx_graph(include_value)
        run_post_grad_pass(graph, attention=True)
        graph.lint()
        targets = [n.target for n in graph.nodes if n.op == "call_function"]
        if include_value:
            assert not has_c10d_collectives(graph)
            assert _ops.convrot_int8_sparse_piper_prepare_gather_project_kv.default in targets
            assert _ops.convrot_int8_prepare_input.default not in targets
            assert _ops.convrot_int8_sparse_piper_project_key.default not in targets
            assert _ops.convrot_int8_sparse_piper_project_value.default not in targets
        else:
            assert has_c10d_collectives(graph)
            assert _ops.convrot_int8_sparse_piper_prepare_gather_project_kv.default not in targets
