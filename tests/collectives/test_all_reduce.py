"""Contract, single-GPU, and multi-GPU tests for piper_kernels.collectives."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

import pytest
import torch
import triton.knobs as triton_knobs
from _accelerators import mock_cuda_target, mock_rocm_target, rdna4_available
from _triton_inspection import capture_triton_launches
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.collectives import (
    CollectiveMailbox,
    CollectiveTransport,
    all_gather,
    all_reduce,
    barrier,
    collective_capabilities,
    collective_mailbox_specs,
    reduce_scatter,
)
from piper_kernels.collectives._collectives.reference import all_reduce_reference
from piper_kernels.ops import Norm, linear, linear_projections, norm, prepare_input
from piper_kernels.weights import ConvRotInt8Tensor

from ._helpers import (
    REQUIRES_GPU,
    REQUIRES_MULTI_GPU,
    SUPPORTED_GPUS,
    create_same_device_mailboxes,
    multi_gpu_mailboxes,
    run_parallel,
    tolerance,
)

_BF16, _FP16, _FP32 = torch.bfloat16, torch.float16, torch.float32

# ---------------------------------------------------------------------------
# Local test helpers
# ---------------------------------------------------------------------------


def _expect_err(
    match: str, fn: Callable[[], object], exc: type[BaseException] = ValueError
) -> None:
    with pytest.raises(exc, match=match):
        fn()


type _SameDeviceSetup = tuple[
    torch.device,
    list[CollectiveMailbox],
    list[torch.cuda.Stream],
    tuple[list[torch.Tensor], list[torch.Tensor]],
    list[torch.Tensor],
]


def _setup_same_device(world_size: int, **kw: Any) -> _SameDeviceSetup:
    dev = torch.device("cuda", SUPPORTED_GPUS[0])
    mbs, dbs, fbs, states = create_same_device_mailboxes(dev, world_size, **kw)
    return dev, mbs, [torch.cuda.Stream(device=dev) for _ in range(world_size)], (dbs, fbs), states


def _run_on_streams[T](
    devices: torch.device | Sequence[torch.device],
    streams: Sequence[torch.cuda.Stream],
    fn: Callable[[int], T],
    *,
    mode: Callable[[], AbstractContextManager[object]] = torch.inference_mode,
    start_bar: threading.Barrier | None = None,
) -> list[T]:
    devs = [devices] * len(streams) if isinstance(devices, torch.device) else list(devices)
    results: list[Any] = [None] * len(streams)

    def _worker(r: int) -> None:
        if start_bar is not None:
            start_bar.wait()
        with torch.cuda.device(devs[r]), torch.cuda.stream(streams[r]), mode():
            results[r] = fn(r)
        streams[r].synchronize()

    run_parallel(_worker, len(streams))
    return results


def _assert_all_ok(mailboxes: Sequence[CollectiveMailbox]) -> None:
    assert all(int(mb.status.item()) == 0 for mb in mailboxes)


def _assert_states_clean(states: Sequence[torch.Tensor]) -> None:
    assert all((int(s[0].item()), int(s[2].item())) == (0, 0) for s in states)


@contextmanager
def _assert_zero_triton_compiles_and_loads(label: str) -> Iterator[None]:
    counts = [0, 0]

    def _on_compile(*_args: object, **_kwargs: object) -> None:
        counts[0] += 1

    def _on_load(*_args: object, **_kwargs: object) -> None:
        counts[1] += 1

    prev_c, prev_l = (
        triton_knobs.runtime.jit_post_compile_hook,
        triton_knobs.runtime.kernel_load_start_hook,
    )
    triton_knobs.runtime.jit_post_compile_hook = _on_compile
    triton_knobs.runtime.kernel_load_start_hook = _on_load
    try:
        yield
    finally:
        triton_knobs.runtime.jit_post_compile_hook = prev_c
        triton_knobs.runtime.kernel_load_start_hook = prev_l
    assert counts == [0, 0], f"expected 0 {label} compiles/loads, got {counts}"


def _capture_and_replay_ar_graphs(
    devices: torch.device | Sequence[torch.device],
    streams: Sequence[torch.cuda.Stream],
    mbs: Sequence[CollectiveMailbox],
    xs: Sequence[torch.Tensor],
    outs: Sequence[torch.Tensor],
    *,
    calls_per_graph: int,
    replays: int,
) -> None:
    devs = [devices] * len(streams) if isinstance(devices, torch.device) else list(devices)
    _run_on_streams(devs, streams, lambda r: all_reduce(xs[r], mbs[r], out=outs[r]))
    graphs = [torch.cuda.CUDAGraph() for _ in range(len(streams))]
    for r, g in enumerate(graphs):
        with torch.cuda.device(devs[r]), torch.cuda.graph(g, stream=streams[r]):
            for _ in range(calls_per_graph):
                all_reduce(xs[r], mbs[r], out=outs[r])

    def _replay(r: int) -> None:
        for _ in range(replays):
            graphs[r].replay()

    _run_on_streams(
        devs, streams, _replay, mode=nullcontext, start_bar=threading.Barrier(len(streams))
    )


# ---------------------------------------------------------------------------
# Portable unit tests (capabilities, specs, validation, reference)
# ---------------------------------------------------------------------------


def test_collective_capabilities_targets_and_platforms(monkeypatch: pytest.MonkeyPatch) -> None:
    for dev in ("cpu", "meta"):
        c = collective_capabilities(dev)
        assert (c.supported, c.default_enabled, c.max_world_size) == (False, False, 0)
        assert (c.supported_transports, c.reason is not None) == ((), True)

    monkeypatch.setattr(sys, "platform", "linux")
    for cap in ((7, 0), (7, 5), (8, 7), (9, 0)):
        mock_cuda_target(monkeypatch, cap)
        c = collective_capabilities("cuda:0")
        assert (c.supported, c.default_enabled, c.reason is not None) == (False, False, True)

    for cap in ((8, 0), (8, 6), (8, 9), (12, 0), (12, 1)):
        mock_cuda_target(monkeypatch, cap)
        c = collective_capabilities("cuda:0")
        assert (c.supported, c.default_enabled, c.requires_host_stream_flush) == (True, True, False)
        assert (c.max_world_size, c.default_timeout_ns, c.reason) == (4, 2_000_000_000, None)
        assert (c.supported_transports, c.supported_reduce_dtypes) == (
            ("p2p_push", "host_mapped"),
            (_FP16, _BF16, _FP32),
        )

    for arch, expected in (
        ("gfx1200", (True, True, True)),
        ("gfx1201", (True, True, True)),
        ("gfx942", (False, False, False)),
        ("gfx1100", (False, False, False)),
        ("gfx1036", (False, False, False)),
    ):
        mock_rocm_target(monkeypatch, arch)
        c = collective_capabilities("cuda:0")
        assert (c.supported, c.default_enabled, c.reason is None) == expected

    monkeypatch.setattr(sys, "platform", "win32")
    for apply_mock in (
        lambda: mock_cuda_target(monkeypatch, (12, 0)),
        lambda: mock_rocm_target(monkeypatch, "gfx1201"),
    ):
        apply_mock()
        c = collective_capabilities("cuda:0")
        assert (c.supported, c.default_enabled, c.requires_host_stream_flush) == (True, False, True)
        assert (c.default_timeout_ns, c.reason is not None) == (250_000_000, True)

    monkeypatch.setattr(sys, "platform", "darwin")
    mock_cuda_target(monkeypatch, (12, 0))
    assert not collective_capabilities("cuda:0").supported


def test_collective_mailbox_specs_layout_and_validation() -> None:
    for ws in (2, 3, 4):
        h = collective_mailbox_specs(
            ws, transport="host_mapped", slot_bytes=4096, num_slots=3, max_blocks=17
        )
        assert (h.alignment_bytes, h.data_bytes_per_rank, h.flag_row_stride) == (128, 3 * 4096, 32)
        assert (h.flag_shape_per_rank, h.flag_bytes_per_rank, h.flag_dtype) == (
            (3, ws, 32),
            3 * ws * 32 * 8,
            torch.int64,
        )
        assert (h.state_shape, h.state_dtype) == ((3,), torch.int64)
        p = collective_mailbox_specs(
            ws, transport="p2p_push", slot_bytes=4096, num_slots=2, max_blocks=16
        )
        assert (p.data_bytes_per_rank, p.flag_row_stride, p.flag_shape_per_rank) == (
            ws * 2 * 4096,
            16,
            (2, ws, 16),
        )

    large = collective_mailbox_specs(2, transport="host_mapped", slot_bytes=1 << 31, num_slots=2)
    assert (large.slot_bytes, large.data_bytes_per_rank) == (1 << 31, 1 << 32)

    p2p_ovf = {"transport": "p2p_push", "slot_bytes": 1 << 61, "num_slots": 2}
    flg_ovf = {
        "transport": "host_mapped",
        "slot_bytes": 256,
        "num_slots": 1 << 52,
        "max_blocks": 64,
    }
    for match, ws_arg, kw in (
        ("world_size", 1, {}),
        ("world_size", 5, {}),
        ("transport", 2, {"transport": "invalid"}),
        ("slot_bytes", 2, {"slot_bytes": 128}),
        ("multiple of 256", 2, {"slot_bytes": 300}),
        ("num_slots", 2, {"num_slots": 1}),
        ("max_blocks", 2, {"max_blocks": 0}),
        ("max_blocks", 2, {"max_blocks": 65}),
        ("data_bytes_per_rank", 2, p2p_ovf),
        ("flag_bytes_per_rank", 4, flg_ovf),
    ):
        _expect_err(match, lambda _w=ws_arg, _kw=kw: collective_mailbox_specs(_w, **_kw))
    _expect_err("world_size", lambda: collective_mailbox_specs(True), TypeError)  # type: ignore[arg-type]


def test_mailbox_op_and_warmup_validation_with_fake_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    mock_cuda_target(monkeypatch, (12, 0))
    specs = collective_mailbox_specs(2, transport="p2p_push")

    with FakeTensorMode():
        dev, i64 = torch.device("cuda", 0), torch.int64

        def _e(*shape: int, dtype: torch.dtype = _BF16, **kw: Any) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=dev, **kw)

        dptrs, fptrs, state = _e(2, dtype=i64), _e(2, dtype=i64), _e(3, dtype=i64)
        mb_base: dict[str, Any] = {
            "rank": 0,
            "device": dev,
            "data_ptrs": dptrs,
            "flag_ptrs": fptrs,
            "state": state,
            "specs": specs,
        }

        def _mb(**over: Any) -> CollectiveMailbox:
            return CollectiveMailbox(**(mb_base | over))

        mb = _mb()
        assert (mb.rank, mb.world_size, mb.transport) == (0, 2, "p2p_push")
        assert (mb.status.shape, mb.timeout_ns) == ((1,), 2_000_000_000)
        for match, over in (
            ("rank", {"rank": 2}),
            ("dtype int64", {"data_ptrs": _e(2, dtype=torch.int32)}),
            ("shape", {"flag_ptrs": _e(4, dtype=i64)}),
            ("contiguous", {"data_ptrs": _e(4, dtype=i64)[::2]}),
            ("negated or conjugated", {"data_ptrs": torch._neg_view(dptrs)}),
            ("timeout_ns", {"timeout_ns": -1}),
            ("timeout_ns", {"timeout_ns": 1 << 63}),
        ):
            _expect_err(match, lambda _o=over: _mb(**_o))

        monkeypatch.setattr(sys, "platform", "win32")
        _expect_err("allow_unvalidated=True", _mb)
        assert _mb(allow_unvalidated=True).timeout_ns == 250_000_000
        monkeypatch.setattr(sys, "platform", "linux")

        x, res, out_a, in_w = _e(1, 2304), _e(1, 2304), _e(1, 2304), _e(2304)

        def _ar(t: torch.Tensor = x, **kw: Any) -> torch.Tensor:
            return all_reduce(t, mb, **kw)

        _expect_err("CollectiveMailbox", lambda: all_reduce(x, object()), TypeError)  # type: ignore[arg-type]
        _expect_err("autograd", lambda: _ar(_e(1, 64, requires_grad=True)), RuntimeError)
        with torch.autograd.forward_ad.dual_level():
            dx = torch.autograd.forward_ad.make_dual(_e(1, 64), _e(1, 64))
            dres = torch.autograd.forward_ad.make_dual(_e(1, 64), _e(1, 64))
            dw = torch.autograd.forward_ad.make_dual(_e(64), _e(64))
            _expect_err("autograd", lambda: _ar(dx), RuntimeError)
            _expect_err("autograd", lambda: reduce_scatter(dx, mb, dim=1), RuntimeError)
            _expect_err("autograd", lambda: all_gather(dx, mb, dim=0), RuntimeError)
            _expect_err("autograd", lambda: _ar(_e(1, 64), residual=dres), RuntimeError)
            _expect_err("autograd", lambda: _ar(_e(1, 64), norm=Norm.rms(dw)), RuntimeError)
            _expect_err(
                "autograd",
                lambda: _ar(_e(1, 64), residual=_e(1, 64), input_norm=Norm.rms(dw)),
                RuntimeError,
            )
        _expect_err("negated or conjugated", lambda: _ar(residual=torch._neg_view(res)))
        _expect_err(
            "all_reduce input_norm must be a Norm",
            lambda: _ar(residual=res, input_norm=in_w),
            TypeError,
        )
        for match, arg in (
            ("dtype", _e(1, 64, dtype=torch.int32)),
            ("contiguous", _e(1, 128)[:, ::2]),
            ("negated or conjugated", torch._neg_view(x)),
        ):
            _expect_err(match, lambda _t=arg: _ar(_t))
        for match, kw in (
            ("out must have shape", {"out": _e(2, 2304)}),
            ("out dtype", {"out": _e(1, 2304, dtype=_FP32)}),
            ("input_norm requires residual", {"input_norm": Norm.rms(in_w)}),
        ):
            _expect_err(match, lambda _kw=kw: _ar(**_kw))
        for match, in_n, out_t in (
            ("does not support modulated Norm", Norm.layer(in_w).modulated(in_w), None),
            ("does not support gated Norm", Norm.rms(in_w).gated(x), None),
            (r"input_norm\.weight must have shape", Norm.rms(_e(64)), None),
            (r"residual must be disjoint from input_norm\.weight", Norm.rms(res[0]), None),
            (r"out must be disjoint from input_norm\.weight", Norm.rms(out_a[0]), out_a),
            (r"out must be disjoint from input_norm\.bias", Norm.layer(in_w, out_a[0]), out_a),
        ):
            _expect_err(match, lambda _n=in_n, _o=out_t: _ar(out=_o, residual=res, input_norm=_n))
        for bad_t in (-5, 1 << 63):
            _expect_err("timeout_ns", lambda _t=bad_t: barrier(mb, timeout_ns=_t))

        mb.warmup()
        mb.warmup(ops=("all_reduce", "barrier"), dtypes=(_BF16, _FP32))
        mb.warmup(ops=("all_gather",), dtypes=(), include_unaligned=True)
        fx, fres, fw = _e(2, 64), _e(2, 64), _e(64)
        with mb.warmup_only():
            with mb.warmup_only():
                assert _ar(fx, residual=fres, norm=Norm.rms(fw)).shape == (2, 64)
                rs = reduce_scatter(fx, mb, dim=0)
                assert (rs.shape, all_gather(rs, mb, dim=0).shape) == ((1, 64), (2, 64))
                barrier(mb)
            _expect_err("dtype", lambda: _ar(_e(2, 64, dtype=torch.int32)))
        for exc, match, kw in (
            (TypeError, "include_unaligned", {"include_unaligned": 1}),
            (TypeError, "ops", {"ops": "all_reduce"}),
            (ValueError, "unsupported collective op", {"ops": ("all_to_all",)}),
            (TypeError, "dtypes", {"dtypes": _BF16}),
            (ValueError, "unsupported reduction dtype", {"dtypes": (torch.int32,)}),
        ):
            _expect_err(match, lambda _kw=kw: mb.warmup(**_kw), exc)


def test_all_reduce_reference_fp32_accumulation() -> None:
    ranks = [
        torch.full((16,), 1.0, dtype=_BF16),
        *[torch.full((16,), 1e-3, dtype=_BF16) for _ in range(7)],
    ]
    ref = all_reduce_reference(ranks)
    assert ref.dtype is _BF16
    torch.testing.assert_close(ref, torch.full((16,), 1.0078125, dtype=_BF16), rtol=0.0, atol=0.0)
    _expect_err("non-empty", lambda: all_reduce_reference([]))
    _expect_err(
        "input_norm requires residual", lambda: all_reduce_reference(ranks, input_norm=Norm.rms())
    )


# ---------------------------------------------------------------------------
# Live single-GPU concurrent-stream tests (parity, edge cases, timeout, graphs)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("dtype", [_BF16, _FP16, _FP32])
def test_all_reduce_same_device_matches_reference(
    transport: CollectiveTransport, world_size: int, dtype: torch.dtype
) -> None:
    dev, mbs, streams, _bufs, states = _setup_same_device(
        world_size, transport=transport, slot_bytes=4096, num_slots=2, max_blocks=2
    )
    mbs[0].warmup(ops=("all_reduce", "barrier"), dtypes=(dtype,), include_unaligned=True)
    rtol, atol = tolerance(dtype)
    for idx, shape in enumerate(((1, 2304), (1, 1025), (1, 5120))):
        torch.manual_seed(900 + idx * 17 + world_size)
        xs = [torch.randn(shape, dtype=dtype, device=dev) for _ in range(world_size)]
        expected, inplace = all_reduce_reference(xs), idx == 2

        def _step(r: int, _xs: list[torch.Tensor] = xs, _ip: bool = inplace) -> torch.Tensor:
            out = all_reduce(_xs[r], mbs[r], out=_xs[r] if _ip else None)
            barrier(mbs[r])
            return out

        outs = _run_on_streams(dev, streams, _step)
        _assert_all_ok(mbs)
        for r, out_r in enumerate(outs):
            if inplace:
                assert out_r.data_ptr() == xs[r].data_ptr()
            torch.testing.assert_close(out_r, expected, rtol=rtol, atol=atol)
        assert all(int(s[0].item()) == int(states[0][0].item()) for s in states)


@pytest.mark.gpu
@REQUIRES_GPU
def test_all_reduce_misaligned_empty_version_and_mutation_guards() -> None:
    dev, mbs, streams, _bufs, states = _setup_same_device(
        2, transport="p2p_push", slot_bytes=16384, max_blocks=2
    )

    def _check_pair(xs: list[torch.Tensor], cur_mbs: Sequence[CollectiveMailbox]) -> None:
        outs = _run_on_streams(dev, streams, lambda r: all_reduce(xs[r], cur_mbs[r]))
        _assert_all_ok(cur_mbs)
        exp = all_reduce_reference(xs)
        for out_r in outs:
            torch.testing.assert_close(out_r, exp, rtol=1e-2, atol=1e-2)

    torch.manual_seed(707)
    slices = [torch.randn(1040, dtype=_BF16, device=dev)[1:1025] for _ in range(2)]
    assert slices[0].data_ptr() % 16 != 0
    _check_pair(slices, mbs)

    step0 = int(states[0][0].item())
    with torch.inference_mode():
        empty_out = all_reduce(torch.empty((0, 64), dtype=_BF16, device=dev), mbs[0])
    assert (empty_out.shape, int(states[0][0].item())) == ((0, 64), step0)

    _, mb1, _, _bufs1, _ = _setup_same_device(
        2, transport="p2p_push", slot_bytes=4096, max_blocks=1
    )
    for tiny_n in (1, 8, 2304):
        _check_pair([torch.randn((1, tiny_n), dtype=_BF16, device=dev) for _ in range(2)], mb1)

    buf = torch.arange(128, dtype=_FP32, device=dev)
    buf_orig = buf.clone()
    _expect_err(
        "disjoint from tensor or match its exact storage span",
        lambda: all_reduce(buf[:64], mbs[0], out=buf[1:65]),
    )
    torch.testing.assert_close(buf, buf_orig, rtol=0.0, atol=0.0)

    with torch.inference_mode():
        inf_out = torch.full((64,), 7.0, dtype=_FP32, device=dev)
    inf_orig = inf_out.clone()
    _expect_err("InferenceMode", lambda: all_reduce(buf[:64], mbs[0], out=inf_out), RuntimeError)
    torch.testing.assert_close(inf_out, inf_orig, rtol=0.0, atol=0.0)

    weight = torch.randn(64, dtype=_FP32, device=dev, requires_grad=True)
    saved_x = torch.randn(64, dtype=_FP32, device=dev)
    pair = [saved_x, torch.randn(64, dtype=_FP32, device=dev)]
    loss, ver0 = (weight * saved_x).sum(), saved_x._version
    _run_on_streams(
        dev, streams, lambda r: all_reduce(pair[r], mbs[r], out=pair[r]), mode=nullcontext
    )
    assert saved_x._version > ver0
    _expect_err("modified by an inplace operation", loss.backward, RuntimeError)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_all_reduce_canonical_rank_order_exact_for_three_ranks(
    transport: CollectiveTransport,
) -> None:
    dev, mbs, streams, _bufs, _ = _setup_same_device(
        3, transport=transport, slot_bytes=4096, num_slots=2, max_blocks=2
    )
    for shape in ((1, 64), (1, 2048)):
        xs = [torch.full(shape, v, dtype=_FP32, device=dev) for v in (16777216.0, -16777216.0, 1.0)]
        expected = all_reduce_reference(xs)
        outs = _run_on_streams(dev, streams, lambda r, _xs=xs: all_reduce(_xs[r], mbs[r]))
        _assert_all_ok(mbs)
        for r, out_r in enumerate(outs):
            assert torch.equal(out_r, expected), (
                f"rank {r} diverged on {shape}: got {float(out_r.flatten()[0].item())}, "
                f"expected {float(expected.flatten()[0].item())}"
            )


@pytest.mark.gpu
@REQUIRES_GPU
def test_timeout_poison_latch_preserves_out_and_short_circuits_graph() -> None:
    dev, mbs, _streams, _bufs, states = _setup_same_device(
        2, transport="host_mapped", slot_bytes=65536, max_blocks=2, timeout_ns=15_000_000
    )
    x = torch.randn((1, 2304), dtype=_BF16, device=dev)
    sentinel = torch.full_like(x, 3.25)
    out = sentinel.clone()

    for timeout_ns, min_ms in ((0, 0.0), (15_000_000, 10.0)):
        states[0].zero_()
        t0 = time.perf_counter()
        with torch.inference_mode():
            all_reduce(x, mbs[0], out=out, timeout_ns=timeout_ns)
        torch.cuda.synchronize(dev)
        assert (time.perf_counter() - t0) * 1e3 >= min_ms
        assert int(mbs[0].status.item()) == 1
        torch.testing.assert_close(out, sentinel, rtol=0.0, atol=0.0)

    stream, graph = torch.cuda.Stream(device=dev), torch.cuda.CUDAGraph()
    with torch.cuda.device(dev), torch.cuda.graph(graph, stream=stream):
        for _ in range(32):
            all_reduce(x, mbs[0], out=out, timeout_ns=15_000_000)
    t1 = time.perf_counter()
    with torch.cuda.device(dev), torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    assert (time.perf_counter() - t1) * 1e3 < 50.0
    torch.testing.assert_close(out, sentinel, rtol=0.0, atol=0.0)

    states[0].zero_()
    with torch.inference_mode():
        barrier(mbs[0], timeout_ns=0)
    torch.cuda.synchronize(dev)
    assert int(mbs[0].status.item()) == 1


@pytest.mark.gpu
@REQUIRES_GPU
def test_all_reduce_cuda_graph_multi_replay_same_device() -> None:
    dev, mbs, streams, _bufs, states = _setup_same_device(
        2, transport="p2p_push", slot_bytes=65536, num_slots=2, max_blocks=2
    )
    torch.manual_seed(1024)
    xs = [torch.randn((1, 2304), dtype=_BF16, device=dev) for _ in range(2)]
    outs = [torch.empty_like(x) for x in xs]
    _capture_and_replay_ar_graphs(dev, streams, mbs, xs, outs, calls_per_graph=4, replays=10)
    _assert_all_ok(mbs)
    expected = all_reduce_reference(xs)
    for r in range(2):
        assert int(states[r][0].item()) == 1 + 40
        torch.testing.assert_close(outs[r], expected, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@REQUIRES_GPU
def test_mailbox_warmup_eliminates_live_compiles_and_module_loads() -> None:
    """After warmup, varying ranks, shapes, dims, and timeouts compile/load 0 kernels."""
    ws = 3
    dev, mbs, streams, _bufs, states = _setup_same_device(
        ws, transport="p2p_push", slot_bytes=4096, num_slots=2, max_blocks=4
    )
    mbs[0].warmup(ops="all", dtypes=(_BF16, _FP32), include_unaligned=True)
    _assert_states_clean(states)

    with _assert_zero_triton_compiles_and_loads("post-warmup"):
        for dtype, shape, misaligned, t_ns in (
            (_BF16, (1, 16), False, 2_000_000_000),  # single-block, single-tile
            (_BF16, (1, 2304), False, 3_000_000_000),  # multi-block, i64 timeout
            (_FP32, (1, 2048), False, 15_000_000),  # multi-chunk
            (_BF16, (1, 1025), True, 2_000_000_000),  # unaligned tail
        ):
            r0, c0 = shape
            xs = [
                torch.randn((r0, c0 + 2), dtype=dtype, device=dev)[:, 1 : 1 + c0]
                if misaligned
                else torch.randn(shape, dtype=dtype, device=dev)
                for _ in range(ws)
            ]
            _run_on_streams(
                dev,
                streams,
                lambda r, _xs=xs, _t=t_ns: (
                    all_reduce(_xs[r], mbs[r], timeout_ns=_t),
                    barrier(mbs[r], timeout_ns=_t),
                ),
            )

        rs_xs = [torch.randn((ws, 256), dtype=_BF16, device=dev) for _ in range(ws)]
        rs_s = [torch.randn((2, ws * 128), dtype=_BF16, device=dev) for _ in range(ws)]
        ag_u = [torch.randn((1, 19), dtype=_BF16, device=dev) for _ in range(ws)]
        ag_o = [torch.zeros((ws * 2, 128), dtype=torch.int8, device=dev) for _ in range(ws)]
        for r in range(ws):
            ag_o[r][r * 2 : (r + 1) * 2].copy_(
                torch.randint(-64, 64, (2, 128), dtype=torch.int8, device=dev)
            )
        _run_on_streams(
            dev,
            streams,
            lambda r: (
                reduce_scatter(rs_xs[r], mbs[r], dim=0, timeout_ns=3_000_000_000),
                reduce_scatter(rs_s[r], mbs[r], dim=-1, timeout_ns=2_000_000_000),
                all_gather(
                    ag_o[r][r * 2 : (r + 1) * 2],
                    mbs[r],
                    dim=0,
                    out=ag_o[r],
                    timeout_ns=2_000_000_000,
                ),
                all_gather(ag_u[r], mbs[r], dim=-1, timeout_ns=3_000_000_000),
            ),
        )
    _assert_all_ok(mbs)


@pytest.mark.gpu
@REQUIRES_GPU
def test_all_gather_large_slot_bytes_2gib_unaligned_preserves_64bit_capacity() -> None:
    """Valid slot_bytes=2**31 with byte-level unaligned all_gather must not truncate slot_units."""
    dev = torch.device("cuda", SUPPORTED_GPUS[0])
    specs = collective_mailbox_specs(
        2, transport="host_mapped", slot_bytes=1 << 31, num_slots=2, max_blocks=2
    )
    # Start at step=1 so base_step=2 uses slot 0 (slot_base = 0) without allocating 8 GiB VRAM.
    dbs = [torch.empty(4096, dtype=torch.uint8, device=dev) for _ in range(2)]
    fbs = [torch.zeros(specs.flag_shape_per_rank, dtype=torch.int64, device=dev) for _ in range(2)]
    states = [torch.tensor([1, 0, 0], dtype=torch.int64, device=dev) for _ in range(2)]
    d_t = torch.tensor([b.data_ptr() for b in dbs], dtype=torch.int64, device=dev)
    f_t = torch.tensor([b.data_ptr() for b in fbs], dtype=torch.int64, device=dev)
    mbs = [
        CollectiveMailbox(
            rank=r,
            device=dev,
            data_ptrs=d_t,
            flag_ptrs=f_t,
            state=states[r],
            specs=specs,
            allow_unvalidated=True,
        )
        for r in range(2)
    ]
    xs = [torch.arange(s, s + 13, dtype=torch.uint8, device=dev) for s in (1, 101)]
    outs = [torch.full((26,), 255, dtype=torch.uint8, device=dev) for _ in range(2)]
    _run_on_streams(
        dev,
        [torch.cuda.Stream(device=dev) for _ in range(2)],
        lambda r: all_gather(xs[r], mbs[r], dim=0, out=outs[r]),
    )
    _assert_all_ok(mbs)
    expected = torch.cat(xs, dim=0)
    assert all(int(states[r][0].item()) == 2 and torch.equal(outs[r], expected) for r in range(2))


@pytest.mark.gpu
@REQUIRES_GPU
def test_mailbox_warmup_only_preloads_fused_all_reduce_and_prepare_without_launches() -> None:
    """warmup_only() preloads fused all_reduce & prepare_input with zero launches/mutations."""
    hidden = 512
    dev, mbs, streams, _bufs, states = _setup_same_device(
        2, transport="p2p_push", slot_bytes=64 * 1024, num_slots=2, max_blocks=2
    )
    torch.manual_seed(444)

    def _r(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=_BF16, device=dev)

    nw, w_dense = _r(hidden), _r(32, hidden) * 0.05
    w1 = ConvRotInt8Tensor.from_hp(w_dense, group_size=256)
    w2 = ConvRotInt8Tensor.from_hp(_r(48, hidden) * 0.05, group_size=256)
    n_off, n_plain = Norm.rms(nw, eps=1e-5, weight_offset=1.0), Norm.rms(nw, eps=1e-5)

    x1, gate1 = _r(1, hidden), _r(1, hidden)
    sentinels = tuple(
        torch.full((r, hidden), v, dtype=_BF16, device=dev)
        for r, v in ((1, 2.5), (1, -3.5), (1, 4.25), (3, -1.75))
    )
    res_p, out_p, norm_p, pref_p = probes = tuple(s.clone() for s in sentinels)
    ver0 = tuple(t._version for t in probes)

    def _call_fused(
        x: torch.Tensor,
        mb: CollectiveMailbox,
        res4: Sequence[torch.Tensor],
        n_out: torch.Tensor,
        g_norm: Norm,
        *,
        out: torch.Tensor | None = None,
        t_ns: int | None = None,
        run_gemm: bool = True,
    ) -> Any:
        t_ar: dict[str, Any] = {} if t_ns is None else {"timeout_ns": t_ns}
        t_pi: dict[str, Any] = {} if t_ns is None else {"collective_timeout_ns": t_ns}
        ar_out = all_reduce(x, mb, out=out, residual=res4[0], norm=g_norm, **t_ar)
        prep = prepare_input(
            x, w1, residual=res4[1], norm=n_off, norm_out=n_out, mailbox=mb, **t_pi
        )
        lp_f = linear_projections(x, [w1, w2], residual=res4[2], norm=n_plain, mailbox=mb)
        lp_m = linear_projections(x, [w_dense, w1], residual=res4[3], norm=n_plain, mailbox=mb)
        return ar_out, linear(prep, w1) if run_gemm else None, lp_f, lp_m

    with mbs[0].warmup_only(), torch.no_grad():
        g1_norm = Norm.rms(nw, eps=1e-5, weight_offset=1.0).gated(gate1, gate_type="silu")
        _, _, lp_fused, lp_mixed = _call_fused(
            x1, mbs[0], (res_p,) * 4, norm_p, g1_norm, out=out_p, run_gemm=False
        )
        all_reduce(_r(3, hidden), mbs[0], residual=pref_p, norm=n_plain)
    assert tuple(t.shape for t in lp_fused) == ((1, 32), (1, 48))
    assert tuple(t.shape for t in lp_mixed) == ((1, 32), (1, 32))
    _assert_states_clean(states)
    assert all(torch.equal(p, s) for p, s in zip(probes, sentinels, strict=True))
    assert tuple(t._version for t in probes) == ver0

    xs, gates, res_base = (
        [_r(2, hidden) for _ in range(2)],
        [_r(2, hidden) for _ in range(2)],
        _r(2, hidden),
    )
    res_ranks = [[res_base.clone() for _ in range(4)] for _ in range(2)]
    norm_outs = [torch.empty_like(res_base) for _ in range(2)]
    gated_norm = Norm.rms(nw, eps=1e-5, weight_offset=1.0).gated(gates[0], gate_type="silu")
    with torch.inference_mode():
        linear_projections(xs[0], [w_dense, w1, w2])
        linear(prepare_input(xs[0], w1), w1)

    with _assert_zero_triton_compiles_and_loads("post-warmup fused"):
        live_outs = _run_on_streams(
            dev,
            streams,
            lambda r: _call_fused(
                xs[r], mbs[r], res_ranks[r], norm_outs[r], gated_norm, t_ns=3_000_000_000
            ),
        )
    _assert_all_ok(mbs)
    exp_ar = all_reduce_reference(xs, residual=res_base, norm=gated_norm)
    for ar_out, prep_y, _, _ in live_outs:
        torch.testing.assert_close(ar_out, exp_ar, rtol=1e-2, atol=1e-2)
        assert prep_y is not None


@pytest.mark.gpu
@REQUIRES_GPU
def test_cold_process_same_device_concurrent_launch() -> None:
    """Fresh process single-op cold launch (no warmup) and warmed multi-op pipeline both pass."""
    script = f"""
import threading, torch, triton.knobs as tk
from piper_kernels.ops import Norm, prepare_input
from piper_kernels.collectives import (
    CollectiveMailbox as Mb, all_gather, all_reduce, barrier,
    collective_mailbox_specs, reduce_scatter,
)
from piper_kernels.collectives._collectives.reference import all_reduce_reference
from piper_kernels.weights import ConvRotInt8Tensor

dev, bf16, i64 = torch.device("cuda", {SUPPORTED_GPUS[0]}), torch.bfloat16, torch.int64
for w in (2, 4):
    sp = collective_mailbox_specs(w, transport="p2p_push", slot_bytes=4096, max_blocks=2)
    dbs = [torch.empty(sp.data_bytes_per_rank, dtype=torch.uint8, device=dev) for _ in range(w)]
    fbs = [torch.zeros(sp.flag_shape_per_rank, dtype=i64, device=dev) for _ in range(w)]
    sts = [torch.zeros(sp.state_shape, dtype=i64, device=dev) for _ in range(w)]
    dt = torch.tensor([b.data_ptr() for b in dbs], dtype=i64, device=dev)
    ft = torch.tensor([b.data_ptr() for b in fbs], dtype=i64, device=dev)
    mbs = [
        Mb(rank=r, device=dev, data_ptrs=dt, flag_ptrs=ft, state=sts[r], specs=sp,
           allow_unvalidated=True) for r in range(w)
    ]
    torch.manual_seed(441 + w)
    xs = [torch.randn((w, 576), dtype=bf16, device=dev) for _ in range(w)]
    expected, streams = all_reduce_reference(xs), [torch.cuda.Stream(device=dev) for _ in range(w)]

    def _run_concurrent(fn):
        torch.cuda.synchronize(dev)
        errors, start = [], threading.Barrier(w)
        def _w(r):
            try:
                start.wait()
                with torch.cuda.device(dev), torch.cuda.stream(streams[r]), torch.inference_mode():
                    fn(r)
                streams[r].synchronize()
            except BaseException as exc: errors.append(exc)
        ts = [threading.Thread(target=_w, args=(r,)) for r in range(w)]
        for t in ts: t.start()
        for t in ts: t.join()
        assert not errors, errors

    # 1. Cold single-op concurrent launch WITHOUT calling warmup() (exact #441 repro).
    outs = [None] * w
    _run_concurrent(lambda r: outs.__setitem__(r, all_reduce(xs[r], mbs[r])))
    assert all(int(mbs[r].status.item()) == 0 for r in range(w)), "cold all_reduce timed out"
    for r in range(w): torch.testing.assert_close(outs[r], expected, rtol=1e-2, atol=1e-2)

    # 2. Warmed multi-op pipelined chain (all_reduce -> reduce_scatter -> all_gather -> barrier).
    mbs[0].warmup(ops="all", dtypes=(bf16,))
    pipe_outs = [None] * w
    def _pipeline(r):
        pipe_outs[r] = all_reduce(xs[r], mbs[r])
        all_gather(reduce_scatter(xs[r], mbs[r], dim=0), mbs[r], dim=0)
        barrier(mbs[r])
    _run_concurrent(_pipeline)
    assert all(int(mbs[r].status.item()) == 0 for r in range(w)), "pipelined timed out"
    for r in range(w): torch.testing.assert_close(pipe_outs[r], expected, rtol=1e-2, atol=1e-2)

    # 3. Warmed fused all_reduce + mailbox prepare_input decode chain via warmup_only().
    if w == 2:
        nw = torch.ones((576,), dtype=bf16, device=dev)
        w_hp = torch.randn((32, 576), dtype=bf16, device=dev) * 0.05
        w_i8 = ConvRotInt8Tensor.from_hp(w_hp, group_size=64)
        res_f = [torch.zeros((1, 576), dtype=bf16, device=dev) for _ in range(w)]
        x_f = [xs[r][:1].contiguous() for r in range(w)]
        def _fused(r):
            all_reduce(x_f[r], mbs[r], residual=res_f[r], norm=Norm.rms(nw))
            prepare_input(x_f[r], w_i8, residual=res_f[r], norm=Norm.rms(nw), mailbox=mbs[r])
        with mbs[0].warmup_only(), torch.inference_mode(): _fused(0)
        fc = [0, 0]
        tk.runtime.jit_post_compile_hook = lambda *_a, **_k: fc.__setitem__(0, fc[0] + 1)
        tk.runtime.kernel_load_start_hook = lambda *_a, **_k: fc.__setitem__(1, fc[1] + 1)
        _run_concurrent(_fused)
        tk.runtime.jit_post_compile_hook = tk.runtime.kernel_load_start_hook = None
        assert fc == [0, 0], f"expected 0 cold fused compiles/loads, got {{fc}}"
        assert all(int(mbs[r].status.item()) == 0 for r in range(w))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False, timeout=60
    )
    assert proc.returncode == 0, f"cold subprocess failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# Live multi-GPU hardware tests (real cross-device P2P & mapped pinned host)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@REQUIRES_MULTI_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_all_reduce_multi_gpu_hardware_parity_and_graph(
    transport: CollectiveTransport,
) -> None:
    devs = [torch.device("cuda", SUPPORTED_GPUS[0]), torch.device("cuda", SUPPORTED_GPUS[1])]
    with multi_gpu_mailboxes(devs, transport, num_slots=2) as mbs:
        for mb in mbs:
            mb.warmup(
                ops=("all_reduce", "barrier"), dtypes=(_BF16, _FP16, _FP32), include_unaligned=True
            )
        for shape, dtype, inplace in (
            ((1, 2304), _BF16, False),
            ((1, 5120), _FP16, True),
            ((1, 1025), _BF16, False),
            ((256, 2048), _BF16, False),
            ((1, 4096), _FP32, True),
        ):
            torch.manual_seed(2026)
            xs = [torch.randn(shape, dtype=dtype, device=devs[r]) for r in range(2)]
            expected = all_reduce_reference(xs)
            outs: list[torch.Tensor | None] = [None, None]

            def _eager_rank(
                r: int,
                _xs: list[torch.Tensor] = xs,
                _outs: list[torch.Tensor | None] = outs,
                _ip: bool = inplace,
            ) -> None:
                with torch.inference_mode():
                    _outs[r] = all_reduce(_xs[r], mbs[r], out=_xs[r] if _ip else None)
                    barrier(mbs[r])
                torch.cuda.synchronize(devs[r])

            run_parallel(_eager_rank, 2)
            _assert_all_ok(mbs)
            rtol, atol = tolerance(dtype)
            for out_r in outs:
                assert out_r is not None
                torch.testing.assert_close(out_r.cpu(), expected.cpu(), rtol=rtol, atol=atol)

        streams = [torch.cuda.Stream(device=d) for d in devs]

        xs = [torch.randn((1, 2304), dtype=_BF16, device=devs[r]) for r in range(2)]
        outs_g = [torch.empty_like(x) for x in xs]
        _capture_and_replay_ar_graphs(
            devs, streams, mbs, xs, outs_g, calls_per_graph=10, replays=10
        )
        _assert_all_ok(mbs)
        expected = all_reduce_reference(xs)
        for out_r in outs_g:
            torch.testing.assert_close(out_r.cpu(), expected.cpu(), rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("rows", [2, 3], ids=["fused-decode", "chunked-fallback"])
def test_all_reduce_and_prepare_input_sandwich_input_norm_single_gpu(rows: int) -> None:
    """Verify fused decode and chunked fallback sandwich input_norm across collective ops."""
    hidden = 512
    dev, mbs, streams, _bufs, _ = _setup_same_device(
        2, transport="p2p_push", slot_bytes=64 * 1024, num_slots=2, max_blocks=2
    )
    torch.manual_seed(2500 + rows)

    def _r(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=_BF16, device=dev)

    xs, res_base = [_r(rows, hidden) for _ in range(2)], _r(rows, hidden)
    in_w, out_w = _r(hidden), _r(hidden)
    in_cfg = Norm.rms(in_w, eps=1e-5, weight_offset=1.0)
    sw_kw: dict[str, Any] = {
        "input_norm": in_cfg,
        "norm": Norm.rms(out_w, eps=1e-6, weight_offset=1.0),
    }
    w_hp = _r(32, hidden) * 0.05
    w_i8 = ConvRotInt8Tensor.from_hp(w_hp, group_size=256)

    def _call_sandwich(
        x: torch.Tensor,
        mb: CollectiveMailbox,
        res4: Sequence[torch.Tensor],
        n_out: torch.Tensor,
        *,
        run_gemm: bool = True,
    ) -> Any:
        ar_out = all_reduce(x, mb, residual=res4[0], **sw_kw)
        ar_only = all_reduce(x, mb, out=res4[1], residual=res4[1], input_norm=in_cfg)
        prep = prepare_input(x, w_i8, residual=res4[2], norm_out=n_out, mailbox=mb, **sw_kw)
        lp_y = linear_projections(x, [w_hp, w_i8], residual=res4[3], mailbox=mb, **sw_kw)
        return ar_out, ar_only, linear(prep, w_i8) if run_gemm else None, lp_y

    res_p, norm_p = res_base.clone(), torch.empty_like(res_base)
    with mbs[0].warmup_only(), torch.inference_mode():
        _call_sandwich(xs[0], mbs[0], (res_p,) * 4, norm_p, run_gemm=False)
    assert torch.equal(res_p, res_base)
    with torch.inference_mode():
        norm(
            xs[0],
            Norm.rms(out_w, eps=1e-6, weight_offset=1.0),
            residual=res_base.clone(),
            input_norm=in_cfg,
        )
        linear_projections(xs[0], [], residual=res_base.clone(), input_norm=in_cfg)
        linear(
            prepare_input(xs[0], w_i8, residual=res_base.clone(), norm_out=norm_p, **sw_kw), w_i8
        )
        linear_projections(xs[0], [w_hp, w_i8], residual=res_base.clone(), **sw_kw)
    torch.cuda.synchronize(dev)

    res_ranks = [[res_base.clone() for _ in range(4)] for _ in range(2)]
    norm_outs = [torch.empty_like(res_base) for _ in range(2)]
    with capture_triton_launches() as launches:
        results = _run_on_streams(
            dev, streams, lambda r: _call_sandwich(xs[r], mbs[r], res_ranks[r], norm_outs[r])
        )
    fused_k = (
        "collective_all_reduce_fused_rows_kernel",
        "convrot_int8_all_reduce_norm_rotate_quantize_rows_kernel",
    )
    chunk_k = (
        "collective_chunked_kernel",
        "norm_kernel",
        "convrot_int8_norm_rotate_quantize_rows_kernel",
    )
    assert all(k in launches for k in (fused_k if rows == 2 else chunk_k)), launches

    _assert_all_ok(mbs)
    exp_res = all_reduce_reference(xs, residual=res_base, input_norm=in_cfg)
    exp_normed = all_reduce_reference(xs, residual=res_base, **sw_kw)
    exp_i8, exp_dense = (
        linear(prepare_input(exp_normed, w_i8), w_i8),
        torch.nn.functional.linear(exp_normed, w_hp),
    )
    for r, (ar_out, ar_only, prep_y, lp_y) in enumerate(results):
        assert ar_only is res_ranks[r][1]
        assert prep_y is not None
        for got, exp, tol in (
            *((g, exp_res, 1e-2) for g in res_ranks[r]),
            (ar_out, exp_normed, 1e-2),
            (norm_outs[r], exp_normed, 1e-2),
            (prep_y, exp_i8, 2e-2),
            (lp_y[0], exp_dense, 2e-2),
            (lp_y[1], exp_i8, 2e-2),
        ):
            torch.testing.assert_close(got, exp, rtol=tol, atol=tol)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("rows", [4, 6], ids=["fused-decode", "chunked-fallback"])
@pytest.mark.parametrize("mode", ["adaln-indexed", "adaln-bcast-sandwich"])
def test_all_reduce_prepare_input_layernorm_and_adaln_single_gpu(rows: int, mode: str) -> None:
    """Verify mailbox-fused LayerNorm, indexed/broadcast AdaLN, and sandwich input_norm=layer."""
    hidden = 512
    dev, mbs, streams, _bufs, _ = _setup_same_device(
        2, transport="p2p_push", slot_bytes=64 * 1024, num_slots=2, max_blocks=4
    )
    torch.manual_seed(2600 + rows * 10 + (1 if mode == "adaln-indexed" else 2))

    def _r(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=_BF16, device=dev)

    x_shape = (rows, hidden) if mode == "adaln-indexed" else (2, rows // 2, hidden)
    xs = [_r(*x_shape) * 0.5 + 8.0 for _ in range(2)]
    res_base = _r(*x_shape) * 0.5
    nw, nb = _r(hidden) * 0.3 + 1.0, _r(hidden) * 0.2
    in_cfg: Norm | None = None
    if mode == "adaln-indexed":
        scale, shift = _r(3, hidden) * 0.3, _r(3, hidden) * 0.2
        idx = torch.tensor([-1, 0, 2, 1, -2, 0][:rows], device=dev, dtype=torch.int32)
        out_norm = Norm.layer(nw, nb, eps=1e-5).modulated(scale, shift, indices=idx)
    else:
        in_cfg = Norm.layer(_r(hidden) * 0.2 + 1.0, _r(hidden) * 0.1, eps=1e-5)
        scale, shift = _r(2, 1, hidden) * 0.3, _r(2, 1, hidden) * 0.2
        out_norm = Norm.layer(nw, nb, eps=1e-5).modulated(scale, shift)
    kw: dict[str, Any] = {"input_norm": in_cfg, "norm": out_norm}
    w_hp = _r(32, hidden) * 0.05
    w_i8 = ConvRotInt8Tensor.from_hp(w_hp, group_size=256)

    def _call(
        x: torch.Tensor,
        mb: CollectiveMailbox,
        res3: Sequence[torch.Tensor],
        n_out: torch.Tensor,
        *,
        run_gemm: bool = True,
    ) -> Any:
        ar_y = all_reduce(x, mb, residual=res3[0], **kw)
        prep = prepare_input(x, w_i8, residual=res3[1], norm_out=n_out, mailbox=mb, **kw)
        lp_y = linear_projections(x, [w_hp, w_i8], residual=res3[2], mailbox=mb, **kw)
        return ar_y, linear(prep, w_i8) if run_gemm else None, lp_y

    res_p, norm_p = res_base.clone(), torch.empty_like(res_base)
    with mbs[0].warmup_only(), torch.inference_mode():
        _call(xs[0], mbs[0], (res_p, res_p, res_p), norm_p, run_gemm=False)
    assert torch.equal(res_p, res_base)
    with torch.inference_mode():
        linear(prepare_input(xs[0], w_i8, residual=res_base.clone(), norm_out=norm_p, **kw), w_i8)
        linear_projections(xs[0], [w_hp, w_i8], residual=res_base.clone(), **kw)
    torch.cuda.synchronize(dev)

    res_ranks = [[res_base.clone(), res_base.clone(), res_base.clone()] for _ in range(2)]
    norm_outs = [torch.empty_like(res_base) for _ in range(2)]
    with capture_triton_launches() as launches:
        results = _run_on_streams(
            dev, streams, lambda r: _call(xs[r], mbs[r], res_ranks[r], norm_outs[r])
        )
    if rows == 4:
        assert "collective_all_reduce_fused_rows_kernel" in launches, launches
        assert "convrot_int8_all_reduce_norm_rotate_quantize_rows_kernel" in launches, launches
    else:
        assert "collective_chunked_kernel" in launches, launches
        assert "convrot_int8_norm_rotate_quantize_rows_kernel" in launches, launches

    _assert_all_ok(mbs)
    exp_res = res_base.clone()
    exp_normed = norm(
        (xs[0].float() + xs[1].float()).to(_BF16), out_norm, residual=exp_res, input_norm=in_cfg
    )
    exp_ar_ref = all_reduce_reference(xs, residual=res_base, input_norm=in_cfg, norm=out_norm)
    exp_i8, exp_dense = (
        linear(prepare_input(exp_normed, w_i8), w_i8),
        torch.nn.functional.linear(exp_normed, w_hp),
    )
    for r, (ar_y, prep_y, lp_y) in enumerate(results):
        assert prep_y is not None
        for got, exp, tol in (
            (res_ranks[r][0], exp_res, 1e-2),
            (res_ranks[r][1], exp_res, 1e-2),
            (res_ranks[r][2], exp_res, 1e-2),
            (ar_y, exp_ar_ref, 2e-2),
            (norm_outs[r], exp_normed, 2e-2),
            (prep_y, exp_i8, 2e-2),
            (lp_y[0], exp_dense, 2e-2),
            (lp_y[1], exp_i8, 2e-2),
        ):
            torch.testing.assert_close(got, exp, rtol=tol, atol=tol)


@pytest.mark.gpu
@REQUIRES_GPU
def test_all_reduce_decode_fallbacks_and_strided_affine_single_gpu() -> None:
    """Verify decode-shape 2-D grouped / uncollapsible mod fallbacks and non-unit affine strides."""
    hidden = 256
    dev, mbs, streams, _bufs, _ = _setup_same_device(
        2, transport="p2p_push", slot_bytes=64 * 1024, num_slots=2, max_blocks=4
    )
    torch.manual_seed(2701)

    def _r(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=_BF16, device=dev)

    xs = [_r(2, 2, hidden) * 0.5 + 4.0 for _ in range(2)]
    res_base = _r(2, 2, hidden) * 0.5
    # 1) Decode-shape fallbacks: 2-D grouped LayerNorm and mismatched broadcast scale/shift.
    grp_norm = Norm.layer(_r(2, hidden) * 0.2 + 1.0, _r(2, hidden) * 0.1, eps=1e-5)
    mis_norm = Norm.layer().modulated(_r(2, 1, hidden) * 0.2, _r(1, 2, hidden) * 0.2)
    for spec in (grp_norm, mis_norm):
        out_p, res_p = _r(2, 2, hidden), res_base.clone()
        out_snap = out_p.clone()
        with mbs[0].warmup_only(), torch.inference_mode():
            all_reduce(xs[0], mbs[0], out=out_p, residual=res_p, norm=spec)
        assert torch.equal(out_p, out_snap)
        assert torch.equal(res_p, res_base)
        outs = [torch.empty_like(res_base) for _ in range(2)]
        res_ranks = [res_base.clone() for _ in range(2)]
        with capture_triton_launches() as launches:
            _run_on_streams(
                dev,
                streams,
                lambda r, _s=spec, _o=outs, _rr=res_ranks: all_reduce(
                    xs[r], mbs[r], out=_o[r], residual=_rr[r], norm=_s
                ),
            )
        assert "collective_chunked_kernel" in launches
        assert "collective_all_reduce_fused_rows_kernel" not in launches
        _assert_all_ok(mbs)
        exp = all_reduce_reference(xs, residual=res_base, norm=spec)
        for r in range(2):
            torch.testing.assert_close(outs[r], exp, rtol=2e-2, atol=2e-2)

    # 2) Non-unit-stride affine weight/bias still hits the fused decode kernel cleanly.
    sw_norm = Norm.layer(_r(hidden * 2)[::2] * 0.2 + 1.0, _r(hidden * 2)[::2] * 0.1, eps=1e-5)
    with capture_triton_launches() as fused_launches:
        fused_outs = _run_on_streams(
            dev, streams, lambda r: all_reduce(xs[r], mbs[r], norm=sw_norm)
        )
    assert "collective_all_reduce_fused_rows_kernel" in fused_launches
    _assert_all_ok(mbs)
    exp_sw = all_reduce_reference(xs, norm=sw_norm)
    for out_r in fused_outs:
        torch.testing.assert_close(out_r, exp_sw, rtol=2e-2, atol=2e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not rdna4_available(), reason="requires AMD RDNA4 GPU")
def test_all_reduce_prepare_input_rdna4_wave_cliff_keeps_warp32() -> None:
    """Fused all_reduce + prepare_input keeps warp32 (16 warps) on RDNA4 wave-cliff row counts."""
    # Simulate a 16-WGP RDNA4 GPU (gfx1200) in a fresh process where rows=64, block_k=4096
    # hits 64 * 16 == 1024 == 16 * 64 waves (rdna4_wave32_grid_x(64, 16, num_wgps=16) == 65 != 64).
    script = f"""
import json
from pathlib import Path
import threading
import torch
import triton
from piper_kernels.collectives import CollectiveMailbox as Mb, collective_mailbox_specs
from piper_kernels.collectives._collectives.reference import all_reduce_reference
from piper_kernels.ops import prepare_input
from piper_kernels.weights import ConvRotInt8Tensor

_orig_props = torch.cuda.get_device_properties
class _Props16Wgp:
    def __init__(self, real):
        self._real = real
        self.multi_processor_count = 16
    def __getattr__(self, name):
        return getattr(self._real, name)
torch.cuda.get_device_properties = lambda dev=None: _Props16Wgp(_orig_props(dev))

dev, bf16, i64 = torch.device("cuda", {SUPPORTED_GPUS[0]}), torch.bfloat16, torch.int64
rows, hidden = 64, 4096
sp = collective_mailbox_specs(
    2, transport="p2p_push", slot_bytes=rows * hidden * 2, num_slots=2, max_blocks=rows
)
dbs = [torch.empty(sp.data_bytes_per_rank, dtype=torch.uint8, device=dev) for _ in range(2)]
fbs = [torch.zeros(sp.flag_shape_per_rank, dtype=i64, device=dev) for _ in range(2)]
sts = [torch.zeros(sp.state_shape, dtype=i64, device=dev) for _ in range(2)]
dt = torch.tensor([b.data_ptr() for b in dbs], dtype=i64, device=dev)
ft = torch.tensor([b.data_ptr() for b in fbs], dtype=i64, device=dev)
mbs = [
    Mb(rank=r, device=dev, data_ptrs=dt, flag_ptrs=ft, state=sts[r], specs=sp,
       allow_unvalidated=True)
    for r in range(2)
]
torch.manual_seed(2801)
xs = [torch.randn((rows, hidden), dtype=bf16, device=dev) for _ in range(2)]
w_i8 = ConvRotInt8Tensor.from_hp(
    torch.randn((32, hidden), dtype=bf16, device=dev) * 0.05, group_size=256
)

kernel_name = "convrot_int8_all_reduce_norm_rotate_quantize_rows_kernel"
loaded = []
def _on_load(_mod, _fn, name, metadata_group, _hash):
    if name == kernel_name:
        loaded.append(dict(metadata_group))

triton.knobs.runtime.kernel_load_end_hook.add(_on_load)
try:
    with mbs[0].warmup_only(), torch.inference_mode():
        prepare_input(xs[0], w_i8, mailbox=mbs[0])
finally:
    triton.knobs.runtime.kernel_load_end_hook.remove(_on_load)
torch.cuda.synchronize(dev)

assert len(loaded) == 1, loaded
meta_path = next(Path(p) for k, p in loaded[0].items() if k.endswith(".json"))
amdgcn_path = next(Path(p) for k, p in loaded[0].items() if k.endswith(".amdgcn"))
meta = json.loads(meta_path.read_text(encoding="utf-8"))
amdgcn = amdgcn_path.read_text(encoding="utf-8")
assert meta["num_warps"] == 16, meta
assert "ds_bpermute_b32" in amdgcn

launches = []
def _on_launch(metadata):
    data = metadata.get() if callable(getattr(metadata, "get", None)) else metadata
    if isinstance(data, dict) and "name" in data:
        launches.append(str(data["name"]))

streams = [torch.cuda.Stream(device=dev) for _ in range(2)]
outs = [None, None]
errors = []
start = threading.Barrier(2)
def _worker(r):
    try:
        start.wait()
        with torch.cuda.device(dev), torch.cuda.stream(streams[r]), torch.inference_mode():
            outs[r] = prepare_input(xs[r], w_i8, mailbox=mbs[r])
        streams[r].synchronize()
    except BaseException as exc:
        errors.append(exc)

triton.knobs.runtime.launch_enter_hook.add(_on_launch)
try:
    ts = [threading.Thread(target=_worker, args=(r,)) for r in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
finally:
    triton.knobs.runtime.launch_enter_hook.remove(_on_launch)

assert not errors, errors
assert all(int(mb.status.item()) == 0 for mb in mbs)
assert launches.count(kernel_name) == 2, launches

ref_prep = prepare_input(all_reduce_reference(xs), w_i8)
for out_r in outs:
    torch.testing.assert_close(out_r.scale, ref_prep.scale, rtol=1e-2, atol=1e-2)
    assert (out_r.data.int() - ref_prep.data.int()).abs().max().item() <= 1
"""
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False, timeout=90
    )
    assert proc.returncode == 0, f"wave-cliff subprocess failed:\n{proc.stdout}\n{proc.stderr}"
