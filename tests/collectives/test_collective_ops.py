"""Contract, single-GPU, and 2-GPU tests for SP/TP/EP collective ops."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import pytest
import torch
from _accelerators import mock_cuda_target
from torch._subclasses.fake_tensor import FakeTensorMode

from piper_kernels.collectives import (
    CollectiveMailbox,
    CollectiveTransport,
    all_gather,
    all_reduce,
    barrier,
    collective_mailbox_specs,
    reduce_scatter,
)
from piper_kernels.collectives._collectives.reference import (
    all_gather_reference,
    all_reduce_reference,
    reduce_scatter_reference,
)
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


def _setup_same_device(
    world_size: int, **kw: Any
) -> tuple[
    torch.device,
    list[CollectiveMailbox],
    list[torch.cuda.Stream],
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    dev = torch.device("cuda", SUPPORTED_GPUS[0])
    mbs, dbs, fbs, states = create_same_device_mailboxes(dev, world_size, **kw)
    return dev, mbs, [torch.cuda.Stream(device=dev) for _ in range(world_size)], dbs, fbs, states


def _sample(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, seed: int
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if dtype is torch.bool:
        return (torch.randint(0, 2, shape, generator=gen, dtype=torch.int8) != 0).to(device)
    if dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        low, high = (0, 127) if dtype is torch.uint8 else (-64, 64)
        return torch.randint(low, high, shape, generator=gen, dtype=dtype).to(device)
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return torch.randn(shape, generator=gen, dtype=_FP32).to(device=device, dtype=dtype)
    return torch.randn(shape, generator=gen, dtype=dtype).to(device)


def _misaligned_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous copy shifted by one element so ``data_ptr() % 16 != 0``."""
    backing = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device)
    view = backing[1 : 1 + tensor.numel()].view(tensor.shape)
    view.copy_(tensor)
    assert view.data_ptr() % 16 != 0
    return view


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


def _assert_timeout_preserves_buffers(
    device: torch.device,
    mailbox: CollectiveMailbox,
    flag_bufs: Sequence[torch.Tensor],
    state: torch.Tensor,
    sentinels: Sequence[torch.Tensor],
    fn: Callable[[list[torch.Tensor]], object],
) -> list[torch.Tensor]:
    for fb in flag_bufs:
        fb.zero_()
    state.zero_()
    probes = [s.clone() for s in sentinels]
    with torch.inference_mode():
        fn(probes)
    torch.cuda.synchronize(device)
    assert int(mailbox.status.item()) == 1
    assert all(torch.equal(p, s) for p, s in zip(probes, sentinels, strict=True))
    return probes


def _capture_and_replay_two_gpu_steps(
    devs: Sequence[torch.device],
    chain_fn: Callable[[int], None],
    in_bufs: Sequence[Sequence[torch.Tensor]],
    steps: int,
    make_step_cpu: Callable[[int], Sequence[Any]],
    check_steps: set[int],
    on_check: Callable[[Sequence[Any]], None],
) -> None:
    streams = [torch.cuda.Stream(device=d) for d in devs]
    _run_on_streams(devs, streams, chain_fn)
    graphs = [torch.cuda.CUDAGraph() for _ in range(2)]
    for r in range(2):
        with (
            torch.cuda.device(devs[r]),
            torch.cuda.graph(graphs[r], stream=streams[r]),
            torch.inference_mode(),
        ):
            chain_fn(r)
    start_bar = threading.Barrier(2)
    for step in range(steps):
        step_cpu = make_step_cpu(step)
        for r in range(2):
            for dsts, src in zip(in_bufs, step_cpu, strict=True):
                dsts[r].copy_(src[r] if isinstance(src, list) else src)
            torch.cuda.synchronize(devs[r])
        _run_on_streams(
            devs, streams, lambda r: graphs[r].replay(), mode=nullcontext, start_bar=start_bar
        )
        if step in check_steps:
            on_check(step_cpu)


# ---------------------------------------------------------------------------
# Portable reference & boundary validation tests (FakeTensor / CPU)
# ---------------------------------------------------------------------------


def test_reference_oracles_basic_and_errors() -> None:
    torch.manual_seed(7)
    xs = [torch.randn((4, 6), dtype=_BF16) for _ in range(2)]
    ar = all_reduce_reference(xs)
    for dim, shard_shape in ((0, (2, 6)), (-1, (4, 3))):
        rs = reduce_scatter_reference(xs, dim=dim)
        assert (len(rs), tuple(rs[0].shape)) == (2, shard_shape)
        torch.testing.assert_close(torch.cat(rs, dim=dim), ar)
    ag = all_gather_reference(xs, dim=-1)
    assert (tuple(ag.shape), torch.equal(ag, torch.cat(xs, dim=-1))) == ((4, 12), True)
    _expect_err("divisible", lambda: reduce_scatter_reference([torch.randn(3), torch.randn(3)]))


def test_collective_ops_validation_with_fake_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    dev, i64 = torch.device("cuda", 0), torch.int64
    mock_cuda_target(monkeypatch, (12, 0))
    with FakeTensorMode():

        def _e(*shape: int, dtype: torch.dtype = _BF16, **kw: Any) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, device=dev, **kw)

        specs = collective_mailbox_specs(2, transport="host_mapped")
        mb = CollectiveMailbox(
            rank=0,
            device=dev,
            data_ptrs=_e(2, dtype=i64),
            flag_ptrs=_e(2, dtype=i64),
            state=_e(*specs.state_shape, dtype=i64),
            specs=specs,
            allow_unvalidated=True,
        )
        x, xf, res, w, proj = _e(4, 8), _e(2, 64), _e(2, 64), _e(64), _e(32, 64)
        nw = Norm.rms(w)

        def _ar(t: torch.Tensor = xf, **kw: Any) -> torch.Tensor:
            return all_reduce(t, mb, **kw)

        def _pi(t: torch.Tensor = xf, w_: torch.Tensor = proj, **kw: Any) -> Any:
            return prepare_input(t, w_, **kw)

        _expect_err(
            "does not support autograd",
            lambda: reduce_scatter(_e(4, 8, requires_grad=True), mb),
            RuntimeError,
        )
        for match, fn in (
            ("divisible", lambda: reduce_scatter(_e(3, 8), mb)),
            ("out of range", lambda: reduce_scatter(x, mb, dim=2)),
            ("dtype", lambda: reduce_scatter(_e(4, 8, dtype=torch.int32), mb)),
            ("out must have shape", lambda: reduce_scatter(x, mb, out=_e(4, 8))),
            ("at least 1 dimension", lambda: all_gather(_e(), mb)),
            (
                "not supported for byte-copy",
                lambda: all_gather(_e(4, 8, dtype=torch.complex64), mb),
            ),
            ("out must have shape", lambda: all_gather(x, mb, dim=-1, out=_e(8, 8))),
            ("ndim >= 1", lambda: _ar(_e(), norm=Norm.rms(eps=1e-5))),
            ("weight_offset requires weight", lambda: Norm.rms(weight_offset=1.0)),
            ("eps must be non-negative", lambda: Norm.rms(eps=-1e-5)),
            ("gate_type", lambda: Norm.rms(w).gated(x, gate_type="gelu")),  # type: ignore[arg-type]
            ("must have shape", lambda: _ar(norm=Norm.layer(_e(32)))),
            ("must have shape", lambda: _ar(norm=Norm.rms(_e(32)))),
            ("disjoint from residual", lambda: _ar(residual=res, norm=nw, out=res)),
            ("norm_out requires norm", lambda: _pi(norm_out=_e(2, 64))),
            ("collective_timeout_ns requires mailbox", lambda: _pi(collective_timeout_ns=1000)),
            (
                "collective_timeout_ns requires mailbox",
                lambda: linear_projections(xf, [proj], collective_timeout_ns=1000),
            ),
            ("must be contiguous", lambda: _pi(xf.t(), _e(32, 2), mailbox=mb)),
            ("disjoint from residual", lambda: _pi(residual=res, norm=nw, norm_out=res)),
        ):
            _expect_err(match, fn)

        e0_8, e0_64 = _e(0, 8), _e(0, 64)
        pi0 = _pi(e0_64, residual=_e(0, 64), norm=nw, norm_out=_e(0, 64), mailbox=mb)
        assert (
            tuple(reduce_scatter(e0_8, mb).shape),
            tuple(all_gather(_e(0, 8, dtype=torch.int8), mb, dim=0).shape),
            tuple(_ar(e0_64, residual=_e(0, 64), norm=nw).shape),
            tuple(pi0.data.shape),
        ) == ((0, 8), (0, 8), (0, 64), (0, 64))


# ---------------------------------------------------------------------------
# Live single-GPU concurrent-stream tests (parity, edge cases, timeout)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
@pytest.mark.parametrize("world_size", [2, 3, 4])
@pytest.mark.parametrize("dtype", [_BF16, _FP16, _FP32])
def test_reduce_scatter_same_device_matches_reference(
    transport: CollectiveTransport, world_size: int, dtype: torch.dtype
) -> None:
    dev, mbs, streams, _db, _fb, states = _setup_same_device(
        world_size, transport=transport, slot_bytes=2048, num_slots=2, max_blocks=2
    )
    rtol, atol = tolerance(dtype)
    for idx, (shape, dim, inplace) in enumerate(
        (
            ((world_size, 576), 0, False),  # dim=0, outer=1
            ((1, world_size * 384), -1, False),  # dim=-1, outer=1 (decode)
            ((4, world_size * 256), -1, False),  # dim=-1, outer=4 (strided batched)
            ((world_size * 4, 384), 0, True),  # dim=0, multi-chunk, in-place rank shard
        )
    ):
        xs = [_sample(shape, dtype, dev, 1000 + idx * 31 + r) for r in range(world_size)]
        expected, sr = reduce_scatter_reference(xs, dim=dim), shape[0] // world_size
        outs = _run_on_streams(
            dev,
            streams,
            lambda r, _xs=xs, _d=dim, _ip=inplace, _sr=sr: reduce_scatter(
                _xs[r], mbs[r], dim=_d, out=_xs[r][r * _sr : (r + 1) * _sr] if _ip else None
            ),
            mode=torch.no_grad,
        )
        _assert_all_ok(mbs)
        for r, out_r in enumerate(outs):
            torch.testing.assert_close(out_r, expected[r], rtol=rtol, atol=atol)
        assert all(int(s[0].item()) == int(states[0][0].item()) for s in states)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_reduce_scatter_canonical_rank_order_exact_for_three_ranks(
    transport: CollectiveTransport,
) -> None:
    dev, mbs, streams, _db, _fb, _ = _setup_same_device(
        3, transport=transport, slot_bytes=2048, num_slots=2, max_blocks=2
    )
    for shape, dim in (((3, 64), 0), ((4, 3 * 128), -1)):
        xs = [torch.full(shape, v, dtype=_FP32, device=dev) for v in (16777216.0, -16777216.0, 1.0)]
        expected = reduce_scatter_reference(xs, dim=dim)
        outs = _run_on_streams(
            dev, streams, lambda r, _xs=xs, _d=dim: reduce_scatter(_xs[r], mbs[r], dim=_d)
        )
        _assert_all_ok(mbs)
        for r, out_r in enumerate(outs):
            assert torch.equal(out_r, expected[r])


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_all_gather_same_device_matches_reference(
    transport: CollectiveTransport, world_size: int
) -> None:
    dev, mbs, streams, _db, _fb, states = _setup_same_device(
        world_size, transport=transport, slot_bytes=2048, num_slots=2, max_blocks=2
    )
    for idx, (shape, dtype, dim, inplace) in enumerate(
        (
            ((1, 576), _BF16, 0, False),
            ((1, 576), _FP32, -1, False),
            ((4, 192), torch.int8, -1, False),  # outer > 1, 1-byte dtype
            ((3, 31), torch.bool, 0, False),  # unaligned byte size, bool
            ((2, 512), torch.int64, 0, True),  # multi-chunk, in-place self-shard (skip_self_copy)
            ((2, 128), torch.float8_e4m3fn, -1, False),  # fp8 outer > 1
        )
    ):
        shards = [_sample(shape, dtype, dev, 2000 + idx * 31 + r) for r in range(world_size)]
        out_bufs: list[torch.Tensor | None] = [None] * world_size
        inputs = shards
        if inplace:
            bufs = [
                torch.zeros((shape[0] * world_size, *shape[1:]), dtype=dtype, device=dev)
                for _ in range(world_size)
            ]
            out_bufs = list(bufs)
            inputs = [
                bufs[r][r * shape[0] : (r + 1) * shape[0]].copy_(shards[r])
                for r in range(world_size)
            ]
        expected = all_gather_reference(inputs, dim=dim)
        outs = _run_on_streams(
            dev,
            streams,
            lambda r, _xs=inputs, _ob=out_bufs, _d=dim: all_gather(
                _xs[r], mbs[r], dim=_d, out=_ob[r]
            ),
        )
        _assert_all_ok(mbs)
        for r, out_r in enumerate(outs):
            if out_bufs[r] is not None:
                assert out_r.data_ptr() == out_bufs[r].data_ptr()
            assert torch.equal(out_r.view(torch.uint8), expected.view(torch.uint8))
        assert all(int(s[0].item()) == int(states[0][0].item()) for s in states)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_all_gather_alignment_and_singleton_stride(transport: CollectiveTransport) -> None:
    """Verify mixed aligned/unaligned multi-CTA ownership and singleton stride > 1 views."""
    dev, mbs, streams, _db, _fb, states = _setup_same_device(
        2, transport=transport, slot_bytes=16384, num_slots=2, max_blocks=4
    )
    mbs[0].warmup(ops=("all_gather",), dtypes=(), include_unaligned=True)
    for shape, dim, seed in (((1, 20480), 0, 8100), ((4, 5120), -1, 8110)):
        xs = [
            _sample(shape, _BF16, dev, seed),
            _misaligned_view(_sample(shape, _BF16, dev, seed + 1)),
        ]
        exp = all_gather_reference(xs, dim=dim)
        outs = _run_on_streams(
            dev, streams, lambda r, _xs=xs, _d=dim: all_gather(_xs[r], mbs[r], dim=_d)
        )
        _assert_all_ok(mbs)
        assert all(torch.equal(o, exp) for o in outs)
    assert int(states[0][0].item()) == int(states[1][0].item())

    _, mb_s, _, _dbs, _fbs, st_s = _setup_same_device(
        2, transport=transport, slot_bytes=4096, num_slots=2, max_blocks=2
    )
    singletons = [torch.tensor(v, device=dev)[::2] for v in ([11.5, -1.0], [23.25, -2.0])]
    assert all((s.is_contiguous(), s.stride()) == (True, (2,)) for s in singletons)
    outs_s = _run_on_streams(
        dev, streams, lambda r: all_gather(singletons[r], mb_s[r], dim=0), mode=torch.no_grad
    )
    _assert_all_ok(mb_s)
    exp_s = all_gather_reference(singletons, dim=0)
    assert all(torch.equal(o, exp_s) for o in outs_s)
    assert int(st_s[0][0].item()) == int(st_s[1][0].item())


@pytest.mark.gpu
@REQUIRES_GPU
def test_collective_ops_aliasing_version_and_timeout_guards() -> None:
    dev, mbs, streams, _db, fbs, states = _setup_same_device(
        2, transport="p2p_push", slot_bytes=4096, max_blocks=2, timeout_ns=0
    )

    buf = torch.arange(16, dtype=_FP32, device=dev).reshape(4, 4)
    buf_orig = buf.clone()
    _expect_err("own rank shard", lambda: reduce_scatter(buf, mbs[0], out=buf[2:4]))
    _expect_err("own rank shard", lambda: all_gather(buf[2:4], mbs[0], out=buf))
    assert torch.equal(buf, buf_orig)

    w = torch.randn((2, 8), dtype=_FP32, device=dev, requires_grad=True)
    out_t = torch.randn((2, 8), dtype=_FP32, device=dev)
    loss, ver0 = (w * out_t).sum(), out_t._version
    rs_in = [torch.randn((4, 8), dtype=_FP32, device=dev) for _ in range(2)]
    _run_on_streams(
        dev,
        streams,
        lambda r: reduce_scatter(
            rs_in[r], mbs[r], out=out_t if r == 0 else None, timeout_ns=2_000_000_000
        ),
        mode=nullcontext,
    )
    assert out_t._version > ver0
    _expect_err("modified by an inplace operation", loss.backward, RuntimeError)

    sentinel = torch.full((2, 8), 5.5, dtype=_FP32, device=dev)
    for fn in (
        lambda ps: reduce_scatter(torch.ones((4, 8), dtype=_FP32, device=dev), mbs[0], out=ps[0]),
        lambda ps: all_gather(torch.ones((1, 8), dtype=_FP32, device=dev), mbs[0], out=ps[0]),
    ):
        _assert_timeout_preserves_buffers(dev, mbs[0], fbs, states[0], [sentinel], fn)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
@pytest.mark.parametrize("world_size", [2, 3])
def test_fused_all_reduce_residual_rms_norm_same_device(
    transport: CollectiveTransport, world_size: int
) -> None:
    # max_blocks=2 exercises both fused 1-CTA/row (rows<=2) and prefill fallback (rows=4).
    dev, mbs, streams, _db, fbs, states = _setup_same_device(
        world_size, transport=transport, slot_bytes=64 * 1024, num_slots=2, max_blocks=2
    )
    cases = (
        ((1, 2304), _BF16, True, True, 1.0, "silu", True, False, False),
        ((1, 2304), _BF16, True, True, 1.0, "silu", False, False, False),
        ((2, 5120), _BF16, True, True, 0.0, "sigmoid", True, False, False),
        ((2, 5120), _BF16, True, True, 0.0, "sigmoid", False, False, False),
        ((1, 1024), _BF16, False, True, 0.0, None, True, False, False),
        ((1, 577), _FP16, True, False, 0.0, "silu", True, True, False),
        ((2, 512), _FP32, True, True, 0.0, None, True, False, True),
        ((4, 1024), _BF16, True, True, 0.5, "silu", True, False, False),  # fallback
        ((4, 1024), _BF16, True, True, 0.5, "silu", False, False, False),  # fallback
    )
    for idx, case in enumerate(cases):
        shape, dtype, with_res, with_norm, off, gtype, nbg, out_is_res, res_is_in = case
        rtol, atol = tolerance(dtype)
        xs = [_sample(shape, dtype, dev, 9000 + idx * 17 + r) for r in range(world_size)]
        orig_xs = [x.clone() for x in xs]
        res_base = _sample(shape, dtype, dev, 9100 + idx) if with_res else None
        residuals: list[torch.Tensor | None] = [
            xs[r] if res_is_in else (None if res_base is None else res_base.clone())
            for r in range(world_size)
        ]
        res_v = [None if res is None else res._version for res in residuals]
        nw = _sample((shape[-1],), dtype, dev, 9200 + idx) if with_norm else None
        gate = _sample(shape, dtype, dev, 9300 + idx) if (with_norm and gtype is not None) else None
        gt = "sigmoid" if gtype == "sigmoid" else "silu"
        off_v = off if nw is not None else 0.0
        norm_spec: Norm | None = None
        if with_norm:
            base_norm = Norm.rms(nw, eps=1e-5, weight_offset=off_v)
            norm_spec = (
                base_norm
                if gate is None
                else base_norm.gated(gate, gate_type=gt, norm_before_gate=nbg)
            )
        outs = _run_on_streams(
            dev,
            streams,
            lambda r, _xs=xs, _rs=residuals, _n=norm_spec, _o=out_is_res: all_reduce(
                _xs[r], mbs[r], out=_rs[r] if _o else None, residual=_rs[r], norm=_n
            ),
            mode=torch.no_grad,
        )
        _assert_all_ok(mbs)
        ref_red = all_reduce_reference(orig_xs)
        for r, out_r in enumerate(outs):
            res_init = orig_xs[r] if res_is_in else res_base
            exp_out = all_reduce_reference(orig_xs, residual=res_init, norm=norm_spec)
            torch.testing.assert_close(out_r, exp_out, rtol=rtol, atol=atol)
            res_r, bv = residuals[r], res_v[r]
            if res_r is not None and res_init is not None and bv is not None:
                assert res_r._version > bv
                exp_r = (res_init.float() + ref_red.float()).to(dtype)
                torch.testing.assert_close(res_r, exp_r, rtol=rtol, atol=atol)
                if out_is_res:
                    assert out_r.data_ptr() == res_r.data_ptr()

    sentinels = [torch.full((1, 256), v, dtype=_BF16, device=dev) for v in (3.25, -7.5)]
    ones = torch.ones((1, 256), dtype=_BF16, device=dev)
    n1 = Norm.rms(torch.ones((256,), dtype=_BF16, device=dev))
    res_p, out_p = _assert_timeout_preserves_buffers(
        dev,
        mbs[0],
        fbs,
        states[0],
        sentinels,
        lambda ps: all_reduce(ones, mbs[0], out=ps[1], residual=ps[0], norm=n1, timeout_ns=0),
    )
    states[0].zero_()
    _expect_err(
        "disjoint from norm.bias",
        lambda: all_reduce(
            ones, mbs[0], out=out_p, residual=res_p, norm=Norm.layer(None, out_p[0])
        ),
    )
    _expect_err(
        "norm must be a Norm or None", lambda: all_reduce(ones, mbs[0], norm="rms"), TypeError
    )  # type: ignore[arg-type]
    assert (torch.equal(res_p, sentinels[0]), torch.equal(out_p, sentinels[1])) == (True, True)


@pytest.mark.gpu
@REQUIRES_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_prepare_input_and_linear_projections_with_mailbox_same_device(
    transport: CollectiveTransport,
) -> None:
    hidden = 2304
    dev, mbs, streams, _db, fbs, states = _setup_same_device(
        2, transport=transport, slot_bytes=64 * 1024, num_slots=2, max_blocks=2
    )

    def _s(shape: tuple[int, ...], seed: int) -> torch.Tensor:
        return _sample(shape, _BF16, dev, seed)

    w1 = ConvRotInt8Tensor.from_hp(_s((64, hidden), 9500), group_size=256)
    w2 = ConvRotInt8Tensor.from_hp(_s((48, hidden), 9501), group_size=256)
    w_dense = _s((32, hidden), 9502)
    moe_w = ConvRotInt8Tensor.from_hp(_s((2, 512, hidden), 9503), group_size=256)
    nw = _s((hidden,), 9505)
    n_off, n_plain = Norm.rms(nw, eps=1e-5, weight_offset=1.0), Norm.rms(nw, eps=1e-5)

    for rows, w_obj in ((2, w1), (2, moe_w), (4, w1)):
        xs = [_s((rows, hidden), 9600 + rows + r) for r in range(2)]
        res0 = _s((rows, hidden), 9610 + rows)
        res_r, norm_o = [res0.clone() for _ in range(2)], [torch.empty_like(res0) for _ in range(2)]
        res_v, norm_v = [t._version for t in res_r], [t._version for t in norm_o]
        preps = _run_on_streams(
            dev,
            streams,
            lambda r, _xs=xs, _rs=res_r, _no=norm_o, _w=w_obj: prepare_input(
                _xs[r], _w, residual=_rs[r], norm=n_off, norm_out=_no[r], mailbox=mbs[r]
            ),
            mode=torch.no_grad,
        )
        _assert_all_ok(mbs)
        ref_red, ref_res = all_reduce_reference(xs), res0.clone()
        with torch.inference_mode():
            ref_norm = norm(ref_red, Norm.rms(nw, eps=1e-5, weight_offset=1.0), residual=ref_res)
            ref_prep = prepare_input(ref_red, w_obj, residual=res0.clone(), norm=n_off)
        for r, prep_r in enumerate(preps):
            assert (res_r[r]._version > res_v[r], norm_o[r]._version > norm_v[r]) == (True, True)
            torch.testing.assert_close(res_r[r], ref_res, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(norm_o[r], ref_norm, rtol=1e-2, atol=1e-2)
            got_p, exp_p, tol = (
                (linear(prep_r, w_obj), linear(ref_prep, w_obj), 2e-2)
                if w_obj.ndim == 2
                else (prep_r.scale, ref_prep.scale, 1e-2)
            )
            torch.testing.assert_close(got_p, exp_p, rtol=tol, atol=tol)

    for specs in ([w1, w2], [w_dense, w1], []):
        xs = [_s((1, hidden), 9700 + len(specs) + r) for r in range(2)]
        res0 = _s((1, hidden), 9710 + len(specs))
        res_r = [res0.clone() for _ in range(2)]
        outs_lp = _run_on_streams(
            dev,
            streams,
            lambda r, _xs=xs, _rs=res_r, _sp=specs: linear_projections(
                _xs[r], _sp, residual=_rs[r], norm=n_plain, mailbox=mbs[r]
            ),
            mode=torch.no_grad,
        )
        _assert_all_ok(mbs)
        ref_res = res0.clone()
        with torch.inference_mode():
            ref_outs = linear_projections(
                all_reduce_reference(xs), specs, residual=ref_res, norm=n_plain
            )
        for r, out_r in enumerate(outs_lp):
            torch.testing.assert_close(res_r[r], ref_res, rtol=1e-2, atol=1e-2)
            assert len(out_r) == len(ref_outs)
            for got_t, exp_t in zip(out_r, ref_outs, strict=True):
                torch.testing.assert_close(got_t, exp_t, rtol=2e-2, atol=2e-2)

    ones = torch.ones((1, hidden), dtype=_BF16, device=dev)
    _assert_timeout_preserves_buffers(
        dev,
        mbs[0],
        fbs,
        states[0],
        [torch.full((1, hidden), v, dtype=_BF16, device=dev) for v in (2.5, -4.5)],
        lambda ps: prepare_input(
            ones,
            w1,
            residual=ps[0],
            norm=Norm.rms(nw),
            norm_out=ps[1],
            mailbox=mbs[0],
            collective_timeout_ns=0,
        ),
    )


# ---------------------------------------------------------------------------
# Live 2-physical-GPU mixed-collective parity + multi-replay CUDA/HIP Graphs
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@REQUIRES_MULTI_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_mixed_collectives_two_physical_gpus_and_graph_replay(
    transport: CollectiveTransport,
) -> None:
    devs = [torch.device("cuda", SUPPORTED_GPUS[0]), torch.device("cuda", SUPPORTED_GPUS[1])]
    cpu = torch.device("cpu")
    with multi_gpu_mailboxes(devs, transport, slot_bytes=64 * 1024, num_slots=2) as mbs:
        for mb in mbs:
            mb.warmup(ops="all", dtypes=(_BF16,))
        ar_in = [_sample((1, 2304), _BF16, d, 6100 + r) for r, d in enumerate(devs)]
        rs_in = [_sample((2, 2304), _BF16, d, 6200 + r) for r, d in enumerate(devs)]
        ar_out = [torch.empty_like(t) for t in ar_in]
        rs_out = [torch.empty((1, 2304), dtype=_BF16, device=d) for d in devs]
        ag_out = [torch.empty((2, 2304), dtype=_BF16, device=d) for d in devs]

        def _chain(r: int) -> None:
            all_reduce(ar_in[r], mbs[r], out=ar_out[r])
            reduce_scatter(rs_in[r], mbs[r], dim=0, out=rs_out[r])
            all_gather(rs_out[r], mbs[r], dim=0, out=ag_out[r])
            barrier(mbs[r])

        def _check(step_cpu: Sequence[Any]) -> None:
            ar_c, rs_c = step_cpu
            _assert_all_ok(mbs)
            exp_ar, exp_rs = all_reduce_reference(ar_c), reduce_scatter_reference(rs_c, dim=0)
            exp_ag = all_gather_reference(exp_rs, dim=0)
            for r in range(2):
                for got, exp in ((ar_out[r], exp_ar), (rs_out[r], exp_rs[r]), (ag_out[r], exp_ag)):
                    torch.testing.assert_close(got.cpu(), exp, rtol=1e-2, atol=1e-2)

        _capture_and_replay_two_gpu_steps(
            devs,
            _chain,
            (ar_in, rs_in),
            30,
            lambda s: (
                [_sample((1, 2304), _BF16, cpu, 7100 + s * 4 + r) for r in range(2)],
                [_sample((2, 2304), _BF16, cpu, 7200 + s * 4 + r) for r in range(2)],
            ),
            {0, 14, 29},
            _check,
        )
        assert [int(mb.state[0].item()) for mb in mbs] == [31 * 4, 31 * 4]


@pytest.mark.gpu
@REQUIRES_MULTI_GPU
@pytest.mark.parametrize("transport", ["p2p_push", "host_mapped"])
def test_fused_all_reduce_and_prepare_two_physical_gpus_and_graph_replay(
    transport: CollectiveTransport,
) -> None:
    devs = [torch.device("cuda", SUPPORTED_GPUS[0]), torch.device("cuda", SUPPORTED_GPUS[1])]
    hidden, cpu = 2304, torch.device("cpu")

    def _c(shape: tuple[int, ...], seed: int) -> torch.Tensor:
        return _sample(shape, _BF16, cpu, seed)

    with multi_gpu_mailboxes(devs, transport, slot_bytes=64 * 1024, num_slots=2) as mbs:
        nw_cpu = _c((hidden,), 9800)
        nws = [nw_cpu.to(d) for d in devs]
        w1_hp, w2_hp = _c((64, hidden), 9801), _c((48, hidden), 9802)
        w1s = [ConvRotInt8Tensor.from_hp(w1_hp.to(d), group_size=256) for d in devs]
        w2s = [ConvRotInt8Tensor.from_hp(w2_hp.to(d), group_size=256) for d in devs]
        in_bufs = tuple(
            [_sample((1, hidden), _BF16, d, base + (r if vary else 0)) for r, d in enumerate(devs)]
            for base, vary in ((9810, True), (9820, False), (9830, True), (9840, False))
        )
        ar_in, ar_res, prep_in, prep_res = in_bufs
        out_ar = [torch.empty_like(t) for t in ar_in]
        out_router = [torch.empty_like(t) for t in prep_in]
        out_y1 = [torch.empty((1, 64), dtype=_BF16, device=d) for d in devs]
        out_y2 = [torch.empty((1, 48), dtype=_BF16, device=d) for d in devs]

        def _chain(r: int, *, run_gemms: bool = True) -> None:
            norm_r = Norm.rms(nws[r], eps=1e-5)
            all_reduce(ar_in[r], mbs[r], out=out_ar[r], residual=ar_res[r], norm=norm_r)
            prep = prepare_input(
                prep_in[r],
                w1s[r],
                residual=prep_res[r],
                norm=norm_r,
                norm_out=out_router[r],
                mailbox=mbs[r],
            )
            _y1, y2 = linear_projections(
                out_ar[r], [w1s[r], w2s[r]], residual=prep_res[r], norm=norm_r, mailbox=mbs[r]
            )
            if run_gemms:
                out_y1[r].copy_(linear(prep, w1s[r]))
                out_y2[r].copy_(y2)

        for r in range(2):
            with torch.cuda.device(devs[r]), mbs[r].warmup_only(), torch.inference_mode():
                _chain(r, run_gemms=False)

        def _check(step_cpu: Sequence[Any]) -> None:
            ar_c, ar_rc, pr_c, pr_rc = step_cpu
            _assert_all_ok(mbs)
            norm_cpu, norm_dev = Norm.rms(nw_cpu, eps=1e-5), Norm.rms(nws[0], eps=1e-5)
            exp_ar = all_reduce_reference(ar_c, residual=ar_rc, norm=norm_cpu)
            exp_router = all_reduce_reference(pr_c, residual=pr_rc, norm=norm_cpu)
            with torch.inference_mode():
                # Sequential in-place residual mutation mirrors _chain(r): prepare_input updates
                # pr_dev before linear_projections reads it for exp_y2.
                pr_dev = pr_rc.to(devs[0])
                exp_y1 = linear(
                    prepare_input(
                        all_reduce_reference(pr_c).to(devs[0]),
                        w1s[0],
                        residual=pr_dev,
                        norm=norm_dev,
                    ),
                    w1s[0],
                ).cpu()
                exp_y2 = linear(
                    prepare_input(
                        all_reduce_reference([exp_ar, exp_ar]).to(devs[0]),
                        w2s[0],
                        residual=pr_dev.clone(),
                        norm=norm_dev,
                    ),
                    w2s[0],
                ).cpu()
            for got_l, exp, tol in (
                (out_ar, exp_ar, 1e-2),
                (out_router, exp_router, 1e-2),
                (out_y1, exp_y1, 2e-2),
                (out_y2, exp_y2, 2e-2),
            ):
                for r in range(2):
                    torch.testing.assert_close(got_l[r].cpu(), exp, rtol=tol, atol=tol)

        _capture_and_replay_two_gpu_steps(
            devs,
            _chain,
            in_bufs,
            20,
            lambda s: (
                [_c((1, hidden), 9900 + s * 4 + r) for r in range(2)],
                _c((1, hidden), 9910 + s),
                [_c((1, hidden), 9920 + s * 4 + r) for r in range(2)],
                _c((1, hidden), 9930 + s),
            ),
            {0, 19},
            _check,
        )
        assert [int(mb.state[0].item()) for mb in mbs] == [21 * 3, 21 * 3]
