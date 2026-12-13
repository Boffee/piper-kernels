"""Public front doors, mailbox handles, and capability probes for GPU collectives."""

from __future__ import annotations

import math
import sys
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._rms_norm.reference import NormGateType
from piper_kernels._triton.grid import can_fuse_all_reduce_rows
from piper_kernels._validation import INT64_MAX, require_int_in_range

from .dispatch import (
    MailboxLaunchContext,
    launch_all_gather,
    launch_all_reduce,
    launch_all_reduce_fused_rows,
    launch_barrier,
    launch_reduce_scatter,
    run_all_reduce_epilogue_fallback,
    triton_has_collective_primitives,
    warmup_mailbox_kernels,
)
from .validation import (
    ALIGNMENT_BYTES,
    LINUX_DEFAULT_TIMEOUT_NS,
    MAX_WORLD_SIZE,
    STATE_ELEMENTS,
    SUPPORTED_REDUCE_DTYPES,
    SUPPORTED_TRANSPORTS,
    WINDOWS_DEFAULT_TIMEOUT_NS,
    CollectiveOp,
    CollectiveTransport,
    check_disjoint_or_exact,
    check_shard_aliasing,
    normalize_dim,
    probe_target,
    resolve_probe_device,
    resolve_timeout_ns,
    validate_all_reduce_epilogue,
    validate_mailbox_control_tensors,
    validate_mailbox_specs_args,
    validate_out_arg,
    validate_tensor_arg,
    validate_warmup_args,
)

_WARMUP_LOCAL = threading.local()


def _warmup_counts() -> dict[int, int]:
    counts: dict[int, int] | None = getattr(_WARMUP_LOCAL, "counts", None)
    if counts is None:
        counts = {}
        _WARMUP_LOCAL.counts = counts
    return counts


@dataclass(frozen=True, slots=True)
class CollectiveCapabilities:
    """Runtime capability summary for GPU-driven Triton collectives on one device."""

    supported: bool
    default_enabled: bool
    supported_transports: tuple[CollectiveTransport, ...]
    supported_reduce_dtypes: tuple[torch.dtype, ...]
    max_world_size: int
    default_timeout_ns: int
    requires_host_stream_flush: bool
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class CollectiveMailboxSpecs:
    """Exact byte sizes, alignment, and tensor shapes for caller-allocated mailbox buffers.

    Callers allocate one data buffer and one zero-initialized flag buffer per rank
    (either in peer-accessible local VRAM for ``"p2p_push"`` or in mapped pinned host
    memory for ``"host_mapped"``) plus one zero-initialized local GPU ``state`` tensor
    per rank.
    """

    world_size: int
    transport: CollectiveTransport
    num_slots: int
    slot_bytes: int
    max_blocks: int
    alignment_bytes: int
    data_bytes_per_rank: int
    flag_shape_per_rank: tuple[int, int, int]
    flag_bytes_per_rank: int
    flag_dtype: torch.dtype
    state_shape: tuple[int]
    state_dtype: torch.dtype

    @property
    def flag_row_stride(self) -> int:
        """Return the cacheline-padded int64 stride between per-sender flag rows."""
        return self.flag_shape_per_rank[2]


def collective_capabilities(
    device: torch.device | str | int | None = None,
) -> CollectiveCapabilities:
    """Probe whether GPU-driven Triton collectives are supported on ``device``.

    Returns a structured capability report distinguishing compiler/ISA support
    (``supported``) from hardware-validated default rollout tiers (``default_enabled``).
    """
    is_windows = sys.platform == "win32"
    default_timeout = WINDOWS_DEFAULT_TIMEOUT_NS if is_windows else LINUX_DEFAULT_TIMEOUT_NS
    target, failure_reason = probe_target(
        device,
        has_collective_primitives=triton_has_collective_primitives(),
    )
    if target is None:
        return CollectiveCapabilities(
            supported=False,
            default_enabled=False,
            supported_transports=(),
            supported_reduce_dtypes=(),
            max_world_size=0,
            default_timeout_ns=default_timeout,
            requires_host_stream_flush=is_windows,
            reason=failure_reason,
        )

    # NVIDIA Linux and AMD RDNA4 Linux are the validated rollout tiers; Windows WDDM
    # remains opt-in via allow_unvalidated=True until tested on multi-GPU hardware.
    if is_windows:
        default_enabled = False
        reason: str | None = (
            "Windows WDDM multi-GPU collectives require opt-in (allow_unvalidated=True) "
            "and post-launch stream flushes until validated on multi-GPU WDDM hardware"
        )
    else:
        default_enabled = True
        reason = None

    return CollectiveCapabilities(
        supported=True,
        default_enabled=default_enabled,
        supported_transports=SUPPORTED_TRANSPORTS,
        supported_reduce_dtypes=SUPPORTED_REDUCE_DTYPES,
        max_world_size=MAX_WORLD_SIZE,
        default_timeout_ns=default_timeout,
        requires_host_stream_flush=is_windows,
        reason=reason,
    )


def collective_mailbox_specs(
    world_size: int,
    *,
    transport: CollectiveTransport = "host_mapped",
    slot_bytes: int = 256 * 1024,
    num_slots: int = 2,
    max_blocks: int = 16,
) -> CollectiveMailboxSpecs:
    """Return exact buffer sizing and layout contracts for a collective mailbox group.

    Args:
        world_size: Number of participating ranks (2 to 4).
        transport: ``"p2p_push"`` for peer-accessible local VRAM inboxes (posted PCIe
            writes, local VRAM polling/reduction) or ``"host_mapped"`` for mapped pinned
            system RAM outboxes (works without P2P or PCIe RMW atomics).
        slot_bytes: Payload capacity per ring slot in bytes. Must be ``>= 256`` and a
            multiple of 256. Larger payloads stream automatically across multiple chunks.
        num_slots: Number of ring slots (``>= 2``). Two slots suffice on a single stream
            per rank; larger counts add chunk-pipelining headroom.
        max_blocks: Maximum Triton thread blocks launched per collective (1 to 64).
    """
    (
        validated_world,
        validated_transport,
        validated_num_slots,
        validated_slot_bytes,
        validated_max_blocks,
        data_bytes_per_rank,
        flag_shape,
        flag_bytes_per_rank,
    ) = validate_mailbox_specs_args(
        world_size,
        transport=transport,
        slot_bytes=slot_bytes,
        num_slots=num_slots,
        max_blocks=max_blocks,
    )
    return CollectiveMailboxSpecs(
        world_size=validated_world,
        transport=validated_transport,
        num_slots=validated_num_slots,
        slot_bytes=validated_slot_bytes,
        max_blocks=validated_max_blocks,
        alignment_bytes=ALIGNMENT_BYTES,
        data_bytes_per_rank=data_bytes_per_rank,
        flag_shape_per_rank=flag_shape,
        flag_bytes_per_rank=flag_bytes_per_rank,
        flag_dtype=torch.int64,
        state_shape=(STATE_ELEMENTS,),
        state_dtype=torch.int64,
    )


class CollectiveMailbox:
    """Validated per-rank handle over caller-owned symmetric collective buffers.

    The caller retains ownership of the underlying peer VRAM or mapped pinned host
    allocations and must keep them alive for the lifetime of this handle. All metadata
    validation happens once here with zero host readbacks or device synchronizations.

    Caller preconditions (unchecked at runtime):
    - Every entry in ``data_ptrs`` and ``flag_ptrs`` is a valid, 128-byte-aligned device
      virtual address reachable from ``device``, sized per ``specs``.
    - All per-rank flag buffers and ``state`` are zero-initialized before the first call.
    - All ranks in a group invoke matching collectives in the same stream order.
    - For multi-GPU or Windows WDDM execution, call :meth:`warmup` (and wrap any
      representative fused ``all_reduce`` / mailbox ``prepare_input`` /
      ``linear_projections`` calls in :meth:`warmup_only`) on every rank followed by
      a host barrier before the first live collective so cold Triton JIT compilation
      cannot cause a faster peer to expire ``timeout_ns``.
    - Once ``status`` latches nonzero (peer timeout), the mailbox is permanently poisoned:
      never clear ``status`` alone—recreate or zero all of ``state`` and every rank's
      flags after synchronizing all ranks.
    """

    __slots__ = (
        "_capabilities",
        "_data_ptrs",
        "_default_launch_ctx",
        "_device",
        "_flag_ptrs",
        "_rank",
        "_specs",
        "_state",
        "_timeout_ns",
    )

    def __init__(
        self,
        *,
        rank: int,
        device: torch.device | str | int,
        data_ptrs: torch.Tensor,
        flag_ptrs: torch.Tensor,
        state: torch.Tensor,
        specs: CollectiveMailboxSpecs,
        timeout_ns: int | None = None,
        allow_unvalidated: bool = False,
    ) -> None:
        if not isinstance(specs, CollectiveMailboxSpecs):
            raise TypeError(f"specs must be a CollectiveMailboxSpecs, got {type(specs).__name__}")
        if not isinstance(allow_unvalidated, bool):
            raise TypeError(
                f"allow_unvalidated must be a bool, got {type(allow_unvalidated).__name__}"
            )
        validated_rank = require_int_in_range(
            rank,
            name="rank",
            minimum=0,
            maximum=specs.world_size - 1,
        )
        resolved_device = resolve_probe_device(device)
        capabilities = collective_capabilities(resolved_device)
        if not capabilities.supported:
            raise ValueError(
                f"GPU collectives are not supported on {resolved_device}: {capabilities.reason}"
            )
        if not capabilities.default_enabled and not allow_unvalidated:
            raise ValueError(
                f"GPU collectives on {resolved_device} require allow_unvalidated=True: "
                f"{capabilities.reason}"
            )
        if specs.transport not in capabilities.supported_transports:
            raise ValueError(
                f"transport {specs.transport!r} is not supported on {resolved_device}; "
                f"supported: {capabilities.supported_transports}"
            )

        validated_data_ptrs, validated_flag_ptrs, validated_state = (
            validate_mailbox_control_tensors(
                data_ptrs,
                flag_ptrs,
                state,
                world_size=specs.world_size,
                state_shape=specs.state_shape,
                device=resolved_device,
            )
        )

        if timeout_ns is None:
            resolved_timeout_ns = capabilities.default_timeout_ns
        else:
            resolved_timeout_ns = require_int_in_range(
                timeout_ns, name="timeout_ns", minimum=0, maximum=INT64_MAX
            )

        self._rank = validated_rank
        self._device = resolved_device
        self._data_ptrs = validated_data_ptrs
        self._flag_ptrs = validated_flag_ptrs
        self._state = validated_state
        self._specs = specs
        self._timeout_ns = resolved_timeout_ns
        self._capabilities = capabilities
        self._default_launch_ctx = MailboxLaunchContext(
            device=resolved_device,
            data_ptrs=validated_data_ptrs,
            flag_ptrs=validated_flag_ptrs,
            state=validated_state,
            rank=validated_rank,
            world_size=specs.world_size,
            slot_bytes=specs.slot_bytes,
            num_slots=specs.num_slots,
            flag_row_stride=specs.flag_row_stride,
            max_blocks=specs.max_blocks,
            is_p2p_push=specs.transport == "p2p_push",
            timeout_ns=resolved_timeout_ns,
            warmup_only=False,
        )

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._specs.world_size

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def specs(self) -> CollectiveMailboxSpecs:
        return self._specs

    @property
    def transport(self) -> CollectiveTransport:
        return self._specs.transport

    @property
    def data_ptrs(self) -> torch.Tensor:
        return self._data_ptrs

    @property
    def flag_ptrs(self) -> torch.Tensor:
        return self._flag_ptrs

    @property
    def state(self) -> torch.Tensor:
        """Return the local ``[step, arrive, status]`` ``int64[3]`` device state tensor."""
        return self._state

    @property
    def status(self) -> torch.Tensor:
        """Return a zero-copy ``int64[1]`` device view of the fault/timeout latch slot."""
        return self._state[2:3]

    @property
    def timeout_ns(self) -> int:
        return self._timeout_ns

    @property
    def capabilities(self) -> CollectiveCapabilities:
        return self._capabilities

    def _is_warmup_only(self) -> bool:
        counts: dict[int, int] | None = getattr(_WARMUP_LOCAL, "counts", None)
        return bool(counts and counts.get(id(self), 0) > 0)

    def _is_fake_or_meta(self) -> bool:
        return (
            self._device.type == "meta"
            or isinstance(self._state, FakeTensor)
            or isinstance(self._data_ptrs, FakeTensor)
            or isinstance(self._flag_ptrs, FakeTensor)
        )

    def _launch_context(self, *, timeout_ns: int, warmup_only: bool) -> MailboxLaunchContext:
        if timeout_ns == self._timeout_ns and not warmup_only:
            return self._default_launch_ctx
        return replace(self._default_launch_ctx, timeout_ns=timeout_ns, warmup_only=warmup_only)

    @contextmanager
    def warmup_only(self) -> Iterator[None]:
        """Compile and load collective modules invoked with this mailbox without launching.

        While active on the current thread, collective operators using this mailbox
        (:func:`all_reduce` including fused residual/RMSNorm epilogues,
        :func:`reduce_scatter`, :func:`all_gather`, :func:`barrier`, and mailbox-backed
        :func:`~piper_kernels.prepare_input` /
        :func:`~piper_kernels.linear_projections`) validate inputs, select the exact
        live Triton specialization, and compile/load the device module without launching
        GPU kernels, waiting on peers, or mutating caller-owned outputs, ``residual``,
        ``norm_out``, or mailbox state.

        Call :meth:`warmup` for the closed set of plain collective modules, and wrap
        representative fused ``all_reduce`` / mailbox ``prepare_input`` /
        ``linear_projections`` calls in ``with mailbox.warmup_only():`` on every rank
        followed by a host barrier before the first live collective.
        """
        counts = _warmup_counts()
        key = id(self)
        counts[key] = counts.get(key, 0) + 1
        try:
            yield
        finally:
            remaining = counts[key] - 1
            if remaining > 0:
                counts[key] = remaining
            else:
                del counts[key]

    def warmup(
        self,
        ops: Sequence[CollectiveOp] | Literal["all"] = "all",
        *,
        dtypes: Sequence[torch.dtype] = (torch.bfloat16,),
        include_unaligned: bool = False,
    ) -> None:
        """Precompile and load all reachable plain collective GPU modules for this mailbox.

        Compiles and loads the closed set of rank-agnostic, shape-invariant chunked
        collective and barrier Triton modules into ``self.device`` without launching
        kernels or mutating mailbox buffers. For fused ``all_reduce`` epilogues
        (``residual`` / ``norm_*``) or mailbox-backed :func:`~piper_kernels.prepare_input`
        / :func:`~piper_kernels.linear_projections`, also precompile representative
        decode calls inside :meth:`warmup_only`. Call on every rank followed by a host
        barrier before the first live collective to prevent cold Triton JIT skew from
        tripping ``timeout_ns``.

        Args:
            ops: ``"all"`` or a sequence of collective names in
                ``("all_reduce", "reduce_scatter", "all_gather", "barrier")``.
            dtypes: Reduction dtypes to precompile for ``all_reduce`` and
                ``reduce_scatter`` (ignored for byte-level ``all_gather`` and ``barrier``).
            include_unaligned: When ``True``, also precompile the unaligned/non-16B
                vector fallback variants (``is_vec16=False``).
        """
        resolved_ops, validated_dtypes = validate_warmup_args(
            ops,
            dtypes=dtypes,
            include_unaligned=include_unaligned,
        )
        if self._is_fake_or_meta():
            return

        warmup_mailbox_kernels(
            self._default_launch_ctx,
            ops=resolved_ops,
            dtypes=validated_dtypes,
            include_unaligned=include_unaligned,
        )


def _validate_mailbox(mailbox: object) -> CollectiveMailbox:
    if not isinstance(mailbox, CollectiveMailbox):
        raise TypeError(f"mailbox must be a CollectiveMailbox, got {type(mailbox).__name__}")
    return mailbox


def all_reduce(
    tensor: torch.Tensor,
    mailbox: CollectiveMailbox,
    *,
    out: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float | None = None,
    norm_weight_offset: float | None = None,
    norm_gate: torch.Tensor | None = None,
    norm_gate_type: NormGateType = "silu",
    timeout_ns: int | None = None,
) -> torch.Tensor:
    """Compute an FP32-accumulated SUM all-reduce across ranks via ``mailbox``.

    Supports ``float16``, ``bfloat16``, and ``float32`` contiguous GPU tensors of
    arbitrary size (single-chunk register-resident path for decode payloads, automatic
    multi-chunk streaming for larger tensors). In-place execution (``out is tensor``)
    is supported; partial aliasing between ``tensor`` and ``out`` is rejected before
    launch.

    When ``residual`` and/or any ``norm_*`` option (``norm_weight``, ``norm_eps``,
    ``norm_weight_offset``, ``norm_gate``) is provided, updates ``residual`` in place
    to ``(residual + reduced).to(residual.dtype)`` and/or applies FP32-accumulated
    generalized RMSNorm before writing the output. For decode shapes that fit in one
    mailbox slot with ``rows <= mailbox.specs.max_blocks`` and ``hidden_dim <= 8192``,
    ``all_reduce (+ residual_add) (+ rms_norm)`` runs in a single 1-CTA-per-row
    Triton kernel; larger shapes fall back transparently to chunked ``all_reduce``
    followed by the epilogue.

    On a peer timeout, any timed-out block skips writing its slice to ``out`` (and
    on the single-CTA-per-row fused path skips mutating ``residual``) and latches the
    failing monotonic step into ``mailbox.status`` (leaving ``out`` and ``residual``
    untouched when a peer never enters the collective on the single-chunk path). Once
    ``mailbox.status != 0``, callers must treat ``out`` and ``residual`` contents as
    unspecified. Subsequent launches on the same mailbox short-circuit immediately so
    captured CUDA/HIP Graphs exit safely without triggering driver timeouts.
    Zero-element tensors return immediately without synchronizing peers, advancing
    ``mailbox.state``, or mutating ``residual``.
    """
    mb = _validate_mailbox(mailbox)
    resolved_timeout = resolve_timeout_ns(mb.timeout_ns, timeout_ns)
    inp = validate_tensor_arg(
        tensor,
        name="tensor",
        device=mb.device,
        supported_dtypes=SUPPORTED_REDUCE_DTYPES,
    )

    out_tensor: torch.Tensor | None = None
    if out is not None:
        out_tensor = validate_out_arg(
            out,
            device=mb.device,
            expected_shape=tuple(inp.shape),
            expected_dtype=inp.dtype,
        )
        check_disjoint_or_exact(inp, out_tensor)

    epilogue = validate_all_reduce_epilogue(
        inp,
        out_tensor,
        residual=residual,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        norm_weight_offset=norm_weight_offset,
        norm_gate=norm_gate,
        norm_gate_type=norm_gate_type,
    )

    if inp.numel() == 0:
        return out_tensor if out_tensor is not None else torch.empty_like(inp)

    warmup_only = mb._is_warmup_only()
    if warmup_only and (mb._is_fake_or_meta() or isinstance(inp, FakeTensor)):
        return out_tensor if out_tensor is not None else torch.empty_like(inp)

    ctx = mb._launch_context(timeout_ns=resolved_timeout, warmup_only=warmup_only)
    if epilogue is None:
        result = out_tensor if out_tensor is not None else torch.empty_like(inp)
        launch_all_reduce(inp, result, ctx)
        if out_tensor is not None and not warmup_only:
            torch.autograd.graph.increment_version(result)
        return result

    hidden_dim = inp.shape[-1]
    rows = inp.numel() // hidden_dim
    if can_fuse_all_reduce_rows(
        rows,
        hidden_dim,
        inp.element_size(),
        slot_bytes=mb.specs.slot_bytes,
        max_blocks=mb.specs.max_blocks,
    ):
        result = out_tensor if out_tensor is not None else torch.empty_like(inp)
        launch_all_reduce_fused_rows(
            inp,
            result,
            ctx,
            epilogue,
            rows=rows,
            hidden_dim=hidden_dim,
        )
        if not warmup_only:
            if epilogue.residual is not None:
                torch.autograd.graph.increment_version(epilogue.residual)
            if out_tensor is not None and not epilogue.out_is_residual:
                torch.autograd.graph.increment_version(result)
        return result

    return run_all_reduce_epilogue_fallback(inp, out_tensor, ctx, epilogue)


def reduce_scatter(
    tensor: torch.Tensor,
    mailbox: CollectiveMailbox,
    *,
    dim: int = 0,
    out: torch.Tensor | None = None,
    timeout_ns: int | None = None,
) -> torch.Tensor:
    """Compute an FP32-accumulated SUM reduce-scatter along ``dim`` via ``mailbox``.

    Splits ``tensor`` evenly along ``dim`` across ``mailbox.world_size`` ranks and
    reduces shard ``mailbox.rank`` in canonical rank order ``0..world_size-1``.
    Supports ``float16``, ``bfloat16``, and ``float32`` contiguous GPU tensors of
    arbitrary size with automatic multi-chunk streaming. When ``prod(shape[:dim]) == 1``
    (including ``dim=0`` and single-row ``dim=-1``), ``out`` may either be disjoint
    from ``tensor`` or alias ``tensor``'s own ``mailbox.rank``-th shard; any other
    overlap is rejected before launch.

    Timeout/poison-latch and zero-element semantics match :func:`all_reduce`.
    """
    mb = _validate_mailbox(mailbox)
    resolved_timeout = resolve_timeout_ns(mb.timeout_ns, timeout_ns)
    inp = validate_tensor_arg(
        tensor,
        name="tensor",
        device=mb.device,
        supported_dtypes=SUPPORTED_REDUCE_DTYPES,
    )
    resolved_dim = normalize_dim(dim, inp.ndim)
    if inp.shape[resolved_dim] % mb.world_size != 0:
        raise ValueError(
            f"tensor.shape[{resolved_dim}] ({inp.shape[resolved_dim]}) must be divisible "
            f"by world_size ({mb.world_size})"
        )

    out_shape_list = list(inp.shape)
    out_shape_list[resolved_dim] //= mb.world_size
    out_shape = tuple(out_shape_list)
    outer = math.prod(inp.shape[:resolved_dim])
    inner = out_shape[resolved_dim] * math.prod(inp.shape[resolved_dim + 1 :])

    if out is not None:
        result = validate_out_arg(
            out,
            device=mb.device,
            expected_shape=out_shape,
            expected_dtype=inp.dtype,
        )
        check_shard_aliasing(
            full=inp,
            shard=result,
            rank=mb.rank,
            shard_bytes=result.numel() * result.element_size(),
            outer=outer,
            message=(
                "out must either be disjoint from tensor or match tensor's own rank shard "
                "when prod(shape[:dim]) == 1"
            ),
        )
    else:
        result = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if result.numel() == 0:
        return result

    warmup_only = mb._is_warmup_only()
    if warmup_only and (mb._is_fake_or_meta() or isinstance(inp, FakeTensor)):
        return result

    ctx = mb._launch_context(timeout_ns=resolved_timeout, warmup_only=warmup_only)
    launch_reduce_scatter(inp, result, ctx, outer=outer, inner=inner)
    if out is not None and not warmup_only:
        torch.autograd.graph.increment_version(result)
    return result


def all_gather(
    tensor: torch.Tensor,
    mailbox: CollectiveMailbox,
    *,
    dim: int = 0,
    out: torch.Tensor | None = None,
    timeout_ns: int | None = None,
) -> torch.Tensor:
    """Gather contiguous tensors from all ranks and concatenate along ``dim``.

    Supports all non-complex, non-quantized contiguous strided GPU dtypes with element
    sizes in ``(1, 2, 4, 8)`` (including ``bool``, ``int8``/``uint8``/``fp8``,
    ``fp16``/``bf16``, ``fp32``/``int32``, and ``fp64``/``int64``) with automatic
    multi-chunk streaming. When ``prod(shape[:dim]) == 1``, ``tensor`` may alias
    ``out``'s ``mailbox.rank``-th shard in place (skipping the local self-copy); any
    other overlap is rejected before launch.

    Timeout/poison-latch and zero-element semantics match :func:`all_reduce`.
    """
    mb = _validate_mailbox(mailbox)
    resolved_timeout = resolve_timeout_ns(mb.timeout_ns, timeout_ns)
    inp = validate_tensor_arg(
        tensor,
        name="tensor",
        device=mb.device,
        supported_dtypes=None,
    )
    resolved_dim = normalize_dim(dim, inp.ndim)

    out_shape_list = list(inp.shape)
    out_shape_list[resolved_dim] *= mb.world_size
    out_shape = tuple(out_shape_list)
    outer = math.prod(inp.shape[:resolved_dim])
    inner_bytes = math.prod(inp.shape[resolved_dim:]) * inp.element_size()
    skip_self_copy = False

    if out is not None:
        result = validate_out_arg(
            out,
            device=mb.device,
            expected_shape=out_shape,
            expected_dtype=inp.dtype,
        )
        skip_self_copy = check_shard_aliasing(
            full=result,
            shard=inp,
            rank=mb.rank,
            shard_bytes=inp.numel() * inp.element_size(),
            outer=outer,
            message=(
                "out must either be disjoint from tensor or contain tensor at out's own "
                "rank shard when prod(shape[:dim]) == 1"
            ),
        )
    else:
        result = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if inp.numel() == 0:
        return result

    warmup_only = mb._is_warmup_only()
    if warmup_only and (mb._is_fake_or_meta() or isinstance(inp, FakeTensor)):
        return result

    ctx = mb._launch_context(timeout_ns=resolved_timeout, warmup_only=warmup_only)
    launch_all_gather(
        inp,
        result,
        ctx,
        outer=outer,
        inner_bytes=inner_bytes,
        skip_self_copy=skip_self_copy,
    )
    if out is not None and not warmup_only:
        torch.autograd.graph.increment_version(result)
    return result


def barrier(
    mailbox: CollectiveMailbox,
    *,
    timeout_ns: int | None = None,
) -> None:
    """Execute a zero-payload GPU-driven barrier across all ranks sharing ``mailbox``.

    Advances ``mailbox.state[0]`` by 1 on success, or latches the timed-out step into
    ``mailbox.status`` on timeout. Capturable in CUDA/HIP Graphs.
    """
    mb = _validate_mailbox(mailbox)
    resolved_timeout = resolve_timeout_ns(mb.timeout_ns, timeout_ns)
    warmup_only = mb._is_warmup_only()
    if warmup_only and mb._is_fake_or_meta():
        return

    ctx = mb._launch_context(timeout_ns=resolved_timeout, warmup_only=warmup_only)
    launch_barrier(ctx)


__all__ = [
    "CollectiveCapabilities",
    "CollectiveMailbox",
    "CollectiveMailboxSpecs",
    "CollectiveOp",
    "CollectiveTransport",
    "all_gather",
    "all_reduce",
    "barrier",
    "collective_capabilities",
    "collective_mailbox_specs",
    "reduce_scatter",
]
