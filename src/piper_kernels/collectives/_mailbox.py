"""Capabilities, symmetric mailbox layout specs, and validated handle for GPU collectives."""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import torch
import triton.language as tl
from torch._subclasses.fake_tensor import FakeTensor

from piper_kernels._triton.targets import AcceleratorTarget

from ._triton import warmup_mailbox_kernels

CollectiveOp = Literal["all_reduce", "reduce_scatter", "all_gather", "barrier"]
CollectiveTransport = Literal["p2p_push", "host_mapped"]

_MIN_WORLD_SIZE = 2
_MAX_WORLD_SIZE = 4
_MIN_NUM_SLOTS = 2
_MIN_SLOT_BYTES = 256
_SLOT_BYTES_ALIGNMENT = 256
_MIN_MAX_BLOCKS = 1
_MAX_MAX_BLOCKS = 64
_MAX_INT64 = (1 << 63) - 1
_ALIGNMENT_BYTES = 128
_FLAG_CACHELINE_ELEMENTS = _ALIGNMENT_BYTES // 8  # 16 int64 elements = 128 bytes
_STATE_ELEMENTS = 3  # [step, arrive, status]
_SUPPORTED_OPS: tuple[CollectiveOp, ...] = (
    "all_reduce",
    "reduce_scatter",
    "all_gather",
    "barrier",
)
_SUPPORTED_TRANSPORTS: tuple[CollectiveTransport, ...] = ("p2p_push", "host_mapped")
_SUPPORTED_REDUCE_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)
_SUPPORTED_AMD_ARCHITECTURES: tuple[str, ...] = ("gfx1200", "gfx1201", "gfx942")
_LINUX_DEFAULT_TIMEOUT_NS = 2_000_000_000
_WINDOWS_DEFAULT_TIMEOUT_NS = 250_000_000
_WARMUP_LOCAL = threading.local()


def _warmup_counts() -> dict[int, int]:
    counts: dict[int, int] | None = getattr(_WARMUP_LOCAL, "counts", None)
    if counts is None:
        counts = {}
        _WARMUP_LOCAL.counts = counts
    return counts


def _triton_has_collective_primitives() -> bool:
    """Return whether the installed Triton exposes ``atomic_store`` and ``atomic_poll``."""
    return hasattr(tl, "atomic_store") and hasattr(tl, "atomic_poll")


def _resolve_probe_device(device: torch.device | str | int | None) -> torch.device:
    if device is None:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")
    if isinstance(device, bool):
        raise TypeError("device must be a torch.device, str, int, or None, got bool")
    if isinstance(device, int):
        if device < 0:
            raise ValueError(f"device index must be non-negative, got {device}")
        return torch.device("cuda", device)
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _require_int(
    value: object,
    *,
    name: str,
    minimum: int,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Conservatively check whether two contiguous tensors share overlapping storage."""
    if a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    if isinstance(a, FakeTensor) or isinstance(b, FakeTensor) or a.device.type == "meta":
        return False
    pa = a.untyped_storage().data_ptr()
    pb = b.untyped_storage().data_ptr()
    if pa == 0 or pb == 0 or pa != pb:
        return False
    a_start = a.storage_offset() * a.element_size()
    b_start = b.storage_offset() * b.element_size()
    a_end = a_start + a.numel() * a.element_size()
    b_end = b_start + b.numel() * b.element_size()
    return bool(a_start < b_end and b_start < a_end)


def _validate_control_tensor(
    tensor: object,
    *,
    name: str,
    expected_shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.layout is not torch.strided:
        raise ValueError(f"{name} must use strided layout")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} must not use negated or conjugated views")
    if tensor.requires_grad:
        raise ValueError(f"{name} must not require grad")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if tensor.dtype is not torch.int64:
        raise ValueError(f"{name} must have dtype int64, got {tensor.dtype}")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return tensor


def _target_unsupported_reason(target: AcceleratorTarget) -> str | None:
    """Return a diagnostic reason when ``target`` lacks required ISA/coherence support."""
    if target.is_nvidia_cuda:
        if target.cuda_capability_at_least(7, 5):
            return None
        return f"unsupported NVIDIA compute capability {target.architecture}; requires SM75+"
    if target.is_amd_hip:
        if target.is_hip_architecture(*_SUPPORTED_AMD_ARCHITECTURES):
            return None
        return (
            f"unsupported AMD architecture {target.architecture!r}; requires system-scope "
            f"cache coherence support ({', '.join(_SUPPORTED_AMD_ARCHITECTURES)})"
        )
    return f"unsupported accelerator backend {target.backend!r}"


def _probe_target(
    device: torch.device | str | int | None,
) -> tuple[AcceleratorTarget | None, str | None]:
    if sys.platform not in ("linux", "win32"):
        return None, f"unsupported platform {sys.platform!r}; requires Linux or Windows"
    resolved = _resolve_probe_device(device)
    if resolved.type != "cuda":
        return None, "requires a CUDA or ROCm GPU"
    try:
        target = AcceleratorTarget.from_device(resolved)
    except (AssertionError, RuntimeError) as error:
        return None, f"unable to query accelerator target: {error}"
    reason = _target_unsupported_reason(target)
    if reason is not None:
        return None, reason
    if not _triton_has_collective_primitives():
        return None, "requires Triton >= 3.9 with tl.atomic_store and tl.atomic_poll"
    return target, None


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
    default_timeout = _WINDOWS_DEFAULT_TIMEOUT_NS if is_windows else _LINUX_DEFAULT_TIMEOUT_NS
    target, failure_reason = _probe_target(device)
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
    # and unverified AMD targets remain opt-in via allow_unvalidated=True until tested
    # on multi-GPU hardware.
    if is_windows:
        default_enabled = False
        reason: str | None = (
            "Windows WDDM multi-GPU collectives require opt-in (allow_unvalidated=True) "
            "and post-launch stream flushes until validated on multi-GPU WDDM hardware"
        )
    elif target.is_nvidia_cuda or target.is_hip_architecture("gfx1200", "gfx1201"):
        default_enabled = True
        reason = None
    else:
        default_enabled = False
        reason = (
            f"target {target.architecture!r} is compiled-supported but requires opt-in "
            "(allow_unvalidated=True) until validated on multi-GPU hardware"
        )

    return CollectiveCapabilities(
        supported=True,
        default_enabled=default_enabled,
        supported_transports=_SUPPORTED_TRANSPORTS,
        supported_reduce_dtypes=_SUPPORTED_REDUCE_DTYPES,
        max_world_size=_MAX_WORLD_SIZE,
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
    validated_world = _require_int(
        world_size,
        name="world_size",
        minimum=_MIN_WORLD_SIZE,
        maximum=_MAX_WORLD_SIZE,
    )
    if transport not in _SUPPORTED_TRANSPORTS:
        raise ValueError(f"transport must be one of {_SUPPORTED_TRANSPORTS}, got {transport!r}")
    validated_slot_bytes = _require_int(
        slot_bytes,
        name="slot_bytes",
        minimum=_MIN_SLOT_BYTES,
    )
    if validated_slot_bytes % _SLOT_BYTES_ALIGNMENT != 0:
        raise ValueError(
            f"slot_bytes must be a multiple of {_SLOT_BYTES_ALIGNMENT}, got {validated_slot_bytes}"
        )
    validated_num_slots = _require_int(
        num_slots,
        name="num_slots",
        minimum=_MIN_NUM_SLOTS,
    )
    validated_max_blocks = _require_int(
        max_blocks,
        name="max_blocks",
        minimum=_MIN_MAX_BLOCKS,
        maximum=_MAX_MAX_BLOCKS,
    )

    if transport == "p2p_push":
        data_bytes_per_rank = validated_world * validated_num_slots * validated_slot_bytes
    else:
        data_bytes_per_rank = validated_num_slots * validated_slot_bytes

    flag_row_stride = (
        (validated_max_blocks + _FLAG_CACHELINE_ELEMENTS - 1) // _FLAG_CACHELINE_ELEMENTS
    ) * _FLAG_CACHELINE_ELEMENTS
    flag_shape = (validated_num_slots, validated_world, flag_row_stride)
    flag_bytes_per_rank = validated_num_slots * validated_world * flag_row_stride * 8
    if data_bytes_per_rank > _MAX_INT64:
        raise ValueError(
            f"data_bytes_per_rank ({data_bytes_per_rank}) exceeds int64 limit ({_MAX_INT64})"
        )
    if flag_bytes_per_rank > _MAX_INT64:
        raise ValueError(
            f"flag_bytes_per_rank ({flag_bytes_per_rank}) exceeds int64 limit ({_MAX_INT64})"
        )

    return CollectiveMailboxSpecs(
        world_size=validated_world,
        transport=transport,
        num_slots=validated_num_slots,
        slot_bytes=validated_slot_bytes,
        max_blocks=validated_max_blocks,
        alignment_bytes=_ALIGNMENT_BYTES,
        data_bytes_per_rank=data_bytes_per_rank,
        flag_shape_per_rank=flag_shape,
        flag_bytes_per_rank=flag_bytes_per_rank,
        flag_dtype=torch.int64,
        state_shape=(_STATE_ELEMENTS,),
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
        validated_rank = _require_int(
            rank,
            name="rank",
            minimum=0,
            maximum=specs.world_size - 1,
        )
        resolved_device = _resolve_probe_device(device)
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

        ptr_shape = (specs.world_size,)
        validated_data_ptrs = _validate_control_tensor(
            data_ptrs,
            name="data_ptrs",
            expected_shape=ptr_shape,
            device=resolved_device,
        )
        validated_flag_ptrs = _validate_control_tensor(
            flag_ptrs,
            name="flag_ptrs",
            expected_shape=ptr_shape,
            device=resolved_device,
        )
        validated_state = _validate_control_tensor(
            state,
            name="state",
            expected_shape=specs.state_shape,
            device=resolved_device,
        )
        if _tensors_may_overlap(validated_state, validated_data_ptrs) or _tensors_may_overlap(
            validated_state, validated_flag_ptrs
        ):
            raise ValueError("state must not alias data_ptrs or flag_ptrs")

        if timeout_ns is None:
            resolved_timeout_ns = capabilities.default_timeout_ns
        else:
            resolved_timeout_ns = _require_int(
                timeout_ns, name="timeout_ns", minimum=0, maximum=_MAX_INT64
            )

        self._rank = validated_rank
        self._device = resolved_device
        self._data_ptrs = validated_data_ptrs
        self._flag_ptrs = validated_flag_ptrs
        self._state = validated_state
        self._specs = specs
        self._timeout_ns = resolved_timeout_ns
        self._capabilities = capabilities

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
        if not isinstance(include_unaligned, bool):
            raise TypeError(
                f"include_unaligned must be a bool, got {type(include_unaligned).__name__}"
            )
        if ops == "all":
            resolved_ops: tuple[CollectiveOp, ...] = _SUPPORTED_OPS
        else:
            if isinstance(ops, (str, bytes)) or not isinstance(ops, Sequence):
                raise TypeError(
                    f"ops must be 'all' or a sequence of {_SUPPORTED_OPS}, got {type(ops).__name__}"
                )
            validated_ops: list[CollectiveOp] = []
            for op in ops:
                if op not in _SUPPORTED_OPS:
                    raise ValueError(f"unsupported collective op {op!r}; expected {_SUPPORTED_OPS}")
                if op not in validated_ops:
                    validated_ops.append(op)
            resolved_ops = tuple(validated_ops)

        if isinstance(dtypes, (str, bytes)) or not isinstance(dtypes, Sequence):
            raise TypeError(
                f"dtypes must be a sequence of {_SUPPORTED_REDUCE_DTYPES}, "
                f"got {type(dtypes).__name__}"
            )
        validated_dtypes: list[torch.dtype] = []
        for dtype in dtypes:
            if dtype not in _SUPPORTED_REDUCE_DTYPES:
                raise ValueError(
                    f"unsupported reduction dtype {dtype!r}; expected {_SUPPORTED_REDUCE_DTYPES}"
                )
            if dtype not in validated_dtypes:
                validated_dtypes.append(dtype)

        if self._is_fake_or_meta():
            return

        warmup_mailbox_kernels(
            device=self._device,
            data_ptrs=self._data_ptrs,
            flag_ptrs=self._flag_ptrs,
            state=self._state,
            world_size=self.world_size,
            num_slots=self._specs.num_slots,
            flag_row_stride=self._specs.flag_row_stride,
            is_p2p_push=self.transport == "p2p_push",
            ops=resolved_ops,
            dtypes=tuple(validated_dtypes),
            include_unaligned=include_unaligned,
        )
