"""Storage identity for sharing prepared projection inputs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch._subclasses.fake_tensor import FakeTensor

if TYPE_CHECKING:
    from torch._dynamo.comptime import ComptimeContext
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._guards import Source


def _same_storage_metadata(left: torch.Tensor, right: torch.Tensor) -> bool:
    return bool(
        left.shape == right.shape
        and left.stride() == right.stride()
        and left.dtype is right.dtype
        and left.device == right.device
        and left.storage_offset() == right.storage_offset()
    )


def _same_storage_id(left: torch.Tensor, right: torch.Tensor) -> bool:
    return _same_storage_metadata(left, right) and (
        left.untyped_storage()._cdata == right.untyped_storage()._cdata
    )


def _same_storage_eager(left: torch.Tensor, right: torch.Tensor) -> bool:
    return _same_storage_metadata(left, right) and (
        left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
    )


def _collect_input_sources(
    node: torch.fx.Node,
    tx: InstructionTranslatorBase,
) -> list[Source] | None:
    by_fake: dict[int, Source] = {
        id(graph_arg.fake_tensor): graph_arg.source
        for graph_arg in tx.output.graphargs
        if graph_arg.fake_tensor is not None and graph_arg.source is not None
    }
    seen: set[torch.fx.Node] = set()
    stack = [node]
    sources: list[Source] = []
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.op == "placeholder":
            source = by_fake.get(id(current.meta.get("example_value")))
            if source is None:
                return None
            sources.append(source)
        elif current.op in ("call_function", "call_method"):
            for arg in current.args:
                if isinstance(arg, torch.fx.Node):
                    stack.append(arg)
        else:
            return None
    return sources


def _check_same_storage_comptime(ctx: ComptimeContext) -> None:
    from torch._dynamo.guards import GuardBuilder, install_guard  # noqa: PLC0415
    from torch._dynamo.variables.constant import ConstantVariable  # noqa: PLC0415

    left_cv = ctx.get_local("left")
    right_cv = ctx.get_local("right")
    left_fake = left_cv.as_fake()
    right_fake = right_cv.as_fake()
    is_same = (
        isinstance(left_fake, torch.Tensor)
        and isinstance(right_fake, torch.Tensor)
        and _same_storage_id(left_fake, right_fake)
    )
    tx = ctx._i_will_not_complain_if_bc_breaks_InstructionTranslator()
    left_vt = left_cv._i_will_not_complain_if_bc_breaks_VariableTracker()
    right_vt = right_cv._i_will_not_complain_if_bc_breaks_VariableTracker()
    left_src = left_vt.source
    right_src = right_vt.source
    if left_src is not None and right_src is not None:
        install_guard(
            left_src.make_guard(GuardBuilder.ID_MATCH),
            right_src.make_guard(GuardBuilder.ID_MATCH),
        )
    else:
        left_proxy = left_cv.as_proxy()
        right_proxy = right_cv.as_proxy()
        left_srcs = (
            [left_src]
            if left_src is not None
            else (
                _collect_input_sources(left_proxy.node, tx)
                if isinstance(left_proxy, torch.fx.Proxy)
                else None
            )
        )
        right_srcs = (
            [right_src]
            if right_src is not None
            else (
                _collect_input_sources(right_proxy.node, tx)
                if isinstance(right_proxy, torch.fx.Proxy)
                else None
            )
        )
        if left_srcs is None or right_srcs is None:
            is_same = False
        elif not (len(left_srcs) == 1 and len(right_srcs) == 1 and left_srcs[0] == right_srcs[0]):
            for src in (*left_srcs, *right_srcs):
                install_guard(src.make_guard(GuardBuilder.ID_MATCH))
    tx.symbolic_locals["matched"] = ConstantVariable.create(is_same)


def _same_storage_compiling(
    left: torch.Tensor,  # noqa: ARG001 - read via comptime ctx.get_local
    right: torch.Tensor,  # noqa: ARG001 - read via comptime ctx.get_local
) -> bool:
    from torch._dynamo.comptime import comptime  # noqa: PLC0415

    matched = False
    comptime(_check_same_storage_comptime)
    return matched


def same_tensor_storage(left: torch.Tensor | None, right: torch.Tensor | None) -> bool:
    if left is right:
        return True
    if left is None or right is None:
        return False
    if torch.compiler.is_dynamo_compiling():
        return _same_storage_compiling(left, right)
    if (
        left.device.type == "meta"
        or right.device.type == "meta"
        or isinstance(left, FakeTensor)
        or isinstance(right, FakeTensor)
    ):
        return _same_storage_id(left, right)
    return _same_storage_eager(left, right)
