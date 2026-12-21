"""Shared offline Triton/Gluon compile targets and resource/spill assertions."""

from __future__ import annotations

import re
import sys
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, cast

import pytest
import triton
from _accelerators import rocm_fences_only_lds
from _nvidia_resources import compile_with_spill_stores
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, CompiledKernel

REQUIRES_LINUX_HIP = pytest.mark.skipif(
    sys.platform != "linux", reason="HIP compiler is Linux-only"
)

_VGPR_SPILL_RE = re.compile(r"\.?vgpr_spill_count:\s*(\d+)")
_SGPR_SPILL_RE = re.compile(r"\.?sgpr_spill_count:\s*(\d+)")
_PRIVATE_SCRATCH_RE = re.compile(
    r"(?:\.?private_segment_fixed_size:\s*|\.?amdhsa_private_segment_fixed_size\s+)(\d+)\b"
)
_GLOBAL_INV_RE = re.compile(r"\bglobal_inv\b")


def cuda_target(arch: int) -> GPUTarget:
    """Return a Triton ``GPUTarget`` for NVIDIA compute capability ``arch`` (e.g. ``120``)."""
    return GPUTarget("cuda", arch, 32)


def hip_target(arch: str = "gfx1201") -> GPUTarget:
    """Return a Triton ``GPUTarget`` for AMD wave32 ``arch`` (e.g. ``"gfx1201"``)."""
    return GPUTarget("hip", arch, 32)


@dataclass(frozen=True, slots=True)
class AmdgcnResources:
    """Parsed register spill counts and private scratch size from AMDGCN output."""

    vgpr_spills: int
    sgpr_spills: int
    private_scratch_bytes: int


def parse_amdgcn_resources(amdgcn: str) -> AmdgcnResources:
    """Extract VGPR/SGPR spill counts and private scratch bytes from AMDGCN assembly."""
    vgpr = _VGPR_SPILL_RE.search(amdgcn)
    sgpr = _SGPR_SPILL_RE.search(amdgcn)
    priv = _PRIVATE_SCRATCH_RE.search(amdgcn)
    assert vgpr is not None, "missing .vgpr_spill_count in AMDGCN"
    assert sgpr is not None, "missing .sgpr_spill_count in AMDGCN"
    assert priv is not None, "missing private_segment_fixed_size in AMDGCN"
    return AmdgcnResources(
        vgpr_spills=int(vgpr.group(1)),
        sgpr_spills=int(sgpr.group(1)),
        private_scratch_bytes=int(priv.group(1)),
    )


def assert_lds_only_fences(amdgcn: str, *, context: object = "") -> None:
    """Assert ``global_inv`` is absent when this ROCm build enables LDS-only barrier fences."""
    if rocm_fences_only_lds():
        label = f" ({context})" if context else ""
        assert _GLOBAL_INV_RE.search(amdgcn) is None, f"unexpected global_inv{label}"


def assert_warp32_lane_layout(
    compiled: CompiledKernel, *, expected_instr: str, num_warps: int = 1
) -> None:
    """Assert every warp32 butterfly inline-asm op uses a 1:1 32-lane per-warp TTGIR layout."""
    ttgir: str = compiled.asm["ttgir"]
    layouts = dict(re.findall(r"#(blocked\d*|linear\d*|slice\d*)\s*=\s*(#ttg\.[^\n]+)", ttgir))
    hits = [line for line in ttgir.splitlines() if expected_instr in line]
    assert hits, f"Expected {expected_instr!r} in TTGIR"
    expected_lanes = 32 * num_warps
    expected_warp_basis = (
        "warp = []"
        if num_warps == 1
        else "warp = [" + ", ".join(f"[{32 << i}]" for i in range(num_warps.bit_length() - 1)) + "]"
    )
    for line in hits:
        match = re.search(r"tensor<([^>]+)>", line)
        assert match is not None, f"Missing tensor type on warp32 op: {line}"
        ty = match.group(1)
        assert ty.startswith(f"{expected_lanes}x"), (
            f"Expected {expected_lanes}-lane tensor on warp32 op, got {ty}"
        )
        lref = re.search(r"#(blocked\d*|linear\d*|slice\d*)", ty)
        assert lref is not None, f"Missing layout ref on warp32 op: {ty}"
        ldef = layouts.get(lref.group(1), "")
        ok_blocked = (
            "sizePerThread = [1]" in ldef
            and "threadsPerWarp = [32]" in ldef
            and (num_warps == 1 or f"warpsPerCTA = [{num_warps}]" in ldef)
        )
        ok_linear = (
            "register = []" in ldef
            and "lane = [[1], [2], [4], [8], [16]]" in ldef
            and expected_warp_basis in ldef
        )
        assert ok_blocked or ok_linear, (
            f"Unsafe non-1:1 warp32 layout {ldef!r} on {expected_instr!r}: {line}"
        )


def assert_amdgcn_clean(
    compiled: CompiledKernel,
    *,
    max_vgpr_spills: int | None = 0,
    max_sgpr_spills: int | None = None,
    max_private_scratch_bytes: int | None = 0,
    check_global_scratch: bool = False,
    check_lds_only_fences: bool = False,
    context: object = "",
) -> str:
    """Assert an offline-compiled HIP kernel meets spill, scratch, and LDS-fence budgets."""
    label = f" ({context})" if context else ""
    assert compiled.asm["hsaco"], f"missing hsaco{label}"
    if check_global_scratch:
        assert compiled.metadata.global_scratch_size == 0, (
            f"global_scratch_size={compiled.metadata.global_scratch_size}{label}"
        )
    amdgcn = compiled.asm["amdgcn"]
    assert isinstance(amdgcn, str)
    res = parse_amdgcn_resources(amdgcn)
    if max_vgpr_spills is not None:
        assert res.vgpr_spills <= max_vgpr_spills, (
            f"vgpr_spills={res.vgpr_spills} > {max_vgpr_spills}{label}"
        )
    if max_sgpr_spills is not None:
        assert res.sgpr_spills <= max_sgpr_spills, (
            f"sgpr_spills={res.sgpr_spills} > {max_sgpr_spills}{label}"
        )
    if max_private_scratch_bytes is not None:
        assert res.private_scratch_bytes <= max_private_scratch_bytes, (
            f"private_scratch_bytes={res.private_scratch_bytes} > "
            f"{max_private_scratch_bytes}{label}"
        )
    if check_lds_only_fences:
        assert_lds_only_fences(amdgcn, context=context)
    return amdgcn


def compile_and_assert_zero_spills(
    source: ASTSource,
    target: GPUTarget,
    options: dict[str, object],
    *,
    max_cuda_spill_bytes: int = 0,
    max_vgpr_spills: int | None = 0,
    max_sgpr_spills: int | None = None,
    max_private_scratch_bytes: int | None = 0,
    check_global_scratch: bool = False,
    check_lds_only_fences: bool = False,
    context: object = "",
) -> CompiledKernel:
    """Compile ``source`` for CUDA or HIP and assert spill/scratch/fence invariants."""
    if target.backend == "hip":
        compiled = triton.compile(source, target=target, options=options)
        assert_amdgcn_clean(
            compiled,
            max_vgpr_spills=max_vgpr_spills,
            max_sgpr_spills=max_sgpr_spills,
            max_private_scratch_bytes=max_private_scratch_bytes,
            check_global_scratch=check_global_scratch,
            check_lds_only_fences=check_lds_only_fences,
            context=context,
        )
        return compiled
    compiled, spills = compile_with_spill_stores(source, target=target, options=options)
    label = f" ({context})" if context else ""
    assert compiled.asm["ptx"], f"missing ptx{label}"
    assert spills <= max_cuda_spill_bytes, (
        f"cuda spill_stores={spills} > {max_cuda_spill_bytes}{label}"
    )
    return compiled


@dataclass(frozen=True, slots=True)
class _SkippedMetadata:
    name: str
    shared: int = 0
    num_warps: int = 0


class SkippedKernel:
    """Placeholder returned for bystander kernels skipped in targeted offline compile tests."""

    def __init__(self, name: str) -> None:
        self.metadata = _SkippedMetadata(name=name)
        self.asm: dict[str, str] = {}
        self.hash = f"skipped:{name}"


def only_compile_fns(
    fn_names: Collection[str],
    base_compiler: Any = None,
) -> Any:
    """Wrap a Triton compiler callback to compile only ``fn_names`` and stub bystanders."""
    allowed = frozenset(fn_names)
    delegate = triton.compile if base_compiler is None else base_compiler

    def _filtered(
        src: ASTSource,
        target: GPUTarget,
        options: dict[str, object],
    ) -> CompiledKernel:
        name = src.fn.__name__
        if name not in allowed:
            return cast(CompiledKernel, SkippedKernel(name))
        if delegate is triton.compile:
            return delegate(src, target=target, options=options)
        return delegate(src, target, options)

    return _filtered
