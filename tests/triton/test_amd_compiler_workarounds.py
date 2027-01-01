"""Tests for Piper's RDNA4 Triton compiler workarounds."""

import subprocess
import sys
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch

from piper_kernels._triton import amd_compiler_workarounds
from piper_kernels._triton.targets import AcceleratorTarget

_PINNED_LOAD_BARRIER = "  call void @llvm.amdgcn.sched.barrier(i32 1), !dbg !7\n"
_STAGE_BARRIER = "  call void @llvm.amdgcn.sched.barrier(i32 0)\n"
_KERNEL_IR = (
    "define amdgpu_kernel void @kernel(ptr addrspace(1) %0) {\n"
    "  %1 = load <1 x i64>, ptr addrspace(1) %0, align 8\n"
    f"{_PINNED_LOAD_BARRIER}"
    "  %2 = load <1 x i64>, ptr addrspace(1) %0, align 8\n"
    f"  tail {_PINNED_LOAD_BARRIER.lstrip()}"
    f"{_STAGE_BARRIER}"
    "  ret void\n"
    "}\n"
)
_FENCE_IR = (
    "define amdgpu_kernel void @kernel() {\n"
    '  fence syncscope("workgroup") release, !dbg !7\n'
    "  call void @llvm.amdgcn.s.barrier()\n"
    '  fence syncscope("workgroup") acquire\n'
    '  fence syncscope("workgroup") acquire, !mmra !3\n'
    '  fence syncscope("agent") release\n'
    "  ret void\n"
    "}\n"
    '!3 = !{!"amdgpu-synchronize-as", !"global"}\n'
    "!7 = !DILocation(line: 1, scope: !3)\n"
)
_OPT_IN = SimpleNamespace(
    llvm_fn_attrs=(
        ("target-features", "+cumode"),
        (amd_compiler_workarounds._UNPINNED_WARP_PIPELINE_MARKER, ""),
    )
)
_LDS_FENCE_OPT_IN = SimpleNamespace(
    llvm_fn_attrs=((amd_compiler_workarounds._LDS_ONLY_FENCE_MARKER, ""),)
)
_NO_OPT_IN = SimpleNamespace(llvm_fn_attrs=(("target-features", "+cumode"),))


def test_strip_removes_pinned_load_barriers_and_keeps_stage_boundaries() -> None:
    stripped = amd_compiler_workarounds.strip_memory_order_barriers(_KERNEL_IR)

    assert "sched.barrier(i32 1)" not in stripped
    assert stripped.count(_STAGE_BARRIER) == 1
    assert stripped.count("load <1 x i64>") == 2


def test_lds_only_fences_tag_untagged_workgroup_fences() -> None:
    tagged = amd_compiler_workarounds.restrict_workgroup_fences_to_lds(_FENCE_IR)

    assert 'fence syncscope("workgroup") release, !dbg !7, !mmra !8\n' in tagged
    assert 'fence syncscope("workgroup") acquire, !mmra !8\n' in tagged
    assert 'fence syncscope("workgroup") acquire, !mmra !3\n' in tagged
    assert 'fence syncscope("agent") release\n' in tagged
    assert tagged.endswith('!8 = !{!"amdgpu-synchronize-as", !"local"}\n')


def test_lds_only_fences_leave_kernels_without_untagged_fences_unchanged() -> None:
    assert amd_compiler_workarounds.restrict_workgroup_fences_to_lds(_KERNEL_IR) == _KERNEL_IR
    already_tagged = _FENCE_IR.replace(
        'fence syncscope("workgroup") release, !dbg !7',
        'fence syncscope("workgroup") release, !dbg !7, !mmra !3',
    ).replace('fence syncscope("workgroup") acquire\n', "")

    assert amd_compiler_workarounds.restrict_workgroup_fences_to_lds(already_tagged) == (
        already_tagged
    )


def test_lds_only_fence_options_respects_request_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    assert amd_compiler_workarounds.lds_only_fence_options(False) == {}
    expected = (
        {"llvm_fn_attrs": amd_compiler_workarounds.LDS_ONLY_FENCE_ATTRS}
        if amd_compiler_workarounds.LDS_ONLY_FENCE_ATTRS
        else {}
    )
    assert amd_compiler_workarounds.lds_only_fence_options(True) == expected
    assert amd_compiler_workarounds.lds_only_fence_options(True, allow=False) == {}
    gfx1201 = AcceleratorTarget("hip", "gfx1201")
    sm120 = AcceleratorTarget("cuda", "sm120")
    assert amd_compiler_workarounds.lds_only_fence_options(gfx1201) == expected
    assert amd_compiler_workarounds.lds_only_fence_options(gfx1201, allow=False) == {}
    assert amd_compiler_workarounds.lds_only_fence_options(sm120) == {}
    assert amd_compiler_workarounds.lds_only_fence_options(AcceleratorTarget("cpu")) == {}

    # torch.device path checks torch.version.hip without calling torch.cuda.get_device_properties.
    def _boom(_device: object) -> object:
        raise AssertionError("lds_only_fence_options(torch.device) must not probe GPU properties")

    monkeypatch.setattr(torch.cuda, "get_device_properties", _boom)
    assert amd_compiler_workarounds.lds_only_fence_options(torch.device("cpu")) == {}
    monkeypatch.setattr(torch.version, "hip", "7.17")
    assert amd_compiler_workarounds.lds_only_fence_options(torch.device("cuda")) == expected
    assert amd_compiler_workarounds.lds_only_fence_options(torch.device("cuda"), allow=False) == {}
    assert amd_compiler_workarounds.lds_only_fence_options(torch.device("cpu")) == {}
    monkeypatch.setattr(torch.version, "hip", None)
    assert amd_compiler_workarounds.lds_only_fence_options(torch.device("cuda")) == {}

    extra = (("amdgpu-sched-strategy", "iterative-ilp"),)
    expected_merged = {
        "llvm_fn_attrs": (*extra, *amd_compiler_workarounds.LDS_ONLY_FENCE_ATTRS),
    }
    assert amd_compiler_workarounds.lds_only_fence_options(True, extra_attrs=extra) == (
        expected_merged
    )
    assert amd_compiler_workarounds.lds_only_fence_options(gfx1201, extra_attrs=extra) == (
        expected_merged
    )
    assert amd_compiler_workarounds.lds_only_fence_options(False, extra_attrs=extra) == {
        "llvm_fn_attrs": extra
    }
    assert amd_compiler_workarounds.lds_only_fence_options(
        gfx1201, allow=False, extra_attrs=extra
    ) == {"llvm_fn_attrs": extra}
    assert amd_compiler_workarounds.lds_only_fence_options(sm120, extra_attrs=extra) == {
        "llvm_fn_attrs": extra
    }
    for bad in ("cuda", SimpleNamespace(backend="cuda", arch=120)):
        with pytest.raises(TypeError, match=r"bool, AcceleratorTarget, or torch\.device"):
            amd_compiler_workarounds.lds_only_fence_options(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("options", "llvm_ir", "rewritten"),
    [
        (_OPT_IN, _KERNEL_IR, lambda ir: "sched.barrier(i32 1)" not in ir),
        (_NO_OPT_IN, _KERNEL_IR, lambda ir: "sched.barrier(i32 1)" in ir),
        (_LDS_FENCE_OPT_IN, _FENCE_IR, lambda ir: 'amdgpu-synchronize-as", !"local' in ir),
        (_NO_OPT_IN, _FENCE_IR, lambda ir: ir == _FENCE_IR),
    ],
)
def test_compiler_hook_rewrites_only_opted_in_kernels(
    options: object, llvm_ir: str, rewritten: Callable[[str], bool]
) -> None:
    calls: list[tuple[object, ...]] = []

    def previous(*args: object) -> tuple[str, str]:
        if args:
            calls.append(args)
        return "previous-key", "previous-hash"

    hook = amd_compiler_workarounds._StageHook(previous)
    key, digest = hook()
    stages: dict[str, object] = {"llir": lambda _src, _metadata: llvm_ir}

    hook("backend", stages, options, "language", None)

    assert key == f"previous-key\0{amd_compiler_workarounds._CACHE_KEY}"
    assert digest != "previous-hash"
    assert len(digest) == 64
    assert len(calls) == 1
    assert rewritten(stages["llir"](None, {}))  # type: ignore[operator]


def test_import_applies_workarounds_by_triton_release() -> None:
    """Verify import-time release gating, option helpers, and ROCm hook registration."""
    cases = [
        ("7.15", "3.8.0", False, False, False),
        ("7.15", "3.9.0", True, True, True),
        ("7.15", "3.10.0+gitabc", True, False, True),
        ("7.15", "3.12.0", True, False, True),
        (None, "3.9.0", True, True, False),
    ]
    script = f"""
import importlib
import sys
import torch
import triton
from triton import knobs

def previous(*args):
    return 'previous', 'previous-hash'

for hip_version, triton_version, applies_unfixed, applies_until_3_10, registered in {cases!r}:
    sys.modules.pop('piper_kernels._triton.amd_compiler_workarounds', None)
    torch.version.hip = hip_version
    torch.version.cuda = None  # ROCm and CPU builds
    triton.__version__ = triton_version
    knobs.runtime.add_stages_inspection_hook = previous
    workarounds = importlib.import_module('piper_kernels._triton.amd_compiler_workarounds')

    assert workarounds._applies_to_installed_triton((3, 9), None) is applies_unfixed
    assert workarounds._applies_to_installed_triton((3, 9), (3, 10)) is applies_until_3_10
    assert bool(workarounds.UNPINNED_WARP_PIPELINE_ATTRS) is applies_unfixed
    assert bool(workarounds.LDS_ONLY_FENCE_ATTRS) is applies_unfixed
    assert workarounds.lds_only_fence_options(False) == {{}}
    expected_opts = (
        {{'llvm_fn_attrs': workarounds.LDS_ONLY_FENCE_ATTRS}} if applies_unfixed else {{}}
    )
    assert workarounds.lds_only_fence_options(True) == expected_opts
    hook = knobs.runtime.add_stages_inspection_hook
    if registered:
        assert isinstance(hook, workarounds._StageHook)
        assert hook.previous is previous
        workarounds._register()
        assert knobs.runtime.add_stages_inspection_hook is hook
    else:
        assert hook is previous
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
