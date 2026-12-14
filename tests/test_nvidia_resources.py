"""Caching and invalidation tests for tests/_nvidia_resources.py."""

import json
import subprocess
from types import SimpleNamespace

import _compile_resources as compile_resources
import pytest
import triton
import triton.language as tl
from _compile_resources import (
    AmdgcnResources,
    assert_amdgcn_clean,
    cuda_target,
    hip_target,
    parse_amdgcn_resources,
)
from _nvidia_resources import _SPILL_STORES_SIDECAR, compile_with_spill_stores
from triton.compiler import ASTSource


@triton.jit
def _tiny_add_kernel(x_ptr, y_ptr, block_size: tl.constexpr, extra_live_vars: tl.constexpr):
    offsets = tl.arange(0, block_size)
    acc = tl.load(x_ptr + offsets)
    if extra_live_vars:
        # Hold many distinct loaded vectors live simultaneously so a tight maxnreg cap spills.
        a = tl.load(x_ptr + offsets + block_size)
        b = tl.load(x_ptr + offsets + 2 * block_size)
        c = tl.load(x_ptr + offsets + 3 * block_size)
        d = tl.load(x_ptr + offsets + 4 * block_size)
        e = tl.load(x_ptr + offsets + 5 * block_size)
        f = tl.load(x_ptr + offsets + 6 * block_size)
        g = tl.load(x_ptr + offsets + 7 * block_size)
        h = tl.load(x_ptr + offsets + 8 * block_size)
        acc = acc + a * b + c * d + e * f + g * h + a * c + b * d + e * g + f * h
    tl.store(y_ptr + offsets, acc)


def _source(*, block_size: int = 32, extra_live_vars: bool = False) -> ASTSource:
    return ASTSource(
        _tiny_add_kernel,
        {"x_ptr": "*fp32", "y_ptr": "*fp32"},
        constexprs={"block_size": block_size, "extra_live_vars": extra_live_vars},
    )


def test_compile_with_spill_stores_caches_sidecar_and_invalidates_on_change(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    target = cuda_target(120)
    source = _source()

    events: list[bool] = []
    with triton.knobs.compilation.scope():
        triton.knobs.compilation.listener = lambda **kwargs: events.append(
            bool(kwargs["cache_hit"])
        )

        # Cold compile: misses Triton cache, runs ptxas once, and writes the sidecar.
        compiled, spill_stores = compile_with_spill_stores(source, target, {"num_warps": 4})
        assert events == [False]
        assert spill_stores == 0

        sidecar = tmp_path / compiled.hash / _SPILL_STORES_SIDECAR
        assert sidecar.is_file()
        assert json.loads(sidecar.read_text(encoding="utf-8")) == {
            "triton_version": triton.__version__,
            "spill_store_bytes": 0,
        }

        # Warm repeat: hits Triton cache + sidecar with zero ptxas subprocesses.
        def _forbid_subprocess(*args, **kwargs):
            raise AssertionError("warm compile_with_spill_stores must not invoke ptxas")

        with monkeypatch.context() as patched:
            patched.setattr(subprocess, "run", _forbid_subprocess)
            cached_compiled, cached_spills = compile_with_spill_stores(
                source, target, {"num_warps": 4}
            )
        assert events == [False, True]
        assert cached_compiled.hash == compiled.hash
        assert cached_spills == spill_stores

        # Missing sidecar (e.g., cache entry populated by plain triton.compile): recovers once.
        sidecar.unlink()
        recovered_compiled, recovered_spills = compile_with_spill_stores(
            source, target, {"num_warps": 4}
        )
        assert events == [False, True, True, False]
        assert recovered_compiled.hash == compiled.hash
        assert recovered_spills == spill_stores
        assert sidecar.is_file()

        # Corrupt or version-mismatched sidecar also triggers a clean single recovery.
        sidecar.write_text(
            json.dumps({"triton_version": "0.0.0-stale", "spill_store_bytes": 999}),
            encoding="utf-8",
        )
        _, refreshed_spills = compile_with_spill_stores(source, target, {"num_warps": 4})
        assert refreshed_spills == spill_stores
        assert json.loads(sidecar.read_text(encoding="utf-8"))["triton_version"] == (
            triton.__version__
        )

        # Modified kernel / register cap gets a distinct hash and reports exact spill bytes.
        spilling_source = _source(block_size=2048, extra_live_vars=True)
        spilling_compiled, spilling_bytes = compile_with_spill_stores(
            spilling_source, target, {"num_warps": 4, "maxnreg": 24}
        )
        assert spilling_compiled.hash != compiled.hash
        assert spilling_bytes > 0
        spilling_sidecar = tmp_path / spilling_compiled.hash / _SPILL_STORES_SIDECAR
        assert json.loads(spilling_sidecar.read_text(encoding="utf-8"))["spill_store_bytes"] == (
            spilling_bytes
        )

        # Warm hit on the spilling kernel also skips ptxas and returns the exact non-zero count.
        with monkeypatch.context() as patched:
            patched.setattr(subprocess, "run", _forbid_subprocess)
            warm_spilling, warm_spilling_bytes = compile_with_spill_stores(
                spilling_source, target, {"num_warps": 4, "maxnreg": 24}
            )
        assert warm_spilling.hash == spilling_compiled.hash
        assert warm_spilling_bytes == spilling_bytes


def test_compile_resource_amdgcn_parsing_and_assertions(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cuda_target(120).backend == "cuda"
    assert hip_target("gfx1201").arch == "gfx1201"

    clean_asm = (
        ".amdhsa_private_segment_fixed_size 0\n"
        ".vgpr_spill_count: 0\n"
        ".sgpr_spill_count: 0\n"
        "s_barrier\n"
    )
    assert parse_amdgcn_resources(clean_asm) == AmdgcnResources(0, 0, 0)

    def _fake_compiled(amdgcn: str, *, global_scratch_size: int = 0) -> object:
        return SimpleNamespace(
            asm={"hsaco": b"\x01", "amdgcn": amdgcn},
            metadata=SimpleNamespace(global_scratch_size=global_scratch_size),
        )

    assert_amdgcn_clean(
        _fake_compiled(clean_asm),  # type: ignore[arg-type]
        max_sgpr_spills=0,
        check_global_scratch=True,
        check_lds_only_fences=True,
    )

    spilling_asm = (
        ".private_segment_fixed_size: 16\n.vgpr_spill_count: 2\n.sgpr_spill_count: 4\nglobal_inv\n"
    )
    with pytest.raises(AssertionError, match="vgpr_spills=2"):
        assert_amdgcn_clean(_fake_compiled(spilling_asm))  # type: ignore[arg-type]
    with pytest.raises(AssertionError, match="sgpr_spills=4"):
        assert_amdgcn_clean(
            _fake_compiled(spilling_asm),  # type: ignore[arg-type]
            max_vgpr_spills=None,
            max_sgpr_spills=0,
            max_private_scratch_bytes=None,
        )
    with pytest.raises(AssertionError, match="private_scratch_bytes=16"):
        assert_amdgcn_clean(
            _fake_compiled(spilling_asm),  # type: ignore[arg-type]
            max_vgpr_spills=None,
        )
    monkeypatch.setattr(compile_resources, "rocm_fences_only_lds", lambda: True)
    with pytest.raises(AssertionError, match="global_inv"):
        assert_amdgcn_clean(
            _fake_compiled(spilling_asm),  # type: ignore[arg-type]
            max_vgpr_spills=None,
            max_private_scratch_bytes=None,
            check_lds_only_fences=True,
        )
