"""Unit tests for pytest Inductor cache digest scoping in tests/conftest.py."""

import os
import sys
from pathlib import Path

import pytest

from tests.conftest import configure_inductor_cache_dir, custom_op_schema_digest


def test_configure_inductor_cache_dir_linux_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    configure_inductor_cache_dir(digest="0123456789ab")

    expected = tmp_path / ".cache" / "torch" / "inductor" / "piper-0123456789ab"
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(expected)
    assert expected.is_dir()

    xdg_dir = tmp_path / "xdg-cache"
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))

    configure_inductor_cache_dir(digest="0123456789ab")

    expected_xdg = xdg_dir / "torch" / "inductor" / "piper-0123456789ab"
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(expected_xdg)
    assert expected_xdg.is_dir()


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_configure_inductor_cache_dir_scopes_explicit_env_idempotently(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str
) -> None:
    shared_root = tmp_path / "shared-inductor"
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(shared_root))

    configure_inductor_cache_dir(digest="0123456789ab")

    first = shared_root / "piper-0123456789ab"
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(first)
    assert first.is_dir()

    # Re-entering with the inherited env (as xdist workers do) stays idempotent.
    configure_inductor_cache_dir(digest="0123456789ab")
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(first)

    # Rotating the schema digest swaps to the sibling folder rather than nesting.
    configure_inductor_cache_dir(digest="fedcba987654")
    second = shared_root / "piper-fedcba987654"
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(second)
    assert second.is_dir()


def test_configure_inductor_cache_dir_leaves_non_linux_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)

    configure_inductor_cache_dir(digest="0123456789ab")

    assert "TORCHINDUCTOR_CACHE_DIR" not in os.environ


def test_custom_op_schema_digest_tracks_signature_not_body(tmp_path: Path) -> None:
    op_file = tmp_path / "demo_ops.py"
    op_file.write_text(
        "@torch.library.custom_op('piper_kernels::demo', mutates_args=())\n"
        "def demo(x: torch.Tensor, *, alpha: float = 1.0) -> torch.Tensor:\n"
        "    return x\n",
        encoding="utf-8",
    )
    digest_v1 = custom_op_schema_digest(tmp_path)
    assert len(digest_v1) == 12
    assert all(ch in "0123456789abcdef" for ch in digest_v1)

    # Renaming a custom_op parameter must invalidate the schema digest.
    op_file.write_text(
        "@torch.library.custom_op('piper_kernels::demo', mutates_args=())\n"
        "def demo(x: torch.Tensor, *, beta: float = 1.0) -> torch.Tensor:\n"
        "    return x\n",
        encoding="utf-8",
    )
    digest_v2 = custom_op_schema_digest(tmp_path)
    assert digest_v2 != digest_v1

    # Body-only edits keep the same schema digest so Inductor caches stay warm.
    op_file.write_text(
        "@torch.library.custom_op('piper_kernels::demo', mutates_args=())\n"
        "def demo(x: torch.Tensor, *, beta: float = 1.0) -> torch.Tensor:\n"
        "    return x * 2\n",
        encoding="utf-8",
    )
    digest_v3 = custom_op_schema_digest(tmp_path)
    assert digest_v3 == digest_v2
