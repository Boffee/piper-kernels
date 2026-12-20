"""Offline unit tests for ``scripts/audit_dependencies.py``."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_audit_dependencies():
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    return importlib.import_module("audit_dependencies")


def test_load_locked_requirements_deduplicates_local_versions_and_skips_editable(
    tmp_path: Path,
) -> None:
    mod = _load_audit_dependencies()
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(
        """
version = 1

[[package]]
name = "piper-kernels"
version = "0.10.0"
source = { editable = "." }

[[package]]
name = "Torch"
version = "2.15.0+cu132"
source = { registry = "https://download.pytorch.org/whl/cu132" }

[[package]]
name = "torch"
version = "2.15.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "sageattention"
version = "2.2.0"
source = { git = "https://github.com/thu-ml/SageAttention.git?rev=abc#abc" }

[[package]]
name = "Foo_Bar"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "foo.bar"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "foo-bar"
version = "2.0.0"
source = { registry = "https://pypi.org/simple" }
""",
        encoding="utf-8",
    )

    layers = mod.load_locked_requirements(lockfile)
    assert layers == [
        ["foo-bar==1.0.0", "sageattention==2.2.0", "torch==2.15.0"],
        ["foo-bar==2.0.0"],
    ]


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("version = 1\npackage = []\n", "No auditable packages"),
        ("version = 1\npackage = {}\n", r"Expected \[\[package\]\]"),
        (
            'version = 1\n[[package]]\nname = "bad"\nversion = "1.0.0\\n-r /etc/passwd"\n',
            "Invalid PEP 440 version",
        ),
        (
            'version = 1\n[[package]]\nname = "requests==999.0.0 #"\nversion = "2.0.0"\n',
            "Invalid package name",
        ),
        (
            'version = 1\n[[package]]\nname = "bar"\nversion = "+cu132"\n',
            "Invalid PEP 440 version",
        ),
    ],
    ids=[
        "empty-packages",
        "non-list-packages",
        "newline-directive-in-version",
        "comment-injection-in-name",
        "local-only-version",
    ],
)
def test_load_locked_requirements_rejects_malformed_or_empty_lockfiles(
    tmp_path: Path,
    content: str,
    match: str,
) -> None:
    mod = _load_audit_dependencies()
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=match):
        mod.load_locked_requirements(lockfile)


def test_load_locked_requirements_reads_repo_lockfile() -> None:
    mod = _load_audit_dependencies()
    repo_lockfile = Path(__file__).resolve().parents[1] / "uv.lock"
    layers = mod.load_locked_requirements(repo_lockfile)
    all_reqs = {req for layer in layers for req in layer}

    assert all(not req.startswith("piper-kernels==") for req in all_reqs)
    assert all("+" not in req for req in all_reqs)
    assert any(req.startswith("torch==") for req in all_reqs)
    assert any(req.startswith("triton==") for req in all_reqs)
    assert any(req.startswith("triton-windows==") for req in all_reqs)
    assert all(not req.startswith("torchao==") for req in all_reqs)
    assert mod.IGNORED_VULNS == ()


def test_audit_lockfile_requires_uvx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_audit_dependencies()
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text('version = 1\n[[package]]\nname = "pkg"\nversion = "1.0.0"\n', "utf-8")
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)

    with pytest.raises(RuntimeError, match="uvx executable not found"):
        mod.audit_lockfile(lockfile)


def test_audit_lockfile_passes_expected_cli_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_audit_dependencies()
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(
        'version = 1\n[[package]]\nname = "torch"\nversion = "2.15.0+cu132"\n',
        encoding="utf-8",
    )
    recorded_cmds: list[list[str]] = []
    recorded_reqs: list[str] = []

    def fake_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is False
        recorded_cmds.append(list(cmd))
        req_index = cmd.index("-r") + 1
        recorded_reqs.append(Path(cmd[req_index]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(mod.shutil, "which", lambda _name: "/usr/bin/uvx")
    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    assert mod.audit_lockfile(lockfile) == 0
    assert recorded_reqs == ["torch==2.15.0\n"]
    assert len(recorded_cmds) == 1
    cmd = recorded_cmds[0]
    assert cmd[:8] == [
        "/usr/bin/uvx",
        "--no-config",
        "--isolated",
        "--exclude-newer",
        mod.PIP_AUDIT_EXCLUDE_NEWER,
        "--from",
        f"pip-audit=={mod.PIP_AUDIT_VERSION}",
        "pip-audit",
    ]
    for flag in ("--no-deps", "--disable-pip", "--strict", "-s", "osv"):
        assert flag in cmd
    assert "--ignore-vuln" not in cmd

    monkeypatch.setattr(mod, "IGNORED_VULNS", (("CVE-0000-0001", "test only"),))
    recorded_cmds.clear()
    assert mod.audit_lockfile(lockfile) == 0
    idx = recorded_cmds[0].index("--ignore-vuln")
    assert recorded_cmds[0][idx + 1] == "CVE-0000-0001"


def test_audit_lockfile_runs_all_layers_and_returns_first_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_audit_dependencies()
    lockfile = tmp_path / "uv.lock"
    lockfile.write_text(
        """
version = 1
[[package]]
name = "multi"
version = "1.0.0"
[[package]]
name = "multi"
version = "2.0.0"
""",
        encoding="utf-8",
    )
    seen_layers: list[str] = []
    return_codes = iter((1, 2))

    def fake_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        req_index = cmd.index("-r") + 1
        seen_layers.append(Path(cmd[req_index]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, next(return_codes))

    monkeypatch.setattr(mod.shutil, "which", lambda _name: "/usr/bin/uvx")
    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    assert mod.main(["--lockfile", str(lockfile)]) == 1
    assert seen_layers == ["multi==1.0.0\n", "multi==2.0.0\n"]
