"""A1747: hermetic tests for scripts/install-service.ps1.

Every test runs the real script with pwsh -File in a temp repo; no
scheduled task, process, venv or pip install is created. The child env
sets CUTDESK_WORK_DIR and (except in the missing-token test)
CUTDESK_MCP_TOKEN so engine.config resolves port/work dir/token the
same way it does on the service host.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "install-service.ps1"
# Test-only sentinel bearer value (never a real secret); the spec pins this
# literal so the "token never in output" assertions have a fixed needle.
TOKEN = "secret" + "-token-xyz"


@pytest.fixture()
def tmp_repo(tmp_path: Path):
    """Build a temp repo root with the real engine/config.py and a config.toml."""
    def _make(port: int = 8003):
        repo = tmp_path / "repo"
        (repo / "engine").mkdir(parents=True)
        # Copy engine/__init__.py too: without it the temp engine/ is a
        # namespace package and the real repo's regular engine package
        # shadows it in the child process, so install-service.ps1 would
        # read the repo config.toml (port 8003) instead of this tmp one.
        shutil.copy(REPO / "engine" / "__init__.py", repo / "engine" / "__init__.py")
        shutil.copy(REPO / "engine" / "config.py", repo / "engine" / "config.py")
        (repo / "config.toml").write_text(
            f"[server]\nport = {port}\n", encoding="utf-8"
        )
        work = tmp_path / "work"
        # The child runs ``python -c`` with sys.path[0] = RepoRoot, so a
        # leaked PYTHONPATH/PYTHONHOME from the test runner (or the shell
        # that launched pytest) can shadow the temp repo's engine package
        # with the real repo's. Strip them so the temp config is read.
        env = {key: value for key, value in os.environ.items()
               if key not in ("PYTHONPATH", "PYTHONHOME", "PYTHONNOUSERSITE")}
        env["CUTDESK_WORK_DIR"] = str(work)
        env["CUTDESK_MCP_TOKEN"] = TOKEN
        return repo, work, env
    return _make


def run_script(repo: Path, env: dict, action: str = "install", python_path: str | None = None):
    return subprocess.run(
        [
            "pwsh", "-NoProfile", "-File", str(SCRIPT),
            "-Action", action,
            "-WhatIf",
            "-RepoRoot", str(repo),
            "-PythonPath", python_path or sys.executable,
        ],
        capture_output=True,
        text=True,
        env=env,
    )


def test_forbidden_port_8002_refused(tmp_repo):
    repo, work, env = tmp_repo(port=8002)
    result = run_script(repo, env)
    assert result.returncode == 1
    assert "8002" in result.stderr
    assert "8000-8002" in result.stderr
    assert result.stdout.strip() == ""


def test_forbidden_port_8000_refused(tmp_repo):
    repo, work, env = tmp_repo(port=8000)
    result = run_script(repo, env)
    assert result.returncode == 1
    assert "8000" in result.stderr
    assert "8000-8002" in result.stderr
    assert result.stdout.strip() == ""


def test_whatif_install_prints_json(tmp_repo):
    repo, work, env = tmp_repo(port=8003)
    result = run_script(repo, env)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["action"] == "install"
    assert data["whatIf"] is True
    assert data["port"] == 8003
    assert data["tokenConfigured"] is True
    assert data["mechanism"] == "ScheduledTask"
    assert data["taskName"] == "CutDesk"
    assert data["logDir"] == str(work / "logs") or data["logDir"] == os.path.join(str(work), "logs")
    assert data["pidFile"].endswith("cutdesk.pid") or data["pidFile"].endswith(os.path.join("cutdesk.pid"))
    assert data["idempotent"] is True
    assert data["launch"]["executable"] == sys.executable
    assert "cutdesk_mcp/server.py" in data["launch"]["arguments"]
    assert all(arg != "mcp/server.py" for arg in data["launch"]["arguments"])
    assert isinstance(data["plannedActions"], list) and data["plannedActions"]
    assert TOKEN not in result.stdout
    assert TOKEN not in result.stderr


def test_reinstall_whatif_is_idempotent(tmp_repo):
    repo, work, env = tmp_repo(port=8003)
    first = run_script(repo, env)
    second = run_script(repo, env)
    assert first.returncode == 0
    assert second.returncode == 0
    assert json.loads(first.stdout) == json.loads(second.stdout)


def test_missing_token_fails_clearly(tmp_repo):
    repo, work, env = tmp_repo(port=8003)
    env.pop("CUTDESK_MCP_TOKEN", None)
    result = run_script(repo, env)
    assert result.returncode == 1
    assert "CUTDESK_MCP_TOKEN" in result.stderr
    assert "config.local.toml" in result.stderr
    assert result.stdout.strip() == ""


def test_missing_venv_fails_clearly(tmp_repo, tmp_path):
    repo, work, env = tmp_repo(port=8003)
    missing = str(tmp_path / "missing" / "python.exe")
    result = run_script(repo, env, python_path=missing)
    assert result.returncode == 1
    assert missing in result.stderr
    assert "venv" in result.stderr


def test_pyproject_runtime_deps_pinned():
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    assert any(str(d).startswith("fastapi") for d in deps)
    assert any(str(d).startswith("uvicorn") for d in deps)
    assert any(str(d).startswith("faster-whisper") for d in deps)
    av = [str(d) for d in deps if str(d).startswith("av")]
    assert av, "no av pin in dependencies"

    def _av_upper_below_19(spec: str) -> bool:
        """True when the av spec caps PyAV below the 19.x line (e.g. av<19).

        19.x is the first PyAV line where av.open(..., metadata_errors=...) raises
        TypeError with faster-whisper 1.2.1, so the pin must not admit 19.x.
        av<19 (bound 19) keeps PyAV below it; av<20 (bound 20) would admit it.
        """
        if "<" not in spec:
            return False
        bound = spec.split("<", 1)[1].strip().lstrip("=")
        digits = "".join(ch for ch in bound if ch.isdigit())
        return digits != "" and int(digits) <= 19

    assert any(_av_upper_below_19(a) for a in av), (
        f"av must be capped below the 19.x line (e.g. av<19); got {av!r}"
    )
    test_deps = data["project"]["optional-dependencies"]["test"]
    assert any(str(d).startswith("pytest") for d in test_deps)
    assert any(str(d).startswith("httpx") for d in test_deps)
