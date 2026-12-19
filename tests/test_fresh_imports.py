"""A1775: verify the renamed packages import cleanly in a fresh interpreter.

The whole point of the H1/H2 rename (queue → jobqueue, mcp → cutdesk_mcp) is
to eliminate two namespace collisions:

* the stdlib ``queue`` package was shadowed by the local ``queue/`` folder, so
  ``import queue`` inside the repo returned the CutDesk module instead of the
  standard-library one;
* the ``mcp`` package name collided with the PyPI ``mcp`` SDK namespace.

These tests launch a **fresh child Python interpreter** (no ``sys.path`` or
``sys.modules`` manipulation) from the repo root and assert the imports resolve
to the correct modules.

``cutdesk_mcp.server`` calls ``create_app()`` at module level, which needs a
token; in the gate environment it comes from ``config.local.toml``, set
``CUTDESK_MCP_TOKEN`` when running locally.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script: str) -> subprocess.CompletedProcess:
    """Run *script* in a fresh child interpreter with the repo root as cwd."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )


def test_fresh_interpreter_imports_public_modules():
    """All renamed packages import without sys.path tricks in a fresh interpreter."""
    result = _run(
        "import jobqueue, jobqueue.jobs, "
        "cutdesk_mcp, cutdesk_mcp.server, "
        "cutdesk_mcp.tools, cutdesk_mcp.tools_core, "
        "cutdesk_mcp.tools_media, cutdesk_mcp.transport; "
        'print("FRESH_IMPORT_OK")'
    )
    assert result.returncode == 0, (
        "fresh interpreter import failed\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )
    assert "FRESH_IMPORT_OK" in result.stdout


def test_stdlib_queue_not_shadowed():
    """The stdlib ``queue`` module is NOT shadowed by any local ``queue/`` folder."""
    result = _run(
        "import json, queue, pathlib; "
        "print(json.dumps({'file': str(pathlib.Path(queue.__file__).resolve()), "
        "'has_queue': hasattr(queue, 'Queue')}))"
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout.strip())
    assert data["has_queue"] is True
    file_path = data["file"]
    root_str = str(ROOT)
    assert not file_path.startswith(root_str), (
        f"stdlib queue.__file__ points inside the repo: {file_path}"
    )


def test_mcp_package_not_shadowed():
    """The old ``mcp`` package is gone: ``import mcp`` either fails or resolves outside the repo."""
    result = _run(
        "import json\n"
        "try:\n"
        "    import mcp\n"
        "    print(json.dumps({'file': str(mcp.__file__), 'error': ''}))\n"
        "except ModuleNotFoundError as e:\n"
        "    print(json.dumps({'file': None, 'error': type(e).__name__}))\n"
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout.strip())
    file_path = data.get("file")
    root_str = str(ROOT)
    if file_path is not None:
        assert not file_path.startswith(root_str), (
            f"mcp.__file__ points inside the repo: {file_path}"
        )
    # Either resolved outside the repo, or raised ModuleNotFoundError.
    assert file_path is not None or data["error"] == "ModuleNotFoundError"
