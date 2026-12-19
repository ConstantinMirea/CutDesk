"""A1768: hermetic tests that mcp/REFERENCE.md is a fresh, complete, generated
reference for mcp.tools.TOOLS, and that README.md documents the Phase 8
deliverables (config table, install/upgrade/uninstall, revert, tunnel,
security model, and a pointer to the MCP tool reference).

Self-contained: inserts the repo root into sys.path and imports the generator
(scripts/gen_mcp_reference.py) plus mcp.tools directly. On this base
mcp/tools.py imports ``_TIMELINES`` from mcp.tools_core but tools_core no
longer defines it (A1739 drift), so a plain ``import mcp.tools`` raises
ImportError. A tiny compatibility shim supplies the missing module attribute
before importing mcp.tools; this is a no-op once the base defines it, and it
keeps these tests out of the (out-of-scope) core files.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest


def _tools_module():
    """Import mcp.tools, applying the base-drift _TIMELINES shim first."""
    import mcp.tools_core as tools_core
    if not hasattr(tools_core, "_TIMELINES"):
        tools_core._TIMELINES = {}
    import mcp.tools as tools_module
    return tools_module


@pytest.fixture(scope="module")
def tools():
    return _tools_module()


def _generator():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gen_mcp_reference", REPO_ROOT / "scripts" / "gen_mcp_reference.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reference_md_is_up_to_date():
    gen = _generator()
    expected = gen.render_reference()
    actual = (REPO_ROOT / "mcp" / "REFERENCE.md").read_text(encoding="utf-8")
    assert actual == expected, (
        "mcp/REFERENCE.md is stale; run `python scripts/gen_mcp_reference.py`"
    )


def test_reference_lists_every_tool(tools):
    text = (REPO_ROOT / "mcp" / "REFERENCE.md").read_text(encoding="utf-8")
    for name in tools.TOOLS:
        schema, _handler = tools.TOOLS[name]
        assert "## {}\n".format(name) in text, "missing tool header: " + name
        assert schema.get("description", "") in text, "missing description for " + name
        # Every tool entry carries the write/async/job/GPU/Example metadata.
        block = text.split("## " + name + "\n", 1)[1]
        for field in ("write: ", "async/job: ", "GPU: ", "Example"):
            assert field in block, "missing '" + field + "' in tool " + name


def test_stale_reference_detected(tools, monkeypatch):
    gen = _generator()
    checked_in = (REPO_ROOT / "mcp" / "REFERENCE.md").read_text(encoding="utf-8")
    probe = {
        "type": "object",
        "description": "A1768 freshness probe; added only in-process.",
        "properties": {"echo": {"type": "string"}},
        "required": ["echo"],
    }
    probe_handler = lambda args: {"result": {}, "note": "probe"}  # noqa: E731
    original = dict(tools.TOOLS)
    try:
        tools.TOOLS["zz_freshness_probe"] = (probe, probe_handler)
        stale = gen.render_reference()
        assert stale != checked_in, (
            "render_reference() did not change after adding a tool; the "
            "freshness test would never catch a stale reference"
        )
    finally:
        tools.TOOLS.clear()
        tools.TOOLS.update(original)


def test_readme_config_and_deliverables():
    with open(REPO_ROOT / "config.toml", "rb") as handle:
        config = tomllib.load(handle)

    keys = []
    for section, values in config.items():
        for key in values:
            keys.append(section + "." + key)

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for key in keys:
        assert key in readme, "README config table is missing " + key

    for phrase in (
        "## Configuration",
        "install",
        "upgrade",
        "uninstall",
        "## Revert",
        "## Tunnel",
        "## Security model",
        "## MCP tool reference",
        "mcp/REFERENCE.md",
    ):
        assert phrase in readme, "README is missing deliverable: " + phrase
