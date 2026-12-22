"""A1948: every cutdesk_mcp/tools_*.py register() must land in the live TOOLS.

Tool modules are discovered by listing the cutdesk_mcp/ folder, so a new
domain module is covered automatically. No tool-name list is hardcoded and
neither the full tool set nor a tool count is pinned.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import cutdesk_mcp.tools


def _discover_tool_modules():
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    for path in sorted(Path("cutdesk_mcp").glob("tools_*.py")):
        module = importlib.import_module("cutdesk_mcp.{}".format(path.stem))
        yield path.stem, module


def test_every_tool_module_register_is_in_live_tools():
    for stem, module in _discover_tool_modules():
        register = getattr(module, "register", None)
        if not callable(register):
            continue
        fresh = cutdesk_mcp.tools._ToolRegistry()
        register(fresh)
        missing = set(fresh.tools) - set(cutdesk_mcp.tools.TOOLS)
        assert not missing, (
            "{} registers tools missing from cutdesk_mcp.tools.TOOLS: {}".format(
                stem, sorted(missing)))
