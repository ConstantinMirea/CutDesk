"""A1948: every tools_*.py register() must land in the live cutdesk_mcp.tools.TOOLS.

The tool modules are discovered by listing the cutdesk_mcp/ folder, never by
hardcoding a tool-name list, and no full tool set or tool count is pinned.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _discover_tool_modules():
    """Import every cutdesk_mcp/tools_*.py module found by listing the folder."""
    modules = []
    for path in sorted(_REPO_ROOT.joinpath("cutdesk_mcp").glob("tools_*.py")):
        module = importlib.import_module("cutdesk_mcp." + path.stem)
        modules.append(module)
    return modules


def test_every_tool_module_register_is_in_live_tools():
    """Each register() result must be present in the module-level TOOLS."""
    import cutdesk_mcp.tools

    # Some register() calls refresh the global WRITE_TOOLS from the registry
    # they were given; snapshot and restore it so probing fresh registries
    # here cannot shrink the global set for later tests.
    saved_write_tools = cutdesk_mcp.tools.WRITE_TOOLS
    try:
        for module in _discover_tool_modules():
            register = getattr(module, "register", None)
            if not callable(register):
                continue
            fresh = cutdesk_mcp.tools._ToolRegistry()
            register(fresh)
            assert set(fresh.tools) <= set(cutdesk_mcp.tools.TOOLS), (
                "tool module {} registered tools missing from TOOLS: {}".format(
                    module.__name__, sorted(set(fresh.tools) - set(cutdesk_mcp.tools.TOOLS))))
    finally:
        cutdesk_mcp.tools.WRITE_TOOLS = saved_write_tools
