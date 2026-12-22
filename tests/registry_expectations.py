"""A1905: shared registry-derived expectations for MCP tool tests.

Every expectation is derived from the live ``cutdesk_mcp.tools`` registry at
call time, so adding a tool touches no pinned name list or count. No tool name
list and no tool count is hardcoded here.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _mirror_tool_names() -> set:
    """Names of the resource-mirror tools merged in from ``cutdesk_mcp.resources``."""
    import cutdesk_mcp.resources

    return {name for name, _description, _uri in cutdesk_mcp.resources._MIRROR_TOOLS}


def live_tool_names() -> set:
    """Names in ``cutdesk_mcp.tools.TOOLS`` minus the resource-mirror tools."""
    import cutdesk_mcp.tools

    return set(cutdesk_mcp.tools.TOOLS) - _mirror_tool_names()


def write_tool_names() -> set:
    """Names in ``cutdesk_mcp.tools.WRITE_TOOLS``."""
    import cutdesk_mcp.tools

    return set(cutdesk_mcp.tools.WRITE_TOOLS)


def assert_registry_shape(tools_module) -> None:
    """Check every tool in *tools_module* and every name in its WRITE_TOOLS.

    Every entry must have a non-empty string description, a JSON Schema object
    (``type == "object"`` with a dict ``properties``) and a callable handler,
    and every name in ``WRITE_TOOLS`` must exist in ``TOOLS`` with a boolean
    ``dry_run`` property.
    """
    for name, entry in tools_module.TOOLS.items():
        schema, handler = entry
        description = schema.get("description")
        assert isinstance(description, str) and description, (
            "tool '{}' must carry a non-empty description".format(name))
        assert schema.get("type") == "object", (
            "tool '{}' schema must be a JSON Schema object".format(name))
        assert isinstance(schema.get("properties"), dict), (
            "tool '{}' schema needs a properties block".format(name))
        assert callable(handler), "tool '{}' has no handler".format(name)
    for name in tools_module.WRITE_TOOLS:
        assert name in tools_module.TOOLS, "write tool '{}' is missing from TOOLS".format(name)
        dry_run = tools_module.TOOLS[name][0].get("properties", {}).get("dry_run")
        assert dry_run is not None and dry_run.get("type") == "boolean", (
            "write tool '{}' must expose a boolean dry_run".format(name))
