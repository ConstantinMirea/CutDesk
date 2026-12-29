"""A1686: the Phase 1 agent-facing tool registry for the CutDesk MCP server.

A1727: the tool handlers were split into domain modules (cutdesk_mcp.tools_core for
the project, timeline, render and job tools and cutdesk_mcp.tools_media for the media
tools) so later jobs can edit disjoint files; this module stays the aggregator
and the only module cutdesk_mcp/server.py imports.

TOOLS maps a tool name to ``(input_schema, handler)``. Every input_schema is a
JSON Schema object (``type: "object"`` with a ``properties`` block and a
non-empty ``description``); write-tool schemas also carry a ``dry_run``
boolean. Handlers lazily import the CutDesk core modules inside their bodies
(project.store, timeline.edits, engine.probe, engine.render, jobqueue.jobs,
presets.platforms, visual.overlay, audio.duck, audio.loudness,
captions.whisper, captions.burn) so nothing below the MCP layer exists at
import time and this module never imports mcp-video directly.
Every handler returns ``{"result": <structured object>, "note": <short
human-readable sentence>}``; on failure the error message names what to fix.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

from cutdesk_mcp.tools_core import (
    _TIMELINES,
    _as_float,
    _dry,
    _dry_run_result,
    _get_timeline,
    _require,
    _schema,
    _with_dry_run,
)
import cutdesk_mcp.tools_core
import cutdesk_mcp.tools_agent
import cutdesk_mcp.tools_audio
import cutdesk_mcp.tools_intel
import cutdesk_mcp.tools_io
import cutdesk_mcp.tools_media
import cutdesk_mcp.tools_render
import cutdesk_mcp.tools_recipe
import cutdesk_mcp.tools_speech
import cutdesk_mcp.tools_timeline
import cutdesk_mcp.tools_visual

Job = Dict[str, Any]
Handler = Callable[[Job], Job]

#: Names of tools that mutate state; each schema carries a dry_run flag.
WRITE_TOOLS = frozenset({
    "create_project", "add_clip", "trim", "split", "move", "render",
    "cancel_job", "overlay_logo", "duck_music", "loudness", "transcribe_caption",
    "import_asset", "apply_lut", "adjust_color", "split_at_scenes",
    "duplicate_project", "delete_project", "retry_job", "set_fit",
    "ripple_delete", "replace_clip", "set_layer_order",
    "render_range", "render_frame", "contact_sheet", "generate_proxy",
    "undo", "redo", "snapshot", "restore_snapshot",
})


class _ToolRegistry:
    """Collect tool registrations; reject duplicates and empty descriptions."""

    def __init__(self) -> None:
        self.tools: Dict[str, Tuple[Dict[str, Any], Handler]] = {}

    def add(self, name: str, description: str, schema: Dict[str, Any],
            handler: Handler, write: bool = False) -> None:
        if name in self.tools:
            raise ValueError("duplicate tool name '{}' in MCP registry".format(name))
        if not isinstance(description, str) or not description:
            raise ValueError("tool '{}' requires a non-empty description".format(name))
        # Write tools get the dry_run flag added to their schema; the
        # registry stays the spec-shape (input_schema, handler) pair.
        full = _with_dry_run(schema) if write else dict(schema)
        full["description"] = description
        self.tools[name] = (full, handler)


def _build_registry() -> Dict[str, Tuple[Dict[str, Any], Handler]]:
    registry = _ToolRegistry()
    cutdesk_mcp.tools_core.register(registry)
    cutdesk_mcp.tools_timeline.register(registry)
    cutdesk_mcp.tools_media.register(registry)
    cutdesk_mcp.tools_intel.register(registry)
    cutdesk_mcp.tools_visual.register(registry)
    cutdesk_mcp.tools_render.register(registry)
    cutdesk_mcp.tools_recipe.register(registry)
    cutdesk_mcp.tools_agent.register(registry)
    cutdesk_mcp.tools_audio.register(registry)
    cutdesk_mcp.tools_speech.register(registry)
    cutdesk_mcp.tools_io.register(registry)
    import engine.plugins
    engine.plugins.load_plugins(registry)
    # Final refresh, last regardless of module order: some register() calls
    # above already refreshed the global WRITE_TOOLS from a partial registry,
    # so recompute it now from the completed registry.
    WRITE_TOOLS = frozenset(
        name for name, (schema, _handler) in registry.tools.items()
        if "dry_run" in schema.get("properties", {}))
    globals()["WRITE_TOOLS"] = WRITE_TOOLS
    return registry.tools


#: Tool registry: tool name -> (input_schema, handler).
TOOLS: Dict[str, Tuple[Dict[str, Any], Handler]] = _build_registry()