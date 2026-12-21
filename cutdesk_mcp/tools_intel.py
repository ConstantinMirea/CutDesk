"""A1843: the scene/shot-detection tools for the CutDesk MCP server.

Registers ``detect_scenes`` (read-only) and ``split_at_scenes`` (write, with
the standard dry_run flag) on cutdesk_mcp.tools' _ToolRegistry. The heavy
modules (visual.scenes, project.store) are imported lazily inside the handler
bodies, so nothing below the MCP layer exists at import time. Every handler
returns ``{"result": <structured object>, "note": <short sentence>}`` and on
failure the error message names what to fix.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import (
    _dry,
    _dry_run_result,
    _require,
    _schema,
)

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _detect_scenes(args: Job) -> Job:
    """Read-only scene detection for one registered asset."""
    asset_id = str(_require(args, "asset_id", "detect_scenes"))
    threshold = float(args.get("threshold", 0.3))
    adaptive = bool(args.get("adaptive", False))
    from visual import scenes

    result = scenes.detect_scenes(asset_id, threshold=threshold, adaptive=adaptive)
    return {"result": result,
            "note": "Detected {} shot(s) in asset '{}'.".format(len(result["shots"]), asset_id)}


def _split_at_scenes(args: Job) -> Job:
    """Split a project clip at its detected scene cuts; dry_run saves nothing."""
    project_id = str(_require(args, "project_id", "split_at_scenes"))
    clip_id = str(_require(args, "clip_id", "split_at_scenes"))
    threshold = float(args.get("threshold", 0.3))
    adaptive = bool(args.get("adaptive", False))
    from project import store
    from visual import scenes

    project = store.open_project(project_id)
    if _dry(args):
        result = scenes.split_at_scenes(project, clip_id, threshold=threshold,
                                        adaptive=adaptive, save=False)
        return _dry_run_result("split_at_scenes", result,
                               "clip '{}' would be split into {} clip(s)".format(
                                   clip_id, result["clips"]))
    result = scenes.split_at_scenes(project, clip_id, threshold=threshold,
                                    adaptive=adaptive, save=True)
    return {"result": result,
            "note": "Split clip '{}' at {} cut(s); project '{}' is now at version {}.".format(
                clip_id, result["splits"], project_id, result["version"])}


def register(registry) -> None:
    """Register the 2 scene tools on *registry* (a cutdesk_mcp.tools._ToolRegistry)."""
    registry.add("detect_scenes",
                 "Detect scene shots in a registered video asset and return frame-exact cut points.",
                 _schema({"asset_id": {"type": "string"},
                         "threshold": {"type": "number", "default": 0.3},
                         "adaptive": {"type": "boolean", "default": False}},
                        ["asset_id"]),
                 _detect_scenes, write=False)
    registry.add("split_at_scenes",
                 "Split a project clip at its detected scene cuts, saving the project once.",
                 _schema({"project_id": {"type": "string"},
                         "clip_id": {"type": "string"},
                         "threshold": {"type": "number", "default": 0.3},
                         "adaptive": {"type": "boolean", "default": False}},
                        ["project_id", "clip_id"]),
                 _split_at_scenes, write=True)