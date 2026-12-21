"""A1843: intelligence tools for the CutDesk MCP server.

Scene/shot detection tools split out of cutdesk_mcp/tools.py. Handlers
lazily import visual.scenes and project.store inside their bodies. Every
handler returns ``{"result": <structured object>, "note": <short
human-readable sentence>}``; on failure the error message names what to fix.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _detect_scenes(args: Job) -> Job:
    asset_id = str(_require(args, "asset_id", "detect_scenes"))
    threshold = float(args.get("threshold", 0.3))
    adaptive = bool(args.get("adaptive", False))
    from visual import scenes

    result = scenes.detect_scenes(asset_id, threshold=threshold, adaptive=adaptive)
    return {"result": result,
            "note": "Detected {} shot(s) in asset '{}'.".format(len(result.get("shots", [])), asset_id)}


def _split_at_scenes(args: Job) -> Job:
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
                               "clip '{}' would be split at {} scene cut(s)".format(clip_id, len(result.get("cuts", []))))
    result = scenes.split_at_scenes(project, clip_id, threshold=threshold,
                                    adaptive=adaptive, save=True)
    return {"result": result,
            "note": "Split clip '{}' into {} clip(s) at {} scene cut(s).".format(
                clip_id, result.get("clips", 0), result.get("splits", 0))}


def register(registry) -> None:
    """Register the 2 intelligence tools on *registry*."""
    registry.add("detect_scenes",
                 "Detect scene and shot boundaries in a registered asset and return the shots.",
                 _schema({"asset_id": {"type": "string"},
                          "threshold": {"type": "number", "default": 0.3},
                          "adaptive": {"type": "boolean", "default": False}},
                         ["asset_id"]), _detect_scenes)
    registry.add("split_at_scenes",
                 "Split a timeline clip at its asset's detected scene boundaries and save the project.",
                 _schema({"project_id": {"type": "string"},
                          "clip_id": {"type": "string"},
                          "threshold": {"type": "number", "default": 0.3},
                          "adaptive": {"type": "boolean", "default": False}},
                         ["project_id", "clip_id"]), _split_at_scenes, write=True)
