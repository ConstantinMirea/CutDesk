"""A1843: intelligence tools for the CutDesk MCP server (scene detection).

Handlers lazily import ``visual.scenes`` and ``project.store`` inside their
bodies, so nothing below the MCP layer exists at import time. Every handler
returns ``{"result": ..., "note": ...}``; write tools support ``dry_run``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _detect_scenes(args: Job) -> Job:
    from visual import scenes

    asset_id = str(_require(args, "asset_id", "detect_scenes"))
    threshold = float(args["threshold"]) if args.get("threshold") is not None else 0.3
    adaptive = bool(args.get("adaptive", False))
    result = scenes.detect_scenes(asset_id, threshold=threshold, adaptive=adaptive,
                                  detector=str(args.get("detector", "ffmpeg")))
    return {"result": result,
            "note": "Detected {} shot(s) for asset '{}' (detector '{}').".format(
                len(result.get("shots", [])), asset_id, result.get("detector", "ffmpeg"))}


def _split_at_scenes(args: Job) -> Job:
    from project import store
    from visual import scenes

    project_id = str(_require(args, "project_id", "split_at_scenes"))
    clip_id = str(_require(args, "clip_id", "split_at_scenes"))
    threshold = float(args["threshold"]) if args.get("threshold") is not None else 0.3
    adaptive = bool(args.get("adaptive", False))
    project = store.open_project(project_id)
    if _dry(args):
        result = scenes.split_at_scenes(project, clip_id, threshold=threshold,
                                        adaptive=adaptive, save=False)
        return _dry_run_result(
            "split_at_scenes", result,
            "clip '{}' would be split at {} detected scene cut(s) in project '{}'".format(
                clip_id, len(result.get("cuts", [])), project_id))
    result = scenes.split_at_scenes(project, clip_id, threshold=threshold,
                                    adaptive=adaptive, save=True)
    return {"result": result,
            "note": "Split clip '{}' at {} detected scene cut(s); project '{}' now at version {}.".format(
                clip_id, result.get("splits", 0), project_id, result.get("version"))}


def register(registry) -> None:
    """Register the 2 intelligence tools on *registry*."""
    registry.add("detect_scenes",
                 "Detect shots in a registered asset with scene detection and return the shot boundaries.",
                 _schema({"asset_id": {"type": "string"},
                          "threshold": {"type": "number", "default": 0.3},
                          "adaptive": {"type": "boolean", "default": False},
                          "detector": {"type": "string", "default": "ffmpeg"}},
                         ["asset_id"]),
                 _detect_scenes, write=False)
    registry.add("split_at_scenes",
                 "Split a project clip at the detected scene boundaries of its asset and save the project.",
                 _schema({"project_id": {"type": "string"},
                          "clip_id": {"type": "string"},
                          "threshold": {"type": "number", "default": 0.3},
                          "adaptive": {"type": "boolean", "default": False}},
                         ["project_id", "clip_id"]),
                 _split_at_scenes, write=True)
