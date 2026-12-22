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


def _pick_thumbnails(args: Job) -> Job:
    from visual import thumbnail

    asset_id = str(_require(args, "asset_id", "pick_thumbnails"))
    n = int(args["n"]) if args.get("n") is not None else 5
    result = thumbnail.pick_thumbnails(asset_id, n=n, work_dir=args.get("work_dir"))
    return {"result": result,
            "note": "Picked {} thumbnail candidate(s) for asset '{}'.{}".format(
                len(result.get("candidates", [])), asset_id,
                " " + result["warning"] if result.get("warning") else "")}


def _compose_thumbnail(args: Job) -> Job:
    from visual import thumbnail

    asset_id = str(_require(args, "asset_id", "compose_thumbnail"))
    title = str(_require(args, "title", "compose_thumbnail"))
    time_value = float(args["time"]) if args.get("time") is not None else 0.0
    if _dry(args):
        result = thumbnail.compose_thumbnail(asset_id, title=title, time=time_value,
                                             logo=args.get("logo"),
                                             work_dir=args.get("work_dir"),
                                             dry_run=True)
        return _dry_run_result(
            "compose_thumbnail", result,
            "thumbnail '{}' would be composed for asset '{}'".format(title, asset_id))
    result = thumbnail.compose_thumbnail(asset_id, title=title, time=time_value,
                                         logo=args.get("logo"),
                                         work_dir=args.get("work_dir"))
    return {"result": result,
            "note": "Composed {} thumbnail(s) for asset '{}' at {}s.".format(
                len(result.get("outputs", [])), asset_id, result.get("time"))}


def _run_qc(args: Job) -> Job:
    from visual import qc as qc_module

    report = qc_module.qc(
        args.get("output"), args.get("project"),
        project_data=args.get("project_data"),
        detect_faces=args.get("detect_faces"),
        ocr=args.get("ocr"),
        judge=args.get("judge"),
        extract_envelope=args.get("extract_envelope"),
    )
    return {"result": report,
            "note": "{} quality for {}".format(report["overall"], report["source"])}


def register(registry) -> None:
    """Register the intelligence tools on *registry*."""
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
    registry.add("pick_thumbnails",
                 "Sample a registered asset and return the top-scoring thumbnail candidates by sharpness.",
                 _schema({"asset_id": {"type": "string"},
                          "n": {"type": "number", "default": 5},
                          "work_dir": {"type": "string"}},
                         ["asset_id"]),
                 _pick_thumbnails, write=False)
    registry.add("compose_thumbnail",
                 "Compose 1280x720 and 1080x1920 PNG thumbnails from a registered asset with a logo and a title.",
                 _schema({"asset_id": {"type": "string"},
                          "title": {"type": "string"},
                          "time": {"type": "number", "default": 0.0},
                          "logo": {"type": "string"},
                          "work_dir": {"type": "string"}},
                         ["asset_id", "title"]),
                 _compose_thumbnail, write=True)
    registry.add("qc",
                 "Run the CutDesk quality checks (black, frozen, audio dropout, clipping, A/V drift, garbled text, lip sync) on an output file or project and return status with timestamps.",
                 _schema({"output": {"type": "string"}, "project": {"type": "string"}},
                         []),
                 _run_qc, write=False)
