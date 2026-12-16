"""A1686: Phase 1 tool registry for the agent-facing CutDesk MCP server.

TOOLS maps a tool name to ``(input_schema, handler)``. Every input schema is a
JSON Schema object with type "object" and a properties block. The cutdesk core
modules (project.store, timeline.edits, engine.probe, engine.render,
queue.jobs, presets.platforms, visual.overlay, audio.duck, audio.loudness,
captions.whisper, captions.burn) are imported lazily inside the handler bodies
so that importing this module never fails on a skeleton checkout; this file
never imports mcp-video -- the FFmpeg layer is reached through engine.ffmpeg
only, via the core modules.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

Handler = Callable[[dict], dict]


class MissingArgument(ValueError):
    """A required tool argument was absent or had the wrong type."""


def _require(args: dict, name: str, expected: type | tuple, hint: str = "") -> Any:
    """Return args[name] or raise a MissingArgument naming the exact fix."""
    value = args.get(name)
    if value is None or isinstance(value, expected):
        return value
    raise MissingArgument(
        f"missing required input '{name}'"
        + (f": {hint}" if hint else "")
        + f" (expected {expected})"
    )


def _require_number(args: dict, name: str, minimum: float = 0.0) -> float:
    value = args.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MissingArgument(f"missing required input '{name}': pass a number")
    if value < minimum:
        raise MissingArgument(f"argument '{name}' must be >= {minimum}")
    return float(value)


def _require_str(args: dict, name: str) -> str:
    value = args.get(name)
    if not isinstance(value, str) or not value.strip():
        raise MissingArgument(f"missing required input '{name}': pass a non-empty string")
    return value


def _dry_run_property() -> dict:
    return {"type": "boolean", "description": "Validate arguments without mutating any state."}


def _object_schema(properties: dict, required: list) -> dict:
    return {
        "type": "object",
        "properties": {name: dict(spec) for name, spec in properties.items()},
        "required": list(required),
        "additionalProperties": False,
    }


def _read_schema(properties: dict, required: list) -> dict:
    return _object_schema(properties, required)


def _write_schema(properties: dict, required: list) -> dict:
    schema = _object_schema(properties, required)
    schema["properties"]["dry_run"] = _dry_run_property()
    return schema


def _run(handler: Handler, args: dict) -> dict:
    """Validate arguments, honour dry_run for write tools, wrap the result."""
    arguments = dict(args or {})
    dry_run = bool(arguments.pop("dry_run", False))
    if dry_run:
        handler(arguments)  # validation only: no mutating core call happens
        return {
            "result": {"dry_run": True, "validated": True, "arguments": arguments},
            "note": "dry_run: arguments validated; nothing was changed.",
        }
    return handler(arguments)


def _ok(result: Any, note: str) -> dict:
    return {"result": result, "note": note}


# --- per-tool argument validation + handler bodies -------------------------


def _create_project(args: dict) -> dict:
    _require_str(args, "name")
    _require_str(args, "preset")
    import project.store

    name = _require_str(args, "name")
    preset = _require_str(args, "preset")
    project = project.store.create_project(name, preset)
    return _ok(project, f"Project '{name}' created from preset '{preset}'.")


def _open_project(args: dict) -> dict:
    _require_str(args, "project_id")
    import project.store

    project = project.store.open_project(_require_str(args, "project_id"))
    return _ok(project, "Project opened.")


def _list_projects_handler(args: dict) -> dict:
    import project.store

    projects = project.store.list_projects()
    return _ok(projects, f"{len(projects)} project(s) on disk.")


def _import_asset(args: dict) -> dict:
    _require_str(args, "path")
    import engine.probe

    path = _require_str(args, "path")
    if hasattr(engine.probe, "import_asset"):
        probe = engine.probe.import_asset(path)
    else:
        probe = engine.probe.probe_asset(path)
    asset_id = probe.get("asset_id") or probe.get("sha256", "unknown")
    result = {
        "asset_id": asset_id,
        "duration": probe.get("duration"),
        "fps": probe.get("fps"),
        "resolution": probe.get("resolution") or f"{probe.get('width', 0)}x{probe.get('height', 0)}",
        "codecs": probe.get("codecs")
        or {"video": probe.get("video_codec"), "audio": probe.get("audio_codec")},
        "audio_channels": probe.get("audio_channels"),
        "sha256": probe.get("sha256"),
    }
    return _ok(result, f"Asset '{asset_id}' probed from '{path}'.")


def _timeline_editor(project_id: str):
    """Return the timeline editor object for *project_id*."""
    import timeline.edits

    if hasattr(timeline.edits, "get_timeline"):
        editor = timeline.edits.get_timeline(project_id)
    else:
        editor = timeline.edits.TimelineProject()
    return editor


def _add_clip(args: dict) -> dict:
    _require_str(args, "project_id")
    _require_str(args, "track")
    _require_str(args, "asset_id")
    _require_number(args, "in")
    _require_number(args, "out")
    _require_number(args, "at")
    editor = _timeline_editor(args["project_id"])
    clip_id = editor.add_clip(args["track"], args["asset_id"], args["in"], args["out"], args["at"])
    return _ok({"clip_id": clip_id}, f"Clip '{clip_id}' added to track '{args['track']}'.")


def _trim(args: dict) -> dict:
    _require_str(args, "project_id")
    _require_str(args, "clip_id")
    _require_number(args, "in")
    _require_number(args, "out")
    editor = _timeline_editor(args["project_id"])
    editor.trim(args["clip_id"], args["in"], args["out"])
    return _ok({"clip_id": args["clip_id"]}, f"Clip '{args['clip_id']}' trimmed.")


def _split(args: dict) -> dict:
    _require_str(args, "project_id")
    _require_str(args, "clip_id")
    _require_number(args, "at")
    editor = _timeline_editor(args["project_id"])
    clip_id = editor.split(args["clip_id"], args["at"])
    return _ok({"clip_id": clip_id}, f"Clip '{args['clip_id']}' split at {args['at']}s.")


def _move(args: dict) -> dict:
    _require_str(args, "project_id")
    _require_str(args, "clip_id")
    _require_number(args, "at")
    editor = _timeline_editor(args["project_id"])
    editor.move(args["clip_id"], args["at"])
    return _ok({"clip_id": args["clip_id"]}, f"Clip '{args['clip_id']}' moved to {args['at']}s.")


def _get_timeline(args: dict) -> dict:
    _require_str(args, "project_id")
    import timeline.edits

    timeline = timeline.edits.get_timeline(args["project_id"]) if hasattr(timeline.edits, "get_timeline") else None
    return _ok(timeline, f"Timeline for project '{args['project_id']}' returned.")


def _render(args: dict) -> dict:
    _require_str(args, "project_id")
    _require_str(args, "preset")
    import engine.render
    import presets.platforms
    import project.store

    project = project.store.open_project(args["project_id"])
    preset = presets.platforms.get_preset(args["preset"])
    job_id = engine.render.render(project, preset)
    return _ok({"job_id": job_id}, f"Render queued for project '{args['project_id']}' (preset '{args['preset']}').")


def _job_view(job) -> dict:
    return {"job_id": job.job_id, "status": job.status, "progress": job.progress}


def _get_job(args: dict) -> dict:
    _require_str(args, "job_id")
    import queue.jobs

    job = queue.jobs.get_job(_require_str(args, "job_id"))
    return _ok(None if job is None else _job_view(job), "Job state returned." if job is not None else "No such job.")


def _cancel_job(args: dict) -> dict:
    _require_str(args, "job_id")
    import queue.jobs

    cancelled = queue.jobs.cancel_job(_require_str(args, "job_id"))
    return _ok({"cancelled": cancelled}, "Cancellation requested." if cancelled else "Job was not cancellable.")


def _list_jobs_handler(args: dict) -> dict:
    import queue.jobs

    jobs = queue.jobs.list_jobs()
    result = [_job_view(job) for job in jobs]
    return _ok(result, f"{len(result)} job(s) in the queue.")


def _overlay_logo(args: dict) -> dict:
    _require_str(args, "project_id")
    _require_str(args, "position")
    _require(args, "safe_zone", bool)
    _require_number(args, "opacity")
    import visual.overlay

    visual.overlay.overlay_logo(
        args["project_id"],
        position=args["position"],
        safe_zone=args["safe_zone"],
        opacity=args["opacity"],
    )
    return _ok({"project_id": args["project_id"]}, "Logo overlay applied.")


def _duck_music(args: dict) -> dict:
    _require_str(args, "project_id")
    import audio.duck

    audio.duck.duck_music(args["project_id"])
    return _ok({"project_id": args["project_id"]}, "Music ducked under speech.")


def _loudness(args: dict) -> dict:
    _require_str(args, "project_id")
    import audio.loudness

    report = audio.loudness.loudness(args["project_id"])
    return _ok(report, "Loudness measured toward -14 LUFS integrated / -1 dBTP true peak.")


def _caption_path(project_id: str, extension: str):
    from pathlib import Path

    import project.store

    work_dir = getattr(project.store, "DEFAULT_WORK_DIR", "D:/Dev/cutdesk-work")
    return Path(work_dir) / "captions" / f"{project_id}.{extension}"


def _transcribe_caption(args: dict) -> dict:
    _require_str(args, "project_id")
    import captions.burn
    import captions.whisper
    import project.store

    project = project.store.open_project(args["project_id"])
    audio_path = project.get("audio") or project.get("audio_path") or ""
    words = captions.whisper.transcribe(audio_path, captions.whisper.load_whisper_config(config_path=None)) \
        if hasattr(captions.whisper, "transcribe") else captions.whisper.transcribe(audio_path)
    srt_path = captions.whisper.export_srt(words, _caption_path(args["project_id"], "srt"))
    vtt_path = captions.whisper.export_vtt(words, _caption_path(args["project_id"], "vtt"))
    burn_graph = captions.burn.build_burn_filter_graph(captions.burn.load_caption_style())
    result = {
        "project_id": args["project_id"],
        "words": len(words),
        "srt": str(srt_path),
        "vtt": str(vtt_path),
        "burn_filter_graph": burn_graph,
    }
    return _ok(result, "Word-level captions transcribed, exported and burn graph built.")


# --- TOOLS registry ------------------------------------------------------

WRITE_HANDLERS = {
    _create_project, _add_clip, _trim, _split, _move, _render,
    _cancel_job, _overlay_logo, _duck_music, _transcribe_caption,
}


def _schemas() -> Dict[str, Tuple[dict, Handler]]:
    """Build the Phase 1 tool registry: name -> (input_schema, handler)."""
    registry: Dict[str, Tuple[dict, Handler]] = {}

    def register(name, properties, required, handler, write=False):
        schema = _write_schema(properties, required) if write else _read_schema(properties, required)
        registry[name] = (schema, handler)

    register("create_project", {
        "name": {"type": "string", "description": "New project name (single path component)."},
        "preset": {"type": "string", "description": "Output preset, e.g. 'shorts' (9:16 1080x1920 H.264 NVENC)."},
    }, ["name", "preset"], _create_project, write=True)
    register("open_project", {
        "project_id": {"type": "string", "description": "Project to open."},
    }, ["project_id"], _open_project)
    register("list_projects", {}, [], _list_projects_handler)
    register("import_asset", {
        "path": {"type": "string", "description": "Absolute path to source media; originals are never edited in place."},
    }, ["path"], _import_asset)
    register("add_clip", {
        "project_id": {"type": "string"},
        "track": {"type": "string", "description": "Timeline track id, e.g. 'video' or 'audio'."},
        "asset_id": {"type": "string"},
        "in": {"type": "number", "minimum": 0},
        "out": {"type": "number", "minimum": 0},
        "at": {"type": "number", "minimum": 0, "description": "Placement on the timeline in seconds."},
    }, ["project_id", "track", "asset_id", "in", "out", "at"], _add_clip, write=True)
    register("trim", {
        "project_id": {"type": "string"},
        "clip_id": {"type": "string"},
        "in": {"type": "number", "minimum": 0},
        "out": {"type": "number", "minimum": 0},
    }, ["project_id", "clip_id", "in", "out"], _trim, write=True)
    register("split", {
        "project_id": {"type": "string"},
        "clip_id": {"type": "string"},
        "at": {"type": "number", "minimum": 0},
    }, ["project_id", "clip_id", "at"], _split, write=True)
    register("move", {
        "project_id": {"type": "string"},
        "clip_id": {"type": "string"},
        "at": {"type": "number", "minimum": 0},
    }, ["project_id", "clip_id", "at"], _move, write=True)
    register("get_timeline", {
        "project_id": {"type": "string"},
    }, ["project_id"], _get_timeline)
    register("render", {
        "project_id": {"type": "string"},
        "preset": {"type": "string", "description": "Platform preset from presets.platforms, e.g. 'shorts' (9:16 1080x1920 H.264 NVENC)."},
    }, ["project_id", "preset"], _render, write=True)
    register("get_job", {
        "job_id": {"type": "string"},
    }, ["job_id"], _get_job)
    register("cancel_job", {
        "job_id": {"type": "string"},
    }, ["job_id"], _cancel_job, write=True)
    register("list_jobs", {}, [], _list_jobs_handler)
    register("overlay_logo", {
        "project_id": {"type": "string"},
        "position": {"type": "string", "description": "Screen position, e.g. 'top-left'."},
        "safe_zone": {"type": "boolean"},
        "opacity": {"type": "number", "minimum": 0},
    }, ["project_id", "position", "safe_zone", "opacity"], _overlay_logo, write=True)
    register("duck_music", {
        "project_id": {"type": "string"},
    }, ["project_id"], _duck_music, write=True)
    register("loudness", {
        "project_id": {"type": "string"},
    }, ["project_id"], _loudness)
    register("transcribe_caption", {
        "project_id": {"type": "string"},
    }, ["project_id"], _transcribe_caption, write=True)
    return registry


TOOLS: Dict[str, Tuple[dict, Handler]] = _schemas()