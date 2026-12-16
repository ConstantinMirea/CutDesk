"""A1686: CutDesk Phase 1 tool registry for the agent-facing MCP server.

Every tool maps to a (JSON Schema, handler) pair. Handlers return
``{"result": <structured object>, "note": <one short sentence>}``; write tools
additionally take a ``dry_run`` boolean that validates arguments and returns the
would-be result without calling the mutating core function.

Core cutdesk modules are lazy-imported inside handler bodies only, never at
module import time, and ``mcp-video`` is never imported here: the FFmpeg layer
goes through ``engine.ffmpeg`` alone.
"""

from __future__ import annotations

from typing import Any, Callable

Handler = Callable[[dict], dict]


# --- helpers -----------------------------------------------------------------


def _err(exc: BaseException) -> str:
    """One short sentence naming what the caller should fix."""
    return str(exc) or exc.__class__.__name__


def error_message(exc: BaseException) -> str:
    """Public alias for the fix-it error sentence used by the server layer."""
    return _err(exc)


def _require(args: dict, name: str) -> Any:
    """Fetch a required argument, raising a fix-it message when it is absent."""
    value = args.get(name)
    if value is None:
        raise ValueError(f"missing required input '{name}'")
    return value


def _call(module: Any, names: tuple[str, ...], *args: Any, **kwargs: Any) -> Any:
    """Call the first existing function of *module* among *names*.

    Lets this layer adapt to the exact call surface of each core module without
    importing it at module load time.
    """
    for name in names:
        fn = getattr(module, name, None)
        if callable(fn):
            return fn(*args, **kwargs)
    raise AttributeError(
        "module has no callable of " + "/".join(names) + "; fix the core module API"
    )


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {"value": value}


# --- schema helpers ----------------------------------------------------------------


def _str(description: str) -> dict:
    return {"type": "string", "description": description}


def _num(description: str) -> dict:
    return {"type": "number", "description": description}


def _bool(description: str, default: bool = False) -> dict:
    return {"type": "boolean", "description": description, "default": default}


def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required}


def _write_schema(properties: dict, required: list[str]) -> dict:
    properties = dict(properties)
    properties["dry_run"] = _bool(
        "validate arguments and return the would-be result without mutating"
    )
    return _schema(properties, required)


# --- write handlers ---------------------------------------------------------------


def _create_project(args: dict) -> dict:
    name = _require(args, "name")
    preset = args.get("preset", "shorts")
    dry_run = bool(args.get("dry_run", False))
    if dry_run:
        return {
            "result": {"name": name, "preset": preset, "dry_run": True},
            "note": f"dry run: would create project '{name}' with preset '{preset}'",
        }
    from project import store

    project = store.create_project(name, preset)
    project_id = project.get("id") if isinstance(project, dict) else project
    return {
        "result": {"project_id": project_id, "name": name, "preset": preset},
        "note": f"created project '{name}'",
    }


def _add_clip(args: dict) -> dict:
    project_id = _require(args, "project_id")
    track = _require(args, "track")
    asset_id = _require(args, "asset_id")
    in_point = _require(args, "in")
    out_point = _require(args, "out")
    at = _require(args, "at")
    dry_run = bool(args.get("dry_run", False))
    if dry_run:
        return {
            "result": {"project_id": project_id, "track": track, "asset_id": asset_id,
                       "in": in_point, "out": out_point, "at": at, "dry_run": True},
            "note": "dry run: would add a clip to the timeline",
        }
    from timeline import edits

    clip_id = _call(edits, ("add_clip",), project_id, track, asset_id,
                    float(in_point), float(out_point), float(at))
    return {"result": {"project_id": project_id, "clip_id": clip_id},
            "note": f"added clip '{clip_id}' on track '{track}'"}


def _trim(args: dict) -> dict:
    project_id = _require(args, "project_id")
    clip_id = _require(args, "clip_id")
    in_point = _require(args, "in")
    out_point = _require(args, "out")
    dry_run = bool(args.get("dry_run", False))
    if dry_run:
        return {
            "result": {"project_id": project_id, "clip_id": clip_id,
                       "in": in_point, "out": out_point, "dry_run": True},
            "note": "dry run: would trim the clip",
        }
    from timeline import edits

    _call(edits, ("trim",), project_id, clip_id, float(in_point), float(out_point))
    return {"result": {"project_id": project_id, "clip_id": clip_id},
            "note": f"trimmed clip '{clip_id}'"}


def _split(args: dict) -> dict:
    project_id = _require(args, "project_id")
    clip_id = _require(args, "clip_id")
    at = _require(args, "at")
    dry_run = bool(args.get("dry_run", False))
    if dry_run:
        return {
            "result": {"project_id": project_id, "clip_id": clip_id, "at": at, "dry_run": True},
            "note": "dry run: would split the clip",
        }
    from timeline import edits

    _call(edits, ("split",), project_id, clip_id, float(at))
    return {"result": {"project_id": project_id, "clip_id": clip_id},
            "note": f"split clip '{clip_id}' at {at}s"}


def _move(args: dict) -> dict:
    project_id = _require(args, "project_id")
    clip_id = _require(args, "clip_id")
    at = _require(args, "at")
    dry_run = bool(args.get("dry_run", False))
    if dry_run:
        return {
            "result": {"project_id": project_id, "clip_id": clip_id, "at": at, "dry_run": True},
            "note": "dry run: would move the clip",
        }
    from timeline import edits

    _call(edits, ("move",), project_id, clip_id, float(at))
    return {"result": {"project_id": project_id, "clip_id": clip_id},
            "note": f"moved clip '{clip_id}' to {at}s"}


def _render(args: dict) -> dict:
    project_id = _require(args, "project_id")
    preset = args.get("preset", "shorts")
    dry_run = bool(args.get("dry_run", False))
    if dry_run:
        return {
            "result": {"project_id": project_id, "preset": preset, "dry_run": True},
            "note": f"dry run: would render project '{project_id}' with preset '{preset}'",
        }
    from engine import render as render_module
    from presets import platforms

    project = _call(platforms, ("get_preset",), preset)
    job_id = _call(render_module, ("render",),
                   {"project_id": project_id, "preset": preset, "name": project_id}, project)
    return {"result": {"job_id": job_id},
            "note": f"queued NVENC render job '{job_id}' for project '{project_id}'"}


def _cancel_job(args: dict) -> dict:
    job_id = _require(args, "job_id")
    dry_run = bool(args.get("dry_run", False))
    if dry_run:
        return {"result": {"job_id": job_id, "dry_run": True},
                "note": "dry run: would cancel the job"}
    from queue import jobs

    cancelled = _call(jobs, ("cancel_job",), job_id)
    return {"result": {"job_id": job_id, "cancelled": bool(cancelled)},
            "note": f"cancel requested for job '{job_id}'"}


def _overlay_logo(args: dict) -> dict:
    project_id = _require(args, "project_id")
    position = _require(args, "position")
    safe_zone = args.get("safe_zone", True)
    opacity = args.get("opacity", 1.0)
    dry_run = bool(args.get("dry_run", False))
    if dry_run:
        return {
            "result": {"project_id": project_id, "position": position,
                       "safe_zone": safe_zone, "opacity": opacity, "dry_run": True},
            "note": "dry run: would overlay the logo",
        }
    from visual import overlay

    result = _call(overlay, ("apply_logo", "overlay_logo", "add_overlay"),
                   project_id, position, safe_zone, float(opacity))
    return {"result": _as_dict(result), "note": f"logo overlaid at '{position}'"}


def _duck_music(args: dict) -> dict:
    project_id = _require(args, "project_id")
    dry_run = bool(args.get("dry_run", False))
    if dry_run:
        return {"result": {"project_id": project_id, "dry_run": True},
                "note": "dry run: would duck the music under speech"}
    from audio import duck

    result = _call(duck, ("duck_music", "duck"), project_id)
    return {"result": _as_dict(result), "note": "music ducked under speech"}


def _loudness(args: dict) -> dict:
    project_id = _require(args, "project_id")
    dry_run = bool(args.get("dry_run", False))
    if dry_run:
        return {
            "result": {"project_id": project_id, "target_lufs": -14, "target_tp": -1.0,
                       "dry_run": True},
            "note": "dry run: would normalise to -14 LUFS integrated / -1 dBTP true peak",
        }
    from audio import loudness

    result = _call(loudness, ("normalize", "loudnorm", "apply_loudnorm"), project_id)
    return {"result": _as_dict(result),
            "note": "audio normalised to -14 LUFS integrated / -1 dBTP true peak"}


def _transcribe_caption(args: dict) -> dict:
    project_id = _require(args, "project_id")
    dry_run = bool(args.get("dry_run", False))
    if dry_run:
        return {
            "result": {"project_id": project_id, "dry_run": True,
                       "outputs": ["burned-in captions", "srt", "vtt"]},
            "note": "dry run: would transcribe, burn captions and export SRT/VTT",
        }
    from captions import whisper, burn

    words = _call(whisper, ("transcribe",), project_id)
    result = _call(burn, ("burn_captions", "burn", "build_burn_filter_graph"), project_id, words)
    return {"result": _as_dict(result),
            "note": "burned-in captions written plus SRT/VTT export queued"}


# --- read-only handlers --------------------------------------------------------------


def _open_project(args: dict) -> dict:
    project_id = _require(args, "project_id")
    from project import store

    project = store.open_project(project_id)
    return {"result": _as_dict(project), "note": f"opened project '{project_id}'"}


def _list_projects(args: dict) -> dict:
    from project import store

    names = store.list_projects()
    return {"result": {"projects": list(names)},
            "note": f"{len(names)} project(s) on disk"}


def _import_asset(args: dict) -> dict:
    path = _require(args, "path")
    from engine import probe

    info = _call(probe, ("import_asset", "probe_asset"), path)
    if isinstance(info, dict):
        result = {key: info.get(key) for key in
                  ("asset_id", "duration", "fps", "resolution", "codecs",
                   "audio_channels", "sha256")}
    else:
        result = {"asset": info}
    return {"result": result, "note": f"imported asset from '{path}'"}


def _get_timeline(args: dict) -> dict:
    project_id = _require(args, "project_id")
    from timeline import edits

    timeline = _call(edits, ("get_timeline",), project_id)
    return {"result": _as_dict(timeline), "note": f"timeline for project '{project_id}'"}


def _get_job(args: dict) -> dict:
    job_id = _require(args, "job_id")
    from queue import jobs

    job = _call(jobs, ("get_job",), job_id)
    if job is None:
        raise KeyError(f"no job '{job_id}'; call list_jobs first to see job ids")
    if isinstance(job, dict):
        snapshot = job
    else:
        snapshot = {"job_id": getattr(job, "job_id", job_id),
                    "status": getattr(job, "status", None),
                    "progress": getattr(job, "progress", None)}
    return {"result": snapshot, "note": f"job '{job_id}' status reported"}


def _list_jobs(args: dict) -> dict:
    from queue import jobs

    job_list = _call(jobs, ("list_jobs",)) or []
    rendered = [_as_dict(job) if not isinstance(job, dict)
                else {"job_id": job.get("job_id"), "status": job.get("status")}
                for job in job_list]
    return {"result": {"jobs": rendered}, "note": f"{len(rendered)} job(s) in the queue"}


# --- registry -----------------------------------------------------------------------


def _write_props(properties: dict) -> dict:
    return properties


TOOLS: dict[str, tuple[dict, Handler]] = {
    "create_project": (
        _write_schema(
            {"name": _str("project name"),
             "preset": _str("platform preset, default 'shorts' (9:16 1080x1920 H.264 NVENC)")},
            ["name"],
        ),
        _create_project,
    ),
    "open_project": (
        _schema({"project_id": _str("project id to open")}, ["project_id"]),
        _open_project,
    ),
    "list_projects": (
        _schema({}, []),
        _list_projects,
    ),
    "import_asset": (
        _schema({"path": _str("absolute path to the source media file")}, ["path"]),
        _import_asset,
    ),
    "add_clip": (
        _write_schema(
            {"project_id": _str("project id"),
             "track": _str("timeline track name"),
             "asset_id": _str("asset id from import_asset"),
             "in": _num("source in-point in seconds"),
             "out": _num("source out-point in seconds"),
             "at": _num("timeline position in seconds")},
            ["project_id", "track", "asset_id", "in", "out", "at"],
        ),
        _add_clip,
    ),
    "trim": (
        _write_schema(
            {"project_id": _str("project id"),
             "clip_id": _str("clip id to trim"),
             "in": _num("new source in-point in seconds"),
             "out": _num("new source out-point in seconds")},
            ["project_id", "clip_id", "in", "out"],
        ),
        _trim,
    ),
    "split": (
        _write_schema(
            {"project_id": _str("project id"),
             "clip_id": _str("clip id to split"),
             "at": _num("split position in seconds")},
            ["project_id", "clip_id", "at"],
        ),
        _split,
    ),
    "move": (
        _write_schema(
            {"project_id": _str("project id"),
             "clip_id": _str("clip id to move"),
             "at": _num("new timeline position in seconds")},
            ["project_id", "clip_id", "at"],
        ),
        _move,
    ),
    "get_timeline": (
        _schema({"project_id": _str("project id")}, ["project_id"]),
        _get_timeline,
    ),
    "render": (
        _write_schema(
            {"project_id": _str("project id"),
             "preset": _str("platform preset name, default 'shorts' (9:16 1080x1920 H.264 NVENC)")},
            ["project_id"],
        ),
        _render,
    ),
    "get_job": (
        _schema({"job_id": _str("render job id from render")}, ["job_id"]),
        _get_job,
    ),
    "cancel_job": (
        _write_schema({"job_id": _str("render job id to cancel")}, ["job_id"]),
        _cancel_job,
    ),
    "list_jobs": (
        _schema({}, []),
        _list_jobs,
    ),
    "overlay_logo": (
        _write_schema(
            {"project_id": _str("project id"),
             "position": _str("overlay position, e.g. 'top-right'"),
             "safe_zone": _bool("keep the logo inside the safe zone", True),
             "opacity": _num("0..1 opacity, default 1.0")},
            ["project_id", "position"],
        ),
        _overlay_logo,
    ),
    "duck_music": (
        _write_schema({"project_id": _str("project id")}, ["project_id"]),
        _duck_music,
    ),
    "loudness": (
        _write_schema({"project_id": _str("project id")}, ["project_id"]),
        _loudness,
    ),
    "transcribe_caption": (
        _write_schema({"project_id": _str("project id")}, ["project_id"]),
        _transcribe_caption,
    ),
}

WRITE_TOOLS = frozenset(
    name for name, (schema, _handler) in TOOLS.items()
    if "dry_run" in schema["properties"]
)