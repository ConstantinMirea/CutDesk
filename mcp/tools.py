"""A1686: the Phase 1 agent-facing tool registry for the CutDesk MCP server.

TOOLS maps a tool name to ``(input_schema, handler)``. Every input_schema is a
JSON Schema object (``type: "object"`` with a ``properties`` block); write-tool
schemas also carry a ``dry_run`` boolean. Handlers lazily import the CutDesk
core modules inside their bodies (project.store, timeline.edits, engine.probe,
engine.render, queue.jobs, presets.platforms, visual.overlay, audio.duck,
audio.loudness, captions.whisper, captions.burn) so nothing below the MCP
layer exists at import time and this module never imports mcp-video directly.
Every handler returns ``{"result": <structured object>, "note": <short
human-readable sentence>}``; on failure the error message names what to fix.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

Job = Dict[str, Any]
Handler = Callable[[Job], Job]

#: Names of tools that mutate state; each schema carries a dry_run flag.
WRITE_TOOLS = frozenset({
    "create_project", "add_clip", "trim", "split", "move", "render",
    "cancel_job", "overlay_logo", "duck_music", "loudness", "transcribe_caption",
})


def _require(args: Job, key: str, tool: str) -> Any:
    """Return args[key] or raise a message naming the missing input."""
    if key not in args or args[key] in (None, ""):
        raise ValueError(
            "{} requires '{}'; run POST /tools/{} with a JSON body that includes it".format(tool, key, tool)
        )
    return args[key]


def _as_float(value: Any, tool: str, key: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError("{} requires '{}' to be a number (seconds)".format(tool, key)) from None


def _dry(args: Job) -> bool:
    return bool(args.get("dry_run", False))


def _schema(properties: Dict[str, Any], required: list) -> Dict[str, Any]:
    schema = {"type": "object", "properties": dict(properties)}
    if required:
        schema["required"] = list(required)
    return schema


def _with_dry_run(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Add the standard dry_run flag to a write-tool schema."""
    schema = dict(schema)
    schema["properties"] = dict(schema.get("properties", {}))
    schema["properties"]["dry_run"] = {
        "type": "boolean",
        "default": False,
        "description": "Validate the arguments and return the structured result without mutating anything.",
    }
    return schema


def _dry_run_result(tool: str, result: Any, note: str) -> Job:
    structured = dict(result) if isinstance(result, dict) else {"value": result}
    structured["dry_run"] = True
    return {"result": structured, "note": "dry run: " + note}


# ---------------------------------------------------------------------------
# project tools
# ---------------------------------------------------------------------------

def _create_project(args: Job) -> Job:
    name = str(_require(args, "name", "create_project"))
    preset = str(args.get("preset", "shorts"))
    if _dry(args):
        return _dry_run_result("create_project", {"name": name, "preset": preset},
                               "project '{}' would be created with preset '{}'".format(name, preset))
    from project import store

    project = store.create_project(name, preset)
    return {"result": project, "note": "Created project '{}'.".format(name)}


def _open_project(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "open_project"))
    from project import store

    project = store.open_project(project_id)
    return {"result": project, "note": "Opened project '{}'.".format(project_id)}


def _list_projects(args: Job) -> Job:
    from project import store

    projects = store.list_projects()
    return {"result": {"projects": list(projects), "count": len(projects)},
            "note": "Found {} project(s).".format(len(projects))}


# ---------------------------------------------------------------------------
# asset tools
# ---------------------------------------------------------------------------

def _import_asset(args: Job) -> Job:
    path = str(_require(args, "path", "import_asset"))
    from engine import probe

    meta = probe.probe_asset(path)
    result = {
        "asset_id": meta["sha256"],
        "duration": meta["duration"],
        "fps": meta["fps"],
        "resolution": "{}x{}".format(meta["width"], meta["height"]),
        "codecs": {"video": meta["video_codec"], "audio": meta["audio_codec"]},
        "audio_channels": meta["audio_channels"],
        "sha256": meta["sha256"],
    }
    return {"result": result, "note": "Imported asset {}.".format(result["asset_id"][:12])}


# ---------------------------------------------------------------------------
# timeline tools (timeline.edits is class-based: TimelineProject)
# ---------------------------------------------------------------------------

_TIMELINES: Dict[str, Any] = {}


def _get_timeline(project_id: str):
    """Return the in-memory timeline for *project_id*, building it on demand."""
    timeline = _TIMELINES.get(project_id)
    if timeline is None:
        from project import store
        from timeline.edits import TimelineProject

        project = store.open_project(project_id)
        timeline = TimelineProject(
            width=int(project.get("width", 1080)), height=int(project.get("height", 1920))
        )
        _TIMELINES[project_id] = timeline
    return timeline


def _add_clip(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "add_clip"))
    track = str(_require(args, "track", "add_clip"))
    asset_id = str(_require(args, "asset_id", "add_clip"))
    in_point = _as_float(_require(args, "in", "add_clip"), "add_clip", "in")
    out_point = _as_float(_require(args, "out", "add_clip"), "add_clip", "out")
    at = _as_float(args.get("at", 0.0), "add_clip", "at")
    if _dry(args):
        return _dry_run_result("add_clip",
                               {"project_id": project_id, "track": track, "asset_id": asset_id,
                                "in": in_point, "out": out_point, "at": at},
                               "clip of asset '{}' would be added to track '{}'".format(asset_id, track))
    timeline = _get_timeline(project_id)
    clip_id = timeline.add_clip(track, asset_id, in_point, out_point, at)
    return {"result": {"clip_id": clip_id, "project_id": project_id, "track": track, "asset_id": asset_id},
            "note": "Clip {} added to track '{}'.".format(clip_id, track)}


def _trim(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "trim"))
    clip_id = str(_require(args, "clip_id", "trim"))
    timeline = _get_timeline(project_id)
    _, clip = timeline._find_clip(clip_id)
    if clip is None:
        raise ValueError(
            "trim: unknown clip_id '{}'; run POST /tools/get_timeline with {{\"project_id\": \"{}\"}} to list clips".format(clip_id, project_id)
        )
    new_in = _as_float(args["in"], "trim", "in") if args.get("in") is not None else clip["in_point"]
    new_out = _as_float(args["out"], "trim", "out") if args.get("out") is not None else clip["out_point"]
    if _dry(args):
        return _dry_run_result("trim", {"clip_id": clip_id, "in": new_in, "out": new_out},
                               "clip '{}' would be trimmed to [{}, {})".format(clip_id, new_in, new_out))
    timeline.trim(clip_id, new_in, new_out)
    return {"result": {"clip_id": clip_id, "in": new_in, "out": new_out},
            "note": "Clip '{}' trimmed.".format(clip_id)}


def _split(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "split"))
    clip_id = str(_require(args, "clip_id", "split"))
    at = _as_float(_require(args, "at", "split"), "split", "at")
    timeline = _get_timeline(project_id)
    _, clip = timeline._find_clip(clip_id)
    if clip is None:
        raise ValueError(
            "split: unknown clip_id '{}'; run POST /tools/get_timeline with {{\"project_id\": \"{}\"}} to list clips".format(clip_id, project_id)
        )
    if _dry(args):
        return _dry_run_result("split", {"project_id": project_id, "clip_id": clip_id, "at": at},
                               "clip '{}' would be split at {}".format(clip_id, at))
    second_clip_id = timeline.split(clip_id, at)
    return {"result": {"clip_id": clip_id, "second_clip_id": second_clip_id, "at": at},
            "note": "Clip '{}' split at {}.".format(clip_id, at)}


def _move(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "move"))
    clip_id = str(_require(args, "clip_id", "move"))
    at = _as_float(_require(args, "at", "move"), "move", "at")
    track = str(args.get("track", "video"))
    timeline = _get_timeline(project_id)
    _, clip = timeline._find_clip(clip_id)
    if clip is None:
        raise ValueError(
            "move: unknown clip_id '{}'; run POST /tools/get_timeline with {{\"project_id\": \"{}\"}} to list clips".format(clip_id, project_id)
        )
    if _dry(args):
        return _dry_run_result("move", {"clip_id": clip_id, "track": track, "at": at},
                               "clip '{}' would move to '{}' at {}s".format(clip_id, track, at))
    timeline.move(clip_id, track, at)
    return {"result": {"clip_id": clip_id, "track": track, "at": at},
            "note": "Clip '{}' moved.".format(clip_id)}


def _get_timeline_tool(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "get_timeline"))
    timeline = _get_timeline(project_id)
    snapshot = timeline.get_timeline()
    return {"result": snapshot,
            "note": "Timeline for '{}' has {} track(s).".format(project_id, len(snapshot["edl"]["tracks"]))}


# ---------------------------------------------------------------------------
# render and job tools
# ---------------------------------------------------------------------------

def _render(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "render"))
    preset_name = str(args.get("preset", "shorts"))
    from presets import platforms

    try:
        preset = platforms.get_preset(preset_name)
    except KeyError:
        raise ValueError(
            "render: unknown preset '{}'; valid presets are {}".format(preset_name, sorted(platforms.PLATFORMS))
        ) from None
    if _dry(args):
        return _dry_run_result("render", {"project_id": project_id, "preset": preset.name},
                               "render would be queued for project '{}' with preset '{}'".format(project_id, preset.name))
    from project import store
    from engine import render as engine_render

    project = store.open_project(project_id)
    job_id = engine_render.render(project, preset)
    return {"result": {"job_id": job_id, "preset": preset.name},
            "note": "Render queued for project '{}'; poll get_job with job_id '{}'.".format(project_id, job_id)}


def _get_job(args: Job) -> Job:
    job_id = str(_require(args, "job_id", "get_job"))
    from queue import jobs as jobs_module

    job = jobs_module.get_job(job_id)
    if job is None:
        raise ValueError(
            "get_job: unknown job_id '{}'; run POST /tools/list_jobs to list queued jobs".format(job_id)
        )
    return {"result": {"job_id": job.job_id, "status": job.status, "progress": job.progress,
                       "eta_seconds": job.eta_seconds, "output": job.output},
            "note": "Job '{}' is '{}'.".format(job_id, job.status)}


def _cancel_job(args: Job) -> Job:
    job_id = str(_require(args, "job_id", "cancel_job"))
    if _dry(args):
        return _dry_run_result("cancel_job", {"job_id": job_id},
                               "job '{}' would be cancelled".format(job_id))
    from queue import jobs as jobs_module

    cancelled = jobs_module.cancel_job(job_id)
    return {"result": {"job_id": job_id, "cancelled": cancelled},
            "note": "Job '{}' cancellation requested.".format(job_id) if cancelled
            else "Job '{}' was already finished or cancelled.".format(job_id)}


def _list_jobs(args: Job) -> Job:
    from queue import jobs as jobs_module

    jobs = jobs_module.list_jobs()
    return {"result": {"jobs": [{"job_id": job.job_id, "status": job.status,
                                  "progress": job.progress, "eta_seconds": job.eta_seconds}
                                 for job in jobs],
                       "count": len(jobs)},
            "note": "Queue holds {} job(s).".format(len(jobs))}


# ---------------------------------------------------------------------------
# audio / visual / caption tools
# ---------------------------------------------------------------------------

def _overlay_logo(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "overlay_logo"))
    position = str(args.get("position", "top-right"))
    opacity = float(args.get("opacity", 1.0))
    safe_zone = args.get("safe_zone", True)
    from visual import overlay as overlay_module

    if _dry(args):
        return _dry_run_result("overlay_logo", {"project_id": project_id, "position": position,
                                                "safe_zone": safe_zone, "opacity": opacity},
                               "logo would be overlaid at '{}'".format(position))
    timeline = _get_timeline(project_id)
    manifest = overlay_module.load_brand_manifest()
    logo_path = overlay_module.resolve_logo_path(manifest, "logos.main")
    fragment = overlay_module.build_overlay_filter(timeline.width, timeline.height, logo_path,
                                                  position=position, opacity=opacity)
    return {"result": {"project_id": project_id, "position": position, "opacity": opacity,
                       "filter": fragment},
            "note": "Logo overlay filter built for project '{}'.".format(project_id)}


def _duck_music(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "duck_music"))
    from audio import duck as duck_module

    if _dry(args):
        return _dry_run_result("duck_music", {"project_id": project_id, "duck": dict(duck_module.DEFAULT_DUCK)},
                               "music would be ducked under voice")
    filter_graph = duck_module.build_duck_filter("voice", "music")
    return {"result": {"project_id": project_id, "duck": dict(duck_module.DEFAULT_DUCK),
                       "filter": filter_graph},
            "note": "Music ducking filter built for project '{}'.".format(project_id)}


def _loudness(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "loudness"))
    from audio import loudness as loudness_module

    if _dry(args):
        return _dry_run_result("loudness", {"project_id": project_id,
                                            "target": "loudnorm=I=-14:TP=-1"},
                               "audio would be normalised to -14 LUFS integrated / -1 dBTP true peak")
    report = loudness_module.measure_loudness(project_id)
    return {"result": {"project_id": project_id,
                       "target_integrated_lufs": -14.0, "target_true_peak_dbtp": -1.0,
                       "filter": loudness_module.loudnorm_filter(), "measurement": report},
            "note": "Loudness measured for project '{}'.".format(project_id)}


def _transcribe_caption(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "transcribe_caption"))
    from captions import whisper as whisper_module

    if _dry(args):
        return _dry_run_result("transcribe_caption", {"project_id": project_id},
                               "captions would be transcribed with word-level timestamps, then burned in")
    words = whisper_module.transcribe(project_id, whisper_module.DEFAULT_WHISPER_CONFIG)
    from captions import burn as burn_module

    filter_graph = burn_module.build_burn_filter_graph(burn_module.load_caption_style())
    return {"result": {"project_id": project_id, "word_count": len(words), "words": words,
                       "burn_filter": filter_graph,
                       "exports": ["srt", "vtt"]},
            "note": "Transcribed {} word(s) for project '{}'; burn-in filter built.".format(len(words), project_id)}


# ---------------------------------------------------------------------------
# registry: name -> (input_schema, handler, is_write)
# ---------------------------------------------------------------------------

def _build_registry() -> Dict[str, Tuple[Dict[str, Any], Handler, bool]]:
    registry: Dict[str, Tuple[Dict[str, Any], Handler]] = {}

    def register(name: str, schema: Dict[str, Any], handler: Handler, write: bool = False) -> None:
        # Write tools get the dry_run flag added to their schema; the
        # registry stays the spec-shape (input_schema, handler) pair.
        registry[name] = (_with_dry_run(schema) if write else schema, handler)

    register("create_project", _schema({"name": {"type": "string"},
                                         "preset": {"type": "string", "default": "shorts"}},
                                        ["name"]), _create_project, write=True)
    register("open_project", _schema({"project_id": {"type": "string"}}, ["project_id"]), _open_project)
    register("list_projects", _schema({}, []), _list_projects)
    register("import_asset", _schema({"path": {"type": "string"}}, ["path"]), _import_asset)
    register("add_clip", _schema({"project_id": {"type": "string"}, "track": {"type": "string"},
                                   "asset_id": {"type": "string"}, "in": {"type": "number"},
                                   "out": {"type": "number"}, "at": {"type": "number", "default": 0.0}},
                                  ["project_id", "track", "asset_id", "in", "out"]), _add_clip, write=True)
    register("trim", _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                              "in": {"type": "number"}, "out": {"type": "number"}},
                             ["project_id", "clip_id"]), _trim, write=True)
    register("split", _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                               "at": {"type": "number"}}, ["project_id", "clip_id", "at"]), _split, write=True)
    register("move", _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                              "at": {"type": "number"}, "track": {"type": "string"}},
                             ["project_id", "clip_id", "at"]), _move, write=True)
    register("get_timeline", _schema({"project_id": {"type": "string"}}, ["project_id"]), _get_timeline_tool)
    register("render", _schema({"project_id": {"type": "string"},
                                 "preset": {"type": "string", "default": "shorts"}},
                                ["project_id"]), _render, write=True)
    register("get_job", _schema({"job_id": {"type": "string"}}, ["job_id"]), _get_job)
    register("cancel_job", _schema({"job_id": {"type": "string"}}, ["job_id"]), _cancel_job, write=True)
    register("list_jobs", _schema({}, []), _list_jobs)
    register("overlay_logo", _schema({"project_id": {"type": "string"},
                                       "position": {"type": "string", "default": "top-right"},
                                       "safe_zone": {"type": "boolean", "default": True},
                                       "opacity": {"type": "number", "default": 1.0}},
                                      ["project_id"]), _overlay_logo, write=True)
    register("duck_music", _schema({"project_id": {"type": "string"}}, ["project_id"]), _duck_music, write=True)
    register("loudness", _schema({"project_id": {"type": "string"}}, ["project_id"]), _loudness, write=True)
    register("transcribe_caption", _schema({"project_id": {"type": "string"}}, ["project_id"]),
             _transcribe_caption, write=True)
    return registry


#: Tool registry: tool name -> (input_schema, handler).
TOOLS: Dict[str, Tuple[Dict[str, Any], Handler]] = _build_registry()
