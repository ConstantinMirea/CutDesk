"""A1727: core project, timeline, render and job tools for the CutDesk MCP server.

Holds the shared helpers, the in-memory timeline cache and the core handlers
split out of cutdesk_mcp/tools.py (A1782 added duplicate_project, delete_project
and retry_job). Handlers lazily import the CutDesk core modules inside their
bodies (project.store, timeline.edits, engine.probe, engine.render,
jobqueue.jobs, presets.platforms), so nothing below the MCP layer exists at
import time. Every handler returns ``{"result": <structured object>,
"note": <short human-readable sentence>}``; on failure the error message names
what to fix.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

Job = Dict[str, Any]
Handler = Callable[[Job], Job]

#: The shared in-memory timeline cache, keyed by project id. cutdesk_mcp.tools imports
#: this name, so it must stay exported: the aggregator and its tests assert that
#: both module attributes are the very same dict.
_TIMELINES: Dict[str, Any] = {}

#: A1782: project id -> set of active (queued/running/waiting_gpu) job ids,
#: stamped when the render tool queues a job and drained when get_job or
#: cancel_job observes the job leaving an active status. delete_project refuses
#: while this map (or a live job's output.project_id) still lists a job.
_PROJECT_RENDER_JOBS: Dict[str, set] = {}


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


def _duplicate_project(args: Job) -> Job:
    """A1782: copy a project record and timeline to a new project id."""
    project_id = str(_require(args, "project_id", "duplicate_project"))
    new_id = str(_require(args, "new_id", "duplicate_project"))
    if _dry(args):
        return _dry_run_result("duplicate_project",
                               {"project_id": project_id, "new_id": new_id},
                               "project '{}' would be duplicated to '{}'".format(project_id, new_id))
    from project import store

    # project.store.duplicate_project copies the record (name, preset, tracks,
    # render_settings) to a fresh project id and writes it to disk.
    duplicate = store.duplicate_project(project_id, new_id)
    return {"result": duplicate,
            "note": "Duplicated project '{}' to '{}'.".format(project_id, new_id)}


def _delete_project(args: Job) -> Job:
    """A1782: delete a project; refuse while a render job for it is running."""
    project_id = str(_require(args, "project_id", "delete_project"))
    running = _running_render_job_ids(project_id)
    if running:
        message = (
            "delete_project: project '{}' has a running render job ({}); wait for it to "
            "finish or cancel it with cancel_job before deleting".format(project_id, ", ".join(running))
        )
        if _dry(args):
            return _dry_run_result("delete_project", {"project_id": project_id, "deleted": False,
                                                      "error": message}, message)
        raise ValueError(message)
    if _dry(args):
        return _dry_run_result("delete_project", {"project_id": project_id, "deleted": True},
                               "project '{}' would be deleted".format(project_id))
    from project import store

    store.delete_project(project_id)
    return {"result": {"project_id": project_id, "deleted": True},
            "note": "Deleted project '{}'.".format(project_id)}


def _retry_job(args: Job) -> Job:
    """A1782: re-queue a failed job and report the job id."""
    job_id = str(_require(args, "job_id", "retry_job"))
    from jobqueue import jobs as jobs_module

    if _dry(args):
        return _dry_run_result("retry_job", {"job_id": job_id},
                               "failed job '{}' would be re-queued".format(job_id))
    requeued = jobs_module.retry_job(job_id)
    if not requeued:
        raise ValueError(
            "retry_job: job '{}' is not a failed job; only failed jobs can be re-queued "
            "(run list_jobs to check its status)".format(job_id)
        )
    return {"result": {"job_id": job_id, "status": "queued"},
            "note": "Re-queued failed job '{}'.".format(job_id)}


# ---------------------------------------------------------------------------
# asset tools
# ---------------------------------------------------------------------------

def _import_asset(args: Job) -> Job:
    path = args.get("path")
    url = args.get("url")
    if path not in (None, "") and url not in (None, ""):
        raise ValueError("import_asset: pass either 'path' or 'url', not both")
    if path in (None, "") and url in (None, ""):
        raise ValueError(
            "import_asset requires 'path' or 'url'; run POST /tools/import_asset "
            "with a JSON body that includes one of them"
        )
    from project import assets

    if url not in (None, ""):
        # A1754: URL import. The host allow-list is validated here too, and
        # files over [ingest] job_threshold_mb register through the job queue.
        assets.check_allowed_url(url)
        if _dry(args):
            return _dry_run_result(
                "import_asset", {"url": url},
                "asset from '<url>' would be downloaded into <work_dir>/downloads "
                "and registered in the asset index")
        downloaded = assets.download_url(url)
        if downloaded.stat().st_size > assets.ingest_settings()["job_threshold_mb"] * 1024 * 1024:
            from jobqueue import jobs as jobs_module

            job_id = jobs_module.submit(assets.register_asset, str(downloaded), imported_by="mcp")
            return {"result": {"job_id": job_id, "status": "queued",
                               "path": str(downloaded), "url": url},
                    "note": "Import of '{}' queued as job {}.".format(url, job_id)}
        entry = assets.register_asset(str(downloaded), imported_by="mcp")
        return {"result": entry, "note": "Imported asset {} from {}.".format(
            entry["asset_id"][:12], url)}

    path = str(path)
    measure_loudness = bool(args.get("measure_loudness", False))

    if _dry(args):
        # The allow-list is still validated on a dry run; nothing is written.
        assets.check_allowed_path(path)
        return _dry_run_result("import_asset", {"path": path, "measure_loudness": measure_loudness},
                               "asset '<path>' would be imported and registered in the asset index")
    entry = assets.register_asset(path, measure_loudness=measure_loudness, imported_by="mcp")
    probe = entry.get("probe", {})
    result = {
        "asset_id": entry["asset_id"],
        "path": entry.get("path"),
        "duration": probe.get("duration"),
        "fps": probe.get("fps"),
        "resolution": "{}x{}".format(probe.get("width"), probe.get("height")),
        "codecs": {"video": probe.get("video_codec"), "audio": probe.get("audio_codec")},
        "audio_channels": probe.get("audio_channels"),
        "sha256": probe.get("sha256"),
    }
    if "loudness" in entry:
        result["loudness"] = entry["loudness"]
    return {"result": result, "note": "Imported asset {}.".format(entry["asset_id"][:12])}


def _list_assets(args: Job) -> Job:
    filter_text = str(args.get("filter", ""))
    from project import assets

    entries = assets.list_assets(filter=filter_text)
    return {"result": {"assets": entries, "count": len(entries)},
            "note": "Found {} registered asset(s).".format(len(entries))}


def _get_asset_info(args: Job) -> Job:
    asset_id = str(_require(args, "asset_id", "get_asset_info"))
    from project import assets

    entry = assets.get_asset_info(asset_id)
    return {"result": entry, "note": "Asset '{}' info returned.".format(asset_id)}


# ---------------------------------------------------------------------------
# timeline tools (timeline.edits is class-based: TimelineProject)
# ---------------------------------------------------------------------------

def _get_timeline(project_id: str):
    """Return a TimelineProject loaded from disk for *project_id*."""
    from project import store
    from timeline.edits import TimelineProject

    return TimelineProject.from_project(store.open_project(project_id))


def _require_registered_asset(asset_id: str) -> None:
    """A1824: refuse an asset id that is not in the asset registry.

    add_clip would otherwise happily write a clip pointing at a media file that
    was never imported, so the check runs before the project is opened or saved.

    Only 64-hex registry ids are checked: a non-hex ``asset_id`` is a legacy
    relative media path (e.g. ``media/one.mp4``), which project.assets already
    treats as a path rather than a registry id (see ``_is_hex64`` there), so
    pre-registry projects keep adding such clips as before.
    """
    if not (len(asset_id) == 64 and all(char in "0123456789abcdefABCDEF" for char in asset_id)):
        return
    from project import assets

    try:
        assets.get_asset_info(asset_id)
    except ValueError:
        raise ValueError(
            "add_clip: asset_id '{}' is not a registered asset; run import_asset first".format(asset_id)
        ) from None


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
    _require_registered_asset(asset_id)
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    if timeline._find_track(track) is None:
        timeline.add_track(track, track)
    clip_id = timeline.add_clip(track, asset_id, in_point, out_point, at)
    store.save_project(timeline.to_project(project))
    return {"result": {"clip_id": clip_id, "project_id": project_id, "track": track, "asset_id": asset_id},
            "note": "Clip {} added to track '{}'.".format(clip_id, track)}


def _trim(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "trim"))
    clip_id = str(_require(args, "clip_id", "trim"))
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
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
    store.save_project(timeline.to_project(project))
    return {"result": {"clip_id": clip_id, "in": new_in, "out": new_out},
            "note": "Clip '{}' trimmed.".format(clip_id)}


def _split(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "split"))
    clip_id = str(_require(args, "clip_id", "split"))
    at = _as_float(_require(args, "at", "split"), "split", "at")
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    _, clip = timeline._find_clip(clip_id)
    if clip is None:
        raise ValueError(
            "split: unknown clip_id '{}'; run POST /tools/get_timeline with {{\"project_id\": \"{}\"}} to list clips".format(clip_id, project_id)
        )
    if _dry(args):
        return _dry_run_result("split", {"project_id": project_id, "clip_id": clip_id, "at": at},
                               "clip '{}' would be split at {}".format(clip_id, at))
    second_clip_id = timeline.split(clip_id, at)
    store.save_project(timeline.to_project(project))
    return {"result": {"clip_id": clip_id, "second_clip_id": second_clip_id, "at": at},
            "note": "Clip '{}' split at {}.".format(clip_id, at)}


def _move(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "move"))
    clip_id = str(_require(args, "clip_id", "move"))
    at = _as_float(_require(args, "at", "move"), "move", "at")
    track = str(args.get("track", "video"))
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    _, clip = timeline._find_clip(clip_id)
    if clip is None:
        raise ValueError(
            "move: unknown clip_id '{}'; run POST /tools/get_timeline with {{\"project_id\": \"{}\"}} to list clips".format(clip_id, project_id)
        )
    if _dry(args):
        return _dry_run_result("move", {"clip_id": clip_id, "track": track, "at": at},
                               "clip '{}' would move to '{}' at {}s".format(clip_id, track, at))
    timeline.move(clip_id, track, at)
    store.save_project(timeline.to_project(project))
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
    from project import store

    project = store.open_project(project_id)
    if not any(track["clips"] for track in project["tracks"]):
        raise ValueError(
            "render: project '{}' has no clips; add a clip with add_clip first".format(project_id)
        )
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
    _PROJECT_RENDER_JOBS.setdefault(project_id, set()).add(str(job_id))
    return {"result": {"job_id": job_id, "preset": preset.name},
            "note": "Render queued for project '{}'; poll get_job with job_id '{}'.".format(project_id, job_id)}


def _running_render_job_ids(project_id: str) -> list:
    """Return the ids of the active queue jobs carrying a *project_id*.

    Only active statuses count (queued, running, waiting_gpu): a finished
    render must not block delete_project. A job output records its project id
    under "project_id" when the tool layer queued it (the render tool stamps
    it best-effort), so this never deletes by accident.
    """
    from jobqueue import jobs as jobs_module

    running = []
    for job_id in sorted(_PROJECT_RENDER_JOBS.get(project_id, set())):
        job = jobs_module.get_job(job_id)
        if job is None or job.status in ("queued", "running", "waiting_gpu"):
            running.append(job_id)
    for job in jobs_module.list_jobs():
        if job.status not in ("queued", "running", "waiting_gpu"):
            continue
        if str((job.output or {}).get("project_id", "")) == project_id:
            running.append(job.job_id)
    return sorted(set(running))


def _get_job(args: Job) -> Job:
    job_id = str(_require(args, "job_id", "get_job"))
    from jobqueue import jobs as jobs_module

    job = jobs_module.get_job(job_id)
    if job is None:
        raise ValueError(
            "get_job: unknown job_id '{}'; run POST /tools/list_jobs to list queued jobs".format(job_id)
        )
    logs = list(getattr(job, "logs", []) or [])
    output = job.output or {}
    if job.status in ("done", "failed", "cancelled"):
        # Drain the in-memory tracker so delete_project stops refusing.
        for tracked in list(_PROJECT_RENDER_JOBS.values()):
            tracked.discard(job.job_id)
    result = {"job_id": job.job_id, "status": job.status, "progress": job.progress,
              "eta_seconds": job.eta_seconds, "output": output, "logs_tail": logs}
    if job.status == "done":
        render_json_path = None
        output_path = None
        if isinstance(output, dict):
            render_json_path = (output.get("render_json_path") or output.get("sidecar")
                                or output.get("render_manifest"))
            output_path = output.get("output_path") or output.get("output")
        if render_json_path:
            result["render_json_path"] = str(render_json_path)
        if output_path:
            result["output_path"] = str(output_path)
    elif job.status in ("failed", "cancelled"):
        # Surface the failure loudly: the stored job error itself, then the
        # output error, then the last meaningful log line.
        _NOISE_LOGS = {"queued", "running", "waiting_gpu", "failed", "cancelled", "done"}
        stored_error = getattr(job, "error", None)
        error_text = None
        if stored_error:
            error_text = str(stored_error)
        elif job.status == "failed":
            output_error = output.get("error") if isinstance(output, dict) else None
            if output_error:
                error_text = str(output_error)
            else:
                meaningful = [line for line in logs if str(line) not in _NOISE_LOGS]
                error_text = meaningful[-1] if meaningful else "job '{}' failed".format(job_id)
        else:
            error_text = "job '{}' was cancelled".format(job_id)
        result["error"] = error_text
        result["logs_tail"] = logs[-20:]
    return {"result": result,
            "note": "Job '{}' is '{}'.".format(job_id, job.status)}


def _cancel_job(args: Job) -> Job:
    job_id = str(_require(args, "job_id", "cancel_job"))
    if _dry(args):
        return _dry_run_result("cancel_job", {"job_id": job_id},
                               "job '{}' would be cancelled".format(job_id))
    from jobqueue import jobs as jobs_module

    cancelled = jobs_module.cancel_job(job_id)
    return {"result": {"job_id": job_id, "cancelled": cancelled},
            "note": "Job '{}' cancellation requested.".format(job_id) if cancelled
            else "Job '{}' was already finished or cancelled.".format(job_id)}


def _list_jobs(args: Job) -> Job:
    from jobqueue import jobs as jobs_module

    jobs = jobs_module.list_jobs()
    return {"result": {"jobs": [{"job_id": job.job_id, "status": job.status,
                                  "progress": job.progress, "eta_seconds": job.eta_seconds}
                                 for job in jobs],
                       "count": len(jobs)},
            "note": "Queue holds {} job(s).".format(len(jobs))}


# ---------------------------------------------------------------------------
# registry: name -> (input_schema, handler), same order as the old _build_registry()
# ---------------------------------------------------------------------------

def register(registry) -> None:
    """Register the 13 core tools on *registry* (a cutdesk_mcp.tools._ToolRegistry)."""
    registry.add("create_project",
                 "Create a new CutDesk project with a name and a platform preset.",
                 _schema({"name": {"type": "string"},
                         "preset": {"type": "string", "default": "shorts"}},
                        ["name"]), _create_project, write=True)
    registry.add("open_project",
                 "Open an existing CutDesk project by its id.",
                 _schema({"project_id": {"type": "string"}}, ["project_id"]), _open_project)
    registry.add("list_projects",
                 "List the CutDesk projects available on disk.",
                 _schema({}, []), _list_projects)
    registry.add("duplicate_project",
                 "Copy a project record and timeline to a new project id.",
                 _schema({"project_id": {"type": "string"},
                         "new_id": {"type": "string"}},
                        ["project_id", "new_id"]), _duplicate_project, write=True)
    registry.add("delete_project",
                 "Delete a project; refused with a clear error while a render job for it is running.",
                 _schema({"project_id": {"type": "string"}},
                        ["project_id"]), _delete_project, write=True)
    registry.add("import_asset",
                 "Import a media file (by local path or by http/https URL) and register it as a timeline asset.",
                 _schema({"path": {"type": "string"},
                         "url": {"type": "string"},
                         "measure_loudness": {"type": "boolean", "default": False}},
                        []), _import_asset, write=True)
    registry.add("list_assets",
                 "List the assets registered in the asset index.",
                 _schema({"filter": {"type": "string", "default": ""}}, []), _list_assets)
    registry.add("get_asset_info",
                 "Return the full registry entry for one asset id.",
                 _schema({"asset_id": {"type": "string"}}, ["asset_id"]), _get_asset_info)
    registry.add("add_clip",
                 "Add a clip from an imported asset to a project timeline track.",
                 _schema({"project_id": {"type": "string"}, "track": {"type": "string"},
                         "asset_id": {"type": "string"}, "in": {"type": "number"},
                         "out": {"type": "number"}, "at": {"type": "number", "default": 0.0}},
                        ["project_id", "track", "asset_id", "in", "out"]), _add_clip, write=True)
    registry.add("trim",
                 "Trim a clip's in and out points in a project timeline.",
                 _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                         "in": {"type": "number"}, "out": {"type": "number"}},
                        ["project_id", "clip_id"]), _trim, write=True)
    registry.add("split",
                 "Split a clip in a project timeline at a given time.",
                 _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                         "at": {"type": "number"}}, ["project_id", "clip_id", "at"]), _split, write=True)
    registry.add("move",
                 "Move a clip to another track at a given time in a project timeline.",
                 _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                         "at": {"type": "number"}, "track": {"type": "string"}},
                        ["project_id", "clip_id", "at"]), _move, write=True)
    registry.add("get_timeline",
                 "Return the current timeline snapshot for a project.",
                 _schema({"project_id": {"type": "string"}}, ["project_id"]), _get_timeline_tool)
    registry.add("render",
                 "Queue a render job for a project using a platform preset.",
                 _schema({"project_id": {"type": "string"},
                         "preset": {"type": "string", "default": "shorts"}},
                        ["project_id"]), _render, write=True)
    registry.add("get_job",
                 "Return the status and progress of a queued job.",
                 _schema({"job_id": {"type": "string"}}, ["job_id"]), _get_job)
    registry.add("cancel_job",
                 "Cancel a queued render job.",
                 _schema({"job_id": {"type": "string"}}, ["job_id"]), _cancel_job, write=True)
    registry.add("retry_job",
                 "Re-queue a failed job and return its job id.",
                 _schema({"job_id": {"type": "string"}}, ["job_id"]), _retry_job, write=True)
    registry.add("list_jobs",
                 "List the queued render jobs.",
                 _schema({}, []), _list_jobs)