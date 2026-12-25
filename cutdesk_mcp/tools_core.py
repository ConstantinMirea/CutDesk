"""A1727: core project, timeline and asset tools for the CutDesk MCP server.

Holds the shared helpers, the in-memory timeline cache and the core handlers
split out of cutdesk_mcp/tools.py (A1782 added duplicate_project, delete_project
and retry_job). The render and job tools moved to cutdesk_mcp/tools_render.
Handlers lazily import the CutDesk core modules inside their bodies
(project.store, timeline.edits, engine.probe, jobqueue.jobs,
presets.platforms), so nothing below the MCP layer exists at import time.
Every handler returns ``{"result": <structured object>,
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


def _project_lease(handler):
    """Wrap a write handler with the project lease lock.

    Skips the lease on dry runs, resolves the project directory and
    acquires the lease for the caller (default agent ``"mcp"``) before
    delegating to *handler*.
    """
    def wrapped(args):
        if _dry(args):
            return handler(args)
        from project import locks, store

        project_id = str(_require(args, "project_id", handler.__name__))
        project_dir = store._project_dir(project_id, None)
        if not (project_dir / "current.json").is_file():
            raise FileNotFoundError("project '{}' not found".format(project_id))
        agent = str(args.get("agent", "mcp"))
        locks.acquire_lock(str(project_dir), agent)
        return handler(args)
    wrapped.__name__ = getattr(handler, "__name__", "handler")
    return wrapped


def _lock_project(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "lock_project"))
    agent = str(_require(args, "agent", "lock_project"))
    if _dry(args):
        return _dry_run_result("lock_project", {"project_id": project_id, "owner": agent},
                               "project '{}' would be locked by '{}'".format(project_id, agent))
    from project import locks, store

    lease = locks.acquire_lock(str(store._project_dir(project_id, None)), agent)
    return {"result": {**lease, "project_id": project_id},
            "note": "Locked project '{}' for '{}' until {}.".format(project_id, agent, lease["expires_at"])}


def _release_lock(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "release_lock"))
    agent = str(_require(args, "agent", "release_lock"))
    if _dry(args):
        return _dry_run_result("release_lock", {"project_id": project_id, "agent": agent},
                               "project '{}' would release the lock for '{}'".format(project_id, agent))
    from project import locks, store

    locks.release_lock(str(store._project_dir(project_id, None)), agent)
    return {"result": {"project_id": project_id, "agent": agent, "released": True},
            "note": "Released the lock on project '{}' for '{}'.".format(project_id, agent)}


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



# ---------------------------------------------------------------------------
# registry: name -> (input_schema, handler), same order as the old _build_registry()
# ---------------------------------------------------------------------------

def register(registry) -> None:
    """Register the 9 core tools on *registry* (a cutdesk_mcp.tools._ToolRegistry)."""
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
                        ["project_id", "new_id"]), _project_lease(_duplicate_project), write=True)
    registry.add("delete_project",
                 "Delete a project; refused with a clear error while a render job for it is running.",
                 _schema({"project_id": {"type": "string"}},
                        ["project_id"]), _project_lease(_delete_project), write=True)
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
    registry.add("retry_job",
                 "Re-queue a failed job and return its job id.",
                 _schema({"job_id": {"type": "string"}}, ["job_id"]), _retry_job, write=True)
    registry.add("lock_project",
                 "Lock a project by acquiring the lease lock.",
                 _schema({"project_id": {"type": "string"}, "agent": {"type": "string"}},
                        ["project_id", "agent"]), _lock_project, write=True)
    registry.add("release_lock",
                 "Release the lease lock on a project.",
                 _schema({"project_id": {"type": "string"}, "agent": {"type": "string"}},
                        ["project_id", "agent"]), _release_lock, write=True)

# Re-exports of moved handlers: bottom imports avoid the circular-import cycle,
# because tools_render and tools_timeline import shared helpers from this module.
# _add_clip (and the other timeline handlers) stay importable from here:
# cutdesk_mcp.tools imports handler names from tools_core, and the plan of
# 16 Dec 2026 (job 1g) puts add_clip in the first MCP tool set.
from cutdesk_mcp.tools_render import _cancel_job, _get_job, _list_jobs, _render  # noqa: E402,F401
from cutdesk_mcp.tools_timeline import (  # noqa: E402,F401
    _add_clip,
    _get_timeline_tool,
    _move,
    _replace_clip,
    _ripple_delete,
    _set_layer_order,
    _split,
    _trim,
)
