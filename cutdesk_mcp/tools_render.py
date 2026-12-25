"""A1752: render and job tools plus preview tools for the CutDesk MCP server.

The four render/job handlers moved here verbatim from cutdesk_mcp.tools_core
(render, get_job, cancel_job, list_jobs) plus the five preview tools
(render_range, render_frame, contact_sheet, generate_proxy, qc_basic) backed
by the CPU-only engine.preview helpers. Handlers lazily import the CutDesk
core modules inside their bodies. Every handler returns ``{"result": ...,
"note": ...}``; on failure the error message names what to fix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import (
    _PROJECT_RENDER_JOBS,
    _as_float,
    _dry,
    _dry_run_result,
    _require,
    _running_render_job_ids,
    _schema,
)

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _render(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "render"))
    from project import store

    project = store.open_project(project_id)
    if not any(track["clips"] for track in project["tracks"]):
        raise ValueError(
            "render: project '{}' has no clips; add a clip with add_clip first".format(project_id)
        )
    from presets import platforms

    # Without a wish the project's own format counts. A project may be called just "youtube".
    own = str(project.get("preset") or "")
    own = {"youtube": "youtube-1080"}.get(own, own)
    preset_name = str(args.get("preset") or (own if own in platforms.PLATFORMS else "shorts"))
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


def _export_audio(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "export_audio"))
    fmt = str(args.get("format", "wav")).lower()
    import engine.audio_export
    if fmt not in engine.audio_export.FORMATS:
        raise ValueError(
            "export_audio: unknown format '{}'; valid formats are flac, m4a, mp3, wav".format(fmt)
        )
    loudness = float(args["loudness"]) if args.get("loudness") is not None else None
    from project import store

    project = store.open_project(project_id)
    if not any(track["clips"] for track in project["tracks"]):
        raise ValueError(
            "export_audio: project '{}' has no clips".format(project_id)
        )
    if _dry(args):
        return _dry_run_result("export_audio", {"project_id": project_id, "format": fmt, "loudness": loudness},
                               "audio export would be queued for project '{}' as {}".format(project_id, fmt))
    job_id = engine.audio_export.export_audio(project, fmt, loudness)
    _PROJECT_RENDER_JOBS.setdefault(project_id, set()).add(str(job_id))
    return {"result": {"job_id": job_id, "project_id": project_id, "format": fmt},
            "note": "Audio export queued for project '{}' as {}; poll get_job with job_id '{}'.".format(project_id, fmt, job_id)}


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


def _render_range(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "render_range"))
    start = _as_float(_require(args, "start", "render_range"), "render_range", "start")
    end = _as_float(_require(args, "end", "render_range"), "render_range", "end")
    preset = str(args.get("preset", "preview"))
    if _dry(args):
        return _dry_run_result("render_range", {"project_id": project_id, "start": start, "end": end, "preset": preset},
                               "preview of project '{}' from {}s to {}s with preset '{}' would be queued".format(project_id, start, end, preset))
    from engine import preview as preview_module
    from project import store

    project = store.open_project(project_id)
    job_id = preview_module.render_range(project, start, end, preset)
    return {"result": {"job_id": job_id, "project_id": project_id, "start": start, "end": end, "preset": preset},
            "note": "Preview range queued for project '{}'; poll get_job with job_id '{}'.".format(project_id, job_id)}


def _render_frame(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "render_frame"))
    t = _as_float(_require(args, "t", "render_frame"), "render_frame", "t")
    if _dry(args):
        return _dry_run_result("render_frame", {"project_id": project_id, "t": t},
                               "frame at {}s for project '{}' would be rendered".format(t, project_id))
    from engine import preview as preview_module
    from project import store

    project = store.open_project(project_id)
    path = preview_module.render_frame(project, t)
    return {"result": {"path": path, "project_id": project_id, "t": t},
            "note": "Frame at {}s rendered for project '{}'.".format(t, project_id)}


def _contact_sheet(args: Job) -> Job:
    if "source" not in args or args.get("source") in (None, ""):
        raise ValueError("contact_sheet requires 'source'; pass a project id, an asset dict with path and duration, or a path string")
    source = args["source"]
    cols = int(args.get("cols", 4))
    rows = int(args.get("rows", 1))
    every_n_s = _as_float(args.get("every_n_s", 1.0), "contact_sheet", "every_n_s")
    if _dry(args):
        return _dry_run_result("contact_sheet", {"source": source, "cols": cols, "rows": rows, "every_n_s": every_n_s},
                               "contact sheet {}x{} for source would be rendered".format(cols, rows))
    from engine import preview as preview_module

    if isinstance(source, str) and not Path(source).exists():
        from project import store

        try:
            source = store.open_project(source)
        except Exception:
            pass
    result = preview_module.contact_sheet(source, cols=cols, rows=rows, every_n_s=every_n_s)
    return {"result": result, "note": "Contact sheet rendered."}


def _generate_proxy(args: Job) -> Job:
    asset_id = str(_require(args, "asset_id", "generate_proxy"))
    source_path = args.get("source_path")
    if _dry(args):
        return _dry_run_result("generate_proxy", {"asset_id": asset_id, "source_path": source_path},
                               "540p proxy for asset '{}' would be generated".format(asset_id))
    from engine import preview as preview_module

    if source_path:
        result = preview_module.generate_proxy(asset_id, source_path=str(source_path))
    else:
        from project import assets as assets_module

        entry = assets_module.get_asset_info(asset_id)
        result = preview_module.generate_proxy(asset_id, source_path=str(entry.get("path") or ""))
    return {"result": {"asset_id": asset_id, "path": result.get("path") if isinstance(result, dict) else result,
                       "skipped": result.get("skipped", False) if isinstance(result, dict) else False},
            "note": "Proxy generated for asset '{}'.".format(asset_id) if not (isinstance(result, dict) and result.get("skipped"))
            else "Audio-only asset '{}'; no video proxy generated.".format(asset_id)}


def _qc_basic(args: Job) -> Job:
    output = str(_require(args, "output", "qc_basic"))
    preset = args.get("preset")
    loudness_target = _as_float(args.get("loudness_target", -14.0), "qc_basic", "loudness_target")
    from engine import preview as preview_module

    result = preview_module.qc_basic(output, preset=preset, loudness_target=loudness_target)
    return {"result": result, "note": "Basic QC for '{}' is {}.".format(output, result["overall"])}


def register(registry) -> None:
    """Register the 10 render, job and preview tools on *registry*."""
    registry.add("render",
                 "Queue a render job for a project using a platform preset.",
                 _schema({"project_id": {"type": "string"},
                         "preset": {"type": "string", "default": "shorts"}},
                        ["project_id"]), _render, write=True)
    registry.add("export_audio",
                 "Export the project's final audio mix (the same mix as a video render) without picture as a job; writes under the configured output directory, never a media root.",
                 _schema({"project_id": {"type": "string"},
                         "format": {"type": "string", "enum": ["wav", "mp3", "m4a"], "default": "wav"},
                         "loudness": {"type": "number"}},
                        ["project_id", "format"]), _export_audio, write=True)
    registry.add("get_job",
                 "Return the status and progress of a queued job.",
                 _schema({"job_id": {"type": "string"}}, ["job_id"]), _get_job)
    registry.add("cancel_job",
                 "Cancel a queued render job.",
                 _schema({"job_id": {"type": "string"}}, ["job_id"]), _cancel_job, write=True)
    registry.add("list_jobs",
                 "List the queued render jobs.",
                 _schema({}, []), _list_jobs)
    registry.add("render_range",
                 "Queue a CPU-only preview render of a time range of a project.",
                 _schema({"project_id": {"type": "string"}, "start": {"type": "number"},
                          "end": {"type": "number"}, "preset": {"type": "string", "default": "preview"}},
                        ["project_id", "start", "end"]), _render_range, write=True)
    registry.add("render_frame",
                 "Render a single preview frame from a project at time t.",
                 _schema({"project_id": {"type": "string"}, "t": {"type": "number"}},
                        ["project_id", "t"]), _render_frame, write=True)
    registry.add("contact_sheet",
                 "Build a timestamped contact-sheet image from a source asset or path.",
                 _schema({"source": {}, "cols": {"type": "integer", "default": 4},
                          "rows": {"type": "integer", "default": 1},
                          "every_n_s": {"type": "number", "default": 1.0}},
                        ["source"]), _contact_sheet, write=True)
    registry.add("generate_proxy",
                 "Generate a 540p CPU proxy for an asset; audio-only assets are skipped.",
                 _schema({"asset_id": {"type": "string"}, "source_path": {"type": "string"}},
                        ["asset_id"]), _generate_proxy, write=True)
    registry.add("qc_basic",
                 "Run basic QC (black, silence, resolution and loudness) on a rendered output.",
                 _schema({"output": {"type": "string"}, "preset": {"type": "string"},
                          "loudness_target": {"type": "number", "default": -14.0}},
                        ["output"]), _qc_basic)
    # WRITE_TOOLS is refreshed by cutdesk_mcp.tools_agent.register(), which
    # runs last in the aggregator's _build_registry().

