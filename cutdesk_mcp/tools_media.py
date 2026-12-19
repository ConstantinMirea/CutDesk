"""A1727: media tools for the CutDesk MCP server (logo overlay, music ducking,
loudness normalisation, caption transcription and burn-in).

The 4 media handlers split out of cutdesk_mcp/tools.py; the shared helpers and the
timeline cache are imported from cutdesk_mcp.tools_core. Handlers lazily import the
CutDesk core modules inside their bodies (visual.overlay, audio.duck,
audio.loudness, captions.whisper, captions.burn), so this module never imports
ffmpeg or mcp-video at import time. Every handler returns ``{"result":
 structured object, "note": short human-readable sentence}``; on failure the
error message names what to fix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema, _get_timeline

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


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
    from project import assets

    if _dry(args):
        return _dry_run_result("loudness", {"project_id": project_id,
                                            "target": "loudnorm=I=-14:TP=-1"},
                               "audio would be normalised to -14 LUFS integrated / -1 dBTP true peak")
    # A1749 (review M2): resolve a real media file path, never pass the project id.
    path = assets.resolve_project_media(project_id, asset_id=args.get("asset_id"),
                                        track_kinds=("voice", "audio"), require_audio=True)
    report = loudness_module.measure_loudness(path)
    return {"result": {"project_id": project_id, "path": path,
                       "target_integrated_lufs": -14.0, "target_true_peak_dbtp": -1.0,
                       "filter": loudness_module.loudnorm_filter(), "measurement": report},
            "note": "Loudness measured for project '{}'.".format(project_id)}


def _transcribe_caption(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "transcribe_caption"))
    from captions import whisper as whisper_module
    from project import assets

    if _dry(args):
        return _dry_run_result("transcribe_caption", {"project_id": project_id},
                               "captions would be transcribed with word-level timestamps, then burned in")
    # A1778: resolve a real media file path (first voice or video clip with an
    # audio stream), never pass the project id. Errors name what to fix.
    try:
        path = assets.resolve_project_media(project_id, asset_id=args.get("asset_id"),
                                            track_kinds=("voice", "video"), require_audio=True)
    except ValueError as error:
        return {"result": {"error": str(error)},
                "note": "No audio stream in asset '{}'; add a voice or video clip with audio".format(project_id)}

    # A1778: the transcription runs as an asynchronous GPU job; the MCP call
    # never blocks on whisper. Model/device/compute_type come from engine.config.
    from jobqueue import jobs as jobs_module

    config = whisper_module.resolve_whisper_config()
    # The transcript file is named after the project (validated single path
    # component); a full media path would not survive the transcripts/ join.
    asset_id = str(args.get("asset_id") or project_id)

    def _run_transcription() -> dict:
        from captions import burn as burn_module
        from project import store

        words = whisper_module.transcribe(path, config)
        # Transcripts live under the project dir; use the caller-supplied
        # project_dir (test fixtures) or resolve from the store otherwise.
        _pd = args.get("project_dir")
        project_dir = Path(_pd) if _pd else store._work_dir(None)  # noqa: SLF001
        transcript = whisper_module.write_transcript(project_dir, asset_id, words, [])

        style = burn_module.load_caption_style()
        font_path = str(style.get("font", ""))
        font_present = bool(font_path) and Path(font_path).is_file()

        ass_dir = project_dir / "captions"
        ass_dir.mkdir(parents=True, exist_ok=True)
        ass_path = ass_dir / f"{asset_id}.ass"
        burn_module.build_ass(words, style, output_path=ass_path)

        # Persist render settings on the project (best-effort: the job may run
        # before the project row exists in the store).
        try:
            project = store.open_project(project_id)
            render_settings = project.setdefault("render_settings", {})
            render_settings["captions"] = {"transcript": transcript,
                                           "ass_path": str(ass_path),
                                           "style": style}
            store.save_project(project)
        except Exception:
            pass

        note = "Transcribed {} word(s) for project '{}'; timed captions queued.".format(
            len(words), project_id)
        if not font_present:
            note += " Font missing; placeholder style used."
        return {"word_count": len(words), "words": words, "note": note}

    try:
        job_id = jobs_module.submit(_run_transcription, needs_gpu=True)
    except Exception as error:  # queue refused the job (e.g. no GPU backend)
        return {"result": {"project_id": project_id, "asset_id": asset_id, "status": "queued",
                           "error": str(error)},
                "note": "GPU unavailable; transcription job stays queued"}

    return {"result": {"project_id": project_id, "asset_id": asset_id, "job_id": job_id,
                       "status": "queued"},
            "note": "Transcription queued for project '{}'; poll get_job with job_id '{}'.".format(project_id, job_id)}


# ---------------------------------------------------------------------------
# registry: name -> (input_schema, handler)
# ---------------------------------------------------------------------------

def register(registry) -> None:
    """Register the 4 media tools on *registry* (a cutdesk_mcp.tools._ToolRegistry)."""
    registry.add("overlay_logo",
                 "Overlay the brand logo on a project's video.",
                 _schema({"project_id": {"type": "string"},
                         "position": {"type": "string", "default": "top-right"},
                         "safe_zone": {"type": "boolean", "default": True},
                         "opacity": {"type": "number", "default": 1.0}},
                        ["project_id"]), _overlay_logo, write=True)
    registry.add("duck_music",
                 "Duck background music under voice in a project's audio.",
                 _schema({"project_id": {"type": "string"}}, ["project_id"]), _duck_music, write=True)
    registry.add("loudness",
                 "Measure a project's loudness and build its loudnorm filter.",
                 _schema({"project_id": {"type": "string"},
                         "asset_id": {"type": "string", "default": ""}},
                        ["project_id"]), _loudness, write=True)
    registry.add("transcribe_caption",
                 "Transcribe a project's speech and build the caption burn-in filter.",
                 _schema({"project_id": {"type": "string"},
                         "asset_id": {"type": "string", "default": ""}},
                        ["project_id"]),
                 _transcribe_caption, write=True)