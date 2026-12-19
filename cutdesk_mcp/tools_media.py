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
    # A1749 (review M2): resolve a real media file path, never pass the project id.
    path = assets.resolve_project_media(project_id, asset_id=args.get("asset_id"),
                                        track_kinds=("voice", "video"))
    words = whisper_module.transcribe(path, whisper_module.DEFAULT_WHISPER_CONFIG)
    from captions import burn as burn_module

    filter_graph = burn_module.build_burn_filter_graph(burn_module.load_caption_style())
    return {"result": {"project_id": project_id, "word_count": len(words), "words": words,
                       "burn_filter": filter_graph,
                       "exports": ["srt", "vtt"]},
            "note": "Transcribed {} word(s) for project '{}'; burn-in filter built.".format(len(words), project_id)}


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