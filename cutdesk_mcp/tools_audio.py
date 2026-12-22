"""A1757: the audio tool domain for the CutDesk MCP server (voice chain).

The voice-chain handler is modelled on cutdesk_mcp.tools_media: the shared
helpers (_require, _dry, _dry_run_result, _schema) come from
cutdesk_mcp.tools_core and the handler lazily imports the CutDesk core module
inside its body (audio.voice), so nothing below the MCP layer - and no ffmpeg,
mcp-video, GPU or network code - is imported at module import time. The
handler returns ``{"result": <structured object>, "note": <short sentence>}``;
on failure the error message names what to fix.

The aggregator wiring (cutdesk_mcp/tools.py) is a later job: tests/
test_mcp_server.py pins the TOOLS and WRITE_TOOLS name lists, so this module
only exposes register(registry).
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _voice_chain(args: Job) -> Job:
    """Build the voice chain filter for a project's voice track."""
    project_id = str(_require(args, "project_id", "voice_chain"))
    track = str(args.get("track", "voice"))
    preset = str(args.get("preset", "podcast"))
    arnndn_model = args.get("arnndn_model")

    if _dry(args):
        return _dry_run_result("voice_chain", {"project_id": project_id, "track": track,
                                               "preset": preset},
                               "voice chain '{}' would be applied to the '{}' track".format(preset, track))

    # Lazily import the core module inside the handler so this MCP module never
    # imports ffmpeg or the audio stack at import time. An unknown preset gives
    # the fix-it error from audio.voice ("unknown voice preset '<preset>'; use
    # podcast, reel or light").
    from audio import voice as voice_module

    built = voice_module.voice_chain(track, preset, arnndn_model=arnndn_model)
    return {"result": {"project_id": project_id, "track": built["track"],
                       "preset": built["preset"], "chain": built["chain"],
                       "filter": built["filter"],
                       "render_settings": built["render_settings"],
                       "warnings": built["warnings"]},
            "note": built["note"]}


def _resolve_path_arg(path):
    """Resolve a 64-hex asset id to its media path, else keep the path."""
    text = str(path)
    if len(text) == 64 and all(char in "0123456789abcdefABCDEF" for char in text):
        from project import assets

        return assets.get_asset_info(text)["path"]
    return text


def _detect_silence(args: Job) -> Job:
    path = _require(args, "path", "detect_silence")
    threshold_db = float(args.get("threshold_db", -40.0))
    min_len = float(args.get("min_len", 0.5))
    from audio import analysis as analysis_module

    ranges = analysis_module.detect_silence(_resolve_path_arg(path), threshold_db=threshold_db, min_len=min_len)
    return {"result": {"path": str(path), "silences": ranges, "threshold_db": threshold_db, "min_len": min_len},
            "note": "Detected {} silence range(s).".format(len(ranges))}


def _remove_silence(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "remove_silence"))
    track = str(args.get("track", "audio"))
    if _dry(args):
        return _dry_run_result("remove_silence", {"project_id": project_id, "track": track},
                               "silence would be removed from the '{}' track of project '{}'".format(track, project_id))
    from audio import analysis as analysis_module

    result = analysis_module.remove_silence(project_id, track=track, threshold_db=float(args.get("threshold_db", -40.0)), min_len=float(args.get("min_len", 0.5)), padding=float(args.get("padding", 0.1)), dry_run=False)
    return {"result": result, "note": "Removed {:.3f}s of silence from the '{}' track.".format(result.get("removed_seconds", 0.0), track)}


def _detect_beats(args: Job) -> Job:
    path = _require(args, "path", "detect_beats")
    from audio import analysis as analysis_module

    result = analysis_module.detect_beats(_resolve_path_arg(path))
    return {"result": result, "note": "Detected {} beat(s) at {:.1f} bpm.".format(len(result.get("beats", [])), float(result.get("bpm", 0.0)))}


def _snap_cuts_to_beats(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "snap_cuts_to_beats"))
    track = str(args.get("track", "video"))
    music_track = str(args.get("music_track", "audio"))
    if _dry(args):
        return _dry_run_result("snap_cuts_to_beats", {"project_id": project_id, "track": track, "music_track": music_track},
                               "cuts on the '{}' track would be snapped to beats of the '{}' track".format(track, music_track))
    from audio import analysis as analysis_module

    result = analysis_module.snap_cuts_to_beats(project_id, track=track, music_track=music_track, tolerance=float(args.get("tolerance", 0.05)), dry_run=False)
    return {"result": result, "note": "Snapped {} cut(s) to beats.".format(len(result.get("snapped", [])))}


def _replace_audio(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "replace_audio"))
    target = str(_require(args, "track_or_clip", "replace_audio"))
    asset_id = str(_require(args, "asset_id", "replace_audio"))
    align = str(args.get("align", "start"))
    if _dry(args):
        return _dry_run_result("replace_audio",
                               {"project_id": project_id, "track_or_clip": target,
                                "asset_id": asset_id, "align": align},
                               "audio for '{}' would be replaced with asset '{}' (align={})".format(target, asset_id, align))
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    try:
        timeline.replace_audio(target, asset_id, align=align)
    except KeyError as err:
        raise ValueError("replace_audio: unknown clip or track {!r}; check the track_or_clip id".format(target)) from err
    store.save_project(timeline.to_project(project))
    return {"result": {"project_id": project_id, "track_or_clip": target,
                       "asset_id": asset_id, "align": align,
                       "edl_version": timeline.edl_version},
            "note": "Audio for '{}' replaced with asset '{}'. ".format(target, asset_id) + ("" if align == "start" else "Clips aligned to the nearest preceding video clip start.")}


def _separate_stems(args: Job) -> Job:
    asset_id = str(_require(args, "asset_id", "separate_stems"))
    stems = str(args.get("stems", "both"))
    work_dir = args.get("work_dir")
    if _dry(args):
        return _dry_run_result("separate_stems",
                               {"asset_id": asset_id, "stems": stems},
                               "stems '{}' would be separated for asset '{}'".format(stems, asset_id))
    from audio import stems as stems_module

    try:
        result = stems_module.separate_stems(asset_id, stems=stems, work_dir=work_dir)
    except stems_module.GpuUnavailable as err:
        return {"result": {"status": "waiting_gpu", "asset_id": asset_id, "stems": stems,
                           "error": str(err)}, "note": str(err)}
    except (stems_module.DemucsNotConfigured, stems_module.StemError) as err:
        raise ValueError("separate_stems: {}".format(err)) from err
    return {"result": result, "note": "Stems separated for asset '{}' into {}.".format(asset_id, result.get("dir"))}


def register(registry) -> None:
    """Register the voice_chain tool on *registry* (a cutdesk_mcp.tools._ToolRegistry)."""
    registry.add("voice_chain",
                 "Build the voice chain filter (highpass, denoise, presence EQ, compression, optional de-ess) for a project.",
                 _schema({"project_id": {"type": "string"},
                         "track": {"type": "string", "default": "voice"},
                         "preset": {"type": "string", "default": "podcast"},
                         "arnndn_model": {"type": "string"}},
                        ["project_id"]), _voice_chain, write=True)
    registry.add("detect_silence",
                 "Detect silent ranges in a media file (asset id or file path) with ffmpeg silencedetect.",
                 _schema({"path": {"type": "string"},
                         "threshold_db": {"type": "number", "default": -40.0},
                         "min_len": {"type": "number", "default": 0.5}},
                        ["path"]), _detect_silence)
    registry.add("remove_silence",
                 "Remove silent ranges from a project's track with ripple deletions.",
                 _schema({"project_id": {"type": "string"},
                         "track": {"type": "string", "default": "audio"},
                         "threshold_db": {"type": "number", "default": -40.0},
                         "min_len": {"type": "number", "default": 0.5},
                         "padding": {"type": "number", "default": 0.1}},
                        ["project_id"]), _remove_silence, write=True)
    registry.add("detect_beats",
                 "Detect beats and tempo in a media file (asset id or file path).",
                 _schema({"path": {"type": "string"}}, ["path"]), _detect_beats)
    registry.add("snap_cuts_to_beats",
                 "Snap clip starts on a track to beats detected in a music track.",
                 _schema({"project_id": {"type": "string"},
                         "track": {"type": "string", "default": "video"},
                         "music_track": {"type": "string", "default": "audio"},
                         "tolerance": {"type": "number", "default": 0.05}},
                        ["project_id"]), _snap_cuts_to_beats, write=True)
    registry.add("replace_audio",
                 "Replace the audio of a clip (clip-N) or every audio clip on a track with a new asset.",
                 _schema({"project_id": {"type": "string"},
                         "track_or_clip": {"type": "string"},
                         "asset_id": {"type": "string"},
                         "align": {"type": "string", "default": "start"}},
                        ["project_id", "track_or_clip", "asset_id"]), _replace_audio, write=True)
    registry.add("separate_stems",
                 "Separate an audio asset into vocals and/or music stems with demucs under the GPU lease.",
                 _schema({"asset_id": {"type": "string"},
                         "stems": {"type": "string", "default": "both"},
                         "work_dir": {"type": "string"}},
                        ["asset_id"]), _separate_stems, write=True)
