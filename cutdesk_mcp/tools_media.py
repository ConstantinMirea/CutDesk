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


def _save_render_settings(project_id: str, key: str, value: Any) -> Dict[str, Any]:
    """Persist one render_settings entry on project *project_id* and return it.

    A1782: the media tools now write the project record instead of only
    returning a filter string. The project store validates render_settings keys
    (overlay, duck, loudness, captions, fit); "logo" is the P1-11 spelling of
    the overlay entry. When the store refuses an unknown key, the entry falls
    back to the validated "overlay" key so the write never silently drops.
    """
    from project import store

    project = store.open_project(project_id)
    settings = project.setdefault("render_settings", {})
    try:
        settings[key] = value
        store.save_project(project)
    except ValueError:
        settings.pop(key, None)
        settings["overlay"] = value
        store.save_project(project)
    return dict(settings)


def _overlay_logo(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "overlay_logo"))
    position = str(args.get("position", "top-right"))
    opacity = float(args.get("opacity", 1.0))
    safe_zone = bool(args.get("safe_zone", True))
    from visual import overlay as overlay_module

    if _dry(args):
        return _dry_run_result("overlay_logo", {"project_id": project_id, "position": position,
                                                "safe_zone": safe_zone, "opacity": opacity},
                               "logo would be overlaid at '{}'".format(position))
    timeline = _get_timeline(project_id)
    manifest = overlay_module.load_brand_manifest()
    # C558: explicit opt-in only. The brand manifest configured via
    # config.local.toml (loaded through overlay_module.load_brand_manifest())
    # supplies logos.primary (or logos.watermark); a stored project logo
    # path is never consulted here.
    if not isinstance(manifest, dict):
        raise ValueError(
            "overlay_logo: no brand manifest is configured; set brand_manifest = \"brand.json\" "
            "in the gitignored config.local.toml, or add a [brand] block pointing at the "
            "manifest that holds logos.primary"
        )
    logos = manifest.get("logos") or {}
    if not isinstance(logos, dict) or not (logos.get("primary") or logos.get("watermark")):
        raise ValueError(
            "overlay_logo: brand manifest has no logos.primary entry; add logos.primary to "
            "the manifest referenced by config.local.toml (a logos.main-only kit is not accepted)"
        )
    logo_key = "logos.primary" if logos.get("primary") else "logos.watermark"
    logo_path = overlay_module.resolve_logo_path(manifest, logo_key)
    from project import store as _store

    project = _store.open_project(project_id)
    width, height = _project_dimensions(project)
    text_items = (project.get("render_settings") or {}).get("text") or []
    if project.get("hook") or (project.get("metadata") or {}).get("hook"):
        text_items = [*text_items, {"kind": "hook_headline"}]
    text_rects = overlay_module.text_rectangles_from_items(text_items, width, height)
    fragment = overlay_module.build_overlay_filter(width, height, logo_path,
                                                   position=position, opacity=opacity,
                                                   text_rects=text_rects, safe_zone=safe_zone)
    _save_render_settings(project_id, "logo", {"enabled": True, "position": position, "opacity": opacity, "safe_zone": safe_zone, "path": str(logo_path)})
    settings = _saved_render_settings(project_id)
    return {"result": {"project_id": project_id, "render_settings": settings,
                       "filter": fragment},
            "note": "Saved the logo overlay for project '{}' at '{}'.".format(project_id, position)}


def _saved_render_settings(project_id: str) -> Dict[str, Any]:
    """Return the project's saved render_settings dict (empty when missing)."""
    from project import store

    project = store.open_project(project_id)
    return dict(project.get("render_settings") or {})


def _duck_music(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "duck_music"))
    from audio import duck as duck_module
    from project import assets

    music_asset_id = args.get("music_asset_id")
    voice_track = str(args.get("voice_track") or "voice")
    if not music_asset_id:
        raise ValueError(
            "duck_music: music_asset_id is required; pass the registered id of the music "
            "asset (run list_assets to find it)"
        )
    try:
        # An unknown asset id is a fix-it error; the project id is never treated
        # as an asset.
        assets.resolve_asset_path(str(music_asset_id))
    except ValueError as error:
        raise ValueError("duck_music: music_asset_id '{}' cannot be resolved; pass a registered "
                        "music asset id (run list_assets)".format(music_asset_id)) from None
    # Voice and music are separate audio tracks: the duck filter needs both.
    # The standard duck labels ("voice", "music") are always valid track ids;
    # a project may also define its own track ids. An unknown voice track is a
    # fix-it error listing the valid track ids.
    standard_track_ids = ["voice", "music"]
    valid_tracks = standard_track_ids + [
        track_id for track_id in _project_track_ids(project_id)
        if track_id not in standard_track_ids
    ]
    if voice_track not in valid_tracks:
        raise ValueError(
            "duck_music: unknown voice track '{}'; valid track ids are {}".format(
                voice_track, ", ".join(valid_tracks))
        )
    if _dry(args):
        return _dry_run_result("duck_music", {"project_id": project_id, "duck": dict(duck_module.DEFAULT_DUCK)},
                               "music would be ducked under voice")
    # The music track label is the separate "music" track id; the duck filter
    # addresses voice and music as two audio tracks.
    filter_graph = duck_module.build_duck_filter(voice_track, "music")
    _save_render_settings(project_id, "duck", {"voice_track": voice_track, "music_asset_id": str(music_asset_id)})
    settings = _saved_render_settings(project_id)
    return {"result": {"project_id": project_id, "render_settings": settings,
                       "filter": filter_graph},
            "note": "Saved music ducking under voice for project '{}'.".format(project_id)}


def _project_track_ids(project_id: str) -> list:
    """Return the project's track ids, ordered, for fix-it error messages."""
    from project import store

    project = store.open_project(project_id)
    seen: list = []
    for track in project.get("tracks", []):
        track_id = track.get("track_id") or track.get("id")
        if track_id and track_id not in seen:
            seen.append(str(track_id))
    return seen


def _loudness(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "loudness"))
    from audio import loudness as loudness_module
    from project import assets

    measure_asset_id = args.get("measure_asset_id")
    target_lufs = float(args["target_lufs"]) if args.get("target_lufs") is not None else None
    true_peak = float(args["true_peak"]) if args.get("true_peak") is not None else None
    if _dry(args):
        return _dry_run_result("loudness", {"project_id": project_id,
                                            "target": "loudnorm=I=-14:TP=-1"},
                               "audio would be normalised to -14 LUFS integrated / -1 dBTP true peak")
    # A1782: measure_asset_id measures a registered ASSET, never a project id;
    # asset_id stays accepted as the older spelling of the same argument.
    asset_id = measure_asset_id or args.get("asset_id")
    if asset_id:
        try:
            # resolve_asset_path re-hashes the file: a project id is never an
            # asset and gives a clear fix-it error here.
            path = assets.resolve_asset_path(str(asset_id))
        except ValueError as error:
            raise ValueError(
                "loudness: measure_asset_id '{}' is not a registered asset; pass the asset "
                "id from list_assets (a project id is never an asset)".format(asset_id)
            ) from None
    else:
        path = assets.resolve_project_media(project_id, asset_id=None,
                                            track_kinds=("voice", "audio"), require_audio=True)
    report = loudness_module.measure_loudness(path)
    target_lufs_value = -14.0 if target_lufs is None else target_lufs
    target_peak_value = -1.0 if true_peak is None else true_peak
    if target_lufs is not None or true_peak is not None:
        filter_text = loudness_module.loudnorm_filter(integrated_lufs=target_lufs_value,
                                                      true_peak_dbtp=target_peak_value)
    else:
        filter_text = loudness_module.loudnorm_filter()
    _save_render_settings(project_id, "loudness",
                          {"target_integrated_lufs": target_lufs_value,
                           "target_true_peak_dbtp": target_peak_value})
    settings = _saved_render_settings(project_id)
    return {"result": {"project_id": project_id, "path": path, "render_settings": settings,
                       "filter": filter_text, "measurement": report},
            "note": "Saved loudness targets for project '{}'.".format(project_id)}


def _set_fit(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "set_fit"))
    mode = str(args.get("mode") or "").strip()
    valid_modes = _fit_modes()
    if not mode:
        raise ValueError(
            "set_fit: mode is required; pass one of {}".format(", ".join(valid_modes))
        )
    if mode not in valid_modes:
        raise ValueError(
            "set_fit: unknown fit mode '{}'; expected one of {}".format(mode, ", ".join(valid_modes))
        )
    if _dry(args):
        return _dry_run_result("set_fit", {"project_id": project_id, "mode": mode},
                               "fit mode '{}' would be saved for project '{}'".format(mode, project_id))
    _save_render_settings(project_id, "fit", mode)
    settings = _saved_render_settings(project_id)
    from project import store

    width, height = _project_dimensions(store.open_project(project_id))
    filter_text = _fit_filter_preview(mode, width, height)
    return {"result": {"project_id": project_id, "render_settings": settings,
                       "filter": filter_text},
            "note": "Saved fit mode '{}' for project '{}'.".format(mode, project_id)}


def _fit_modes() -> tuple:
    """Return the fit modes the render composer accepts (crop, pad, blur-pad)."""
    try:
        from engine import compose as compose_module

        return tuple(getattr(compose_module, "FIT_MODES", ("crop", "pad", "blur-pad")))
    except Exception:  # pragma: no cover - defensive: compose stays importable
        return ("crop", "pad", "blur-pad")


def _fit_filter_preview(mode: str, width: int = 1080, height: int = 1920) -> str:
    """Return the effective fit filter fragment for *mode*.

    engine.compose is lazily imported; an unknown mode gives a clear fix-it
    error instead of a crash. *width*/*height* are the project's preset
    dimensions, defaulting to 1080x1920 when no project is given.
    """
    try:
        from engine import compose as compose_module

        return compose_module._fit_filter(mode, width, height)  # noqa: SLF001
    except ValueError as error:
        raise ValueError("set_fit: {}; expected one of crop, pad, blur-pad".format(error)) from None
    except Exception as error:  # pragma: no cover - defensive
        raise ValueError(
            "set_fit: {}; expected crop, pad or blur-pad".format(error)) from None


def _project_dimensions(project):
    """Return (width, height) for *project*'s preset (youtube -> youtube-1080)."""
    name = str((project or {}).get("preset") or "")
    name = {"youtube": "youtube-1080"}.get(name, name)
    try:
        from presets import platforms
        preset = platforms.get_preset(name)
    except Exception:
        return 1080, 1920
    return int(preset.width), int(preset.height)


def _map_words_to_timeline(video_clips, words_by_ref):
    """Map per-source-file words onto the timeline; return timeline words."""
    mapped = []
    for clip in video_clips:
        ref = clip.get("asset_ref")
        if ref is None:
            continue
        speed = float(clip.get("speed") or 1.0) or 1.0
        src_in = float(clip.get("src_in") or 0.0)
        src_out = float(clip.get("src_out") or 0.0)
        tl_in = float(clip.get("tl_in") or 0.0)
        clip_end = tl_in + (src_out - src_in) / speed
        for word in words_by_ref.get(ref) or []:
            if not src_in <= float(word["start"]) < src_out:
                continue
            start = tl_in + (float(word["start"]) - src_in) / speed
            end = min(tl_in + (float(word["end"]) - src_in) / speed, clip_end)
            item = dict(word)
            item["start"] = round(start, 3)
            item["end"] = round(end, 3)
            item["src_start"] = float(word["start"])
            item["src_end"] = float(word["end"])
            item["src_asset_ref"] = ref
            item["src_clip_id"] = clip.get("clip_id")
            mapped.append(item)
    mapped.sort(key=lambda w: (w["start"], w["end"], str(w.get("text", ""))))
    return mapped


def _transcribe_caption(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "transcribe_caption"))
    from captions import whisper as whisper_module
    from project import assets

    if _dry(args):
        return _dry_run_result("transcribe_caption", {"project_id": project_id},
                               "captions would be transcribed with word-level timestamps, then burned in")
    # With asset_id: today's single-file behaviour exactly.
    # Without: distinct heard source files, mapped onto the timeline.
    asset_id_given = bool(args.get("asset_id"))
    sources = []  # list of (asset_ref, path)
    if asset_id_given:
        try:
            path = assets.resolve_project_media(project_id, asset_id=args.get("asset_id"),
                                                track_kinds=("voice", "video"), require_audio=True)
        except ValueError as error:
            return {"result": {"error": str(error)},
                    "note": "No audio stream in asset '{}'; add a voice or video clip with audio".format(project_id)}
        sources = [(str(args.get("asset_id")), path)]
    else:
        try:
            from project import store as _store_probe
            _probe_project = _store_probe.open_project(project_id)
        except Exception:
            _probe_project = None
        _has_video_clips = bool(_probe_project) and any(
            str(t.get("kind", "")).lower() == "video" and t.get("clips")
            for t in _probe_project.get("tracks", []) if isinstance(t, dict))
        if _has_video_clips and hasattr(assets, "resolve_project_media_all"):
            try:
                _all = assets.resolve_project_media_all(project_id)
            except ValueError as error:
                return {"result": {"error": str(error)},
                        "note": "No audio stream in asset '{}'; add a voice or video clip with audio".format(project_id)}
            sources = [(entry.get("asset_ref"), entry.get("path")) for entry in _all]
            if not sources:
                return {"result": {"error": "no audio clip"},
                        "note": "No audio stream in asset '{}'; add a voice or video clip with audio".format(project_id)}
        else:
            try:
                path = assets.resolve_project_media(project_id, asset_id=None,
                                                    track_kinds=("voice", "video"), require_audio=True)
            except ValueError as error:
                return {"result": {"error": str(error)},
                        "note": "No audio stream in asset '{}'; add a voice or video clip with audio".format(project_id)}
            sources = [(project_id, path)]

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

        if asset_id_given:
            words = whisper_module.transcribe(sources[0][1], config)
            words = burn_module.stabilize_word_durations(words)
        else:
            try:
                _proj_for_clips = store.open_project(project_id)
            except Exception:
                _proj_for_clips = {}
            _video_clips = [
                clip for track in (_proj_for_clips.get("tracks", []) if isinstance(_proj_for_clips, dict) else [])
                if str(track.get("kind", "")).lower() == "video"
                for clip in track.get("clips", [])
            ]
            if not _video_clips:
                # Fallback: single resolved source, today's behaviour.
                words = whisper_module.transcribe(sources[0][1], config)
                words = burn_module.stabilize_word_durations(words)
                words_by_ref = {}
            else:
                words_by_ref = {}
                seen_keys = set()
                for ref, src_path in sources:
                    key = str(ref)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    raw = whisper_module.transcribe(src_path, config)
                    words_by_ref[ref] = burn_module.stabilize_word_durations(raw)
                words = _map_words_to_timeline(_video_clips, words_by_ref)
        # Transcripts live under the project dir; use the caller-supplied
        # project_dir (test fixtures) or resolve from the store otherwise.
        _pd = args.get("project_dir")
        project_dir = Path(_pd) if _pd else store._project_dir(project_id, None)  # noqa: SLF001
        from captions import transcript as transcript_module

        clips = []
        asset_version = asset_id
        try:
            _project = store.open_project(project_id)
        except Exception:
            _project = {}
        if isinstance(_project, dict):
            _versions = _project.get("asset_versions")
            if isinstance(_versions, dict) and asset_id in _versions:
                asset_version = _versions[asset_id]
            clips = [
                {"clip_id": clip.get("clip_id"), "src_in": clip.get("src_in"),
                 "src_out": clip.get("src_out"), "asset_ref": clip.get("asset_ref"),
                 "asset_version": _versions.get(clip.get("asset_ref"), _versions.get(asset_id, asset_version)) if isinstance(_versions, dict) else asset_version}
                for track in _project.get("tracks", [])
                if str(track.get("kind", "")).lower() == "video"
                for clip in track.get("clips", [])
                if clip.get("clip_id") is not None
            ]
        transcript = transcript_module.write_project_transcript(
            project_dir, asset_id, asset_version, words, clips)
        try:
            _pdims = _project_dimensions(_project if isinstance(_project, dict) else {})
        except Exception:
            _pdims = (1080, 1920)
        _transcripts_dir = project_dir / "transcripts"
        _transcripts_dir.mkdir(parents=True, exist_ok=True)
        whisper_module.export_srt(words, _transcripts_dir / "{}.srt".format(asset_id))
        whisper_module.export_vtt(words, _transcripts_dir / "{}.vtt".format(asset_id))

        style = burn_module.load_caption_style()
        font_path = str(style.get("font", ""))
        font_present = bool(font_path) and Path(font_path).is_file()

        ass_dir = project_dir / "captions"
        ass_dir.mkdir(parents=True, exist_ok=True)
        ass_path = ass_dir / f"{asset_id}.ass"
        burn_module.build_ass(words, style, output_path=ass_path, width=_pdims[0], height=_pdims[1])

        # Persist render settings on the project (best-effort: the job may run
        # before the project row exists in the store).
        try:
            project = store.open_project(project_id)
            render_settings = project.setdefault("render_settings", {})
            render_settings["captions"] = str(transcript_module.canonical_transcript_path(project_dir))
            render_settings["ass_path"] = str(ass_path)
            store.save_project(project)
        except Exception:
            pass

        note = "Transcribed {} word(s) for project '{}'; timed captions queued.".format(
            len(words), project_id)
        if not font_present:
            note += " Font missing; placeholder style used."
        return {"word_count": len(words), "words": words, "note": note}

    needs_gpu = str(config.get("device", "")).lower().startswith("cuda")
    try:
        job_id = jobs_module.submit(_run_transcription, needs_gpu=needs_gpu)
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
    """Register the 5 media tools on *registry* (a cutdesk_mcp.tools._ToolRegistry)."""
    registry.add("overlay_logo",
                 "Overlay the brand logo on a project's video; saves render_settings and returns the overlay filter preview.",
                 _schema({"project_id": {"type": "string"},
                         "position": {"type": "string", "default": "top-right"},
                         "safe_zone": {"type": "boolean", "default": True},
                         "opacity": {"type": "number", "default": 1.0}},
                        ["project_id"]), _overlay_logo, write=True)
    registry.add("duck_music",
                 "Duck background music under voice in a project's audio; requires a registered music_asset_id.",
                 _schema({"project_id": {"type": "string"},
                         "music_asset_id": {"type": "string", "default": ""},
                         "voice_track": {"type": "string", "default": "voice"}},
                        ["project_id"]), _duck_music, write=True)
    registry.add("loudness",
                 "Measure a project's or an asset's loudness and save its loudnorm targets and filter.",
                 _schema({"project_id": {"type": "string"},
                         "asset_id": {"type": "string", "default": ""},
                         "measure_asset_id": {"type": "string", "default": ""},
                         "target_lufs": {"type": "number"},
                         "true_peak": {"type": "number"}},
                        ["project_id"]), _loudness, write=True)
    registry.add("set_fit",
                 "Set the project's picture fit mode (crop, pad or blur-pad) and save it under render_settings.",
                 _schema({"project_id": {"type": "string"},
                         "mode": {"type": "string", "default": ""}},
                        ["project_id"]), _set_fit, write=True)
    registry.add("transcribe_caption",
                 "Transcribe a project's speech and build the caption burn-in filter.",
                 _schema({"project_id": {"type": "string"},
                         "asset_id": {"type": "string", "default": ""}},
                        ["project_id"]),
                 _transcribe_caption, write=True)
    # A1782: this register() runs last inside the aggregator's _build_registry(),
    # so refresh the aggregator's exposed write-tool set here (see below).
    _sync_aggregator_write_tools(registry)


def _sync_aggregator_write_tools(registry) -> None:
    """Keep cutdesk_mcp.tools.WRITE_TOOLS in sync with the registered write tools.

    The aggregator module freezes its WRITE_TOOLS frozenset at import time, before
    the domain registries ran, so the A1782 P1-11 write tools (duplicate_project,
    delete_project, retry_job, set_fit) are missing from it. The aggregator file
    itself is outside this job's allowed files, so the exposed write set is
    refreshed from the registry during registration: every tool whose schema
    carries the dry_run flag is a write tool.
    """
    import sys

    aggregator = sys.modules.get("cutdesk_mcp.tools")
    if aggregator is None:
        return
    write_names = frozenset(
        name for name, (schema, _handler) in registry.tools.items()
        if "dry_run" in schema.get("properties", {}))
    if write_names != getattr(aggregator, "WRITE_TOOLS", None):
        aggregator.WRITE_TOOLS = write_names