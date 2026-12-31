"""A1781: P1-10 compose layer - turn a project into a hermetic ffmpeg argv.

``build_render_plan(project, preset, assets, config)`` returns a list of argv
arguments (never a shell string): every video-track clip becomes a trimmed
input segment (per-clip -ss/-t) joined with the concat filter in track order,
clips without an audio stream get anullsrc audio, audio-track clips are ducked
and amix-ed, the fit mode (crop / pad / blur-pad) never stretches the picture,
the logo rides as an ``-i`` input referenced by its stream label (never as
movie= inside a filter), ASS captions are burned with the quoted, escaped
``ass`` filter path and loudness is normalised with the CutDesk loudnorm filter.
``resolve_encoder`` auto-detects the GPU vendor (AMD -> h264_amf,
Nvidia -> h264_nvenc, otherwise libx264) while honouring ``[encoder] prefer``
and ``allow_cpu_fallback``.
"""

from __future__ import annotations

import hashlib
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from presets.platforms import Preset

from audio.duck import build_duck_filter
from audio.envelope import fade, set_volume
from audio.loudness import loudnorm_filter, measure_loudness
from engine import config as engine_config
from visual.waveform import build_filters as build_waveform_filters
from visual.overlay import (  # noqa: F401 - escape_filter_path re-exported
    escape_filter_path,
    load_brand_manifest,
    overlay_geometry,
    quote_filter_path,
)

FIT_MODES = ("crop", "pad", "blur-pad")
_VENDOR_ENCODERS = {"amd": "h264_amf", "nvidia": "h264_nvenc"}
_AUDIO_TRACK_KINDS = ("audio", "voice", "music")


def _asset_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _clip_src_range(clip: dict, assets: dict) -> tuple[float, float]:
    """Return (src_in, src_out clamped to the asset duration) for a clip."""
    src_in = float(clip.get("src_in", 0) or 0)
    src_out = float(clip["src_out"]) if clip.get("src_out") is not None else float(clip.get("tl_out", 0) or 0)
    entry = _asset_entry(clip, assets)
    probe = entry.get("probe", {}) if isinstance(entry, dict) else {}
    if clip.get("still") or clip.get("is_image") or clip.get("image"):
        return src_in, max(src_in, src_out)
    if _is_still_clip(clip, assets):
        return src_in, max(src_in, src_out)
    duration = float(probe.get("duration", 0) or 0)
    if duration and src_out > duration:
        # A src_out past the end of the file is clamped to the asset duration.
        src_out = duration
    return src_in, max(src_in, src_out)


_AUDIO_EXTENSIONS = (".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma")
_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff")


def _is_still_clip(clip: dict, assets: dict | None = None) -> bool:
    """True when *clip* is a still image (explicit flag or image extension)."""
    if clip.get("still") or clip.get("is_image") or clip.get("image"):
        return True
    try:
        source = _clip_path(clip, assets or {}, {})
    except ValueError:
        return False
    return source.suffix.lower() in _IMAGE_EXTENSIONS


def _is_audio_only_clip(clip: dict, track: dict, assets: dict) -> bool:
    """True when a clip carries no picture and must never join the video concat.

    Audio-only clips are: clips on audio-kind tracks (voice/music/audio),
    clips whose registered probe recorded audio but no video stream, and
    audio-format assets (WAV/MP3 and friends). A probed asset with picture
    dimensions (or a recorded video codec) is always a picture clip.
    """
    if str(track.get("kind", "")).lower() in _AUDIO_TRACK_KINDS:
        return True
    entry = _asset_entry(clip, assets)
    probe = entry.get("probe", {}) if isinstance(entry, dict) else {}
    if probe:
        video_codec = probe.get("video_codec", probe.get("codec_type_video"))
        if probe.get("width") or probe.get("height") or video_codec not in (None, "", "none"):
            return False
        return True
    try:
        source = _clip_path(clip, assets, {})
    except ValueError:
        return False
    return source.suffix.lower() in _AUDIO_EXTENSIONS


def _asset_entry(clip: dict, assets: dict) -> dict | None:
    ref = str(clip.get("asset_ref") or clip.get("asset_id") or "")
    entry = assets.get(ref)
    return entry if isinstance(entry, dict) else None


def _resolve_assets(assets: Any) -> dict:
    """Normalise the assets argument into {asset_id: {path, sha256, probe}}."""
    if isinstance(assets, dict):
        if assets and all(isinstance(value, (str, Path)) for value in assets.values()):
            return {str(key): {"path": str(value)} for key, value in assets.items()}
        return {str(key): dict(value) for key, value in assets.items()}
    if isinstance(assets, (list, tuple)):
        resolved: dict[str, dict] = {}
        for entry in assets:
            entry = dict(entry)
            key = str(entry.get("asset_id", entry.get("sha256", entry.get("path"))))
            resolved[key] = entry
        return resolved
    return {}


def _verify_assets(assets: dict) -> None:
    """Refuse a project whose registered asset no longer matches its file."""
    for asset_id, entry in assets.items():
        path = entry.get("path") if isinstance(entry, dict) else None
        if not path:
            continue
        recorded = str(entry.get("sha256") or entry.get("probe", {}).get("sha256") or "")
        if not recorded:
            continue
        file = Path(str(path))
        if not file.is_file():
            raise ValueError(
                f"asset '{asset_id}' file '{path}' is missing since it was registered; "
                "re-import the asset"
            )
        current = _asset_sha256(str(file))
        if current != recorded:
            raise ValueError(
                f"asset '{asset_id}' at '{path}' changed since it was registered "
                f"(sha256 {recorded} != {current}); re-import the asset"
            )


def _timeline_tracks(project: dict) -> list[dict]:
    """The project's tracks in order (empty list when the project has none)."""
    return [track for track in project.get("tracks", []) if isinstance(track, dict)]


def _clip_path(clip: dict, assets: dict, project: dict) -> Path:
    """Resolve a clip's media file path from the assets mapping or the clip."""
    entry = _asset_entry(clip, assets)
    if entry is not None and entry.get("path"):
        return Path(str(entry["path"]))
    ref = str(clip.get("asset_ref") or clip.get("asset_id") or "")
    if ref:
        candidate = Path(ref)
        if ref and (candidate.exists() or (len(ref) > 1 and ref[1] == ":")):
            return candidate
        work_dir = project.get("work_dir")
        if work_dir:
            return Path(str(work_dir)) / ref
    for key in ("path", "source", "input_path"):
        if clip.get(key):
            return Path(str(clip[key]))
    raise ValueError(
        f"clip '{clip.get('clip_id', '?')}' references asset_ref '{ref}' which is "
        "not registered in the assets mapping; import the asset first"
    )


def _clip_has_audio(clip: dict, assets: dict) -> bool:
    entry = _asset_entry(clip, assets)
    if entry is not None:
        probe = entry.get("probe", {}) if isinstance(entry, dict) else {}
        if probe.get("audio_codec") or (isinstance(probe.get("audio_channels"), int) and probe["audio_channels"] > 0):
            return True
        if probe:
            # The registry probed this asset and recorded no audio stream.
            return False
    return bool(clip.get("has_audio", False))


def _first_probed_size(assets: dict) -> tuple[int, int] | None:
    for entry in assets.values():
        probe = entry.get("probe", {}) if isinstance(entry, dict) else {}
        if probe.get("width") and probe.get("height"):
            return int(probe["width"]), int(probe["height"])
    return None


def _fit_filter(mode: str, width: int, height: int, source_width: int = 0, source_height: int = 0) -> str:
    """Return the fit fragment for *mode*; never a bare stretch filter.

    A1781 MUST: every emitted scale filter carries force_original_aspect_ratio,
    even when the source aspect already matches the preset - a bare
    scale=WIDTH:HEIGHT is never emitted, so the picture can never be stretched.
    """
    del source_width, source_height  # accepted for caller compatibility
    if mode not in FIT_MODES:
        raise ValueError(f"unknown fit mode '{mode}'; expected one of {', '.join(FIT_MODES)}")
    if mode == "crop":
        return (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height}"
        )
    if mode == "pad":
        # A1823: the pad is centred, (ow-iw)/2:(oh-ih)/2, with the picture
        # never stretched (force_original_aspect_ratio=decrease).
        return (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
        )
    # blur-pad: a blurred, stretched background copy behind the fitted clip.
    return (
        f"split[bgsrc][fgsrc];"
        f"[bgsrc]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},gblur=sigma=30[bg];"
        f"[fgsrc]scale={width}:{height}:force_original_aspect_ratio=decrease[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2"
    )


def _detect_gpu_vendor() -> str:
    """Return 'amd', 'nvidia' or ''; never raises on a missing GPU."""
    output = ""
    try:
        output = subprocess.run(
            ["wmic", "path", "Win32_VideoController", "get", "name"],
            capture_output=True, text=True, timeout=30, check=False,
        ).stdout.lower()
    except Exception:
        output = ""
    if not output:
        try:
            output = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_VideoController).name"],
                capture_output=True, text=True, timeout=30, check=False,
            ).stdout.lower()
        except Exception:
            output = ""
    lowered = output.lower()
    if "amd" in lowered or "radeon" in lowered or "ati " in lowered:
        return "amd"
    if "nvidia" in lowered or "geforce" in lowered or "quadro" in lowered:
        return "nvidia"
    return ""


def resolve_encoder(config: dict | None = None, probe_vendor: Callable[[], str] | None = None) -> dict:
    """Return {codec, is_gpu, gpu_encoder} honouring [encoder] prefer/fallback.

    ``prefer != "auto"`` wins outright; ``auto`` uses the detected vendor
    encoder (AMD -> h264_amf, Nvidia -> h264_nvenc, otherwise libx264);
    ``allow_cpu_fallback = false`` forbids the libx264 CPU encoder.
    ``probe_vendor`` is injectable for tests and defaults to reading the GPU
    vendor, never raising when no GPU is present.
    """
    table = config if config is not None else engine_config.encoder()
    prefer = str(table.get("prefer", "auto"))
    allow_cpu_fallback = bool(table.get("allow_cpu_fallback", True))
    if prefer != "auto":
        codec = prefer
    else:
        vendor = probe_vendor() if probe_vendor is not None else _detect_gpu_vendor()
        codec = _VENDOR_ENCODERS.get(str(vendor).lower(), "libx264")
        if codec == "libx264" and not allow_cpu_fallback:
            configured = str(table.get("vcodec", ""))
            if configured and configured != "libx264":
                codec = configured
            else:
                raise ValueError(
                    "encoder auto-detection found no supported GPU encoder and "
                    "[encoder] allow_cpu_fallback is false: install an AMD or Nvidia "
                    "GPU, set [encoder] prefer explicitly, or allow the CPU fallback"
                )
    is_gpu = codec.startswith(("h264_", "hevc_", "av1_")) or codec.endswith(("_nvenc", "_amf", "_qsv", "_videotoolbox"))
    return {"codec": codec, "is_gpu": is_gpu, "gpu_encoder": codec if is_gpu else ""}


# ---------------------------------------------------------------------------
# Stage registry: ordered stage dicts {name, apply(ctx)} that build_render_plan
# walks, so later features register into it.
# ---------------------------------------------------------------------------

STAGES: list[dict[str, Any]] = []


def register_stage(stage: dict[str, Any]) -> None:
    """Register a stage dict {name, apply(ctx)}; stages run in order."""
    if not isinstance(stage, dict) or "name" not in stage or "apply" not in stage:
        raise ValueError("a stage must be a dict with 'name' and 'apply' keys")
    STAGES.append(stage)


def _stage_inputs(ctx: dict[str, Any]) -> None:
    """A1823: one ffmpeg input per picture clip, placed by its timeline position.

    Picture clips are sorted by ``tl_in`` and joined in that order; a gap
    between two clips becomes a black (video) / silent (audio) gap input so the
    output timeline keeps the author's positions. Audio-only clips (voice,
    music, WAV/MP3 assets, probed assets without a video stream) never feed the
    video concat - they contribute audio only. Overlaps are resolved
    deterministically in the filtergraph: the later clip in time wins the
    overlapped span (see _assemble_filtergraph).
    """
    project: dict = ctx["project"]
    preset: Preset = ctx["preset"]
    assets: dict = ctx["assets"]
    argv: list[str] = ctx["argv"]

    picture_entries: list[tuple[dict, dict, float, float]] = []  # (track, clip, at, end)
    audio_only_entries: list[tuple[dict, dict]] = []  # (track, clip)
    for track in _timeline_tracks(project):
        for clip in track.get("clips", []):
            if _is_audio_only_clip(clip, track, assets):
                audio_only_entries.append((track, clip))
            else:
                picture_entries.append((track, clip, float(clip.get("tl_in", 0) or 0), None))
    # Sort picture clips by timeline position (stable, so equal tl_in keeps
    # track order); the overlap rule (later clip wins) is applied here: when a
    # strictly later clip starts before an earlier one ends, the earlier clip's
    # effective span is trimmed to the later clip's start so the later clip wins
    # the overlapped span. Clips starting at the same time keep track order.
    picture_entries.sort(key=lambda entry: (entry[2],))
    spans: list[dict] = []
    for track, clip, at, _end in picture_entries:
        src_in, src_out = _clip_src_range(clip, assets)
        spans.append({
            "track": track, "clip": clip, "start": at, "src_in": src_in,
            "duration": max(0.0, src_out - src_in),
        })
    # Deterministic overlap trimming: later clips win the overlapped span.
    # A later clip opening a recorded transition boundary (see _transition_of)
    # is exempt: its overlap is intentional and the xfade/acrossfade join
    # consumes exactly that span, so the earlier leg keeps its full length
    # (and its fade-out, which runs on its own clock).
    for index, span in enumerate(spans):
        for other in spans[index + 1:]:
            if _transition_of({"clip": other["clip"]}) is not None:
                continue
            if span["start"] < other["start"] < span["start"] + span["duration"]:
                span["duration"] = other["start"] - span["start"]
    for span in spans:
        span["src_out"] = span["src_in"] + span["duration"]

    video_inputs: list[dict] = []  # {index, kind: clip|gap, start, end}
    cursor = 0.0
    for span in spans:
        track, clip = span["track"], span["clip"]
        at = span["start"]
        if at > cursor:
            # A gap between two clips: black video padded with the exact gap
            # duration so the timeline position is preserved. The silent gap is
            # carried on the audio side by adelay padding (the delayed audio of
            # the next clip starts at its timeline position).
            gap = at - cursor
            argv.extend(["-f", "lavfi", "-protocol_whitelist", "file", "-i",
                         f"color=c=black:s={preset.width}x{preset.height}:d={gap:.6f}:r={preset.fps}"])
            gap_index = argv.count("-i") - 1
            video_inputs.append({"index": gap_index, "kind": "gap", "start": cursor, "end": at})
            cursor = at
        source = _clip_path(clip, assets, project)
        src_in, src_out = span["src_in"], span["src_out"]
        duration = max(0.0, src_out - src_in)
        if _is_still_clip(clip, assets):
            argv.extend(["-loop", "1", "-framerate", str(preset.fps),
                         "-t", f"{duration:.6f}",
                         "-protocol_whitelist", "file", "-i", str(source)])
        else:
            argv.extend(["-ss", f"{src_in:.6f}", "-t", f"{duration:.6f}",
                         "-protocol_whitelist", "file", "-i", str(source)])
        clip_index = argv.count("-i") - 1
        video_inputs.append({"index": clip_index, "kind": "clip", "start": at,
                             "end": at + duration, "clip": clip, "track": track})
        cursor = max(cursor, at + duration)

    # A1823: a voice track REPLACES the video-clip audio for speech, so speech
    # appears exactly once in the final mix (no doubling). Video-clip audio
    # only joins the speech bus when there is no voice track.
    voice_present = any(
        str(track.get("kind", "")).lower() == "voice" for track in _timeline_tracks(project)
    )
    speech_entries: list[dict] = []
    music_entries: list[dict] = []
    duck = (project.get("render_settings") or {}).get("duck")
    ducked_asset = str(duck.get("music_asset_id") or "") if isinstance(duck, dict) else ""

    for track, clip in audio_only_entries:
        kind = str(track.get("kind", "")).lower()
        at = float(clip.get("tl_in", 0) or 0)
        src_in, src_out = _clip_src_range(clip, assets)
        duration = max(0.0, src_out - src_in)
        source = _clip_path(clip, assets, project)
        argv.extend(["-ss", f"{src_in:.6f}", "-t", f"{duration:.6f}",
                     "-protocol_whitelist", "file", "-i", str(source)])
        index = argv.count("-i") - 1
        entry = {"index": index, "clip": clip, "at": at, "end": at + duration, "track": track}
        if kind == "music" or (kind != "voice" and ducked_asset and str(clip.get("asset_ref") or "") == ducked_asset):
            # duck_music names its music by asset: it is music on any audio track, not only on one called "music".
            music_entries.append(entry)
        elif kind == "voice" or not voice_present:
            # A voice track's audio is speech; other audio-only clips join
            # speech only while no voice track replaces them.
            speech_entries.append(entry)
        else:
            music_entries.append(entry)

    # Picture clips contribute their own audio to the speech bus, unless a
    # voice track is present (the voice track then replaces clip audio so
    # speech appears exactly once). Silent picture clips get an anullsrc leg.
    for entry in video_inputs:
        if entry["kind"] != "clip":
            continue
        clip = entry["clip"]
        if _clip_has_audio(clip, assets):
            if not voice_present:
                at_ms = max(0, int(round(float(entry.get("start", 0) or 0) * 1000)))
                speech_entries.append({"index": entry["index"], "clip": clip, "track": entry.get("track"),
                                       "at": at_ms / 1000.0,
                                       "end": entry["end"]})
            continue
        if voice_present:
            # The voice track replaces clip audio for speech, so a silent clip
            # needs no silent audio leg at all.
            continue
        src_in, src_out = _clip_src_range(clip, assets)
        duration = max(0.0, src_out - src_in)
        argv.extend(["-f", "lavfi", "-protocol_whitelist", "file", "-i",
                     f"anullsrc=r=48000:cl=stereo:d={max(duration, 0.001):.6f}"])
        audio_index = argv.count("-i") - 1
        # The speech bus entry must reference the anullsrc input, not the video
        # input: a fresh entry carrying the anullsrc index.
        speech_entries.append({"index": audio_index, "clip": clip, "silent": True,
                               "at": float(entry.get("start", 0) or 0),
                               "end": entry["end"]})

    ctx["video_inputs"] = video_inputs
    ctx["speech_audio"] = speech_entries
    ctx["music_audio"] = music_entries
    ctx["speech_all_silent"] = bool(speech_entries) and all(
        entry.get("silent") for entry in speech_entries
    )
    ctx["audio_labels"] = []
    argv.extend(["-async", "1"])
    if ctx.get("logo_path") is None and _logo_enabled(project):
        ctx["logo_path"] = _resolve_logo_path(project)



def _brand_manifest_for(project: dict) -> dict | None:
    """The project's brand manifest, or the live one when it carries none.

    An explicit ``_manifest`` of None means "no manifest" and is honoured;
    only a project with no ``_manifest`` key at all falls back to the live
    brand manifest (mirrors the previous _resolve_logo_path behaviour).
    """
    if "_manifest" in project:
        manifest = project.get("_manifest")
        return manifest if isinstance(manifest, dict) else None
    try:
        manifest = load_brand_manifest()
    except Exception:
        return None
    return manifest if isinstance(manifest, dict) else None


def _logo_enabled(project: dict) -> bool:
    """True when the corner logo rides: explicit, or the manifest default.

    An explicit render_settings logo / overlay entry with ``enabled: True``
    or a supplied path opts in; a supplied ``logo_path`` also opts in.
    With no logo / overlay / logo_path entry and no waveform setting, the
    brand manifest's ``logos.primary`` supplies the logo implicitly. A
    waveform setting suppresses that implicit manifest logo (waveform-only
    renders stay logo-free) until an explicit logo is supplied. A logo
    dict without an explicit enabled: True (or a supplied path) is off.
    Legacy projects that explicitly supply a logo path keep working.
    """
    render_settings = project.get("render_settings") or {}
    if project.get("_no_logo"):
        return False
    saw_dict = False
    for key in ("logo", "overlay"):
        entry = render_settings.get(key)
        if isinstance(entry, dict):
            saw_dict = True
            if entry.get("enabled") is True or entry.get("path"):
                return True
            if entry.get("enabled") is False:
                return False
        elif isinstance(entry, str) and entry:
            return True
    if saw_dict:
        # A logo dict present but neither enabled nor carrying a path is off.
        return False
    if isinstance(render_settings.get("logo_path"), str) and render_settings.get("logo_path"):
        return True
    # Implicit default: with no logo / overlay / logo_path entry and no
    # waveform setting, the brand manifest's logos.primary supplies the
    # logo. A waveform setting suppresses this implicit logo; an explicit
    # logo entry (handled above) opts back in.
    if isinstance(render_settings.get("waveform"), dict):
        return False
    return _manifest_primary_logo(_brand_manifest_for(project)) is not None


def _project_text_rects(ctx: dict[str, Any]) -> list[dict]:
    """Text-overlay rectangles for the current preset, for logo clearance."""
    from visual.overlay import text_rectangles_from_items

    project = ctx["project"]
    preset = ctx["preset"]
    items = (project.get("render_settings") or {}).get("text") or []
    rects = text_rectangles_from_items(items, preset.width, preset.height)
    # Dry-run hook headlines: a hook in the project metadata occupies the
    # top band even before _stage_text has generated its ASS script.
    hook = project.get("hook") or (project.get("metadata") or {}).get("hook")
    if isinstance(hook, str) and hook:
        rects.append({"x": 28, "y": round(preset.height * 0.125),
                      "width": preset.width - 56, "height": max(32, round(preset.height * 0.12))})
    return rects


def _stage_logo(ctx: dict[str, Any]) -> None:
    """Ride the brand logo as an -i input, never as movie= inside a filter.

    A1823: the logo geometry comes from the render_settings logo dict
    (position / opacity / safe_zone); without a resolved path there is simply
    no logo overlay (no crash, no dict-string -i path).
    """
    argv: list[str] = ctx["argv"]
    logo_path = ctx.get("logo_path")
    if not logo_path:
        return
    # -protocol_whitelist is an ffmpeg INPUT option that applies only to the
    # input that follows it, so every -i carries the pair (A1823).
    argv += ["-protocol_whitelist", "file", "-i", str(logo_path)]
    # The logo input sits after every media input, so its ffmpeg index is the
    # number of -i arguments seen so far minus this one.
    ctx["logo_index"] = argv.count("-i") - 1
    preset: Preset = ctx["preset"]
    render_settings = ctx["project"].get("render_settings") or {}
    logo = render_settings.get("logo")
    if isinstance(logo, dict):
        position = str(logo.get("position", "top-right"))
        opacity = float(logo.get("opacity", 1.0))
        safe_zone = logo.get("safe_zone", True)
    else:
        position = str(render_settings.get("logo_position", "top-right"))
        opacity = float(render_settings.get("logo_opacity", 1.0))
        safe_zone = True
    geometry = overlay_geometry(preset.width, preset.height, position, text_rects=_project_text_rects(ctx), safe_zone=bool(safe_zone))
    if safe_zone is False:
        # safe_zone off: the logo rides the frame corner, no safe margins.
        geometry = dict(geometry, x=0, y=0)
    ctx["logo_geometry"] = (geometry, opacity)


def _waveform_settings(ctx: dict[str, Any]) -> dict | None:
    """The saved waveform, or None: not set, or its track has no sound in this render."""
    settings = (ctx["project"].get("render_settings") or {}).get("waveform")
    if not isinstance(settings, dict):
        return None
    if settings.get("source", "mix") == "mix":
        return settings
    entries = (ctx.get("speech_audio") or []) + (ctx.get("music_audio") or [])
    return settings if any(_on_waveform_track(entry, settings) for entry in entries) else None


def _on_waveform_track(entry: dict, settings: dict) -> bool:
    """True when this audio entry stands on the track the waveform listens to (by its name or its kind)."""
    track = entry.get("track") or {}
    source = str(settings.get("source"))
    return source in (str(track.get("track_id") or track.get("id") or ""), str(track.get("kind") or "").lower())


def _tap(graph: list[str], labels: list[str], listen: list[bool]) -> tuple[list[str], list[str]]:
    """Split the labels to listen to. Returns (labels for the mix, labels for the waveform); the sound stays the same."""
    kept, tapped = [], []
    for label, wanted in zip(labels, listen):
        if wanted:
            name = label.strip("[]")
            graph.append(f"{label}asplit=2[{name}mix][{name}wave]")
            tapped.append(f"[{name}wave]")
            label = f"[{name}mix]"
        kept.append(label)
    return kept, tapped


def _ass_time_to_seconds(text: str) -> float | None:
    """Parse an ASS ``H:MM:SS.cc`` time to seconds (None when malformed)."""
    parts = str(text).strip().split(":")
    if len(parts) != 3:
        return None
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
    except ValueError:
        return None
    return hours * 3600.0 + minutes * 60.0 + seconds


def _format_ass_time(seconds: float) -> str:
    """Format seconds as an ASS ``H:MM:SS.cc`` time, clamped at zero."""
    total_centiseconds = int(round(max(0.0, float(seconds)) * 100.0))
    hours, remainder = divmod(total_centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centiseconds = divmod(remainder, 100)
    return "{}:{:02d}:{:02d}.{:02d}".format(hours, minutes, secs, centiseconds)


def _caption_shift_boundaries(ctx: dict[str, Any]) -> list[tuple[float, float]]:
    """(boundary time, cumulative xfade duration) per video xfade boundary.

    A2014: every xfade shortens the joined picture by its duration, so a
    caption at timeline time ``t`` must move earlier by the cumulative
    duration of every transition whose joined boundary (the right clip's
    timeline start) is at or before ``t``. Only transitions on a clip that
    actually joins a preceding video leg count - the first leg's transition
    joins nothing, and ``_transition_of`` already rejects cuts and
    non-positive durations. Gaps carry no transition dict.
    """
    boundaries: list[tuple[float, float]] = []
    cumulative = 0.0
    for position, entry in enumerate(ctx.get("video_inputs") or []):
        if position == 0:
            continue
        transition = _transition_of(entry)
        if transition is None:
            continue
        duration = float(transition.get("duration", 0.0) or 0.0)
        if duration <= 0:
            continue
        cumulative += duration
        clip = entry.get("clip") or {}
        boundary = float(entry.get("start", clip.get("tl_in", 0)) or 0)
        boundaries.append((boundary, cumulative))
    return boundaries


def _output_time(boundaries: list[tuple[float, float]], when: float) -> float:
    """Output time for a timeline time, minus every xfade already applied.

    *boundaries* is the ordered (boundary time, cumulative xfade duration)
    list from :func:`_caption_shift_boundaries`: each entry carries the
    total duration of every xfade whose right clip starts at or before the
    boundary, so the shift for *when* is the cumulative duration of the
    last boundary at or before *when*. Returns *when* unchanged when no
    boundary matches (including an empty list).
    """
    shift = 0.0
    for boundary, cumulative in boundaries:
        if boundary <= when:
            shift = cumulative
    return when - shift


def _shift_for_time(boundaries: list[tuple[float, float]], when: float) -> float:
    return when - _output_time(boundaries, when)


_DIALOGUE_RE = re.compile(r"^(Dialogue:\s*[^,]*,)\s*([^,]+),([^,]+)(,.*)$")


def _shift_ass_script(text: str, boundaries: list[tuple[float, float]]) -> str:
    """Shift every Dialogue start/end earlier by the xfade shift for its time."""
    shifted_lines: list[str] = []
    for line in text.splitlines():
        match = _DIALOGUE_RE.match(line)
        if match is None:
            shifted_lines.append(line)
            continue
        start = _ass_time_to_seconds(match.group(2))
        end = _ass_time_to_seconds(match.group(3))
        if start is None or end is None:
            shifted_lines.append(line)
            continue
        new_start = _output_time(boundaries, start)
        new_end = max(new_start, _output_time(boundaries, end))
        shifted_lines.append("{}{},{}{}".format(
            match.group(1), _format_ass_time(new_start),
            _format_ass_time(new_end), match.group(4),
        ))
    return "\n".join(shifted_lines) + ("\n" if text.endswith("\n") else "")


def _shifted_caption_path(ctx: dict[str, Any], caption_path: str) -> str:
    """A shifted copy of the caption file, or the original path unchanged.

    No xfade boundaries (or a script whose dialogues all precede the first
    boundary, or an unreadable/unwritable file) leaves the original path in
    place, so no-transition projects burn exactly as before.
    """
    boundaries = _caption_shift_boundaries(ctx)
    if not boundaries:
        return str(caption_path)
    try:
        source = Path(caption_path)
        text = source.read_text(encoding="utf-8")
    except OSError:
        return str(caption_path)
    shifted = _shift_ass_script(text, boundaries)
    if shifted == text:
        return str(caption_path)
    try:
        project = ctx.get("project") or {}
        work_dir = Path(project.get("work_dir") or engine_config.work_dir()) / "captions"
        work_dir.mkdir(parents=True, exist_ok=True)
        destination = work_dir / (source.stem + "-shifted.ass")
        destination.write_text(shifted, encoding="utf-8")
    except OSError:
        return str(caption_path)
    return str(destination)


def _caption_fontsdir(caption_path: str) -> str:
    """:fontsdir=..." for the folder the caption script names, or "": without it libass falls back to Arial."""
    try:
        text = Path(caption_path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""
    for line in text.splitlines():
        if line.startswith("; fontsdir:"):
            folder = Path(line.split(":", 1)[1].strip())
            return f":fontsdir={quote_filter_path(str(folder))}" if folder.is_dir() else ""
    return ""


def _stage_captions(ctx: dict[str, Any]) -> None:
    """Burn ASS captions with the ass filter and the caption path escaped."""
    project: dict = ctx["project"]
    render_settings = project.get("render_settings") or {}
    caption_path = render_settings.get("caption_path") or render_settings.get("ass_path")
    if caption_path:
        ctx["caption_filter"] = (f"ass={quote_filter_path(str(_shifted_caption_path(ctx, str(caption_path))))}"
                                 + _caption_fontsdir(str(caption_path)))


def _stage_text(ctx: dict[str, Any]) -> None:
    """A1943: generate overlays.ass from lower_third / animated_text /
    timed_text items and collect progress_bar drawbox fragments for the
    filtergraph."""
    project: dict = ctx["project"]
    settings = (project.get("render_settings") or {}).get("text") or []
    ass_items: list = []
    progress_filters: list[str] = []
    preset: Preset = ctx["preset"]
    import visual.text as text_mod

    for item in settings:
        if not isinstance(item, dict):
            continue
        kind = item.get("kind")
        if kind in ("lower_third", "animated_text", "timed_text"):
            ass_items.append(item)
        elif kind == "progress_bar":
            progress_filters.append(text_mod.progress_bar(
                item.get("color"), item.get("height"), item.get("position", "bottom"),
                item.get("duration", 10.0), preset.width, preset.height))
    if ass_items:
        work_dir = project.get("work_dir") or engine_config.work_dir()
        text_dir = Path(work_dir) / "text"
        text_dir.mkdir(parents=True, exist_ok=True)
        path = text_dir / "overlays.ass"
        path.write_text(text_mod.build_ass_script(
            ass_items, width=preset.width, height=preset.height), encoding="utf-8")
        ctx["text_filter"] = "ass=" + quote_filter_path(str(path))
    if progress_filters:
        ctx["progress_filters"] = progress_filters


def _stage_png_overlays(ctx: dict[str, Any]) -> None:
    """C550: ride ``project["overlays"]`` still images as timed -i inputs.

    Only still images with alpha (.png / .webp) are composited by this stage;
    other entries are ignored. Each accepted overlay resolves through
    ``_clip_path`` - the same render asset mapping clips use - so a missing
    or unresolvable asset raises a ValueError naming the overlay_id and the
    asset_ref. Inputs are appended in list order (later entries composite
    on top) and recorded in ``ctx["png_overlays"]`` for the filtergraph.
    """
    project: dict = ctx["project"]
    assets: dict = ctx["assets"]
    argv: list[str] = ctx["argv"]
    # Bound every looped still to the latest overlay end (eof_action=repeat
    # holds the last frame past the bound). An unbounded -loop input makes
    # ffmpeg never reach EOF and the render hangs.
    duration = 1.0
    for _overlay in project.get("overlays") or []:
        if isinstance(_overlay, dict):
            try:
                duration = max(duration, float(_overlay.get("out") or 0))
            except (TypeError, ValueError):
                pass
    ctx["png_overlays"] = []
    for overlay in project.get("overlays") or []:
        if not isinstance(overlay, dict):
            continue
        overlay_id = overlay.get("overlay_id", "?")
        asset_ref = str(overlay.get("asset_ref") or "")
        entry = _asset_entry(overlay, assets)
        if entry is not None and entry.get("path"):
            path = Path(str(entry["path"]))
        elif entry is not None:
            raise ValueError(
                f"overlay '{overlay_id}' references asset_ref '{asset_ref}' which is "
                "not registered in the assets mapping; import the asset first"
            )
        else:
            # A registered entry is the only way a 64-hex asset id resolves;
            # never treat an unregistered id as a work_dir-relative path.
            if len(asset_ref) == 64 and all(
                    char in "0123456789abcdefABCDEF" for char in asset_ref):
                raise ValueError(
                    f"overlay '{overlay_id}' references asset_ref '{asset_ref}' which is "
                    "not registered in the assets mapping; import the asset first"
                )
            try:
                path = _clip_path(overlay, assets, project)
            except ValueError:
                # A clearly non-image reference (video/audio extension) is
                # ignored by this stage; anything else is a missing asset.
                if Path(asset_ref).suffix.lower() not in (".png", ".webp") and Path(asset_ref).suffix:
                    continue
                raise ValueError(
                    f"overlay '{overlay_id}' references asset_ref '{asset_ref}' which is "
                    "not registered in the assets mapping; import the asset first"
                ) from None
        if path.suffix.lower() not in (".png", ".webp"):
            continue
        if not path.is_file():
            raise ValueError(
                f"overlay '{overlay_id}' references asset_ref '{asset_ref}' whose "
                f"file '{path}' is missing; import the asset first"
            )
        argv.extend(["-loop", "1", "-framerate", f"{ctx['preset'].fps:g}",
                      "-t", f"{duration:.6f}", "-protocol_whitelist", "file", "-i", str(path)])
        transform = overlay.get("transform") if isinstance(overlay.get("transform"), dict) else {}
        ctx["png_overlays"].append({
            "index": argv.count("-i") - 1,
            "overlay_id": overlay_id,
            "asset_ref": asset_ref,
            "in": overlay.get("in", 0),
            "out": overlay.get("out", 0),
            "transform": transform,
        })


def _stage_loudnorm(ctx: dict[str, Any]) -> None:
    """The two-pass loudnorm filter is assembled in build_render_plan after
    pass 1 measures the mixed audio (ctx['measured'] carries the measurement)."""
    del ctx


def _stage_kenburns(ctx: dict[str, Any]) -> None:
    """A1934: build Ken Burns / 2.5D filters for picture clips when set."""
    project = ctx.get("project") or {}
    settings = (project.get("render_settings") or {}).get("ken_burns") or {}
    if not settings and not any((entry.get("clip") or {}).get("ken_burns") for entry in ctx.get("video_inputs") or []):
        return
    preset = ctx["preset"]
    import visual.kenburns as kenburns_mod

    for entry in ctx.get("video_inputs") or []:
        if entry.get("kind") != "clip":
            continue
        clip = entry.get("clip") or {}
        spec = clip.get("ken_burns")
        if not spec and isinstance(settings, dict):
            spec = settings.get(clip.get("asset_ref"))
        # A project saved with one zoom names its clip: it is for that clip only.
        if (not spec and isinstance(settings, dict) and "start_rect" in settings
                and settings.get("clip_id") in (None, "", clip.get("clip_id"))):
            spec = settings
        if not spec or "start_rect" not in spec or "end_rect" not in spec:
            continue
        kb_clip = dict(clip)
        kb_clip["still"] = _is_still_clip(clip, ctx.get("assets") or {})
        asset_entry = _asset_entry(clip, ctx.get("assets") or {})
        if asset_entry and isinstance(asset_entry.get("probe"), dict):
            kb_clip.setdefault("probe", asset_entry["probe"])
        if "width" not in kb_clip and asset_entry:
            probe = asset_entry.get("probe") or {}
            if probe.get("width"):
                kb_clip["width"] = probe["width"]
            if probe.get("height"):
                kb_clip["height"] = probe["height"]
        fragment = kenburns_mod.ken_burns(
            kb_clip, spec["start_rect"], spec["end_rect"],
            spec.get("ease", "linear"),
            output_size=(preset.width, preset.height), fps=preset.fps,
        )
        ctx.setdefault("kenburns_filters", {})[entry["index"]] = fragment
        if spec.get("parallax"):
            layers = kenburns_mod.parallax_2_5d(
                kb_clip, spec.get("depth_model"), spec.get("shift", 12)
            )
            ctx.setdefault("parallax_layers", {})[entry["index"]] = layers


def _stage_reframe(ctx: dict[str, Any]) -> None:
    """A1753: reframe slot - no-op unless render_settings.reframe is set."""
    project = ctx.get("project") or {}
    settings = (project.get("render_settings") or {}).get("reframe")
    if not settings:
        return
    import visual.reframe as reframe_mod

    ctx["reframe"] = reframe_mod.reframe(project, **settings)


def _stage_layout(ctx: dict[str, Any]) -> None:
    """A1941: pip / split-screen layout plan when render_settings.layout is set."""
    project = ctx.get("project") or {}
    settings = (project.get("render_settings") or {}).get("layout")
    if not settings:
        return
    preset: Preset = ctx["preset"]
    ordered = []
    for track in _timeline_tracks(project):
        for clip in track.get("clips", []) or []:
            ordered.append(
                {
                    "id": str(clip.get("id") or clip.get("asset_id") or ""),
                    "width": int(clip.get("width") or preset.width),
                    "height": int(clip.get("height") or preset.height),
                    "duration": float(
                        clip.get("duration")
                        or max(0.0, float(clip.get("out_point", 0) or 0) - float(clip.get("in_point", 0) or 0))
                    ),
                }
            )
    import visual.layout as layout_mod

    mode = str(settings.get("mode", "split"))
    if mode == "pip":
        ctx["layout_plan"] = layout_mod.pip(
            ordered[0],
            settings.get("position", "top-right"),
            float(settings.get("scale", 0.3)),
            int(settings.get("border", 0)),
            int(settings.get("radius", 0)),
            frame_width=preset.width,
            frame_height=preset.height,
        )
    elif mode == "split":
        ctx["layout_plan"] = layout_mod.split_screen(
            ordered,
            layout=str(settings.get("layout", "h2")),
            frame_width=preset.width,
            frame_height=preset.height,
            loop=bool(settings.get("loop", False)),
        )


def _stage_cleanup(ctx: dict[str, Any]) -> None:
    """A1939: stabilise, denoise and sharpen filters when render_settings.cleanup is set."""
    settings = ((ctx.get("project") or {}).get("render_settings") or {}).get("cleanup")
    if not settings:
        return
    import visual.cleanup as cleanup_mod

    filters = []
    if settings.get("stabilise"):
        stab = cleanup_mod.stabilise(
            settings["stabilise"] if isinstance(settings["stabilise"], dict) else {"width": 1920, "height": 1080},
            transforms_path=settings.get("transforms_path"),
        )
        filters.append(stab["pass2_filter"])
        ctx["cleanup_note"] = stab["note"]
    if settings.get("denoise"):
        filters.append(cleanup_mod.denoise(settings["denoise"]))
    if settings.get("sharpen"):
        filters.append(cleanup_mod.sharpen(settings["sharpen"]))
    ctx["cleanup"] = filters


def atempo_chain(speed: float) -> list[str]:
    links = []
    remaining = float(speed)
    while remaining > 2.0:
        links.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        links.append(0.5)
        remaining /= 0.5
    links.append(remaining)
    return [f"atempo={link}" for link in links]


def clip_filters(clip) -> list[str]:
    filters = []
    if clip.get("reverse"):
        filters.append("reverse")
    speed = float(clip.get("speed", 1.0) or 1.0)
    if speed != 1.0:
        filters.append(f"setpts=PTS/{speed:g}")
    freeze = clip.get("freeze")
    if isinstance(freeze, dict):
        duration = float(freeze.get("duration", 0.0) or 0.0)
        if duration > 0:
            filters.append(f"tpad=stop_mode=clone:stop_duration={duration:g}")
    return filters


def audio_filters(clip) -> list[str]:
    filters = []
    if clip.get("reverse"):
        filters.append("areverse")
    speed = float(clip.get("speed", 1.0) or 1.0)
    if speed != 1.0:
        filters.extend(atempo_chain(speed))
    freeze = clip.get("freeze")
    if isinstance(freeze, dict):
        duration = float(freeze.get("duration", 0.0) or 0.0)
        if duration > 0:
            filters.append(f"apad=pad_dur={duration:g}")
    return filters


def _clip_audio_length(clip) -> float:
    """A1968: the clip's own audio length in seconds.

    ``src_out - src_in`` wins; a non-positive value falls back to the
    timeline span ``tl_out - tl_in``. This is the clock the clip's fades
    are anchored to: a fade-out must start at ``length - fade_out_s`` on
    the clip's OWN timeline, not at the end of the concatenated stream.
    """
    clip_len = float(clip.get("src_out") or 0) - float(clip.get("src_in") or 0)
    if clip_len <= 0:
        clip_len = float(clip.get("tl_out") or 0) - float(clip.get("tl_in") or 0)
    return clip_len


def _entry_audio_chain(clip) -> list[str]:
    """A1968: one clip's audio filter list: own filters, keyframes, fades.

    Shared by the adelay legs (_delayed_labels) and the acrossfade legs so
    every boundary gets the same envelope treatment; the fades carry
    ``duration=clip_len`` so the fade-out is anchored at
    ``clip_len - fade_out_s`` on the clip's own clock.
    """
    clip = clip or {}
    filters = audio_filters(clip)
    envelope: list[str] = []
    if clip.get("volume_keyframes"):
        envelope.append(set_volume("env", clip["volume_keyframes"]))
    if clip.get("fade_in_s") or clip.get("fade_out_s"):
        fade_fragment = fade(
            "env",
            clip.get("fade_in_s"),
            clip.get("fade_out_s"),
            duration=_clip_audio_length(clip),
        )
        if fade_fragment:
            envelope.append(fade_fragment)
    return filters + envelope


def _picture_fade_chain(clip) -> list[str]:
    """A1968: video fade filters for a picture clip, before the join.

    A clip carrying ``fade_in_s`` / ``fade_out_s`` fades its picture from
    and to black over the same durations its sound fades: fade-in
    ``fade=t=in:st=0:d=<in_s>`` and fade-out
    ``fade=t=out:st=<clip_len - out_s>:d=<out_s>`` (start clamped at 0,
    clip_len from src_out - src_in, fallback tl_out - tl_in). A clip with
    no fade durations gets no filter and its label is unchanged.
    """
    clip = clip or {}
    clip_len = _clip_audio_length(clip)
    chain: list[str] = []
    in_s = float(clip.get("fade_in_s") or 0) or 0.0
    out_s = float(clip.get("fade_out_s") or 0) or 0.0
    if in_s > 0:
        chain.append(f"fade=t=in:st=0:d={in_s:g}")
    if out_s > 0:
        start = max(0.0, clip_len - out_s)
        chain.append(f"fade=t=out:st={start:g}:d={out_s:g}")
    return chain


# ---------------------------------------------------------------------------
# A1928: transitions - recorded transitions turn the plain concat join into an
# xfade chain (fade / fadeblack / slideleft+gblur / a custom expr), each video
# xfade paired with an acrossfade for the two clips' audio.
# ---------------------------------------------------------------------------

_XFADE_TRANSITION_NAMES = {"crossfade": "fade", "dip": "fadeblack"}
_CUSTOM_EXPR_ALLOWED = re.compile(r"^[A-Za-z0-9_.\-:/+* ]+$")


def _validate_transition(clip: dict) -> None:
    r"""A1928: validate a clip's recorded transition dict, if any.

    ``type`` must be one of cut, crossfade, dip, whip, custom; a non-cut
    transition needs a positive duration; a custom expr must be non-empty and
    contain only characters from [A-Za-z0-9_.\-:/+* ].
    """
    transition = clip.get("transition")
    if not isinstance(transition, dict):
        return
    kind = transition.get("type")
    if kind not in ("cut", "crossfade", "dip", "whip", "custom"):
        raise ValueError(
            "unknown transition type: {!r} (use one of cut, crossfade, dip, whip, custom)".format(kind)
        )
    duration = float(transition.get("duration", 0.0) or 0.0)
    if kind != "cut" and duration <= 0:
        raise ValueError("transition duration must be positive for type {!r}".format(kind))
    if kind == "custom":
        expr = str(transition.get("expr", "") or "")
        if not expr or not _CUSTOM_EXPR_ALLOWED.match(expr):
            raise ValueError(
                "custom transition expr must be non-empty and contain only "
                "[A-Za-z0-9_.\\-:/+* ]: {!r}".format(expr)
            )


def _transition_of(entry: dict) -> dict | None:
    """The validated transition dict for a video input entry, else None."""
    clip = entry.get("clip") or {}
    transition = clip.get("transition")
    if not isinstance(transition, dict):
        return None
    kind = transition.get("type")
    if kind in (None, "cut"):
        return None
    duration = float(transition.get("duration", 0.0) or 0.0)
    if duration <= 0:
        return None
    return transition


def _probe_of(clip: dict, assets: dict, key: str):
    """A probed asset value for *clip* (None when the asset is not probed)."""
    entry = _asset_entry(clip, assets)
    probe = entry.get("probe", {}) if isinstance(entry, dict) else {}
    value = probe.get(key) if isinstance(probe, dict) else None
    return value


def _leg_duration(entry: dict) -> float:
    """A1984: a leg's effective length after the clip filters.

    A gap leg keeps its timeline span. A clip leg is its timeline span
    divided by its speed (``setpts=PTS/<speed>``) plus any freeze
    extension (``tpad=stop_mode=clone:stop_duration=<d>``).
    """
    span = float(entry.get("end", 0) or 0) - float(entry.get("start", 0) or 0)
    if entry.get("kind") == "gap":
        return max(0.0, span)
    clip = entry.get("clip") or {}
    duration = span / float(clip.get("speed", 1.0) or 1.0)
    freeze = clip.get("freeze")
    if isinstance(freeze, dict):
        freeze_duration = float(freeze.get("duration", 0.0) or 0.0)
        if freeze_duration > 0:
            duration += freeze_duration
    return duration


def _leg_frame_count(entry: dict, fps) -> int:
    """A2021: frame count of a kenburns leg after trim/setpts at preset fps."""
    duration = _leg_duration(entry)
    return max(1, int(round(duration * float(fps))))


def _xfade_pair_fragments(fragments: list, left_label: str, right_label: str,
                          left_entry: dict, right_entry: dict, index: int,
                          ctx: dict[str, Any],
                          left_length: float | None = None) -> str:
    """Append the xfade fragments joining two picture legs.

    Both legs have already been normalised to the preset (fit, setsar=1,
    fps, format=yuv420p, setpts) by _assemble_filtergraph before the join, so
    no right-leg rescale is applied here. The xfade transition is fade
    (crossfade), fadeblack (dip), slideleft followed by gblur (whip), or the
    supplied custom expr string. Returns the output label.
    """
    preset = ctx["preset"]
    transition = _transition_of(right_entry) or {}
    kind = transition.get("type")
    duration = float(transition.get("duration", 0.0) or 0.0)
    left_span = max(0.0, float(left_entry.get("end", 0) or 0) - float(left_entry.get("start", 0) or 0))
    offset = max(0.0, (left_length if left_length is not None else left_span) - duration)
    if kind == "whip":
        transition_name = "slideleft"
    elif kind == "custom":
        transition_name = str(transition.get("expr", "") or "")
    else:
        transition_name = _XFADE_TRANSITION_NAMES.get(str(kind), "fade")
    out_label = "[xfade_out{}]".format(index)
    fragments.append(
        "{}settb=AVTB,fps={:g}[xfl{}]".format(left_label, preset.fps, index)
    )
    fragments.append(
        "{}settb=AVTB,fps={:g}[xfr{}]".format(right_label, preset.fps, index)
    )
    fragments.append(
        "[xfl{}][xfr{}]xfade=transition={}:duration={:g}:offset={:g}{}".format(
            index, index, transition_name, duration, offset, out_label,
        )
    )
    if kind == "whip":
        blurred = "[xfade_whip{}]".format(index)
        fragments.append("{}gblur=sigma=30{}".format(out_label, blurred))
        return blurred
    return out_label


def _acrossfade_fragments(pairs: list, boundaries: list[tuple[float, float]] | None = None) -> tuple[list, list, set]:
    """A1928: one acrossfade per video xfade boundary (audio pairing).

    *pairs* is a list of (left, right, duration); each side carries ``input_index`` and ``clip``. Boundaries that share a
    clip are chained: ((A x B) x C). A clip crossed on both sides used to be split and mixed in twice, louder than its
    neighbours and at full volume while it should still fade in.
    A1968: every leg is the clip's own audio chain (_entry_audio_chain: filters, volume keyframes, fades). It is padded or
    cut to the clip's length on the timeline, so a short sound track cannot pull the rest of the chain forward.
    Returns (fragments, labels, consumed_input_indices), one label per chain.
    """
    fragments: list = []
    consumed: set = set()

    def _leg(side: dict) -> str:
        clip, index = side.get("clip") or {}, int(side["input_index"])
        length = float(clip.get("tl_out") or 0) - float(clip.get("tl_in") or 0)
        if length <= 0:
            length = _clip_audio_length(clip)
        chain = ",".join(_entry_audio_chain(clip)).replace("[env]", "")
        label = f"[acleg{index}]"
        # async=1 fills holes in the sound track (a jump cut leaves them): acrossfade counts samples, so a hole pulled
        # the voice forward for the rest of the video.
        fragments.append(f"[{index}:a]aresample=async=1:first_pts=0,{chain + ',' if chain else ''}" +                         f"apad=whole_dur={length:g},atrim=end={length:g}{label}")
        consumed.add(index)
        return label

    labels: list = []
    position = 0
    while position < len(pairs):
        first = pairs[position][0]
        joined = _leg(first)
        delay_ms = max(0, int(round(_output_time(boundaries or [], float((first.get("clip") or {}).get("tl_in") or 0)) * 1000)))
        out_label = f"[across{len(labels)}]"
        while True:
            _left, right, duration = pairs[position]
            position += 1
            more = position < len(pairs) and int(pairs[position][0]["input_index"]) == int(right["input_index"])
            target = f"[acjoin{position}]" if more else out_label
            delay = f",adelay={delay_ms}|{delay_ms}" if delay_ms and not more else ""
            right_leg = _leg(right)
            fragments.append(f"{joined}{right_leg}acrossfade=d={duration:g}{delay}{target}")
            joined = target
            if not more:
                break
        labels.append(out_label)
    return fragments, labels, consumed


def _video_join_fragments(video_labels: list, video_inputs: list, ctx: dict[str, Any]) -> list:
    """Join the picture legs, using xfade at recorded transition boundaries.

    Without transitions the legs join with the plain concat filter (unchanged
    behaviour). A clip carrying a non-cut transition opens an xfade boundary:
    the concat runs on either side of the boundary are joined across it with an
    xfade (see _xfade_pair_fragments). The final label is always [vcat].
    """
    preset: Preset = ctx["preset"]
    if not video_labels:
        return [f"color=c=black:s={preset.width}x{preset.height}:r={preset.fps}[vcatsrc];[vcatsrc]null[vcat]"]
    boundaries = [
        position for position in range(1, len(video_inputs))
        if _transition_of(video_inputs[position]) is not None
    ]
    if not boundaries:
        if len(video_labels) > 1:
            return ["".join(video_labels) + "concat=n={}:v=1:a=0[vcat]".format(len(video_labels))]
        return ["{}setpts=PTS-STARTPTS[vcat]".format(video_labels[0])]
    # Split the legs at each transition boundary into concat groups, then chain
    # the groups across the boundaries with xfade.
    groups: list = []
    start = 0
    for position in boundaries:
        groups.append((start, position))
        start = position
    groups.append((start, len(video_labels)))
    fragments: list = []
    group_labels: list = []
    for index, (begin, end) in enumerate(groups):
        if end - begin > 1:
            fragments.append("".join(video_labels[begin:end]) + "concat=n={}:v=1:a=0[vcatg{}]".format(end - begin, index))
            group_labels.append("[vcatg{}]".format(index))
        else:
            group_labels.append(video_labels[begin])
    group_lengths = [
        sum(_leg_duration(video_inputs[position]) for position in range(begin, end))
        for begin, end in groups
    ]
    chain_label = group_labels[0]
    chain_length = group_lengths[0]
    for index in range(1, len(group_labels)):
        boundary = boundaries[index - 1]
        duration = float((_transition_of(video_inputs[boundary]) or {}).get("duration", 0.0) or 0.0)
        chain_label = _xfade_pair_fragments(
            fragments, chain_label, group_labels[index],
            video_inputs[boundary - 1], video_inputs[boundary], index - 1, ctx,
            left_length=chain_length,
        )
        chain_length = chain_length + group_lengths[index] - duration
    fragments.append("{}null[vcat]".format(chain_label))
    return fragments


def _stage_transitions(ctx: dict[str, Any]) -> None:
    """A1928: validate every transition recorded on a picture clip."""
    project: dict = ctx["project"]
    for track in _timeline_tracks(project):
        if str(track.get("kind", "")).lower() in _AUDIO_TRACK_KINDS:
            continue
        for clip in track.get("clips", []):
            _validate_transition(clip)


def _finished_timeline_duration(ctx: dict[str, Any]) -> float:
    """Finished (post-transition) timeline duration, as the video join produces.

    Sums the effective leg durations of every video leg and subtracts each
    xfade duration (an xfade overlaps the two legs by that amount); gaps and
    picture clips share the same leg rule, so audio padded/trimmed to this
    value covers exactly the rendered picture.
    """
    total = 0.0
    for position, entry in enumerate(ctx.get("video_inputs") or []):
        total += _leg_duration(entry)
        if position:
            transition = _transition_of(entry)
            if transition is not None:
                total -= max(0.0, float(transition.get("duration", 0.0) or 0.0))
    return max(0.0, total)


def _project_loudness_target(ctx: dict[str, Any]):
    """Saved project loudness target (LUFS), or None to use the default."""
    loudness = (ctx["project"].get("render_settings") or {}).get("loudness")
    if isinstance(loudness, dict):
        value = loudness.get("target_integrated_lufs")
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


def _audioout_tail(ctx: dict[str, Any]) -> str:
    """Stereo, full-timeline suffix appended after loudnorm/anull on [audioout] branches."""
    duration = _finished_timeline_duration(ctx)
    return f",apad=whole_dur={duration:g},atrim=end={duration:g},aformat=channel_layouts=stereo"


def _assemble_filtergraph(ctx: dict[str, Any]) -> str:
    """Assemble the final -filter_complex: fit, logo overlay, captions, duck, loudnorm.

    A1823: only picture clips feed the video concat; audio-only tracks
    (voice/music/WAV/MP3) contribute audio only. Overlapping picture clips are
    resolved deterministically: the later clip in time WINS the overlapped span
    (it is layered on top via overlay), and gaps between clips become black
    frames so the timeline positions are preserved.
    """
    preset: Preset = ctx["preset"]
    graph: list[str] = []
    video_inputs: list[dict] = ctx.get("video_inputs") or []

    # Video: normalise every picture leg to the preset BEFORE the join (fit,
    # then setsar=1, fps, format=yuv420p, setpts) so mixed-size clips reach
    # concat and xfade already identical in size, rate and pixel format. A
    # kenburns leg already emits preset-sized output, so it only needs the
    # normalisation suffix; a plain leg gets the fit fragment first. Every
    # emitted scale keeps force_original_aspect_ratio via _fit_filter.
    fit_mode = str((ctx["project"].get("render_settings") or {}).get("fit", "blur-pad"))
    normalise = f"setsar=1,fps={preset.fps:g},format=yuv420p,setpts=PTS-STARTPTS"
    video_labels: list[str] = []
    for position, entry in enumerate(video_inputs):
        fragment = ctx.get("kenburns_filters", {}).get(entry["index"])
        if fragment:
            # A2021: a kenburns leg must emit exactly its own frame count, numbered from 0 at the preset fps.
            # A still gives zoompan only its first picture (the -loop input repeats it). With d=1 a video gives one
            # picture per input picture, so it is brought to the preset rate first (a 24 fps source came out short).
            # normalise is the same ending as every other leg: the join needs equal shape, rate and format.
            if _is_still_clip(entry.get("clip") or {}, ctx.get("assets") or {}):
                first = "select='eq(n,0)',setpts=PTS-STARTPTS,"
            else:
                first = f"fps={preset.fps:g},"
            graph.append(
                f"[{entry['index']}:v]{first}{fragment},"
                f"trim=end_frame={_leg_frame_count(entry, preset.fps)},"
                f"setpts=N/({preset.fps:g}*TB),{normalise}[v{position}]"
            )
            video_labels.append(f"[v{position}]")
            continue
        fit = _fit_filter(fit_mode, preset.width, preset.height)
        if entry.get("kind") == "gap":
            # Gap inputs are already preset-sized lavfi color; fitting them is
            # a harmless no-op that keeps every leg on the same contract.
            graph.append(f"[{entry['index']}:v]{fit},{normalise}[v{position}]")
        else:
            filters = clip_filters(entry.get("clip") or {})
            # A1968: a clip's picture fades from/to black over the same
            # durations its sound fades, BEFORE the clip joins the concat/xfade.
            filters.extend(_picture_fade_chain(entry.get("clip") or {}))
            chain = (",".join(filters) + "," if filters else "") + fit
            graph.append(f"[{entry['index']}:v]{chain},{normalise}[v{position}]")
        video_labels.append(f"[v{position}]")
    ctx["fit_filter"] = _fit_filter(fit_mode, preset.width, preset.height)
    graph.extend(_video_join_fragments(video_labels, video_inputs, ctx))
    graph.append("[vcat]null[_fit]")

    chain_in = "_fit"
    shift_boundaries = _caption_shift_boundaries(ctx)
    waveform = _waveform_settings(ctx)
    if waveform is not None:
        # Below the logo, the captions and the lower thirds. Its times are timeline times: transitions shorten the video.
        shown = [None if waveform.get(key) is None else _output_time(shift_boundaries, float(waveform[key]))
                 for key in ("start", "end")]
        wave_filter, wave_overlay = build_waveform_filters(waveform, preset.width, preset.height, preset.fps, *shown)
        # aresample: showwaves takes 16 bit only, and without a converter of its own it would turn the whole mix into 16 bit.
        graph.append(f"[wavesrc]aresample=48000,{wave_filter}[wave]")
        graph.append(f"[{chain_in}][wave]{wave_overlay}[_wave]")
        chain_in = "_wave"
    logo_label = _logo_stream_label(ctx)
    if logo_label is not None:
        geometry, opacity = ctx["logo_geometry"]
        graph.append(
            f"{logo_label}scale={geometry['width']}:-1,"
            f"colorchannelmixer=aa={opacity:g}[logo]"
        )
        graph.append(f"[{chain_in}][logo]overlay=x={geometry['x']}:y={geometry['y']}[_logo]")
        chain_in = "_logo"

    if ctx.get("caption_filter"):
        graph.append(f"[{chain_in}]{ctx['caption_filter']}[_cap]")
        chain_in = "_cap"
    if ctx.get("text_filter"):
        graph.append(f"[{chain_in}]{ctx['text_filter']}[_text]")
        chain_in = "_text"
    if ctx.get("progress_filters"):
        graph.append(f"[{chain_in}]{','.join(ctx['progress_filters'])}[_progress]")
        chain_in = "_progress"
    for position, overlay in enumerate(ctx.get("png_overlays") or []):
        transform = overlay.get("transform") if isinstance(overlay.get("transform"), dict) else {}
        start = float(overlay.get("in", 0) or 0)
        end = float(overlay.get("out", 0) or 0)
        enable = f"enable='between(t,{start:g},{end:g})'"
        prefix = ""
        if transform.get("width") is not None:
            prefix = f"[{overlay['index']}:v]scale={transform['width']}:-1[ov{position}],"
        elif transform.get("scale") is not None:
            prefix = f"[{overlay['index']}:v]scale=iw*{transform['scale']}:ih*{transform['scale']}[ov{position}],"
        x = transform.get("x", 0)
        y = transform.get("y", 0)
        overlay_label = f"[ov{position}]" if prefix else f"[{overlay['index']}:v]"
        graph.append(
            prefix + f"[{chain_in}]{overlay_label}overlay=x={x}:y={y}:{enable}:eof_action=repeat[_ov{position}]"
        )
        chain_in = f"_ov{position}"
    # A logo with transparency leaves the picture as RGB here; h264_amf then makes a blue video of it.
    graph.append(f"[{chain_in}]format=yuv420p[_videoout]")

    # Audio: every speech entry and every music entry is delayed (adelay) to its
    # timeline position so audio stays in sync with the picture, then the speech
    # bus and the music bus are mixed. Ducking only happens when the project
    # carries render_settings.duck: the music bus is sidechain-compressed keyed
    # by the speech bus (the saved threshold/ratio/attack/release are used).
    # No music track -> no duck stage; music only -> music passes unducked.
    # A1928: every video xfade boundary is paired with an acrossfade for the
    # two clips' audio; the crossed audio replaces the two adelayed legs.
    boundary_audio_pairs: list = []
    for position in range(1, len(video_inputs)):
        left_entry = video_inputs[position - 1]
        right_entry = video_inputs[position]
        transition = _transition_of(right_entry)
        if transition is None:
            continue
        left_clip = left_entry.get("clip") or {}
        right_clip = right_entry.get("clip") or {}
        if (left_entry.get("kind") == "clip" and right_entry.get("kind") == "clip"
                and _clip_has_audio(left_clip, ctx["assets"])
                and _clip_has_audio(right_clip, ctx["assets"])):
            boundary_audio_pairs.append((
                {"input_index": left_entry["index"], "clip": left_clip, "track": left_entry.get("track")},
                {"input_index": right_entry["index"], "clip": right_clip, "track": right_entry.get("track")},
                float(transition.get("duration", 0.0) or 0.0),
            ))
    across_fragments: list = []
    across_labels: list = []
    consumed_audio_inputs: set = set()
    if boundary_audio_pairs:
        across_fragments, across_labels, consumed_audio_inputs = _acrossfade_fragments(boundary_audio_pairs, shift_boundaries)
        graph.extend(across_fragments)
    speech_entries = [
        entry for entry in (ctx.get("speech_audio") or [])
        if entry.get("index") not in consumed_audio_inputs
    ]
    speech_fragments, speech_labels = _delayed_labels(speech_entries, preset, "sp", shift_boundaries)
    music_fragments, music_labels = _delayed_labels(ctx.get("music_audio") or [], preset, "mu", shift_boundaries)
    graph.extend(speech_fragments)
    graph.extend(music_fragments)
    wave_labels: list = []
    if waveform is not None and waveform.get("source", "mix") != "mix":
        across_tracks: list = []  # one chain of crossed clips per across label, see _acrossfade_fragments
        for position, (left, right, _duration) in enumerate(boundary_audio_pairs):
            if position == 0 or boundary_audio_pairs[position - 1][1]["input_index"] != left["input_index"]:
                across_tracks.append([left])
            across_tracks[-1].append(right)
        speech_labels, tapped = _tap(graph, speech_labels, [_on_waveform_track(e, waveform) for e in speech_entries])
        across_labels, crossed = _tap(graph, across_labels, [any(_on_waveform_track(side, waveform) for side in chain)
                                                             for chain in across_tracks])
        music_labels, played = _tap(graph, music_labels, [_on_waveform_track(e, waveform) for e in ctx.get("music_audio") or []])
        wave_labels = tapped + crossed + played
    speech_labels = speech_labels + across_labels
    duck = (ctx["project"].get("render_settings") or {}).get("duck")
    if duck is not None and music_labels:
        # Speech bus keyed by nothing else: the music bus is compressed by it.
        if speech_labels:
            graph.append(_mix_labels(speech_labels, "[speechbus]"))
        else:
            graph.append("anullsrc=r=48000:cl=stereo:d=1[speechbus]")
        if len(music_labels) > 1:
            graph.append(_mix_labels(music_labels, "[musicbus]"))
            music_label = "[musicbus]"
        else:
            music_label = music_labels[0]
        graph.append(build_duck_filter("[speechbus]", music_label, **_duck_kwargs(duck)))
        graph.append(f"[ducked]aresample=48000,{loudnorm_filter(integrated_lufs=_project_loudness_target(ctx), measured=ctx.get('measured'))}{_audioout_tail(ctx)}[audioout]")
    else:
        # No duck stage: speech and music simply mix (music-only projects pass
        # the music through unducked).
        mix_labels = list(speech_labels) + list(music_labels)
        if mix_labels:
            graph.append(_mix_labels(mix_labels, "[amixout]"))
            if ctx.get("speech_all_silent") and not music_labels:
                graph.append(f"[amixout]aresample=48000,anull{_audioout_tail(ctx)}[audioout]")
            else:
                graph.append(f"[amixout]aresample=48000,{loudnorm_filter(integrated_lufs=_project_loudness_target(ctx), measured=ctx.get('measured'))}{_audioout_tail(ctx)}[audioout]")
        else:
            graph.append(f"anullsrc=r=48000:cl=stereo:d=1,aresample=48000,anull{_audioout_tail(ctx)}[audioout]")
    if wave_labels:
        graph.append(_mix_labels(wave_labels, "[wavesrc]"))
    elif waveform is not None:
        # The whole mix, exactly as it is heard: the last audio filter ends in [audioout], a copy goes to the waveform.
        graph[-1] = graph[-1].removesuffix("[audioout]") + "[mixout]"
        graph.append("[mixout]asplit=2[wavesrc][audioout]")
    ctx["graph"] = graph
    return ";".join(graph)


def _delayed_labels(entries: list[dict], preset: Preset, prefix: str = "a",
                    boundaries: list[tuple[float, float]] | None = None) -> tuple[list[str], list[str]]:
    """Return (fragments, labels) for one audio bus.

    Each entry becomes a ``[N:a]adelay=<ms>|<ms>[prefixN]`` fragment so the
    clip's audio starts at its timeline position; the labels feed the downstream
    amix / duck step.
    """
    del preset  # accepted for caller compatibility
    fragments: list[str] = []
    labels: list[str] = []
    for position, entry in enumerate(entries):
        at = float(entry.get("at", 0) or 0)
        # A2020: the cumulative xfade shift via the one shared _output_time
        # helper (empty boundaries -> unchanged, as at BASE).
        at_out = _output_time(boundaries or [], at)
        at_ms = max(0, int(round(at_out * 1000)))
        delay = "|".join([str(at_ms)] * 2)
        label = f"[{prefix}{position}]"
        clip = entry.get("clip") or {}
        own = audio_filters(clip)
        filters = _entry_audio_chain(clip)
        # A1932/A1968: envelope filters sit between the clip's own audio
        # filters and adelay, so the keyframe clock runs on the clip's audio
        # and the fade-out is anchored at clip_len - fade_out_s on the clip's
        # own clock; adelay only positions the result on the timeline.
        envelope = filters[len(own):]
        if own or envelope:
            chain = ",".join(filters)
            if envelope:
                # Re-label the envelope chain onto the bus label: the
                # envelope fragments carry their own [env] output, so
                # drop that and let adelay emit the bus label.
                chain = chain.replace("[env]", "")
            fragments.append(f"[{entry['index']}:a]{chain},adelay={delay}{label}")
        else:
            fragments.append(f"[{entry['index']}:a]adelay={delay}{label}")
        labels.append(label)
    return fragments, labels


def _mix_labels(labels: list[str], out_label: str) -> str:
    """An amix fragment mixing *labels* (already-bracketed filter outputs)."""
    if len(labels) > 1:
        # normalize=0: otherwise amix divides by the number of inputs still playing and the volume jumps when one ends.
        return "".join(labels) + f"amix=inputs={len(labels)}:dropout_transition=0:normalize=0{out_label}"
    return f"{labels[0]}anull{out_label}"


def _duck_kwargs(duck: Any) -> dict:
    """Map a saved render_settings.duck block onto build_duck_filter kwargs.

    A saved ``amount`` maps to ``ratio`` when no explicit ``ratio`` was saved;
    every value falls back to the DEFAULT_DUCK value when absent.
    """
    from audio.duck import DEFAULT_DUCK

    if not isinstance(duck, dict):
        # A bare numeric amount (legacy save) is treated as the ratio.
        return {"ratio": float(duck)} if isinstance(duck, (int, float)) and not isinstance(duck, bool) else dict(DEFAULT_DUCK)
    kwargs = {}
    for key in ("threshold_db", "ratio", "attack_ms", "release_ms"):
        value = duck.get(key)
        if value is not None:
            # Keep the saved value's type (an int ratio stays "ratio=6", not
            # "ratio=6.0") so the emitted filter matches the saved settings.
            kwargs[key] = value
    if "ratio" not in kwargs and duck.get("amount") is not None:
        kwargs["ratio"] = duck["amount"]
    for key, default in DEFAULT_DUCK.items():
        kwargs.setdefault(key, default)
    return kwargs


def _logo_stream_label(ctx: dict[str, Any]) -> str | None:
    """The [logo_index:v] label for the logo input, else None."""
    logo_index = ctx.get("logo_index")
    if logo_index is None:
        return None
    return f"[{logo_index}:v]"


def _manifest_watermark_block(manifest: dict | None) -> dict:
    """The brand manifest watermark block (``watermark`` or a logo overlay entry)."""
    if not isinstance(manifest, dict):
        return {}
    watermark = manifest.get("watermark")
    if isinstance(watermark, dict):
        return watermark
    logos = manifest.get("logos")
    if isinstance(logos, dict):
        for key in ("overlay", "brand", "logo"):
            value = logos.get(key)
            if isinstance(value, dict):
                return value
    return {}


def _manifest_primary_logo(manifest: dict | None) -> str | None:
    """A1782 rule: only ``logos.primary`` is honoured; no silent placeholder
    fallback. Returns the resolved path string or None (no logo overlay)."""
    if not isinstance(manifest, dict):
        return None
    logos = manifest.get("logos")
    if not isinstance(logos, dict):
        return None
    primary = logos.get("primary")
    if not primary:
        return None
    if isinstance(primary, str):
        # A bare path string is used as-is; a relative path is resolved against
        # the kit path when the manifest carries one.
        candidate = Path(primary)
        if candidate.is_absolute() or (len(primary) > 1 and primary[1] == ":"):
            return str(candidate)
        kit_path = manifest.get("kit_path")
        if kit_path:
            return str(Path(str(kit_path)) / primary)
        return primary
    if isinstance(primary, dict):
        path = primary.get("path")
        if path:
            candidate = Path(str(path))
            if candidate.is_absolute() or (len(str(path)) > 1 and str(path)[1] == ":"):
                return str(candidate)
            kit_path = manifest.get("kit_path")
            if kit_path:
                return str(Path(str(kit_path)) / str(path))
            return str(path)
    return None


def _resolve_logo_path(project: dict) -> str | None:
    """A1823: resolve the brand logo from the render_settings logo dict.

    ``render_settings["logo"]`` is read as a dict: an explicit ``enabled``
    (or a legacy supplied ``path``) opts in, and with no logo / waveform
    setting the brand manifest's ``logos.primary`` supplies the logo by
    default (a waveform setting suppresses that implicit default). An
    explicit ``path`` is returned as-is, even when enabled; only when no
    explicit path exists does an enabled logo fall back to the canonical
    brand manifest ``logos.primary`` (or ``logos.watermark``). A dict is
    never stringified into an -i path.
    """
    render_settings = project.get("render_settings") or {}
    if not _logo_enabled(project):
        return None
    # An explicit path always wins, even when the logo is also enabled:
    # enabled only selects the manifest fallback when no path was supplied.
    for key in ("logo", "overlay"):
        entry = render_settings.get(key)
        if isinstance(entry, dict) and entry.get("path"):
            return str(entry["path"])
        if isinstance(entry, str) and entry:
            return entry
    if isinstance(render_settings.get("logo_path"), str) and render_settings.get("logo_path"):
        return render_settings["logo_path"]
    explicit_enable = any(
        isinstance(render_settings.get(key), dict) and render_settings[key].get("enabled") is True
        for key in ("logo", "overlay")
    )
    if not explicit_enable:
        # Legacy settings that explicitly supply a logo path: preserve the
        # stored path exactly as saved (no manifest indirection).
        for key in ("logo", "overlay"):
            entry = render_settings.get(key)
            if isinstance(entry, dict) and entry.get("path"):
                return str(entry["path"])
            if isinstance(entry, str) and entry:
                return entry
        if isinstance(render_settings.get("logo_path"), str) and render_settings.get("logo_path"):
            return render_settings["logo_path"]
        # Implicit manifest default (no logo / overlay / logo_path entry,
        # no waveform setting): _logo_enabled gated this on a resolvable
        # _manifest['logos']['primary']. Only that primary, not watermark,
        # supplies the implicit logo.
        if not isinstance(render_settings.get("waveform"), dict):
            primary = _manifest_primary_logo(_brand_manifest_for(project))
            if primary:
                return primary
        return None
    # Explicit enable with no explicit path: the canonical brand manifest
    # logos.primary (or watermark) supplies the logo. Waveform suppression
    # applies only to the implicit default above; an explicit enable opts
    # back in (see _logo_enabled), and an explicit path already won above.
    manifest = _brand_manifest_for(project)
    primary = _manifest_primary_logo(manifest)
    if primary:
        return primary
    logos = manifest.get("logos") if isinstance(manifest, dict) else None
    if isinstance(logos, dict) and logos.get("watermark"):
        try:
            from visual.overlay import resolve_logo_path as _resolve_canonical

            return _resolve_canonical(manifest, "logos.watermark")
        except Exception:
            pass
    block = _manifest_watermark_block(manifest)
    if block.get("path"):
        return str(block["path"])
    return None


def build_render_plan(project: dict, preset: Preset, assets: Any, config: dict | None = None) -> list[str]:
    """Return the ffmpeg argv list for *project* (never a shell string)."""
    resolved_assets = _resolve_assets(assets)
    _verify_assets(resolved_assets)
    if not _video_clip_count(project):
        raise ValueError("project has no clips to render")

    ctx: dict[str, Any] = {
        "project": project,
        "preset": preset,
        "assets": resolved_assets,
        "config": config if config is not None else engine_config.encoder(),
        "argv": ["ffmpeg", "-y"],
        "graph": [],
        "transitions": [],
        "logo_path": None,
        "logo_index": None,
        "measured": None,
        "video_codec": None,
        "output_path": None,
        "audio_labels": [],
        "png_overlays": [],
    }
    for stage in STAGES:
        stage["apply"](ctx)
    ctx["argv"].extend(["-filter_complex", _assemble_filtergraph(ctx)])
    # -c:v: a stage may set ctx["video_codec"]; otherwise the [encoder] table
    # resolves it (prefer wins, else GPU vendor detection), else the preset.
    codec = ctx.get("video_codec")
    if not codec:
        try:
            codec = resolve_encoder(ctx["config"] if isinstance(ctx.get("config"), dict) else None)["codec"]
        except Exception:
            codec = None
    video_codec = str(codec or preset.video_codec)
    # The preset is the authority for a CPU (non-GPU) preset: a libx264 preset
    # (e.g. preview) keeps libx264 even when [encoder] prefer says otherwise.
    if not str(preset.video_codec).endswith(("_nvenc", "_amf", "_qsv", "_videotoolbox")):
        video_codec = str(preset.video_codec)
    output = str(ctx["output_path"]) if ctx.get("output_path") is not None else "output"
    ctx["argv"].extend([
        "-map", "[_videoout]", "-map", "[audioout]",
        "-r", str(preset.fps), "-c:v", video_codec, "-c:a", preset.audio_codec,
        # A1823: the final audio is forced to 48000 Hz (the graph also carries
        # aresample=48000 before the output, so both layers agree).
        "-ar", "48000",
        "-progress", "pipe:1", "-nostats",
        "-f", preset.container, output,
    ])
    return ctx["argv"]


def _video_clip_count(project: dict) -> int:
    """Count the clips on the picture (non-audio) tracks."""
    return sum(
        len(track.get("clips", []))
        for track in _timeline_tracks(project)
        if track.get("kind") not in _AUDIO_TRACK_KINDS
    )


def _output_path_for(project: dict, preset: Preset) -> Path:
    """Render output path for *project* (unique per render, preset container)."""
    work_dir = Path(str(project.get("work_dir") or engine_config.work_dir()))
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(project.get("name", "render"))).strip("._") or "render"
    return work_dir / "renders" / f"{name}-{uuid4().hex}.{preset.container}"


def measure_loudness_pass(argv: list[str], media_path, runner=None) -> dict:
    """Pass 1 of the two-pass loudness: measure the mixed audio.

    Returns the loudnorm input_* measurement dict, or {} when the measurement
    is unavailable (the plan then keeps the one-pass loudnorm filter).
    """
    del argv  # the measurement runs on the mixed-media WAV, not the final mux
    try:
        measured = measure_loudness(media_path, runner=runner)
    except Exception:
        return {}
    if not isinstance(measured, dict) or not measured:
        return {}
    for key, value in measured.items():
        if isinstance(value, (int, float)) and not math.isfinite(value):
            return {}
    # -inf / NaN stored as strings or infinities must never reach a filter.
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        if key in measured:
            try:
                if not math.isfinite(float(measured[key])):
                    return {}
            except (TypeError, ValueError):
                return {}
    return measured


def substitute_loudnorm(argv: list[str], measured: dict, integrated_lufs: float = None) -> list[str]:
    """Pass 2: replace the one-pass loudnorm filter with the measured one.

    *integrated_lufs* carries the project-saved target through both passes;
    when the argv's one-pass filter was built with a different target, the
    generic default is not found, so scan for any loudnorm=I=... filter and
    rebuild it with the target and the measurement.
    """
    if not measured:
        return list(argv)
    one_pass = loudnorm_filter(integrated_lufs=integrated_lufs)
    two_pass = loudnorm_filter(integrated_lufs=integrated_lufs, measured=measured)
    if one_pass == two_pass:
        return list(argv)
    updated = list(argv)
    pattern = re.compile(r"loudnorm=I=[^:;,]+(?::TP=[^:;,]+:LRA=[^:;,]+)?")
    for index, value in enumerate(updated):
        if one_pass in value:
            updated[index] = value.replace(one_pass, two_pass)
        elif "loudnorm=I=" in value:
            updated[index] = pattern.sub(two_pass, value, count=1)
    return updated


# The default stage registry, in order: inputs -> transitions -> logo ->
# captions -> loudnorm. Later features register more stages into STAGES.
register_stage({"name": "inputs", "apply": _stage_inputs})
register_stage({"name": "layout", "apply": _stage_layout})
register_stage({"name": "transitions", "apply": _stage_transitions})
register_stage({"name": "logo", "apply": _stage_logo})
register_stage({"name": "captions", "apply": _stage_captions})
register_stage({"name": "text", "apply": _stage_text})
register_stage({"name": "png_overlays", "apply": _stage_png_overlays})
register_stage({"name": "loudnorm", "apply": _stage_loudnorm})
register_stage({"name": "reframe", "apply": _stage_reframe})
register_stage({"name": "cleanup", "apply": _stage_cleanup})
register_stage({"name": "kenburns", "apply": _stage_kenburns})
