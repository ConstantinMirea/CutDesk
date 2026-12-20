"""A1781: P1-10 compose layer - turn a project into a hermetic ffmpeg argv.

``build_render_plan(project, preset, assets, config)`` returns a list of argv
arguments (never a shell string): every video-track clip becomes a trimmed
input segment (per-clip -ss/-t) joined with the concat filter in track order,
clips without an audio stream get anullsrc audio, audio-track clips are ducked
and amix-ed, the fit mode (crop / pad / blur-pad) never stretches the picture,
the logo rides as an ``-i`` input referenced by its stream label (never as
movie= inside a filter), ASS captions are burned with the escaped ``ass``
filter and loudness is normalised with the CutDesk loudnorm filter.
``resolve_encoder`` auto-detects the GPU vendor (AMD -> h264_amf,
Nvidia -> h264_nvenc, otherwise libx264) while honouring ``[encoder] prefer``
and ``allow_cpu_fallback``.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from presets.platforms import Preset

from audio.duck import build_duck_filter
from audio.loudness import loudnorm_filter, measure_loudness
from engine import config as engine_config
from visual.overlay import load_brand_manifest, overlay_geometry

FIT_MODES = ("crop", "pad", "blur-pad")
_VENDOR_ENCODERS = {"amd": "h264_amf", "nvidia": "h264_nvenc"}
_AUDIO_TRACK_KINDS = ("audio", "voice", "music")


def escape_filter_path(path: str) -> str:
    """Escape a Windows path for use inside an FFmpeg filter string.

    Backslashes are doubled, single quotes become a backslash-quote and every
    remaining metacharacter (colon, comma, semicolon, bracket, percent, space)
    is backslash-escaped, so UNC paths, spaces, quotes and colons survive.
    """
    text = str(path).replace("\\", "\\\\").replace("'", "\\'")
    escaped: list[str] = []
    for char in text:
        if char in ":;[]=%',\" \t":
            escaped.append("\\" + char)
        else:
            escaped.append(char)
    return "".join(escaped)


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
    duration = float(probe.get("duration", 0) or 0)
    if duration and src_out > duration:
        # A src_out past the end of the file is clamped to the asset duration.
        src_out = duration
    return src_in, max(src_in, src_out)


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
        return f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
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
    is_gpu = codec.startswith("h264_")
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


def _is_audio_track(track: dict) -> bool:
    return track.get("kind") in _AUDIO_TRACK_KINDS or str(track.get("id", "")) in ("voice", "music", "audio")


def _is_picture_track(track: dict) -> bool:
    return not _is_audio_track(track)


def _clip_has_video(clip: dict, assets: dict) -> bool:
    """False for audio-only clips (WAV/MP3 assets or probed no-video assets)."""
    entry = _asset_entry(clip, assets)
    if entry is not None and entry.get("path"):
        if Path(str(entry["path"])).suffix.lower() in {".wav", ".mp3", ".m4a", ".ogg", ".oga", ".flac", ".aac", ".opus", ".aif", ".aiff"}:
            return False
    if entry is not None:
        probe = entry.get("probe", {}) if isinstance(entry, dict) else {}
        if isinstance(probe, dict):
            if "has_video" in probe:
                return bool(probe.get("has_video"))
            if "video_codec" in probe:
                return probe.get("video_codec") is not None
            if "video_streams" in probe:
                try:
                    return int(probe.get("video_streams") or 0) > 0
                except (TypeError, ValueError):
                    return False
    ref = str(clip.get("asset_ref") or clip.get("asset_id") or clip.get("path") or "")
    if Path(ref).suffix.lower() in {".wav", ".mp3", ".m4a", ".ogg", ".oga", ".flac", ".aac", ".opus", ".aif", ".aiff"}:
        return False
    if "has_video" in clip:
        return bool(clip.get("has_video"))
    return True


def _clip_timeline_start(clip: dict) -> float:
    try:
        return float(clip.get("tl_in", clip.get("at", 0)) or 0)
    except (TypeError, ValueError):
        return 0.0


def _picture_segments(project: dict, assets: dict) -> list[dict]:
    """Picture clips sorted by tl_in, truncated where a later clip overlaps.

    Overlap rule (deterministic, later clip wins): clips are sorted by
    ``tl_in`` (stable for equal starts, in original track/clip order); when a
    strictly later clip starts before the previous clip ends, the previous
    clip's effective timeline span is shortened to the later clip's start, so
    the later clip wins the overlapped span. Clips starting at the same
    instant keep their stable order and are both kept.
    """
    collected = []
    for track_index, track in enumerate(_timeline_tracks(project)):
        if not _is_picture_track(track):
            continue
        for clip_index, clip in enumerate(track.get("clips", [])):
            if not isinstance(clip, dict) or not _clip_has_video(clip, assets):
                continue
            src_in, src_out = _clip_src_range(clip, assets)
            duration = src_out - src_in
            if duration <= 0:
                continue
            collected.append({
                "clip": clip, "track": track, "start": _clip_timeline_start(clip),
                "duration": duration, "src_in": src_in, "src_out": src_out,
                "_order": (track_index, clip_index),
            })
    collected.sort(key=lambda item: (item["start"], item["_order"]))
    for segment, following in zip(collected, collected[1:]):
        if segment["start"] < following["start"] < segment["start"] + segment["duration"]:
            segment["duration"] = following["start"] - segment["start"]
            segment["src_out"] = segment["src_in"] + segment["duration"]
    for segment in collected:
        segment.pop("_order", None)
    return collected


def _audio_only_clips(project: dict, assets: dict) -> list[dict]:
    """Clips on audio-only tracks, in track order then tl_in within a track."""
    collected = []
    for track in _timeline_tracks(project):
        if not _is_audio_track(track):
            continue
        clips = [clip for clip in track.get("clips", []) if isinstance(clip, dict)]
        clips.sort(key=_clip_timeline_start)
        for clip in clips:
            collected.append({"clip": clip, "track": track})
    return collected


def _duck_kwargs(render_settings: dict) -> dict | None:
    """Saved duck parameters for build_duck_filter, or None when ducking is absent.

    A saved ``amount`` maps to ``ratio`` when ``ratio`` is absent.
    """
    duck = render_settings.get("duck") if isinstance(render_settings, dict) else None
    if not duck:
        return None
    if isinstance(duck, dict):
        kwargs: dict[str, float] = {}
        for key in ("threshold_db", "ratio", "attack_ms", "release_ms"):
            if duck.get(key) is not None:
                try:
                    kwargs[key] = float(duck[key])
                except (TypeError, ValueError):
                    pass
        if "ratio" not in kwargs and duck.get("amount") is not None:
            try:
                kwargs["ratio"] = float(duck["amount"])
            except (TypeError, ValueError):
                pass
        return kwargs
    return {}


def _logo_settings(project: dict) -> dict:
    """Normalise render_settings['logo'] (a dict) plus legacy flat keys."""
    render_settings = project.get("render_settings") or {}
    if not isinstance(render_settings, dict):
        render_settings = {}
    settings: dict = {}
    logo = render_settings.get("logo")
    if isinstance(logo, dict):
        settings.update(logo)
    elif isinstance(logo, str) and logo:
        settings["path"] = logo
    if render_settings.get("logo_path"):
        settings.setdefault("path", render_settings["logo_path"])
    for legacy, key in (("logo_position", "position"), ("logo_opacity", "opacity"), ("logo_safe_zone", "safe_zone")):
        if key not in settings and render_settings.get(legacy) is not None:
            settings[key] = render_settings[legacy]
    return settings


def _manifest_logo_path(manifest: dict | None) -> str | None:
    """Only ``logos.primary`` (or a watermark block) may supply a logo path."""
    if not isinstance(manifest, dict):
        return None
    logos = manifest.get("logos")
    if isinstance(logos, dict):
        primary = logos.get("primary")
        if isinstance(primary, str) and primary:
            if manifest.get("kit_path") and not Path(primary).is_absolute():
                return str(Path(str(manifest["kit_path"])) / primary)
            return primary
        if isinstance(primary, dict):
            path = primary.get("path") or primary.get("file")
            if path:
                if manifest.get("kit_path") and not Path(str(path)).is_absolute():
                    return str(Path(str(manifest["kit_path"])) / str(path))
                return str(path)
    block = _manifest_watermark_block(manifest)
    if block.get("path"):
        return str(block["path"])
    return None


def _stage_inputs(ctx: dict[str, Any]) -> None:
    """Picture inputs in tl_in order with black gaps; audio-only inputs after.

    Only picture clips feed the video concat (see _picture_segments, which
    documents the later-clip-wins overlap rule). Gaps become black lavfi
    inputs; every clip keeps its own trimmed -ss/-t input and its audio is
    recorded with its timeline start so the filtergraph can delay it.
    """
    project: dict = ctx["project"]
    preset: Preset = ctx["preset"]
    assets: dict = ctx["assets"]
    argv: list[str] = ctx["argv"]
    audio_labels: list[str] = []
    segments: list[dict] = []
    audio_sources: list[dict] = []
    cursor = 0.0
    for segment in _picture_segments(project, assets):
        if segment["start"] > cursor + 1e-9:
            gap = segment["start"] - cursor
            argv.extend(["-f", "lavfi", "-protocol_whitelist", "file", "-i",
                         f"color=c=black:s={preset.width}x{preset.height}:d={gap:.6f}:r={preset.fps}"])
            segments.append({"kind": "gap", "input_index": argv.count("-i") - 1,
                             "start": cursor, "duration": gap, "audio_label": None})
        clip = segment["clip"]
        source = _clip_path(clip, assets, project)
        input_index = argv.count("-i")
        argv.extend(["-ss", f"{segment['src_in']:.6f}", "-t", f"{max(0.0, segment['duration']):.6f}",
                     "-protocol_whitelist", "file", "-i", str(source)])
        if _clip_has_audio(clip, assets):
            audio_label = f"[{input_index}:a]"
        else:
            # A clip with no audio stream gets anullsrc audio.
            argv.extend(["-f", "lavfi", "-protocol_whitelist", "file", "-i",
                         f"anullsrc=r=48000:cl=stereo:d={max(0.0, segment['duration']):.6f}"])
            audio_label = f"[{argv.count('-i') - 1}:a]"
        audio_labels.append(audio_label)
        audio_sources.append({"label": audio_label, "start": segment["start"], "bus": "picture"})
        segments.append({"kind": "clip", "input_index": input_index, "start": segment["start"],
                         "duration": segment["duration"], "audio_label": audio_label})
        cursor = max(cursor, segment["start"] + segment["duration"])
    # Audio-only tracks/clips never enter the video concat; audio only.
    for item in _audio_only_clips(project, assets):
        clip, track = item["clip"], item["track"]
        if not _clip_has_audio(clip, assets):
            continue
        source = _clip_path(clip, assets, project)
        src_in, src_out = _clip_src_range(clip, assets)
        input_index = argv.count("-i")
        argv.extend(["-ss", f"{src_in:.6f}", "-t", f"{max(0.0, src_out - src_in):.6f}",
                     "-protocol_whitelist", "file", "-i", str(source)])
        audio_label = f"[{input_index}:a]"
        audio_labels.append(audio_label)
        track_id = str(track.get("id") or "")
        track_kind = str(track.get("kind") or "")
        bus = "music" if track_id == "music" or track_kind == "music" else "voice" if track_id == "voice" or track_kind == "voice" else "audio"
        audio_sources.append({"label": audio_label, "start": _clip_timeline_start(clip), "bus": bus})
    argv.extend(["-async", "1"])
    ctx["audio_labels"] = audio_labels
    ctx["segments"] = segments
    ctx["audio_sources"] = audio_sources
    if ctx.get("logo_path") is None and not project.get("_no_logo"):
        ctx["logo_path"] = _resolve_logo_path(project)


def _stage_logo(ctx: dict[str, Any]) -> None:
    """Ride the brand logo as an -i input, never as movie= inside a filter."""
    argv: list[str] = ctx["argv"]
    logo_path = ctx.get("logo_path")
    if not logo_path:
        return
    argv += ["-protocol_whitelist", "file", "-i", logo_path]
    # The logo input sits after every media input, so its ffmpeg index is the
    # number of -i arguments seen so far minus this one.
    ctx["logo_index"] = argv.count("-i") - 1


def _stage_captions(ctx: dict[str, Any]) -> None:
    """Burn ASS captions with the ass filter and the caption path escaped."""
    project: dict = ctx["project"]
    render_settings = project.get("render_settings") or {}
    caption_path = render_settings.get("caption_path") or render_settings.get("ass_path")
    if caption_path:
        ctx["caption_filter"] = f"ass={escape_filter_path(str(caption_path))}"


def _stage_loudnorm(ctx: dict[str, Any]) -> None:
    """The two-pass loudnorm filter is assembled in build_render_plan after
    pass 1 measures the mixed audio (ctx['measured'] carries the measurement)."""
    del ctx


def _assemble_filtergraph(ctx: dict[str, Any]) -> str:
    """Assemble the final -filter_complex: fit, logo overlay, captions, duck, loudnorm."""
    preset: Preset = ctx["preset"]
    graph: list[str] = []

    segments = ctx.get("segments") or []
    if segments:
        video_labels = [f"[{segment['input_index']}:v]" for segment in segments]
    else:
        # Fallback for direct _assemble_filtergraph callers without inputs stage.
        video_labels = []
        index = 0
        for track in _timeline_tracks(ctx["project"]):
            if not _is_picture_track(track):
                continue
            for _clip in track.get("clips", []):
                if _clip_has_video(_clip, ctx["assets"]):
                    video_labels.append(f"[{index}:v]")
                index += 1
    if len(video_labels) > 1:
        graph.append("".join(video_labels) + f"concat=n={len(video_labels)}:v=1:a=0[vcat]")
    elif video_labels:
        graph.append(f"{video_labels[0]}setpts=PTS-STARTPTS[vcat]")
    else:
        graph.append("[0:v]setpts=PTS-STARTPTS[vcat]")

    # Fit the joined video to the preset (never a bare stretch when the source
    # aspect differs: every emitted scale carries force_original_aspect_ratio).
    source_size = _first_probed_size(ctx["assets"])
    source_width, source_height = source_size if source_size else (0, 0)
    fit = _fit_filter(
        str((ctx["project"].get("render_settings") or {}).get("fit", "blur-pad")),
        preset.width, preset.height, source_width, source_height,
    )
    ctx["fit_filter"] = fit
    graph.append(f"[vcat]{fit}[_fit]")

    chain_in = "_fit"
    logo_label = _logo_stream_label(ctx)
    if logo_label is not None:
        logo_settings = _logo_settings(ctx["project"])
        try:
            position = str(logo_settings.get("position", "top-right"))
        except Exception:
            position = "top-right"
        try:
            opacity = float(logo_settings.get("opacity", 1.0))
        except (TypeError, ValueError):
            opacity = 1.0
        opacity = min(max(opacity, 0.0), 1.0)
        safe_zone = logo_settings.get("safe_zone", True)
        if isinstance(safe_zone, str):
            safe_zone = safe_zone.strip().lower() not in ("false", "0", "no")
        safe_zone = bool(safe_zone)
        try:
            geometry = overlay_geometry(preset.width, preset.height, position)
        except ValueError:
            geometry = overlay_geometry(preset.width, preset.height, "top-right")
        if not safe_zone:
            # No safe zone: flush the logo to the frame edge.
            if position == "top-left":
                geometry = {"width": geometry["width"], "x": 0, "y": 0}
            elif position == "top-right":
                geometry = {"width": geometry["width"], "x": preset.width - geometry["width"], "y": 0}
            elif position == "bottom-left":
                geometry = {"width": geometry["width"], "x": 0, "y": preset.height - geometry["width"]}
            elif position == "bottom-right":
                geometry = {"width": geometry["width"], "x": preset.width - geometry["width"], "y": preset.height - geometry["width"]}
        graph.append(
            f"{logo_label}scale={geometry['width']}:-1,"
            f"colorchannelmixer=aa={opacity:g}[logo]"
        )
        graph.append(f"[{chain_in}][logo]overlay=x={geometry['x']}:y={geometry['y']}[_logo]")
        chain_in = "_logo"

    if ctx.get("caption_filter"):
        graph.append(f"[{chain_in}]{ctx['caption_filter']}[_cap]")
        chain_in = "_cap"
    graph.append(f"[{chain_in}]null[_videoout]")

    # Audio buses: speech = picture-clip audio + voice track, music = music
    # track. When a voice track exists it replaces video clip audio for
    # speech (speech appears once, never doubled with clip audio). Each
    # source is delayed to its timeline position, then buses are mixed.
    def _delayed(source, out_label):
        start = float(source.get("start", 0) or 0)
        if start > 1e-9:
            graph.append(f"{source['label']}adelay={int(round(start * 1000))}:all=1,aresample=48000[{out_label}]")
        else:
            graph.append(f"{source['label']}aresample=48000[{out_label}]")
        return out_label

    def _bus(sources, name):
        delayed = [_delayed(source, f"[{name}_{i}]") for i, source in enumerate(sources)]
        if len(delayed) == 1:
            return delayed[0].strip("[]")
        graph.append("".join(delayed) + f"amix=inputs={len(delayed)}:normalize=0[{name}]")
        return name

    sources = ctx.get("audio_sources") or []
    if not sources and ctx.get("audio_labels"):
        sources = [{"label": label, "start": 0.0, "bus": "picture"} for label in ctx["audio_labels"]]
    voice_sources = [source for source in sources if source.get("bus") == "voice"]
    if voice_sources:
        speech_sources = voice_sources
    else:
        speech_sources = [source for source in sources if source.get("bus") in ("picture", "audio")]
    music_sources = [source for source in sources if source.get("bus") == "music"]
    speech_label = _bus(speech_sources, "speech") if speech_sources else None
    music_label = _bus(music_sources, "music") if music_sources else None
    duck_kwargs = _duck_kwargs(ctx["project"].get("render_settings") or {})
    final = f"{loudnorm_filter(measured=ctx.get('measured'))},aresample=48000[audioout]"
    if duck_kwargs is not None and speech_label and music_label:
        graph.append(build_duck_filter(f"[{speech_label}]", f"[{music_label}]", **duck_kwargs))
        graph.append(f"[ducked]{final}")
    elif speech_label and music_label:
        graph.append(f"[{speech_label}][{music_label}]amix=inputs=2:normalize=0[busmix]")
        graph.append(f"[busmix]{final}")
    elif speech_label:
        graph.append(f"[{speech_label}]{final}")
    elif music_label:
        graph.append(f"[{music_label}]{final}")
    else:
        graph.append(f"[0:a]anull,aresample=48000[audioout]")
    ctx["graph"] = graph
    return ";".join(graph)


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


def _resolve_logo_path(project: dict) -> str | None:
    """Resolve the brand logo: explicit dict ``path`` first, then manifest.

    ``render_settings['logo']`` is a dict (position/opacity/safe_zone plus
    optionally ``path``); a dict is never stringified into an ``-i`` path.
    Fall back to the brand manifest ``logos.primary`` / watermark block only
    - never to a placeholder. No path and no manifest returns None so the
    caller omits the logo overlay instead of crashing.
    """
    logo_settings = _logo_settings(project)
    if logo_settings.get("enabled") is False:
        return None
    explicit = logo_settings.get("path") or logo_settings.get("logo_path")
    if isinstance(explicit, str) and explicit:
        return explicit
    if "_manifest" in project:
        manifest = project.get("_manifest")
    else:
        try:
            manifest = load_brand_manifest()
        except Exception:
            manifest = None
    return _manifest_logo_path(manifest)


def build_render_plan(project: dict, preset: Preset, assets: Any, config: dict | None = None) -> list[str]:
    """Return the ffmpeg argv list for *project* (never a shell string)."""
    resolved_assets = _resolve_assets(assets)
    _verify_assets(resolved_assets)
    if not _picture_segments(project, resolved_assets):
        raise ValueError("project has no clips to render")

    ctx: dict[str, Any] = {
        "project": project,
        "preset": preset,
        "assets": resolved_assets,
        "config": config if config is not None else engine_config.encoder(),
        "argv": ["ffmpeg", "-y"],
        "graph": [],
        "logo_path": None,
        "logo_index": None,
        "measured": None,
        "video_codec": None,
        "output_path": None,
        "audio_labels": [],
    }
    for stage in STAGES:
        stage["apply"](ctx)
    ctx["argv"].extend(["-filter_complex", _assemble_filtergraph(ctx)])
    # -c:v: a stage may set ctx["video_codec"]; otherwise the [encoder] table
    # resolves it (prefer wins, else GPU vendor detection), else the preset.
    codec = ctx.get("video_codec")
    if not codec:
        codec = resolve_encoder(ctx["config"] if isinstance(ctx.get("config"), dict) else None)["codec"]
    video_codec = str(codec or preset.video_codec)
    output = str(ctx["output_path"]) if ctx.get("output_path") is not None else "output"
    ctx["argv"].extend([
        "-map", "[_videoout]", "-map", "[audioout]",
        "-r", str(preset.fps), "-c:v", video_codec, "-c:a", preset.audio_codec,
        "-ar", "48000",
        "-progress", "pipe:1", "-nostats",
        "-f", preset.container, output,
    ])
    return ctx["argv"]


def _video_clip_count(project: dict) -> int:
    """Count picture clips (audio-only tracks/clips excluded)."""
    return sum(
        len(track.get("clips", []))
        for track in _timeline_tracks(project)
        if _is_picture_track(track)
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
    del argv  # the measurement runs on the source media, not the final mux
    try:
        measured = measure_loudness(media_path, runner=runner)
    except Exception:
        return {}
    return measured if isinstance(measured, dict) else {}


def substitute_loudnorm(argv: list[str], measured: dict) -> list[str]:
    """Pass 2: replace the one-pass loudnorm filter with the measured one."""
    if not measured:
        return list(argv)
    one_pass = loudnorm_filter()
    two_pass = loudnorm_filter(measured=measured)
    if one_pass == two_pass:
        return list(argv)
    updated = list(argv)
    for index, value in enumerate(updated):
        if one_pass in value:
            updated[index] = value.replace(one_pass, two_pass)
    return updated


# The default stage registry, in order: inputs -> logo -> captions -> loudnorm.
# Later features register more stages into STAGES.
register_stage({"name": "inputs", "apply": _stage_inputs})
register_stage({"name": "logo", "apply": _stage_logo})
register_stage({"name": "captions", "apply": _stage_captions})
register_stage({"name": "loudnorm", "apply": _stage_loudnorm})
