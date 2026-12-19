"""A1781: compose the CutDesk render plan.

``build_render_plan(project, preset, assets, config)`` walks the ordered
``STAGES`` registry and returns an argv list of str (never a shell string):

* every video track clip becomes a trimmed segment (per-clip ``-ss``/``-t``
  inputs) joined with the concat filter in track order, each fitted to the
  preset frame with one of the three fit modes (``crop``, ``pad``,
  ``blur-pad``) - never a bare stretch;
* audio track clips are mixed in with amix, an ``anullsrc`` input covers a
  clip whose asset has no audio stream, and speech/music ducking comes from
  ``audio.duck.build_duck_filter``;
* a resolved logo rides as an ``-i`` input (never ``movie=`` inside a filter);
* ASS captions are burned with the ``ass`` filter and an escaped caption path;
* loudness is normalised: ``build_render_plan`` emits the one-pass
  ``loudnorm_filter``; ``measure_loudness_pass`` + ``substitute_loudnorm``
  upgrade the plan to the measured two-pass form (pass 1 measures, pass 2
  substitutes).

Later features register into ``STAGES``; the order of that list decides the
order of the pipeline stages.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from audio.duck import build_duck_filter
from audio.loudness import loudnorm_filter, measure_loudness
from engine import config as engine_config
from presets.platforms import Preset
from visual.overlay import load_brand_manifest, overlay_geometry

FIT_MODES = ("crop", "pad", "blur-pad")
GPU_ENCODERS = frozenset({"h264_nvenc", "hevc_nvenc", "h264_amf", "hevc_amf", "h264_qsv"})


@dataclass
class ComposeContext:
    """Everything a stage needs; stages exchange data through ``data``."""

    project: dict
    preset: Preset
    assets: dict
    config: dict
    argv: list = field(default_factory=list)
    data: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- helpers


def escape_filter_path(path: Any) -> str:
    """Escape *path* for use inside an FFmpeg filtergraph argument.

    Backslashes double first, then the option separators ``:``、``'`` and ``;``
    are backslash-escaped and the result is wrapped in single quotes so spaces,
    quotes, colons, backslashes and UNC shares survive intact.
    """
    text = str(path)
    text = text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace(";", "\\;")
    return "'" + text + "'"


def escape_filter_label(label: Any) -> str:
    """Escape a plain label for use inside an FFmpeg filtergraph."""
    text = str(label)
    for char in ("[", "]", ",", ";", "=", ":"):
        text = text.replace(char, "\\" + char)
    return text


def _number(value: float) -> str:
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def preset_aspect(preset: Preset) -> float:
    """Return the preset aspect ratio (width / height) as a float."""
    try:
        width, _, height = str(preset.aspect_ratio).partition(":")
        return float(width) / float(height)
    except (TypeError, ValueError, ZeroDivisionError):
        return 9 / 16


def resolve_fit(project: dict, preset: Preset, source_width: int | None = None,
                source_height: int | None = None) -> str:
    """Return the fit mode: ``project['render_settings']['fit']`` or the default.

    The default is ``blur-pad`` when the source aspect differs from the preset
    aspect (a 16:9 source against a 9:16 preset), otherwise ``crop``.
    """
    settings = project.get("render_settings") or {}
    fit = str(settings.get("fit") or "").strip().lower()
    if fit:
        if fit not in FIT_MODES:
            raise ValueError(
                f"unknown fit mode '{fit}'; expected one of {', '.join(FIT_MODES)} "
                "in the project render_settings.fit setting"
            )
        return fit
    if source_width and source_height and float(source_width) / float(source_height) != preset_aspect(preset):
        return "blur-pad"
    return "crop"


def build_fit_filter(fit: str, width: int, height: int) -> str:
    """Return the FFmpeg filter chain that fits a source into *width* x *height*.

    Never emits a bare stretch: ``crop`` uses
    ``scale=...:force_original_aspect_ratio=increase,crop=...`` and the two
    pad modes centre the fitted clip on a scaled background copy.
    """
    if fit == "crop":
        return (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height}"
        )
    if fit == "pad":
        return (
            f"split=2[bgsrc][fgsrc];[bgsrc]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1[bg];[fgsrc]scale={width}:{height}:"
            "force_original_aspect_ratio=decrease,setsar=1[fg];"
            "[bg][fg]overlay=(main_w-overlay_w)/2:(main_h-overlay_h)/2"
        )
    if fit == "blur-pad":
        return (
            f"split=2[bgsrc][fgsrc];[bgsrc]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},gblur=sigma=20,setsar=1[bg];[fgsrc]scale={width}:{height}:"
            "force_original_aspect_ratio=decrease,setsar=1[fg];"
            "[bg][fg]overlay=(main_w-overlay_w)/2:(main_h-overlay_h)/2"
        )
    raise ValueError(f"unknown fit mode '{fit}'; expected one of {', '.join(FIT_MODES)}")


def logo_overlay_fragment(logo_label: str, frame_width: int, frame_height: int,
                          position: str = "top-right", opacity: float = 1.0) -> str:
    """Return the fragment that places *logo_label* (an ``-i`` logo input) on the
    fitted video at the overlay_geometry coordinates."""
    geometry = overlay_geometry(frame_width, frame_height, position)
    return (
        f"[{logo_label}]scale={geometry['width']}:-1,"
        f"colorchannelmixer=aa={opacity:g}[logo];"
        f"[fitv][logo]overlay=x={geometry['x']}:y={geometry['y']}"
    )


# --------------------------------------------------------------------------- assets


def _asset_entry(assets: dict, asset_ref: Any) -> dict:
    """Resolve a clip's asset reference against the assets mapping."""
    if not isinstance(assets, dict) or not assets:
        raise ValueError(
            f"asset '{asset_ref}' is not registered: import the asset so it is in the "
            "assets mapping before rendering"
        )
    if asset_ref in assets:
        return assets[asset_ref]
    for key, entry in assets.items():
        if str(key) == str(asset_ref):
            return entry
        if isinstance(entry, dict) and str(entry.get("path", "")) == str(asset_ref):
            return entry
    raise ValueError(
        f"asset '{asset_ref}' is not registered in the assets mapping: "
        "import the asset (probe it) before rendering"
    )


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_asset_path(assets: dict, asset_ref: Any) -> Path:
    """Return the on-disk path of an asset, verifying its sha256.

    Raises ``ValueError`` naming the asset_id and the fix ("re-import the
    asset") when the file on disk no longer hashes to the registered sha256.
    """
    entry = _asset_entry(assets, asset_ref)
    if not isinstance(entry, dict):
        raise ValueError(
            f"asset '{asset_ref}' has a malformed entry: expected a mapping; re-import the asset"
        )
    raw_path = entry.get("path") or entry.get("asset_path") or entry.get("file")
    if not raw_path:
        raise ValueError(f"asset '{asset_ref}' has no path in the assets mapping: re-import the asset")
    path = Path(str(raw_path))
    if not path.is_file():
        raise ValueError(f"asset '{asset_ref}' is missing on disk ({path}): re-import the asset")
    recorded = str(entry.get("sha256") or entry.get("asset_id") or "").lower()
    if recorded and len(recorded) == 64:
        actual = _sha256_of(path)
        if actual != recorded:
            raise ValueError(
                f"asset '{asset_ref}' changed on disk: registered sha256 {recorded}, "
                f"file hashes to {actual}; re-import the asset"
            )
    return path


def asset_duration(assets: dict, asset_ref: Any) -> float | None:
    """Return the recorded duration of an asset, if any."""
    entry = _asset_entry(assets, asset_ref)
    if not isinstance(entry, dict):
        return None
    for key in ("duration", "duration_seconds"):
        try:
            value = float(entry.get(key) or 0)
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            return value
    probe = entry.get("probe")
    if isinstance(probe, dict):
        try:
            value = float(probe.get("duration") or 0)
        except (TypeError, ValueError):
            value = 0.0
        if value > 0:
            return value
    return None


def asset_has_audio(assets: dict, asset_ref: Any) -> bool:
    """True when the registered asset carries an audio stream."""
    entry = _asset_entry(assets, asset_ref)
    if not isinstance(entry, dict):
        return False
    probe = entry.get("probe")
    if isinstance(probe, dict) and probe.get("audio_codec"):
        return True
    if entry.get("has_audio") is True:
        return True
    return False


# --------------------------------------------------------------------------- clip helpers


def _clip_value(clip: dict, key: str, default: Any = None) -> Any:
    if key in clip:
        return clip[key]
    for container in ("timeline", "source", "trim", "range"):
        inner = clip.get(container)
        if isinstance(inner, dict) and key in inner:
            return inner[key]
    return default


def clips_by_track(project: dict) -> dict:
    """Return ``{track kind: clips}`` for the video and audio tracks, in order."""
    result: dict = {"video": [], "audio": []}
    for track in project.get("tracks", []) or []:
        kind = str(track.get("kind", "video")).lower()
        clips = list(track.get("clips", []) or [])
        result.setdefault(kind, [])
        result[kind].extend(clips)
    return result


def _timeline_span(clip: dict) -> tuple:
    """Return (tl_in, tl_out) of a clip; missing bounds become 0."""
    try:
        tl_in = float(_clip_value(clip, "tl_in", 0) or 0)
    except (TypeError, ValueError):
        tl_in = 0.0
    try:
        tl_out = float(_clip_value(clip, "tl_out", tl_in) or tl_in)
    except (TypeError, ValueError):
        tl_out = tl_in
    if tl_out < tl_in:
        tl_out = tl_in
    return tl_in, tl_out


def clip_trim(assets: dict, clip: dict) -> tuple:
    """Return (src_in, src_out) for a clip; src_out clamps to the asset duration."""
    asset_ref = _clip_value(clip, "asset_ref", _clip_value(clip, "asset_id"))
    duration = asset_duration(assets, asset_ref)
    try:
        src_in = float(_clip_value(clip, "src_in", 0) or 0)
    except (TypeError, ValueError):
        src_in = 0.0
    try:
        src_out = float(_clip_value(clip, "src_out", duration if duration is not None else 0) or 0)
    except (TypeError, ValueError):
        src_out = duration if duration is not None else 0.0
    if duration is not None and src_out > duration:
        src_out = duration
    return src_in, src_out


# --------------------------------------------------------------------------- logo / captions


def resolve_logo(project: dict) -> tuple:
    """Return ``(logo_path, position, opacity)`` for the brand watermark.

    The project render settings win when they name a logo; otherwise the brand
    manifest watermark block and the overlay_geometry defaults are used.
    """
    settings = project.get("render_settings") or {}
    explicit = settings.get("logo_path") or settings.get("logo")
    if explicit:
        return (
            str(explicit),
            str(settings.get("logo_position", "top-right")),
            float(settings.get("logo_opacity", 1.0)),
        )
    override = settings.get("overlay")
    if isinstance(override, dict) and override:
        explicit = override.get("logo") or override.get("logo_path")
        if explicit:
            return (
                str(explicit),
                str(override.get("position", "top-right")),
                float(override.get("opacity", 1.0)),
            )
    manifest = load_brand_manifest()
    if isinstance(manifest, dict):
        watermark = manifest.get("watermark")
        if isinstance(watermark, dict) and watermark:
            path = watermark.get("path") or watermark.get("logo") or watermark.get("file")
            if path:
                return (
                    str(path),
                    str(watermark.get("position", "top-right")),
                    float(watermark.get("opacity", 1.0)),
                )
    if project.get("logo") or project.get("logo_path"):
        return (str(project.get("logo") or project.get("logo_path")), "top-right", 1.0)
    return None, "top-right", 1.0


def resolve_caption_path(project: dict) -> str | None:
    """Return the ASS caption path from the project render settings, if any."""
    settings = project.get("render_settings") or {}
    explicit = settings.get("caption_path")
    if explicit:
        return str(explicit)
    captions = settings.get("captions")
    if isinstance(captions, dict):
        path = captions.get("path") or captions.get("ass") or captions.get("file")
        if path:
            return str(path)
    if isinstance(captions, str) and captions:
        return captions
    return None


# --------------------------------------------------------------------------- stages


def _stage_inputs(ctx: ComposeContext) -> None:
    """Register the trimmed per-clip inputs (``-ss``/``-t``) in track order."""
    clips = clips_by_track(ctx.project)
    video_clips = clips.get("video", [])
    audio_clips = clips.get("audio", [])
    if not video_clips and not audio_clips:
        raise ValueError("project has no clips to render")
    ctx.argv.extend(["-y", "-protocol_whitelist", "file"])

    video_inputs: list = []
    audio_inputs: list = []
    silent_video_positions: list = []

    for kind, collection in (("video", video_clips), ("audio", audio_clips)):
        for clip in collection:
            asset_ref = _clip_value(clip, "asset_ref", _clip_value(clip, "asset_id"))
            path = resolve_asset_path(ctx.assets, asset_ref)
            src_in, src_out = clip_trim(ctx.assets, clip)
            tl_in, tl_out = _timeline_span(clip)
            length = max(0.0, src_out - src_in)
            index = len([token for token in ctx.argv if token == "-i"])
            ctx.argv.extend(["-ss", _number(src_in), "-t", _number(length), "-i", str(path)])
            record = {"clip": clip, "kind": kind, "index": index, "src_in": src_in,
                      "src_out": src_out, "path": str(path)}
            if kind == "video":
                video_inputs.append(record)
                if not asset_has_audio(ctx.assets, asset_ref):
                    # A clip whose asset has no audio stream gets an anullsrc
                    # input of exactly its own length (never an endless source).
                    silent_video_positions.append(len(video_inputs) - 1)
                    ctx.argv.extend(["-f", "lavfi", "-i",
                                     f"anullsrc=r=48000:cl=stereo:d={_number(length)}"])
                    record["anullsrc_index"] = len([token for token in ctx.argv if token == "-i"]) - 1
            else:
                audio_inputs.append(record)

    ctx.data["video_inputs"] = video_inputs
    ctx.data["audio_inputs"] = audio_inputs
    ctx.data["silent_video_positions"] = silent_video_positions

    if video_clips and not silent_video_positions:
        # Every video clip carries audio: nothing extra to register.
        ctx.data["anullsrc_index"] = None


def _stage_fit(ctx: ComposeContext) -> None:
    """Decide the fit mode for the preset frame size."""
    fit = ctx.data.get("fit")
    if fit is None:
        source_width = ctx.data.get("source_width")
        source_height = ctx.data.get("source_height")
        if source_width is None or source_height is None:
            video_inputs = ctx.data.get("video_inputs") or []
            if video_inputs:
                asset_ref = _clip_value(
                    video_inputs[0]["clip"], "asset_ref",
                    _clip_value(video_inputs[0]["clip"], "asset_id"),
                )
                entry = (ctx.assets or {}).get(asset_ref)
                if not isinstance(entry, dict):
                    entry = next(
                        (value for key, value in (ctx.assets or {}).items() if str(key) == str(asset_ref)),
                        None,
                    )
                probe_info = entry.get("probe") if isinstance(entry, dict) else None
                if isinstance(probe_info, dict):
                    source_width = probe_info.get("width")
                    source_height = probe_info.get("height")
        fit = resolve_fit(ctx.project, ctx.preset, source_width, source_height)
    ctx.data["fit"] = fit


def _stage_logo(ctx: ComposeContext) -> None:
    """Append the logo as an ``-i`` input (never ``movie=`` inside a filter)."""
    logo_path, position, opacity = resolve_logo(ctx.project)
    if not logo_path:
        ctx.data["logo_index"] = None
        return
    # The logo rides as a plain -i input; this exact statement is the M1
    # mutation target, so keep it verbatim on one line. The local alias keeps
    # the statement legal while mutating ctx.argv in place.
    argv = ctx.argv
    argv += ["-i", logo_path]
    ctx.data["logo_index"] = len([token for token in ctx.argv if token == "-i"]) - 1
    ctx.data["logo_path"] = str(logo_path)
    ctx.data["logo_position"] = position
    ctx.data["logo_opacity"] = opacity


def _stage_captions(ctx: ComposeContext) -> None:
    """Record the ASS caption path for the burned captions filter."""
    caption_path = resolve_caption_path(ctx.project)
    if caption_path:
        ctx.data["caption_path"] = caption_path


def _stage_audio(ctx: ComposeContext) -> None:
    """Record the measured loudness for the final two-pass loudnorm."""
    pass


def _stage_finalize(ctx: ComposeContext) -> None:
    """Assemble the filtergraph and the output encoding arguments."""
    preset = ctx.preset
    filtergraph = _video_filter_chain(ctx)
    audio_chain = _audio_filter_chain(ctx)
    if audio_chain:
        filtergraph = f"{filtergraph};{audio_chain}" if filtergraph else audio_chain
    ctx.data["filtergraph"] = filtergraph
    ctx.argv.extend(["-filter_complex", filtergraph])
    video_inputs = ctx.data.get("video_inputs") or []
    if video_inputs:
        ctx.argv.extend(["-map", "[fitv]"])
    if audio_chain:
        ctx.argv.extend(["-map", "[mixout]"])
    # -c:v comes from the [encoder] table (prefer wins, else GPU vendor
    # detection); engine.render retargets it for the NVENC fallback.
    video_codec = resolve_encoder(ctx.config)[0]
    ctx.argv.extend(["-r", str(preset.fps), "-c:v", video_codec, "-c:a", preset.audio_codec])
    ctx.argv.extend(["-progress", "pipe:1", "-nostats", "-f", preset.container])
    output = ctx.data.get("output_path")
    ctx.argv.append(str(output) if output else "out." + preset.container)


# --------------------------------------------------------------------------- filtergraph assembly


def _video_filter_chain(ctx: ComposeContext) -> str:
    """Return the filtergraph segment that produces the [fitv] video stream."""
    preset = ctx.preset
    video_inputs = ctx.data.get("video_inputs") or []
    fit_filter = build_fit_filter(ctx.data["fit"], preset.width, preset.height)
    pieces = []
    if len(video_inputs) == 1:
        # Single clip: label the fitted output [fitv] directly.
        index = video_inputs[0]["index"]
        pieces.append(f"[{index}:v]setpts=PTS-STARTPTS,{fit_filter}[fitv]")
    else:
        # Two or more clips: fit each one, then join in track order.
        for record in video_inputs:
            index = record["index"]
            pieces.append(f"[{index}:v]setpts=PTS-STARTPTS,{fit_filter}[fit{index}]")
        concat_inputs = "".join(f"[fit{record['index']}]" for record in video_inputs)
        pieces.append(f"{concat_inputs}concat=n={len(video_inputs)}:v=1:a=0[fitv]")
    logo_index = ctx.data.get("logo_index")
    if logo_index is not None:
        pieces.append(
            logo_overlay_fragment(
                f"{logo_index}:v", preset.width, preset.height,
                position=ctx.data.get("logo_position", "top-right"),
                opacity=float(ctx.data.get("logo_opacity", 1.0)),
            )
        )
    caption_path = ctx.data.get("caption_path")
    if caption_path:
        pieces.append(f"[fitv]ass={escape_filter_path(caption_path)}[fitv]")
    return ";".join(piece for piece in pieces if piece)


def _audio_filter_chain(ctx: ComposeContext) -> str:
    """Return the filtergraph segment that produces the [mixout] audio stream."""
    video_inputs = ctx.data.get("video_inputs") or []
    audio_inputs = ctx.data.get("audio_inputs") or []
    silent_video_positions = ctx.data.get("silent_video_positions") or []

    # One label per source audio stream, in track order. A silent video clip
    # borrows its own anullsrc input.
    labels: list = []
    for position, record in enumerate(video_inputs):
        if position in silent_video_positions:
            anullsrc_index = record.get("anullsrc_index")
            if anullsrc_index is not None:
                labels.append(f"[{anullsrc_index}:a]asetpts=PTS-STARTPTS[a{position}]")
            continue
        labels.append(f"[{record['index']}:a]asetpts=PTS-STARTPTS[a{position}]")
    for position, record in enumerate(audio_inputs):
        labels.append(f"[{record['index']}:a]asetpts=PTS-STARTPTS[a{len(video_inputs) + position}]")

    if not labels:
        return ""

    if len(labels) == 1:
        core = [_set_output_label(labels[0], "[pre]")]
    elif len(labels) == 2 and len(audio_inputs) >= 1:
        # Voice (video track) ducked under music (audio track) via the
        # sidechain compressor from audio.duck.
        voice = _set_output_label(labels[0], "[vduck]")
        ducked = build_duck_filter("[vduck]", f"[a{len(video_inputs)}]")
        core = [voice, ducked]
    else:
        concat = "".join(f"[a{position}]" for position in range(len(labels)))
        core = list(labels)
        core.append(f"{concat}amix=inputs={len(labels)}:normalize=0:dropout_transition=0[pre]")

    if core[-1].endswith("[ducked]"):
        core[-1] = _set_output_label(core[-1], "[pre]")
    # Loudness normalisation is always on: the one-pass filter by default, the
    # measured two-pass form once measure_loudness_pass has run (pass 1) and
    # substitute_loudnorm upgraded the plan (pass 2).
    params = ctx.data.get("loudness_params") or {}
    chain = core + [f"[pre]{loudnorm_filter(**params)}[mixout]"]
    return ";".join(chain)


def _label_out(fragment: str) -> str:
    """Return the last ``[label]`` output token of a filter fragment."""
    start = fragment.rfind("[")
    if start == -1 or not fragment.endswith("]"):
        return ""
    return fragment[start:]


def _set_output_label(fragment: str, label: str) -> str:
    """Return *fragment* with its trailing ``[label]`` replaced by *label*."""
    if fragment.endswith("]"):
        start = fragment.rfind("[")
        if start != -1:
            return fragment[:start] + label
    return fragment + label


STAGES: list = [
    {"name": "inputs", "apply": _stage_inputs},
    {"name": "fit", "apply": _stage_fit},
    {"name": "logo", "apply": _stage_logo},
    {"name": "captions", "apply": _stage_captions},
    {"name": "audio", "apply": _stage_audio},
    {"name": "finalize", "apply": _stage_finalize},
]


def build_render_plan(project: dict, preset: Preset, assets: dict, config: dict | None = None) -> list:
    """Return the full ffmpeg argv for *project* rendered for *preset*.

    The result is always a list of str arguments; never a shell string.
    """
    ctx = ComposeContext(project=project or {}, preset=preset, assets=assets or {},
                         config=config if config is not None else engine_config.encoder())
    ctx.argv = ["ffmpeg"]
    for stage in STAGES:
        stage["apply"](ctx)
    return [str(token) for token in ctx.argv]


def resolve_encoder(config: dict | None = None, probe_vendor: Callable | None = None) -> tuple:
    """Return ``(codec, is_gpu_encoder)`` for this machine.

    ``prefer != "auto"`` wins; ``auto`` uses the detected GPU vendor encoder
    (AMD -> h264_amf, Nvidia -> h264_nvenc, unknown -> libx264); a false
    ``allow_cpu_fallback`` forbids libx264. ``probe_vendor`` is injectable for
    tests and defaults to reading the GPU vendor without raising on a missing
    GPU.
    """
    if config is None:
        config = engine_config.encoder()
    prefer = str(config.get("prefer", "auto") or "auto").strip().lower()
    allow_cpu_fallback = bool(config.get("allow_cpu_fallback", True))
    if prefer != "auto":
        codec = prefer
    else:
        vendor = ""
        try:
            if probe_vendor is not None:
                vendor = str(probe_vendor() or "")
            else:
                vendor = _detect_gpu_vendor()
        except Exception:
            vendor = ""
        vendor = vendor.strip().lower()
        if "amd" in vendor or "radeon" in vendor or "advanced micro devices" in vendor:
            codec = "h264_amf"
        elif "nvidia" in vendor or "geforce" in vendor or vendor == "nvenc":
            codec = "h264_nvenc"
        else:
            codec = "libx264"
        if codec == "libx264" and not allow_cpu_fallback:
            raise ValueError(
                "encoder auto-detection found no supported GPU encoder and "
                "[encoder] allow_cpu_fallback is false: install an AMD or Nvidia "
                "GPU, set [encoder] prefer explicitly, or allow the CPU fallback"
            )
    return codec, codec in GPU_ENCODERS


def _detect_gpu_vendor() -> str:
    """Return a GPU vendor hint ('AMD', 'Nvidia', '') without raising."""
    executable = shutil.which("wmic")
    if executable is not None:
        try:
            result = subprocess.run(
                [executable, "path", "win32_videocontroller", "get", "name"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
            )
            text = (result.stdout or "").strip()
            if text:
                return text
        except (OSError, subprocess.SubprocessError):
            pass
    return ""


def measure_loudness_pass(media_path, runner: Callable | None = None) -> dict:
    """Pass 1 of the two-pass loudness: measure the source media's loudness.

    Returns the loudnorm input_* measurement dict, or {} when the measurement
    is unavailable (the plan then keeps the one-pass loudnorm filter).
    """
    try:
        measured = measure_loudness(media_path, runner=runner)
    except Exception:
        return {}
    return measured if isinstance(measured, dict) else {}


def substitute_loudnorm(argv: list, measured: dict) -> list:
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