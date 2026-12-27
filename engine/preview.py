"""CPU-only preview, proxy and basic QC helpers for CutDesk (A1752).

Preview work never imports or calls the GPU lock and never submits a
``needs_gpu=True`` job: previews and proxies are rendered with ffmpeg
through :mod:`engine.ffmpeg` only. Previews live under
``<work_dir>/previews`` and proxies under ``<work_dir>/proxies``.
"""

from __future__ import annotations

import copy
import importlib.util
import re
import sys
from pathlib import Path
from uuid import uuid4

from engine import config
from engine import ffmpeg


def _load_jobs_module():
    """Load jobqueue.jobs the way engine.export does (local folder shadowing)."""
    if "jobqueue.jobs" in sys.modules:
        return sys.modules["jobqueue.jobs"]
    root = Path(__file__).resolve().parents[1]
    path = root / "jobqueue" / "jobs.py"
    spec = importlib.util.spec_from_file_location("jobqueue.jobs", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["jobqueue.jobs"] = module
    spec.loader.exec_module(module)
    return module


def _work_dir(project=None, work_dir=None):
    if work_dir is not None:
        return Path(work_dir)
    if isinstance(project, dict) and project.get("work_dir"):
        return Path(project["work_dir"])
    return config.work_dir()


def _sanitize(name):
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "preview")).strip("._")
    return cleaned or "preview"


def _duration_seconds(project):
    from engine import render as engine_render

    return engine_render._duration_seconds(project)


def preview_source(source_path, asset_id, work_dir):
    """Return the proxy path when it exists, else *source_path*."""
    if asset_id:
        proxy = Path(work_dir) / "proxies" / "{}.mp4".format(asset_id)
        if proxy.is_file():
            return str(proxy)
    return source_path


def _project_source(project, preset_name=None):
    source = project.get("input_path", "input.mp4")
    if preset_name == "preview":
        asset_id = project.get("asset_id") or Path(str(source)).stem
        return preview_source(source, asset_id, _work_dir(project))
    return source


def _slice_project_to_range(project, start_value, end_value):
    """Deep-copy *project* sliced to ``[start_value, end_value)``.

    Clips and overlays fully outside the window are dropped; kept clips and
    overlays are shifted by ``-start_value`` on the timeline, a clip crossing
    ``start`` gets its ``src_in`` advanced by the overlap, and a clip crossing
    ``end`` has its ``src_out`` reduced to match the kept timeline length.
    """
    sliced = copy.deepcopy(project)
    sliced["duration_seconds"] = end_value - start_value
    tracks = []
    for track in sliced.get("tracks", []) or []:
        if not isinstance(track, dict):
            continue
        kept_clips = []
        for clip in track.get("clips", []) or []:
            if not isinstance(clip, dict):
                continue
            tl_in = float(clip.get("tl_in", 0) or 0)
            tl_out = float(clip.get("tl_out", 0) or 0)
            if tl_out <= start_value or tl_in >= end_value:
                continue
            new_tl_in = max(tl_in, start_value) - start_value
            new_tl_out = min(tl_out, end_value) - start_value
            original_src_in = clip.get("src_in")
            if tl_in < start_value and original_src_in is not None:
                clip["src_in"] = float(original_src_in or 0) + (start_value - tl_in)
            if tl_out > end_value and clip.get("src_out") is not None:
                # Anchor on the original src_in, not the just-advanced one:
                # kept source length is measured from where the clip started.
                clip["src_out"] = float(original_src_in or 0) + (new_tl_out - new_tl_in) + (start_value - tl_in if tl_in < start_value else 0.0)
            clip["tl_in"] = new_tl_in
            clip["tl_out"] = new_tl_out
            kept_clips.append(clip)
        new_track = dict(track)
        new_track["clips"] = kept_clips
        tracks.append(new_track)
    sliced["tracks"] = tracks
    kept_overlays = []
    for overlay in sliced.get("overlays", []) or []:
        if not isinstance(overlay, dict):
            continue
        overlay_in = float(overlay.get("in", 0) or 0)
        overlay_out = float(overlay.get("out", 0) or 0)
        if overlay_out <= start_value or overlay_in >= end_value:
            continue
        overlay["in"] = max(overlay_in, start_value) - start_value
        overlay["out"] = min(overlay_out, end_value) - start_value
        kept_overlays.append(overlay)
    if "overlays" in sliced:
        sliced["overlays"] = kept_overlays
    _shift_render_settings(sliced, start_value, end_value)
    return sliced


def _shift_render_settings(sliced, start_value, end_value):
    """Move everything in render_settings that has a time (waveform, lower thirds, captions) along with the range."""
    settings = sliced.get("render_settings")
    if not isinstance(settings, dict) or start_value <= 0:
        return
    if isinstance(settings.get("waveform"), dict):
        from visual import waveform

        moved = waveform.shift(settings["waveform"], start_value, end_value)
        if moved is None:
            del settings["waveform"]
        else:
            settings["waveform"] = moved
    if isinstance(settings.get("text"), list):
        kept = []
        for item in settings["text"]:
            if isinstance(item, dict) and item.get("in") is not None and item.get("out") is not None:
                if float(item["out"]) <= start_value or float(item["in"]) >= end_value:
                    continue
                item = {**item, "in": max(0.0, float(item["in"]) - start_value), "out": float(item["out"]) - start_value}
            kept.append(item)
        settings["text"] = kept
    for key in ("caption_path", "ass_path"):
        if settings.get(key):
            from engine import compose

            try:
                script = Path(settings[key]).read_text(encoding="utf-8")
                target = _work_dir(sliced) / "previews" / "captions-{}.ass".format(uuid4().hex[:8])
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(compose._shift_ass_script(script, [(0.0, start_value)]), encoding="utf-8")
                settings[key] = str(target)
            except (OSError, UnicodeDecodeError):
                pass  # the render itself says what is wrong with the caption file


def _drop_hwaccel(command):
    """Drop GPU-decode options from *command*; previews are CPU-only.

    ``engine.base`` inserts ``-hwaccel cuda`` into compose plans when the
    ffmpeg build advertises NVDEC, but a preview must never depend on a
    GPU: keep the plan's filtergraph/encoders, just decode on the CPU.
    """
    result = []
    index = 0
    while index < len(command):
        token = str(command[index])
        if token == "-hwaccel" and index + 1 < len(command):
            index += 2
            continue
        result.append(token)
        index += 1
    return result


def render_range(project, start, end, preset="preview"):
    """Queue a CPU-only preview render of ``[start, end)``; return the job id."""
    from presets import platforms

    try:
        resolved = platforms.get_preset(preset)
    except KeyError:
        raise ValueError(
            "render_range: unknown preset '{}'; valid presets are {}".format(
                preset, sorted(platforms.PLATFORMS)
            )
        ) from None
    start_value = float(start)
    end_value = float(end)
    duration = _duration_seconds(project)
    if start_value < 0 or end_value <= start_value or end_value > duration:
        raise ValueError(
            "render_range: range {}..{} is outside the timeline of {}s; "
            "pass 0 <= start < end <= duration".format(start_value, end_value, duration)
        )
    out_dir = _work_dir(project) / "previews"
    out = out_dir / "{}-{}{}.{}".format(
        _sanitize(project.get("name", "preview")), str(start_value), str(end_value), resolved.container
    )
    sliced_project = _slice_project_to_range(project, start_value, end_value)
    from engine import render as engine_render

    render_assets = engine_render._resolve_render_assets(sliced_project)
    from engine import compose

    # Build the plan the way a full render does (compose + retarget + preset
    # options), not through engine.plan_render: the engine path measures
    # loudness on the first asset and substitutes a two-pass loudnorm, and
    # inserts GPU decode options, so a range preview's waveform and sound
    # would differ from the finished video's. CPU only, as promised: the
    # other presets name an Nvidia encoder, which fails on a machine
    # without such a card.
    command = _drop_hwaccel(engine_render.apply_preset_options(
        engine_render._retarget(
            compose.build_render_plan(sliced_project, resolved, render_assets),
            "libx264" if engine_render._is_gpu_codec(resolved.video_codec) else resolved.video_codec,
            out,
        ), resolved))

    def work():
        out.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg.run_command(command)
        return {"output": str(out)}

    return _load_jobs_module().submit(work)


def _picture_clips(project):
    return [clip for track in project.get("tracks") or [] if isinstance(track, dict)
            and str(track.get("kind", "")).lower() not in ("audio", "voice", "music")
            for clip in track.get("clips") or [] if isinstance(clip, dict)]


def _joins(clip):
    """Seconds this clip overlaps the one before it (0 without a transition)."""
    transition = clip.get("transition")
    if not isinstance(transition, dict) or transition.get("type") in (None, "cut"):
        return 0.0
    return float(transition.get("duration", 0) or 0)


def _timeline_frame_command(project, t_value, duration, out):
    """ffmpeg argv for the picture of the finished video at *t_value*, in the project's own format.

    The same filtergraph as a render. It starts three seconds early, so waveform and loudness have settled, or at the start of
    the clip there when a zoom, fade or transition counts from its beginning.
    """
    from engine import render as engine_render
    from presets import platforms

    name = str(project.get("preset") or "")
    preset = platforms.PLATFORMS.get({"youtube": "youtube-1080"}.get(name, name)) or platforms.get_preset("shorts")
    clips = _picture_clips(project)
    begin = max(0.0, t_value - 3.0)
    moving = (project.get("render_settings") or {}).get("ken_burns") or any(
        clip.get(key) for clip in clips for key in ("transition", "fade_in_s", "fade_out_s", "ken_burns"))
    if moving:
        begin = max([float(c.get("tl_in", 0) or 0) for c in clips if float(c.get("tl_in", 0) or 0) <= begin], default=0.0)
    part = _slice_project_to_range(project, begin, duration)
    assets = engine_render._resolve_render_assets(part)
    from engine import compose

    # Same plan as a full render (compose + retarget + preset options), not
    # engine.plan_render, whose loudness measurement on the first asset and
    # GPU-decode insertion would make the frame's waveform differ.
    command = _drop_hwaccel(engine_render.apply_preset_options(
        engine_render._retarget(compose.build_render_plan(part, preset, assets), "libx264", out), preset))
    graph = command.index("-filter_complex") + 1
    text = command[graph]
    if "anullsink" not in text and "[audioout]" in text:
        text += ";[audioout]anullsink"
    shorter = sum(_joins(c) for c in clips if begin < float(c.get("tl_in", 0) or 0) <= t_value)
    whole = sum(_joins(c) for c in clips if float(c.get("tl_in", 0) or 0) > begin)
    # At the very end there is no picture any more: take the last one.
    at = max(0.0, min(t_value - begin - shorter, duration - begin - whole - 1.5 / preset.fps))
    return command[:graph] + [text, "-map", "[_videoout]", "-ss", "{:.6f}".format(at), "-frames:v", "1", str(out)]


def render_frame(project, t):
    """Render the picture of the finished video at *t* seconds to a PNG under ``<work_dir>/previews``."""
    t_value = float(t)
    duration = _duration_seconds(project)
    if t_value < 0 or t_value > duration:
        raise ValueError(
            "render_frame: t={} is outside the timeline of {}s; pass 0 <= t <= duration".format(
                t_value, duration
            )
        )
    out_dir = _work_dir(project) / "previews"
    out = out_dir / "{}-t{}.png".format(_sanitize(project.get("name", "preview")), t_value)
    out.parent.mkdir(parents=True, exist_ok=True)
    if _picture_clips(project):
        ffmpeg.run_command(_timeline_frame_command(project, t_value, duration, out))
        return str(out)
    source = _project_source(project, "preview")
    ffmpeg.run_command(
        ["ffmpeg", "-y", "-ss", str(t_value), "-i", str(source), "-frames:v", "1", str(out)]
    )
    return str(out)


def _contact_source_parts(source):
    """Return (path, duration, name, work_dir) for a project/asset/path source."""
    if isinstance(source, dict):
        if "duration" in source and source.get("path"):
            return source["path"], float(source["duration"]), Path(str(source["path"])).stem, source.get("work_dir")
        if "tracks" in source or "duration_seconds" in source:
            duration = _duration_seconds(source)
            return source.get("input_path", "input.mp4"), duration, source.get("name", "preview"), source.get("work_dir")
        if source.get("path"):
            from engine.probe import probe_asset

            probe = probe_asset(source["path"])
            return source["path"], float(probe.get("duration", 0.0)), Path(str(source["path"])).stem, source.get("work_dir")
        raise ValueError("contact_sheet: source dict needs 'path' (and 'duration'); pass an asset dict with path and duration")
    path = str(source)
    from engine.probe import probe_asset

    probe = probe_asset(path)
    return path, float(probe.get("duration", 0.0)), Path(path).stem, None


def contact_sheet(source, cols=4, rows=1, every_n_s=1.0):
    """Build a timestamped tile contact sheet for *source*."""
    if float(every_n_s) <= 0:
        raise ValueError("contact_sheet: every_n_s must be a positive number of seconds")
    grid_rows = max(1, int(rows))
    grid_cols = max(1, int(cols))
    source_path, duration, name, work_dir = _contact_source_parts(source)
    times = []
    t = 0.0
    while t < duration and len(times) < grid_cols * grid_rows:
        times.append(round(t, 2))
        t += float(every_n_s)
    drawtexts = []
    for index, moment in enumerate(times):
        drawtexts.append(
            "drawtext=text='{}s':x=10:y={}:fontsize=24:fontcolor=white".format(
                moment, 10 + index * 30
            )
        )
    tile_filter = "tile=%dx%d" % (grid_cols, grid_rows)
    vf = ",".join(drawtexts + [tile_filter]) if drawtexts else tile_filter
    out_dir = _work_dir(work_dir=work_dir) / "previews"
    out = out_dir / "{}-sheet-{}.png".format(_sanitize(name), uuid4().hex[:8])
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg.run_command(
        ["ffmpeg", "-y", "-i", str(source_path), "-vf", vf, "-frames:v", "1", str(out)]
    )
    return {
        "path": str(out),
        "cols": int(cols),
        "rows": grid_rows,
        "tile_filter": tile_filter,
        "timestamps": times,
    }


def generate_proxy(asset_id, source_path=None, work_dir=None, probe=None):
    """Generate a 540p CPU proxy for *asset_id*; skip audio-only assets."""
    if probe is None and not source_path:
        raise ValueError(
            "generate_proxy: asset '{}' needs source_path or a probe dict; "
            "resolve the asset path with the asset registry first".format(asset_id)
        )
    if probe is None:
        from engine.probe import probe_asset

        probe = probe_asset(source_path)
    if not probe.get("video_codec"):
        return {
            "path": None,
            "skipped": True,
            "note": "audio-only asset; no video proxy generated",
        }
    out_dir = _work_dir(work_dir=work_dir) / "proxies"
    out = out_dir / "{}.mp4".format(asset_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg.run_command(
        [
            "ffmpeg", "-y", "-i", str(source_path),
            "-vf", "scale=-2:540",
            "-c:v", "libx264", "-c:a", "aac",
            str(out),
        ]
    )
    return str(out)


def qc_basic(output, preset=None, loudness_target=-14.0):
    """Run black/silence/loudness QC on *output* and return pass/warn/fail items."""
    if isinstance(preset, str):
        from presets import platforms

        try:
            preset = platforms.get_preset(preset)
        except KeyError:
            raise ValueError(
                "qc_basic: unknown preset '{}'; valid presets are {}".format(
                    preset, sorted(platforms.PLATFORMS)
                )
            ) from None
    text = ffmpeg.run_command(
        [
            "ffmpeg", "-hide_banner", "-i", str(output),
            "-vf", "blackdetect=d=0.5:pix_th=0.10",
            "-af", "silencedetect=n=-50dB:d=0.5,ebur128",
            "-f", "null", "-",
        ], merge_stderr=True
    ) or ""
    items = []
    if "black_start:" in text:
        items.append({"check": "blackdetect", "status": "fail",
                      "detail": "black segment detected (black_start found)"})
    else:
        items.append({"check": "blackdetect", "status": "pass",
                      "detail": "no black segments detected"})
    if "silence_start:" in text:
        items.append({"check": "silencedetect", "status": "warn",
                      "detail": "silence segment detected (silence_start found)"})
    else:
        items.append({"check": "silencedetect", "status": "pass",
                      "detail": "no silence segments detected"})
    if preset is not None:
        # The resolution to compare is the input video stream's, not the first
        # NxM anywhere in ffmpeg's log (other lines can carry other sizes).
        video_lines = [line for line in text.splitlines() if "Video:" in line]
        match = None
        for line in reversed(video_lines):
            match = re.search(r"\b(\d+)x(\d+)\b", line)
            if match:
                break
        if match is None:
            match = re.search(r"\b(\d+)x(\d+)\b", text)
        if match and (int(match.group(1)), int(match.group(2))) != (int(preset.width), int(preset.height)):
            items.append({"check": "duration_resolution", "status": "fail",
                          "detail": "reported resolution {}x{} differs from preset '{}' {}x{}".format(
                              match.group(1), match.group(2), preset.name, preset.width, preset.height)})
        elif match:
            items.append({"check": "duration_resolution", "status": "pass",
                          "detail": "resolution {}x{} matches preset '{}'".format(
                              match.group(1), match.group(2), preset.name)})
        else:
            items.append({"check": "duration_resolution", "status": "pass",
                          "detail": "no reported resolution to compare against preset '{}'".format(preset.name)})
    else:
        items.append({"check": "duration_resolution", "status": "pass",
                      "detail": "no preset given; resolution check skipped"})
    # Prefer the ebur128 Summary's integrated value over the per-frame
    # running I: lines; fall back to the last I: line when there is no Summary.
    summary = text.rpartition("Summary:")[2] if "Summary:" in text else ""
    loud_matches = re.findall(r"I:\s*(-?[\d.]+)\s*LUFS", summary) or re.findall(
        r"I:\s*(-?[\d.]+)\s*LUFS", text)
    if loud_matches:
        integrated = float(loud_matches[-1])
        if abs(integrated - float(loudness_target)) > 1.0:
            items.append({"check": "loudness", "status": "warn",
                          "detail": "integrated loudness {} LUFS differs from target {} LUFS by more than 1.0".format(
                              integrated, loudness_target)})
        else:
            items.append({"check": "loudness", "status": "pass",
                          "detail": "integrated loudness {} LUFS within 1.0 of target {} LUFS".format(
                              integrated, loudness_target)})
    else:
        items.append({"check": "loudness", "status": "fail",
                      "detail": "no integrated loudness reported"})
    statuses = [item["status"] for item in items]
    overall = "fail" if "fail" in statuses else ("warn" if "warn" in statuses else "pass")
    return {"items": items, "overall": overall, "output": str(output)}
