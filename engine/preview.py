"""A1752: CPU-only preview, proxy and basic QC helpers.

Preview work never uses a GPU lease and never submits a job with
``needs_gpu=True``. External programs run only through
``engine.ffmpeg.run_command`` so tests can monkeypatch it.
"""

from __future__ import annotations

import re
from pathlib import Path
import uuid
from uuid import uuid4

from engine import ffmpeg
from engine import config as engine_config
from presets import platforms


def _work_dir(project: dict | None = None, work_dir=None) -> Path:
    if work_dir:
        return Path(work_dir)
    if isinstance(project, dict) and project.get("work_dir"):
        return Path(project["work_dir"])
    return Path(engine_config.work_dir())


def _duration(project: dict) -> float:
    from engine import render as engine_render

    return float(engine_render._duration_seconds(project))  # noqa: SLF001


def _sanitize(value, fallback: str = "project") -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "")).strip("._")
    return name or fallback


def _derive_asset_id(project) -> str | None:
    if isinstance(project, dict):
        for key in ("asset_id", "id", "project_id"):
            if project.get(key):
                return str(project[key])
        for track in project.get("tracks", []) or []:
            if isinstance(track, dict):
                for clip in track.get("clips", []) or []:
                    if isinstance(clip, dict):
                        ref = clip.get("asset_ref") or clip.get("asset_id") or clip.get("asset")
                        if ref:
                            return str(ref)
    return None


def preview_source(source_path, asset_id, work_dir):
    """Return the generated proxy path when it exists, else *source_path*."""
    if asset_id and work_dir:
        proxy = Path(work_dir) / "proxies" / f"{asset_id}.mp4"
        if proxy.exists():
            return str(proxy)
    return source_path


def _source_for_project(project: dict, preset_name: str) -> str:
    source = project.get("input_path") or project.get("source") or "input.mp4"
    if preset_name == "preview":
        asset_id = _derive_asset_id(project)
        if asset_id:
            source = preview_source(source, asset_id, _work_dir(project))
    return str(source)


def _resolve_preset(name: str):
    try:
        return platforms.get_preset(name)
    except KeyError:
        raise ValueError(
            "render_range: unknown preset '{}'; valid presets are {}".format(
                name, sorted(platforms.PLATFORMS)
            )
        ) from None


def render_range(project, start, end, preset: str = "preview"):
    """Queue a CPU-only preview render of ``[start, end)`` and return a job id."""
    start = float(start)
    end = float(end)
    resolved = _resolve_preset(preset)
    duration = _duration(project)
    if start < 0 or end <= start or end > duration:
        raise ValueError(
            "render_range: range {}..{} is outside the timeline of {}s; "
            "pass 0 <= start < end <= duration".format(start, end, duration)
        )
    work_dir = _work_dir(project)
    previews = work_dir / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    out = previews / "{name}-range-{start}-{end}.{container}".format(
        name=_sanitize(project.get("name") if isinstance(project, dict) else "project"),
        start=start,
        end=end,
        container=resolved.container,
    )
    source = _source_for_project(project, resolved.name)
    argv = [
        "ffmpeg", "-y", "-ss", str(start), "-i", str(source), "-t", str(end - start),
        "-vf", "scale={}:{}".format(resolved.width, resolved.height),
        "-r", str(resolved.fps), "-c:v", str(resolved.video_codec),
        "-c:a", str(resolved.audio_codec), "-f", str(resolved.container), str(out),
    ]

    def work():
        out.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg.run_command(list(argv))
        return {"output": str(out)}

    from jobqueue import jobs as jobs_module

    return jobs_module.submit(work)


def render_frame(project, t):
    """Render one frame at *t* seconds and return the PNG path."""
    t = float(t)
    duration = _duration(project)
    if t < 0 or t > duration:
        raise ValueError(
            "render_frame: t={} is outside the timeline of {}s; pass 0 <= t <= duration".format(t, duration)
        )
    work_dir = _work_dir(project)
    previews = work_dir / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    source = project.get("input_path") or project.get("source") or "input.mp4"
    if isinstance(project, dict):
        asset_id = _derive_asset_id(project)
        if asset_id:
            source = preview_source(source, asset_id, work_dir)
    out = previews / "{}-t{}.png".format(
        _sanitize(project.get("name") if isinstance(project, dict) else "project"), t
    )
    ffmpeg.run_command(
        ["ffmpeg", "-y", "-ss", str(t), "-i", str(source), "-frames:v", "1", str(out)]
    )
    return str(out)


def contact_sheet(source, cols=4, rows=1, every_n_s=1.0):
    """Build a tiled contact sheet; return path, geometry and timestamps."""
    grid_rows = max(1, int(rows))
    grid_cols = max(1, int(cols))
    every = float(every_n_s)
    if every <= 0:
        raise ValueError("contact_sheet: every_n_s must be positive; pass a positive interval in seconds")
    if isinstance(source, dict) and "duration" in source and "path" in source:
        path = str(source["path"])
        duration = float(source["duration"])
        work_dir = _work_dir(source)
        name = _sanitize(source.get("asset_id") or Path(path).stem, "asset")
    elif isinstance(source, dict):
        path = str(source.get("input_path") or source.get("source") or "input.mp4")
        duration = _duration(source)
        work_dir = _work_dir(source)
        name = _sanitize(source.get("name") or source.get("id") or "project")
    else:
        path = str(source)
        from engine import probe as probe_module

        duration = float(probe_module.probe_asset(path).get("duration", 0.0))
        work_dir = Path(engine_config.work_dir())
        name = _sanitize(Path(path).stem, "asset")
    times = []
    t = 0.0
    while t < duration and len(times) < grid_cols * grid_rows:
        times.append(round(t, 2))
        t += every
    tile_filter = "tile=%dx%d" % (grid_cols, grid_rows)
    drawtexts = ",".join(
        "drawtext=text='{0:.2f}s':x=10:y=10".format(value) for value in times
    )
    filter_parts = []
    if drawtexts:
        filter_parts.append(drawtexts)
    filter_parts.append(tile_filter)
    vf = ",".join(filter_parts)
    previews = work_dir / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    out = previews / "{}-sheet-{}.png".format(name, uuid.uuid4().hex[:8])
    ffmpeg.run_command(
        ["ffmpeg", "-y", "-i", path, "-vf", vf, "-frames:v", "1", str(out)]
    )
    return {
        "path": str(out),
        "cols": int(cols),
        "rows": grid_rows,
        "tile_filter": "tile={}x{}".format(grid_cols, grid_rows),
        "timestamps": times,
    }


def generate_proxy(asset_id, source_path=None, work_dir=None, probe=None):
    """Generate a 540p libx264 proxy; audio-only assets are skipped."""
    if probe is None and not source_path:
        raise ValueError(
            "generate_proxy: asset '{}' needs source_path or a probe dict; "
            "resolve the asset path with the asset registry first".format(asset_id)
        )
    if probe is None:
        from engine import probe as probe_module

        probe = probe_module.probe_asset(source_path)
    if not probe.get("video_codec"):
        return {"path": None, "skipped": True,
                "note": "audio-only asset; no video proxy generated"}
    if not source_path:
        raise ValueError(
            "generate_proxy: asset '{}' needs source_path or a probe dict; "
            "resolve the asset path with the asset registry first".format(asset_id)
        )
    base = Path(work_dir) if work_dir else Path(engine_config.work_dir())
    proxies = base / "proxies"
    proxies.mkdir(parents=True, exist_ok=True)
    out = proxies / "{}.mp4".format(asset_id)
    ffmpeg.run_command(
        ["ffmpeg", "-y", "-i", str(source_path), "-vf", "scale=-2:540",
         "-c:v", "libx264", "-c:a", "aac", str(out)]
    )
    return str(out)


def qc_basic(output, preset=None, loudness_target=-14.0):
    """Run black/silence/loudness/resolution checks on *output*."""
    text = ffmpeg.run_command(
        ["ffmpeg", "-hide_banner", "-i", str(output),
         "-vf", "blackdetect=d=0.5:pix_th=0.10",
         "-af", "silencedetect=n=-50dB:d=0.5,ebur128", "-f", "null", "-"]
    )
    items = []
    if "black_start:" in text:
        items.append({"check": "blackdetect", "status": "fail",
                      "detail": "black interval detected in ffmpeg output"})
    else:
        items.append({"check": "blackdetect", "status": "pass",
                      "detail": "no black interval detected"})
    if "silence_start:" in text:
        items.append({"check": "silencedetect", "status": "warn",
                      "detail": "silence interval detected in ffmpeg output"})
    else:
        items.append({"check": "silencedetect", "status": "pass",
                      "detail": "no silence interval detected"})
    resolved = None
    if isinstance(preset, str):
        try:
            resolved = platforms.get_preset(preset)
        except KeyError:
            raise ValueError(
                "qc_basic: unknown preset '{}'; valid presets are {}".format(
                    preset, sorted(platforms.PLATFORMS))
            ) from None
    elif preset is not None:
        resolved = preset
    match = re.search(r"Stream #\S+:\S+: Video:[^\n]*?(\d+)x(\d+)", text)
    if not match:
        match = re.search(r"\b(\d+)x(\d+)\b", text)
    if resolved is None:
        items.append({"check": "duration_resolution", "status": "pass",
                      "detail": "no preset given; resolution not checked"})
    elif match and int(match.group(1)) == int(resolved.width) and int(match.group(2)) == int(resolved.height):
        items.append({"check": "duration_resolution", "status": "pass",
                      "detail": "{}x{} matches preset '{}'".format(match.group(1), match.group(2), resolved.name)})
    elif match:
        items.append({"check": "duration_resolution", "status": "fail",
                      "detail": "reported {}x{} differs from preset '{}' {}x{}".format(
                          match.group(1), match.group(2), resolved.name, resolved.width, resolved.height)})
    else:
        items.append({"check": "duration_resolution", "status": "fail",
                      "detail": "no video resolution reported for preset '{}'".format(resolved.name)})
    loud_match = re.search(r"I:\s*(-?[\d.]+)\s*LUFS", text)
    if loud_match and abs(float(loud_match.group(1)) - float(loudness_target)) > 1.0:
        items.append({"check": "loudness", "status": "warn",
                      "detail": "integrated loudness {} LUFS differs from target {} LUFS by more than 1.0".format(
                          loud_match.group(1), loudness_target)})
    elif loud_match:
        items.append({"check": "loudness", "status": "pass",
                      "detail": "integrated loudness {} LUFS within 1.0 of target {} LUFS".format(
                          loud_match.group(1), loudness_target)})
    else:
        items.append({"check": "loudness", "status": "pass",
                      "detail": "no integrated loudness reported; loudness not checked"})
    statuses = [item["status"] for item in items]
    overall = "fail" if "fail" in statuses else "warn" if "warn" in statuses else "pass"
    return {"items": items, "overall": overall, "output": str(output)}
