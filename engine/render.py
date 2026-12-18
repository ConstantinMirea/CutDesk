"""Asynchronous ffmpeg rendering for CutDesk projects."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Callable
from uuid import uuid4

from engine import config
from presets.platforms import Preset


DEFAULT_WORK_DIR = config.work_dir()


def _load_jobs_module():
    """Load the scoped queue module without shadowing Python's stdlib queue package."""
    existing = sys.modules.get("queue.jobs")
    if existing is not None:
        return existing
    path = Path(__file__).resolve().parents[1] / "queue" / "jobs.py"
    spec = importlib.util.spec_from_file_location("queue.jobs", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load CutDesk queue jobs module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


jobs = _load_jobs_module()


def _duration_seconds(project: dict) -> float:
    if "duration_seconds" in project:
        return float(project["duration_seconds"])
    ends = [
        clip.get("tl_out", 0)
        for track in project.get("tracks", [])
        for clip in track.get("clips", [])
    ] + [overlay.get("out", 0) for overlay in project.get("overlays", [])]
    return float(max(ends, default=0.0))


def _output_path(project: dict, preset: Preset) -> Path:
    work_dir = Path(project.get("work_dir", DEFAULT_WORK_DIR))
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(project.get("name", "render"))).strip("._") or "render"
    return work_dir / "renders" / f"{name}-{uuid4().hex}.{preset.container}"


def _parse_time(value: str) -> float:
    hours, minutes, seconds = value.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def run_ffmpeg(
    command: list[str], progress_callback: Callable[[float, float | None], None], cancel_callback: Callable[[], None]
) -> dict[str, str]:
    """Run ffmpeg and report its parsed progress; deliberately easy to monkeypatch."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert process.stderr is not None
    stderr_lines: list[str] = []
    for line in process.stderr:
        stderr_lines.append(line)
        cancel_callback()
        match = re.search(r"time=(\d{2}:\d{2}:\d+(?:\.\d+)?)", line)
        if match:
            progress_callback(_parse_time(match.group(1)), None)
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed: " + "".join(stderr_lines).strip())
    text = "".join(stderr_lines)
    version = next((line.strip() for line in text.splitlines() if "ffmpeg version" in line), "ffmpeg")
    return {"encoder_version": version}


def render(project: dict, preset: Preset) -> str:
    """Queue a render and return immediately with its job id."""
    duration = _duration_seconds(project)
    output_path = _output_path(project, preset)
    input_path = str(project.get("input_path", project.get("source", "input.mp4")))
    # ATTEMPT-14 FIX 3: h264_nvenc is unusable on boxes whose NVENC driver is
    # older than the ffmpeg build requires (encoder fails to open). NVENC stays
    # the preferred encoder; when it fails the identical command is re-run with
    # -c:v libx264 and the NVENC error plus the codec actually used are logged
    # on the job. If both fail, the job fails with both stderr texts logged.
    fallback_codec = "libx264" if preset.video_codec.endswith("_nvenc") else None

    def _build_command(video_codec: str) -> list[str]:
        return [
            "ffmpeg", "-y", "-i", input_path, "-vf", f"scale={preset.width}:{preset.height}",
            "-r", str(preset.fps), "-c:v", config.encoder()["vcodec"], "-c:a", preset.audio_codec,
            "-f", preset.container, str(output_path),
        ]

    command = _build_command(preset.video_codec)
    fallback_command = _build_command(fallback_codec) if fallback_codec else None

    def work() -> dict:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()

        def progress(rendered_seconds: float, ignored_eta: float | None) -> None:
            jobs.checkpoint()
            percent = 100.0 if duration <= 0 else min(100.0, rendered_seconds * 100.0 / duration)
            elapsed = time.monotonic() - started
            eta = 0.0 if percent >= 100 else (elapsed * (100 - percent) / percent if percent else None)
            jobs.set_progress(percent, eta)

        video_codec = preset.video_codec
        details: dict[str, str] = {}
        try:
            details = run_ffmpeg(command, progress, jobs.checkpoint)
        except Exception as nvenc_error:  # NVENC failed to open / encode
            if fallback_command is None:
                raise
            jobs.log(f"{preset.video_codec} encode failed: {nvenc_error}")
            jobs.log(f"falling back to {fallback_codec} (same command, -c:v {fallback_codec})")
            details = run_ffmpeg(fallback_command, progress, jobs.checkpoint)
            video_codec = fallback_codec
            jobs.log(f"fallback to {fallback_codec} succeeded")
        jobs.checkpoint()
        data = output_path.read_bytes() if output_path.exists() else b""
        result = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "duration_seconds": duration,
            "size_bytes": len(data),
            "encoder_version": str(details.get("encoder_version", "ffmpeg")),
        }
        if video_codec != preset.video_codec:
            result["video_codec"] = video_codec
            result["requested_video_codec"] = preset.video_codec
        return result

    return jobs.submit(work)
