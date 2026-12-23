"""Real-ffmpeg tests for preview.render_range over a two-clip timeline.

Builds two 3 s solid-colour clips (red, then blue) with lavfi sources in a
tmp_path work dir, registers them as assets, and renders ranges through the
real engine.ffmpeg.run_command (no monkeypatching of the ffmpeg runner).
"""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine import preview as preview_module  # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


def _wait_done(job_id, timeout=180.0):
    from jobqueue import jobs as jobs_module

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = jobs_module.get_job(job_id)
        if job is not None and job.status in ("done", "failed", "cancelled"):
            return job
    raise AssertionError("job {} did not finish".format(job_id))


def _make_clip(work_dir, name, color):
    path = work_dir / name
    # A sine tone, not anullsrc silence: the plan's loudnorm measurement
    # pass cannot measure silent audio (input_i is -inf), so _plan_compose
    # would leave `measured` empty and the one-pass loudnorm fails on the
    # silent mix. Real, finite audio keeps the loudnorm pass measurable.
    result = subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i",
         "color=c={}:s=320x180:d=3:r=30".format(color),
         "-f", "lavfi", "-i", "sine=frequency=440:duration=3:sample_rate=48000",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
         "-shortest", str(path)],
        capture_output=True, timeout=180,
    )
    assert result.returncode == 0, result.stderr[-800:]
    return path


def _project(tmp_path):
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    from project import assets as assets_module

    entries = {}
    clips = []
    for index, (name, color, tl_in) in enumerate(
        [("clip-a.mp4", "red", 0.0), ("clip-b.mp4", "blue", 3.0)]
    ):
        path = _make_clip(work, name, color)
        entry = assets_module.register_asset(str(path), work_dir=str(work))
        asset_id = entry["asset_id"]
        entries[asset_id] = entry
        clips.append({
            "clip_id": "clip{}".format(index + 1),
            "asset_ref": asset_id,
            "src_in": 0.0,
            "src_out": 3.0,
            "tl_in": tl_in,
            "tl_out": tl_in + 3.0,
        })
    return {
        "name": "demo",
        "work_dir": str(work),
        "duration_seconds": 6.0,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": clips}],
        "overlays": [],
        "assets": entries,
    }


def _render(project, start, end):
    job_id = preview_module.render_range(project, start, end, "preview")
    assert isinstance(job_id, str) and job_id
    job = _wait_done(job_id)
    assert job.status == "done", getattr(job, "error", None) or job.output
    output = None
    if isinstance(job.output, dict):
        output = job.output.get("output") or job.output.get("output_path")
    assert output, "job finished without an output path: {!r}".format(job.output)
    return Path(output)


def _duration(path):
    result = subprocess.run(
        ["ffprobe", "-hide_banner", "-v", "error", "-show_entries",
         "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return float(result.stdout.strip())


def _frame_rgb(path, t):
    result = subprocess.run(
        ["ffmpeg", "-y", "-ss", str(t), "-i", str(path), "-frames:v", "1",
         "-vf", "format=rgb24", "-f", "rawvideo", "-"],
        capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr[-800:]
    data = result.stdout
    assert len(data) % 3 == 0 and data, "no frame extracted at {}s".format(t)
    if len(data) < 1000:
        raise AssertionError("frame extracted at {}s is too small: {} bytes".format(t, len(data)))
    count = len(data) // 3
    red = sum(data[0::3]) / count
    blue = sum(data[2::3]) / count
    return red, blue


def test_range_inside_single_clip(tmp_path):
    project = _project(tmp_path)
    output = _render(project, 1.0, 2.5)
    assert output.is_file() and output.stat().st_size > 0
    assert abs(_duration(output) - 1.5) <= 0.25


def test_range_across_two_clips(tmp_path):
    project = _project(tmp_path)
    output = _render(project, 2.0, 4.0)
    assert abs(_duration(output) - 2.0) <= 0.25
    first_red, first_blue = _frame_rgb(output, 0.1)
    assert first_red > first_blue + 30, (first_red, first_blue)
    last_red, last_blue = _frame_rgb(output, 1.9)
    assert last_blue > last_red + 30, (last_red, last_blue)


def test_range_starts_at_zero(tmp_path):
    project = _project(tmp_path)
    output = _render(project, 0.0, 1.0)
    assert abs(_duration(output) - 1.0) <= 0.25


def test_out_of_range_rejected(tmp_path):
    project = _project(tmp_path)
    for start, end in ((-0.5, 1.0), (2.0, 2.0), (3.0, 2.0), (0.0, 6.5)):
        with pytest.raises(ValueError) as excinfo:
            preview_module.render_range(project, start, end, "preview")
        assert "outside the timeline" in str(excinfo.value)
