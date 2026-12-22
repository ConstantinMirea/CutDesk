"""A1966: mixed-size / still-image renders through the real ffmpeg.

Every test builds a project with ``engine.compose.build_render_plan``,
generates its inputs with ffmpeg lavfi in ``tmp_path``, runs the produced
argv and probes the output. Skipped when ffmpeg is not on PATH.
"""

import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.compose import build_render_plan  # noqa: E402
from presets.platforms import get_preset  # noqa: E402


def _require_ffmpeg():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")


def _run(cmd, timeout=180):
    result = subprocess.run(cmd, capture_output=True, timeout=timeout)
    assert result.returncode == 0, result.stderr[-800:]
    return result


def _make_video(tmp_path, name, width, height):
    path = tmp_path / name
    _run([
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate=30:duration=1",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1:sample_rate=48000",
        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(path),
    ])
    return path


def _make_png(tmp_path, name, width, height):
    path = tmp_path / name
    _run([
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:rate=30:duration=1",
        "-frames:v", "1", "-c:v", "png", str(path),
    ])
    return path


def _probe(path):
    probe = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    stderr = probe.stderr
    duration_match = re.search(
        r"Duration: (\d+):(\d+):(\d+\.\d+)", stderr)
    duration = (
        int(duration_match.group(1)) * 3600
        + int(duration_match.group(2)) * 60
        + float(duration_match.group(3))
        if duration_match else 0.0
    )
    video = re.search(
        r"Stream.*Video: (\w+).*?(\d+)x(\d+)", stderr)
    audio = re.search(r"Stream.*Audio: (\w+)", stderr)
    return {
        "duration": duration,
        "width": int(video.group(2)) if video else None,
        "height": int(video.group(3)) if video else None,
        "video_codec": video.group(1) if video else None,
        "audio_codec": audio.group(1) if audio else None,
    }


def _entry(path):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "probe": _probe(path),
    }


def _clip(clip_id, asset_ref, tl_in, tl_out, src_out):
    return {
        "clip_id": clip_id,
        "asset_ref": asset_ref,
        "src_in": 0.0,
        "src_out": src_out,
        "tl_in": tl_in,
        "tl_out": tl_out,
    }


def _project(clips, fit):
    project = {
        "name": "mixed",
        "preset": "preview",
        "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": clips}],
        "overlays": [],
        "asset_refs": [],
        "schema_version": 1,
        "render_settings": {"fit": fit},
    }
    project["_no_logo"] = True
    return project


def _render(project, assets, tmp_path):
    argv = build_render_plan(
        project, get_preset("preview"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    output = tmp_path / "out.mp4"
    argv[-1] = str(output)
    result = subprocess.run(argv, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stderr[-800:]
    return output


def _assert_output(output, lo, hi):
    probe = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(output)],
        capture_output=True, text=True, timeout=60,
    )
    stderr = probe.stderr
    assert "540x960" in stderr, stderr[-800:]
    assert "Video:" in stderr and "Audio:" in stderr, stderr[-800:]
    match = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", stderr)
    assert match, stderr[-800:]
    seconds = (
        int(match.group(1)) * 3600
        + int(match.group(2)) * 60
        + float(match.group(3))
    )
    assert lo <= seconds <= hi, f"duration {seconds} outside [{lo}, {hi}]"


def test_mixed_clips_render_with_ffmpeg(tmp_path):
    _require_ffmpeg()
    landscape = _make_video(tmp_path, "landscape.mp4", 320, 240)
    portrait = _make_video(tmp_path, "portrait.mp4", 180, 320)
    still = _make_png(tmp_path, "still.png", 300, 200)
    assets = {"land": _entry(landscape), "port": _entry(portrait),
              "still": _entry(still)}
    clips = [
        _clip("c1", "land", 0.0, 1.0, 1.0),
        _clip("c2", "port", 1.0, 2.0, 1.0),
        _clip("c3", "still", 2.0, 3.0, 1.0),
    ]
    output = _render(_project(clips, "blur-pad"), assets, tmp_path)
    _assert_output(output, 2.5, 4.0)


def test_still_image_loops_for_clip_length(tmp_path):
    _require_ffmpeg()
    still = _make_png(tmp_path, "still.png", 300, 200)
    assets = {"still": _entry(still)}
    # The PNG probe duration is the file's own (shorter) duration; the clip
    # must loop for its full 1.5 s timeline length regardless.
    clips = [_clip("c1", "still", 0.0, 1.5, 1.5)]
    output = _render(_project(clips, "pad"), assets, tmp_path)
    _assert_output(output, 1.2, 1.9)


def test_matching_size_clips_render_as_before(tmp_path):
    _require_ffmpeg()
    first = _make_video(tmp_path, "first.mp4", 540, 960)
    second = _make_video(tmp_path, "second.mp4", 540, 960)
    assets = {"first": _entry(first), "second": _entry(second)}
    clips = [
        _clip("c1", "first", 0.0, 1.0, 1.0),
        _clip("c2", "second", 1.0, 2.0, 1.0),
    ]
    output = _render(_project(clips, "crop"), assets, tmp_path)
    _assert_output(output, 1.6, 2.4)
