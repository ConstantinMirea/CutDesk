"""A2021: zooming a video clip with ken_burns must end at the clip duration.

A zoompan with ``d=<clip frames>`` emits ``d`` output pictures per input
picture, so a 2 s video clip rendered through the kenburns leg became
2 s x 60 frames, i.e. 120 s. Video clips now get ``d=1`` (one output
picture per input picture) while stills keep ``d=<frames>`` for the single
looped input picture. The render tests use the real
``visual.kenburns.ken_burns`` and ``engine.compose.build_render_plan`` and
run the real ffmpeg on lavfi-made clips; the duration check probes the
picture stream itself, not only the file length.
"""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.compose as compose
from engine import config as engine_config
from presets.platforms import get_preset
from visual.kenburns import ken_burns

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


@pytest.fixture
def isolated_config(monkeypatch, tmp_path):
    (tmp_path / "config.toml").write_text(
        '[encoder]\nprefer = "libx264"\nallow_cpu_fallback = true\n', encoding="utf-8"
    )
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(compose, "load_brand_manifest", lambda *args, **kwargs: None)
    engine_config.reload()
    yield
    engine_config.reload()


def _lavfi(tmp_path, name, command):
    path = tmp_path / name
    result = subprocess.run(command + [str(path)], capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr[-800:]
    return path


def _video_asset(path, duration, width, height):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {
            "duration": float(duration), "width": width, "height": height, "fps": 30.0,
            "audio_codec": None, "audio_channels": None,
        },
    }


def _image_asset(path, width, height):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {
            "duration": 0.04, "width": width, "height": height,
            "audio_codec": None, "audio_channels": None,
        },
    }


def _make_video(tmp_path, duration=2.0):
    return _lavfi(tmp_path, "video.mp4", [
        "ffmpeg", "-y", "-f", "lavfi", "-i",
        f"testsrc=size=320x240:rate=30:duration={duration:g}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration:g}:sample_rate=48000",
        "-shortest", "-c:v", "libx264", "-c:a", "aac",
    ])


def _make_still(tmp_path):
    return _lavfi(tmp_path, "still.png", [
        "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=green:s=320x240:d=0.1",
        "-frames:v", "1",
    ])


def _project(clip, asset_ref, render_settings):
    return {
        "name": "demo", "preset": "preview", "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": [clip]}],
        "overlays": [], "asset_refs": [], "schema_version": 1,
        "render_settings": dict(render_settings),
    }


def _render(tmp_path, project, assets):
    argv = compose.build_render_plan(
        project, get_preset("preview"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    output = tmp_path / "out.mp4"
    argv[-1] = str(output)
    result = subprocess.run(argv, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stderr[-1000:]
    return output


def _video_duration(path):
    result = subprocess.run(
        ["ffprobe", "-hide_banner", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    streams = json.loads(result.stdout).get("streams", [])
    assert streams, f"no video stream in {path}"
    assert streams[0].get("duration"), f"no video duration in {path}"
    return float(streams[0]["duration"])


def test_video_zoompan_uses_d1():
    video_clip = {
        "asset_ref": "v1", "src_in": 0.0, "src_out": 2.0,
        "probe": {"width": 320, "height": 240},
    }
    flt = ken_burns(video_clip, {"x": 0, "y": 0, "w": 320, "h": 240},
                    {"x": 10, "y": 10, "w": 160, "h": 120}, "linear", fps=30)
    assert "d=1" in flt
    assert "fps=30" in flt
    # A still keeps one zoompan run per clip frame.
    still_clip = dict(video_clip, still=True)
    flt = ken_burns(still_clip, {"x": 0, "y": 0, "w": 320, "h": 240},
                    {"x": 10, "y": 10, "w": 160, "h": 120}, "linear", fps=30)
    assert "d=60" in flt


def test_video_clip_zoom_ends_at_clip_duration(tmp_path, isolated_config):
    video = _make_video(tmp_path)
    clip = {"clip_id": "c1", "asset_ref": "v1", "src_in": 0.0, "src_out": 2.0,
            "tl_in": 0.0, "tl_out": 2.0}
    settings = {
        "_no_logo": True,
        "ken_burns": {"v1": {
            "start_rect": {"x": 0, "y": 0, "w": 320, "h": 240},
            "end_rect": {"x": 10, "y": 10, "w": 160, "h": 120},
            "ease": "linear",
        }},
    }
    output = _render(tmp_path, _project(clip, "v1", settings),
                     {"v1": _video_asset(video, 2.0, 320, 240)})
    assert abs(_video_duration(output) - 2.0) <= 0.2


def test_still_clip_zoom_stays_2s(tmp_path, isolated_config):
    still = _make_still(tmp_path)
    clip = {"clip_id": "c1", "asset_ref": "s1", "src_in": 0.0, "src_out": 2.0,
            "tl_in": 0.0, "tl_out": 2.0, "still": True}
    settings = {
        "_no_logo": True,
        "ken_burns": {"s1": {
            "start_rect": {"x": 0, "y": 0, "w": 320, "h": 240},
            "end_rect": {"x": 10, "y": 10, "w": 160, "h": 120},
            "ease": "linear",
        }},
    }
    output = _render(tmp_path, _project(clip, "s1", settings),
                     {"s1": _image_asset(still, 320, 240)})
    assert abs(_video_duration(output) - 2.0) <= 0.2
