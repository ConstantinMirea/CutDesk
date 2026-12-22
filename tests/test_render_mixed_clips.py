"""A1966: mixed-size and still-image rendering through real ffmpeg.

Generates inputs with ffmpeg lavfi, builds a render plan with the ``preview``
preset (540x960, 30 fps, libx264, aac) and probes the rendered mp4 for video
size, audio presence and duration. Skipped when ffmpeg is absent.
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

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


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


def _video_asset(path, duration, width, height, fps=30.0, with_audio=True):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {
            "duration": float(duration), "width": width, "height": height, "fps": fps,
            "audio_codec": "aac" if with_audio else None,
            "audio_channels": 2 if with_audio else None,
        },
    }


def _image_asset(path):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {"duration": 0.04, "width": 300, "height": 200,
                  "audio_codec": None, "audio_channels": None},
    }


def _clip(clip_id, asset_ref, tl_in, duration, still=False):
    clip = {
        "clip_id": clip_id, "asset_ref": asset_ref, "src_in": 0.0,
        "src_out": duration, "tl_in": tl_in, "tl_out": tl_in + duration,
    }
    if still:
        clip["still"] = True
    return clip


def _project(clips, render_settings=None):
    return {
        "name": "demo", "preset": "preview", "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": clips}],
        "overlays": [], "asset_refs": [], "schema_version": 1,
        "render_settings": dict(render_settings or {"_no_logo": True}),
    }


def _render(tmp_path, isolated_config, project, assets):
    argv = compose.build_render_plan(
        project, get_preset("preview"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    output = tmp_path / "out.mp4"
    argv[-1] = str(output)
    result = subprocess.run(argv, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stderr[-1000:]
    return output


def _probe(path):
    if shutil.which("ffprobe") is not None:
        result = subprocess.run(
            ["ffprobe", "-hide_banner", "-v", "error", "-show_entries",
             "stream=codec_type,width,height", "-show_entries", "format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    result = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)],
                            capture_output=True, text=True, timeout=60)
    return {"_stderr": result.stderr}


def _assert_size_duration(data, width, height, low, high):
    if "_stderr" in data:
        assert f"{width}x{height}" in data["_stderr"]
        assert "Video:" in data["_stderr"] and "Audio:" in data["_stderr"]
        return
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    assert video is not None, data
    assert (video.get("width"), video.get("height")) == (width, height), data
    assert audio is not None, data
    duration = float(data["format"]["duration"])
    assert low <= duration <= high, duration


def _make_video(tmp_path, name, color, size, duration, fps=30.0):
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-y", "-f", "lavfi", "-i",
        f"color=c={color}:s={size}:d={duration:g}:r={fps:g}",
        "-f", "lavfi", "-i",
        f"sine=frequency=440:duration={duration:g}:sample_rate=48000",
        "-shortest", "-c:v", "libx264", "-c:a", "aac"])


def _make_still(tmp_path, name="still.png"):
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=green:s=300x200:d=0.1",
        "-frames:v", "1"])


def test_mixed_clips_render_with_ffmpeg(tmp_path, isolated_config):
    landscape = _make_video(tmp_path, "landscape.mp4", "red", "320x240", 1.2)
    portrait = _make_video(tmp_path, "portrait.mp4", "blue", "180x320", 1.2, fps=24.0)
    still = _make_still(tmp_path)
    assets = {
        "land": _video_asset(landscape, 1.2, 320, 240),
        "port": _video_asset(portrait, 1.2, 180, 320, fps=24.0),
        "still": _image_asset(still),
    }
    project = _project([
        _clip("c1", "land", 0.0, 1.2),
        _clip("c2", "port", 1.2, 1.2),
        _clip("c3", "still", 2.4, 1.2, still=True),
    ])
    output = _render(tmp_path, isolated_config, project, assets)
    _assert_size_duration(_probe(output), 540, 960, 2.5, 4.0)


def test_still_image_loops_for_clip_length(tmp_path, isolated_config):
    still = _make_still(tmp_path)
    assets = {"still": _image_asset(still)}
    project = _project([_clip("c1", "still", 0.0, 1.5, still=True)])
    output = _render(tmp_path, isolated_config, project, assets)
    _assert_size_duration(_probe(output), 540, 960, 1.2, 1.9)


def test_matching_size_clips_render_as_before(tmp_path, isolated_config):
    first = _make_video(tmp_path, "first.mp4", "red", "540x960", 1.0)
    second = _make_video(tmp_path, "second.mp4", "blue", "540x960", 1.0)
    assets = {
        "a": _video_asset(first, 1.0, 540, 960),
        "b": _video_asset(second, 1.0, 540, 960),
    }
    project = _project([_clip("c1", "a", 0.0, 1.0), _clip("c2", "b", 1.0, 1.0)])
    output = _render(tmp_path, isolated_config, project, assets)
    _assert_size_duration(_probe(output), 540, 960, 1.6, 2.4)
