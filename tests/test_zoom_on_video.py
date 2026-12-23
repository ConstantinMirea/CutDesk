"""A2021: a ken_burns zoom on a video clip must end at the clip duration.

zoompan ``d`` is per input frame, so a video input fed ``d=<frames>`` would
emit ``frames * frames`` pictures. Video clips therefore get ``d=1`` (one
zoomed picture per source frame) and the compose leg is trimmed to the leg's
own frame count; stills keep ``d=<frames>`` but only their first picture
reaches zoompan (the ``-loop 1`` input repeats the image).

These tests call the real ``visual.kenburns.ken_burns`` and the real
``engine.compose.build_render_plan`` and render with real ffmpeg on lavfi-made
clips, then probe the video stream itself (not only the file length).
Skipped when ffmpeg is absent.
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
from visual.kenburns import ken_burns, still_clip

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


def _make_video(tmp_path, name="clip.mp4", duration=2.0, fps=30.0):
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-y", "-f", "lavfi", "-i",
        f"color=c=red:s=320x240:d={duration:g}:r={fps:g}",
        "-f", "lavfi", "-i",
        f"sine=frequency=440:duration={duration:g}:sample_rate=48000",
        "-shortest", "-c:v", "libx264", "-c:a", "aac",
    ])


def _make_still(tmp_path, name="still.png"):
    return _lavfi(tmp_path, name, [
        "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=green:s=320x240:d=0.1",
        "-frames:v", "1",
    ])


def _video_asset(path, duration):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {
            "duration": float(duration), "width": 320, "height": 240, "fps": 30.0,
            "audio_codec": "aac", "audio_channels": 2,
        },
    }


def _image_asset(path):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {"duration": 0.04, "width": 320, "height": 240,
                  "audio_codec": None, "audio_channels": None},
    }


def _clip(clip_id, asset_ref, duration=2.0, still=False):
    clip = {
        "clip_id": clip_id, "asset_ref": asset_ref, "src_in": 0.0,
        "src_out": duration, "tl_in": 0.0, "tl_out": duration,
    }
    if still:
        clip["still"] = True
    return clip


def _project(clips, render_settings):
    return {
        "name": "demo", "preset": "preview", "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": clips}],
        "overlays": [], "asset_refs": [], "schema_version": 1,
        "render_settings": dict(render_settings),
    }


_KEN_BURNS_SPEC = {
    "start_rect": {"x": 0, "y": 0, "w": 320, "h": 240},
    "end_rect": {"x": 80, "y": 60, "w": 160, "h": 120},
    "ease": "linear",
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


def _video_stream(path):
    """The video stream entry from ffprobe (the picture stream itself)."""
    result = subprocess.run(
        ["ffprobe", "-hide_banner", "-v", "error", "-show_entries",
         "stream=codec_type,duration,nb_frames,avg_frame_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    assert video is not None, data
    return video


def _video_duration(path):
    video = _video_stream(path)
    duration = float(video.get("duration") or 0)
    if duration:
        return duration
    nb_frames = int(video.get("nb_frames") or 0)
    rate = str(video.get("avg_frame_rate") or "0/1")
    num, _, den = rate.partition("/")
    fps = int(num) / int(den) if num.isdigit() and den.isdigit() and int(den) else 0
    assert nb_frames and fps, video
    return nb_frames / fps


def test_video_zoompan_uses_d1():
    video_clip = {
        "asset_ref": "a1", "src_in": 0.0, "src_out": 2.0,
        "probe": {"width": 1920, "height": 1080},
    }
    flt = ken_burns(video_clip, {"x": 0, "y": 0, "w": 960, "h": 540},
                    {"x": 10, "y": 10, "w": 480, "h": 270}, "linear",
                    output_size=(1920, 1080), fps=30)
    assert "d=1:" in flt
    assert "on/59" in flt  # the zoom path (denominator frames-1) is untouched

    still = still_clip("a1", 2.0)
    still["probe"] = {"width": 1920, "height": 1080}
    flt = ken_burns(still, {"x": 0, "y": 0, "w": 960, "h": 540},
                    {"x": 10, "y": 10, "w": 480, "h": 270}, "linear",
                    output_size=(1920, 1080), fps=30)
    assert "d=60:" in flt


def test_video_clip_zoom_ends_at_clip_duration(tmp_path, isolated_config):
    video = _make_video(tmp_path, duration=2.0)
    assets = {"vid": _video_asset(video, 2.0)}
    project = _project(
        [_clip("c1", "vid", 2.0)],
        {"_no_logo": True, "ken_burns": {"vid": dict(_KEN_BURNS_SPEC)}},
    )
    output = _render(tmp_path, isolated_config, project, assets)
    assert abs(_video_duration(output) - 2.0) <= 0.2
    nb_frames = int(_video_stream(output).get("nb_frames") or 0)
    if nb_frames:
        assert abs(nb_frames - 60) <= 1, nb_frames


def test_still_clip_zoom_stays_2s(tmp_path, isolated_config):
    still = _make_still(tmp_path)
    assets = {"still": _image_asset(still)}
    project = _project(
        [_clip("c1", "still", 2.0, still=True)],
        {"_no_logo": True, "ken_burns": {"still": dict(_KEN_BURNS_SPEC)}},
    )
    output = _render(tmp_path, isolated_config, project, assets)
    assert abs(_video_duration(output) - 2.0) <= 0.2
    nb_frames = int(_video_stream(output).get("nb_frames") or 0)
    if nb_frames:
        assert abs(nb_frames - 60) <= 1, nb_frames

@pytest.mark.parametrize("rate", [24, 30, 60])
def test_zoomed_video_keeps_its_length_at_any_source_rate(tmp_path, isolated_config, rate):
    video = _lavfi(tmp_path, "rate.mp4", [
        "ffmpeg", "-y", "-f", "lavfi", "-i", f"testsrc=duration=2:size=640x360:rate={rate}",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2:sample_rate=48000",
        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
    ])
    project = _project([_clip("c1", "vid", 2.0)], {"_no_logo": True, "ken_burns": {"vid": dict(_KEN_BURNS_SPEC)}})
    output = _render(tmp_path, isolated_config, project, {"vid": _video_asset(video, 2.0)})
    assert abs(_video_duration(output) - 2.0) <= 0.1


def test_zoomed_clip_joins_a_plain_clip(tmp_path, isolated_config):
    zoomed, plain = _make_video(tmp_path, duration=2.0), _lavfi(tmp_path, "plain.mp4", [
        "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=640x360:rate=24",
        "-f", "lavfi", "-i", "sine=frequency=660:duration=2:sample_rate=48000",
        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
    ])
    second = dict(_clip("c2", "plain", 2.0), tl_in=2.0, tl_out=4.0)
    project = _project([_clip("c1", "vid", 2.0), second], {"_no_logo": True, "ken_burns": {"vid": dict(_KEN_BURNS_SPEC)}})
    output = _render(tmp_path, isolated_config, project,
                     {"vid": _video_asset(zoomed, 2.0), "plain": _video_asset(plain, 2.0)})
    assert abs(_video_duration(output) - 4.0) <= 0.1
