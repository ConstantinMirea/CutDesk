"""A2021: zoom (Ken Burns) on a video clip must end at the clip duration.

Integration tests render real lavfi-made clips through
``engine.compose.build_render_plan`` with the real ffmpeg binary and probe
the output with ffprobe; the unit test calls ``visual.kenburns.ken_burns``
directly. No fake runner and no source grepping.
"""

import hashlib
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


def _run(command, timeout=180):
    result = subprocess.run(command, capture_output=True, timeout=timeout)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")[-1200:]
    return result


def _make_video(tmp_path, name="clip.mp4"):
    path = tmp_path / name
    _run([
        "ffmpeg", "-hide_banner", "-y",
        "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2:sample_rate=48000",
        "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(path),
    ])
    return path


def _make_still(tmp_path, name="still.png"):
    path = tmp_path / name
    _run([
        "ffmpeg", "-hide_banner", "-y", "-f", "lavfi", "-i",
        "color=c=red:s=640x360:d=0.1", "-frames:v", "1", str(path),
    ])
    return path


def _video_asset(path):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {"duration": 2.0, "width": 640, "height": 360, "fps": 30.0,
                  "audio_codec": "aac", "audio_channels": 2},
    }


def _image_asset(path):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {"duration": 0.04, "width": 640, "height": 360,
                  "audio_codec": None, "audio_channels": None},
    }


def _clip(clip_id, asset_ref, still=False):
    clip = {"clip_id": clip_id, "asset_ref": asset_ref, "src_in": 0.0,
            "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}
    if still:
        clip["still"] = True
    return clip


def _render(tmp_path, isolated_config, clips, assets, name="out.mp4"):
    project = {
        "name": "demo", "preset": "preview", "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": clips}],
        "overlays": [], "asset_refs": [], "schema_version": 1,
        "render_settings": {
            "_no_logo": True,
            "ken_burns": {
                "start_rect": {"x": 0, "y": 0, "w": 640, "h": 360},
                "end_rect": {"x": 80, "y": 45, "w": 480, "h": 270},
                "ease": "linear",
            },
        },
    }
    argv = compose.build_render_plan(
        project, get_preset("preview"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    output = tmp_path / name
    argv[-1] = str(output)
    _run(argv, timeout=300)
    return output


def _probe_duration(path):
    result = subprocess.run(
        ["ffprobe", "-hide_banner", "-v", "error", "-show_entries",
         "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return float(result.stdout.strip())


def test_video_clip_zoom_ends_at_clip_duration(tmp_path, isolated_config):
    video = _make_video(tmp_path)
    output = _render(tmp_path, isolated_config, [_clip("c1", "a1")],
                     {"a1": _video_asset(video)})
    assert abs(_probe_duration(output) - 2.0) <= 0.2


def test_still_clip_zoom_stays_2s(tmp_path, isolated_config):
    still = _make_still(tmp_path)
    output = _render(tmp_path, isolated_config, [_clip("c1", "a1", still=True)],
                     {"a1": _image_asset(still)}, name="still-out.mp4")
    assert abs(_probe_duration(output) - 2.0) <= 0.2


def test_video_zoompan_uses_d1():
    start = {"x": 0, "y": 0, "w": 640, "h": 360}
    end = {"x": 80, "y": 45, "w": 480, "h": 270}
    video_clip = {"asset_ref": "a1", "src_in": 0.0, "src_out": 2.0,
                  "probe": {"width": 640, "height": 360}}
    flt = ken_burns(video_clip, start, end, output_size=(540, 960), fps=30)
    assert "d=1:" in flt
    assert "d=60" not in flt
    # The eased `on` expression still runs over the clip: denominator is
    # frames - 1 = 59 for a 2 s clip at 30 fps.
    assert "on/59" in flt

    still = dict(video_clip, still=True)
    flt = ken_burns(still, start, end, output_size=(540, 960), fps=30)
    assert "d=60" in flt
    assert "on/59" in flt
