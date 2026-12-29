"""C551: real-render loudness-target tests (quiet mix, silent first asset, peak)."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg binary not available")

import engine.config as engine_config
import engine.render as render_module
from presets.platforms import get_preset

DURATION = 4.0


def _run_ffmpeg(*args):
    result = subprocess.run(["ffmpeg", "-y", *args], capture_output=True,
                            text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result


def _make_quiet_video(tmp_path, silent=False):
    path = tmp_path / "quiet.mp4"
    if silent:
        _run_ffmpeg(
            "-f", "lavfi", "-i", "testsrc2=duration=4:size=320x240:rate=10",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=4",
            "-map", "0:v", "-map", "1:a",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(path))
    else:
        _run_ffmpeg(
            "-f", "lavfi", "-i", "testsrc2=duration=4:size=320x240:rate=10",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4:sample_rate=48000",
            "-filter_complex", "[1:a]volume=-30dB[aout]",
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(path))
    return path


def _make_music(tmp_path):
    path = tmp_path / "music.mp3"
    _run_ffmpeg(
        "-f", "lavfi", "-i", "sine=frequency=220:duration=4:sample_rate=48000",
        "-af", "volume=-34dB", "-c:a", "libmp3lame", str(path))
    return path


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _project(tmp_path, video, music, name):
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    video_digest = _sha(video)
    music_digest = _sha(music)
    return {
        "name": name, "project_id": name, "duration_seconds": DURATION,
        "work_dir": str(work_dir),
        "render_settings": {"loudness": {"target_integrated_lufs": -14.0,
                                         "target_true_peak_dbtp": -1.0}},
        "tracks": [
            {"track_id": "v0", "kind": "video", "clips": [{
                "clip_id": "clip1", "asset_ref": video_digest,
                "src_in": 0.0, "src_out": DURATION, "tl_in": 0.0, "tl_out": DURATION}]},
            {"track_id": "m0", "kind": "music", "clips": [{
                "clip_id": "music1", "asset_ref": music_digest,
                "src_in": 0.0, "src_out": DURATION, "tl_in": 0.0, "tl_out": DURATION,
                "volume_keyframes": [[0.0, -6.0], [2.0, -2.0], [4.0, -6.0]],
                "fade_in_s": 0.5, "fade_out_s": 1.0}]},
        ],
        "assets": {
            video_digest: {"path": str(video), "sha256": video_digest,
                           "probe": {"duration": DURATION, "width": 320, "height": 240,
                                     "audio_codec": "aac", "audio_channels": 2}},
            music_digest: {"path": str(music), "sha256": music_digest,
                           "probe": {"duration": DURATION, "audio_codec": "mp3",
                                     "audio_channels": 2}},
        },
    }
@pytest.fixture(autouse=True)
def _tmp_render_config(monkeypatch, tmp_path):
    real_config_path = engine_config.CONFIG_PATH
    real_local_config_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    for _owner, _attr in (
            (render_module, "config"),
            (getattr(render_module, "compose", None), "engine_config"),
            (getattr(render_module, "gpu_lock", None), "config"),
    ):
        if _owner is not None and hasattr(_owner, _attr):
            monkeypatch.setattr(_owner, _attr, engine_config)
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    (tmp_path / "config.toml").write_text(
        '[encoder]\nprefer = "libx264"\nallow_cpu_fallback = true\n'
        f"[paths]\nwork_dir = '{tmp_path}'\noutput_dir = '{tmp_path / 'renders'}'\n",
        encoding="utf-8")
    engine_config.reload()
    yield
    engine_config.CONFIG_PATH = real_config_path
    engine_config.LOCAL_CONFIG_PATH = real_local_config_path
    engine_config.reload()


def _wait(job_id, timeout=300.0):
    deadline = time.monotonic() + timeout
    job = None
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.05)
    raise AssertionError("render did not finish")


def _measure(path):
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
         "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    # ffmpeg prints the summary values on the following line:
    # "Integrated loudness:\n    I: -23.0 LUFS" / "True peak:\n    Peak: -1.2 dBTP".
    def _last(pattern):
        found = None
        for match in re.finditer(pattern, result.stderr):
            found = match.group(1)
        return found
    integrated = _last(r"Integrated loudness:[ \t]*(?:\n[ \t]*I:[ \t]*)?(-inf|-?[0-9.]+)")
    true_peak = _last(r"True peak:[ \t]*(?:\n[ \t]*Peak:[ \t]*)?(-inf|-?[0-9.]+)")
    assert integrated is not None and not integrated.startswith("-inf"), result.stderr
    return float(integrated), float(true_peak)


def _render(tmp_path, video, music, name):
    job_id = render_module.render(_project(tmp_path, video, music, name),
                                  get_preset("reels"))
    job = _wait(job_id)
    assert job.status == "done", getattr(job, "error", None)
    output = Path(job.output["output_path"])
    assert output.exists() and output.stat().st_size > 0
    return output


def test_export_hits_saved_minus_14_lufs(tmp_path):
    output = _render(tmp_path, _make_quiet_video(tmp_path), _make_music(tmp_path),
                     "c551-quiet")
    measured_i, _peak = _measure(output)
    assert abs(measured_i - (-14.0)) <= 1.0, measured_i
    sidecar = json.loads(Path(str(output) + ".render.json").read_text(encoding="utf-8"))
    assert abs(sidecar["loudness"]["output_integrated_lufs"] - (-14.0)) <= 1.0
    assert sidecar["loudness"]["target_integrated_lufs"] == -14.0
    assert sidecar["loudness"]["silent"] is False


def test_silent_first_asset_does_not_break_loudness(tmp_path):
    output = _render(tmp_path, _make_quiet_video(tmp_path, silent=True),
                     _make_music(tmp_path), "c551-silent-first")
    measured_i, _peak = _measure(output)
    assert abs(measured_i - (-14.0)) <= 1.0, measured_i


def test_true_peak_not_above_minus_1(tmp_path):
    output = _render(tmp_path, _make_quiet_video(tmp_path), _make_music(tmp_path),
                     "c551-peak")
    _measured_i, peak = _measure(output)
    assert peak <= -1.0, peak


