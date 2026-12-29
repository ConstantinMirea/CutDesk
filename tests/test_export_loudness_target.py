"""C551: export hits the saved loudness target by measuring the final mix.

Unit tests use fake runners only. The five real-render tests build lavfi
sources with real ffmpeg, render through engine.render.render, and read the
<output>.render.json sidecar. The render tests monkeypatch
engine.compose.substitute_loudnorm to identity so only the post-encode
ebur128 correction can bring the output to the target.
"""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio.loudness import gain_to_target_filter, measure_export_loudness
from engine import compose
from engine import config as engine_config
from engine import render as render_module
from jobqueue import jobs as jobs_module
from presets.platforms import get_preset

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


# ---------------------------------------------------------------------------
# Unit tests (fake runners only)
# ---------------------------------------------------------------------------

def test_gain_to_target_filter_sign_and_headroom():
    assert gain_to_target_filter(2.0) == "volume=2dB,alimiter=limit=0.8912509381337456"
    assert gain_to_target_filter(-1.5) == "volume=-1.5dB,alimiter=limit=0.8912509381337456"
    # 0.1 dB headroom below the -1.0 dBTP default; -2.0 target -> 0.799...
    assert gain_to_target_filter(0.0, true_peak_dbtp=-2.0) == (
        "volume=0dB,alimiter=limit=0.7993167637778375"
    )


def _fake_result(stderr, returncode=0):
    return type("Result", (), {"stderr": stderr, "returncode": returncode})()


def _ebur128_block(integrated, peak, lra="-1.0"):
    return (
        "Parsed_ebur128_0  I:\t    %s LUFS\n"
        "Parsed_ebur128_0  LRA:\t   %s LU\n"
        "Parsed_ebur128_0  Peak:\t %s dBFS\n"
        "Parsed_ebur128_0  True Peak:\t %s dBFS\n" % (integrated, lra, peak, peak)
    )


def _ebur128_summary(integrated, peak):
    return (
        "Summary:\n"
        "Parsed_ebur128_0  I:\t    %s LUFS\n"
        "Parsed_ebur128_0  Peak:\t %s dBFS\n"
        "Parsed_ebur128_0  True Peak:\t %s dBFS\n" % (integrated, peak, peak)
    )


def test_measure_export_loudness_last_summary_block_wins():
    text = (
        _ebur128_block("-30.0", "-6.0")
        + _ebur128_summary("-20.0", "-3.0")
        + _ebur128_summary("-14.2", "-1.3")
    )
    result = measure_export_loudness("x.mp4", runner=lambda *a, **k: _fake_result(text))
    assert result == {"integrated_lufs": -14.2, "true_peak_dbtp": -1.3, "silent": False}


def test_measure_export_loudness_silent_inf():
    result = measure_export_loudness(
        "x.mp4", runner=lambda *a, **k: _fake_result(_ebur128_summary("-inf", "-inf"))
    )
    assert result == {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}


def test_measure_export_loudness_runner_exception_is_silent():
    def boom(*args, **kwargs):
        raise RuntimeError("ffmpeg gone")

    result = measure_export_loudness("x.mp4", runner=boom)
    assert result == {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}


def test_measure_loudness_pass_returns_empty_for_non_finite():
    for bad in (-math.inf, math.inf):
        def fake_runner(command, **kwargs):
            payload = {
                "input_i": str(bad), "input_tp": "-1.0", "input_lra": "11.0",
                "input_thresh": "-24.0", "target_offset": "0.0",
            }
            return _fake_result(json.dumps(payload))

        assert compose.measure_loudness_pass(["ffmpeg"], "in.wav", runner=fake_runner) == {}
        assert compose.measure_loudness_pass(
            ["ffmpeg"], "in.wav", runner=lambda *a, **k: _fake_result("no json")
        ) == {}


def test_measure_loudness_pass_returns_finite_measurement():
    def fake_runner(command, **kwargs):
        payload = {
            "input_i": "-28.0", "input_tp": "-3.0", "input_lra": "11.0",
            "input_thresh": "-38.0", "target_offset": "2.0",
        }
        return _fake_result(json.dumps(payload))

    measured = compose.measure_loudness_pass(["ffmpeg"], "in.wav", runner=fake_runner)
    assert measured["input_i"] == -28.0
    assert measured["input_tp"] == -3.0
    assert measured["target_offset"] == 2.0


# ---------------------------------------------------------------------------
# Real-render helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def isolated_config(monkeypatch, tmp_path):
    (tmp_path / "config.toml").write_text(
        '[encoder]\nprefer = "libx264"\nallow_cpu_fallback = true\n', encoding="utf-8"
    )
    real_config_path = engine_config.CONFIG_PATH
    real_local_config_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(compose, "load_brand_manifest", lambda *args, **kwargs: None)
    engine_config.reload()
    yield
    engine_config.CONFIG_PATH = real_config_path
    engine_config.LOCAL_CONFIG_PATH = real_local_config_path
    engine_config.reload()


def _run_ffmpeg(*args):
    result = subprocess.run(["ffmpeg", "-y", *args], capture_output=True,
                            text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    return result


def _make_source(tmp_path, name, source):
    """Render a 2 s lavfi source; *source* is the -f lavfi -i argument."""
    path = tmp_path / name
    if name.endswith(".mp3"):
        _run_ffmpeg("-f", "lavfi", "-i", source, "-c:a", "libmp3lame", str(path))
    else:
        _run_ffmpeg(
            "-f", "lavfi", "-i", source,
            "-f", "lavfi", "-i", "color=c=black:s=320x240:d=2:r=10",
            "-map", "0:a", "-map", "1:v", "-c:a", "aac", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-shortest", str(path),
        )
    return path


def _probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _project(tmp_path, video, music=None, loudness=None):
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    tracks = [{
        "track_id": "v0", "kind": "video",
        "clips": [{"clip_id": "clip1", "asset_ref": "video-asset",
                   "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}],
    }]
    assets = {
        "video-asset": {"path": str(video), "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                        "probe": {"duration": 2.0, "width": 320, "height": 240,
                                  "audio_codec": "aac", "audio_channels": 2}},
    }
    if music is not None:
        tracks.append({
            "track_id": "m0", "kind": "music",
            "clips": [{"clip_id": "clip2", "asset_ref": "music-asset",
                       "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}],
        })
        assets["music-asset"] = {
            "path": str(music), "sha256": hashlib.sha256(music.read_bytes()).hexdigest(),
            "probe": {"duration": 2.0, "audio_codec": "mp3", "audio_channels": 2},
        }
    render_settings = {}
    if loudness is not None:
        render_settings["loudness"] = dict(loudness)
    return {
        "name": "c551 demo", "project_id": "c551-demo",
        "duration_seconds": 2, "work_dir": str(work_dir),
        "tracks": tracks, "assets": assets, "render_settings": render_settings,
    }


def _wait_done(job_id, timeout=300.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = jobs_module.get_job(job_id)
        if job is not None and job.status in ("done", "failed", "cancelled"):
            return job
    raise AssertionError(f"job {job_id} did not finish")


def _render_and_sidecar(monkeypatch, project):
    monkeypatch.setattr(compose, "substitute_loudnorm", lambda argv, *a, **k: list(argv))
    job_id = render_module.render(project, get_preset("preview"))
    job = _wait_done(job_id)
    assert job.status == "done", getattr(job, "error", None)
    output = Path(job.output["output_path"])
    sidecar = Path(str(output) + ".render.json")
    assert sidecar.is_file(), f"sidecar missing for {output}"
    return output, json.loads(sidecar.read_text(encoding="utf-8"))


def _output_loudness(output):
    return measure_export_loudness(output)


# ---------------------------------------------------------------------------
# Real-render tests
# ---------------------------------------------------------------------------

def test_export_hits_saved_minus_14_lufs(tmp_path, isolated_config, monkeypatch):
    video = _make_source(
        tmp_path, "quiet.mp4",
        "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05")
    output, manifest = _render_and_sidecar(monkeypatch, _project(tmp_path, video))
    measured = _output_loudness(output)
    assert not measured["silent"]
    assert abs(measured["integrated_lufs"] - (-14.0)) <= 1.0
    assert abs(manifest["loudness"]["output_integrated_lufs"] - (-14.0)) <= 1.0


def test_silent_first_asset_does_not_break_loudness(tmp_path, isolated_config, monkeypatch):
    silent_video = _make_source(
        tmp_path, "silent.mp4", "anullsrc=r=48000:cl=stereo:d=2")
    music = _make_source(
        tmp_path, "music.mp3",
        "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05")
    output, _manifest = _render_and_sidecar(
        monkeypatch, _project(tmp_path, silent_video, music=music))
    measured = _output_loudness(output)
    assert not measured["silent"]
    assert abs(measured["integrated_lufs"] - (-14.0)) <= 1.0


def test_true_peak_not_above_minus_1(tmp_path, isolated_config, monkeypatch):
    video = _make_source(
        tmp_path, "loud.mp4",
        "sine=frequency=440:duration=2:sample_rate=48000,volume=0.3")
    output, _manifest = _render_and_sidecar(monkeypatch, _project(tmp_path, video))
    measured = _output_loudness(output)
    assert not measured["silent"]
    assert measured["true_peak_dbtp"] <= -1.0


def test_silent_mix_left_untouched(tmp_path, isolated_config, monkeypatch):
    silent_video = _make_source(
        tmp_path, "silent.mp4", "anullsrc=r=48000:cl=stereo:d=2")
    output, manifest = _render_and_sidecar(monkeypatch, _project(tmp_path, silent_video))
    assert manifest["loudness"]["silent"] is True
    assert manifest["loudness"]["output_integrated_lufs"] is None
    assert manifest["loudness"]["output_true_peak_dbtp"] is None


def test_saved_target_and_peak_keys_in_sidecar(tmp_path, isolated_config, monkeypatch):
    video = _make_source(
        tmp_path, "quiet.mp4",
        "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05")
    project = _project(
        tmp_path, video,
        loudness={"target_integrated_lufs": -16.0, "target_true_peak_dbtp": -2.0})
    output, manifest = _render_and_sidecar(monkeypatch, project)
    loudness = manifest["loudness"]
    assert "input_i" in loudness
    assert "input_tp" in loudness
    assert "input_lra" in loudness
    assert "input_thresh" in loudness
    assert "target_offset" in loudness
    assert loudness["target_integrated_lufs"] == -16.0
    assert loudness["silent"] is False
    assert abs(loudness["output_integrated_lufs"] - (-16.0)) <= 1.0
    measured = _output_loudness(output)
    assert measured["true_peak_dbtp"] <= -2.0
