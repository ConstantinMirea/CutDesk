"""C551: export hits the saved -14 LUFS target by measuring the final mix.

Real-render tests run the actual ffmpeg pipeline (skipped without ffmpeg) and
assert on the exported file itself. The identity monkeypatch on
``engine.compose.substitute_loudnorm`` makes the first pass a no-op, so only
the post-encode correction can bring a quiet mix to target - deleting that
loop, loosening its threshold or flipping its gain sign turns the test red.
"""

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

import engine.config as engine_config
import engine.render as render_module
from engine import compose
from presets.platforms import get_preset

from audio.loudness import gain_to_target_filter, measure_export_loudness


def _fake_result(stderr, stdout="", returncode=0):
    return type("Result", (), {"stderr": stderr, "stdout": stdout, "returncode": returncode})()


def _summary(integrated, peak):
    return (
        "[Parsed_ebur128_0 @ 0x55] Summary:\n"
        f"    Integrated loudness:\n"
        f"      I:         {integrated} LUFS\n"
        f"      True Peak:   {peak} dBFS\n"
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
    engine_config.CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.toml"
    engine_config.LOCAL_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.local.toml"
    engine_config.reload()


def _make_source(tmp_path, name, audio_args, audio_codec, video=True):
    out = tmp_path / name
    argv = ["ffmpeg", "-hide_banner", "-y", "-nostats"]
    if video:
        argv += ["-f", "lavfi", "-i", "testsrc2=duration=2:size=320x240:rate=10"]
    argv += ["-f", "lavfi", "-i", audio_args]
    if video:
        argv += ["-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p"]
    else:
        argv += ["-map", "0:a"]
    argv += ["-t", "2", "-c:a", audio_codec, str(out)]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return out


def _probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _wait_done(job_id, timeout=60):
    deadline = time.monotonic() + timeout
    job = None
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert job is not None and job.status == "done", getattr(job, "error", None)
    return job


def _sidecar(output_path):
    sidecar = Path(output_path).parent / (Path(output_path).name + ".render.json")
    assert sidecar.is_file(), f"missing sidecar {sidecar}"
    return json.loads(sidecar.read_text(encoding="utf-8"))


def _identity_loudnorm(argv, measured=None, integrated_lufs=None):
    return list(argv)


def _patch_identity(monkeypatch):
    monkeypatch.setattr(compose, "substitute_loudnorm", _identity_loudnorm)


def _measure_ebur128(path):
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af",
         "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    summary = result.stderr.rpartition("Summary:")[2]
    integrated = re.search(r"I:\s*(-?[\d.]+)\s*LUFS", summary)
    peak = re.search(r"Peak:\s*(-?[\d.]+)\s*dBFS", summary)
    assert integrated, result.stderr[-2000:]
    assert peak, result.stderr[-2000:]
    return float(integrated.group(1)), float(peak.group(1))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _project(tmp_path, video, music=None, loudness=None):
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    assets = {"video-asset": {"path": str(video), "sha256": _sha256(video),
                              "probe": {"duration": 2.0, "width": 320, "height": 240,
                                        "audio_codec": "aac", "audio_channels": 2}}}
    tracks = [{"track_id": "v0", "kind": "video", "clips": [
        {"clip_id": "clip1", "asset_ref": "video-asset", "src_in": 0.0, "src_out": 2.0,
         "tl_in": 0.0, "tl_out": 2.0}]}]
    if music is not None:
        assets["music-asset"] = {"path": str(music), "sha256": _sha256(music),
                                 "probe": {"duration": 2.0, "audio_codec": "mp3", "audio_channels": 2}}
        tracks.append({"track_id": "m0", "kind": "music", "clips": [
            {"clip_id": "clip2", "asset_ref": "music-asset", "src_in": 0.0, "src_out": 2.0,
             "tl_in": 0.0, "tl_out": 2.0}]})
    project = {"name": "c551 demo", "project_id": "c551-demo", "duration_seconds": 2,
               "work_dir": str(work_dir), "tracks": tracks, "assets": assets}
    if loudness is not None:
        project["render_settings"] = {"loudness": loudness}
    return project


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                    reason="ffmpeg/ffprobe binaries not available")
def test_export_hits_saved_minus_14_lufs(tmp_path, isolated_config, monkeypatch):
    _patch_identity(monkeypatch)
    video = _make_source(tmp_path, "clip.mp4",
                         "sine=frequency=440:duration=2:sample_rate=48000:volume=0.05", "aac")
    job = _wait_done(render_module.render(_project(tmp_path, video), get_preset("preview")))
    output = Path(job.output["output_path"])
    integrated, _peak = _measure_ebur128(output)
    assert abs(integrated - (-14.0)) <= 1.0, integrated
    loudness = _sidecar(output)["loudness"]
    assert loudness["target_integrated_lufs"] == -14.0
    assert loudness["silent"] is False
    assert loudness["output_integrated_lufs"] is not None
    assert abs(loudness["output_integrated_lufs"] - (-14.0)) <= 1.0
    assert loudness["output_true_peak_dbtp"] is not None


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                    reason="ffmpeg/ffprobe binaries not available")
def test_silent_first_asset_does_not_break_loudness(tmp_path, isolated_config, monkeypatch):
    _patch_identity(monkeypatch)
    video = _make_source(tmp_path, "clip.mp4",
                         "anullsrc=r=48000:cl=stereo:d=2", "aac")
    music = _make_source(tmp_path, "song.mp3",
                         "sine=frequency=440:duration=2:sample_rate=48000:volume=0.05",
                         "libmp3lame", video=False)
    job = _wait_done(render_module.render(
        _project(tmp_path, video, music=music), get_preset("preview")))
    output = Path(job.output["output_path"])
    integrated, _peak = _measure_ebur128(output)
    assert abs(integrated - (-14.0)) <= 1.0, integrated
    assert _sidecar(output)["loudness"]["silent"] is False


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                    reason="ffmpeg/ffprobe binaries not available")
def test_true_peak_not_above_minus_1(tmp_path, isolated_config, monkeypatch):
    _patch_identity(monkeypatch)
    video = _make_source(tmp_path, "clip.mp4",
                         "sine=frequency=440:duration=2:sample_rate=48000:volume=0.3", "aac")
    job = _wait_done(render_module.render(_project(tmp_path, video), get_preset("preview")))
    output = Path(job.output["output_path"])
    _integrated, peak = _measure_ebur128(output)
    assert peak <= -1.0, peak
    sidecar_peak = _sidecar(output)["loudness"]["output_true_peak_dbtp"]
    assert sidecar_peak is not None and sidecar_peak <= -1.0, sidecar_peak


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                    reason="ffmpeg/ffprobe binaries not available")
def test_silent_mix_left_untouched(tmp_path, isolated_config, monkeypatch):
    _patch_identity(monkeypatch)
    video = _make_source(tmp_path, "clip.mp4",
                         "anullsrc=r=48000:cl=stereo:d=2", "aac")
    job = _wait_done(render_module.render(_project(tmp_path, video), get_preset("preview")))
    output = Path(job.output["output_path"])
    loudness = _sidecar(output)["loudness"]
    assert loudness["silent"] is True
    assert loudness["output_integrated_lufs"] is None
    assert loudness["output_true_peak_dbtp"] is None
    assert loudness["target_integrated_lufs"] == -14.0
    assert output.is_file() and output.stat().st_size > 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                    reason="ffmpeg/ffprobe binaries not available")
def test_saved_target_and_peak_keys_in_sidecar(tmp_path, isolated_config, monkeypatch):
    _patch_identity(monkeypatch)
    video = _make_source(tmp_path, "clip.mp4",
                         "sine=frequency=440:duration=2:sample_rate=48000:volume=0.05", "aac")
    project = _project(tmp_path, video, loudness={
        "target_integrated_lufs": -16.0, "target_true_peak_dbtp": -2.0})
    job = _wait_done(render_module.render(project, get_preset("preview")))
    output = Path(job.output["output_path"])
    loudness = _sidecar(output)["loudness"]
    assert loudness["target_integrated_lufs"] == -16.0
    assert loudness["output_true_peak_dbtp"] is not None
    assert loudness["output_true_peak_dbtp"] <= -2.0, loudness["output_true_peak_dbtp"]
    integrated, _peak = _measure_ebur128(output)
    assert abs(integrated - (-16.0)) <= 1.0, integrated


def test_gain_to_target_filter_positive_and_negative_gain():
    assert gain_to_target_filter(16.0) == (
        "volume=16dB,alimiter=limit=" + f"{10 ** ((-1.0 - 0.1) / 20):g}" + ":level=false")
    assert gain_to_target_filter(-4.5) == (
        "volume=-4.5dB,alimiter=limit=" + f"{10 ** ((-1.0 - 0.1) / 20):g}" + ":level=false")
    assert gain_to_target_filter(3.0, true_peak_dbtp=-2.0) == (
        "volume=3dB,alimiter=limit=" + f"{10 ** ((-2.0 - 0.1) / 20):g}" + ":level=false")


def test_gain_to_target_filter_headroom_keeps_limit_below_peak():
    result = measure_export_loudness("unused.mp4", runner=lambda *a, **k: _fake_result(_summary("-14.0", "-1.2")))
    assert result == {"integrated_lufs": -14.0, "true_peak_dbtp": -1.2, "silent": False}
    assert float(gain_to_target_filter(10.0).split("limit=")[1].split(":")[0]) < 10 ** (-1.0 / 20)


def test_measure_export_loudness_last_summary_block_wins():
    stderr = _summary("-30.0", "-5.0") + _summary("-14.0", "-1.2")
    result = measure_export_loudness("unused.mp4", runner=lambda *a, **k: _fake_result(stderr))
    assert result == {"integrated_lufs": -14.0, "true_peak_dbtp": -1.2, "silent": False}


def test_measure_export_loudness_inf_is_silent():
    result = measure_export_loudness(
        "unused.mp4", runner=lambda *a, **k: _fake_result(_summary("-inf", "-inf")))
    assert result == {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}


def test_measure_export_loudness_runner_exception_is_silent():
    def raising(*args, **kwargs):
        raise RuntimeError("boom")

    result = measure_export_loudness("unused.mp4", runner=raising)
    assert result == {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}


def test_measure_loudness_pass_inf_input_i_returns_empty():
    def fake_inf(command, **kwargs):
        return _fake_result('{"input_i": "-inf", "input_tp": "-inf", "input_lra": "inf", '
                            '"input_thresh": "-inf", "target_offset": "inf"}')

    def fake_float_inf(command, **kwargs):
        return _fake_result('{"input_i": "inf", "input_tp": "0", "input_lra": "11.0", '
                            '"input_thresh": "-24.0", "target_offset": "0.0"}')

    def fake_nan(command, **kwargs):
        return _fake_result('{"input_i": "NaN", "input_tp": "-1.0", "input_lra": "11.0", '
                            '"input_thresh": "-24.0", "target_offset": "0.0"}')

    assert compose.measure_loudness_pass([], "mix.wav", runner=fake_inf) == {}
    assert compose.measure_loudness_pass([], "mix.wav", runner=fake_float_inf) == {}
    assert compose.measure_loudness_pass([], "mix.wav", runner=fake_nan) == {}


def test_measure_loudness_pass_finite_measurement_passes_through():
    def fake(command, **kwargs):
        return _fake_result('{"input_i": "-30.0", "input_tp": "-12.0", "input_lra": "8.0", '
                            '"input_thresh": "-40.0", "target_offset": 16.0}')

    measured = compose.measure_loudness_pass([], "mix.wav", runner=fake)
    assert measured["input_i"] == -30.0
    assert measured["target_offset"] == 16.0


def test_measure_loudness_pass_runner_error_returns_empty():
    def raising(*args, **kwargs):
        raise RuntimeError("boom")

    assert compose.measure_loudness_pass([], "mix.wav", runner=raising) == {}


def test_project_true_peak_target_default_and_saved():
    assert compose._project_true_peak_target({"project": {}}) == -1.0
    assert compose._project_true_peak_target({"project": {"render_settings": {
        "loudness": {"target_true_peak_dbtp": -2.0}}}}) == -2.0
