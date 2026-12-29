"""C551: export hits the saved loudness target by measuring the final mix."""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.config as engine_config
import engine.render as render_module
from presets.platforms import get_preset

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe are needed for real-render loudness tests",
)


def _run_ffmpeg(*args):
    result = subprocess.run(["ffmpeg", "-y", *args], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result


def _make_source(path, audio):
    """Generate a 2 s source: testsrc2 picture plus the given lavfi audio."""
    _run_ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=duration=2:size=320x240:rate=10",
        "-f", "lavfi", "-i", audio,
        "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(path),
    )


def _audio_source(path, audio):
    _run_ffmpeg("-f", "lavfi", "-i", audio, "-c:a", "libmp3lame", str(path))


def _project(tmp_path, video, music=None, loudness=None, name="loudness-demo"):
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    tracks = [{
        "track_id": "v0", "kind": "video",
        "clips": [{"clip_id": "clip1", "asset_ref": "video-asset",
                   "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}],
    }]
    assets = {
        "video-asset": {"path": str(video), "probe": {
            "duration": 2.0, "width": 320, "height": 240,
            "audio_codec": "aac", "audio_channels": 2}},
    }
    if music is not None:
        tracks.append({
            "track_id": "m0", "kind": "music",
            "clips": [{"clip_id": "clip2", "asset_ref": "music-asset",
                       "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}],
        })
        assets["music-asset"] = {"path": str(music), "probe": {
            "duration": 2.0, "audio_codec": "mp3", "audio_channels": 2}}
    project = {
        "name": name, "project_id": "loudness-demo", "duration_seconds": 2,
        "work_dir": str(work_dir), "tracks": tracks, "assets": assets,
        "_no_logo": True,
    }
    if loudness is not None:
        project["render_settings"] = {"loudness": dict(loudness)}
    return project


@pytest.fixture()
def _tmp_render_config(monkeypatch, tmp_path):
    work = tmp_path / "work"
    out = tmp_path / "renders"
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.toml").write_text(
        "[paths]\n"
        f"work_dir = '{str(work).replace(chr(92), '/')}'\n"
        f"output_dir = '{str(out).replace(chr(92), '/')}'\n"
        '[encoder]\nprefer = "libx264"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    for owner, attr in ((render_module, "config"),
                        (getattr(render_module, "compose", None), "engine_config"),
                        (getattr(render_module, "gpu_lock", None), "config")):
        if owner is not None and hasattr(owner, attr):
            monkeypatch.setattr(owner, attr, engine_config)
    engine_config.reload()
    yield tmp_path
    engine_config.reload()


def _wait(job_id):
    deadline = time.monotonic() + 60
    job = None
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError("render job did not finish")


def _render(project, preset_name="preview"):
    job = _wait(render_module.render(project, get_preset(preset_name)))
    assert job.status == "done", getattr(job, "error", None)
    output = Path(job.output["output_path"])
    sidecar = json.loads((output.parent / (output.name + ".render.json")).read_text(encoding="utf-8"))
    return output, sidecar


def _measure_export(path):
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
         "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    summary = result.stderr.rpartition("Summary:")[2]
    integrated = float(__import__("re").search(r"I:\s*(-?[\d.]+)\s*LUFS", summary).group(1))
    peak_match = __import__("re").search(r"Peak:\s*(-?[\d.]+)\s*dBFS", summary)
    return integrated, (float(peak_match.group(1)) if peak_match else None)


def test_export_hits_saved_minus_14_lufs(monkeypatch, _tmp_render_config):
    video = _tmp_render_config / "video.mp4"
    _make_source(video, "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05")

    def identity(argv, measured, **_kwargs):
        return list(argv)

    monkeypatch.setattr(render_module.compose, "substitute_loudnorm", identity)
    output, sidecar = _render(_project(_tmp_render_config, video))
    integrated, _peak = _measure_export(output)
    assert abs(integrated - (-14.0)) <= 1.0, integrated
    assert abs(sidecar["loudness"]["output_integrated_lufs"] - (-14.0)) <= 1.0
    assert sidecar["loudness"]["target_integrated_lufs"] == -14.0
    assert sidecar["loudness"]["silent"] is False


def test_silent_first_asset_does_not_break_loudness(_tmp_render_config):
    video = _tmp_render_config / "video.mp4"
    _make_source(video, "anullsrc=r=48000:cl=stereo:d=2")
    music = _tmp_render_config / "music.mp3"
    _audio_source(music, "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05")
    output, _sidecar = _render(_project(_tmp_render_config, video, music))
    integrated, _peak = _measure_export(output)
    assert abs(integrated - (-14.0)) <= 1.0, integrated


def test_true_peak_not_above_minus_1(_tmp_render_config):
    video = _tmp_render_config / "video.mp4"
    _make_source(video, "sine=frequency=440:duration=2:sample_rate=48000,volume=0.3")
    output, sidecar = _render(_project(_tmp_render_config, video))
    _integrated, peak = _measure_export(output)
    assert peak is not None
    assert peak <= -1.0, peak
    assert sidecar["loudness"]["output_true_peak_dbtp"] <= -1.0 + 0.01


def test_silent_mix_left_untouched(_tmp_render_config):
    video = _tmp_render_config / "video.mp4"
    _make_source(video, "anullsrc=r=48000:cl=stereo:d=2")
    output, sidecar = _render(_project(_tmp_render_config, video))
    loudness = sidecar["loudness"]
    assert loudness["silent"] is True
    assert loudness["output_integrated_lufs"] is None
    assert loudness["output_true_peak_dbtp"] is None


def test_saved_target_and_peak_keys_in_sidecar(_tmp_render_config):
    video = _tmp_render_config / "video.mp4"
    _make_source(video, "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05")
    project = _project(
        _tmp_render_config, video,
        loudness={"target_integrated_lufs": -16.0, "target_true_peak_dbtp": -2.0})
    output, sidecar = _render(project)
    loudness = sidecar["loudness"]
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset",
                "output_integrated_lufs", "output_true_peak_dbtp",
                "target_integrated_lufs", "silent"):
        assert key in loudness, key
    assert abs(loudness["output_integrated_lufs"] - (-16.0)) <= 1.0
    assert loudness["target_integrated_lufs"] == -16.0
    assert loudness["silent"] is False
    integrated, peak = _measure_export(output)
    assert abs(integrated - (-16.0)) <= 1.0
    assert peak <= -2.0 + 0.01


# ---------------------------------------------------------------------------
# Unit tests: mutation killers for the production helpers.
# ---------------------------------------------------------------------------

def test_gain_to_target_filter_sign_and_limiter():
    from audio.loudness import gain_to_target_filter

    assert "volume=14.5dB" in gain_to_target_filter(14.5)
    assert "volume=-3dB" in gain_to_target_filter(-3.0)
    expected_limit = f"{10 ** ((-1.0 - 0.1) / 20.0):g}"
    assert f"alimiter=limit={expected_limit}" in gain_to_target_filter(5.0)
    assert "volume=5dB" in gain_to_target_filter(5.0)


def test_gain_to_target_filter_true_peak_headroom():
    from audio.loudness import gain_to_target_filter

    expected_limit = f"{10 ** ((-2.0 - 0.1) / 20.0):g}"
    assert f"alimiter=limit={expected_limit}" in gain_to_target_filter(1.0, -2.0)
    # 0.0 headroom would give a different limit; ensure the 0.1 dB cap is used.
    assert f"alimiter=limit={10 ** (-2.0 / 20.0):g}" not in gain_to_target_filter(1.0, -2.0)


def _ebur_result(stderr):
    return type("Result", (), {"stderr": stderr, "stdout": "", "returncode": 0})()


def test_measure_export_loudness_last_summary_wins():
    from audio.loudness import measure_export_loudness

    stderr = (
        "Summary:\n"
        "I:         -30.0 LUFS\n"
        "True Peak:     -20.0 dBFS\n"
        "Summary:\n"
        "I:         -14.0 LUFS\n"
        "True Peak:      -1.0 dBFS\n"
    )
    report = measure_export_loudness("x.mp4", runner=lambda *a, **k: _ebur_result(stderr))
    assert report["integrated_lufs"] == -14.0
    assert report["true_peak_dbtp"] == -1.0
    assert report["silent"] is False


def test_measure_export_loudness_inf_is_silent():
    from audio.loudness import measure_export_loudness

    report = measure_export_loudness(
        "x.mp4", runner=lambda *a, **k: _ebur_result("Summary:\nI:        -inf LUFS\n"))
    assert report["integrated_lufs"] is None
    assert report["true_peak_dbtp"] is None
    assert report["silent"] is True


def test_measure_export_loudness_runner_exception_is_silent():
    from audio.loudness import measure_export_loudness

    def boom(*_args, **_kwargs):
        raise RuntimeError("ffmpeg missing")

    report = measure_export_loudness("x.mp4", runner=boom)
    assert report == {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}


def _loudnorm_result(values):
    payload = "{" + ",".join(f'"{k}":"{v}"' for k, v in values.items()) + "}"
    return type("Result", (), {"stderr": payload, "stdout": "", "returncode": 0})()


def test_measure_loudness_pass_returns_empty_for_minus_inf():
    from engine import compose

    def runner(*_args, **_kwargs):
        return _loudnorm_result({"input_i": "-inf", "input_tp": "-1.0",
                                 "input_lra": "11.0", "input_thresh": "-24.0",
                                 "target_offset": "0.0"})

    assert compose.measure_loudness_pass(["ffmpeg"], "mix.wav", runner=runner) == {}


def test_measure_loudness_pass_returns_empty_for_inf():
    from engine import compose

    def runner(*_args, **_kwargs):
        return _loudnorm_result({"input_i": "inf", "input_tp": "-1.0",
                                 "input_lra": "11.0", "input_thresh": "-24.0",
                                 "target_offset": "0.0"})

    assert compose.measure_loudness_pass(["ffmpeg"], "mix.wav", runner=runner) == {}


def test_measure_loudness_pass_returns_finite_measurement():
    from engine import compose

    def runner(*_args, **_kwargs):
        return _loudnorm_result({"input_i": "-30.0", "input_tp": "-20.0",
                                 "input_lra": "2.0", "input_thresh": "-40.0",
                                 "target_offset": "16.0"})

    measured = compose.measure_loudness_pass(["ffmpeg"], "mix.wav", runner=runner)
    assert measured["input_i"] == -30.0
    assert measured["target_offset"] == 16.0
