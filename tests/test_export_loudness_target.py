import hashlib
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
from audio.loudness import gain_to_target_filter, measure_export_loudness
from engine import compose
from presets.platforms import get_preset

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe binaries not available",
)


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
        f"[paths]\nwork_dir = '{tmp_path}'\noutput_dir = '{tmp_path / 'renders'}\n",
        encoding="utf-8",
    )
    engine_config.reload()
    yield
    engine_config.CONFIG_PATH = real_config_path
    engine_config.LOCAL_CONFIG_PATH = real_local_config_path
    engine_config.reload()


def _run_ffmpeg(*args):
    result = subprocess.run(["ffmpeg", "-y", *args], capture_output=True,
                            text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result


def _make_source(tmp_path, name, source, kind):
    """Render a lavfi source to a real media file and return (path, probe)."""
    path = tmp_path / name
    if kind == "video":
        _run_ffmpeg(
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=2",
            "-f", "lavfi", "-i", source,
            "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(path))
        probe = {"duration": 2.0, "width": 320, "height": 240,
                 "audio_codec": "aac", "audio_channels": 2}
    else:
        _run_ffmpeg("-f", "lavfi", "-i", source, "-c:a", "libmp3lame", str(path))
        probe = {"duration": 2.0, "audio_codec": "mp3", "audio_channels": 2}
    return path, probe


def _project(tmp_path, video, video_probe, music=None, music_probe=None, loudness=None):
    assets = {
        "video-asset": {"path": str(video), "probe": dict(video_probe),
                        "sha256": hashlib.sha256(video.read_bytes()).hexdigest()},
    }
    tracks = [{"track_id": "v0", "kind": "video", "clips": [{
        "clip_id": "clip1", "asset_ref": "video-asset",
        "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}]}]
    if music is not None:
        assets["music-asset"] = {"path": str(music), "probe": dict(music_probe),
                                 "sha256": hashlib.sha256(music.read_bytes()).hexdigest()}
        tracks.append({"track_id": "m0", "kind": "music", "clips": [{
            "clip_id": "clip2", "asset_ref": "music-asset",
            "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}]})
    project = {
        "name": "loudness", "duration_seconds": 2, "work_dir": str(tmp_path),
        "tracks": tracks, "assets": assets,
    }
    if loudness is not None:
        project["render_settings"] = {"loudness": loudness}
    return project


def _wait_for_terminal(job_id):
    deadline = time.monotonic() + 120
    job = None
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.05)
    raise AssertionError("render did not finish")


def _render(project, monkeypatch):
    """Render through engine.render with substitute_loudnorm identity."""
    monkeypatch.setattr(render_module.compose, "substitute_loudnorm",
                        lambda argv, measured, integrated_lufs=None: list(argv))
    job_id = render_module.render(project, get_preset("preview"))
    assert isinstance(job_id, str) and job_id
    job = _wait_for_terminal(job_id)
    assert job.status == "done", getattr(job, "error", None) or job.output
    output = Path(job.output["output_path"])
    sidecar = json.loads((output.parent / (output.name + ".render.json")).read_text(encoding="utf-8"))
    return output, sidecar


def _measure(path):
    return measure_export_loudness(path)


def test_export_hits_saved_minus_14_lufs(tmp_path, monkeypatch):
    video, probe = _make_source(
        tmp_path, "clip.mp4",
        "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05", "video")
    output, sidecar = _render(_project(tmp_path, video, probe), monkeypatch)
    measured = _measure(output)
    assert not measured["silent"], measured
    assert abs(measured["integrated_lufs"] - (-14.0)) <= 1.0, measured
    loudness = sidecar["loudness"]
    assert loudness.get("output_integrated_lufs") is not None
    assert abs(loudness["output_integrated_lufs"] - (-14.0)) <= 1.0, loudness
    assert loudness.get("target_integrated_lufs") == -14.0
    assert loudness.get("silent") is False


def test_silent_first_asset_does_not_break_loudness(tmp_path, monkeypatch):
    video, probe = _make_source(
        tmp_path, "clip.mp4", "anullsrc=r=48000:cl=stereo:d=2", "video")
    music, music_probe = _make_source(
        tmp_path, "song.mp3",
        "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05", "music")
    output, _sidecar = _render(
        _project(tmp_path, video, probe, music, music_probe), monkeypatch)
    measured = _measure(output)
    assert not measured["silent"], measured
    assert abs(measured["integrated_lufs"] - (-14.0)) <= 1.0, measured


def test_true_peak_not_above_minus_1(tmp_path, monkeypatch):
    video, probe = _make_source(
        tmp_path, "clip.mp4",
        "sine=frequency=440:duration=2:sample_rate=48000,volume=0.3", "video")
    output, _sidecar = _render(_project(tmp_path, video, probe), monkeypatch)
    measured = _measure(output)
    assert not measured["silent"], measured
    assert measured["true_peak_dbtp"] is not None, measured
    assert measured["true_peak_dbtp"] <= -1.0, measured


def test_silent_mix_left_untouched(tmp_path, monkeypatch):
    video, probe = _make_source(
        tmp_path, "clip.mp4", "anullsrc=r=48000:cl=stereo:d=2", "video")
    before = video.read_bytes()
    output, sidecar = _render(_project(tmp_path, video, probe), monkeypatch)
    loudness = sidecar["loudness"]
    assert loudness.get("silent") is True, loudness
    assert loudness.get("output_integrated_lufs") is None, loudness
    assert loudness.get("output_true_peak_dbtp") is None, loudness
    assert output.read_bytes() != before


def test_saved_target_and_peak_keys_in_sidecar(tmp_path, monkeypatch):
    video, probe = _make_source(
        tmp_path, "clip.mp4",
        "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05", "video")
    loudness = {"target_integrated_lufs": -16.0, "target_true_peak_dbtp": -2.0}
    output, sidecar = _render(
        _project(tmp_path, video, probe, loudness=loudness), monkeypatch)
    data = sidecar["loudness"]
    for key in ("output_integrated_lufs", "output_true_peak_dbtp",
                "target_integrated_lufs", "silent"):
        assert key in data, data
    assert data["target_integrated_lufs"] == -16.0
    assert "input_i" in data, data
    assert abs(data["output_integrated_lufs"] - (-16.0)) <= 1.0, data
    assert data["silent"] is False, data
    if data.get("output_true_peak_dbtp") is not None:
        assert data["output_true_peak_dbtp"] <= -2.0 + 0.5, data


# ---------------------------------------------------------------------------
# Unit tests: helpers and finite-measurement guards (fake runners only).
# ---------------------------------------------------------------------------

def _limit(peak):
    return f"{10.0 ** ((peak - 0.1) / 20.0):.6f}"


def test_gain_to_target_filter_sign_and_headroom():
    assert gain_to_target_filter(3.0, -1.0) == f"volume=3dB,alimiter=limit={_limit(-1.0)}:level=false"
    assert gain_to_target_filter(-2.5, -1.0) == f"volume=-2.5dB,alimiter=limit={_limit(-1.0)}:level=false"
    assert gain_to_target_filter(0.0, -2.0) == f"volume=0dB,alimiter=limit={_limit(-2.0)}:level=false"
    assert gain_to_target_filter(1.0, 0.0) == f"volume=1dB,alimiter=limit={_limit(0.0)}:level=false"
    assert gain_to_target_filter(0.0, -1.0).startswith("volume=0dB")


def _ebur128_block(integrated, peak):
    return (
        "[Parsed_ebur128_0 @ 0x55] Summary:\n"
        f"    Integrated loudness:\n      I:         {integrated} LUFS\n"
        "    Loudness range: \n      LRA:         1.0 LU\n"
        "    Threshold: \n      Threshold: -35.0 LUFS\n      Offset: -0.5 LU\n"
        "    True Peak: \n      Peak:      -1.2 dBTP\n"
        f"      True peak:   {peak} dBTP\n"
    )


def test_measure_export_loudness_last_summary_block_wins():
    def fake(command, **kwargs):
        return type("Result", (), {"stderr": _ebur128_block("-30.0", "-6.0") + _ebur128_block("-14.1", "-1.1")})()
    measured = measure_export_loudness("out.mp4", runner=fake)
    assert measured["integrated_lufs"] == -14.1
    assert measured["true_peak_dbtp"] == -1.1
    assert measured["silent"] is False


def test_measure_export_loudness_silent_inf():
    def fake(command, **kwargs):
        return type("Result", (), {"stderr": _ebur128_block("-inf", "-inf")})()
    measured = measure_export_loudness("out.mp4", runner=fake)
    assert measured["silent"] is True
    assert measured["integrated_lufs"] is None
    assert measured["true_peak_dbtp"] is None


def test_measure_export_loudness_runner_exception_is_silent():
    def boom(command, **kwargs):
        raise RuntimeError("ffmpeg missing")
    measured = measure_export_loudness("out.mp4", runner=boom)
    assert measured["silent"] is True
    assert measured["integrated_lufs"] is None
    assert measured["true_peak_dbtp"] is None


def _loudnorm_json(**overrides):
    payload = {"input_i": "-30.0", "input_tp": "-3.0", "input_lra": "1.0",
               "input_thresh": "-40.0", "target_offset": "16.0"}
    payload.update(overrides)
    text = json.dumps(payload)
    return type("Result", (), {"stderr": text, "returncode": 0})()


def test_measure_loudness_pass_returns_finite_measurement():
    def fake(command, **kwargs):
        return _loudnorm_json()
    measured = compose.measure_loudness_pass([], "mix.wav", runner=fake)
    assert measured["input_i"] == -30.0
    assert measured["target_offset"] == 16.0


def test_measure_loudness_pass_rejects_nonfinite():
    for overrides in ({"input_i": "-inf"}, {"input_i": "inf"},
                      {"input_tp": "inf"}, {"input_lra": "NaN"},
                      {"input_thresh": "-inf"}, {"target_offset": "inf"}):
        def fake(command, overrides=overrides, **kwargs):
            return _loudnorm_json(**overrides)
        assert compose.measure_loudness_pass([], "mix.wav", runner=fake) == {}, overrides
