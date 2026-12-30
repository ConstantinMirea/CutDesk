"""C551: real-render loudness-target tests (quiet mix, silent first asset, peak)."""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.compose as compose_module
from audio import loudness as loudness_module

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


def _make_peaking_video(tmp_path):
    """Video whose embedded audio is -0.1 dB sine (peak near 0 dBTP).

    Its own integrated loudness sits near -14 LUFS, so mixing it with the
    quiet music keeps the mix within 0.5 LU of -14 while the peak stays
    above -1.0 dBTP. The brief's dry-run mix measured -14.1 LUFS / -0.1 dBTP.
    """
    path = tmp_path / "peaking.mp4"
    _run_ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=duration=4:size=320x240:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=4:sample_rate=48000",
        "-filter_complex", "[1:a]volume=-0.1dB[aout]",
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        "-shortest", str(path))
    return path


def _make_music(tmp_path, silent=False):
    path = tmp_path / "music.mp3"
    if silent:
        _run_ffmpeg(
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=4",
            "-c:a", "libmp3lame", str(path))
        return path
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


def _render_with_target(tmp_path, video, music, name, target_lufs, target_peak):
    project = _project(tmp_path, video, music, name)
    project["render_settings"]["loudness"]["target_integrated_lufs"] = target_lufs
    project["render_settings"]["loudness"]["target_true_peak_dbtp"] = target_peak
    job_id = render_module.render(project, get_preset("reels"))
    job = _wait(job_id)
    assert job.status == "done", getattr(job, "error", None)
    output = Path(job.output["output_path"])
    assert output.exists() and output.stat().st_size > 0
    return output


def test_export_hits_saved_minus_14_lufs(tmp_path, monkeypatch):
    # Neutralise the two-pass substitution so the first pass applies no
    # loudnorm at all: only the post-encode ebur128 correction loop in
    # engine/render.py work() can bring the quiet ~-30 LUFS mix within
    # 1.0 LU of -14.0. Deleting/neutering that loop turns this test red.
    def _identity(argv, measured, integrated_lufs=None):
        return list(argv)
    monkeypatch.setattr(render_module.compose, "substitute_loudnorm", _identity)
    monkeypatch.setattr(render_module.compose, "loudnorm_filter", lambda *args, **kwargs: "anull")
    if compose_module is not render_module.compose:
        monkeypatch.setattr(compose_module, "substitute_loudnorm", _identity)
    output = _render(tmp_path, _make_quiet_video(tmp_path), _make_music(tmp_path),
                     "c551-quiet")
    measured_i, _peak = _measure(output)
    assert abs(measured_i - (-14.0)) <= 1.0, measured_i
    sidecar = json.loads(Path(str(output) + ".render.json").read_text(encoding="utf-8"))
    assert abs(sidecar["loudness"]["output_integrated_lufs"] - (-14.0)) <= 1.0
    assert sidecar["loudness"]["target_integrated_lufs"] == -14.0
    assert sidecar["loudness"]["silent"] is False


def test_peaking_mix_capped_at_minus_1_dbtp(tmp_path, monkeypatch):
    # Neutralise the two-pass substitution so the first pass applies no
    # loudnorm at all, as in test_export_hits_saved_minus_14_lufs: the raw
    # mix is already within 0.5 LU of -14 LUFS but its true peak is above
    # -1.0 dBTP, so only the post-encode correction loop in engine/render.py
    # work() can cap the peak. Dropping the peak check there turns this red.
    def _identity(argv, measured, integrated_lufs=None):
        return list(argv)
    monkeypatch.setattr(render_module.compose, "substitute_loudnorm", _identity)
    monkeypatch.setattr(render_module.compose, "loudnorm_filter", lambda *args, **kwargs: "anull")
    if compose_module is not render_module.compose:
        monkeypatch.setattr(compose_module, "substitute_loudnorm", _identity)
    output = _render(tmp_path, _make_peaking_video(tmp_path), _make_music(tmp_path),
                     "c559-peaking")
    measured_i, peak = _measure(output)
    assert abs(measured_i - (-14.0)) <= 1.0, measured_i
    assert peak <= -1.0, peak
    sidecar = json.loads(Path(str(output) + ".render.json").read_text(encoding="utf-8"))
    assert abs(sidecar["loudness"]["output_integrated_lufs"] - (-14.0)) <= 1.0
    assert sidecar["loudness"]["output_true_peak_dbtp"] is not None
    assert sidecar["loudness"]["output_true_peak_dbtp"] <= -1.0


def test_silent_first_asset_does_not_break_loudness(tmp_path):
    output = _render(tmp_path, _make_quiet_video(tmp_path, silent=True),
                     _make_music(tmp_path), "c551-silent-first")
    measured_i, _peak = _measure(output)
    assert abs(measured_i - (-14.0)) <= 1.0, measured_i


# --- Unit tests (fake runners only; no ffmpeg render) ---

def test_gain_to_target_filter_positive_gain_and_limiter():
    result = loudness_module.gain_to_target_filter(16.0, -1.0)
    assert "volume=16dB" in result
    expected_limit = 10 ** ((-1.0 - 0.1) / 20)
    assert f"limit={expected_limit:g}" in result
    assert "alimiter" in result
    assert result.index("volume=") < result.index("alimiter")


def test_gain_to_target_filter_negative_gain_and_headroom():
    result = loudness_module.gain_to_target_filter(-3.5, -2.0)
    assert "volume=-3.5dB" in result
    expected_limit = 10 ** ((-2.0 - 0.1) / 20)
    assert f"limit={expected_limit:g}" in result
    # Dropped 0.1 dB headroom would use -2.0 directly.
    assert f"limit={10 ** (-2.0 / 20):g}" not in result


def _fake_runner(stderr):
    def _run(argv, **kwargs):
        return SimpleNamespace(returncode=0, stderr=stderr, stdout="")
    return _run


def test_measure_export_loudness_parses_final_summary():
    stderr = (
        "Integrated loudness:\n    I:         -30.0 LUFS\n"
        "True peak:\n    Peak:     -6.0 dBTP\n"
        "--- second pass ---\n"
        "Integrated loudness:\n    I:         -14.2 LUFS\n"
        "True peak:\n    Peak:     -1.3 dBTP\n"
    )
    result = loudness_module.measure_export_loudness("x.mp4", runner=_fake_runner(stderr))
    assert result == {"integrated_lufs": -14.2, "true_peak_dbtp": -1.3, "silent": False}


def test_measure_export_loudness_silent_on_inf():
    stderr = "Integrated loudness:\n    I:         -inf LUFS\nTrue peak:\n    Peak:     -inf dBTP\n"
    result = loudness_module.measure_export_loudness("x.mp4", runner=_fake_runner(stderr))
    assert result == {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}


def test_measure_export_loudness_missing_summary_is_silent():
    result = loudness_module.measure_export_loudness("x.mp4", runner=_fake_runner("no summary\n"))
    assert result == {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}


def _loudnorm_runner(payload):
    def _run(argv, **kwargs):
        return SimpleNamespace(returncode=0, stderr=json.dumps(payload), stdout="")
    return _run


def test_measure_loudness_pass_returns_empty_for_minus_inf_input_i():
    payload = {"input_i": "-inf", "input_tp": "-inf", "input_lra": "0.00",
               "input_thresh": "-inf", "target_offset": "0.00"}
    assert compose_module.measure_loudness_pass([], "mix.wav", runner=_loudnorm_runner(payload)) == {}


def test_measure_loudness_pass_returns_empty_for_inf_target_offset():
    payload = {"input_i": "-30.00", "input_tp": "-12.00", "input_lra": "5.00",
               "input_thresh": "-42.00", "target_offset": math.inf}
    assert compose_module.measure_loudness_pass([], "mix.wav", runner=_loudnorm_runner(payload)) == {}


def test_measure_loudness_pass_returns_measurement_when_finite():
    payload = {"input_i": "-30.00", "input_tp": "-12.00", "input_lra": "5.00",
               "input_thresh": "-42.00", "target_offset": "16.00"}
    result = compose_module.measure_loudness_pass([], "mix.wav", runner=_loudnorm_runner(payload))
    assert result["input_i"] == -30.0
    assert float(result["target_offset"]) == 16.0


def test_true_peak_not_above_minus_1(tmp_path):
    output = _render(tmp_path, _make_quiet_video(tmp_path), _make_music(tmp_path),
                     "c551-peak")
    _measured_i, peak = _measure(output)
    assert peak <= -1.0, peak


def test_silent_mix_left_untouched(tmp_path):
    output = _render(tmp_path, _make_quiet_video(tmp_path, silent=True),
                     _make_music(tmp_path, silent=True), "c551-silent")
    sidecar = json.loads(Path(str(output) + ".render.json").read_text(encoding="utf-8"))
    assert sidecar["loudness"]["silent"] is True
    assert sidecar["loudness"]["output_integrated_lufs"] is None
    assert sidecar["loudness"]["output_true_peak_dbtp"] is None
    assert sidecar["loudness"]["target_integrated_lufs"] == -14.0


def test_saved_target_and_peak_keys_in_sidecar(tmp_path):
    output = _render_with_target(tmp_path, _make_quiet_video(tmp_path),
                                 _make_music(tmp_path), "c551-saved", -16.0, -2.0)
    sidecar = json.loads(Path(str(output) + ".render.json").read_text(encoding="utf-8"))
    loudness = sidecar["loudness"]
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        assert key in loudness, loudness
    assert loudness["output_integrated_lufs"] is not None
    assert abs(loudness["output_integrated_lufs"] - (-16.0)) <= 1.0, loudness
    assert loudness["output_true_peak_dbtp"] is not None
    assert loudness["output_true_peak_dbtp"] <= -2.0, loudness
    assert loudness["target_integrated_lufs"] == -16.0
    assert loudness["silent"] is False


