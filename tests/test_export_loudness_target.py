"""C551: export hits the saved -14 LUFS loudness target by measuring the
final mix and correcting after encode.

Real renders drive ``engine.render.render`` through the job queue with real
ffmpeg lavfi inputs; the post-encode ebur128 correction in
``engine.render.work`` is the only thing that can bring the quiet mix
within 1 LU of -14 when ``compose.substitute_loudnorm`` is monkeypatched to
the identity. The unit tests at the end use fake runners only and pin the
gain filter, the ebur128 parser and the finite-measurement guard.
"""

import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.compose as compose
import engine.render as render_module
from engine import config as engine_config
from presets.platforms import get_preset

def _require_ffmpeg():
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe are needed for real loudness renders")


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
    result = subprocess.run(command + [str(path)], capture_output=True, timeout=180)
    assert result.returncode == 0, result.stderr[-800:]
    return path


def _entry(path, width, height, audio_codec):
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {
            "duration": 2.0,
            "width": width,
            "height": height,
            "fps": 30.0,
            "audio_codec": audio_codec,
            "audio_channels": 2 if audio_codec else None,
        },
    }


def _video(tmp_path, name, tone_db=0.0, silent=False, size="320x240"):
    audio = (
        "anullsrc=r=48000:cl=stereo:d=2" if silent
        else f"sine=frequency=440:duration=2:sample_rate=48000"
    )
    command = [
        "ffmpeg", "-y", "-f", "lavfi", "-i",
        f"color=c=red:s={size}:d=2:r=30",
        "-f", "lavfi", "-i", audio,
    ]
    if not silent and tone_db:
        command += ["-af", f"volume={tone_db:g}dB"]
    return _lavfi(tmp_path, name, command + [
        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac",
    ])


def _project(video_entry, music_entry=None, saved_loudness=None):
    tracks = [{
        "track_id": "v0", "kind": "video",
        "clips": [{
            "clip_id": "clip1", "asset_ref": "video",
            "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0,
        }],
    }]
    assets = {"video": video_entry}
    if music_entry is not None:
        tracks.append({
            "track_id": "m0", "kind": "music",
            "clips": [{
                "clip_id": "clip2", "asset_ref": "music",
                "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0,
            }],
        })
        assets["music"] = music_entry
    render_settings = {"_no_logo": True}
    if saved_loudness is not None:
        render_settings["loudness"] = dict(saved_loudness)
    return {
        "name": "loudness-demo", "preset": "preview", "version": 1,
        "tracks": tracks, "overlays": [], "asset_refs": [],
        "schema_version": 1, "render_settings": render_settings,
    }


def _wait_done(job_id, timeout=300.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job is not None and job.status in ("done", "failed", "cancelled"):
            return job
    raise AssertionError(f"job {job_id} did not finish")


def _render(project):
    job = _wait_done(render_module.render(project, get_preset("preview")))
    assert job.status == "done", getattr(job, "error", None)
    return Path(job.output["output_path"])


def _sidecar(output_path):
    sidecars = list(output_path.parent.glob("*.render.json"))
    assert len(sidecars) == 1, sidecars
    return json.loads(sidecars[0].read_text(encoding="utf-8"))


def _measure(path):
    from audio.loudness import measure_export_loudness
    return measure_export_loudness(path)


def _identity_substitute(monkeypatch, module=None):
    def identity(argv, measured, integrated_lufs=None, **kwargs):
        return list(argv)
    monkeypatch.setattr(module or compose, "substitute_loudnorm", identity)


def test_export_hits_saved_minus_14_lufs(tmp_path, isolated_config, monkeypatch):
    """A quiet mix (~-30 LUFS) reaches -14 only via the post-encode correction."""
    _require_ffmpeg()
    video = _video(tmp_path, "quiet.mp4", tone_db=-30.0)
    project = _project(_entry(video, 320, 240, "aac"),
                       saved_loudness={"target_integrated_lufs": -14.0,
                                       "target_true_peak_dbtp": -1.0})
    project["work_dir"] = str(tmp_path / "work")
    _identity_substitute(monkeypatch)
    output = _render(project)
    measured = _measure(output)
    assert measured["silent"] is False
    assert abs(measured["integrated_lufs"] - (-14.0)) <= 1.0, measured
    manifest = _sidecar(output)
    assert manifest["loudness"]["silent"] is False
    assert manifest["loudness"]["target_integrated_lufs"] == -14.0
    assert manifest["loudness"]["output_integrated_lufs"] is not None
    assert abs(manifest["loudness"]["output_integrated_lufs"] - (-14.0)) <= 1.0
    assert manifest["loudness"]["output_true_peak_dbtp"] <= -1.0, manifest["loudness"]


def test_silent_first_asset_does_not_break_loudness(tmp_path, isolated_config, monkeypatch):
    """Silent first asset: the mixed-WAV measurement sees the music, not silence."""
    _require_ffmpeg()
    video = _video(tmp_path, "silent.mp4", silent=True)
    music = _lavfi(tmp_path, "music.wav", [
        "ffmpeg", "-y", "-f", "lavfi", "-i",
        "sine=frequency=220:duration=2:sample_rate=48000",
        "-c:a", "pcm_s16le",
    ])
    project = _project(_entry(video, 320, 240, "aac"), _entry(music, None, None, "pcm_s16le"),
                       saved_loudness={"target_integrated_lufs": -14.0,
                                       "target_true_peak_dbtp": -1.0})
    project["work_dir"] = str(tmp_path / "work")
    _identity_substitute(monkeypatch)
    output = _render(project)
    measured = _measure(output)
    assert measured["silent"] is False
    assert abs(measured["integrated_lufs"] - (-14.0)) <= 1.0, measured
    assert _sidecar(output)["loudness"]["silent"] is False


def test_true_peak_not_above_minus_1(tmp_path, isolated_config, monkeypatch):
    """A loud mix corrected down keeps its true peak at or below -1 dBTP."""
    _require_ffmpeg()
    video = _video(tmp_path, "loud.mp4", tone_db=0.0)
    project = _project(_entry(video, 320, 240, "aac"),
                       saved_loudness={"target_integrated_lufs": -14.0,
                                       "target_true_peak_dbtp": -1.0})
    project["work_dir"] = str(tmp_path / "work")
    _identity_substitute(monkeypatch)
    output = _render(project)
    measured = _measure(output)
    assert measured["silent"] is False
    assert measured["true_peak_dbtp"] <= -1.0, measured


def test_silent_mix_left_untouched(tmp_path, isolated_config, monkeypatch):
    """An all-silent mix is not corrected and the sidecar records silent."""
    _require_ffmpeg()
    video = _video(tmp_path, "silent-only.mp4", silent=True)
    project = _project(_entry(video, 320, 240, "aac"),
                       saved_loudness={"target_integrated_lufs": -14.0,
                                       "target_true_peak_dbtp": -1.0})
    project["work_dir"] = str(tmp_path / "work")
    _identity_substitute(monkeypatch)
    output = _render(project)
    loudness = _sidecar(output)["loudness"]
    assert loudness["silent"] is True
    assert loudness["output_integrated_lufs"] is None
    assert loudness["output_true_peak_dbtp"] is None
    assert loudness["target_integrated_lufs"] == -14.0
    # The manifest never carries a non-finite loudness value.
    assert "inf" not in json.dumps(loudness).lower()
    assert "nan" not in json.dumps(loudness).lower()


# ---------------------------------------------------------------------------
# Unit tests (fake runners only, no ffmpeg renders)
# ---------------------------------------------------------------------------

from audio.loudness import gain_to_target_filter, measure_export_loudness


def _assert_gain(gain, true_peak):
    result = gain_to_target_filter(gain, true_peak_dbtp=true_peak)
    assert f"volume={float(gain):g}dB" in result, result
    limit = 10 ** ((float(true_peak) - 0.1) / 20)
    assert f"alimiter=limit={limit:g}:level=false" in result, result
    assert "alimiter=" in result


def test_gain_to_target_filter_positive_and_negative():
    _assert_gain(16.0, -1.0)
    _assert_gain(-3.5, -1.0)
    _assert_gain(16.0, -2.0)
    assert gain_to_target_filter(16.0).startswith("volume=16dB,")
    assert "volume=-3.5dB" in gain_to_target_filter(-3.5)
    # The limiter carries the 0.1 dB headroom below the target, not the target.
    limit = 10 ** ((-1.0 - 0.1) / 20)
    assert gain_to_target_filter(16.0).endswith(f"limit={limit:g}:level=false")
    assert limit < 10 ** (-1.0 / 20)


def _fake_result(stderr):
    return type("Result", (), {"stderr": stderr, "stdout": "", "returncode": 0})()


def _ebur_summary(integrated, peak):
    return (
        f"  Integrated loudness:\n    I:         {integrated} LUFS\n"
        f"    Threshold: -51.8 LUFS\n\n  True peak:\n    Peak:      {peak} dBFS\n"
    )


def test_measure_export_loudness_last_summary_wins():
    stderr = (
        "[Parsed_ebur128_0] t: 1.0 I: -30.0 LUFS\n"
        "Summary:\n" + _ebur_summary("-30.0", "-10.0")
        + "Summary:\n" + _ebur_summary("-14.2", "-2.3")
    )
    result = measure_export_loudness("out.mp4", runner=lambda *a, **k: _fake_result(stderr))
    assert result == {"integrated_lufs": -14.2, "true_peak_dbtp": -2.3, "silent": False}, result


def test_measure_export_loudness_silent_minus_inf():
    stderr = "Summary:\n" + _ebur_summary("-inf", "-inf")
    result = measure_export_loudness("out.mp4", runner=lambda *a, **k: _fake_result(stderr))
    assert result == {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}, result


def test_measure_export_loudness_runner_exception_is_silent():
    def boom(*args, **kwargs):
        raise RuntimeError("ffmpeg missing")

    result = measure_export_loudness("out.mp4", runner=boom)
    assert result == {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}, result


def test_measure_export_loudness_silent_minus_70_floor():
    stderr = "Summary:\n" + _ebur_summary("-70.0", "-inf")
    result = measure_export_loudness("out.mp4", runner=lambda *a, **k: _fake_result(stderr))
    assert result["silent"] is True
    assert result["integrated_lufs"] is None
    assert result["true_peak_dbtp"] is None


def _loudnorm_runner(payload):
    def runner(command, **kwargs):
        return _fake_result(json.dumps(payload))

    return runner


def test_measure_loudness_pass_returns_empty_for_minus_inf():
    payload = {
        "input_i": "-inf", "input_tp": "-inf", "input_lra": "0.00",
        "input_thresh": "-70.00", "target_offset": "inf",
    }
    assert compose.measure_loudness_pass(["ffmpeg"], "mix.wav", runner=_loudnorm_runner(payload)) == {}


def test_measure_loudness_pass_returns_empty_for_inf():
    payload = {
        "input_i": "inf", "input_tp": "-1.0", "input_lra": "0.00",
        "input_thresh": "-24.0", "target_offset": "0.0",
    }
    assert compose.measure_loudness_pass(["ffmpeg"], "mix.wav", runner=_loudnorm_runner(payload)) == {}


def test_measure_loudness_pass_returns_empty_for_float_inf():
    def runner(command, **kwargs):
        payload = {
            "input_i": float("inf"), "input_tp": -1.0, "input_lra": 0.0,
            "input_thresh": -24.0, "target_offset": 0.0,
        }
        return _fake_result(json.dumps(payload, default=str))

    assert compose.measure_loudness_pass(["ffmpeg"], "mix.wav", runner=runner) == {}


def test_measure_loudness_pass_finite_measurement_passes_through():
    payload = {
        "input_i": "-21.75", "input_tp": "-18.06", "input_lra": "0.00",
        "input_thresh": "-31.75", "target_offset": "0.05",
    }
    measured = compose.measure_loudness_pass(["ffmpeg"], "mix.wav", runner=_loudnorm_runner(payload))
    assert measured["input_i"] == pytest.approx(-21.75)
    assert math.isfinite(measured["input_i"])
