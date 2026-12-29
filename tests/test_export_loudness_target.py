"""C551: export hits the saved -14 LUFS target by measuring the final mix.

Integration tests drive the real ffmpeg render path (skipped when ffmpeg /
ffprobe are absent). The first render test monkeypatches
``engine.compose.substitute_loudnorm`` to an identity function so the
first pass applies no loudnorm at all; only the post-encode ebur128
correction loop in ``engine/render.py`` can bring the quiet mix within
1.0 LU of -14.0. Unit tests use fake runners only.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe are needed for the real render tests",
)

from audio.loudness import gain_to_target_filter, measure_export_loudness  # noqa: E402
from engine import compose  # noqa: E402
import engine.render as render_module  # noqa: E402
from presets.platforms import get_preset  # noqa: E402


def _toml_path(path: Path) -> str:
    return str(path).replace("\\", "/")


@pytest.fixture
def render_config(monkeypatch, tmp_path):
    """Tmp engine config; all config consumers bound to one instance."""
    from engine import config as engine_config
    from project import assets as assets_module

    work = tmp_path / "work"
    media = tmp_path / "media"
    out = tmp_path / "renders"
    for folder in (work, media, out):
        folder.mkdir(parents=True, exist_ok=True)
    (tmp_path / "config.toml").write_text(
        "[paths]\n"
        f"work_dir = '{_toml_path(work)}'\n"
        f"output_dir = '{_toml_path(out)}'\n"
        f"media_roots = ['{_toml_path(media)}']\n"
        '[encoder]\nprefer = "libx264"\nallow_cpu_fallback = true\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    for owner, attr in (
        (render_module, "config"),
        (render_module.compose, "engine_config"),
        (render_module.gpu_lock, "config"),
        (assets_module, "config"),
    ):
        monkeypatch.setattr(owner, attr, engine_config)
    engine_config.reload()
    yield {"work": work, "media": media, "out": out}
    engine_config.reload()


def _make_video(path: Path, volume: float, duration: float = 2.0) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", f"testsrc=size=320x240:rate=25:duration={duration}",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
         "-filter_complex", f"[1:a]volume={volume}[aout]",
         "-map", "0:v", "-map", "[aout]", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(path)],
        check=True, capture_output=True, timeout=120,
    )


def _make_silent_video(path: Path, duration: float = 2.0) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", f"testsrc=size=320x240:rate=25:duration={duration}",
         "-f", "lavfi", "-i", f"anullsrc=r=48000:cl=stereo:d={duration}",
         "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(path)],
        check=True, capture_output=True, timeout=120,
    )


def _make_music(path: Path, volume: float, duration: float = 2.0) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
         "-filter_complex", f"[0:a]volume={volume}[aout]", "-map", "[aout]",
         "-c:a", "libmp3lame", str(path)],
        check=True, capture_output=True, timeout=120,
    )


def _project(env, name, clips, assets, loudness=None):
    project = {
        "name": name,
        "duration_seconds": 2.0,
        "work_dir": str(env["work"]),
        "tracks": clips,
        "assets": assets,
    }
    if loudness is not None:
        project["render_settings"] = {"loudness": dict(loudness)}
    return project


def _video_track(ref, tl_out=2.0):
    return {"track_id": "v0", "kind": "video", "clips": [{
        "clip_id": "clip1", "asset_ref": ref,
        "src_in": 0.0, "src_out": tl_out, "tl_in": 0.0, "tl_out": tl_out}]}


def _music_track(ref, tl_out=2.0):
    return {"track_id": "m0", "kind": "music", "clips": [{
        "clip_id": "clip2", "asset_ref": ref,
        "src_in": 0.0, "src_out": tl_out, "tl_in": 0.0, "tl_out": tl_out}]}


def _asset(path: Path, audio=True, picture=True):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    probe = {"duration": 2.0,
             "audio_codec": "aac" if audio else None,
             "audio_channels": 2 if audio else None}
    if picture:
        probe["width"] = 320
        probe["height"] = 240
    return digest, {"path": str(path), "sha256": digest, "probe": probe}


def _wait(job_id, timeout=120.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish within {timeout}s")


def _only_sidecar(env):
    sidecars = list(env["out"].glob("*.render.json"))
    assert len(sidecars) == 1, sidecars
    return json.loads(sidecars[0].read_text(encoding="utf-8"))


def _ebur_summary(path: Path) -> dict:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
         "-filter_complex", "ebur128", "-f", "null", "-"],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    summary = result.stderr.rpartition("Summary:")[2]
    integrated = float(re.search(r"I:\s*(-?[\d.]+)\s*LU", summary).group(1))
    peak = float(re.search(r"Peak:\s*(-?[\d.]+)\s*dBFS", summary).group(1))
    return {"integrated": integrated, "true_peak": peak}


def _identity_substitute_loudnorm(argv, measured=None, **kwargs):
    return list(argv)


def test_export_hits_saved_minus_14_lufs(render_config, monkeypatch):
    env = render_config
    video_path = env["media"] / "quiet.mp4"
    _make_video(video_path, volume=0.03)
    digest, entry = _asset(video_path)
    project = _project(
        env, "quiet-export",
        [_video_track(digest)],
        {digest: entry},
        loudness={"target_integrated_lufs": -14.0, "target_true_peak_dbtp": -1.0},
    )
    monkeypatch.setattr(render_module.compose, "substitute_loudnorm",
                        _identity_substitute_loudnorm)
    job = _wait(render_module.render(project, get_preset("preview")))
    assert job.status == "done", getattr(job, "error", None)
    measured = _ebur_summary(Path(job.output["output_path"]))
    assert abs(measured["integrated"] - (-14.0)) <= 1.0, measured
    manifest = _only_sidecar(env)
    loudness = manifest["loudness"]
    assert abs(loudness["output_integrated_lufs"] - (-14.0)) <= 1.0, loudness
    assert loudness["target_integrated_lufs"] == -14.0
    assert loudness["silent"] is False


def test_silent_first_asset_does_not_break_loudness(render_config, monkeypatch):
    env = render_config
    silent_path = env["media"] / "silent-first.mp4"
    _make_silent_video(silent_path)
    silent_digest, silent_entry = _asset(silent_path)
    music_path = env["media"] / "music.mp3"
    _make_music(music_path, volume=0.03)
    music_digest, music_entry = _asset(music_path, audio=True, picture=False)
    project = _project(
        env, "silent-first",
        [_video_track(silent_digest), _music_track(music_digest)],
        {silent_digest: silent_entry, music_digest: music_entry},
        loudness={"target_integrated_lufs": -14.0, "target_true_peak_dbtp": -1.0},
    )
    monkeypatch.setattr(render_module.compose, "substitute_loudnorm",
                        _identity_substitute_loudnorm)
    job = _wait(render_module.render(project, get_preset("preview")))
    assert job.status == "done", getattr(job, "error", None)
    measured = _ebur_summary(Path(job.output["output_path"]))
    assert abs(measured["integrated"] - (-14.0)) <= 1.0, measured
    manifest = _only_sidecar(env)
    loudness = manifest["loudness"]
    assert abs(loudness["output_integrated_lufs"] - (-14.0)) <= 1.0, loudness
    assert loudness["silent"] is False


def test_true_peak_not_above_minus_1(render_config, monkeypatch):
    env = render_config
    video_path = env["media"] / "loud.mp4"
    _make_video(video_path, volume=1.0)
    digest, entry = _asset(video_path)
    project = _project(
        env, "loud-export",
        [_video_track(digest)],
        {digest: entry},
        loudness={"target_integrated_lufs": -14.0, "target_true_peak_dbtp": -1.0},
    )
    monkeypatch.setattr(render_module.compose, "substitute_loudnorm",
                        _identity_substitute_loudnorm)
    job = _wait(render_module.render(project, get_preset("preview")))
    assert job.status == "done", getattr(job, "error", None)
    measured = _ebur_summary(Path(job.output["output_path"]))
    assert abs(measured["integrated"] - (-14.0)) <= 1.0, measured
    assert measured["true_peak"] <= -1.0 + 0.05, measured
    manifest = _only_sidecar(env)
    assert manifest["loudness"]["output_true_peak_dbtp"] <= -1.0 + 0.05, manifest["loudness"]


def test_silent_mix_left_untouched(render_config):
    env = render_config
    silent_path = env["media"] / "only-silent.mp4"
    _make_silent_video(silent_path)
    digest, entry = _asset(silent_path)
    project = _project(
        env, "only-silent",
        [_video_track(digest)],
        {digest: entry},
        loudness={"target_integrated_lufs": -14.0, "target_true_peak_dbtp": -1.0},
    )
    job = _wait(render_module.render(project, get_preset("preview")))
    assert job.status == "done", getattr(job, "error", None)
    manifest = _only_sidecar(env)
    loudness = manifest["loudness"]
    assert loudness["silent"] is True
    assert loudness["output_integrated_lufs"] is None
    assert loudness["output_true_peak_dbtp"] is None
    assert loudness["target_integrated_lufs"] == -14.0
    assert "offset=inf" not in json.dumps(manifest)
    assert "measured_I=-inf" not in json.dumps(manifest)


def _ebur_block(integrated: str, peak: str) -> str:
    return (
        "Summary:\n"
        "  Integrated loudness:\n"
        f"    I:         {integrated} LUFS\n"
        "    Threshold: -35.0 LUFS\n"
        "  True Peak:\n"
        f"    Peak:      {peak} dBFS\n"
    )


def _fake_runner(stderr: str):
    def fake(command, **kwargs):
        return type("Result", (), {"stderr": stderr, "stdout": "", "returncode": 0})()
    return fake


def test_gain_to_target_filter_positive_gain():
    result = gain_to_target_filter(16.0, true_peak_dbtp=-1.0)
    assert "volume=16dB" in result
    assert f"alimiter=limit={10 ** ((-1.0 - 0.1) / 20):g}:level=false" in result


def test_gain_to_target_filter_negative_gain():
    result = gain_to_target_filter(-3.5, true_peak_dbtp=-1.0)
    assert "volume=-3.5dB" in result
    assert f"alimiter=limit={10 ** ((-1.0 - 0.1) / 20):g}:level=false" in result


def test_gain_to_target_filter_custom_true_peak():
    result = gain_to_target_filter(2.0, true_peak_dbtp=-2.0)
    assert f"alimiter=limit={10 ** ((-2.0 - 0.1) / 20):g}:level=false" in result


def test_measure_export_loudness_last_summary_block_wins():
    stderr = (
        "per-frame\n"
        + _ebur_block("-30.0", "-6.0")
        + _ebur_block("-14.2", "-1.3")
    )
    result = measure_export_loudness("out.mp4", runner=_fake_runner(stderr))
    assert result["integrated_lufs"] == -14.2
    assert result["true_peak_dbtp"] == -1.3
    assert result["silent"] is False


def test_measure_export_loudness_silent():
    stderr = _ebur_block("-inf", "-inf")
    result = measure_export_loudness("out.mp4", runner=_fake_runner(stderr))
    assert result["integrated_lufs"] is None
    assert result["true_peak_dbtp"] is None
    assert result["silent"] is True


def test_measure_export_loudness_runner_exception_is_silent():
    def raising(command, **kwargs):
        raise RuntimeError("ffmpeg exploded")
    result = measure_export_loudness("out.mp4", runner=raising)
    assert result == {"integrated_lufs": None, "true_peak_dbtp": None, "silent": True}


def _loudnorm_json_runner(report):
    payload = json.dumps(report)

    def fake(command, **kwargs):
        return type("Result", (), {"stderr": payload, "stdout": "", "returncode": 0})()
    return fake


def test_measure_loudness_pass_negative_inf_input_i_returns_empty():
    report = {"input_i": "-inf", "input_tp": "-1.0", "input_lra": "11.0",
              "input_thresh": "-24.0", "target_offset": "0.0"}
    assert compose.measure_loudness_pass(["ffmpeg"], "in.mp4", runner=_loudnorm_json_runner(report)) == {}


def test_measure_loudness_pass_inf_input_i_returns_empty():
    report = {"input_i": "inf", "input_tp": "-1.0", "input_lra": "11.0",
              "input_thresh": "-24.0", "target_offset": "0.0"}
    assert compose.measure_loudness_pass(["ffmpeg"], "in.mp4", runner=_loudnorm_json_runner(report)) == {}


def test_measure_loudness_pass_finite_measurement_passes_through():
    report = {"input_i": "-30.0", "input_tp": "-6.0", "input_lra": "11.0",
              "input_thresh": "-40.0", "target_offset": "16.0"}
    measured = compose.measure_loudness_pass(["ffmpeg"], "in.mp4", runner=_loudnorm_json_runner(report))
    assert measured["input_i"] == -30.0
    assert measured["target_offset"] == 16.0
