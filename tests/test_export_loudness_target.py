"""C551: export hits the saved loudness target by measuring the final mix."""

import importlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_real_fresh(name):
    sys.modules.pop(name, None)
    try:
        module = importlib.import_module(name)
    except Exception:
        module = None
    if module is None or isinstance(module, type(sys)):  # pragma: no cover
        module = importlib.import_module(name)
    sys.modules[name] = module
    return module


engine_config = _load_real_fresh("engine.config")
render_module = _load_real_fresh("engine.render")
if getattr(render_module, "config", None) is not engine_config:
    sys.modules["engine.config"] = engine_config
    sys.modules.pop("engine.render", None)
    render_module = _load_real_fresh("engine.render")
engine_config = render_module.config
jobs = render_module.jobs
compose = render_module.compose
get_preset = _load_real_fresh("presets.platforms").get_preset

from audio.loudness import gain_to_target_filter, measure_export_loudness  # noqa: E402


@pytest.fixture(autouse=True)
def _tmp_render_config(monkeypatch, tmp_path):
    real_config_path = engine_config.CONFIG_PATH
    real_local_config_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    for owner, attr in (
        (render_module, "config"),
        (getattr(render_module, "compose", None), "engine_config"),
        (getattr(render_module, "gpu_lock", None), "config"),
    ):
        if owner is not None and hasattr(owner, attr):
            monkeypatch.setattr(owner, attr, engine_config)
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    (tmp_path / "config.toml").write_text(
        f"[paths]\nwork_dir = '{tmp_path}'\noutput_dir = '{tmp_path / 'renders'}'\n",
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


def _make_source(path, source):
    _run_ffmpeg("-f", "lavfi", "-i", source, "-c:a", "aac", str(path))


def _wait(job_id, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.02)
    raise AssertionError("render did not finish")


def _render(project, monkeypatch=None):
    job = _wait(render_module.render(project, get_preset("preview")))
    assert job.status == "done", getattr(job, "error", None)
    output_path = Path(job.output["output_path"])
    sidecar = json.loads((output_path.parent / (output_path.name + ".render.json")).read_text())
    return output_path, sidecar


def _loudness_block(stderr):
    blocks = stderr.split("Summary:")
    assert len(blocks) >= 2, stderr
    return blocks[-1]


def _measure_export(path):
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-vn", "-af", "ebur128=peak=true",
         "-f", "null", "-"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    block = _loudness_block(result.stderr)
    integrated = None
    for line in block.splitlines():
        if line.strip().startswith(("I:", "Integrated:")):
            integrated = float(line.split(":", 1)[1].split()[0])
            break
    peak = None
    for line in block.splitlines():
        if line.strip().startswith(("True Peak:", "Peak:")):
            peak = float(line.split(":", 1)[1].split()[0])
            break
    return integrated, peak


def _project(tmp_path, video, music=None, loudness=None):
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    tracks = [{"track_id": "v0", "kind": "video", "clips": [{
        "clip_id": "clip1", "asset_ref": "video-asset",
        "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}]}]
    assets = {"video-asset": {"path": str(video), "probe": {
        "duration": 2.0, "width": 320, "height": 240,
        "audio_codec": "aac", "audio_channels": 2}}}
    if music is not None:
        tracks.append({"track_id": "m0", "kind": "music", "clips": [{
            "clip_id": "clip2", "asset_ref": "music-asset",
            "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}]})
        assets["music-asset"] = {"path": str(music), "probe": {
            "duration": 2.0, "audio_codec": "mp3", "audio_channels": 2}}
    project = {
        "name": "c551 loudness", "duration_seconds": 2, "work_dir": str(work_dir),
        "tracks": tracks, "assets": assets,
    }
    if loudness is not None:
        project["render_settings"] = {"loudness": loudness}
    return project


def _make_video(path, source):
    _run_ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=duration=2:size=320x240:rate=10",
        "-f", "lavfi", "-i", source,
        "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", str(path),
    )


@pytest.fixture(autouse=True)
def _require_ffmpeg():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg binary not available")


def test_export_hits_saved_minus_14_lufs(tmp_path, monkeypatch):
    monkeypatch.setattr(compose, "substitute_loudnorm", lambda argv, measured, **kw: list(argv))
    video = tmp_path / "clip.mp4"
    _make_video(video, "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05")
    output_path, sidecar = _render(_project(tmp_path, video))
    integrated, _ = _measure_export(output_path)
    assert abs(integrated - (-14.0)) <= 1.0
    assert abs(sidecar["loudness"]["output_integrated_lufs"] - (-14.0)) <= 1.0


def test_silent_first_asset_does_not_break_loudness(tmp_path):
    video = tmp_path / "clip.mp4"
    _make_video(video, "anullsrc=r=48000:cl=mono:d=2")
    music = tmp_path / "song.mp3"
    _make_source(music, "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05")
    output_path, _ = _render(_project(tmp_path, video, music))
    integrated, _ = _measure_export(output_path)
    assert abs(integrated - (-14.0)) <= 1.0


def test_true_peak_not_above_minus_1(tmp_path):
    video = tmp_path / "clip.mp4"
    _make_video(video, "sine=frequency=440:duration=2:sample_rate=48000,volume=0.3")
    output_path, sidecar = _render(_project(tmp_path, video))
    _, peak = _measure_export(output_path)
    assert peak is not None and peak <= -1.0
    assert sidecar["loudness"]["output_true_peak_dbtp"] <= -1.0


def test_silent_mix_left_untouched(tmp_path):
    video = tmp_path / "clip.mp4"
    _make_video(video, "anullsrc=r=48000:cl=mono:d=2")
    output_path, sidecar = _render(_project(tmp_path, video))
    assert sidecar["loudness"]["silent"] is True
    assert sidecar["loudness"]["output_integrated_lufs"] is None
    assert sidecar["loudness"]["output_true_peak_dbtp"] is None


def test_saved_target_and_peak_keys_in_sidecar(tmp_path):
    video = tmp_path / "clip.mp4"
    _make_video(video, "sine=frequency=440:duration=2:sample_rate=48000,volume=0.05")
    project = _project(
        tmp_path, video,
        loudness={"target_integrated_lufs": -16.0, "target_true_peak_dbtp": -2.0},
    )
    output_path, sidecar = _render(project)
    loudness = sidecar["loudness"]
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        assert key in loudness
    assert loudness["target_integrated_lufs"] == -16.0
    integrated, _ = _measure_export(output_path)
    assert abs(integrated - (-16.0)) <= 1.0
    assert abs(loudness["output_integrated_lufs"] - (-16.0)) <= 1.0


def test_gain_to_target_filter_sign_and_limiter():
    assert gain_to_target_filter(16.0, -1.0) == "volume=16dB,alimiter=limit=-1.1:level=false"
    assert gain_to_target_filter(-2.5, -2.0) == "volume=-2.5dB,alimiter=limit=-2.1:level=false"
    assert gain_to_target_filter(0.0) == "volume=0dB,alimiter=limit=-1.1:level=false"


def _ebur128_summary(integrated, peak):
    return (
        "ffmpeg version test\n"
        "[Parsed_ebur128_0 @ 0x1] Summary:\n"
        "    Integrated:     -30.0 LUFS\n"
        "    True Peak:        -3.0 dBTP\n"
        "[Parsed_ebur128_0 @ 0x1] Summary:\n"
        f"    Integrated:     {integrated} LUFS\n"
        f"    True Peak:        {peak} dBTP\n"
    )


def test_measure_export_loudness_last_summary_block_wins():
    def fake(command, **kwargs):
        return type("Result", (), {
            "stderr": _ebur128_summary("-14.0", "-1.0"), "returncode": 0})()

    assert measure_export_loudness("out.mp4", runner=fake) == {
        "integrated_lufs": -14.0, "true_peak_dbtp": -1.0, "silent": False}


def test_measure_export_loudness_minus_inf_is_silent():
    def fake(command, **kwargs):
        return type("Result", (), {
            "stderr": _ebur128_summary("-inf", "-inf"), "returncode": 0})()

    assert measure_export_loudness("out.mp4", runner=fake) == {
        "integrated_lufs": None, "true_peak_dbtp": None, "silent": True}


def test_measure_export_loudness_runner_exception_is_silent():
    def boom(command, **kwargs):
        raise OSError("ffmpeg exploded")

    assert measure_export_loudness("out.mp4", runner=boom) == {
        "integrated_lufs": None, "true_peak_dbtp": None, "silent": True}


def _loudnorm_runner(payload):
    def fake(command, **kwargs):
        return type("Result", (), {"stderr": json.dumps(payload), "returncode": 0})()
    return fake


def test_measure_loudness_pass_returns_empty_for_minus_inf_input_i():
    payload = {"input_i": "-inf", "input_tp": "-inf", "input_lra": "0.0",
               "input_thresh": "-70.0", "target_offset": "0.0"}
    assert compose.measure_loudness_pass(["ffmpeg"], "mix.wav", runner=_loudnorm_runner(payload)) == {}


def test_measure_loudness_pass_returns_empty_for_inf_input_tp():
    payload = {"input_i": "-14.0", "input_tp": "inf", "input_lra": "11.0",
               "input_thresh": "-24.0", "target_offset": "0.0"}
    assert compose.measure_loudness_pass(["ffmpeg"], "mix.wav", runner=_loudnorm_runner(payload)) == {}


def test_measure_loudness_pass_returns_finite_measurement():
    payload = {"input_i": "-16.0", "input_tp": "-1.0", "input_lra": "11.0",
               "input_thresh": "-24.0", "target_offset": "2.0"}
    measured = compose.measure_loudness_pass(["ffmpeg"], "mix.wav", runner=_loudnorm_runner(payload))
    assert measured["input_i"] == -16.0
    assert measured["target_offset"] == 2.0
