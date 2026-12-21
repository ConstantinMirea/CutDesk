"""Hermetic tests for engine.base (A1755): no real ffmpeg/ffprobe process."""

import hashlib
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import config as engine_config
from engine import ffmpeg as engine_ffmpeg
from engine import probe as engine_probe
from engine import render as render_module
from engine.base import FfmpegEngine, NotSupported, get_engine
from presets.platforms import get_preset


def _wait_for_terminal(job_id, render_mod=render_module):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = render_mod.jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.01)
    raise AssertionError("render did not finish")


@pytest.fixture
def tmp_render_config(monkeypatch, tmp_path):
    real_config = engine_config.CONFIG_PATH
    real_local = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    for owner, attr in ((render_module, "config"),
                        (getattr(render_module, "compose", None), "engine_config"),
                        (getattr(render_module, "gpu_lock", None), "config")):
        if owner is not None and hasattr(owner, attr):
            monkeypatch.setattr(owner, attr, engine_config)
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    (tmp_path / "config.toml").write_text(
        f"[paths]\nwork_dir = '{tmp_path}'\noutput_dir = '{tmp_path / 'renders'}'\n",
        encoding="utf-8",
    )
    engine_config.reload()
    yield tmp_path
    engine_config.CONFIG_PATH = real_config
    engine_config.LOCAL_CONFIG_PATH = real_local
    engine_config.reload()


def test_get_engine_default_is_ffmpeg():
    assert isinstance(get_engine({}), FfmpegEngine)
    assert isinstance(get_engine({"engine": {"name": "ffmpeg"}}), FfmpegEngine)


def test_get_engine_unknown_name_lists_valid_names():
    with pytest.raises(ValueError) as excinfo:
        get_engine({"engine": {"name": "resolve"}})
    assert "resolve" in str(excinfo.value)
    assert "ffmpeg" in str(excinfo.value)


class _EmptyCapabilitiesEngine:
    name = "empty"

    def capabilities(self):
        return set()

    def require(self, tool):
        if tool not in self.capabilities():
            raise NotSupported(f"{self.name} does not support {tool}")


def test_missing_capability_raises_not_supported():
    with pytest.raises(NotSupported) as excinfo:
        _EmptyCapabilitiesEngine().require("nvdec")
    assert "nvdec" in str(excinfo.value)
    with pytest.raises(NotSupported) as excinfo:
        FfmpegEngine().require("face_tracking")
    assert "face_tracking" in str(excinfo.value)


def test_render_uses_fake_engine_never_calls_ffmpeg(monkeypatch, tmp_path, tmp_render_config):
    calls = {"run": 0, "run_ffmpeg": 0}

    class FakeEngine:
        def probe(self, path):
            return {}

        def plan_render(self, project, preset):
            output = tmp_path / "renders" / f"{project.get('name', 'demo')}.{preset.container}"
            return {
                "command": ["fake", "-c:v", "libx264", str(output)],
                "fallback_command": None,
                "output_path": str(output),
                "duration": 2.0,
                "nvdec": False,
            }

        def run(self, plan, progress, cancel):
            calls["run"] += 1
            Path(plan["output_path"]).parent.mkdir(parents=True, exist_ok=True)
            Path(plan["output_path"]).write_bytes(b"fake rendered")
            return {"encoder_version": "fake"}

        def version_info(self):
            return {}

        def capabilities(self):
            return set()

        def require(self, tool):
            raise NotSupported(f"fake does not support {tool}")

    monkeypatch.setattr(render_module, "get_engine", lambda cfg: FakeEngine())

    def forbidden(command, progress, cancel):
        calls["run_ffmpeg"] += 1
        raise AssertionError("run_ffmpeg must not be called")

    monkeypatch.setattr(render_module, "run_ffmpeg", forbidden)
    job_id = render_module.render(
        {"name": "demo", "duration_seconds": 2, "work_dir": str(tmp_path),
         "input_path": "original.mp4"},
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert calls["run"] == 1
    assert calls["run_ffmpeg"] == 0


def _write_engine_config(monkeypatch, tmp_path, nvdec):
    (tmp_path / "config.toml").write_text(
        '[engine]\nname = "ffmpeg"\n'
        f"nvdec = {'true' if nvdec else 'false'}\n"
        f"[paths]\nwork_dir = '{tmp_path}'\noutput_dir = '{tmp_path / 'renders'}'\n",
        encoding="utf-8",
    )
    engine_config.reload()


def _registered_project(tmp_path, name):
    media = tmp_path / "original.mp4"
    media.write_bytes(b"source video bytes")
    digest = hashlib.sha256(media.read_bytes()).hexdigest()
    return {
        "name": name, "duration_seconds": 2, "work_dir": str(tmp_path),
        "tracks": [{"track_id": "v0", "kind": "video", "clips": [
            {"clip_id": "clip1", "asset_ref": digest, "src_in": 0.0, "src_out": 2.0,
             "tl_in": 0.0, "tl_out": 2.0}]}],
        "assets": {digest: {"path": str(media), "sha256": digest,
                            "probe": {"duration": 2.0, "width": 1920, "height": 1080,
                                      "audio_codec": None, "audio_channels": None}}},
    }


def test_nvdec_flag_and_config(monkeypatch, tmp_path, tmp_render_config):
    monkeypatch.setattr(engine_ffmpeg, "detect_nvenc_nvdec",
                        lambda: {"nvenc": True, "nvdec": True})
    monkeypatch.setattr(engine_ffmpeg, "get_ffmpeg_version", lambda: "6.0")

    # nvdec = true -> -hwaccel cuda directly after -y, job output nvdec True
    _write_engine_config(monkeypatch, tmp_path, True)
    captured = []

    def fake_ffmpeg(command, progress, cancel):
        captured.append(list(command))
        Path(command[-1]).write_bytes(b"payload")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job = _wait_for_terminal(render_module.render(
        _registered_project(tmp_path, "nvdec-on"), get_preset("shorts")))
    assert job.status == "done"
    argv = captured[-1]
    index = argv.index("-y")
    assert argv[index + 1:index + 3] == ["-hwaccel", "cuda"]
    assert job.output["nvdec"] is True

    # nvdec = false -> no -hwaccel, job output nvdec False
    _write_engine_config(monkeypatch, tmp_path, False)
    captured.clear()
    job = _wait_for_terminal(render_module.render(
        _registered_project(tmp_path, "nvdec-off"), get_preset("shorts")))
    assert job.status == "done"
    assert "-hwaccel" not in captured[-1]
    assert job.output["nvdec"] is False


def test_ffmpeg_engine_probe_and_version_info(monkeypatch):
    monkeypatch.setattr(engine_probe, "probe_asset",
                        lambda path: {"path": str(path), "duration": 1.0})
    monkeypatch.setattr(engine_ffmpeg, "get_ffmpeg_version", lambda: "6.1")
    monkeypatch.setattr(engine_ffmpeg, "detect_nvenc_nvdec",
                        lambda: {"nvenc": True, "nvdec": True})
    engine = FfmpegEngine()
    assert engine.probe("x.mp4") == {"path": "x.mp4", "duration": 1.0}
    assert engine.version_info() == {
        "ffmpeg_version": "6.1", "nvenc": True, "nvdec": True}
    assert "nvenc" in engine.capabilities()
    assert "nvdec" in engine.capabilities()
