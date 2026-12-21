"""Hermetic tests for the engine abstraction (engine/base.py)."""

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.base import FfmpegEngine, NotSupported, get_engine  # noqa: E402
import engine.config  # noqa: E402
import engine.render  # noqa: E402
from presets.platforms import get_preset  # noqa: E402


def _wait_for_terminal(job_id):
    deadline = time.monotonic() + 5
    job = None
    while time.monotonic() < deadline:
        job = engine.render.jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.01)
    raise AssertionError("render did not finish")


def test_get_engine_default_is_ffmpeg():
    assert isinstance(get_engine({}), FfmpegEngine)
    assert isinstance(get_engine({"engine": {"name": "ffmpeg"}}), FfmpegEngine)


def test_get_engine_unknown_name_lists_valid_names():
    with pytest.raises(ValueError) as excinfo:
        get_engine({"engine": {"name": "resolve"}})
    assert "resolve" in str(excinfo.value)
    assert "ffmpeg" in str(excinfo.value)


def test_missing_capability_raises_not_supported():
    class EmptyEngine:
        def capabilities(self):
            return set()

        def require(self, tool):
            if tool not in self.capabilities():
                raise NotSupported(f"ffmpeg does not support {tool}")

    with pytest.raises(NotSupported) as excinfo:
        EmptyEngine().require("nvdec")
    assert "nvdec" in str(excinfo.value)
    with pytest.raises(NotSupported) as excinfo:
        FfmpegEngine().require("face_tracking")
    assert "face_tracking" in str(excinfo.value)


class _FakeEngine:
    def __init__(self):
        self.plan_calls = []
        self.run_calls = []

    def probe(self, path):
        return {}

    def plan_render(self, project, preset, **context):
        self.plan_calls.append((project, preset))
        output = context.get("output_path") or str(
            Path(project.get("work_dir", ".")) / "renders" / "fake.mp4")
        return {
            "command": ["ffmpeg", "-y", "-i", "original.mp4", "-c:v", "libx264", str(output)],
            "fallback_command": None,
            "output_path": output,
            "duration": float(project.get("duration_seconds", 0) or 0),
            "nvdec": False,
        }

    def run(self, plan, progress, cancel):
        self.run_calls.append(plan)
        output = Path(plan["output_path"])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"fake rendered")
        return {"encoder_version": "ffmpeg version test"}

    def version_info(self):
        return {"ffmpeg_version": "ffmpeg", "nvenc": False, "nvdec": False}

    def capabilities(self):
        return {"probe", "plan_render", "run", "version_info"}

    def require(self, tool):
        if tool not in self.capabilities():
            raise NotSupported(f"fake does not support {tool}")


def test_render_uses_fake_engine_never_calls_ffmpeg(monkeypatch, tmp_path):
    fake = _FakeEngine()
    monkeypatch.setattr(engine.render, "get_engine", lambda _config: fake)
    calls = []

    def raising_run_ffmpeg(*_args, **_kwargs):
        calls.append(1)
        raise AssertionError("run_ffmpeg must not be called")

    monkeypatch.setattr(engine.render, "run_ffmpeg", raising_run_ffmpeg)
    job_id = engine.render.render(
        {"name": "demo", "duration_seconds": 2, "work_dir": str(tmp_path),
         "input_path": "original.mp4"},
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert len(fake.run_calls) == 1
    assert calls == []


@pytest.fixture
def _tmp_engine_config(monkeypatch, tmp_path):
    real_config_path = engine.config.CONFIG_PATH
    real_local_config_path = engine.config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine.config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine.config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    yield tmp_path
    engine.config.CONFIG_PATH = real_config_path
    engine.config.LOCAL_CONFIG_PATH = real_local_config_path
    engine.config.reload()


def _write_engine_config(tmp_path, nvdec):
    (tmp_path / "config.toml").write_text(
        f"[engine]\nname = \"ffmpeg\"\nnvdec = {nvdec}\n"
        f"[paths]\nwork_dir = '{tmp_path}'\noutput_dir = '{tmp_path / 'renders'}'\n",
        encoding="utf-8",
    )
    engine.config.reload()


def _registered_project(tmp_path, name):
    import hashlib

    media = tmp_path / "original.mp4"
    media.write_bytes(b"source video bytes")
    digest = hashlib.sha256(media.read_bytes()).hexdigest()
    return {
        "name": name,
        "duration_seconds": 2,
        "work_dir": str(tmp_path),
        "tracks": [{
            "track_id": "v0", "kind": "video",
            "clips": [{"clip_id": "clip1", "asset_ref": digest, "src_in": 0.0,
                       "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}],
        }],
        "assets": {digest: {"path": str(media), "sha256": digest,
                            "probe": {"duration": 2.0, "width": 1920, "height": 1080,
                                      "audio_codec": None, "audio_channels": None}}},
    }


def test_nvdec_flag_and_config(monkeypatch, _tmp_engine_config):
    from engine import ffmpeg as engine_ffmpeg

    captured = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        captured.append(list(command))
        Path(command[-1]).parent.mkdir(parents=True, exist_ok=True)
        Path(command[-1]).write_bytes(b"rendered")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(engine_ffmpeg, "detect_nvenc_nvdec",
                        lambda: {"nvenc": True, "nvdec": True})
    # Patch the module object FfmpegEngine resolves at call time: the render
    # module binds the sibling as ``engine_ffmpeg`` (engine/render.py).
    monkeypatch.setattr(engine.render.engine_ffmpeg, "detect_nvenc_nvdec",
                        lambda: {"nvenc": True, "nvdec": True})
    monkeypatch.setattr(engine.render, "run_ffmpeg", fake_ffmpeg)

    _write_engine_config(_tmp_engine_config, "true")
    job_id = engine.render.render(_registered_project(_tmp_engine_config, "nvdec-on"),
                                  get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert job.output["nvdec"] is True
    assert captured
    command = captured[-1]
    assert "-hwaccel" in command
    assert command[command.index("-y") + 1:command.index("-y") + 3] == ["-hwaccel", "cuda"]

    _write_engine_config(_tmp_engine_config, "false")
    job_id = engine.render.render(_registered_project(_tmp_engine_config, "nvdec-off"),
                                  get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert job.output["nvdec"] is False
    assert "-hwaccel" not in captured[-1]


def test_cached_config_and_probe_state_reset_between_tests(reset_cached_state):
    """C453: sentinels in the config/probe caches do not survive reset_cached_state()."""
    from engine import ffmpeg as engine_ffmpeg
    import engine.base as engine_base

    sentinel = {"sentinel": "leaked"}
    engine.config._CONFIG = sentinel
    engine.config.CONFIG_PATH = Path("sentinel.toml")
    engine.config.LOCAL_CONFIG_PATH = Path("sentinel-local.toml")
    caches = {}
    for module in (engine_base, engine_ffmpeg):
        for owner, attrs in ((module, tuple(vars(module))),
                             (engine_base.FfmpegEngine, tuple(vars(engine_base.FfmpegEngine)))):
            for attr in attrs:
                if attr.startswith("__"):
                    continue
                current = getattr(owner, attr, None)
                if isinstance(current, dict):
                    caches[(owner, attr)] = "dict"
                    setattr(owner, attr, {"sentinel": "leaked"})
                elif isinstance(current, list):
                    caches[(owner, attr)] = "list"
                    setattr(owner, attr, ["leaked"])
                elif isinstance(current, set):
                    caches[(owner, attr)] = "set"
                    setattr(owner, attr, {"leaked"})
    FfmpegEngine._render_globals = {"sentinel": "leaked"}
    try:
        reset_cached_state()
    finally:
        pass
    real = engine.config.get_config()
    assert real is not sentinel
    assert engine.config._CONFIG is not sentinel
    assert "sentinel" not in real
    assert "leaked" not in repr(real)
    assert engine.config.CONFIG_PATH == ROOT / "config.toml"
    assert engine.config.LOCAL_CONFIG_PATH == ROOT / "config.local.toml"
    assert FfmpegEngine._render_globals is None
    for (owner, attr), kind in caches.items():
        if kind == "dict":
            assert getattr(owner, attr) == {}
        elif kind == "list":
            assert getattr(owner, attr) == []
        else:
            assert getattr(owner, attr) == set()


def test_ffmpeg_engine_probe_and_version_info(monkeypatch):
    from engine import ffmpeg as engine_ffmpeg
    from engine import probe as engine_probe

    monkeypatch.setattr(engine_probe, "probe_asset", lambda path: {"path": path, "duration": 2.0})
    monkeypatch.setattr(engine_ffmpeg, "get_ffmpeg_version", lambda: "6.1")
    monkeypatch.setattr(engine_ffmpeg, "detect_nvenc_nvdec",
                        lambda: {"nvenc": True, "nvdec": True})
    # Patch the module object FfmpegEngine resolves at call time: the render
    # module binds the sibling as ``engine_ffmpeg`` (engine/render.py), so
    # patch that object too; engine.probe is resolved via sys.modules.
    monkeypatch.setattr(engine.render.engine_ffmpeg, "get_ffmpeg_version", lambda: "6.1")
    monkeypatch.setattr(engine.render.engine_ffmpeg, "detect_nvenc_nvdec",
                        lambda: {"nvenc": True, "nvdec": True})
    engine_instance = FfmpegEngine()
    assert engine_instance.probe("x.mp4") == {"path": "x.mp4", "duration": 2.0}
    assert engine_instance.version_info() == {
        "ffmpeg_version": "6.1", "nvenc": True, "nvdec": True}


def test_version_info_uses_patched_ffmpeg_module(monkeypatch):
    import engine.ffmpeg
    import engine.probe

    monkeypatch.setattr(engine.ffmpeg, "get_ffmpeg_version", lambda: "6.1")
    monkeypatch.setattr(engine.ffmpeg, "detect_nvenc_nvdec",
                        lambda: {"nvenc": True, "nvdec": True})
    # engine.render binds the same sibling as ``engine_ffmpeg``; patch that
    # view too so the patch wins whichever render globals FfmpegEngine uses.
    monkeypatch.setattr(engine.render.engine_ffmpeg, "get_ffmpeg_version", lambda: "6.1")
    monkeypatch.setattr(engine.render.engine_ffmpeg, "detect_nvenc_nvdec",
                        lambda: {"nvenc": True, "nvdec": True})
    monkeypatch.setattr(engine.ffmpeg, "run_command",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("run_command must not run")))
    monkeypatch.setattr(engine.probe, "run_command",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("run_command must not run")))
    # Probe both views of the ffmpeg module, plus probe, so a real
    # run_command call anywhere raises instead of reaching ffmpeg.
    for module in (engine.ffmpeg, engine.render.engine_ffmpeg):
        monkeypatch.setattr(module, "run_command",
                            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("run_command must not run")))
    assert FfmpegEngine().version_info() == {
        "ffmpeg_version": "6.1", "nvenc": True, "nvdec": True}
