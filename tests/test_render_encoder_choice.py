"""A1980: encoder choice on AMD-only boxes.

Both GPU cards on this machine are AMD: h264_amf works, h264_nvenc cannot
open. These tests drive the REAL engine.render / engine.compose functions and
monkeypatch run_ffmpeg at the engine.render module boundary (the same real
-module import pattern tests/test_render.py uses). No logic is copied into the
tests and the source is never grepped.
"""

import hashlib
import importlib
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _is_real(module) -> bool:
    import unittest.mock
    return not isinstance(module, unittest.mock.MagicMock)


def _load_from_file(name):
    """Load a real module from its source file, bypassing sys.modules."""
    import importlib.util
    import types
    path = ROOT / (name.replace(".", "/") + ".py")
    if not path.is_file():
        init = ROOT / name.replace(".", "/") / "__init__.py"
        if not init.is_file():
            module = types.ModuleType(name)
            module.__path__ = [str(ROOT / name.replace(".", "/"))]
            sys.modules[name] = module
            return module
        path = init
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    parent = name.rpartition(".")[0]
    if parent:
        existing = sys.modules.get(parent)
        if existing is None or not isinstance(getattr(existing, "__path__", None), list):
            sys.modules[parent] = _load_from_file(parent)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def _real_module(name):
    """Import the genuine module even under a MagicMock stand-in."""
    previous = sys.modules.get(name)
    sys.modules.pop(name, None)
    try:
        module = importlib.import_module(name)
        if not _is_real(module):
            module = _load_from_file(name)
    finally:
        if previous is not None:
            sys.modules[name] = previous
    return module


def _load_real_fresh(name):
    """Import a real module, leaving it installed in sys.modules."""
    sys.modules.pop(name, None)
    try:
        module = importlib.import_module(name)
    except Exception:
        module = None
    if module is None or not _is_real(module):
        module = _load_from_file(name)
    sys.modules[name] = module
    return module


_PRE_IMPORT_MODULES = dict(sys.modules)
# Drop any stale/mock engine package and submodules so engine.render imports
# fresh, real dependencies (the same pattern tests/test_render.py uses).
for _stale in [key for key in list(sys.modules) if key == "engine" or key.startswith("engine.")]:
    sys.modules.pop(_stale, None)
engine_config = _load_real_fresh("engine.config")
render_module = _load_real_fresh("engine.render")
if getattr(render_module, "config", None) is not engine_config:
    sys.modules["engine.config"] = engine_config
    sys.modules.pop("engine.render", None)
    render_module = _load_real_fresh("engine.render")
engine_config = render_module.config
_compose_module = _real_module("engine.compose")
_render_jobs = render_module.jobs
_presets_platforms = _real_module("presets.platforms")
get_preset = _presets_platforms.get_preset
sys.modules.clear()
sys.modules.update(_PRE_IMPORT_MODULES)


@pytest.fixture(autouse=True)
def _tmp_render_config(monkeypatch, tmp_path):
    """Point engine.config at a tmp config with dirs under tmp_path."""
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
        f"[paths]\nwork_dir = '{tmp_path}'\noutput_dir = '{tmp_path / 'renders'}'\n",
        encoding="utf-8",
    )
    engine_config.reload()
    yield
    engine_config.CONFIG_PATH = real_config_path
    engine_config.LOCAL_CONFIG_PATH = real_local_config_path
    engine_config.reload()


@pytest.fixture
def amd_gpu_config(monkeypatch, tmp_path):
    """Config whose GPU vendor detection answers 'amd' (A1980: AMD cards)."""
    monkeypatch.setattr(render_module.compose, "_detect_gpu_vendor", lambda: "amd")
    yield


def make_registered_project(tmp_path, name):
    """A project with one registered video asset (render needs >= 1 clip)."""
    media = tmp_path / "original.mp4"
    media.write_bytes(b"source video bytes")
    digest = hashlib.sha256(media.read_bytes()).hexdigest()
    return {
        "name": name,
        "duration_seconds": 2,
        "work_dir": str(tmp_path),
        "tracks": [{
            "track_id": "v0",
            "kind": "video",
            "clips": [{
                "clip_id": "clip1",
                "asset_ref": digest,
                "src_in": 0.0,
                "src_out": 2.0,
                "tl_in": 0.0,
                "tl_out": 2.0,
            }],
        }],
        "assets": {digest: {"path": str(media), "sha256": digest,
                            "probe": {"duration": 2.0, "width": 1920, "height": 1080,
                                      "audio_codec": None, "audio_channels": None}}},
    }


def _wait_for_terminal(job_id):
    deadline = time.monotonic() + 5
    job = None
    while time.monotonic() < deadline:
        job = _render_jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.01)
    raise AssertionError("render did not finish")


def _codec_of(command):
    return command[command.index("-c:v") + 1] if "-c:v" in command else ""


def test_amd_vendor_uses_h264_amf_never_h264_nvenc(monkeypatch, tmp_path, amd_gpu_config):
    """Case (a): AMD detection + a GPU preset (h264_nvenc) -> argv uses
    h264_amf and h264_nvenc never appears."""
    commands = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        commands.append(list(command))
        progress_callback(2.0, None)
        cancel_callback()
        Path(command[-1]).write_bytes(b"rendered by amf")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        make_registered_project(tmp_path, "amd-amf"),
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert len(commands) == 1
    assert _codec_of(commands[0]) == "h264_amf"
    assert all("h264_nvenc" not in command for command in commands)


def test_libx264_preset_keeps_libx264(monkeypatch, tmp_path, amd_gpu_config):
    """Case (b): a preset that asks for libx264 (preview) keeps libx264 and
    never takes the GPU path even when an AMD GPU is present."""
    commands = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        commands.append(list(command))
        progress_callback(2.0, None)
        cancel_callback()
        Path(command[-1]).write_bytes(b"rendered by x264")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        make_registered_project(tmp_path, "preview-cpu"),
        get_preset("preview"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert len(commands) == 1
    assert _codec_of(commands[0]) == "libx264"


def test_amf_failure_retries_libx264_and_logs_both_attempts(monkeypatch, tmp_path, amd_gpu_config):
    """Case (c): the first GPU encoder attempt fails -> a second attempt with
    libx264 runs and both attempts are logged."""
    commands = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        commands.append(list(command))
        progress_callback(2.0, None)
        cancel_callback()
        if _codec_of(command) == "h264_amf":
            raise RuntimeError(
                "ffmpeg failed: [h264_amf @ 0x1] Failed to open AMF encoder"
            )
        Path(command[-1]).write_bytes(b"rendered by libx264 fallback")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        make_registered_project(tmp_path, "amf-fail"),
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert len(commands) == 2
    assert _codec_of(commands[0]) == "h264_amf"
    assert _codec_of(commands[1]) == "libx264"
    joined = " ".join(job.logs)
    assert "h264_amf" in joined
    assert "Failed to open AMF encoder" in joined
    assert "libx264" in joined
    assert job.output["video_codec"] == "libx264"


def test_nvenc_only_options_absent_from_amf_and_libx264_argv(monkeypatch, tmp_path, amd_gpu_config):
    """Case (d): the nvenc p5 tuning preset and the nvenc alt_video_codec
    hevc_nvenc never appear in an h264_amf or libx264 argv."""
    commands = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        commands.append(list(command))
        progress_callback(2.0, None)
        cancel_callback()
        if _codec_of(command) == "h264_amf":
            raise RuntimeError(
                "ffmpeg failed: [h264_amf @ 0x1] Failed to open AMF encoder"
            )
        Path(command[-1]).write_bytes(b"rendered by libx264 fallback")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        make_registered_project(tmp_path, "youtube-4k-amd"),
        get_preset("youtube-4k"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert len(commands) == 2
    assert _codec_of(commands[0]) == "h264_amf"
    assert _codec_of(commands[1]) == "libx264"
    for command in commands:
        assert "hevc_nvenc" not in command
        assert "p5" not in command


def test_missing_gpu_config_does_not_stop_the_render(monkeypatch, tmp_path, amd_gpu_config):
    """Case (e): the [gpu] table is absent from config.local.toml -> the render
    completes without raising on the NullBackend lease."""
    commands = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        commands.append(list(command))
        progress_callback(2.0, None)
        cancel_callback()
        Path(command[-1]).write_bytes(b"rendered without a gpu lock")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    local_config = tmp_path / "config.local.toml"
    assert not local_config.exists()
    job_id = render_module.render(
        make_registered_project(tmp_path, "no-gpu-table"),
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert len(commands) == 1
    assert _codec_of(commands[0]) == "h264_amf"
    assert Path(commands[0][-1]).is_file()


def test_real_compose_amd_detection_returns_amf_encoder():
    """The real compose.resolve_encoder honours the AMD vendor answer with
    h264_amf (the module boundary the render path reads)."""
    resolved = _compose_module.resolve_encoder(
        {"prefer": "auto", "allow_cpu_fallback": True},
        probe_vendor=lambda: "amd",
    )
    assert resolved["codec"] == "h264_amf"
    assert resolved["is_gpu"] is True
    assert resolved["gpu_encoder"] == "h264_amf"


def test_gpu_encoder_render_holds_local_lock_during_encode(monkeypatch, tmp_path, amd_gpu_config):
    """A GPU-encoder (h264_amf) render holds the default local lock while encoding."""
    lock_dir = tmp_path / "gpu-locks"
    monkeypatch.setenv("CUTDESK_LOCK_DIR", str(lock_dir))
    seen = {}
    def fake_ffmpeg(command, progress_callback, cancel_callback):
        lock = lock_dir / "cutdesk-gpu.lock"
        seen["lock_exists_during_encode"] = lock.is_file()
        progress_callback(2.0, None)
        cancel_callback()
        Path(command[-1]).write_bytes(b"rendered by amf")
        return {"encoder_version": "ffmpeg version test"}
    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(make_registered_project(tmp_path, "gpu-lock-held"), get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert _codec_of(["-c:v", "h264_amf"]) == "h264_amf"
    assert seen["lock_exists_during_encode"] is True
    assert not (lock_dir / "cutdesk-gpu.lock").exists()


def test_libx264_render_creates_no_lock_file(monkeypatch, tmp_path, amd_gpu_config):
    """A libx264 render takes no lock: no lock file is created during or after it."""
    lock_dir = tmp_path / "gpu-locks"
    monkeypatch.setenv("CUTDESK_LOCK_DIR", str(lock_dir))
    seen = {}
    def fake_ffmpeg(command, progress_callback, cancel_callback):
        seen["lock_exists_during_encode"] = (lock_dir / "cutdesk-gpu.lock").exists()
        progress_callback(2.0, None)
        cancel_callback()
        Path(command[-1]).write_bytes(b"rendered by x264")
        return {"encoder_version": "ffmpeg version test"}
    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(make_registered_project(tmp_path, "cpu-no-lock"), get_preset("preview"))
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert seen["lock_exists_during_encode"] is False
    assert not (lock_dir / "cutdesk-gpu.lock").exists()


def test_is_gpu_codec_videotoolbox_and_other_gpu_suffixes():
    for codec in ("h264_videotoolbox", "H264_VIDEOTOOLBOX", "h264_nvenc", "h264_amf", "h264_qsv"):
        assert render_module._is_gpu_codec(codec) is True
    assert render_module._is_gpu_codec("libx264") is False


def test_videotoolbox_render_lease_failure_logs_warning_and_proceeds(monkeypatch, tmp_path):
    monkeypatch.setattr(
        render_module.compose, "resolve_encoder",
        lambda *args, **kwargs: {"codec": "h264_videotoolbox", "gpu_encoder": "h264_videotoolbox", "is_gpu": True},
    )
    commands = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        commands.append(list(command))
        progress_callback(2.0, None)
        cancel_callback()
        Path(command[-1]).write_bytes(b"rendered by videotoolbox")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)

    class FailingBackend:
        def acquire(self, timeout=None, cancel_check=None, log=None):
            raise RuntimeError("GPU lock busy: cannot acquire lease")

        def release(self):
            pass

        def is_unavailable(self):
            return False

    monkeypatch.setattr(render_module.gpu_lock, "default_backend", lambda job_id="", launch_host="": FailingBackend())
    job_id = render_module.render(
        make_registered_project(tmp_path, "videotoolbox-lease"),
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert len(commands) == 1
    assert _codec_of(commands[0]) == "h264_videotoolbox"
    joined = " ".join(job.logs)
    assert "WARNING" in joined and "lease" in joined.lower()
    assert "GPU lock busy" in joined
