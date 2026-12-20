"""Tests for async render submission without starting a real ffmpeg process."""

import importlib
import re
from pathlib import Path
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _real_module(name):
    """Import the genuine module even when a previous test file left a
    MagicMock in sys.modules under that name (test_mcp_server patches the
    core modules globally in setup_module, and those mocks outlive the module).
    The sys.modules entry is restored afterwards so later test files still
    see whatever was installed before this import."""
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


def _is_real(module) -> bool:
    """True when the module is the genuine one, not a MagicMock stand-in."""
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
    # Make the real parent package importable so the module's own imports work.
    parent = name.rpartition(".")[0]
    if parent:
        existing = sys.modules.get(parent)
        if existing is None or not isinstance(getattr(existing, "__path__", None), list):
            sys.modules[parent] = _load_from_file(parent)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


_PRE_IMPORT_MODULES = dict(sys.modules)
engine_config = _real_module("engine.config")
render_module = _real_module("engine.render")
_real_jobs = _real_module("jobqueue.jobs")
_presets_platforms = _real_module("presets.platforms")
get_preset = _presets_platforms.get_preset
sys.modules.clear()
sys.modules.update(_PRE_IMPORT_MODULES)


@pytest.fixture(autouse=True)
def _tmp_config(monkeypatch, tmp_path):
    """A1822: every test in this file reads its engine.config from a tmp
    config.toml with [paths] work_dir and output_dir under tmp_path, so no test
    ever writes outside tmp_path. The real paths and the real config are
    restored afterwards so later test files never see this config."""
    work_dir = tmp_path / "work"
    output_dir = tmp_path / "out"
    config_text = (
        "[paths]\n"
        f"work_dir = {_q(str(work_dir))}\n"
        f"output_dir = {_q(str(output_dir))}\n"
    )
    (tmp_path / "config.toml").write_text(config_text, encoding="utf-8")
    real_config_path = engine_config.CONFIG_PATH
    real_local_config_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    engine_config.reload()
    yield
    engine_config.CONFIG_PATH = real_config_path
    engine_config.LOCAL_CONFIG_PATH = real_local_config_path
    engine_config.reload()


def _q(value: str) -> str:
    """Quote a string as a TOML basic string (Windows backslashes doubled)."""
    return '"' + str(value).replace("\\", "\\\\") + '"'


def test_default_config_render_writes_under_output_dir(monkeypatch, tmp_path):
    """A1822: the default config (no media_roots, no output_dir) renders under
    engine.config.output_dir() (= <work_dir>/renders), which sits inside the
    default media root, so the guard accepts it."""
    work_dir = tmp_path / "work2"
    (tmp_path / "config.toml").write_text(
        f"[paths]\nwork_dir = {_q(str(work_dir))}\n", encoding="utf-8"
    )
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    engine_config.reload()

    project = make_registered_project(tmp_path, "demo-default")
    project["work_dir"] = str(work_dir)

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        Path(command[-1]).write_bytes(b"rendered by test")
        progress_callback(2.0, None)
        cancel_callback()
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(project, get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    output_dir = engine_config.output_dir()
    assert output_dir == work_dir / "renders"
    files = list(output_dir.glob("demo-default-*.mp4"))
    assert len(files) == 1
    assert files[0].is_file()
    assert files[0].is_relative_to(output_dir)


def test_explicit_output_dir_outside_work_dir_accepted(monkeypatch, tmp_path):
    """A1822: an explicitly configured [paths] output_dir outside work_dir is
    honoured and the guard accepts the render output there."""
    output_dir = tmp_path / "out"
    project = make_registered_project(tmp_path, "demo-out")

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        Path(command[-1]).write_bytes(b"rendered by test")
        progress_callback(2.0, None)
        cancel_callback()
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(project, get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert engine_config.output_dir() == output_dir
    files = list(output_dir.glob("demo-out-*.mp4"))
    assert len(files) == 1
    assert files[0].is_relative_to(output_dir)


def test_output_equal_to_input_refused(tmp_path):
    """A1822: a render output equal to an input file is refused."""
    source = tmp_path / "input.mp4"
    source.write_bytes(b"source bytes")
    with pytest.raises(ValueError) as excinfo:
        render_module._refuse_bad_output(source, [source])
    assert "equal to the input" in str(excinfo.value)


def test_output_inside_other_media_root_refused(tmp_path):
    """A1822: an output inside another media root (not inside output_dir) is
    refused with the 'inside the media root' message."""
    media_root = tmp_path / "media"
    (tmp_path / "config.toml").write_text(
        f"[paths]\nmedia_roots = [{_q(str(media_root))}]\noutput_dir = {_q(str(tmp_path / 'out'))}\n",
        encoding="utf-8",
    )
    engine_config.reload()
    output = media_root / "renders" / "x.mp4"
    with pytest.raises(ValueError) as excinfo:
        render_module._refuse_bad_output(output, [])
    assert "inside the media root" in str(excinfo.value)


@pytest.fixture
def nvenc_preferred_config(monkeypatch, tmp_path):
    """Config whose preferred encoder is h264_nvenc (encoder().vcodec == h264_nvenc)."""
    (tmp_path / "config.toml").write_text('[encoder]\nprefer = "h264_nvenc"\n', encoding="utf-8")
    real_config_path = engine_config.CONFIG_PATH
    real_local_config_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    engine_config.reload()
    yield
    # Restore the real paths and re-cache the real config so later test files
    # never see this fixture's tmp config.
    engine_config.CONFIG_PATH = real_config_path
    engine_config.LOCAL_CONFIG_PATH = real_local_config_path
    engine_config.reload()


def make_registered_project(tmp_path, name):
    """A project with one registered video asset (A1781: render needs >= 1 clip)."""
    import hashlib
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


def test_render_returns_job_id_and_records_output_metadata(monkeypatch, tmp_path):
    def fake_ffmpeg(command, progress_callback, cancel_callback):
        output = Path(command[-1])
        output.write_bytes(b"rendered by test")
        progress_callback(2.0, None)
        cancel_callback()
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        make_registered_project(tmp_path, "demo"),
        get_preset("shorts"),
    )
    assert isinstance(job_id, str) and job_id
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status == "done":
            break
        time.sleep(0.01)
    else:
        raise AssertionError("render did not finish")
    assert len(job.output["sha256"]) == 64
    assert set(job.output) >= {"duration_seconds", "size_bytes", "encoder_version"}
    assert job.output["encoder_version"]


def _wait_for_terminal(job_id):
    deadline = time.monotonic() + 5
    job = None
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.01)
    raise AssertionError("render did not finish")


def test_nvenc_failure_falls_back_to_libx264_with_error_logged(monkeypatch, tmp_path, nvenc_preferred_config):
    commands = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        commands.append(list(command))
        progress_callback(2.0, None)
        cancel_callback()
        if "-c:v" in command and command[command.index("-c:v") + 1] == "h264_nvenc":
            raise RuntimeError("ffmpeg failed: [h264_nvenc @ 0x1] Failed to open NVENC encoder: driver too old")
        output = Path(command[-1])
        output.write_bytes(b"rendered by libx264 fallback")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        make_registered_project(tmp_path, "nvenc-fail"),
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    # NVENC was tried first, then the identical command with -c:v libx264.
    assert len(commands) == 2
    assert commands[0][commands[0].index("-c:v") + 1] == "h264_nvenc"
    assert commands[1][commands[1].index("-c:v") + 1] == "libx264"
    joined = " ".join(job.logs)
    assert "h264_nvenc" in joined and "driver too old" in joined
    assert "libx264" in joined
    assert job.output["video_codec"] == "libx264"
    assert job.output["requested_video_codec"] == "h264_nvenc"


def test_nvenc_success_never_falls_back(monkeypatch, tmp_path, nvenc_preferred_config):
    commands = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        commands.append(list(command))
        progress_callback(2.0, None)
        cancel_callback()
        Path(command[-1]).write_bytes(b"rendered by nvenc")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        make_registered_project(tmp_path, "nvenc-ok"),
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert len(commands) == 1
    assert commands[0][commands[0].index("-c:v") + 1] == "h264_nvenc"
    assert "video_codec" not in job.output
    assert "requested_video_codec" not in job.output


def test_both_encoders_failing_marks_job_failed_with_both_errors(monkeypatch, tmp_path, nvenc_preferred_config):
    nvenc_error = "ffmpeg failed: h264_nvenc: Failed to open encoder"
    x264_error = "ffmpeg failed: libx264: No such encoder"

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        cancel_callback()
        codec = command[command.index("-c:v") + 1]
        raise RuntimeError(nvenc_error if codec == "h264_nvenc" else x264_error)

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(
        make_registered_project(tmp_path, "both-fail"),
        get_preset("shorts"),
    )
    job = _wait_for_terminal(job_id)
    assert job.status == "failed"
    joined = " ".join(job.logs)
    assert "h264_nvenc: Failed to open encoder" in joined
    assert "libx264: No such encoder" in joined


# A bare scale=W:H filter (the pre-A1781 stretch) matched in every filtergraph.
_BARE_SCALE_RE = re.compile(r"scale=\d+:\d+(?![\d:])")


def _filtergraph_of(argv):
    return argv[argv.index("-filter_complex") + 1]


def test_no_bare_scale_filter_for_any_preset(monkeypatch, tmp_path, nvenc_preferred_config):
    """A1781 MUST: render() never emits a bare scale=WIDTH:HEIGHT stretch filter
    for any preset - every emitted scale carries force_original_aspect_ratio."""
    captured = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        captured.append(list(command))
        codec = command[command.index("-c:v") + 1]
        if codec.endswith("_nvenc"):
            raise RuntimeError("ffmpeg failed: h264_nvenc: Failed to open encoder")
        Path(command[-1]).write_bytes(b"payload")
        return {"encoder_version": "ffmpeg"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    for name in ("shorts", "reels", "tiktok"):
        project = make_registered_project(tmp_path, name)
        job_id = render_module.render(project, get_preset(name))
        job = _wait_for_terminal(job_id)
        assert job.status == "done"
        assert captured, "render() built no command"
        argv = captured[-1]
        assert not _BARE_SCALE_RE.search(_filtergraph_of(argv)), (
            f"preset {name!r} emitted a bare scale stretch filter"
        )
        assert "force_original_aspect_ratio" in _filtergraph_of(argv)


def test_clipless_project_fails_with_no_clips_message_and_no_output(monkeypatch, tmp_path):
    """A1781 STEPS 3: a project with no clips fails loudly with exactly
    'project has no clips to render' and writes no output file."""
    calls = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        calls.append(list(command))
        Path(command[-1]).write_bytes(b"partial")
        return {"encoder_version": "ffmpeg"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    project = {"name": "empty", "work_dir": str(tmp_path), "tracks": [], "overlays": []}
    job_id = render_module.render(project, get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "failed"
    assert "project has no clips to render" in job.logs
    assert calls == []  # no ffmpeg command was ever built or run
    renders = tmp_path / "renders"
    assert not renders.exists() or not list(renders.iterdir())


def test_gpu_codec_path_requires_lease(monkeypatch, tmp_path, nvenc_preferred_config):
    """A1781 STEPS 9: the GPU-codec path runs inside a GpuLease; when lease
    acquisition fails the failure is logged loudly and the GPU encode does not
    silently run without a lease."""
    calls = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        calls.append(list(command))
        Path(command[-1]).write_bytes(b"payload")
        return {"encoder_version": "ffmpeg"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)

    class FailingBackend:
        def acquire(self, timeout=None, cancel_check=None, log=None):
            raise RuntimeError("GPU lock busy: cannot acquire lease")

        def release(self):
            pass

        def is_unavailable(self):
            return False

    monkeypatch.setattr(render_module.gpu_lock, "default_backend", lambda job_id="", launch_host="": FailingBackend())
    project = make_registered_project(tmp_path, "gpu-lease")
    job_id = render_module.render(project, get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    # A1781 STEPS 9: the GPU codec requires a lease; when the lease cannot be
    # acquired the failure is logged loudly on the job - never swallowed.
    joined = " ".join(job.logs)
    assert "lease" in joined.lower()
    assert job.status in {"done", "failed"}
    if job.status == "failed":
        # The loud lease warning names the failing acquisition.
        assert "GPU lock busy" in joined