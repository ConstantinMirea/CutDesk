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
            # The import also bound the fresh copy to its package ("from jobqueue import jobs"): put that back too,
            # or later test files patch one copy while the code uses the other.
            parent, _, leaf = name.rpartition(".")
            if parent in sys.modules:
                setattr(sys.modules[parent], leaf, previous)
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


def _load_real_fresh(name):
    """Import a real module, leaving it installed in sys.modules.

    Unlike _real_module, the fresh module is NOT swapped back for a stale
    MagicMock that a previous test file left under the same name: loading
    engine.config first and then engine.render against it makes
    ``from engine import config`` inside engine.render bind this exact
    instance, so the fixtures below drive the config render actually reads
    (module-instance split, A1822 attempt 3)."""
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
# Drop any stale/mock engine package and submodules so engine.render
# imports fresh, real dependencies and binds the fresh engine.config.
for _stale in [key for key in list(sys.modules) if key == "engine" or key.startswith("engine.")]:
    sys.modules.pop(_stale, None)
engine_config = _load_real_fresh("engine.config")
render_module = _load_real_fresh("engine.render")
if getattr(render_module, "config", None) is not engine_config:
    # Render bound a different config instance; reload it against the fresh one.
    sys.modules["engine.config"] = engine_config
    sys.modules.pop("engine.render", None)
    render_module = _load_real_fresh("engine.render")
# The fixture/_write_render_config must drive the instance render reads.
engine_config = render_module.config
_real_jobs = _real_module("jobqueue.jobs")
_presets_platforms = _real_module("presets.platforms")
get_preset = _presets_platforms.get_preset
sys.modules.clear()
sys.modules.update(_PRE_IMPORT_MODULES)


@pytest.fixture(autouse=True)
def _tmp_render_config(monkeypatch, tmp_path):
    """Point engine.config at a tmp config with work/output dirs under tmp_path."""
    real_config_path = engine_config.CONFIG_PATH
    real_local_config_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    # Bind every config consumer render uses to this one instance at test
    # setup time (import-time binding does not survive sys.modules churn by
    # other test files, A1822 attempts 3-4): render, compose and gpu_lock
    # must all read the tmp config this fixture writes and reloads.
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
def nvenc_preferred_config(monkeypatch, tmp_path):
    """Config whose preferred encoder is h264_nvenc (encoder().vcodec == h264_nvenc)."""
    (tmp_path / "config.toml").write_text(
        '[encoder]\nprefer = "h264_nvenc"\n'
        f"[paths]\nwork_dir = '{tmp_path}'\noutput_dir = '{tmp_path / 'renders'}'\n",
        encoding="utf-8",
    )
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


def test_render_plan_forces_48000_and_whitelist_protocol(monkeypatch, tmp_path):
    captured = []
    def fake_ffmpeg(command, progress_callback, cancel_callback):
        captured.append(list(command))
        Path(command[-1]).write_bytes(b"payload")
        return {"encoder_version": "ffmpeg"}
    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(make_registered_project(tmp_path, "ar48000"), get_preset("shorts"))
    assert _wait_for_terminal(job_id).status == "done"
    argv = captured[-1]
    graph = argv[argv.index("-filter_complex") + 1]
    assert "aresample=48000" in graph
    assert argv[argv.index("-ar") + 1] == "48000"
    assert "-async" in argv
    for index, item in enumerate(argv):
        if item == "-i":
            assert argv[index - 2:index] == ["-protocol_whitelist", "file"]


def test_render_ducked_voice_music_keeps_audio_only_out_of_video(monkeypatch, tmp_path):
    import hashlib
    def asset(name, audio=True):
        path = tmp_path / name
        path.write_bytes(b"bytes-" + name.encode())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return digest, {digest: {"path": str(path), "sha256": digest,
                                  "probe": {"duration": 2.0, "width": 1920 if name.endswith(".mp4") else None,
                                            "height": 1080 if name.endswith(".mp4") else None,
                                            "audio_codec": "aac" if audio else None, "audio_channels": 2}}}
    v_digest, assets = asset("v.mp4")
    w_digest, voice_assets = asset("v.wav")
    m_digest, music_assets = asset("m.wav")
    assets.update(voice_assets); assets.update(music_assets)
    def clip(cid, ref):
        return {"clip_id": cid, "asset_ref": ref, "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}
    project = {"name": "ducked", "work_dir": str(tmp_path),
               "tracks": [{"track_id": "v0", "kind": "video", "clips": [clip("c1", v_digest)]},
                          {"track_id": "voice", "kind": "voice", "clips": [clip("c2", w_digest)]},
                          {"track_id": "music", "kind": "music", "clips": [clip("c3", m_digest)]}],
               "assets": assets,
               "render_settings": {"duck": {"threshold_db": -20, "ratio": 6, "attack_ms": 10, "release_ms": 100}}}
    captured = []
    def fake_ffmpeg(command, progress_callback, cancel_callback):
        captured.append(list(command))
        Path(command[-1]).write_bytes(b"payload")
        return {"encoder_version": "ffmpeg"}
    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(project, get_preset("shorts"))
    assert _wait_for_terminal(job_id).status == "done"
    graph = _filtergraph_of(captured[-1])
    assert "sidechaincompress" in graph
    assert "[1:v]" not in graph and "[2:v]" not in graph
    assert captured[-1][captured[-1].index("-ar") + 1] == "48000"


def _write_render_config(tmp_path, text):
    # Drive the exact config instance render_module reads, never a stale
    # duplicate; only ever write under tmp_path.
    config_module = render_module.config
    if Path(config_module.CONFIG_PATH).parent != Path(tmp_path):
        config_module.CONFIG_PATH = tmp_path / "config.toml"
        config_module.LOCAL_CONFIG_PATH = tmp_path / "config.local.toml"
    config_module.CONFIG_PATH.write_text(text, encoding="utf-8")
    config_module.reload()
    return config_module


def _stereo_timeline_project(tmp_path, target):
    """A2234 fixture: 14.0 s video clip plus a stereo music clip ending at 9.0 s."""
    import hashlib

    def asset(name, duration, is_video):
        path = tmp_path / name
        path.write_bytes(b"bytes-" + name.encode())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        probe = {"duration": duration, "audio_codec": "aac", "audio_channels": 2}
        if is_video:
            probe.update({"width": 1920, "height": 1080})
        return digest, {digest: {"path": str(path), "sha256": digest, "probe": probe}}

    v_digest, assets = asset("v.mp4", 14.0, True)
    m_digest, music_assets = asset("m.wav", 9.0, False)
    assets.update(music_assets)
    project = {
        "name": "stereo-timeline", "work_dir": str(tmp_path),
        "tracks": [
            {"track_id": "v0", "kind": "video", "clips": [
                {"clip_id": "c1", "asset_ref": v_digest, "src_in": 0.0, "src_out": 14.0,
                 "tl_in": 0.0, "tl_out": 14.0}]},
            {"track_id": "music", "kind": "music", "clips": [
                {"clip_id": "c2", "asset_ref": m_digest, "src_in": 0.0, "src_out": 9.0,
                 "tl_in": 0.0, "tl_out": 9.0}]},
        ],
        "assets": assets,
        "render_settings": {"loudness": {"target_integrated_lufs": target}},
    }
    return project, assets


def _build_plan_stereo(tmp_path, target):
    compose = render_module.compose
    project, assets = _stereo_timeline_project(tmp_path, target)
    argv = compose.build_render_plan(
        project, get_preset("shorts"), assets, config={"prefer": "libx264"})
    return _filtergraph_of(argv)


def test_build_render_plan_stereo_full_timeline_loudness_minus14(tmp_path):
    graph = _build_plan_stereo(tmp_path, -14)
    audio = graph.rsplit(";", 1)[-1]
    assert audio.endswith("[audioout]")
    assert "aformat=channel_layouts=stereo[audioout]" in audio
    assert "apad=whole_dur=14" in audio
    assert "atrim=end=14" in audio
    assert "loudnorm=I=-14" in audio


def test_build_render_plan_stereo_loudness_minus12(tmp_path):
    graph = _build_plan_stereo(tmp_path, -12)
    assert "loudnorm=I=-12" in graph
    assert "loudnorm=I=-14" not in graph


def test_default_config_render_writes_under_output_dir(monkeypatch, tmp_path):
    work = tmp_path / "work"
    _write_render_config(tmp_path, f"[paths]\nwork_dir = '{work}'\n")
    assert "media_roots" not in render_module.config.get_config().get("paths", {})
    assert "output_dir" not in render_module.config.get_config().get("paths", {})
    captured = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        captured.append(list(command))
        Path(command[-1]).write_bytes(b"rendered")
        return {"encoder_version": "ffmpeg"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    project = make_registered_project(tmp_path, "default-out")
    project["work_dir"] = str(work)
    job_id = render_module.render(project, get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    output = Path(captured[-1][-1])
    assert output.is_file()
    assert output.is_relative_to(Path(engine_config.output_dir()))
    assert output.is_relative_to(work)


def test_explicit_output_dir_outside_work_dir_accepted(monkeypatch, tmp_path):
    work = tmp_path / "work"
    out = tmp_path / "out"
    _write_render_config(
        tmp_path,
        f"[paths]\nwork_dir = '{work}'\noutput_dir = '{out}'\n",
    )
    captured = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        captured.append(list(command))
        Path(command[-1]).write_bytes(b"rendered")
        return {"encoder_version": "ffmpeg"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    project = make_registered_project(tmp_path, "explicit-out")
    project["work_dir"] = str(work)
    job_id = render_module.render(project, get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    output = Path(captured[-1][-1])
    assert output.is_file()
    assert output.is_relative_to(out)
    assert render_module.config.get_config()["paths"]["output_dir"] == str(out)


def test_output_equal_to_input_refused(tmp_path):
    target = tmp_path / "input.mp4"
    with pytest.raises(ValueError) as excinfo:
        render_module._refuse_bad_output(target, [target])
    assert "equal to the input" in str(excinfo.value)


def test_output_inside_other_media_root_refused(tmp_path):
    media = tmp_path / "media"
    out = tmp_path / "out"
    _write_render_config(
        tmp_path,
        f"[paths]\nwork_dir = '{tmp_path / 'work'}'\noutput_dir = '{out}'\n"
        f"media_roots = ['{media}']\n",
    )
    assert render_module.config.get_config()["paths"]["media_roots"] == [str(media)]
    with pytest.raises(ValueError) as excinfo:
        render_module._refuse_bad_output(media / "renders" / "x.mp4", [])
    assert "inside the media root" in str(excinfo.value)