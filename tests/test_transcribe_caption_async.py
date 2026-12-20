"""A1785: hermetic regression tests for the async transcribe_caption handler.

Self-contained: patches the cutdesk core modules in sys.modules BEFORE
cutdesk_mcp.tools_media resolves them (its handler bodies import the core
modules lazily), stubs jobqueue.jobs / captions.whisper / captions.burn /
project.store / project.assets, and calls
cutdesk_mcp.tools_media._transcribe_caption directly. No HTTP server import
(cutdesk_mcp.server is never imported), no network, no GPU, no real files;
media lives under pytest's tmp_path.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CORE_MODULES = [
    "project", "project.store", "project.assets",
    "jobqueue", "jobqueue.jobs",
    "captions", "captions.whisper", "captions.burn",
]

JOB_ID = "job-reg-001"


@pytest.fixture()
def env(tmp_path):
    """Install the hermetic sys.modules mocks and hand the test a handle set."""
    mocks = {name: mock.MagicMock(name=name) for name in CORE_MODULES}
    # Wire parent -> child so ``from pkg import mod`` inside the handler
    # resolves to the exact mocked module objects.
    mocks["project"].store = mocks["project.store"]
    mocks["project"].assets = mocks["project.assets"]
    mocks["jobqueue"].jobs = mocks["jobqueue.jobs"]
    mocks["captions"].whisper = mocks["captions.whisper"]
    mocks["captions"].burn = mocks["captions.burn"]

    whisper = mocks["captions.whisper"]
    whisper.resolve_whisper_config.return_value = {"model_name": "medium", "device": "cuda"}
    words = [
        {"text": "hello", "start": 0.0, "end": 0.5},
        {"text": "world", "start": 0.5, "end": 1.0},
    ]
    whisper.transcribe.return_value = words
    whisper.write_transcript.return_value = str(tmp_path / "transcript.json")

    store = mocks["project.store"]
    store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1}

    burn = mocks["captions.burn"]
    burn.load_caption_style.return_value = {"text": "CAPTION", "font": ""}

    assets = mocks["project.assets"]
    media_path = str(tmp_path / "asset-one.wav")
    assets.resolve_project_media.return_value = media_path

    jobs = mocks["jobqueue.jobs"]
    jobs.get_job.return_value = types.SimpleNamespace(
        job_id=JOB_ID, status="queued", progress=0.0, eta_seconds=None, output={})
    jobs.cancel_job.return_value = True
    jobs.list_jobs.return_value = []
    captured = {}

    def _fake_submit(fn, *args, **kwargs):
        captured["fn"] = fn
        captured["args"] = args
        captured["kwargs"] = kwargs
        return JOB_ID

    jobs.submit.side_effect = _fake_submit

    with mock.patch.dict(sys.modules, mocks):
        import cutdesk_mcp.tools_media as tools_media
        handle = types.SimpleNamespace(
            handler=tools_media._transcribe_caption,
            mocks=mocks,
            captured=captured,
            media_path=media_path,
            tmp_path=tmp_path,
        )
        yield handle


def test_queued_result_is_json_serialisable(env):
    """(a) the queued result carries the str job id and survives json.dumps."""
    result = env.handler({"project_id": "demo", "project_dir": str(env.tmp_path)})
    assert result["result"]["status"] == "queued"
    assert result["result"]["job_id"] == JOB_ID
    # The MagicMock-serialisation bug class: the whole handler result must be
    # plain JSON, never carrying a mock object.
    dumped = json.dumps(result)
    assert JOB_ID in dumped


def test_resolve_project_media_receives_voice_video_track_kinds(env):
    """(b) the media is resolved once with track_kinds ("voice", "video")."""
    env.handler({"project_id": "demo", "project_dir": str(env.tmp_path)})
    assets = env.mocks["project.assets"]
    assert assets.resolve_project_media.call_count == 1
    assert assets.resolve_project_media.call_args.args[0] == "demo"
    assert tuple(assets.resolve_project_media.call_args.kwargs["track_kinds"]) == ("voice", "video")
    assert assets.resolve_project_media.call_args.kwargs["require_audio"] is True


def test_job_body_transcribes_resolved_media_not_project_id(env):
    """(c) executing the submitted callable transcribes the resolved path once."""
    env.handler({"project_id": "demo", "project_dir": str(env.tmp_path)})
    whisper = env.mocks["captions.whisper"]
    # The handler must have submitted a callable that the queue accepted.
    assert callable(env.captured["fn"])
    env.captured["fn"]()
    assert whisper.transcribe.call_count == 1
    assert whisper.transcribe.call_args[0][0] == env.media_path
    # The project id is never passed to the transcriber.
    assert all("demo" not in str(call) for call in whisper.transcribe.call_args_list)
    assert whisper.write_transcript.call_count == 1


def test_submit_refusal_returns_queued_result_with_error(env):
    """(d) a queue refusal (RuntimeError) yields a queued result carrying the error."""
    jobs = env.mocks["jobqueue.jobs"]
    jobs.submit.side_effect = RuntimeError("no GPU backend")
    result = env.handler({"project_id": "demo", "project_dir": str(env.tmp_path)})
    assert isinstance(result, dict)
    assert result["result"]["status"] == "queued"
    assert "no GPU backend" in result["result"]["error"]
    # JSON-serialisable: no mock object leaked into the response.
    dumped = json.dumps(result)
    assert "no GPU backend" in dumped


def test_missing_audio_stream_returns_json_serialisable_error(env):
    """(e) a ValueError from the resolver surfaces as a clear, serialisable error."""
    assets = env.mocks["project.assets"]
    assets.resolve_project_media.side_effect = ValueError("no audio stream in asset")
    result = env.handler({"project_id": "demo", "project_dir": str(env.tmp_path)})
    assert isinstance(result, dict)
    assert result["result"]["error"] == "no audio stream in asset"
    # The note names what to fix.
    assert "add a voice or video clip with audio" in result["note"]
    dumped = json.dumps(result)
    assert "no audio stream in asset" in dumped


def test_cpu_whisper_config_submits_without_gpu_lease(env):
    """A1822: a CPU whisper config submits with needs_gpu False; executing the
    queued callable against a real project.store mirrors the ass path into the
    top-level render_settings."""
    env.mocks["captions.whisper"].resolve_whisper_config.return_value = {
        "model": "base", "device": "cpu", "compute_type": "int8", "allow_cpu": True,
    }
    env.handler({"project_id": "demo", "project_dir": str(env.tmp_path)})
    assert env.captured["kwargs"].get("needs_gpu") is False

    # Run the queued job against a REAL project.store over tmp_path: the
    # handler's best-effort save must now succeed because project/model.py
    # allows the top-level "ass_path" key.
    import importlib
    real_store = importlib.import_module("project.store")
    delenv_work_dir = str(env.tmp_path / "store-work")
    previous_work_dir = real_store.DEFAULT_WORK_DIR
    real_store.DEFAULT_WORK_DIR = delenv_work_dir
    try:
        env.captured["fn"]()
        reopened = real_store.open_project("demo")
        settings = reopened["render_settings"]
        assert settings["ass_path"] == settings["captions"]["ass_path"]
        assert settings["ass_path"].endswith(".ass")
    finally:
        real_store.DEFAULT_WORK_DIR = previous_work_dir


def test_gpu_whisper_config_requests_gpu_lease(env):
    """A1822: a CUDA whisper config still requests the GPU lease."""
    env.mocks["captions.whisper"].resolve_whisper_config.return_value = {
        "model": "base", "device": "cuda", "compute_type": "float16",
    }
    env.handler({"project_id": "demo", "project_dir": str(env.tmp_path)})
    assert env.captured["kwargs"].get("needs_gpu") is True


def test_gpu_missing_lock_dir_fails_with_clear_message(env, monkeypatch, tmp_path):
    """A1822: a GPU-configured transcription whose tmp config has no [gpu]
    lock_dir fails the queued job with the clear 'Missing [gpu] lock_dir'
    message (the queue takes the GPU lease before running the job body)."""
    import sys

    env.mocks["captions.whisper"].resolve_whisper_config.return_value = {
        "model": "base", "device": "cuda", "compute_type": "float16",
    }
    env.handler({"project_id": "demo", "project_dir": str(env.tmp_path)})
    assert env.captured["kwargs"].get("needs_gpu") is True

    # The queue's GPU lease uses engine.gpu_lock.default_backend, which reads
    # the REAL engine.config (restored by tests/conftest.py between files);
    # point its CONFIG_PATH at a tmp config with no [gpu] table.
    import engine.config as engine_config
    real_config_path = engine_config.CONFIG_PATH
    real_local_config_path = engine_config.LOCAL_CONFIG_PATH
    engine_config.CONFIG_PATH = tmp_path / "config.toml"
    engine_config.LOCAL_CONFIG_PATH = tmp_path / "config.local.toml"
    (tmp_path / "config.toml").write_text("[server]\nport = 8003\n", encoding="utf-8")
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    engine_config.reload()
    try:
        # The hermetic queue stand-in only records calls, so drive the lease
        # path through the real backend resolution directly: this is exactly
        # what the queue does before a needs_gpu job body runs.
        from engine import gpu_lock as gpu_lock_module
        with pytest.raises(RuntimeError) as excinfo:
            gpu_lock_module.default_backend()
        assert "Missing [gpu] lock_dir" in str(excinfo.value)
    finally:
        engine_config.CONFIG_PATH = real_config_path
        engine_config.LOCAL_CONFIG_PATH = real_local_config_path
        engine_config.reload()


def test_overlay_logo_saves_logo_path(env):
    """A1822: overlay_logo persists the resolved logos.primary path in the
    project's render_settings['logo']['path'] through a real project.store."""
    import importlib

    real_store = importlib.import_module("project.store")
    store_work = str(env.tmp_path / "logo-store")
    logo_file = env.tmp_path / "primary-logo.png"
    logo_file.write_bytes(b"logo bytes")
    manifest = {"logos": {"primary": str(logo_file)}, "kit_path": str(env.tmp_path)}

    overlay_module = mock.MagicMock(name="visual.overlay")
    overlay_module.load_brand_manifest.return_value = manifest
    overlay_module.resolve_logo_path.return_value = str(logo_file)
    overlay_module.build_overlay_filter.return_value = "movie=logo,overlay"

    real_tools_media = importlib.import_module("cutdesk_mcp.tools_media")
    previous_work_dir = real_store.DEFAULT_WORK_DIR
    real_store.DEFAULT_WORK_DIR = store_work
    try:
        # Drive the real handler with the patched visual.overlay module and a
        # real project store under tmp_path.
        with mock.patch.dict(sys.modules, {"visual": mock.MagicMock(), "visual.overlay": overlay_module}):
            # A real project so store.open_project finds it.
            real_model = importlib.import_module("project.model")
            project = real_model.new_project("logo-proj", "shorts")
            real_store.save_project(project)
            result = real_tools_media._overlay_logo({"project_id": "logo-proj"})
        assert result["result"]["render_settings"]["logo"]["path"] == str(logo_file)
        reopened = real_store.open_project("logo-proj")
        assert reopened["render_settings"]["logo"]["path"] == str(logo_file)
    finally:
        real_store.DEFAULT_WORK_DIR = previous_work_dir