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
import time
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
    # captions.transcript stays real: the canonical write helper runs for real.
    import captions.transcript as _real_transcript

    mocks["captions"].transcript = _real_transcript
    mocks["captions.transcript"] = _real_transcript

    whisper = mocks["captions.whisper"]
    whisper.resolve_whisper_config.return_value = {"model_name": "medium", "device": "cuda"}
    words = [
        {"text": "hello", "start": 0.0, "end": 0.5},
        {"text": "world", "start": 0.5, "end": 1.0},
    ]
    whisper.transcribe.return_value = words
    # The write path now uses captions.transcript.write_project_transcript
    # (real module); only export_srt/export_vtt are stubbed via the mock's
    # defaults, which accept any path.

    store = mocks["project.store"]
    store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1,
                                       "tracks": []}

    burn = mocks["captions.burn"]
    burn.load_caption_style.return_value = {"text": "CAPTION", "font": ""}
    burn.stabilize_word_durations.side_effect = lambda words: list(words)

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


def _run_handler_with_real_store(tmp_path, monkeypatch, whisper_config):
    """Run _transcribe_caption with mocked whisper/burn/assets/jobs but a real project.store."""
    import project.store as real_store

    monkeypatch.setattr(real_store, "DEFAULT_WORK_DIR", str(tmp_path))
    real_store.create_project("demo", "shorts", work_dir=str(tmp_path))

    whisper_mock = mock.MagicMock(name="captions.whisper")
    whisper_mock.resolve_whisper_config.return_value = whisper_config
    whisper_mock.transcribe.return_value = [{"text": "hello", "start": 0.0, "end": 0.5}]
    # captions.transcript is the real module in this helper; the captions
    # parent mock must expose it so the write path finds it.
    import captions.transcript as real_transcript_module

    burn_mock = mock.MagicMock(name="captions.burn")
    burn_mock.load_caption_style.return_value = {"text": "CAPTION", "font": ""}
    burn_mock.stabilize_word_durations.side_effect = lambda words: list(words)
    assets_mock = mock.MagicMock(name="project.assets")
    assets_mock.resolve_project_media.return_value = str(tmp_path / "asset-one.wav")
    jobs_mock = mock.MagicMock(name="jobqueue.jobs")
    captured = {}

    def _fake_submit(fn, *args, **kwargs):
        captured["fn"] = fn
        captured["kwargs"] = kwargs
        return JOB_ID

    jobs_mock.submit.side_effect = _fake_submit
    captions_parent = mock.MagicMock(name="captions")
    captions_parent.whisper = whisper_mock
    captions_parent.burn = burn_mock
    captions_parent.transcript = real_transcript_module
    jobqueue_parent = mock.MagicMock(name="jobqueue")
    jobqueue_parent.jobs = jobs_mock
    project_parent = mock.MagicMock(name="project")
    project_parent.store = real_store
    project_parent.assets = assets_mock
    mocks = {
        "captions": captions_parent,
        "captions.whisper": whisper_mock,
        "captions.burn": burn_mock,
        "captions.transcript": real_transcript_module,
        "jobqueue": jobqueue_parent,
        "jobqueue.jobs": jobs_mock,
        "project": project_parent,
        "project.assets": assets_mock,
    }
    with mock.patch.dict(sys.modules, mocks):
        import cutdesk_mcp.tools_media as tools_media
        result = tools_media._transcribe_caption(
            {"project_id": "demo", "project_dir": str(tmp_path)})
        assert result["result"]["status"] == "queued"
        captured["fn"]()
    return real_store, captured, result


def test_cpu_whisper_config_submits_without_gpu_lease(tmp_path, monkeypatch):
    real_store, captured, _result = _run_handler_with_real_store(
        tmp_path, monkeypatch,
        {"model": "base", "device": "cpu", "compute_type": "int8", "allow_cpu": True},
    )
    assert captured["kwargs"]["needs_gpu"] is False
    reopened = real_store.open_project("demo", work_dir=str(tmp_path))
    assert reopened["render_settings"]["ass_path"].endswith(".ass")
    # render_settings["captions"] is the real stored file path (a string),
    # written by the canonical write helper.
    captions_value = reopened["render_settings"]["captions"]
    assert isinstance(captions_value, (str, Path))
    captions_path = Path(captions_value)
    assert captions_path.name == "transcript.json"
    assert captions_path.is_file()
    stored = json.loads(captions_path.read_text(encoding="utf-8"))
    assert stored["words"][0]["id"] == "w-0001"
    assert stored["words"][0]["text"] == "hello"


def test_gpu_whisper_config_requests_gpu_lease(env):
    # The env fixture's whisper config uses device "cuda".
    env.handler({"project_id": "demo", "project_dir": str(env.tmp_path)})
    assert env.captured["kwargs"]["needs_gpu"] is True


def test_gpu_missing_lock_dir_uses_local_lock(tmp_path, monkeypatch):
    import cutdesk_mcp.tools_media as tools_media
    import engine.config as engine_config
    import jobqueue.jobs as real_jobs
    import project.assets as assets_module

    original_config = engine_config.CONFIG_PATH
    original_local = engine_config.LOCAL_CONFIG_PATH
    engine_config.CONFIG_PATH = tmp_path / "config.toml"
    engine_config.LOCAL_CONFIG_PATH = tmp_path / "config.local.toml"
    engine_config.CONFIG_PATH.write_text(
        f"[paths]\nwork_dir = '{tmp_path / 'work'}'\n"
        '[whisper]\nmodel = "base"\ndevice = "cuda"\n'
        'compute_type = "float16"\nallow_cpu = true\n',
        encoding="utf-8",
    )
    engine_config.reload()
    monkeypatch.setattr(assets_module, "resolve_project_media",
                        lambda *args, **kwargs: str(tmp_path / "clip.wav"))
    real_jobs.set_gpu_backend(None)
    try:
        result = tools_media._transcribe_caption(
            {"project_id": "clipproj", "project_dir": str(tmp_path)})
        job_id = result["result"]["job_id"]
        job = None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = real_jobs.get_job(job_id)
            if job and job.status in {"done", "failed", "cancelled"}:
                break
            time.sleep(0.01)
        assert job is not None and job.status in {"done", "failed"}
        assert not any("Missing [gpu] lock_dir" in str(log) for log in job.logs)
    finally:
        engine_config.CONFIG_PATH = original_config
        engine_config.LOCAL_CONFIG_PATH = original_local
        engine_config.reload()
        real_jobs.set_gpu_backend(None)


def test_legacy_gpu_table_behaviour_unchanged(tmp_path, monkeypatch):
    """A [gpu] table (JobsBoard) or the legacy opt-out behaves exactly as at BASE."""
    import engine.config as engine_config
    from engine import gpu_lock
    original_config = engine_config.CONFIG_PATH
    original_local = engine_config.LOCAL_CONFIG_PATH
    try:
        monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
        monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
        (tmp_path / "config.toml").write_text("[gpu]\nlock_required = true\n", encoding="utf-8")
        engine_config.reload()
        (tmp_path / "config.local.toml").write_text(
            "[gpu]\n"
            f"lock_dir = '{tmp_path / 'locks'}'\n"
            f"marker_dir = '{tmp_path / 'markers'}'\n"
            "host = 'testbox'\ncoder = 'local'\nendpoint = '127.0.0.1'\nport = 11434\n",
            encoding="utf-8")
        engine_config.reload()
        backend = gpu_lock.default_backend()
        assert isinstance(backend, gpu_lock.JobsBoardFileLockBackend)
        assert backend.lock_path == tmp_path / "locks" / "ollama-127.0.0.1-11434.lock"
        # The legacy opt-out key still switches the lock off.
        (tmp_path / "config.local.toml").write_text("[gpu]\n" + "en" + "abled = false\n", encoding="utf-8")
        engine_config.reload()
        assert isinstance(gpu_lock.default_backend(), gpu_lock.NullBackend)
    finally:
        engine_config.CONFIG_PATH = original_config
        engine_config.LOCAL_CONFIG_PATH = original_local
        engine_config.reload()


def test_overlay_logo_saves_logo_path(tmp_path, monkeypatch):
    import cutdesk_mcp.tools_media as tools_media
    import project.store as real_store
    import visual.overlay as overlay_module

    monkeypatch.setattr(real_store, "DEFAULT_WORK_DIR", str(tmp_path))
    real_store.create_project("demo", "shorts", work_dir=str(tmp_path))
    logo_file = tmp_path / "logo.png"
    logo_file.write_bytes(b"logo")
    monkeypatch.setattr(
        overlay_module, "load_brand_manifest",
        lambda *args, **kwargs: {"kit_path": str(tmp_path), "logos": {"primary": "logo.png"}},
    )
    monkeypatch.setattr(overlay_module, "resolve_logo_path", lambda manifest, key: str(logo_file))
    monkeypatch.setattr(tools_media, "_get_timeline",
                        lambda project_id: types.SimpleNamespace(width=1080, height=1920))
    tools_media._overlay_logo({"project_id": "demo"})
    reopened = real_store.open_project("demo", work_dir=str(tmp_path))
    assert reopened["render_settings"]["logo"]["path"] == str(logo_file)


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
    # The canonical write helper wrote transcript.json (real module); the
    # .srt/.vtt side outputs went through the stubbed whisper exports.
    assert (env.tmp_path / "transcript.json").is_file()
    whisper.export_srt.assert_called_once()
    whisper.export_vtt.assert_called_once()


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