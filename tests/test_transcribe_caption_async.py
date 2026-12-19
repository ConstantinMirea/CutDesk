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