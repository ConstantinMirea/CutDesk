"""A1965: add_clip creates new tracks with a kind derived from the asset.

End-to-end through the real ``cutdesk_mcp.tools.TOOLS`` handlers (plus
``captions.transcript.edit_by_transcript`` and ``TimelineProject`` for the
transcript check), tmp_path only. The only stub is ``engine.probe.probe_asset``
at import time -- the same seam ``tests/test_assets.py`` uses -- so imports
stay hermetic without ffmpeg/ffprobe and without touching live project data.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import wave
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cutdesk_mcp.tools as tools_module
from engine import config as engine_config
from engine import probe as probe_module
from project import store as store_module


def _handler(name):
    return tools_module.TOOLS[name][1]


def _write_wav(path, seconds=3.0, rate=8000):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"".join(struct.pack("<h", 0) for _ in range(int(seconds * rate))))


def _probe_for(path):
    """Hermetic probe: filename decides video / image / audio shape."""
    data = Path(path).read_bytes()
    name = Path(path).name.lower()
    base = {"duration": 3.0, "fps": 30.0, "sha256": hashlib.sha256(data).hexdigest()}
    if name.endswith(".mp4"):
        base.update({"width": 1920, "height": 1080, "video_codec": "h264",
                     "audio_codec": "aac", "audio_channels": 2})
    elif name.endswith(".png"):
        base.update({"width": 1920, "height": 1080, "video_codec": "",
                     "audio_codec": None, "audio_channels": None})
    else:  # .wav
        base.update({"width": 0, "height": 0, "video_codec": "",
                     "audio_codec": "pcm_s16le", "audio_channels": 1})
    return base


@pytest.fixture()
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    engine_config.reload()
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(probe_module, "probe_asset", _probe_for)
    yield tmp_path
    engine_config.reload()


def _create_project(name="demo"):
    _handler("create_project")({"name": name, "preset": "shorts"})


def _import(work_dir, filename):
    path = work_dir / filename
    if filename.endswith(".wav"):
        _write_wav(path)
    else:
        path.write_bytes(b"fake " + filename.encode())
    return _handler("import_asset")({"path": str(path)})["result"]["asset_id"]


def _add_clip(project_id, track, asset_id, at=0.0):
    return _handler("add_clip")({"project_id": project_id, "track": track,
                                 "asset_id": asset_id, "in": 0.0, "out": 3.0, "at": at})


def _track(project_id, track_id):
    timeline = _handler("get_timeline")({"project_id": project_id})["result"]
    return next(track for track in timeline["edl"]["tracks"] if track["id"] == track_id)


def test_add_clip_new_v1_video_asset_kind_video(work_dir):
    _create_project()
    asset_id = _import(work_dir, "clip.mp4")
    _add_clip("demo", "V1", asset_id)
    track = _track("demo", "V1")
    assert track["id"] == "V1"
    assert track["kind"] == "video"


def test_add_clip_new_v1_image_asset_kind_video(work_dir):
    _create_project()
    asset_id = _import(work_dir, "poster.png")
    _add_clip("demo", "V1", asset_id)
    track = _track("demo", "V1")
    assert track["id"] == "V1"
    assert track["kind"] == "video"


def test_add_clip_new_a1_audio_asset_kind_audio(work_dir):
    _create_project()
    asset_id = _import(work_dir, "voice.wav")
    _add_clip("demo", "A1", asset_id)
    track = _track("demo", "A1")
    assert track["id"] == "A1"
    assert track["kind"] == "audio"


def test_add_clip_keeps_existing_track_kind(work_dir):
    _create_project()
    video_id = _import(work_dir, "clip.mp4")
    audio_id = _import(work_dir, "voice.wav")
    _add_clip("demo", "V1", video_id, at=0.0)
    _add_clip("demo", "V1", audio_id, at=3.0)
    _add_clip("demo", "V1", audio_id, at=6.0)
    track = _track("demo", "V1")
    assert track["id"] == "V1"
    assert track["kind"] == "video"
    assert len(track["clips"]) == 3


def test_edit_by_transcript_after_add_clip_on_v1(work_dir):
    from captions import transcript as transcript_module
    from timeline.edits import TimelineProject

    _create_project()
    asset_id = _import(work_dir, "clip.mp4")
    _add_clip("demo", "V1", asset_id)
    project = store_module.open_project("demo")
    assert next(track for track in project["tracks"] if track["track_id"] == "V1")["kind"] == "video"
    transcript = transcript_module.build_transcript(
        asset_id, asset_id,
        [{"text": "um", "start": 0.0, "end": 0.3}, {"text": "hello", "start": 0.4, "end": 0.9}],
        [{"clip_id": "clip-1", "src_in": 0.0, "src_out": 3.0, "asset_version": asset_id}])
    ops = transcript_module.edit_by_transcript(project, transcript, delete=["w-0001"])
    assert ops
    # The clip was created through add_clip onto V1 and is editable from
    # the reopened TimelineProject as well.
    assert TimelineProject.from_project(store_module.open_project("demo")).get_timeline()["edl"]["tracks"]


def test_transcribe_caption_accepts_audio_kind_track(work_dir, monkeypatch):
    _create_project()
    asset_id = _import(work_dir, "voice.wav")
    _add_clip("demo", "A1", asset_id)
    assert _track("demo", "A1")["kind"] == "audio"

    captured = {}

    def _fake_submit(fn, *args, **kwargs):
        captured["fn"] = fn
        return "job-a1965-001"

    from captions import whisper as whisper_module

    with mock.patch.object(whisper_module, "transcribe",
                           return_value=[{"text": "hello", "start": 0.0, "end": 0.5}]), \
         mock.patch("jobqueue.jobs.submit", side_effect=_fake_submit):
        result = _handler("transcribe_caption")({"project_id": "demo"})
        assert result["result"]["status"] == "queued"
        assert result["result"]["job_id"] == "job-a1965-001"
        captured["fn"]()
    stored = json.loads((store_module._project_dir("demo", None) / "transcript.json").read_text(encoding="utf-8"))
    assert stored["clips"]
