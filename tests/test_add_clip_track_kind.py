"""A1965: add_clip must create new tracks with a kind derived from the asset.

Video/image assets -> "video", audio-only assets -> "audio", unknown or
legacy path asset ids -> "video"; the track id stays exactly as given and
existing tracks are never modified. Tests call the real product code through
``cutdesk_mcp.tools.TOOLS`` with a tmp_path work dir only; import_asset is
exercised with a fake ``engine.probe.probe_asset`` (the real registration
path, no ffmpeg), never by monkeypatching ``tools_timeline._add_clip`` or
``_asset_kind``.
"""

from __future__ import annotations

import hashlib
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
from project import assets as assets_module


def _handler(name):
    return tools_module.TOOLS[name][1]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _probe_for(path):
    data = Path(path).read_bytes()
    name = Path(path).name
    base = {"duration": 3.0, "fps": 30.0, "sha256": _sha(data)}
    if name.endswith(".wav"):
        return {**base, "width": 0, "height": 0, "video_codec": "",
                "audio_codec": "pcm_s16le", "audio_channels": 1}
    if name.endswith(".png"):
        return {**base, "width": 1080, "height": 1920, "video_codec": "",
                "audio_codec": None, "audio_channels": None}
    return {**base, "width": 1080, "height": 1920, "video_codec": "h264",
            "audio_codec": "aac", "audio_channels": 2}


@pytest.fixture()
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    engine_config.reload()
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(probe_module, "probe_asset", _probe_for)
    monkeypatch.setattr(assets_module.config, "media_roots", lambda: [str(tmp_path)])
    yield tmp_path
    engine_config.reload()


@pytest.fixture()
def media(tmp_path):
    def make(name, data):
        path = tmp_path / name
        path.write_bytes(data)
        return path
    return make


def _write_wav(path, seconds=3.0, rate=8000):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"".join(struct.pack("<h", 0) for _ in range(int(seconds * rate))))


def _create(name="demo"):
    _handler("create_project")({"name": name, "preset": "shorts"})
    return name


def _import(path):
    return _handler("import_asset")({"path": str(path)})["result"]["asset_id"]


def _add(project_id, track, asset_id, at=0.0, src_out=3.0):
    return _handler("add_clip")({"project_id": project_id, "track": track,
                                 "asset_id": asset_id, "in": 0.0, "out": src_out, "at": at})


def _tracks(project_id):
    return _handler("get_timeline")({"project_id": project_id})["result"]["edl"]["tracks"]


def _find(tracks, track_id):
    return next(track for track in tracks if track["id"] == track_id)


def test_add_clip_new_v1_video_asset_kind_video(work_dir, media):
    project_id = _create()
    asset_id = _import(media("clip.mp4", b"video-bytes"))
    _add(project_id, "V1", asset_id)
    track = _find(_tracks(project_id), "V1")
    assert track["kind"] == "video"
    assert len(track["clips"]) == 1


def test_add_clip_new_v1_image_asset_kind_video(work_dir, media):
    project_id = _create()
    asset_id = _import(media("still.png", b"png-bytes"))
    _add(project_id, "V1", asset_id)
    track = _find(_tracks(project_id), "V1")
    assert track["kind"] == "video"
    assert len(track["clips"]) == 1


def test_add_clip_new_a1_audio_asset_kind_audio(work_dir, media):
    project_id = _create()
    wav_path = media("voice.wav", b"")
    _write_wav(wav_path)
    asset_id = _import(wav_path)
    _add(project_id, "A1", asset_id)
    track = _find(_tracks(project_id), "A1")
    assert track["kind"] == "audio"
    assert len(track["clips"]) == 1


def test_add_clip_keeps_existing_track_kind(work_dir, media):
    project_id = _create()
    video_id = _import(media("clip.mp4", b"video-bytes"))
    wav_path = media("voice.wav", b"")
    _write_wav(wav_path)
    audio_id = _import(wav_path)
    _add(project_id, "V1", video_id, at=0.0)
    _add(project_id, "V1", video_id, at=3.0)
    _add(project_id, "V1", audio_id, at=6.0)
    track = _find(_tracks(project_id), "V1")
    assert track["kind"] == "video"
    assert len(track["clips"]) == 3


def test_add_clip_legacy_path_asset_id_kind_video(work_dir):
    project_id = _create()
    _add(project_id, "V1", "media/one.mp4")
    assert _find(_tracks(project_id), "V1")["kind"] == "video"


def test_edit_by_transcript_after_add_clip_on_v1(work_dir, media):
    from captions import transcript as transcript_module
    from timeline.edits import TimelineProject

    project_id = _create()
    video_id = _import(media("clip.mp4", b"video-bytes"))
    _add(project_id, "V1", video_id)
    project = store_module.open_project(project_id)
    assert project["tracks"][0]["kind"] == "video"
    transcript = transcript_module.build_transcript(
        video_id, None,
        [{"text": "hello", "start": 0.1, "end": 0.6},
         {"text": "world", "start": 0.7, "end": 1.2}],
        [{"clip_id": project["tracks"][0]["clips"][0]["clip_id"],
          "src_in": 0.0, "src_out": 3.0, "asset_version": None}])
    result = transcript_module.edit_by_transcript(
        project, transcript, ["w-0001"], dry_run=True)
    assert result["ops"]
    assert result["ops"][0]["op"] == "ripple_delete"
    TimelineProject.from_project(project)


def test_add_clip_track_named_video_with_audio_asset_keeps_video_kind(work_dir, media):
    project_id = _create()
    wav_path = media("voice.wav", b"")
    _write_wav(wav_path)
    asset_id = _import(wav_path)
    _add(project_id, "video", asset_id)
    track = _find(_tracks(project_id), "video")
    assert track["kind"] == "video"
    assert len(track["clips"]) == 1


def test_transcribe_caption_accepts_audio_kind_track(work_dir, media):
    from captions import whisper as whisper_module

    project_id = _create()
    wav_path = media("voice.wav", b"")
    _write_wav(wav_path)
    asset_id = _import(wav_path)
    _add(project_id, "A1", asset_id)
    assert _find(_tracks(project_id), "A1")["kind"] == "audio"
    captured = {}

    def fake_submit(fn, *args, **kwargs):
        captured["fn"] = fn
        return "job-a1965-001"

    with mock.patch.object(whisper_module, "transcribe",
                           return_value=[{"text": "hello", "start": 0.0, "end": 0.5}]), \
         mock.patch("jobqueue.jobs.submit", side_effect=fake_submit):
        result = _handler("transcribe_caption")({"project_id": project_id})
    assert result["result"]["status"] == "queued"
    captured["fn"]()
    stored_path = store_module._project_dir(project_id, None) / "transcript.json"
    assert stored_path.is_file()
    import json as _json
    assert _json.loads(stored_path.read_text(encoding="utf-8"))["clips"]
