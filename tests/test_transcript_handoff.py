"""A1956: transcribe_caption -> speech tools transcript handoff.

End-to-end through the real ``cutdesk_mcp.tools.TOOLS`` handlers and the real
project store: a real short wav (stdlib ``wave``) is imported, a clip is
added, ``transcribe_caption`` is run (stubbing only
``captions.whisper.transcribe``) and its submitted async GPU job function is
run to completion, then the speech tools read the file the write path
produced.
"""

from __future__ import annotations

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
from project import store as store_module

WORDS = [
    {"text": "um", "start": 0.0, "end": 0.3},
    {"text": "hello", "start": 0.4, "end": 0.9},
    {"text": "uh", "start": 1.0, "end": 1.3},
    {"text": "world", "start": 1.4, "end": 1.9},
    {"text": "like", "start": 2.0, "end": 2.3},
    {"text": "this", "start": 2.4, "end": 2.9},
]
SECOND_WORDS = [
    {"text": "um", "start": 0.0, "end": 0.3},
    {"text": "again", "start": 0.4, "end": 0.9},
    {"text": "like", "start": 1.0, "end": 1.3},
]


def _handler(name):
    return tools_module.TOOLS[name][1]


def _write_wav(path, seconds=3.0, rate=8000):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"".join(struct.pack("<h", 0) for _ in range(int(seconds * rate))))


@pytest.fixture()
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    engine_config.reload()
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(tmp_path))
    yield tmp_path
    engine_config.reload()


@pytest.fixture()
def project(tmp_path, work_dir, monkeypatch):
    _write_wav(tmp_path / "voice.wav")
    _handler("create_project")({"name": "demo", "preset": "shorts"})
    imported = _handler("import_asset")({"path": str(tmp_path / "voice.wav")})
    asset_id = imported["result"]["asset_id"]
    _handler("add_clip")({"project_id": "demo", "track": "video", "asset_id": asset_id,
                          "in": 0.0, "out": 3.0, "at": 0.0})
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(tmp_path))
    return {"name": "demo", "asset_id": asset_id, "work_dir": tmp_path}


def _transcribe(project, words=None, asset_id=None):
    from captions import whisper as whisper_module

    if words is None:
        words = WORDS
    captured = {}

    def _fake_submit(fn, *args, **kwargs):
        captured["fn"] = fn
        return "job-handoff-001"

    with mock.patch.object(whisper_module, "transcribe", return_value=list(words)), \
         mock.patch("jobqueue.jobs.submit", side_effect=_fake_submit):
        args = {"project_id": project["name"]}
        if asset_id is not None:
            args["asset_id"] = asset_id
        result = _handler("transcribe_caption")(args)
        assert result["result"]["status"] == "queued"
        assert callable(captured["fn"])
        captured["fn"]()
    return result


def _stored(project):
    path = store_module._project_dir(project["name"], None) / "transcript.json"
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_find_fillers_reads_the_written_transcript(project):
    _transcribe(project)
    path, stored = _stored(project)
    assert path.is_file()
    assert stored["words"][0]["id"] == "w-0001"
    assert [word["text"] for word in stored["words"]] == [w["text"] for w in WORDS]
    assert stored["clips"] and stored["sentences"]
    found = _handler("find_fillers")({"project_id": "demo"})
    assert "no transcript.json for project" not in json.dumps(found)
    assert {"um", "uh", "like"} <= {match["text"] for match in found["result"]["matches"]}
    expected = [word["id"] for word in stored["words"] if word["text"] in {"um", "uh", "like"}]
    assert found["result"]["filler_ids"] == expected


def test_speech_tools_read_the_same_transcript(project):
    _transcribe(project)
    _, stored = _stored(project)
    word_count = len(stored["words"])
    removed = _handler("remove_fillers")({"project_id": "demo", "dry_run": True})
    assert removed["result"]["dry_run"] is True
    kept = [word for word in stored["words"] if word["text"] not in {"um", "uh", "like"}]
    assert removed["result"]["kept_text"] == " ".join(word["text"] for word in kept)
    assert len(_stored(project)[1]["words"]) == word_count
    edited = _handler("edit_by_transcript")(
        {"project_id": "demo", "delete": ["w-0001"], "dry_run": True})
    assert edited["result"]["dry_run"] is True
    assert edited["result"]["kept_text"].startswith("hello")
    assert len(_stored(project)[1]["words"]) == word_count


def test_project_without_voice_clip_keeps_clear_error(work_dir):
    _handler("create_project")({"name": "empty", "preset": "shorts"})
    with pytest.raises(ValueError, match="no transcript\\.json for project 'empty'"):
        _handler("find_fillers")({"project_id": "empty"})


def test_second_transcribe_overwrites_cleanly(project):
    _transcribe(project)
    _transcribe(project, words=SECOND_WORDS)
    project_dir = store_module._project_dir(project["name"], None)
    assert sorted(p for p in project_dir.rglob("transcript.json")) == [project_dir / "transcript.json"]
    _, stored = _stored(project)
    assert [word["text"] for word in stored["words"]] == [w["text"] for w in SECOND_WORDS]
    found = _handler("find_fillers")({"project_id": "demo"})
    assert {match["text"] for match in found["result"]["matches"]} == {"um", "like"}


def test_explicit_asset_id_still_works(project):
    result = _transcribe(project, asset_id=project["asset_id"])
    assert result["result"]["asset_id"] == project["asset_id"]
    _, stored = _stored(project)
    assert stored["asset_ref"] == project["asset_id"]
    assert len(stored["words"]) == len(WORDS)


def test_map_words_to_timeline_carries_src_clip_id():
    from cutdesk_mcp.tools_media import _map_words_to_timeline

    clips = [
        {"clip_id": "c1", "asset_ref": "a1", "src_in": 0.0, "src_out": 5.0, "tl_in": 0.0},
        {"clip_id": "c2", "asset_ref": "a2", "src_in": 0.0, "src_out": 5.0, "tl_in": 5.0},
    ]
    words_by_ref = {
        "a1": [{"text": "one", "start": 0.0, "end": 0.4}],
        "a2": [{"text": "two", "start": 0.0, "end": 5.4}],
    }
    mapped = _map_words_to_timeline(clips, words_by_ref)
    by_text = {word["text"]: word for word in mapped}
    assert by_text["one"]["src_clip_id"] == "c1"
    assert by_text["two"]["src_clip_id"] == "c2"
    assert by_text["two"]["start"] == 5.0
    assert by_text["two"]["end"] == 10.0  # clipped at the clip_end on the timeline
