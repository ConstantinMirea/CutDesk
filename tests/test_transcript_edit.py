"""A1758: hermetic tests for edit_by_transcript, fillers and speech tools.

Uses tmp_path only; imports the real functions from captions.transcript and
cutdesk_mcp.tools_speech. No network, ffmpeg or GPU.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from captions import transcript as transcript_module
from captions.transcript import (
    FILLER_WORDS,
    TranscriptStaleError,
    build_transcript,
    edit_by_transcript,
    find_fillers,
    load_transcript,
    map_word_to_timeline,
    remove_fillers,
    save_transcript,
)
import cutdesk_mcp.tools_speech as tools_speech
from cutdesk_mcp.tools import _ToolRegistry


def _project(clips, extra=None):
    project = {
        "name": "demo",
        "preset": "shorts",
        "version": 1,
        "created_at": "2026-12-21T00:00:00+00:00",
        "tracks": [{"track_id": "v1", "kind": "video", "clips": clips}],
        "overlays": [],
        "asset_refs": ["asset-1"],
        "schema_version": 1,
        "render_settings": {},
    }
    if extra:
        project.update(extra)
    return project


def _clip(clip_id, asset_ref, src_in, src_out, tl_in, tl_out):
    return {"clip_id": clip_id, "asset_ref": asset_ref, "src_in": src_in,
            "src_out": src_out, "tl_in": tl_in, "tl_out": tl_out}


def _snapshot(clips, asset_version="v1"):
    return [{"clip_id": clip["clip_id"], "src_in": clip["src_in"],
             "src_out": clip["src_out"], "asset_version": asset_version}
            for clip in clips]


def test_word_time_subtracts_clip_src_in():
    clip = _clip("c1", "asset-1", 5.0, 15.0, 2.0, 12.0)
    project = _project([clip])
    transcript = build_transcript(
        "asset-1", "v1",
        [{"text": "hello", "start": 6.0, "end": 6.4}],
        _snapshot([clip]))
    mapped = map_word_to_timeline(transcript, "w-0001", project)
    assert mapped["start"] == pytest.approx(3.0)
    assert mapped["end"] == pytest.approx(3.4)


def test_word_outside_every_video_clip_raises():
    clip = _clip("c1", "asset-1", 5.0, 15.0, 2.0, 12.0)
    project = _project([clip])
    transcript = build_transcript(
        "asset-1", "v1",
        [{"text": "hello", "start": 20.0, "end": 20.4}],
        _snapshot([clip]))
    with pytest.raises(ValueError) as excinfo:
        map_word_to_timeline(transcript, "w-0001", project)
    assert "w-0001" in str(excinfo.value)
    assert "outside every video clip" in str(excinfo.value)


def test_edit_by_transcript_ripple_delete_pads_and_crossfades():
    clip = _clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)
    project = _project([clip])
    transcript = build_transcript(
        "asset-1", "v1",
        [{"text": "um", "start": 0.5, "end": 0.9},
         {"text": "hello", "start": 1.5, "end": 1.9}],
        _snapshot([clip]))
    result = edit_by_transcript(project, transcript, ["w-0001"], dry_run=True)
    assert result["dry_run"] is True
    assert len(result["ops"]) == 1
    op = result["ops"][0]
    assert op["op"] == "ripple_delete"
    assert op["track"] == "video"
    assert op["clip_id"] == "c1"
    assert op["start"] == pytest.approx(0.46)
    assert op["end"] == pytest.approx(0.94)
    assert op["padding"] == 0.04
    assert op["crossfade"] == 0.01
    assert result["kept_text"] == "hello"
    assert project == _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])

    applied = edit_by_transcript(project, transcript, ["w-0001"])
    assert applied["ops"] == result["ops"]
    clips = applied["project"]["tracks"][0]["clips"]
    assert len(clips) == 2
    assert clips[0]["clip_id"] == "c1"
    assert clips[0]["tl_out"] == pytest.approx(0.46)
    assert clips[1]["clip_id"] == "c1-r1"
    for clip_after in clips:
        assert clip_after["tl_out"] - clip_after["tl_in"] == pytest.approx(
            clip_after["src_out"] - clip_after["src_in"])
    assert clips[-1]["tl_out"] == pytest.approx(9.0)


def test_sentence_id_and_text_span_delete():
    clips = [_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)]
    words = [
        {"text": "you", "start": 0.0, "end": 0.2},
        {"text": "know", "start": 0.2, "end": 0.4},
        {"text": "hello.", "start": 0.4, "end": 0.6},
        {"text": "world", "start": 1.5, "end": 1.7},
    ]
    project = _project(clips)
    transcript = build_transcript("asset-1", "v1", words, _snapshot(clips))
    assert transcript["sentences"][0]["id"] == "s-001"
    assert transcript["sentences"][0]["word_ids"] == ["w-0001", "w-0002", "w-0003"]
    by_sentence = edit_by_transcript(project, transcript, ["s-001"])
    assert by_sentence["kept_text"] == "world"
    assert by_sentence["removed_text"] == "you know hello."
    by_span = edit_by_transcript(project, transcript, ["you know"])
    assert by_span["kept_text"] == "hello. world"
    assert by_span["removed_text"] == "you know"


def test_span_crossing_clip_boundaries():
    c1 = _clip("c1", "asset-1", 0.0, 5.0, 0.0, 5.0)
    c2 = _clip("c2", "asset-1", 10.0, 15.0, 5.0, 10.0)
    project = _project([c1, c2])
    transcript = build_transcript(
        "asset-1", "v1",
        [{"text": "first", "start": 4.8, "end": 4.95},
         {"text": "second", "start": 10.05, "end": 10.2},
         {"text": "kept", "start": 12.0, "end": 12.2}],
        _snapshot([c1, c2]))
    result = edit_by_transcript(project, transcript, ["first second"])
    assert len(result["ops"]) == 2
    by_clip = {op["clip_id"]: op for op in result["ops"]}
    assert by_clip["c1"]["end"] <= 5.0
    assert by_clip["c2"]["start"] >= 5.0


def test_stale_transcript_asked_to_retranscribe():
    clip = _clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)
    words = [{"text": "hello", "start": 1.0, "end": 1.2}]
    transcript = build_transcript("asset-1", "v1", words, _snapshot([clip]))
    stale_project = _project([_clip("c1", "asset-1", 0.5, 10.0, 0.0, 10.0)])
    with pytest.raises(TranscriptStaleError) as excinfo:
        edit_by_transcript(stale_project, transcript, ["w-0001"])
    assert "re-transcribe" in str(excinfo.value)

    hashed_project = _project(
        [_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)],
        extra={"asset_versions": {"asset-1": "deadbeef"}})
    with pytest.raises(TranscriptStaleError) as excinfo2:
        edit_by_transcript(hashed_project, transcript, ["w-0001"])
    assert "re-transcribe" in str(excinfo2.value)


def test_delete_all_words():
    clip = _clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)
    project = _project([clip])
    transcript = build_transcript(
        "asset-1", "v1",
        [{"text": "um", "start": 0.5, "end": 0.9},
         {"text": "hello", "start": 1.5, "end": 1.9}],
        _snapshot([clip]))
    result = edit_by_transcript(project, transcript, ["w-0001", "w-0002"])
    assert result["kept_text"] == ""
    assert result["project"]["tracks"][0]["clips"] == []
    assert result["captions"]["words"] == []


def test_find_fillers_and_remove_fillers():
    clip = _clip("c1", "asset-1", 0.0, 20.0, 0.0, 20.0)
    words = [
        {"text": "um", "start": 0.0, "end": 0.2},
        {"text": "uh", "start": 0.2, "end": 0.4},
        {"text": "like", "start": 0.4, "end": 0.6},
        {"text": "you", "start": 0.6, "end": 0.8},
        {"text": "know", "start": 0.8, "end": 1.0},
        {"text": "sort", "start": 1.0, "end": 1.2},
        {"text": "of", "start": 1.2, "end": 1.4},
        {"text": "like", "start": 1.4, "end": 1.6, "probability": 0.2},
    ]
    transcript = build_transcript("asset-1", "v1", words, _snapshot([clip]))
    found = find_fillers(transcript)
    assert found["filler_ids"] == ["w-0001", "w-0002", "w-0003", "w-0004", "w-0005",
                                   "w-0006", "w-0007"]
    assert "w-0008" not in found["filler_ids"]
    only_uh = find_fillers(transcript, fillers=["uh"])
    assert only_uh["filler_ids"] == ["w-0002"]
    removed = remove_fillers(transcript)
    assert removed["delete"] == found["filler_ids"]
    assert removed["filler_ids"] == found["filler_ids"]


def test_captions_regenerate_after_edit():
    clip = _clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)
    project = _project([clip])
    transcript = build_transcript(
        "asset-1", "v1",
        [{"text": "um", "start": 0.5, "end": 0.9},
         {"text": "hello", "start": 1.5, "end": 1.9}],
        _snapshot([clip]))
    result = edit_by_transcript(project, transcript, ["w-0001"])
    assert result["captions"]["words"] == [
        {"text": "hello", "start": pytest.approx(1.02), "end": pytest.approx(1.42)}]
    before = map_word_to_timeline(transcript, "w-0002", project)
    after = result["captions"]["words"][0]
    assert before["start"] - after["start"] == pytest.approx(0.48)


def test_transcript_save_load_round_trip(tmp_path):
    clip = _clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)
    transcript = build_transcript(
        "asset-1", "v1",
        [{"text": "hello", "start": 1.0, "end": 1.2}],
        _snapshot([clip]))
    path = tmp_path / "transcript.json"
    save_transcript(transcript, path)
    assert json.loads(path.read_text(encoding="utf-8")) == transcript
    assert load_transcript(path) == transcript


def test_unknown_delete_item_names_accepted_forms():
    clip = _clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)
    transcript = build_transcript(
        "asset-1", "v1",
        [{"text": "hello", "start": 1.0, "end": 1.2}],
        _snapshot([clip]))
    with pytest.raises(ValueError) as excinfo:
        edit_by_transcript(_project([clip]), transcript, ["w-9999"])
    assert "w-9999" in str(excinfo.value)
    with pytest.raises(ValueError) as excinfo2:
        edit_by_transcript(_project([clip]), transcript, ["no such span"])
    assert "no such span" in str(excinfo2.value)
    assert "w-<digits>" in str(excinfo2.value)
    assert "s-<digits>" in str(excinfo2.value)
    assert "text span" in str(excinfo2.value)


def _seed_store(tmp_path, monkeypatch, project, transcript):
    from project import store

    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    store.create_project(project["name"], project["preset"], work_dir=str(tmp_path))
    seeded = store.open_project(project["name"], work_dir=str(tmp_path))
    seeded["tracks"] = copy.deepcopy(project["tracks"])
    seeded["asset_refs"] = list(project.get("asset_refs", []))
    if "asset_versions" in project:
        seeded["asset_versions"] = copy.deepcopy(project["asset_versions"])
    store.save_project(seeded, work_dir=str(tmp_path))
    transcript_path = store._project_dir(project["name"], work_dir=str(tmp_path)) / "transcript.json"
    save_transcript(transcript, transcript_path)
    return store


def test_tools_speech_tools_registered():
    registry = _ToolRegistry()
    tools_speech.register(registry)
    for name in ("edit_by_transcript", "find_fillers", "remove_fillers"):
        assert name in registry.tools
        schema, _handler = registry.tools[name]
        assert schema["description"]
    edit_schema = registry.tools["edit_by_transcript"][0]
    assert edit_schema["required"] == ["project_id", "delete"]
    assert "dry_run" in edit_schema["properties"]
    assert "dry_run" in registry.tools["remove_fillers"][0]["properties"]
    assert "dry_run" not in registry.tools["find_fillers"][0]["properties"]


def test_tools_speech_handlers(tmp_path, monkeypatch):
    from project import store as real_store

    clip = _clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)
    project = _project([clip])
    transcript = build_transcript(
        "asset-1", "v1",
        [{"text": "um", "start": 0.5, "end": 0.9},
         {"text": "hello", "start": 1.5, "end": 1.9}],
        _snapshot([clip]))
    store = _seed_store(tmp_path, monkeypatch, project, transcript)

    dry = tools_speech._edit_by_transcript(
        {"project_id": "demo", "delete": ["w-0001"], "dry_run": True})
    assert dry["result"]["dry_run"] is True
    assert dry["result"]["kept_text"] == "hello"
    assert store.open_project("demo", work_dir=str(tmp_path))["version"] == 2

    outcome = tools_speech._edit_by_transcript(
        {"project_id": "demo", "delete": ["w-0001"]})
    assert outcome["result"]["kept_text"] == "hello"
    assert outcome["result"]["version"] == 3
    assert "note" in outcome
    reopened = store.open_project("demo", work_dir=str(tmp_path))
    assert reopened["tracks"][0]["clips"][-1]["tl_out"] == pytest.approx(9.0)

    found = tools_speech._find_fillers({"project_id": "demo"})
    assert found["result"]["filler_ids"] == ["w-0001"]


def test_tools_speech_remove_fillers_dry_run(tmp_path, monkeypatch):
    from project import store as real_store

    clip = _clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)
    project = _project([clip])
    transcript = build_transcript(
        "asset-1", "v1",
        [{"text": "um", "start": 0.5, "end": 0.9},
         {"text": "hello", "start": 1.5, "end": 1.9}],
        _snapshot([clip]))
    store = _seed_store(tmp_path, monkeypatch, project, transcript)
    dry = tools_speech._remove_fillers(
        {"project_id": "demo", "dry_run": True})
    assert dry["result"]["dry_run"] is True
    assert store.open_project("demo", work_dir=str(tmp_path))["version"] == 2
