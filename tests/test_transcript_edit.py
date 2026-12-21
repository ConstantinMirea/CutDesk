"""A1758: hermetic tests for edit_by_transcript and filler words.

tmp_path only: no network, no ffmpeg, no GPU, no real project data. All
assertions go through the real functions in captions.transcript and the
handlers registered by cutdesk_mcp.tools_speech.
"""

from __future__ import annotations

import copy

import pytest

import cutdesk_mcp.tools
import cutdesk_mcp.tools_speech
from captions import transcript as transcript_module
from project import model, store


def _clip(clip_id, src_in, src_out, tl_in, tl_out, asset_ref="asset-1"):
    return {
        "clip_id": clip_id,
        "asset_ref": asset_ref,
        "src_in": float(src_in),
        "src_out": float(src_out),
        "tl_in": float(tl_in),
        "tl_out": float(tl_out),
    }


def _project(clips, asset_versions=None):
    project = model.new_project("demo", "shorts")
    model.add_track(project, "v1", "video")
    for clip in clips:
        model.add_clip(project, "v1", clip)
    if asset_versions is not None:
        project["asset_versions"] = dict(asset_versions)
    return project


def _transcript(project, words, asset_version="abc123"):
    clips = [
        {"clip_id": clip["clip_id"], "src_in": clip["src_in"], "src_out": clip["src_out"],
         "asset_version": asset_version}
        for track in project["tracks"]
        if track["kind"] == "video"
        for clip in track["clips"]
    ]
    return transcript_module.build_transcript("asset-1", asset_version, words, clips)


def test_word_time_subtracts_clip_src_in():
    project = _project([_clip("c1", 5.0, 15.0, 2.0, 12.0)])
    transcript = transcript_module.build_transcript(
        "asset-1", "abc123",
        [{"text": "hello", "start": 6.0, "end": 6.4}],
        [{"clip_id": "c1", "src_in": 5.0, "src_out": 15.0, "asset_version": "abc123"}],
    )
    mapped = transcript_module.map_word_to_timeline(transcript, "w-0001", project)
    assert mapped["start"] == pytest.approx(3.0)
    assert mapped["end"] == pytest.approx(3.4)


def test_edit_by_transcript_ripple_delete_pads_and_crossfades():
    project = _project([_clip("c1", 0.0, 10.0, 0.0, 10.0)])
    words = [
        {"text": "um", "start": 0.5, "end": 0.9},
        {"text": "hello", "start": 1.5, "end": 1.9},
    ]
    transcript = _transcript(project, words)
    snapshot = copy.deepcopy(project)
    result = transcript_module.edit_by_transcript(project, transcript, ["w-0001"], dry_run=True)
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
    assert result["dry_run"] is True
    assert project == snapshot
    edited = transcript_module.edit_by_transcript(project, transcript, ["w-0001"])
    assert edited["ops"] == result["ops"]
    assert edited["dry_run"] is False
    video_track = edited["project"]["tracks"][0]
    last = video_track["clips"][-1]
    assert last["tl_out"] == pytest.approx(9.52)
    for clip in video_track["clips"]:
        assert clip["tl_out"] - clip["tl_in"] == pytest.approx(clip["src_out"] - clip["src_in"])


def test_sentence_id_and_text_span_delete():
    project = _project([_clip("c1", 0.0, 10.0, 0.0, 10.0)])
    words = [
        {"text": "You", "start": 0.0, "end": 0.3},
        {"text": "know", "start": 0.4, "end": 0.7},
        {"text": "hello", "start": 0.8, "end": 1.1},
        {"text": "world.", "start": 1.2, "end": 1.5},
        {"text": "next", "start": 1.6, "end": 1.9},
        {"text": "sentence.", "start": 2.0, "end": 2.3},
    ]
    transcript = _transcript(project, words)
    by_sentence = transcript_module.edit_by_transcript(project, transcript, ["s-001"])
    assert by_sentence["removed_text"] == "You know hello world."
    assert by_sentence["kept_text"] == "next sentence."
    by_span = transcript_module.edit_by_transcript(project, transcript, ["you know"])
    assert by_span["removed_text"] == "You know"
    assert by_span["kept_text"] == "hello world. next sentence."


def test_span_crossing_clip_boundaries():
    project = _project([
        _clip("c1", 0.0, 5.0, 0.0, 5.0),
        _clip("c2", 10.0, 15.0, 5.0, 10.0),
    ])
    words = [
        {"text": "first", "start": 4.6, "end": 4.9},
        {"text": "second", "start": 10.2, "end": 10.5},
    ]
    transcript = _transcript(project, words)
    result = transcript_module.edit_by_transcript(project, transcript, ["w-0001", "w-0002"])
    assert len(result["ops"]) == 2
    by_clip = {op["clip_id"]: op for op in result["ops"]}
    assert by_clip["c1"]["end"] <= 5.0
    assert by_clip["c2"]["start"] >= 5.0


def test_stale_transcript_asked_to_retranscribe():
    project = _project([_clip("c1", 0.0, 10.0, 0.0, 10.0)])
    transcript = _transcript(project, [{"text": "hello", "start": 1.0, "end": 1.4}])
    drifted = _project([_clip("c1", 0.5, 10.0, 0.0, 10.0)])
    with pytest.raises(transcript_module.TranscriptStaleError, match="re-transcribe"):
        transcript_module.edit_by_transcript(drifted, transcript, ["w-0001"])
    hashed = _project([_clip("c1", 0.0, 10.0, 0.0, 10.0)], asset_versions={"asset-1": "different"})
    with pytest.raises(transcript_module.TranscriptStaleError, match="re-transcribe"):
        transcript_module.edit_by_transcript(hashed, transcript, ["w-0001"])


def test_delete_all_words():
    project = _project([_clip("c1", 0.0, 10.0, 0.0, 10.0)])
    words = [
        {"text": "hello", "start": 1.0, "end": 1.4},
        {"text": "world", "start": 2.0, "end": 2.4},
    ]
    transcript = _transcript(project, words)
    result = transcript_module.edit_by_transcript(project, transcript, ["w-0001", "w-0002"])
    assert result["kept_text"] == ""
    video_track = next(track for track in result["project"]["tracks"] if track["kind"] == "video")
    assert video_track["clips"] == []


def test_find_fillers_and_remove_fillers():
    project = _project([_clip("c1", 0.0, 10.0, 0.0, 10.0)])
    words = [
        {"text": "um", "start": 0.0, "end": 0.3},
        {"text": "uh", "start": 0.4, "end": 0.6},
        {"text": "like", "start": 0.7, "end": 1.0},
        {"text": "you", "start": 1.1, "end": 1.3},
        {"text": "know", "start": 1.4, "end": 1.7},
        {"text": "sort", "start": 1.8, "end": 2.0},
        {"text": "of", "start": 2.1, "end": 2.3},
        {"text": "like", "start": 2.4, "end": 2.7, "probability": 0.2},
        {"text": "hello", "start": 2.8, "end": 3.1},
    ]
    transcript = _transcript(project, words)
    found = transcript_module.find_fillers(transcript)
    assert found["filler_ids"] == ["w-0001", "w-0002", "w-0003", "w-0004", "w-0005", "w-0006", "w-0007"]
    assert len(found["matches"]) == 5
    only_uh = transcript_module.find_fillers(transcript, fillers=["uh"])
    assert only_uh["filler_ids"] == ["w-0002"]
    removed = transcript_module.remove_fillers(transcript)
    assert removed["delete"] == found["filler_ids"]
    assert removed["filler_ids"] == found["filler_ids"]


def test_captions_regenerate_after_edit():
    project = _project([_clip("c1", 0.0, 10.0, 0.0, 10.0)])
    words = [
        {"text": "um", "start": 0.5, "end": 0.9},
        {"text": "hello", "start": 1.5, "end": 1.9},
        {"text": "world", "start": 2.5, "end": 2.9},
    ]
    transcript = _transcript(project, words)
    result = transcript_module.edit_by_transcript(project, transcript, ["w-0001"])
    captions = result["captions"]["words"]
    assert [word["text"] for word in captions] == ["hello", "world"]
    assert captions[0]["start"] == pytest.approx(1.02)
    assert captions[0]["start"] == pytest.approx(1.5 - 0.48)
    assert captions[1]["start"] == pytest.approx(2.02)


def test_tools_speech_tools_registered(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    registry = cutdesk_mcp.tools._ToolRegistry()
    cutdesk_mcp.tools_speech.register(registry)
    assert set(registry.tools) == {"edit_by_transcript", "find_fillers", "remove_fillers"}
    for name in ("edit_by_transcript", "find_fillers", "remove_fillers"):
        schema, _handler = registry.tools[name]
        assert isinstance(schema["description"], str) and schema["description"]
    for name in ("edit_by_transcript", "remove_fillers"):
        schema, _handler = registry.tools[name]
        assert schema["properties"]["dry_run"]["type"] == "boolean"
    schema, _handler = registry.tools["find_fillers"]
    assert "dry_run" not in schema["properties"]

    project = store.create_project("demo", "shorts")
    model.add_track(project, "v1", "video")
    model.add_clip(project, "v1", _clip("c1", 0.0, 10.0, 0.0, 10.0))
    store.save_project(project)
    transcript = transcript_module.build_transcript(
        "asset-1", "abc123",
        [{"text": "um", "start": 0.5, "end": 0.9}, {"text": "hello", "start": 1.5, "end": 1.9}],
        [{"clip_id": "c1", "src_in": 0.0, "src_out": 10.0, "asset_version": "abc123"}],
    )
    transcript_module.save_transcript(transcript, store._project_dir("demo") / "transcript.json")

    dry = cutdesk_mcp.tools_speech._edit_by_transcript(
        {"project_id": "demo", "delete": ["w-0001"], "dry_run": True})
    assert set(dry) == {"result", "note"}
    assert dry["result"]["dry_run"] is True
    assert dry["result"]["ops"]
    assert store.open_project("demo")["version"] == 2
    with pytest.raises(ValueError, match="w-9999"):
        cutdesk_mcp.tools_speech._edit_by_transcript({"project_id": "demo", "delete": ["w-9999"]})
