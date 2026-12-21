"""A1758: hermetic tests for edit_by_transcript and filler words.

Temp dirs only (tmp_path); the real product functions are imported. No
network, ffmpeg, GPU or real project data.
"""

from __future__ import annotations

import copy
import json

import pytest

import cutdesk_mcp.tools
import cutdesk_mcp.tools_speech
from captions import transcript as transcript_module
from captions.transcript import (
    TranscriptStaleError,
    build_transcript,
    edit_by_transcript,
    find_fillers,
    load_transcript,
    map_word_to_timeline,
    remove_fillers,
    save_transcript,
)
from project import store


def _clip(clip_id, asset_ref, src_in, src_out, tl_in, tl_out):
    return {"clip_id": clip_id, "asset_ref": asset_ref, "src_in": src_in, "src_out": src_out,
            "tl_in": tl_in, "tl_out": tl_out}


def _project(clips, extra=None):
    project = {"name": "demo", "preset": "shorts", "version": 1, "created_at": "2026-01-01T00:00:00+00:00",
               "tracks": [{"track_id": "video", "kind": "video", "clips": clips}],
               "overlays": [], "asset_refs": ["asset-1"], "schema_version": 1, "render_settings": {}}
    if extra:
        project.update(extra)
    return project


def _transcript(words, clips, asset_version="v1"):
    return build_transcript("asset-1", asset_version, words, clips)


def test_word_time_subtracts_clip_src_in():
    project = _project([_clip("c1", "asset-1", 5.0, 15.0, 2.0, 12.0)])
    transcript = _transcript([{"text": "hello", "start": 6.0, "end": 6.4}],
                             [{"clip_id": "c1", "src_in": 5.0, "src_out": 15.0, "asset_version": "v1"}])
    mapped = map_word_to_timeline(transcript, "w-0001", project)
    assert mapped["start"] == pytest.approx(3.0)
    assert mapped["end"] == pytest.approx(3.4)


def test_word_outside_every_video_clip_raises():
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = _transcript([{"text": "hello", "start": 99.0, "end": 99.4}],
                             [{"clip_id": "c1", "src_in": 0.0, "src_out": 10.0, "asset_version": "v1"}])
    with pytest.raises(ValueError) as error:
        map_word_to_timeline(transcript, "w-0001", project)
    assert "w-0001" in str(error.value)
    assert "outside every video clip" in str(error.value)


def test_edit_by_transcript_ripple_delete_pads_and_crossfades():
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = _transcript(
        [{"text": "um", "start": 0.5, "end": 0.9}, {"text": "hello", "start": 1.5, "end": 1.9}],
        [{"clip_id": "c1", "src_in": 0.0, "src_out": 10.0, "asset_version": "v1"}])
    original = copy.deepcopy(project)
    result = edit_by_transcript(project, transcript, ["w-0001"], dry_run=True)
    assert len(result["ops"]) == 1
    op = result["ops"][0]
    assert op == {"op": "ripple_delete", "track": "video", "clip_id": "c1",
                  "start": pytest.approx(0.46), "end": pytest.approx(0.94),
                  "padding": 0.04, "crossfade": 0.01}
    assert result["kept_text"] == "hello"
    assert result["removed_text"] == "um"
    assert result["dry_run"] is True
    assert project == original
    clip = result["project"]["tracks"][0]["clips"][0]
    assert clip["tl_out"] == pytest.approx(9.0)
    assert clip["tl_out"] - clip["tl_in"] == pytest.approx(clip["src_out"] - clip["src_in"])
    assert result["captions"]["words"][0]["text"] == "hello"
    assert result["captions"]["words"][0]["start"] == pytest.approx(1.02)
    assert result["captions"]["words"][0]["end"] == pytest.approx(1.42)


def test_sentence_id_and_text_span_delete():
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = _transcript(
        [{"text": "you", "start": 0.0, "end": 0.3}, {"text": "know", "start": 0.3, "end": 0.6},
         {"text": "hello.", "start": 0.6, "end": 0.9}, {"text": "world", "start": 1.5, "end": 1.8}],
        [{"clip_id": "c1", "src_in": 0.0, "src_out": 10.0, "asset_version": "v1"}])
    assert transcript["sentences"][0]["word_ids"] == ["w-0001", "w-0002", "w-0003"]
    assert transcript["sentences"][1]["word_ids"] == ["w-0004"]
    sentence_result = edit_by_transcript(project, transcript, ["s-001"])
    assert sentence_result["removed_text"] == "you know hello."
    assert sentence_result["kept_text"] == "world"
    span_result = edit_by_transcript(project, transcript, ["you know"])
    assert span_result["removed_text"] == "you know"
    assert span_result["kept_text"] == "hello. world"
    with pytest.raises(ValueError) as error:
        edit_by_transcript(project, transcript, ["no such words"])
    assert "no such words" in str(error.value)
    assert "w-0001" in str(error.value)
    assert "s-001" in str(error.value)
    with pytest.raises(ValueError) as unknown_word:
        edit_by_transcript(project, transcript, ["w-9999"])
    assert "w-9999" in str(unknown_word.value)
    with pytest.raises(ValueError) as unknown_sentence:
        edit_by_transcript(project, transcript, ["s-999"])
    assert "s-999" in str(unknown_sentence.value)


def test_span_crossing_clip_boundaries():
    project = _project([_clip("c1", "asset-1", 0.0, 5.0, 0.0, 5.0),
                        _clip("c2", "asset-1", 10.0, 15.0, 5.0, 10.0)])
    transcript = _transcript(
        [{"text": "tail", "start": 4.8, "end": 4.95}, {"text": "head", "start": 10.05, "end": 10.2}],
        [{"clip_id": "c1", "src_in": 0.0, "src_out": 5.0, "asset_version": "v1"},
         {"clip_id": "c2", "src_in": 10.0, "src_out": 15.0, "asset_version": "v1"}])
    result = edit_by_transcript(project, transcript, ["tail head"])
    assert len(result["ops"]) == 2
    by_clip = {op["clip_id"]: op for op in result["ops"]}
    assert by_clip["c1"]["end"] <= 5.0
    assert by_clip["c2"]["start"] >= 5.0
    assert result["kept_text"] == ""


def test_stale_transcript_asked_to_retranscribe():
    project = _project([_clip("c1", "asset-1", 0.5, 10.5, 0.0, 10.0)])
    transcript = _transcript([{"text": "hello", "start": 1.0, "end": 1.4}],
                             [{"clip_id": "c1", "src_in": 0.0, "src_out": 10.0, "asset_version": "v1"}])
    with pytest.raises(TranscriptStaleError) as error:
        edit_by_transcript(project, transcript, ["w-0001"])
    assert "re-transcribe" in str(error.value)
    assert "transcript is stale" in str(error.value)

    versioned = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)],
                         extra={"asset_versions": {"asset-1": "other-hash"}})
    fresh_snapshot = _transcript([{"text": "hello", "start": 1.0, "end": 1.4}],
                                 [{"clip_id": "c1", "src_in": 0.0, "src_out": 10.0, "asset_version": "v1"}])
    with pytest.raises(TranscriptStaleError) as hash_error:
        edit_by_transcript(versioned, fresh_snapshot, ["w-0001"])
    assert "re-transcribe" in str(hash_error.value)


def test_delete_all_words():
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = _transcript(
        [{"text": "um", "start": 0.5, "end": 0.9}, {"text": "hello", "start": 1.5, "end": 1.9}],
        [{"clip_id": "c1", "src_in": 0.0, "src_out": 10.0, "asset_version": "v1"}])
    result = edit_by_transcript(project, transcript, ["w-0001", "w-0002"])
    assert result["kept_text"] == ""
    assert result["project"]["tracks"][0]["clips"] == []
    assert result["captions"]["words"] == []


def test_find_fillers_and_remove_fillers():
    words = [
        {"text": "um", "start": 0.0, "end": 0.3},
        {"text": "uh", "start": 0.3, "end": 0.6},
        {"text": "like", "start": 0.6, "end": 0.9},
        {"text": "you", "start": 0.9, "end": 1.1},
        {"text": "know", "start": 1.1, "end": 1.3},
        {"text": "sort", "start": 1.3, "end": 1.5},
        {"text": "of", "start": 1.5, "end": 1.7},
        {"text": "like", "start": 1.7, "end": 2.0, "probability": 0.2},
        {"text": "hello", "start": 2.0, "end": 2.3},
    ]
    transcript = build_transcript("asset-1", "v1", words, [])
    found = find_fillers(transcript)
    assert found["filler_ids"] == ["w-0001", "w-0002", "w-0003", "w-0004", "w-0005", "w-0006", "w-0007"]
    assert "w-0008" not in found["filler_ids"]
    assert {match["id"] for match in found["matches"]} <= set(found["filler_ids"])
    only_uh = find_fillers(transcript, fillers=["uh"])
    assert only_uh["filler_ids"] == ["w-0002"]
    removed = remove_fillers(transcript)
    assert removed["delete"] == found["filler_ids"]
    assert removed["filler_ids"] == found["filler_ids"]
    assert removed["matches"] == found["matches"]


def test_captions_regenerate_after_edit():
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = _transcript(
        [{"text": "um", "start": 0.5, "end": 0.9}, {"text": "hello", "start": 1.5, "end": 1.9}],
        [{"clip_id": "c1", "src_in": 0.0, "src_out": 10.0, "asset_version": "v1"}])
    before = transcript_module.regenerate_captions(project, transcript)
    assert before[1]["start"] == pytest.approx(1.5)
    result = edit_by_transcript(project, transcript, ["w-0001"])
    after = result["captions"]["words"]
    assert [word["text"] for word in after] == ["hello"]
    assert after[0]["start"] == pytest.approx(1.5 - 0.48)
    assert after[0]["end"] == pytest.approx(1.9 - 0.48)


def test_transcript_round_trip(tmp_path):
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = _transcript([{"text": "hello", "start": 1.0, "end": 1.4}],
                             [{"clip_id": "c1", "src_in": 0.0, "src_out": 10.0, "asset_version": "v1"}])
    path = tmp_path / "transcript.json"
    save_transcript(transcript, path)
    assert json.loads(path.read_text(encoding="utf-8"))["words"][0]["id"] == "w-0001"
    assert load_transcript(path) == transcript


def _temp_project(monkeypatch, tmp_path, clips, words, asset_version="v1"):
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    project = store.create_project("demo", "shorts")
    project["tracks"] = [{"track_id": "video", "kind": "video", "clips": clips}]
    store.save_project(project)
    transcript = build_transcript("asset-1", asset_version, words,
                                  [{"clip_id": clip["clip_id"], "src_in": clip["src_in"],
                                    "src_out": clip["src_out"], "asset_version": asset_version}
                                   for clip in clips])
    transcript_path = store._project_dir("demo") / "transcript.json"
    save_transcript(transcript, transcript_path)
    return project, transcript, transcript_path


def test_tools_speech_tools_registered(monkeypatch, tmp_path):
    clips = [_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)]
    words = [{"text": "um", "start": 0.5, "end": 0.9}, {"text": "hello", "start": 1.5, "end": 1.9}]
    _temp_project(monkeypatch, tmp_path, clips, words)
    registry = cutdesk_mcp.tools._ToolRegistry()
    cutdesk_mcp.tools_speech.register(registry)
    assert set(registry.tools) == {"edit_by_transcript", "find_fillers", "remove_fillers"}
    for name, (schema, _handler) in registry.tools.items():
        assert isinstance(schema.get("description"), str) and schema["description"]
    for name in ("edit_by_transcript", "remove_fillers"):
        assert registry.tools[name][0]["properties"]["dry_run"]["type"] == "boolean"
    dry = registry.tools["edit_by_transcript"][1](
        {"project_id": "demo", "delete": ["w-0001"], "dry_run": True})
    assert set(dry) == {"result", "note"}
    assert dry["result"]["dry_run"] is True
    assert dry["result"]["ops"][0]["clip_id"] == "c1"
    fillers = registry.tools["find_fillers"][1]({"project_id": "demo"})
    assert fillers["result"]["filler_ids"] == ["w-0001"]
    with pytest.raises(ValueError) as error:
        registry.tools["edit_by_transcript"][1](
            {"project_id": "demo", "delete": ["w-9999"], "dry_run": True})
    assert "w-9999" in str(error.value)


def test_tools_speech_remove_fillers_real_call(monkeypatch, tmp_path):
    clips = [_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)]
    words = [{"text": "um", "start": 0.5, "end": 0.9}, {"text": "hello", "start": 1.5, "end": 1.9}]
    _temp_project(monkeypatch, tmp_path, clips, words)
    registry = cutdesk_mcp.tools._ToolRegistry()
    cutdesk_mcp.tools_speech.register(registry)
    result = registry.tools["remove_fillers"][1]({"project_id": "demo"})
    assert result["result"]["kept_text"] == "hello"
    assert "version" in result["result"]
    saved = store.open_project("demo")
    assert saved["version"] == 3
    assert saved["tracks"][0]["clips"][0]["tl_out"] == pytest.approx(9.0)
    transcript_path = store._project_dir("demo") / "transcript.json"
    assert [word["text"] for word in load_transcript(transcript_path)["words"]] == ["hello"]
