"""Hermetic tests for captions.transcript and cutdesk_mcp.tools_speech."""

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
    map_word_to_timeline,
    remove_fillers,
)


def _project(clips, name="demo", extra=None):
    project = {
        "name": name,
        "preset": "shorts",
        "version": 1,
        "created_at": "2026-01-01T00:00:00+00:00",
        "tracks": [{"track_id": "v1", "kind": "video", "clips": clips}],
        "overlays": [],
        "asset_refs": ["asset-1"],
        "schema_version": 1,
        "render_settings": {},
    }
    if extra:
        project.update(extra)
    return project


def _clip(clip_id, src_in, src_out, tl_in, tl_out, asset_ref="asset-1"):
    return {
        "clip_id": clip_id,
        "asset_ref": asset_ref,
        "src_in": src_in,
        "src_out": src_out,
        "tl_in": tl_in,
        "tl_out": tl_out,
    }


def test_word_time_subtracts_clip_src_in():
    project = _project([_clip("c1", 5.0, 15.0, 2.0, 12.0)])
    transcript = build_transcript(
        "asset-1", "sha", [{"text": "hello", "start": 6.0, "end": 6.4}],
        [_clip("c1", 5.0, 15.0, 2.0, 12.0)],
    )
    mapped = map_word_to_timeline(transcript, "w-0001", project)
    assert mapped["start"] == 3.0
    assert mapped["end"] == 3.4


def test_edit_by_transcript_ripple_delete_pads_and_crossfades():
    clip = _clip("c1", 0.0, 10.0, 0.0, 10.0)
    project = _project([clip])
    transcript = build_transcript(
        "asset-1", "sha",
        [{"text": "um", "start": 0.5, "end": 0.9}, {"text": "hello", "start": 1.5, "end": 1.9}],
        [clip],
    )
    original = copy.deepcopy(project)
    result = edit_by_transcript(project, transcript, ["w-0001"], dry_run=True)
    assert len(result["ops"]) == 1
    op = result["ops"][0]
    assert op["start"] == 0.46
    assert op["end"] == 0.94
    assert op["padding"] == 0.04
    assert op["crossfade"] == 0.01
    assert op["op"] == "ripple_delete"
    assert op["track"] == "video"
    assert op["clip_id"] == "c1"
    assert result["kept_text"] == "hello"
    assert result["dry_run"] is True
    assert project == original
    # The dry-run result's project is still the edited copy (ops applied):
    # the clip is split and the remainder closes the 0.48 s padded gap.
    edited_clips = result["project"]["tracks"][0]["clips"]
    assert len(edited_clips) == 2
    assert edited_clips[-1]["tl_out"] == pytest.approx(9.52)
    for edited_clip in edited_clips:
        assert edited_clip["tl_out"] - edited_clip["tl_in"] == pytest.approx(edited_clip["src_out"] - edited_clip["src_in"])


def test_sentence_id_and_text_span_delete():
    clip = _clip("c1", 0.0, 10.0, 0.0, 10.0)
    words = [
        {"text": "you", "start": 0.2, "end": 0.5},
        {"text": "know", "start": 0.6, "end": 0.9},
        {"text": "hello.", "start": 1.2, "end": 1.6},
        {"text": "world", "start": 2.5, "end": 2.9},
    ]
    transcript = build_transcript("asset-1", "sha", words, [clip])
    assert transcript["sentences"][0]["word_ids"] == ["w-0001", "w-0002", "w-0003"]
    by_sentence = edit_by_transcript(_project([clip]), transcript, ["s-001"])
    assert by_sentence["kept_text"] == "world"
    assert by_sentence["removed_text"] == "you know hello."
    by_span = edit_by_transcript(_project([clip]), transcript, ["you know"])
    assert by_span["kept_text"] == "hello. world"
    assert by_span["removed_text"] == "you know"


def test_span_crossing_clip_boundaries():
    c1 = _clip("c1", 0.0, 5.0, 0.0, 5.0)
    c2 = _clip("c2", 10.0, 15.0, 5.0, 10.0)
    words = [
        {"text": "hello", "start": 4.8, "end": 4.95},
        {"text": "there", "start": 10.1, "end": 10.3},
    ]
    transcript = build_transcript("asset-1", "sha", words, [c1, c2])
    result = edit_by_transcript(_project([c1, c2]), transcript, ["hello there"])
    assert len(result["ops"]) == 2
    by_clip = {op["clip_id"]: op for op in result["ops"]}
    assert by_clip["c1"]["end"] <= 5.0
    assert by_clip["c2"]["start"] >= 5.0
    assert result["kept_text"] == ""


def test_stale_transcript_asked_to_retranscribe():
    clip = _clip("c1", 0.0, 10.0, 0.0, 10.0)
    project = _project([_clip("c1", 0.5, 10.0, 0.0, 10.0)])
    transcript = build_transcript("asset-1", "sha", [{"text": "hi", "start": 1.0, "end": 1.2}], [clip])
    with pytest.raises(TranscriptStaleError) as exc_info:
        edit_by_transcript(project, transcript, ["w-0001"])
    assert "transcript is stale" in str(exc_info.value)
    assert "re-transcribe" in str(exc_info.value)

    project = _project([clip], extra={"asset_versions": {"asset-1": "different-hash"}})
    with pytest.raises(TranscriptStaleError) as exc_info:
        edit_by_transcript(project, transcript, ["w-0001"])
    assert "re-transcribe" in str(exc_info.value)


def test_delete_all_words():
    clip = _clip("c1", 0.0, 10.0, 0.0, 10.0)
    transcript = build_transcript(
        "asset-1", "sha",
        [{"text": "um", "start": 0.5, "end": 0.9}, {"text": "hello", "start": 1.5, "end": 1.9}],
        [clip],
    )
    result = edit_by_transcript(_project([clip]), transcript, ["w-0001", "w-0002"])
    assert result["kept_text"] == ""
    assert result["project"]["tracks"][0]["clips"] == []


def test_find_fillers_and_remove_fillers():
    clip = _clip("c1", 0.0, 20.0, 0.0, 20.0)
    words = [
        {"text": "um", "start": 0.1, "end": 0.3},
        {"text": "uh", "start": 0.4, "end": 0.6},
        {"text": "like", "start": 0.7, "end": 0.9},
        {"text": "you", "start": 1.0, "end": 1.2},
        {"text": "know", "start": 1.3, "end": 1.5},
        {"text": "sort", "start": 1.6, "end": 1.8},
        {"text": "of", "start": 1.9, "end": 2.1},
        {"text": "like", "start": 2.2, "end": 2.4, "probability": 0.2},
        {"text": "hello", "start": 2.5, "end": 2.9},
    ]
    transcript = build_transcript("asset-1", "sha", words, [clip])
    found = find_fillers(transcript)
    assert found["filler_ids"] == ["w-0001", "w-0002", "w-0003", "w-0004", "w-0005", "w-0006", "w-0007"]
    assert "w-0008" not in found["filler_ids"]
    only_uh = find_fillers(transcript, fillers=["uh"])
    assert only_uh["filler_ids"] == ["w-0002"]
    removed = remove_fillers(transcript)
    assert removed["delete"] == found["filler_ids"]
    assert removed["filler_ids"] == found["filler_ids"]


def test_captions_regenerate_after_edit():
    clip = _clip("c1", 0.0, 10.0, 0.0, 10.0)
    transcript = build_transcript(
        "asset-1", "sha",
        [{"text": "um", "start": 0.5, "end": 0.9}, {"text": "hello", "start": 1.5, "end": 1.9}],
        [clip],
    )
    result = edit_by_transcript(_project([clip]), transcript, ["w-0001"])
    caption_words = result["captions"]["words"]
    assert [word["text"] for word in caption_words] == ["hello"]
    assert caption_words[0]["start"] == pytest.approx(1.5 - 0.48)
    assert caption_words[0]["end"] == pytest.approx(1.9 - 0.48)


def _make_speech_project(tmp_path, monkeypatch, name="speech"):
    from project import store
    from engine import config as engine_config

    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(engine_config, "work_dir", lambda: tmp_path)
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    project = store.create_project(name, "shorts", work_dir=tmp_path)
    clip = _clip("c1", 0.0, 10.0, 0.0, 10.0)
    project["tracks"] = [{"track_id": "v1", "kind": "video", "clips": [clip]}]
    project["asset_refs"] = ["asset-1"]
    store.save_project(project, work_dir=tmp_path)
    transcript = build_transcript(
        "asset-1", "sha",
        [{"text": "um", "start": 0.5, "end": 0.9}, {"text": "hello", "start": 1.5, "end": 1.9}],
        [clip],
    )
    project_dir = store._project_dir(name, tmp_path)
    transcript_module.save_transcript(transcript, project_dir / "transcript.json")
    return project


def test_tools_speech_tools_registered(tmp_path, monkeypatch):
    _make_speech_project(tmp_path, monkeypatch)
    registry = cutdesk_mcp.tools._ToolRegistry()
    cutdesk_mcp.tools_speech.register(registry)
    assert set(registry.tools) == {"edit_by_transcript", "find_fillers", "remove_fillers"}
    for schema, _handler in registry.tools.values():
        assert isinstance(schema.get("description"), str) and schema["description"]
    for name in ("edit_by_transcript", "remove_fillers"):
        assert registry.tools[name][0]["properties"]["dry_run"]["type"] == "boolean"

    handler = registry.tools["edit_by_transcript"][1]
    dry = handler({"project_id": "speech", "delete": ["w-0001"], "dry_run": True})
    assert set(dry) == {"result", "note"}
    assert dry["result"]["dry_run"] is True
    assert dry["result"]["ops"][0]["start"] == 0.46

    with pytest.raises(ValueError, match="w-9999"):
        handler({"project_id": "speech", "delete": ["w-9999"], "dry_run": True})
