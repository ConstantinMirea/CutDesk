"""A1758: hermetic tests for captions.transcript and cutdesk_mcp.tools_speech.

Temp dirs only; no network, no ffmpeg, no GPU, no real project data.
"""

import copy
import json

import pytest

import cutdesk_mcp.tools
import cutdesk_mcp.tools_speech
import registry_expectations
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


def _project(clips, track_id="v0", kind="video", extra=None):
    project = {
        "name": "demo",
        "preset": "shorts",
        "version": 1,
        "created_at": "2026-12-21T00:00:00+00:00",
        "tracks": [{"track_id": track_id, "kind": kind, "clips": clips}],
        "overlays": [],
        "asset_refs": [],
        "schema_version": 1,
        "render_settings": {},
    }
    if extra:
        project.update(extra)
    return project


def _clip(clip_id, asset_ref, src_in, src_out, tl_in, tl_out):
    return {"clip_id": clip_id, "asset_ref": asset_ref, "src_in": src_in,
            "src_out": src_out, "tl_in": tl_in, "tl_out": tl_out}


def _snapshot(project, asset_version="sha-1"):
    return [
        {"clip_id": clip["clip_id"], "src_in": clip["src_in"],
         "src_out": clip["src_out"], "asset_version": asset_version}
        for track in project["tracks"] for clip in track["clips"]
    ]


def test_word_time_subtracts_clip_src_in():
    project = _project([_clip("c1", "asset-1", 5.0, 15.0, 2.0, 12.0)])
    transcript = build_transcript("asset-1", "sha-1", [{"text": "hello", "start": 6.0, "end": 6.4}],
                                  _snapshot(project))
    mapped = map_word_to_timeline(transcript, "w-0001", project)
    assert mapped["start"] == pytest.approx(3.0)
    assert mapped["end"] == pytest.approx(3.4)


def test_edit_by_transcript_ripple_delete_pads_and_crossfades():
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = build_transcript(
        "asset-1", "sha-1",
        [{"text": "um", "start": 0.5, "end": 0.9},
         {"text": "hello", "start": 1.5, "end": 1.9}],
        _snapshot(project))
    before = copy.deepcopy(project)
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
    assert result["removed_text"] == "um"
    clip = result["project"]["tracks"][0]["clips"][0]
    # Interior cut: the first part keeps clip_id "c1" and its timeline span
    # keeps the op duration (the deleted [start, end) is cut out of the
    # clip's timeline span and source range).
    assert clip["clip_id"] == "c1"
    assert clip["tl_out"] == pytest.approx(0.46)
    assert clip["tl_out"] - clip["tl_in"] == pytest.approx(clip["src_out"] - clip["src_in"])
    assert project == before


def test_sentence_id_and_text_span_delete():
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = build_transcript(
        "asset-1", "sha-1",
        [{"text": "Hello", "start": 0.0, "end": 0.4},
         {"text": "there.", "start": 0.5, "end": 0.9},
         {"text": "you", "start": 1.0, "end": 1.3},
         {"text": "know", "start": 1.4, "end": 1.7}],
        _snapshot(project))
    assert transcript["sentences"][0]["word_ids"] == ["w-0001", "w-0002"]
    assert transcript["sentences"][1]["word_ids"] == ["w-0003", "w-0004"]
    by_sentence = edit_by_transcript(project, transcript, ["s-001"], dry_run=True)
    assert by_sentence["kept_text"] == "you know"
    assert by_sentence["removed_text"] == "Hello there."
    by_span = edit_by_transcript(project, transcript, ["you know"], dry_run=True)
    assert by_span["kept_text"] == "Hello there."
    assert by_span["removed_text"] == "you know"


def test_span_crossing_clip_boundaries():
    clips = [
        _clip("c1", "asset-1", 0.0, 5.0, 0.0, 5.0),
        _clip("c2", "asset-2", 10.0, 15.0, 5.0, 10.0),
    ]
    project = _project(clips)
    transcript = build_transcript(
        "asset-1", "sha-1",
        [{"text": "hello", "start": 4.7, "end": 4.95},
         {"text": "world", "start": 10.1, "end": 10.4}],
        _snapshot(project))
    result = edit_by_transcript(project, transcript, ["hello world"], dry_run=True)
    assert len(result["ops"]) == 2
    by_clip = {op["clip_id"]: op for op in result["ops"]}
    assert set(by_clip) == {"c1", "c2"}
    assert by_clip["c1"]["end"] <= 5.0
    assert by_clip["c2"]["start"] >= 5.0
    assert result["kept_text"] == ""


def test_stale_transcript_asked_to_retranscribe():
    project = _project([_clip("c1", "asset-1", 0.5, 10.0, 0.0, 9.5)])
    transcript = build_transcript(
        "asset-1", "sha-1", [{"text": "hello", "start": 1.0, "end": 1.4}],
        [{"clip_id": "c1", "src_in": 0.0, "src_out": 10.0, "asset_version": "sha-1"}])
    with pytest.raises(TranscriptStaleError, match="re-transcribe"):
        edit_by_transcript(project, transcript, ["w-0001"], dry_run=True)

    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)],
                       extra={"asset_versions": {"asset-1": "sha-2"}})
    transcript = build_transcript(
        "asset-1", "sha-1", [{"text": "hello", "start": 1.0, "end": 1.4}],
        _snapshot(project))
    with pytest.raises(TranscriptStaleError, match="re-transcribe"):
        edit_by_transcript(project, transcript, ["w-0001"], dry_run=True)


def test_delete_all_words():
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = build_transcript(
        "asset-1", "sha-1",
        [{"text": "hello", "start": 0.5, "end": 0.9},
         {"text": "world", "start": 1.5, "end": 1.9}],
        _snapshot(project))
    result = edit_by_transcript(project, transcript, ["w-0001", "w-0002"])
    assert result["kept_text"] == ""
    assert result["project"]["tracks"][0]["clips"] == []


def test_find_fillers_and_remove_fillers():
    project = _project([_clip("c1", "asset-1", 0.0, 20.0, 0.0, 20.0)])
    transcript = build_transcript(
        "asset-1", "sha-1",
        [{"text": "um", "start": 0.0, "end": 0.3},
         {"text": "uh", "start": 0.4, "end": 0.6},
         {"text": "like", "start": 0.7, "end": 1.0},
         {"text": "you", "start": 1.1, "end": 1.3},
         {"text": "know", "start": 1.4, "end": 1.7},
         {"text": "sort", "start": 1.8, "end": 2.0},
         {"text": "of", "start": 2.1, "end": 2.3},
         {"text": "like", "start": 2.4, "end": 2.7, "probability": 0.2}],
        _snapshot(project))
    found = find_fillers(transcript)
    assert found["filler_ids"] == ["w-0001", "w-0002", "w-0003", "w-0004",
                                   "w-0005", "w-0006", "w-0007"]
    assert "w-0008" not in found["filler_ids"]
    assert [match["id"] for match in found["matches"]] == found["filler_ids"]
    assert find_fillers(transcript, fillers=["uh"])["filler_ids"] == ["w-0002"]
    removed = remove_fillers(transcript)
    assert removed["delete"] == found["filler_ids"]
    assert removed["filler_ids"] == found["filler_ids"]


def test_captions_regenerate_after_edit():
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = build_transcript(
        "asset-1", "sha-1",
        [{"text": "um", "start": 0.5, "end": 0.9},
         {"text": "hello", "start": 1.5, "end": 1.9}],
        _snapshot(project))
    result = edit_by_transcript(project, transcript, ["w-0001"])
    assert len(result["captions"]["words"]) == 1
    assert result["captions"]["words"][0]["text"] == "hello"
    assert result["captions"]["words"][0]["start"] == pytest.approx(1.5 - 0.48)


def test_save_and_load_transcript_roundtrip(tmp_path):
    transcript = build_transcript("asset-1", "sha-1",
                                  [{"text": "hello", "start": 0.0, "end": 0.4}],
                                  _snapshot(_project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])))
    path = tmp_path / "transcript.json"
    save_transcript(transcript, path)
    assert json.loads(path.read_text(encoding="utf-8")) == transcript
    assert load_transcript(path) == transcript


def test_unknown_ids_and_span_raise_value_error():
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = build_transcript(
        "asset-1", "sha-1", [{"text": "hello", "start": 0.5, "end": 0.9}],
        _snapshot(project))
    with pytest.raises(ValueError, match="w-9999"):
        edit_by_transcript(project, transcript, ["w-9999"], dry_run=True)
    with pytest.raises(ValueError, match="s-999"):
        edit_by_transcript(project, transcript, ["s-999"], dry_run=True)
    with pytest.raises(ValueError, match="no such phrase"):
        edit_by_transcript(project, transcript, ["no such phrase"], dry_run=True)


def test_tools_speech_tools_registered(monkeypatch, tmp_path):
    from project import store

    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))

    registry = cutdesk_mcp.tools._ToolRegistry()
    before = set(registry.tools)
    cutdesk_mcp.tools_speech.register(registry)
    registered = set(registry.tools) - before
    assert registered
    assert set(registry.tools) <= set(registry_expectations.live_tool_names()) | registered
    for name in registered:
        schema, handler = registry.tools[name]
        assert isinstance(schema.get("description"), str) and schema["description"]
        assert callable(handler)
        assert schema.get("type") == "object"
        assert isinstance(schema.get("properties"), dict)
    for name in ("edit_by_transcript", "remove_fillers"):
        assert name in registered
        assert registry.tools[name][0]["properties"]["dry_run"]["type"] == "boolean"
    assert "dry_run" not in registry.tools["find_fillers"][0]["properties"]
    write_registered = {name for name in registered
                        if "dry_run" in registry.tools[name][0]["properties"]}
    # The global WRITE_TOOLS set may not yet include the speech module's
    # write tools; those registered here must be exactly the write entries
    # (boolean dry_run) and must cover any global write tools present.
    assert registry_expectations.write_tool_names() & set(registry.tools) <= write_registered
    for name in write_registered:
        assert registry.tools[name][0]["properties"]["dry_run"]["type"] == "boolean"

    project = store.create_project("demo", "shorts", work_dir=tmp_path)
    project["tracks"] = [{"track_id": "v0", "kind": "video", "clips": [
        _clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)]}]
    project["asset_refs"] = ["asset-1"]
    store.save_project(project, work_dir=tmp_path)
    transcript = build_transcript(
        "asset-1", "sha-1",
        [{"text": "um", "start": 0.5, "end": 0.9},
         {"text": "hello", "start": 1.5, "end": 1.9}],
        _snapshot(project))
    save_transcript(transcript, store._project_dir("demo", tmp_path) / "transcript.json")

    dry = cutdesk_mcp.tools_speech._edit_by_transcript(
        {"project_id": "demo", "delete": ["w-0001"], "dry_run": True})
    assert set(dry) == {"result", "note"}
    assert dry["result"]["dry_run"] is True
    assert dry["result"]["kept_text"] == "hello"

    with pytest.raises(ValueError, match="w-9999"):
        cutdesk_mcp.tools_speech._edit_by_transcript(
            {"project_id": "demo", "delete": ["w-9999"], "dry_run": True})
    found = cutdesk_mcp.tools_speech._find_fillers({"project_id": "demo"})
    assert set(found) == {"result", "note"}
    assert found["result"]["filler_ids"] == ["w-0001"]


def test_build_transcript_preserves_and_omits_src_clip_id():
    project = _project([_clip("c1", "asset-1", 0.0, 10.0, 0.0, 10.0)])
    transcript = build_transcript(
        "asset-1", "sha-1",
        [{"text": "hello", "start": 0.0, "end": 0.4, "src_start": 0.0, "src_end": 0.4,
          "src_asset_ref": "asset-1", "src_clip_id": "c1"},
         {"text": "world", "start": 0.5, "end": 0.9}],
        _snapshot(project))
    assert transcript["words"][0]["src_clip_id"] == "c1"
    assert transcript["words"][0]["src_asset_ref"] == "asset-1"
    assert "src_clip_id" not in transcript["words"][1]
