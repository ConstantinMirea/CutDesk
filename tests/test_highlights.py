"""A1940: tests for visual.highlights and its MCP tools."""

from __future__ import annotations

import json
from contextlib import contextmanager

import pytest

from visual import highlights
from visual.highlights import create_cutdown, find_highlights

ASSET_ID = "a" * 64


def _entry(duration, **extra):
    entry = {
        "path": "/tmp/fixture.mp4",
        "probe": {"duration": duration, "sha256": ASSET_ID, "fps": 25.0},
        "imported_at": "2026-01-01T00:00:00+00:00",
        "imported_by": "test",
    }
    entry.update(extra)
    return entry


def _write_index(tmp_path, monkeypatch, entries):
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "index.json").write_text(
        json.dumps(entries), encoding="utf-8")
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))


def test_top1_is_highest_scored(tmp_path, monkeypatch):
    # Quiet opening, one loud hook segment at 60-65s, quiet rest.
    _write_index(tmp_path, monkeypatch, {ASSET_ID: _entry(
        120.0,
        transcript=[
            {"start": 0.0, "end": 10.0, "text": "a normal opening"},
            {"start": 60.0, "end": 65.0,
             "text": "This is AMAZING! You won't believe it! [laughter]"},
            {"start": 100.0, "end": 110.0, "text": "and then we finished"},
        ],
        audio_energy=[{"start": float(i * 10), "end": float(i * 10 + 10),
                       "level": 0.95 if i == 6 else 0.1} for i in range(12)],
    )})
    results = find_highlights(ASSET_ID, 3, length_s=10)
    assert len(results) <= 3
    assert [r["score"] for r in results] == sorted(
        (r["score"] for r in results), reverse=True)
    assert results[0]["start_s"] <= 60.0 <= results[0]["end_s"]
    assert "start_s" in results[0] and "end_s" in results[0]
    assert "score" in results[0] and "reasons" in results[0]
    assert results[0]["reasons"]


def test_shorter_than_window_returns_one_whole_asset_window(tmp_path, monkeypatch):
    _write_index(tmp_path, monkeypatch, {ASSET_ID: _entry(20.0)})
    results = find_highlights(ASSET_ID, 5, length_s=30)
    assert len(results) == 1
    assert results[0]["start_s"] == 0.0
    assert results[0]["end_s"] == 20.0
    assert results[0]["reasons"] == []


def test_no_transcript_scores_from_audio_and_scene_only(tmp_path, monkeypatch):
    _write_index(tmp_path, monkeypatch, {ASSET_ID: _entry(
        60.0,
        audio_energy=[{"start": float(i * 10), "end": float(i * 10 + 10),
                       "level": 0.95 if i == 3 else 0.05} for i in range(6)],
        scene_changes=[5.0, 35.0, 38.0, 40.0],
    )})
    results = find_highlights(ASSET_ID, 1, length_s=10)
    assert len(results) == 1
    assert results[0]["start_s"] <= 35.0 <= results[0]["end_s"]
    assert set(results[0]["reasons"]) <= {"speech_energy", "scene_changes"}
    assert "hook_keywords" not in results[0]["reasons"]
    assert results[0]["score"] > 0


def test_scene_only_scoring_ranks_on_scene_changes(tmp_path, monkeypatch):
    _write_index(tmp_path, monkeypatch, {ASSET_ID: _entry(
        90.0, scene_changes=[12.0, 15.0, 18.0, 70.0])})
    results = find_highlights(ASSET_ID, 1, length_s=10)
    assert results[0]["start_s"] <= 15.0 <= results[0]["end_s"]
    assert results[0]["reasons"] == ["scene_changes"]
    assert results[0]["score"] == pytest.approx(4.5)


def test_llm_rerank_not_configured_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("engine.config.get_config", lambda: {})
    with pytest.raises(ValueError, match="not configured"):
        highlights.llm_rerank([{"start_s": 0.0, "end_s": 10.0, "score": 1.0,
                                "reasons": []}], asset_id=ASSET_ID)


def test_llm_rerank_configured_uses_mocked_rerank_under_lock(monkeypatch):
    monkeypatch.setattr(
        "engine.config.get_config",
        lambda: {"highlights_llm": {"endpoint": "http://localhost:11434/api/generate"}})
    calls = []
    entered = []

    @contextmanager
    def fake_lock():
        entered.append(True)
        yield

    def fake_call(settings, windows, asset_id):
        calls.append((settings, list(windows), asset_id))
        return list(reversed(windows))

    monkeypatch.setattr(highlights, "_ollama_lock", fake_lock)
    monkeypatch.setattr(highlights, "_llm_rerank_call", fake_call)
    windows = [{"start_s": 0.0, "end_s": 10.0, "score": 1.0, "reasons": []},
               {"start_s": 10.0, "end_s": 20.0, "score": 2.0, "reasons": []}]
    result = highlights.llm_rerank(windows, asset_id=ASSET_ID)
    assert entered == [True]
    assert len(calls) == 1 and calls[0][2] == ASSET_ID
    assert result == list(reversed(windows))


def test_create_cutdown_adds_clip_to_project():
    from project import model

    project = model.new_project("demo", "shorts")
    highlight = {"asset_id": ASSET_ID, "start_s": 60.0, "end_s": 70.0}
    result = create_cutdown(project, highlight)
    assert result["clip"]["asset_ref"] == ASSET_ID
    assert result["clip"]["src_in"] == 60.0 and result["clip"]["src_out"] == 70.0
    assert project["asset_refs"] == [ASSET_ID]
    clips = project["tracks"][0]["clips"]
    assert len(clips) == 1 and clips[0]["clip_id"] == result["clip"]["clip_id"]


def test_find_highlights_and_create_cutdown_tools_registered():
    from cutdesk_mcp import tools_intel
    from cutdesk_mcp.tools import _ToolRegistry

    registry = _ToolRegistry()
    tools_intel.register(registry)
    for name in ("find_highlights", "create_cutdown"):
        assert name in registry.tools
        schema, handler = registry.tools[name]
        assert callable(handler)
        assert schema["type"] == "object"
        assert schema["properties"]
