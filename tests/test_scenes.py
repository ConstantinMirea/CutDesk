"""A1843: hermetic tests for visual.scenes and the intel MCP tools.

Real lavfi media is built with ffmpeg into ``tmp_path`` for the frame-exact
shot test; every other detector call is mocked through
``engine.probe.run_command`` or a stubbed ``detect_scenes``. No network.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import engine.probe
from visual import scenes


def _register(tmp_path, name="clip.mp4"):
    assets = tmp_path / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    media = assets / name
    if not media.exists():
        media.write_bytes(b"fake-media")
    (assets / "index.json").write_text(json.dumps({"asset-1": name}), encoding="utf-8")
    return media


def _fake_probe():
    return {"duration": 2.0, "fps": 25.0, "width": 64, "height": 64,
            "video_codec": "h264", "audio_codec": None, "audio_channels": None,
            "sha256": "a" * 64}


def test_lavfi_colour_change_shots_frame_exact(tmp_path):
    _register(tmp_path)
    clip = tmp_path / "assets" / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=1:r=25",
         "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=1:r=25",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-an",
         str(clip)], check=True, capture_output=True, text=True)
    result = scenes.detect_scenes("asset-1", threshold=0.3, work_dir=tmp_path)
    assert result["shots"] == [
        {"start_frame": 0, "start": 0.0, "end_frame": 25, "end": 1.0},
        {"start_frame": 25, "start": 1.0, "end_frame": 50, "end": 2.0},
    ]
    assert result["cached"] is False


def test_cache_hit_same_sha(tmp_path, monkeypatch):
    _register(tmp_path)
    calls = {"ffmpeg": 0, "ffprobe": 0}

    def fake_run_command(cmd):
        if cmd[0] == "ffprobe":
            calls["ffprobe"] += 1
            return json.dumps({"streams": [{"codec_type": "video", "avg_frame_rate": "25/1",
                                           "width": 64, "height": 64, "codec_name": "h264"}],
                               "format": {"duration": "2.0"}})
        calls["ffmpeg"] += 1
        return ("[Parsed_metadata_0 @ 0x0] pts_time:1.0\n"
                "[Parsed_metadata_0 @ 0x0] lavfi.scene_score=1.0\n")

    monkeypatch.setattr(engine.probe, "run_command", fake_run_command)
    first = scenes.detect_scenes("asset-1", threshold=0.3, work_dir=tmp_path)
    second = scenes.detect_scenes("asset-1", threshold=0.3, work_dir=tmp_path)
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["shots"] == first["shots"]
    assert calls["ffmpeg"] == 1


def _sample_project():
    from project import model

    project = model.new_project("scenes-demo", "shorts")
    model.add_track(project, "video", "video")
    model.add_clip(project, "video", {
        "clip_id": "clip-1", "asset_ref": "asset-1", "src_in": 0.0,
        "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0})
    return project


def test_split_at_scenes_clips_and_durations(tmp_path, monkeypatch):
    _register(tmp_path)
    project = _sample_project()
    monkeypatch.setattr(scenes, "detect_scenes", lambda *a, **k: {
        "asset_id": "asset-1", "sha256": "a" * 64, "fps": 25.0,
        "frame_count": 50, "threshold": 0.3, "detector": "ffmpeg", "cached": False,
        "shots": [{"start_frame": 0, "start": 0.0, "end_frame": 12, "end": 0.5},
                  {"start_frame": 12, "start": 0.5, "end_frame": 25, "end": 1.0},
                  {"start_frame": 25, "start": 1.0, "end_frame": 50, "end": 2.0}]})
    result = scenes.split_at_scenes(project, "clip-1", work_dir=tmp_path)
    clips = project["tracks"][0]["clips"]
    assert result == {"clip_id": "clip-1", "cuts": [0.5, 1.0], "splits": 2,
                      "clips": 3, "saved": True, "version": 2}
    assert len(clips) == 3
    assert sum(clip["src_out"] - clip["src_in"] for clip in clips) == pytest.approx(2.0)


def test_single_shot_no_splits(tmp_path, monkeypatch):
    _register(tmp_path)
    project = _sample_project()
    monkeypatch.setattr(scenes, "detect_scenes", lambda *a, **k: {
        "asset_id": "asset-1", "sha256": "a" * 64, "fps": 25.0,
        "frame_count": 50, "threshold": 0.3, "detector": "ffmpeg", "cached": False,
        "shots": [{"start_frame": 0, "start": 0.0, "end_frame": 50, "end": 2.0}]})
    result = scenes.split_at_scenes(project, "clip-1", work_dir=tmp_path)
    assert result == {"clip_id": "clip-1", "cuts": [], "splits": 0,
                      "clips": 1, "saved": False, "version": 1}
    assert project["version"] == 1


def test_missing_asset_error(tmp_path):
    with pytest.raises(ValueError) as excinfo:
        scenes.detect_scenes("no-such-asset", work_dir=tmp_path)
    message = str(excinfo.value)
    assert "no-such-asset" in message
    assert "index.json" in message
    assert str(tmp_path / "assets") in message


def test_pyscenedetect_missing_dependency_error(tmp_path, monkeypatch):
    _register(tmp_path)
    monkeypatch.setattr(engine.probe, "probe_asset", lambda path: _fake_probe())
    monkeypatch.setitem(sys.modules, "scenedetect", None)
    with pytest.raises(RuntimeError) as excinfo:
        scenes.detect_scenes("asset-1", detector="pyscenedetect", work_dir=tmp_path)
    message = str(excinfo.value)
    assert "scenedetect" in message
    assert "pip install scenedetect[opencv]" in message


def test_fade_adaptive_threshold():
    scores = [(i / 25.0, 0.1 if i < 13 else 0.15 if i < 15 else 0.2 if i == 15 else 0.15 if i == 16 else 0.1)
              for i in range(20)]
    assert scenes.select_cuts(scores, 0.3, fps=25) == []
    assert scenes.select_cuts(scores, 0.3, adaptive=True, fps=25) == [(15, 0.6)]


def test_mcp_registry_tools_have_descriptions(tmp_path, monkeypatch):
    import cutdesk_mcp.tools

    for name in ("detect_scenes", "split_at_scenes"):
        schema, handler = cutdesk_mcp.tools.TOOLS[name]
        assert schema.get("description"), name
        assert callable(handler)
    schema, handler = cutdesk_mcp.tools.TOOLS["split_at_scenes"]
    assert "dry_run" in schema["properties"]
    project = _sample_project()
    monkeypatch.setattr("project.store.open_project", lambda *a, **k: project)
    monkeypatch.setattr("visual.scenes.split_at_scenes",
                        lambda p, cid, **k: {"clip_id": cid, "cuts": [], "splits": 0,
                                             "clips": 1, "saved": False, "version": p["version"]})
    outcome = handler({"project_id": "scenes-demo", "clip_id": "clip-1", "dry_run": True})
    assert outcome["result"]["dry_run"] is True
    assert project["version"] == 1
