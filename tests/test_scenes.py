"""A1843: hermetic tests for scene/shot detection (visual/scenes.py).

Everything is tmp_path based. The mocked-detector tests monkeypatch
engine.probe.run_command; test_lavfi_colour_change_shots_frame_exact builds
its red-then-blue clip with real ffmpeg into tmp_path (no network, no writes
outside tmp_path).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from visual import scenes as scenes_module


#: ffmpeg scene-filter metadata=print lines, two shots of a 2 s 25 fps clip.
_SCENES_OUTPUT = (
    "frame:0   pts:0       pts_time:0\n"
    "lavfi.scene_score=0.000000\n"
    "frame:25  pts:25      pts_time:1\n"
    "lavfi.scene_score=0.900000\n"
)


def _write_index(tmp_path, mapping):
    assets = tmp_path / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "index.json").write_text(json.dumps(mapping), encoding="utf-8")


@pytest.fixture
def asset(tmp_path):
    """A registered asset whose file exists, with run_command patched."""
    media = tmp_path / "assets"
    media.mkdir(parents=True, exist_ok=True)
    video = media / "clip.mp4"
    video.write_bytes(b"fake-media")
    _write_index(tmp_path, {"a1": "clip.mp4"})
    return video


def _patch_probe(monkeypatch, tmp_path, scores_text=_SCENES_OUTPUT):
    """Count run_command calls; every command returns the canned scene output."""
    calls = []

    def fake_run_command(cmd):
        calls.append(list(cmd))
        return scores_text

    monkeypatch.setattr(scenes_module.engine_probe, "run_command", fake_run_command)
    return calls


def test_lavfi_colour_change_shots_frame_exact(tmp_path):
    video = tmp_path / "colour.mp4"
    scenes_module.engine_probe.run_command([
        "ffmpeg", "-y", "-hide_banner", "-f", "lavfi",
        "-i", "color=red:size=64x64:rate=25:duration=1",
        "-f", "lavfi",
        "-i", "color=blue:size=64x64:rate=25:duration=1",
        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
    ])
    assert video.is_file()
    _write_index(tmp_path, {"a1": "colour.mp4"})
    result = scenes_module.detect_scenes("a1", threshold=0.3, work_dir=tmp_path)
    assert result["shots"] == [
        {"start_frame": 0, "start": 0.0, "end_frame": 25, "end": 1.0},
        {"start_frame": 25, "start": 1.0, "end_frame": 50, "end": 2.0},
    ]


def test_cache_hit_same_sha(monkeypatch, tmp_path, asset):
    calls = _patch_probe(monkeypatch, tmp_path)
    first = scenes_module.detect_scenes("a1", work_dir=tmp_path)
    assert first["cached"] is False
    assert len(calls) == 2  # the ffprobe pass and the ffmpeg scene pass
    second = scenes_module.detect_scenes("a1", work_dir=tmp_path)
    assert second["cached"] is True
    assert len(calls) == 2  # no second probe, no second detector call


def test_split_at_scenes_clips_and_durations(tmp_path):
    project = {
        "name": "p1",
        "version": 1,
        "asset_refs": ["a1"],
        "tracks": [{
            "track_id": "video",
            "kind": "video",
            "clips": [{"clip_id": "clip-1", "asset_ref": "a1",
                       "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}],
        }],
    }
    scores = [(0.0, 0.0), (1.0, 0.9), (2.0, 0.0)]
    scored = type("Scored", (list,), {})([(float(pts), float(score)) for pts, score in scores])
    scored.fps = 25.0
    import engine.probe as probe_module
    original_run = probe_module.run_command
    probe_module.run_command = lambda cmd: _SCENES_OUTPUT
    monkeypatch.setattr(probe_module, "run_command", lambda cmd: _SCENES_OUTPUT)
    result = scenes_module.split_at_scenes(project, "clip-1", work_dir=tmp_path)
    probe_module.run_command = original_run
    clips = project["tracks"][0]["clips"]
    assert result["splits"] == 2
    assert result["cuts"] == [1.0]
    assert len(clips) == 3
    assert sum(clip["src_out"] - clip["src_in"] for clip in clips) == pytest.approx(2.0)
    assert result["version"] == project["version"]


def test_single_shot_no_splits(tmp_path):
    project = {
        "name": "p2",
        "version": 1,
        "asset_refs": ["a1"],
        "tracks": [{
            "track_id": "video",
            "kind": "video",
            "clips": [{"clip_id": "clip-1", "asset_ref": "a1",
                       "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}],
        }],
    }
    import engine.probe as probe_module
    original_run = probe_module.run_command
    probe_module.run_command = lambda cmd: _SCENES_OUTPUT
    try:
        result = scenes_module.split_at_scenes(project, "clip-1", work_dir=tmp_path)
    finally:
        probe_module.run_command = original_run
    assert result["splits"] == 0
    assert result["cuts"] == []
    assert result["saved"] is False
    assert result["version"] == 1
    assert len(project["tracks"][0]["clips"]) == 1


def test_missing_asset_error(tmp_path):
    _write_index(tmp_path, {"a1": "clip.mp4"})
    with pytest.raises(ValueError) as excinfo:
        scenes_module.detect_scenes("nope", work_dir=tmp_path)
    message = str(excinfo.value)
    assert "nope" in message
    assert str(tmp_path / "assets" / "index.json") in message or "index.json" in message


def test_pyscenedetect_missing_dependency_error(tmp_path, asset, monkeypatch):
    class MissingFinder:
        def find_module(self, name, path=None):
            if name == "scenedetect":
                raise ImportError("no scenedetect here")
            return None

        def find_spec(self, name, path=None, target=None):
            if name == "scenedetect" or name.startswith("scenedetect."):
                raise ImportError("no scenedetect here")
            return None

    monkeypatch.setattr(sys, "path_hooks", [MissingFinder()] + list(sys.path_hooks))
    monkeypatch.setitem(sys.modules, "scenedetect", None)
    with pytest.raises(RuntimeError) as excinfo:
        scenes_module.detect_scenes("a1", detector="pyscenedetect", work_dir=tmp_path)
    message = str(excinfo.value)
    assert "scenedetect" in message
    assert "pip install scenedetect[opencv]" in message


def test_fade_adaptive_threshold():
    scores = [(index / 25.0, 0.01 * index) for index in range(1, 26)]
    scored = type("Scored", (list,), {})(scores)
    scored.fps = 25.0
    assert scenes_module.select_cuts(scored, 0.3, adaptive=False) == []
    adaptive = scenes_module.select_cuts(scored, 0.3, adaptive=True)
    assert (15, 15) in adaptive


def test_mcp_registry_tools_have_descriptions(monkeypatch, tmp_path):
    import cutdesk_mcp.tools as tools_module

    for name in ("detect_scenes", "split_at_scenes"):
        assert name in tools_module.TOOLS, "tool '{}' is missing from TOOLS".format(name)
        schema, handler = tools_module.TOOLS[name]
        assert isinstance(schema.get("description"), str) and schema["description"]
        assert callable(handler)
    schema = tools_module.TOOLS["split_at_scenes"][0]
    assert schema["properties"].get("dry_run", {}).get("type") == "boolean"
    assert "split_at_scenes" in tools_module.WRITE_TOOLS

    project = {
        "name": "p3",
        "version": 7,
        "asset_refs": ["a1"],
        "tracks": [{
            "track_id": "video",
            "kind": "video",
            "clips": [{"clip_id": "clip-1", "asset_ref": "a1",
                       "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}],
        }],
    }
    project_dir = tmp_path / "projects" / "p3"
    project_dir.mkdir(parents=True)
    (project_dir / "current.json").write_text(json.dumps(project), encoding="utf-8")

    import engine.probe as probe_module
    import project.store as store_module
    from cutdesk_mcp.tools_core import _TIMELINES
    _TIMELINES.clear()

    original_run = probe_module.run_command
    original_open = store_module.open_project
    monkeypatch.setattr(probe_module, "run_command", lambda cmd: _SCENES_OUTPUT)
    monkeypatch.setattr(store_module, "open_project",
                        lambda name, work_dir=None: json.loads(json.dumps(project)))
    monkeypatch.setattr(store_module, "save_project",
                        lambda p, work_dir=None: pytest.fail("dry run must not save"))
    try:
        response = tools_module.TOOLS["split_at_scenes"][1](
            {"project_id": "p3", "clip_id": "clip-1", "dry_run": True})
    finally:
        probe_module.run_command = original_run
    assert response["result"]["dry_run"] is True
    assert response["result"]["version"] == 7
    assert project["version"] == 7