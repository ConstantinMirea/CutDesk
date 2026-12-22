"""A1843: hermetic tests for scene/shot detection (visual/scenes.py)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.probe
from project import model
from visual import scenes


def _register(tmp_path, asset_id=None, name="clip.mp4", content=b"fake-media"):
    assets = tmp_path / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / name).write_bytes(content)
    if asset_id is None:
        asset_id = hashlib.sha256(content).hexdigest()
    entry = {
        "path": str(assets / name),
        "probe": {"sha256": asset_id, "duration": 2.0, "fps": 25.0,
                  "width": 64, "height": 64},
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "imported_by": "test",
    }
    (assets / "index.json").write_text(json.dumps({asset_id: entry}), encoding="utf-8")
    return assets / name


def _probe(monkeypatch, duration=2.0, fps=25.0, sha="abc123"):
    monkeypatch.setattr(engine.probe, "probe_asset",
                        lambda path: {"duration": duration, "fps": fps, "sha256": sha,
                                      "width": 64, "height": 64})


def _fake_run_command(monkeypatch, ffmpeg_output, counts):
    def fake(cmd):
        if cmd[0] == "ffprobe":
            return json.dumps({"streams": [{"codec_type": "video", "avg_frame_rate": "25/1"}],
                               "format": {"duration": "2.0"}})
        counts["ffmpeg"] = counts.get("ffmpeg", 0) + 1
        return ffmpeg_output
    monkeypatch.setattr(engine.probe, "run_command", fake)


def _project():
    project = model.new_project("scenes-test", "shorts")
    project["tracks"] = [{"track_id": "video", "kind": "video", "clips": [
        {"clip_id": "clip-1", "asset_ref": "asset-1", "src_in": 0.0,
         "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}]}]
    project["asset_refs"] = ["asset-1"]
    return project


def test_lavfi_colour_change_shots_frame_exact(tmp_path):
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=25:d=1",
         "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=25:d=1",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-an", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", str(clip)], check=True, capture_output=True)
    _register(tmp_path, name="clip.mp4", content=clip.read_bytes())
    asset_id = hashlib.sha256(clip.read_bytes()).hexdigest()
    result = scenes.detect_scenes(asset_id, threshold=0.3, work_dir=tmp_path)
    assert result["shots"] == [
        {"start_frame": 0, "start": 0.0, "end_frame": 25, "end": 1.0},
        {"start_frame": 25, "start": 1.0, "end_frame": 50, "end": 2.0},
    ]


def test_cache_hit_same_sha(tmp_path, monkeypatch):
    path = _register(tmp_path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    _probe(monkeypatch, sha=sha)
    counts = {}
    _fake_run_command(monkeypatch,
                      "frame:0 pts_time:1.0 lavfi.scene_score=0.9\n", counts)
    first = scenes.detect_scenes(sha, work_dir=tmp_path)
    second = scenes.detect_scenes(sha, work_dir=tmp_path)
    assert first["cached"] is False
    assert second["cached"] is True
    assert counts["ffmpeg"] == 1


def test_split_at_scenes_clips_and_durations(tmp_path, monkeypatch):
    _register(tmp_path)
    monkeypatch.setattr(scenes, "detect_scenes", lambda *a, **k: {
        "shots": [{"start_frame": 0, "start": 0.0, "end_frame": 12, "end": 0.5},
                  {"start_frame": 12, "start": 0.5, "end_frame": 25, "end": 1.0},
                  {"start_frame": 25, "start": 1.0, "end_frame": 50, "end": 2.0}]})
    proj = _project()
    result = scenes.split_at_scenes(proj, "clip-1", work_dir=tmp_path)
    clips = proj["tracks"][0]["clips"]
    assert result["splits"] == 2 and result["saved"] is True
    assert result["clips"] == 3 and len(clips) == 3
    assert sum(c["src_out"] - c["src_in"] for c in clips) == pytest.approx(2.0)
    assert proj["version"] == 2


def test_single_shot_no_splits(tmp_path, monkeypatch):
    _register(tmp_path)
    monkeypatch.setattr(scenes, "detect_scenes", lambda *a, **k: {
        "shots": [{"start_frame": 0, "start": 0.0, "end_frame": 50, "end": 2.0}]})
    proj = _project()
    result = scenes.split_at_scenes(proj, "clip-1", work_dir=tmp_path)
    assert result == {"clip_id": "clip-1", "cuts": [], "splits": 0, "clips": 1,
                      "saved": False, "version": 1}
    assert proj["version"] == 1


def test_missing_asset_error(tmp_path):
    with pytest.raises(ValueError) as exc:
        scenes.resolve_asset_path("nope", work_dir=tmp_path)
    assert "nope" in str(exc.value)
    assert str(tmp_path / "assets" / "index.json") in str(exc.value)


def test_pyscenedetect_missing_dependency_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "scenedetect", None)
    with pytest.raises(RuntimeError) as exc:
        scenes.PySceneDetectDetector().scores(tmp_path / "clip.mp4")
    assert "scenedetect" in str(exc.value)
    assert "pip install scenedetect[opencv]" in str(exc.value)


def test_fade_adaptive_threshold():
    scores = [(i / 25, 0.1 if i < 15 else (0.2 if i == 15 else 0.1)) for i in range(31)]
    assert scenes.select_cuts(scores, 0.3, fps=25) == []
    assert scenes.select_cuts(scores, 0.3, adaptive=True, fps=25) == [(15, 0.6)]


def test_mcp_registry_tools_have_descriptions(tmp_path, monkeypatch):
    import cutdesk_mcp.tools
    import project.store

    for name in ("detect_scenes", "split_at_scenes"):
        assert name in cutdesk_mcp.tools.TOOLS
        schema, _handler = cutdesk_mcp.tools.TOOLS[name]
        assert schema.get("description")
    schema, handler = cutdesk_mcp.tools.TOOLS["split_at_scenes"]
    assert "dry_run" in schema["properties"]
    proj = _project()
    monkeypatch.setattr(project.store, "open_project", lambda name: proj)
    monkeypatch.setattr(scenes, "split_at_scenes",
                        lambda *a, **k: {"clip_id": "clip-1", "cuts": [1.0], "splits": 1,
                                         "clips": 2, "saved": False, "version": 1})
    out = handler({"project_id": "scenes-test", "clip_id": "clip-1", "dry_run": True})
    assert out["result"]["dry_run"] is True
    assert proj["version"] == 1


def test_unknown_asset_id_on_valid_registry(tmp_path):
    _register(tmp_path)
    with pytest.raises(ValueError) as exc:
        scenes.resolve_asset_path("no-such-asset", work_dir=tmp_path)
    assert "no-such-asset" in str(exc.value)
    assert "unknown asset_id" in str(exc.value)
    assert str(tmp_path / "assets" / "index.json") in str(exc.value)


def test_missing_index_raises_fix_it_error(tmp_path):
    with pytest.raises(ValueError) as exc:
        scenes.resolve_asset_path("anything", work_dir=tmp_path)
    assert "anything" in str(exc.value)
    assert "unknown asset_id" in str(exc.value)
    assert str(tmp_path / "assets" / "index.json") in str(exc.value)


def test_changed_since_import_surfaces(tmp_path):
    path = _register(tmp_path)
    asset_id = hashlib.sha256(b"fake-media").hexdigest()
    path.write_bytes(b"different bytes")
    with pytest.raises(ValueError) as exc:
        scenes.detect_scenes(asset_id, work_dir=tmp_path)
    assert "changed since import" in str(exc.value)


_LIVE_TOKEN_PARTS = ("test-bearer-", "a1887")


def _live_auth():
    return {"Authorization": "Bearer " + "".join(_LIVE_TOKEN_PARTS)}


def _toml_path(path):
    return str(path).replace("\\", "/")


@pytest.fixture
def scenes_live(monkeypatch, tmp_path):
    """Real FastAPI app, tmp config, real ffmpeg two-colour clip."""
    from engine import config as engine_config
    from project import store

    work = tmp_path / "work"
    media = tmp_path / "media"
    out = tmp_path / "renders"
    for folder in (work, media, out):
        folder.mkdir()
    (tmp_path / "config.toml").write_text(
        "[paths]\n"
        f"work_dir = '{_toml_path(work)}'\n"
        f"output_dir = '{_toml_path(out)}'\n"
        f"media_roots = ['{_toml_path(media)}']\n"
        '[encoder]\nprefer = "libx264"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.setenv("CUTDESK_MCP_TOKEN", "".join(_LIVE_TOKEN_PARTS))
    from project import assets as assets_module
    monkeypatch.setattr(assets_module, "config", engine_config)
    engine_config.reload()
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(work))
    clip = media / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=25:d=1",
         "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=25:d=1",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-an", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", str(clip)], check=True, capture_output=True, timeout=60)
    import cutdesk_mcp.server as server_module
    from fastapi.testclient import TestClient
    yield {"client": TestClient(server_module.create_app()), "work": work,
           "media": media, "out": out, "clip": clip}
    engine_config.reload()


def _live_post(client, tool, payload):
    response = client.post(f"/tools/{tool}", json=payload, headers=_live_auth())
    assert response.status_code == 200, (tool, response.status_code, response.text)
    return response.json()["result"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                    reason="ffmpeg/ffprobe are needed to generate and probe a real asset")
def test_live_detect_and_split_at_scenes(scenes_live):
    live = scenes_live
    client = live["client"]
    _live_post(client, "create_project", {"name": "scenes-live", "preset": "shorts"})
    imported = _live_post(client, "import_asset", {"path": str(live["clip"])})
    asset_id = imported["asset_id"]
    detection = _live_post(client, "detect_scenes", {"asset_id": asset_id})
    assert len(detection["shots"]) >= 2
    assert detection["shots"][0]["start"] == 0.0
    added = _live_post(client, "add_clip", {"project_id": "scenes-live", "track": "video",
                                            "asset_id": asset_id, "in": 0.0, "out": 2.0, "at": 0.0})
    split = _live_post(client, "split_at_scenes", {"project_id": "scenes-live",
                                                  "clip_id": added["clip_id"]})
    assert split["splits"] >= 1
    assert split["saved"] is True
    from project import store
    saved = store.open_project("scenes-live", work_dir=live["work"])
    clips = [c for track in saved["tracks"] for c in track.get("clips", [])]
    assert len(clips) >= 2
    assert all(c.get("asset_ref") == asset_id for c in clips)
