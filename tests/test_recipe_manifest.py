"""C552: tests for engine.recipe_manifest.build_from_manifest (no GPU, no render)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import engine.config
from project import store


@pytest.fixture()
def work_dir(tmp_path, monkeypatch):
    work = tmp_path / "work"
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(work))
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(work))
    monkeypatch.setattr(engine.config, "work_dir", lambda: work)
    return work


@pytest.fixture()
def template_root(tmp_path, monkeypatch):
    root = tmp_path / "templates"
    root.mkdir()
    monkeypatch.setattr(
        engine.config, "get_config",
        lambda: {"resources": {"template_dirs": [str(root)]}},
    )
    return root


def _howto_template(root, name="howto-9x16.json"):
    (root / "outro-9x16.mp4").write_bytes(b"fake outro")
    manifest = {
        "name": "howto-9x16",
        "assets": {"outro": {"path": "outro-9x16.mp4"}},
        "clips": [],
        "overlays": [],
    }
    (root / name).write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _write_howto(tmp_path, work_dir):
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    frame1 = assets_dir / "frame1.png"
    frame1.write_bytes(b"fake frame 1")
    frame2 = assets_dir / "frame2.png"
    frame2.write_bytes(b"fake frame 2")
    clip1 = assets_dir / "clip1.mp4"
    clip1.write_bytes(b"fake clip 1")
    manifest = {
        "schema": "mediabot.recipe.clips_only.v1",
        "output_mode": "clips_only",
        "recipe": "howto",
        "name": "howto-demo",
        "canvas": {"width": 1080, "height": 1920, "fps": 30},
        "assets": [
            {"path": str(frame1), "kind": "frame", "width": 1280, "height": 704, "duration": 1.6},
            {"path": str(frame2), "kind": "frame", "width": 1280, "height": 704, "duration": 1.6},
            {"path": str(clip1), "kind": "clip", "width": 1280, "height": 704, "duration": 1.8},
        ],
        "beat_source": "test", "bpm": 120, "beats": [0.0, 1.6, 3.2],
        "shots": [
            {"t0": 0.0, "t1": 1.6, "frame": 0},
            {"t0": 1.6, "t1": 3.2, "frame": 1},
            {"t0": 3.2, "t1": 5.0, "frame": 2},
        ],
        "captions": [
            {"t": 0.0, "l1": "Do it", "l2": "first"},
            {"t": 2.5, "l1": "Then", "l2": "this"},
        ],
        "body_shots": [], "hero": {}, "content_s": 5.0,
        "ending": {"duration_s": 0.5},
        "specs": {"title": "How to"}, "specs_status": "ready",
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8-sig")
    return path


def test_howto_manifest_builds_project_with_shots_and_outro(tmp_path, work_dir, template_root):
    from engine.recipe_manifest import build_from_manifest

    _howto_template(template_root)
    manifest_path = _write_howto(tmp_path, work_dir)
    result = build_from_manifest(str(manifest_path), work_dir=str(work_dir))
    assert result["project_id"] == "howto-demo"
    assert result["template"] == "howto-9x16"
    assert result["duration_s"] == pytest.approx(5.5)
    assert len(result["shots"]) == 3
    assert len(result["captions"]) == 2
    assert result["outro"]["count"] == 1

    project = store.open_project(result["project_id"], work_dir)
    video = next(t for t in project["tracks"] if t["kind"] == "video")
    clips = video["clips"]
    assert len(clips) == 4
    body_clips = clips[:-1]
    outro_clips = len(clips) - len(body_clips) if clips[-1].get("kind") == "outro" else 0
    assert len(body_clips) == 3 and outro_clips == 1
    assert [clip["tl_in"] for clip in body_clips] == [0.0, 1.6, 3.2]
    assert body_clips[0]["kind"] == "still" and body_clips[0]["fit"]["mode"] == "crop"
    assert clips[-1]["tl_in"] == 5.0
    loudness = project["render_settings"]["loudness"]["target_integrated_lufs"]
    assert loudness == -14


def test_wrong_schema_is_rejected(tmp_path, work_dir):
    from engine.recipe_manifest import build_from_manifest

    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"schema": "mediabot.other.v2", "recipe": "howto", "name": "bad"}),
                    encoding="utf-8")
    with pytest.raises(ValueError) as excinfo:
        build_from_manifest(str(path), work_dir=str(work_dir))
    assert "mediabot.other.v2" in str(excinfo.value)


def test_tool_registered():
    import cutdesk_mcp.tools

    assert "build_recipe_from_manifest" in cutdesk_mcp.tools.TOOLS
    schema, handler = cutdesk_mcp.tools.TOOLS["build_recipe_from_manifest"]
    assert "manifest_path" in schema.get("required", [])
    assert callable(handler)
    assert "build_recipe_from_manifest" in cutdesk_mcp.tools.WRITE_TOOLS


def test_overclockers_manifest_places_hero(tmp_path, work_dir, template_root):
    from engine.recipe_manifest import build_from_manifest

    _howto_template(template_root, name="overclockers-9x16.json")
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    frame = assets_dir / "frame.png"
    frame.write_bytes(b"fake frame")
    hero = assets_dir / "hero_cutout.png"
    hero.write_bytes(b"fake hero cutout")
    manifest = {
        "schema": "mediabot.recipe.clips_only.v1",
        "output_mode": "clips_only",
        "recipe": "overclockers",
        "name": "overclockers-demo",
        "canvas": {"width": 1080, "height": 1920, "fps": 30},
        "assets": [
            {"path": str(frame), "kind": "frame", "width": 1280, "height": 704, "duration": 2.0},
            {"path": str(hero), "kind": "hero_cutout", "width": 640, "height": 1280, "duration": 2.0},
        ],
        "shots": [{"t0": 0.0, "t1": 2.0, "frame": 0,
                   "crop_start": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                   "crop_end": {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8}}],
        "captions": [],
        "body_shots": [{"t0": 0.0, "t1": 2.0, "frame": 0,
                        "crop_start": {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
                        "crop_end": {"x": 0.1, "y": 0.1, "w": 0.8, "h": 0.8}}],
        "hero": {"t0": 0.5, "t1": 1.5},
        "content_s": 2.0,
        "ending": {"duration_s": 0.5},
        "specs": {}, "specs_status": "ready",
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    result = build_from_manifest(str(path), work_dir=str(work_dir))
    assert result["template"] == "overclockers-9x16"
    project = store.open_project(result["project_id"], work_dir)
    heroes = [o for o in project["overlays"] if o["overlay_id"] == "hero-cutout"]
    assert len(heroes) == 1
    assert heroes[0]["in"] == 0.5 and heroes[0]["out"] == 1.5
