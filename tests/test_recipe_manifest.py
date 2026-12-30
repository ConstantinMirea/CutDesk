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


def _tips_template(root):
    # tips-series-9x16 requires body_clips and music, plus a required
    # unrelated slot that must still be rejected when missing.
    manifest = {
        "name": "tips-series-9x16",
        "assets": {"outro": {"path": "outro-9x16.mp4"}},
        "clips": [], "overlays": [],
        "required_slots": ["body_clips", "music", "intro_title"],
    }
    (root / "outro-9x16.mp4").write_bytes(b"fake outro")
    (root / "tips-series-9x16.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _write_tips(tmp_path, work_dir, with_music=True, music_kind="music", name="tips-demo"):
    """Fixture copy of the MediaBot clips_only manifest shape (3 ordered clips)."""
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir(exist_ok=True)
    paths = []
    for idx in range(1, 4):
        p = assets_dir / "clip{}.mp4".format(idx)
        p.write_bytes("fake clip {}".format(idx).encode())
        paths.append(p)
    assets = [{"path": str(p), "kind": "clip", "width": 1080, "height": 1920, "duration": 2.0} for p in paths]
    manifest = {
        "schema": "mediabot.recipe.clips_only.v1",
        "output_mode": "clips_only",
        "recipe": "tips-series",
        "name": name,
        "canvas": {"width": 1080, "height": 1920, "fps": 30},
        "assets": assets,
        "shots": [
            {"t0": 0.0, "t1": 2.0, "frame": 0},
            {"t0": 2.0, "t1": 4.0, "frame": 1},
            {"t0": 4.0, "t1": 6.0, "frame": 2},
        ],
        "captions": [{"t": 0.0, "l1": "Tip", "l2": "one"}, {"t": 2.0, "l1": "Tip", "l2": "two"}],
        "content_s": 6.0,
        "ending": {"duration_s": 0.5},
        "specs": {"title": "Tips"}, "specs_status": "ready",
    }
    if with_music:
        music = assets_dir / "music.mp3"
        music.write_bytes(b"fake music")
        assets.append({"path": str(music), "kind": music_kind, "duration": 10.0})
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8-sig")
    return path


def test_tips_manifest_maps_clips_to_body_clips_without_manual_slot(tmp_path, work_dir, template_root):
    from engine.recipe_manifest import build_from_manifest

    _tips_template(template_root)
    result = build_from_manifest(str(_write_tips(tmp_path, work_dir)), template="tips-series-9x16",
                                work_dir=str(work_dir), slots={"intro_title": "Tips"})
    assert result["template"] == "tips-series-9x16"
    assert len(result["body_clips"]) == 3
    assert [c["tl_in"] for c in result["body_clips"]] == [0.0, 2.0, 4.0]
    assert [c["tl_out"] for c in result["body_clips"]] == [2.0, 4.0, 6.0]
    assert result["slots"]["body_clips"] == result["body_clips"]
    # Music taken from the manifest music asset (no explicit music_path).
    assert result["music"].endswith("music.mp3")
    project = store.open_project(result["project_id"], work_dir)
    video = next(t for t in project["tracks"] if t["kind"] == "video")
    assert [c["tl_in"] for c in video["clips"][:3]] == [0.0, 2.0, 4.0]
    music_tracks = [t for t in project["tracks"] if t["kind"] == "music"]
    assert len(music_tracks) == 1 and len(music_tracks[0]["clips"]) == 1


def test_explicit_music_path_takes_precedence_and_music_is_optional(tmp_path, work_dir, template_root):
    from engine.recipe_manifest import build_from_manifest

    _tips_template(template_root)
    explicit = tmp_path / "explicit.mp3"
    explicit.write_bytes(b"explicit")
    result = build_from_manifest(str(_write_tips(tmp_path, work_dir)), template="tips-series-9x16",
                                music_path=str(explicit), work_dir=str(work_dir), slots={"intro_title": "Tips"})
    assert result["music"] == str(explicit)
    # No music anywhere: still builds (template's required music is optional).
    # Distinct name: create_project rejects reusing an existing project id.
    result = build_from_manifest(str(_write_tips(tmp_path, work_dir, with_music=False, name="tips-no-music")), template="tips-series-9x16",
                                work_dir=str(work_dir), slots={"intro_title": "Tips"})
    assert result["music"] is None and len(result["body_clips"]) == 3


def test_missing_unrelated_required_slot_still_fails(tmp_path, work_dir, template_root):
    from engine.recipe_manifest import build_from_manifest

    _tips_template(template_root)
    with pytest.raises(ValueError, match="intro_title"):
        build_from_manifest(str(_write_tips(tmp_path, work_dir)), template="tips-series-9x16", work_dir=str(work_dir))


def test_handler_render_uses_reels_preset(tmp_path, work_dir, template_root, monkeypatch):
    import engine.render as engine_render
    from cutdesk_mcp.tools_recipe import _build_recipe_from_manifest

    _tips_template(template_root)
    calls = []
    monkeypatch.setattr(engine_render, "render", lambda project, preset: calls.append((project, preset)) or "job-123")
    response = _build_recipe_from_manifest({
        "manifest_path": str(_write_tips(tmp_path, work_dir)), "template": "tips-series-9x16",
        "project_name": "tips-handler", "render": True, "slots": {"intro_title": "Tips"},
    })
    assert response["result"]["job_id"] == "job-123"
    assert len(calls) == 1
    assert calls[0][1] is __import__("presets.platforms", fromlist=["get_preset"]).get_preset("reels")
    assert response["result"]["slots"]["body_clips"]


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
