"""A1916: tests for parameterised recipes (project.recipes + MCP handlers)."""

from __future__ import annotations

import hashlib
import json

import pytest

from project import assets, recipes, store


def _make_asset(tmp_path, name, content):
    media = tmp_path / "media" / name
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(content)
    asset_id = hashlib.sha256(content).hexdigest()
    return asset_id, media


def _write_registry(tmp_path, entries):
    """entries: asset_id -> media Path. Real assets/index.json shape."""
    folder = tmp_path / "assets"
    folder.mkdir(parents=True, exist_ok=True)
    index = {}
    for asset_id, media in entries.items():
        index[asset_id] = {
            "path": str(media.resolve()),
            "probe": {"sha256": asset_id, "duration": 2.0},
        }
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return index


def _seed_params(intro, outro):
    return {
        "slots": [
            {"id": "intro", "type": "locked", "asset_ref": intro},
            {"id": "clips", "type": "variable", "min": 1},
            {"id": "outro", "type": "locked", "asset_ref": outro},
        ],
        "settings": {"captions": True, "loudness": -14, "preset": "youtube-1080"},
    }


def _seed_setup(tmp_path, monkeypatch):
    intro, intro_path = _make_asset(tmp_path, "intro.bin", b"intro-bytes")
    clips = []
    clip_paths = []
    for idx in range(3):
        asset_id, path = _make_asset(tmp_path, "clip{}.bin".format(idx + 1), "clip-{}-bytes".format(idx + 1).encode())
        clips.append(asset_id)
        clip_paths.append(path)
    outro, outro_path = _make_asset(tmp_path, "outro.bin", b"outro-bytes")
    _write_registry(tmp_path, {intro: intro_path, outro: outro_path, **dict(zip(clips, clip_paths))})
    recipes.save_recipe({}, recipes.SEED_RECIPE_NAME, _seed_params(intro, outro), work_dir=tmp_path)
    monkeypatch.setattr(recipes.engine_render, "render", lambda project, preset: "job-test-1")
    return intro, clips, outro


def test_save_recipe_writes_json_under_work_dir_not_repo(tmp_path):
    intro, _ = _make_asset(tmp_path, "intro.bin", b"intro-bytes")
    outro, _ = _make_asset(tmp_path, "outro.bin", b"outro-bytes")
    params = _seed_params(intro, outro)
    saved = recipes.save_recipe({}, recipes.SEED_RECIPE_NAME, params, work_dir=tmp_path)
    path = tmp_path / "recipes" / "b-b-tech-talk-episode.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["name"] == recipes.SEED_RECIPE_NAME
    assert data["slots"] == params["slots"]
    assert data["settings"] == params["settings"]
    assert saved == data


def test_run_recipe_binds_all_variable_clips_in_order(tmp_path, monkeypatch):
    intro, clips, outro = _seed_setup(tmp_path, monkeypatch)
    result = recipes.run_recipe(
        recipes.SEED_RECIPE_NAME, {"clips": clips}, work_dir=tmp_path
    )
    assert set(result) == {"project_id", "job_id"}
    assert result["job_id"] == "job-test-1"
    project = store.open_project(result["project_id"], work_dir=tmp_path)
    assert project["preset"] == "youtube-1080"
    tracks = {track["track_id"]: track for track in project["tracks"]}
    refs = [clip["asset_ref"] for clip in tracks["video"]["clips"]]
    assert refs == [intro, *clips, outro]
    assert project["render_settings"]["loudness"]["target_integrated_lufs"] == -14.0
    assert project["render_settings"]["captions"]["enabled"] is True


def test_run_recipe_rejects_zero_clips(tmp_path, monkeypatch):
    _seed_setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="variable slot 'clips'.*at least 1"):
        recipes.run_recipe(recipes.SEED_RECIPE_NAME, {"clips": []}, work_dir=tmp_path)
    assert store.list_projects(work_dir=tmp_path) == []


def test_run_recipe_locked_asset_missing_fails_naming_asset(tmp_path, monkeypatch):
    intro, clips, outro = _seed_setup(tmp_path, monkeypatch)
    registry = assets.load_registry(tmp_path)
    intro_path = registry[intro]["path"]
    import os

    os.unlink(intro_path)
    with pytest.raises(ValueError) as excinfo:
        recipes.run_recipe(recipes.SEED_RECIPE_NAME, {"clips": clips}, work_dir=tmp_path)
    assert intro in str(excinfo.value)
    assert store.list_projects(work_dir=tmp_path) == []


def test_run_recipe_locked_asset_changed_sha_fails_naming_asset(tmp_path, monkeypatch):
    intro, clips, outro = _seed_setup(tmp_path, monkeypatch)
    registry = assets.load_registry(tmp_path)
    with open(registry[intro]["path"], "wb") as handle:
        handle.write(b"tampered-bytes")
    with pytest.raises(ValueError) as excinfo:
        recipes.run_recipe(recipes.SEED_RECIPE_NAME, {"clips": clips}, work_dir=tmp_path)
    assert intro in str(excinfo.value)
    assert "changed" in str(excinfo.value)
    assert store.list_projects(work_dir=tmp_path) == []


def test_run_recipe_surfaces_render_error(tmp_path, monkeypatch):
    intro, clips, outro = _seed_setup(tmp_path, monkeypatch)

    def _boom(project, preset):
        raise RuntimeError("render job failed: simulated ffmpeg error")

    monkeypatch.setattr(recipes.engine_render, "render", _boom)
    with pytest.raises(RuntimeError, match="render job failed: simulated ffmpeg error"):
        recipes.run_recipe(recipes.SEED_RECIPE_NAME, {"clips": clips}, work_dir=tmp_path)


def test_seed_recipe_slots_settings_and_mcp_tools(tmp_path, monkeypatch):
    intro, _ = _make_asset(tmp_path, "intro.bin", b"intro-bytes")
    outro, _ = _make_asset(tmp_path, "outro.bin", b"outro-bytes")
    monkeypatch.setattr(
        recipes.engine_config,
        "get_config",
        lambda: {"recipes": {"bb_tech_talk": {"intro": intro, "outro": outro}}},
    )
    recipe = recipes.ensure_seed_recipe(work_dir=tmp_path)
    assert recipe["slots"] == [
        {"id": "intro", "type": "locked", "asset_ref": intro},
        {"id": "clips", "type": "variable", "min": 1},
        {"id": "outro", "type": "locked", "asset_ref": outro},
    ]
    assert recipe["settings"] == {"captions": True, "loudness": -14, "preset": "youtube-1080"}

    from cutdesk_mcp.tools import _build_registry

    tools = _build_registry()
    for name in ("save_recipe", "run_recipe"):
        assert name in tools
        schema, handler = tools[name]
        assert isinstance(schema.get("description"), str) and schema["description"]
        assert schema.get("type") == "object"
        assert schema["properties"].get("dry_run", {}).get("type") == "boolean"
        assert callable(handler)
    save_schema, save_handler = tools["save_recipe"]
    run_schema, run_handler = tools["run_recipe"]
    dry_save = save_handler(
        {"project_id": "p1", "name": "Dry Recipe", "params": {}, "dry_run": True}
    )
    assert dry_save["result"].get("dry_run") is True
    assert "dry run" in dry_save["note"]
    dry_run = run_handler({"name": recipes.SEED_RECIPE_NAME, "dry_run": True})
    assert dry_run["result"].get("dry_run") is True
    assert "dry run" in dry_run["note"]
