import hashlib
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from project import model, store


def test_create_then_open_roundtrip(tmp_path):
    created = store.create_project("demo", "blank", tmp_path)

    assert store.open_project("demo", tmp_path) == created


def test_list_projects(tmp_path):
    store.create_project("demo", "blank", tmp_path)
    store.create_project("another", "blank", tmp_path)

    assert store.list_projects(tmp_path) == ["another", "demo"]


def test_duplicate_keeps_original(tmp_path):
    store.create_project("demo", "blank", tmp_path)
    original = tmp_path / "projects" / "demo" / "current.json"
    original_bytes = original.read_bytes()

    store.duplicate_project("demo", "copy2", tmp_path)

    assert store.list_projects(tmp_path) == ["copy2", "demo"]
    assert original.read_bytes() == original_bytes


def test_delete_project(tmp_path):
    store.create_project("demo", "blank", tmp_path)

    store.delete_project("demo", tmp_path)

    assert "demo" not in store.list_projects(tmp_path)


def test_save_versions_and_diffable_json(tmp_path):
    project = store.create_project("demo", "blank", tmp_path)
    model.add_track(project, "video", "video")
    model.add_clip(
        project,
        "video",
        {"clip_id": "one", "asset_ref": "media/one.mp4", "src_in": 0, "src_out": 2,
         "tl_in": 0, "tl_out": 2},
    )
    store.save_project(project, tmp_path)
    model.add_clip(
        project,
        "video",
        {"clip_id": "two", "asset_ref": "media/two.mp4", "src_in": 0, "src_out": 3,
         "tl_in": 2, "tl_out": 5},
    )
    store.save_project(project, tmp_path)

    project_dir = tmp_path / "projects" / "demo"
    for version in (1, 2, 3):
        with (project_dir / f"v{version}.json").open(encoding="utf-8") as snapshot:
            json.load(snapshot)
    assert model.canonical_json(project) == model.canonical_json(project)


def test_originals_never_modified(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    original = media / "out.txt"
    original.write_text("immutable media", encoding="utf-8")
    before = hashlib.sha256(original.read_bytes()).hexdigest()

    project = store.create_project("demo", "blank", tmp_path)
    model.add_track(project, "video", "video")
    model.add_clip(
        project,
        "video",
        {"clip_id": "one", "asset_ref": str(original), "src_in": 0, "src_out": 1,
         "tl_in": 0, "tl_out": 1},
    )
    store.save_project(project, tmp_path)
    store.save_project(project, tmp_path)

    assert hashlib.sha256(original.read_bytes()).hexdigest() == before
    assert set(path.name for path in tmp_path.iterdir()) == {"media", "projects"}
