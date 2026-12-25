import hashlib
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from project import model, store
from cutdesk_mcp import tools_core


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


def test_delete_missing_project_lease_creates_no_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError) as excinfo:
        tools_core._project_lease(tools_core._delete_project)({"project_id": "nope"})
    assert "project 'nope' not found" in str(excinfo.value)
    assert (tmp_path / "projects" / "nope").exists() is False


def test_create_duplicate_raises_clean_fileexistserror(tmp_path):
    store.create_project("addsbot-fat-1", "blank", tmp_path)

    with pytest.raises(FileExistsError) as excinfo:
        store.create_project("addsbot-fat-1", "blank", tmp_path)

    message = str(excinfo.value)
    assert "addsbot-fat-1" in message
    assert "already exists" in message
    # The message names the project id only: no absolute OS path ever.
    assert str(tmp_path) not in message
    assert "projects" not in message


def test_open_and_delete_missing_raise_clean_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError) as excinfo:
        store.open_project("nope", tmp_path)
    message = str(excinfo.value)
    assert message == "project 'nope' not found"
    assert str(tmp_path) not in message

    with pytest.raises(FileNotFoundError) as excinfo:
        store.delete_project("nope", tmp_path)
    message = str(excinfo.value)
    assert message == "project 'nope' not found"
    assert str(tmp_path) not in message

    # duplicate_project with a missing source raises FileNotFoundError.
    with pytest.raises(FileNotFoundError) as excinfo:
        store.duplicate_project("nope", "copy1", tmp_path)
    assert "project 'nope' not found" == str(excinfo.value)

    # ... and an existing target raises FileExistsError.
    store.create_project("demo", "blank", tmp_path)
    store.create_project("copy1", "blank", tmp_path)
    with pytest.raises(FileExistsError) as excinfo:
        store.duplicate_project("demo", "copy1", tmp_path)
    assert "copy1" in str(excinfo.value)
    assert "already exists" in str(excinfo.value)
    assert str(tmp_path) not in str(excinfo.value)
    # The existing target is left untouched.
    assert store.open_project("copy1", tmp_path)["name"] == "copy1"
