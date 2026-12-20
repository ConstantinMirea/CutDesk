"""A1739: timeline persistence bridge and readable summary tests (hermetic)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cutdesk_mcp import tools_core
from project import model, store
from timeline.edits import TimelineProject


@pytest.fixture(autouse=True)
def _isolate_work_dir(tmp_path, monkeypatch):
    """Keep every project read/write inside tmp_path (hermetic, spec-sanctioned).

    The store functions resolve their default work dir at call time, so
    monkeypatching store.DEFAULT_WORK_DIR also redirects the MCP write tools,
    which call the store without an explicit work_dir. Migration of legacy
    projects happens inside the real store.open_project (model.migrate_project),
    so nothing here patches it.
    """
    real_create = store.create_project
    real_save = store.save_project

    def create_project(name, preset, work_dir=None):
        if work_dir is None:
            work_dir = str(tmp_path)
        return real_create(name, preset, work_dir)

    def save_project(project, work_dir=None):
        if work_dir is None:
            work_dir = str(tmp_path)
        return real_save(project, work_dir)

    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(store, "create_project", create_project)
    monkeypatch.setattr(store, "save_project", save_project)
    yield


def test_from_project_to_project_roundtrip():
    project = model.new_project("rt", "shorts")
    model.add_track(project, "video", "video")
    model.add_track(project, "audio", "audio")
    model.add_track(project, "overlay", "overlay")
    model.add_clip(
        project,
        "video",
        {"clip_id": "c1", "asset_ref": "media/one.mp4", "src_in": 0.0, "src_out": 5.0,
         "tl_in": 0.0, "tl_out": 5.0},
    )
    model.add_clip(
        project,
        "audio",
        {"clip_id": "c2", "asset_ref": "media/two.mp4", "src_in": 1.0, "src_out": 3.0,
         "tl_in": 2.0, "tl_out": 4.0},
    )
    before = json.loads(json.dumps(project))

    timeline = TimelineProject.from_project(project)
    assert timeline.tracks[0]["id"] == "video"
    assert timeline.tracks[0]["clips"][0]["id"] == "c1"
    assert timeline.tracks[1]["clips"][0]["asset_id"] == "media/two.mp4"

    restored = json.loads(json.dumps(before))
    roundtripped = timeline.to_project(restored)
    assert roundtripped["tracks"] == project["tracks"]
    assert roundtripped["asset_refs"] == project["asset_refs"]
    assert roundtripped["version"] == project["version"]
    assert roundtripped["name"] == project["name"]


def test_add_track_scaffold():
    project = model.new_project("scaffold", "shorts")
    model.add_track(project, "video", "video")
    model.add_track(project, "audio", "audio")
    model.add_track(project, "overlay", "overlay")
    model.add_clip(
        project,
        "video",
        {"clip_id": "c1", "asset_ref": "media/one.mp4", "src_in": 0.0, "src_out": 2.0,
         "tl_in": 0.0, "tl_out": 2.0},
    )

    timeline = TimelineProject.from_project(project)
    with pytest.raises(ValueError):
        timeline.add_track("video", "video")

    timeline.add_track("video2", "video")
    timeline.add_track("audio2", "audio")
    timeline.add_clip("video2", "media/two.mp4", 0.0, 1.0, 3.0)

    store.save_project(timeline.to_project(project))
    reopened = store.open_project("scaffold")
    ids = [track["track_id"] for track in reopened["tracks"]]
    assert "video2" in ids and "audio2" in ids


def test_mcp_add_clip_persists_across_reopen():
    tools_core._create_project({"name": "demo"})
    tools_core._add_clip(
        {
            "project_id": "demo",
            "track": "video",
            "asset_id": "media/one.mp4",
            "in": 0,
            "out": 5,
            "at": 0,
        }
    )
    reopened = store.open_project("demo")
    video_track = next(track for track in reopened["tracks"] if track["track_id"] == "video")
    assert video_track["clips"] == [
        {"clip_id": "clip-1", "asset_ref": "media/one.mp4", "src_in": 0.0, "src_out": 5.0,
         "tl_in": 0.0, "tl_out": 5.0}
    ]
    assert reopened["version"] == 2


def test_mcp_trim_persists_across_reopen():
    tools_core._create_project({"name": "demo"})
    added = tools_core._add_clip(
        {
            "project_id": "demo",
            "track": "video",
            "asset_id": "media/one.mp4",
            "in": 0,
            "out": 5,
            "at": 0,
        }
    )
    clip_id = added["result"]["clip_id"]
    tools_core._trim({"project_id": "demo", "clip_id": clip_id, "in": 1, "out": 4})
    reopened = store.open_project("demo")
    video_track = next(track for track in reopened["tracks"] if track["track_id"] == "video")
    assert video_track["clips"] == [
        {"clip_id": clip_id, "asset_ref": "media/one.mp4", "src_in": 1.0, "src_out": 4.0,
         "tl_in": 0.0, "tl_out": 3.0}
    ]
    assert reopened["version"] == 3


def test_dry_run_writes_nothing():
    tools_core._create_project({"name": "demo"})
    added = tools_core._add_clip(
        {
            "project_id": "demo",
            "track": "video",
            "asset_id": "media/one.mp4",
            "in": 0,
            "out": 5,
            "at": 0,
        }
    )
    clip_id = added["result"]["clip_id"]
    project_dir = Path(store.DEFAULT_WORK_DIR) / "projects" / "demo"
    current = project_dir / "current.json"
    before_bytes = current.read_bytes()
    versions_before = sorted(p.name for p in project_dir.iterdir())

    result = tools_core._trim({"project_id": "demo", "clip_id": clip_id, "in": 1, "out": 4,
                               "dry_run": True})
    assert result["result"]["dry_run"] is True

    assert current.read_bytes() == before_bytes
    assert store.open_project("demo")["version"] == 2
    assert sorted(p.name for p in project_dir.iterdir()) == versions_before


def test_summary_is_readable_and_flags_overlap():
    project = model.new_project("overlap", "shorts")
    model.add_track(project, "video", "video")
    model.add_clip(
        project,
        "video",
        {"clip_id": "c1", "asset_ref": "media/one.mp4", "src_in": 0.0, "src_out": 5.0,
         "tl_in": 0.0, "tl_out": 5.0},
    )
    model.add_clip(
        project,
        "video",
        {"clip_id": "c2",
         "asset_ref": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
         "src_in": 1.0, "src_out": 4.0, "tl_in": 3.0, "tl_out": 6.0},
    )
    project["version"] = 2

    timeline = TimelineProject.from_project(project)
    assert timeline.get_timeline()["summary"].splitlines() == [
        "1080x1920 edl v2",
        "video | one.mp4 | src 00:00.000-00:05.000 | tl 00:00.000-00:05.000 | OVERLAP",
        "video | 01234567 | src 00:01.000-00:04.000 | tl 00:03.000-00:06.000 | OVERLAP",
        "total 00:06.000",
    ]


def test_open_migrates_legacy_project(tmp_path):
    project = model.new_project("legacy", "shorts")
    model.add_track(project, "video", "video")
    model.add_clip(
        project,
        "video",
        {"clip_id": "c1", "asset_ref": "media/one.mp4", "src_in": 0.0, "src_out": 2.0,
         "tl_in": 0.0, "tl_out": 2.0},
    )
    model.bump_version(project)
    legacy = json.loads(json.dumps(project))
    del legacy["schema_version"]
    del legacy["render_settings"]
    version = legacy["version"]

    project_dir = tmp_path / "projects" / "legacy"
    project_dir.mkdir(parents=True)
    (project_dir / "current.json").write_text(
        model.canonical_json(legacy), encoding="utf-8"
    )

    reopened = store.open_project("legacy")
    assert reopened["schema_version"] == 1
    assert reopened["render_settings"] == {}
    assert reopened["version"] == version
    assert reopened["tracks"][0]["clips"][0]["clip_id"] == "c1"


def test_render_settings_validated():
    project = model.new_project("settings", "shorts")
    project["render_settings"] = {
        "overlay": True,
        "duck": 0.8,
        "loudness": -16.0,
        "captions": "auto",
        "fit": "cover",
    }
    model.validate_project(project)

    project["render_settings"]["bogus"] = 1
    with pytest.raises(ValueError, match="bogus"):
        model.validate_project(project)


def test_render_empty_project_errors():
    tools_core._create_project({"name": "empty"})
    with pytest.raises(ValueError, match="has no clips"):
        tools_core._render({"project_id": "empty", "preset": "shorts"})


def test_mcp_add_clip_after_reload_returns_unique_ids():
    tools_core._create_project({"name": "reloads"})
    first = tools_core._add_clip({"project_id": "reloads", "track": "video",
                                  "asset_id": "media/one.mp4", "in": 0, "out": 5, "at": 0})
    assert first["result"]["clip_id"] == "clip-1"
    # Each MCP call reloads from disk; the second must not reuse clip-1.
    second = tools_core._add_clip({"project_id": "reloads", "track": "voice",
                                   "asset_id": "media/two.wav", "in": 0, "out": 3, "at": 0})
    assert second["result"]["clip_id"] == "clip-2"
    reopened = store.open_project("reloads")
    ids = [clip["clip_id"] for track in reopened["tracks"] for clip in track["clips"]]
    assert ids == ["clip-1", "clip-2"]


def test_mcp_add_clip_past_seeded_ids_across_tracks():
    project = model.new_project("seeded", "shorts")
    model.add_track(project, "video", "video")
    model.add_track(project, "voice", "voice")
    model.add_track(project, "music", "music")
    for track_id, clip_id in (("video", "clip-1"), ("voice", "clip-2"), ("music", "clip-3")):
        model.add_clip(project, track_id, {"clip_id": clip_id, "asset_ref": "media/one.mp4",
                                           "src_in": 0.0, "src_out": 5.0, "tl_in": 0.0, "tl_out": 5.0})
    store.save_project(project)
    added = tools_core._add_clip({"project_id": "seeded", "track": "video",
                                  "asset_id": "media/two.mp4", "in": 0, "out": 2, "at": 5})
    assert added["result"]["clip_id"] == "clip-4"

