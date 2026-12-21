import json
import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from project import history, model, store


def _london_tz():
    """Prefer real zoneinfo; fall back to history's rule when tzdata is absent."""
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo("Europe/London")
    except Exception:
        return history._LondonFallback()


@pytest.fixture()
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    return tmp_path


def _dir(tmp_path, name="demo"):
    return tmp_path / "projects" / name


def _clip(clip_id, src_in=0, src_out=2, tl_in=0, tl_out=2):
    return {"clip_id": clip_id, "asset_ref": "media/{}.mp4".format(clip_id),
            "src_in": src_in, "src_out": src_out, "tl_in": tl_in, "tl_out": tl_out}


def _load(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _make_v2(tmp_path, name="demo"):
    project = store.create_project(name, "shorts", tmp_path)
    model.add_track(project, "video", "video")
    model.add_clip(project, "video", _clip("one"))
    store.save_project(project, tmp_path)  # v2
    history.record_edit(_dir(tmp_path, name), "add_clip", {"clip_id": "one"}, agent="agent-1")
    return project


def _clips(project):
    return {clip["clip_id"]: clip for track in project["tracks"] for clip in track["clips"]}


def test_undo_restores_previous_version_clip_by_clip(work_dir):
    tmp_path = work_dir
    _make_v2(tmp_path)
    result = history.undo(_dir(tmp_path))

    assert result["result"] == {"version": 1, "changed": True}
    assert _clips(_load(_dir(tmp_path) / "current.json")) == _clips(_load(_dir(tmp_path) / "v1.json"))


def test_redo_after_new_edit_does_not_resurrect_truncated_branch(work_dir):
    tmp_path = work_dir
    project = _make_v2(tmp_path)
    history.undo(_dir(tmp_path))
    model.add_clip(project, "video", _clip("two", tl_in=2, tl_out=4))
    store.save_project(project, tmp_path)  # v3 from the still-in-memory v2 project
    history.record_edit(_dir(tmp_path), "add_clip", {"clip_id": "two"}, agent="agent-1")

    result = history.redo(_dir(tmp_path))

    assert result["result"]["changed"] is False
    assert result["result"]["version"] == 3
    assert _load(_dir(tmp_path) / "current.json")["version"] == 3


def test_truncated_versions_are_parked_not_deleted(work_dir):
    tmp_path = work_dir
    project = _make_v2(tmp_path)
    history.undo(_dir(tmp_path))
    model.add_clip(project, "video", _clip("two", tl_in=2, tl_out=4))
    store.save_project(project, tmp_path)
    history.record_edit(_dir(tmp_path), "add_clip", {"clip_id": "two"}, agent="agent-1")
    history.redo(_dir(tmp_path))

    assert (_dir(tmp_path) / "v2.json").is_file()


def test_snapshot_restore_round_trip(work_dir):
    tmp_path = work_dir
    store.create_project("demo", "shorts", tmp_path)
    history.snapshot(_dir(tmp_path), "cut1")
    project = store.open_project("demo", tmp_path)
    model.add_track(project, "video", "video")
    model.add_clip(project, "video", _clip("one"))
    store.save_project(project, tmp_path)  # v2, destructive edit

    result = history.restore_snapshot(_dir(tmp_path), "cut1")

    restored = _load(_dir(tmp_path) / "current.json")
    snapshot_version = _load(_dir(tmp_path) / "v1.json")
    assert result["result"]["version"] == 3
    snapshot_version["version"] = 3
    assert restored == snapshot_version
    assert (_dir(tmp_path) / "v3.json").is_file()


def test_diff_versions_catches_every_change_kind(work_dir):
    tmp_path = work_dir
    project = store.create_project("demo", "shorts", tmp_path)
    model.add_track(project, "video", "video")
    model.add_track(project, "audio", "audio")
    model.add_clip(project, "video", _clip("keep"))
    model.add_clip(project, "video", _clip("removed", tl_in=2, tl_out=4))
    model.add_clip(project, "video", _clip("moved", tl_in=4, tl_out=6))
    model.add_clip(project, "video", _clip("trimmed", tl_in=6, tl_out=8))
    store.save_project(project, tmp_path)  # v2
    project = store.open_project("demo", tmp_path)
    project["preset"] = "longform"
    model.add_overlay(project, {"overlay_id": "logo", "asset_ref": "media/logo.png",
                                "in": 0, "out": 2, "transform": {}})
    project["tracks"][0]["clips"] = [
        clip for clip in project["tracks"][0]["clips"] if clip["clip_id"] != "removed"]
    for clip in project["tracks"][0]["clips"]:
        if clip["clip_id"] == "moved":
            clip["tl_in"] = 10
            clip["tl_out"] = 12
        if clip["clip_id"] == "trimmed":
            clip["src_out"] = 4
    model.add_clip(project, "video", _clip("added", tl_in=12, tl_out=14))
    store.save_project(project, tmp_path)  # v3

    outcome = history.diff_versions(_dir(tmp_path), 2, 3)
    result = outcome["result"]

    assert result["added"] == ["added"]
    assert result["removed"] == ["removed"]
    assert result["moved"] == ["moved"]
    assert result["trimmed"] == ["trimmed"]
    assert result["settings_changed"]
    summary = outcome["summary"]
    for word in ("Added", "Removed", "Moved", "Trimmed", "Settings"):
        assert word in summary


def test_changelog_line_carries_agent_and_uk_time(work_dir):
    tmp_path = work_dir
    _make_v2(tmp_path)
    from cutdesk_mcp.tools import _build_registry

    _, handler = _build_registry()["undo"]
    handler({"project_id": "demo", "agent": "agent-7", "dry_run": False})

    lines = (_dir(tmp_path) / "changelog.jsonl").read_text(encoding="utf-8").strip().splitlines()
    last = json.loads(lines[-1])
    assert last["agent"] == "agent-7"
    assert last["tool"] == "undo"
    assert set(last) == {"version", "tool", "args", "agent", "time", "note"}
    parsed = datetime.fromisoformat(last["time"])
    assert parsed.tzinfo is not None and parsed.utcoffset() is not None
    assert parsed.tzinfo.key == "Europe/London" if hasattr(parsed.tzinfo, "key") else True
    assert parsed.utcoffset() == datetime.now(_london_tz()).utcoffset()


def test_undo_at_v1_is_noop_with_note(work_dir):
    tmp_path = work_dir
    store.create_project("demo", "shorts", tmp_path)
    history.record_edit(_dir(tmp_path), "create_project", {}, agent="agent-1")

    result = history.undo(_dir(tmp_path))

    assert result["result"] == {"version": 1, "changed": False}
    assert "Already at version 1" in result["note"]
    assert _load(_dir(tmp_path) / "current.json")["version"] == 1


def test_missing_history_file_gives_clear_error(work_dir):
    tmp_path = work_dir
    store.create_project("demo", "shorts", tmp_path)

    with pytest.raises(ValueError, match="No history.json"):
        history.undo(_dir(tmp_path))


def test_write_tools_dry_run_mutates_nothing(work_dir):
    tmp_path = work_dir
    store.create_project("demo", "shorts", tmp_path)
    from cutdesk_mcp.tools import _build_registry

    _, handler = _build_registry()["snapshot"]
    outcome = handler({"project_id": "demo", "label": "cut1", "dry_run": True})

    assert outcome["result"]["dry_run"] is True
    assert not (_dir(tmp_path) / "history.json").exists()
    assert not (_dir(tmp_path) / "changelog.jsonl").exists()


def test_all_agent_tools_have_descriptions():
    from cutdesk_mcp.tools import _build_registry

    tools = _build_registry()
    for name in ("undo", "redo", "snapshot", "restore_snapshot", "diff_versions", "get_changelog"):
        assert name in tools
        assert isinstance(tools[name][0].get("description"), str)
        assert tools[name][0]["description"]
