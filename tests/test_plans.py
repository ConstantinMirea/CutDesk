import json
import os
import sys
from datetime import datetime, timedelta, timezone
from urllib import error as urllib_error

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cutdesk_mcp import tools_agent
from project import plans, store


@pytest.fixture()
def work_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    return tmp_path


def _dir(tmp_path, name="demo"):
    return tmp_path / "projects" / name


def _write_index(tmp_path, entries):
    folder = tmp_path / "assets"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.json").write_text(json.dumps(entries), encoding="utf-8")
    return entries


def _entries():
    return {
        "asset-late": {"path": "/media/late.mp4", "probe": {"sha256": "asset-late", "duration": 2.0},
                       "imported_at": "2026-01-02T00:00:00+00:00"},
        "asset-early": {"path": "/media/early.mp4", "probe": {"sha256": "asset-early", "duration": 3.0},
                        "imported_at": "2026-01-01T00:00:00+00:00"},
    }


def _setup(tmp_path):
    store.create_project("demo", "shorts", tmp_path)
    _write_index(tmp_path, _entries())
    return _dir(tmp_path)


def _load(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _clips(project):
    return [clip for track in project["tracks"] for clip in track["clips"]]


def test_create_plan_orders_by_imported_at_and_reports_expiry(work_dir):
    project_dir = _setup(work_dir)
    plan = plans.create_plan(project_dir, "make a cut", ["asset-late", "asset-early"], preset="shorts")

    assert plan["plan_id"]
    assert [op["asset_id"] for op in plan["ops"]] == ["asset-early", "asset-late"]
    assert all(op["op"] == "add_clip" for op in plan["ops"])
    assert plan["asset_ids"] == ["asset-early", "asset-late"]
    assert plan["preview"] == ["asset-early", "asset-late"]
    assert plan["preset"] == "shorts"
    assert "make a cut" in plan["summary"] and "2" in plan["summary"]
    assert datetime.fromisoformat(plan["expires_at"]) - datetime.fromisoformat(plan["created_at"]) == timedelta(hours=24)
    assert _load(project_dir / "plans.json")["plans"][plan["plan_id"]]["goal"] == "make a cut"


def test_apply_plan_applies_all_ops_and_reports_count(work_dir):
    project_dir = _setup(work_dir)
    plan = plans.create_plan(project_dir, "make a cut", ["asset-late", "asset-early"])

    result = plans.apply_plan(project_dir, plan["plan_id"])

    assert result["result"]["applied"] == 2
    assert result["applied"] == 2
    assert result["result"]["plan_id"] == plan["plan_id"]
    current = _load(project_dir / "current.json")
    assert [clip["asset_ref"] for clip in _clips(current)] == ["asset-early", "asset-late"]
    assert result["version"] == current["version"]


def test_apply_plan_rejects_expired_plan(work_dir):
    project_dir = _setup(work_dir)
    plan = plans.create_plan(project_dir, "make a cut", ["asset-early"])
    data = _load(project_dir / "plans.json")
    data["plans"][plan["plan_id"]]["expires_at"] = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    (project_dir / "plans.json").write_text(json.dumps(data), encoding="utf-8")
    before = _load(project_dir / "current.json")

    with pytest.raises(ValueError, match="expired"):
        plans.apply_plan(project_dir, plan["plan_id"])

    assert _load(project_dir / "current.json") == before


def test_apply_plan_rejects_deleted_asset_and_changes_nothing(work_dir):
    project_dir = _setup(work_dir)
    plan = plans.create_plan(project_dir, "make a cut", ["asset-late", "asset-early"])
    entries = _entries()
    del entries["asset-late"]
    _write_index(work_dir, entries)
    before = _load(project_dir / "current.json")

    with pytest.raises(ValueError, match="asset-late"):
        plans.apply_plan(project_dir, plan["plan_id"])

    assert _load(project_dir / "current.json") == before


def test_apply_plan_rolls_back_on_op_failure(work_dir, monkeypatch):
    project_dir = _setup(work_dir)
    plan = plans.create_plan(project_dir, "make a cut", ["asset-late", "asset-early"])
    before = _load(project_dir / "current.json")
    real_apply = plans._apply_op
    calls = {"count": 0}

    def flaky(project, op):
        calls["count"] += 1
        if calls["count"] == 2:
            raise ValueError("forced failure on second op")
        return real_apply(project, op)

    monkeypatch.setattr(plans, "_apply_op", flaky)

    with pytest.raises(ValueError, match="op index 1"):
        plans.apply_plan(project_dir, plan["plan_id"])

    restored = _load(project_dir / "current.json")
    assert _clips(restored) == _clips(before)
    assert restored["tracks"] == before["tracks"]


def test_apply_plan_rejects_unknown_plan(work_dir):
    project_dir = _setup(work_dir)
    with pytest.raises(ValueError, match="unknown plan_id"):
        plans.apply_plan(project_dir, "no-such-plan")


def test_plan_edit_handler_returns_plan(work_dir):
    _setup(work_dir)
    result = tools_agent._plan_edit({"project_id": "demo", "goal": "make a cut",
                                     "assets": ["asset-late", "asset-early"]})
    assert result["plan_id"]
    assert result["preview"] == ["asset-early", "asset-late"]


def test_apply_plan_handler_applies_plan(work_dir):
    _setup(work_dir)
    plan = tools_agent._plan_edit({"project_id": "demo", "goal": "make a cut",
                                   "assets": ["asset-late", "asset-early"]})
    result = tools_agent._apply_plan({"project_id": "demo", "plan_id": plan["plan_id"]})
    assert result["result"]["applied"] == 2


def test_plan_edit_llm_unreachable_raises_clear_error(work_dir, monkeypatch):
    _setup(work_dir)
    from engine import config

    monkeypatch.setattr(config, "get_config", lambda: {"plan_llm": {"endpoint": "http://127.0.0.1:9/plan"}})

    def _unreachable(*args, **kwargs):
        raise urllib_error.URLError("connection refused")

    monkeypatch.setattr(plans.urllib.request, "urlopen", _unreachable)

    with pytest.raises(ValueError, match="plan_llm not configured"):
        tools_agent._plan_edit({"project_id": "demo", "goal": "make a cut", "assets": ["asset-early"]})
