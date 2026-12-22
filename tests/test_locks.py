"""A1931: lease locks (project.locks) and the lock MCP tools."""

import json
import sys
from pathlib import Path

import pytest

import registry_expectations
from project import locks

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture
def project_dir(tmp_path):
    return tmp_path / "project"


@pytest.fixture
def clock(monkeypatch):
    """A mutable fake server clock; monkeypatch project.locks.time.time."""
    state = {"now": 1000.0}
    monkeypatch.setattr(locks.time, "time", lambda: state["now"])
    return state


def _read_file(project_dir):
    return json.loads((project_dir / locks.LOCK_FILENAME).read_text(encoding="utf-8"))


def test_acquire_writes_lock_file(project_dir, clock):
    lease = locks.acquire_lock(project_dir, "agent-a")
    assert set(lease) == {"owner", "acquired", "heartbeat", "expires_at"}
    assert lease["owner"] == "agent-a"
    assert lease["acquired"] == 1000.0
    assert lease["heartbeat"] == 1000.0
    assert lease["expires_at"] == 1120.0 == clock["now"] + 120
    assert _read_file(project_dir) == lease
    assert (project_dir / "lock.json").is_file()


def test_acquire_uses_server_clock_only(project_dir, clock):
    clock["now"] = 1000.0
    lease = locks.acquire_lock(project_dir, "agent-a")
    assert lease["expires_at"] == 1120.0
    assert lease["heartbeat"] == 1000.0
    clock["now"] = 1040.0
    refreshed = locks.acquire_lock(project_dir, "agent-a")
    assert refreshed["expires_at"] == 1160.0
    assert refreshed["acquired"] == 1000.0


def test_heartbeat_refreshes_expiry(project_dir, clock):
    locks.acquire_lock(project_dir, "agent-a")
    clock["now"] = 1100.0
    lease = locks.heartbeat_lock(project_dir, "agent-a")
    assert lease["heartbeat"] == 1100.0
    assert lease["expires_at"] == 1220.0
    assert lease["acquired"] == 1000.0
    assert _read_file(project_dir) == lease


def test_release_lock_removes_file(project_dir, clock):
    locks.acquire_lock(project_dir, "agent-a")
    locks.release_lock(project_dir, "agent-a")
    assert not (project_dir / "lock.json").exists()
    assert locks.read_lock(project_dir) is None


def test_release_by_other_agent_raises(project_dir, clock):
    locks.acquire_lock(project_dir, "agent-a")
    with pytest.raises(locks.ProjectLockedError) as excinfo:
        locks.release_lock(project_dir, "agent-b")
    assert "locked by agent-a until " in str(excinfo.value)
    assert "; retry or call release_lock" in str(excinfo.value)
    assert (project_dir / "lock.json").is_file()


def test_read_lock_never_creates_file(project_dir, clock):
    assert locks.read_lock(project_dir) is None
    assert not (project_dir / "lock.json").exists()
    locks.acquire_lock(project_dir, "agent-a")
    assert locks.read_lock(project_dir)["owner"] == "agent-a"


def test_second_agent_receives_lock_error(project_dir, clock):
    locks.acquire_lock(project_dir, "agent-a")
    with pytest.raises(locks.ProjectLockedError) as excinfo:
        locks.acquire_lock(project_dir, "agent-b")
    assert "locked by agent-a until " in str(excinfo.value)
    assert "; retry or call release_lock" in str(excinfo.value)
    assert "1120.0" in str(excinfo.value)


def test_expired_lease_taken_over_after_crash(project_dir, clock):
    locks.acquire_lock(project_dir, "agent-a")
    clock["now"] = 1121.0
    lease = locks.acquire_lock(project_dir, "agent-b")
    assert lease["owner"] == "agent-b"
    assert lease["acquired"] == 1121.0
    assert lease["expires_at"] == 1241.0


def test_heartbeat_by_other_agent_raises(project_dir, clock):
    locks.acquire_lock(project_dir, "agent-a")
    with pytest.raises(locks.ProjectLockedError):
        locks.heartbeat_lock(project_dir, "agent-b")


class _RecordingRegistry:
    def __init__(self):
        self.tools = {}

    def add(self, name, description, schema, handler, write=False):
        self.tools[name] = {"description": description, "schema": schema,
                            "handler": handler, "write": write}


def test_lock_tools_registered_with_write():
    import cutdesk_mcp.tools_core as tools_core

    registry = _RecordingRegistry()
    tools_core.register(registry)
    assert "lock_project" in registry.tools
    assert "release_lock" in registry.tools
    assert registry.tools["lock_project"]["write"] is True
    assert registry.tools["release_lock"]["write"] is True
    assert set(registry.tools["lock_project"]["schema"]["required"]) == {"project_id", "agent"}
    assert set(registry.tools["release_lock"]["schema"]["required"]) == {"project_id", "agent"}
    assert {"lock_project", "release_lock"} <= registry_expectations.live_tool_names()


def test_lock_project_tool_two_agents(tmp_path, monkeypatch):
    import cutdesk_mcp.tools_core as tools_core
    from project import store

    project_dir = tmp_path / "project"
    monkeypatch.setattr(store, "_project_dir", lambda project_id, work_dir=None: project_dir)
    clock_state = {"now": 1000.0}
    monkeypatch.setattr(locks.time, "time", lambda: clock_state["now"])

    first = tools_core._lock_project({"project_id": "p1", "agent": "agent-a"})
    assert set(first) == {"result", "note"}
    assert first["result"]["owner"] == "agent-a"
    assert first["result"]["expires_at"] == 1120.0
    with pytest.raises(locks.ProjectLockedError) as excinfo:
        tools_core._lock_project({"project_id": "p1", "agent": "agent-b"})
    assert "locked by agent-a until " in str(excinfo.value)
    assert "; retry or call release_lock" in str(excinfo.value)

    released = tools_core._release_lock({"project_id": "p1", "agent": "agent-a"})
    assert set(released) == {"result", "note"}
    assert not (project_dir / "lock.json").exists()


def test_lock_project_dry_run_writes_nothing(tmp_path, monkeypatch):
    import cutdesk_mcp.tools_core as tools_core
    from project import store

    project_dir = tmp_path / "project"
    monkeypatch.setattr(store, "_project_dir", lambda project_id, work_dir=None: project_dir)
    result = tools_core._lock_project(
        {"project_id": "p1", "agent": "agent-a", "dry_run": True})
    assert result["result"]["dry_run"] is True
    assert not (project_dir / "lock.json").exists()
