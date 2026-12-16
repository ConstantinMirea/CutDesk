"""Hermetic checks for the agent-facing MCP HTTP surface."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _module(name: str, **members: object) -> ModuleType:
    module = ModuleType(name)
    for key, value in members.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _install_core_mocks() -> dict[str, Mock]:
    mocks = {name: Mock(name=name) for name in (
        "create_project", "open_project", "list_projects", "import_asset", "add_clip", "trim",
        "split", "move", "get_timeline", "render", "get_job", "cancel_job", "list_jobs",
        "get_preset", "overlay_logo", "duck_music", "loudness", "transcribe_caption", "burn",
    )}
    mocks["list_projects"].return_value = ["demo"]
    mocks["get_preset"].return_value = object()
    mocks["render"].return_value = "job-1"
    _module("project")
    _module("project.store", create_project=mocks["create_project"], open_project=mocks["open_project"], list_projects=mocks["list_projects"])
    _module("timeline")
    _module("timeline.edits", add_clip=mocks["add_clip"], trim=mocks["trim"], split=mocks["split"], move=mocks["move"], get_timeline=mocks["get_timeline"])
    _module("engine")
    _module("engine.probe", import_asset=mocks["import_asset"])
    _module("engine.render", render=mocks["render"])
    _module("queue")
    _module("queue.jobs", get_job=mocks["get_job"], cancel_job=mocks["cancel_job"], list_jobs=mocks["list_jobs"])
    _module("presets")
    _module("presets.platforms", get_preset=mocks["get_preset"])
    _module("visual")
    _module("visual.overlay", overlay_logo=mocks["overlay_logo"])
    _module("audio")
    _module("audio.duck", duck_music=mocks["duck_music"])
    _module("audio.loudness", loudness=mocks["loudness"])
    _module("captions")
    _module("captions.whisper", transcribe_caption=mocks["transcribe_caption"])
    _module("captions.burn", burn=mocks["burn"])
    return mocks


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> tuple[object, dict[str, Mock]]:
    monkeypatch.setenv("CUTDESK_MCP_TOKEN", "test-token")
    mocks = _install_core_mocks()
    sys.modules.pop("mcp.server", None)
    sys.modules.pop("mcp.tools", None)
    return importlib.import_module("mcp.server"), mocks


def test_tool_schemas(server: tuple[object, dict[str, Mock]]) -> None:
    module, _ = server
    tools_module = importlib.import_module("mcp.tools")
    for name, definition in module.TOOLS.items():
        schema, _handler = definition
        assert schema["type"] == "object"
        assert "properties" in schema
        if name in tools_module.WRITE_TOOLS:
            assert schema["properties"]["dry_run"]["type"] == "boolean"


def test_auth_accept_and_reject(server: tuple[object, dict[str, Mock]]) -> None:
    module, _ = server
    client = TestClient(module.app)
    assert client.post("/tools/list_projects", headers={"Authorization": "Bearer test-token"}).status_code == 200
    assert client.post("/tools/list_projects", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/tools/list_projects").status_code == 401


def test_no_token_refuses_startup(server: tuple[object, dict[str, Mock]], monkeypatch: pytest.MonkeyPatch) -> None:
    module, _ = server
    monkeypatch.delenv("CUTDESK_MCP_TOKEN")
    with pytest.raises(RuntimeError, match=r"CUTDESK_MCP_TOKEN.*config\.local\.toml \[auth\] token"):
        module.create_app()


def test_dry_run_write_tool(server: tuple[object, dict[str, Mock]]) -> None:
    module, mocks = server
    response = TestClient(module.app).post("/tools/create_project", headers={"Authorization": "Bearer test-token"}, json={"name": "demo", "preset": "shorts", "dry_run": True})
    assert response.status_code == 200
    assert response.json()["result"]["dry_run"] is True
    mocks["create_project"].assert_not_called()


def test_structured_result_and_note(server: tuple[object, dict[str, Mock]]) -> None:
    module, mocks = server
    client = TestClient(module.app)
    headers = {"Authorization": "Bearer test-token"}
    response = client.post("/tools/list_projects", headers=headers)
    assert response.status_code == 200
    assert set(response.json()) == {"result", "note"}
    assert isinstance(response.json()["note"], str)
    mocks["list_projects"].side_effect = RuntimeError("storage unavailable")
    failed = client.post("/tools/list_projects", headers=headers)
    assert failed.status_code == 400
    assert "What to fix" in failed.json()["error"]


def test_health(server: tuple[object, dict[str, Mock]]) -> None:
    module, _ = server
    response = TestClient(module.app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
