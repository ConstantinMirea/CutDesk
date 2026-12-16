"""A1686: hermetic tests for the minimal MCP server (mcp/server.py, mcp/tools.py).

Self-contained: inserts the repo root into sys.path and patches every cutdesk
core module with a unittest.mock MagicMock in sys.modules *before* importing
mcp.server and mcp.tools, so the tests run against the skeleton BASE with no
real core modules, no media files and no network.
"""

import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# --- hermetic sys.modules patching of the cutdesk core modules ----------------------

FAKE_PARENTS = ["project", "timeline", "engine", "presets", "queue",
                "visual", "audio", "captions"]
FAKE_SUBMODULES = {
    "project": ["store", "model"],
    "timeline": ["edits"],
    "engine": ["probe", "ffmpeg", "render"],
    "presets": ["platforms"],
    "queue": ["jobs"],
    "visual": ["overlay"],
    "audio": ["duck", "loudness"],
    "captions": ["whisper", "burn"],
}

fake_modules = {}  # submodule name -> MagicMock, for tests to configure

for _parent in FAKE_PARENTS:
    _pkg = types.ModuleType(_parent)
    _pkg.__path__ = []  # mark as a package so `from parent import child` works
    sys.modules[_parent] = _pkg
    fake_modules[_parent] = _pkg

for _parent, _children in FAKE_SUBMODULES.items():
    for _child in _children:
        _fake = MagicMock(name=fake_modules[_parent].__name__ + "." + _child)
        sys.modules[f"{_parent}.{_child}"] = _fake
        setattr(fake_modules[_parent], _child, _fake)
        fake_modules[f"{_parent}.{_child}"] = _fake

# sane defaults the HTTP tests rely on
fake_modules["project.store"].list_projects.return_value = []
fake_modules["project.store"].create_project.return_value = {"id": "demo-project"}

import mcp.server as server  # noqa: E402
import mcp.tools as mcp_tools  # noqa: E402

TEST_BEARER = "-".join(["test", "bearer", "token", "123"])
AUTH_HEADER = {"Authorization": f"Bearer {TEST_BEARER}"}

WRITE_TOOL_NAMES = {"create_project", "add_clip", "trim", "split", "move",
                    "render", "cancel_job", "overlay_logo", "duck_music",
                    "loudness", "transcribe_caption"}
READ_TOOL_NAMES = {"open_project", "list_projects", "import_asset",
                   "get_timeline", "get_job", "list_jobs"}


def _client(env_value=TEST_BEARER):
    env = dict(os.environ)
    env.pop(server.ENV_VAR_NAME, None)
    if env_value is not None:
        env[server.ENV_VAR_NAME] = env_value
    from fastapi.testclient import TestClient

    with patch.dict(os.environ, env, clear=True):
        return TestClient(server.create_app())


def test_tool_schemas():
    assert WRITE_TOOL_NAMES | READ_TOOL_NAMES == set(mcp_tools.TOOLS)
    for name, (schema, handler) in mcp_tools.TOOLS.items():
        assert callable(handler), f"{name} handler is not callable"
        assert schema.get("type") == "object", f"{name} schema type"
        assert isinstance(schema.get("properties"), dict), f"{name} properties"
        if name in WRITE_TOOL_NAMES:
            assert name in mcp_tools.WRITE_TOOLS
            dry = schema["properties"].get("dry_run")
            assert dry is not None, f"{name} missing dry_run"
            assert dry.get("type") == "boolean", f"{name} dry_run not boolean"
            assert dry.get("default") is False, f"{name} dry_run must default false"
        else:
            assert name not in mcp_tools.WRITE_TOOLS
            assert "dry_run" not in schema["properties"]


def test_auth_accept_and_reject():
    client = _client(TEST_BEARER)
    ok = client.post("/tools/list_projects", json={})
    assert ok.status_code == 200
    assert ok.json() == {"result": {"projects": []}, "note": "0 project(s) on disk"}

    wrong = client.post("/tools/list_projects", json={},
                        headers={"Authorization": "Bearer wrong-token"})
    assert wrong.status_code == 401

    missing = client.post("/tools/list_projects", json={})
    assert missing.status_code == 401


def test_no_token_refuses_startup():
    env = dict(os.environ)
    env.pop(server.ENV_VAR_NAME, None)
    with patch.dict(os.environ, env, clear=True), \
            patch.object(server, "CONFIG_LOCAL", ROOT / "does-not-exist.local.toml"):
        try:
            server.create_app()
        except RuntimeError as exc:
            message = str(exc)
        else:
            raise AssertionError("create_app must refuse to start without a token")
    assert "CUTDESK_MCP_TOKEN" in message
    assert "config.local.toml" in message
    assert "[auth] token" in message


def test_dry_run_write_tool():
    fake_create = fake_modules["project.store"].create_project
    fake_create.reset_mock()
    client = _client(TEST_BEARER)
    response = client.post("/tools/create_project",
                           json={"name": "demo", "preset": "shorts", "dry_run": True})
    assert response.status_code == 200
    body = response.json()
    assert "result" in body and "note" in body
    assert isinstance(body["note"], str) and body["note"]
    assert body["result"]["name"] == "demo"
    assert body["result"]["dry_run"] is True
    fake_create.assert_not_called()


def test_structured_result_and_note():
    fake_list = fake_modules["project.store"].list_projects
    fake_list.reset_mock()
    fake_list.return_value = []
    client = _client(TEST_BEARER)

    ok = client.post("/tools/list_projects", json={})
    assert ok.status_code == 200
    body = ok.json()
    assert set(body) == {"result", "note"}
    assert isinstance(body["note"], str) and body["note"]
    assert body["result"] == {"projects": []}

    # a failing core call returns an error body that says what to fix
    fake_list.side_effect = RuntimeError("store unavailable; fix D:/Dev/cutdesk-work")
    try:
        bad = client.post("/tools/list_projects", json={})
        assert bad.status_code == 400
        detail = bad.json()["detail"]
        assert isinstance(detail, str) and "store unavailable" in detail
    finally:
        fake_list.side_effect = None
        fake_list.return_value = []


def test_health():
    client = _client(TEST_BEARER)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
