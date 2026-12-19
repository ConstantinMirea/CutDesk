"""A1738: hermetic tests for the real MCP transport (mcp/transport.py, POST /mcp).

Self-contained: inserts the repo root into sys.path and patches the cutdesk
core modules in sys.modules BEFORE importing mcp.server, so the suite never
touches real project data, ffmpeg, the GPU or the queue worker.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi.testclient import TestClient

TEST_BEARER = "test-bearer-value-a1738"
AUTH_HEADER = {"Authorization": "Bearer " + TEST_BEARER}
JSONRPC_HEADERS = {**AUTH_HEADER, "Content-Type": "application/json"}

CORE_MODULES = [
    "project", "project.store", "project.model",
    "timeline", "timeline.edits",
    "engine", "engine.probe", "engine.ffmpeg", "engine.render",
    "queue", "queue.jobs",
    "presets", "presets.platforms",
    "visual", "visual.overlay",
    "audio", "audio.duck", "audio.loudness",
    "captions", "captions.whisper", "captions.burn",
]

_mock_patches: dict = {}


def setup_module() -> None:
    mocks = {name: mock.MagicMock(name=name) for name in CORE_MODULES}
    mocks["project"].store = mocks["project.store"]
    mocks["project"].model = mocks["project.model"]
    mocks["timeline"].edits = mocks["timeline.edits"]
    mocks["engine"].probe = mocks["engine.probe"]
    mocks["engine"].ffmpeg = mocks["engine.ffmpeg"]
    mocks["engine"].render = mocks["engine.render"]
    mocks["queue"].jobs = mocks["queue.jobs"]
    mocks["presets"].platforms = mocks["presets.platforms"]
    mocks["visual"].overlay = mocks["visual.overlay"]
    mocks["audio"].duck = mocks["audio.duck"]
    mocks["audio"].loudness = mocks["audio.loudness"]
    mocks["captions"].whisper = mocks["captions.whisper"]
    mocks["captions"].burn = mocks["captions.burn"]
    for name, module in mocks.items():
        patcher = mock.patch.dict(sys.modules, {name: module})
        patcher.start()
        _mock_patches[name] = patcher
    # The server refuses to build without a token; provide a test-only one
    # before create_app() runs.
    os.environ["CUTDESK_MCP_TOKEN"] = TEST_BEARER
    os.environ.pop("CUTDESK_MCP_ALLOWED_ORIGINS", None)


def teardown_module() -> None:
    for patcher in _mock_patches.values():
        patcher.stop()
    _mock_patches.clear()


def _client():
    import mcp.server as server_module
    return TestClient(server_module.app)


def _post_mcp(client: TestClient, payload, headers=None):
    import json as _json
    return client.post("/mcp", content=_json.dumps(payload), headers=headers or JSONRPC_HEADERS)


def _initialize(protocol_version: str):
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": protocol_version},
    }


def test_initialize_negotiates_protocol_version():
    client = _client()
    for version in ("2025-06-18", "2025-03-26"):
        response = _post_mcp(client, _initialize(version))
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["result"]["protocolVersion"] == version
        assert body["result"]["serverInfo"]["name"] == "cutdesk"
        assert body["result"]["capabilities"]["tools"]["listChanged"] is False
    response = _post_mcp(client, _initialize("1999-01-01"))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["result"]["protocolVersion"] == "2025-06-18"
    # An initialize without a caller session id gets a fresh Mcp-Session-Id.
    assert response.headers.get("mcp-session-id")


def test_tools_list_includes_input_schema():
    import mcp.tools as tools_module

    client = _client()
    response = _post_mcp(client, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert response.status_code == 200, response.text
    tools = response.json()["result"]["tools"]
    assert sorted(tool["name"] for tool in tools) == sorted(tools_module.TOOLS)
    for tool in tools:
        assert tool["name"] in tools_module.TOOLS
        assert isinstance(tool["description"], str) and tool["description"]
        # inputSchema is the full schema object: a non-empty JSON Schema
        # object whose type is "object" and whose properties is a dict. The
        # real list_projects/list_jobs schemas ship an empty properties
        # block, so truthiness is not asserted here (spec: properties dict).
        schema = tool["inputSchema"]
        assert schema and schema["type"] == "object"
        assert isinstance(schema["properties"], dict)


def test_tools_call_returns_structured_content_and_note():
    import json as _json

    import mcp.server as server_module
    import mcp.tools as tools_module

    fake_schema = {"type": "object", "description": "Fake tool.", "properties": {}}
    fake_handler = lambda args: {"result": {"ok": 1}, "note": "Did it."}
    fake_registry = {"fake_tool": (fake_schema, fake_handler)}
    client = _client()
    with mock.patch.object(tools_module, "TOOLS", fake_registry):
        response = _post_mcp(client, {
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "fake_tool", "arguments": {}},
        })
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["isError"] is False
    assert result["content"][0]["type"] == "text"
    assert result["content"][0]["text"] == "Did it. " + _json.dumps({"ok": 1}, separators=(",", ":"))
    assert result["structuredContent"] == {"ok": 1}
    assert result["content"][0]["text"].startswith("Did it.")


def test_tools_call_value_error_sets_is_error():
    import mcp.tools as tools_module

    def boom(args):
        raise ValueError("project 'ghost' does not exist")

    fake_schema = {"type": "object", "properties": {}}
    fake_registry = {"ghost_tool": (fake_schema, boom)}
    client = _client()
    with mock.patch.object(tools_module, "TOOLS", fake_registry):
        response = _post_mcp(client, {
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "ghost_tool", "arguments": {}},
        })
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "project 'ghost' does not exist" in text
    assert "check the arguments and retry" in text


def test_auth_401_before_json_parse():
    client = _client()
    # Malformed body with no Authorization header: 401, not a JSON-RPC error.
    response = client.post("/mcp", content="{not json at all", headers={})
    assert response.status_code == 401
    # Wrong bearer with a malformed body: still 401.
    response = client.post(
        "/mcp",
        content="{not json at all",
        headers={"Authorization": "Bearer wrong-token", "Content-Type": "application/json"},
    )
    assert response.status_code == 401


def test_get_mcp_returns_405():
    client = _client()
    response = client.get("/mcp", headers=AUTH_HEADER)
    assert response.status_code == 405
    body = response.json()
    assert "GET /mcp is not supported" in body["error"]


def test_notification_returns_202_and_id_notification_is_error():
    client = _client()
    response = _post_mcp(client, {"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert response.status_code == 202
    assert response.content == b""
    # A notification-only POST echoes a caller-supplied Mcp-Session-Id.
    response = _post_mcp(
        client,
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers={**JSONRPC_HEADERS, "Mcp-Session-Id": "session-notify-456"},
    )
    assert response.status_code == 202
    assert response.headers.get("mcp-session-id") == "session-notify-456"
    # The same notification WITH an id is an error, not a 202.
    response = _post_mcp(client, {"jsonrpc": "2.0", "id": 7, "method": "notifications/initialized"})
    assert response.status_code == 200
    body = response.json()
    assert body["error"]["code"] == -32600


def test_unknown_method_returns_minus_32601():
    client = _client()
    response = _post_mcp(client, {"jsonrpc": "2.0", "id": 5, "method": "does/not_exist"})
    assert response.status_code == 200
    body = response.json()
    assert body["error"]["code"] == -32601
    assert body["id"] == 5


def test_malformed_json_returns_minus_32700():
    client = _client()
    response = client.post("/mcp", content="{broken json", headers=JSONRPC_HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["error"]["code"] == -32700
    assert body["id"] is None


def test_batch_requests_return_array_of_responses():
    client = _client()
    payload = [
        {"jsonrpc": "2.0", "id": 8, "method": "ping"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
    ]
    response = _post_mcp(client, payload)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, list)
    assert len(body) == 1  # the notification contributes no response
    assert body[0]["id"] == 8
    assert body[0]["result"] == {}


def test_body_size_limit_returns_413():
    import mcp.transport as transport_module

    client = _client()
    big = '{"jsonrpc": "2.0", "id": 9, "method": "ping", "pad": "' + "x" * transport_module.MAX_BODY_BYTES + '"}'
    assert len(big.encode("utf-8")) > transport_module.MAX_BODY_BYTES
    response = client.post("/mcp", content=big.encode("utf-8"), headers=JSONRPC_HEADERS)
    assert response.status_code == 413
    body = response.json()
    assert "the limit is" in body["error"]


def test_origin_header_validation_rejects_foreign_origin():
    client = _client()
    response = _post_mcp(client, _initialize("2025-06-18"), headers={**JSONRPC_HEADERS, "Origin": "http://evil.example"})
    assert response.status_code == 403
    body = response.json()
    assert "not allowed" in body["error"]
    assert "CUTDESK_MCP_ALLOWED_ORIGINS" in body["error"]
    # The approved localhost origin passes.
    response = _post_mcp(client, _initialize("2025-06-18"), headers={**JSONRPC_HEADERS, "Origin": "http://localhost:8003"})
    assert response.status_code == 200, response.text


def test_session_id_header_echoed():
    client = _client()
    response = _post_mcp(client, _initialize("2025-06-18"))
    assert response.status_code == 200, response.text
    issued = response.headers.get("mcp-session-id")
    assert issued  # an initialize without a session id gets a fresh one
    # A caller-supplied session id is echoed back unchanged.
    response = _post_mcp(
        client,
        {"jsonrpc": "2.0", "id": 10, "method": "ping"},
        headers={**JSONRPC_HEADERS, "Mcp-Session-Id": "session-abc-123"},
    )
    assert response.status_code == 200, response.text
    assert response.headers.get("mcp-session-id") == "session-abc-123"


def test_missing_project_returns_4xx_on_tools_route():
    import mcp.tools as tools_module

    def boom(args):
        raise FileNotFoundError("project 'ghost' does not exist")

    fake_schema = {"type": "object", "properties": {}}
    fake_registry = {"open_project": (fake_schema, boom)}
    client = _client()
    with mock.patch.object(tools_module, "TOOLS", fake_registry):
        response = client.post("/tools/open_project", json={"project_id": "ghost"}, headers=AUTH_HEADER)
    assert response.status_code == 404, response.text
    body = response.json()
    assert isinstance(body["error"], str) and body["error"]


def test_health_reports_version_and_tool_count():
    import mcp.tools as tools_module

    client = _client()
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert isinstance(body["version"], str) and body["version"]
    assert body["tool_count"] == len(tools_module.TOOLS)