"""A1921: MCP schema versioning tests.

Pure helpers are exercised directly; the HTTP layer is exercised
in-process with fastapi TestClient and a tiny local registry, no network.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cutdesk_mcp import transport, versions  # noqa: E402

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "mcp_v1_schemas.json"
TEST_BEARER = "test-bearer-a1921"
AUTH = {"Authorization": "Bearer " + TEST_BEARER}


def _local_registry():
    def _handler(arguments):
        return {"result": {}, "note": "ok"}

    return {
        "alpha": ({"description": "Alpha tool", "type": "object",
                   "properties": {"name": {"type": "string"}}}, _handler),
        "beta": ({"description": "Beta tool",
                  "properties": {}}, _handler),
    }


def _client():
    app = FastAPI()
    transport.register_mcp_routes(app, TEST_BEARER, registry=_local_registry())
    return TestClient(app, raise_server_exceptions=False)


def _tools_list(url="/mcp", headers=None):
    merged = dict(AUTH)
    if headers:
        merged.update(headers)
    return _client().post(
        url,
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers=merged)


def test_v1_snapshot_matches_fixture():
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert fixture["schemaVersion"] == "v1"
    snapshot = versions.snapshot_v1_schemas()
    assert snapshot["schemaVersion"] == "v1"
    assert list(snapshot["tools"]) == sorted(snapshot["tools"])
    mapped = {
        tool["name"]: {"description": tool["description"],
                       "inputSchema": tool["inputSchema"]}
        for tool in transport._tools_list_result(schema_version="v1")["tools"]
    }
    # Subset check only: tools added by other jobs after the fixture was
    # cut are allowed and ignored. Every fixture tool must still exist in
    # both the live snapshot and the transport v1 result, unchanged.
    for name, expected in fixture["tools"].items():
        assert name in snapshot["tools"], "fixture tool missing from snapshot: {}".format(name)
        assert snapshot["tools"][name] == expected, "snapshot changed for fixture tool: {}".format(name)
        assert name in mapped, "fixture tool missing from transport v1: {}".format(name)
        assert mapped[name] == expected, "transport v1 changed for fixture tool: {}".format(name)


def test_v2_adapter_extends_schema():
    v1 = transport._tools_list_result(registry=_local_registry(),
                                      schema_version="v1")
    v2 = versions.adapt_tools_list(v1, "v2")
    assert v2 is not v1
    assert len(v2["tools"]) == len(v1["tools"])
    for v1_tool, v2_tool in zip(v1["tools"], v2["tools"]):
        assert v2_tool["description"] == v1_tool["description"] + " [schema v2]"
        assert v2_tool["description"].endswith(" [schema v2]")
        assert v2_tool["inputSchema"]["x-cutdesk-schema"] == "v2"
        assert "x-cutdesk-schema" not in v1_tool["inputSchema"]
    # v1 passthrough is identity.
    assert versions.adapt_tools_list(v1, "v1") is v1
    assert versions.adapt_tools_list(v1, " V2 ")["tools"][0]["inputSchema"][
        "x-cutdesk-schema"] == "v2"


def test_select_schema_version_precedence_and_default():
    assert versions.select_schema_version() == "v1"
    assert versions.select_schema_version(query_value="") == "v1"
    assert versions.select_schema_version(query_value="   ") == "v1"
    assert versions.select_schema_version(query_value=" V2 ") == "v2"
    assert versions.select_schema_version(header_value="v2",
                                          query_value="v1") == "v2"
    assert versions.select_schema_version(query_value="v2") == "v2"
    assert versions.select_schema_version(header_value=" ",
                                          query_value="v2") == "v2"
    assert versions.normalize_schema_version(None) == "v1"
    assert versions.normalize_schema_version("  V1 ") == "v1"


def test_unknown_schema_version_lists_supported():
    with pytest.raises(versions.UnknownSchemaVersion) as exc_info:
        versions.normalize_schema_version("v9")
    message = str(exc_info.value)
    assert message == ("unsupported schema version 'v9'; "
                       "supported versions: v1, v2")
    assert "v1" in message and "v2" in message
    with pytest.raises(versions.UnknownSchemaVersion):
        versions.select_schema_version(query_value="v9")
    with pytest.raises(versions.UnknownSchemaVersion):
        versions.adapt_tools_list({"tools": []}, "v9")


def test_transport_default_query_and_header():
    default = _tools_list()
    assert default.status_code == 200, default.text
    tools = default.json()["result"]["tools"]
    assert tools and all("x-cutdesk-schema" not in t["inputSchema"]
                         for t in tools)
    assert all(not t["description"].endswith(" [schema v2]") for t in tools)

    by_query = _tools_list(url="/mcp?schema=v2")
    assert by_query.status_code == 200, by_query.text
    for tool in by_query.json()["result"]["tools"]:
        assert tool["description"].endswith(" [schema v2]")
        assert tool["inputSchema"]["x-cutdesk-schema"] == "v2"

    by_header = _tools_list(headers={"X-CutDesk-Schema": "v2"})
    assert by_header.status_code == 200, by_header.text
    for tool in by_header.json()["result"]["tools"]:
        assert tool["description"].endswith(" [schema v2]")
        assert tool["inputSchema"]["x-cutdesk-schema"] == "v2"

    # Header wins over query.
    both = _tools_list(url="/mcp?schema=v1",
                       headers={"X-CutDesk-Schema": "v2"})
    for tool in both.json()["result"]["tools"]:
        assert tool["inputSchema"]["x-cutdesk-schema"] == "v2"


def test_transport_unknown_version_returns_400():
    response = _tools_list(url="/mcp?schema=v9")
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error == ("unsupported schema version 'v9'; "
                     "supported versions: v1, v2")
    assert "v1" in error and "v2" in error


def test_transport_auth_first():
    response = _client().post(
        "/mcp?schema=v9",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert response.status_code == 401, response.text
