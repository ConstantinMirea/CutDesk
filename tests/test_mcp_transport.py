"""A1738: hermetic tests for the CutDesk MCP streamable-HTTP transport (cutdesk_mcp/transport.py).

Self-contained: inserts the repo root into sys.path and patches the cutdesk
core modules in sys.modules BEFORE importing cutdesk_mcp.server and cutdesk_mcp.tools, so the
suite never touches real project data, ffmpeg, the GPU or the queue worker.
The transport is exercised in-process with fastapi TestClient; no network.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient

TEST_BEARER = "test-bearer-value-a1738"
AUTH_HEADER = {"Authorization": "Bearer " + TEST_BEARER}

CORE_MODULES = [
    "project", "project.store", "project.model",
    "timeline", "timeline.edits",
    "engine", "engine.config", "engine.probe", "engine.ffmpeg", "engine.render", "engine.compose", "engine.plugins",
    "jobqueue", "jobqueue.jobs",
    "presets", "presets.platforms",
    "visual", "visual.overlay",
    "audio", "audio.duck", "audio.envelope", "audio.loudness",
    "captions", "captions.whisper", "captions.burn",
]


def _install_mocks() -> dict:
    """Patch every cutdesk core module in sys.modules; return the mocks dict."""
    mocks = {name: mock.MagicMock(name=name) for name in CORE_MODULES}
    mocks["project"].store = mocks["project.store"]
    mocks["project"].model = mocks["project.model"]
    mocks["timeline"].edits = mocks["timeline.edits"]
    mocks["engine"].probe = mocks["engine.probe"]
    mocks["engine"].ffmpeg = mocks["engine.ffmpeg"]
    mocks["engine"].render = mocks["engine.render"]
    mocks["engine"].config = mocks["engine.config"]
    mocks["engine"].compose = mocks["engine.compose"]
    mocks["engine"].plugins = mocks["engine.plugins"]
    mocks["jobqueue"].jobs = mocks["jobqueue.jobs"]
    mocks["presets"].platforms = mocks["presets.platforms"]
    mocks["visual"].overlay = mocks["visual.overlay"]
    mocks["audio"].duck = mocks["audio.duck"]
    mocks["audio"].envelope = mocks["audio.envelope"]
    mocks["audio"].loudness = mocks["audio.loudness"]
    mocks["captions"].whisper = mocks["captions.whisper"]
    mocks["captions"].burn = mocks["captions.burn"]
    for name, module in mocks.items():
        sys.modules[name] = module
    return mocks


def _install_real_envelope() -> None:
    """Load the real audio.envelope by file path and rebind both
    sys.modules and the parent package attribute, so engine/compose.py's
    ``from audio.envelope import fade, set_volume`` resolves to the real
    module instead of the MagicMock installed by _install_mocks()."""
    import importlib.util

    envelope_path = REPO_ROOT / "audio" / "envelope.py"
    spec = importlib.util.spec_from_file_location("audio.envelope", envelope_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["audio.envelope"] = module
    sys.modules["audio"].envelope = module


def _install_real_waveform() -> None:
    """Load the real visual.waveform by file path and rebind both
    sys.modules and the parent package attribute, so tools_visual.py's
    ``from visual import waveform`` resolves to the real module instead
    of a MagicMock child of the mocked ``visual`` package. Its DEFAULTS
    and POSITIONS/MODES/SCALES tuples must be plain JSON-serializable
    values for the waveform_overlay input schema."""
    import importlib.util

    waveform_path = REPO_ROOT / "visual" / "waveform.py"
    spec = importlib.util.spec_from_file_location("visual.waveform", waveform_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["visual.waveform"] = module
    sys.modules["visual"].waveform = module


_mock_patches: dict = {}
_sys_modules_before: dict | None = None
_TOKEN_MISSING = object()
_token_before = _TOKEN_MISSING


def setup_module() -> None:
    global _sys_modules_before, _token_before
    _sys_modules_before = dict(sys.modules)
    _token_before = os.environ.get("CUTDESK_MCP_TOKEN", _TOKEN_MISSING)
    _mock_patches.update(_install_mocks())
    _install_real_envelope()
    _install_real_waveform()
    store = sys.modules["project.store"]
    store.create_project.return_value = {"name": "demo", "preset": "shorts", "version": 1}
    store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1}
    store.list_projects.return_value = ["demo"]

    probe = sys.modules["engine.probe"]
    probe.probe_asset.return_value = {
        "duration": 12.5, "fps": 30.0, "width": 1080, "height": 1920,
        "video_codec": "h264", "audio_codec": "aac", "audio_channels": 2,
        "sha256": "a" * 64,
    }
    sys.modules["engine.render"].render.return_value = "job-abc123"

    jobs = sys.modules["jobqueue.jobs"]
    jobs.get_job.return_value = types.SimpleNamespace(
        job_id="job-abc123", status="queued", progress=0.0, eta_seconds=None, output={})
    jobs.cancel_job.return_value = True
    jobs.list_jobs.return_value = []

    platforms = sys.modules["presets.platforms"]
    platforms.get_preset.return_value = types.SimpleNamespace(name="shorts")
    platforms.PLATFORMS = {"shorts": platforms.get_preset.return_value}

    overlay = sys.modules["visual.overlay"]
    overlay.load_brand_manifest.return_value = None
    overlay.resolve_logo_path.return_value = "logo.png"
    overlay.build_overlay_filter.return_value = "overlay-filter"

    duck = sys.modules["audio.duck"]
    duck.build_duck_filter.return_value = "duck-filter"
    duck.DEFAULT_DUCK = {"threshold_db": -30}

    loudness = sys.modules["audio.loudness"]
    loudness.measure_loudness.return_value = {"input_i": -20.0, "input_tp": -3.0}
    loudness.loudnorm_filter.return_value = "loudnorm=I=-14:TP=-1"

    whisper = sys.modules["captions.whisper"]
    whisper.transcribe.return_value = [
        {"text": "hello", "start": 0.0, "end": 0.5},
        {"text": "world", "start": 0.5, "end": 1.0},
    ]
    whisper.DEFAULT_WHISPER_CONFIG = {"model_name": "medium", "device": "cuda"}

    burn = sys.modules["captions.burn"]
    burn.load_caption_style.return_value = {"text": "CAPTION"}
    burn.build_burn_filter_graph.return_value = "drawtext-filter"

    # The server refuses to build without a token; provide one before import.
    os.environ["CUTDESK_MCP_TOKEN"] = TEST_BEARER
    # Import the server first: it restores the base _TIMELINES export that
    # cutdesk_mcp.tools imports from cutdesk_mcp.tools_core (A1739 removed it).
    import cutdesk_mcp.server as server_module  # noqa: F401  (imported for its app)
    import cutdesk_mcp.tools as tools_module  # noqa: F401  (imported for its registry)


def teardown_module() -> None:
    _mock_patches.clear()
    if _sys_modules_before is None:
        return
    sys.modules.clear()
    sys.modules.update(_sys_modules_before)
    if _token_before is _TOKEN_MISSING:
        os.environ.pop("CUTDESK_MCP_TOKEN", None)
    else:
        os.environ["CUTDESK_MCP_TOKEN"] = _token_before
    for name in CORE_MODULES:
        assert sys.modules.get(name) is _sys_modules_before.get(name), \
            "sys.modules['{}'] was not restored to its pre-setup object".format(name)
        assert not isinstance(sys.modules.get(name), mock.MagicMock), \
            "sys.modules still holds a MagicMock for '{}' after teardown".format(name)
    assert sys.modules.get("visual.waveform") is _sys_modules_before.get("visual.waveform"), \
        "sys.modules['visual.waveform'] was not restored to its pre-setup object"
    assert not isinstance(sys.modules.get("visual.waveform"), mock.MagicMock), \
        "sys.modules still holds a MagicMock for 'visual.waveform' after teardown"
    if _token_before is _TOKEN_MISSING:
        assert "CUTDESK_MCP_TOKEN" not in os.environ, \
            "CUTDESK_MCP_TOKEN should be absent after teardown"
    else:
        assert os.environ.get("CUTDESK_MCP_TOKEN") == _token_before, \
            "CUTDESK_MCP_TOKEN was not restored to its pre-setup value"


def _client() -> TestClient:
    import cutdesk_mcp.server as server_module
    return TestClient(server_module.app)


def _rpc(method: str, request_id=1, params=None):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def test_initialize_negotiates_protocol_version():
    client = _client()
    response = client.post(
        "/mcp",
        json=_rpc("initialize", params={"protocolVersion": "2025-06-18"}),
        headers=AUTH_HEADER,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["jsonrpc"] == "2.0"
    assert body["id"] == 1
    result = body["result"]
    assert result["protocolVersion"] == "2025-06-18"
    assert result["serverInfo"]["name"] == "cutdesk"
    assert result["capabilities"]["tools"]["listChanged"] is False
    # The initialize response carries the negotiated session header.
    assert "Mcp-Session-Id" in response.headers
    assert response.headers["Mcp-Session-Id"]


def test_tools_list_includes_input_schema():
    import cutdesk_mcp.server as server_module

    client = _client()
    served_registry = server_module.app.state.mcp_registry
    response = client.post("/mcp", json=_rpc("tools/list"), headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    body = response.json()
    tools = body["result"]["tools"]
    assert len(tools) == len(served_registry)
    names = {entry["name"] for entry in tools}
    assert names == set(served_registry)
    import registry_expectations

    assert registry_expectations.live_tool_names() <= names
    assert registry_expectations.write_tool_names() <= names
    for name in registry_expectations.write_tool_names():
        entry = next(e for e in tools if e["name"] == name)
        assert entry["inputSchema"]["properties"].get("dry_run", {}).get("type") == "boolean"
    for entry in tools:
        schema = entry["inputSchema"]
        assert isinstance(schema, dict) and schema, \
            "tool '{}' needs a non-empty inputSchema".format(entry["name"])
        assert schema.get("type") == "object", \
            "tool '{}' inputSchema must be a JSON Schema object".format(entry["name"])
        assert isinstance(schema.get("properties"), dict)
    # waveform_overlay must carry the real visual.waveform defaults/enums as
    # plain JSON-serializable values, not MagicMock children of mocked visual.
    waveform_entry = next(e for e in tools if e["name"] == "waveform_overlay")
    waveform_props = waveform_entry["inputSchema"]["properties"]
    assert waveform_props["source"]["default"] == "mix"
    assert waveform_props["width"]["default"] == 820
    assert waveform_props["height"]["default"] == 110
    assert waveform_props["opacity"]["default"] == 0.92
    assert waveform_props["position"]["enum"] == ["bottom-right", "bottom-center", "bottom-left", "center", "top-right", "top-center", "top-left"]
    assert waveform_props["mode"]["enum"] == ["cline", "line", "point", "p2p"]
    assert waveform_props["scale"]["enum"] == ["sqrt", "lin", "cbrt", "log"]


def test_tools_call_returns_handler_result():
    client = _client()
    response = client.post(
        "/mcp",
        json=_rpc("tools/call", params={"name": "list_projects", "arguments": {}}),
        headers=AUTH_HEADER,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    result = body["result"]
    assert isinstance(result, dict)
    assert "result" in result and "note" in result


def test_tools_call_unknown_tool_is_method_not_found():
    client = _client()
    response = client.post(
        "/mcp",
        json=_rpc("tools/call", params={"name": "no_such_tool", "arguments": {}}),
        headers=AUTH_HEADER,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["error"]["code"] == -32601


def test_unknown_method_is_method_not_found():
    client = _client()
    response = client.post("/mcp", json=_rpc("bogus/method"), headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["error"]["code"] == -32601


def test_malformed_json_is_parse_error_with_valid_bearer():
    client = _client()
    response = client.post(
        "/mcp", content=b"{not valid json", headers=AUTH_HEADER
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["error"]["code"] == -32700


def test_wrong_bearer_is_401_even_for_malformed_json():
    client = _client()
    response = client.post(
        "/mcp", content=b"{not valid json",
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert response.status_code == 401


def test_missing_bearer_is_401():
    client = _client()
    response = client.post("/mcp", json=_rpc("tools/list"))
    assert response.status_code == 401


def test_origin_validation_rejects_foreign_origin():
    client = _client()
    response = client.post(
        "/mcp", json=_rpc("tools/list"),
        headers={**AUTH_HEADER, "Origin": "https://evil.example"},
    )
    assert response.status_code == 403


def test_body_size_limit_is_413():
    import cutdesk_mcp.transport as transport_module

    client = _client()
    big = b"x" * (transport_module.MAX_BODY_BYTES + 1)
    response = client.post(
        "/mcp", content=big,
        headers={**AUTH_HEADER, "Content-Type": "application/json"},
    )
    assert response.status_code == 413


def test_notification_only_returns_202():
    client = _client()
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers=AUTH_HEADER,
    )
    assert response.status_code == 202


def test_session_id_header_echoed():
    client = _client()
    response = client.post(
        "/mcp",
        json=_rpc("initialize", params={"protocolVersion": "2025-06-18"}),
        headers=AUTH_HEADER,
    )
    assert response.status_code == 200, response.text
    session_id = response.headers.get("Mcp-Session-Id")
    assert session_id
    # A follow-up notification carrying the session id gets it echoed back.
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers={**AUTH_HEADER, "Mcp-Session-Id": session_id},
    )
    assert response.status_code == 202
    assert response.headers.get("Mcp-Session-Id") == session_id


def test_get_mcp_is_405_with_valid_bearer():
    client = _client()
    response = client.get("/mcp", headers=AUTH_HEADER)
    assert response.status_code == 405


def test_get_mcp_is_401_without_bearer():
    client = _client()
    response = client.get("/mcp")
    assert response.status_code == 401


def test_batch_request_returns_array_of_responses():
    client = _client()
    batch = [
        _rpc("initialize", request_id=1, params={"protocolVersion": "2025-06-18"}),
        _rpc("tools/list", request_id=2),
    ]
    response = client.post("/mcp", json=batch, headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    body = response.json()
    assert isinstance(body, list) and len(body) == 2
    assert body[0]["result"]["serverInfo"]["name"] == "cutdesk"
    assert "tools" in body[1]["result"]


def test_mcp_project_errors_are_clean_iserror():
    client = _client()
    store = sys.modules["project.store"]
    store.create_project.side_effect = FileExistsError("project 'addsbot-fat-1' already exists")
    try:
        response = client.post(
            "/mcp",
            json=_rpc("tools/call", params={"name": "create_project",
                                            "arguments": {"name": "addsbot-fat-1",
                                                         "preset": "shorts"}}),
            headers=AUTH_HEADER,
        )
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["isError"] is True
        text = result["content"][0]["text"]
        assert "already exists" in text
        assert "addsbot-fat-1" in text
    finally:
        store.create_project.side_effect = None
        store.create_project.return_value = {"name": "demo", "preset": "shorts", "version": 1}

    store.open_project.side_effect = FileNotFoundError("project 'nope' not found")
    try:
        response = client.post(
            "/mcp",
            json=_rpc("tools/call", params={"name": "open_project",
                                            "arguments": {"project_id": "nope"}}),
            headers=AUTH_HEADER,
        )
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["isError"] is True
        text = result["content"][0]["text"]
        assert "not found" in text
        assert "nope" in text
    finally:
        store.open_project.side_effect = None
        store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1}

    # The tool-not-found branch stays a JSON-RPC error (-32601).
    response = client.post(
        "/mcp",
        json=_rpc("tools/call", params={"name": "no_such_tool_xyz", "arguments": {}}),
        headers=AUTH_HEADER,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["error"]["code"] == -32601
