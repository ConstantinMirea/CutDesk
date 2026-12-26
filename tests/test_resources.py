"""A1764: hermetic tests for read-only MCP resources.

In-process FastAPI TestClient; core store/preset/config lookups are patched
with mock modules installed before importing cutdesk_mcp.server, and the
brand manifest is written under tmp_path. No network, ffmpeg, or real data.
"""

from __future__ import annotations

import json
import os
import re
import sys
import types
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from conftest import session_bearer_token

from fastapi.testclient import TestClient


CORE_MODULES = [
    "project", "project.store", "project.model", "project.assets",
    "timeline", "timeline.edits",
    "engine", "engine.config", "engine.probe", "engine.ffmpeg", "engine.render", "engine.plugins",
    "jobqueue", "jobqueue.jobs",
    "presets", "presets.platforms",
    "visual", "visual.overlay",
    "audio", "audio.duck", "audio.loudness",
    "captions", "captions.whisper", "captions.burn",
]

EXPECTED_URIS = [
    "cutdesk://projects",
    "cutdesk://presets",
    "cutdesk://fonts",
    "cutdesk://luts",
    "cutdesk://templates",
    "cutdesk://brand-kit",
]

MACHINE_NAMES = ("host-a", "host-b", "host-c", "host-d", "host-e")


def _auth_header():
    return {"Authorization": "Bearer " + os.environ["CUTDESK_MCP_TOKEN"]}


def _install_mocks() -> dict:
    mocks = {name: mock.MagicMock(name=name) for name in CORE_MODULES}
    mocks["project"].store = mocks["project.store"]
    mocks["project"].model = mocks["project.model"]
    mocks["project"].assets = mocks["project.assets"]
    mocks["timeline"].edits = mocks["timeline.edits"]
    mocks["engine"].probe = mocks["engine.probe"]
    mocks["engine"].config = mocks["engine.config"]
    mocks["engine"].ffmpeg = mocks["engine.ffmpeg"]
    mocks["engine"].render = mocks["engine.render"]
    mocks["engine"].plugins = mocks["engine.plugins"]
    mocks["jobqueue"].jobs = mocks["jobqueue.jobs"]
    mocks["presets"].platforms = mocks["presets.platforms"]
    mocks["visual"].overlay = mocks["visual.overlay"]
    mocks["audio"].duck = mocks["audio.duck"]
    mocks["audio"].loudness = mocks["audio.loudness"]
    mocks["captions"].whisper = mocks["captions.whisper"]
    mocks["captions"].burn = mocks["captions.burn"]
    for name, module in mocks.items():
        sys.modules[name] = module
    return mocks


_sys_modules_before = None
_token_before = object()


def setup_module() -> None:
    global _sys_modules_before, _token_before
    _sys_modules_before = dict(sys.modules)
    _token_before = os.environ.get("CUTDESK_MCP_TOKEN", object())
    _install_mocks()
    store = sys.modules["project.store"]
    store.create_project.return_value = {"name": "demo", "preset": "shorts", "version": 1}
    store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1,
                                       "tracks": [], "render_settings": {}}
    store.list_projects.return_value = ["demo"]
    store.duplicate_project.return_value = {"name": "demo-copy", "preset": "shorts", "version": 1}
    store.delete_project.return_value = None
    assets = sys.modules["project.assets"]
    assets.register_asset.return_value = {"asset_id": "a" * 64}
    assets.resolve_asset_path.return_value = "asset.mp4"
    assets.resolve_project_media.return_value = "asset.mp4"
    assets.list_assets.return_value = []
    sys.modules["engine.probe"].probe_asset.return_value = {"duration": 1.0}
    sys.modules["engine.render"].render.return_value = "job-abc123"
    sys.modules["engine.plugins"].load_plugins.return_value = []
    jobs = sys.modules["jobqueue.jobs"]
    jobs.get_job.return_value = types.SimpleNamespace(
        job_id="job-abc123", status="queued", progress=0.0, eta_seconds=None, output={})
    jobs.cancel_job.return_value = True
    jobs.retry_job.return_value = True
    jobs.list_jobs.return_value = []
    def _fake_submit(fn, *args, **kwargs):
        fn()
        return "job-abc123"
    jobs.submit.side_effect = _fake_submit
    platforms = sys.modules["presets.platforms"]
    platforms.get_preset.return_value = types.SimpleNamespace(name="shorts")
    platforms.PLATFORMS = {"shorts": platforms.get_preset.return_value,
                           "reels": platforms.get_preset.return_value}
    overlay = sys.modules["visual.overlay"]
    overlay.load_brand_manifest.return_value = None
    overlay.resolve_logo_path.return_value = "logo.png"
    overlay.build_overlay_filter.return_value = "overlay-filter"
    sys.modules["audio.duck"].build_duck_filter.return_value = "duck-filter"
    sys.modules["audio.duck"].DEFAULT_DUCK = {"threshold_db": -30}
    loudness = sys.modules["audio.loudness"]
    loudness.measure_loudness.return_value = {"input_i": -20.0}
    loudness.loudnorm_filter.return_value = "loudnorm"
    whisper = sys.modules["captions.whisper"]
    whisper.resolve_whisper_config.return_value = {"model_name": "medium", "device": "cuda"}
    whisper.transcribe.return_value = []
    sys.modules["captions.burn"].load_caption_style.return_value = {"text": "CAPTION"}
    sys.modules["captions.burn"].build_burn_filter_graph.return_value = "filter"
    os.environ["CUTDESK_MCP_TOKEN"] = session_bearer_token()
    import cutdesk_mcp.server as server_module  # noqa: F401
    server_module.app = server_module.create_app()
    import cutdesk_mcp.tools as tools_module  # noqa: F401
    try:
        tools_module._TIMELINES.clear()
    except Exception:
        pass


def teardown_module() -> None:
    if _sys_modules_before is None:
        return
    sys.modules.clear()
    sys.modules.update(_sys_modules_before)
    if _token_before is None:
        os.environ.pop("CUTDESK_MCP_TOKEN", None)
    elif isinstance(_token_before, str):
        os.environ["CUTDESK_MCP_TOKEN"] = _token_before
    else:
        os.environ.pop("CUTDESK_MCP_TOKEN", None)


def _client() -> TestClient:
    import cutdesk_mcp.server as server_module
    return TestClient(server_module.app)


def _rpc(method, request_id=1, params=None):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def _post(method, params=None, headers=None):
    return _client().post("/mcp", json=_rpc(method, params=params),
                          headers=_auth_header() if headers is None else headers)


def _read(uri):
    response = _post("resources/read", params={"uri": uri})
    assert response.status_code == 200, response.text
    body = response.json()
    assert "error" not in body, body
    contents = body["result"]["contents"]
    assert len(contents) == 1
    assert contents[0]["uri"] == uri
    assert contents[0]["mimeType"] == "application/json"
    return contents[0]["text"], body


def _manifest(tmp_path, **overrides):
    data = {
        "name": "Acme",
        "url": "example.invalid",
        "kit_path": chr(92) * 2 + "share" + chr(92) + "kit",
        "colors": {"primary": "#ff0000"},
        "fonts": {"display": {"file": "fonts/Acme-Bold.ttf"},
                  "body": {"file": "fonts/Acme-Regular.ttf"}},
        "logos": {"primary": "logos/primary.png", "secondary": "logos/secondary.png"},
    }
    data.update(overrides)
    path = tmp_path / "brand.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_resources_list_enumerates_six_uris():
    response = _post("resources/list")
    assert response.status_code == 200, response.text
    resources = response.json()["result"]["resources"]
    assert [entry["uri"] for entry in resources] == EXPECTED_URIS
    for entry in resources:
        assert entry["mimeType"] == "application/json"
        assert entry["name"] and entry["description"]


def test_resources_read_brand_kit_is_sanitised(tmp_path):
    manifest_path = _manifest(tmp_path)
    with mock.patch.object(sys.modules["visual.overlay"], "load_brand_manifest",
                           side_effect=lambda path=None: json.loads(
                               Path(path or manifest_path).read_text(encoding="utf-8"))):
        text, _body = _read("cutdesk://brand-kit")
    payload = json.loads(text)
    assert set(payload) == {"name", "url", "colors", "fonts", "logos"}
    assert payload["name"] == "Acme"
    assert payload["url"] == "example.invalid"
    assert payload["colors"] == {"primary": "#ff0000"}
    assert payload["fonts"] == ["Acme-Bold.ttf", "Acme-Regular.ttf"]
    assert payload["logos"] == ["primary", "secondary"]
    assert "kit_path" not in text
    assert chr(92) not in text
    assert not re.search(r"[A-Za-z]:", text)
    for machine in MACHINE_NAMES:
        assert machine not in text


def test_mirror_tools_match_resources(tmp_path):
    manifest_path = _manifest(tmp_path)
    overlay = sys.modules["visual.overlay"]
    with mock.patch.object(overlay, "load_brand_manifest",
                           return_value=json.loads(manifest_path.read_text(encoding="utf-8"))), \
         mock.patch.object(sys.modules["engine.config"], "get_config",
                           return_value={"resources": {}}), \
         mock.patch.object(sys.modules["presets.platforms"], "PLATFORMS",
                           {"shorts": object(), "reels": object()}):
        expected = {}
        for uri in EXPECTED_URIS[1:]:
            text, _body = _read(uri)
            expected[uri] = json.loads(text)
        import cutdesk_mcp.server as server_module
        served_registry = server_module.app.state.mcp_registry
        mirror = {
            "list_presets": "cutdesk://presets",
            "list_fonts": "cutdesk://fonts",
            "list_luts": "cutdesk://luts",
            "list_templates": "cutdesk://templates",
            "list_brand_kit": "cutdesk://brand-kit",
        }
        for name, uri in mirror.items():
            assert name in served_registry, name
            schema, handler = served_registry[name]
            assert isinstance(schema.get("description"), str) and schema["description"]
            assert schema.get("type") == "object"
            assert isinstance(schema.get("properties"), dict)
            assert "dry_run" not in schema.get("properties", {})
            result = handler({})
            assert result["result"] == expected[uri]
            assert uri in result["note"]


def test_rest_tools_serve_the_five_mirror_tools(tmp_path):
    manifest_path = _manifest(tmp_path)
    overlay = sys.modules["visual.overlay"]
    with mock.patch.object(overlay, "load_brand_manifest",
                           return_value=json.loads(manifest_path.read_text(encoding="utf-8"))), \
         mock.patch.object(sys.modules["engine.config"], "get_config",
                           return_value={"resources": {}}), \
         mock.patch.object(sys.modules["presets.platforms"], "PLATFORMS",
                           {"shorts": object(), "reels": object()}):
        mirror = {
            "list_presets": "cutdesk://presets",
            "list_fonts": "cutdesk://fonts",
            "list_luts": "cutdesk://luts",
            "list_templates": "cutdesk://templates",
            "list_brand_kit": "cutdesk://brand-kit",
        }
        client = _client()
        for name, uri in mirror.items():
            text, _body = _read(uri)
            expected = json.loads(text)
            response = client.post("/tools/" + name, json={}, headers=_auth_header())
            assert response.status_code == 200, response.text
            assert response.json()["result"] == expected


def test_rest_unknown_tool_returns_404():
    response = _client().post("/tools/no_such_tool_xyz", json={}, headers=_auth_header())
    assert response.status_code == 404
    assert response.json()["error"].startswith("Unknown tool 'no_such_tool_xyz'")
    import cutdesk_mcp.tools as tools_module
    assert response.json()["error"] == "Unknown tool 'no_such_tool_xyz'; known tools are {}".format(sorted(tools_module.TOOLS))


def test_rest_malformed_json_returns_400():
    response = _client().post(
        "/tools/list_presets", content=b'{"args": ',
        headers={**_auth_header(), "Content-Type": "application/json"})
    assert response.status_code == 400
    assert "not valid JSON" in response.json()["error"]


def test_unreadable_brand_kit_returns_resource_error_not_500(tmp_path):
    missing = tmp_path / "missing-brand.json"
    with mock.patch.object(sys.modules["visual.overlay"], "load_brand_manifest",
                           side_effect=FileNotFoundError(str(missing))):
        response = _post("resources/read", params={"uri": "cutdesk://brand-kit"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["error"]["code"] == -32002
    assert "brand.json" in body["error"]["message"]


def test_unknown_resource_uri_returns_clear_error():
    response = _post("resources/read", params={"uri": "cutdesk://nope"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["error"]["code"] == -32002
    assert "cutdesk://nope" in body["error"]["message"]
    assert "cutdesk://projects" in body["error"]["message"]


def test_resources_require_bearer_auth():
    response = _client().post("/mcp", json=_rpc("resources/list"))
    assert response.status_code == 401
    assert "resources" not in response.text
    response = _client().post("/mcp", json=_rpc("resources/list"),
                              headers={"Authorization": "Bearer wrong-token"})
    assert response.status_code == 401
    assert "resources" not in response.text
