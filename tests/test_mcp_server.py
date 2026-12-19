"""A1686: hermetic tests for the CutDesk MCP server (cutdesk_mcp/server.py, cutdesk_mcp/tools.py).

Self-contained: inserts the repo root into sys.path and patches the cutdesk
core modules in sys.modules BEFORE importing cutdesk_mcp.server and cutdesk_mcp.tools, so the
suite never touches real project data, ffmpeg, the GPU or the queue worker.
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

import pytest
from fastapi.testclient import TestClient

TEST_BEARER = "test-bearer-value-a1686"
AUTH_HEADER = {"Authorization": "Bearer " + TEST_BEARER}

CORE_MODULES = [
    "project", "project.store", "project.model", "project.assets",
    "timeline", "timeline.edits",
    "engine", "engine.probe", "engine.ffmpeg", "engine.render",
    "jobqueue", "jobqueue.jobs",
    "presets", "presets.platforms",
    "visual", "visual.overlay",
    "audio", "audio.duck", "audio.loudness",
    "captions", "captions.whisper", "captions.burn",
]

WRITE_TOOL_NAMES = {
    "create_project", "add_clip", "trim", "split", "move", "render",
    "cancel_job", "overlay_logo", "duck_music", "loudness", "transcribe_caption",
    "import_asset",
}


def _install_mocks() -> dict:
    """Patch every cutdesk core module in sys.modules; return the patchers."""
    mocks = {name: mock.MagicMock(name=name) for name in CORE_MODULES}
    # Wire parent -> child so ``from pkg import mod`` inside the handlers
    # resolves to the exact mocked module objects, not auto-generated children.
    mocks["project"].store = mocks["project.store"]
    mocks["project"].model = mocks["project.model"]
    mocks["project"].assets = mocks["project.assets"]
    mocks["timeline"].edits = mocks["timeline.edits"]
    mocks["engine"].probe = mocks["engine.probe"]
    mocks["engine"].ffmpeg = mocks["engine.ffmpeg"]
    mocks["engine"].render = mocks["engine.render"]
    mocks["jobqueue"].jobs = mocks["jobqueue.jobs"]
    mocks["presets"].platforms = mocks["presets.platforms"]
    mocks["visual"].overlay = mocks["visual.overlay"]
    mocks["audio"].duck = mocks["audio.duck"]
    mocks["audio"].loudness = mocks["audio.loudness"]
    mocks["captions"].whisper = mocks["captions.whisper"]
    mocks["captions"].burn = mocks["captions.burn"]
    patches = {}
    for name, module in mocks.items():
        patches[name] = mock.patch.dict(sys.modules, {name: module})
    for patcher in patches.values():
        patcher.start()
    return patches


_mock_patches: dict = {}


def setup_module() -> None:
    _mock_patches.update(_install_mocks())
    # Give the installed mocks realistic return values, then import the server
    # only after the core modules are patched.
    store = sys.modules["project.store"]
    store.create_project.return_value = {"name": "demo", "preset": "shorts", "version": 1}
    store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1}
    store.list_projects.return_value = ["demo"]

    assets = sys.modules["project.assets"]
    assets.register_asset.return_value = {
        "path": "C:/media/demo-asset.mp4",
        "probe": {
            "duration": 12.5, "fps": 30.0, "width": 1080, "height": 1920,
            "video_codec": "h264", "audio_codec": "aac", "audio_channels": 2,
            "sha256": "a" * 64,
        },
        "imported_at": "2026-12-19T00:00:00+00:00", "imported_by": "mcp",
        "asset_id": "a" * 64,
    }
    assets.resolve_asset_path.return_value = "C:/media/asset-one.wav"
    assets.resolve_project_media.return_value = "C:/media/asset-one.wav"
    assets.list_assets.return_value = [{
        "asset_id": "a" * 64, "path": "C:/media/asset-one.wav", "duration": 12.5,
        "fps": 30.0, "resolution": "1080x1920", "has_audio": True, "loudness": False,
        "imported_at": "2026-12-19T00:00:00+00:00", "imported_by": "mcp",
    }]
    assets.get_asset_info.return_value = dict(assets.list_assets.return_value[0])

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
    # A1785: transcribe_caption submits an asynchronous GPU job through
    # jobs_module.submit; the stub executes the callable synchronously so the
    # job body's effects (captions.whisper.transcribe) stay observable, and
    # returns the real string job id so the response is JSON-serialisable.
    def _fake_submit(fn, *args, **kwargs):
        fn()
        return "job-abc123"
    jobs.submit.side_effect = _fake_submit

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
    # A1785: the handler calls resolve_whisper_config() and passes the result
    # through the response; stub it to a plain dict so no MagicMock leaks into
    # the JSON body.
    whisper.resolve_whisper_config.return_value = {"model_name": "medium", "device": "cuda"}
    whisper.transcribe.return_value = [
        {"text": "hello", "start": 0.0, "end": 0.5},
        {"text": "world", "start": 0.5, "end": 1.0},
    ]
    whisper.DEFAULT_WHISPER_CONFIG = {"model_name": "medium", "device": "cuda"}

    burn = sys.modules["captions.burn"]
    burn.load_caption_style.return_value = {"text": "CAPTION"}
    burn.build_burn_filter_graph.return_value = "drawtext-filter"

    # The server refuses to build without a token; provide one before import.
    os.environ['CUTDESK_MCP_TOKEN'] = TEST_BEARER
    # Import the server first: it restores the base _TIMELINES export that
    # cutdesk_mcp.tools imports from cutdesk_mcp.tools_core (A1739 removed it).
    import cutdesk_mcp.server as server_module  # noqa: F401  (imported for its app)
    import cutdesk_mcp.tools as tools_module
    tools_module._TIMELINES.clear()


def teardown_module() -> None:
    for patcher in _mock_patches.values():
        patcher.stop()
    _mock_patches.clear()


def _client() -> TestClient:
    import cutdesk_mcp.server as server_module
    return TestClient(server_module.app)


def test_tool_schemas():
    import cutdesk_mcp.tools as tools_module

    assert tools_module.TOOLS, "the tool registry must not be empty"
    for name, entry in tools_module.TOOLS.items():
        schema, handler = entry
        is_write = "dry_run" in schema.get("properties", {})
        assert callable(handler), "tool '{}' has no handler".format(name)
        assert schema.get("type") == "object", "tool '{}' schema must be a JSON Schema object".format(name)
        assert isinstance(schema.get("properties"), dict), "tool '{}' schema needs a properties block".format(name)
        if is_write:
            assert name in WRITE_TOOL_NAMES
            dry_run = schema["properties"].get("dry_run")
            assert dry_run is not None, "write tool '{}' must expose dry_run".format(name)
            assert dry_run.get("type") == "boolean", "dry_run of '{}' must be a boolean".format(name)
    for name in WRITE_TOOL_NAMES:
        assert name in tools_module.TOOLS, "write tool '{}' is missing from TOOLS".format(name)


def test_tool_descriptions_and_names():
    import cutdesk_mcp.tools as tools_module

    expected = {
        "create_project", "open_project", "list_projects", "import_asset",
        "list_assets", "get_asset_info",
        "add_clip", "trim", "split", "move", "get_timeline", "render",
        "get_job", "cancel_job", "list_jobs", "overlay_logo", "duck_music",
        "loudness", "transcribe_caption",
    }
    assert set(tools_module.TOOLS) == expected
    assert len(tools_module.TOOLS) == 19
    for name, entry in tools_module.TOOLS.items():
        schema, handler = entry
        description = schema.get("description")
        assert isinstance(description, str) and description, \
            "tool '{}' must carry a non-empty description".format(name)
        assert callable(handler), "tool '{}' has no handler".format(name)
        assert schema.get("type") == "object"
        assert isinstance(schema.get("properties"), dict)
    # WRITE_TOOLS holds the 12 write names; each exposes dry_run.
    assert tools_module.WRITE_TOOLS == WRITE_TOOL_NAMES
    assert len(tools_module.WRITE_TOOLS) == 12
    for name in WRITE_TOOL_NAMES:
        schema = tools_module.TOOLS[name][0]
        assert schema["properties"].get("dry_run", {}).get("type") == "boolean"


def test_domain_modules_own_handlers():
    import cutdesk_mcp.tools as tools_module
    import cutdesk_mcp.tools_core as tools_core
    import cutdesk_mcp.tools_media as tools_media

    assert tools_module.TOOLS["trim"][1] is tools_core._trim
    assert tools_module.TOOLS["duck_music"][1] is tools_media._duck_music
    # One shared timeline cache: clearing either view clears the same dict.
    assert tools_module._TIMELINES is tools_core._TIMELINES


def test_duplicate_tool_name_raises():
    import cutdesk_mcp.tools as tools_module
    import cutdesk_mcp.tools_core as tools_core

    registry = tools_module._ToolRegistry()
    registry.add("trim", "Trim a clip.", {"type": "object", "properties": {}},
                 lambda args: args)
    with pytest.raises(ValueError) as excinfo:
        tools_core.register(registry)
    assert "trim" in str(excinfo.value)


def test_auth_accept_and_reject():
    client = _client()
    response = client.post("/tools/list_projects", json={}, headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    body = response.json()
    assert "result" in body and "note" in body

    response = client.post("/tools/list_projects", json={}, headers={"Authorization": "Bearer wrong-token"})
    assert response.status_code == 401

    response = client.post("/tools/list_projects", json={})
    assert response.status_code == 401

    response = client.post("/tools/list_projects", json={}, headers={"Authorization": TEST_BEARER})
    assert response.status_code == 401  # bearer scheme missing


def test_no_token_refuses_startup():
    import cutdesk_mcp.server as server_module

    with mock.patch.dict(server_module.os.environ, {}, clear=True), \
            mock.patch.object(server_module, "_read_local_token", return_value=None):
        with pytest.raises(RuntimeError) as excinfo:
            server_module.create_app()
    message = str(excinfo.value)
    assert "CUTDESK_MCP_TOKEN" in message
    assert "config.local.toml" in message


def test_dry_run_write_tool():
    import cutdesk_mcp.tools as tools_module

    client = _client()
    response = client.post("/tools/create_project", json={"name": "demo", "preset": "shorts", "dry_run": True},
                           headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    body = response.json()
    assert "result" in body and "note" in body
    assert body["result"]["dry_run"] is True
    assert body["result"]["name"] == "demo"
    assert body["result"]["preset"] == "shorts"
    assert isinstance(body["note"], str) and body["note"]
    # The mutating core function must not have been called for a dry run.
    assert sys.modules["project.store"].create_project.call_count == 0
    schema = tools_module.TOOLS["create_project"][0]
    assert schema["properties"]["dry_run"]["type"] == "boolean"  # create_project is a write tool


def test_structured_result_and_note():
    client = _client()
    response = client.post("/tools/list_projects", json={}, headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    body = response.json()
    assert "result" in body and "note" in body
    assert isinstance(body["note"], str) and body["note"]

    # A failing core call must return an error body saying what to fix.
    store = sys.modules["project.store"]
    store.open_project.side_effect = ValueError("project 'ghost' does not exist")
    try:
        response = client.post("/tools/open_project", json={"project_id": "ghost"}, headers=AUTH_HEADER)
        assert response.status_code in (400, 500), response.text
        error_body = response.json()
        assert "error" in error_body
        assert isinstance(error_body["error"], str) and error_body["error"]
    finally:
        store.open_project.side_effect = None


def test_health():
    client = _client()
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == "1.0"
    assert "tool_count" in body


def test_health_reports_version_and_tool_count():
    import cutdesk_mcp.tools as tools_module

    client = _client()
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == "1.0"
    assert body["tool_count"] == len(tools_module.TOOLS)


def test_import_asset_is_write_tool_and_dry_run():
    import cutdesk_mcp.tools as tools_module

    assert tools_module.WRITE_TOOLS == WRITE_TOOL_NAMES
    assert "import_asset" in tools_module.WRITE_TOOLS
    schema = tools_module.TOOLS["import_asset"][0]
    assert schema["properties"]["dry_run"]["type"] == "boolean"
    assert schema["properties"]["measure_loudness"]["type"] == "boolean"

    assets = sys.modules["project.assets"]
    assets.register_asset.reset_mock()
    client = _client()

    response = client.post("/tools/import_asset", json={"path": "demo.mp4", "dry_run": True},
                           headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["result"]["dry_run"] is True
    assert body["result"]["path"] == "demo.mp4"
    assert assets.register_asset.call_count == 0

    response = client.post("/tools/import_asset", json={"path": "demo.mp4"}, headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["result"]["asset_id"] == "a" * 64
    assert isinstance(body["note"], str) and body["note"]
    assert assets.register_asset.call_count == 1


def test_import_asset_outside_root_error_names_roots_and_key():
    client = _client()
    assets = sys.modules["project.assets"]
    # The real register_asset() runs check_allowed_path() first, so the refusal
    # has to come out of register_asset: a MagicMock would return 200 and the
    # allow-list error would never surface.
    refusal = ValueError(
        "import_asset: path 'C:/elsewhere/demo.mp4' is outside the allowed media roots "
        "C:/media; C:/work; add its folder to [paths] media_roots in config.local.toml"
    )
    assets.register_asset.side_effect = refusal
    try:
        response = client.post("/tools/import_asset", json={"path": "C:/elsewhere/demo.mp4"},
                               headers=AUTH_HEADER)
        assert response.status_code == 400, response.text
        error_body = response.json()
        assert "error" in error_body
        assert "[paths] media_roots" in error_body["error"]
        assert "C:/media" in error_body["error"] and "C:/work" in error_body["error"]
        assert "C:/elsewhere/demo.mp4" in error_body["error"]
    finally:
        assets.register_asset.side_effect = None


def test_loudness_resolves_asset_path_not_project_id():
    client = _client()
    assets = sys.modules["project.assets"]
    loudness = sys.modules["audio.loudness"]
    assets.resolve_project_media.reset_mock()
    loudness.measure_loudness.reset_mock()

    response = client.post("/tools/loudness", json={"project_id": "demo"}, headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    assert assets.resolve_project_media.call_count == 1
    assert loudness.measure_loudness.call_count == 1
    resolved_path = assets.resolve_project_media.return_value
    assert loudness.measure_loudness.call_args[0][0] == resolved_path
    # The project id is never passed to the loudness measurement.
    assert all("demo" not in str(call) for call in loudness.measure_loudness.call_args_list)
    assert "measurement" in response.json()["result"]


def test_loudness_no_audio_asset_clear_error():
    client = _client()
    assets = sys.modules["project.assets"]
    assets.resolve_project_media.side_effect = ValueError(
        "loudness: project 'demo' has no audio clip; add_clip on an audio or voice "
        "track with an imported audio asset_id, or pass asset_id"
    )
    try:
        response = client.post("/tools/loudness", json={"project_id": "demo"}, headers=AUTH_HEADER)
        assert response.status_code == 400, response.text
        error_body = response.json()
        assert "error" in error_body
        assert "demo" in error_body["error"]
        assert "add_clip" in error_body["error"]
    finally:
        assets.resolve_project_media.side_effect = None


def test_transcribe_caption_resolves_default_asset(tmp_path):
    client = _client()
    assets = sys.modules["project.assets"]
    whisper = sys.modules["captions.whisper"]
    assets.resolve_project_media.reset_mock()
    assets.resolve_asset_path.reset_mock()
    whisper.transcribe.reset_mock()

    response = client.post("/tools/transcribe_caption",
                           json={"project_id": "demo", "project_dir": str(tmp_path)},
                           headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["result"]["status"] == "queued"
    assert body["result"]["job_id"] == "job-abc123"
    assert assets.resolve_project_media.call_count == 1
    kinds = assets.resolve_project_media.call_args.kwargs["track_kinds"]
    assert tuple(kinds) == ("voice", "video")
    resolved_path = assets.resolve_project_media.return_value
    assert whisper.transcribe.call_count == 1
    assert whisper.transcribe.call_args[0][0] == resolved_path
    # The project id is never passed to the transcriber.
    assert all("demo" not in str(call) for call in whisper.transcribe.call_args_list)

    # A changed-since-import failure surfaces as a clear error: the handler
    # catches the ValueError from the resolver itself and returns HTTP 200
    # carrying {"result": {"error": ...}} (only an escaping ValueError
    # becomes a 400), so the error contract is checked on the body.
    assets.resolve_asset_path.side_effect = ValueError(
        "asset 'a' * 64 changed since import; re-import the file")
    assets.resolve_project_media.side_effect = lambda pid, **kwargs: \
        assets.resolve_asset_path(kwargs.get("asset_id") or "deadbeef")
    try:
        response = client.post("/tools/transcribe_caption", json={"project_id": "demo"},
                               headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        error_body = response.json()
        assert "error" in error_body["result"]
        assert "changed since import" in error_body["result"]["error"]
    finally:
        assets.resolve_asset_path.side_effect = None
        assets.resolve_project_media.side_effect = None


def test_list_assets_and_get_asset_info_tools():
    client = _client()

    response = client.post("/tools/list_assets", json={"filter": ""}, headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    body = response.json()
    assert "result" in body and "note" in body
    assert body["result"]["count"] == 1

    response = client.post("/tools/get_asset_info", json={"asset_id": "a" * 64},
                           headers=AUTH_HEADER)
    assert response.status_code == 200, response.text
    body = response.json()
    assert "result" in body and "note" in body
    assert body["result"]["asset_id"] == "a" * 64
