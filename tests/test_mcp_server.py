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
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
from fastapi.testclient import TestClient

TEST_BEARER = "test-bearer-value-a1686"
AUTH_HEADER = {"Authorization": "Bearer " + TEST_BEARER}

CORE_MODULES = [
    "project", "project.store", "project.model", "project.assets",
    "timeline", "timeline.edits",
    "engine", "engine.config", "engine.probe", "engine.ffmpeg", "engine.render", "engine.compose", "engine.plugins",
    "jobqueue", "jobqueue.jobs",
    "presets", "presets.platforms",
    "visual", "visual.overlay", "visual.waveform",
    "audio", "audio.duck", "audio.envelope", "audio.loudness",
    "captions", "captions.whisper", "captions.burn",
]

def _install_mocks() -> dict:
    """Patch every cutdesk core module in sys.modules; return the mocks dict."""
    mocks = {name: mock.MagicMock(name=name) for name in CORE_MODULES}
    # Wire parent -> child so ``from pkg import mod`` inside the handlers
    # resolves to the exact mocked module objects, not auto-generated children.
    mocks["project"].store = mocks["project.store"]
    mocks["project"].model = mocks["project.model"]
    mocks["project"].assets = mocks["project.assets"]
    mocks["timeline"].edits = mocks["timeline.edits"]
    mocks["engine"].probe = mocks["engine.probe"]
    mocks["engine"].config = mocks["engine.config"]
    mocks["engine"].ffmpeg = mocks["engine.ffmpeg"]
    mocks["engine"].render = mocks["engine.render"]
    mocks["engine"].compose = mocks["engine.compose"]
    mocks["engine"].plugins = mocks["engine.plugins"]
    mocks["jobqueue"].jobs = mocks["jobqueue.jobs"]
    mocks["presets"].platforms = mocks["presets.platforms"]
    mocks["visual"].overlay = mocks["visual.overlay"]
    mocks["visual"].waveform = mocks["visual.waveform"]
    mocks["audio"].duck = mocks["audio.duck"]
    mocks["audio"].envelope = mocks["audio.envelope"]
    mocks["audio"].loudness = mocks["audio.loudness"]
    mocks["captions"].whisper = mocks["captions.whisper"]
    mocks["captions"].burn = mocks["captions.burn"]
    for name, module in mocks.items():
        sys.modules[name] = module
    return mocks


def _install_real_compose() -> None:
    """A1782: set_fit's fit-filter preview and _fit_modes use the real
    engine.compose FIT_MODES/_fit_filter. The mocked parent package would
    answer ``from engine import compose`` with a MagicMock, so load the real
    compose module by file path and rebind BOTH sys.modules and the parent
    package attribute."""
    import importlib.util

    compose_path = REPO_ROOT / "engine" / "compose.py"
    spec = importlib.util.spec_from_file_location("engine.compose", compose_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["engine.compose"] = module
    sys.modules["engine"].compose = module


_mock_patches: dict = {}
_TOOLS_KEYS_BEFORE: set | None = None
_sys_modules_before: dict | None = None
_TOKEN_MISSING = object()
_token_before = _TOKEN_MISSING
_MISSING_ATTR = object()
_parent_child_before: dict = {}


#: Parent package -> child module names, used to re-bind package attributes
#: after the session-wide MagicMock install is torn down (A1813).
_PARENT_CHILDREN = {
    "project": ("store", "model", "assets"),
    "timeline": ("edits",),
    "engine": ("config", "probe", "ffmpeg", "render", "compose", "plugins"),
    "jobqueue": ("jobs",),
    "presets": ("platforms",),
    "visual": ("overlay", "waveform"),
    "audio": ("duck", "loudness", "envelope"),
    "captions": ("whisper", "burn"),
}


def _restore_core_modules() -> None:
    """Undo the MagicMock install by restoring the exact pre-setup state.

    Restoring the snapshot taken at the start of setup_module() puts the
    original module objects back for every changed key and removes keys
    added during setup (including the cutdesk_mcp modules imported against
    the mocks), without creating re-imported replacements that differ from
    the objects other test files bound at collection time. Parent package
    child attributes and CUTDESK_MCP_TOKEN are likewise restored to their
    pre-setup values, undoing _install_real_compose()'s rebinds. A final
    per-name isinstance MagicMock sweep and identity check verify the end
    state instead of assuming it.
    """
    _mock_patches.clear()
    if _sys_modules_before is None:
        return
    sys.modules.clear()
    sys.modules.update(_sys_modules_before)
    for parent, children in _PARENT_CHILDREN.items():
        parent_module = sys.modules.get(parent)
        if parent_module is None or isinstance(parent_module, mock.MagicMock):
            continue
        for child in children:
            saved = _parent_child_before.get((parent, child), _MISSING_ATTR)
            if saved is _MISSING_ATTR:
                if child in getattr(parent_module, "__dict__", {}):
                    delattr(parent_module, child)
            else:
                setattr(parent_module, child, saved)
    if _token_before is _TOKEN_MISSING:
        os.environ.pop("CUTDESK_MCP_TOKEN", None)
    else:
        os.environ["CUTDESK_MCP_TOKEN"] = _token_before
    for name in CORE_MODULES:
        assert sys.modules.get(name) is _sys_modules_before.get(name), \
            "sys.modules['{}'] was not restored to its pre-setup object".format(name)
        assert not isinstance(sys.modules.get(name), mock.MagicMock), \
            "A1813: sys.modules still holds a MagicMock for '{}' after teardown".format(name)
    if _token_before is _TOKEN_MISSING:
        assert "CUTDESK_MCP_TOKEN" not in os.environ, \
            "CUTDESK_MCP_TOKEN should be absent after teardown"
    else:
        assert os.environ.get("CUTDESK_MCP_TOKEN") == _token_before, \
            "CUTDESK_MCP_TOKEN was not restored to its pre-setup value"


def setup_module() -> None:
    global _sys_modules_before, _token_before, _parent_child_before, _TOOLS_KEYS_BEFORE
    _sys_modules_before = dict(sys.modules)
    _token_before = os.environ.get("CUTDESK_MCP_TOKEN", _TOKEN_MISSING)
    _parent_child_before = {}
    for parent, children in _PARENT_CHILDREN.items():
        parent_module = sys.modules.get(parent)
        if parent_module is None or isinstance(parent_module, mock.MagicMock):
            continue
        for child in children:
            _parent_child_before[(parent, child)] = vars(parent_module).get(child, _MISSING_ATTR)
    _mock_patches.update(_install_mocks())
    _install_real_compose()
    # Give the installed mocks realistic return values, then import the server
    # only after the core modules are patched.
    store = sys.modules["project.store"]
    store.create_project.return_value = {"name": "demo", "preset": "shorts", "version": 1}
    # A1782: include tracks/render_settings so timeline.from_project() and the
    # media handlers' store round-trips work against the default open_project mock.
    store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1,
                                       "tracks": [], "render_settings": {}}
    store.list_projects.return_value = ["demo"]
    store.duplicate_project.return_value = {"name": "demo-copy", "preset": "shorts", "version": 1}
    store.delete_project.return_value = None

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
        job_id="job-abc123", status="queued", progress=0.0, eta_seconds=None, output={}, logs=[])
    jobs.cancel_job.return_value = True
    jobs.retry_job.return_value = True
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
    platforms.get_preset.return_value = types.SimpleNamespace(name="shorts", width=1080, height=1920)
    platforms.PLATFORMS = {"shorts": platforms.get_preset.return_value}

    overlay = sys.modules["visual.overlay"]
    overlay.load_brand_manifest.return_value = None
    sys.modules["visual.waveform"].build_filters.return_value = []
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
    # A1883 fix-forward: purge any pre-cached cutdesk_mcp modules first so the
    # module-level app is rebuilt fresh against the mocks above and
    # TEST_BEARER, instead of serving a stale-token app cached by an earlier
    # test file's import. teardown restores _sys_modules_before.
    for _n in [n for n in list(sys.modules) if n == 'cutdesk_mcp' or n.startswith('cutdesk_mcp.')]:
        del sys.modules[_n]
    import cutdesk_mcp.server as server_module  # noqa: F401  (imported for its app)
    import cutdesk_mcp.tools as tools_module
    tools_module._TIMELINES.clear()
    # Snapshot the core registry keys (excluding mirror tools merged in by
    # the server import) so teardown_module can undo that leak.
    import registry_expectations

    _TOOLS_KEYS_BEFORE = registry_expectations.live_tool_names()


def teardown_module() -> None:
    global _TOOLS_KEYS_BEFORE
    if _TOOLS_KEYS_BEFORE is not None:
        import cutdesk_mcp.tools as tools_module
        for name in set(tools_module.TOOLS) - _TOOLS_KEYS_BEFORE:
            del tools_module.TOOLS[name]
        _TOOLS_KEYS_BEFORE = None
    _mock_patches.clear()
    _restore_core_modules()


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
            assert name in tools_module.WRITE_TOOLS
            dry_run = schema["properties"].get("dry_run")
            assert dry_run is not None, "write tool '{}' must expose dry_run".format(name)
            assert dry_run.get("type") == "boolean", "dry_run of '{}' must be a boolean".format(name)
    import registry_expectations

    registry_expectations.assert_registry_shape(tools_module)
    for name in registry_expectations.write_tool_names():
        assert name in tools_module.TOOLS, "tool '{}' is missing from TOOLS".format(name)
        dry_run = tools_module.TOOLS[name][0]["properties"].get("dry_run")
        assert dry_run is not None and dry_run.get("type") == "boolean", \
            "'{}' must expose a boolean dry_run".format(name)


def test_tool_descriptions_and_names():
    import cutdesk_mcp.tools as tools_module
    import registry_expectations

    live = registry_expectations.live_tool_names()
    assert live == registry_expectations.live_tool_names()
    assert live
    registry_expectations.assert_registry_shape(tools_module)
    for name, entry in tools_module.TOOLS.items():
        schema, handler = entry
        description = schema.get("description")
        assert isinstance(description, str) and description, \
            "tool '{}' must carry a non-empty description".format(name)
        assert callable(handler), "tool '{}' has no handler".format(name)
        assert schema.get("type") == "object"
        assert isinstance(schema.get("properties"), dict)
    # WRITE_TOOLS is derived from the live registry; each write tool exposes dry_run.
    assert set(tools_module.WRITE_TOOLS) == registry_expectations.write_tool_names()
    for name in registry_expectations.write_tool_names():
        schema = tools_module.TOOLS[name][0]
        assert schema["properties"].get("dry_run", {}).get("type") == "boolean"


def test_domain_modules_own_handlers():
    import cutdesk_mcp.tools as tools_module
    import cutdesk_mcp.tools_core as tools_core
    import cutdesk_mcp.tools_media as tools_media
    import cutdesk_mcp.tools_render as tools_render
    import cutdesk_mcp.tools_timeline as tools_timeline

    assert tools_module.TOOLS["trim"][1] is tools_core._trim
    assert tools_module.TOOLS["trim"][1] is tools_timeline._trim
    assert tools_module.TOOLS["render"][1] is tools_render._render
    assert tools_module.TOOLS["render"][1] is tools_core._render
    assert tools_module.TOOLS["duck_music"][1] is tools_media._duck_music
    # One shared timeline cache: clearing either view clears the same dict.
    assert tools_module._TIMELINES is tools_core._TIMELINES


def test_duplicate_tool_name_raises():
    import cutdesk_mcp.tools as tools_module
    import cutdesk_mcp.tools_timeline as tools_timeline

    registry = tools_module._ToolRegistry()
    registry.add("trim", "Trim a clip.", {"type": "object", "properties": {}},
                 lambda args: args)
    with pytest.raises(ValueError) as excinfo:
        tools_timeline.register(registry)
    assert "duplicate tool name 'trim' in MCP registry" in str(excinfo.value)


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
    import registry_expectations

    assert set(tools_module.WRITE_TOOLS) == registry_expectations.write_tool_names()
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


# ---------------------------------------------------------------------------
# A1782 P1-11: tool semantics - media tools persist render_settings and the
# new project/job tools exist with clear fix-it errors.
# ---------------------------------------------------------------------------


def _project_store_side_effect(projects):
    """Make project.store.open_project return *projects*['name'] or raise."""
    store = sys.modules["project.store"]

    def _open(name, work_dir=None):
        if name not in projects:
            raise ValueError("project '{}' does not exist".format(name))
        return projects[name]

    return mock.patch.object(store, "open_project", side_effect=_open)


def _job(job_id="job-abc123", status="done", progress=100.0, eta_seconds=0.0,
         output=None, logs=None):
    return types.SimpleNamespace(job_id=job_id, status=status, progress=progress,
                                 eta_seconds=eta_seconds, output=output or {},
                                 logs=logs or [])


def test_overlay_logo_persists_and_reopen_shows_overlay():
    client = _client()
    store = sys.modules["project.store"]
    saved = {}
    project = {"name": "demo", "preset": "shorts", "version": 1,
               "tracks": [], "render_settings": {}}

    def _open(name, work_dir=None):
        if name == "demo":
            return project
        raise ValueError("project '{}' does not exist".format(name))

    def _save(p, work_dir=None):
        saved.update(p)
        project["version"] = p["version"]
        return p

    overlay = sys.modules["visual.overlay"]
    with mock.patch.object(store, "open_project", side_effect=_open), \
            mock.patch.object(store, "save_project", side_effect=_save), \
            mock.patch.object(overlay, "load_brand_manifest",
                              return_value={"kit_path": "brand-kits/primary",
                                            "logos": {"primary": "primary.png"}}):
        response = client.post("/tools/overlay_logo",
                               json={"project_id": "demo", "position": "top-left",
                                     "opacity": 0.8}, headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        body = response.json()
        assert "render_settings" in body["result"]
        assert body["result"]["filter"] == "overlay-filter"
        # Reopening the project still shows the saved overlay entry.
        reopened = store.open_project("demo")
        assert reopened["render_settings"]["logo"]["position"] == "top-left"
        assert reopened["render_settings"]["logo"]["opacity"] == 0.8
        assert "safe_zone" in reopened["render_settings"]["logo"]
        assert saved["render_settings"]["logo"]["position"] == "top-left"


def test_duck_music_without_music_asset_fails_clearly():
    client = _client()
    duck = sys.modules["audio.duck"]
    duck.build_duck_filter.reset_mock()
    response = client.post("/tools/duck_music", json={"project_id": "demo"},
                           headers=AUTH_HEADER)
    assert response.status_code == 400, response.text
    error_body = response.json()
    assert "error" in error_body
    assert "music_asset_id" in error_body["error"]
    # No duck filter is built without a music asset.
    assert duck.build_duck_filter.call_count == 0


def test_loudness_measures_asset_not_project():
    client = _client()
    assets = sys.modules["project.assets"]
    loudness = sys.modules["audio.loudness"]
    store = sys.modules["project.store"]
    saved_calls = []
    # A1782: wire every mock this handler touches inside the test itself. The
    # module-scoped mocks are shared by all tests in the file, so a stale
    # return_value or side_effect left by an earlier test would leak a
    # non-JSON-serialisable MagicMock into the response body.
    assets.resolve_asset_path.reset_mock()
    assets.resolve_asset_path.side_effect = None
    assets.resolve_asset_path.return_value = "C:/media/asset-one.wav"
    assets.resolve_project_media.reset_mock()
    assets.resolve_project_media.side_effect = None
    assets.resolve_project_media.return_value = "C:/media/asset-one.wav"
    loudness.measure_loudness.reset_mock()
    loudness.measure_loudness.side_effect = None
    loudness.measure_loudness.return_value = {"input_i": -20.0, "input_tp": -3.0}
    loudness.loudnorm_filter.side_effect = None
    loudness.loudnorm_filter.return_value = "loudnorm=I=-14:TP=-1"
    store.open_project.side_effect = None
    store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1,
                                       "tracks": [], "render_settings": {}}
    store.save_project.side_effect = None
    store.save_project.return_value = None
    try:
        response = client.post("/tools/loudness",
                               json={"project_id": "demo", "measure_asset_id": "a" * 64},
                               headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        assert assets.resolve_asset_path.call_count == 1
        assert str(assets.resolve_asset_path.call_args[0][0]) == "a" * 64
        resolved_path = assets.resolve_asset_path.return_value
        assert loudness.measure_loudness.call_count == 1
        assert loudness.measure_loudness.call_args[0][0] == resolved_path
        # The measurement lands in render_settings, not just the response.
        saved_calls.clear()

        def _save(p, work_dir=None):
            saved_calls.append(p)
            return p

        with mock.patch.object(sys.modules["project.store"], "save_project",
                               side_effect=_save):
            response = client.post("/tools/loudness",
                                   json={"project_id": "demo", "measure_asset_id": "a" * 64},
                                   headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        assert saved_calls
        loud_entry = saved_calls[-1]["render_settings"]["loudness"]
        assert loud_entry["target_integrated_lufs"] == -14.0
        assert loud_entry["target_true_peak_dbtp"] == -1.0
        # A project id is never accepted as an asset.
        assets.resolve_asset_path.side_effect = ValueError(
            "unknown asset_id 'demo'; run the list_assets tool")
        response = client.post("/tools/loudness",
                               json={"project_id": "demo", "measure_asset_id": "demo"},
                               headers=AUTH_HEADER)
        assert response.status_code == 400, response.text
        error_body = response.json()
        assert "error" in error_body
        assert "measure_asset_id" in error_body["error"]
    finally:
        assets.resolve_asset_path.side_effect = None


def test_set_fit_and_media_tools_return_saved_settings_and_preview():
    client = _client()
    projects = {"demo": {"name": "demo", "preset": "shorts", "version": 1,
                         "tracks": [], "render_settings": {}}}
    with _project_store_side_effect(projects):
        response = client.post("/tools/set_fit", json={"project_id": "demo",
                                                       "mode": "crop"},
                               headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        body = response.json()
        assert "render_settings" in body["result"] and "filter" in body["result"]
        assert "crop" in body["result"]["filter"]
        assert projects["demo"]["render_settings"]["fit"] == "crop"
        # An unknown fit mode is a clear fix-it error, not a crash.
        response = client.post("/tools/set_fit", json={"project_id": "demo",
                                                       "mode": "stretch"},
                               headers=AUTH_HEADER)
        assert response.status_code == 400, response.text
        error_body = response.json()
        assert "error" in error_body
        assert "stretch" in error_body["error"]
        assert "blur-pad" in error_body["error"]

        assets = sys.modules["project.assets"]
        assets.resolve_asset_path.side_effect = None
        assets.resolve_asset_path.return_value = "C:/media/asset-one.wav"
        response = client.post("/tools/loudness",
                               json={"project_id": "demo", "target_lufs": -16,
                                     "true_peak": -2}, headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        body = response.json()
        assert "render_settings" in body["result"] and "filter" in body["result"]
        assert projects["demo"]["render_settings"]["loudness"]["target_integrated_lufs"] == -16
        assert projects["demo"]["render_settings"]["loudness"]["target_true_peak_dbtp"] == -2

        duck = sys.modules["audio.duck"]
        duck.build_duck_filter.reset_mock()
        response = client.post("/tools/duck_music",
                               json={"project_id": "demo", "music_asset_id": "a" * 64,
                                     "voice_track": "voice"}, headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        body = response.json()
        assert "render_settings" in body["result"] and "filter" in body["result"]
        assert duck.build_duck_filter.call_count == 1
        assert projects["demo"]["render_settings"]["duck"]["music_asset_id"] == "a" * 64


def test_duplicate_delete_retry_tools_present_and_described():
    import cutdesk_mcp.tools as tools_module

    for name in ("duplicate_project", "delete_project", "retry_job", "set_fit"):
        assert name in tools_module.TOOLS, "tool '{}' is missing".format(name)
        schema, handler = tools_module.TOOLS[name]
        assert isinstance(schema.get("description"), str) and schema["description"], \
            "tool '{}' must carry a non-empty description".format(name)
        assert callable(handler), "tool '{}' has no handler".format(name)
    delete_schema = tools_module.TOOLS["delete_project"][0]
    assert delete_schema["properties"].get("dry_run", {}).get("type") == "boolean"
    assert "delete_project" in tools_module.WRITE_TOOLS


def test_delete_project_refuses_while_render_running():
    client = _client()
    jobs = sys.modules["jobqueue.jobs"]
    running = _job(job_id="job-run-1", status="running", progress=42.0,
                   output={"project_id": "demo"}, logs=["running"])
    jobs.list_jobs.return_value = [running]
    jobs.get_job.return_value = running
    try:
        response = client.post("/tools/delete_project", json={"project_id": "demo"},
                               headers=AUTH_HEADER)
        assert response.status_code == 400, response.text
        error_body = response.json()
        assert "error" in error_body
        assert "running" in error_body["error"].lower()
        assert "demo" in error_body["error"]
        # Nothing is deleted while the render runs.
        assert sys.modules["project.store"].delete_project.call_count == 0
        # dry_run reports the same refusal without deleting.
        response = client.post("/tools/delete_project",
                               json={"project_id": "demo", "dry_run": True},
                               headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["result"]["deleted"] is False
        assert "error" in body["result"]
        assert sys.modules["project.store"].delete_project.call_count == 0
    finally:
        jobs.list_jobs.return_value = []


def test_get_job_returns_logs_tail_and_render_json_path():
    client = _client()
    jobs = sys.modules["jobqueue.jobs"]
    output = {"output_path": "C:/renders/demo.mp4",
              "render_json_path": "C:/renders/demo.mp4.render.json",
              "sha256": "b" * 64}
    logs = ["line-{}".format(n) for n in range(30)]
    done = _job(job_id="job-done", status="done", progress=100.0, eta_seconds=0.0,
                output=output, logs=logs)
    jobs.get_job.return_value = done
    try:
        response = client.post("/tools/get_job", json={"job_id": "job-done"},
                               headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["status"] == "done"
        assert result["output_path"] == "C:/renders/demo.mp4"
        assert result["render_json_path"] == "C:/renders/demo.mp4.render.json"
        assert result["logs_tail"] == logs
        assert "error" not in result
    finally:
        pass
    # Failure: the job error and the error log surface.
    failed = _job(job_id="job-fail", status="failed", progress=0.0,
                  output={"error": "ffmpeg failed: exit 1"}, logs=["boom"])
    jobs.get_job.return_value = failed
    try:
        response = client.post("/tools/get_job", json={"job_id": "job-fail"},
                               headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["status"] == "failed"
        assert "ffmpeg failed" in result["error"]
        assert result["logs_tail"] == ["boom"]
        assert "output_path" not in result
    finally:
        jobs.get_job.return_value = types.SimpleNamespace(
            job_id="job-abc123", status="queued", progress=0.0, eta_seconds=None,
            output={}, logs=[])


def test_overlay_logo_uses_brand_manifest_logos_primary():
    client = _client()
    overlay = sys.modules["visual.overlay"]
    store = sys.modules["project.store"]
    # A1782: wire the mocks the handler touches locally so no other test's
    # stub state can leak a MagicMock into the JSON response body.
    store.open_project.side_effect = None
    store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1,
                                       "tracks": [], "render_settings": {}}
    store.save_project.side_effect = None
    store.save_project.return_value = None
    overlay.load_brand_manifest.reset_mock()
    overlay.load_brand_manifest.side_effect = None
    overlay.load_brand_manifest.return_value = None
    overlay.resolve_logo_path.reset_mock()
    overlay.resolve_logo_path.side_effect = None
    overlay.resolve_logo_path.return_value = "logo.png"
    overlay.build_overlay_filter.reset_mock()
    overlay.build_overlay_filter.side_effect = None
    overlay.build_overlay_filter.return_value = "overlay-filter"
    with mock.patch.object(overlay, "load_brand_manifest",
                           return_value={"kit_path": "brand-kits/primary",
                                         "logos": {"primary": "primary.png"}}):
        response = client.post("/tools/overlay_logo", json={"project_id": "demo"},
                               headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        overlay.resolve_logo_path.assert_called_once()
        assert overlay.resolve_logo_path.call_args[0][1] == "logos.primary"
    # A missing manifest gives a clear fix-it error.
    with mock.patch.object(overlay, "load_brand_manifest", return_value=None):
        response = client.post("/tools/overlay_logo", json={"project_id": "demo"},
                               headers=AUTH_HEADER)
        assert response.status_code == 400, response.text
        error_body = response.json()
        assert "error" in error_body
        assert "brand_manifest" in error_body["error"] or "brand" in error_body["error"]
    # A logos.main-only kit is refused; there is no fixture fallback.
    with mock.patch.object(overlay, "load_brand_manifest",
                           return_value={"kit_path": "brand-kits/main",
                                         "logos": {"main": "main.png"}}):
        response = client.post("/tools/overlay_logo", json={"project_id": "demo"},
                               headers=AUTH_HEADER)
        assert response.status_code == 400, response.text
        error_body = response.json()
        assert "logos.primary" in error_body["error"]
    # The placeholder fixture path never leaks into the response.
    assert "placeholder-logo" not in response.text


def test_duck_music_unknown_track_lists_valid_track_ids():
    client = _client()
    assets = sys.modules["project.assets"]
    duck = sys.modules["audio.duck"]
    store = sys.modules["project.store"]
    assets.resolve_asset_path.reset_mock()
    assets.resolve_asset_path.side_effect = None
    assets.resolve_asset_path.return_value = "C:/media/asset-one.wav"
    duck.build_duck_filter.reset_mock()
    duck.build_duck_filter.side_effect = None
    duck.build_duck_filter.return_value = "duck-filter"
    store.open_project.side_effect = None
    store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1,
                                       "tracks": [], "render_settings": {}}
    store.save_project.side_effect = None
    store.save_project.return_value = None
    projects = {"demo": {"name": "demo", "preset": "shorts", "version": 1,
                         "tracks": [{"track_id": "voice", "kind": "voice",
                                     "clips": []},
                                    {"track_id": "music", "kind": "music",
                                     "clips": []}],
                         "render_settings": {}}}
    with _project_store_side_effect(projects):
        response = client.post("/tools/duck_music",
                               json={"project_id": "demo", "music_asset_id": "a" * 64,
                                     "voice_track": "nonsense"},
                               headers=AUTH_HEADER)
        assert response.status_code == 400, response.text
        error_body = response.json()
        assert "error" in error_body
        assert "voice" in error_body["error"]
        assert "music" in error_body["error"]
        # No duck filter is built for an unknown voice track.
        assert sys.modules["audio.duck"].build_duck_filter.call_count == 0


# ---------------------------------------------------------------------------
# A1824: add_clip asset validation and clean HTTP error codes.
# ---------------------------------------------------------------------------


def test_add_clip_accepts_registered_asset():
    client = _client()
    assets = sys.modules["project.assets"]
    store = sys.modules["project.store"]
    timeline_edits = sys.modules["timeline.edits"]
    saved = []
    assets.get_asset_info.reset_mock()
    assets.get_asset_info.side_effect = None
    assets.get_asset_info.return_value = {
        "asset_id": "a" * 64, "path": "C:/media/asset-one.wav",
        "probe": {"duration": 12.5, "fps": 30.0, "width": 1080, "height": 1920,
                  "video_codec": "h264", "audio_codec": "aac", "audio_channels": 2,
                  "sha256": "a" * 64},
    }
    store.open_project.side_effect = None
    store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1,
                                       "tracks": [], "render_settings": {}}
    store.save_project.side_effect = None
    store.save_project.side_effect = lambda p, work_dir=None: saved.append(p) or p
    # The timeline class is a MagicMock stand-in here: give it the real shape so
    # the response body stays JSON-serialisable for a registered asset.
    fake_timeline = types.SimpleNamespace(_find_track=lambda track: {"track_id": track},
                                          add_track=lambda track_id, kind: None,
                                          add_clip=lambda *args: "clip-1",
                                          to_project=lambda project: project)
    original_timeline_class = timeline_edits.TimelineProject
    timeline_edits.TimelineProject = types.SimpleNamespace(
        from_project=lambda project, engine=None: fake_timeline)
    try:
        response = client.post("/tools/add_clip",
                              json={"project_id": "demo", "track": "video",
                                    "asset_id": "a" * 64, "in": 0.0, "out": 2.0, "at": 0.0},
                              headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["result"]["asset_id"] == "a" * 64
        assert body["result"]["clip_id"]
        assert isinstance(body["note"], str) and body["note"]
        # The registered asset keeps today's behaviour: the clip is written.
        assert store.save_project.call_count >= 1
        assert saved, "the project must have been saved for a registered asset"
    finally:
        timeline_edits.TimelineProject = original_timeline_class
        assets.get_asset_info.return_value = dict(sys.modules["project.assets"].list_assets.return_value[0])
        store.save_project.side_effect = None
        store.save_project.return_value = None


def test_add_clip_rejects_unregistered_asset():
    client = _client()
    assets = sys.modules["project.assets"]
    store = sys.modules["project.store"]
    unknown = "f" * 64
    assets.get_asset_info.side_effect = ValueError("unknown asset_id '{}'".format(unknown))
    store.save_project.reset_mock()
    try:
        response = client.post("/tools/add_clip",
                              json={"project_id": "demo", "track": "video",
                                    "asset_id": unknown, "in": 0.0, "out": 2.0},
                              headers=AUTH_HEADER)
        assert response.status_code == 400, response.text
        error_body = response.json()
        assert "error" in error_body
        assert unknown in error_body["error"]
        assert "import_asset" in error_body["error"]
        # Nothing is written for an unregistered asset id.
        assert store.save_project.call_count == 0
    finally:
        assets.get_asset_info.side_effect = None


def test_create_project_duplicate_returns_409_clean():
    client = _client()
    store = sys.modules["project.store"]
    store.create_project.side_effect = FileExistsError("project 'addsbot-fat-1' already exists")
    try:
        response = client.post("/tools/create_project",
                              json={"name": "addsbot-fat-1", "preset": "shorts"},
                              headers=AUTH_HEADER)
        assert response.status_code == 409, response.text
        error_body = response.json()
        assert "error" in error_body
        assert "addsbot-fat-1" in error_body["error"]
        assert "already exists" in error_body["error"]
        # No absolute OS path leaks into a project error body.
        assert "D:\\" not in response.text
        assert "\\" not in response.text
    finally:
        store.create_project.side_effect = None
        store.create_project.return_value = {"name": "demo", "preset": "shorts", "version": 1}


def test_missing_project_returns_404_clean():
    client = _client()
    store = sys.modules["project.store"]
    store.open_project.side_effect = FileNotFoundError("project 'nope' not found")
    store.duplicate_project.side_effect = FileNotFoundError("project 'nope' not found")
    try:
        response = client.post("/tools/open_project", json={"project_id": "nope"},
                              headers=AUTH_HEADER)
        assert response.status_code == 404, response.text
        assert "project 'nope' not found" in response.json()["error"]
        assert "D:\\" not in response.text
        assert "\\" not in response.text

        response = client.post("/tools/duplicate_project",
                              json={"project_id": "nope", "new_id": "copy1"},
                              headers=AUTH_HEADER)
        assert response.status_code == 404, response.text
        assert "project 'nope' not found" in response.json()["error"]
        assert "D:\\" not in response.text
        assert "\\" not in response.text

        store.duplicate_project.side_effect = FileExistsError("project 'copy1' already exists")
        response = client.post("/tools/duplicate_project",
                              json={"project_id": "demo", "new_id": "copy1"},
                              headers=AUTH_HEADER)
        assert response.status_code == 409, response.text
        assert "copy1" in response.json()["error"]
        assert "already exists" in response.json()["error"]
        assert "D:\\" not in response.text
        assert "\\" not in response.text
    finally:
        store.open_project.side_effect = None
        store.open_project.return_value = {"name": "demo", "preset": "shorts", "version": 1,
                                           "tracks": [], "render_settings": {}}
        store.duplicate_project.side_effect = None
        store.duplicate_project.return_value = {"name": "demo-copy", "preset": "shorts",
                                                "version": 1}


def test_delete_missing_project_404_and_dry_run_unchanged():
    client = _client()
    store = sys.modules["project.store"]
    store.delete_project.side_effect = FileNotFoundError("project 'nope' not found")
    try:
        response = client.post("/tools/delete_project", json={"project_id": "nope"},
                              headers=AUTH_HEADER)
        assert response.status_code == 404, response.text
        assert "project 'nope' not found" in response.json()["error"]
        assert response.json()["deleted"] is False
        assert "D:\\" not in response.text
        assert "\\" not in response.text

        # The dry run result is unchanged: 200 with deleted true.
        response = client.post("/tools/delete_project",
                              json={"project_id": "nope", "dry_run": True},
                              headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["result"]["deleted"] is True
        assert body["result"]["dry_run"] is True
    finally:
        store.delete_project.side_effect = None
        store.delete_project.return_value = None


def test_malformed_json_body_returns_400():
    client = _client()
    response = client.post("/tools/trim", content=b'{"project_id": ',
                          headers={**AUTH_HEADER, "content-type": "application/json"})
    assert response.status_code == 400, response.text
    assert "not valid JSON" in response.json()["error"]
    assert "trim requires" not in response.json()["error"]


def test_unknown_legacy_tool_returns_404():
    client = _client()
    response = client.post("/tools/no_such_tool_xyz", json={}, headers=AUTH_HEADER)
    assert response.status_code == 404, response.text
    error_body = response.json()
    assert "error" in error_body
    assert error_body["error"].startswith("Unknown tool 'no_such_tool_xyz'")


def test_known_tool_from_registry_is_dispatched_not_404():
    import cutdesk_mcp.tools as tools_module

    client = _client()
    name = sorted(tools_module.TOOLS)[0]
    schema, handler = tools_module.TOOLS[name]
    # Stub the handler so dispatch is observable without real handler
    # behaviour (which may legitimately answer 404 for missing data).
    tools_module.TOOLS[name] = (schema, lambda args: {"result": {"dispatched": name}})
    try:
        response = client.post("/tools/{}".format(name), json={}, headers=AUTH_HEADER)
    finally:
        tools_module.TOOLS[name] = (schema, handler)
    assert response.status_code == 200, response.text
    assert response.json()["result"]["dispatched"] == name


def test_failed_job_error_is_real_reason():
    client = _client()
    jobs = sys.modules["jobqueue.jobs"]
    reason = "output guard: clip runs past media end"
    failed = types.SimpleNamespace(job_id="job-failed-1", status="failed", progress=0.0,
                                   eta_seconds=None, output={},
                                   logs=["queued", "running", reason], error=reason)
    jobs.get_job.return_value = failed
    try:
        response = client.post("/tools/get_job", json={"job_id": "job-failed-1"},
                              headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["status"] == "failed"
        assert result["error"] == reason
        assert result["logs_tail"] == ["queued", "running", reason]

        cancelled = types.SimpleNamespace(job_id="job-cancelled-1", status="cancelled",
                                         progress=0.0, eta_seconds=None, output={},
                                         logs=["queued", "cancelled"], error=None)
        jobs.get_job.return_value = cancelled
        response = client.post("/tools/get_job", json={"job_id": "job-cancelled-1"},
                              headers=AUTH_HEADER)
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["status"] == "cancelled"
        assert result["error"] == "job 'job-cancelled-1' was cancelled"
        assert result["logs_tail"] == ["queued", "cancelled"]
    finally:
        jobs.get_job.return_value = types.SimpleNamespace(
            job_id="job-abc123", status="queued", progress=0.0, eta_seconds=None,
            output={}, logs=[])


def test_write_tools_matches_completed_registry():
    import cutdesk_mcp.tools as tools_module
    import registry_expectations

    derived = frozenset(
        name for name, (schema, _handler) in tools_module.TOOLS.items()
        if "dry_run" in schema.get("properties", {}))
    assert set(tools_module.WRITE_TOOLS) == registry_expectations.write_tool_names()
    assert set(tools_module.WRITE_TOOLS) == derived
    for name in registry_expectations.write_tool_names():
        assert tools_module.TOOLS[name][0]["properties"].get("dry_run", {}).get("type") == "boolean"


def test_tools_agent_refresh_includes_late_write_tools_and_excludes_reads():
    import cutdesk_mcp.tools as tools_module
    import cutdesk_mcp.tools_agent as tools_agent

    original_write_tools = tools_module.WRITE_TOOLS
    try:
        registry = tools_module._ToolRegistry()
        tools_agent.register(registry)
        for name in ("undo", "redo", "snapshot", "restore_snapshot"):
            assert name in tools_module.WRITE_TOOLS
        assert "diff_versions" not in tools_module.WRITE_TOOLS
        assert "get_changelog" not in tools_module.WRITE_TOOLS
        registry.add("late_write", "Late write tool.",
                     {"type": "object", "properties": {}},
                     lambda args: args, write=True)
        registry.add("late_read", "Late read tool.",
                     {"type": "object", "properties": {}},
                     lambda args: args)
        tools_agent._refresh_aggregator_write_tools(registry)
        assert "late_write" in tools_module.WRITE_TOOLS
        assert "late_read" not in tools_module.WRITE_TOOLS
    finally:
        tools_module.WRITE_TOOLS = original_write_tools


def test_publish_tool_schema_has_no_caller_approval_or_base_url():
    import cutdesk_mcp.tools as tools_module
    import cutdesk_mcp.tools_io as tools_io_module

    properties = tools_module.TOOLS["publish"][0]["properties"]
    assert set(properties) == {"job_id", "target", "metadata", "dry_run"}
    assert properties["dry_run"]["default"] is True
    assert tools_module.TOOLS["publish"][0]["required"] == ["job_id"]

    publish_module = types.ModuleType("engine.publish")
    publish_module.publish = mock.MagicMock(return_value={"note": "published"})
    saved_engine = sys.modules.get("engine")
    saved_publish = sys.modules.get("engine.publish")
    sys.modules["engine.publish"] = publish_module
    # When engine is the session-wide MagicMock, ``from engine import publish``
    # resolves via the parent attribute (tools_io imports lazily inside _publish).
    saved_attr = getattr(saved_engine, "publish", None) if saved_engine is not None else None
    if saved_engine is not None:
        saved_engine.publish = publish_module
    try:
        with pytest.raises(ValueError):
            tools_io_module._publish({"job_id": "j1", "approved": True})
        with pytest.raises(ValueError):
            tools_io_module._publish({"job_id": "j1", "base_url": "http://example.test"})
        publish_module.publish.assert_not_called()
    finally:
        if saved_publish is None:
            sys.modules.pop("engine.publish", None)
        else:
            sys.modules["engine.publish"] = saved_publish
        if saved_engine is not None:
            if saved_attr is None:
                if "publish" in saved_engine.__dict__:
                    delattr(saved_engine, "publish")
            else:
                saved_engine.publish = saved_attr


