"""A1767: hermetic tests for the CutDesk plugin system (engine/plugins.py).

Self-contained: inserts the repo root into sys.path like
tests/test_mcp_server.py lines 16-18, drives the real engine.plugins and the
real cutdesk_mcp.tools._ToolRegistry, and writes plugin folders under
tmp_path. No network, no ffmpeg, no GPU, no project data.
"""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest

import engine.plugins
import cutdesk_mcp.tools


def _write_plugin(tmp_path: Path, folder: str, name: str, version: str = "1.0.0",
                  cutdesk_api: str = "1", entry: str | None = None) -> Path:
    """Write a plugin folder with plugin.toml and plugin.py; return the folder."""
    plugin_dir = tmp_path / folder
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "plugin.toml").write_text(
        'name = "{0}"\nversion = "{1}"\ncutdesk_api = "{2}"\n'.format(
            name, version, cutdesk_api),
        encoding="utf-8",
    )
    (plugin_dir / "plugin.py").write_text(
        entry if entry is not None else _ECHO_ENTRY,
        encoding="utf-8",
    )
    return plugin_dir


#: Demo plugin entry: registers one tool "echo" that echoes its args.
_ECHO_ENTRY = (
    "def register(api):\n"
    "    api.add_tool(\n"
    "        'echo',\n"
    "        'Echo args',\n"
    "        {'type': 'object', 'properties': {}},\n"
    "        lambda args: {'result': args, 'note': 'echoed'},\n"
    "    )\n"
)


def test_loads_enabled_plugin_and_namespaces_tool(tmp_path):
    _write_plugin(tmp_path, "demo", "demo")
    registry = cutdesk_mcp.tools._ToolRegistry()
    records = engine.plugins.load_plugins(
        registry,
        settings={"plugins": {"dirs": [str(tmp_path)], "enabled": ["demo"]}},
    )
    assert "demo" in records
    assert "plugin.demo.echo" in registry.tools
    schema, handler = registry.tools["plugin.demo.echo"]
    assert schema["description"] == "Echo args"
    assert handler({"x": 1}) == {"result": {"x": 1}, "note": "echoed"}
    assert engine.plugins.PLUGINS["demo"].version == "1.0.0"


def test_allow_list_skips_unlisted_plugin(tmp_path):
    _write_plugin(tmp_path, "demo", "demo")
    _write_plugin(tmp_path, "other", "other")
    registry = cutdesk_mcp.tools._ToolRegistry()
    engine.plugins.load_plugins(
        registry,
        settings={"plugins": {"dirs": [str(tmp_path)], "enabled": ["demo"]}},
    )
    assert "demo" in engine.plugins.PLUGINS
    assert "other" not in engine.plugins.PLUGINS
    assert not any(name.startswith("plugin.other.") for name in registry.tools)


def test_broken_plugin_is_isolated(tmp_path, caplog):
    _write_plugin(tmp_path, "good", "good")
    _write_plugin(
        tmp_path, "broken", "broken",
        entry="raise RuntimeError('boom')\n",
    )
    registry = cutdesk_mcp.tools._ToolRegistry()
    with caplog.at_level(logging.WARNING, logger="cutdesk.plugins"):
        records = engine.plugins.load_plugins(
            registry,
            settings={"plugins": {"dirs": [str(tmp_path)],
                                  "enabled": ["good", "broken"]}},
        )
    assert "plugin.good.echo" in registry.tools
    assert "broken" not in engine.plugins.PLUGINS
    assert "good" in records
    warnings = [record.getMessage() for record in caplog.records
                if record.name == "cutdesk.plugins"
                and record.levelno == logging.WARNING]
    assert any("broken" in message and "failed to load" in message
               for message in warnings)


def test_incompatible_cutdesk_api_rejected(tmp_path, caplog):
    _write_plugin(tmp_path, "future", "future", cutdesk_api="999")
    registry = cutdesk_mcp.tools._ToolRegistry()
    with caplog.at_level(logging.WARNING, logger="cutdesk.plugins"):
        records = engine.plugins.load_plugins(
            registry,
            settings={"plugins": {"dirs": [str(tmp_path)], "enabled": ["future"]}},
        )
    assert "future" not in engine.plugins.PLUGINS
    assert records == {}
    warnings = [record.getMessage() for record in caplog.records
                if record.name == "cutdesk.plugins"
                and record.levelno == logging.WARNING]
    assert any("cutdesk_api" in message for message in warnings)


def test_core_tool_name_collision_rejected(tmp_path):
    _write_plugin(
        tmp_path, "demo", "demo",
        entry=(
            "def register(api):\n"
            "    api.add_tool('echo', 'Echo args', {'type': 'object', 'properties': {}},\n"
            "                  lambda args: {'result': args, 'note': 'echoed'})\n"
            "    api.add_compose_stage('title', lambda clip: clip)\n"
        ),
    )
    registry = cutdesk_mcp.tools._ToolRegistry()

    def marker_handler(args):
        raise AssertionError("marker handler must never run")

    registry.add("plugin.demo.echo", "Marker", {"type": "object", "properties": {}},
                 marker_handler)
    engine.plugins.load_plugins(
        registry,
        settings={"plugins": {"dirs": [str(tmp_path)], "enabled": ["demo"]}},
    )
    assert registry.tools["plugin.demo.echo"][1] is marker_handler
    assert "demo" not in engine.plugins.PLUGINS
    assert "plugin.demo.title" not in engine.plugins.COMPOSE_STAGES


def test_compose_stages_exporters_model_roles_exposed(tmp_path, monkeypatch):
    _write_plugin(
        tmp_path, "demo", "demo",
        entry=(
            "def register(api):\n"
            "    api.add_compose_stage('title', lambda clip: clip)\n"
            "    api.add_exporter('otio', lambda job: job)\n"
            "    api.add_model_role('upscale', {'backend': 'torch', 'name': 'real-esrgan',\n"
            "                                   'device': 'cuda', 'needs_gpu': True,\n"
            "                                   'lock': 'worker'})\n"
        ),
    )
    registry = cutdesk_mcp.tools._ToolRegistry()
    engine.plugins.load_plugins(
        registry,
        settings={"plugins": {"dirs": [str(tmp_path)], "enabled": ["demo"]}},
    )
    stage = engine.plugins.COMPOSE_STAGES["plugin.demo.title"]
    exporter = engine.plugins.EXPORTERS["plugin.demo.otio"]
    assert callable(stage) and callable(exporter)
    assert engine.plugins.get_compose_stage("plugin.demo.title") is stage
    assert engine.plugins.get_exporter("plugin.demo.otio") is exporter

    # A fake engine.models records the get_model call and returns a sentinel.
    sentinel = object()
    recorded: dict = {}
    fake_models = types.ModuleType("engine.models")

    def _fake_get_model(role, settings=None):
        recorded["role"] = role
        recorded["settings"] = settings
        return sentinel

    fake_models.get_model = _fake_get_model
    monkeypatch.setitem(sys.modules, "engine.models", fake_models)
    resolved = engine.plugins.resolve_model_role("plugin.demo.upscale")
    assert resolved is sentinel
    assert recorded["role"] == "upscale"
    assert recorded["settings"] == {"backend": "torch", "name": "real-esrgan",
                                    "device": "cuda", "needs_gpu": True,
                                    "lock": "worker"}
    with pytest.raises(engine.plugins.PluginError):
        engine.plugins.resolve_model_role("plugin.demo.missing")


def test_build_registry_hook_loads_plugin_tools(tmp_path, monkeypatch):
    _write_plugin(tmp_path, "demo", "demo")
    import engine.config
    monkeypatch.setattr(
        engine.config, "get_config",
        lambda: {"plugins": {"dirs": [str(tmp_path)], "enabled": ["demo"]}},
    )
    tools = cutdesk_mcp.tools._build_registry()
    assert "create_project" in tools
    assert "plugin.demo.echo" in tools
