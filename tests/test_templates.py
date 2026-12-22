"""A1947: hermetic tests for visual.templates and the template MCP tools.

Manifests and assets are written under ``tmp_path`` and
``engine.config.get_config`` is monkeypatched to serve the temp
``[resources] template_dirs``. No project files, ffmpeg, network or GPU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import engine.config
from visual import templates


@pytest.fixture()
def template_root(tmp_path, monkeypatch):
    root = tmp_path / "templates"
    root.mkdir()
    monkeypatch.setattr(
        engine.config, "get_config",
        lambda: {"resources": {"template_dirs": [str(root)]}},
    )
    return root


def _write_manifest(root, name="intro.json", *, assets=True, manifest=None):
    if manifest is None:
        asset_id = "a1b2c3d4e5f6"
        asset_path = "intro.mp4"
        (root / asset_path).write_bytes(b"fake intro video")
        manifest = {
            "name": "intro",
            "required_slots": ["title", "host"],
            "assets": (
                {asset_id: {"path": asset_path, "probe": {"duration": 3.0}}}
                if assets else {}
            ),
            "clips": [
                {"asset_id": asset_id, "title": "{title}", "host": "{host}", "duration": 3.0}
            ],
            "overlays": [
                {"text": "{title} with {host}", "slot": "title"}
            ],
        }
    path = root / name
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_apply_template_happy_path_substitutes_slots(template_root):
    _write_manifest(template_root)
    plan = templates.apply_template(
        {"project_id": "p1"}, "intro", {"title": "Launch", "host": "Ada"}
    )
    assert plan["project_id"] == "p1"
    assert plan["clips"][0]["title"] == "Launch"
    assert plan["clips"][0]["host"] == "Ada"
    assert plan["overlays"][0]["text"] == "Launch with Ada"
    assert plan["clips"][0]["asset_id"] == "a1b2c3d4e5f6"
    assert plan["assets"]["a1b2c3d4e5f6"].endswith("intro.mp4")


def test_apply_template_missing_required_slot_names_slot(template_root):
    _write_manifest(template_root)
    with pytest.raises(ValueError) as excinfo:
        templates.apply_template({"project_id": "p1"}, "intro", {"host": "Ada"})
    assert "title" in str(excinfo.value)


def test_apply_template_missing_asset_names_asset(template_root):
    manifest = {
        "name": "intro",
        "required_slots": ["title"],
        "assets": {"missing-asset-id": {"path": "absent.mp4"}},
        "clips": [{"asset_id": "missing-asset-id", "title": "{title}"}],
        "overlays": [],
    }
    _write_manifest(template_root, manifest=manifest)
    with pytest.raises(ValueError) as excinfo:
        templates.apply_template({"project_id": "p1"}, "intro", {"title": "Launch"})
    assert "missing-asset-id" in str(excinfo.value) or "absent.mp4" in str(excinfo.value)


def test_list_templates_lists_manifest(template_root):
    _write_manifest(template_root)
    assert templates.list_templates() == ["intro.json"]


def test_load_template_reads_manifest(template_root):
    _write_manifest(template_root)
    manifest = templates.load_template("intro")
    assert manifest["required_slots"] == ["title", "host"]


class _RecordingRegistry:
    def __init__(self):
        self.tools = {}

    def add(self, name, description, schema, handler, write=False):
        self.tools[name] = {
            "description": description, "schema": schema, "handler": handler, "write": write,
        }


def test_template_tools_registered():
    import cutdesk_mcp.tools_visual as tools_visual

    registry = _RecordingRegistry()
    tools_visual.register(registry)
    assert "apply_template" in registry.tools
    assert "list_template_packs" in registry.tools
    assert registry.tools["apply_template"]["write"] is True
    assert set(registry.tools["apply_template"]["schema"]["required"]) == {"project_id", "template"}
    assert registry.tools["list_template_packs"]["write"] is False
    assert not registry.tools["list_template_packs"]["schema"].get("required")


def test_apply_template_handler_returns_result_and_note(template_root):
    import cutdesk_mcp.tools_visual as tools_visual

    _write_manifest(template_root)
    outcome = tools_visual._apply_template(
        {"project_id": "p1", "template": "intro",
         "slots": {"title": "Launch", "host": "Ada"}}
    )
    assert "result" in outcome and "note" in outcome
    assert outcome["result"]["clips"][0]["title"] == "Launch"


def test_list_templates_handler(template_root):
    import cutdesk_mcp.tools_visual as tools_visual

    _write_manifest(template_root)
    outcome = tools_visual._list_templates({})
    assert outcome["result"]["templates"] == ["intro.json"]
