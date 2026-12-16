"""A1686: hermetic tests for the minimal MCP server (mcp/server.py, mcp/tools.py).

Self-contained: no conftest.py. The repo root is inserted into sys.path here,
and every cutdesk core module the handlers lazy-import is patched into
sys.modules with unittest.mock before mcp.server / mcp.tools are imported, so
the tests pass on a skeleton checkout without the real core modules.
"""

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _patched_module(name: str) -> mock.MagicMock:
    """Install (or reuse) a MagicMock as *name* in sys.modules."""
    module = sys.modules.get(name)
    if module is None or not isinstance(module, mock.MagicMock):
        module = mock.MagicMock(name=name)
        sys.modules[name] = module
    return module


# Parent packages first so "from x import y" resolves against the mocks.
_PATCHED = [
    "project", "project.store", "project.model",
    "timeline", "timeline.edits",
    "engine", "engine.probe", "engine.ffmpeg", "engine.render",
    "queue", "queue.jobs",
    "presets", "presets.platforms",
    "visual", "visual.overlay",
    "audio", "audio.duck", "audio.loudness",
    "captions", "captions.whisper", "captions.burn",
]
MOCKS = {name: _patched_module(name) for name in _PATCHED}

# Keep the real mcp package (the one under test) but reset stale modules.
for _name in ("mcp", "mcp.server", "mcp.tools"):
    sys.modules.pop(_name, None)

import mcp.server as server  # noqa: E402
import mcp.tools as tool_registry  # noqa: E402

TEST_BEARER = "test-token-123"


def _auth_headers(bearer: str = TEST_BEARER) -> dict:
    return {"Authorization": f"Bearer {bearer}"}


def _new_client(bearer: str = TEST_BEARER):
    """Build a TestClient over a fresh app with the token in env."""
    os.environ["CUTDESK_MCP_TOKEN"] = bearer
    try:
        app = server.create_app()
    finally:
        os.environ.pop("CUTDESK_MCP_TOKEN", None)
    from fastapi.testclient import TestClient

    return TestClient(app)


class ToolSchemaTests(unittest.TestCase):
    def test_tool_schemas(self):
        self.assertTrue(tool_registry.TOOLS)
        for name, (schema, handler) in tool_registry.TOOLS.items():
            self.assertIsInstance(schema, dict, f"{name} schema")
            self.assertEqual(schema.get("type"), "object", f"{name} schema type")
            self.assertIsInstance(schema.get("properties"), dict, f"{name} properties")
            self.assertTrue(callable(handler), f"{name} handler")


class AuthTests(unittest.TestCase):
    def test_auth_accept_and_reject(self):
        client = _new_client()
        # The mocked project.store.list_projects returns a MagicMock; give it a
        # concrete list so the handler's len() works.
        MOCKS["project.store"].list_projects.return_value = []
        response = client.post("/tools/list_projects", json={}, headers=_auth_headers())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("result", body)
        self.assertIn("note", body)
        self.assertIsInstance(body["note"], str)

        wrong = client.post("/tools/list_projects", json={}, headers=_auth_headers("wrong-token"))
        self.assertEqual(wrong.status_code, 401)

        missing = client.post("/tools/list_projects", json={})
        self.assertEqual(missing.status_code, 401)

    def test_no_token_refuses_startup(self):
        os.environ.pop("CUTDESK_MCP_TOKEN", None)
        original = server._read_local_auth_token
        server._read_local_auth_token = lambda: None
        try:
            with self.assertRaises(RuntimeError) as caught:
                server.create_app()
        finally:
            server._read_local_auth_token = original
        message = str(caught.exception)
        self.assertIn("CUTDESK_MCP_TOKEN", message)
        self.assertIn("config.local.toml", message)
        self.assertIn("[auth]", message)

    def test_health(self):
        client = _new_client()
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})


class DryRunTests(unittest.TestCase):
    def test_dry_run_write_tool(self):
        client = _new_client()
        MOCKS["project.store"].create_project.reset_mock()
        response = client.post(
            "/tools/create_project",
            json={"name": "demo", "preset": "shorts", "dry_run": True},
            headers=_auth_headers(),
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("result", body)
        self.assertIsInstance(body["note"], str)
        self.assertTrue(body["result"]["dry_run"])
        MOCKS["project.store"].create_project.assert_not_called()


class StructuredResultTests(unittest.TestCase):
    def test_structured_result_and_note(self):
        client = _new_client()
        MOCKS["project.store"].list_projects.return_value = ["demo"]
        response = client.post("/tools/list_projects", json={}, headers=_auth_headers())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("result", body)
        self.assertIsInstance(body["note"], str)
        self.assertTrue(body["note"])

        # A failing core call returns an error body naming what to fix.
        MOCKS["project.store"].list_projects.side_effect = OSError("disk on fire")
        response = client.post("/tools/list_projects", json={}, headers=_auth_headers())
        self.assertEqual(response.status_code, 400)
        body = response.json()
        self.assertIn("error", body)
        self.assertIn("list_projects", body["error"])

        # Missing required input names the argument to fix.
        MOCKS["project.store"].list_projects.side_effect = None
        response = client.post("/tools/create_project", json={}, headers=_auth_headers())
        self.assertEqual(response.status_code, 400)
        self.assertIn("name", response.json()["error"])


class WriteToolSchemaTests(unittest.TestCase):
    def test_write_tools_have_dry_run_boolean(self):
        write_tools = [
            "create_project", "add_clip", "trim", "split", "move", "render",
            "cancel_job", "overlay_logo", "duck_music", "transcribe_caption",
        ]
        for name in write_tools:
            self.assertIn(name, tool_registry.TOOLS, name)
            schema = tool_registry.TOOLS[name][0]
            dry_run = schema["properties"].get("dry_run")
            self.assertIsNotNone(dry_run, f"{name} dry_run")
            self.assertEqual(dry_run.get("type"), "boolean", f"{name} dry_run type")


if __name__ == "__main__":
    unittest.main()