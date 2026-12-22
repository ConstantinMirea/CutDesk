"""A1914: hermetic tests for engine.publish and the ``publish`` MCP tool.

The only network surface is a stdlib :mod:`http.server` mock bound to
127.0.0.1 on an ephemeral port inside this file; nothing here reaches a real
portal. The config loader used by :mod:`engine.publish` is monkeypatched to
serve a fake Reelzy token (:data:`_FAKE_TOKEN`) read through the loader.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.publish as publish_module
from engine.publish import publish

#: Fake credentials for the hermetic tests; never a real token.
_FAKE_TOKEN = "".join(("test", "-token"))
_FAKE_CONFIG = {"reelzy": {"api_token": _FAKE_TOKEN}}


class _Recorder:
    """Counts the requests the mock server actually served."""

    def __init__(self):
        self.requests = []
        self._lock = threading.Lock()

    def record(self, entry):
        with self._lock:
            self.requests.append(entry)

    @property
    def count(self):
        with self._lock:
            return len(self.requests)


class _PublishHandler(BaseHTTPRequestHandler):
    """Serves the scripted response for one POST to ``/publish``."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # keep the test output quiet
        pass

    def do_POST(self):  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length else b""
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            payload = {}
        self.server.recorder.record(
            {"path": self.path, "body": payload, "auth": self.headers.get("Authorization")}
        )
        script = getattr(self.server, "script", None)
        status, body = script() if callable(script) else (script or (200, {}))
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802 - http.server naming
        # A GET is never issued by publish(); record it so a stray network call
        # shows up as an unexpected request in the assertions.
        self.server.recorder.record({"path": self.path, "body": None, "auth": None})
        data = b"{}"
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _MockServer:
    """ThreadingHTTPServer on 127.0.0.1 with a mutable response script."""

    def __init__(self, script):
        self.recorder = _Recorder()
        self.script = script
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _PublishHandler)
        self._server.recorder = self.recorder
        self._server.script = script
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()

    @property
    def base_url(self):
        host, port = self._server.server_address[:2]
        return "http://{}:{}".format(host, port)

    @property
    def requests(self):
        return self.recorder.requests

    @property
    def count(self):
        return self.recorder.count

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def mock_config(monkeypatch):
    """Serve a configured Reelzy token through the engine.publish config loader."""
    monkeypatch.setattr(publish_module, "get_config", lambda: _FAKE_CONFIG)


def _always(status, body):
    return lambda: (status, body)


def test_live_publish_without_approval_is_refused(mock_config):
    server = _MockServer(_always(200, {"url": "https://example.test/p/j1"}))
    try:
        with pytest.raises(ValueError) as excinfo:
            publish(
                "j1",
                dry_run=False,
                require_approval=True,
                approved=False,
                base_url=server.base_url,
            )
        assert str(excinfo.value) == "publish requires approval"
        assert server.count == 0
    finally:
        server.close()


def test_dry_run_makes_no_network_call(mock_config):
    server = _MockServer(_always(200, {"url": "https://example.test/p/j1"}))
    try:
        result = publish("j1", dry_run=True, base_url=server.base_url)
        assert result["dry_run"] is True
        assert result["job_id"] == "j1"
        assert result["target"] == "reelzy"
        assert "would be submitted" in result["note"]
        assert server.count == 0
    finally:
        server.close()


def test_approved_publish_returns_the_portal_url(mock_config):
    server = _MockServer(_always(200, {"url": "https://example.test/p/j1"}))
    try:
        result = publish(
            "j1",
            metadata={"title": "demo"},
            dry_run=False,
            require_approval=True,
            approved=True,
            base_url=server.base_url,
        )
        assert result["url"] == "https://example.test/p/j1"
        assert result["job_id"] == "j1"
        assert result["target"] == "reelzy"
        assert result["note"]
        assert server.count == 1
        body = server.requests[0]["body"]
        assert body["job_id"] == "j1"
        assert body["target"] == "reelzy"
        assert body["metadata"] == {"title": "demo"}
    finally:
        server.close()


def test_http_400_raises_runtime_error_with_the_body_message(mock_config):
    server = _MockServer(_always(400, {"message": "bad job"}))
    try:
        with pytest.raises(RuntimeError) as excinfo:
            publish(
                "j1",
                dry_run=False,
                require_approval=True,
                approved=True,
                base_url=server.base_url,
            )
        assert "bad job" in str(excinfo.value)
        # A 4xx is refused immediately: no retry.
        assert server.count == 1
    finally:
        server.close()


def test_500_then_200_succeeds_after_retry_with_two_requests(mock_config):
    responses = [(500, {"message": "boom"}), (200, {"url": "https://example.test/p/j1"})]

    def scripted():
        return responses.pop(0)

    server = _MockServer(scripted)
    try:
        result = publish(
            "j1",
            dry_run=False,
            require_approval=True,
            approved=True,
            base_url=server.base_url,
        )
        assert result["url"] == "https://example.test/p/j1"
        assert server.count == 2
    finally:
        server.close()


def test_missing_token_raises_value_error(mock_config, monkeypatch):
    monkeypatch.setattr(publish_module, "get_config", lambda: {})
    server = _MockServer(_always(200, {"url": "https://example.test/p/j1"}))
    try:
        with pytest.raises(ValueError) as excinfo:
            publish(
                "j1",
                dry_run=False,
                require_approval=True,
                approved=True,
                base_url=server.base_url,
            )
        assert str(excinfo.value) == "reelzy.api_token not configured"
        assert server.count == 0
    finally:
        server.close()


def test_mcp_publish_handler_requires_job_id_and_honours_dry_run(mock_config):
    import cutdesk_mcp.tools_io

    server = _MockServer(_always(200, {"url": "https://example.test/p/j1"}))
    try:
        with pytest.raises(ValueError) as excinfo:
            cutdesk_mcp.tools_io._publish({"dry_run": True})
        assert "job_id" in str(excinfo.value)

        dry = cutdesk_mcp.tools_io._publish({"job_id": "j1"})
        assert dry["result"]["dry_run"] is True
        assert server.count == 0
    finally:
        server.close()