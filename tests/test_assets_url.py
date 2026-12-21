"""A1754: hermetic tests for import_asset from URL (project/assets.py URL ingest).

Everything is tmp_path based plus one loopback HTTP server on 127.0.0.1 with
port 0 (http.server.ThreadingHTTPServer in a fixture thread, stopped in
teardown). engine.config.get_config, engine.config.work_dir,
engine.config.media_roots and engine.probe.probe_asset are monkeypatched, so
the suite never touches ffmpeg, the real config or the external network.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from project import assets as assets_module
from cutdesk_mcp import tools_core
from engine import config as engine_config
from engine import probe as probe_module
from jobqueue import jobs as jobs_module

_CLIP_BYTES = bytes(range(256)) * 4  # 1024 bytes
_BIG_BYTES = b"\x00" * (2 * 1024 * 1024)  # 2 MB


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _LoopbackHandler(BaseHTTPRequestHandler):
    """Serves /clip.mp4 (video/mp4, 1024 B), /start (302 -> /clip.mp4),
    /big (video/mp4, 2 MB) and /page (text/html)."""

    def log_message(self, *args):  # keep pytest output quiet
        pass

    def do_GET(self):
        if self.path == "/clip.mp4":
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(_CLIP_BYTES)))
            self.end_headers()
            self.wfile.write(_CLIP_BYTES)
        elif self.path == "/start":
            port = self.server.server_address[1]
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{port}/clip.mp4")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/big":
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(_BIG_BYTES)))
            self.end_headers()
            self.wfile.write(_BIG_BYTES)
        elif self.path == "/page":
            body = b"<html><body>not media</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = b"not found"
            self.send_response(404)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


@pytest.fixture
def server():
    """Loopback HTTP server on 127.0.0.1 port 0, stopped in teardown."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackHandler)
    thread = threading.Thread(target=httpd.serve_forever, name="a1754-loopback", daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        thread.join(timeout=10)
        httpd.server_close()


@pytest.fixture
def ingest(tmp_path, monkeypatch):
    """Hermetic config: allowed_hosts [127.0.0.1], max_mb 500, threshold 50."""

    def fake_get_config():
        return {
            "ingest": {
                "allowed_hosts": ["127.0.0.1"],
                "max_mb": 500,
                "allowed_content_types": ["video/", "audio/", "image/"],
                "job_threshold_mb": 50,
            },
            "paths": {"work_dir": str(tmp_path)},
        }

    monkeypatch.setattr(engine_config, "get_config", fake_get_config)
    monkeypatch.setattr(engine_config, "work_dir", lambda: tmp_path)
    monkeypatch.setattr(engine_config, "media_roots", lambda: [str(tmp_path)])

    def fake_probe_asset(path):
        data = Path(path).read_bytes()
        return {
            "duration": 12.5, "fps": 30.0, "width": 1080, "height": 1920,
            "video_codec": "h264",
            "audio_codec": "aac",
            "audio_channels": 2,
            "sha256": _sha256_bytes(data),
        }

    monkeypatch.setattr(probe_module, "probe_asset", fake_probe_asset)
    return tmp_path


def _downloads(tmp_path: Path) -> Path:
    folder = tmp_path / "downloads"
    return folder


def _base_url(server) -> str:
    host, port = server.server_address[:2]
    return f"http://{host}:{port}"


def test_import_asset_url_downloads_streams_and_registers(server, ingest):
    url = _base_url(server) + "/clip.mp4"

    entry = assets_module.import_asset_url(url)

    assert entry["asset_id"] == _sha256_bytes(_CLIP_BYTES)
    saved = Path(entry["path"])
    assert saved.parent == ingest / "downloads"
    assert saved.read_bytes() == _CLIP_BYTES
    index_file = ingest / "assets" / "index.json"
    assert index_file.is_file()
    index = json.loads(index_file.read_text(encoding="utf-8"))
    assert entry["asset_id"] in index
    assert index[entry["asset_id"]]["path"] == str(saved)


def test_url_host_not_in_allowed_hosts_rejected(server, ingest, monkeypatch):
    monkeypatch.setattr(engine_config, "get_config", lambda: {
        "ingest": {"allowed_hosts": ["example.com"]},
        "paths": {"work_dir": str(ingest)},
    })
    url = _base_url(server) + "/clip.mp4"

    with pytest.raises(ValueError) as excinfo:
        assets_module.import_asset_url(url)
    message = str(excinfo.value)
    assert "127.0.0.1" in message
    assert "[ingest] allowed_hosts" in message
    downloads = _downloads(ingest)
    assert not downloads.exists() or list(downloads.iterdir()) == []


def test_redirect_to_disallowed_host_blocked(server, ingest):
    url = _base_url(server) + "/start"

    with pytest.raises(ValueError) as excinfo:
        assets_module.download_url(url)
    message = str(excinfo.value)
    assert "localhost" in message
    assert "[ingest] allowed_hosts" in message
    downloads = _downloads(ingest)
    assert not downloads.exists() or list(downloads.iterdir()) == []


def test_over_size_cap_aborts_and_cleans_partial_file(server, ingest, monkeypatch):
    monkeypatch.setattr(engine_config, "get_config", lambda: {
        "ingest": {"allowed_hosts": ["127.0.0.1"], "max_mb": 0.001},
        "paths": {"work_dir": str(ingest)},
    })
    url = _base_url(server) + "/big"

    with pytest.raises(ValueError) as excinfo:
        assets_module.download_url(url)
    message = str(excinfo.value)
    assert "[ingest] max_mb" in message
    downloads = _downloads(ingest)
    assert not downloads.exists() or list(downloads.iterdir()) == []


def test_disallowed_content_type_rejected(server, ingest):
    url = _base_url(server) + "/page"

    with pytest.raises(ValueError) as excinfo:
        assets_module.download_url(url)
    message = str(excinfo.value)
    assert "text/html" in message
    assert "[ingest] allowed_content_types" in message
    downloads = _downloads(ingest)
    assert not downloads.exists() or list(downloads.iterdir()) == []


def test_both_path_and_url_error(ingest):
    with pytest.raises(ValueError) as excinfo:
        tools_core._import_asset({"path": str(ingest / "x.mp4"),
                                  "url": "http://127.0.0.1/clip.mp4"})
    assert "pass either 'path' or 'url', not both" in str(excinfo.value)


def test_large_url_import_runs_as_job(server, ingest, monkeypatch):
    monkeypatch.setattr(engine_config, "get_config", lambda: {
        "ingest": {"allowed_hosts": ["127.0.0.1"],
                   "job_threshold_mb": 0.0001},
        "paths": {"work_dir": str(ingest)},
    })
    calls = []

    def fake_submit(fn, *args, **kwargs):
        calls.append((fn, args, kwargs))
        return "job123"

    monkeypatch.setattr(jobs_module, "submit", fake_submit)
    monkeypatch.setattr(assets_module, "register_asset",
                        lambda *a, **k: pytest.fail("register_asset must not run synchronously"))

    result = tools_core._import_asset({"url": _base_url(server) + "/clip.mp4"})

    assert result["result"]["job_id"] == "job123"
    assert result["result"]["status"] == "queued"
    assert result["result"]["path"]
    assert result["result"]["url"].endswith("/clip.mp4")
    assert len(calls) == 1


def test_import_asset_url_dry_run_validates_host(server, ingest, monkeypatch):
    monkeypatch.setattr(engine_config, "get_config", lambda: {
        "ingest": {"allowed_hosts": ["example.com"]},
        "paths": {"work_dir": str(ingest)},
    })
    with pytest.raises(ValueError) as excinfo:
        tools_core._import_asset({"url": _base_url(server) + "/clip.mp4",
                                  "dry_run": True})
    assert "[ingest] allowed_hosts" in str(excinfo.value)

    monkeypatch.setattr(engine_config, "get_config", lambda: {
        "ingest": {"allowed_hosts": ["127.0.0.1"]},
        "paths": {"work_dir": str(ingest)},
    })
    result = tools_core._import_asset({"url": _base_url(server) + "/clip.mp4",
                                       "dry_run": True})
    assert result["result"]["dry_run"] is True
    assert result["result"]["url"].endswith("/clip.mp4")
    downloads = _downloads(ingest)
    assert not downloads.exists() or list(downloads.iterdir()) == []


def test_import_asset_url_tool_returns_result_and_note(server, ingest):
    url = _base_url(server) + "/clip.mp4"

    result = tools_core._import_asset({"url": url})

    assert result["result"]["asset_id"] == _sha256_bytes(_CLIP_BYTES)
    assert url in result["note"]
    saved = Path(result["result"]["path"])
    assert saved.parent == ingest / "downloads"
    index_file = ingest / "assets" / "index.json"
    assert index_file.is_file()
    index = json.loads(index_file.read_text(encoding="utf-8"))
    assert result["result"]["asset_id"] in index