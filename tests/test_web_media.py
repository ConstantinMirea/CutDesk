"""A1894: tests for media Range serving and the timeline API."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from engine import config as engine_config
from project import model, store
from web.app import (
    MEDIA_FORBIDDEN_ERROR,
    MEDIA_NOT_FOUND_ERROR,
    RANGE_ERROR,
    create_ui_app,
)

TOKEN = "test-" + "token"
DATA = b"0123456789"


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def client(tmp_path, clock):
    app = create_ui_app(token=TOKEN, work_dir=tmp_path, session_ttl_seconds=60, clock=clock)
    with TestClient(app) as test_client:
        yield test_client


def login(client, token=TOKEN):
    return client.post("/ui/api/login", json={"token": token})


@pytest.fixture
def logged_in(client):
    assert login(client).status_code == 200
    return client


@pytest.fixture
def media_file(tmp_path):
    proxies = tmp_path / "proxies"
    proxies.mkdir(parents=True, exist_ok=True)
    target = proxies / "a.mp4"
    target.write_bytes(DATA)
    return target


def test_media_requires_session(client, media_file):
    response = client.get("/ui/media", params={"path": "proxies/a.mp4"})
    assert response.status_code == 401
    assert "error" in response.json()


def test_media_full_get(logged_in, media_file):
    response = logged_in.get("/ui/media", params={"path": "proxies/a.mp4"})
    assert response.status_code == 200
    assert response.content == DATA
    assert response.headers["accept-ranges"] == "bytes"
    assert response.headers["content-length"] == "10"


def test_media_range_start_end(logged_in, media_file):
    response = logged_in.get("/ui/media", params={"path": "proxies/a.mp4"}, headers={"Range": "bytes=2-5"})
    assert response.status_code == 206
    assert response.content == b"2345"
    assert response.headers["content-range"] == "bytes 2-5/10"


def test_media_range_open_ended(logged_in, media_file):
    response = logged_in.get("/ui/media", params={"path": "proxies/a.mp4"}, headers={"Range": "bytes=8-"})
    assert response.status_code == 206
    assert response.content == b"89"
    assert response.headers["content-range"] == "bytes 8-9/10"


def test_media_range_suffix(logged_in, media_file):
    response = logged_in.get("/ui/media", params={"path": "proxies/a.mp4"}, headers={"Range": "bytes=-3"})
    assert response.status_code == 206
    assert response.content == b"789"
    assert response.headers["content-range"] == "bytes 7-9/10"


def test_media_range_suffix_larger_than_size(logged_in, media_file):
    response = logged_in.get("/ui/media", params={"path": "proxies/a.mp4"}, headers={"Range": "bytes=-999"})
    assert response.status_code == 206
    assert response.content == DATA
    assert response.headers["content-range"] == "bytes 0-9/10"


def test_media_range_end_clamped(logged_in, media_file):
    response = logged_in.get("/ui/media", params={"path": "proxies/a.mp4"}, headers={"Range": "bytes=5-999"})
    assert response.status_code == 206
    assert response.content == b"56789"
    assert response.headers["content-range"] == "bytes 5-9/10"


def test_media_range_start_past_end_416(logged_in, media_file):
    response = logged_in.get("/ui/media", params={"path": "proxies/a.mp4"}, headers={"Range": "bytes=10-"})
    assert response.status_code == 416
    assert response.headers["content-range"] == "bytes */10"
    assert response.json()["error"] == RANGE_ERROR


def test_media_range_malformed_416(logged_in, media_file):
    for header in ("bytes=abc", "bytes=1-3,5-7"):
        response = logged_in.get("/ui/media", params={"path": "proxies/a.mp4"}, headers={"Range": header})
        assert response.status_code == 416
        assert response.headers["content-range"] == "bytes */10"
        assert response.json()["error"] == RANGE_ERROR


def test_media_traversal_rejected(tmp_path, clock):
    work = tmp_path / "work"
    work.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_bytes(b"TOP-SECRET")
    app = create_ui_app(token=TOKEN, work_dir=work, session_ttl_seconds=60, clock=clock)
    with TestClient(app) as logged:
        assert login(logged).status_code == 200
        for path in ("../secret.txt", str(secret)):
            response = logged.get("/ui/media", params={"path": path})
            assert response.status_code == 403
            assert response.json()["error"] == MEDIA_FORBIDDEN_ERROR
            assert b"TOP-SECRET" not in response.content


def test_media_output_root_allowed(tmp_path, clock, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    exports = tmp_path / "exports"
    exports.mkdir()
    (exports / "render.mp4").write_bytes(DATA)
    monkeypatch.setattr(engine_config, "export_roots", lambda: [str(exports)])
    app = create_ui_app(token=TOKEN, work_dir=work, session_ttl_seconds=60, clock=clock)
    with TestClient(app) as logged:
        assert login(logged).status_code == 200
        response = logged.get("/ui/media", params={"path": str(exports / "render.mp4")})
        assert response.status_code == 200
        assert response.content == DATA


def _make_demo_project(work_dir):
    project = model.new_project("demo", "shorts")
    model.add_track(project, "video", "video")
    model.add_clip(
        project,
        "video",
        {"clip_id": "c1", "asset_ref": "media/one.mp4", "src_in": 0.0, "src_out": 5.0, "tl_in": 0.0, "tl_out": 5.0},
    )
    store.save_project(project, work_dir=work_dir)
    return project


def test_timeline_endpoint_returns_snapshot_and_scrubs(client, tmp_path):
    _make_demo_project(tmp_path)
    # No login returns 401.
    assert client.get("/ui/api/timeline", params={"project": "demo", "t": 2}).status_code == 401
    assert login(client).status_code == 200
    response = client.get("/ui/api/timeline", params={"project": "demo", "t": 2})
    assert response.status_code == 200
    body = response.json()
    assert "tracks" in body["timeline"]["edl"]
    assert len(body["playhead"]["clips"]) == 1
    entry = body["playhead"]["clips"][0]
    assert entry["clip_id"] == "c1"
    assert entry["asset_id"] == "media/one.mp4"
    assert entry["track_id"] == "video"
    end = client.get("/ui/api/timeline", params={"project": "demo", "t": 5})
    assert end.status_code == 200
    assert end.json()["playhead"]["clips"] == []
    assert client.get("/ui/api/timeline", params={"project": "nope", "t": 2}).status_code == 404


def test_timeline_js_served(client):
    response = client.get("/ui/timeline.js")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/javascript")
