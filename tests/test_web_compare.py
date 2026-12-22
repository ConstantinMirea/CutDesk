"""Tests for the side-by-side compare API and compare.js (A1920)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from web.app import create_ui_app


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
    (tmp_path / "projects" / "alpha").mkdir(parents=True)
    (tmp_path / "projects" / "demo").mkdir(parents=True)
    app = create_ui_app(
        token="test-" + "token",
        work_dir=tmp_path,
        session_ttl_seconds=60,
        clock=clock,
    )
    with TestClient(app) as test_client:
        yield test_client


def login(client, token="test-" + "token"):
    return client.post("/ui/api/login", json={"token": token})


def _write_project(tmp_path, name, version, duration_seconds=None):
    project_dir = tmp_path / "projects" / name
    project_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "name": name,
        "preset": "preview",
        "version": version,
        "created_at": "2026-12-01T00:00:00+00:00",
        "tracks": [],
        "overlays": [],
        "asset_refs": [],
        "schema_version": 1,
        "render_settings": {},
    }
    if duration_seconds is not None:
        data["duration_seconds"] = duration_seconds
    contents = json.dumps(data, sort_keys=True, indent=2)
    (project_dir / "current.json").write_text(contents, encoding="utf-8")
    (project_dir / "v{}.json".format(version)).write_text(contents, encoding="utf-8")
    return data


def _write_history(tmp_path, name, current=2):
    project_dir = tmp_path / "projects" / name
    (project_dir / "history.json").write_text(
        json.dumps({"current": current, "redo": [], "snapshots": {}}),
        encoding="utf-8",
    )


@pytest.fixture
def alpha_project(tmp_path):
    _write_project(tmp_path, "alpha", 1, duration_seconds=10)
    _write_project(tmp_path, "alpha", 2, duration_seconds=20)
    _write_history(tmp_path, "alpha", current=2)
    return tmp_path


def test_compare_returns_two_distinct_versions(client, alpha_project):
    assert login(client).status_code == 200
    response = client.get("/ui/api/compare", params={"project": "alpha", "left": "v1", "right": "v2"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"left", "right"}
    assert body["left"]["version_id"] == "v1"
    assert body["right"]["version_id"] == "v2"
    assert body["left"]["version_id"] != body["right"]["version_id"]
    for side in (body["left"], body["right"]):
        assert set(side) == {"version_id", "render_path", "duration_seconds", "source"}


def test_compare_same_version_refused(client, alpha_project):
    assert login(client).status_code == 200
    response = client.get("/ui/api/compare", params={"project": "alpha", "left": "v1", "right": "v1"})
    assert response.status_code == 400
    assert response.json() == {"error": "left and right must be different versions."}


def test_compare_version_without_render_gets_preview_job(client, alpha_project):
    assert login(client).status_code == 200
    response = client.get("/ui/api/compare", params={"project": "alpha", "left": "v1", "right": "v2"})
    assert response.status_code == 200
    body = response.json()
    assert body["left"]["source"] == "preview"
    assert body["left"]["render_path"] is None
    assert body["right"]["source"] == "preview"
    assert body["right"]["render_path"] is None


def test_compare_different_durations_use_timeline_clock(client, alpha_project):
    assert login(client).status_code == 200
    response = client.get("/ui/api/compare", params={"project": "alpha", "left": "v1", "right": "v2"})
    assert response.status_code == 200
    body = response.json()
    assert body["left"]["duration_seconds"] == 10.0
    assert body["right"]["duration_seconds"] == 20.0


def test_compare_requires_login(client, alpha_project):
    response = client.get("/ui/api/compare", params={"project": "alpha", "left": "v1", "right": "v2"})
    assert response.status_code == 401


def test_compare_js_served(client):
    response = client.get("/ui/compare.js")
    assert response.status_code == 200
    assert "wipe" in response.text
