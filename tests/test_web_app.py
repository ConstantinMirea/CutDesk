"""Tests for the CutDesk web UI shell (web/app.py)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from jobqueue import jobs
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
    # test_mcp_server's session-wide MagicMock install leaves web.app.jobs
    # bound to the jobqueue.jobs MagicMock (whose list_jobs() returns []) even
    # after teardown restores sys.modules. Rebind both bindings to the genuine
    # module conftest restored before each test.
    import sys
    import unittest.mock

    import web.app as web_app_module

    if not isinstance(sys.modules.get("jobqueue.jobs"), unittest.mock.MagicMock):
        globals()["jobs"] = sys.modules["jobqueue.jobs"]
        web_app_module.jobs = sys.modules["jobqueue.jobs"]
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


def test_login_wrong_token_401(client):
    response = login(client, "wrong-token")
    assert response.status_code == 401
    assert "Wrong token" in response.json()["error"]
    assert "cutdesk_session" not in response.headers.get("set-cookie", "")


def test_login_sets_httponly_strict_cookie_and_csrf(client):
    response = login(client)
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["csrf_token"]
    set_cookie = response.headers.get("set-cookie", "")
    assert "cutdesk_session" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "SameSite=strict" in set_cookie


def test_projects_requires_session(client):
    response = client.get("/ui/api/projects")
    assert response.status_code == 401
    assert set(response.json()) == {"error"}
    assert login(client).status_code == 200
    response = client.get("/ui/api/projects")
    assert response.status_code == 200
    assert response.json() == {"projects": ["alpha", "demo"]}


def test_jobs_endpoint_lists_queue(client):
    assert login(client).status_code == 200
    job_id = jobs.submit(lambda: None)
    response = client.get("/ui/api/jobs")
    assert response.status_code == 200
    entries = {job["job_id"]: job for job in response.json()["jobs"]}
    assert job_id in entries
    assert set(entries[job_id]) == {
        "job_id",
        "status",
        "progress",
        "eta_seconds",
        "needs_gpu",
    }


def test_expired_session_refused_no_data_leak(client, clock):
    assert login(client).status_code == 200
    clock.advance(61)
    projects = client.get("/ui/api/projects")
    assert projects.status_code == 401
    assert "error" in projects.json()
    assert "projects" not in projects.json()
    queue = client.get("/ui/api/jobs")
    assert queue.status_code == 401
    assert "error" in queue.json()
    assert "jobs" not in queue.json()


def test_logout_requires_csrf_and_clears_session(client):
    csrf_token = login(client).json()["csrf_token"]
    assert client.post("/ui/api/logout").status_code == 403
    assert (
        client.post("/ui/api/logout", headers={"X-CSRF-Token": "wrong"}).status_code
        == 403
    )
    response = client.post("/ui/api/logout", headers={"X-CSRF-Token": csrf_token})
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert client.get("/ui/api/projects").status_code == 401


def test_ui_shell_served(client):
    response = client.get("/ui/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'id="projects"' in response.text
    assert 'id="jobs"' in response.text
    assert "2000" in response.text
    assert "setInterval(loadJobs, 2000)" in response.text
    assert client.get("/ui/index.html").status_code == 200
