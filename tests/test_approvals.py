"""Tests for project/approvals.py and the UI approval routes."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from jobqueue import webhooks
from project import approvals, history, store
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
    app = create_ui_app(
        token="test-" + "token",
        work_dir=tmp_path,
        session_ttl_seconds=60,
        clock=clock,
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def project_dir(tmp_path):
    store.create_project("demo", "shorts", tmp_path)
    return tmp_path / "projects" / "demo"


@pytest.fixture
def deliver_calls(monkeypatch):
    calls = []

    def recorder(callback_url, payload, **kwargs):
        calls.append((callback_url, payload))
        return True

    monkeypatch.setattr(webhooks, "deliver", recorder)
    return calls


def login(client):
    response = client.post("/ui/api/login", json={"token": "test-" + "token"})
    assert response.status_code == 200
    return response.json()["csrf_token"]


def test_request_and_get_pending(project_dir, tmp_path):
    approval_id = approvals.request_approval("demo", "job-1", "ship it", work_dir=tmp_path)
    assert approval_id
    record = approvals.get_approval("demo", approval_id, work_dir=tmp_path)
    assert record["status"] == "pending"
    assert record["approval_id"] == approval_id
    assert record["render_job_id"] == "job-1"
    assert record["message"] == "ship it"


def test_wait_bounded_timeout(project_dir, tmp_path):
    approval_id = approvals.request_approval("demo", "job-1", "ship it", work_dir=tmp_path)
    started = time.monotonic()
    record = approvals.wait_for_approval("demo", approval_id, timeout=1, work_dir=tmp_path)
    assert time.monotonic() - started < 2
    assert record["status"] == "pending"


def test_approve_from_ui_route(client, project_dir, tmp_path):
    approval_id = approvals.request_approval("demo", "job-1", "ship it", work_dir=tmp_path)
    csrf = login(client)
    response = client.post(
        "/ui/api/approvals/{}/approve".format(approval_id),
        json={"comment": "looks good"},
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "approved"
    waited = approvals.wait_for_approval("demo", approval_id, work_dir=tmp_path)
    assert waited["status"] == "approved"
    assert waited["comment"] == "looks good"


def test_reject_from_ui_route(client, project_dir, tmp_path):
    approval_id = approvals.request_approval("demo", "job-1", "ship it", work_dir=tmp_path)
    csrf = login(client)
    response = client.post(
        "/ui/api/approvals/{}/reject".format(approval_id),
        json={"comment": "not yet"},
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "rejected"
    waited = approvals.wait_for_approval("demo", approval_id, work_dir=tmp_path)
    assert waited["status"] == "rejected"
    assert waited["comment"] == "not yet"


def test_double_click_idempotent(client, project_dir, tmp_path, deliver_calls):
    approval_id = approvals.request_approval(
        "demo", "job-1", "ship it", callback_url="https://example.com/cb", work_dir=tmp_path
    )
    csrf = login(client)
    url = "/ui/api/approvals/{}/approve".format(approval_id)
    assert client.post(url, json={"comment": "ok"}, headers={"X-CSRF-Token": csrf}).status_code == 200
    assert client.post(url, json={"comment": "ok again"}, headers={"X-CSRF-Token": csrf}).status_code == 200
    record = approvals.get_approval("demo", approval_id, work_dir=tmp_path)
    assert record["status"] == "approved"
    assert record["comment"] == "ok"
    entries = [
        entry
        for entry in history.get_changelog(project_dir)["result"]["entries"]
        if entry.get("tool") == "approval"
    ]
    assert len(entries) == 1
    assert len(deliver_calls) == 1


def test_superseded_version_is_stale(project_dir, tmp_path):
    approval_id = approvals.request_approval("demo", "job-1", "ship it", work_dir=tmp_path)
    assert approvals.get_approval("demo", approval_id, work_dir=tmp_path)["status"] == "pending"
    history_path = project_dir / history.HISTORY_FILE
    state = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else {"current": 1}
    state["current"] = 2
    history_path.write_text(json.dumps(state), encoding="utf-8")
    assert approvals.get_approval("demo", approval_id, work_dir=tmp_path)["status"] == "stale"


def test_decision_webhook_and_changelog(project_dir, tmp_path, deliver_calls):
    approval_id = approvals.request_approval(
        "demo", "job-1", "ship it", callback_url="https://example.com/cb", work_dir=tmp_path
    )
    result = approvals.decide_approval("demo", approval_id, "approved", "ship it", work_dir=tmp_path)
    assert result["status"] == "approved"
    assert len(deliver_calls) == 1
    assert deliver_calls[0][1]["status"] == "approved"
    assert deliver_calls[0][1]["job_id"] == "job-1"
    entries = [
        entry
        for entry in history.get_changelog(project_dir)["result"]["entries"]
        if entry.get("tool") == "approval"
    ]
    assert len(entries) == 1
    assert entries[0]["args"]["approval_id"] == approval_id
    assert entries[0]["args"]["decision"] == "approved"
