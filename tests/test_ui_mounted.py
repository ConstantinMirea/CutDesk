"""A1976: the web UI router is mounted on the MCP app built by create_app.

The real ``create_app`` is built per test with a test-only token via
``CUTDESK_MCP_TOKEN`` and a temporary work dir via ``CUTDESK_WORK_DIR``.
``project.store`` captures ``engine.config.work_dir()`` at import time, so the
fixture also points ``project.store.DEFAULT_WORK_DIR`` at the temp dir: with
``work_dir=None`` the mounted router resolves through that fallback exactly as
it would in production. Approvals are seeded with the real
``project.approvals`` store.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient


def _seeded_client(tmp_path, monkeypatch, caplog):
    """Build the real MCP app on a temp work dir with a test-only token.

    Returns (client, token, approval_id). ``monkeypatch`` is undone after
    each test and the context manager closes the TestClient; ``caplog`` is
    captured here so callers can assert the token never appears in logs.
    """
    token = "a1976-" + "test-only-token"
    monkeypatch.setenv("CUTDESK_MCP_TOKEN", token)
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    # Re-point the import-time work-dir fallback so the router's
    # work_dir=None resolution sees the temp dir, not the real one.
    import project.store as project_store

    monkeypatch.setattr(project_store, "DEFAULT_WORK_DIR", str(tmp_path))

    from project import approvals as approvals_module
    from project import store as store_module

    store_module.create_project("demo", "shorts", work_dir=tmp_path)
    approval_id = approvals_module.request_approval(
        "demo", "job-1", "Ship it?", work_dir=tmp_path
    )

    from cutdesk_mcp.server import create_app

    client = TestClient(create_app())
    return client, token, approval_id


@pytest.fixture
def mounted(tmp_path, monkeypatch, caplog):
    with caplog.at_level(logging.DEBUG):
        client, token, approval_id = _seeded_client(tmp_path, monkeypatch, caplog)
    try:
        yield client, token, approval_id
    finally:
        client.close()


def _login(client, token):
    return client.post("/ui/api/login", json={"token": token})


def test_ui_index_served_without_login(mounted):
    client, token, _approval_id = mounted
    response = client.get("/ui/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'id="login"' in response.text
    assert token not in response.text


def test_projects_and_approvals_unauthenticated(mounted):
    client, token, _approval_id = mounted
    for path in ("/ui/api/projects", "/ui/api/approvals"):
        response = client.get(path)
        assert response.status_code == 401
        assert set(response.json()) == {"error"}
        assert "projects" not in response.json()
        assert "approvals" not in response.json()
        assert token not in response.text


def test_login_then_approvals_listed(mounted):
    client, token, approval_id = mounted
    response = _login(client, token)
    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert response.json()["csrf_token"]
    assert token not in response.text
    approvals = client.get("/ui/api/approvals")
    assert approvals.status_code == 200
    assert "approvals" in approvals.json()
    assert any(
        entry["approval_id"] == approval_id for entry in approvals.json()["approvals"]
    )
    assert token not in approvals.text


def test_approve_seeded_approval(mounted):
    client, token, approval_id = mounted
    csrf_token = _login(client, token).json()["csrf_token"]
    response = client.post(
        "/ui/api/approvals/{}/approve".format(approval_id),
        json={"comment": "looks good"},
        headers={"X-CSRF-Token": csrf_token},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "approved"
    assert response.json()["comment"] == "looks good"
    assert token not in response.text


def test_reject_seeded_approval(mounted):
    client, token, approval_id = mounted
    csrf_token = _login(client, token).json()["csrf_token"]
    response = client.post(
        "/ui/api/approvals/{}/reject".format(approval_id),
        json={"comment": "needs work"},
        headers={"X-CSRF-Token": csrf_token},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "rejected"
    assert response.json()["comment"] == "needs work"
    assert token not in response.text


def test_wrong_token_login_rejected(mounted):
    client, token, _approval_id = mounted
    response = _login(client, "not-the-" + token)
    assert response.status_code == 401
    assert "Wrong token" in response.json()["error"]
    assert "cutdesk_session" not in response.headers.get("set-cookie", "")
    assert token not in response.text
    assert client.get("/ui/api/approvals").status_code == 401


def test_health_and_tools_auth_unchanged(mounted):
    client, token, _approval_id = mounted
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert token not in health.text
    unauthenticated = client.post("/tools/echo", json={})
    assert unauthenticated.status_code == 401
    assert token not in unauthenticated.text


def test_token_never_in_responses_urls_or_logs(tmp_path, monkeypatch, caplog):
    with caplog.at_level(logging.DEBUG):
        client, token, approval_id = _seeded_client(tmp_path, monkeypatch, caplog)
    try:
        seen = []
        responses = [
            client.get("/ui/"),
            client.get("/ui/api/projects"),
            client.get("/ui/api/approvals"),
            client.get("/health"),
            _login(client, "wrong"),
        ]
        login = _login(client, token)
        responses.append(login)
        csrf_token = login.json()["csrf_token"]
        responses.append(
            client.post(
                "/ui/api/approvals/{}/approve".format(approval_id),
                json={"comment": "ok"},
                headers={"X-CSRF-Token": csrf_token},
            )
        )
        for response in responses:
            assert token not in response.text
            assert token not in str(response.url)
            for header_value in response.headers.values():
                assert token not in header_value
        assert token not in caplog.text
    finally:
        client.close()
