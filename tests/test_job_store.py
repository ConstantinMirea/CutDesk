"""Tests for persistent jobs and webhooks."""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import config


def _jobs_module():
    spec = importlib.util.spec_from_file_location("queue.jobs", ROOT / "queue" / "jobs.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _wait(jobs, job_id, status, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = jobs.get_job(job_id)
        if job and job.status == status:
            return job
        time.sleep(0.01)
    raise AssertionError(f"{job_id} did not become {status}")


def _write_record(directory, record):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / (record["job_id"] + ".json")).write_text(json.dumps(record), encoding="utf-8")


class _Stub:
    def __init__(self, handler_factory):
        self.requests = []
        self._lock = threading.Lock()
        self._handler = handler_factory(self)
        self.server = HTTPServer(("127.0.0.1", 0), self._handler)
        self.url = "http://127.0.0.1:%d/cb" % self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        return False


def _recording_factory(statuses):
    def factory(stub):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length)
                with stub._lock:
                    stub.requests.append((self.command, dict(self.headers), body))
                    index = len(stub.requests) - 1
                status = statuses[index] if index < len(statuses) else statuses[-1]
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, format, *args):  # noqa: N802
                pass

        return Handler

    return factory


def test_record_persisted_atomically(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    config.reload()
    jobs = _jobs_module()
    job_id = jobs.submit(lambda: {"ok": True}, kind="echo")
    _wait(jobs, job_id, "done")
    record_path = tmp_path / "jobs" / (job_id + ".json")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["status"] == "done"
    assert record["output"] == {"ok": True}
    assert list((tmp_path / "jobs").glob("*.tmp")) == []


def test_recover_running_and_waiting_gpu_failed_retryable(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    config.reload()
    jobs = _jobs_module()
    for job_id, status in [("running-id", "running"), ("waiting-id", "waiting_gpu")]:
        _write_record(tmp_path / "jobs", {"job_id": job_id, "status": status, "progress": 0.0, "eta_seconds": None, "logs": [], "output": {}, "needs_gpu": False, "kind": None, "args": [], "kwargs": {}, "callback_url": None, "error": None, "retryable": False, "updated_at": 0.0})
    jobs.recover()
    for job_id in ("running-id", "waiting-id"):
        job = jobs.get_job(job_id)
        assert job.status == "failed"
        assert job.error == "interrupted by restart"
        assert job.retryable is True
        assert "interrupted by restart" in job.logs
        assert json.loads((tmp_path / "jobs" / (job_id + ".json")).read_text(encoding="utf-8"))["status"] == "failed"


def test_recover_requeues_queued_job_with_registered_kind(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    config.reload()
    jobs = _jobs_module()
    jobs.register_kind("echo", lambda value: {"echo": value})
    _write_record(tmp_path / "jobs", {"job_id": "queued-echo", "status": "queued", "progress": 0.0, "eta_seconds": None, "logs": [], "output": {}, "needs_gpu": False, "kind": "echo", "args": [7], "kwargs": {}, "callback_url": None, "error": None, "retryable": False, "updated_at": 0.0})
    _write_record(tmp_path / "jobs", {"job_id": "queued-unknown", "status": "queued", "progress": 0.0, "eta_seconds": None, "logs": [], "output": {}, "needs_gpu": False, "kind": "unknown", "args": [1], "kwargs": {}, "callback_url": None, "error": None, "retryable": False, "updated_at": 0.0})
    jobs.recover()
    assert _wait(jobs, "queued-echo", "done").output == {"echo": 7}
    assert jobs.get_job("queued-unknown").status == "queued"


def test_submit_rejects_disallowed_callback_host(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    config.reload()
    monkeypatch.setattr(config, "get_config", lambda: {"webhooks": {"allowed_hosts": ["127.0.0.1"], "secret": "***"}})
    jobs = _jobs_module()
    try:
        jobs.submit(lambda: {}, callback_url="http://blocked.invalid/cb")
    except jobs.webhooks.WebhookError:
        pass
    else:
        raise AssertionError("expected WebhookError")
    assert not (tmp_path / "jobs").exists() or not list((tmp_path / "jobs").glob("*.json"))
    assert jobs.submit(lambda: {}, callback_url="http://127.0.0.1:9/cb")


def test_webhook_signature_header_hmac_sha256(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    config.reload()
    jobs = _jobs_module()
    webhooks = jobs.webhooks
    payload = {"job_id": "abc", "status": "done", "output": {"ok": True}, "delivery_id": "abc:done"}
    with _Stub(_recording_factory([200])) as stub:
        assert webhooks.deliver(stub.url, payload, secret="s3cret", allowed_hosts=["127.0.0.1"], timeout=2, retries=0, backoff=0)
    method, headers, body = stub.requests[0]
    assert method == "POST"
    assert headers["X-CutDesk-Signature"] == "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    assert headers["X-CutDesk-Delivery-Id"] == payload["delivery_id"]
    assert json.loads(body) == payload


def test_webhook_delivery_retries_timeout_and_idempotency(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    config.reload()
    jobs = _jobs_module()
    webhooks = jobs.webhooks
    payload = {"job_id": "retry", "status": "done", "output": {}, "delivery_id": "retry:done"}
    with _Stub(_recording_factory([500, 500, 200])) as stub:
        assert webhooks.deliver(stub.url, payload, secret="s", allowed_hosts=["127.0.0.1"], timeout=2, retries=2, backoff=0)
    assert len(stub.requests) == 3
    with _Stub(_recording_factory([500])) as stub:
        assert webhooks.deliver(stub.url, payload, secret="s", allowed_hosts=["127.0.0.1"], timeout=2, retries=3, backoff=0) is False
    assert len(stub.requests) == 4

    def slow_factory(stub):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(length)
                time.sleep(1.0)
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, format, *args):  # noqa: N802
                pass

        return Handler

    with _Stub(slow_factory) as stub:
        started = time.monotonic()
        assert webhooks.deliver(stub.url, payload, secret="s", allowed_hosts=["127.0.0.1"], timeout=0.1, retries=0, backoff=0) is False
        assert time.monotonic() - started < 2
    with _Stub(_recording_factory([200])) as stub:
        webhooks.deliver(stub.url, payload, secret="s", allowed_hosts=["127.0.0.1"], timeout=2, retries=0, backoff=0)
        webhooks.deliver(stub.url, payload, secret="s", allowed_hosts=["127.0.0.1"], timeout=2, retries=0, backoff=0)
    assert [headers["X-CutDesk-Delivery-Id"] for _, headers, _ in stub.requests] == [payload["delivery_id"]] * 2


def test_webhook_failure_never_fails_job(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    config.reload()
    monkeypatch.setattr(config, "get_config", lambda: {"webhooks": {"allowed_hosts": ["127.0.0.1"], "secret": "s", "timeout_seconds": 2, "retries": 0, "backoff_seconds": 0}})
    jobs = _jobs_module()
    with _Stub(_recording_factory([500])) as stub:
        job_id = jobs.submit(lambda: {"ok": True}, callback_url=stub.url)
        deadline = time.monotonic() + 3
        job = None
        while time.monotonic() < deadline:
            job = jobs.get_job(job_id)
            if job and job.status == "done" and any("webhook failed" in line for line in job.logs):
                break
            time.sleep(0.01)
        assert job.status == "done"
        assert any("webhook failed" in line for line in job.logs)
