"""Tests for persistent job records and webhooks."""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import threading
import time

from http.server import BaseHTTPRequestHandler, HTTPServer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import config as engine_config

_counter = itertools.count(1)


def _load_jobs(monkeypatch, tmp_path):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    engine_config.reload()
    name = f"jobqueue_jobs_under_test_{next(_counter)}"
    spec = importlib.util.spec_from_file_location(name, ROOT / "jobqueue" / "jobs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _wait(job_id, status, jobs, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = jobs.get_job(job_id)
        if job and job.status == status:
            return job
        time.sleep(0.01)
    raise AssertionError(f"{job_id} did not become {status}")


def _write_record(tmp_path, record):
    directory = tmp_path / "jobs"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{record['job_id']}.json").write_text(json.dumps(record), encoding="utf-8")


def _record(job_id, **overrides):
    base = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0.0,
        "eta_seconds": None,
        "logs": [],
        "output": {},
        "needs_gpu": False,
        "kind": None,
        "args": [],
        "kwargs": {},
        "callback_url": None,
        "error": None,
        "retryable": False,
        "updated_at": 0.0,
    }
    base.update(overrides)
    return base


def _start_server(handler_factory):
    server = HTTPServer(("127.0.0.1", 0), handler_factory)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/cb"
    return server, thread, url


def _recording_factory(records, statuses=None, delay=0.0):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            records.append(
                {
                    "method": self.command,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
            )
            if delay:
                time.sleep(delay)
            if statuses is not None:
                status = statuses[min(len(records) - 1, len(statuses) - 1)]
            else:
                status = 200
            payload = b"{}"
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    return Handler


def test_record_persisted_atomically(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    job_id = jobs.submit(lambda: {"ok": True}, kind="echo")
    _wait(job_id, "done", jobs)
    path = tmp_path / "jobs" / f"{job_id}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["status"] == "done"
    assert record["output"] == {"ok": True}
    assert not list((tmp_path / "jobs").glob("*.tmp"))


def test_recover_running_and_waiting_gpu_failed_retryable(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    _write_record(tmp_path, _record("run1", status="running"))
    _write_record(tmp_path, _record("wait1", status="waiting_gpu"))
    jobs.recover()
    for job_id in ("run1", "wait1"):
        job = jobs.get_job(job_id)
        assert job is not None
        assert job.status == "failed"
        assert job.error == "interrupted by restart"
        assert job.retryable is True
        assert "interrupted by restart" in job.logs
        record = json.loads((tmp_path / "jobs" / f"{job_id}.json").read_text(encoding="utf-8"))
        assert record["status"] == "failed"


def test_recover_requeues_queued_job_with_registered_kind(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    jobs.register_kind("echo", lambda value: {"echo": value})
    _write_record(tmp_path, _record("known1", status="queued", kind="echo", args=[7], kwargs={}))
    _write_record(tmp_path, _record("unknown1", status="queued", kind="unknown", args=[], kwargs={}))
    jobs.recover()
    done = _wait("known1", "done", jobs)
    assert done.output == {"echo": 7}
    unknown = jobs.get_job("unknown1")
    assert unknown is not None
    assert unknown.status == "failed"
    assert unknown.error == "interrupted by restart"
    assert unknown.retryable is True


def test_submit_rejects_disallowed_callback_host(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        engine_config,
        "get_config",
        lambda: {"webhooks": {"allowed_hosts": ["127.0.0.1"], "secret": "s3cret"}},
    )
    try:
        jobs.submit(lambda: {"ok": True}, callback_url="http://blocked.invalid/cb")
    except jobs.webhooks.WebhookError:
        pass
    else:
        raise AssertionError("expected WebhookError")
    jobs_dir = tmp_path / "jobs"
    assert not jobs_dir.exists() or list(jobs_dir.glob("*.json")) == []
    job_id = jobs.submit(lambda: {"ok": True}, callback_url="http://127.0.0.1:9/cb")
    assert job_id


def test_webhook_signature_header_hmac_sha256(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    records = []
    server, thread, url = _start_server(_recording_factory(records))
    try:
        payload = {"job_id": "abc", "status": "done", "output": {"ok": True}, "delivery_id": "abc:done"}
        assert jobs.webhooks.deliver(
            url, payload, secret="s3cret", allowed_hosts=["127.0.0.1"], timeout=2, retries=0, backoff=0
        ) is True
    finally:
        server.shutdown()
        thread.join(timeout=2)
    assert len(records) == 1
    record = records[0]
    assert record["method"] == "POST"
    assert record["headers"]["x-cutdesk-signature"] == "sha256=" + hmac.new(b"s3cret", record["body"], hashlib.sha256).hexdigest()
    assert record["headers"]["x-cutdesk-delivery-id"] == payload["delivery_id"]
    assert json.loads(record["body"]) == payload


def test_webhook_delivery_retries_timeout_and_idempotency(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    webhooks = jobs.webhooks
    payload = {"job_id": "retry1", "status": "done", "output": {}, "delivery_id": "retry1:done"}

    records = []
    server, thread, url = _start_server(_recording_factory(records, statuses=[500, 500, 200]))
    try:
        assert webhooks.deliver(url, payload, secret="s", allowed_hosts=["127.0.0.1"], timeout=2, retries=2, backoff=0) is True
    finally:
        server.shutdown()
        thread.join(timeout=2)
    assert len(records) == 3

    records = []
    server, thread, url = _start_server(_recording_factory(records, statuses=[500]))
    try:
        assert webhooks.deliver(url, payload, secret="s", allowed_hosts=["127.0.0.1"], timeout=2, retries=3, backoff=0) is False
    finally:
        server.shutdown()
        thread.join(timeout=2)
    assert len(records) == 4

    records = []
    server, thread, url = _start_server(_recording_factory(records, delay=1.0))
    try:
        started = time.monotonic()
        assert webhooks.deliver(url, payload, secret="s", allowed_hosts=["127.0.0.1"], timeout=0.1, retries=0, backoff=0) is False
        assert time.monotonic() - started < 2
    finally:
        server.shutdown()
        thread.join(timeout=2)

    records = []
    server, thread, url = _start_server(_recording_factory(records))
    try:
        webhooks.deliver(url, payload, secret="s", allowed_hosts=["127.0.0.1"], timeout=2, retries=0, backoff=0)
        webhooks.deliver(url, payload, secret="s", allowed_hosts=["127.0.0.1"], timeout=2, retries=0, backoff=0)
    finally:
        server.shutdown()
        thread.join(timeout=2)
    assert [r["headers"]["x-cutdesk-delivery-id"] for r in records] == ["retry1:done", "retry1:done"]


def test_webhook_failure_never_fails_job(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    records = []
    server, thread, url = _start_server(_recording_factory(records, statuses=[500]))
    monkeypatch.setattr(
        engine_config,
        "get_config",
        lambda: {"webhooks": {"allowed_hosts": ["127.0.0.1"], "secret": "s3cret", "timeout_seconds": 2, "retries": 0, "backoff_seconds": 0}},
    )
    try:
        job_id = jobs.submit(lambda: {"ok": True}, callback_url=url)
        _wait(job_id, "done", jobs)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = jobs.get_job(job_id)
            if job and any("webhook failed" in entry for entry in job.logs):
                break
            time.sleep(0.01)
        job = jobs.get_job(job_id)
        assert job.status == "done"
        assert any("webhook failed" in entry for entry in job.logs)
    finally:
        server.shutdown()
        thread.join(timeout=2)
