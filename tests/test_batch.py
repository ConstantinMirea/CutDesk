"""A1927: tests for batch mode (jobqueue.batch + batch MCP tools)."""

from __future__ import annotations

import hashlib
import json
import threading
import time

import pytest

from jobqueue import batch, jobs, webhooks
from jobqueue.batch import cancel_batch, get_batch, retry_batch_item, start_batch
from project import recipes


def _make_asset(tmp_path, name, content):
    media = tmp_path / "media" / name
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(content)
    return hashlib.sha256(content).hexdigest(), media


def _write_registry(tmp_path):
    entries = {}
    for name in ("intro", "clip1", "clip2", "outro"):
        entries[_make_asset(tmp_path, name + ".bin", (name + "-bytes").encode())[0]] = None
    # Rebuild with media paths (real assets/index.json shape).
    index = {}
    for name in ("intro", "clip1", "clip2", "outro"):
        asset_id = hashlib.sha256((name + "-bytes").encode()).hexdigest()
        index[asset_id] = {
            "path": str((tmp_path / "media" / (name + ".bin")).resolve()),
            "probe": {"sha256": asset_id, "duration": 2.0},
        }
    folder = tmp_path / "assets"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return index


@pytest.fixture()
def work_dir(tmp_path):
    _write_registry(tmp_path)
    return tmp_path


@pytest.fixture()
def gpu_backend():
    class FakeBackend:
        def __init__(self):
            self.active = 0
            self.max_active = 0
            self.acquires = 0
            self.releases = 0
            self._lock = threading.Lock()

        def acquire(self, timeout=None, cancel_check=None, log=None):
            if cancel_check is not None and cancel_check():
                from engine.gpu_lock import LeaseCancelled
                raise LeaseCancelled("cancelled")
            with self._lock:
                self.active += 1
                self.acquires += 1
                self.max_active = max(self.max_active, self.active)

        def release(self):
            with self._lock:
                self.releases += 1
                self.active -= 1

        def is_unavailable(self):
            return False

    backend = FakeBackend()
    jobs.set_gpu_backend(backend)
    try:
        yield backend
    finally:
        jobs.set_gpu_backend(None)


def _wait_batch(batch_id, predicate, work_dir, timeout=5.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = get_batch(batch_id, work_dir=work_dir)
        if predicate(last):
            return last
        time.sleep(0.01)
    raise AssertionError("batch {} did not reach expected state; last={}".format(batch_id, last))


def _completed(record):
    return record["status"] == "completed"


def test_start_batch_creates_child_jobs_and_get_batch_reports_items(work_dir, monkeypatch, gpu_backend):
    calls = []

    def fake_run_recipe(name, inputs, work_dir=None):
        calls.append((name, inputs, work_dir))
        marker = inputs.get("marker", "?")
        return {"project_id": "project-" + marker, "job_id": "job-" + marker}

    monkeypatch.setattr(recipes, "run_recipe", fake_run_recipe)
    inputs = [{"marker": "one"}, {"marker": "two"}]
    record = start_batch("Test Recipe", inputs, work_dir=work_dir)
    assert record["batch_id"].startswith("batch-")
    assert len(record["items"]) == 2
    assert all(item["child_job_id"] for item in record["items"])

    final = _wait_batch(record["batch_id"], _completed, work_dir)
    assert final["status"] == "completed"
    assert [item["status"] for item in final["items"]] == ["done", "done"]
    assert final["items"][0]["project_id"] == "project-one"
    assert final["items"][0]["job_id"] == "job-one"
    assert final["items"][1]["project_id"] == "project-two"
    assert final["items"][1]["job_id"] == "job-two"
    assert sorted(calls, key=lambda c: c[1].get('marker', '')) == sorted([
        ("Test Recipe", {"marker": "one"}, work_dir),
        ("Test Recipe", {"marker": "two"}, work_dir),
    ], key=lambda c: c[1].get('marker', ''))


def test_one_failed_item_does_not_stop_other_items(work_dir, monkeypatch, gpu_backend):
    def fake_run_recipe(name, inputs, work_dir=None):
        if inputs.get("marker") == "bad":
            raise RuntimeError("recipe item 0 failed")
        return {"project_id": "project-good", "job_id": "job-good"}

    monkeypatch.setattr(recipes, "run_recipe", fake_run_recipe)
    record = start_batch("Test Recipe", [{"marker": "bad"}, {"marker": "good"}], work_dir=work_dir)
    final = _wait_batch(record["batch_id"], _completed, work_dir)
    assert final["items"][0]["status"] == "failed"
    assert final["items"][0]["error"] == "recipe item 0 failed"
    assert final["items"][0]["retryable"] is True
    assert final["items"][1]["status"] == "done"
    assert final["status"] == "completed"


def test_batch_item_jobs_use_gpu_lease_one_at_a_time(work_dir, monkeypatch, gpu_backend):
    monkeypatch.setattr(
        recipes, "run_recipe",
        lambda name, inputs, work_dir=None: {"project_id": "p", "job_id": "j"},
    )
    record = start_batch("Test Recipe", [{"i": 0}, {"i": 1}, {"i": 2}], work_dir=work_dir)
    _wait_batch(record["batch_id"], _completed, work_dir)
    assert gpu_backend.max_active == 1
    assert gpu_backend.acquires == 3
    assert gpu_backend.releases == 3


def test_retry_failed_item_individually(work_dir, monkeypatch, gpu_backend):
    attempts = {"bad": 0, "good": 0}

    def fake_run_recipe(name, inputs, work_dir=None):
        marker = inputs.get("marker")
        attempts[marker] += 1
        if marker == "bad" and attempts[marker] == 1:
            raise RuntimeError("transient failure")
        return {"project_id": "project-" + marker, "job_id": "job-" + marker}

    monkeypatch.setattr(recipes, "run_recipe", fake_run_recipe)
    record = start_batch("Test Recipe", [{"marker": "bad"}, {"marker": "good"}], work_dir=work_dir)
    _wait_batch(record["batch_id"], _completed, work_dir)
    assert get_batch(record["batch_id"], work_dir=work_dir)["items"][0]["status"] == "failed"

    retried = retry_batch_item(record["batch_id"], 0, work_dir=work_dir)
    assert retried["items"][0]["status"] == "pending"
    final = _wait_batch(record["batch_id"], _completed, work_dir)
    assert final["items"][0]["status"] == "done"
    assert final["items"][1]["status"] == "done"
    assert attempts == {"bad": 2, "good": 1}


def test_cancel_batch_cancels_pending_children(work_dir, monkeypatch, gpu_backend):
    def blocking_run_recipe(name, inputs, work_dir=None):
        while True:
            jobs.checkpoint()
            time.sleep(0.005)

    monkeypatch.setattr(recipes, "run_recipe", blocking_run_recipe)
    record = start_batch("Test Recipe", [{"i": 0}, {"i": 1}, {"i": 2}], work_dir=work_dir)
    first_child = record["items"][0]["child_job_id"]
    deadline = time.monotonic() + 5
    while True:
        job = jobs.get_job(first_child)
        current = get_batch(record["batch_id"], work_dir=work_dir)
        if job and job.status in ("running", "waiting_gpu") and current["items"][0]["status"] == "running":
            break
        if time.monotonic() > deadline:
            raise AssertionError("first item did not start running")
        time.sleep(0.01)

    cancelled = cancel_batch(record["batch_id"], work_dir=work_dir)
    assert cancelled["status"] == "cancelled"
    deadline = time.monotonic() + 5
    while True:
        current = get_batch(record["batch_id"], work_dir=work_dir)
        pending_jobs = [jobs.get_job(item["child_job_id"]) for item in current["items"][1:]]
        if current["status"] == "cancelled" and all(
            item["status"] == "cancelled" for item in current["items"][1:]
        ) and all(job is not None and job.status == "cancelled" for job in pending_jobs):
            break
        if time.monotonic() > deadline:
            raise AssertionError("pending items/jobs not cancelled; batch={} jobs={}".format(current, pending_jobs))
        time.sleep(0.01)


def test_batch_completion_webhook(work_dir, monkeypatch, gpu_backend):
    monkeypatch.setattr(recipes, "run_recipe",
                        lambda name, inputs, work_dir=None: {"project_id": "p1", "job_id": "j1"})
    monkeypatch.setattr(webhooks, "validate_callback_url", lambda url: url)
    delivered = []
    monkeypatch.setattr(webhooks, "deliver", lambda url, payload: delivered.append((url, payload)) or True)
    record = start_batch(
        "Test Recipe", [{"marker": "one"}], work_dir=work_dir,
        callback_url="https://hooks.example.com/batch",
    )
    _wait_batch(record["batch_id"], _completed, work_dir)
    assert len(delivered) == 1
    url, payload = delivered[0]
    assert url == "https://hooks.example.com/batch"
    assert payload["batch_id"] == record["batch_id"]
    assert payload["status"] == "completed"
    assert payload["delivery_id"] == record["batch_id"] + ":completed"


def test_batch_tools_registered_and_dry_run(tmp_path):
    from cutdesk_mcp.tools import _build_registry

    tools = _build_registry()
    for name in ("run_recipe_batch", "get_batch", "retry_batch_item", "cancel_batch"):
        assert name in tools
        schema, handler = tools[name]
        assert isinstance(schema.get("description"), str) and schema["description"]
        assert schema.get("type") == "object"
        assert isinstance(schema.get("properties"), dict) and schema["properties"]
        assert callable(handler)

    handler = tools["run_recipe_batch"][1]
    dry = handler({"name": "R", "inputs": [{}, {}], "dry_run": True})
    assert dry["result"]["dry_run"] is True
    assert dry["result"]["items"] == 2
    assert "dry run" in dry["note"]
    assert not (tmp_path / "batches").exists()

    retry_handler = tools["retry_batch_item"][1]
    dry_retry = retry_handler({"batch_id": "batch-x", "index": 0, "dry_run": True})
    assert dry_retry["result"]["dry_run"] is True
    cancel_handler = tools["cancel_batch"][1]
    dry_cancel = cancel_handler({"batch_id": "batch-x", "dry_run": True})
    assert dry_cancel["result"]["dry_run"] is True

    get_handler = tools["get_batch"][1]
    with pytest.raises(ValueError):
        get_handler({"batch_id": "batch-unknown"})


def test_start_batch_rejects_empty_inputs(work_dir):
    with pytest.raises(ValueError, match="non-empty list of input dicts"):
        start_batch("Test Recipe", [], work_dir=work_dir)
