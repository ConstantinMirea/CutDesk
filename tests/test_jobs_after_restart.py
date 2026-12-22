"""A1978: get_job/list_jobs read jobs from disk after restart."""

from __future__ import annotations

import importlib.util
import itertools
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import config as engine_config

_counter = itertools.count(1)


def _load_jobs(monkeypatch, tmp_path):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    engine_config.reload()
    name = f"jobqueue_jobs_after_restart_{next(_counter)}"
    spec = importlib.util.spec_from_file_location(name, ROOT / "jobqueue" / "jobs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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


def _write_record(tmp_path, record):
    directory = tmp_path / "jobs"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{record['job_id']}.json").write_text(json.dumps(record), encoding="utf-8")


def _write_raw(tmp_path, filename, record):
    directory = tmp_path / "jobs"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(json.dumps(record), encoding="utf-8")


def test_get_job_done_record_has_top_level_output_path(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    _write_record(tmp_path, _record("done1", status="done", progress=100.0, output={"output_path": "C:/out.mp4", "other": 1}))
    job = jobs.get_job("done1")
    assert job is not None
    assert job.status == "done"
    assert job.output_path == "C:/out.mp4"
    assert job.output == {"output_path": "C:/out.mp4", "other": 1}


def test_list_jobs_includes_done_failed_cancelled(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    _write_record(tmp_path, _record("d1", status="done", progress=100.0, output={"output_path": "C:/out.mp4"}))
    _write_record(tmp_path, _record("f1", status="failed", error="boom"))
    _write_record(tmp_path, _record("c1", status="cancelled"))
    assert jobs._jobs == {}
    listed = {job.job_id: job for job in jobs.list_jobs()}
    assert listed["d1"].status == "done"
    assert listed["d1"].output_path == "C:/out.mp4"
    assert listed["f1"].status == "failed"
    assert listed["c1"].status == "cancelled"


def test_queued_and_running_records_are_interrupted(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    _write_record(tmp_path, _record("q1", status="queued"))
    _write_record(tmp_path, _record("r1", status="running"))
    _write_record(tmp_path, _record("w1", status="waiting_gpu"))
    assert jobs.get_job("q1").status == "interrupted"
    assert jobs.get_job("r1").status == "interrupted"
    assert jobs.get_job("w1").status == "interrupted"
    assert jobs._jobs == {}


def test_get_job_bad_ids_and_mismatched_record(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    assert jobs.get_job("unknown") is None
    assert jobs.get_job("../x") is None
    assert jobs.get_job("a/b") is None
    assert jobs.get_job("a\\b") is None
    assert jobs.get_job("/abs") is None
    _write_raw(tmp_path, "file1.json", _record("other", status="done"))
    assert jobs.get_job("file1") is None


def test_recover_loads_done_and_marks_running_interrupted(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    _write_record(tmp_path, _record("done2", status="done", progress=100.0, output={"output_path": "C:/out.mp4"}))
    _write_record(tmp_path, _record("run2", status="running"))
    jobs.recover()
    done = jobs.get_job("done2")
    assert done is not None
    assert done.status == "done"
    assert done.output_path == "C:/out.mp4"
    assert done.output == {"output_path": "C:/out.mp4"}
    running = jobs.get_job("run2")
    assert running is not None
    assert running.status == "failed"
    assert running.retryable is True
    assert running.error == "interrupted by restart"
    assert running.retryable is True


def test_recover_requeues_registered_queued_job_runs_to_completion(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)

    def fn():
        return {"output_path": "C:/requeued.mp4"}

    jobs.register_kind("demo", fn)
    _write_record(tmp_path, _record("q2", status="queued", kind="demo"))
    jobs.recover()
    deadline = time.monotonic() + 5.0
    job = None
    while time.monotonic() < deadline:
        job = jobs.get_job("q2")
        if job is not None and job.status != "queued":
            break
        time.sleep(0.01)
    assert job is not None
    assert job.status == "done"
    assert job.output == {"output_path": "C:/requeued.mp4"}
    assert job.output_path == "C:/requeued.mp4"


def test_recover_marks_running_and_waiting_gpu_failed_and_unregistered_queued_stays_queued(monkeypatch, tmp_path):
    jobs = _load_jobs(monkeypatch, tmp_path)
    _write_record(tmp_path, _record("run3", status="running"))
    _write_record(tmp_path, _record("wait3", status="waiting_gpu"))
    _write_record(tmp_path, _record("q3", status="queued", kind="missing-kind"))
    jobs.recover()
    for job_id in ("run3", "wait3"):
        job = jobs.get_job(job_id)
        assert job is not None
        assert job.status == "failed"
        assert job.error == "interrupted by restart"
        assert job.retryable is True
    job = jobs.get_job("q3")
    assert job is not None
    assert job.status == "queued"
