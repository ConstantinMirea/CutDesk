"""Tests for the CutDesk in-process render job queue."""

import errno
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jobqueue import jobs


def _wait(job_id, status, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = jobs.get_job(job_id)
        if job and job.status == status:
            return job
        time.sleep(0.01)
    raise AssertionError(f"{job_id} did not become {status}")


def test_cpu_job_needs_gpu_false_skips_gpu_lease():
    calls = []

    class RaisingBackend:
        def acquire(self, timeout=None, cancel_check=None, log=None):
            calls.append("acquire")
            raise RuntimeError("must not be called")

        def release(self):
            pass

        def is_unavailable(self):
            return False

    backend = RaisingBackend()
    jobs.set_gpu_backend(backend)
    try:
        job_id = jobs.submit(lambda: {"ok": True}, needs_gpu=False)
        job = _wait(job_id, "done")
        assert job.status == "done"
        assert calls == []
    finally:
        jobs.set_gpu_backend(None)


def test_submit_is_async_and_records_progress_eta_and_logs():
    def slow_task():
        jobs.log("started")
        for progress in (25, 50, 75):
            jobs.set_progress(progress)
            time.sleep(0.03)
            jobs.checkpoint()
        jobs.log("finished")

    started = time.monotonic()
    job_id = jobs.submit(slow_task)
    assert time.monotonic() - started < 0.02
    _wait(job_id, "running")
    time.sleep(0.04)
    moving = jobs.get_job(job_id)
    assert moving.progress > 0
    assert moving.eta_seconds is not None
    completed = _wait(job_id, "done")
    assert "started" in completed.logs and "finished" in completed.logs
    assert any(job.job_id == job_id for job in jobs.list_jobs())


def test_cancel_uses_checkpoints_and_retry_requeues_failure():
    def cancellable():
        while True:
            jobs.checkpoint()
            time.sleep(0.005)

    cancelled_id = jobs.submit(cancellable)
    _wait(cancelled_id, "running")
    assert jobs.cancel_job(cancelled_id)
    assert _wait(cancelled_id, "cancelled").status == "cancelled"

    attempts = []

    def fails_once():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("first attempt")

    failed_id = jobs.submit(fails_once)
    _wait(failed_id, "failed")
    assert jobs.retry_job(failed_id)
    assert _wait(failed_id, "done").status == "done"
    assert len(attempts) == 2


def test_failed_job_records_error_field_and_retry_clears_it():
    reason = "output guard: clip runs past media end"
    attempts = []

    def guard_failure():
        # First attempt trips the output guard; the retry succeeds.
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError(reason)

    failed_id = jobs.submit(guard_failure)
    failed = _wait(failed_id, "failed")
    assert failed.status == "failed"
    assert failed.error == reason
    assert reason in failed.logs

    # retry_job clears the stored error and the second run succeeds.
    assert jobs.retry_job(failed_id)
    retried = jobs.get_job(failed_id)
    assert retried is not None
    assert retried.error is None
    done = _wait(failed_id, "done")
    assert done.status == "done"
    assert done.error is None
    assert len(attempts) == 2


def test_persist_retries_errno_32_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_jobs_dir", lambda: tmp_path / "jobs")
    real_replace = os.replace
    calls = []

    def flaky_replace(src, dst):
        calls.append((src, dst))
        if len(calls) <= 2:
            raise OSError(32, "The process cannot access the file because it is being used by another process")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    jobs._persist(jobs.Job(job_id="retry32"))
    assert len(calls) == 3
    assert (tmp_path / "jobs" / "retry32.json").exists()


def test_persist_does_not_retry_other_oserrors(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "_jobs_dir", lambda: tmp_path / "jobs")
    calls = []

    def failing_replace(src, dst):
        calls.append((src, dst))
        raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(os, "replace", failing_replace)
    job = jobs.Job(job_id="no-retry")
    jobs._persist(job)
    assert len(calls) == 1
    assert not (tmp_path / "jobs" / "no-retry.json").exists()
    assert any("persist failed:" in log for log in job.logs)

