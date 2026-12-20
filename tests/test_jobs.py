"""Tests for the CutDesk in-process render job queue."""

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


def test_cpu_job_needs_gpu_false_skips_gpu_lease():
    """A1822: a needs_gpu=False job never takes a GPU lease: the queue backend
    is not consulted, even when a GPU backend that would fail is installed."""
    calls = []

    class ExplodingBackend:
        def acquire(self, timeout=None, cancel_check=None, log=None):
            calls.append("acquire")
            raise RuntimeError("must not be called")

        def release(self):
            calls.append("release")

        def is_unavailable(self):
            return False

    jobs.set_gpu_backend(ExplodingBackend())
    try:
        job_id = jobs.submit(lambda: {"ok": True}, needs_gpu=False)
        completed = _wait(job_id, "done")
        assert completed.status == "done"
    finally:
        jobs.set_gpu_backend(None)
    assert calls == []
