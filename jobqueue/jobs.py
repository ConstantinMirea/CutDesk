"""A small, in-process, single-worker queue for asynchronous CutDesk jobs."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable
from uuid import uuid4

from engine import gpu_lock


class JobCancelled(Exception):
    """Raised inside a worker when its job was cancelled."""


@dataclass
class Job:
    job_id: str
    status: str = "queued"
    progress: float = 0.0
    eta_seconds: float | None = None
    logs: list[str] = field(default_factory=list)
    output: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    _fn: Callable[..., Any] | None = field(default=None, repr=False, compare=False)
    _args: tuple[Any, ...] = field(default_factory=tuple, repr=False, compare=False)
    _kwargs: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    _cancel_requested: bool = field(default=False, repr=False, compare=False)
    needs_gpu: bool = field(default=False, repr=False, compare=False)
    _started_at: float | None = field(default=None, repr=False, compare=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def log(self, message: object) -> None:
        with self._lock:
            self.logs.append(str(message))

    def set_progress(self, progress: float, eta_seconds: float | None = None) -> None:
        with self._lock:
            self.progress = max(0.0, min(100.0, float(progress)))
            if eta_seconds is not None:
                self.eta_seconds = max(0.0, float(eta_seconds))
            elif self.progress and self._started_at is not None:
                elapsed = time.monotonic() - self._started_at
                self.eta_seconds = max(0.0, elapsed * (100.0 - self.progress) / self.progress)

    def checkpoint(self) -> None:
        with self._lock:
            if self._cancel_requested:
                raise JobCancelled("job cancelled")


_jobs: dict[str, Job] = {}
_pending: deque[str] = deque()
_condition = threading.Condition()
_worker: threading.Thread | None = None
_local = threading.local()
_gpu_backend = None


def set_gpu_backend(backend) -> None:
    """Override the GPU lock backend used by needs_gpu jobs (None restores default)."""
    global _gpu_backend
    _gpu_backend = backend


def _backend():
    """Return the configured GPU backend, else the default one."""
    if _gpu_backend is not None:
        return _gpu_backend
    return gpu_lock.default_backend()


def _snapshot(job: Job) -> Job:
    with job._lock:
        return Job(
            job_id=job.job_id,
            status=job.status,
            progress=job.progress,
            eta_seconds=job.eta_seconds,
            logs=deepcopy(job.logs),
            output=deepcopy(job.output),
            error=job.error,
            needs_gpu=job.needs_gpu,
        )


def current_job() -> Job:
    """Return the job executing on this worker thread."""
    job = getattr(_local, "job", None)
    if job is None:
        raise RuntimeError("No CutDesk job is executing on this thread")
    return job


def checkpoint() -> None:
    current_job().checkpoint()


def log(message: object) -> None:
    current_job().log(message)


def set_progress(progress: float, eta_seconds: float | None = None) -> None:
    current_job().set_progress(progress, eta_seconds)


def _worker_loop() -> None:
    while True:
        with _condition:
            while not _pending:
                _condition.wait()
            job = _jobs[_pending.popleft()]
        with job._lock:
            if job._cancel_requested:
                job.status = "cancelled"
                job.log("cancelled")
                continue
            job.status = "waiting_gpu" if job.needs_gpu else "running"
            job._started_at = time.monotonic()
            job.log(job.status)
        _local.job = job
        lease = None
        try:
            if job.needs_gpu:
                lease = gpu_lock.GpuLease(
                    _backend(),
                    cancel_check=lambda: job._cancel_requested,
                    log=lambda message, target=job: target.log(message),
                )
                lease.acquire()
            assert job._fn is not None
            result = job._fn(*job._args, **job._kwargs)
            with job._lock:
                if job._cancel_requested:
                    job.status = "cancelled"
                    job.log("cancelled")
                else:
                    if isinstance(result, dict):
                        job.output.update(result)
                    job.progress = 100.0
                    job.eta_seconds = 0.0
                    job.status = "done"
                    job.log("done")
        except gpu_lock.LeaseCancelled:
            with job._lock:
                job.status = "cancelled"
                job.log("cancelled while waiting for GPU")
        except JobCancelled as error:
            with job._lock:
                job.status = "cancelled"
                job.log(str(error))
        except Exception as error:  # jobs must retain failures for retry/inspection
            with job._lock:
                job.status = "failed"
                job.error = str(error)
                job.log(str(error))
        finally:
            if lease is not None:
                lease.release()
            _local.job = None


def _ensure_worker() -> None:
    global _worker
    with _condition:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_worker_loop, name="cutdesk-job-worker", daemon=True)
            _worker.start()


def submit(fn: Callable[..., Any], *args: Any, needs_gpu: bool = False, **kwargs: Any) -> str:
    """Queue ``fn`` and return its id without waiting for it to run."""
    job = Job(job_id=uuid4().hex, _fn=fn, _args=args, _kwargs=dict(kwargs), needs_gpu=needs_gpu)
    with _condition:
        _jobs[job.job_id] = job
        _pending.append(job.job_id)
        _condition.notify()
    _ensure_worker()
    return job.job_id


def get_job(job_id: str) -> Job | None:
    with _condition:
        job = _jobs.get(job_id)
    return None if job is None else _snapshot(job)


def cancel_job(job_id: str) -> bool:
    with _condition:
        job = _jobs.get(job_id)
        if job is None or job.status in {"done", "failed", "cancelled"}:
            return False
        with job._lock:
            job._cancel_requested = True
            if job.status == "queued":
                job.status = "cancelled"
                job.log("cancelled")
        return True


def retry_job(job_id: str) -> bool:
    with _condition:
        job = _jobs.get(job_id)
        if job is None or job.status != "failed":
            return False
        with job._lock:
            job.status = "queued"
            job.progress = 0.0
            job.eta_seconds = None
            job.output = {}
            job.error = None
            job._cancel_requested = False
            job._started_at = None
            job.log("retry queued")
        _pending.append(job_id)
        _condition.notify()
    _ensure_worker()
    return True


def list_jobs() -> list[Job]:
    with _condition:
        jobs = list(_jobs.values())
    return [_snapshot(job) for job in jobs]
