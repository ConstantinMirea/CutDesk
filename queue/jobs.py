"""A small, in-process, single-worker queue for asynchronous CutDesk jobs."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable
from uuid import uuid4

from engine import config, gpu_lock

try:
    from queue import webhooks
except Exception:  # loaded by file path as queue.jobs without the package
    import importlib.util as _importlib_util
    _spec = _importlib_util.spec_from_file_location("queue.webhooks", Path(__file__).resolve().with_name("webhooks.py"))
    webhooks = _importlib_util.module_from_spec(_spec)  # type: ignore[arg-type]
    import sys as _sys
    _sys.modules["queue.webhooks"] = webhooks
    _spec.loader.exec_module(webhooks)  # type: ignore[union-attr]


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
    _fn: Callable[..., Any] | None = field(default=None, repr=False, compare=False)
    _args: tuple[Any, ...] = field(default_factory=tuple, repr=False, compare=False)
    _kwargs: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    _cancel_requested: bool = field(default=False, repr=False, compare=False)
    needs_gpu: bool = field(default=False, repr=False, compare=False)
    kind: str | None = None
    callback_url: str | None = None
    error: str | None = None
    retryable: bool = False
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
_kinds: dict[str, Callable] = {}


def register_kind(kind: str, fn: Callable) -> None:
    _kinds[kind] = fn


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
            needs_gpu=job.needs_gpu,
            kind=job.kind,
            callback_url=job.callback_url,
            error=job.error,
            retryable=job.retryable,
        )


def _jobs_dir() -> Path:
    return config.work_dir() / "jobs"


def _serialisable(value):
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return None
    return value


def _persist(job: Job) -> None:
    try:
        with job._lock:
            record = {
                "job_id": job.job_id,
                "status": job.status,
                "progress": job.progress,
                "eta_seconds": job.eta_seconds,
                "logs": list(job.logs),
                "output": deepcopy(job.output),
                "needs_gpu": job.needs_gpu,
                "kind": job.kind,
                "args": _serialisable(list(job._args)),
                "kwargs": _serialisable(dict(job._kwargs)),
                "callback_url": job.callback_url,
                "error": job.error,
                "retryable": job.retryable,
                "updated_at": time.time(),
            }
        directory = _jobs_dir()
        directory.mkdir(parents=True, exist_ok=True)
        tmp_path = directory / (job.job_id + ".json.tmp")
        final_path = directory / (job.job_id + ".json")
        tmp_path.write_text(json.dumps(record), encoding="utf-8")
        os.replace(tmp_path, final_path)
    except (OSError, config.ConfigError) as error:
        try:
            job.log("persist failed: " + str(error))
        except Exception:
            pass


def _notify_terminal(job: Job) -> None:
    if not job.callback_url:
        return
    try:
        def _deliver(target: Job = job) -> None:
            try:
                webhooks.deliver(target.callback_url, webhooks.build_payload(target), log=target.log)
            except Exception as error:
                target.log("webhook error: " + str(error))
        threading.Thread(target=_deliver, daemon=True).start()
    except Exception as error:
        try:
            job.log("webhook error: " + str(error))
        except Exception:
            pass


def _after_status_change(job: Job, *, terminal: bool = False) -> None:
    _persist(job)
    if terminal:
        _notify_terminal(job)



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
                cancelled_before_start = True
            else:
                cancelled_before_start = False
                job.status = "waiting_gpu" if job.needs_gpu else "running"
                job._started_at = time.monotonic()
                job.log(job.status)
        if cancelled_before_start:
            _after_status_change(job, terminal=True)
            continue
        _after_status_change(job)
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
            _after_status_change(job, terminal=True)
        except gpu_lock.LeaseCancelled:
            with job._lock:
                job.status = "cancelled"
                job.log("cancelled while waiting for GPU")
            _after_status_change(job, terminal=True)
        except JobCancelled as error:
            with job._lock:
                job.status = "cancelled"
                job.log(str(error))
            _after_status_change(job, terminal=True)
        except Exception as error:  # jobs must retain failures for retry/inspection
            with job._lock:
                job.status = "failed"
                job.log(str(error))
            _after_status_change(job, terminal=True)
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


def submit(fn: Callable[..., Any], *args: Any, needs_gpu: bool = False, kind: str | None = None, callback_url: str | None = None, **kwargs: Any) -> str:
    """Queue ``fn`` and return its id without waiting for it to run."""
    if callback_url is not None:
        webhooks.validate_callback_url(callback_url)
    job = Job(job_id=uuid4().hex, _fn=fn, _args=args, _kwargs=dict(kwargs), needs_gpu=needs_gpu, kind=kind, callback_url=callback_url)
    with _condition:
        _jobs[job.job_id] = job
        _pending.append(job.job_id)
        _condition.notify()
    _persist(job)
    _ensure_worker()
    return job.job_id


def recover() -> None:
    try:
        directory = _jobs_dir()
    except Exception:
        return
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(record, dict) or not record.get("job_id"):
            continue
        status = record.get("status")
        if status in {"running", "waiting_gpu"}:
            with _condition:
                existing = _jobs.get(record["job_id"])
                if existing is None:
                    existing = Job(
                        job_id=record["job_id"],
                        status="failed",
                        progress=record.get("progress", 0.0) or 0.0,
                        eta_seconds=record.get("eta_seconds"),
                        logs=list(record.get("logs", [])) if isinstance(record.get("logs"), list) else [],
                        output=record.get("output", {}) if isinstance(record.get("output"), dict) else {},
                        _args=tuple(record.get("args") or []) if isinstance(record.get("args"), list) else (),
                        _kwargs=record.get("kwargs", {}) if isinstance(record.get("kwargs"), dict) else {},
                        needs_gpu=bool(record.get("needs_gpu", False)),
                        kind=record.get("kind"),
                        callback_url=record.get("callback_url"),
                        error="interrupted by restart",
                        retryable=True,
                    )
                    _jobs[existing.job_id] = existing
                else:
                    with existing._lock:
                        existing.status = "failed"
                        existing.error = "interrupted by restart"
                        existing.retryable = True
                        if "interrupted by restart" not in existing.logs:
                            existing.log("interrupted by restart")
            _persist(existing)
        elif status == "queued":
            kind = record.get("kind")
            args = record.get("args")
            kwargs = record.get("kwargs")
            if kind in _kinds and isinstance(args, list) and isinstance(kwargs, dict):
                with _condition:
                    if record["job_id"] not in _jobs:
                        job = Job(
                            job_id=record["job_id"],
                            status="queued",
                            progress=record.get("progress", 0.0) or 0.0,
                            eta_seconds=record.get("eta_seconds"),
                            logs=list(record.get("logs", [])) if isinstance(record.get("logs"), list) else [],
                            output=record.get("output", {}) if isinstance(record.get("output"), dict) else {},
                            _fn=_kinds[kind],
                            _args=tuple(args),
                            _kwargs=dict(kwargs),
                            needs_gpu=bool(record.get("needs_gpu", False)),
                            kind=kind,
                            callback_url=record.get("callback_url"),
                            error=record.get("error"),
                            retryable=bool(record.get("retryable", False)),
                        )
                        _jobs[job.job_id] = job
                        _pending.append(job.job_id)
                        _condition.notify()
                _ensure_worker()
            elif record["job_id"] not in _jobs:
                with _condition:
                    if record["job_id"] not in _jobs:
                        _jobs[record["job_id"]] = Job(
                            job_id=record["job_id"],
                            status="queued",
                            progress=record.get("progress", 0.0) or 0.0,
                            eta_seconds=record.get("eta_seconds"),
                            logs=list(record.get("logs", [])) if isinstance(record.get("logs"), list) else [],
                            output=record.get("output", {}) if isinstance(record.get("output"), dict) else {},
                            _args=tuple(args) if isinstance(args, list) else (),
                            _kwargs=dict(kwargs) if isinstance(kwargs, dict) else {},
                            needs_gpu=bool(record.get("needs_gpu", False)),
                            kind=kind,
                            callback_url=record.get("callback_url"),
                            error=record.get("error"),
                            retryable=bool(record.get("retryable", False)),
                        )


try:
    recover()
except Exception:
    pass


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
            cancelled_queued = job.status == "queued"
            if cancelled_queued:
                job.status = "cancelled"
                job.log("cancelled")
        if cancelled_queued:
            _after_status_change(job, terminal=True)
        return True


def retry_job(job_id: str) -> bool:
    with _condition:
        job = _jobs.get(job_id)
        if job is None or job.status != "failed":
            return False
        with job._lock:
            if job._fn is None:
                fn = _kinds.get(job.kind) if job.kind is not None else None
                if fn is None:
                    return False
                job._fn = fn
            job.status = "queued"
            job.progress = 0.0
            job.eta_seconds = None
            job.output = {}
            job._cancel_requested = False
            job._started_at = None
            job.log("retry queued")
        _persist(job)
        _pending.append(job_id)
        _condition.notify()
    _ensure_worker()
    return True


def list_jobs() -> list[Job]:
    with _condition:
        jobs = list(_jobs.values())
    return [_snapshot(job) for job in jobs]
