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

from engine import config as engine_config
from engine import gpu_lock
from jobqueue import webhooks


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
    kind: str | None = None
    callback_url: str | None = None
    retryable: bool = False
    output_path: str | None = None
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
_kinds: dict[str, Callable] = {}


def register_kind(kind: str, fn: Callable) -> None:
    _kinds[kind] = fn


def _jobs_dir() -> Path:
    return engine_config.work_dir() / "jobs"


def _persist(job: Job) -> None:
    try:
        try:
            json.dumps(list(job._args))
            args_value = list(job._args)
        except Exception:
            args_value = None
        try:
            json.dumps(dict(job._kwargs))
            kwargs_value = dict(job._kwargs)
        except Exception:
            kwargs_value = None
        record = {
            "job_id": job.job_id,
            "status": job.status,
            "progress": job.progress,
            "eta_seconds": job.eta_seconds,
            "logs": list(job.logs),
            "output": job.output,
            "needs_gpu": job.needs_gpu,
            "kind": job.kind,
            "args": args_value,
            "kwargs": kwargs_value,
            "callback_url": job.callback_url,
            "error": job.error,
            "retryable": job.retryable,
            "updated_at": time.time(),
        }
        directory = _jobs_dir()
        directory.mkdir(parents=True, exist_ok=True)
        tmp_path = directory / f"{job.job_id}.json.tmp"
        tmp_path.write_text(json.dumps(record), encoding="utf-8")
        destination = directory / f"{job.job_id}.json"
        for attempt in range(5):
            try:
                os.replace(tmp_path, destination)
                break
            except OSError as err:
                if getattr(err, "errno", None) != 32 or attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except (OSError, engine_config.ConfigError) as err:
        try:
            job.log(f"persist failed: {err}")
        except Exception:
            pass


def _notify_webhook(job: Job) -> None:
    if not job.callback_url:
        return
    try:
        payload = webhooks.build_payload(job)
        url = job.callback_url
        log_fn = job.log
        thread = threading.Thread(target=lambda: webhooks.deliver(url, payload, log=log_fn), daemon=True)
        thread.start()
    except Exception as err:
        try:
            job.log(f"webhook failed: {err}")
        except Exception:
            pass


def set_gpu_backend(backend) -> None:
    """Override the GPU lock backend used by needs_gpu jobs (None restores default)."""
    global _gpu_backend
    _gpu_backend = backend


def _output_path_for(status: str, output: Any) -> str | None:
    if status == "done" and isinstance(output, dict) and "output_path" in output:
        return output["output_path"]
    return None


def _is_valid_job_id(job_id: Any) -> bool:
    if not isinstance(job_id, str) or not job_id:
        return False
    if "/" in job_id or "\\" in job_id or ".." in job_id:
        return False
    try:
        if Path(job_id).is_absolute() or os.path.isabs(job_id):
            return False
    except Exception:
        return False
    return True


def _job_from_record(record: dict[str, Any], job_id: str) -> Job:
    status = record.get("status")
    if status in {"queued", "running", "waiting_gpu"}:
        status = "interrupted"
    output = deepcopy(record.get("output")) if isinstance(record.get("output"), dict) else {}
    return Job(
        job_id=job_id,
        status=status,
        progress=record.get("progress", 0.0) or 0.0,
        eta_seconds=record.get("eta_seconds"),
        logs=list(record.get("logs") or []),
        output=output,
        error=record.get("error"),
        kind=record.get("kind"),
        callback_url=record.get("callback_url"),
        retryable=bool(record.get("retryable", False)),
        output_path=_output_path_for(record.get("status"), record.get("output")),
        needs_gpu=bool(record.get("needs_gpu", False)),
    )


def _load_job_from_file(job_id: str) -> Job | None:
    if not _is_valid_job_id(job_id):
        return None
    try:
        directory = _jobs_dir()
        path = directory / (job_id + ".json")
        # Defence in depth: never open outside _jobs_dir().
        if path.parent != directory and path.resolve().parent != directory.resolve():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(record, dict) or record.get("job_id") != job_id:
        return None
    return _job_from_record(record, job_id)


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
            kind=job.kind,
            callback_url=job.callback_url,
            retryable=job.retryable,
            output_path=_output_path_for(job.status, job.output),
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
                _persist(job)
                _notify_webhook(job)
                continue
            job.status = "waiting_gpu" if job.needs_gpu else "running"
            job._started_at = time.monotonic()
            job.log(job.status)
            _persist(job)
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
            try:
                result = job._fn(*job._args, **job._kwargs)
            finally:
                if lease is not None:
                    lease.release()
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
                _persist(job)
                _notify_webhook(job)
        except gpu_lock.LeaseCancelled:
            with job._lock:
                job.status = "cancelled"
                job.log("cancelled while waiting for GPU")
                _persist(job)
                _notify_webhook(job)
        except JobCancelled as error:
            with job._lock:
                job.status = "cancelled"
                job.log(str(error))
                _persist(job)
                _notify_webhook(job)
        except Exception as error:  # jobs must retain failures for retry/inspection
            with job._lock:
                job.status = "failed"
                job.error = str(error)
                job.log(str(error))
                _persist(job)
                _notify_webhook(job)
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
    if callback_url:
        webhooks.validate_callback_url(callback_url)
    job = Job(job_id=uuid4().hex, _fn=fn, _args=args, _kwargs=dict(kwargs), needs_gpu=needs_gpu, kind=kind, callback_url=callback_url)
    with _condition:
        _jobs[job.job_id] = job
        _pending.append(job.job_id)
        _condition.notify()
    _persist(job)
    _ensure_worker()
    return job.job_id


def get_job(job_id: str) -> Job | None:
    with _condition:
        job = _jobs.get(job_id)
    if job is not None:
        return _snapshot(job)
    return _load_job_from_file(job_id)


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
                _persist(job)
                _notify_webhook(job)
        return True


def retry_job(job_id: str) -> bool:
    with _condition:
        job = _jobs.get(job_id)
        if job is None or job.status != "failed":
            return False
        if job._fn is None:
            fn = _kinds.get(job.kind) if job.kind else None
            if fn is None:
                return False
            restored_args: tuple[Any, ...] = job._args
            restored_kwargs: dict[str, Any] = dict(job._kwargs)
            try:
                record = json.loads((_jobs_dir() / f"{job_id}.json").read_text(encoding="utf-8"))
                if isinstance(record, dict):
                    if isinstance(record.get("args"), list):
                        restored_args = tuple(record["args"])
                    if isinstance(record.get("kwargs"), dict):
                        restored_kwargs = dict(record["kwargs"])
            except Exception:
                pass
            with job._lock:
                job._fn = fn
                job._args = restored_args
                job._kwargs = restored_kwargs
        with job._lock:
            job.status = "queued"
            job.progress = 0.0
            job.eta_seconds = None
            job.output = {}
            job.error = None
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
        seen = {job.job_id for job in jobs}
    result = [_snapshot(job) for job in jobs]
    try:
        directory = _jobs_dir()
        if directory.is_dir():
            for path in sorted(directory.glob("*.json")):
                if path.stem in seen:
                    continue
                loaded = _load_job_from_file(path.stem)
                if loaded is not None:
                    seen.add(loaded.job_id)
                    result.append(loaded)
    except Exception:
        pass
    return result


def recover() -> None:
    try:
        directory = _jobs_dir()
        if not directory.is_dir():
            return
        paths = sorted(directory.glob("*.json"))
    except Exception:
        return
    requeued = False
    for path in paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(record, dict):
            continue
        job_id = record.get("job_id")
        if not _is_valid_job_id(job_id) or job_id != path.stem:
            continue
        status = record.get("status")
        try:
            if status == "queued" and record.get("kind") in _kinds:
                kind = record.get("kind")
                loaded = Job(
                    job_id=job_id,
                    status="queued",
                    kind=kind,
                    callback_url=record.get("callback_url"),
                    needs_gpu=bool(record.get("needs_gpu", False)),
                    _fn=_kinds[kind],
                    _args=tuple(record.get("args") or []) if isinstance(record.get("args"), list) else tuple(),
                    _kwargs=dict(record["kwargs"]) if isinstance(record.get("kwargs"), dict) else {},
                    output=deepcopy(record.get("output")) if isinstance(record.get("output"), dict) else {},
                )
                with _condition:
                    if job_id not in _jobs:
                        _jobs[job_id] = loaded
                        _pending.append(job_id)
                        _condition.notify()
                        requeued = True
            elif status in {"running", "waiting_gpu"} or (status == "queued" and record.get("kind") not in _kinds):
                loaded = Job(
                    job_id=job_id,
                    status="failed",
                    error="interrupted by restart",
                    retryable=True,
                    kind=record.get("kind"),
                    needs_gpu=bool(record.get("needs_gpu", False)),
                    callback_url=record.get("callback_url"),
                    _args=tuple(record.get("args") or []) if isinstance(record.get("args"), list) else tuple(),
                    _kwargs=dict(record["kwargs"]) if isinstance(record.get("kwargs"), dict) else {},
                )
                loaded.log("interrupted by restart")
                with _condition:
                    _jobs[job_id] = loaded
                _persist(loaded)
            elif status in {"done", "failed", "cancelled"}:
                loaded = _job_from_record(record, job_id)
                loaded._args = tuple(record.get("args") or []) if isinstance(record.get("args"), list) else tuple()
                loaded._kwargs = dict(record["kwargs"]) if isinstance(record.get("kwargs"), dict) else {}
                with _condition:
                    if job_id not in _jobs:
                        _jobs[job_id] = loaded
        except Exception:
            continue
    if requeued:
        _ensure_worker()


try:
    recover()
except Exception:
    pass
