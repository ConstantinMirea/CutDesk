"""A1730: GPU lock with a lease interface.

Python 3.12 stdlib only (os, socket, time, tomllib, pathlib, typing). The
lock file path, marker dir, host, coder, endpoint and port come only from
the gitignored config.local.toml [gpu] table, never from the tracked
config.toml. Lock file names follow the live JobsBoard protocol:
ollama-<endpoint>-<port>.lock with key=value lines Endpoint, Name, Job,
LaunchHost, PID, PidHost, Heartbeat, plus host-<host>.unavailable and
coder-<coder>.unavailable markers in the marker dir.
"""

from __future__ import annotations

import os
import socket
import time
import tomllib
from pathlib import Path
from typing import Callable, Protocol

from engine import config


class LeaseCancelled(Exception):
    """Raised when a GPU lease wait is cancelled before the lock is held."""


class LeaseBackend(Protocol):
    """Acquire/release interface every GPU lock backend implements."""

    def acquire(
        self,
        timeout: float | None = None,
        cancel_check: Callable[[], bool] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None: ...

    def release(self) -> None: ...

    def is_unavailable(self) -> bool: ...


class NullBackend:
    """Backend for hosts without a GPU lock: acquire returns at once."""

    def acquire(
        self,
        timeout: float | None = None,
        cancel_check: Callable[[], bool] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        if cancel_check is not None and cancel_check():
            raise LeaseCancelled("GPU lease cancelled before acquisition")

    def release(self) -> None:
        return None

    def is_unavailable(self) -> bool:
        return False


class GpuLease:
    """Thin lease wrapper: acquire/release plus context-manager support."""

    def __init__(
        self,
        backend: LeaseBackend,
        cancel_check: Callable[[], bool] | None = None,
        log: Callable[[str], None] | None = None,
        timeout: float | None = None,
    ) -> None:
        self.backend = backend
        self.cancel_check = cancel_check
        self.log = log
        self.timeout = timeout
        self.held = False

    def acquire(self) -> None:
        self.backend.acquire(self.timeout, cancel_check=self.cancel_check, log=self.log)
        self.held = True

    def release(self) -> None:
        if self.held:
            self.backend.release()
            self.held = False

    def __enter__(self) -> "GpuLease":
        self.acquire()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.release()
        return False


class JobsBoardFileLockBackend:
    """Live JobsBoard file lock: ollama-<endpoint>-<port>.lock mutex."""

    def __init__(
        self,
        lock_dir: Path,
        marker_dir: Path,
        host: str,
        coder: str,
        endpoint: str,
        port: int,
        job_id: str = "",
        launch_host: str = "",
        timeout_seconds: float = 3600.0,
        poll_seconds: float = 0.25,
        max_poll_seconds: float = 5.0,
        log_every_seconds: float = 60.0,
        hostname: str | None = None,
    ) -> None:
        self.lock_dir = Path(lock_dir)
        self.marker_dir = Path(marker_dir)
        self.host = host
        self.coder = coder
        self.endpoint = endpoint
        self.port = port
        self.job_id = job_id
        self.launch_host = launch_host
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds
        self.max_poll_seconds = max_poll_seconds
        self.log_every_seconds = log_every_seconds
        self.hostname = hostname if hostname is not None else socket.gethostname()

    @property
    def lock_path(self) -> Path:
        return self.lock_dir / f"ollama-{self.endpoint}-{self.port}.lock"

    def is_unavailable(self) -> bool:
        host_marker = self.marker_dir / f"host-{self.host}.unavailable"
        coder_marker = self.marker_dir / f"coder-{self.coder}.unavailable"
        return host_marker.exists() or coder_marker.exists()

    def holder_info(self) -> dict[str, str]:
        try:
            return _parse_lock_fields(self.lock_path.read_text(encoding="utf-8"))
        except OSError:
            return {}

    def acquire(
        self,
        timeout: float | None = None,
        cancel_check: Callable[[], bool] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        limit = self.timeout_seconds if timeout is None else timeout
        started = time.monotonic()
        poll = float(self.poll_seconds)
        max_poll = float(self.max_poll_seconds)
        unavailable_logged = False
        holder_logged = False
        last_timeout_log = 0.0
        while True:
            if cancel_check is not None and cancel_check():
                raise LeaseCancelled("cancelled while waiting for the GPU lock")
            if self.is_unavailable():
                if not unavailable_logged:
                    unavailable_logged = True
                    if log is not None:
                        log("waiting for GPU: unavailable marker present")
                time.sleep(poll)
                poll = min(poll * 2, max_poll)
                continue
            unavailable_logged = False
            try:
                self._write_lock_file()
                return
            except FileExistsError:
                if self._remove_stale_lock():
                    continue
                holder = self.holder_info()
                if holder and log is not None and not holder_logged:
                    holder_logged = True
                    log(f"waiting for GPU lock {self.lock_path}: held by PID={holder.get('PID', '?')} Job={holder.get('Job', '?')} PidHost={holder.get('PidHost', '?')}")
                elapsed = time.monotonic() - started
                if elapsed >= limit:
                    now = time.monotonic()
                    if last_timeout_log == 0.0 or now - last_timeout_log >= self.log_every_seconds:
                        last_timeout_log = now
                        if log is not None:
                            log(f"still waiting for GPU lock {self.lock_path} after {int(elapsed)}s")
                time.sleep(poll)
                poll = min(poll * 2, max_poll)

    def release(self) -> None:
        try:
            text = self.lock_path.read_text(encoding="utf-8")
        except OSError:
            return
        fields = _parse_lock_fields(text)
        if (
            fields.get("PID") == str(os.getpid())
            and fields.get("Endpoint") == f"{self.endpoint}:{self.port}"
        ):
            try:
                self.lock_path.unlink()
            except OSError:
                pass

    def _write_lock_file(self) -> None:
        heartbeat = time.strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            f"Endpoint={self.endpoint}:{self.port}",
            f"Name={self.host}",
            f"Job={self.job_id}",
            f"LaunchHost={self.launch_host}",
            f"PID={os.getpid()}",
            f"PidHost={self.hostname}",
            f"Heartbeat={heartbeat} Europe/London",
        ]
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")

    def _remove_stale_lock(self) -> bool:
        """Unlink a lock this host wrote when its PID is dead; else False."""
        try:
            text = self.lock_path.read_text(encoding="utf-8")
        except OSError:
            return False
        fields = _parse_lock_fields(text)
        if fields.get("PidHost") != self.hostname:
            return False
        try:
            pid = int(fields.get("PID", ""))
        except ValueError:
            return False
        if _pid_alive(pid):
            return False
        try:
            self.lock_path.unlink()
            return True
        except OSError:
            return False


def _parse_lock_fields(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        fields[key.strip()] = value.strip()
    return fields


class LocalFileLockBackend:
    """Per-user local file lock used when config.local.toml has no [gpu] table.

    One ``cutdesk-gpu.lock`` in the per-user lock dir serialises GPU-encoder
    renders across all CutDesk processes on this computer, using the same
    O_CREAT|O_EXCL acquisition, poll, cancel_check and log behaviour as
    JobsBoardFileLockBackend, with PID/PidHost fields for stale takeover.
    """

    def __init__(
        self,
        lock_dir: Path,
        job_id: str = "",
        launch_host: str = "",
        timeout_seconds: float = 3600.0,
        poll_seconds: float = 0.25,
        max_poll_seconds: float = 5.0,
        log_every_seconds: float = 60.0,
        hostname: str | None = None,
    ) -> None:
        self.lock_dir = Path(lock_dir)
        self.job_id = job_id
        self.launch_host = launch_host
        self.timeout_seconds = timeout_seconds
        self.poll_seconds = poll_seconds
        self.max_poll_seconds = max_poll_seconds
        self.log_every_seconds = log_every_seconds
        self.hostname = hostname if hostname is not None else socket.gethostname()

    @property
    def lock_path(self) -> Path:
        return self.lock_dir / "cutdesk-gpu.lock"

    def is_unavailable(self) -> bool:
        return False

    def holder_info(self) -> dict[str, str]:
        """Fields of the current lock holder, or {} when no lock file exists."""
        try:
            return _parse_lock_fields(self.lock_path.read_text(encoding="utf-8"))
        except OSError:
            return {}

    def acquire(
        self,
        timeout: float | None = None,
        cancel_check: Callable[[], bool] | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        limit = self.timeout_seconds if timeout is None else timeout
        started = time.monotonic()
        poll = float(self.poll_seconds)
        max_poll = float(self.max_poll_seconds)
        last_holder_log = 0.0
        while True:
            if cancel_check is not None and cancel_check():
                raise LeaseCancelled("cancelled while waiting for the GPU lock")
            try:
                self._write_lock_file()
                return
            except FileExistsError:
                if self._remove_stale_lock():
                    continue
                now = time.monotonic()
                if last_holder_log == 0.0 or now - last_holder_log >= self.log_every_seconds:
                    last_holder_log = now
                    holder = self.holder_info()
                    detail = (
                        f"held by PID={holder.get('PID', '?')} Job={holder.get('Job', '?')} "
                        f"PidHost={holder.get('PidHost', '?')}"
                        if holder else "held by another process"
                    )
                    if log is not None:
                        log(f"waiting for GPU lock {self.lock_path}: {detail} "
                            f"({int(now - started)}s)")
                if time.monotonic() - started >= limit:
                    holder = self.holder_info()
                    detail = (
                        f"held by PID={holder.get('PID', '?')} Job={holder.get('Job', '?')} "
                        f"PidHost={holder.get('PidHost', '?')}"
                        if holder else "held by another process"
                    )
                    raise TimeoutError(
                        f"timed out waiting for GPU lock {self.lock_path} after {limit}s: {detail}"
                    )
                time.sleep(min(poll, max(0.0, limit - (time.monotonic() - started))))
                poll = min(poll * 2, max_poll)

    def release(self) -> None:
        try:
            text = self.lock_path.read_text(encoding="utf-8")
        except OSError:
            return
        if _parse_lock_fields(text).get("PID") == str(os.getpid()):
            try:
                self.lock_path.unlink()
            except OSError:
                pass

    def _write_lock_file(self) -> None:
        heartbeat = time.strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            f"Job={self.job_id}",
            f"LaunchHost={self.launch_host}",
            f"PID={os.getpid()}",
            f"PidHost={self.hostname}",
            f"Heartbeat={heartbeat} Europe/London",
        ]
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")

    def _remove_stale_lock(self) -> bool:
        """Unlink a lock this host wrote when its PID is dead; else False."""
        holder = self.holder_info()
        if holder.get("PidHost") != self.hostname:
            return False
        try:
            pid = int(holder.get("PID", ""))
        except ValueError:
            return False
        if _pid_alive(pid):
            return False
        try:
            self.lock_path.unlink()
            return True
        except OSError:
            return False


def _pid_alive(pid: int) -> bool:
    """Non-signalling liveness check: never send a signal to *pid*."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return False
                return exit_code.value == STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    # POSIX: never signal the process. On Linux /proc/<pid> exists exactly
    # while the process lives; where /proc is unavailable (e.g. macOS) there
    # is no non-signalling stdlib probe, so assume a recorded PID may live
    # rather than risk taking over a live holder's lock.
    if Path("/proc").is_dir():
        return Path(f"/proc/{pid}").exists()
    return True


def _local_gpu_settings() -> dict:
    """Return the [gpu] table of the gitignored config.local.toml, else {}."""
    path = config.LOCAL_CONFIG_PATH
    if not path.is_file():
        return {}
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    return dict(data.get("gpu", {}))


def default_backend(job_id: str = "", launch_host: str = "") -> LeaseBackend:
    """Build the GPU lock backend from config; NullBackend when disabled."""
    merged = config.get_config().get("gpu", {})
    settings = config.gpu()
    if merged.get("enabled", settings.get("lock_required", True)) is False:
        return NullBackend()
    local = _local_gpu_settings()
    if not local:
        return LocalFileLockBackend(
            lock_dir=config.default_lock_dir(),
            job_id=job_id,
            launch_host=launch_host,
            timeout_seconds=settings["timeout_seconds"],
        )
    required = ("lock_dir", "host", "coder", "endpoint", "port")
    for key in required:
        if key not in local:
            raise RuntimeError(f"Missing [gpu] {key} in config.local.toml")
    lock_dir = Path(str(local["lock_dir"]))
    marker_dir = Path(str(local.get("marker_dir", local["lock_dir"])))
    return JobsBoardFileLockBackend(
        lock_dir=lock_dir,
        marker_dir=marker_dir,
        host=str(local["host"]),
        coder=str(local["coder"]),
        endpoint=str(local["endpoint"]),
        port=int(local["port"]),
        job_id=job_id,
        launch_host=launch_host,
        timeout_seconds=settings["timeout_seconds"],
        poll_seconds=float(local.get("poll_seconds", 0.25)),
        max_poll_seconds=float(local.get("max_poll_seconds", 5.0)),
        log_every_seconds=float(local.get("log_every_seconds", 60.0)),
    )