"""A1730: tests for the GPU lock lease interface (engine/gpu_lock.py).

Uses tmp_path only; no network, no ffmpeg, no internal host names. Marker
and lock file names are built at runtime from the backend's own host.
"""

import importlib.util
import os
from pathlib import Path
import sys
import threading
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.config as engine_config
from engine import gpu_lock


def _jobs_module():
    module = sys.modules.get("queue.jobs")
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location("queue.jobs", ROOT / "queue" / "jobs.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


jobs = _jobs_module()


def _backend(tmp_path, host="testbox", coder="local", endpoint="127.0.0.1", port=11434, **kw):
    return gpu_lock.JobsBoardFileLockBackend(
        lock_dir=tmp_path / "locks",
        marker_dir=tmp_path / "locks",
        host=host,
        coder=coder,
        endpoint=endpoint,
        port=port,
        job_id="J1",
        launch_host="launcher",
        poll_seconds=0.01,
        max_poll_seconds=0.02,
        hostname="this-host",
        **kw,
    )


def _write_foreign_lock(backend, pid_host="other-host", pid="999999"):
    lock_path = backend.lock_path
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        f"Endpoint=127.0.0.1:11434\nName=otherbox\nJob=JX\nLaunchHost=elsewhere\n"
        f"PID={pid}\nPidHost={pid_host}\nHeartbeat=2026-11-28 10:00:00 Europe/London\n",
        encoding="utf-8",
    )


def _wait(job_id, status, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = jobs.get_job(job_id)
        if job and job.status == status:
            return job
        time.sleep(0.01)
    raise AssertionError(f"{job_id} did not become {status}")


@pytest.fixture(autouse=True)
def _restore():
    yield
    jobs.set_gpu_backend(None)
    engine_config.reload()


def test_lease_acquires_and_releases_lock(tmp_path):
    backend = _backend(tmp_path)
    assert not backend.lock_path.exists()
    backend.acquire()
    assert backend.lock_path.exists()
    text = backend.lock_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert "Endpoint=127.0.0.1:11434" in lines
    assert f"PID={os.getpid()}" in lines
    assert "PidHost=this-host" in lines
    backend.release()
    assert not backend.lock_path.exists()


def test_lock_released_after_failure(tmp_path):
    backend = _backend(tmp_path)
    jobs.set_gpu_backend(backend)

    def boom():
        raise RuntimeError("boom")

    job_id = jobs.submit(boom, needs_gpu=True)
    _wait(job_id, "failed")
    assert not backend.lock_path.exists()


def test_lock_released_after_success(tmp_path):
    backend = _backend(tmp_path)
    jobs.set_gpu_backend(backend)

    def task():
        return {"ok": True}

    job_id = jobs.submit(task, needs_gpu=True)
    job = _wait(job_id, "done")
    assert not backend.lock_path.exists()
    assert job.output.get("ok") is True


def test_cancel_works_while_waiting_gpu(tmp_path):
    backend = _backend(tmp_path)
    jobs.set_gpu_backend(backend)
    _write_foreign_lock(backend)
    job_id = jobs.submit(lambda: {"ok": True}, needs_gpu=True)
    _wait(job_id, "waiting_gpu")
    assert jobs.cancel_job(job_id)
    job = _wait(job_id, "cancelled")
    assert job.status == "cancelled"
    assert job.status != "failed"
    assert "failed" not in job.logs
    assert backend.lock_path.exists()
    text = backend.lock_path.read_text(encoding="utf-8")
    assert "PID=999999" in text


def test_waiting_gpu_status_while_lock_held(tmp_path):
    backend = _backend(tmp_path)
    jobs.set_gpu_backend(backend)
    _write_foreign_lock(backend)
    job_id = jobs.submit(lambda: {"ok": True}, needs_gpu=True)
    _wait(job_id, "waiting_gpu")
    time.sleep(0.05)
    assert jobs.get_job(job_id).status == "waiting_gpu"
    backend.lock_path.unlink()
    _wait(job_id, "done")


def test_unavailable_marker_appears_mid_wait(tmp_path):
    backend = _backend(tmp_path)
    jobs.set_gpu_backend(backend)
    host = backend.host
    marker = tmp_path / "locks" / ("host-" + host + ".unavailable")
    # Pre-write the marker before submitting: with it in place the backend
    # provably never acquires, so the job is deterministically waiting_gpu
    # no matter how fast the worker thread picks the job up. The locks dir
    # may not exist yet (nothing has called backend.acquire()), so create it
    # first or write_text raises FileNotFoundError.
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("down", encoding="utf-8")
    try:
        job_id = jobs.submit(lambda: {"ok": True}, needs_gpu=True)
        _wait(job_id, "waiting_gpu")
        time.sleep(0.05)
        assert jobs.get_job(job_id).status == "waiting_gpu"
    finally:
        marker.unlink()
    _wait(job_id, "done")


def test_lock_held_beyond_timeout_keeps_waiting_and_logs(tmp_path):
    backend = _backend(tmp_path, timeout_seconds=0.05, log_every_seconds=0.02)
    _write_foreign_lock(backend)
    logs = []
    result = {"cancelled": False, "done": False}

    def run():
        try:
            backend.acquire(timeout=None, log=logs.append)
            result["done"] = True
        except gpu_lock.LeaseCancelled:
            result["cancelled"] = True

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(0.2)
    assert thread.is_alive()
    assert any("still waiting" in line for line in logs)
    backend.lock_path.unlink()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert result["done"]
    assert backend.lock_path.exists()


def test_stale_lock_from_dead_pid_is_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_lock, "_pid_alive", lambda pid: False)
    backend = _backend(tmp_path)
    _write_foreign_lock(backend, pid_host="this-host", pid="4242")
    backend.acquire()
    text = backend.lock_path.read_text(encoding="utf-8")
    assert f"PID={os.getpid()}" in text.splitlines()
    backend.release()
    assert not backend.lock_path.exists()


def test_release_never_deletes_foreign_lock(tmp_path):
    backend = _backend(tmp_path)
    backend.acquire()
    backend.lock_path.write_text("PID=999999\nPidHost=other-host\n", encoding="utf-8")
    backend.release()
    assert backend.lock_path.exists()
    text = backend.lock_path.read_text(encoding="utf-8")
    assert "PID=999999" in text


def test_null_backend_and_disabled_config(tmp_path, monkeypatch):
    null = gpu_lock.NullBackend()
    null.acquire()
    null.release()
    assert null.is_unavailable() is False
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text("[gpu]\nlock_required = true\n", encoding="utf-8")
    engine_config.reload()
    (tmp_path / "config.local.toml").write_text("[gpu]\nlock_required = false\n", encoding="utf-8")
    engine_config.reload()
    backend = gpu_lock.default_backend()
    assert isinstance(backend, gpu_lock.NullBackend)


def test_default_backend_reads_only_config_local_toml(tmp_path, monkeypatch):
    lock_dir = tmp_path / "locks"
    marker_dir = tmp_path / "markers"
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text("[gpu]\nlock_required = true\n", encoding="utf-8")
    (tmp_path / "config.local.toml").write_text(
        "[gpu]\n"
        f"lock_dir = '{lock_dir}'\n"
        f"marker_dir = '{marker_dir}'\n"
        "host = 'testbox'\n"
        "coder = 'local'\n"
        "endpoint = '127.0.0.1'\n"
        "port = 11434\n",
        encoding="utf-8",
    )
    engine_config.reload()
    backend = gpu_lock.default_backend()
    assert isinstance(backend, gpu_lock.JobsBoardFileLockBackend)
    assert backend.lock_path == lock_dir / "ollama-127.0.0.1-11434.lock"
    assert backend.is_unavailable() is False
    coder = backend.coder
    marker = marker_dir / ("coder-" + coder + ".unavailable")
    marker_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text("gone", encoding="utf-8")
    assert backend.is_unavailable() is True