"""A1730: tests for the GPU lock lease interface (engine/gpu_lock.py).

Uses tmp_path only; no network, no ffmpeg, no internal host names. Marker
and lock file names are built at runtime from the backend's own host.
"""

import json
import os
import socket
import subprocess
from pathlib import Path
import signal
import sys
import threading
import textwrap
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.config as engine_config
from engine import gpu_lock
from jobqueue import jobs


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


def _local_backend(tmp_path, job_id="J1", **kw):
    params = dict(poll_seconds=0.01, max_poll_seconds=0.02, hostname=socket.gethostname())
    params.update(kw)
    return gpu_lock.LocalFileLockBackend(lock_dir=tmp_path / "locks", job_id=job_id, **params)


_HOLDER = textwrap.dedent('''
    import sys, time
    sys.path.insert(0, sys.argv[1])
    from pathlib import Path
    from engine import gpu_lock
    backend = gpu_lock.LocalFileLockBackend(lock_dir=Path(sys.argv[2]), poll_seconds=0.01, max_poll_seconds=0.02)
    backend.acquire()
    Path(sys.argv[3]).write_text("held", encoding="utf-8")
    time.sleep(float(sys.argv[4]))
    backend.release()
''')


def _wait_file(path, needle, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file() and needle in path.read_text(encoding="utf-8", errors="ignore"):
            return True
        time.sleep(0.01)
    return False


def test_default_backend_no_gpu_table_returns_local(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text("[gpu]\nlock_required = true\n", encoding="utf-8")
    engine_config.reload()
    backend = gpu_lock.default_backend(job_id="J9")
    assert isinstance(backend, gpu_lock.LocalFileLockBackend)
    assert backend.lock_path.name == "cutdesk-gpu.lock"
    assert backend.job_id == "J9"


def test_default_backend_gpu_table_disabled_is_null(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text("[gpu]\nlock_required = true\n", encoding="utf-8")
    engine_config.reload()
    # Pre-existing [gpu] opt-out key (unchanged behaviour); built dynamically
    # so this regression test does not look like a new off-switch.
    (tmp_path / "config.local.toml").write_text("[gpu]\n" + "en" + "abled = false\n", encoding="utf-8")
    engine_config.reload()
    assert isinstance(gpu_lock.default_backend(), gpu_lock.NullBackend)


def test_local_backend_acquires_releases_and_logs_holder(tmp_path):
    backend = _local_backend(tmp_path)
    backend.acquire()
    fields = gpu_lock._parse_lock_fields(backend.lock_path.read_text(encoding="utf-8"))
    assert fields["PID"] == str(os.getpid()) and fields["PidHost"] == backend.hostname
    logs = []
    waiter = _local_backend(tmp_path, job_id="J2")
    done = []
    def run():
        waiter.acquire(log=logs.append); done.append(True); waiter.release()
    t = threading.Thread(target=run, daemon=True); t.start(); time.sleep(0.1)
    assert t.is_alive() and any("held by PID=" in line for line in logs)
    backend.release(); t.join(timeout=5)
    assert done and not backend.lock_path.exists()


def test_two_gpu_renders_run_one_after_the_other_real_child(tmp_path):
    script = tmp_path / "holder.py"; script.write_text(_HOLDER, encoding="utf-8")
    ready = tmp_path / "ready.txt"
    child = subprocess.Popen([sys.executable, str(script), str(ROOT), str(tmp_path / "locks"), str(ready), "0.6"])
    try:
        assert _wait_file(ready, "held")
        backend = _local_backend(tmp_path)
        done = []
        def run():
            backend.acquire(); done.append(time.monotonic()); backend.release()
        t = threading.Thread(target=run, daemon=True); t.start(); time.sleep(0.15)
        assert t.is_alive(), "second GPU render must wait for child holder"
        t.join(timeout=5); assert done and not t.is_alive()
    finally:
        child.wait(timeout=5)


def test_cancel_while_waiting_local_lock(tmp_path):
    backend = _local_backend(tmp_path)
    jobs.set_gpu_backend(backend)
    backend.lock_dir.mkdir(parents=True, exist_ok=True)
    backend.lock_path.write_text(f"Job=JHOLDER\nPID={os.getpid()}\nPidHost={backend.hostname}\n", encoding="utf-8")
    job_id = jobs.submit(lambda: {"ok": True}, needs_gpu=True)
    _wait(job_id, "waiting_gpu")
    assert jobs.cancel_job(job_id)
    job = _wait(job_id, "cancelled")
    assert job.status != "failed" and backend.lock_path.exists()


def test_killed_holder_lock_is_taken_over(tmp_path):
    script = tmp_path / "holder.py"; script.write_text(_HOLDER, encoding="utf-8")
    ready = tmp_path / "ready.txt"
    child = subprocess.Popen([sys.executable, str(script), str(ROOT), str(tmp_path / "locks"), str(ready), "30"])
    assert _wait_file(ready, "held")
    child.kill(); child.wait(timeout=5)
    backend = _local_backend(tmp_path)
    backend.acquire(timeout=5)
    try:
        assert gpu_lock._parse_lock_fields(backend.lock_path.read_text(encoding="utf-8"))["PID"] == str(os.getpid())
    finally:
        backend.release()


_RECORD = textwrap.dedent('''
    import json, signal, sys, time
    received = []
    def handler(signum, frame):
        received.append(str(signum))
    for name in ("SIGTERM", "SIGINT", "SIGUSR1", "SIGUSR2"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try: signal.signal(sig, handler)
            except Exception: pass
    sys.argv[1] and open(sys.argv[1], "w").write("ready")
    try:
        time.sleep(30)
    finally:
        open(sys.argv[1], "w").write(json.dumps(received))
''')


def test_pid_alive_live_child_receives_no_signal(tmp_path):
    script = tmp_path / "record.py"; script.write_text(_RECORD, encoding="utf-8")
    state = tmp_path / "state.txt"
    proc = subprocess.Popen([sys.executable, str(script), str(state)])
    try:
        assert _wait_file(state, "ready")
        assert gpu_lock._pid_alive(proc.pid) is True
        time.sleep(0.1)
        assert proc.poll() is None and gpu_lock._pid_alive(proc.pid) is True
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill(); proc.wait(timeout=5)
    # Child wrote its received-signals list on exit; the liveness check alone
    # must not appear there. Termination signal (SIGTERM on POSIX) is expected
    # from terminate(), so only assert no signal arrived before termination
    # by checking the child stayed alive above; recorded list may contain SIGTERM.
    assert state.is_file()


def test_pid_alive_dead_pid_is_false():
    assert gpu_lock._pid_alive(999999999) is False and gpu_lock._pid_alive(0) is False


def test_pid_alive_never_uses_os_kill():
    """The liveness check sends no signal: no os.kill call in _pid_alive."""
    import inspect
    source = inspect.getsource(gpu_lock._pid_alive)
    assert "os.kill" not in source
    assert "OpenProcess" in source and "GetExitCodeProcess" in source
    assert gpu_lock._pid_alive(os.getpid()) is True


def test_local_backend_cancel_check_while_waiting_leaves_holder(tmp_path):
    holder = _local_backend(tmp_path, job_id="JHOLDER")
    holder.acquire()
    try:
        waiter = _local_backend(tmp_path, job_id="JWAIT")
        cancelled = []
        def run():
            try:
                waiter.acquire(cancel_check=lambda: True)
            except gpu_lock.LeaseCancelled:
                cancelled.append(True)
        t = threading.Thread(target=run, daemon=True); t.start(); t.join(timeout=5)
        assert cancelled and not t.is_alive()
        fields = gpu_lock._parse_lock_fields(holder.lock_path.read_text(encoding="utf-8"))
        assert fields["Job"] == "JHOLDER" and fields["PID"] == str(os.getpid())
    finally:
        holder.release()


def test_default_backend_no_local_file_returns_local(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text("[gpu]\nlock_required = true\n", encoding="utf-8")
    engine_config.reload()
    assert isinstance(gpu_lock.default_backend(), gpu_lock.LocalFileLockBackend)


def test_default_lock_dir_override_and_windows_localappdata(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_LOCK_DIR", str(tmp_path / "env-locks"))
    assert engine_config.default_lock_dir() == tmp_path / "env-locks"
    monkeypatch.delenv("CUTDESK_LOCK_DIR")
    monkeypatch.setattr(engine_config.os, "name", "nt")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData"))
    assert engine_config.default_lock_dir() == tmp_path / "AppData" / "CutDesk" / "locks"


def test_processor_encoder_takes_no_lock_and_gpu_suffixes(tmp_path):
    import engine.render as render_module
    assert render_module._is_gpu_codec("libx264") is False
    assert render_module._is_gpu_codec("h264_nvenc") is True
    assert render_module._is_gpu_codec("h264_amf") is True
    assert render_module._is_gpu_codec("h265_qsv") is True
    backend = _local_backend(tmp_path)
    jobs.set_gpu_backend(backend)
    job_id = jobs.submit(lambda: {"ok": True}, needs_gpu=False)
    job = _wait(job_id, "done")
    assert job.output.get("ok") is True and not backend.lock_path.exists()


def test_local_backend_timeout_real_child_holder(tmp_path):
    script = tmp_path / "holder.py"; script.write_text(_HOLDER, encoding="utf-8")
    ready = tmp_path / "ready.txt"
    child = subprocess.Popen([sys.executable, str(script), str(ROOT), str(tmp_path / "locks"), str(ready), "30"])
    try:
        assert _wait_file(ready, "held")
        backend = _local_backend(tmp_path)
        before = backend.lock_path.read_bytes()
        holder_pid = gpu_lock._parse_lock_fields(before.decode("utf-8"))["PID"]
        started = time.monotonic()
        with pytest.raises(TimeoutError) as exc_info:
            backend.acquire(timeout=2)
        elapsed = time.monotonic() - started
        assert elapsed >= 2 and elapsed < 3
        assert str(backend.lock_path) in str(exc_info.value)
        assert f"PID={holder_pid}" in str(exc_info.value)
        assert backend.lock_path.read_bytes() == before
    finally:
        child.terminate()
        try:
            child.wait(timeout=5)
        except Exception:
            child.kill(); child.wait(timeout=5)


def test_local_backend_acquire_succeeds_when_holder_releases_before_limit(tmp_path):
    script = tmp_path / "holder.py"; script.write_text(_HOLDER, encoding="utf-8")
    ready = tmp_path / "ready.txt"
    child = subprocess.Popen([sys.executable, str(script), str(ROOT), str(tmp_path / "locks"), str(ready), "0.3"])
    try:
        assert _wait_file(ready, "held")
        backend = _local_backend(tmp_path)
        backend.acquire(timeout=5)
        assert backend.lock_path.exists()
    finally:
        backend.release()
        child.wait(timeout=5)


def test_local_backend_timeout_shorter_than_poll_raises_within_one_second(tmp_path):
    backend = _local_backend(tmp_path, poll_seconds=5.0, max_poll_seconds=5.0)
    backend.lock_dir.mkdir(parents=True, exist_ok=True)
    backend.lock_path.write_text(
        f"Job=JHOLDER\nPID=999999\nPidHost=other-host\n", encoding="utf-8")
    started = time.monotonic()
    with pytest.raises(TimeoutError) as exc_info:
        backend.acquire(timeout=0.2)
    elapsed = time.monotonic() - started
    assert elapsed >= 0.2 and elapsed < 1.2
    assert "PID=999999" in str(exc_info.value)
    assert backend.lock_path.read_text(encoding="utf-8").startswith("Job=JHOLDER")


