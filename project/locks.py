"""A1931: project lease locks.

A lease is a runtime ``lock.json`` file under ``<project_dir>`` recording
which agent holds the project, when it acquired it, its last heartbeat and
when the lease expires. All time comes from the server clock
(``time.time()``); a lease older than ``TTL_SECONDS`` may be taken over by
another agent, and reads stay lock-free.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict

LOCK_FILENAME = "lock.json"
TTL_SECONDS = 120


class ProjectLockedError(RuntimeError):
    """Raised when another agent holds an unexpired lease on a project."""


def _lock_path(project_dir) -> Path:
    return Path(project_dir) / LOCK_FILENAME


def _locked_message(owner: Any, expires_at: Any) -> str:
    return "locked by {} until {}; retry or call release_lock".format(owner, expires_at)


def _write_lock(project_dir, lease: Dict[str, Any]) -> Dict[str, Any]:
    path = _lock_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("{}.tmp".format(path.name))
    temporary.write_text(json.dumps(lease, sort_keys=True, indent=2), encoding="utf-8")
    os.replace(temporary, path)
    return lease


def read_lock(project_dir) -> Dict[str, Any] | None:
    """Return the lease dict in ``<project_dir>/lock.json`` or ``None``.

    Never writes; a missing, unreadable or non-object lease reads as ``None``.
    """
    path = _lock_path(project_dir)
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            lease = json.load(handle)
    except (OSError, ValueError):
        return None
    return lease if isinstance(lease, dict) else None


def acquire_lock(project_dir, agent) -> Dict[str, Any]:
    """Acquire (or refresh, for the same owner) the lease for *agent*."""
    now = time.time()
    lease = read_lock(project_dir)
    if lease is not None and float(lease.get("expires_at", 0)) > now and lease.get("owner") != agent:
        raise ProjectLockedError(_locked_message(lease.get("owner"), lease.get("expires_at")))
    if lease is not None and lease.get("owner") == agent and "acquired" in lease:
        acquired = lease["acquired"]
    else:
        acquired = now
    return _write_lock(project_dir, {
        "owner": agent,
        "acquired": acquired,
        "heartbeat": now,
        "expires_at": now + TTL_SECONDS,
    })


def heartbeat_lock(project_dir, agent) -> Dict[str, Any]:
    """Refresh ``heartbeat`` and ``expires_at`` for the current owner."""
    now = time.time()
    lease = read_lock(project_dir)
    if lease is None:
        raise ProjectLockedError(
            "not locked by {}; acquire the lease before heartbeating".format(agent))
    if lease.get("owner") != agent:
        raise ProjectLockedError(_locked_message(lease.get("owner"), lease.get("expires_at")))
    return _write_lock(project_dir, {
        "owner": agent,
        "acquired": lease.get("acquired", now),
        "heartbeat": now,
        "expires_at": now + TTL_SECONDS,
    })


def release_lock(project_dir, agent) -> None:
    """Remove ``lock.json`` when the caller owns the lease."""
    lease = read_lock(project_dir)
    if lease is None:
        return None
    if lease.get("owner") != agent:
        raise ProjectLockedError(_locked_message(lease.get("owner"), lease.get("expires_at")))
    _lock_path(project_dir).unlink(missing_ok=True)
    return None
