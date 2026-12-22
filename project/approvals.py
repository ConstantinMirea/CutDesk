"""Approvals an agent can wait on (CutDesk Phase 7 job 7d).

One JSON record per approval lives in the project's ``approvals/``
subdirectory. Records capture the project timeline version at request
time: when that version has been superseded, pending approvals read
as ``stale``. The first decision appends a changelog entry and, when a
callback URL was supplied, delivers a webhook payload built by the
existing jobqueue webhook path. Repeating a decision is idempotent.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

from jobqueue import webhooks
from project import history, store

APPROVALS_DIR = "approvals"
MAX_WAIT_SECONDS = 30
_POLL_INTERVAL_SECONDS = 0.05


def _resolve_project_dir(project, work_dir=None) -> Path:
    """Resolve *project* to a project directory via project.store."""
    if isinstance(project, dict):
        name = project.get("name")
        if not name:
            raise ValueError("project dict has no 'name'")
        return store._project_dir(str(name), work_dir)
    if isinstance(project, Path) or isinstance(project, str) and Path(project).is_dir():
        path = Path(project)
        if (path / "current.json").is_file() or (path / APPROVALS_DIR).is_dir():
            return path
        # A bare work-dir path: fall through only if it looks like a
        # work root containing projects/, otherwise treat as a name.
        if not (path / "projects").is_dir():
            return store._project_dir(str(project), work_dir)
        raise ValueError("project path does not identify a project directory")
    return store._project_dir(str(project), work_dir)


def _current_version(project_dir: Path) -> int:
    try:
        with (project_dir / history.HISTORY_FILE).open(encoding="utf-8") as handle:
            return int(json.load(handle).get("current", 1))
    except Exception:
        pass
    try:
        with (project_dir / "current.json").open(encoding="utf-8") as handle:
            return int(json.load(handle).get("version", 1))
    except Exception:
        return 1


def _record_path(project_dir: Path, approval_id: str) -> Path:
    if not approval_id or Path(approval_id).name != approval_id:
        raise ValueError("invalid approval_id")
    return project_dir / APPROVALS_DIR / "{}.json".format(approval_id)


def _load_record(project_dir: Path, approval_id: str) -> dict:
    path = _record_path(project_dir, approval_id)
    if not path.is_file():
        raise KeyError("unknown approval_id: {}".format(approval_id))
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _save_record(project_dir: Path, record: dict) -> None:
    approvals_dir = project_dir / APPROVALS_DIR
    approvals_dir.mkdir(parents=True, exist_ok=True)
    path = _record_path(project_dir, record["approval_id"])
    try:
        store._atomic_write(path, json.dumps(record, sort_keys=True, indent=2))
    except Exception:
        path.write_text(json.dumps(record, sort_keys=True, indent=2), encoding="utf-8")


def _public(record: dict, project_dir: Path | None = None) -> dict:
    status = record.get("status", "pending")
    if (
        status == "pending"
        and project_dir is not None
        and record.get("version") is not None
        and int(record["version"]) != _current_version(project_dir)
    ):
        status = "stale"
    return {
        "approval_id": record["approval_id"],
        "status": status,
        "comment": record.get("comment", ""),
        "render_job_id": record.get("render_job_id"),
        "message": record.get("message", ""),
    }


def request_approval(project, render_job_id, message, callback_url=None, work_dir=None) -> str:
    project_dir = _resolve_project_dir(project, work_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    approval_id = uuid.uuid4().hex
    record = {
        "approval_id": approval_id,
        "render_job_id": render_job_id,
        "message": message,
        "callback_url": callback_url,
        "status": "pending",
        "comment": "",
        "version": _current_version(project_dir),
    }
    _save_record(project_dir, record)
    return approval_id


def get_approval(project, approval_id, work_dir=None) -> dict:
    project_dir = _resolve_project_dir(project, work_dir)
    return _public(_load_record(project_dir, approval_id), project_dir)


def wait_for_approval(project, approval_id, timeout=0, work_dir=None) -> dict:
    try:
        bound = min(max(float(timeout), 0.0), float(MAX_WAIT_SECONDS))
    except (TypeError, ValueError):
        bound = 0.0
    project_dir = _resolve_project_dir(project, work_dir)
    deadline = time.monotonic() + bound
    while True:
        result = _public(_load_record(project_dir, approval_id), project_dir)
        if result["status"] != "pending" or bound <= 0 or time.monotonic() >= deadline:
            return result
        time.sleep(min(_POLL_INTERVAL_SECONDS, max(0.0, deadline - time.monotonic())))


def decide_approval(project, approval_id, decision, comment="", work_dir=None) -> dict:
    if decision not in ("approved", "rejected"):
        raise ValueError("decision must be 'approved' or 'rejected'")
    project_dir = _resolve_project_dir(project, work_dir)
    record = _load_record(project_dir, approval_id)
    if record.get("status") in ("approved", "rejected"):
        return _public(record, project_dir)
    record["status"] = decision
    record["comment"] = comment or ""
    _save_record(project_dir, record)
    args = {"approval_id": approval_id, "decision": decision, "comment": record["comment"]}
    history.append_changelog(project_dir, int(record.get("version", _current_version(project_dir))), "approval", args)
    if record.get("callback_url"):
        job = SimpleNamespace(
            job_id=record.get("render_job_id"),
            status=decision,
            output={"approval_id": approval_id, "comment": record["comment"]},
        )
        webhooks.deliver(record["callback_url"], webhooks.build_payload(job))
    return _public(record, project_dir)


def find_approval_project_dir(approval_id, work_dir=None):
    """Return the project directory holding *approval_id*, or None."""
    for name in store.list_projects(work_dir):
        try:
            candidate = store._project_dir(name, work_dir)
        except Exception:
            continue
        if _record_path(candidate, approval_id).is_file():
            return candidate
    return None


def list_approvals(work_dir=None) -> list:
    entries = []
    for name in store.list_projects(work_dir):
        try:
            project_dir = store._project_dir(name, work_dir)
        except Exception:
            continue
        approvals_dir = project_dir / APPROVALS_DIR
        if not approvals_dir.is_dir():
            continue
        for path in sorted(approvals_dir.glob("*.json"), key=lambda p: p.name):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            entry = _public(record, project_dir)
            entry["project"] = name
            entries.append(entry)
    return entries


def has_approved_approval(job_id, work_dir=None) -> bool:
    """True only when a stored approval for *job_id* has status ``approved``."""
    for entry in list_approvals(work_dir):
        if entry.get("render_job_id") == str(job_id) and entry.get("status") == "approved":
            return True
    return False
