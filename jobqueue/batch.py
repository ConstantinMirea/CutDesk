"""A1927: batch mode - run a recipe over many input dicts as child jobs."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
import threading
from uuid import uuid4

from project import recipes, store
from jobqueue import jobs, webhooks

_LOCK = threading.RLock()
_TERMINAL = {"done", "failed", "cancelled"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _batches_dir(work_dir=None):
    return store._work_dir(work_dir) / "batches"


def _batch_path(batch_id, work_dir=None):
    return _batches_dir(work_dir) / "{}.json".format(batch_id)


def _load_batch(batch_id, work_dir=None):
    with _LOCK:
        path = _batch_path(batch_id, work_dir)
        if not path.is_file():
            raise ValueError("unknown batch '{}'".format(batch_id))
        with path.open(encoding="utf-8") as source:
            return json.load(source)


def _save_batch(record, work_dir=None):
    with _LOCK:
        record["updated_at"] = _now()
        directory = _batches_dir(work_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "{}.json".format(record["batch_id"])
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
        return record


def _mark_item(batch_id, index, status, work_dir=None, **fields):
    with _LOCK:
        record = _load_batch(batch_id, work_dir=work_dir)
        for item in record["items"]:
            if item.get("index") == index:
                item["status"] = status
                item.update(fields)
                break
        else:
            raise ValueError("batch '{}' has no item {}".format(batch_id, index))
        return _save_batch(record, work_dir=work_dir)


def start_batch(name, inputs, work_dir=None, callback_url=None) -> dict:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("batch requires a non-empty list of input dicts")
    if not isinstance(inputs, list) or not inputs or not all(isinstance(item, dict) for item in inputs):
        raise ValueError("batch requires a non-empty list of input dicts")
    if callback_url is not None:
        webhooks.validate_callback_url(callback_url)
    now = _now()
    record = {
        "batch_id": "batch-" + uuid4().hex[:8],
        "recipe": name,
        "status": "running",
        "items": [
            {
                "index": index,
                "inputs": item,
                "child_job_id": None,
                "status": "pending",
                "project_id": None,
                "job_id": None,
                "error": None,
                "retryable": False,
            }
            for index, item in enumerate(inputs)
        ],
        "callback_url": callback_url,
        "webhook_delivered": False,
        "created_at": now,
        "updated_at": now,
    }
    with _LOCK:
        _save_batch(record, work_dir=work_dir)
        for index, item in enumerate(inputs):
            child_job_id = jobs.submit(
                _run_batch_item, record["batch_id"], index, name, item,
                work_dir=work_dir, needs_gpu=True, kind="batch_item",
            )
            # Persist after each submit; _mark_item takes the same lock.
            # Inline update under the lock so a concurrent worker cannot
            # overwrite this child_job_id with a stale record.
            fresh = _load_batch(record["batch_id"], work_dir=work_dir)
            for entry in fresh["items"]:
                if entry.get("index") == index:
                    entry["child_job_id"] = child_job_id
                    break
            _save_batch(fresh, work_dir=work_dir)
            record = fresh
    return record


def _run_batch_item(batch_id, index, name, item_inputs, work_dir=None):
    _load_batch(batch_id, work_dir=work_dir)
    _mark_item(batch_id, index, status="running", work_dir=work_dir)
    try:
        result = recipes.run_recipe(name, item_inputs, work_dir=work_dir)
    except Exception as err:
        _mark_item(batch_id, index, status="failed", error=str(err), retryable=True, work_dir=work_dir)
        _finalize_batch(batch_id, work_dir=work_dir)
        raise
    _mark_item(
        batch_id, index, status="done",
        project_id=result["project_id"], job_id=result["job_id"],
        error=None, retryable=False, work_dir=work_dir,
    )
    _finalize_batch(batch_id, work_dir=work_dir)
    return result


def _cancel_pending_items(batch_id, work_dir=None):
    with _LOCK:
        record = _load_batch(batch_id, work_dir=work_dir)
        changed = False
        for item in record["items"]:
            if item.get("status") == "pending":
                child_job_id = item.get("child_job_id")
                if child_job_id:
                    jobs.cancel_job(child_job_id)
                item["status"] = "cancelled"
                changed = True
        if changed:
            _save_batch(record, work_dir=work_dir)
        return record


def _finalize_batch(batch_id, work_dir=None):
    with _LOCK:
        record = _load_batch(batch_id, work_dir=work_dir)
        if not all(item.get("status") in _TERMINAL for item in record["items"]):
            return record
        if record.get("status") != "cancelled":
            record["status"] = "completed"
        callback_url = record.get("callback_url")
        if callback_url and not record.get("webhook_delivered"):
            payload = {
                "batch_id": batch_id,
                "status": record["status"],
                "items": [
                    {
                        "index": item.get("index"),
                        "status": item.get("status"),
                        "project_id": item.get("project_id"),
                        "job_id": item.get("job_id"),
                        "error": item.get("error"),
                    }
                    for item in record["items"]
                ],
                "delivery_id": "{}:{}".format(batch_id, record["status"]),
            }
            webhooks.deliver(callback_url, payload)
            record["webhook_delivered"] = True
        return _save_batch(record, work_dir=work_dir)


def get_batch(batch_id, work_dir=None) -> dict:
    return _load_batch(batch_id, work_dir=work_dir)


def retry_batch_item(batch_id, index, work_dir=None) -> dict:
    with _LOCK:
        record = _load_batch(batch_id, work_dir=work_dir)
        item = None
        for entry in record["items"]:
            if entry.get("index") == index:
                item = entry
                break
        if item is None or item.get("status") != "failed" or not item.get("child_job_id"):
            raise ValueError("batch item {} is not retryable".format(index))
        if not jobs.retry_job(item["child_job_id"]):
            raise ValueError("batch item {} is not retryable".format(index))
        item["status"] = "pending"
        item["error"] = None
        item["retryable"] = False
        record["status"] = "running"
        return _save_batch(record, work_dir=work_dir)


def cancel_batch(batch_id, work_dir=None) -> dict:
    _cancel_pending_items(batch_id, work_dir=work_dir)
    record = _load_batch(batch_id, work_dir=work_dir)
    for item in record["items"]:
        child_job_id = item.get("child_job_id")
        if not child_job_id:
            continue
        child = jobs.get_job(child_job_id)
        if child is not None and child.status in {"queued", "waiting", "waiting_gpu", "running"}:
            jobs.cancel_job(child_job_id)
    with _LOCK:
        record = _load_batch(batch_id, work_dir=work_dir)
        record["status"] = "cancelled"
        _save_batch(record, work_dir=work_dir)
    _finalize_batch(batch_id, work_dir=work_dir)
    return _load_batch(batch_id, work_dir=work_dir)
