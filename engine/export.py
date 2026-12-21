"""A1751: export rendered files to local folders, UNC shares and Google Drive sync folders.

Exports are written to a ``.part-<suffix>`` temp file in the destination
folder, verified against the source sha256, then atomically renamed into
place with ``os.replace``. Destinations must live under
``engine.config.export_roots()`` (read at call time). Google Drive sync
folders are never created: the folder must already exist and must not hold
partial-name conflicts.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import sys
import time
from pathlib import Path
from uuid import uuid4

from engine import config

TARGETS = ("local", "share", "gdrive")


class ExportError(ValueError):
    """Raised for an unusable export source, destination or target."""


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file(src, dst) -> None:
    shutil.copyfile(src, dst)


def _load_jobs_module():
    if "jobqueue.jobs" in sys.modules:
        return sys.modules["jobqueue.jobs"]
    root = Path(__file__).resolve().parents[1]
    path = root / "jobqueue" / "jobs.py"
    spec = importlib.util.spec_from_file_location("jobqueue.jobs", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["jobqueue.jobs"] = module
    spec.loader.exec_module(module)
    return module


def _within_roots(path, roots) -> bool:
    try:
        resolved = os.path.normcase(str(Path(str(path)).resolve()))
    except (OSError, RuntimeError, ValueError):
        return False
    for root in roots:
        try:
            root_text = os.path.normcase(str(Path(str(root)).resolve()))
        except (OSError, RuntimeError, ValueError):
            continue
        if resolved == root_text or resolved.startswith(root_text + os.sep):
            return True
    return False


def _source_path(source):
    candidate = Path(str(source))
    if candidate.is_file():
        return candidate
    job = _load_jobs_module().get_job(str(source))
    if job is None:
        raise ExportError(
            f"export: source '{source}' is not a file and not a known job_id; "
            "pass an existing file path or a job_id from render"
        )
    output = getattr(job, "output", None) or {}
    output_path = output.get("output_path") if isinstance(output, dict) else None
    if not output_path or not Path(str(output_path)).is_file():
        raise ExportError(
            f"export: job '{source}' has no finished output_path; "
            "wait until the job status is done and retry"
        )
    return Path(str(output_path))


def export(source, dest, target="local", overwrite=False, render_json=None, retries=3, retry_delay=0.0) -> dict:
    if target not in TARGETS:
        raise ExportError(
            f"export: unknown target '{target}'; valid targets are local, share, gdrive"
        )
    source_path = _source_path(source)
    source_sha = _sha256(source_path)
    dest_text = str(dest)
    if Path(dest_text).is_dir() or dest_text.endswith("/") or dest_text.endswith("\\"):
        dest_path = Path(dest_text) / source_path.name
    else:
        dest_path = Path(dest_text)
    roots = config.export_roots()
    if not _within_roots(dest_path, roots):
        raise ExportError(
            f"export: dest '{dest_path}' is outside export_roots(); allowed roots are {roots}; "
            "add the folder to [paths] export_roots in config.local.toml"
        )
    if target == "gdrive":
        parent = dest_path.parent
        if not parent.exists():
            raise ExportError(
                f"export: Google Drive sync folder '{parent}' does not exist; "
                "sync the folder first or choose another dest"
            )
        conflicts = []
        for _attempt in range(int(retries) + 1):
            conflicts = sorted(
                entry.name for entry in parent.iterdir()
                if entry.name.startswith(dest_path.name + ".part-")
            )
            if not conflicts:
                break
            if _attempt < int(retries):
                time.sleep(retry_delay)
        if conflicts:
            raise ExportError(
                f"export: Google Drive folder '{parent}' has partial-name conflict(s): {conflicts}; "
                "wait for the sync client to finish and retry"
            )
    else:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
    existed = dest_path.exists()
    if existed and not overwrite:
        raise ExportError(
            f"export: destination already exists: '{dest_path}'; "
            "pass overwrite=true to replace it or choose another dest"
        )
    temp_path = dest_path.with_name(dest_path.name + ".part-" + uuid4().hex[:8])
    attempts = 1 + int(retries)
    last_error = None
    for attempt in range(attempts):
        try:
            _copy_file(source_path, temp_path)
            break
        except OSError as error:
            last_error = error
            if attempt < attempts - 1:
                time.sleep(retry_delay)
    else:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise ExportError(
            f"export: copy to '{dest_path}' failed after {attempts} attempt(s): {last_error}; "
            "check the share or destination is online and writable"
        )
    if _sha256(temp_path) != source_sha:
        temp_path.unlink(missing_ok=True)
        raise ExportError(
            f"export: sha256 mismatch after copy to '{temp_path}'; "
            "the copy was deleted, check the destination disk and retry"
        )
    os.replace(temp_path, dest_path)
    render_json_result = None
    if render_json:
        sidecar_source = Path(str(render_json))
        if not sidecar_source.is_file():
            raise ExportError(
                f"export: render_json '{sidecar_source}' does not exist; "
                "pass the existing sidecar path or omit it"
            )
    else:
        sidecar_source = source_path.with_name(source_path.name + ".render.json")
    if sidecar_source.is_file():
        sidecar_temp = dest_path.with_name(
            dest_path.name + ".render.json.part-" + uuid4().hex[:8]
        )
        _copy_file(sidecar_source, sidecar_temp)
        if _sha256(sidecar_temp) != _sha256(sidecar_source):
            sidecar_temp.unlink(missing_ok=True)
            raise ExportError(
                f"export: sha256 mismatch on sidecar copy to '{sidecar_temp}'; "
                "the sidecar copy was deleted and retry"
            )
        sidecar_dest = dest_path.with_name(dest_path.name + ".render.json")
        os.replace(sidecar_temp, sidecar_dest)
        render_json_result = str(sidecar_dest)
    return {
        "source": str(source_path),
        "dest": str(dest_path),
        "target": target,
        "sha256": source_sha,
        "size_bytes": source_path.stat().st_size,
        "render_json": render_json_result,
        "overwritten": bool(existed and overwrite),
    }
