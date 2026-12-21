"""Export rendered files to a local folder, a UNC share or a Google Drive sync folder.

Exports are copied to a ``.part-*`` temporary file, verified against the
source sha256, then atomically renamed into place. ``export_roots()`` is
consulted on every call so config changes take effect without a restart.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4

from engine import config


class ExportError(ValueError):
    """Raised when an export cannot proceed; the message names the fix."""


TARGETS = ("local", "share", "gdrive")


def _sha256(path):
    """Return the sha256 hex digest of *path*, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file(src, dst):
    """Copy *src* to *dst*; the single copy seam tests monkeypatch."""
    shutil.copyfile(src, dst)


def _load_jobs_module():
    """Load the scoped queue module without shadowing Python's stdlib queue package."""
    existing = sys.modules.get("queue.jobs")
    if existing is not None:
        return existing
    path = Path(__file__).resolve().parents[1] / "queue" / "jobs.py"
    spec = importlib.util.spec_from_file_location("queue.jobs", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load CutDesk queue jobs module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _within_roots(path, roots) -> bool:
    """Return True when *path* is equal to or under one of *roots*."""
    target = os.path.normcase(str(Path(str(path)).resolve()))
    for root in roots:
        root_norm = os.path.normcase(str(Path(str(root)).resolve()))
        if target == root_norm or target.startswith(root_norm + os.sep):
            return True
    return False


def _source_path(source):
    """Resolve *source* as an existing file path or a job_id output_path."""
    candidate = Path(str(source))
    if candidate.is_file():
        return candidate
    job = _load_jobs_module().get_job(str(source))
    if job is None:
        raise ExportError(
            f"export: source '{source}' is not a file and not a known job_id; "
            "pass an existing file path or a job_id from render"
        )
    output = job.get("output") if isinstance(job, dict) else getattr(job, "output", None)
    output_path = output.get("output_path") if isinstance(output, dict) else None
    if not output_path or not Path(str(output_path)).is_file():
        raise ExportError(
            f"export: job '{source}' has no finished output_path; "
            "wait until the job status is done and retry"
        )
    return Path(str(output_path))


def export(source, dest, target="local", overwrite=False, render_json=None,
           retries=3, retry_delay=0.0) -> dict:
    """Export *source* to *dest* for *target*, verifying sha256 before rename."""
    if target not in TARGETS:
        raise ExportError(
            f"export: unknown target '{target}'; valid targets are local, share, gdrive"
        )
    source_path = _source_path(source)
    source_sha = _sha256(source_path)
    if Path(str(dest)).is_dir() or str(dest).endswith(("/", "\\")):
        dest_path = Path(str(dest)) / source_path.name
    else:
        dest_path = Path(str(dest))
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
        for attempt in range(int(retries) + 1):
            conflicts = sorted(
                entry.name for entry in parent.glob(dest_path.name + ".part-*")
                if entry.is_file()
            )
            if not conflicts:
                break
            if attempt < int(retries):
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
            last_error = None
            break
        except OSError as err:
            last_error = err
            if attempt < attempts - 1:
                time.sleep(retry_delay)
    if last_error is not None:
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
    if render_json:
        sidecar_source = Path(str(render_json))
        if not sidecar_source.exists():
            raise ExportError(
                f"export: render_json '{sidecar_source}' does not exist; "
                "pass the existing sidecar path or omit it"
            )
    else:
        sidecar_source = source_path.with_name(source_path.name + ".render.json")
    render_json_result = None
    if sidecar_source.is_file():
        sidecar_sha = _sha256(sidecar_source)
        sidecar_dest = dest_path.with_name(dest_path.name + ".render.json")
        sidecar_temp = dest_path.with_name(
            dest_path.name + ".render.json.part-" + uuid4().hex[:8]
        )
        _copy_file(sidecar_source, sidecar_temp)
        if _sha256(sidecar_temp) != sidecar_sha:
            sidecar_temp.unlink(missing_ok=True)
            raise ExportError(
                f"export: sha256 mismatch on sidecar copy to '{sidecar_temp}'; "
                "the sidecar copy was deleted and retry"
            )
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
