"""A1842: MediaBot asset sources - ComfyUI/InfiniteTalk, Wan and PartShot folders.

Source roots live in ``[sources] comfyui|wan|partshot`` of config.local.toml and
are read through :func:`engine.config.get_config()` on every call, so no path
is cached at import time. Listing skips half-written files with a size-stable
check, reads the same-stem ``.json`` sidecar for prompt/seed/model metadata and
imports through the project.assets.register_asset seam, writing provenance
atomically to ``<work_dir>/assets/provenance.json``.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


class SourcesError(ValueError):
    """Raised for an unknown/unconfigured source, a bad path or an unstable file."""


#: The configured asset sources: comfyui (ComfyUI/InfiniteTalk lip-sync),
#: wan (Wan clips) and partshot (PartShot stills).
SOURCES = ("comfyui", "wan", "partshot")

#: Suffixes a source asset may carry.
MEDIA_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".png", ".jpg", ".jpeg", ".webp"}

#: Seconds waited between the two size reads of the half-written-file check.
DEFAULT_STABILITY_WAIT = 2.0

#: Seam for the stability wait; tests monkeypatch this to a no-op.
_sleep = time.sleep


def _file_size(path) -> int:
    """Return the current file size in bytes (seam for the stability check)."""
    return Path(path).stat().st_size


def _source_root(source: str) -> Path:
    """Resolve the configured root folder of *source* at call time.

    The raw value comes from ``[sources] <source>`` in the merged config on
    every call - never cached at import - so a config reload takes effect.
    """
    if source not in SOURCES:
        raise SourcesError(
            "sources: unknown source '{}'; valid sources are {}".format(source, ", ".join(SOURCES))
        )
    from engine import config

    raw = config.get_config().get("sources", {}).get(source)
    if raw in (None, ""):
        raise SourcesError(
            "sources: source '{}' is not configured; add [sources] {} = \"<folder>\" "
            "to config.local.toml".format(source, source)
        )
    root = Path(str(raw))
    if not root.is_dir():
        raise SourcesError(
            "sources: source '{}' root '{}' does not exist; check [sources] {} in "
            "config.local.toml".format(source, raw, source)
        )
    return root.resolve()


def _parse_since(since):
    """Parse an ISO-8601 *since* string; None passes through, naive is UTC."""
    if since is None:
        return None
    text = str(since)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00") if text.endswith("Z") else text)
    except ValueError:
        raise SourcesError(
            "sources: since '{}' is not an ISO-8601 timestamp; pass a UTC timestamp "
            "like 2026-12-18T00:00:00Z or omit since".format(since)
        ) from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _sidecar_path(path):
    """The same-stem ``.json`` sidecar of *path*."""
    return Path(path).with_suffix(".json")


def _read_sidecar(path) -> dict:
    """Return {"prompt", "seed", "model"} from the sidecar JSON, never raising."""
    empty = {"prompt": None, "seed": None, "model": None}
    sidecar = _sidecar_path(path)
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(empty)
    if not isinstance(data, dict):
        return dict(empty)
    return {
        "prompt": data.get("prompt"),
        "seed": data.get("seed"),
        "model": data.get("model"),
    }


def _is_stable(path, wait_seconds: float) -> bool:
    """True when the file size does not change across the stability wait."""
    first_size = _file_size(path)
    _sleep(wait_seconds)
    second_size = _file_size(path)
    return first_size == second_size and first_size > 0


def _mtime_iso(path) -> str:
    """The file mtime as a UTC ISO-8601 string."""
    stat_result = Path(path).stat()
    return datetime.fromtimestamp(stat_result.st_mtime, tz=timezone.utc).isoformat()


def list_source_assets(source: str, since=None, stability_wait: float = DEFAULT_STABILITY_WAIT) -> dict:
    """List media files under the configured *source* root.

    Files modified before a parsed *since* are skipped as "before_since"; a
    half-written file (size changes during the stability check) is skipped as
    "unstable". Every surviving asset carries path, name, size, mtime plus the
    sidecar prompt, seed and model.
    """
    root = _source_root(source)
    since_dt = _parse_since(since)
    assets = []
    skipped = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in MEDIA_EXTENSIONS:
            continue
        if since_dt is not None:
            modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            if modified < since_dt:
                skipped.append({"path": str(path), "reason": "before_since"})
                continue
        if not _is_stable(path, stability_wait):
            skipped.append({"path": str(path), "reason": "unstable"})
            continue
        meta = _read_sidecar(path)
        sidecar = _sidecar_path(path)
        assets.append({
            "path": str(path),
            "name": path.name,
            "size": path.stat().st_size,
            "mtime": _mtime_iso(path),
            "prompt": meta["prompt"],
            "seed": meta["seed"],
            "model": meta["model"],
            "sidecar": str(sidecar) if sidecar.is_file() else None,
        })
    return {"source": source, "root": str(root), "count": len(assets), "assets": assets, "skipped": skipped}


def _register_asset(source: str, path):
    """Seam: register *path* in the project asset registry (lazily imported)."""
    from project import assets as asset_registry

    return asset_registry.register_asset(str(path), measure_loudness=False, imported_by="source:" + source)


def _provenance_path() -> Path:
    """``<work_dir>/assets/provenance.json``."""
    from engine import config

    return Path(config.work_dir()) / "assets" / "provenance.json"


def _write_provenance(records: list) -> None:
    """Merge *records* into provenance.json keyed by asset_id, written atomically."""
    from engine import config

    provenance_file = _provenance_path()
    existing = {}
    if provenance_file.is_file():
        try:
            loaded = json.loads(provenance_file.read_text(encoding="utf-8"))
        except ValueError:
            loaded = None
        if isinstance(loaded, dict):
            existing = loaded
    for record in records:
        existing[str(record.get("asset_id"))] = record
    provenance_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = provenance_file.with_name(provenance_file.name + ".tmp")
    temporary.write_text(json.dumps(existing, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, provenance_file)


def import_from_source(source: str, path=None, since=None, stability_wait: float = DEFAULT_STABILITY_WAIT) -> dict:
    """Register assets from a configured *source* with provenance.

    With *path* given, that single file is checked (inside the root, a real
    media file, size-stable) and registered; otherwise every stable asset of
    the source is listed and registered. Each registration writes a provenance
    record to ``<work_dir>/assets/provenance.json`` keyed by asset_id.
    """
    root = _source_root(source)
    if path is not None:
        candidate = Path(path).resolve()
        try:
            common = os.path.commonpath([os.path.normcase(str(candidate)), os.path.normcase(str(root))])
        except ValueError:
            common = ""
        if os.path.normcase(common) != os.path.normcase(str(root)):
            raise SourcesError(
                "sources: path '{}' is outside source root '{}'; pass a file under the "
                "configured '{}' folder".format(path, root, source)
            )
        if not candidate.is_file():
            raise SourcesError("sources: file '{}' does not exist".format(path))
        if candidate.suffix.lower() not in MEDIA_EXTENSIONS:
            raise SourcesError(
                "sources: file '{}' is not a media file; supported suffixes are {}".format(
                    path, ", ".join(sorted(MEDIA_EXTENSIONS))
                )
            )
        if not _is_stable(candidate, stability_wait):
            raise SourcesError(
                "sources: file '{}' is still being written (size changed during the {}s "
                "stability check); wait until the writer finishes and retry".format(
                    path, stability_wait
                )
            )
        selected = [candidate]
        skipped = []
    else:
        listing = list_source_assets(source, since=since, stability_wait=stability_wait)
        selected = [Path(item["path"]) for item in listing["assets"]]
        skipped = listing["skipped"]

    imported = []
    records = []
    for file in selected:
        meta = _read_sidecar(file)
        entry = _register_asset(source, file)
        asset_id = entry.get("asset_id") or entry.get("sha256")
        if not asset_id:
            raise SourcesError(
                "sources: register_asset returned no asset_id for '{}'; check "
                "project/assets.py register_asset".format(file)
            )
        sidecar = _sidecar_path(file)
        records.append({
            "asset_id": asset_id,
            "source": source,
            "source_path": str(file),
            "sidecar": str(sidecar) if sidecar.is_file() else None,
            "prompt": meta["prompt"],
            "seed": meta["seed"],
            "model": meta["model"],
            "imported_at": datetime.now(timezone.utc).isoformat(),
        })
        imported.append({
            "asset_id": asset_id,
            "path": str(file),
            "source": source,
            "prompt": meta["prompt"],
            "seed": meta["seed"],
            "model": meta["model"],
        })
    if records:
        _write_provenance(records)
    return {"source": source, "root": str(root), "count": len(imported), "imported": imported, "skipped": skipped}