"""A1749: the CutDesk asset registry - import, allow-list and resolve media.

The registry lives at ``<work_dir>/assets/index.json``: a JSON object mapping
a 64-hex sha256 asset id to ``{"path": ..., "probe": ..., "loudness": ...
(only when measured), "imported_at": ..., "imported_by": ...}``. Writes are
atomic (index.json.tmp then os.replace, the same pattern as project/store.py).
Imported originals are only ever read (hashing and probing), never written.

The path allow-list is engine.config.media_roots() plus the work dir; a file
outside those roots is refused with an error naming the roots and the
``[paths] media_roots`` config key.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from engine import config


def _sha256_of(path: Path) -> str:
    """Stream the file's bytes through SHA-256 (read-only; never opened for writing)."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _allowed_roots(work_dir=None) -> List[str]:
    """The allow-list: engine.config.media_roots() plus the work dir.

    The configured spelling is preserved so the rejection message can be
    copied straight into config.local.toml; comparison is case-insensitive.
    """
    roots: List[str] = []
    seen: set = set()
    for root in list(config.media_roots()) + [str(config.work_dir() if work_dir is None else work_dir)]:
        key = os.path.normcase(str(root))
        if key in seen:
            continue
        seen.add(key)
        roots.append(str(root))
    return roots


def _is_within(candidate: str, root: str) -> bool:
    """True when *candidate* sits inside *root* (case-insensitive on Windows).

    Both sides are normalised before commonpath: ntpath.commonpath refuses to
    mix "C:\\..." with "c:\\..." and would otherwise reject every asset.
    """
    try:
        common = os.path.commonpath([os.path.normcase(candidate), os.path.normcase(root)])
        return os.path.normcase(common) == os.path.normcase(os.path.normpath(root))
    except ValueError:
        return False


def check_allowed_path(path, work_dir=None) -> str:
    """Return the resolved path; raise ValueError when missing or outside the roots."""
    candidate = os.path.realpath(os.path.expanduser(str(path)))
    if not os.path.isfile(candidate):
        raise ValueError(f"asset path '{path}' does not exist")
    roots = _allowed_roots(work_dir)
    for root in roots:
        if _is_within(candidate, root):
            return candidate
    # The roots are listed as plain text, not as a list repr: a repr would
    # double every backslash on Windows so the raw allowed-root path (and any
    # UNC spelling copied into config.local.toml) would not be findable in the
    # message by the user or by the tests.
    roots_text = "; ".join(roots)
    raise ValueError(
        f"import_asset: path '{path}' is outside the allowed media roots "
        f"{roots_text}; add its folder to [paths] media_roots in config.local.toml"
    )


def _index_path(work_dir=None) -> Path:
    root = Path(str(config.work_dir() if work_dir is None else work_dir)).resolve()
    folder = root / "assets"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "index.json"


def _entry_is_valid(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("path"), str)
        and isinstance(entry.get("probe"), dict)
        and isinstance(entry.get("probe", {}).get("sha256"), str)
    )


def _load_index(index_file: Path) -> Dict[str, dict]:
    """Return the registry dict; a corrupt index is backed up and emptied."""
    try:
        with index_file.open(encoding="utf-8") as index_source:
            raw = json.load(index_source)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        raw = None
    if not isinstance(raw, dict) or not all(_entry_is_valid(entry) for entry in raw.values()):
        if index_file.exists():
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            os.replace(index_file, index_file.with_name(f"index.json.corrupt-{stamp}"))
        return {}
    return raw


def registry_path(work_dir=None) -> Path:
    """Path of ``<work_dir>/assets/index.json`` (never creates the folder)."""
    root = Path(str(config.work_dir() if work_dir is None else work_dir)).resolve()
    return root / "assets" / "index.json"


def load_registry(work_dir=None) -> Dict[str, dict]:
    """A1826: return the asset registry {asset_id: entry} for *work_dir*.

    The render path uses this to resolve a project's clip ``asset_ref`` ids:
    project JSON only stores the ids, the registry is the source of truth for
    each asset's path and probe. A missing index is an empty registry; the
    folder is not created (rendering never writes the registry).
    """
    return _load_index(registry_path(work_dir))


def _save_index(index: Dict[str, dict], index_file: Path) -> None:
    """Atomic write: index.json.tmp in the same folder, then os.replace onto it."""
    temporary = index_file.with_name(index_file.name + ".tmp")
    temporary.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, index_file)


def register_asset(path, measure_loudness: bool = False, imported_by: str = "mcp", work_dir=None) -> dict:
    """Check, probe and register *path*; return the stored entry plus asset_id.

    The allow-list check runs before any probe so raw ffprobe or OS error text
    never reaches the caller. The same sha256 at a new allowed path updates
    entry["path"]; the same sha256 at the same path is idempotent.
    """
    from engine import probe

    resolved = check_allowed_path(path, work_dir)
    meta = probe.probe_asset(resolved)
    asset_id = meta["sha256"]

    index_file = _index_path(work_dir)
    index = _load_index(index_file)
    entry = index.get(asset_id)
    if entry is not None and entry.get("path") == resolved:
        pass  # same sha at the same path: idempotent, keep imported_at
    elif entry is not None:
        # Same sha at a new allowed path: update the recorded path, keep
        # imported_at and record the new imported_by.
        entry["path"] = resolved
        entry["probe"] = meta
        entry["imported_by"] = imported_by
    else:
        index[asset_id] = {
            "path": resolved,
            "probe": meta,
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "imported_by": imported_by,
        }
    entry = index[asset_id]
    entry.pop("loudness", None)
    if measure_loudness:
        from audio import loudness as loudness_module

        entry["loudness"] = loudness_module.measure_loudness(resolved)
    _save_index(index, index_file)

    result = dict(entry)
    result["asset_id"] = asset_id
    return result


def _entry_or_raise(asset_id: str, index: Dict[str, dict]) -> dict:
    if asset_id not in index:
        raise ValueError(f"unknown asset_id '{asset_id}'; run the list_assets tool")
    return index[asset_id]


def resolve_asset_path(asset_id: str, work_dir=None) -> str:
    """Return the recorded file path; re-hash it and refuse when it changed."""
    index = _load_index(_index_path(work_dir))
    entry = _entry_or_raise(asset_id, index)
    recorded = entry["path"]
    if not os.path.isfile(recorded):
        raise ValueError(
            f"asset '{asset_id}' at '{recorded}' changed since import; "
            "the file is missing - re-import the file"
        )
    current = _sha256_of(Path(recorded))
    if current != asset_id:
        raise ValueError(
            f"asset '{asset_id}' at '{recorded}' changed since import; re-import the file"
        )
    return recorded


def _summary(asset_id: str, entry: dict) -> dict:
    probe = entry.get("probe", {})
    return {
        "asset_id": asset_id,
        "path": entry.get("path"),
        "duration": probe.get("duration"),
        "fps": probe.get("fps"),
        "resolution": "{}x{}".format(probe.get("width"), probe.get("height")),
        "has_audio": probe.get("audio_channels") is not None,
        "loudness": "loudness" in entry,
        "imported_at": entry.get("imported_at"),
        "imported_by": entry.get("imported_by"),
    }


def list_assets(filter: str = "", work_dir=None) -> List[dict]:
    """Return one summary per registered asset whose path contains *filter*."""
    index = _load_index(_index_path(work_dir))
    needle = str(filter).lower()
    summaries = []
    for asset_id, entry in index.items():
        if needle and needle not in str(entry.get("path", "")).lower():
            continue
        summaries.append(_summary(asset_id, entry))
    return summaries


def get_asset_info(asset_id: str, work_dir=None) -> dict:
    """Return the full registry entry for *asset_id*, plus asset_id."""
    index = _load_index(_index_path(work_dir))
    entry = _entry_or_raise(asset_id, index)
    result = dict(entry)
    result["asset_id"] = asset_id
    return result


def _is_hex64(ref: str) -> bool:
    """True when *ref* is a 64-hex asset id rather than a file path."""
    return len(ref) == 64 and all(char in "0123456789abcdefABCDEF" for char in ref)


def _has_audio(entry: dict) -> bool:
    """True when the registry probe for *entry* recorded an audio stream."""
    probe = entry.get("probe", {}) if isinstance(entry, dict) else {}
    codec = probe.get("audio_codec")
    channels = probe.get("audio_channels")
    if isinstance(codec, str) and codec:
        return True
    return isinstance(channels, int) and channels > 0


def resolve_project_media(
    project_id: str,
    asset_id: str = None,
    track_kinds: Tuple[str, ...] = ("voice", "video"),
    require_audio: bool = False,
    work_dir=None,
) -> str:
    """Resolve a media file path for *project_id* (or *asset_id*), never the id.

    Project clips are walked in order; the first clip on a track whose kind is
    in *track_kinds* wins. When *require_audio* is True a clip whose registry
    probe has no audio stream is skipped.
    """
    if asset_id:
        return resolve_asset_path(asset_id, work_dir)
    from project import store

    index = _load_index(_index_path(work_dir))
    project = store.open_project(project_id, work_dir)
    for track in project.get("tracks", []):
        if track.get("kind") not in track_kinds:
            continue
        for clip in track.get("clips", []):
            ref = str(clip.get("asset_ref", ""))
            if not ref:
                continue
            if _is_hex64(ref):
                entry = index.get(ref)
                if entry is None:
                    # Not in the registry: say what to fix instead of crashing.
                    continue
                if require_audio and not _has_audio(entry):
                    continue
                return resolve_asset_path(ref, work_dir)
            candidate = os.path.realpath(os.path.expanduser(ref))
            if os.path.isfile(candidate):
                return candidate
    if require_audio:
        raise ValueError(
            f"loudness: project '{project_id}' has no audio clip; add_clip on an audio or "
            "voice track with an imported audio asset_id, or pass asset_id"
        )
    raise ValueError(
        f"transcribe_caption: project '{project_id}' has no voice or video clip; "
        "add_clip on a voice or video track or pass asset_id"
    )