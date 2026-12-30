"""Pure data helpers for CutDesk project edit decision lists."""

from __future__ import annotations

from datetime import datetime, timezone
import json

PROJECT_SCHEMA_VERSION = 1

RENDER_SETTING_KEYS = ("overlay", "duck", "loudness", "captions", "fit", "ass_path", "logo", "ken_burns", "cleanup", "text", "layout", "waveform")

_PROJECT_KEYS = ("name", "preset", "version", "created_at", "tracks", "overlays", "asset_refs", "schema_version", "render_settings")
_TRACK_KEYS = ("track_id", "kind", "clips")
_CLIP_KEYS = ("clip_id", "asset_ref", "src_in", "src_out", "tl_in", "tl_out")
_OVERLAY_KEYS = ("overlay_id", "asset_ref", "in", "out", "transform")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require(mapping: dict, keys: tuple[str, ...], context: str) -> None:
    for key in keys:
        if key not in mapping:
            raise ValueError(f"Missing required {context} key: {key}")


def _record_asset_ref(project: dict, asset_ref: str) -> None:
    if asset_ref not in project["asset_refs"]:
        project["asset_refs"].append(asset_ref)


def new_project(name: str, preset: str) -> dict:
    """Create a version-one project represented entirely as JSON-safe data."""
    return {
        "name": name,
        "preset": preset,
        "version": PROJECT_SCHEMA_VERSION,
        "created_at": _utc_now(),
        "tracks": [],
        "overlays": [],
        "asset_refs": [],
        "schema_version": PROJECT_SCHEMA_VERSION,
        "render_settings": {},
    }


def add_track(project: dict, track_id: str, kind: str) -> dict:
    project["tracks"].append({"track_id": track_id, "kind": kind, "clips": []})
    return project


def add_clip(project: dict, track_id: str, clip: dict) -> dict:
    _require(clip, _CLIP_KEYS, "clip")
    for track in project["tracks"]:
        if track["track_id"] == track_id:
            track["clips"].append({key: clip[key] for key in _CLIP_KEYS})
            _record_asset_ref(project, clip["asset_ref"])
            return project
    raise ValueError(f"Unknown track_id: {track_id}")


def add_overlay(project: dict, overlay: dict) -> dict:
    _require(overlay, _OVERLAY_KEYS, "overlay")
    project["overlays"].append({key: overlay[key] for key in _OVERLAY_KEYS})
    _record_asset_ref(project, overlay["asset_ref"])
    return project


def migrate_project(project: dict) -> dict:
    """Migrate a legacy project dict to the current schema in place.

    Overlay ``asset_ref`` values are imported asset ids: they are preserved
    unchanged (never replaced with file paths) and recorded in ``asset_refs``
    so save/reopen round-trips keep the registry lookup working.
    """
    if "schema_version" not in project:
        project["schema_version"] = PROJECT_SCHEMA_VERSION
    if "render_settings" not in project:
        project["render_settings"] = {}
    if "asset_refs" not in project or not isinstance(project["asset_refs"], list):
        project["asset_refs"] = []
    for overlay in project.get("overlays") or []:
        if isinstance(overlay, dict) and overlay.get("asset_ref"):
            _record_asset_ref(project, overlay["asset_ref"])
    return project


def validate_project(project: dict) -> None:
    """Raise ValueError if the project is structurally incomplete or has negative durations."""
    _require(project, _PROJECT_KEYS, "project")
    if not isinstance(project["render_settings"], dict):
        raise ValueError("render_settings must be a dict")
    for key in project["render_settings"]:
        if key not in RENDER_SETTING_KEYS:
            raise ValueError(
                ("Unknown render_settings key: {}; allowed keys: " + ", ".join(RENDER_SETTING_KEYS)).format(key)
            )
    for track in project["tracks"]:
        _require(track, _TRACK_KEYS, "track")
        for clip in track["clips"]:
            _require(clip, _CLIP_KEYS, "clip")
            if clip["src_out"] - clip["src_in"] < 0:
                raise ValueError("Clip source duration cannot be negative")
            if clip["tl_out"] - clip["tl_in"] < 0:
                raise ValueError("Clip timeline duration cannot be negative")
    for overlay in project["overlays"]:
        _require(overlay, _OVERLAY_KEYS, "overlay")
        if overlay["out"] - overlay["in"] < 0:
            raise ValueError("Overlay duration cannot be negative")


def canonical_json(project: dict) -> str:
    return json.dumps(project, sort_keys=True, indent=2)


def bump_version(project: dict) -> dict:
    project["version"] += 1
    return project
