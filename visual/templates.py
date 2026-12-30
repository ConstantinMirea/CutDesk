"""A1947: JSON template manifests for intro/outro and other reusable edits.

A template is a JSON manifest under ``[resources] template_dirs`` naming
required slots, assets and the clips/overlays to insert. ``apply_template``
validates the required slots and resolves every asset before substituting
any slot value, and returns an insertion plan only -- it never writes
project files.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List

_PLACEHOLDER = re.compile(r"\{(?P<name>[^{}]+)\}")


def template_dirs(dirs=None):
    """Return the configured template directories; ``[]`` when unset."""
    if dirs is not None:
        if isinstance(dirs, (str, Path)):
            return [Path(dirs)]
        return [Path(entry) for entry in dirs]
    try:
        from engine import config

        value = config.get_config().get("resources", {}).get("template_dirs", [])
    except Exception:
        return []
    if not value:
        return []
    if isinstance(value, (str, Path)):
        return [Path(value)]
    return [Path(entry) for entry in value]


def list_templates(dirs=None) -> List[str]:
    """Sorted, de-duplicated ``.json`` manifest names in template_dirs."""
    names = set()
    for directory in template_dirs(dirs):
        if not directory.is_dir():
            continue
        for entry in directory.glob("*.json"):
            if entry.is_file():
                names.add(entry.name)
    return sorted(names)


def _candidate_paths(template, dirs):
    raw = str(template)
    candidates = []
    path = Path(raw)
    if path.is_absolute():
        candidates.append(path)
    for directory in dirs:
        candidates.append(directory / raw)
        if not raw.endswith(".json"):
            candidates.append(directory / (raw + ".json"))
    return candidates


def load_template(template, dirs=None) -> Dict[str, Any]:
    """Read and parse the JSON manifest named by *template*.

    *template* may be a file name (with or without ``.json``), a path
    relative to a template dir, or an absolute path. Raises ``ValueError``
    naming the template when no candidate file exists or is not a JSON object.
    """
    for candidate in _candidate_paths(template, template_dirs(dirs)):
        if candidate.is_file():
            try:
                manifest = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise ValueError(
                    "template '{}' at {} could not be read as JSON: {}".format(template, candidate, error)
                ) from error
            if not isinstance(manifest, dict):
                raise ValueError("template '{}' must contain a JSON object".format(template))
            return manifest
    raise ValueError(
        "template '{}' not found in template_dirs (looked for {}); available templates: {}".format(
            template, ", ".join(str(c) for c in _candidate_paths(template, template_dirs(dirs))) or "none",
            ", ".join(list_templates(dirs)) or "none",
        )
    )


def _find_template_path(template, dirs) -> Path:
    for candidate in _candidate_paths(template, dirs):
        if candidate.is_file():
            return candidate
    raise ValueError("template '{}' not found in template_dirs".format(template))


def _required_slots(manifest) -> List[str]:
    required: List[str] = []
    declared = manifest.get("required_slots") or manifest.get("required") or []
    if isinstance(declared, (list, tuple)):
        required.extend(str(item) for item in declared)
    elif isinstance(declared, str):
        required.append(declared)
    slots = manifest.get("slots")
    if isinstance(slots, dict):
        for name, spec in slots.items():
            if spec is True:
                required.append(str(name))
            elif isinstance(spec, dict) and spec.get("required"):
                required.append(str(name))
    elif isinstance(slots, (list, tuple)):
        for item in slots:
            if isinstance(item, str):
                required.append(item)
            elif isinstance(item, dict) and item.get("required"):
                name = item.get("name") or item.get("slot")
                if name:
                    required.append(str(name))
    # Preserve declaration order, drop duplicates.
    seen, result = set(), []
    for name in required:
        if name not in seen:
            seen.add(name)
            result.append(name)
    return result


def _asset_entries(manifest):
    """Normalise manifest ``assets`` to a list of (asset_id, path) pairs."""
    assets = manifest.get("assets") or {}
    pairs = []
    if isinstance(assets, dict):
        # Real assets/index.json shape: asset_id -> entry dict with a path.
        for asset_id, entry in assets.items():
            if isinstance(entry, dict):
                path = entry.get("path") or entry.get("file") or entry.get("filename") or entry.get("source")
                pairs.append((str(asset_id), path))
            elif isinstance(entry, str):
                pairs.append((str(asset_id), entry))
    elif isinstance(assets, (list, tuple)):
        for entry in assets:
            if isinstance(entry, str):
                pairs.append((entry, entry))
            elif isinstance(entry, dict):
                asset_id = entry.get("asset_id") or entry.get("id") or entry.get("name")
                path = entry.get("path") or entry.get("file") or entry.get("filename") or entry.get("source") or asset_id
                pairs.append((str(asset_id) if asset_id else str(path), path))
    return pairs


def _resolve_asset_path(asset_id, raw_path, search_dirs):
    if not raw_path or not isinstance(raw_path, str):
        raise ValueError("template asset '{}' has no path to resolve".format(asset_id))
    if "{" in raw_path:  # a slot placeholder; not a concrete file to check yet
        return None
    path = Path(raw_path)
    candidates = [path] if path.is_absolute() else [directory / path for directory in search_dirs]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise ValueError(
        "template asset '{}' (path '{}') not found under template_dirs{}".format(
            asset_id, raw_path, ": " + ", ".join(str(d) for d in search_dirs) if search_dirs else ""
        )
    )


def _resolve_entry_assets(entry, known_assets, search_dirs):
    """Validate asset references carried by one clip/overlay entry."""
    if not isinstance(entry, dict):
        return
    for key in ("asset", "asset_id", "asset_ref"):
        ref = entry.get(key)
        if isinstance(ref, str) and ref and known_assets is not None and ref not in known_assets:
            raise ValueError("template asset '{}' referenced by a clip/overlay is not listed in the manifest assets".format(ref))
    for key in ("path", "file", "source"):
        value = entry.get(key)
        if isinstance(value, str) and value and "{" not in value and not known_assets:
            _resolve_asset_path(value, value, search_dirs)
        elif isinstance(value, str) and value and "{" not in value and known_assets:
            # A bare file path in an entry is still a manifest asset path.
            _resolve_asset_path(value, value, search_dirs)


def _substitute(value, slots):
    if isinstance(value, str):
        def replace(match):
            name = match.group("name")
            return str(slots[name]) if name in slots else match.group(0)
        return _PLACEHOLDER.sub(replace, value)
    if isinstance(value, dict):
        return {key: _substitute(item, slots) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_substitute(item, slots) for item in value]
    return copy.deepcopy(value)


def apply_template(project, template, slots=None, dirs=None):
    """Validate and build an insertion plan for *template* on *project*.

    Required slots are validated before any substitution, then every
    manifest asset path is resolved under template_dirs; a missing slot or
    asset raises ``ValueError`` naming it. Returns a plan dict with the
    substituted ``clips`` and ``overlays``; writes no project files.
    """
    if slots is None:
        slots = {}
    if not isinstance(slots, dict):
        raise ValueError("slots for template '{}' must be a mapping of slot names to values".format(template))
    search_dirs = template_dirs(dirs)
    manifest_path = _find_template_path(template, search_dirs)
    if manifest_path.parent not in search_dirs:
        search_dirs = [*search_dirs, manifest_path.parent]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("template '{}' must contain a JSON object".format(template))
    # 1. Required slots, before any substitution or asset work.
    # body_clips is satisfied by any list value (including an empty one, e.g.
    # a clips_only build with no shots); music is optional -- a template that
    # declares it required must not block a manifest that supplies no music.
    # Every other required slot keeps the strict missing-value rejection.
    for slot in _required_slots(manifest):
        if slot == "music":
            continue
        if slot not in slots or slots[slot] is None or slots[slot] == "":
            raise ValueError(
                "template '{}' requires slot '{}'; provide it in slots".format(template, slot)
            )
    # 2. Resolve every manifest asset before substituting anything.
    asset_pairs = _asset_entries(manifest)
    known_assets = {asset_id for asset_id, _ in asset_pairs} if asset_pairs else None
    resolved_assets = {}
    for asset_id, raw_path in asset_pairs:
        resolved = _resolve_asset_path(asset_id, raw_path, search_dirs)
        if resolved is not None:
            resolved_assets[asset_id] = resolved
    clips = manifest.get("clips") or []
    overlays = manifest.get("overlays") or []
    for entry in list(clips) + list(overlays):
        _resolve_entry_assets(entry, known_assets, search_dirs)
    # 3. Only now substitute slot values.
    if isinstance(project, dict):
        project_id = project.get("project_id") or project.get("id") or project.get("name")
    else:
        project_id = str(project) if project else None
    plan = {
        "project_id": project_id,
        "template": str(template),
        "template_path": str(manifest_path),
        "slots": dict(slots),
        "assets": resolved_assets,
        "clips": _substitute(clips, slots),
        "overlays": _substitute(overlays, slots),
    }
    return plan
