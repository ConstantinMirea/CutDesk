"""A1764: read-only MCP resources and mirror tools.

Six resources are served over JSON-RPC ``resources/list`` and
``resources/read`` (wired in cutdesk_mcp/transport.py) and mirrored by five
read-only tools. The projects resource is already mirrored by the existing
``list_projects`` tool, so no duplicate is registered here. Core modules are
imported lazily inside the handlers, matching cutdesk_mcp/tools.py, so this
module imports cleanly without any core package present.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

RESOURCE_URIS = (
    "cutdesk://projects",
    "cutdesk://presets",
    "cutdesk://fonts",
    "cutdesk://luts",
    "cutdesk://templates",
    "cutdesk://brand-kit",
)

_DESCRIPTIONS = {
    "cutdesk://projects": "CutDesk project names available on disk.",
    "cutdesk://presets": "Output preset names from presets.platforms.PLATFORMS.",
    "cutdesk://fonts": "Font file names in the brand kit fonts folder.",
    "cutdesk://luts": "LUT (.cube) file names under [resources] lut_dirs.",
    "cutdesk://templates": "Template manifest names under [resources] template_dirs.",
    "cutdesk://brand-kit": "Sanitised brand kit (name, url, colors, font names, logo keys).",
}

_BRAND_KIT_ERROR = (
    "Brand kit unavailable: {reason}; set brand_manifest in config.local.toml "
    "to a readable brand.json"
)


def list_resources() -> List[Dict[str, Any]]:
    """Return one descriptor per URI in RESOURCE_URIS order."""
    return [
        {
            "uri": uri,
            "name": uri.rsplit("://", 1)[-1],
            "description": _DESCRIPTIONS[uri],
            "mimeType": "application/json",
        }
        for uri in RESOURCE_URIS
    ]


def _font_names(value: Any) -> List[str]:
    """Reduce a manifest ``fonts`` value to sorted file names only."""
    names = set()
    entries: List[Any] = []
    if isinstance(value, dict):
        entries = list(value.values())
    elif isinstance(value, (list, tuple)):
        entries = list(value)
    elif isinstance(value, str):
        entries = [value]
    for entry in entries:
        if isinstance(entry, dict):
            for key in ("file", "path", "filename", "name"):
                if isinstance(entry.get(key), str) and entry[key]:
                    names.add(Path(entry[key]).name)
                    break
        elif isinstance(entry, str) and entry:
            names.add(Path(entry).name)
    return sorted(names)


def _load_brand_manifest() -> Dict[str, Any]:
    """Load the brand manifest, raising ValueError when unavailable."""
    try:
        import visual.overlay

        manifest = visual.overlay.load_brand_manifest()
    except Exception as error:
        raise ValueError(_BRAND_KIT_ERROR.format(reason=error)) from error
    if not isinstance(manifest, dict):
        raise ValueError(
            _BRAND_KIT_ERROR.format(reason="no brand manifest is configured")
        )
    return manifest


def sanitize_brand_kit(manifest: dict) -> dict:
    """Return only name, url, colors, font file names and logo keys."""
    if not isinstance(manifest, dict):
        raise ValueError(
            _BRAND_KIT_ERROR.format(reason="no brand manifest is configured")
        )
    colors = manifest.get("colors")
    if not isinstance(colors, dict):
        colors = {}
    logos = manifest.get("logos")
    if isinstance(logos, dict):
        logo_keys = sorted(str(key) for key in logos)
    elif isinstance(logos, (list, tuple)):
        logo_keys = sorted(str(key) for key in logos)
    else:
        logo_keys = []
    clean = {
        "name": str(manifest.get("name") or ""),
        "url": str(manifest.get("url") or ""),
        "colors": dict(colors),
        "fonts": _font_names(manifest.get("fonts")),
        "logos": logo_keys,
    }
    return clean


def _resource_config() -> Dict[str, Any]:
    try:
        from engine import config

        value = config.get_config()
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _files_under_dirs(key: str, pattern: str) -> List[str]:
    """Sorted file names directly inside each [resources] dir for *key*."""
    resources = _resource_config().get("resources", {})
    if not isinstance(resources, dict):
        return []
    dirs = resources.get(key) or []
    if isinstance(dirs, (str, Path)):
        dirs = [dirs]
    names = set()
    for entry in dirs:
        directory = Path(str(entry))
        if not directory.is_dir():
            continue
        for path in directory.glob(pattern):
            if path.is_file():
                names.add(path.name)
    return sorted(names)


def _read_fonts() -> List[str]:
    try:
        manifest = _load_brand_manifest()
    except ValueError:
        return []
    names = _font_names(manifest.get("fonts"))
    if names:
        return names
    kit_path = manifest.get("kit_path")
    if isinstance(kit_path, str) and kit_path:
        fonts_dir = Path(kit_path) / "fonts"
        if fonts_dir.is_dir():
            return sorted(
                path.name for path in fonts_dir.iterdir() if path.is_file()
            )
    return []


def read_resource(uri: str) -> Any:
    """Return the payload for exactly one of the six known URIs."""
    if uri == "cutdesk://projects":
        from project import store

        return store.list_projects()
    if uri == "cutdesk://presets":
        from presets import platforms

        return sorted(platforms.PLATFORMS)
    if uri == "cutdesk://fonts":
        return _read_fonts()
    if uri == "cutdesk://luts":
        return _files_under_dirs("lut_dirs", "*.cube")
    if uri == "cutdesk://templates":
        return _files_under_dirs("template_dirs", "*.json")
    if uri == "cutdesk://brand-kit":
        return sanitize_brand_kit(_load_brand_manifest())
    raise ValueError(
        "Unknown resource URI '{}'; known resources are {}".format(
            uri, list(RESOURCE_URIS)
        )
    )


def _make_handler(uri: str):
    def handler(arguments: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "result": read_resource(uri),
            "note": "Read-only mirror of the {} resource.".format(uri),
        }

    return handler


_MIRROR_TOOLS = (
    ("list_presets", "List the output preset names (cutdesk://presets).",
     "cutdesk://presets"),
    ("list_fonts", "List the brand kit font file names (cutdesk://fonts).",
     "cutdesk://fonts"),
    ("list_luts", "List the available LUT file names (cutdesk://luts).",
     "cutdesk://luts"),
    ("list_templates", "List the available template manifests (cutdesk://templates).",
     "cutdesk://templates"),
    ("list_brand_kit", "Return the sanitised brand kit (cutdesk://brand-kit).",
     "cutdesk://brand-kit"),
)


def register(registry) -> None:
    """Register the five read-only mirror tools, skipping existing names."""
    existing = getattr(registry, "tools", None)
    for name, description, uri in _MIRROR_TOOLS:
        if isinstance(existing, dict) and name in existing:
            continue
        try:
            registry.add(name, description, {"type": "object", "properties": {}},
                         _make_handler(uri))
        except ValueError as error:
            if "duplicate tool name" in str(error):
                continue
            raise
