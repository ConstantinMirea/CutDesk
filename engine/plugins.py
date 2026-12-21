"""A1767: the CutDesk plugin system.

A plugin is a folder outside the repo holding ``plugin.toml`` (keys name,
version, cutdesk_api) and ``plugin.py`` exposing ``register(api)``. Only
plugins whose manifest ``name`` is listed in the ``[plugins]`` ``enabled``
list load; every item the plugin registers is namespaced
``plugin.<plugin name>.<item name>``:

* tool full names go through ``cutdesk_mcp.tools._ToolRegistry.add`` so a
  tool name that is already in the registry rejects the whole plugin;
* compose stages, exporters and model roles land in the module dicts
  ``COMPOSE_STAGES``, ``EXPORTERS`` and ``MODEL_ROLES``.

Isolation is per plugin: any manifest, import or register failure logs a
warning and skips that plugin; the remaining plugins and the caller are never
stopped. Model roles resolve only through ``engine.models.get_model`` which
is imported lazily inside ``resolve_model_role`` - this module never imports
engine.models at module top and never loads a model directly.
"""

from __future__ import annotations

import importlib.util
import logging
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict

#: Server plugin API version; manifests must declare exactly this value.
CUTDESK_API = "1"

#: Manifest and entry file names inside a plugin folder.
MANIFEST_NAME = "plugin.toml"
ENTRY_NAME = "plugin.py"


class PluginError(ValueError):
    """Raised for a bad manifest, an incompatible plugin or a rejected item."""


@dataclass
class PluginRecord:
    """Book-keeping for one loaded plugin."""

    name: str
    version: str
    cutdesk_api: str
    path: Path
    tools: Dict[str, Any] = field(default_factory=dict)
    compose_stages: Dict[str, Callable] = field(default_factory=dict)
    exporters: Dict[str, Callable] = field(default_factory=dict)
    model_roles: Dict[str, dict] = field(default_factory=dict)


log = logging.getLogger("cutdesk.plugins")

#: Loaded plugins by plugin name; namespaced keys elsewhere in this module.
PLUGINS: Dict[str, PluginRecord] = {}
#: Namespaced "plugin.<plugin name>.<stage name>" -> compose stage callable.
COMPOSE_STAGES: Dict[str, Callable] = {}
#: Namespaced "plugin.<plugin name>.<exporter name>" -> exporter callable.
EXPORTERS: Dict[str, Callable] = {}
#: Namespaced "plugin.<plugin name>.<role name>" -> model role entry dict.
MODEL_ROLES: Dict[str, dict] = {}


def namespaced(plugin: str, item: str) -> str:
    """Full namespaced name for a plugin item: plugin.<plugin>.<item>."""
    return "plugin.{0}.{1}".format(plugin, item)


class _PluginAPI:
    """The object handed to a plugin's register(api); buffers registrations."""

    def __init__(self, plugin_name: str, registry: Any) -> None:
        self._plugin = plugin_name
        self._registry = registry
        # full name -> (description, schema, handler, write)
        self._tools: Dict[str, tuple] = {}
        self._compose_stages: Dict[str, Callable] = {}
        self._exporters: Dict[str, Callable] = {}
        self._model_roles: Dict[str, dict] = {}

    @property
    def plugin_name(self) -> str:
        return self._plugin

    def _full(self, item: str) -> str:
        return namespaced(self._plugin, item)

    def add_tool(self, name: str, description: str, schema: Dict[str, Any],
                  handler: Callable, write: bool = False) -> None:
        full = self._full(name)
        if full in self._tools:
            raise PluginError("duplicate plugin tool '{}'".format(full))
        self._tools[full] = (description, schema, handler, write)

    def add_compose_stage(self, name: str, func: Callable) -> None:
        full = self._full(name)
        if full in self._compose_stages:
            raise PluginError("duplicate plugin compose stage '{}'".format(full))
        self._compose_stages[full] = func

    def add_exporter(self, name: str, func: Callable) -> None:
        full = self._full(name)
        if full in self._exporters:
            raise PluginError("duplicate plugin exporter '{}'".format(full))
        self._exporters[full] = func

    def add_model_role(self, name: str, config: Dict[str, Any]) -> None:
        full = self._full(name)
        if full in self._model_roles:
            raise PluginError("duplicate plugin model role '{}'".format(full))
        self._model_roles[full] = {"role": name, "settings": dict(config)}


def _require_manifest_string(manifest: dict, key: str, path: Path) -> str:
    value = manifest.get(key)
    if not isinstance(value, str) or not value:
        raise PluginError(
            "plugin manifest '{}' requires name, version and cutdesk_api".format(path)
        )
    return value


def _load_plugin_module(name: str, entry_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("cutdesk_plugin_" + name, entry_path)
    if spec is None or spec.loader is None:
        raise PluginError("cannot import plugin entry '{}'".format(entry_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _commit_plugin(name: str, version: str, cutdesk_api: str, plugin_dir: Path,
                   registry: Any, api: _PluginAPI) -> None:
    """Publish a plugin's buffered registrations; reject the whole plugin on collision."""
    buffered_tools = api._tools
    for full_name in buffered_tools:
        if full_name in registry.tools:
            raise PluginError(
                "plugin tool '{}' collides with existing tool '{}'".format(full_name, full_name)
            )
    for full_name, (description, schema, handler, write) in buffered_tools.items():
        registry.add(full_name, description, schema, handler, write=write)
    record = PluginRecord(
        name=name,
        version=version,
        cutdesk_api=cutdesk_api,
        path=plugin_dir,
        tools=dict(buffered_tools),
        compose_stages=dict(api._compose_stages),
        exporters=dict(api._exporters),
        model_roles=dict(api._model_roles),
    )
    COMPOSE_STAGES.update(record.compose_stages)
    EXPORTERS.update(record.exporters)
    MODEL_ROLES.update(record.model_roles)
    PLUGINS[name] = record


def load_plugins(registry: Any, settings: dict | None = None) -> Dict[str, PluginRecord]:
    """Load the enabled plugins from the configured dirs into *registry*.

    Returns the loaded plugins by name. Reads ``[plugins]`` (keys ``dirs``
    and ``enabled``) from *settings* when given, else from the merged engine
    config. A missing/empty dirs or enabled list loads nothing.
    """
    PLUGINS.clear()
    COMPOSE_STAGES.clear()
    EXPORTERS.clear()
    MODEL_ROLES.clear()
    if settings is None:
        from engine.config import get_config
        settings = get_config()
    table = settings.get("plugins") or {}
    dirs = table.get("dirs") or []
    enabled = table.get("enabled") or []
    if not dirs or not enabled:
        return PLUGINS
    enabled_names = [str(item) for item in enabled]
    for dir_entry in dirs:
        base = Path(str(dir_entry))
        if not base.is_dir():
            continue
        for plugin_dir in sorted((entry for entry in base.iterdir() if entry.is_dir()),
                                 key=lambda entry: entry.name):
            manifest_path = plugin_dir / MANIFEST_NAME
            if not manifest_path.is_file():
                continue
            try:
                manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
                name = _require_manifest_string(manifest, "name", manifest_path)
                version = _require_manifest_string(manifest, "version", manifest_path)
                cutdesk_api = _require_manifest_string(manifest, "cutdesk_api", manifest_path)
                if cutdesk_api != CUTDESK_API:
                    raise PluginError(
                        "plugin '{}' requires cutdesk_api '{}', server API is '{}'".format(
                            name, cutdesk_api, CUTDESK_API)
                    )
                if name not in enabled_names:
                    continue
                if name in PLUGINS:
                    raise PluginError("duplicate plugin name '{}'".format(name))
                entry_path = plugin_dir / ENTRY_NAME
                module = _load_plugin_module(name, entry_path)
                register = getattr(module, "register", None)
                if not callable(register):
                    raise PluginError(
                        "plugin '{}' entry '{}' must expose a callable register(api)".format(
                            name, entry_path)
                    )
                api = _PluginAPI(name, registry)
                register(api)
                _commit_plugin(name, version, cutdesk_api, plugin_dir, registry, api)
            except Exception as exc:
                log.warning("plugin %s failed to load: %s", plugin_dir.name, exc)
                continue
    return PLUGINS


def resolve_model_role(full_name: str) -> Any:
    """Resolve a plugin model role through engine.models.get_model (lazy import)."""
    entry = MODEL_ROLES.get(full_name)
    if entry is None:
        raise PluginError("unknown plugin model role '{}'".format(full_name))
    import importlib

    models = importlib.import_module("engine.models")
    return models.get_model(entry["role"], settings=dict(entry["settings"]))


def get_compose_stage(full_name: str) -> Callable:
    """Return the plugin compose stage registered under *full_name*."""
    func = COMPOSE_STAGES.get(full_name)
    if func is None:
        raise PluginError("unknown plugin compose stage '{}'".format(full_name))
    return func


def get_exporter(full_name: str) -> Callable:
    """Return the plugin exporter registered under *full_name*."""
    func = EXPORTERS.get(full_name)
    if func is None:
        raise PluginError("unknown plugin exporter '{}'".format(full_name))
    return func
