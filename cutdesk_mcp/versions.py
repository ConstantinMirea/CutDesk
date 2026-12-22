"""A1921: MCP schema versioning for the CutDesk streamable-HTTP transport.

Clients select a schema version with ``/mcp?schema=v2`` or the
``X-CutDesk-Schema`` header (header wins, then query, then the ``v1``
default). ``v1`` is the frozen contract captured in
``tests/fixtures/mcp_v1_schemas.json``; ``v2`` is additive: tool
descriptions gain a `` [schema v2]`` note and every ``inputSchema``
carries ``"x-cutdesk-schema": "v2"``. Version selection and adaptation
are pure helpers so the transport stays a thin wire layer.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

DEFAULT_SCHEMA_VERSION = "v1"
SUPPORTED_SCHEMA_VERSIONS = ("v1", "v2")


class UnknownSchemaVersion(ValueError):
    """Raised when a requested schema version is not supported."""


def _supported_list() -> str:
    return ", ".join(SUPPORTED_SCHEMA_VERSIONS)


def normalize_schema_version(value=None) -> str:
    """Normalize a raw version value; blank means the default ``v1``."""
    if value is None:
        return DEFAULT_SCHEMA_VERSION
    if not isinstance(value, str):
        raise UnknownSchemaVersion(
            "unsupported schema version '{}'; supported versions: {}".format(
                value, _supported_list()))
    normalized = value.strip().lower()
    if not normalized:
        return DEFAULT_SCHEMA_VERSION
    if normalized not in SUPPORTED_SCHEMA_VERSIONS:
        raise UnknownSchemaVersion(
            "unsupported schema version '{}'; supported versions: {}".format(
                value, _supported_list()))
    return normalized


def select_schema_version(query_value=None, header_value=None) -> str:
    """Pick a schema version: header wins over query, then the default."""
    for candidate in (header_value, query_value):
        if isinstance(candidate, str) and candidate.strip():
            return normalize_schema_version(candidate)
        if candidate is not None and not isinstance(candidate, str):
            return normalize_schema_version(candidate)
    return DEFAULT_SCHEMA_VERSION


def snapshot_v1_schemas(registry=None) -> Dict[str, Any]:
    """Frozen v1 snapshot of the live registry, keyed by sorted tool name."""
    if registry is None:
        from cutdesk_mcp import tools as tools_module
        registry = tools_module.TOOLS
    tools: Dict[str, Any] = {}
    for name in sorted(registry):
        schema, _handler = registry[name]
        input_schema = dict(schema)
        input_schema.setdefault("type", "object")
        tools[name] = {
            "description": schema.get("description", ""),
            "inputSchema": input_schema,
        }
    return {"schemaVersion": "v1", "tools": tools}


def adapt_tools_list(result: Dict[str, Any], schema_version) -> Dict[str, Any]:
    """Adapt a v1 ``tools/list`` result to the requested schema version.

    ``v1`` returns ``result`` unchanged. ``v2`` returns a new result
    whose tool descriptions end with ``" [schema v2]"`` and whose
    ``inputSchema`` dicts carry ``"x-cutdesk-schema": "v2"``.
    """
    version = normalize_schema_version(schema_version)
    if version == "v1":
        return result
    if version == "v2":
        adapted_tools = []
        for tool in result.get("tools", []):
            input_schema = dict(tool.get("inputSchema", {}))
            input_schema["x-cutdesk-schema"] = "v2"
            adapted = dict(tool)
            adapted["description"] = "{} [schema v2]".format(
                tool.get("description", ""))
            adapted["inputSchema"] = input_schema
            adapted_tools.append(adapted)
        return {"tools": adapted_tools}
    # Unreachable: normalize_schema_version rejects unsupported versions.
    raise UnknownSchemaVersion(
        "unsupported schema version '{}'; supported versions: {}".format(
            schema_version, _supported_list()))
