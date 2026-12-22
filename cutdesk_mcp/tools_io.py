"""A1751: I/O tools for the CutDesk MCP server (export targets).

Registers one write tool, ``export``, backed lazily by :mod:`engine.export`
so this module never imports the export machinery at import time. The
handler follows the shared cutdesk_mcp.tools_core helpers, exactly like the
other domain modules. A1914 added the ``publish`` write tool, backed lazily
by :mod:`engine.publish` and following the same handler pattern as ``export``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _export(args: Job) -> Job:
    source = str(_require(args, "source", "export"))
    dest = str(_require(args, "dest", "export"))
    target = str(args.get("target", "local"))
    overwrite = bool(args.get("overwrite", False))
    render_json = args.get("render_json")
    if _dry(args):
        return _dry_run_result(
            "export",
            {"source": source, "dest": dest, "target": target, "overwrite": overwrite},
            f"file would be exported to '{dest}' with target '{target}'",
        )
    from engine import export as export_module

    return {
        "result": export_module.export(
            source, dest, target=target, overwrite=overwrite, render_json=render_json
        ),
        "note": f"Exported '{source}' to '{dest}' (target '{target}').",
    }


def _export_otio(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "export_otio"))
    path = str(_require(args, "path", "export_otio"))
    fps = args.get("fps")
    if _dry(args):
        return _dry_run_result(
            "export_otio",
            {"project_id": project_id, "path": path, "fps": fps},
            "project '{}' would be exported to OTIO at '{}'".format(project_id, path),
        )
    from project import store
    from engine import otio_export

    result = otio_export.export_otio(store.open_project(project_id), path, fps=fps)
    return {
        "result": result,
        "note": result["note"]
        + ("; warnings: " + "; ".join(result["warnings"]) if result["warnings"] else ""),
    }


def _list_source_assets(args: Job) -> Job:
    source = str(_require(args, "source", "list_source_assets"))
    since = args.get("since")
    from engine import sources as sources_module

    result = sources_module.list_source_assets(source, since=since)
    return {
        "result": result,
        "note": "Found {} asset(s) in source '{}'.".format(result["count"], source),
    }


def _import_from_source(args: Job) -> Job:
    source = str(_require(args, "source", "import_from_source"))
    path = args.get("path")
    since = args.get("since")
    if _dry(args):
        return _dry_run_result(
            "import_from_source",
            {"source": source, "path": path, "since": since},
            "assets from source '{}' would be registered with provenance".format(source),
        )
    from engine import sources as sources_module

    result = sources_module.import_from_source(source, path=path, since=since)
    return {
        "result": result,
        "note": "Imported {} asset(s) from source '{}'.".format(result["count"], source),
    }


def _publish(args: Job) -> Job:
    """A1914: submit a finished job to the Reelzy portal publish target.

    Follows the ``_export`` pattern, but live publish approval comes only
    from a stored approval record and the base URL only from config, so
    neither is accepted here; the dry-run flag is honoured before the
    engine module is imported.
    """
    if "base_url" in args:
        raise ValueError("base_url is not accepted; set reelzy.base_url in config")
    if "approved" in args or "require_approval" in args:
        raise ValueError("approved and require_approval are not accepted; the web approvals page decides")
    job_id = str(_require(args, "job_id", "publish"))
    target = str(args.get("target", "reelzy"))
    metadata = args.get("metadata") or {}
    dry_run = bool(args.get("dry_run", True))
    if _dry(args) or dry_run:
        return _dry_run_result(
            "publish",
            {"job_id": job_id, "target": target, "metadata": metadata},
            "job '{}' would be published to '{}'".format(job_id, target),
        )
    from engine import publish as publish_module

    result = publish_module.publish(
        job_id,
        target=target,
        metadata=metadata,
        dry_run=False,
    )
    return {"result": result, "note": result["note"]}


def register(registry) -> None:
    """Register the export tool on *registry* (a cutdesk_mcp.tools._ToolRegistry)."""
    registry.add(
        "export",
        "Export a rendered file to a local folder, a UNC share or a Google Drive sync folder.",
        _schema(
            {
                "source": {"type": "string"},
                "dest": {"type": "string"},
                "target": {
                    "type": "string",
                    "default": "local",
                    "enum": ["local", "share", "gdrive"],
                },
                "overwrite": {"type": "boolean", "default": False},
                "render_json": {"type": "string"},
            },
            ["source", "dest"],
        ),
        _export,
        write=True,
    )
    registry.add(
        "export_otio",
        "Export a CutDesk project timeline and markers to an OpenTimelineIO file.",
        _schema(
            {
                "project_id": {"type": "string"},
                "path": {"type": "string"},
                "fps": {"type": "number"},
                "dry_run": {"type": "boolean", "default": False},
            },
            ["project_id", "path"],
        ),
        _export_otio,
        write=True,
    )
    registry.add(
        "list_source_assets",
        "List media files in a configured asset source folder with their sidecar prompt, seed and model metadata.",
        _schema(
            {
                "source": {"type": "string", "enum": ["comfyui", "wan", "partshot"]},
                "since": {
                    "type": "string",
                    "description": "UTC ISO-8601 timestamp; only assets modified at or after it are listed.",
                },
            },
            ["source"],
        ),
        _list_source_assets,
        write=False,
    )
    registry.add(
        "import_from_source",
        "Register assets from a configured asset source in the CutDesk asset registry with provenance.",
        _schema(
            {
                "source": {"type": "string", "enum": ["comfyui", "wan", "partshot"]},
                "path": {
                    "type": "string",
                    "description": "A single file under the source root; omit to import every stable asset.",
                },
                "since": {
                    "type": "string",
                    "description": "UTC ISO-8601 timestamp; only assets modified at or after it are imported.",
                },
            },
            ["source"],
        ),
        _import_from_source,
        write=True,
    )
    registry.add(
        "publish",
        "Submit a finished job to the configured portal publish target (Reelzy 8b).",
        _schema(
            {
                "job_id": {"type": "string"},
                "target": {"type": "string", "default": "reelzy"},
                "metadata": {"type": "object", "default": {}},
                "dry_run": {"type": "boolean", "default": True},
            },
            ["job_id"],
        ),
        _publish,
        write=True,
    )
    # _ToolRegistry.add routes write-tool schemas through _with_dry_run,
    # which overwrites dry_run with default False; publish is dry-run by
    # default, so restore the default on the stored schema.
    registry.tools["publish"][0]["properties"]["dry_run"]["default"] = True
