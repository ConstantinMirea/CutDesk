"""A1751: export tool for the CutDesk MCP server.

Registers a single write tool, ``export``, which lazily imports
``engine.export`` only for real (non-dry-run) calls.
"""

from __future__ import annotations

from mcp.tools_core import _dry, _dry_run_result, _require, _schema


def _export(args):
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


def register(registry) -> None:
    """Register the export tool on *registry* (a mcp.tools._ToolRegistry)."""
    registry.add(
        "export",
        "Export a rendered file to a local folder, a UNC share or a Google Drive sync folder.",
        _schema(
            {
                "source": {"type": "string"},
                "dest": {"type": "string"},
                "target": {"type": "string", "default": "local",
                           "enum": ["local", "share", "gdrive"]},
                "overwrite": {"type": "boolean", "default": False},
                "render_json": {"type": "string"},
            },
            ["source", "dest"],
        ),
        _export,
        write=True,
    )
