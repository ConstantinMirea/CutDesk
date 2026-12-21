"""A1759: visual tools for the CutDesk MCP server (LUTs, colour adjustment).

Handlers lazily import ``visual.color`` inside their bodies, so this module
never imports ffmpeg or mcp-video at import time. Every handler returns
``{"result": structured object, "note": short human-readable sentence}``;
on failure the error message names what to fix.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _apply_lut(args: Job) -> Job:
    from visual import color

    project_id = str(_require(args, "project_id", "apply_lut"))
    lut_name = str(_require(args, "lut_name", "apply_lut"))
    target = str(args.get("target", "clip"))
    if _dry(args):
        return _dry_run_result(
            "apply_lut",
            {"project_id": project_id, "lut_name": lut_name, "target": target},
            "LUT '{}' would be applied to the {} before the logo overlay".format(lut_name, target),
        )
    path = color.find_lut(lut_name)
    filter_text = color.apply_lut({"project_id": project_id, "target": target}, lut_name)
    fmt = color.lut_format(path)
    return {
        "result": {
            "project_id": project_id,
            "lut_name": lut_name,
            "lut_path": str(path),
            "lut_format": fmt,
            "target": target,
            "filter": filter_text,
        },
        "note": "LUT '{}' ({} format) applied to the {} of project '{}'.".format(
            lut_name, fmt, target, project_id
        ),
    }


def _adjust_color(args: Job) -> Job:
    from visual import color

    project_id = str(_require(args, "project_id", "adjust_color"))
    exposure = float(args.get("exposure", 0.0))
    contrast = float(args.get("contrast", 1.0))
    saturation = float(args.get("saturation", 1.0))
    temperature = float(args.get("temperature", 6500.0))
    values = {
        "project_id": project_id,
        "exposure": exposure,
        "contrast": contrast,
        "saturation": saturation,
        "temperature": temperature,
    }
    if _dry(args):
        return _dry_run_result(
            "adjust_color",
            dict(values),
            "colour adjustment (exposure={}, contrast={}, saturation={}, temperature={}) would be applied to project '{}'".format(
                exposure, contrast, saturation, temperature, project_id
            ),
        )
    filter_text = color.adjust(
        exposure=exposure, contrast=contrast, saturation=saturation, temperature=temperature
    )
    result = dict(values)
    result["filter"] = filter_text
    return {
        "result": result,
        "note": "Colour adjustment applied to project '{}': {}.".format(project_id, filter_text),
    }


def register(registry) -> None:
    """Register the 2 visual tools on *registry*."""
    registry.add(
        "apply_lut",
        "Apply a .cube LUT to a project's video before the logo overlay.",
        _schema(
            {
                "project_id": {"type": "string"},
                "lut_name": {"type": "string"},
                "target": {"type": "string", "enum": ["clip", "track"], "default": "clip"},
            },
            ["project_id", "lut_name"],
        ),
        _apply_lut,
        write=True,
    )
    registry.add(
        "adjust_color",
        "Adjust a project's video exposure, contrast, saturation and colour temperature.",
        _schema(
            {
                "project_id": {"type": "string"},
                "exposure": {"type": "number", "default": 0.0},
                "contrast": {"type": "number", "default": 1.0},
                "saturation": {"type": "number", "default": 1.0},
                "temperature": {"type": "number", "default": 6500.0},
            },
            ["project_id"],
        ),
        _adjust_color,
        write=True,
    )
    _sync_aggregator_write_tools(registry)


def _sync_aggregator_write_tools(registry) -> None:
    """Refresh ``cutdesk_mcp.tools.WRITE_TOOLS`` after this domain registers.

    The aggregator freezes WRITE_TOOLS at import time and the earlier media
    domain refreshes it during its own register(), before these tools exist;
    refresh again here from the schemas that carry the dry_run flag.
    """
    import sys

    aggregator = sys.modules.get("cutdesk_mcp.tools")
    if aggregator is None:
        return
    write_names = frozenset(
        name
        for name, (schema, _handler) in registry.tools.items()
        if "dry_run" in schema.get("properties", {})
    )
    if write_names != getattr(aggregator, "WRITE_TOOLS", None):
        aggregator.WRITE_TOOLS = write_names
