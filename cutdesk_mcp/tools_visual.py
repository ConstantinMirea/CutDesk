"""A1759: visual tools for the CutDesk MCP server (colour LUTs and adjustments).

Handlers lazily import visual.color inside their bodies, so this module never
imports ffmpeg or mcp-video at import time. Every handler returns
``{"result": <structured object>, "note": <short human-readable sentence>}``;
on failure the error message names what to fix.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _apply_lut(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "apply_lut"))
    lut_name = str(_require(args, "lut_name", "apply_lut"))
    target = str(args.get("target", "clip"))
    from visual import color

    if _dry(args):
        return _dry_run_result(
            "apply_lut",
            {"project_id": project_id, "lut_name": lut_name, "target": target},
            "LUT '{}' would be applied to the {} before the logo overlay".format(lut_name, target),
        )
    path = color.find_lut(lut_name)
    filt = color.apply_lut({"project_id": project_id, "target": target}, lut_name)
    fmt = color.lut_format(path)
    return {
        "result": {
            "project_id": project_id,
            "lut_name": lut_name,
            "lut_path": str(path),
            "lut_format": fmt,
            "target": target,
            "filter": filt,
        },
        "note": "Applied {} LUT '{}' to the {} of project '{}' before the logo overlay.".format(
            fmt, lut_name, target, project_id
        ),
    }


def _adjust_color(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "adjust_color"))
    exposure = float(args.get("exposure", 0.0))
    contrast = float(args.get("contrast", 1.0))
    saturation = float(args.get("saturation", 1.0))
    temperature = float(args.get("temperature", 6500.0))
    from visual import color

    if _dry(args):
        return _dry_run_result(
            "adjust_color",
            {
                "project_id": project_id,
                "exposure": exposure,
                "contrast": contrast,
                "saturation": saturation,
                "temperature": temperature,
            },
            "colour would be adjusted for project '{}' (exposure {}, contrast {}, "
            "saturation {}, temperature {})".format(
                project_id, exposure, contrast, saturation, temperature
            ),
        )
    filt = color.adjust(
        exposure=exposure, contrast=contrast, saturation=saturation, temperature=temperature
    )
    return {
        "result": {
            "project_id": project_id,
            "exposure": exposure,
            "contrast": contrast,
            "saturation": saturation,
            "temperature": temperature,
            "filter": filt,
        },
        "note": "Adjusted the colour of project '{}' (exposure {}, contrast {}, "
                "saturation {}, temperature {}).".format(
                    project_id, exposure, contrast, saturation, temperature
                ),
    }


def register(registry) -> None:
    """Register the 2 visual colour tools on *registry*."""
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
