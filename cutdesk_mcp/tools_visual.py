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


def _chroma_key(args: Job) -> Job:
    clip_path = str(_require(args, "clip_path", "chroma_key"))
    color = str(args.get("color", "#00FF00"))
    similarity = float(args.get("similarity", 0.01))
    blend = float(args.get("blend", 0.0))
    from visual import keying

    if _dry(args):
        return _dry_run_result(
            "chroma_key",
            {"clip_path": clip_path, "color": color, "similarity": similarity, "blend": blend},
            "chroma key would be applied to '{}' with color {}, similarity {} and blend {}".format(
                clip_path, color, similarity, blend
            ),
        )
    outcome = keying.chroma_key({"path": clip_path}, color=color, similarity=similarity, blend=blend)
    return {
        "result": outcome,
        "note": "Chroma-key filter built for '{}': {}. ".format(clip_path, outcome.get("filter", "")) + "Run the returned ffmpeg argv to key it.",
    }


def _remove_background(args: Job) -> Job:
    clip_path = str(_require(args, "clip_path", "remove_background"))
    from visual import keying

    if _dry(args):
        return _dry_run_result(
            "remove_background",
            {"clip_path": clip_path},
            "background removal would be queued for '{}' as an alpha job".format(clip_path),
        )
    outcome = keying.remove_background({"path": clip_path})
    return {
        "result": outcome,
        "note": "Queued alpha background-removal job {} for '{}' (provider {}).".format(
            outcome.get("job_id", ""), clip_path, outcome.get("provider", "")
        ),
    }


def _apply_template(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "apply_template"))
    template = str(_require(args, "template", "apply_template"))
    slots = args.get("slots", {})
    if not isinstance(slots, dict):
        raise ValueError("apply_template requires 'slots' to be an object mapping slot names to values")
    from visual import templates

    if _dry(args):
        return _dry_run_result(
            "apply_template",
            {"project_id": project_id, "template": template, "slots": slots},
            "template '{}' would be applied to project '{}' with slots {}".format(template, project_id, sorted(slots)),
        )
    plan = templates.apply_template({"project_id": project_id}, template, slots)
    return {
        "result": plan,
        "note": "Template '{}' plan built for project '{}': {} clip(s) and {} overlay(s) to insert.".format(
            template, project_id, len(plan.get("clips", [])), len(plan.get("overlays", []))
        ),
    }


def _list_templates(args: Job) -> Job:
    from visual import templates

    names = templates.list_templates()
    return {
        "result": {"templates": names, "count": len(names)},
        "note": "Found {} template manifest(s) under template_dirs.".format(len(names)),
    }


def register(registry) -> None:
    """Register the 6 visual tools on *registry*."""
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
    registry.add(
        "chroma_key",
        "Key out a colour (green or blue screen) with chromakey and despill, returning a local ffmpeg argv.",
        _schema(
            {
                "clip_path": {"type": "string", "description": "Path of the clip to key."},
                "color": {"type": "string", "default": "#00FF00", "description": "Key colour as #RRGGBB or 0xRRGGBB."},
                "similarity": {"type": "number", "default": 0.01, "description": "Chromakey similarity between 0 and 1."},
                "blend": {"type": "number", "default": 0.0, "description": "Chromakey blend, 0 or greater."},
            },
            ["clip_path"],
        ),
        _chroma_key,
        write=True,
    )
    registry.add(
        "remove_background",
        "Queue background removal through the configured [matting] provider, producing an alpha intermediate.",
        _schema(
            {"clip_path": {"type": "string", "description": "Path of the clip to remove the background from."}},
            ["clip_path"],
        ),
        _remove_background,
        write=True,
    )
    registry.add(
        "apply_template",
        "Apply a template manifest from template_dirs, substituting slots and returning the clips and overlays to insert.",
        _schema(
            {
                "project_id": {"type": "string"},
                "template": {"type": "string", "description": "Template manifest name (with or without .json) under [resources] template_dirs."},
                "slots": {"type": "object", "default": {}, "description": "Slot name to value mapping for the template's required slots."},
            },
            ["project_id", "template"],
        ),
        _apply_template,
        write=True,
    )
    registry.add(
        "list_template_packs",
        "List the available template manifest names under [resources] template_dirs.",
        _schema({}, []),
        _list_templates,
    )
