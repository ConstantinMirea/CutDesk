"""A1759: visual tools for the CutDesk MCP server (colour LUTs and adjustments).

Handlers lazily import visual.color inside their bodies, so this module never
imports ffmpeg or mcp-video at import time. Every handler returns
``{"result": <structured object>, "note": <short human-readable sentence>}``;
on failure the error message names what to fix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _finite_number(value, tool, key):
    """Return *value* as a finite float or raise a ValueError naming *key*."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            "{} requires '{}' to be a number (seconds)".format(tool, key)) from None
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(
            "{} requires '{}' to be a finite number, got {!r}".format(tool, key, value))
    return number


def _positive_dimension(value, tool, key):
    number = _finite_number(value, tool, key)
    if number <= 0:
        raise ValueError(
            "{} requires '{}' to be greater than 0, got {!r}".format(tool, key, value))
    return number


def _require_single_payload(args: Job, kind: str, tool: str) -> str:
    """Return the payload field value for *kind*, enforcing exactly one."""
    wanted = "asset_ref" if kind == "png" else "text"
    other = "text" if kind == "png" else "asset_ref"
    if args.get(wanted) in (None, ""):
        raise ValueError(
            "{} with kind '{}' requires '{}'".format(tool, kind, wanted))
    if args.get(other) not in (None, ""):
        raise ValueError(
            "{} with kind '{}' takes exactly one of 'asset_ref' and 'text', "
            "not both".format(tool, kind))
    return str(args[wanted])


def _resolve_png_asset(asset_ref: str, work_dir=None) -> str:
    """Resolve a PNG overlay reference through the asset registry (C554).

    Returns the registered entry path. Raises ValueError naming the asset
    when the reference is not a registered PNG or its file is missing.
    """
    from project import assets as assets_module

    try:
        resolved = assets_module.resolve_asset_path(asset_ref, work_dir)
    except ValueError as error:
        raise ValueError(
            "add_timed_overlay: PNG asset_ref '{}' does not resolve: {}".format(
                asset_ref, error)) from None
    if Path(resolved).suffix.lower() != ".png":
        raise ValueError(
            "add_timed_overlay: PNG asset_ref '{}' resolves to a non-PNG file "
            "'{}'; import a .png asset first".format(asset_ref, resolved))
    return resolved


def _write_text_asset(text: str, start: float, end: float, width: int, height: int,
                      x: int, y: int, work_dir=None, preset=None, write: bool = True) -> str:
    """Persist a project-managed timed-text asset; return its asset_ref.

    The asset is the ASS script for the single dialogue line, written under
    <work_dir>/text/assets/ and registered in the asset registry so
    project.json round-trips resolve it (the PNG-overlay render stage then
    skips it on its non-image suffix). *preset* (a width/height pair)
    overrides the output dimensions used for the script. With write=False
    only the ref is computed, for dry runs.
    """
    import hashlib

    from visual import text as text_module

    if preset is not None:
        out_width, out_height = int(preset[0]), int(preset[1])
    else:
        out_width, out_height = width, height
    script = text_module.timed_text(
        text, start, end, width=out_width, height=out_height, x=x, y=y)
    ref = hashlib.sha256(script.encode("utf-8")).hexdigest()
    if not write:
        return ref
    if work_dir is not None:
        root = Path(str(work_dir))
    else:
        from engine import config as engine_config

        root = Path(str(engine_config.work_dir()))
    folder = root / "text" / "assets"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (ref + ".ass")
    if not path.is_file():
        path.write_text(script, encoding="utf-8")
    from datetime import datetime, timezone

    from project import assets as assets_module

    index_file = assets_module._index_path(work_dir)
    index = assets_module._load_index(index_file)
    if ref not in index:
        index[ref] = {
            "path": str(path),
            "probe": {"sha256": ref},
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "imported_by": "add_timed_overlay",
        }
        assets_module._save_index(index, index_file)
    return ref


def _build_timed_overlay(args: Job, tool: str, work_dir=None, dry: bool = False):
    """Validate the shared add_timed_overlay contract and build the overlay.

    Returns ``(overlay, text_item)``: the ``{overlay_id, asset_ref, in, out,
    transform}`` overlay for ``project.model.add_overlay`` and, for text
    overlays, the ``render_settings['text']`` item that drives the ASS render
    path (None for PNG). Raises ValueError on any contract violation.
    """
    project_id = str(_require(args, "project_id", tool))
    kind = str(_require(args, "kind", tool)).lower()
    if kind not in ("png", "text"):
        raise ValueError(
            "{} kind must be 'png' or 'text', got {!r}".format(tool, kind))
    start = _finite_number(_require(args, "start", tool), tool, "start")
    end = _finite_number(_require(args, "end", tool), tool, "end")
    if start < 0:
        raise ValueError("{} requires 'start' to be >= 0, got {!r}".format(tool, start))
    if not start < end:
        raise ValueError(
            "{} requires 'start' < 'end', got start={!r}, end={!r}".format(tool, start, end))
    x = _finite_number(_require(args, "x", tool), tool, "x")
    y = _finite_number(_require(args, "y", tool), tool, "y")
    width = _positive_dimension(_require(args, "width", tool), tool, "width")
    height = _positive_dimension(_require(args, "height", tool), tool, "height")
    payload = _require_single_payload(args, kind, tool)
    overlay_id = args.get("overlay_id") or "{}".format(
        "{}".format(kind) + "-" + "{}".format(int(round(start * 1000))) + "-" + "{}".format(int(round(end * 1000))))
    if not isinstance(overlay_id, str) or not overlay_id:
        raise ValueError("{} requires a non-empty 'overlay_id'".format(tool))
    transform = {"x": int(x), "y": int(y), "width": int(width), "height": int(height)}
    text_item = None
    if kind == "png":
        _resolve_png_asset(payload, work_dir)
        asset_ref = payload
    else:
        if not payload.strip():
            raise ValueError("{} with kind 'text' requires non-empty 'text'".format(tool))
        asset_ref = _write_text_asset(
            payload, start, end, int(width), int(height), int(x), int(y),
            work_dir=work_dir, write=not dry)
        text_item = {
            "kind": "timed_text", "text": payload,
            "in": start, "out": end,
            "x": int(x), "y": int(y), "width": int(width), "height": int(height),
            "overlay_id": overlay_id, "asset_ref": asset_ref,
        }
    overlay = {
        "overlay_id": overlay_id,
        "asset_ref": asset_ref,
        "in": start,
        "out": end,
        "transform": transform,
    }
    return overlay, text_item


def _add_timed_overlay(args: Job) -> Job:
    from project import model as project_model
    from project import store

    project_id = str(_require(args, "project_id", "add_timed_overlay"))
    overlay, text_item = _build_timed_overlay(args, "add_timed_overlay", dry=_dry(args))
    if _dry(args):
        return _dry_run_result(
            "add_timed_overlay", {"project_id": project_id, "overlay": overlay},
            "timed overlay '{}' would be added to project '{}' from {} to {}".format(
                overlay["overlay_id"], project_id, overlay["in"], overlay["out"]))
    project = store.open_project(project_id)
    if text_item is not None:
        items = project.setdefault("render_settings", {}).setdefault("text", [])
        items = [item for item in items if not (
            isinstance(item, dict) and item.get("overlay_id") == overlay["overlay_id"]) ]
        project["render_settings"]["text"] = items + [text_item]
    project_model.add_overlay(project, overlay)
    store.save_project(project)
    return {
        "result": {"project_id": project_id, "overlay": overlay},
        "note": "Timed overlay '{}' saved for project '{}' from {} to {}.".format(
            overlay["overlay_id"], project_id, overlay["in"], overlay["out"]),
    }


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


def _ken_burns(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "ken_burns"))
    clip_id = str(_require(args, "clip_id", "ken_burns"))
    start_rect = _require(args, "start_rect", "ken_burns")
    end_rect = _require(args, "end_rect", "ken_burns")
    ease = str(args.get("ease", "linear"))
    if ease not in ("linear", "in", "out", "in-out"):
        raise ValueError("ease must be one of linear, in, out, in-out")
    from project import store

    if _dry(args):
        return _dry_run_result(
            "ken_burns",
            {"project_id": project_id, "clip_id": clip_id, "start_rect": start_rect, "end_rect": end_rect, "ease": ease},
            "Ken Burns would be set for clip '{}' in project '{}' with ease {}".format(clip_id, project_id, ease),
        )
    project = store.open_project(project_id)
    clip = None
    for track in project.get("tracks", []):
        for candidate in track.get("clips", []):
            if candidate.get("clip_id") == clip_id:
                clip = candidate
                break
        if clip is not None:
            break
    if clip is None:
        raise ValueError("unknown clip_id: " + clip_id)
    settings = {"clip_id": clip_id, "asset_ref": clip.get("asset_ref", ""), "start_rect": dict(start_rect), "end_rect": dict(end_rect), "ease": ease}
    # The zoom belongs to its clip: one project setting zoomed every clip with this clip's rectangles.
    clip["ken_burns"] = settings
    old = (project.get("render_settings") or {}).get("ken_burns")
    if isinstance(old, dict) and old.get("clip_id") == clip_id:
        del project["render_settings"]["ken_burns"]
    store.save_project(project)
    return {"result": {"project_id": project_id, "ken_burns": settings}, "note": "Ken Burns set for clip '{}' in project '{}' with ease {}.".format(clip_id, project_id, ease)}


def _cleanup(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "cleanup"))
    stabilise = args.get("stabilise")
    denoise = args.get("denoise")
    sharpen = args.get("sharpen")
    from project import store

    if _dry(args):
        return _dry_run_result(
            "cleanup",
            {"project_id": project_id, "stabilise": stabilise, "denoise": denoise, "sharpen": sharpen},
            "cleanup would be set for project '{}' (stabilise {}, denoise {}, sharpen {})".format(project_id, stabilise, denoise, sharpen),
        )
    settings = {}
    if stabilise:
        if isinstance(stabilise, dict):
            settings["stabilise"] = stabilise
        else:
            settings["stabilise"] = {"width": 1920, "height": 1080}
    if denoise:
        if denoise not in ("light", "medium", "strong"):
            raise ValueError("level must be one of light, medium, strong")
        settings["denoise"] = denoise
    if sharpen:
        if sharpen not in ("light", "medium", "strong"):
            raise ValueError("strength must be one of light, medium, strong")
        settings["sharpen"] = sharpen
    if not settings:
        raise ValueError("cleanup needs at least one of stabilise, denoise, sharpen")
    project = store.open_project(project_id)
    project.setdefault("render_settings", {})["cleanup"] = settings
    store.save_project(project)
    return {"result": {"project_id": project_id, "cleanup": settings}, "note": "Cleanup settings saved for project '{}': {}.".format(project_id, settings)}


def _lower_third(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "lower_third"))
    name = str(_require(args, "name", "lower_third"))
    title = str(_require(args, "title", "lower_third"))
    start = _require(args, "in", "lower_third")
    end = _require(args, "out", "lower_third")
    from project import store

    if _dry(args):
        return _dry_run_result(
            "lower_third",
            {"project_id": project_id, "name": name, "title": title, "in": start, "out": end},
            "lower third '{}' would be added to project '{}' from {} to {}".format(name, project_id, start, end),
        )
    if float(end) <= float(start):
        raise ValueError("lower_third 'out' must be greater than 'in'")
    item = {"kind": "lower_third", "name": name, "title": title, "in": float(start), "out": float(end)}
    project = store.open_project(project_id)
    render_settings = project.setdefault("render_settings", {})
    items = render_settings.get("text")
    if not isinstance(items, list):
        items = []
        render_settings["text"] = items
    items.append(item)
    store.save_project(project)
    return {"result": {"project_id": project_id, "text": item}, "note": "Lower third '{}' added to project '{}' from {} to {}.".format(name, project_id, float(start), float(end))}


def _waveform_overlay(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "waveform_overlay"))
    from cutdesk_mcp.tools_media import _project_dimensions
    from project import store
    from visual import waveform

    project = store.open_project(project_id)
    if args.get("clear"):
        if _dry(args):
            return _dry_run_result("waveform_overlay", {"project_id": project_id, "waveform": None},
                                   "waveform would be removed from project '{}'".format(project_id))
        removed = project.setdefault("render_settings", {}).pop("waveform", None) is not None
        if removed:
            store.save_project(project)
        return {"result": {"project_id": project_id, "waveform": None, "removed": removed},
                "note": ("Waveform removed from project '{}'." if removed else "Project '{}' had no waveform.").format(project_id)}
    tracks = project.get("tracks") or []
    settings = waveform.make_settings(args, _project_dimensions(project), [str(track["track_id"]) for track in tracks])
    source = settings["source"]
    where = "{}x{} at x={}, y={}".format(settings["width"], settings["height"], settings["x"], settings["y"])
    if _dry(args):
        return _dry_run_result("waveform_overlay", {"project_id": project_id, "waveform": settings},
                               "waveform of '{}' would be shown on project '{}', {}".format(source, project_id, where))
    project.setdefault("render_settings", {})["waveform"] = settings
    store.save_project(project)
    note = "Waveform of '{}' saved for project '{}', {}.".format(source, project_id, where)
    if source != "mix" and not any(source in (str(t["track_id"]), str(t.get("kind")).lower()) and t.get("clips") for t in tracks):
        note += " Track '{}' has no clips yet: the waveform appears once it has sound.".format(source)
    return {"result": {"project_id": project_id, "waveform": settings}, "note": note}


def _picture_in_picture(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "picture_in_picture"))
    position = str(args.get("position", "top-right"))
    scale = args.get("scale", 0.3)
    border = args.get("border", 0)
    radius = args.get("radius", 0)
    from project import store

    if _dry(args):
        return _dry_run_result(
            "picture_in_picture",
            {"project_id": project_id, "position": position, "scale": scale, "border": border, "radius": radius},
            "picture-in-picture would be set for project '{}' at {} with scale {}".format(project_id, position, scale),
        )
    if position not in ("top-right", "top-left", "bottom-right", "bottom-left", "center"):
        raise ValueError("unknown pip position: " + repr(position))
    if not (0 < float(scale) <= 1):
        raise ValueError("scale must satisfy 0 < scale <= 1, got " + repr(scale))
    settings = {"mode": "pip", "position": position, "scale": float(scale), "border": int(border), "radius": int(radius)}
    project = store.open_project(project_id)
    project.setdefault("render_settings", {})["layout"] = settings
    store.save_project(project)
    return {"result": {"project_id": project_id, "layout": settings}, "note": "Picture-in-picture layout saved for project '{}' at {} with scale {}.".format(project_id, position, float(scale))}


def register(registry) -> None:
    """Register the visual tools on *registry*."""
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
    registry.add(
        "ken_burns",
        "Set a Ken Burns pan/zoom on one picture clip (a still or a video) in a project.",
        _schema(
            {
                "project_id": {"type": "string"},
                "clip_id": {"type": "string"},
                "start_rect": {"type": "object", "description": "Start rectangle with x, y, w, h."},
                "end_rect": {"type": "object", "description": "End rectangle with x, y, w, h."},
                "ease": {"type": "string", "enum": ["linear", "in", "out", "in-out"], "default": "linear"},
            },
            ["project_id", "clip_id", "start_rect", "end_rect"],
        ),
        _ken_burns,
        write=True,
    )
    registry.add(
        "cleanup",
        "Set stabilise, denoise and/or sharpen cleanup settings for a project.",
        _schema(
            {
                "project_id": {"type": "string"},
                "stabilise": {"type": "object", "description": "True for 1920x1080, or an object with width and height."},
                "denoise": {"type": "string", "enum": ["light", "medium", "strong"]},
                "sharpen": {"type": "string", "enum": ["light", "medium", "strong"]},
            },
            ["project_id"],
        ),
        _cleanup,
        write=True,
    )
    registry.add(
        "lower_third",
        "Append a lower-third text overlay to a project's render_settings.",
        _schema(
            {
                "project_id": {"type": "string"},
                "name": {"type": "string"},
                "title": {"type": "string"},
                "in": {"type": "number"},
                "out": {"type": "number"},
            },
            ["project_id", "name", "title", "in", "out"],
        ),
        _lower_third,
        write=True,
    )
    from visual import waveform

    default = waveform.DEFAULTS
    registry.add(
        "waveform_overlay",
        "Show a live audio waveform on a project's video, below captions, lower thirds and the logo. Call it again to change it, "
        "with clear=true to remove it. A project with a waveform gets the brand logo only when overlay_logo was used.",
        _schema(
            {
                "project_id": {"type": "string"},
                "source": {"type": "string", "default": default["source"], "description": "mix (everything that is heard), voice, music or a track id."},
                "width": {"type": "integer", "default": default["width"], "minimum": 16, "description": "Pixels."},
                "height": {"type": "integer", "default": default["height"], "minimum": 16, "description": "Pixels."},
                "position": {"type": "string", "enum": list(waveform.POSITIONS), "description": "Named place. Default: bottom-right (x 1052, y 932 on 1920x1080), bottom-center on a vertical video."},
                "x": {"type": "integer", "description": "Left edge in pixels of the project's frame; wins over position."},
                "y": {"type": "integer", "description": "Top edge in pixels of the project's frame; wins over position."},
                "mode": {"type": "string", "enum": list(waveform.MODES), "default": default["mode"]},
                "colors": {"type": "string", "default": default["colors"], "description": "FFmpeg showwaves colours, one per channel, split by |."},
                "scale": {"type": "string", "enum": list(waveform.SCALES), "default": default["scale"]},
                "opacity": {"type": "number", "default": default["opacity"], "minimum": 0, "maximum": 1},
                "start": {"type": "number", "description": "Timeline second from which the waveform is visible."},
                "end": {"type": "number", "description": "Timeline second until which the waveform is visible."},
                "clear": {"type": "boolean", "default": False, "description": "Remove the waveform."},
            },
            ["project_id"],
        ),
        _waveform_overlay,
        write=True,
    )
    registry.add(
        "picture_in_picture",
        "Set a picture-in-picture layout for a project.",
        _schema(
            {
                "project_id": {"type": "string"},
                "position": {"type": "string", "enum": ["top-right", "top-left", "bottom-right", "bottom-left", "center"], "default": "top-right"},
                "scale": {"type": "number", "default": 0.3},
                "border": {"type": "number", "default": 0},
                "radius": {"type": "number", "default": 0},
            },
            ["project_id"],
        ),
        _picture_in_picture,
        write=True,
    )
    registry.add(
        "add_timed_overlay",
        "Add a timed PNG or text overlay to a project, visible only between start and end.",
        _schema(
            {
                "project_id": {"type": "string"},
                "kind": {"type": "string", "enum": ["png", "text"]},
                "start": {"type": "number", "description": "Timeline second the overlay becomes visible (finite, >= 0)."},
                "end": {"type": "number", "description": "Timeline second the overlay disappears (finite, > start)."},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "width": {"type": "number", "description": "Positive width in pixels."},
                "height": {"type": "number", "description": "Positive height in pixels."},
                "asset_ref": {"type": "string", "description": "Registered PNG asset id (kind png only)."},
                "text": {"type": "string", "description": "Overlay text (kind text only)."},
                "overlay_id": {"type": "string", "description": "Optional overlay id; generated from kind and timing when omitted."},
            },
            ["project_id", "kind", "start", "end", "x", "y", "width", "height"],
        ),
        _add_timed_overlay,
        write=True,
    )
