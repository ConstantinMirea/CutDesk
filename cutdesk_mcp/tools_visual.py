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


def _timed_overlay_number(args: Job, key: str) -> float:
    value = args.get(key)
    if isinstance(value, bool) or value is None:
        raise ValueError("add_timed_overlay requires '{}' to be a finite number".format(key))
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("add_timed_overlay requires '{}' to be a finite number".format(key)) from None
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError("add_timed_overlay requires '{}' to be a finite number".format(key))
    return number


def _timed_overlay_int(args: Job, key: str) -> int:
    value = args.get(key)
    if isinstance(value, bool) or value is None:
        raise ValueError("add_timed_overlay requires '{}' to be a finite number".format(key))
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("add_timed_overlay requires '{}' to be a finite number".format(key)) from None
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError("add_timed_overlay requires '{}' to be a finite number".format(key))
    return int(number)


def _validate_timed_overlay(args: Job) -> dict:
    """Validate the shared REST/MCP ``add_timed_overlay`` contract."""
    kind = str(_require(args, "kind", "add_timed_overlay"))
    if kind not in ("png", "text"):
        raise ValueError("add_timed_overlay 'kind' must be 'png' or 'text', got {}".format(repr(kind)))
    start = _timed_overlay_number(args, "start")
    end = _timed_overlay_number(args, "end")
    if not (0 <= start < end):
        raise ValueError("add_timed_overlay requires 0 <= start < end, got start={} end={}".format(start, end))
    x = _timed_overlay_int(args, "x")
    y = _timed_overlay_int(args, "y")
    width = _timed_overlay_number(args, "width")
    height = _timed_overlay_number(args, "height")
    if width <= 0 or height <= 0:
        raise ValueError("add_timed_overlay requires positive width and height, got width={} height={}".format(width, height))
    if x < 0 or y < 0:
        raise ValueError("add_timed_overlay requires x and y to be >= 0, got x={} y={}".format(x, y))
    has_asset = args.get("asset_ref") not in (None, "")
    has_text = args.get("text") not in (None, "")
    if kind == "png":
        if not has_asset:
            raise ValueError("add_timed_overlay with kind 'png' requires 'asset_ref'")
        if has_text:
            raise ValueError("add_timed_overlay with kind 'png' requires exactly one of 'asset_ref' or 'text'; remove 'text'")
        return {"kind": "png", "start": start, "end": end, "x": x, "y": y,
                "width": width, "height": height, "asset_ref": str(args["asset_ref"])}
    if not has_text:
        raise ValueError("add_timed_overlay with kind 'text' requires 'text'")
    if has_asset:
        raise ValueError("add_timed_overlay with kind 'text' requires exactly one of 'asset_ref' or 'text'; remove 'asset_ref'")
    return {"kind": "text", "start": start, "end": end, "x": x, "y": y,
            "width": width, "height": height, "text": str(args["text"])}


def _resolve_png_asset(asset_ref: str, work_dir=None) -> None:
    """Resolve *asset_ref* through the imported-overlay registry (C554)."""
    from project import assets as assets_module

    try:
        entry, _registry_work_dir = assets_module.resolve_asset_entry(asset_ref, work_dir)
    except Exception as error:
        raise ValueError("add_timed_overlay: unknown PNG asset_ref '{}': {}".format(asset_ref, error)) from None
    path = entry.get("path") if isinstance(entry, dict) else None
    if not path or Path(str(path)).suffix.lower() not in (".png", ".webp"):
        raise ValueError("add_timed_overlay: asset_ref '{}' is not a PNG asset".format(asset_ref))
    if not Path(str(path)).is_file():
        raise ValueError("add_timed_overlay: PNG asset '{}' file '{}' is missing".format(asset_ref, path))


def _timed_overlay_id(project_id: str, kind: str, start: float, end: float) -> str:
    import hashlib

    digest = hashlib.sha256("{}|{}|{}|{}".format(project_id, kind, start, end).encode("utf-8")).hexdigest()[:12]
    return "overlay-{}-{}".format(kind, digest)


def _persist_timed_overlay(project: dict, spec: dict, work_dir=None) -> dict:
    """Persist a validated overlay through ``project.model.add_overlay``."""
    from project import model

    overlay_id = _timed_overlay_id(str(project.get("name", "")), spec["kind"], spec["start"], spec["end"])
    if spec["kind"] == "png":
        overlay = {
            "overlay_id": overlay_id,
            "asset_ref": spec["asset_ref"],
            "in": spec["start"],
            "out": spec["end"],
            "transform": {"x": spec["x"], "y": spec["y"], "width": spec["width"], "height": spec["height"]},
        }
        model.add_overlay(project, overlay)
    else:
        # The .ass suffix keeps the render PNG stage (which composites only
        # .png/.webp overlays) from trying to resolve this text asset; the
        # timed_text render_settings item drives the actual ASS output.
        overlay = {
            "overlay_id": overlay_id,
            "asset_ref": "text/{}.ass".format(overlay_id),
            "in": spec["start"],
            "out": spec["end"],
            "transform": {"x": spec["x"], "y": spec["y"], "width": spec["width"], "height": spec["height"]},
        }
        model.add_overlay(project, overlay)
        render_settings = project.setdefault("render_settings", {})
        items = render_settings.get("text")
        if not isinstance(items, list):
            items = []
            render_settings["text"] = items
        items.append({
            "kind": "timed_text",
            "overlay_id": overlay_id,
            "text": spec["text"],
            "in": spec["start"],
            "out": spec["end"],
            "transform": {"x": spec["x"], "y": spec["y"], "width": spec["width"], "height": spec["height"]},
        })
    return overlay


def _add_timed_overlay(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "add_timed_overlay"))
    spec = _validate_timed_overlay(args)
    if spec["kind"] == "png":
        _resolve_png_asset(spec["asset_ref"], args.get("work_dir"))
    from project import store

    if _dry(args):
        return _dry_run_result(
            "add_timed_overlay",
            {"project_id": project_id, **spec},
            "{} overlay would be added to project '{}' from {} to {}".format(spec["kind"], project_id, spec["start"], spec["end"]),
        )
    project = store.open_project(project_id, args.get("work_dir"))
    overlay = _persist_timed_overlay(project, spec, args.get("work_dir"))
    store.save_project(project, args.get("work_dir"))
    result = dict(overlay)
    result.update({"project_id": project_id, "kind": spec["kind"], "start": spec["start"], "end": spec["end"]})
    if spec["kind"] == "text":
        result["text"] = spec["text"]
    return {
        "result": result,
        "note": "{} overlay {} added to project '{}' from {} to {}.".format(spec["kind"], overlay["overlay_id"], project_id, spec["start"], spec["end"]),
    }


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
                "kind": {"type": "string", "enum": ["png", "text"], "description": "'png' uses asset_ref, 'text' uses text."},
                "start": {"type": "number", "description": "Timeline second from which the overlay is visible."},
                "end": {"type": "number", "description": "Timeline second until which the overlay is visible."},
                "x": {"type": "number", "description": "Left edge in pixels of the project's frame."},
                "y": {"type": "number", "description": "Top edge in pixels of the project's frame."},
                "width": {"type": "number", "description": "Overlay width in pixels; must be positive."},
                "height": {"type": "number", "description": "Overlay height in pixels; must be positive."},
                "asset_ref": {"type": "string", "description": "Imported PNG asset id; required exactly for kind 'png'."},
                "text": {"type": "string", "description": "Text to show; required exactly for kind 'text'."},
                "work_dir": {"type": "string", "description": "Work directory override (tests)."},
            },
            ["project_id", "kind", "start", "end", "x", "y", "width", "height"],
        ),
        _add_timed_overlay,
        write=True,
    )
