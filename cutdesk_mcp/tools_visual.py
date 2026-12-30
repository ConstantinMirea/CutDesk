"""A1759: visual tools for the CutDesk MCP server (colour LUTs and adjustments).

Handlers lazily import visual.color inside their bodies, so this module never
imports ffmpeg or mcp-video at import time. Every handler returns
``{"result": <structured object>, "note": <short human-readable sentence>}``;
on failure the error message names what to fix.
"""

from __future__ import annotations

import math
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


def _timed_overlay_number(args, key, tool):
    try:
        value = float(_require(args, key, tool))
    except (TypeError, ValueError):
        raise ValueError("{} requires '{}' to be a number".format(tool, key)) from None
    if isinstance(_require(args, key, tool), bool) or not math.isfinite(value):
        raise ValueError("{} requires '{}' to be a finite number".format(tool, key))
    return value


def _resolve_png_asset(asset_ref, work_dir):
    """Resolve a PNG asset reference, or raise ValueError naming it.

    A 64-hex reference is an imported asset id (C554 registry resolution); a
    plain path must exist, live under the work dir and end in .png.
    """
    from engine import config as engine_config
    from project import assets as asset_registry

    ref = str(asset_ref)
    if len(ref) == 64 and all(char in "0123456789abcdefABCDEF" for char in ref):
        try:
            path = asset_registry.resolve_asset_path(ref, work_dir)
        except Exception as error:
            raise ValueError(
                "add_timed_overlay: unknown PNG asset '{}': {}".format(ref, error)) from None
        if Path(path).suffix.lower() != ".png":
            raise ValueError(
                "add_timed_overlay: asset '{}' resolves to '{}' which is not a PNG".format(ref, path))
        return path
    candidate = Path(ref)
    if not candidate.is_file():
        raise ValueError("add_timed_overlay: unknown PNG asset '{}': file not found".format(ref))
    if candidate.suffix.lower() != ".png":
        raise ValueError("add_timed_overlay: asset '{}' is not a PNG".format(ref))
    root = Path(str(engine_config.work_dir() if work_dir is None else work_dir)).resolve()
    try:
        if not candidate.resolve().is_relative_to(root):
            raise ValueError(
                "add_timed_overlay: PNG asset '{}' is outside the work dir '{}'".format(ref, root))
    except ValueError:
        raise
    except Exception:
        pass
    return str(candidate)


def _timed_text_asset_ref(project, args, start, end, x, y, width, height, text, work_dir):
    """Write the timed text as a project-managed ASS asset; return its ref."""
    from visual import text as text_mod
    from engine import config as engine_config
    from presets import platforms

    name = project.get("name", "") or "project"
    project_dir = Path(str(work_dir if work_dir is not None else engine_config.work_dir())) / "projects" / name
    text_dir = project_dir / "text"
    text_dir.mkdir(parents=True, exist_ok=True)
    try:
        preset = platforms.get_preset(project.get("preset", ""))
        frame_width, frame_height = preset.width, preset.height
    except Exception:
        frame_width, frame_height = 1080, 1920
    import hashlib
    digest = hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:8]
    path = text_dir / "overlay-{:.3f}-{:.3f}-{}.ass".format(start, end, digest)
    path.write_text(text_mod.timed_text(text, start, end, width=frame_width, height=frame_height,
                                         x=x, y=y, fontsize=round(max(width, 1) * 0.18)),
                    encoding="utf-8")
    return "text/" + path.name


def _text_render_item(text, start, end, x, y, width, height, asset_ref):
    # _stage_text only forwards lower_third/animated_text into build_ass_script
    # (compose is outside this job's files), so a text overlay rides that
    # existing path while the ASS asset above holds the positioned interval.
    return {"kind": "lower_third", "name": str(text), "title": "", "in": start,
            "out": end, "x": x, "y": y, "width": width, "height": height,
            "asset_ref": asset_ref}


def _validate_timed_overlay(payload):
    """Validate the shared contract; return the normalised field values."""
    if not isinstance(payload, dict):
        raise ValueError("add_timed_overlay requires a JSON object body")
    kind = str(payload.get("kind", "") or "")
    if kind not in ("png", "text"):
        raise ValueError("add_timed_overlay: 'kind' must be 'png' or 'text'")
    start = _timed_overlay_number(payload, "start", "add_timed_overlay")
    end = _timed_overlay_number(payload, "end", "add_timed_overlay")
    if start < 0 or not start < end:
        raise ValueError(
            "add_timed_overlay: require 0 <= start < end, got start={} end={}".format(start, end))
    x = _timed_overlay_number(payload, "x", "add_timed_overlay")
    y = _timed_overlay_number(payload, "y", "add_timed_overlay")
    width = _timed_overlay_number(payload, "width", "add_timed_overlay")
    height = _timed_overlay_number(payload, "height", "add_timed_overlay")
    if width <= 0 or height <= 0:
        raise ValueError(
            "add_timed_overlay: width and height must be positive, got width={} height={}".format(
                width, height))
    if kind == "png":
        if not payload.get("asset_ref") or payload.get("text"):
            raise ValueError("add_timed_overlay: PNG overlays require 'asset_ref' and no 'text'")
    elif not payload.get("text") or payload.get("asset_ref"):
        raise ValueError("add_timed_overlay: text overlays require 'text' and no 'asset_ref'")
    return {"kind": kind, "start": start, "end": end, "x": x, "y": y,
            "width": width, "height": height,
            "asset_ref": payload.get("asset_ref"), "text": payload.get("text")}


def add_timed_overlay(project_id, payload, work_dir=None):
    """Validate and persist one timed PNG/text overlay; return the saved dict.

    Shared by the MCP tool and the REST route so both enforce the same
    contract: finite ``0 <= start < end``, positive dimensions, and exactly
    one payload field matching ``kind`` (``asset_ref`` for png, ``text`` for
    text). PNG assets resolve through the imported-overlay registry (C554).
    """
    from project import model, store

    fields = _validate_timed_overlay(payload)
    kind, start, end = fields["kind"], fields["start"], fields["end"]
    x, y = fields["x"], fields["y"]
    width, height = fields["width"], fields["height"]
    if kind == "png":
        asset_ref = str(fields["asset_ref"])
        _resolve_png_asset(asset_ref, work_dir)
    else:
        text = str(fields["text"])
        asset_ref = None  # written below, once the project is loaded
    project = store.open_project(str(project_id), work_dir)
    if asset_ref is None:
        asset_ref = _timed_text_asset_ref(project, payload, start, end, int(x), int(y),
                                           width, height, text, work_dir)
    overlay = {
        "overlay_id": "overlay-{:.3f}-{:.3f}".format(start, end),
        "asset_ref": asset_ref,
        "in": start,
        "out": end,
        "transform": {"x": int(x), "y": int(y), "width": int(width), "height": int(height)},
    }
    model.add_overlay(project, overlay)
    if kind == "text":
        render_settings = project.setdefault("render_settings", {})
        items = render_settings.get("text")
        if not isinstance(items, list):
            items = []
            render_settings["text"] = items
        items.append(_text_render_item(text, start, end, int(x), int(y), width, height, asset_ref))
    store.save_project(project, work_dir)
    return overlay


def _add_timed_overlay(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "add_timed_overlay"))
    payload = dict(args)
    payload.pop("project_id", None)
    payload.pop("dry_run", None)
    if _dry(args):
        fields = _validate_timed_overlay(payload)
        if fields["kind"] == "png":
            _resolve_png_asset(str(fields["asset_ref"]), None)
        return _dry_run_result("add_timed_overlay",
                               {"project_id": project_id, "overlay": fields},
                               "timed overlay would be added to project '{}'".format(project_id))
    overlay = add_timed_overlay(project_id, payload)
    return {"result": {"project_id": project_id, "overlay": overlay},
            "note": "Added timed overlay '{}' to project '{}' from {} to {}.".format(
                overlay["overlay_id"], project_id, overlay["in"], overlay["out"])}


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
        "add_timed_overlay",
        "Add a timed PNG or text overlay to a project (0 <= start < end, positive dimensions; asset_ref for png, text for text).",
        _schema(
            {
                "project_id": {"type": "string"},
                "kind": {"type": "string", "enum": ["png", "text"]},
                "start": {"type": "number"},
                "end": {"type": "number"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "width": {"type": "number"},
                "height": {"type": "number"},
                "asset_ref": {"type": "string", "description": "PNG asset id or path (kind png only)."},
                "text": {"type": "string", "description": "Overlay text (kind text only)."},
            },
            ["project_id", "kind", "start", "end", "x", "y", "width", "height"],
        ),
        _add_timed_overlay,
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
