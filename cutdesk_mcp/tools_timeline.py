"""A1756: timeline tools for the CutDesk MCP server.

The timeline handlers moved here from cutdesk_mcp/tools_core.py
(_add_clip, _trim, _split, _move, _get_timeline_tool) plus the new
ripple_delete, replace_clip and set_layer_order write tools. The shared
helpers and the timeline cache stay in cutdesk_mcp.tools_core.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

# Lazy re-export of shared helpers from cutdesk_mcp.tools_core: importing them
# at module top would be circular, because tools_core re-exports this module's
# handlers at its bottom. PEP 562 __getattr__ loads them on first use (handlers
# only run after both modules are fully loaded), so importing either module
# first works.
_LAZY_CORE_NAMES = frozenset(
    ["_as_float", "_dry", "_dry_run_result", "_get_timeline", "_require", "_schema"]
)


def __getattr__(name):
    if name in _LAZY_CORE_NAMES:
        from cutdesk_mcp import tools_core

        value = getattr(tools_core, name)
        globals()[name] = value
        return value
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _require_registered_asset(asset_id: str) -> None:
    """A1824: refuse an asset id that is not in the asset registry.

    add_clip would otherwise happily write a clip pointing at a media file that
    was never imported, so the check runs before the project is opened or saved.

    Only 64-hex registry ids are checked: a non-hex ``asset_id`` is a legacy
    relative media path (e.g. ``media/one.mp4``), which project.assets already
    treats as a path rather than a registry id (see ``_is_hex64`` there), so
    pre-registry projects keep adding such clips as before.
    """
    if not (len(asset_id) == 64 and all(char in "0123456789abcdefABCDEF" for char in asset_id)):
        return
    from project import assets

    try:
        assets.get_asset_info(asset_id)
    except ValueError:
        raise ValueError(
            "add_clip: asset_id '{}' is not a registered asset; run import_asset first".format(asset_id)
        ) from None


def _add_clip(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "add_clip"))
    track = str(_require(args, "track", "add_clip"))
    asset_id = str(_require(args, "asset_id", "add_clip"))
    in_point = _as_float(_require(args, "in", "add_clip"), "add_clip", "in")
    out_point = _as_float(_require(args, "out", "add_clip"), "add_clip", "out")
    at = _as_float(args.get("at", 0.0), "add_clip", "at")
    if _dry(args):
        return _dry_run_result("add_clip",
                               {"project_id": project_id, "track": track, "asset_id": asset_id,
                                "in": in_point, "out": out_point, "at": at},
                               "clip of asset '{}' would be added to track '{}'".format(asset_id, track))
    _require_registered_asset(asset_id)
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    if timeline._find_track(track) is None:
        timeline.add_track(track, track)
    clip_id = timeline.add_clip(track, asset_id, in_point, out_point, at)
    store.save_project(timeline.to_project(project))
    return {"result": {"clip_id": clip_id, "project_id": project_id, "track": track, "asset_id": asset_id},
            "note": "Clip {} added to track '{}'.".format(clip_id, track)}


def _trim(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "trim"))
    clip_id = str(_require(args, "clip_id", "trim"))
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    _, clip = timeline._find_clip(clip_id)
    if clip is None:
        raise ValueError(
            "trim: unknown clip_id '{}'; run POST /tools/get_timeline with {{\"project_id\": \"{}\"}} to list clips".format(clip_id, project_id)
        )
    new_in = _as_float(args["in"], "trim", "in") if args.get("in") is not None else clip["in_point"]
    new_out = _as_float(args["out"], "trim", "out") if args.get("out") is not None else clip["out_point"]
    if _dry(args):
        return _dry_run_result("trim", {"clip_id": clip_id, "in": new_in, "out": new_out},
                               "clip '{}' would be trimmed to [{}, {})".format(clip_id, new_in, new_out))
    timeline.trim(clip_id, new_in, new_out)
    store.save_project(timeline.to_project(project))
    return {"result": {"clip_id": clip_id, "in": new_in, "out": new_out},
            "note": "Clip '{}' trimmed.".format(clip_id)}


def _split(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "split"))
    clip_id = str(_require(args, "clip_id", "split"))
    at = _as_float(_require(args, "at", "split"), "split", "at")
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    _, clip = timeline._find_clip(clip_id)
    if clip is None:
        raise ValueError(
            "split: unknown clip_id '{}'; run POST /tools/get_timeline with {{\"project_id\": \"{}\"}} to list clips".format(clip_id, project_id)
        )
    if _dry(args):
        return _dry_run_result("split", {"project_id": project_id, "clip_id": clip_id, "at": at},
                               "clip '{}' would be split at {}".format(clip_id, at))
    second_clip_id = timeline.split(clip_id, at)
    store.save_project(timeline.to_project(project))
    return {"result": {"clip_id": clip_id, "second_clip_id": second_clip_id, "at": at},
            "note": "Clip '{}' split at {}.".format(clip_id, at)}


def _move(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "move"))
    clip_id = str(_require(args, "clip_id", "move"))
    at = _as_float(_require(args, "at", "move"), "move", "at")
    track = str(args.get("track", "video"))
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    _, clip = timeline._find_clip(clip_id)
    if clip is None:
        raise ValueError(
            "move: unknown clip_id '{}'; run POST /tools/get_timeline with {{\"project_id\": \"{}\"}} to list clips".format(clip_id, project_id)
        )
    if _dry(args):
        return _dry_run_result("move", {"clip_id": clip_id, "track": track, "at": at},
                               "clip '{}' would move to '{}' at {}s".format(clip_id, track, at))
    timeline.move(clip_id, track, at)
    store.save_project(timeline.to_project(project))
    return {"result": {"clip_id": clip_id, "track": track, "at": at},
            "note": "Clip '{}' moved.".format(clip_id)}


def _get_timeline_tool(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "get_timeline"))
    timeline = _get_timeline(project_id)
    snapshot = timeline.get_timeline()
    return {"result": snapshot,
            "note": "Timeline for '{}' has {} track(s).".format(project_id, len(snapshot["edl"]["tracks"]))}


def _ripple_delete(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "ripple_delete"))
    clip_id = args.get("clip_id")
    start = _as_float(args["start"], "ripple_delete", "start") if args.get("start") is not None else None
    end = _as_float(args["end"], "ripple_delete", "end") if args.get("end") is not None else None
    track = args.get("track")
    ripple_all = bool(args.get("ripple_all", False))
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    if _dry(args):
        timeline.ripple_delete(clip_id=clip_id, start=start, end=end, track=track, ripple_all=ripple_all)
        return _dry_run_result("ripple_delete", timeline.get_timeline(),
                               "timeline gap would be ripple-deleted")
    timeline.ripple_delete(clip_id=clip_id, start=start, end=end, track=track, ripple_all=ripple_all)
    store.save_project(timeline.to_project(project))
    return {"result": timeline.get_timeline(), "note": "Ripple delete applied to project '{}'.".format(project_id)}


def _replace_clip(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "replace_clip"))
    clip_id = str(_require(args, "clip_id", "replace_clip"))
    asset_id = str(_require(args, "asset_id", "replace_clip"))
    new_duration = _as_float(_require(args, "duration", "replace_clip"), "replace_clip", "duration")
    keep_duration = bool(args.get("keep_duration", True))
    fit = args.get("fit")
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    if _dry(args):
        timeline.replace_clip(clip_id, asset_id, new_duration, keep_duration=keep_duration, fit=fit)
        return _dry_run_result("replace_clip", timeline.get_timeline(),
                               "clip '{}' would be replaced by asset '{}'".format(clip_id, asset_id))
    timeline.replace_clip(clip_id, asset_id, new_duration, keep_duration=keep_duration, fit=fit)
    store.save_project(timeline.to_project(project))
    return {"result": timeline.get_timeline(), "note": "Clip '{}' replaced.".format(clip_id)}


def _speed(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "speed"))
    clip_id = str(_require(args, "clip_id", "speed"))
    speed = _as_float(_require(args, "speed", "speed"), "speed", "speed")
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    if _dry(args):
        timeline.set_speed(clip_id, speed)
        return _dry_run_result("speed", timeline.get_timeline(),
                               "clip '{}' would be set to speed {}".format(clip_id, speed))
    timeline.set_speed(clip_id, speed)
    store.save_project(timeline.to_project(project))
    return {"result": timeline.get_timeline(), "note": "Clip '{}' speed set to {}.".format(clip_id, speed)}


def _freeze_frame(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "freeze_frame"))
    clip_id = str(_require(args, "clip_id", "freeze_frame"))
    at = _as_float(_require(args, "at", "freeze_frame"), "freeze_frame", "at")
    duration = _as_float(_require(args, "duration", "freeze_frame"), "freeze_frame", "duration")
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    if _dry(args):
        timeline.freeze_frame(clip_id, at, duration)
        return _dry_run_result("freeze_frame", timeline.get_timeline(),
                               "clip '{}' would freeze at {} for {}s".format(clip_id, at, duration))
    timeline.freeze_frame(clip_id, at, duration)
    store.save_project(timeline.to_project(project))
    return {"result": timeline.get_timeline(), "note": "Freeze frame set on clip '{}' at {} for {}s.".format(clip_id, at, duration)}


def _reverse(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "reverse"))
    clip_id = str(_require(args, "clip_id", "reverse"))
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    if _dry(args):
        timeline.reverse(clip_id)
        return _dry_run_result("reverse", timeline.get_timeline(),
                               "clip '{}' would be reversed".format(clip_id))
    timeline.reverse(clip_id)
    store.save_project(timeline.to_project(project))
    return {"result": timeline.get_timeline(), "note": "Clip '{}' reversed.".format(clip_id)}


def _set_layer_order(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "set_layer_order"))
    track_ids = _require(args, "track_ids", "set_layer_order")
    if not isinstance(track_ids, (list, tuple)):
        raise ValueError("set_layer_order requires 'track_ids' to be a list")
    track_ids = list(track_ids)
    from project import store
    from timeline.edits import TimelineProject

    project = store.open_project(project_id)
    timeline = TimelineProject.from_project(project)
    if _dry(args):
        timeline.set_layer_order(track_ids)
        return _dry_run_result("set_layer_order", timeline.get_timeline(),
                               "layer order would be set to {}".format(track_ids))
    timeline.set_layer_order(track_ids)
    store.save_project(timeline.to_project(project))
    return {"result": timeline.get_timeline(), "note": "Layer order set to {}.".format(track_ids)}


def register(registry) -> None:
    """Register the 8 timeline tools on *registry*."""
    registry.add("add_clip",
                 "Add a clip from an imported asset to a project timeline track.",
                 _schema({"project_id": {"type": "string"}, "track": {"type": "string"},
                          "asset_id": {"type": "string"}, "in": {"type": "number"},
                          "out": {"type": "number"}, "at": {"type": "number", "default": 0.0}},
                        ["project_id", "track", "asset_id", "in", "out"]), _add_clip, write=True)
    registry.add("trim",
                 "Trim a clip's in and out points in a project timeline.",
                 _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                          "in": {"type": "number"}, "out": {"type": "number"}},
                        ["project_id", "clip_id"]), _trim, write=True)
    registry.add("split",
                 "Split a clip in a project timeline at a given time.",
                 _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                          "at": {"type": "number"}}, ["project_id", "clip_id", "at"]), _split, write=True)
    registry.add("move",
                 "Move a clip to another track at a given time in a project timeline.",
                 _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                          "at": {"type": "number"}, "track": {"type": "string"}},
                        ["project_id", "clip_id", "at"]), _move, write=True)
    registry.add("get_timeline",
                 "Return the current timeline snapshot for a project.",
                 _schema({"project_id": {"type": "string"}}, ["project_id"]), _get_timeline_tool)
    registry.add("ripple_delete",
                 "Ripple-delete a clip or range in a project timeline, closing the gap.",
                 _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                          "start": {"type": "number"}, "end": {"type": "number"},
                          "track": {"type": "string"},
                          "ripple_all": {"type": "boolean", "default": False}},
                        ["project_id"]), _ripple_delete, write=True)
    registry.add("replace_clip",
                 "Replace a clip's asset in a project timeline, keeping or resetting its duration.",
                 _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                          "asset_id": {"type": "string"}, "duration": {"type": "number"},
                          "keep_duration": {"type": "boolean", "default": True},
                          "fit": {"type": "string"}},
                        ["project_id", "clip_id", "asset_id", "duration"]), _replace_clip, write=True)
    registry.add("set_layer_order",
                 "Set the layer (z) order of a project timeline's tracks.",
                 _schema({"project_id": {"type": "string"},
                          "track_ids": {"type": "array", "items": {"type": "string"}}},
                        ["project_id", "track_ids"]), _set_layer_order, write=True)
    registry.add("speed",
                 "Set the playback speed of a clip in a project timeline.",
                 _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                          "speed": {"type": "number"}}, ["project_id", "clip_id", "speed"]), _speed, write=True)
    registry.add("freeze_frame",
                 "Freeze a clip's frame at a timeline position for a duration.",
                 _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"},
                          "at": {"type": "number"}, "duration": {"type": "number"}},
                        ["project_id", "clip_id", "at", "duration"]), _freeze_frame, write=True)
    registry.add("reverse",
                 "Reverse a clip in a project timeline.",
                 _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"}},
                        ["project_id", "clip_id"]), _reverse, write=True)
