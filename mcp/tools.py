"""Agent-facing CutDesk tool registry."""
from __future__ import annotations

from importlib import import_module
from typing import Any


def _schema(properties: dict[str, Any], required: list[str] | None = None, write: bool = False) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    if write:
        properties["dry_run"] = {"type": "boolean", "default": False}
    return schema


def _result(value: Any, note: str) -> dict[str, Any]:
    return {"result": value, "note": note}


def _dry_run(arguments: dict[str, Any], required: tuple[str, ...], call: str) -> dict[str, Any] | None:
    missing = [name for name in required if arguments.get(name) is None]
    if missing:
        raise ValueError("Provide " + ", ".join(missing) + " and call this tool again.")
    if arguments.get("dry_run", False):
        return _result({"dry_run": True, "would_call": call}, "Arguments are valid; no changes were made.")
    return None


def _create_project(a: dict[str, Any]) -> dict[str, Any]:
    if dry := _dry_run(a, ("name", "preset"), "project.store.create_project"):
        return dry
    return _result(import_module("project.store").create_project(a["name"], a["preset"]), "Project created.")


def _open_project(a: dict[str, Any]) -> dict[str, Any]:
    if not a.get("project_id"):
        raise ValueError("Provide project_id; call create_project first if it does not exist.")
    return _result(import_module("project.store").open_project(a["project_id"]), "Project opened.")


def _list_projects(a: dict[str, Any]) -> dict[str, Any]:
    return _result(import_module("project.store").list_projects(), "Projects listed.")


def _import_asset(a: dict[str, Any]) -> dict[str, Any]:
    if dry := _dry_run(a, ("path",), "engine.probe.import_asset"):
        return dry
    return _result(import_module("engine.probe").import_asset(a["path"]), "Asset imported.")


def _timeline_write(method: str, required: tuple[str, ...], a: dict[str, Any]) -> dict[str, Any]:
    if dry := _dry_run(a, required, "timeline.edits." + method):
        return dry
    return _result(getattr(import_module("timeline.edits"), method)(*[a[key] for key in required]), "Timeline updated.")


def _get_timeline(a: dict[str, Any]) -> dict[str, Any]:
    if not a.get("project_id"):
        raise ValueError("Provide project_id; call create_project first if it does not exist.")
    return _result(import_module("timeline.edits").get_timeline(a["project_id"]), "Timeline retrieved.")


def _render(a: dict[str, Any]) -> dict[str, Any]:
    if dry := _dry_run(a, ("project_id", "preset"), "engine.render.render"):
        return dry
    preset = import_module("presets.platforms").get_preset(a["preset"])
    return _result({"job_id": import_module("engine.render").render(a["project_id"], preset)}, "Render queued.")


def _job(method: str, a: dict[str, Any]) -> dict[str, Any]:
    if method != "list_jobs" and not a.get("job_id"):
        raise ValueError("Provide job_id; call render first to queue a job.")
    if method == "cancel_job":
        if dry := _dry_run(a, ("job_id",), "queue.jobs.cancel_job"):
            return dry
    value = getattr(import_module("queue.jobs"), method)(*(() if method == "list_jobs" else (a["job_id"],)))
    return _result(value, "Cancellation requested." if method == "cancel_job" else "Job information retrieved.")


def _effect(module: str, function: str, required: tuple[str, ...], note: str, a: dict[str, Any]) -> dict[str, Any]:
    if dry := _dry_run(a, required, module + "." + function):
        return dry
    return _result(getattr(import_module(module), function)(*[a[key] for key in required]), note)


def _transcribe_caption(a: dict[str, Any]) -> dict[str, Any]:
    if dry := _dry_run(a, ("project_id",), "captions.whisper then captions.burn"):
        return dry
    transcript = import_module("captions.whisper").transcribe_caption(a["project_id"])
    return _result({"transcript": transcript, "caption_output": import_module("captions.burn").burn(transcript)}, "Captions transcribed and burned in.")


_TOOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "create_project": {"inputSchema": _schema({"name": {"type": "string"}, "preset": {"type": "string"}}, ["name", "preset"], True), "handler": _create_project, "write": True},
    "open_project": {"inputSchema": _schema({"project_id": {"type": "string"}}, ["project_id"]), "handler": _open_project, "write": False},
    "list_projects": {"inputSchema": _schema({}), "handler": _list_projects, "write": False},
    "import_asset": {"inputSchema": _schema({"path": {"type": "string"}}, ["path"], True), "handler": _import_asset, "write": True},
    "add_clip": {"inputSchema": _schema({"project_id": {"type": "string"}, "track": {"type": "string"}, "asset_id": {"type": "string"}, "in": {"type": "number"}, "out": {"type": "number"}, "at": {"type": "number"}}, ["project_id", "track", "asset_id", "in", "out", "at"], True), "handler": lambda a: _timeline_write("add_clip", ("project_id", "track", "asset_id", "in", "out", "at"), a), "write": True},
    "trim": {"inputSchema": _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"}, "in": {"type": "number"}, "out": {"type": "number"}}, ["project_id", "clip_id", "in", "out"], True), "handler": lambda a: _timeline_write("trim", ("project_id", "clip_id", "in", "out"), a), "write": True},
    "split": {"inputSchema": _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"}, "at": {"type": "number"}}, ["project_id", "clip_id", "at"], True), "handler": lambda a: _timeline_write("split", ("project_id", "clip_id", "at"), a), "write": True},
    "move": {"inputSchema": _schema({"project_id": {"type": "string"}, "clip_id": {"type": "string"}, "at": {"type": "number"}}, ["project_id", "clip_id", "at"], True), "handler": lambda a: _timeline_write("move", ("project_id", "clip_id", "at"), a), "write": True},
    "get_timeline": {"inputSchema": _schema({"project_id": {"type": "string"}}, ["project_id"]), "handler": _get_timeline, "write": False},
    "render": {"inputSchema": _schema({"project_id": {"type": "string"}, "preset": {"type": "string"}}, ["project_id", "preset"], True), "handler": _render, "write": True},
    "get_job": {"inputSchema": _schema({"job_id": {"type": "string"}}, ["job_id"]), "handler": lambda a: _job("get_job", a), "write": False},
    "cancel_job": {"inputSchema": _schema({"job_id": {"type": "string"}}, ["job_id"], True), "handler": lambda a: _job("cancel_job", a), "write": True},
    "list_jobs": {"inputSchema": _schema({}), "handler": lambda a: _job("list_jobs", a), "write": False},
    "overlay_logo": {"inputSchema": _schema({"project_id": {"type": "string"}, "position": {"type": "string"}, "safe_zone": {"type": "boolean"}, "opacity": {"type": "number"}}, ["project_id", "position", "safe_zone", "opacity"], True), "handler": lambda a: _effect("visual.overlay", "overlay_logo", ("project_id", "position", "safe_zone", "opacity"), "Logo overlay added.", a), "write": True},
    "duck_music": {"inputSchema": _schema({"project_id": {"type": "string"}}, ["project_id"], True), "handler": lambda a: _effect("audio.duck", "duck_music", ("project_id",), "Music ducked.", a), "write": True},
    "loudness": {"inputSchema": _schema({"project_id": {"type": "string"}}, ["project_id"], True), "handler": lambda a: _effect("audio.loudness", "loudness", ("project_id",), "Loudness normalized and reported.", a), "write": True},
    "transcribe_caption": {"inputSchema": _schema({"project_id": {"type": "string"}}, ["project_id"], True), "handler": _transcribe_caption, "write": True},
}

# The public registry is deliberately a simple schema/handler pair, which is
# convenient for both MCP adapters and small in-process callers.
TOOLS: dict[str, tuple[dict[str, Any], Any]] = {
    name: (definition["inputSchema"], definition["handler"])
    for name, definition in _TOOL_DEFINITIONS.items()
}
WRITE_TOOLS = frozenset(name for name, definition in _TOOL_DEFINITIONS.items() if definition["write"])
