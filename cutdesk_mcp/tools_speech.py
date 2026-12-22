"""A1758: speech tools for the CutDesk MCP server (edit_by_transcript,
filler-word detection and filler removal).

The speech domain module, same pattern as cutdesk_mcp.tools_media: the
shared helpers come from cutdesk_mcp.tools_core, handlers lazily import
project.store and captions.transcript inside their bodies, every handler
returns ``{"result": structured object, "note": short human-readable
sentence}``, and on failure the error message names what to fix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _load_project_and_transcript(project_id, tool):
    from captions import transcript as transcript_module
    from project import store

    try:
        project = store.open_project(project_id)
    except FileNotFoundError as error:
        raise ValueError("{}: project '{}' not found; create it first with create_project".format(tool, project_id)) from error
    transcript_path = transcript_module.canonical_transcript_path(store._project_dir(project_id, None))
    if not transcript_path.is_file():
        raise ValueError(
            "{}: no transcript.json for project '{}'; run transcribe_caption first".format(tool, project_id))
    try:
        transcript = transcript_module.load_transcript(transcript_path)
    except (OSError, ValueError) as error:
        raise ValueError("{}: cannot load transcript.json for project '{}': {}".format(tool, project_id, error)) from None
    return store, transcript_module, project, transcript


def _run_edit(project_id, store, transcript_module, project, transcript, delete, dry_run, tool):
    """Shared write path for edit_by_transcript and remove_fillers."""
    try:
        result = transcript_module.edit_by_transcript(
            project, transcript, delete, dry_run=dry_run)
    except Exception as error:
        raise ValueError("{}: {}".format(tool, error)) from None
    if dry_run:
        return _dry_run_result(
            tool,
            {"ops": result["ops"], "kept_text": result["kept_text"],
             "removed_text": result["removed_text"], "captions": result["captions"]},
            "{} would delete {} word(s); kept text: {!r}".format(tool, len(result["ops"]), result["kept_text"]))
    saved = store.save_project(result["project"])
    transcript_module.save_transcript(
        transcript, transcript_module.canonical_transcript_path(store._project_dir(project_id, None)))
    return {"result": {"ops": result["ops"], "kept_text": result["kept_text"],
                       "removed_text": result["removed_text"],
                       "captions": result["captions"], "version": saved["version"]},
            "note": "{} deleted {} word(s) from project '{}' (now version {}); kept text: {!r}".format(
                tool, len(result["ops"]), project_id, saved["version"], result["kept_text"])}


def _edit_by_transcript(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "edit_by_transcript"))
    delete = args.get("delete")
    if not isinstance(delete, list) or not delete or not all(isinstance(item, str) for item in delete):
        raise ValueError(
            "edit_by_transcript: delete is required and must be a non-empty array of strings "
            "(word ids like w-0001, sentence ids like s-001, or text spans)")
    store, transcript_module, project, transcript = _load_project_and_transcript(
        project_id, "edit_by_transcript")
    return _run_edit(project_id, store, transcript_module, project, transcript,
                     delete, _dry(args), "edit_by_transcript")


def _find_fillers(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "find_fillers"))
    lang = str(args.get("lang", "en") or "en")
    store, transcript_module, project, transcript = _load_project_and_transcript(
        project_id, "find_fillers")
    fillers = args.get("fillers")
    if fillers is not None and not isinstance(fillers, list):
        raise ValueError("find_fillers: fillers must be an array of strings when given")
    found = transcript_module.find_fillers(transcript, lang=lang, fillers=fillers)
    return {"result": {"filler_ids": found["filler_ids"], "matches": found["matches"]},
            "note": "Found {} filler word(s) in project '{}'.".format(len(found["filler_ids"]), project_id)}


def _remove_fillers(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "remove_fillers"))
    lang = str(args.get("lang", "en") or "en")
    store, transcript_module, project, transcript = _load_project_and_transcript(
        project_id, "remove_fillers")
    fillers = args.get("fillers")
    if fillers is not None and not isinstance(fillers, list):
        raise ValueError("remove_fillers: fillers must be an array of strings when given")
    try:
        removed = transcript_module.remove_fillers(transcript, lang=lang, fillers=fillers)
    except Exception as error:
        raise ValueError("remove_fillers: {}".format(error)) from None
    if not removed["delete"]:
        preview = transcript_module.edit_by_transcript(project, transcript, [], dry_run=True)
        return {"result": {"ops": [], "kept_text": preview["kept_text"], "removed_text": "",
                           "captions": preview["captions"], "version": project["version"]},
                "note": "No filler words found in project '{}'; nothing deleted.".format(project_id)}
    return _run_edit(project_id, store, transcript_module, project, transcript,
                     removed["delete"], _dry(args), "remove_fillers")


def _translate_captions(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "translate_captions"))
    target_lang = str(_require(args, "target_lang", "translate_captions"))
    dry_run = _dry(args)
    store, transcript_module, project, transcript = _load_project_and_transcript(
        project_id, "translate_captions")
    project = dict(project)
    project["transcript"] = transcript
    try:
        from captions import translate as translate_module

        result = translate_module.translate_captions(
            project, target_lang, dry_run=dry_run, burn=bool(args.get("burn", False)))
    except Exception as error:
        raise ValueError("translate_captions: {}".format(error)) from None
    note = "Translated {} caption cue(s) to '{}' for project '{}'.".format(
        len(result.get("cues", [])), target_lang, project_id)
    if result.get("queued"):
        note = "Translation provider unavailable; retry queued for project '{}' to '{}'.".format(
            project_id, target_lang)
    if dry_run:
        return _dry_run_result("translate_captions", result, note)
    return {"result": result, "note": note}


def register(registry) -> None:
    """Register the 4 speech tools on *registry*."""
    registry.add("edit_by_transcript",
                 "Delete words, sentences or text spans by transcript id and ripple the timeline.",
                 _schema({"project_id": {"type": "string"},
                          "delete": {"type": "array", "items": {"type": "string"}}},
                         ["project_id", "delete"]), _edit_by_transcript, write=True)
    registry.add("find_fillers",
                 "Find filler words (um, uh, like, you know, sort of) in a project's transcript.",
                 _schema({"project_id": {"type": "string"},
                          "lang": {"type": "string", "default": "en"}},
                         ["project_id"]), _find_fillers)
    registry.add("remove_fillers",
                 "Remove filler words from a project's transcript and ripple the timeline.",
                 _schema({"project_id": {"type": "string"},
                          "lang": {"type": "string", "default": "en"}},
                         ["project_id"]), _remove_fillers, write=True)
    registry.add("translate_captions",
                 "Translate a project's caption cues to a target language, keeping timings.",
                 _schema({"project_id": {"type": "string"},
                          "target_lang": {"type": "string"},
                          "dry_run": {"type": "boolean", "default": False},
                          "burn": {"type": "boolean", "default": False}},
                         ["project_id", "target_lang"]), _translate_captions, write=True)
