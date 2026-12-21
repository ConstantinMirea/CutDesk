"""A1758: speech tools for the CutDesk MCP server (transcript editing, fillers).

Same pattern as cutdesk_mcp.tools_media: handlers lazily import project.store
and captions.transcript inside their bodies, return ``{"result": ...,
"note": ...}`` and raise ValueError naming what to fix on failure. Write
tools support dry_run; a real edit saves exactly one new project version and
writes the edited transcript back to the project folder.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _load_project_and_transcript(project_id, tool):
    from captions import transcript as transcript_module
    from project import store

    try:
        project = store.open_project(project_id)
    except Exception as error:
        raise ValueError("{}: project '{}' cannot be opened ({})".format(tool, project_id, error)) from None
    transcript_path = store._project_dir(project_id) / "transcript.json"
    if not transcript_path.is_file():
        raise ValueError("{}: no transcript.json for project '{}'; transcribe the project first "
                         "(run transcribe_caption)".format(tool, project_id))
    return store, transcript_module, project, transcript_path


def _apply_edit(tool, args, project_id, delete):
    from captions import transcript as transcript_module

    store, transcript_module, project, transcript_path = _load_project_and_transcript(project_id, tool)
    transcript = transcript_module.load_transcript(transcript_path)
    if _dry(args):
        result = transcript_module.edit_by_transcript(project, transcript, delete, dry_run=True)
        return _dry_run_result(tool, {"ops": result["ops"], "kept_text": result["kept_text"]},
                               "project '{}' would be edited by transcript".format(project_id))
    delete_ids = transcript_module._resolve_delete_ids(transcript, list(delete))  # noqa: SLF001
    result = transcript_module.edit_by_transcript(project, transcript, delete)
    saved = store.save_project(result["project"])
    kept_words = [word for word in transcript.get("words", []) if word.get("id") not in delete_ids]
    snapshot = [{"clip_id": clip["clip_id"], "src_in": clip["src_in"], "src_out": clip["src_out"],
                 "asset_version": transcript.get("asset_version")}
                for track in saved.get("tracks", []) if track.get("kind") == "video"
                for clip in track.get("clips", [])]
    transcript_module.save_transcript(
        transcript_module.build_transcript(transcript.get("asset_ref"), transcript.get("asset_version"),
                                           [{"text": word["text"], "start": word["start"], "end": word["end"],
                                             "probability": word.get("probability", 1.0)} for word in kept_words],
                                           snapshot, lang=transcript.get("lang", "en")),
        transcript_path)
    return {"result": {"ops": result["ops"], "kept_text": result["kept_text"],
                       "removed_text": result["removed_text"], "captions": result["captions"],
                       "version": saved.get("version")},
            "note": "Edited project '{}' by transcript ({} op(s)); saved as version {}.".format(
                project_id, len(result["ops"]), saved.get("version"))}


def _edit_by_transcript(args):
    project_id = str(_require(args, "project_id", "edit_by_transcript"))
    delete = _require(args, "delete", "edit_by_transcript")
    if not isinstance(delete, list) or not all(isinstance(item, str) for item in delete):
        raise ValueError("edit_by_transcript: delete must be an array of strings "
                         "(word ids, sentence ids or text spans)")
    return _apply_edit("edit_by_transcript", args, project_id, delete)


def _find_fillers(args):
    project_id = str(_require(args, "project_id", "find_fillers"))
    lang = str(args.get("lang", "en") or "en")
    from captions import transcript as transcript_module
    from project import store

    _store, transcript_module, _project, transcript_path = _load_project_and_transcript(project_id, "find_fillers")
    result = transcript_module.find_fillers(transcript_module.load_transcript(transcript_path), lang=lang)
    return {"result": result,
            "note": "Found {} filler word(s) in project '{}'.".format(len(result["filler_ids"]), project_id)}


def _remove_fillers(args):
    project_id = str(_require(args, "project_id", "remove_fillers"))
    lang = str(args.get("lang", "en") or "en")
    from captions import transcript as transcript_module
    from project import store

    _store, transcript_module, _project, transcript_path = _load_project_and_transcript(project_id, "remove_fillers")
    found = transcript_module.remove_fillers(transcript_module.load_transcript(transcript_path), lang=lang)
    if not found["delete"]:
        if _dry(args):
            return _dry_run_result("remove_fillers", {"ops": [], "kept_text": ""},
                                   "no fillers found in project '{}'".format(project_id))
        return {"result": {"ops": [], "kept_text": "", "removed_text": "", "captions": {"words": []}, "version": None},
                "note": "No fillers found in project '{}'; nothing changed.".format(project_id)}
    return _apply_edit("remove_fillers", args, project_id, found["delete"])


def register(registry):
    """Register the 3 speech tools on *registry* (a cutdesk_mcp.tools._ToolRegistry)."""
    registry.add("edit_by_transcript",
                 "Ripple-delete words, sentences or text spans from a project by transcript id; saves one new project version.",
                 _schema({"project_id": {"type": "string"},
                          "delete": {"type": "array", "items": {"type": "string"}}},
                         ["project_id", "delete"]), _edit_by_transcript, write=True)
    registry.add("find_fillers",
                 "Find filler words and phrases (um, uh, like, you know, sort of) in a project's transcript.",
                 _schema({"project_id": {"type": "string"},
                          "lang": {"type": "string", "default": "en"}},
                         ["project_id"]), _find_fillers)
    registry.add("remove_fillers",
                 "Ripple-delete filler words and phrases from a project by transcript; saves one new project version.",
                 _schema({"project_id": {"type": "string"},
                          "lang": {"type": "string", "default": "en"}},
                         ["project_id"]), _remove_fillers, write=True)
