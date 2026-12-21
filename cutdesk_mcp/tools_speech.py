"""A1758: speech tools for the CutDesk MCP server (transcript edits, fillers).

Domain module in the same pattern as cutdesk_mcp.tools_media: shared helpers
come from cutdesk_mcp.tools_core, handlers lazily import project.store and
captions.transcript inside their bodies, every handler returns
``{"result": ..., "note": ...}`` and errors name what to fix.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _load_transcript(project_id: str, transcript_module):
    from project import store

    path = store._project_dir(project_id) / "transcript.json"
    try:
        return transcript_module.load_transcript(path)
    except (FileNotFoundError, OSError) as error:
        raise ValueError(
            "edit_by_transcript: no transcript found for project '{}'; "
            "run transcribe_caption first".format(project_id)) from error


def _run_edit(project_id: str, delete, lang: str, args: Job, transcript_module):
    """Shared edit path for edit_by_transcript and remove_fillers."""
    from project import store

    project = store.open_project(project_id)
    transcript = _load_transcript(project_id, transcript_module)
    if _dry(args):
        result = transcript_module.edit_by_transcript(
            project, transcript, delete, dry_run=True)
        return _dry_run_result(
            "edit_by_transcript",
            {"ops": result["ops"], "kept_text": result["kept_text"],
             "removed_text": result["removed_text"], "captions": result["captions"],
             "dry_run": True},
            "project '{}' would be edited by transcript".format(project_id))
    result = transcript_module.edit_by_transcript(project, transcript, delete)
    saved = store.save_project(result["project"])
    try:
        transcript_module.save_transcript(transcript,
                                          store._project_dir(project_id) / "transcript.json")
    except (FileNotFoundError, OSError) as error:
        raise ValueError(
            "edit_by_transcript: could not save the transcript for project "
            "'{}'; check the project directory".format(project_id)) from error
    return {"result": {"ops": result["ops"], "kept_text": result["kept_text"],
                       "removed_text": result["removed_text"],
                       "captions": result["captions"],
                       "version": saved.get("version")},
            "note": "Edited project '{}' by transcript.".format(project_id)}


def _edit_by_transcript(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "edit_by_transcript"))
    delete = args.get("delete")
    if not isinstance(delete, list) or not all(isinstance(item, str) for item in delete):
        raise ValueError(
            "edit_by_transcript requires 'delete' to be an array of strings "
            "(word ids, sentence ids or text spans)")
    from captions import transcript as transcript_module

    try:
        return _run_edit(project_id, delete, str(args.get("lang", "en")), args,
                         transcript_module)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("edit_by_transcript: {}".format(error)) from error


def _find_fillers(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "find_fillers"))
    lang = str(args.get("lang", "en"))
    from captions import transcript as transcript_module

    transcript = _load_transcript(project_id, transcript_module)
    found = transcript_module.find_fillers(transcript, lang=lang)
    return {"result": found,
            "note": "Found {} filler match(es) in project '{}'.".format(
                len(found["matches"]), project_id)}


def _remove_fillers(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "remove_fillers"))
    lang = str(args.get("lang", "en"))
    from captions import transcript as transcript_module

    transcript = _load_transcript(project_id, transcript_module)
    found = transcript_module.remove_fillers(transcript, lang=lang)
    if not found["delete"]:
        return {"result": {"ops": [], "kept_text": "", "removed_text": "",
                           "captions": {"words": []},
                           "matches": found["matches"], "filler_ids": found["filler_ids"]},
                "note": "No fillers found in project '{}'; nothing to remove.".format(project_id)}
    try:
        outcome = _run_edit(project_id, found["delete"], lang, args, transcript_module)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("remove_fillers: {}".format(error)) from error
    if outcome.get("result", {}).get("dry_run"):
        return outcome
    result = outcome["result"]
    result = dict(result)
    result["matches"] = found["matches"]
    result["filler_ids"] = found["filler_ids"]
    return {"result": result,
            "note": "Removed {} filler word(s) from project '{}'.".format(
                len(found["filler_ids"]), project_id)}


def register(registry) -> None:
    """Register the speech tools on *registry* (a cutdesk_mcp.tools._ToolRegistry)."""
    registry.add("edit_by_transcript",
                 "Ripple-delete words, sentences or text spans from a project by transcript.",
                 _schema({"project_id": {"type": "string"},
                          "delete": {"type": "array", "items": {"type": "string"}},
                          "lang": {"type": "string", "default": "en"}},
                         ["project_id", "delete"]), _edit_by_transcript, write=True)
    registry.add("find_fillers",
                 "Find filler words and phrases (um, uh, like, you know, sort of) in a project's transcript.",
                 _schema({"project_id": {"type": "string"},
                          "lang": {"type": "string", "default": "en"}},
                         ["project_id"]), _find_fillers)
    registry.add("remove_fillers",
                 "Ripple-delete filler words and phrases from a project by transcript.",
                 _schema({"project_id": {"type": "string"},
                          "lang": {"type": "string", "default": "en"}},
                         ["project_id"]), _remove_fillers, write=True)
