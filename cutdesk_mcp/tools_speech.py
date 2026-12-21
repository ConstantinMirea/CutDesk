"""A1758: speech tools for the CutDesk MCP server (edit_by_transcript, fillers).

The speech domain module, same pattern as cutdesk_mcp.tools_media: the shared
helpers come from cutdesk_mcp.tools_core, the handlers lazily import project.store
and captions.transcript inside their bodies. Every handler returns
``{"result": structured object, "note": short human-readable sentence}``; on
failure the error message names what to fix.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _load_project_and_transcript(project_id: str):
    """Open the project and load its stored transcript.json."""
    from project import store
    from captions import transcript as transcript_module

    try:
        project = store.open_project(project_id)
    except FileNotFoundError:
        raise ValueError(
            "project '{}' not found; create it first (run create_project)".format(project_id)
        ) from None
    transcript_path = store._project_dir(project_id) / "transcript.json"
    if not transcript_path.is_file():
        raise ValueError(
            "project '{}' has no transcript.json; transcribe the project first "
            "(run transcribe_caption again)".format(project_id)
        )
    try:
        transcript = transcript_module.load_transcript(transcript_path)
    except (OSError, ValueError) as error:
        raise ValueError(
            "transcript.json for project '{}' cannot be read ({}); "
            "re-transcribe (run transcribe_caption again)".format(project_id, error)
        ) from None
    return project, transcript, transcript_path


def _run_edit(project_id: str, delete, dry_run: bool, note: str) -> Job:
    """Shared edit path: dry run previews ops; real run saves one project version."""
    from project import store
    from captions import transcript as transcript_module

    project, transcript, transcript_path = _load_project_and_transcript(project_id)
    try:
        result = transcript_module.edit_by_transcript(project, transcript, delete, dry_run=dry_run)
    except (ValueError, TypeError) as error:
        raise ValueError("edit_by_transcript: {}".format(error)) from None
    if dry_run:
        return _dry_run_result(
            "edit_by_transcript",
            {"ops": result["ops"], "kept_text": result["kept_text"], "project_id": project_id},
            note,
        )
    saved = store.save_project(result["project"])
    try:
        transcript_module.save_transcript(transcript, transcript_path)
    except OSError as error:
        raise ValueError(
            "edit_by_transcript: project saved but transcript.json could not be "
            "rewritten ({})".format(error)
        ) from None
    return {
        "result": {
            "ops": result["ops"],
            "kept_text": result["kept_text"],
            "removed_text": result["removed_text"],
            "captions": result["captions"],
            "version": saved["version"],
        },
        "note": note,
    }


def _edit_by_transcript(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "edit_by_transcript"))
    if "delete" not in args or args["delete"] is None:
        raise ValueError(
            "edit_by_transcript requires 'delete' (array of word ids, sentence ids or text spans); "
            "run POST /tools/edit_by_transcript with a JSON body that includes it"
        )
    delete = args["delete"]
    if not isinstance(delete, list) or not all(isinstance(item, str) for item in delete):
        raise ValueError(
            "edit_by_transcript requires 'delete' to be an array of strings "
            "(word ids like 'w-0001', sentence ids like 's-001' or text spans)"
        )
    return _run_edit(
        project_id, delete, _dry(args),
        "edit_by_transcript for project '{}' would ripple-delete {} item(s)".format(project_id, len(delete))
        if _dry(args) else
        "Edited project '{}' by transcript ({} delete item(s)).".format(project_id, len(delete)),
    )


def _find_fillers(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "find_fillers"))
    lang = str(args.get("lang") or "en")
    from captions import transcript as transcript_module

    _project, transcript, _transcript_path = _load_project_and_transcript(project_id)
    fillers = args.get("fillers")
    try:
        result = transcript_module.find_fillers(transcript, lang=lang, fillers=fillers)
    except (ValueError, TypeError) as error:
        raise ValueError("find_fillers: {}".format(error)) from None
    return {
        "result": result,
        "note": "Found {} filler word(s) in project '{}' (lang '{}').".format(
            len(result["filler_ids"]), project_id, lang),
    }


def _remove_fillers(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "remove_fillers"))
    lang = str(args.get("lang") or "en")
    from captions import transcript as transcript_module

    _project, transcript, _transcript_path = _load_project_and_transcript(project_id)
    fillers = args.get("fillers")
    try:
        found = transcript_module.remove_fillers(transcript, lang=lang, fillers=fillers)
    except (ValueError, TypeError) as error:
        raise ValueError("remove_fillers: {}".format(error)) from None
    if not found["delete"]:
        return {
            "result": {"ops": [], "kept_text": "", "removed_text": "", "captions": {"words": []},
                       "filler_ids": [], "matches": [], "version": None},
            "note": "No filler words found in project '{}' (lang '{}'); nothing removed.".format(project_id, lang),
        }
    outcome = _run_edit(
        project_id, found["delete"], _dry(args),
        "remove_fillers for project '{}' would ripple-delete {} filler word(s)".format(project_id, len(found["delete"]))
        if _dry(args) else
        "Removed {} filler word(s) from project '{}'.".format(len(found["delete"]), project_id),
    )
    if _dry(args):
        outcome["result"]["filler_ids"] = found["filler_ids"]
        outcome["result"]["matches"] = found["matches"]
        return outcome
    outcome["result"]["filler_ids"] = found["filler_ids"]
    outcome["result"]["matches"] = found["matches"]
    return outcome


def register(registry) -> None:
    """Register the 3 speech tools on *registry*."""
    registry.add("edit_by_transcript",
                 "Ripple-delete words, sentences or text spans from a project's video track by transcript id or text.",
                 _schema({"project_id": {"type": "string"},
                          "delete": {"type": "array", "items": {"type": "string"}, "default": []}},
                         ["project_id", "delete"]), _edit_by_transcript, write=True)
    registry.add("find_fillers",
                 "Find filler words and phrases (um, uh, like, you know, sort of) in a project's transcript.",
                 _schema({"project_id": {"type": "string"},
                          "lang": {"type": "string", "default": "en"},
                          "fillers": {"type": "array", "items": {"type": "string"}, "default": []}},
                         ["project_id"]), _find_fillers)
    registry.add("remove_fillers",
                 "Ripple-delete filler words and phrases from a project's video track by transcript.",
                 _schema({"project_id": {"type": "string"},
                          "lang": {"type": "string", "default": "en"},
                          "fillers": {"type": "array", "items": {"type": "string"}, "default": []}},
                         ["project_id"]), _remove_fillers, write=True)
