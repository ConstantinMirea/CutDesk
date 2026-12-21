"""Speech tools for the CutDesk MCP server: transcript edits and fillers.

edit_by_transcript, find_fillers and remove_fillers built on
captions.transcript. Handlers lazily import project.store and
captions.transcript inside their bodies. Every handler returns
``{"result": ..., "note": ...}``; on failure the error names what to fix.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema

Job = Dict[str, Any]
Handler = Callable[[Job], Job]


def _load_project_and_transcript(project_id, tool):
    from project import store
    import captions.transcript as transcript_module

    try:
        project = store.open_project(project_id)
    except Exception as error:
        raise ValueError(
            "{}: cannot open project '{}'; check the project_id or create the project first ({})".format(tool, project_id, error)
        ) from None
    try:
        transcript_path = store._project_dir(project_id) / "transcript.json"  # noqa: SLF001
    except TypeError:
        transcript_path = store._project_dir(project_id, None) / "transcript.json"  # noqa: SLF001
    try:
        transcript = transcript_module.load_transcript(transcript_path)
    except Exception as error:
        raise ValueError(
            "{}: no transcript at '{}' for project '{}'; run transcribe_caption first ({})".format(
                tool, transcript_path, project_id, error)
        ) from None
    return store, transcript_module, project, transcript, transcript_path


def _apply_edit(args, tool, project_id, delete, lang=None):
    loaded = _load_project_and_transcript(project_id, tool)
    store, transcript_module, project, transcript, transcript_path = loaded
    if _dry(args):
        result = transcript_module.edit_by_transcript(project, transcript, delete, dry_run=True)
        return _dry_run_result(
            "edit_by_transcript",
            {"ops": result["ops"], "kept_text": result["kept_text"], "removed_text": result["removed_text"]},
            "project '{}' would have {} ripple delete op(s); kept_text: '{}'".format(project_id, len(result["ops"]), result["kept_text"]),
        )
    result = transcript_module.edit_by_transcript(project, transcript, delete, dry_run=False)
    saved = store.save_project(result["project"])
    # Persist the edited transcript: same dict, but regenerated caption words.
    transcript_module.save_transcript(transcript, transcript_path)
    return {
        "result": {
            "ops": result["ops"],
            "kept_text": result["kept_text"],
            "removed_text": result["removed_text"],
            "captions": result["captions"],
            "version": saved.get("version"),
        },
        "note": "Edited project '{}' with {} ripple delete op(s); saved version {}.".format(
            project_id, len(result["ops"]), saved.get("version")),
    }


def _edit_by_transcript(args):
    project_id = str(_require(args, "project_id", "edit_by_transcript"))
    delete = _require(args, "delete", "edit_by_transcript")
    if not isinstance(delete, list) or not all(isinstance(item, str) for item in delete):
        raise ValueError("edit_by_transcript requires 'delete' to be an array of strings (word ids, sentence ids or text spans)")
    return _apply_edit(args, "edit_by_transcript", project_id, delete)


def _find_fillers(args):
    project_id = str(_require(args, "project_id", "find_fillers"))
    lang = str(args.get("lang", "en") or "en")
    _, transcript_module, _, transcript, _ = _load_project_and_transcript(project_id, "find_fillers")
    found = transcript_module.find_fillers(transcript, lang=lang)
    return {
        "result": {"filler_ids": found["filler_ids"], "matches": found["matches"]},
        "note": "Found {} filler word(s) in project '{}' (lang '{}').".format(len(found["filler_ids"]), project_id, lang),
    }


def _remove_fillers(args):
    project_id = str(_require(args, "project_id", "remove_fillers"))
    lang = str(args.get("lang", "en") or "en")
    _, transcript_module, _, transcript, _ = _load_project_and_transcript(project_id, "remove_fillers")
    found = transcript_module.remove_fillers(transcript, lang=lang)
    if _dry(args):
        # Still validate the edit itself without mutating.
        from project import store as store_module
        project = store_module.open_project(project_id)
        result = transcript_module.edit_by_transcript(project, transcript, found["delete"], dry_run=True)
        return _dry_run_result(
            "edit_by_transcript",
            {"ops": result["ops"], "kept_text": result["kept_text"], "removed_text": result["removed_text"]},
            "project '{}' would have {} filler word(s) removed".format(project_id, len(found["filler_ids"])),
        )
    return _apply_edit(args, "remove_fillers", project_id, found["delete"], lang=lang)


def register(registry):
    registry.add(
        "edit_by_transcript",
        "Delete words, sentences or text spans from a transcript and ripple-delete them from the timeline.",
        _schema({
            "project_id": {"type": "string"},
            "delete": {"type": "array", "items": {"type": "string"}},
            "lang": {"type": "string", "default": "en"},
        }, ["project_id", "delete"]),
        _edit_by_transcript, write=True,
    )
    registry.add(
        "find_fillers",
        "Find filler words and phrases (um, uh, like, you know, sort of) in a project's transcript.",
        _schema({
            "project_id": {"type": "string"},
            "lang": {"type": "string", "default": "en"},
        }, ["project_id"]),
        _find_fillers,
    )
    registry.add(
        "remove_fillers",
        "Remove filler words and phrases from a project's transcript and ripple-delete them from the timeline.",
        _schema({
            "project_id": {"type": "string"},
            "lang": {"type": "string", "default": "en"},
        }, ["project_id"]),
        _remove_fillers, write=True,
    )
