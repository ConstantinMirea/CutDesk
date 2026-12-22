"""A1761: agent history tools (undo/redo, snapshots, diff, changelog)."""

from __future__ import annotations

import sys
from typing import Any, Dict

from cutdesk_mcp.tools_core import _dry, _dry_run_result, _require, _schema, _with_dry_run  # noqa: F401  (_with_dry_run re-exported for callers)

Job = Dict[str, Any]


def _agent(args: Job) -> str:
    return args.get("agent") or "unknown-agent"


def _project_dir(args: Job, tool: str):
    from project import store

    return store._project_dir(str(_require(args, "project_id", tool)), None)


def _undo(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "undo"))
    if _dry(args):
        return _dry_run_result("undo", {"project_id": project_id}, "project '{}' would undo one version".format(project_id))
    from project import history, store

    project_dir = store._project_dir(project_id, None)
    return history.undo(project_dir, agent=_agent(args))


def _redo(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "redo"))
    if _dry(args):
        return _dry_run_result("redo", {"project_id": project_id}, "project '{}' would redo one version".format(project_id))
    from project import history, store

    project_dir = store._project_dir(project_id, None)
    return history.redo(project_dir, agent=_agent(args))


def _snapshot(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "snapshot"))
    label = str(_require(args, "label", "snapshot"))
    if _dry(args):
        return _dry_run_result("snapshot", {"project_id": project_id, "label": label},
                               "snapshot '{}' would be recorded for project '{}'".format(label, project_id))
    from project import history, store

    return history.snapshot(store._project_dir(project_id, None), label, agent=_agent(args))


def _restore_snapshot(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "restore_snapshot"))
    label = str(_require(args, "label", "restore_snapshot"))
    if _dry(args):
        return _dry_run_result("restore_snapshot", {"project_id": project_id, "label": label},
                               "snapshot '{}' would be restored for project '{}'".format(label, project_id))
    from project import history, store

    return history.restore_snapshot(store._project_dir(project_id, None), label, agent=_agent(args))


def _diff_versions(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "diff_versions"))
    try:
        a = int(_require(args, "a", "diff_versions"))
        b = int(_require(args, "b", "diff_versions"))
    except (TypeError, ValueError):
        raise ValueError("diff_versions requires 'a' and 'b' to be version numbers") from None
    from project import history, store

    return history.diff_versions(store._project_dir(project_id, None), a, b)


def _save_recipe(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "save_recipe"))
    name = str(_require(args, "name", "save_recipe"))
    params = _require(args, "params", "save_recipe")
    if not isinstance(params, dict):
        raise ValueError("save_recipe requires 'params' to be an object")
    if _dry(args):
        return _dry_run_result("save_recipe", {"project_id": project_id, "name": name},
                               "recipe '{}' would be saved from project '{}'".format(name, project_id))
    from project import recipes, store

    project = store.open_project(project_id)
    recipe = recipes.save_recipe(project, name, params)
    return {"result": recipe, "note": "Saved recipe '{}'.".format(name)}


def _run_recipe(args: Job) -> Job:
    name = str(_require(args, "name", "run_recipe"))
    inputs = args.get("inputs", {})
    if inputs is None:
        inputs = {}
    if not isinstance(inputs, dict):
        raise ValueError("run_recipe requires 'inputs' to be an object")
    if _dry(args):
        return _dry_run_result("run_recipe", {"name": name, "inputs": inputs},
                               "recipe '{}' would run".format(name))
    from project import recipes

    result = recipes.run_recipe(name, inputs)
    return {"result": {"project_id": result["project_id"], "job_id": result["job_id"]},
            "note": "Ran recipe '{}' as project '{}' (job '{}').".format(name, result["project_id"], result["job_id"])}


def _run_recipe_batch(args: Job) -> Job:
    name = str(_require(args, "name", "run_recipe_batch"))
    inputs = args.get("inputs")
    if not isinstance(inputs, list) or not all(isinstance(item, dict) for item in inputs):
        raise ValueError("run_recipe_batch requires 'inputs' as a list of objects")
    callback_url = args.get("callback_url")
    if callback_url is not None:
        callback_url = str(callback_url)
    if _dry(args):
        return _dry_run_result("run_recipe_batch", {"name": name, "items": len(inputs)},
                               "recipe '{}' would run {} item(s) as a batch".format(name, len(inputs)))
    from jobqueue import batch

    record = batch.start_batch(name, inputs, callback_url=callback_url)
    return {"result": record, "note": "Started batch '{}' for recipe '{}'.".format(record["batch_id"], name)}


def _get_batch(args: Job) -> Job:
    batch_id = str(_require(args, "batch_id", "get_batch"))
    from jobqueue import batch

    return {"result": batch.get_batch(batch_id)}


def _retry_batch_item(args: Job) -> Job:
    batch_id = str(_require(args, "batch_id", "retry_batch_item"))
    raw_index = _require(args, "index", "retry_batch_item")
    if isinstance(raw_index, bool) or not isinstance(raw_index, int):
        raise ValueError("retry_batch_item requires 'index' to be an integer")
    if _dry(args):
        return _dry_run_result("retry_batch_item", {"batch_id": batch_id, "index": raw_index},
                               "batch item {} would be retried".format(raw_index))
    from jobqueue import batch

    return {"result": batch.retry_batch_item(batch_id, raw_index)}


def _cancel_batch(args: Job) -> Job:
    batch_id = str(_require(args, "batch_id", "cancel_batch"))
    if _dry(args):
        return _dry_run_result("cancel_batch", {"batch_id": batch_id},
                               "batch '{}' would be cancelled".format(batch_id))
    from jobqueue import batch

    return {"result": batch.cancel_batch(batch_id)}


def _plan_edit(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "plan_edit"))
    goal = str(_require(args, "goal", "plan_edit"))
    assets = _require(args, "assets", "plan_edit")
    if not isinstance(assets, list) or not assets or not all(isinstance(a, str) for a in assets):
        raise ValueError("plan_edit requires 'assets' to be a non-empty list of asset_id strings")
    preset = args.get("preset")
    if preset is not None:
        preset = str(preset)
    if _dry(args):
        return _dry_run_result("plan_edit", {"project_id": project_id, "goal": goal, "assets": assets},
                               "plan for goal '{}' would be created for project '{}'".format(goal, project_id))
    from project import plans, store

    plan = plans.create_plan(store._project_dir(project_id, None), goal, assets, preset=preset)
    return {"result": plan, "plan_id": plan["plan_id"], "ops": plan["ops"],
            "preview": plan["preview"], "summary": plan["summary"],
            "created_at": plan["created_at"], "expires_at": plan["expires_at"],
            "note": plan["summary"]}


def _apply_plan(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "apply_plan"))
    plan_id = str(_require(args, "plan_id", "apply_plan"))
    if _dry(args):
        return _dry_run_result("apply_plan", {"project_id": project_id, "plan_id": plan_id},
                               "plan '{}' would be applied to project '{}'".format(plan_id, project_id))
    from project import plans, store

    return plans.apply_plan(store._project_dir(project_id, None), plan_id)


def _get_changelog(args: Job) -> Job:
    project_id = str(_require(args, "project_id", "get_changelog"))
    from project import history, store

    return history.get_changelog(store._project_dir(project_id, None))


def register(registry) -> None:
    """Register the six history/agent tools on *registry*."""
    registry.add("undo", "Undo the most recent recorded edit, restoring the previous version.",
                 _schema({"project_id": {"type": "string"}}, ["project_id"]), _undo, write=True)
    registry.add("redo", "Redo the most recently undone edit, restoring the next version.",
                 _schema({"project_id": {"type": "string"}}, ["project_id"]), _redo, write=True)
    registry.add("snapshot", "Record a named snapshot of the current project version.",
                 _schema({"project_id": {"type": "string"}, "label": {"type": "string"}},
                         ["project_id", "label"]), _snapshot, write=True)
    registry.add("restore_snapshot", "Restore a named snapshot as a new project version.",
                 _schema({"project_id": {"type": "string"}, "label": {"type": "string"}},
                         ["project_id", "label"]), _restore_snapshot, write=True)
    registry.add("diff_versions", "Compare two versions of a project, listing added, removed, moved and trimmed clips.",
                 _schema({"project_id": {"type": "string"}, "a": {"type": "integer"}, "b": {"type": "integer"}},
                         ["project_id", "a", "b"]), _diff_versions)
    registry.add("get_changelog", "Return the recorded changelog entries for a project.",
                 _schema({"project_id": {"type": "string"}}, ["project_id"]), _get_changelog)
    registry.add("save_recipe", "Save a finished project as a parameterised recipe with locked and variable slots.",
                 _schema({"project_id": {"type": "string"}, "name": {"type": "string"}, "params": {"type": "object"}},
                         ["project_id", "name", "params"]), _save_recipe, write=True)
    registry.add("run_recipe", "Create a new project from a saved recipe, bind inputs and queue its render.",
                 _schema({"name": {"type": "string"}, "inputs": {"type": "object"}}, ["name"]), _run_recipe, write=True)
    registry.add("plan_edit", "Create a deterministic edit plan for a goal from the given assets.",
                 _schema({"project_id": {"type": "string"}, "goal": {"type": "string"},
                          "assets": {"type": "array", "items": {"type": "string"}}, "preset": {"type": "string"}},
                         ["project_id", "goal", "assets"]), _plan_edit, write=True)
    registry.add("apply_plan", "Apply a stored edit plan, rolling back on the first failed op.",
                 _schema({"project_id": {"type": "string"}, "plan_id": {"type": "string"}},
                         ["project_id", "plan_id"]), _apply_plan, write=True)
    registry.add("run_recipe_batch", "Run a recipe over many input dicts as a batch of GPU child jobs.",
                 _schema({"name": {"type": "string"}, "inputs": {"type": "array", "items": {"type": "object"}},
                          "callback_url": {"type": "string"}}, ["name", "inputs"]), _run_recipe_batch, write=True)
    registry.add("get_batch", "Return a batch record with per-item statuses.",
                 _schema({"batch_id": {"type": "string"}}, ["batch_id"]), _get_batch)
    registry.add("retry_batch_item", "Retry one failed batch item individually.",
                 _schema({"batch_id": {"type": "string"}, "index": {"type": "integer"}}, ["batch_id", "index"]), _retry_batch_item, write=True)
    registry.add("cancel_batch", "Cancel a batch and its pending child jobs.",
                 _schema({"batch_id": {"type": "string"}}, ["batch_id"]), _cancel_batch, write=True)
    _refresh_aggregator_write_tools(registry)


def _refresh_aggregator_write_tools(registry) -> None:
    """Refresh the aggregator's WRITE_TOOLS from the completed registry.

    Runs last (tools_agent.register is the final register call in the
    aggregator's _build_registry), so every domain module has registered.
    """
    aggregator = sys.modules.get("cutdesk_mcp.tools")
    if aggregator is None:
        return
    aggregator.WRITE_TOOLS = frozenset(
        name for name, (schema, _handler) in registry.tools.items()
        if "dry_run" in schema.get("properties", {}))
