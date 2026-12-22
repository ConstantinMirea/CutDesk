"""A1916: parameterised recipes (locked/variable slots) stored under <work_dir>/recipes/."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from uuid import uuid4

from engine import render as engine_render
from engine import config as engine_config
from presets import platforms
from project import assets, model, store

SEED_RECIPE_NAME = "B&B Tech Talk episode"


def _recipe_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")


def _recipes_dir(work_dir=None) -> Path:
    return store._work_dir(work_dir) / "recipes"


def _recipe_path(name, work_dir=None) -> Path:
    return _recipes_dir(work_dir) / (_recipe_slug(name) + ".json")


def _is_hex64(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdefABCDEF" for c in value)


def _write_recipe(recipe: dict, work_dir=None) -> dict:
    path = _recipe_path(recipe["name"], work_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(recipe, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)
    return recipe


def _validate_slots(slots) -> None:
    if not isinstance(slots, list):
        raise ValueError("recipe params 'slots' must be a list")
    for slot in slots:
        if not isinstance(slot, dict):
            raise ValueError("each recipe slot must be a dict")
        if not isinstance(slot.get("id"), str) or not slot["id"]:
            raise ValueError("each recipe slot needs a non-empty string 'id'")
        if slot.get("type") not in ("locked", "variable"):
            raise ValueError("recipe slot '{}' type must be 'locked' or 'variable'".format(slot.get("id")))
        if slot["type"] == "locked":
            if not slot.get("asset_ref") or not _is_hex64(slot["asset_ref"]):
                raise ValueError("locked slot '{}' needs a non-empty 64-hex 'asset_ref'".format(slot["id"]))
        else:
            minimum = slot.get("min", 1)
            if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1:
                raise ValueError("variable slot '{}' needs integer 'min' >= 1".format(slot["id"]))


def _validate_settings(settings) -> None:
    if not isinstance(settings, dict):
        raise ValueError("recipe params 'settings' must be a dict")
    if not isinstance(settings.get("captions"), bool):
        raise ValueError("recipe settings 'captions' must be a bool")
    loudness = settings.get("loudness")
    if isinstance(loudness, bool) or not isinstance(loudness, (int, float)):
        raise ValueError("recipe settings 'loudness' must be a number")
    if not isinstance(settings.get("preset"), str) or not settings["preset"]:
        raise ValueError("recipe settings 'preset' must be a non-empty string")
    try:
        platforms.get_preset(settings["preset"])
    except KeyError as exc:
        raise ValueError(str(exc)) from exc


def save_recipe(project, name, params, work_dir=None) -> dict:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("recipe name must be a non-empty string")
    if not isinstance(project, dict):
        raise ValueError("recipe save requires a project dict")
    if not isinstance(params, dict):
        raise ValueError("recipe params must be a dict")
    if "slots" not in params or "settings" not in params:
        raise ValueError("recipe params requires 'slots' and 'settings'")
    _validate_slots(params["slots"])
    _validate_settings(params["settings"])
    recipe = {"name": name, "slots": params["slots"], "settings": params["settings"]}
    return _write_recipe(recipe, work_dir)


def ensure_seed_recipe(work_dir=None) -> dict:
    path = _recipe_path(SEED_RECIPE_NAME, work_dir)
    if path.is_file():
        with path.open(encoding="utf-8") as source:
            return json.load(source)
    config = engine_config.get_config().get("recipes", {}).get("bb_tech_talk", {})
    if not isinstance(config, dict):
        config = {}
    intro = config.get("intro")
    outro = config.get("outro")
    if not _is_hex64(intro) or not _is_hex64(outro):
        raise ValueError(
            "seed recipe 'B&B Tech Talk episode' needs [recipes.bb_tech_talk] intro and outro asset ids in config.local.toml"
        )
    recipe = {
        "name": SEED_RECIPE_NAME,
        "slots": [
            {"id": "intro", "type": "locked", "asset_ref": intro},
            {"id": "clips", "type": "variable", "min": 1},
            {"id": "outro", "type": "locked", "asset_ref": outro},
        ],
        "settings": {"captions": True, "loudness": -14, "preset": "youtube-1080"},
    }
    return _write_recipe(recipe, work_dir)


def load_recipe(name, work_dir=None) -> dict:
    path = _recipe_path(name, work_dir)
    if path.is_file():
        with path.open(encoding="utf-8") as source:
            return json.load(source)
    if name == SEED_RECIPE_NAME:
        return ensure_seed_recipe(work_dir)
    raise ValueError("unknown recipe '{}'".format(name))


def run_recipe(name, inputs, work_dir=None) -> dict:
    recipe = load_recipe(name, work_dir)
    if inputs is None:
        inputs = {}
    if not isinstance(inputs, dict):
        raise ValueError("recipe inputs must be a dict")
    bound = []
    for slot in recipe.get("slots", []):
        if slot.get("type") == "locked":
            assets.resolve_asset_path(slot["asset_ref"], work_dir=work_dir)
            bound.append(slot["asset_ref"])
        elif slot.get("type") == "variable":
            minimum = slot.get("min", 1)
            values = inputs.get(slot["id"], [])
            if not isinstance(values, list):
                raise ValueError(
                    "recipe '{}': variable slot '{}' needs at least {} clip(s), got 0".format(name, slot["id"], minimum)
                )
            if len(values) < minimum:
                raise ValueError(
                    "recipe '{}': variable slot '{}' needs at least {} clip(s), got {}".format(
                        name, slot["id"], minimum, len(values)
                    )
                )
            for ref in values:
                assets.resolve_asset_path(ref, work_dir=work_dir)
            bound.extend(values)
        else:
            raise ValueError("recipe slot '{}' has unknown type '{}'".format(slot.get("id"), slot.get("type")))
    settings = recipe["settings"]
    project_id = "{}-{}".format(_recipe_slug(name), uuid4().hex[:8])
    project = store.create_project(project_id, settings["preset"], work_dir=work_dir)
    model.add_track(project, "video", "video")
    registry = assets.load_registry(work_dir)
    cursor = 0.0
    for i, ref in enumerate(bound, start=1):
        entry = registry.get(ref)
        probe = entry.get("probe") if isinstance(entry, dict) else None
        duration = probe.get("duration") if isinstance(probe, dict) else None
        if not isinstance(duration, (int, float)) or isinstance(duration, bool) or not duration > 0:
            raise ValueError("asset '{}' has no positive duration in the registry".format(ref))
        duration = float(duration)
        model.add_clip(
            project,
            "video",
            {
                "clip_id": "clip-{}".format(i),
                "asset_ref": ref,
                "src_in": 0.0,
                "src_out": duration,
                "tl_in": cursor,
                "tl_out": cursor + duration,
            },
        )
        cursor += duration
    project["preset"] = settings["preset"]
    project["render_settings"]["loudness"] = {
        "target_integrated_lufs": float(settings["loudness"]),
        "target_true_peak_dbtp": -1.0,
    }
    if settings["captions"]:
        project["render_settings"]["captions"] = {"enabled": True}
    store.save_project(project, work_dir=work_dir)
    job_id = engine_render.render(project, platforms.get_preset(project["preset"]))
    return {"project_id": project_id, "job_id": job_id}
