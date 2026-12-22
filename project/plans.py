"""A1924: deterministic edit plans with a 24-hour expiry and all-or-nothing apply.

Plans are stored as ``plans.json`` inside the project directory. The
deterministic heuristic builds one ``add_clip`` op per requested asset,
sorted by ``imported_at`` then ``asset_id`` from the real
``assets/index.json`` shape. The optional local LLM path is only used when
a ``plan_llm`` section is present in ``engine.config.get_config()``.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

from project import history, model, store

PLANS_FILE = "plans.json"
PLAN_TTL = timedelta(hours=24)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _load_index(project_dir: Path) -> Dict[str, dict]:
    """Find ``assets/index.json`` around *project_dir* and return it as a dict."""
    candidates = [
        Path(project_dir) / "assets" / "index.json",
        Path(project_dir).parent / "assets" / "index.json",
        Path(project_dir).parent.parent / "assets" / "index.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            try:
                with candidate.open(encoding="utf-8") as handle:
                    data = json.load(handle)
            except (OSError, ValueError):
                return {}
            return data if isinstance(data, dict) else {}
    return {}


def _plans_path(project_dir: Path) -> Path:
    return Path(project_dir) / PLANS_FILE


def _load_plans(project_dir: Path) -> Dict[str, dict]:
    path = _plans_path(project_dir)
    if not path.is_file():
        return {}
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    if isinstance(data, dict) and isinstance(data.get("plans"), dict):
        return data["plans"]
    if isinstance(data, dict):
        return data
    return {}


def _save_plans(project_dir: Path, plans: Dict[str, dict]) -> None:
    Path(project_dir).mkdir(parents=True, exist_ok=True)
    store._atomic_write(_plans_path(project_dir), json.dumps({"plans": plans}, sort_keys=True, indent=2))


def _plan_llm_settings() -> Dict[str, Any] | None:
    try:
        from engine import config
        cfg = config.get_config()
    except Exception:
        return None
    section = cfg.get("plan_llm") if isinstance(cfg, dict) else None
    return section if isinstance(section, dict) and section else None


def _call_plan_llm(settings: Dict[str, Any], goal: str, assets: List[str]) -> Any:
    """POST to the configured local endpoint; raise on any transport failure."""
    endpoint = settings.get("endpoint") or settings.get("url") or settings.get("base_url")
    if not endpoint:
        raise ValueError("plan_llm not configured: no endpoint in the [plan_llm] section")
    payload = json.dumps({"goal": goal, "assets": list(assets)}).encode("utf-8")
    request = urllib.request.Request(str(endpoint), data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=float(settings.get("timeout", 30))) as response:
            return json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError) as err:
        raise ValueError("plan_llm not configured: local endpoint unreachable: {}".format(err)) from err


def _llm_ordered_assets(settings: Dict[str, Any], goal: str, assets: List[str], index: Dict[str, dict]) -> List[str]:
    try:
        response = _call_plan_llm(settings, goal, assets)
    except ValueError:
        raise
    except Exception as err:
        raise ValueError("plan_llm not configured: local endpoint unreachable: {}".format(err)) from err
    ordered = response.get("asset_ids") or response.get("assets") or response.get("order")
    if isinstance(ordered, list) and ordered and all(isinstance(item, str) for item in ordered):
        unknown = [item for item in ordered if item not in index]
        if unknown:
            raise ValueError("plan_llm returned unknown asset_id '{}'".format(unknown[0]))
        return [item for item in ordered if item in assets]
    return list(assets)


def create_plan(project_dir, goal: str, assets, preset=None) -> Dict[str, Any]:
    project_dir = Path(project_dir)
    if not isinstance(goal, str) or not goal:
        raise ValueError("create_plan requires a non-empty goal")
    if not isinstance(assets, (list, tuple)) or not assets or not all(isinstance(a, str) for a in assets):
        raise ValueError("create_plan requires 'assets' to be a non-empty list of asset_id strings")
    asset_ids = list(assets)
    index = _load_index(project_dir)
    for asset_id in asset_ids:
        if asset_id not in index:
            raise ValueError("unknown asset_id '{}' in assets/index.json".format(asset_id))
    settings = _plan_llm_settings()
    if settings is not None:
        ordered = _llm_ordered_assets(settings, goal, asset_ids, index)
    else:
        ordered = sorted(asset_ids, key=lambda aid: (str(index.get(aid, {}).get("imported_at") or ""), aid))
    ops: List[Dict[str, Any]] = []
    for position, asset_id in enumerate(ordered):
        probe = index.get(asset_id, {}).get("probe") or {}
        duration = probe.get("duration")
        duration = float(duration) if isinstance(duration, (int, float)) and duration > 0 else 1.0
        ops.append({"op": "add_clip", "asset_id": asset_id, "track": "video",
                    "src_in": 0.0, "duration": duration, "index": position})
    created_at = _now()
    summary = "Plan for goal '{}': {} op{} in imported_at order.".format(
        goal, len(ops), "" if len(ops) == 1 else "s")
    if preset is not None:
        summary += " Preset: {}.".format(preset)
    plan: Dict[str, Any] = {
        "plan_id": uuid.uuid4().hex,
        "goal": goal,
        "asset_ids": ordered,
        "ops": ops,
        "preview": list(ordered),
        "summary": summary,
        "created_at": created_at.isoformat(),
        "expires_at": (created_at + PLAN_TTL).isoformat(),
    }
    if preset is not None:
        plan["preset"] = preset
    plans = _load_plans(project_dir)
    plans[plan["plan_id"]] = plan
    _save_plans(project_dir, plans)
    return plan


def _apply_op(project: Dict[str, Any], op: Dict[str, Any]) -> None:
    """Apply one op to the in-memory project dict (persisted by the caller)."""
    if not isinstance(op, dict) or op.get("op") != "add_clip":
        raise ValueError("unsupported op: {!r}".format(op))
    asset_id = op.get("asset_id")
    if not isinstance(asset_id, str) or not asset_id:
        raise ValueError("add_clip op requires an asset_id")
    track_id = op.get("track") or "video"
    track = next((t for t in project.get("tracks", []) if t.get("track_id") == track_id), None)
    if track is None:
        model.add_track(project, track_id, track_id)
        track = project["tracks"][-1]
    duration = op.get("duration") if isinstance(op.get("duration"), (int, float)) else 1.0
    duration = float(duration)
    tl_in = max((clip.get("tl_out", 0) for clip in track.get("clips", [])), default=0.0)
    clip_id = "clip-{}".format(op.get("index", len(track["clips"]) + 1))
    existing = {clip.get("clip_id") for clip in track["clips"]}
    suffix = 1
    base = clip_id
    while clip_id in existing:
        suffix += 1
        clip_id = "{}-{}".format(base, suffix)
    model.add_clip(project, track_id, {
        "clip_id": clip_id, "asset_ref": asset_id,
        "src_in": float(op.get("src_in", 0.0)), "src_out": float(op.get("src_in", 0.0)) + duration,
        "tl_in": tl_in, "tl_out": tl_in + duration,
    })


def apply_plan(project_dir, plan_id: str) -> Dict[str, Any]:
    project_dir = Path(project_dir)
    plan = _load_plans(project_dir).get(plan_id)
    if plan is None:
        raise ValueError("unknown plan_id '{}'".format(plan_id))
    if _now() >= _parse_dt(plan["expires_at"]):
        raise ValueError("plan '{}' expired at {}; plans expire 24 hours after creation".format(
            plan_id, plan["expires_at"]))
    index = _load_index(project_dir)
    for asset_id in plan.get("asset_ids", []):
        if asset_id not in index:
            raise ValueError("asset_id '{}' is no longer in assets/index.json; plan '{}' not applied".format(
                asset_id, plan_id))
    current_path = project_dir / "current.json"
    if not current_path.is_file():
        raise ValueError("no current.json in {}; create the project first".format(project_dir))
    with current_path.open(encoding="utf-8") as handle:
        project = model.migrate_project(json.load(handle))
    label = "plan-{}".format(plan_id)
    try:
        history.record_edit(project_dir, "apply_plan", {"plan_id": plan_id})
    except Exception:
        pass
    history.snapshot(project_dir, label)
    for index_op, op in enumerate(plan.get("ops", [])):
        try:
            _apply_op(project, op)
            model.bump_version(project)
            store._write_project(project, project_dir)
        except Exception as err:
            history.restore_snapshot(project_dir, label)
            raise ValueError("apply_plan failed at op index {} for plan '{}': {}".format(
                index_op, plan_id, err)) from err
    try:
        version = history.record_edit(project_dir, "apply_plan", {"plan_id": plan_id})["result"]["version"]
    except Exception:
        version = project.get("version")
    return {
        "result": {"plan_id": plan_id, "applied": len(plan.get("ops", [])), "version": version},
        "plan_id": plan_id, "applied": len(plan.get("ops", [])), "version": version,
        "note": "Applied {} op{} from plan '{}' at version {}.".format(
            len(plan.get("ops", [])), "" if len(plan.get("ops", [])) == 1 else "s", plan_id, version),
    }
