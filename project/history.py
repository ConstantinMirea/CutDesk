"""History, undo/redo, snapshots, diff and changelog for CutDesk projects.

History is stored project-relative: ``history.json`` tracks the current
version, the redo branch and named snapshots, while ``changelog.jsonl``
records one JSON line per recorded event. Old ``v{n}.json`` files are parked
on disk and never deleted, so undo/redo and snapshot restores can always
restore from them.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Dict, List

from project import store

HISTORY_FILE = "history.json"
CHANGELOG_FILE = "changelog.jsonl"


class _LondonFallback(tzinfo):
    """Europe/London (GMT/BST) fallback when the system has no tz database.

    Uses the EU rule: BST from the last Sunday of March to the last Sunday of
    October. Set ``key`` so code expecting a ZoneInfo can read it.
    """

    key = "Europe/London"

    def _last_sunday(self, year: int, month: int) -> datetime:
        # Day 0 of next month minus one day is the last day; step back to Sunday.
        if month == 12:
            day = datetime(year, 12, 31)
        else:
            day = datetime(year, month + 1, 1) - timedelta(days=1)
        return day - timedelta(days=(day.weekday() + 1) % 7)

    def dst(self, dt):
        if dt is None:
            return timedelta(0)
        wall = dt.replace(tzinfo=None)
        if self._last_sunday(wall.year, 3) + timedelta(hours=1) <= wall < self._last_sunday(wall.year, 10) + timedelta(hours=1):
            return timedelta(hours=1)
        return timedelta(0)

    def fromutc(self, dt):
        # dt is naive UTC; BST runs 01:00 UTC on the last Sunday of March
        # until 01:00 UTC on the last Sunday of October.
        start = self._last_sunday(dt.year, 3) + timedelta(hours=1)
        end = self._last_sunday(dt.year, 10) + timedelta(hours=1)
        wall = dt + timedelta(hours=1) if start <= dt < end else dt
        return wall.replace(tzinfo=self)

    def utcoffset(self, dt):
        return timedelta(0) + self.dst(dt)

    def tzname(self, dt):
        return "BST" if self.dst(dt) else "GMT"


def _london_tz():
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo("Europe/London")
    except Exception:
        return _LondonFallback()


_LONDON = _london_tz()


def _load(project_dir: Path) -> Dict[str, Any]:
    path = Path(project_dir) / HISTORY_FILE
    if not path.is_file():
        raise ValueError(
            "No history.json in {}; run a recorded edit or snapshot first to start history".format(project_dir)
        )
    with path.open(encoding="utf-8") as handle:
        state = json.load(handle)
    state.setdefault("current", 1)
    state.setdefault("redo", [])
    state.setdefault("snapshots", {})
    return state


def _save(project_dir: Path, state: Dict[str, Any]) -> None:
    store._atomic_write(Path(project_dir) / HISTORY_FILE, json.dumps(state, sort_keys=True, indent=2))


def _empty_state(project_dir: Path) -> Dict[str, Any]:
    try:
        with (Path(project_dir) / "current.json").open(encoding="utf-8") as handle:
            current = int(json.load(handle).get("version", 1))
    except (OSError, ValueError, AttributeError):
        current = 1
    return {"current": current, "redo": [], "snapshots": {}}


def _disk_version(project_dir: Path) -> int | None:
    """Highest version present on disk (current.json or any v{n}.json)."""
    versions = []
    try:
        with (Path(project_dir) / "current.json").open(encoding="utf-8") as handle:
            versions.append(int(json.load(handle).get("version", 0)))
    except (OSError, ValueError, AttributeError):
        pass
    for path in Path(project_dir).glob("v*.json"):
        try:
            versions.append(int(path.name[1:-5]))
        except ValueError:
            pass
    return max(versions) if versions else None


def _load_or_create(project_dir: Path) -> Dict[str, Any]:
    try:
        return _load(project_dir)
    except ValueError:
        return _empty_state(project_dir)


def append_changelog(project_dir: Path, version: int, tool: str, args: Any,
                     agent: str | None = None, note: str = "") -> None:
    entry = {
        "version": int(version),
        "tool": tool,
        "args": args if isinstance(args, dict) else {},
        "agent": agent or "unknown-agent",
        "time": datetime.now(timezone.utc).astimezone(_london_tz()).isoformat(),
        "note": note or "",
    }
    with (Path(project_dir) / CHANGELOG_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def record_edit(project_dir: Path, tool: str, args: Any = None, agent: str | None = None, note: str = "") -> Dict[str, Any]:
    project_dir = Path(project_dir)
    with (project_dir / "current.json").open(encoding="utf-8") as handle:
        version = int(json.load(handle)["version"])
    state = _load_or_create(project_dir)
    state["current"] = version
    state["redo"] = []
    _save(project_dir, state)
    append_changelog(project_dir, version, tool, args if isinstance(args, dict) else {}, agent, note)
    return {"result": {"version": version, "changed": True},
            "note": "Recorded edit '{}' at version {}.".format(tool, version)}


def _restore_bytes(project_dir: Path, version: int) -> None:
    source = Path(project_dir) / "v{}.json".format(version)
    if not source.is_file():
        raise ValueError("Version {} not found: v{}.json is missing in {}".format(version, version, project_dir))
    store._atomic_write(Path(project_dir) / "current.json", source.read_text(encoding="utf-8"))


def undo(project_dir: Path, agent: str | None = None, note: str = "") -> Dict[str, Any]:
    project_dir = Path(project_dir)
    state = _load(project_dir)
    if state["current"] == 1:
        return {"result": {"version": 1, "changed": False},
                "note": "Already at version 1; nothing to undo."}
    state["redo"].append(state["current"])
    state["current"] = state["current"] - 1
    _restore_bytes(project_dir, state["current"])
    _save(project_dir, state)
    append_changelog(project_dir, state["current"], "undo", {}, agent, note)
    return {"result": {"version": state["current"], "changed": True},
            "note": "Undid to version {}.".format(state["current"])}


def redo(project_dir: Path, agent: str | None = None, note: str = "") -> Dict[str, Any]:
    project_dir = Path(project_dir)
    state = _load(project_dir)
    if not state["redo"]:
        return {"result": {"version": state["current"], "changed": False},
                "note": "No redo branch: there is no edit to redo because no edit was undone."}
    state["current"] = state["redo"].pop()
    _restore_bytes(project_dir, state["current"])
    _save(project_dir, state)
    append_changelog(project_dir, state["current"], "redo", {}, agent, note)
    return {"result": {"version": state["current"], "changed": True},
            "note": "Redid to version {}.".format(state["current"])}


def snapshot(project_dir: Path, label: str, agent: str | None = None, note: str = "") -> Dict[str, Any]:
    if not isinstance(label, str) or not label:
        raise ValueError("snapshot requires a non-empty label; pass a label such as 'cut1'")
    project_dir = Path(project_dir)
    state = _load_or_create(project_dir)
    state["snapshots"][label] = state["current"]
    _save(project_dir, state)
    return {"result": {"label": label, "version": state["current"]},
            "note": "Snapshot '{}' recorded at version {}.".format(label, state["current"])}


def restore_snapshot(project_dir: Path, label: str, agent: str | None = None, note: str = "") -> Dict[str, Any]:
    project_dir = Path(project_dir)
    state = _load(project_dir)
    if label not in state["snapshots"]:
        known = ", ".join(sorted(state["snapshots"])) or "(none)"
        raise ValueError("Unknown snapshot '{}'; known snapshot labels are: {}".format(label, known))
    source_version = state["snapshots"][label]
    source = project_dir / "v{}.json".format(source_version)
    if not source.is_file():
        raise ValueError("Snapshot '{}' version {} not found: v{}.json is missing in {}".format(
            label, source_version, source_version, project_dir))
    with source.open(encoding="utf-8") as handle:
        project = json.load(handle)
    disk_version = _disk_version(project_dir)
    new_version = (disk_version if disk_version is not None else state["current"]) + 1
    project["version"] = new_version
    store._write_project(project, project_dir)
    state["current"] = new_version
    state["redo"] = []
    _save(project_dir, state)
    append_changelog(project_dir, new_version, "restore_snapshot", {"label": label}, agent, note)
    return {"result": {"label": label, "version": new_version, "changed": True},
            "note": "Restored snapshot '{}' as version {}.".format(label, new_version)}


def _load_version(project_dir: Path, version: int) -> Dict[str, Any]:
    path = Path(project_dir) / "v{}.json".format(version)
    if not path.is_file():
        raise ValueError("Version {} not found: v{}.json is missing in {}".format(version, version, project_dir))
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _clips_by_id(project: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    found: Dict[str, Dict[str, Any]] = {}
    for track in project.get("tracks", []):
        for clip in track.get("clips", []):
            found[clip["clip_id"]] = {"track_id": track.get("track_id"), **clip}
    return found


def diff_versions(project_dir: Path, a: int, b: int) -> Dict[str, Any]:
    before = _load_version(project_dir, a)
    after = _load_version(project_dir, b)
    clips_a = _clips_by_id(before)
    clips_b = _clips_by_id(after)
    added = sorted(clip_id for clip_id in clips_b if clip_id not in clips_a)
    removed = sorted(clip_id for clip_id in clips_a if clip_id not in clips_b)
    moved: List[str] = []
    trimmed: List[str] = []
    for clip_id in sorted(set(clips_a) & set(clips_b)):
        first, second = clips_a[clip_id], clips_b[clip_id]
        if (first.get("track_id"), first.get("tl_in"), first.get("tl_out")) != (
                second.get("track_id"), second.get("tl_in"), second.get("tl_out")):
            moved.append(clip_id)
        if (first.get("src_in"), first.get("src_out")) != (second.get("src_in"), second.get("src_out")):
            trimmed.append(clip_id)
    settings_changed: List[str] = []
    if before.get("preset") != after.get("preset"):
        settings_changed.append("preset")
    if before.get("overlays") != after.get("overlays"):
        settings_changed.append("overlays")
    result = {"added": added, "removed": removed, "moved": moved,
              "trimmed": trimmed, "settings_changed": settings_changed}
    sentences = []
    if added:
        sentences.append("Added clips: {}.".format(", ".join(added)))
    if removed:
        sentences.append("Removed clips: {}.".format(", ".join(removed)))
    if moved:
        sentences.append("Moved clips: {}.".format(", ".join(moved)))
    if trimmed:
        sentences.append("Trimmed clips: {}.".format(", ".join(trimmed)))
    if settings_changed:
        sentences.append("Settings changed: {}.".format(", ".join(settings_changed)))
    summary = " ".join(sentences) if sentences else "No differences between versions {} and {}.".format(a, b)
    return {"result": result, "summary": summary}


def get_changelog(project_dir: Path) -> Dict[str, Any]:
    path = Path(project_dir) / CHANGELOG_FILE
    entries: List[Dict[str, Any]] = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))
    return {"result": {"entries": entries, "count": len(entries)},
            "note": "Found {} changelog entr{} for {}.".format(len(entries), "y" if len(entries) == 1 else "ies", project_dir)}
