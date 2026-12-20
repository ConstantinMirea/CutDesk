"""Filesystem persistence for JSON-only CutDesk projects."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

from project import model

from engine import config

DEFAULT_WORK_DIR = str(config.work_dir())


def _work_dir(work_dir: str | os.PathLike | None) -> Path:
    return Path(DEFAULT_WORK_DIR if work_dir is None else work_dir).resolve()


def _project_dir(name: str, work_dir: str | os.PathLike | None) -> Path:
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Project name must be a single path component")
    root = _work_dir(work_dir)
    project_dir = root / "projects" / name
    if os.path.commonpath((str(root), str(project_dir.resolve()))) != str(root):
        raise ValueError("Project path must remain inside work_dir")
    return project_dir


def _atomic_write(path: Path, contents: str) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(contents, encoding="utf-8")
    os.replace(temporary, path)


def _write_project(project: dict, project_dir: Path) -> None:
    model.validate_project(project)
    contents = model.canonical_json(project)
    _atomic_write(project_dir / f"v{project['version']}.json", contents)
    _atomic_write(project_dir / "current.json", contents)


def create_project(name: str, preset: str, work_dir=None) -> dict:
    project_dir = _project_dir(name, work_dir)
    if project_dir.exists():
        raise FileExistsError("project '{}' already exists".format(name))
    project_dir.mkdir(parents=True, exist_ok=False)
    project = model.new_project(name, preset)
    _write_project(project, project_dir)
    return project


def open_project(name: str, work_dir=None) -> dict:
    current = _project_dir(name, work_dir) / "current.json"
    if not current.is_file():
        raise FileNotFoundError("project '{}' not found".format(name))
    with current.open(encoding="utf-8") as project_file:
        return model.migrate_project(json.load(project_file))


def list_projects(work_dir=None) -> list[str]:
    projects = _work_dir(work_dir) / "projects"
    if not projects.is_dir():
        return []
    return sorted(path.name for path in projects.iterdir() if path.is_dir())


def duplicate_project(name: str, new_name: str, work_dir=None) -> dict:
    original = open_project(name, work_dir)
    duplicate = dict(original)
    duplicate["name"] = new_name
    duplicate["version"] = model.PROJECT_SCHEMA_VERSION
    duplicate["created_at"] = model.new_project(new_name, duplicate["preset"])["created_at"]
    project_dir = _project_dir(new_name, work_dir)
    if project_dir.exists():
        raise FileExistsError("project '{}' already exists".format(new_name))
    project_dir.mkdir(parents=True, exist_ok=False)
    _write_project(duplicate, project_dir)
    return duplicate


def delete_project(name: str, work_dir=None) -> None:
    project_dir = _project_dir(name, work_dir)
    if not project_dir.exists():
        raise FileNotFoundError("project '{}' not found".format(name))
    shutil.rmtree(project_dir)


def save_project(project: dict, work_dir=None) -> dict:
    project_dir = _project_dir(project["name"], work_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    model.bump_version(project)
    _write_project(project, project_dir)
    return project
