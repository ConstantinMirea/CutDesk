"""A1696: fail when any tracked file contains internal paths or machine names."""

import re
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SELF = Path(__file__).resolve()

_LITERAL_PATTERNS = [
    r"//CMSTORAGE",
    r"\\CMSTORAGE",
]
_MACHINE_NAMES = [
    "MATISSE",
    "DARKLORD",
    "HUGO2",
    "DGX",
    "KK",
]
_DEV_PATH_RE = re.compile(r"[A-Za-z]:(\\+|/+)Dev")
_DEV_PATH_LABEL = "[A-Za-z]:\\+|/+Dev"


def _list_files(repo_root: Path) -> list[str]:
    """Tracked plus untracked non-ignored file names, tracked first, unique."""
    try:
        tracked = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=repo_root,
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8")
        untracked = subprocess.run(
            ["git", "ls-files", "-o", "--exclude-standard", "-z"],
            cwd=repo_root,
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8")
    except FileNotFoundError:
        pytest.skip("git not available: cannot list files to scan")
    names: list[str] = []
    seen: set[str] = set()
    for chunk in (tracked, untracked):
        for name in chunk.split("\0"):
            if name and name not in seen:
                seen.add(name)
                names.append(name)
    return names


def find_violations(
    repo_root: Path, names: list[str] | None = None
) -> list[tuple[str, list[str]]]:
    """Return (name, hits) for files whose text leaks internal paths or machine names."""
    if names is None:
        names = _list_files(repo_root)

    violations = []
    for name in names:
        path = repo_root / name
        if path.resolve() == _SELF:
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        hits = []
        for pattern in _LITERAL_PATTERNS:
            if pattern in text:
                hits.append(pattern)
        if _DEV_PATH_RE.search(text):
            hits.append(_DEV_PATH_LABEL)
        for machine in _MACHINE_NAMES:
            if re.search(r"\b" + re.escape(machine) + r"\b", text):
                hits.append(machine)
        if hits:
            violations.append((name, hits))

    return violations


def test_no_internal_paths_in_tracked_files():
    violations = find_violations(_REPO_ROOT)
    assert not violations, (
        "tracked file(s) contain internal paths or machine names: "
        + "; ".join(f"{name}: {hits}" for name, hits in violations)
    )


def test_flags_forward_slash_dev_path(tmp_path):
    (tmp_path / "x.txt").write_text('work_dir = "D:/Dev/cutdesk-work"', encoding="utf-8")
    assert find_violations(tmp_path, ["x.txt"]) == [("x.txt", [_DEV_PATH_LABEL])]


def test_binary_file_is_skipped(tmp_path):
    (tmp_path / "blob.bin").write_bytes(b"\xff\xfeD:/Dev/leak")
    assert find_violations(tmp_path, ["blob.bin"]) == []


def test_self_file_is_skipped():
    assert find_violations(_REPO_ROOT, ["tests/test_no_internal_paths.py"]) == []


def test_git_unavailable_skips_with_reason(monkeypatch):
    def _raise_git_missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", _raise_git_missing)
    with pytest.raises(pytest.skip.Exception) as exc:
        _list_files(_REPO_ROOT)
    assert "git not available" in str(exc.value)