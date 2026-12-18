"""A1696: fail when any tracked or untracked non-ignored file contains internal paths or machine names.

A1728: hygiene hardening - both slash forms of a drive-letter Dev path are
flagged, untracked non-ignored files are scanned too, binary files are skipped
and a missing git becomes an explicit pytest.skip, never a pass.
"""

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
# Drive letter, a colon, then one or more backslashes OR forward slashes, then Dev.
_DEV_PATH_RE = re.compile(r"[A-Za-z]:(\\+|/+)Dev")


def _git_ls_files(args: list[str]) -> list[str]:
    """Run a git ls-files listing; a missing git raises, it never passes silently."""
    try:
        result = subprocess.run(
            ["git", "ls-files", *args, "-z"],
            cwd=_REPO_ROOT,
            check=True,
            capture_output=True,
        )
    except FileNotFoundError as err:
        raise pytest.skip("git not available: cannot list files to scan") from err
    return [name for name in result.stdout.decode("utf-8").split("\0") if name]


def _text_violations(text: str) -> list[str]:
    hits: list[str] = []
    for pattern in _LITERAL_PATTERNS:
        if pattern in text:
            hits.append(pattern)
    if _DEV_PATH_RE.search(text):
        hits.append("[A-Za-z]:(\\\\+|/+)Dev")
    for machine in _MACHINE_NAMES:
        if re.search(r"\b" + re.escape(machine) + r"\b", text):
            hits.append(machine)
    return hits


def find_violations(root: Path, names: list[str]) -> list[tuple[str, list[str]]]:
    """Return [(name, hits)] for files under root whose text matches a pattern.

    Binary files (undecodable as utf-8) are skipped.
    """
    violations: list[tuple[str, list[str]]] = []
    for name in names:
        if not name:
            continue
        path = (root / name).resolve()
        if path == _SELF:
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        hits = _text_violations(text)
        if hits:
            violations.append((name, hits))
    return violations


def test_no_internal_paths_in_tracked_files():
    tracked = _git_ls_files([])
    # A1728: untracked non-ignored files are scanned too.
    untracked = _git_ls_files(["-o", "--exclude-standard"])
    violations = find_violations(_REPO_ROOT, tracked + untracked)
    assert not violations, (
        "tracked file(s) contain internal paths or machine names: "
        + "; ".join(f"{name}: {hits}" for name, hits in violations)
    )