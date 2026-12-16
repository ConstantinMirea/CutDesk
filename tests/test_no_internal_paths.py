"""A1696: fail when any tracked file contains internal paths or machine names."""

import re
import subprocess
from pathlib import Path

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
_DEV_PATH_RE = re.compile(r"[A-Za-z]:\\+Dev")


def test_no_internal_paths_in_tracked_files():
    tracked = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=_REPO_ROOT,
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8").split("\0")

    violations = []
    for name in tracked:
        if not name:
            continue
        path = _REPO_ROOT / name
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
            hits.append("[A-Za-z]:\\+Dev")
        for machine in _MACHINE_NAMES:
            if re.search(r"\b" + re.escape(machine) + r"\b", text):
                hits.append(machine)
        if hits:
            violations.append((name, hits))

    assert not violations, (
        "tracked file(s) contain internal paths or machine names: "
        + "; ".join(f"{name}: {hits}" for name, hits in violations)
    )