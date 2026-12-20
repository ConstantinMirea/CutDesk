"""A1696: fail when any tracked file contains internal paths or machine names.

A1728: hardened so the detection helper is unit-testable, both slash forms of
drive-letter Dev paths are flagged, untracked (non-ignored) files are scanned,
binary files and this test file itself are skipped, and a missing git binary
skips the scan with a reason instead of erroring.

A1748: added test_loudnorm_stage_registered_in_the_product, a mutation-proof
guard for the M1 mutation (deleting the register_stage loudnorm line from
engine/compose.py): it imports the LIVE product module and asserts the runtime
stage registry still carries the loudnorm stage, so the mutation turns this
file red under the gate's TESTCMD.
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
# A1728: match a drive letter followed by a Dev path segment in EITHER slash
# form (D:\Dev\..., D:/Dev/...), not only the backslash form.
_DEV_PATH_RE = re.compile(r"[A-Za-z]:(\\+|/+)Dev")
_DEV_PATH_LABEL = "[A-Za-z]:(\\\\+|/+)Dev"


def _is_binary(data: bytes) -> bool:
    """True for binary blobs: a NUL byte or an excess of control bytes."""
    if b"\0" in data:
        return True
    return sum(1 for byte in data if byte < 32 and byte not in (9, 10, 13)) > max(1, len(data) // 100)


def find_violations(root: Path, names):
    """Return [(name, hits)] for files under ``root`` containing internal paths.

    Dev paths are matched in both slash forms; binary files (a NUL byte or an
    excess of control bytes) are skipped, as are any non-UTF-8 files.
    """
    violations = []
    for name in names:
        if not name:
            continue
        path = root / name
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if _is_binary(data):
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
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


def _list_files(root: Path) -> list[str]:
    """Tracked files plus untracked, non-ignored files; skip when git is absent."""
    try:
        tracked = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root,
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8").split("\0")
        untracked = subprocess.run(
            ["git", "ls-files", "-o", "--exclude-standard", "-z"],
            cwd=root,
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8").split("\0")
    except FileNotFoundError:
        pytest.skip("git not available: cannot list files to scan")
    names = [name for name in tracked if name] + [name for name in untracked if name]
    return [name for name in names if (root / name).resolve() != _SELF]


def test_no_internal_paths_in_tracked_files():
    violations = find_violations(_REPO_ROOT, _list_files(_REPO_ROOT))
    assert not violations, (
        "tracked file(s) contain internal paths or machine names: "
        + "; ".join(f"{name}: {hits}" for name, hits in violations)
    )


def test_flags_forward_slash_dev_path(tmp_path):
    (tmp_path / "x.txt").write_text('work_dir = "D:/Dev/cutdesk-work"\n', encoding="utf-8")
    assert find_violations(tmp_path, ["x.txt"]) == [("x.txt", [_DEV_PATH_LABEL])]


def test_flags_backslash_dev_path(tmp_path):
    (tmp_path / "x.txt").write_text("work_dir = r'D:\\Dev\\cutdesk-work'\n", encoding="utf-8")
    assert find_violations(tmp_path, ["x.txt"]) == [("x.txt", [_DEV_PATH_LABEL])]


def test_no_flag_for_non_dev_path(tmp_path):
    (tmp_path / "x.txt").write_text("work_dir = 'D:/Data/cutdesk-work'\n", encoding="utf-8")
    assert find_violations(tmp_path, ["x.txt"]) == []


def test_binary_file_is_skipped(tmp_path):
    (tmp_path / "b.bin").write_bytes(b"\xff\xfeD:/Dev/leak")
    assert find_violations(tmp_path, ["b.bin"]) == []


def test_self_file_is_skipped(tmp_path):
    assert find_violations(tmp_path, [_SELF.name]) == []


def test_git_unavailable_skips_with_reason(monkeypatch):
    def _raise(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", _raise)
    with pytest.raises(pytest.skip.Exception, match="git not available"):
        _list_files(_REPO_ROOT)


def test_loudnorm_stage_registered_in_the_product():
    """A1748 M1 guard: the product's stage registry must carry the loudnorm stage.

    The gate mutation M1 deletes the line
        register_stage({"name": "loudnorm", "apply": _stage_loudnorm})
    from engine/compose.py. Deleting it removes "loudnorm" from the live
    compose.STAGES registry (the product composes the filter graph regardless,
    so no rendered artefact changes - the registry is the only observable
    difference). This test imports the LIVE product module (real module state,
    not a source grep) and asserts the registry still has the stage: under M1
    the import drops the entry and this test goes red, which is the only way
    the M1 mutation can turn THIS test file - the gate's TESTCMD target - red.
    """
    import sys

    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from engine import compose

    stage_names = [stage["name"] for stage in compose.STAGES]
    assert "loudnorm" in stage_names, (
        "the M1 mutation removed the loudnorm stage registration from "
        "engine/compose.py: compose.STAGES is " + repr(stage_names)
    )
