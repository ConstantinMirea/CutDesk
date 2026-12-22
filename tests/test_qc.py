"""A1913: quality-check tests for visual.qc and the CutDesk qc MCP tool.

Fixtures are tiny real media files built with ffmpeg in tmp_path: colour
bars plus a 1 kHz sine, with one injected fault per fixture (0.5 s black at
t=1.0, a 2.5 s frozen still, 0.3 s silence at t=1.0, a clipped 0 dBFS tone,
audio delayed 200 ms). Model-backed backends (vision model, GPU lock) are
mocked at the module that uses them; the only subprocesses are ffmpeg/ffprobe.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cutdesk_mcp.tools_intel
from visual import qc as qc_module


def _run_ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-y", *args], check=True,
                   capture_output=True)


def _base(path: Path, duration: float = 4.0) -> str:
    """Colour bars plus 1 kHz sine at 0.5 volume, encoded with libx264."""
    _run_ffmpeg(
        "-f", "lavfi", "-i",
        "testsrc2=size=320x180:rate=25:duration={:g}".format(duration),
        "-f", "lavfi", "-i",
        "sine=frequency=1000:sample_rate=44100:duration={:g}".format(duration),
        "-af", "volume=0.5", "-c:v", "libx264", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-t", "{:g}".format(duration),
        str(path),
    )
    return str(path)


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    return _base(tmp_path_factory.mktemp("qc") / "clean.mp4")


@pytest.fixture(scope="module")
def black_asset(tmp_path_factory):
    """0.5 s black segment inserted at t=1.0."""
    folder = tmp_path_factory.mktemp("qc_black")
    head = _base(folder / "head.mp4", duration=1.0)
    tail = _base(folder / "tail.mp4", duration=2.5)
    _run_ffmpeg(
        "-f", "lavfi", "-i", "color=c=black:size=320x180:r=25:d=0.5",
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo:d=0.5",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", str(folder / "black.mp4"),
    )
    _run_ffmpeg("-i", head, "-i", str(folder / "black.mp4"), "-i", tail,
                "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v];"
                                   "[0:a][1:a][2:a]concat=n=3:v=0:a=1[a]",
                "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "aac", str(folder / "black_final.mp4"))
    return str(folder / "black_final.mp4")


@pytest.fixture(scope="module")
def frozen_asset(tmp_path_factory):
    """A 2.5 s frozen still segment between two moving segments."""
    folder = tmp_path_factory.mktemp("qc_frozen")
    head = _base(folder / "head.mp4", duration=1.0)
    tail = _base(folder / "tail.mp4", duration=0.5)
    still = str(folder / "still.mp4")
    _run_ffmpeg("-f", "lavfi", "-i", "color=c=red:size=320x180:r=25:d=2.5",
                "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=44100:duration=2.5",
                "-af", "volume=0.5", "-c:v", "libx264", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "aac", still)
    _run_ffmpeg("-i", head, "-i", still, "-i", tail,
                "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v];"
                                   "[0:a][1:a][2:a]concat=n=3:v=0:a=1[a]",
                "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "aac", str(folder / "frozen.mp4"))
    return str(folder / "frozen.mp4")


@pytest.fixture(scope="module")
def dropout_asset(tmp_path_factory):
    """0.3 s silence at t=1.0, with speech (tone) on both sides."""
    folder = tmp_path_factory.mktemp("qc_dropout")
    _run_ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=4",
        "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=44100:duration=1",
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo:d=0.3",
        "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=44100:duration=2.7",
        "-filter_complex",
        "[1:a][2:a][3:a]concat=n=3:v=0:a=1[a]",
        "-map", "0:v", "-map", "[a]", "-af", "volume=0.5",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(folder / "dropout.mp4"),
    )
    return str(folder / "dropout.mp4")


@pytest.fixture(scope="module")
def clipped_asset(tmp_path_factory):
    """1 kHz tone boosted to 0 dBFS (clipped) with colour bars."""
    folder = tmp_path_factory.mktemp("qc_clipped")
    _run_ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=1000:sample_rate=44100:duration=3",
        "-af", "volume=2.0", "-c:v", "libx264", "-crf", "18",
        "-pix_fmt", "yuv420p", "-c:a", "aac", str(folder / "clipped.mp4"),
    )
    return str(folder / "clipped.mp4")


@pytest.fixture(scope="module")
def drift_asset(tmp_path_factory):
    """Clean asset with the audio delayed 200 ms (adelay=200)."""
    folder = tmp_path_factory.mktemp("qc_drift")
    source = _base(folder / "source.mp4")
    _run_ffmpeg("-i", source, "-af", "adelay=200:all=1", "-c:v", "copy",
                "-c:a", "aac", str(folder / "drift.mp4"))
    return str(folder / "drift.mp4")


def _event_within(check: dict, expected: float, tolerance: float = 0.2) -> bool:
    return any(abs(event["start"] - expected) <= tolerance or
               abs(event["end"] - expected) <= tolerance
               for event in check["events"])


def test_clean_asset_passes(clean):
    report = qc_module.qc(clean)
    assert report["overall"] == "pass"
    assert set(report["checks"]) == set(qc_module.CHECKS)
    for name, check in report["checks"].items():
        assert check["status"] in ("pass", "skipped"), (name, check)


def test_black_fails_with_timestamp(black_asset):
    check = qc_module.check_black(black_asset)
    assert check["status"] == "fail"
    assert _event_within(check, 1.0)


def test_frozen_warns_with_timestamp(frozen_asset):
    check = qc_module.check_frozen(frozen_asset)
    assert check["status"] == "warn"
    assert _event_within(check, 1.0)


def test_audio_dropout_fails_with_timestamp(dropout_asset):
    check = qc_module.check_audio_dropout(dropout_asset)
    assert check["status"] == "fail"
    assert _event_within(check, 1.0)


def test_clipping_fails(clipped_asset):
    check = qc_module.check_clipping(clipped_asset)
    assert check["status"] == "fail"


def test_av_drift_fails_with_delta(drift_asset):
    check = qc_module.check_av_drift(drift_asset)
    assert check["status"] == "fail"
    assert check["result"].get("start_delta_ms") or check["result"].get("duration_delta_ms")


def test_garbled_no_text_is_skipped(clean):
    check = qc_module.check_garbled_text(clean, ocr=lambda frame: [],
                                         judge=lambda frame, text: False)
    assert check["status"] == "skipped"
    assert check["message"] == "no on-screen text"


def test_garbled_text_fails(clean):
    check = qc_module.check_garbled_text(
        clean,
        ocr=lambda frame: ["@@@ ### garbl3d $$$"],
        judge=lambda frame, text: True,
    )
    assert check["status"] == "fail"
    assert check["events"]


def test_garbled_unconfigured_is_skipped(clean, monkeypatch):
    def boom(role, *args, **kwargs):
        raise RuntimeError("no vision model configured")

    monkeypatch.setattr("engine.models.get_model", boom)
    check = qc_module.check_garbled_text(clean)
    assert check["status"] == "skipped"
    assert check["message"].startswith("not configured:")


def test_lip_sync_no_faces_is_skipped(clean):
    check = qc_module.check_lip_sync(clean, detect_faces=lambda frame: None,
                                     extract_envelope=lambda path, box: ([], []))
    assert check["status"] == "skipped"
    assert check["message"] == "no faces detected"


def test_lip_sync_200ms_lag(clean):
    speech = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    mouth = [0.0] * 5 + speech[:7]  # speech shifted 5 x 40 ms = 200 ms
    check = qc_module.check_lip_sync(
        clean,
        detect_faces=lambda frame: (10, 10, 50, 50),
        extract_envelope=lambda path, box: (mouth, speech),
    )
    assert check["result"]["offset_ms"] == pytest.approx(200, abs=40)
    assert check["result"]["confidence"] > 0.0
    assert check["status"] in ("warn", "fail")


def test_qc_project_data_resolution(clean):
    project_data = {"asset-1": {"path": clean, "probe": {"sha256": "asset-1"}}}
    report = qc_module.qc(project="p1", project_data=project_data)
    assert report["source"] == "p1"
    assert report["overall"] == "pass"


class _FakeRegistry:
    def __init__(self):
        self.calls = {}

    def add(self, name, description, schema, handler, write=False):
        self.calls[name] = {"description": description, "schema": schema,
                            "handler": handler, "write": write}


def test_mcp_qc_registration(clean):
    registry = _FakeRegistry()
    cutdesk_mcp.tools_intel.register(registry)
    assert "qc" in registry.calls
    assert registry.calls["qc"]["write"] is False
    assert registry.calls["qc"]["schema"]["properties"]["output"]["type"] == "string"
    assert registry.calls["qc"]["schema"]["properties"]["project"]["type"] == "string"
    assert not registry.calls["qc"]["schema"].get("required")

    handler = registry.calls["qc"]["handler"]
    by_output = handler({"output": clean})
    assert by_output["result"]["source"] == clean
    assert by_output["note"].startswith(by_output["result"]["overall"])

    project_data = {"asset-1": {"path": clean, "probe": {"sha256": "asset-1"}}}
    by_project = handler({"project": "p1", "project_data": project_data})
    assert by_project["result"]["source"] == "p1"
    assert by_project["note"].startswith(by_project["result"]["overall"])
    assert by_project["result"]["overall"] == "pass"
