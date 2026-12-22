"""A1913: tests for visual.qc and the qc MCP tool (real ffmpeg fixtures)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visual import qc as qc_module
from visual.qc import CHECKS, check_av_drift, check_black, check_clipping, check_frozen
from visual.qc import check_audio_dropout, check_garbled_text, check_lip_sync, qc

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg/ffprobe are needed for real fixtures")


def _run(cmd):
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)


def _encode(path, inputs, filter_complex, maps):
    cmd = ["ffmpeg", "-hide_banner", "-y"]
    for kind, spec in inputs:
        cmd += ["-f", "lavfi", "-i", spec]
    cmd += ["-filter_complex", filter_complex]
    for m in maps:
        cmd += ["-map", m]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)]
    _run(cmd)
    return path


def _clean(tmp_path, name="clean.mp4"):
    return _encode(tmp_path / name,
                   [("v", "testsrc=s=320x240:r=25:d=4"), ("a", "sine=frequency=1000:sample_rate=44100:d=4")],
                   "[1:a]volume=0.5[a]", ["0:v", "[a]"])


def _black(tmp_path):
    return _encode(tmp_path / "black.mp4",
                   [("v", "color=c=red:s=320x240:r=25:d=1"),
                    ("v", "color=c=black:s=320x240:r=25:d=0.5"),
                    ("v", "color=c=red:s=320x240:r=25:d=1.5"),
                    ("a", "sine=frequency=1000:sample_rate=44100:d=3")],
                   "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v];[3:a]volume=0.5[a]",
                   ["[v]", "[a]"])


def _frozen(tmp_path):
    return _encode(tmp_path / "frozen.mp4",
                   [("v", "testsrc=s=320x240:r=25:d=0.5"),
                    ("v", "color=c=red:s=320x240:r=25:d=2.5"),
                    ("v", "testsrc=s=320x240:r=25:d=0.5"),
                    ("a", "sine=frequency=1000:sample_rate=44100:d=3.5")],
                   "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v];[3:a]volume=0.5[a]",
                   ["[v]", "[a]"])


def _silence(tmp_path):
    return _encode(tmp_path / "silence.mp4",
                   [("v", "testsrc=s=320x240:r=25:d=3"),
                    ("a", "sine=frequency=1000:sample_rate=44100:d=1"),
                    ("a", "anullsrc=r=44100:cl=stereo:d=0.3"),
                    ("a", "sine=frequency=1000:sample_rate=44100:d=1.7")],
                   "[1:a][2:a][3:a]concat=n=3:v=0:a=1[a]", ["0:v", "[a]"])


def _clipped(tmp_path):
    return _encode(tmp_path / "clipped.mp4",
                   [("v", "testsrc=s=320x240:r=25:d=3"),
                    ("a", "sine=frequency=1000:sample_rate=44100:d=3")],
                   "[1:a]volume=2.0[a]", ["0:v", "[a]"])


def _drifted(tmp_path):
    return _encode(tmp_path / "drift.mp4",
                   [("v", "testsrc=s=320x240:r=25:d=3"),
                    ("a", "sine=frequency=1000:sample_rate=44100:d=3")],
                   "[1:a]volume=0.5,adelay=200|200[a]", ["0:v", "[a]"])


def test_checks_tuple():
    assert CHECKS == ("black", "frozen", "audio_dropout", "clipping", "av_drift",
                      "garbled_text", "lip_sync")


def test_clean_asset_passes(tmp_path):
    clean = _clean(tmp_path)
    report = qc(str(clean), ocr=lambda frame: [], judge=lambda text: False,
                detect_faces=lambda frame: None)
    assert report["source"] == str(clean)
    assert set(report["checks"]) == set(CHECKS)
    for name, entry in report["checks"].items():
        assert entry["status"] in ("pass", "skipped"), (name, entry)
        assert isinstance(entry["events"], list) and isinstance(entry["message"], str)
        assert isinstance(entry["result"], dict)
    assert report["overall"] == "pass"


def test_black_fails_with_timestamp(tmp_path):
    result = check_black(_black(tmp_path))
    assert result["status"] == "fail" and result["events"]
    assert abs(result["events"][0]["start"] - 1.0) <= 0.2


def test_frozen_warns_with_timestamp(tmp_path):
    result = check_frozen(_frozen(tmp_path))
    assert result["status"] == "warn" and result["events"]
    assert abs(result["events"][0]["start"] - 0.5) <= 0.2


def test_audio_dropout_fails_with_timestamp(tmp_path):
    result = check_audio_dropout(_silence(tmp_path))
    assert result["status"] == "fail" and result["events"]
    assert abs(result["events"][0]["start"] - 1.0) <= 0.2


def test_clipping_fails(tmp_path):
    result = check_clipping(_clipped(tmp_path))
    assert result["status"] == "fail" and result["events"]
    assert result["result"].get("peak_level_db") is not None


def test_av_drift_fails(tmp_path):
    result = check_av_drift(_drifted(tmp_path))
    assert result["status"] == "fail" and result["events"]
    assert max(result["result"].get("start_delta_ms", 0),
               result["result"].get("duration_delta_ms", 0)) > 100
    assert abs(result["events"][0]["start"] - 0.0) <= 0.2


def test_garbled_no_text_skipped(tmp_path):
    result = check_garbled_text(_clean(tmp_path), ocr=lambda frame: [], judge=lambda t: False)
    assert result["status"] == "skipped" and result["message"] == "no on-screen text"


def test_garbled_nonsense_fails(tmp_path):
    result = check_garbled_text(_clean(tmp_path), ocr=lambda frame: ["@@## gibberish ??"],
                                judge=lambda text: True)
    assert result["status"] == "fail" and result["events"]


def test_garbled_unconfigured_skipped(tmp_path, monkeypatch):
    import engine.models as models

    def boom(*a, **k):
        raise models.ModelConfigError("[models.vision] is not configured")

    monkeypatch.setattr(qc_module._models, "get_model", boom)
    result = check_garbled_text(_clean(tmp_path))
    assert result["status"] == "skipped" and result["message"].startswith("not configured:")


def test_lip_sync_no_faces_skipped(tmp_path):
    result = check_lip_sync(_clean(tmp_path), detect_faces=lambda frame: None)
    assert result["status"] == "skipped" and result["message"] == "no faces detected"


def test_lip_sync_200ms_lag(tmp_path):
    speech = [0.0, 1.0] * 12 + [0.0]
    mouth = speech[5:] + [0.0] * 5
    result = check_lip_sync(
        _clean(tmp_path), detect_faces=lambda frame: (10, 10, 50, 50),
        extract_envelope=lambda path, box, duration: (mouth, speech))
    assert abs(result["result"]["offset_ms"] - 200) <= 40
    assert result["result"]["confidence"] > 0.0
    assert result["status"] in ("warn", "fail") and result["events"]


def test_qc_project_data_resolution(tmp_path):
    clean = _clean(tmp_path)
    project = {"name": "p1", "tracks": [{"track_id": "video", "kind": "video", "clips": [
        {"clip_id": "c1", "asset_ref": "asset-1", "src_in": 0.0, "src_out": 4.0,
         "tl_in": 0.0, "tl_out": 4.0}]}]}
    report = qc(project=project, project_data={"asset-1": {"path": str(clean)}},
                ocr=lambda frame: [], judge=lambda t: False, detect_faces=lambda frame: None)
    assert report["source"] == "p1" and report["overall"] == "pass"


class _FakeRegistry:
    def __init__(self):
        self.added = {}

    def add(self, name, description, schema, handler, write=False):
        self.added[name] = {"description": description, "schema": schema,
                            "handler": handler, "write": write}


def test_mcp_qc_registration_and_handlers(tmp_path, monkeypatch):
    from cutdesk_mcp import tools_intel

    registry = _FakeRegistry()
    tools_intel.register(registry)
    assert registry.added["qc"]["write"] is False
    assert "quality checks" in registry.added["qc"]["description"]
    assert registry.added["qc"]["schema"]["properties"] == {
        "output": {"type": "string"}, "project": {"type": "string"}}
    assert "required" not in registry.added["qc"]["schema"]
    handler = registry.added["qc"]["handler"]
    clean = _clean(tmp_path)
    monkeypatch.setattr(qc_module, "qc",
                        lambda output=None, project=None, **k: {
                            "source": output or project, "overall": "pass", "checks": {}})
    out = handler({"output": str(clean)})
    assert out["result"]["source"] == str(clean)
    assert out["note"] == "pass quality for {}".format(str(clean))
    out = handler({"project": "p1"})
    assert out["result"]["source"] == "p1"
    assert out["note"] == "pass quality for p1"
