"""A1753: hermetic tests for visual.reframe and the compose reframe stage."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import compose  # noqa: E402
from project import model  # noqa: E402
from visual import reframe  # noqa: E402


def _project():
    project = model.new_project("demo", "16:9")
    model.add_track(project, "v1", "video")
    model.add_clip(
        project,
        "v1",
        {"clip_id": "c1", "asset_ref": "asset-1", "src_in": 0.0, "src_out": 6.0,
         "tl_in": 0.0, "tl_out": 6.0},
    )
    return project


def _fake_probe(**overrides):
    meta = {"width": 1920, "height": 1080, "duration": 6.0, "sha256": "sha-1"}
    meta.update(overrides)
    return lambda _source: dict(meta)


def _fake_sample_frames(times, frame_dir):
    directory = Path(frame_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return [(t, directory / f"frame_{i}.jpg") for i, t in enumerate(times)]


def _install_sample_frames(monkeypatch, tmp_path):
    monkeypatch.setattr(reframe, "_sample_frames", lambda _source, times, frame_dir: _fake_sample_frames(times, frame_dir))


class _DummyCv2:
    pass


def test_missing_opencv_raises_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(reframe, "_load_cv2", lambda: None)
    with pytest.raises(reframe.ReframeDependencyError, match="opencv-python"):
        reframe.reframe(_project(), aspect="9:16", mode="crop", track="face",
                        probe=_fake_probe(), frame_dir=tmp_path, cache_dir=tmp_path)


def test_centre_fallback_when_no_face(monkeypatch, tmp_path):
    monkeypatch.setattr(reframe, "_load_cv2", lambda: _DummyCv2)
    monkeypatch.setattr(reframe, "detect_faces", lambda _path, **_kw: [])
    _install_sample_frames(monkeypatch, tmp_path)
    result = reframe.reframe(_project(), aspect="9:16", mode="crop", track="face",
                             probe=_fake_probe(), frame_dir=tmp_path, cache_dir=tmp_path)
    assert result["source"] == "centre"
    assert result["filter"] == "crop=608:1080:x=656:y=0"
    assert [s["x"] for s in result["segments"]] == [656]


def test_jitter_bound(monkeypatch, tmp_path):
    monkeypatch.setattr(reframe, "_load_cv2", lambda: _DummyCv2)
    centres = [0.2, 0.8] * 4

    def fake_detect(path, **_kw):
        index = int(Path(path).stem.split("_")[1])
        centre = centres[index]
        x = centre * 1920 - 50
        return [{"x": int(x), "y": 100, "w": 100, "h": 100}]

    monkeypatch.setattr(reframe, "detect_faces", fake_detect)
    _install_sample_frames(monkeypatch, tmp_path)
    result = reframe.reframe(_project(), aspect="9:16", mode="crop", track="face",
                             probe=_fake_probe(duration=4.0), frame_dir=tmp_path, cache_dir=tmp_path,
                             sample_fps=2.0)
    assert len(result["segments"]) == 8
    segments = result["segments"]
    smoothed_jitter = max(abs(segments[i + 1]["x"] - segments[i]["x"]) for i in range(len(segments) - 1))
    raw_xs = [round(c * (1920 - 608)) for c in centres]
    raw_jitter = max(abs(raw_xs[i + 1] - raw_xs[i]) for i in range(len(raw_xs) - 1))
    assert smoothed_jitter <= 0.5 * raw_jitter


def test_two_faces_picks_largest(monkeypatch, tmp_path):
    monkeypatch.setattr(reframe, "_load_cv2", lambda: _DummyCv2)
    monkeypatch.setattr(
        reframe, "detect_faces",
        lambda _path, **_kw: [
            {"x": 100, "y": 100, "w": 100, "h": 100},
            {"x": 1000, "y": 100, "w": 400, "h": 400},
        ],
    )
    _install_sample_frames(monkeypatch, tmp_path)
    result = reframe.reframe(_project(), aspect="9:16", mode="crop", track="face",
                             probe=_fake_probe(), frame_dir=tmp_path, cache_dir=tmp_path)
    assert result["track_centres"][0] == 1200 / 1920


def test_subject_leaving_frame_holds_centre(monkeypatch, tmp_path):
    monkeypatch.setattr(reframe, "_load_cv2", lambda: _DummyCv2)

    def fake_subject(path):
        index = int(Path(path).stem.split("_")[1])
        if index == 3:
            return None
        return {"x": int(0.3 * 1920 - 50), "y": 100, "w": 100, "h": 100}

    monkeypatch.setattr(reframe, "detect_subject", fake_subject)
    _install_sample_frames(monkeypatch, tmp_path)
    result = reframe.reframe(_project(), aspect="9:16", mode="crop", track="subject",
                             probe=_fake_probe(), frame_dir=tmp_path, cache_dir=tmp_path)
    assert result["track_centres"][3] is None
    assert result["segments"][3]["x"] == result["segments"][2]["x"]


def test_vertical_to_9x16_is_noop():
    result = reframe.reframe(
        _project(), aspect="9:16", mode="crop", track="none",
        probe=_fake_probe(width=1080, height=1920, sha256="sha-v"),
    )
    assert result["filter"] == ""
    assert result["segments"] == []
    assert result["source"] == "none"


def test_tracking_cached_per_asset_sha(monkeypatch, tmp_path):
    monkeypatch.setattr(reframe, "_load_cv2", lambda: _DummyCv2)
    calls = []

    def fake_detect(path, **_kw):
        calls.append(path)
        return [{"x": 100, "y": 100, "w": 100, "h": 100}]

    monkeypatch.setattr(reframe, "detect_faces", fake_detect)
    _install_sample_frames(monkeypatch, tmp_path)
    kwargs = dict(probe=_fake_probe(), frame_dir=tmp_path, cache_dir=tmp_path)
    first = reframe.reframe(_project(), aspect="9:16", mode="crop", track="face", **kwargs)
    second = reframe.reframe(_project(), aspect="9:16", mode="crop", track="face", **kwargs)
    assert len(calls) == len(first["segments"])
    assert first["cached"] is False
    assert second["cached"] is True
    assert first["segments"] == second["segments"]


def test_sendcmd_keyframes_emitted(monkeypatch, tmp_path):
    monkeypatch.setattr(reframe, "_load_cv2", lambda: _DummyCv2)
    monkeypatch.setattr(
        reframe, "detect_faces",
        lambda _path, **_kw: [{"x": 500, "y": 100, "w": 100, "h": 100}],
    )
    _install_sample_frames(monkeypatch, tmp_path)
    result = reframe.reframe(_project(), aspect="9:16", mode="crop", track="face",
                             probe=_fake_probe(duration=1.5), frame_dir=tmp_path,
                             cache_dir=tmp_path, sample_fps=2.0)
    assert result["filter"].startswith("sendcmd=c='")
    assert ",crop=608:1080:x=" in result["filter"]
    assert result["filter"].count(" crop x ") == 3


def test_pad_blur_pad_fill_filters():
    project = _project()
    pad = reframe.reframe(project, aspect="9:16", mode="pad", track="none", probe=_fake_probe())
    assert "pad=608:1080:(ow-iw)/2:(oh-ih)/2" in pad["filter"]
    blur = reframe.reframe(project, aspect="9:16", mode="blur-pad", track="none", probe=_fake_probe())
    assert "gblur=sigma=20" in blur["filter"]
    fill = reframe.reframe(project, aspect="9:16", mode="fill", track="none", probe=_fake_probe())
    assert "force_original_aspect_ratio=increase,crop=608:1080" in fill["filter"]
    crop = reframe.reframe(project, aspect="9:16", mode="crop", track="none", probe=_fake_probe())
    assert "sendcmd" not in crop["filter"]


def test_compose_reframe_stage():
    assert any(stage["name"] == "reframe" for stage in compose.STAGES)
    stage = next(stage for stage in compose.STAGES if stage["name"] == "reframe")
    project = _project()
    project["render_settings"] = {
        "reframe": {"aspect": "9:16", "mode": "crop", "track": "none", "probe": _fake_probe()}
    }
    ctx = {"project": project}
    stage["apply"](ctx)
    assert ctx["reframe"]["filter"] == "crop=608:1080:x=656:y=0"

    plain = _project()
    ctx2 = {"project": plain}
    stage["apply"](ctx2)
    assert "reframe" not in ctx2


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="aspect must be one of 9:16, 1:1, 4:5, 16:9"):
        reframe.reframe(_project(), aspect="3:2", probe=_fake_probe())
    with pytest.raises(ValueError, match="mode must be one of crop, pad, blur-pad, fill"):
        reframe.reframe(_project(), mode="warp", probe=_fake_probe())
    with pytest.raises(ValueError, match="track must be one of none, face, subject"):
        reframe.reframe(_project(), track="eyes", probe=_fake_probe())
    with pytest.raises(ValueError, match="sample_fps must be between 2 and 5"):
        reframe.reframe(_project(), probe=_fake_probe(), sample_fps=1.0)
    with pytest.raises(ValueError, match="tracked reframe requires mode='crop'"):
        reframe.reframe(_project(), mode="pad", track="face", probe=_fake_probe())
