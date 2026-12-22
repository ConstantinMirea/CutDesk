"""Tests for visual.cleanup and the compose cleanup stage (A1939)."""

import pytest

from engine import compose
from visual import cleanup

ALL_TRUE = {
    "vidstab": True,
    "deshake": True,
    "hqdn3d": True,
    "nlmeans": True,
    "unsharp": True,
    "cas": True,
}

NO_NLMEANS_CAS = dict(ALL_TRUE, nlmeans=False, cas=False)


def _fake_runner(*args, **kwargs):
    return "vidstabdetect vidstabtransform deshake hqdn3d nlmeans unsharp cas"


def _fake_runner_no_vidstabdetect(*args, **kwargs):
    return "vidstabtransform deshake hqdn3d nlmeans unsharp cas"


def test_detect_support_reports_filters(monkeypatch):
    monkeypatch.setattr(cleanup, "run_command", _fake_runner)
    assert cleanup.detect_support() == ALL_TRUE
    monkeypatch.setattr(cleanup, "run_command", _fake_runner_no_vidstabdetect)
    assert cleanup.detect_support()["vidstab"] is False


def test_stabilise_two_pass_uses_transforms_file():
    result = cleanup.stabilise(
        {"width": 1280, "height": 720}, transforms_path="stab.trf", support=ALL_TRUE
    )
    assert result["mode"] == "vidstab"
    assert result["pass1_filter"] == "vidstabdetect=shakiness=5:accuracy=15:result=stab.trf"
    assert result["pass1_filter"].endswith("result=stab.trf")
    assert result["pass2_filter"].startswith("vidstabtransform=input=stab.trf:zoom=1")
    assert result["pass2_filter"] == (
        "vidstabtransform=input=stab.trf:zoom=1,scale=1280:720:"
        "force_original_aspect_ratio=increase,crop=1280:720"
    )


def test_stabilise_falls_back_to_deshake_when_vidstab_missing():
    result = cleanup.stabilise(
        {"width": 1280, "height": 720}, transforms_path="stab.trf", support=dict(ALL_TRUE, vidstab=False)
    )
    assert result["mode"] == "deshake"
    assert result["pass1_filter"] == ""
    assert result["pass2_filter"] == "deshake"
    assert "libvidstab" in result["note"]
    assert "deshake" in result["note"]


def test_stabilise_rescales_after_crop():
    result = cleanup.stabilise(
        {"width": 1280, "height": 720}, transforms_path="stab.trf", support=ALL_TRUE
    )
    assert "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720" in result["pass2_filter"]
    with pytest.raises(ValueError, match="clip needs width and height"):
        cleanup.stabilise({"width": 0, "height": 720}, support=ALL_TRUE)
    with pytest.raises(ValueError, match="clip needs width and height"):
        cleanup.stabilise({"height": 720}, support=ALL_TRUE)


def test_denoise_and_sharpen_levels():
    assert cleanup.denoise("light", support=ALL_TRUE) == "hqdn3d=1.5:1.5:6:6"
    assert cleanup.denoise("medium", support=ALL_TRUE) == "hqdn3d=2:2:8:8"
    assert cleanup.denoise("strong", support=ALL_TRUE) == "nlmeans=s=1.5:p=7:r=15"
    assert cleanup.denoise("strong", support=NO_NLMEANS_CAS) == "hqdn3d=3:3:10:10"
    assert cleanup.sharpen("light", support=ALL_TRUE) == "cas=0.5"
    assert cleanup.sharpen("medium", support=ALL_TRUE) == "cas=0.8"
    assert cleanup.sharpen("strong", support=ALL_TRUE) == "cas=1.2"
    assert cleanup.sharpen("light", support=NO_NLMEANS_CAS) == "unsharp=5:5:0.5:5:5:0.0"
    assert cleanup.sharpen("medium", support=NO_NLMEANS_CAS) == "unsharp=5:5:0.8:5:5:0.0"
    assert cleanup.sharpen("strong", support=NO_NLMEANS_CAS) == "unsharp=5:5:1.2:5:5:0.0"
    with pytest.raises(ValueError, match="level must be one of light, medium, strong"):
        cleanup.denoise("extreme", support=ALL_TRUE)
    with pytest.raises(ValueError, match="strength must be one of light, medium, strong"):
        cleanup.sharpen("extreme", support=ALL_TRUE)


def test_compose_cleanup_stage(monkeypatch):
    assert callable(cleanup.detect_support)
    assert callable(cleanup.stabilise)
    assert callable(cleanup.denoise)
    assert callable(cleanup.sharpen)
    assert any(stage["name"] == "cleanup" for stage in compose.STAGES)
    stage = next(stage for stage in compose.STAGES if stage["name"] == "cleanup")
    monkeypatch.setattr(cleanup, "run_command", _fake_runner)
    ctx = {
        "project": {
            "render_settings": {
                "cleanup": {
                    "stabilise": {"width": 1280, "height": 720},
                    "denoise": "medium",
                    "sharpen": "medium",
                }
            }
        }
    }
    stage["apply"](ctx)
    assert len(ctx["cleanup"]) == 3
    assert ctx["cleanup"][1:] == ["hqdn3d=2:2:8:8", "cas=0.8"]
    assert ctx["cleanup"][0].startswith("vidstabtransform=input=")
    assert ctx["cleanup"][0].endswith(
        ":zoom=1,scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720"
    )
    ctx2 = {"project": {}}
    stage["apply"](ctx2)
    assert "cleanup" not in ctx2
