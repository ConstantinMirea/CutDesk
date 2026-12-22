"""A1974 (COS-445): still-clip detection for image assets.

TimelineProject.add_clip must mark clips whose asset is an image (case
-insensitive .png/.jpg/.jpeg/.webp/.gif) as still clips, persist the flag
through to_project/from_project, and let the ken_burns tool succeed on them.
"""

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from timeline.edits import TimelineProject, _is_still_asset


def test_add_clip_marks_image_asset_as_still():
    project = TimelineProject()
    clip_id = project.add_clip("video", "media/still.png", 0.0, 4.0, 0.0)
    clips = project.get_timeline()["edl"]["tracks"][0]["clips"]
    clip = next(c for c in clips if c["id"] == clip_id)
    assert clip["still"] is True
    # The in/out range stays the display time of the still.
    assert clip["out_point"] - clip["in_point"] == 4.0


def test_add_clip_does_not_mark_video_asset_as_still():
    project = TimelineProject()
    project.add_clip("video", "media/a.mp4", 0.0, 5.0, 0.0)
    clip = project.get_timeline()["edl"]["tracks"][0]["clips"][0]
    assert clip.get("still") is not True


@pytest.mark.parametrize("asset_id", [
    "media/still.PNG", "media/photo.jpg", "media/photo.JPEG",
    "media/pic.webp", "media/anim.gif",
])
def test_still_detection_is_case_insensitive(asset_id):
    project = TimelineProject()
    project.add_clip("video", asset_id, 0.0, 2.0, 0.0)
    clip = project.get_timeline()["edl"]["tracks"][0]["clips"][0]
    assert clip["still"] is True


def test_still_flag_survives_to_project_and_from_project():
    project = TimelineProject()
    clip_id = project.add_clip("video", "media/still.png", 0.0, 4.0, 0.0)
    saved = project.to_project({"version": 1, "tracks": [], "asset_refs": []})
    reloaded = TimelineProject.from_project(saved)
    clips = reloaded.get_timeline()["edl"]["tracks"][0]["clips"]
    clip = next(c for c in clips if c["id"] == clip_id)
    assert clip["still"] is True
    assert clip["out_point"] - clip["in_point"] == 4.0


def test_saved_non_still_clip_has_no_still_key():
    project = TimelineProject()
    project.add_clip("video", "media/a.mp4", 0.0, 5.0, 0.0)
    saved = project.to_project({"version": 1, "tracks": [], "asset_refs": []})
    assert "still" not in saved["tracks"][0]["clips"][0]


def test_ken_burns_succeeds_on_still_clip(tmp_path, monkeypatch):
    import cutdesk_mcp.tools
    from project import store

    # store.DEFAULT_WORK_DIR is captured at import time, so redirect both the
    # env var and the store default; monkeypatch restores both.
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))

    created = cutdesk_mcp.tools.TOOLS["create_project"][1]({"name": "still", "preset": "shorts"})
    project_id = created["result"]["name"]
    added = cutdesk_mcp.tools.TOOLS["add_clip"][1](
        {"project_id": project_id, "track": "video", "asset_id": "media/still.png",
         "in": 0.0, "out": 4.0, "at": 0.0})
    clip_id = added["result"]["clip_id"]
    result = cutdesk_mcp.tools.TOOLS["ken_burns"][1]({
        "project_id": project_id, "clip_id": clip_id,
        "start_rect": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        "end_rect": {"x": 0.5, "y": 0.5, "width": 0.5, "height": 0.5},
    })
    assert result["result"]["ken_burns"]["clip_id"] == clip_id


def test_imported_png_asset_is_still_and_ken_burns_succeeds(tmp_path, monkeypatch):
    import cutdesk_mcp.tools
    from project import store

    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))

    fixture = Path(__file__).resolve().parent / "fixtures" / "placeholder-logo.png"
    still_path = tmp_path / "still.png"
    shutil.copyfile(fixture, still_path)

    created = cutdesk_mcp.tools.TOOLS["create_project"][1]({"name": "imported-still", "preset": "shorts"})
    project_id = created["result"]["name"]
    imported = cutdesk_mcp.tools.TOOLS["import_asset"][1]({"path": str(still_path)})
    asset_id = imported["result"]["asset_id"]
    assert len(asset_id) == 64 and all(c in "0123456789abcdefABCDEF" for c in asset_id)

    added = cutdesk_mcp.tools.TOOLS["add_clip"][1](
        {"project_id": project_id, "track": "video", "asset_id": asset_id,
         "in": 0.0, "out": 4.0, "at": 0.0})
    clip_id = added["result"]["clip_id"]
    timeline = cutdesk_mcp.tools.TOOLS["get_timeline"][1]({"project_id": project_id})
    clips = [c for track in timeline["result"]["edl"]["tracks"] for c in track["clips"]]
    clip = next(c for c in clips if c["id"] == clip_id)
    assert clip["still"] is True

    result = cutdesk_mcp.tools.TOOLS["ken_burns"][1]({
        "project_id": project_id, "clip_id": clip_id,
        "start_rect": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        "end_rect": {"x": 0.5, "y": 0.5, "width": 0.5, "height": 0.5},
    })
    assert result["result"]["ken_burns"]["clip_id"] == clip_id
    # Legacy id-extension fallback and unknown-hex behaviour.
    assert _is_still_asset("media/still.png") is True
    assert _is_still_asset("media/a.mp4") is False
    assert _is_still_asset("0" * 64) is False