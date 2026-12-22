import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.compose
import visual.layout
from presets.platforms import Preset
from timeline.edits import TimelineProject


def _clip(clip_id, duration=10.0, width=1920, height=1080):
    return {"id": clip_id, "width": width, "height": height, "duration": duration}


def test_pip_top_right_geometry_and_safe_zone():
    plan = visual.layout.pip(
        {"id": "p", "width": 1920, "height": 1080, "duration": 10.0},
        "top-right", 0.25, 4, 12, frame_width=1920, frame_height=1080,
    )
    assert len(plan["cells"]) == 1
    cell = plan["cells"][0]
    assert cell["width"] == 480
    assert cell["height"] == 270
    assert cell["x"] == 1344
    assert cell["y"] == 54
    assert cell["border"] == 4
    assert cell["radius"] == 12


def test_pip_rejects_bad_position_scale_and_radius():
    clip = {"id": "p", "width": 1920, "height": 1080, "duration": 10.0}
    with pytest.raises(ValueError):
        visual.layout.pip(clip, "middle", 0.25, 0, 0)
    with pytest.raises(ValueError):
        visual.layout.pip(clip, "top-right", 0.0, 0, 0)
    with pytest.raises(ValueError):
        visual.layout.pip(clip, "top-right", 1.2, 0, 0)
    with pytest.raises(ValueError):
        visual.layout.pip(clip, "top-right", 0.25, 0, 200)


def test_split_h2_cells_and_durations_shortest_longest_loop():
    clips = [_clip("a", 10.0), _clip("b", 4.0)]
    plan = visual.layout.split_screen(clips)
    assert plan["duration"] == 4.0
    assert [c["x"] for c in plan["cells"]] == [96, 960]
    assert [c["width"] for c in plan["cells"]] == [864, 864]
    assert [c["y"] for c in plan["cells"]] == [54, 54]
    assert [c["height"] for c in plan["cells"]] == [972, 972]

    looping = visual.layout.split_screen(clips, loop=True)
    assert looping["duration"] == 10.0
    assert looping["cells"][0]["loop"] is False
    assert looping["cells"][1]["loop"] is True


def test_split_v2_portrait_9_16_stacks_vertically():
    plan = visual.layout.split_screen(
        [_clip("a", 10.0), _clip("b", 4.0)], layout="v2", frame_width=1080, frame_height=1920
    )
    assert [c["x"] for c in plan["cells"]] == [54, 54]
    assert [c["width"] for c in plan["cells"]] == [972, 972]
    assert plan["cells"][0]["y"] == 96
    assert plan["cells"][0]["height"] == 864
    assert plan["cells"][1]["y"] == 960
    assert plan["cells"][1]["height"] == 864


def test_split_grid4_uses_four_safe_cells():
    plan = visual.layout.split_screen([_clip(str(i)) for i in range(4)], layout="grid4")
    assert len(plan["cells"]) == 4
    origins = [(c["x"], c["y"]) for c in plan["cells"]]
    assert len(set(origins)) == 4
    mx, my = visual.layout.safe_margins(1920, 1080)
    for cell in plan["cells"]:
        assert cell["x"] >= mx and cell["y"] >= my
        assert cell["x"] + cell["width"] <= 1920 - mx
        assert cell["y"] + cell["height"] <= 1080 - my


def test_z_order_pixel_respects_layer_order():
    project = TimelineProject()
    project.add_clip("video", "asset-base", 0.0, 10.0, 0.0)
    project.add_clip("overlay", "asset-top", 0.0, 10.0, 0.0)
    tracks = project.get_timeline()["edl"]["tracks"]
    tracks[0]["clips"][0]["id"] = "base"
    tracks[2]["clips"][0]["id"] = "top"
    project.set_layer_order(["video", "overlay", "audio"])
    project_dict = {
        "tracks": project.get_timeline()["edl"]["tracks"],
        "render_settings": {"layout": {"mode": "split", "layout": "h2"}},
    }
    ctx = {
        "project": project_dict,
        "preset": Preset(
            name="test", width=1920, height=1080, aspect_ratio="16:9", fps=30,
            video_codec="libx264", container="mp4", audio_codec="aac",
        ),
    }
    engine.compose._stage_layout(ctx)
    plan = ctx["layout_plan"]
    assert [c["clip"]["id"] for c in plan["cells"]] == ["base", "top"]
    # (1500, 500) is inside the second (overlay/top) cell; h2 cells do not
    # overlap, so this pixel resolves to the top-layer clip.
    assert visual.layout.sample_pixel(
        plan, 1500, 500, {"base": (255, 0, 0, 255), "top": (0, 0, 255, 255)}
    ) == (0, 0, 255, 255)


def test_layout_api_exposed():
    assert callable(visual.layout.pip)
    assert callable(visual.layout.split_screen)
    names = [stage["name"] for stage in engine.compose.STAGES]
    assert names.count("layout") == 1
    assert names.index("inputs") < names.index("layout") < names.index("logo")
