"""Focused tests for the ken_burns, cleanup, lower_third and picture_in_picture tools."""

import types

import pytest

from cutdesk_mcp import tools as tools_module
from engine import compose
from project import model, store
from visual import cleanup


def _call(name, args):
    return tools_module.TOOLS[name][1](args)


def _stage(name):
    return next(stage for stage in compose.STAGES if stage["name"] == name)


def _make_project(tmp_path, monkeypatch, clips=None):
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    store.create_project("p", "portrait")
    if clips:
        project = store.open_project("p")
        project["tracks"] = [{"track_id": "t1", "kind": "video", "clips": clips}]
        store.save_project(project)
    return store.open_project("p")


def _still_clip():
    return {
        "clip_id": "c1",
        "asset_ref": "a1",
        "src_in": 0.0,
        "src_out": 4.0,
        "tl_in": 0.0,
        "tl_out": 4.0,
        "still": True,
        "width": 1000,
        "height": 1000,
    }


def test_validate_project_accepts_new_keys_and_rejects_bogus():
    project = model.new_project("p", "portrait")
    project["render_settings"] = {
        "ken_burns": {
            "clip_id": "c1",
            "asset_ref": "a1",
            "start_rect": {"x": 0, "y": 0, "w": 1000, "h": 1000},
            "end_rect": {"x": 0, "y": 0, "w": 500, "h": 500},
            "ease": "linear",
        },
        "cleanup": {"stabilise": {"width": 1920, "height": 1080}, "denoise": "medium"},
        "text": [{"kind": "lower_third", "name": "Jane Doe", "title": "Presenter", "in": 0.0, "out": 3.0}],
        "layout": {"mode": "pip", "position": "top-right", "scale": 0.3, "border": 0, "radius": 0},
    }
    model.validate_project(project)

    project["render_settings"] = {"bogus": {}}
    with pytest.raises(ValueError, match="Unknown render_settings key: bogus.*ken_burns.*layout"):
        model.validate_project(project)


def test_ken_burns_tool_saves_settings(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch, clips=[_still_clip()])
    start = {"x": 0, "y": 0, "w": 1000, "h": 1000}
    end = {"x": 100, "y": 100, "w": 500, "h": 500}
    _call("ken_burns", {"project_id": "p", "clip_id": "c1", "start_rect": start, "end_rect": end, "ease": "in"})
    project = store.open_project("p")
    assert "ken_burns" not in (project.get("render_settings") or {})
    saved = project["tracks"][0]["clips"][0]["ken_burns"]
    assert saved == {"clip_id": "c1", "asset_ref": "a1", "start_rect": start, "end_rect": end, "ease": "in"}


def test_cleanup_tool_saves_settings(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    _call("cleanup", {"project_id": "p", "stabilise": {"width": 1280, "height": 720}, "denoise": "medium"})
    saved = store.open_project("p")["render_settings"]["cleanup"]
    assert saved == {"stabilise": {"width": 1280, "height": 720}, "denoise": "medium"}


def test_cleanup_tool_stabilise_true(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    _call("cleanup", {"project_id": "p", "stabilise": True})
    assert store.open_project("p")["render_settings"]["cleanup"] == {"stabilise": {"width": 1920, "height": 1080}}


def test_lower_third_tool_appends_item(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    _call("lower_third", {"project_id": "p", "name": "Jane Doe", "title": "Presenter", "in": 0.0, "out": 3.0})
    assert store.open_project("p")["render_settings"]["text"] == [
        {"kind": "lower_third", "name": "Jane Doe", "title": "Presenter", "in": 0.0, "out": 3.0}
    ]


def test_picture_in_picture_tool_saves_layout(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    _call("picture_in_picture", {"project_id": "p", "position": "top-right", "scale": 0.3})
    assert store.open_project("p")["render_settings"]["layout"] == {
        "mode": "pip", "position": "top-right", "scale": 0.3, "border": 0, "radius": 0,
    }


def test_kenburns_compose_stage(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch, clips=[_still_clip()])
    _call("ken_burns", {
        "project_id": "p", "clip_id": "c1",
        "start_rect": {"x": 0, "y": 0, "w": 1000, "h": 1000},
        "end_rect": {"x": 0, "y": 0, "w": 500, "h": 500},
    })
    ctx = {
        "project": store.open_project("p"),
        "preset": types.SimpleNamespace(width=1080, height=1920, fps=30),
        "video_inputs": [{"kind": "clip", "index": 0, "clip": {
            **store.open_project("p")["tracks"][0]["clips"][0],
            "still": True, "width": 1000, "height": 1000, "src_in": 0.0, "src_out": 4.0,
        }}],
        "assets": {},
    }
    _stage("kenburns")["apply"](ctx)
    assert "zoompan=" in ctx["kenburns_filters"][0]


def test_a_zoom_touches_only_its_own_clip():
    """One project setting used to zoom every clip with the rectangles of one."""
    rects = {"start_rect": {"x": 0, "y": 0, "w": 1000, "h": 1000}, "end_rect": {"x": 0, "y": 0, "w": 500, "h": 500}}

    def zoomed(settings, first=None):
        clips = [{"clip_id": cid, "asset_ref": "a1", "still": True, "width": 1000, "height": 1000, "src_in": 0.0, "src_out": 4.0}
                 for cid in ("c1", "c2")]
        clips[0].update(first or {})
        ctx = {"project": {"render_settings": settings}, "preset": types.SimpleNamespace(width=1080, height=1920, fps=30),
               "video_inputs": [{"kind": "clip", "index": i, "clip": c} for i, c in enumerate(clips)], "assets": {}}
        _stage("kenburns")["apply"](ctx)
        return sorted(ctx.get("kenburns_filters") or {})

    assert zoomed({}, {"ken_burns": rects}) == [0]
    assert zoomed({"ken_burns": {"clip_id": "c2", **rects}}) == [1]  # a project saved before this change
    assert zoomed({}) == []


def test_two_zooms_survive_later_edits(tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    _call("create_project", {"name": "zooms", "preset": "youtube"})
    ids = [_call("add_clip", {"project_id": "zooms", "track": "V1", "asset_id": "media/a.mp4", "in": 0.0, "out": 4.0, "at": at})
           ["result"]["clip_id"] for at in (0.0, 4.0, 8.0)]
    full, half = {"x": 0, "y": 0, "w": 1920, "h": 1080}, {"x": 480, "y": 270, "w": 960, "h": 540}
    _call("ken_burns", {"project_id": "zooms", "clip_id": ids[0], "start_rect": full, "end_rect": half})
    _call("ken_burns", {"project_id": "zooms", "clip_id": ids[1], "start_rect": half, "end_rect": full})
    _call("add_transition", {"project_id": "zooms", "clip_a": ids[1], "clip_b": ids[2], "type": "crossfade", "duration": 0.5})
    _call("set_fade", {"project_id": "zooms", "clip_id": ids[0], "fade_in_s": 0.5})
    clips = {c["clip_id"]: c for track in store.open_project("zooms")["tracks"] for c in track["clips"]}
    assert clips[ids[0]]["ken_burns"]["end_rect"] == half
    assert clips[ids[1]]["ken_burns"]["end_rect"] == full
    assert "ken_burns" not in clips[ids[2]]


def test_cleanup_compose_stage(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    _call("cleanup", {"project_id": "p", "stabilise": {"width": 1280, "height": 720}, "denoise": "medium"})
    monkeypatch.setattr(cleanup, "run_command", lambda *args, **kwargs: "vidstabdetect vidstabtransform deshake hqdn3d nlmeans unsharp cas")
    ctx = {"project": store.open_project("p")}
    _stage("cleanup")["apply"](ctx)
    assert ctx["cleanup"][0].startswith("vidstabtransform=input=")
    assert ctx["cleanup"][1] == "hqdn3d=2:2:8:8"


def test_text_compose_stage(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    _call("lower_third", {"project_id": "p", "name": "Jane Doe", "title": "Presenter", "in": 0.0, "out": 3.0})
    project = store.open_project("p")
    project["work_dir"] = str(tmp_path)
    ctx = {"project": project, "preset": types.SimpleNamespace(width=1080, height=1920, fps=30)}
    _stage("text")["apply"](ctx)
    assert ctx["text_filter"].startswith("ass=")
    content = (tmp_path / "text" / "overlays.ass").read_text(encoding="utf-8")
    assert "Dialogue:" in content
    assert "Jane Doe" in content


def test_layout_compose_stage(tmp_path, monkeypatch):
    clip = _still_clip()
    clip.update({"width": 1080, "height": 1920})
    _make_project(tmp_path, monkeypatch, clips=[clip])
    _call("picture_in_picture", {"project_id": "p", "position": "top-right", "scale": 0.3})
    ctx = {"project": store.open_project("p"), "preset": types.SimpleNamespace(width=1080, height=1920, fps=30)}
    _stage("layout")["apply"](ctx)
    assert ctx["layout_plan"]["cells"][0]["width"] == 324
    assert ctx["layout_plan"]["cells"][0]["x"] == 702


def test_ken_burns_unknown_clip_id(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch, clips=[_still_clip()])
    with pytest.raises(ValueError, match="^unknown clip_id: nope$"):
        _call("ken_burns", {"project_id": "p", "clip_id": "nope", "start_rect": {}, "end_rect": {}})


def test_ken_burns_accepts_a_video_clip(tmp_path, monkeypatch):
    clip = _still_clip()
    clip["still"] = False
    _make_project(tmp_path, monkeypatch, clips=[clip])
    rect = {"x": 0, "y": 0, "w": 100, "h": 100}
    _call("ken_burns", {"project_id": "p", "clip_id": "c1", "start_rect": rect, "end_rect": rect})
    assert store.open_project("p")["tracks"][0]["clips"][0]["ken_burns"]["clip_id"] == "c1"


def test_cleanup_empty_args(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="^cleanup needs at least one of stabilise, denoise, sharpen$"):
        _call("cleanup", {"project_id": "p"})


def test_cleanup_bad_denoise(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="^level must be one of light, medium, strong$"):
        _call("cleanup", {"project_id": "p", "denoise": "extreme"})


def test_cleanup_bad_sharpen(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="^strength must be one of light, medium, strong$"):
        _call("cleanup", {"project_id": "p", "sharpen": "extreme"})


def test_lower_third_out_not_after_in(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="^lower_third 'out' must be greater than 'in'$"):
        _call("lower_third", {"project_id": "p", "name": "Jane Doe", "title": "Presenter", "in": 3.0, "out": 3.0})


def test_picture_in_picture_bad_position(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="^unknown pip position: 'middle'$"):
        _call("picture_in_picture", {"project_id": "p", "position": "middle"})


def test_picture_in_picture_bad_scale(tmp_path, monkeypatch):
    _make_project(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match=r"^scale must satisfy 0 < scale <= 1, got 1\.5$"):
        _call("picture_in_picture", {"project_id": "p", "scale": 1.5})
