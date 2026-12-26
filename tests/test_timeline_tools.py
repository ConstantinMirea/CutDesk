"""A1954: tests for the add_transition, set_fade and set_volume_keyframes tools."""

import pytest

import cutdesk_mcp.tools_core  # noqa: F401  (import before tools_timeline for registry)
import cutdesk_mcp.tools_timeline  # noqa: F401
import cutdesk_mcp.tools_media  # noqa: F401
import cutdesk_mcp.tools
from project import store


def _handler(name):
    return cutdesk_mcp.tools.TOOLS[name][1]


def _seed(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    store.create_project("p", "shorts")
    first = _handler("add_clip")({
        "project_id": "p", "track": "video", "asset_id": "media/a1.mp4",
        "in": 0.0, "out": 5.0, "at": 0.0,
    })["result"]["clip_id"]
    second = _handler("add_clip")({
        "project_id": "p", "track": "video", "asset_id": "media/a2.mp4",
        "in": 0.0, "out": 5.0, "at": 5.0,
    })["result"]["clip_id"]
    return first, second


def _find_clip(snapshot, clip_id):
    for track in snapshot["edl"]["tracks"]:
        for clip in track["clips"]:
            if clip["id"] == clip_id:
                return clip
    raise AssertionError("clip {!r} not found in timeline".format(clip_id))


def test_register_adds_transition_fade_and_keyframe_tools():
    for name in ("add_transition", "set_fade", "set_volume_keyframes"):
        assert name in cutdesk_mcp.tools.TOOLS
        schema, handler = cutdesk_mcp.tools.TOOLS[name]
        assert callable(handler)
        assert schema["properties"]["dry_run"]["type"] == "boolean"
    schema, _handler_fn = cutdesk_mcp.tools.TOOLS["add_transition"]
    assert schema["required"] == ["project_id", "clip_a", "clip_b", "type", "duration"]
    assert schema["properties"]["type"]["enum"] == ["cut", "crossfade", "dip", "whip", "custom"]
    assert schema["properties"]["duration"]["type"] == "number"


def test_add_transition_crossfade_recorded_on_timeline(monkeypatch, tmp_path):
    clip_a, clip_b = _seed(monkeypatch, tmp_path)
    _handler("add_transition")({
        "project_id": "p", "clip_a": clip_a, "clip_b": clip_b,
        "type": "crossfade", "duration": 1.0,
    })
    snapshot = _handler("get_timeline")({"project_id": "p"})["result"]
    assert _find_clip(snapshot, clip_b)["transition"] == {"type": "crossfade", "duration": 1.0}


def test_add_transition_rejects_invalid_type_and_duration(monkeypatch, tmp_path):
    clip_a, clip_b = _seed(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="unknown transition type"):
        _handler("add_transition")({
            "project_id": "p", "clip_a": clip_a, "clip_b": clip_b,
            "type": "warp", "duration": 1.0,
        })
    for duration in (0.0, -1.0):
        with pytest.raises(ValueError, match="transition duration must be positive"):
            _handler("add_transition")({
                "project_id": "p", "clip_a": clip_a, "clip_b": clip_b,
                "type": "crossfade", "duration": duration,
            })


def test_set_fade_roundtrips_through_get_timeline(monkeypatch, tmp_path):
    clip_a, _clip_b = _seed(monkeypatch, tmp_path)
    _handler("set_fade")({
        "project_id": "p", "clip_id": clip_a, "fade_in_s": 0.5, "fade_out_s": 1.5,
    })
    snapshot = _handler("get_timeline")({"project_id": "p"})["result"]
    clip = _find_clip(snapshot, clip_a)
    assert clip["fade_in_s"] == 0.5
    assert clip["fade_out_s"] == 1.5


def test_set_volume_keyframes_roundtrips_through_get_timeline(monkeypatch, tmp_path):
    clip_a, _clip_b = _seed(monkeypatch, tmp_path)
    _handler("set_volume_keyframes")({
        "project_id": "p", "clip_id": clip_a,
        "keyframes": [[0.0, -20.0], [2.0, 0.0]],
    })
    snapshot = _handler("get_timeline")({"project_id": "p"})["result"]
    assert _find_clip(snapshot, clip_a)["volume_keyframes"] == [[0.0, -20.0], [2.0, 0.0]]


def test_fade_and_keyframes_on_missing_clip_raise_clear_error(monkeypatch, tmp_path):
    _seed(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match=r"set_fade: unknown clip_id 'missing'"):
        _handler("set_fade")({
            "project_id": "p", "clip_id": "missing", "fade_in_s": 0.5,
        })
    with pytest.raises(ValueError, match=r"set_volume_keyframes: unknown clip_id 'missing'"):
        _handler("set_volume_keyframes")({
            "project_id": "p", "clip_id": "missing",
            "keyframes": [[0.0, -20.0], [2.0, 0.0]],
        })


def test_set_fit_preview_uses_youtube_1080_dimensions(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    store.create_project("yt", "youtube-1080")
    result = _handler("set_fit")({"project_id": "yt", "mode": "crop"})["result"]
    assert "scale=1920:1080" in result["filter"]
    assert "scale=1080:1920" not in result["filter"]
    assert cutdesk_mcp.tools_media._fit_filter_preview("crop", 1920, 1080).startswith("scale=1920:1080")


def test_set_fit_preview_uses_project_preset_dimensions(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    store.create_project("p", "youtube-1080")
    result = _handler("set_fit")({"project_id": "p", "mode": "pad"})["result"]
    assert result["filter"].startswith(
        "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:")
    store.create_project("s", "shorts")
    short_result = _handler("set_fit")({"project_id": "s", "mode": "pad"})["result"]
    assert short_result["filter"].startswith("scale=1080:1920:")
