import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from timeline.edits import TimelineProject


def _saved_project():
    return {"version": 1, "tracks": [], "asset_refs": []}


def _roundtrip(tp):
    saved = tp.to_project(_saved_project())
    reloaded = TimelineProject.from_project(saved)
    return saved, reloaded


def _find(tp, clip_id):
    for track in tp.tracks:
        for clip in track["clips"]:
            if clip["id"] == clip_id:
                return clip
    raise AssertionError("clip not found: {}".format(clip_id))


def _setup():
    tp = TimelineProject()
    protected = tp.add_clip("video", "a1", 0.0, 5.0, 0.0)
    tp.set_fade(protected, fade_in_s=0.5, fade_out_s=0.25)
    tp.set_volume_keyframes(protected, [(0.0, 0.0), (1.0, -6.0)])
    _find(tp, protected)["custom_key"] = {"note": "keep-me"}
    other1 = tp.add_clip("video", "a2", 0.0, 5.0, 5.0)
    other2 = tp.add_clip("video", "a3", 0.0, 5.0, 10.0)
    return tp, protected, other1, other2


def _assert_kept(tp, clip_id):
    saved, reloaded = _roundtrip(tp)
    for container in (saved, reloaded):
        if isinstance(container, dict) and "tracks" in container and "version" in container:
            clips = [c for t in container["tracks"] for c in t["clips"]]
        else:
            clips = [c for t in container.tracks for c in t["clips"]]
        clip = next(c for c in clips if (c.get("clip_id") or c.get("id")) == clip_id)
        assert clip["fade_in_s"] == 0.5
        assert clip["fade_out_s"] == 0.25
        assert clip["volume_keyframes"] == [(0.0, 0.0), (1.0, -6.0)]
        assert clip["custom_key"] == {"note": "keep-me"}


def test_settings_survive_trim_on_other_clip():
    tp, protected, other1, _ = _setup()
    tp.trim(other1, new_in=1.0, new_out=4.0)
    _assert_kept(tp, protected)


def test_settings_survive_move_on_other_clip():
    tp, protected, other1, _ = _setup()
    tp.move(other1, "audio", 5.0)
    _assert_kept(tp, protected)


def test_settings_survive_add_transition():
    tp, protected, other1, other2 = _setup()
    tp.add_transition(other1, other2, type="crossfade", duration=0.5)
    _assert_kept(tp, protected)


def test_settings_survive_ripple_delete_on_other_clip():
    tp, protected, _, other2 = _setup()
    tp.ripple_delete(clip_id=other2)
    _assert_kept(tp, protected)


def test_split_clip_fade_in_first_fade_out_last():
    tp = TimelineProject()
    clip_id = tp.add_clip("video", "a1", 0.0, 5.0, 0.0)
    tp.set_fade(clip_id, fade_in_s=0.5, fade_out_s=0.25)
    tp.set_volume_keyframes(clip_id, [(0.0, 0.0), (1.0, -6.0)])
    _find(tp, clip_id)["custom_key"] = "keep"
    second_id = tp.split_clip(clip_id, 2.0)
    first = _find(tp, clip_id)
    second = _find(tp, second_id)
    assert first["fade_in_s"] == 0.5
    assert "fade_out_s" not in first
    assert second["fade_out_s"] == 0.25
    assert second["volume_keyframes"] == [(0.0, 0.0), (1.0, -6.0)]
    assert second["custom_key"] == "keep"
    saved, reloaded = _roundtrip(tp)
    saved_first = next(c for t in saved["tracks"] for c in t["clips"] if c["clip_id"] == clip_id)
    saved_second = next(c for t in saved["tracks"] for c in t["clips"] if c["clip_id"] == second_id)
    assert saved_first["fade_in_s"] == 0.5
    assert saved_second["fade_out_s"] == 0.25
    reloaded_first = _find(reloaded, clip_id)
    reloaded_second = _find(reloaded, second_id)
    assert reloaded_first["fade_in_s"] == 0.5
    assert reloaded_second["fade_out_s"] == 0.25
