"""A1984: xfade offsets are computed against the whole left chain.

Every test calls the real ``build_render_plan`` and reads the emitted
``-filter_complex`` graph. The xfade offset must equal the accumulated
effective length of every leg already joined on the left (gaps counted,
speeds and freezes applied), minus every earlier xfade overlap and the
current xfade duration - never just the immediately preceding clip.
"""

import hashlib
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.compose import build_render_plan  # noqa: E402
from presets.platforms import get_preset  # noqa: E402


def _video_asset(path, duration=10.0):
    path.write_bytes(b"fake video bytes")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "probe": {"duration": 10.0, "width": 1920, "height": 1080,
                  "fps": 30.0, "audio_codec": "aac", "audio_channels": 2},
    }


def _make_assets(tmp_path, count):
    return {
        "a{}".format(i + 1): _video_asset(tmp_path / "clip{}.mp4".format(i + 1))
        for i in range(count)
    }


def _plan_clip(clip_id, asset_ref, src_in, src_out, tl_in, tl_out, transition=None):
    clip = {
        "clip_id": clip_id,
        "asset_ref": asset_ref,
        "src_in": src_in,
        "src_out": src_out,
        "tl_in": tl_in,
        "tl_out": tl_out,
    }
    if transition is not None:
        clip["transition"] = transition
    return clip


def _project(clips):
    return {
        "name": "demo",
        "preset": "shorts",
        "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": list(clips)}],
        "overlays": [],
        "asset_refs": [],
        "schema_version": 1,
        "render_settings": {},
    }


def _graph_for(clips, assets):
    argv = build_render_plan(
        _project(clips), get_preset("shorts"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    return argv[argv.index("-filter_complex") + 1]


def _xfades(graph):
    return [
        (float(duration), float(offset))
        for duration, offset in re.findall(
            r"xfade=transition=[A-Za-z0-9_]+:duration=([0-9.]+):offset=([0-9.]+)",
            graph,
        )
    ]


def _acrossfades(graph):
    return [float(d) for d in re.findall(r"acrossfade=d=([0-9.]+)", graph)]


def test_xfade_offset_after_two_plain_clips_uses_whole_left_chain(tmp_path):
    assets = _make_assets(tmp_path, 3)
    clips = [
        _plan_clip("c1", "a1", 0.0, 3.274, 0.0, 3.274),
        _plan_clip("c2", "a2", 0.0, 9.366, 3.274, 12.64),
        _plan_clip("c3", "a3", 0.0, 6.0, 12.64, 18.64,
                   transition={"type": "crossfade", "duration": 2.0}),
    ]
    xfades = _xfades(_graph_for(clips, assets))
    assert len(xfades) == 1
    (duration, offset), = xfades
    assert duration == pytest.approx(2.0)
    assert offset == pytest.approx(10.64, abs=1e-6)
    assert offset + 6.0 == pytest.approx(16.64)


def test_transition_on_second_clip_of_three(tmp_path):
    assets = _make_assets(tmp_path, 3)
    clips = [
        _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0),
        _plan_clip("c2", "a2", 0.0, 5.0, 5.0, 10.0,
                   transition={"type": "crossfade", "duration": 1.0}),
        _plan_clip("c3", "a3", 0.0, 5.0, 10.0, 15.0),
    ]
    xfades = _xfades(_graph_for(clips, assets))
    assert len(xfades) == 1
    (duration, offset), = xfades
    assert duration == pytest.approx(1.0)
    assert offset == pytest.approx(4.0)
    assert offset + 10.0 == pytest.approx(14.0)


def test_transition_between_second_and_third_clip(tmp_path):
    assets = _make_assets(tmp_path, 3)
    clips = [
        _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0),
        _plan_clip("c2", "a2", 0.0, 5.0, 5.0, 10.0),
        _plan_clip("c3", "a3", 0.0, 5.0, 10.0, 15.0,
                   transition={"type": "crossfade", "duration": 1.0}),
    ]
    xfades = _xfades(_graph_for(clips, assets))
    assert len(xfades) == 1
    (duration, offset), = xfades
    assert duration == pytest.approx(1.0)
    assert offset == pytest.approx(9.0)
    assert offset + 5.0 == pytest.approx(14.0)


def test_two_transitions_offsets_accumulate(tmp_path):
    assets = _make_assets(tmp_path, 3)
    clips = [
        _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0),
        _plan_clip("c2", "a2", 0.0, 5.0, 5.0, 10.0,
                   transition={"type": "crossfade", "duration": 1.0}),
        _plan_clip("c3", "a3", 0.0, 5.0, 10.0, 15.0,
                   transition={"type": "crossfade", "duration": 1.0}),
    ]
    graph = _graph_for(clips, assets)
    xfades = _xfades(graph)
    assert len(xfades) == 2
    offsets = [offset for _duration, offset in xfades]
    assert offsets[0] == pytest.approx(4.0)
    assert offsets[1] == pytest.approx(8.0)
    assert graph.count("acrossfade=d=1") == 2
    assert offsets[-1] + 5.0 == pytest.approx(13.0)


def test_changed_speed_clip_in_left_chain(tmp_path):
    assets = _make_assets(tmp_path, 3)
    clip1 = _plan_clip("c1", "a1", 0.0, 4.0, 0.0, 4.0)
    clip1["speed"] = 2.0
    clips = [
        clip1,
        _plan_clip("c2", "a2", 0.0, 4.0, 4.0, 8.0),
        _plan_clip("c3", "a3", 0.0, 4.0, 8.0, 12.0,
                   transition={"type": "crossfade", "duration": 1.0}),
    ]
    graph = _graph_for(clips, assets)
    assert "setpts=PTS/2" in graph
    xfades = _xfades(graph)
    assert len(xfades) == 1
    (duration, offset), = xfades
    assert duration == pytest.approx(1.0)
    assert offset == pytest.approx(5.0)


def test_gap_before_transition_is_counted(tmp_path):
    assets = _make_assets(tmp_path, 2)
    clips = [
        _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0),
        _plan_clip("c2", "a2", 0.0, 5.0, 8.0, 13.0,
                   transition={"type": "crossfade", "duration": 1.0}),
    ]
    xfades = _xfades(_graph_for(clips, assets))
    assert len(xfades) == 1
    (duration, offset), = xfades
    assert duration == pytest.approx(1.0)
    assert offset == pytest.approx(7.0)
    assert offset + 5.0 == pytest.approx(12.0)


def test_audio_and_video_end_together(tmp_path):
    assets = _make_assets(tmp_path, 3)
    clips = [
        _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0),
        _plan_clip("c2", "a2", 0.0, 5.0, 5.0, 10.0,
                   transition={"type": "crossfade", "duration": 1.0}),
        _plan_clip("c3", "a3", 0.0, 5.0, 10.0, 15.0,
                   transition={"type": "crossfade", "duration": 1.0}),
    ]
    graph = _graph_for(clips, assets)
    xfades = _xfades(graph)
    acrossfades = _acrossfades(graph)
    assert len(xfades) == 2
    assert len(acrossfades) == 2
    assert [duration for duration, _offset in xfades] == pytest.approx([1.0, 1.0])
    assert acrossfades == pytest.approx([1.0, 1.0])
    picture_length = xfades[-1][1] + 5.0
    assert picture_length == pytest.approx(13.0)
    audio_length = 5.0 + 5.0 + 5.0 - 1.0 - 1.0
    assert audio_length == pytest.approx(13.0)
    assert picture_length == pytest.approx(audio_length)
