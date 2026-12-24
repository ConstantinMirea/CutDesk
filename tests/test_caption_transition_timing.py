"""A2014: captions are timeline times, but each xfade shortens the joined
picture by its duration. Every test calls the real ``build_render_plan``
and reads the emitted ``-filter_complex`` graph plus the caption file the
graph points at: a caption at timeline time ``t`` must be shifted earlier
by the cumulative xfade duration of every transition whose joined boundary
is at or before ``t``; captions before the first transition and
no-transition projects burn the original file unchanged.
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


def _video_asset(path):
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


def _project(clips, caption_path, work_dir):
    return {
        "name": "demo",
        "preset": "shorts",
        "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": list(clips)}],
        "overlays": [],
        "asset_refs": [],
        "schema_version": 1,
        "work_dir": str(work_dir),
        "render_settings": {"caption_path": str(caption_path)},
    }


def _write_captions(path, dialogues):
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize",
        "Style: Default,Arial,20",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Text",
    ]
    for start, end, text in dialogues:
        lines.append("Dialogue: 0,{},{},Default,{}".format(start, end, text))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _graph_for(clips, assets, caption_path, work_dir):
    argv = build_render_plan(
        _project(clips, caption_path, work_dir), get_preset("shorts"), assets,
        {"prefer": "libx264", "allow_cpu_fallback": True},
    )
    return argv[argv.index("-filter_complex") + 1]


def _ass_path_from_graph(graph):
    match = re.search(r"ass='((?:[^'\\]|\\.)*)'", graph)
    assert match is not None, "expected a quoted ass= filter in the graph"
    return match.group(1).replace("\\:", ":").replace("\\\\", "\\")


def _dialogues(path):
    text = Path(path).read_text(encoding="utf-8")
    return [
        (start, end, tail.strip())
        for start, end, tail in re.findall(
            r"^Dialogue:\s*[^,]*,\s*([^,]+),([^,]+),[^,]*,(.*)$", text, re.MULTILINE)
    ]


def test_caption_after_one_crossfade_shifted_by_its_duration(tmp_path):
    assets = _make_assets(tmp_path, 2)
    captions = _write_captions(tmp_path / "captions.ass", [
        ("0:00:06.00", "0:00:07.00", "after"),
    ])
    clips = [
        _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0),
        _plan_clip("c2", "a2", 0.0, 5.0, 5.0, 10.0,
                   transition={"type": "crossfade", "duration": 1.5}),
    ]
    graph = _graph_for(clips, assets, captions, tmp_path / "work")
    assert _dialogues(_ass_path_from_graph(graph)) == [
        ("0:00:04.50", "0:00:05.50", "after"),
    ]
    # The author's file is never mutated.
    assert _dialogues(captions) == [("0:00:06.00", "0:00:07.00", "after")]


def test_caption_after_two_crossfades_shifted_by_cumulative_sum(tmp_path):
    assets = _make_assets(tmp_path, 3)
    captions = _write_captions(tmp_path / "captions.ass", [
        ("0:00:06.00", "0:00:07.00", "between"),
        ("0:00:11.00", "0:00:12.00", "after"),
    ])
    clips = [
        _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0),
        _plan_clip("c2", "a2", 0.0, 5.0, 5.0, 10.0,
                   transition={"type": "crossfade", "duration": 1.0}),
        _plan_clip("c3", "a3", 0.0, 5.0, 10.0, 15.0,
                   transition={"type": "crossfade", "duration": 2.0}),
    ]
    graph = _graph_for(clips, assets, captions, tmp_path / "work")
    assert _dialogues(_ass_path_from_graph(graph)) == [
        ("0:00:05.00", "0:00:06.00", "between"),
        ("0:00:08.00", "0:00:09.00", "after"),
    ]


def test_caption_before_any_transition_is_unchanged(tmp_path):
    assets = _make_assets(tmp_path, 2)
    captions = _write_captions(tmp_path / "captions.ass", [
        ("0:00:01.00", "0:00:02.00", "early"),
    ])
    clips = [
        _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0),
        _plan_clip("c2", "a2", 0.0, 5.0, 5.0, 10.0,
                   transition={"type": "crossfade", "duration": 1.5}),
    ]
    graph = _graph_for(clips, assets, captions, tmp_path / "work")
    assert _ass_path_from_graph(graph) == str(captions)
    assert _dialogues(_ass_path_from_graph(graph)) == [
        ("0:00:01.00", "0:00:02.00", "early"),
    ]


def test_no_transition_project_captions_unchanged(tmp_path):
    assets = _make_assets(tmp_path, 2)
    captions = _write_captions(tmp_path / "captions.ass", [
        ("0:00:06.00", "0:00:07.00", "plain"),
    ])
    clips = [
        _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0),
        _plan_clip("c2", "a2", 0.0, 5.0, 5.0, 10.0),
    ]
    graph = _graph_for(clips, assets, captions, tmp_path / "work")
    assert "xfade=" not in graph
    assert _ass_path_from_graph(graph) == str(captions)
    assert _dialogues(_ass_path_from_graph(graph)) == [
        ("0:00:06.00", "0:00:07.00", "plain"),
    ]


def test_caption_after_crossfade_shifts_only_once_by_transition_duration(tmp_path):
    # Guard for A2140: no extra shift is applied in captions/burn.py, so a
    # caption after a 1.5s crossfade moves by exactly 1.5s, not twice.
    assets = _make_assets(tmp_path, 2)
    captions = _write_captions(tmp_path / "captions.ass", [
        ("0:00:06.00", "0:00:07.00", "after"),
    ])
    clips = [
        _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0),
        _plan_clip("c2", "a2", 0.0, 5.0, 5.0, 10.0,
                   transition={"type": "crossfade", "duration": 1.5}),
    ]
    graph = _graph_for(clips, assets, captions, tmp_path / "work")
    assert _dialogues(_ass_path_from_graph(graph)) == [
        ("0:00:04.50", "0:00:05.50", "after"),
    ]
