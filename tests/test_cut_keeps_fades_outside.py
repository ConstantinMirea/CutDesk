import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from captions.transcript import build_transcript, edit_by_transcript


def _project(clip):
    return {
        "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": [clip]}],
        "asset_refs": ["asset-1"],
    }


def _clip(fades):
    clip = {
        "clip_id": "c1",
        "asset_ref": "asset-1",
        "src_in": 0.0,
        "src_out": 10.0,
        "tl_in": 0.0,
        "tl_out": 10.0,
    }
    clip.update(fades)
    return clip


def _transcript(project):
    return build_transcript(
        "asset-1",
        "sha-1",
        [
            {"text": "first", "start": 0.5, "end": 0.9},
            {"text": "cut", "start": 4.0, "end": 4.4},
            {"text": "last", "start": 7.0, "end": 7.4},
        ],
        [
            {
                "clip_id": "c1",
                "src_in": 0.0,
                "src_out": 10.0,
                "asset_version": "sha-1",
            }
        ],
    )


def _edit(fades):
    project = _project(_clip(fades))
    return edit_by_transcript(project, _transcript(project), ["w-0002"])["project"]


def test_internal_cut_keeps_fade_in_on_first_fade_out_on_last():
    edited = _edit({"fade_in_s": 0.5, "fade_out_s": 0.25})
    clips = edited["tracks"][0]["clips"]
    assert [clip["clip_id"] for clip in clips] == ["c1", "c1-r1"]
    first, last = clips
    assert first["fade_in_s"] == 0.5
    assert "fade_out_s" not in first
    assert last["fade_out_s"] == 0.25
    assert "fade_in_s" not in last
    assert sum(1 for clip in clips if "fade_in_s" in clip) == 1
    assert sum(1 for clip in clips if "fade_out_s" in clip) == 1


def test_internal_cut_with_only_fade_in_gives_tail_neither_fade():
    edited = _edit({"fade_in_s": 0.5})
    clips = edited["tracks"][0]["clips"]
    assert [clip["clip_id"] for clip in clips] == ["c1", "c1-r1"]
    first, last = clips
    assert first["fade_in_s"] == 0.5
    assert "fade_out_s" not in first
    assert "fade_in_s" not in last
    assert "fade_out_s" not in last


def test_internal_cut_with_only_fade_out_gives_head_neither_fade():
    edited = _edit({"fade_out_s": 0.25})
    clips = edited["tracks"][0]["clips"]
    assert [clip["clip_id"] for clip in clips] == ["c1", "c1-r1"]
    first, last = clips
    assert "fade_in_s" not in first
    assert "fade_out_s" not in first
    assert last["fade_out_s"] == 0.25
    assert "fade_in_s" not in last
