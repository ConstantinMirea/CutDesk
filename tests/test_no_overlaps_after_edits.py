import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from timeline.edits import TimelineProject


def _assert_no_overlaps(tp):
    for track in tp.tracks:
        clips = sorted(track["clips"], key=lambda c: c["at"])
        for prev, nxt in zip(clips, clips[1:]):
            assert prev["at"] + tp._clip_timeline_duration(prev) <= nxt["at"] + 1e-9


def _two_clip_project():
    tp = TimelineProject()
    first = tp.add_clip("video", "a1", 0.0, 5.0, 0.0)
    second = tp.add_clip("video", "a2", 0.0, 5.0, 5.0)
    return tp, first, second


def test_no_overlap_after_trim_extending_clip():
    tp, first, _ = _two_clip_project()
    tp.trim(first, new_in=0.0, new_out=7.0)
    _assert_no_overlaps(tp)


def test_no_overlap_after_move_into_other_clip():
    tp, first, _ = _two_clip_project()
    tp.move(first, "video", 3.0)
    _assert_no_overlaps(tp)


def test_no_overlap_after_add_transition():
    tp, first, second = _two_clip_project()
    tp.add_transition(first, second, type="crossfade", duration=0.5)
    _assert_no_overlaps(tp)


def test_no_overlap_after_ripple_delete():
    tp, first, _ = _two_clip_project()
    tp.ripple_delete(clip_id=first)
    _assert_no_overlaps(tp)


def test_no_overlap_after_split_clip():
    tp, first, _ = _two_clip_project()
    tp.split_clip(first, 2.0)
    _assert_no_overlaps(tp)
