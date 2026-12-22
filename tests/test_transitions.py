"""A1928: CutDesk Phase 2 job 2e - transition tests.

Covers TimelineProject.add_transition (recording, overlap accounting,
adjacency / duration / type validation) and build_render_plan's xfade staging
(fps / size normalisation before an xfade, acrossfade pairing, whip slideleft +
gblur, custom expr validation).
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from timeline.edits import TimelineProject
from engine.compose import build_render_plan


def _two_clip_project(duration_a=5.0, duration_b=5.0, gap=0.0):
    project = TimelineProject()
    id_a = project.add_clip("video", "a1", 0.0, duration_a, 0.0)
    id_b = project.add_clip("video", "a2", 0.0, duration_b, duration_a + gap)
    return project, id_a, id_b


def test_add_transition_exists():
    """This job's own API: TimelineProject.add_transition exists."""
    assert hasattr(TimelineProject, "add_transition")
    assert callable(getattr(TimelineProject, "add_transition"))


def test_crossfade_subtracts_overlap_once():
    project, id_a, id_b = _two_clip_project()
    project.add_transition(id_a, id_b, type="crossfade", duration=1.0)
    # The transition is recorded on clip-2 with type and duration.
    _, clip_b = project._find_clip(id_b)
    assert clip_b["transition"] == {"type": "crossfade", "duration": 1.0}
    # Two adjacent 5.0s clips with a 1.0s overlap: total is 9.0, not 10.0.
    edl = project.get_timeline()["edl"]
    assert edl["total_duration"] == pytest.approx(9.0)
    assert edl["edl_version"] == 3  # two add_clip + one add_transition


def test_transition_longer_than_clip_raises():
    project, id_a, id_b = _two_clip_project()
    before = project.edl_version
    with pytest.raises(ValueError):
        project.add_transition(id_a, id_b, type="crossfade", duration=6.0)
    assert project.edl_version == before


def test_transition_non_adjacent_clips_raises():
    project, id_a, id_b = _two_clip_project(gap=1.0)
    before = project.edl_version
    with pytest.raises(ValueError):
        project.add_transition(id_a, id_b, type="crossfade", duration=1.0)
    assert project.edl_version == before


def test_transition_unknown_type_raises():
    project, id_a, id_b = _two_clip_project()
    before = project.edl_version
    with pytest.raises(ValueError):
        project.add_transition(id_a, id_b, type="warp", duration=1.0)
    assert project.edl_version == before


# --- build_render_plan staging -----------------------------------------


def _plan_clip(clip_id, asset_ref, src_in=0.0, src_out=5.0, tl_in=0.0, tl_out=5.0,
               transition=None):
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


def _video_asset(path, duration=10.0, width=1920, height=1080, fps=30.0):
    return {
        "path": str(path),
        "probe": {"duration": duration, "width": width, "height": height,
                  "fps": fps, "audio_codec": "aac", "audio_channels": 2},
    }


@pytest.fixture
def two_video_assets(tmp_path):
    first = tmp_path / "first.mp4"
    first.write_bytes(b"fake video bytes")
    second = tmp_path / "second.mp4"
    second.write_bytes(b"fake video bytes more")
    return {
        "a1": _video_asset(first, fps=30.0),
        "a2": _video_asset(second, width=1280, height=720, fps=24.0),
    }


def _transition_project(assets, transition, tl_in_b=5.0):
    clips = [
        _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0),
        _plan_clip("c2", "a2", 0.0, 5.0, tl_in_b, tl_in_b + 5.0, transition=transition),
    ]
    return {
        "name": "demo",
        "preset": "shorts",
        "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": clips}],
        "overlays": [],
        "asset_refs": [],
        "schema_version": 1,
        "render_settings": {},
    }


def _graph(argv):
    return argv[argv.index("-filter_complex") + 1]


def test_mismatched_fps_and_size_normalised_before_xfade(two_video_assets):
    project = _transition_project(
        two_video_assets, {"type": "crossfade", "duration": 1.0})
    argv = build_render_plan(project, _preset(), two_video_assets,
                             {"prefer": "libx264", "allow_cpu_fallback": True})
    graph = _graph(argv)
    preset = _preset()
    # Both legs are normalised to the preset (fit fragment from _fit_filter,
    # then setsar=1 / fps / format=yuv420p / setpts) before the xfade; the
    # xfade right leg is no longer rescaled to the first clip's size or fps.
    assert "scale=1920:1080" not in graph
    assert f"setsar=1,fps={preset.fps},format=yuv420p,setpts=PTS-STARTPTS" in graph
    assert graph.count("setsar=1") >= 2
    assert graph.count(f"fps={preset.fps}") >= 2
    assert "xfade=transition=fade" in graph
    assert "acrossfade=d=1" in graph
    # Normalisation sits before the xfade in the filtergraph string.
    assert graph.index("setsar=1") < graph.index("xfade=transition=fade")


def test_dip_maps_to_fadeblack(two_video_assets):
    project = _transition_project(
        two_video_assets, {"type": "dip", "duration": 1.0})
    argv = build_render_plan(project, _preset(), two_video_assets,
                             {"prefer": "libx264", "allow_cpu_fallback": True})
    graph = _graph(argv)
    assert "xfade=transition=fadeblack" in graph
    assert "acrossfade=d=1" in graph


def test_whip_emits_slideleft_and_gblur(two_video_assets):
    project = _transition_project(
        two_video_assets, {"type": "whip", "duration": 1.0})
    argv = build_render_plan(project, _preset(), two_video_assets,
                             {"prefer": "libx264", "allow_cpu_fallback": True})
    graph = _graph(argv)
    assert "xfade=transition=slideleft" in graph
    assert "gblur=sigma=30" in graph


def test_custom_expr_with_disallowed_character_raises(two_video_assets):
    project = _transition_project(
        two_video_assets, {"type": "custom", "duration": 1.0, "expr": "if(gte(X,0))"})
    with pytest.raises(ValueError):
        build_render_plan(project, _preset(), two_video_assets,
                          {"prefer": "libx264", "allow_cpu_fallback": True})


def test_custom_expr_without_transitions_still_validated(two_video_assets):
    project = _transition_project(
        two_video_assets, {"type": "custom", "duration": 1.0, "expr": "a;b"})
    with pytest.raises(ValueError):
        build_render_plan(project, _preset(), two_video_assets,
                           {"prefer": "libx264", "allow_cpu_fallback": True})


def test_acrossfade_legs_carry_the_clip_envelope(two_video_assets):
    """A1968: each acrossfade leg is the clip's filtered envelope chain
    (volume keyframes + clip-anchored afade), never a raw [N:a] label."""
    left = _plan_clip("c1", "a1", 0.0, 5.0, 0.0, 5.0)
    left.update({"fade_out_s": 1.5,
                 "volume_keyframes": [(0.0, -12.0), (2.0, 0.0)]})
    right = _plan_clip("c2", "a2", 0.0, 5.0, 5.0, 10.0,
                       transition={"type": "crossfade", "duration": 1.0})
    project = {
        "name": "demo", "preset": "shorts", "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": [left, right]}],
        "overlays": [], "asset_refs": [], "schema_version": 1,
        "render_settings": {},
    }
    argv = build_render_plan(project, _preset(), two_video_assets,
                             {"prefer": "libx264", "allow_cpu_fallback": True})
    graph = _graph(argv)
    assert "acrossfade=d=1" in graph
    # The envelope applies: keyframes and the clip-anchored afade (5 - 1.5 =
    # 3.5 s on the left clip's clock) sit on the acrossfade leg, so the
    # crossed boundary never drops the clips' fades.
    assert "eval=frame" in graph
    assert "afade=t=out:st=3.5:d=1.5" in graph


def _preset():
    from presets.platforms import get_preset
    return get_preset("shorts")
