"""A1932: fades and volume keyframes (audio.envelope + compose staging)."""

import hashlib
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

import audio.envelope
from audio.envelope import MUSIC_BED_DEFAULTS, fade, gain_at, interpolate_db, set_volume
from engine import config as engine_config
from engine import compose
from presets.platforms import get_preset


def test_midpoint_gain_linear_ramp():
    keyframes = [(0.0, -20.0), (2.0, 0.0)]
    assert interpolate_db(keyframes, 1.0) == -10.0
    assert gain_at(keyframes, 1.0) == 10 ** (-10.0 / 20)


def test_keyframes_clamp_outside_range():
    keyframes = [(1.0, -6.0), (3.0, -6.0)]
    assert interpolate_db(keyframes, 0.0) == -6.0
    assert interpolate_db(keyframes, 9.0) == -6.0


def test_single_keyframe_is_constant():
    keyframes = [(1.0, -12.0)]
    for t in (0.0, 1.0, 5.0):
        assert interpolate_db(keyframes, t) == -12.0


def test_set_volume_is_per_frame():
    result = set_volume("music", [(0.0, -20.0), (2.0, 0.0)])
    assert "volume=" in result
    assert "eval=frame" in result
    assert "[music]" in result


def test_fade_includes_afade_with_duration():
    result = fade("music", 0.5, 1.5, duration=10.0)
    assert "afade" in result
    assert "d=0.5" in result
    assert "t=in" in result and "st=0" in result
    # A1968: the fade-out is anchored at clip_len - out_s = 8.5 on the
    # clip's own clock, not from the end of the concatenated stream.
    assert "afade=t=out:st=8.5:d=1.5" in result


def test_fade_zero_both_is_empty():
    assert fade("music", 0, 0) == ""


def test_music_bed_defaults():
    assert MUSIC_BED_DEFAULTS == {"fade_in_s": 0.5, "fade_out_s": 1.5}


def test_fade_uses_music_bed_defaults_when_unspecified():
    result = fade("music", None, None, duration=10.0)
    assert "afade=t=in:st=0:d=0.5" in result
    assert "afade=t=out:st=8.5" in result


def test_envelope_api_is_exposed():
    assert callable(audio.envelope.set_volume)
    assert callable(audio.envelope.fade)
    assert callable(audio.envelope.interpolate_db)
    assert "from audio.envelope import" in inspect.getsource(compose)
    source = inspect.getsource(compose)
    assert "set_volume" in source and "fade" in source


@pytest.fixture
def isolated_config(monkeypatch, tmp_path):
    (tmp_path / "config.toml").write_text(
        '[encoder]\nprefer = "libx264"\nallow_cpu_fallback = true\n', encoding="utf-8"
    )
    real_config_path = engine_config.CONFIG_PATH
    real_local_config_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(compose, "load_brand_manifest", lambda *args, **kwargs: None)
    engine_config.reload()
    yield
    engine_config.CONFIG_PATH = real_config_path
    engine_config.LOCAL_CONFIG_PATH = real_local_config_path
    engine_config.reload()


def _assets(tmp_path):
    def entry(filename, with_video):
        media = tmp_path / filename
        media.write_bytes(b"fake " + filename.encode())
        probe = {"duration": 10.0, "audio_codec": "aac", "audio_channels": 2}
        if with_video:
            probe.update({"width": 1920, "height": 1080})
        else:
            probe.update({"width": None, "height": None, "video_codec": None})
        return {"path": str(media), "sha256": hashlib.sha256(media.read_bytes()).hexdigest(),
                "probe": probe}

    return {"v1": entry("video.mp4", True), "m1": entry("music.mp3", False)}


def _clip(clip_id, asset_ref, src_in, src_out, tl_in, **extra):
    clip = {"clip_id": clip_id, "asset_ref": asset_ref, "src_in": src_in,
            "src_out": src_out, "tl_in": tl_in, "tl_out": tl_in + (src_out - src_in)}
    clip.update(extra)
    return clip


def test_build_render_plan_stages_envelope_filters(tmp_path, isolated_config):
    project = {
        "name": "demo", "preset": "shorts", "version": 1,
        "tracks": [
            {"track_id": "v0", "kind": "video",
             "clips": [_clip("v", "v1", 0.0, 5.0, 0.0)]},
            {"track_id": "music", "kind": "music",
             "clips": [_clip("mu", "m1", 0.0, 5.0, 0.0,
                             volume_keyframes=[(0.0, -20.0), (2.0, 0.0)],
                             fade_in_s=0.5, fade_out_s=1.5)]},
        ],
        "overlays": [], "asset_refs": [], "schema_version": 1,
        "render_settings": {},
    }
    argv = compose.build_render_plan(project, get_preset("shorts"), _assets(tmp_path),
                                     engine_config.encoder())
    graph = argv[argv.index("-filter_complex") + 1]
    assert "volume=" in graph
    assert "eval=frame" in graph
    assert "afade" in graph
    assert "d=0.5" in graph
    # A1968: the music clip's fade-out is anchored at 5 - 1.5 = 3.5 s.
    assert "afade=t=out:st=3.5:d=1.5" in graph


def test_picture_clip_chain_carries_video_fade(tmp_path, isolated_config):
    """A1968: a picture clip with fade_out_s carries fade=t=out:st=<len-out>;
    a clip without fades has no video fade filter."""
    media = tmp_path / "video.mp4"
    media.write_bytes(b"fake video bytes")
    assets = {"v1": {"path": str(media),
                     "sha256": hashlib.sha256(media.read_bytes()).hexdigest(),
                     "probe": {"duration": 10.0, "width": 1920, "height": 1080,
                               "audio_codec": None, "audio_channels": None}}}

    def _clip(clip_id, src_in, src_out, tl_in, **extra):
        clip = {"clip_id": clip_id, "asset_ref": "v1", "src_in": src_in,
                "src_out": src_out, "tl_in": tl_in, "tl_out": tl_in + (src_out - src_in)}
        clip.update(extra)
        return clip

    faded = _clip("c1", 0.0, 10.0, 0.0, fade_out_s=1.5)
    plain = _clip("c2", 0.0, 10.0, 10.0)
    project = {
        "name": "demo", "preset": "shorts", "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": [faded, plain]}],
        "overlays": [], "asset_refs": [], "schema_version": 1,
        "render_settings": {},
    }
    argv = compose.build_render_plan(project, get_preset("shorts"), assets,
                                     engine_config.encoder())
    graph = argv[argv.index("-filter_complex") + 1]
    # The faded clip's chain carries fade=t=out:st=8.5:d=1.5 (10 - 1.5).
    assert "fade=t=out:st=8.5:d=1.5" in graph
    # The unfaded clip's chain carries no video fade: exactly one video
    # fade=t=out in the whole graph. Subtract the audio afade=t=out
    # occurrences (same substring) so the count measures video fades only;
    # there is no fade=t=in anywhere either.
    assert graph.count("fade=t=out") - graph.count("afade=t=out") == 1
    assert "fade=t=in" not in graph
    # The faded clip's picture chain starts with the video fade filter
    # (before the fit / normalise suffix, never adjacent to setsar=1).
    assert '[0:v]fade=t=out:st=8.5:d=1.5' in graph
