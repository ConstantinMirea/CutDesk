"""What a viewer sees and hears, measured in the finished file. A green render says nothing about colour, shape or font.

Found by watching a real video on 23 Dec 2026: blue with the AMD encoder, a stretched zoom, Arial captions, unducked music.
"""
from __future__ import annotations

import struct
import subprocess

import pytest

import cutdesk_mcp.tools as tools
import engine.compose as compose
import engine.render as render
from presets.platforms import get_preset
from project import store
from visual.kenburns import ken_burns


def _ffmpeg(*args):
    done = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], capture_output=True, timeout=120)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-800:]
    return done.stdout


def _graph(argv):
    return argv[argv.index("-filter_complex") + 1]


@pytest.fixture
def media(tmp_path, monkeypatch):
    monkeypatch.setattr(compose, "load_brand_manifest", lambda *a, **k: None)
    _ffmpeg("-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30:d=2", "-f", "lavfi", "-i", "sine=d=2", "-shortest",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(tmp_path / "v.mp4"))
    _ffmpeg("-f", "lavfi", "-i", "sine=f=900:d=2", str(tmp_path / "m.wav"))
    return {"v": {"path": str(tmp_path / "v.mp4"), "probe": {"width": 320, "height": 180, "duration": 2.0, "fps": 30.0,
                                                              "audio_codec": "aac", "audio_channels": 2}},
            "m": {"path": str(tmp_path / "m.wav"), "probe": {"duration": 2.0, "audio_codec": "pcm_s16le", "audio_channels": 1}}}


def _project(settings=None, music_track=None):
    clip = {"clip_id": "c1", "asset_ref": "v", "src_in": 0.0, "src_out": 2.0, "tl_in": 0.0, "tl_out": 2.0}
    tracks = [{"track_id": "V1", "kind": "video", "clips": [clip]}]
    if music_track:
        tracks.append({"track_id": "A1", "kind": music_track, "clips": [{**clip, "clip_id": "c2", "asset_ref": "m"}]})
    return {"name": "p", "preset": "preview", "version": 1, "tracks": tracks, "overlays": [], "asset_refs": [],
            "schema_version": 1, "render_settings": {"_no_logo": True, **(settings or {})}}


def _plan(project, assets):
    return compose.build_render_plan(project, get_preset("preview"), assets, {"prefer": "libx264", "allow_cpu_fallback": True})


def test_the_encoder_always_gets_a_video_colour_format(media):
    assert _graph(_plan(_project(), media)).count("format=yuv420p[_videoout]") == 1


def test_duck_music_works_on_any_audio_track(media):
    duck = {"duck": {"voice_track": "V1", "music_asset_id": "m"}}
    assert "sidechaincompress" in _graph(_plan(_project(duck, "audio"), media))
    assert "sidechaincompress" not in _graph(_plan(_project(None, "audio"), media))


def test_captions_name_their_font_folder(media, tmp_path):
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    script = tmp_path / "c.ass"
    script.write_text(f"[Events]\n; fontsdir: {fonts}\n", encoding="utf-8")
    assert ":fontsdir='" in _graph(_plan(_project({"ass_path": str(script)}), media))
    script.write_text("[Events]\n; fontsdir: Z:/not/there\n", encoding="utf-8")
    assert "fontsdir" not in _graph(_plan(_project({"ass_path": str(script)}), media))


@pytest.mark.parametrize("source, output", [((640, 360), (270, 480)), ((360, 640), (480, 270)), ((640, 360), (480, 270))])
def test_a_zoom_never_stretches_the_picture(tmp_path, source, output):
    """A white square in the middle stays a square."""
    (w, h), side = source, 80
    clip = {"still": True, "width": w, "height": h, "src_in": 0.0, "src_out": 0.2}
    full = {"x": 0, "y": 0, "w": w, "h": h}
    flt = ken_burns(clip, full, full, output_size=output, fps=30)
    raw = _ffmpeg("-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:d=0.04:r=25",
                  "-vf", f"drawbox=x={(w - side) // 2}:y={(h - side) // 2}:w={side}:h={side}:c=white:t=fill,{flt},format=gray",
                  "-frames:v", "1", "-f", "rawvideo", "-")
    out_w, out_h = output
    rows = [raw[i * out_w:(i + 1) * out_w] for i in range(out_h)]
    wide = sum(v > 128 for v in rows[out_h // 2])
    high = sum(row[out_w // 2] > 128 for row in rows)
    assert wide > 40 and abs(wide - high) <= 4, (wide, high)


def test_the_reported_length_is_the_length_of_the_file():
    def clip(start, end, transition=None):
        return {"tl_in": start, "tl_out": end, **({"transition": transition} if transition else {})}

    fade = {"type": "crossfade", "duration": 1.0}
    video = {"kind": "video", "clips": [clip(0, 6), clip(6, 14, fade), clip(14, 20, {"type": "cut", "duration": 0.5})]}
    assert render._finished_seconds({"tracks": [video]}) == 19.0
    assert render._finished_seconds({"tracks": [video, {"kind": "audio", "clips": [clip(0, 19.5)]}]}) == 19.5
    assert render._finished_seconds({"duration_seconds": 3}) == 3.0


def test_render_uses_the_format_of_the_project(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    call = lambda tool, **args: tools.TOOLS[tool][1](args)
    call("create_project", name="wide", preset="youtube")
    call("add_clip", project_id="wide", track="V1", asset_id="media/a.mp4", **{"in": 0.0, "out": 2.0, "at": 0.0})
    assert "'youtube-1080'" in str(call("render", project_id="wide", dry_run=True))
    assert "'shorts'" in str(call("render", project_id="wide", preset="shorts", dry_run=True))


def test_captions_use_the_family_name_inside_the_font_file(tmp_path):
    """libass finds "Anton", never "Anton-Regular"; the wrong name silently gives Arial."""
    from captions.burn import build_ass

    words = [{"id": "w", "text": " hi", "start": 0.0, "end": 1.0}]
    # The smallest font file with only a name: header, one table entry, one name record (family, Windows, UTF-16).
    name = "My Family".encode("utf-16-be")
    table = struct.pack(">3H", 0, 1, 18) + struct.pack(">6H", 3, 1, 0x409, 1, len(name), 0) + name
    font = tmp_path / "File-Name.ttf"
    font.write_bytes(struct.pack(">L4H", 0x10000, 1, 0, 0, 0) + b"name" + struct.pack(">3L", 0, 28, len(table)) + table)
    assert "Style: Captions,My Family," in build_ass(words, {"font": str(font)})
    assert "Style: Captions,Missing-Font," in build_ass(words, {"font": str(tmp_path / "Missing-Font.ttf")})


def test_clips_joined_by_crossfades_stay_equally_loud(tmp_path, monkeypatch):
    """Four tones, three crossfades. Every middle clip used to be mixed in twice: 9 dB between equally loud clips."""
    monkeypatch.setattr(compose, "load_brand_manifest", lambda *a, **k: None)
    monkeypatch.setattr(compose, "loudnorm_filter", lambda *a, **k: "anull")
    tones, assets, clips = (300, 600, 1200, 2400), {}, []
    for i, tone in enumerate(tones):
        path = tmp_path / f"t{i}.mp4"
        _ffmpeg("-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30:d=4", "-f", "lavfi", "-i", f"sine=f={tone}:d=4:r=48000",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path))
        assets[str(i)] = {"path": str(path), "probe": {"width": 320, "height": 180, "duration": 4.0, "fps": 30.0,
                                                       "audio_codec": "aac", "audio_channels": 1}}
        clips.append({"clip_id": f"c{i}", "asset_ref": str(i), "src_in": 0.0, "src_out": 4.0, "tl_in": 4.0 * i, "tl_out": 4.0 * i + 4,
                      **({"transition": {"type": "crossfade", "duration": 1.0}} if i else {})})
    project = _project()
    project["tracks"][0]["clips"] = clips
    argv = _plan(project, assets)
    argv[-1] = str(tmp_path / "out.mp4")
    subprocess.run(argv, check=True, capture_output=True, timeout=120)

    def loud(at, tone):
        text = subprocess.run(["ffmpeg", "-ss", str(at), "-t", "0.08", "-i", argv[-1], "-af",
                               f"bandpass=f={tone}:width_type=h:w=60,volumedetect", "-f", "null", "-"],
                              capture_output=True, text=True, timeout=60).stderr
        return float(text.split("max_volume:")[1].split("dB")[0])

    alone = [loud(at, tone) for at, tone in zip((1.5, 4.5, 7.5, 11.0), tones)]
    assert max(alone) - min(alone) <= 1.0, alone
    assert loud(3.05, tones[1]) < alone[1] - 8  # the second clip starts softly
    assert loud(6.9, tones[1]) < alone[1] - 8  # and has nearly gone at the end of its own crossfade


def test_the_logo_stays_small_in_a_wide_video():
    from visual.overlay import overlay_geometry

    assert overlay_geometry(1080, 1920) == {"width": 300, "x": 752, "y": 240}  # portrait as before
    assert overlay_geometry(1920, 1080) == {"width": 300, "x": 1592, "y": 28}
    assert overlay_geometry(1920, 1080, "bottom-left") == {"width": 300, "x": 28, "y": 752}


def test_a_hole_in_a_sound_track_does_not_pull_the_voice_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(compose, "load_brand_manifest", lambda *a, **k: None)
    monkeypatch.setattr(compose, "loudnorm_filter", lambda *a, **k: "anull")
    assets, clips = {}, []
    for i, sound in enumerate(("sine=f=300:d=4:r=48000", "sine=f=600:d=3.4:r=48000,asetpts=PTS+if(gte(T\\,1)\\,0.6/TB\\,0)",
                               "sine=f=1200:d=4:r=48000")):
        path = tmp_path / f"h{i}.mkv"
        _ffmpeg("-f", "lavfi", "-i", "color=c=gray:s=320x180:r=30:d=4", "-f", "lavfi", "-i", sound,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", str(path))
        assets[str(i)] = {"path": str(path), "probe": {"width": 320, "height": 180, "duration": 4.0, "fps": 30.0,
                                                       "audio_codec": "pcm_s16le", "audio_channels": 1}}
        clips.append({"clip_id": f"c{i}", "asset_ref": str(i), "src_in": 0.0, "src_out": 4.0, "tl_in": 4.0 * i, "tl_out": 4.0 * i + 4,
                      **({"transition": {"type": "crossfade", "duration": 1.0}} if i else {})})
    project = _project()
    project["tracks"][0]["clips"] = clips
    argv = _plan(project, assets)
    argv[-1] = str(tmp_path / "out.mp4")
    subprocess.run(argv, check=True, capture_output=True, timeout=120)
    ends = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=duration", "-of", "csv=p=0", argv[-1]],
                          capture_output=True, text=True, timeout=60, check=True).stdout.split()
    assert [round(float(end), 1) for end in ends] == [10.0, 10.0], ends
