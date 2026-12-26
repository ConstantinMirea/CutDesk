"""The animated waveform: arguments, saving, filtergraph, and what is really on the picture (and not in the sound)."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import time
from pathlib import Path

import pytest

import cutdesk_mcp.tools as tools
import engine.audio_export as audio_export
import engine.compose as compose
import engine.preview as preview
import engine.render as render
from jobqueue import jobs
from presets.platforms import get_preset
from project import store
from visual import waveform

CPU = {"prefer": "libx264", "allow_cpu_fallback": True}
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
WIDE, TALL = (1920, 1080), (1080, 1920)


def call(tool, **args):
    return tools.TOOLS[tool][1](args)


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DEFAULT_WORK_DIR", str(tmp_path))
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    call("create_project", name="pod", preset="youtube")
    return tmp_path


# --- arguments and saving -------------------------------------------------------------------------------------------

def test_defaults_are_saved_and_survive_reopening(work):
    saved = call("waveform_overlay", project_id="pod")["result"]["waveform"]
    assert saved == {"source": "mix", "width": 820, "height": 110, "x": 1052, "y": 932, "mode": "cline",
                     "colors": "0x00D4FF|0xFFB300", "scale": "sqrt", "opacity": 0.92, "frame": [1920, 1080]}
    assert store.open_project("pod")["render_settings"]["waveform"] == saved


def test_dry_run_checks_everything_and_saves_nothing(work):
    result = call("waveform_overlay", project_id="pod", start=2, end=9, dry_run=True)["result"]
    assert result["dry_run"] is True and "1052" in str(result)
    with pytest.raises(ValueError, match="opacity"):
        call("waveform_overlay", project_id="pod", opacity=2, dry_run=True)
    assert "waveform" not in store.open_project("pod")["render_settings"]


def test_clear_removes_it_and_dry_run_does_not(work):
    call("waveform_overlay", project_id="pod")
    call("waveform_overlay", project_id="pod", clear=True, dry_run=True)
    assert "waveform" in store.open_project("pod")["render_settings"]
    assert call("waveform_overlay", project_id="pod", clear=True)["result"]["removed"] is True
    assert "waveform" not in store.open_project("pod")["render_settings"]
    assert call("waveform_overlay", project_id="pod", clear=True)["result"]["removed"] is False


@pytest.mark.parametrize("args, says", [
    ({"mode": "bars"}, "unknown mode"), ({"scale": "exp"}, "unknown scale"), ({"position": "left"}, "unknown position"),
    ({"source": "nobody"}, "unknown source"), ({"opacity": -0.1}, "between 0 and 1"), ({"opacity": "x"}, "must be a number"),
    ({"width": 8}, "at least 16"), ({"width": 100.5}, "whole pixels"), ({"x": 1500}, "does not fit"), ({"y": -1}, "does not fit"),
    ({"start": 5, "end": 5}, "greater than"), ({"start": -1}, "negative"), ({"end": 0}, "greater than"), ({"start": float("nan")}, "number"),
    ({"colors": "red[x];movie=a"}, "not a list of colours"), ({"colors": "red:rate=1"}, "not a list of colours"), ({"colors": "red|"}, "not a list"),
])
def test_wrong_arguments_say_what_to_change(work, args, says):
    with pytest.raises(ValueError, match=says):
        call("waveform_overlay", project_id="pod", **args)


def test_schema_offers_the_choices_and_dry_run():
    schema = tools.TOOLS["waveform_overlay"][0]
    assert schema["required"] == ["project_id"] and "waveform_overlay" in tools.WRITE_TOOLS
    fields = schema["properties"]
    assert fields["mode"]["enum"] == ["cline", "line", "point", "p2p"] and fields["scale"]["enum"] == ["sqrt", "lin", "cbrt", "log"]
    assert {"start", "end", "clear", "dry_run", "x", "y", "colors", "opacity", "source"} <= set(fields)


@pytest.mark.parametrize("frame", [WIDE, TALL, (1080, 1350), (1280, 720), (3840, 2160)])
@pytest.mark.parametrize("position", waveform.POSITIONS)
def test_every_named_place_is_inside_the_picture(frame, position):
    made = waveform.make_settings({"position": position}, frame)
    assert 0 <= made["x"] <= frame[0] - 820 and 0 <= made["y"] <= frame[1] - 110


def test_another_output_size_scales_the_waveform_with_the_picture():
    made = waveform.make_settings({}, WIDE)
    assert waveform.box(made, *WIDE) == (820, 110, 1052, 932)
    assert waveform.box(made, 960, 540) == (410, 55, 526, 466)
    width, height, x, y = waveform.box(made, *TALL)
    assert x + width <= 1080 and y + height <= 1920


def test_a_part_of_the_timeline_moves_the_times():
    made = waveform.make_settings({"start": 10, "end": 20}, WIDE)
    assert (waveform.shift(made, 12, 15)["start"], waveform.shift(made, 12, 15)["end"]) == (0, 8)
    assert waveform.shift(made, 0, 10) is None and waveform.shift(made, 20, 30) is None


# --- filtergraph ----------------------------------------------------------------------------------------------------

def clip(name, ref, start, length, **more):
    return {"clip_id": name, "asset_ref": ref, "src_in": 0.0, "src_out": length, "tl_in": start, "tl_out": start + length, **more}


def project(video, sound=(), settings=None, preset="youtube"):
    tracks = [{"track_id": "V1", "kind": "video", "clips": list(video)}]
    tracks += [{"track_id": track, "kind": kind, "clips": list(clips)} for track, kind, clips in sound]
    return {"name": "p", "preset": preset, "version": 1, "tracks": tracks, "overlays": [], "asset_refs": [], "schema_version": 1,
            "render_settings": dict(settings or {}), "_manifest": None}


def entry(path, **probe):
    return {"path": str(path), "probe": {"duration": 4.0, **probe}}


PICTURE = {"width": 1920, "height": 1080, "fps": 30.0, "video_codec": "h264"}
SOUND = {"audio_codec": "aac", "audio_channels": 2}


@pytest.fixture
def fake(tmp_path):
    for name in ("v.mp4", "s.png", "a.wav", "m.wav"):
        (tmp_path / name).write_bytes(b"x")
    return {"v": entry(tmp_path / "v.mp4", **PICTURE, **SOUND), "s": entry(tmp_path / "s.png", width=1920, height=1080),
            "a": entry(tmp_path / "a.wav", **SOUND), "m": entry(tmp_path / "m.wav", **SOUND)}


def graph(made, assets, preset="youtube-1080"):
    argv = compose.build_render_plan(made, get_preset(preset), assets, CPU)
    return argv[argv.index("-filter_complex") + 1]


def test_no_waveform_leaves_the_graph_alone(fake):
    text = graph(project([clip("c", "v", 0, 4)]), fake)
    assert "showwaves" not in text and "asplit" not in text


def test_graph_of_the_whole_mix(fake):
    text = graph(project([clip("c", "v", 0, 4)], settings={"waveform": waveform.make_settings({}, WIDE)}), fake)
    assert ("[wavesrc]aresample=48000,aformat=channel_layouts=stereo,showwaves=s=820x110:mode=cline:rate=30:colors=0x00D4FF|0xFFB300:"
            "scale=sqrt:draw=full,format=rgba,colorchannelmixer=aa=0.92[wave]") in text
    assert "[_fit][wave]overlay=x=1052:y=932:eof_action=pass[_wave]" in text
    assert text.endswith("[mixout];[mixout]asplit=2[wavesrc][audioout]") and "enable=" not in text


@pytest.mark.parametrize("times, enable", [({"start": 1, "end": 3}, "enable='between(t,1,3)'"), ({"start": 1}, "enable='gte(t,1)'"),
                                           ({"end": 3}, "enable='lte(t,3)'")])
def test_graph_with_times(fake, times, enable):
    assert enable in graph(project([clip("c", "v", 0, 4)], settings={"waveform": waveform.make_settings(times, WIDE)}), fake)


def test_times_follow_the_picture_through_a_transition(fake):
    video = [clip("c", "v", 0, 4), clip("d", "v", 4, 4, transition={"type": "crossfade", "duration": 1.0})]
    text = graph(project(video, settings={"waveform": waveform.make_settings({"start": 2, "end": 6}, WIDE)}), fake)
    assert "enable='between(t,2,5)'" in text


def test_one_track_is_tapped_before_the_mix(fake):
    sound = [("A1", "voice", [clip("a", "a", 0, 4)]), ("A2", "music", [clip("m", "m", 0, 4)])]
    for source, tapped, other in (("voice", "sp0", "mu0"), ("A1", "sp0", "mu0"), ("music", "mu0", "sp0")):
        text = graph(project([clip("c", "s", 0, 4)], sound, {"waveform": waveform.make_settings({"source": source}, WIDE, ["A1"])}), fake)
        assert f"[{tapped}]asplit=2[{tapped}mix][{tapped}wave]" in text and f"[{other}]asplit" not in text
        assert f"[{tapped}wave]anull[wavesrc]" in text and f"[{tapped}mix]" in text and "[mixout]" not in text


def test_a_track_joined_by_a_crossfade_is_tapped_once(fake):
    video = [clip("c", "v", 0, 4), clip("d", "v", 4, 4, transition={"type": "crossfade", "duration": 1.0})]
    text = graph(project(video, settings={"waveform": waveform.make_settings({"source": "V1"}, WIDE, ["V1"])}), fake)
    assert text.count("asplit") == 1 and "[across0wave]anull[wavesrc]" in text


def test_a_track_without_sound_gives_no_waveform(fake):
    text = graph(project([clip("c", "v", 0, 4)], settings={"waveform": waveform.make_settings({"source": "music"}, WIDE)}), fake)
    assert "showwaves" not in text and "asplit" not in text


def test_it_lies_below_logo_captions_and_lower_thirds(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path))
    script = tmp_path / "c.ass"
    script.write_text("[Events]\n", encoding="utf-8")
    logo = tmp_path / "logo.png"
    logo.write_bytes(b"x")
    settings = {"waveform": waveform.make_settings({}, WIDE), "ass_path": str(script), "logo": {"path": str(logo)},
                "text": [{"kind": "lower_third", "name": "A", "title": "B", "in": 0.0, "out": 2.0}]}
    made = project([clip("c", "v", 0, 4)], settings=settings)
    made["work_dir"] = str(tmp_path)
    text = graph(made, fake)
    assert text.index("[_wave]") < text.index("[_logo]") < text.index("[_cap]") < text.index("[_text]")


def test_the_brand_logo_comes_only_when_asked_for(fake, tmp_path):
    brand = {"logos": {"primary": str(tmp_path / "s.png")}}
    made = project([clip("c", "v", 0, 4)])
    made["_manifest"] = brand
    assert "[logo]" in graph(made, fake)
    made["render_settings"]["waveform"] = waveform.make_settings({}, WIDE)
    assert "[logo]" not in graph(made, fake)
    made["render_settings"]["logo"] = {"path": str(tmp_path / "s.png")}
    assert "[logo]" in graph(made, fake)


def test_sound_file_and_silent_video_have_no_loose_ends(fake, tmp_path):
    made = project([clip("c", "v", 0, 4)], settings={"waveform": waveform.make_settings({}, WIDE)})
    made["assets"] = fake
    argv = audio_export.build_audio_export_plan(made, "wav", None, tmp_path / "o.wav")
    assert "showwaves" not in " ".join(argv) and "asplit" not in " ".join(argv)
    assert "waveform" in made["render_settings"]
    argv = render.apply_preset_options(compose.build_render_plan(made, get_preset("shorts-silent"), fake, CPU), get_preset("shorts-silent"))
    assert argv[argv.index("-filter_complex") + 1].endswith(";[audioout]anullsink") and "-an" in argv


# --- the real picture and the real sound ----------------------------------------------------------------------------

def ffmpeg(*args):
    done = subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], capture_output=True, timeout=300)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-1500:]
    return done.stdout


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    root = tmp_path_factory.mktemp("media")
    ffmpeg("-f", "lavfi", "-i", "color=c=0x606060:s=1920x1080:r=30:d=4", "-f", "lavfi", "-i", "sine=f=300:d=4:r=48000", "-ac", 2, "-shortest",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", root / "v.mp4")
    ffmpeg("-f", "lavfi", "-i", "color=c=0x606060:s=1920x1080", "-frames:v", 1, root / "s.png")
    ffmpeg("-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*220*t)*(0.6+0.4*sin(2*PI*3*t))':d=4:s=48000", "-ac", 2, root / "a.wav")
    return {"v": entry(root / "v.mp4", **PICTURE, **SOUND), "s": entry(root / "s.png", width=1920, height=1080),
            "a": entry(root / "a.wav", **SOUND)}


def finished(made, assets, folder, name="o.mp4", preset="youtube-1080"):
    preset = get_preset(preset)
    argv = compose.build_render_plan(made, preset, assets, CPU)
    argv = render.apply_preset_options(render._retarget(argv, "libx264", folder / name), preset)
    argv.insert(argv.index("-c:v"), "-preset")
    argv.insert(argv.index("-c:v"), "ultrafast")
    ffmpeg(*argv[2:])
    return folder / name


def differs(raw, frame, area):
    """Share of the pixels inside *area* (x, y, width, height) that are not the grey background, and the same outside."""
    width, height = frame
    x, y, w, h = area
    inside = outside = 0
    for row in range(height):
        line = raw[row * width:(row + 1) * width]
        off = sum(1 for value in line if abs(value - 96) > 12) if line.count(line[0]) != width or abs(line[0] - 96) > 12 else 0
        if off and y <= row < y + h:
            within = sum(1 for value in line[x:x + w] if abs(value - 96) > 12)
            inside, outside = inside + within, outside + off - within
        else:
            outside += off
    return inside / (w * h), outside


def picture(path, frame, at=None):
    seek = [] if at is None else ["-ss", at]
    return ffmpeg("-i", path, *seek, "-frames:v", 1, "-vf", f"scale={frame[0]}:{frame[1]},format=gray", "-f", "rawvideo", "-")


STILL_AND_VOICE = lambda settings, preset="youtube": project(  # noqa: E731
    [clip("c", "s", 0, 4)], [("A1", "voice", [clip("a", "a", 0, 4)])], settings, preset)


@needs_ffmpeg
def test_smoke_a_podcast_clip_shows_its_waveform_and_passes_qc(media, tmp_path):
    made = STILL_AND_VOICE({"waveform": waveform.make_settings({"start": 1, "end": 3}, WIDE)})
    video = finished(made, media, tmp_path)
    for at, visible in ((0.5, False), (2, True), (3.5, False)):
        inside, outside = differs(picture(video, WIDE, at), WIDE, (1050, 930, 824, 114))
        assert (inside > 0.03) is visible and outside == 0, (at, inside, outside)
    checks = preview.qc_basic(str(video), preset="youtube-1080")
    assert checks["overall"] == "pass", checks
    assert picture(video, WIDE, 1.5) != picture(video, WIDE, 2.2)  # it moves


@needs_ffmpeg
@pytest.mark.parametrize("source", ["mix", "voice", "V1"])
def test_the_sound_is_exactly_the_same_with_a_waveform(media, tmp_path, source):
    def sound(settings, name):
        made = project([clip("c", "v", 0, 4)], settings=settings) if source == "V1" else STILL_AND_VOICE(settings)
        return hashlib.md5(ffmpeg("-i", finished(made, media, tmp_path, name), "-vn", "-f", "f32le", "-")).hexdigest()

    assert sound({}, "a.mp4") == sound({"waveform": waveform.make_settings({"source": source}, WIDE, ["V1"])}, "b.mp4")


@needs_ffmpeg
@pytest.mark.parametrize("own, preset, frame", [("youtube", "youtube-1080", WIDE), ("shorts", "shorts", TALL)])
def test_video_and_still_on_one_timeline(media, tmp_path, own, preset, frame):
    made = waveform.make_settings({}, frame)
    video = finished(project([clip("c", "v", 0, 2), clip("d", "s", 2, 2)], [("A1", "voice", [clip("a", "a", 0, 4)])],
                             {"waveform": made, "fit": "crop"}, own), media, tmp_path, preset=preset)
    for at in (1, 3):
        inside, outside = differs(picture(video, frame, at), frame, (made["x"] - 2, made["y"] - 2, 824, 114))
        assert inside > 0.03 and outside == 0, (at, inside, outside)


@needs_ffmpeg
def test_a_video_without_sound_can_show_the_waveform(media, tmp_path):
    made = STILL_AND_VOICE({"waveform": waveform.make_settings({}, TALL)}, "shorts")
    video = finished(made, media, tmp_path, preset="shorts-silent")
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(video)],
                             capture_output=True, text=True).stdout.split()
    assert streams == ["video"]
    place = made["render_settings"]["waveform"]
    assert differs(picture(video, TALL, 2), TALL, (place["x"], place["y"], 820, 110))[0] > 0.03


@needs_ffmpeg
def test_frame_and_range_show_the_same_as_the_render(media, tmp_path):
    made = STILL_AND_VOICE({"waveform": waveform.make_settings({"start": 1, "end": 3}, WIDE)})
    made.update(work_dir=str(tmp_path), assets=media)
    video = finished(made, media, tmp_path)
    area = (1050, 930, 824, 114)
    for at in (0.5, 2.0, 3.5, 4.0):
        frame = picture(preview.render_frame(made, at), WIDE)
        shown, outside = differs(frame, WIDE, area)
        assert outside == 0 and (shown > 0.03) is (at == 2.0), (at, shown, outside)
        if at == 2.0:
            assert abs(shown - differs(picture(video, WIDE, at), WIDE, area)[0]) < 0.03
    job_id = preview.render_range(made, 2.0, 4.0, "youtube-1080")
    limit = time.monotonic() + 180
    job = None
    while time.monotonic() < limit:
        job = jobs.get_job(job_id)
        if job is not None and job.status in ("done", "failed", "cancelled"):
            break
        time.sleep(0.1)
    if job is None or job.status not in ("done", "failed", "cancelled"):
        raise AssertionError(
            "job {} did not reach a terminal status within 180 seconds"
            .format(job_id)
        )
    assert job.status == "done", list(vars(job).items())
    for at, visible in ((0.5, True), (1.5, False)):
        assert (differs(picture(job.output["output"], WIDE, at), WIDE, area)[0] > 0.03) is visible


def test_a_range_takes_lower_thirds_and_captions_along(tmp_path):
    script = tmp_path / "c.ass"
    script.write_text("Dialogue: 0,0:00:05.00,0:00:06.00,Captions,,0,0,0,,hi\n", encoding="utf-8")
    made = project([clip("c", "v", 0, 10)], settings={
        "ass_path": str(script), "text": [{"kind": "lower_third", "name": n, "title": "", "in": a, "out": b} for n, a, b in (("x", 0, 2), ("y", 3, 6))]})
    made["work_dir"] = str(tmp_path)
    settings = preview._slice_project_to_range(made, 4.0, 8.0)["render_settings"]
    assert [(t["name"], t["in"], t["out"]) for t in settings["text"]] == [("y", 0.0, 2.0)]
    assert "0:00:01.00,0:00:02.00" in Path(settings["ass_path"]).read_text(encoding="utf-8")
    assert "0:00:05.00" in script.read_text(encoding="utf-8")


def test_a_measured_offset_of_zero_does_not_stop_the_render():
    """ffmpeg reports numbers as text, "0.00" for example."""
    from audio.loudness import loudnorm_filter

    measured = {"input_i": "-20.00", "input_tp": "-3.10", "input_lra": "4.00", "input_thresh": "-30.00", "target_offset": "0.00"}
    assert "offset=0:" in loudnorm_filter(measured=measured)
