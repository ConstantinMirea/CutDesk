"""A1781: P1-10 compose-layer tests (golden argv, fit modes, encoder resolve).

Hermetic: every argv assertion is built from build_render_plan with injected
assets and config; the single lavfi integration test is the only test that runs
the real ffmpeg (skipped when it is absent).
"""

import importlib
import importlib.util
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _is_real(module) -> bool:
    """True when the module is the genuine one, not a MagicMock stand-in."""
    import unittest.mock
    return not isinstance(module, unittest.mock.MagicMock)


def _load_from_file(name):
    """Load a real module from its source file, bypassing sys.modules."""
    import types
    path = ROOT / (name.replace(".", "/") + ".py")
    if not path.is_file():
        init = ROOT / name.replace(".", "/") / "__init__.py"
        if not init.is_file():
            # A namespace package (e.g. engine/): create a real package module.
            module = types.ModuleType(name)
            module.__path__ = [str(ROOT / name.replace(".", "/"))]
            sys.modules[name] = module
            return module
        path = init
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    parent = name.rpartition(".")[0]
    if parent:
        existing = sys.modules.get(parent)
        if existing is None or not isinstance(getattr(existing, "__path__", None), list):
            sys.modules[parent] = _load_from_file(parent)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def _real_module(name):
    """Import the genuine module even when a previous test file left a
    MagicMock in sys.modules under that name (test_mcp_server patches the
    core modules globally in setup_module). The sys.modules entry is restored
    afterwards so later test files still see whatever was installed."""
    previous = sys.modules.get(name)
    sys.modules.pop(name, None)
    try:
        module = importlib.import_module(name)
        if not _is_real(module):
            module = _load_from_file(name)
    finally:
        if previous is not None:
            sys.modules[name] = previous
    return module


# Import the genuine modules once, then restore sys.modules so the mocks that
# test_mcp_server installed (if any) survive for the rest of the session.
_PRE_IMPORT_MODULES = dict(sys.modules)
engine_config = _real_module("engine.config")
compose = _real_module("engine.compose")
render_module = _real_module("engine.render")
_presets_platforms = _real_module("presets.platforms")
get_preset = _presets_platforms.get_preset
_overlay = _real_module("visual.overlay")
build_overlay_filter = _overlay.build_overlay_filter
overlay_geometry = _overlay.overlay_geometry
sys.modules.clear()
sys.modules.update(_PRE_IMPORT_MODULES)


@pytest.fixture
def isolated_config(monkeypatch, tmp_path):
    """Config pointing at a tmp work dir so engine_config never leaks machine paths."""
    (tmp_path / "config.toml").write_text(
        '[encoder]\nprefer = "libx264"\nallow_cpu_fallback = true\n', encoding="utf-8"
    )
    real_config_path = engine_config.CONFIG_PATH
    real_local_config_path = engine_config.LOCAL_CONFIG_PATH
    # Remember whether the sys.modules entry was a genuine module before this
    # fixture ran (a MagicMock stand-in may be installed under the name).
    was_real = _is_real(sys.modules.get("engine.config", engine_config))
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path / "work"))
    # A1826 (test isolation): visual.overlay.load_brand_manifest reads
    # <repo>/config.local.toml directly (not engine_config.LOCAL_CONFIG_PATH),
    # so an operator brand_manifest there added a logo -i input to every plan
    # built under this fixture. The tmp config has no brand manifest.
    monkeypatch.setattr(compose, "load_brand_manifest", lambda *args, **kwargs: None)
    engine_config.reload()
    yield
    # A1810: monkeypatch already restored the paths; leave the genuine
    # engine.config module and the real config paths in place so later test
    # files (e.g. test_burn, test_captions_timed, test_config, test_gpu_lock,
    # test_no_internal_paths) never see this fixture's tmp config or a
    # stand-in module object.
    if was_real:
        sys.modules["engine.config"] = engine_config
    engine_config.CONFIG_PATH = real_config_path
    engine_config.LOCAL_CONFIG_PATH = real_local_config_path
    engine_config.reload()


def make_clip(asset_ref="a1", src_in=0.0, src_out=None, tl_out=None):
    return {
        "clip_id": "clip1",
        "asset_ref": asset_ref,
        "src_in": src_in,
        "src_out": src_out if src_out is not None else 5.0,
        "tl_in": 0.0,
        "tl_out": tl_out if tl_out is not None else 5.0,
    }


def make_project(clips, render_settings=None):
    return {
        "name": "demo",
        "preset": "shorts",
        "version": 1,
        "tracks": [{"track_id": "v0", "kind": "video", "clips": list(clips)}],
        "overlays": [],
        "asset_refs": [],
        "schema_version": 1,
        "render_settings": dict(render_settings or {}),
    }


def make_assets(tmp_path, name="clip.mp4"):
    import hashlib
    media = tmp_path / name
    media.write_bytes(b"fake video bytes")
    return {
        "a1": {
            "path": str(media),
            "sha256": hashlib.sha256(media.read_bytes()).hexdigest(),
            "probe": {"duration": 10.0, "width": 1920, "height": 1080,
                      "audio_codec": None, "audio_channels": None},
        },
    }


def test_build_render_plan_logo_is_input_and_golden_argv(tmp_path, isolated_config):
    """The logo rides as an -i input, never as movie= inside the filtergraph."""
    assets = make_assets(tmp_path)
    project = make_project([make_clip()], {"logo_path": str(tmp_path / "logo.png")})
    preset = get_preset("shorts")
    argv = compose.build_render_plan(project, preset, assets, engine_config.encoder())

    assert isinstance(argv, list) and all(isinstance(item, str) for item in argv)
    assert argv[0] == "ffmpeg" and "-y" in argv
    # The logo is a real input: one extra -i compared to the no-logo plan.
    without_logo = compose.build_render_plan(
        make_project([make_clip()], {"_no_logo": True}), preset, assets, engine_config.encoder()
    )
    assert argv.count("-i") == without_logo.count("-i") + 1
    assert str(tmp_path / "logo.png") in argv
    # The filtergraph never references the logo as movie=.
    graph = argv[argv.index("-filter_complex") + 1]
    assert "movie=" not in graph
    # Every clip input is trimmed with -ss/-t.
    assert "-ss" in argv and "-t" in argv
    # Output tail: mapped, framed, encoded into the real output.
    assert argv[-1] == "output"  # the literal fallback output name
    assert argv[argv.index("-map") + 1] == "[_videoout]"
    assert argv[argv.index("-c:v") + 1] == "libx264"


def test_golden_argv_two_clips_concat_order(tmp_path, isolated_config):
    """Two clips on one track concat in timeline order; audio labels align."""
    assets = make_assets(tmp_path)
    project = make_project([make_clip("a1"), make_clip("a1")])
    preset = get_preset("shorts")
    argv = compose.build_render_plan(project, preset, assets, engine_config.encoder())
    graph = argv[argv.index("-filter_complex") + 1]
    assert "concat=n=2:v=1:a=0" in graph
    # Two trimmed inputs, one per clip.
    assert argv.count("-ss") == 2 and argv.count("-t") == 2


def test_fit_modes_never_stretch(tmp_path, isolated_config):
    """crop/pad/blur-pad each carry force_original_aspect_ratio; same-aspect is plain scale."""
    assets = make_assets(tmp_path)  # probe 1920x1080 vs 1080x1920 preset: different aspect
    for mode in compose.FIT_MODES:
        project = make_project([make_clip()], {"fit": mode})
        argv = compose.build_render_plan(
            project, get_preset("shorts"), assets, engine_config.encoder()
        )
        graph = argv[argv.index("-filter_complex") + 1]
        if mode == "blur-pad":
            assert "split[bgsrc][fgsrc]" in graph
            assert "gblur=sigma=30" in graph
            assert "force_original_aspect_ratio=decrease" in graph
        elif mode == "crop":
            assert "force_original_aspect_ratio=increase" in graph
            assert "crop=1080:1920" in graph
        else:
            assert "force_original_aspect_ratio=decrease" in graph
            assert "pad=1080:1920" in graph

    # A1781 MUST: even a same-aspect source never gets a bare scale filter -
    # every emitted scale=WIDTH:HEIGHT carries force_original_aspect_ratio.
    assets["a1"]["probe"].update({"width": 1080, "height": 1920})
    project = make_project([make_clip()], {"fit": "crop"})
    argv = compose.build_render_plan(project, get_preset("shorts"), assets, engine_config.encoder())
    graph = argv[argv.index("-filter_complex") + 1]
    assert "scale=1080:1920:force_original_aspect_ratio=increase" in graph

    with pytest.raises(ValueError):
        compose.build_render_plan(
            make_project([make_clip()], {"fit": "stretch"},), get_preset("shorts"),
            assets, engine_config.encoder(),
        )


def test_escaped_logo_quote_colon_space_unc(tmp_path, isolated_config):
    """A UNC logo path with a quote, space and colon survives the filter escaping."""
    logo = tmp_path / "logo.png"
    logo.write_bytes(b"\x89PNG")
    awkward = r"\\server\share\my logo's:clip.png"
    escaped = compose.escape_filter_path(awkward)
    assert "\\\\" in escaped and "\\'" in escaped and "\\:" in escaped
    assert " " not in escaped.replace("\\ ", "")  # every space escaped
    # The overlay builder emits the quoted escaped path, not the raw one; the
    # embedded quote closes/reopens the single-quoting ('\'').
    fragment = build_overlay_filter(1080, 1920, awkward, "top-right")
    quoted = "'" + escaped.replace("'", "'\\''") + "'"
    assert f"movie={quoted}," in fragment
    assert awkward not in fragment


def test_ass_caption_burning_escaped(tmp_path, isolated_config):
    """ASS captions burn with the ass filter and the escaped caption path."""
    assets = make_assets(tmp_path)
    captions = tmp_path / "subs.ass"
    captions.write_text("[Script Info]", encoding="utf-8")
    project = make_project([make_clip()], {"caption_path": str(captions)})
    argv = compose.build_render_plan(
        project, get_preset("shorts"), assets, engine_config.encoder()
    )
    graph = argv[argv.index("-filter_complex") + 1]
    quoted = "'" + compose.escape_filter_path(str(captions)).replace("'", "'\\''") + "'"
    assert f"ass={quoted}" in graph


def test_anullsrc_for_silent_clips(tmp_path, isolated_config):
    """A clip whose probe recorded no audio stream gets an anullsrc lavfi input."""
    assets = make_assets(tmp_path)
    assets["a1"]["probe"]["audio_codec"] = None
    assets["a1"]["probe"]["audio_channels"] = None
    project = make_project([make_clip()])
    argv = compose.build_render_plan(
        project, get_preset("shorts"), assets, engine_config.encoder()
    )
    assert any(item.startswith("anullsrc=r=") for item in argv)


def test_src_out_clamped_to_asset_duration(tmp_path, isolated_config):
    """A src_out past the end of the file is clamped to the probed duration."""
    assets = make_assets(tmp_path)
    assets["a1"]["probe"]["duration"] = 10.0
    project = make_project([make_clip(src_in=2.0, src_out=99.0)])
    argv = compose.build_render_plan(
        project, get_preset("shorts"), assets, engine_config.encoder()
    )
    ss = argv[argv.index("-ss") + 1]
    duration = argv[argv.index("-t") + 1]
    assert float(ss) == 2.0
    # Clamped: 10.0 (asset duration) - 2.0 (src_in) = 8.0 seconds.
    assert float(duration) == pytest.approx(8.0)


def test_sha_mismatch_raises_naming_asset_and_reimport(tmp_path, isolated_config):
    """A changed asset file is refused with the asset id and a re-import hint."""
    assets = make_assets(tmp_path)
    # Record the file's real digest, then mutate the file so it no longer matches.
    import hashlib
    digest = hashlib.sha256(Path(assets["a1"]["path"]).read_bytes()).hexdigest()
    assets["a1"]["sha256"] = digest
    compose._verify_assets(compose._resolve_assets(assets))  # matches before mutation
    media = Path(assets["a1"]["path"])
    media.write_bytes(b"different bytes now")
    project = make_project([make_clip()])
    with pytest.raises(ValueError) as excinfo:
        compose.build_render_plan(
            project, get_preset("shorts"), assets, engine_config.encoder()
        )
    message = str(excinfo.value)
    assert "a1" in message and "re-import" in message


def test_zero_clip_project_raises(tmp_path, isolated_config):
    """A project with no picture clips is refused."""
    with pytest.raises(ValueError) as excinfo:
        compose.build_render_plan(make_project([]), get_preset("shorts"), {}, engine_config.encoder())
    assert "no clips" in str(excinfo.value)


def test_encoder_resolve_table():
    """prefer wins; auto maps the vendor; no GPU + no fallback raises."""
    assert compose.resolve_encoder({"prefer": "h264_nvenc"})["codec"] == "h264_nvenc"
    assert compose.resolve_encoder({"prefer": "libx264"})["codec"] == "libx264"
    assert compose.resolve_encoder({"prefer": "auto"}, probe_vendor=lambda: "nvidia")["codec"] == "h264_nvenc"
    assert compose.resolve_encoder({"prefer": "auto"}, probe_vendor=lambda: "amd")["codec"] == "h264_amf"
    assert compose.resolve_encoder({"prefer": "auto"}, probe_vendor=lambda: "")["codec"] == "libx264"
    with pytest.raises(ValueError):
        compose.resolve_encoder(
            {"prefer": "auto", "allow_cpu_fallback": False}, probe_vendor=lambda: ""
        )


def test_substitute_loudnorm_two_pass():
    """Pass 2 replaces the one-pass loudnorm filter with the measured one."""
    measured = {"input_i": -14.0, "input_tp": -1.0, "input_lra": 11.0,
                "input_thresh": -24.0, "target_offset": 0.0}
    argv = ["ffmpeg", "-filter_complex", "loudnorm=I=-14:TP=-1:LRA=11", "-f", "mp4", "out"]
    updated = compose.substitute_loudnorm(argv, measured)
    assert updated[2] == "loudnorm=I=-14:TP=-1:LRA=11:measured_I=-14:measured_TP=-1:" \
        "measured_LRA=11:measured_thresh=-24:offset=0:linear=true"
    # No measurement leaves the argv untouched (as a copy).
    assert compose.substitute_loudnorm(argv, {}) == argv


def test_substitute_loudnorm_keeps_project_target():
    """Pass 2 keeps a project-saved -12 target instead of the -14 default."""
    measured = {"input_i": -14.0, "input_tp": -1.0, "input_lra": 11.0,
                "input_thresh": -24.0, "target_offset": 0.0}
    argv = ["ffmpeg", "-filter_complex", "loudnorm=I=-12:TP=-1:LRA=11", "-f", "mp4", "out"]
    updated = compose.substitute_loudnorm(argv, measured, integrated_lufs=-12)
    assert updated[2].startswith("loudnorm=I=-12:")
    assert "measured_I=" in updated[2]
    assert not updated[2].startswith("loudnorm=I=-14:")


def test_render_manifest_sidecar_written(monkeypatch, tmp_path, isolated_config):
    """A successful render writes <output>.render.json with argv and hashes."""
    assets = make_assets(tmp_path)
    project = make_project([make_clip()])
    project["work_dir"] = str(tmp_path)

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        cancel_callback()
        Path(command[-1]).write_bytes(b"payload")
        return {"encoder_version": "ffmpeg version test"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(project, get_preset("shorts"))
    deadline_job = None
    import time
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            deadline_job = job
            break
        time.sleep(0.01)
    assert deadline_job is not None and deadline_job.status == "done"
    sidecars = list((tmp_path / "renders").glob("*.render.json"))
    assert len(sidecars) == 1
    import json
    manifest = json.loads(sidecars[0].read_text(encoding="utf-8"))
    assert manifest["project_name"] == "demo"
    assert len(manifest["project_sha256"]) == 64
    assert manifest["argv"][0] == "ffmpeg"
    assert manifest["output_sha256"]
    assert manifest["size_bytes"] == 7


def test_cancel_cleanup_removes_partial_output(monkeypatch, tmp_path, isolated_config):
    """A cancelled job deletes the partial output it produced."""
    assets = make_assets(tmp_path)
    project = make_project([make_clip()])
    project["work_dir"] = str(tmp_path)
    calls = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        calls.append(list(command))
        Path(command[-1]).write_bytes(b"partial")
        raise render_module.jobs.JobCancelled("cancelled mid-render")

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(project, get_preset("shorts"))
    import time
    deadline = time.monotonic() + 5
    job = None
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            break
        time.sleep(0.01)
    assert job is not None and job.status == "cancelled"
    renders = list((tmp_path / "renders").glob("*")) if (tmp_path / "renders").exists() else []
    assert renders == []


def test_lavfi_logo_pixel_at_geometry(tmp_path, isolated_config):
    """Integration: the composed filtergraph really puts the logo at x=752:y=240."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    geometry = overlay_geometry(1080, 1920, "top-right")
    assert (geometry["x"], geometry["y"]) == (752, 240)

    logo = tmp_path / "logo.png"
    _make_test_logo(logo)  # a 600x600 white PNG (scaled to 300 wide)
    import subprocess
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1080x1920:d=0.1:r=30",
            "-i", str(logo),
            "-filter_complex",
            f"[1:v]scale=300:-1,colorchannelmixer=aa=1[logo];"
            f"[0:v][logo]overlay=x={geometry['x']}:y={geometry['y']}",
            "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo",
            str(tmp_path / "frame.raw"),
        ],
        capture_output=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-400:]
    data = (tmp_path / "frame.raw").read_bytes()
    width = 1080
    assert len(data) == width * 1920 * 3

    def pixel(x, y):
        offset = (y * width + x) * 3
        return data[offset]

    # Inside the logo box (x>=752, y>=240) the pixel is bright; outside it is
    # the black backdrop.
    assert pixel(800, 300) == 255
    assert pixel(100, 300) == 0   # left of the logo column
    assert pixel(800, 235) == 0   # above the logo row


def _make_test_logo(path: Path) -> Path:
    """A 600x600 white PNG logo (via ffmpeg lavfi) for the pixel test."""
    import subprocess
    if not path.exists():
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "color=c=white:s=600x600:d=0.1",
                "-frames:v", "1", str(path),
            ],
            capture_output=True, check=True, timeout=120,
        )
    return path


def _timed_clip(clip_id, asset_ref, src_in, src_out, tl_in):
    return {"clip_id": clip_id, "asset_ref": asset_ref, "src_in": src_in,
            "src_out": src_out, "tl_in": tl_in, "tl_out": tl_in + (src_out - src_in)}


def _audio_assets(tmp_path, specs):
    import hashlib
    assets = {}
    for ref, filename, with_audio in specs:
        media = tmp_path / filename
        media.write_bytes(b"fake " + filename.encode())
        probe = {"duration": 10.0, "width": 1920, "height": 1080,
                 "audio_codec": "aac" if with_audio else None,
                 "audio_channels": 2 if with_audio else None}
        if filename.endswith((".wav", ".mp3")):
            probe.update({"width": None, "height": None, "video_codec": None})
        assets[ref] = {"path": str(media), "sha256": hashlib.sha256(media.read_bytes()).hexdigest(),
                       "probe": probe}
    return assets


def _graph_of(argv):
    return argv[argv.index("-filter_complex") + 1]


def _assert_every_i_preceded_by_whitelist(argv):
    for index, item in enumerate(argv):
        if item == "-i":
            assert argv[index - 2:index] == ["-protocol_whitelist", "file"], argv[index - 2:index + 2]


def test_render_plan_places_clips_by_timeline_position_with_gap(tmp_path, isolated_config):
    assets = _audio_assets(tmp_path, [("a1", "a.mp4", True), ("a2", "b.mp4", True)])
    project = make_project([
        _timed_clip("b", "a2", 0.0, 5.0, 8.0),
        _timed_clip("a", "a1", 0.0, 5.0, 0.0),
    ])
    argv = compose.build_render_plan(project, get_preset("shorts"), assets, engine_config.encoder())
    assert argv.index(str(Path(assets["a1"]["path"]))) < argv.index(str(Path(assets["a2"]["path"])))
    assert any("color=c=black" in item and "d=3.000000" in item for item in argv)
    graph = _graph_of(argv)
    assert "concat=n=3:v=1:a=0" in graph
    assert "[2:a]adelay=8000|8000" in graph
    assert "[0:a]" in graph
    contiguous = make_project([_timed_clip("a", "a1", 0.0, 5.0, 0.0),
                               _timed_clip("b", "a2", 0.0, 5.0, 5.0)])
    argv2 = compose.build_render_plan(contiguous, get_preset("shorts"), assets, engine_config.encoder())
    assert not any("color=c=black" in item for item in argv2)
    assert "concat=n=2:v=1:a=0" in _graph_of(argv2)
    assert "[1:a]adelay=5000|5000" in _graph_of(argv2)


def test_render_plan_overlap_later_clip_wins(tmp_path, isolated_config):
    assets = _audio_assets(tmp_path, [("a1", "a.mp4", True), ("a2", "b.mp4", True)])
    project = make_project([_timed_clip("a", "a1", 0.0, 5.0, 0.0),
                            _timed_clip("b", "a2", 0.0, 5.0, 3.0)])
    argv = compose.build_render_plan(project, get_preset("shorts"), assets, engine_config.encoder())
    durations = [argv[i + 1] for i, item in enumerate(argv) if item == "-t"]
    # Clip a spans 0-5s and the later clip b starts at 3s, so a trims to 3s
    # (the later clip wins the overlapped span) and b keeps its full 5s.
    assert "3.000000" in durations
    assert "5.000000" in durations
    assert "concat=n=2:v=1:a=0" in _graph_of(argv)
    assert "[1:a]adelay=3000|3000" in _graph_of(argv)


def test_render_plan_audio_only_tracks_not_in_video_concat(tmp_path, isolated_config):
    assets = _audio_assets(tmp_path, [("v1", "video.mp4", True),
                                      ("w1", "voice.wav", True), ("m1", "music.mp3", True)])
    project = make_project([_timed_clip("v", "v1", 0.0, 5.0, 0.0)],
                           {"logo": {"position": "top-right", "opacity": 1.0, "safe_zone": True,
                                     "path": str(tmp_path / "logo.png")}})
    project["tracks"].append({"track_id": "voice", "kind": "voice",
                              "clips": [_timed_clip("vo", "w1", 0.0, 5.0, 0.0)]})
    project["tracks"].append({"track_id": "music", "kind": "music",
                              "clips": [_timed_clip("mu", "m1", 0.0, 5.0, 0.0)]})
    argv = compose.build_render_plan(project, get_preset("shorts"), assets, engine_config.encoder())
    graph = _graph_of(argv)
    # Only the picture clip feeds the video concat; voice/music are audio-only.
    assert "concat=n=1" not in graph and "concat=n=2" not in graph
    assert "[0:v]" in graph and "[1:v]" not in graph and "[2:v]" not in graph
    assert str(Path(assets["w1"]["path"])) in argv and str(Path(assets["m1"]["path"])) in argv
    assert str(tmp_path / "logo.png") in argv
    _assert_every_i_preceded_by_whitelist(argv)
    assert "-async" in argv


def test_render_plan_ducking_uses_speech_and_music_buses(tmp_path, isolated_config):
    assets = _audio_assets(tmp_path, [("v1", "video.mp4", True),
                                      ("w1", "voice.wav", True), ("m1", "music.mp3", True)])
    duck = {"threshold_db": -20, "ratio": 6, "attack_ms": 10, "release_ms": 100}
    project = make_project([_timed_clip("v", "v1", 0.0, 5.0, 0.0)], {"duck": duck})
    project["tracks"].append({"track_id": "voice", "kind": "voice",
                              "clips": [_timed_clip("vo", "w1", 0.0, 5.0, 0.0)]})
    project["tracks"].append({"track_id": "music", "kind": "music",
                              "clips": [_timed_clip("mu", "m1", 0.0, 5.0, 0.0)]})
    graph = _graph_of(compose.build_render_plan(
        project, get_preset("shorts"), assets, engine_config.encoder()))
    assert "threshold=0.1:ratio=6:attack=10:release=100" in graph
    assert "sidechaincompress=" in graph
    # The voice track replaces the video-clip audio: speech appears exactly once.
    assert graph.count("[0:a]") == 0 and graph.count("[1:a]") == 1
    no_music = make_project([_timed_clip("v", "v1", 0.0, 5.0, 0.0)], {"duck": duck})
    no_music["tracks"].append({"track_id": "voice", "kind": "voice",
                               "clips": [_timed_clip("vo", "w1", 0.0, 5.0, 0.0)]})
    assert "sidechaincompress" not in _graph_of(compose.build_render_plan(
        no_music, get_preset("shorts"), assets, engine_config.encoder()))
    music_only = make_project([_timed_clip("v", "v1", 0.0, 5.0, 0.0)])
    music_only["tracks"].append({"track_id": "music", "kind": "music",
                                 "clips": [_timed_clip("mu", "m1", 0.0, 5.0, 0.0)]})
    graph_only = _graph_of(compose.build_render_plan(
        music_only, get_preset("shorts"), assets, engine_config.encoder()))
    assert "sidechaincompress" not in graph_only and "[1:a]adelay" in graph_only
    amount_project = make_project([_timed_clip("v", "v1", 0.0, 5.0, 0.0)],
                                  {"duck": {"amount": 9, "threshold_db": -24}})
    amount_project["tracks"].extend([
        {"track_id": "voice", "kind": "voice", "clips": [_timed_clip("vo", "w1", 0.0, 5.0, 0.0)]},
        {"track_id": "music", "kind": "music", "clips": [_timed_clip("mu", "m1", 0.0, 5.0, 0.0)]},
    ])
    assert "ratio=9" in _graph_of(compose.build_render_plan(
        amount_project, get_preset("shorts"), assets, engine_config.encoder()))


def _no_logo_plan(argv):
    """Assert *argv* has no corner-logo input or logo overlay fragment."""
    inputs = [argv[i + 1] for i, item in enumerate(argv) if item == "-i"]
    assert not any("logo" in item.lower() or "pcflipper" in item.lower() or "placeholder" in item.lower() for item in inputs)
    assert "overlay=x=" not in _graph_of(argv)
    return argv

def _fixture_kit(tmp_path):
    """Repo-local temporary brand-kit directory for logo-resolution tests."""
    return tmp_path / "brand-kit"


def _fixture_manifest(tmp_path):
    return {"kit_path": str(_fixture_kit(tmp_path)),
            "logos": {"primary": "logos/pcflipper-shield-primary.png",
                      "watermark": "logos/pcflipper-shield-watermark-256w.png"}}


def test_default_manual_9x16_reel_has_no_corner_logo_but_keeps_outro(tmp_path, isolated_config):
    """Default manual 9:16 reel: no corner-logo input, branded outro clip stays."""
    assets = make_assets(tmp_path)
    outro = _timed_clip("outro-1", "a1", 0.0, 1.0, 5.0)
    outro["kind"] = "outro"
    project = make_project([make_clip(), outro])
    argv = compose.build_render_plan(project, get_preset("reels"), assets, engine_config.encoder())
    _no_logo_plan(argv)
    # The outro is a real clip input in the video plan.
    assert argv.count("-i") == 4  # 2 clips + 2 silent anullsrc legs
    assert "concat=n=2" in _graph_of(argv)
    assert not any("pcflipper-shield" in item or "placeholder-logo" in item for item in argv)


def test_default_template_9x16_reel_has_no_corner_logo_but_keeps_outro(tmp_path, isolated_config):
    """Default template 9:16 reel (template metadata, no explicit logo enable)."""
    assets = make_assets(tmp_path)
    outro = _timed_clip("outro-1", "a1", 0.0, 1.0, 5.0)
    outro["kind"] = "outro"
    project = make_project([make_clip(), outro])
    project["template"] = "reels-9x16"
    project["render_settings"] = {"fit": "crop", "text": [{"kind": "lower_third", "name": "x", "title": "y"}]}
    argv = compose.build_render_plan(project, get_preset("reels"), assets, engine_config.encoder())
    _no_logo_plan(argv)
    assert "concat=n=2" in _graph_of(argv)


def test_explicit_logo_enable_resolves_fixture_primary(tmp_path, isolated_config):
    """Explicit enable uses the repo-local fixture manifest, never a stored old shield."""
    assets = make_assets(tmp_path)
    stale = str(tmp_path / "old-shield.png")
    project = make_project([make_clip()], {"logo": {"enabled": True, "position": "top-left",
                                                    "opacity": 1.0, "safe_zone": True, "path": stale}})
    project["_manifest"] = _fixture_manifest(tmp_path)
    argv = compose.build_render_plan(project, get_preset("shorts"), assets, engine_config.encoder())
    assert str(_fixture_kit(tmp_path) / "logos" / "pcflipper-shield-primary.png") in argv
    assert stale not in argv
    assert "overlay=x=28:y=240" in _graph_of(argv)


def test_enabled_logo_geometry_safe_zone_and_text_clearance():
    """Enabled logo stays in safe zones and clears hook-headline rectangles."""
    rects = _overlay.text_rectangles_from_items(
        [{"kind": "hook_headline", "text": "Hook"}], 1080, 1920)
    assert rects == [{"x": 28, "y": 240, "width": 1024, "height": 230}]
    geometry = overlay_geometry(1080, 1920, "top-right", text_rects=rects)
    logo = _overlay.logo_rectangle(geometry)
    assert logo["x"] >= 28 and logo["y"] >= 240
    assert logo["x"] + logo["width"] <= 1080 - 28
    assert logo["y"] + logo["height"] <= 1920 - 28
    assert not _overlay._rectangles_intersect(logo, rects[0])
    # A hook headline occupying the whole top band pushes the logo down.
    assert geometry["y"] > 240
    # Explicit rectangles are honoured too.
    blocked = overlay_geometry(1080, 1920, "top-right",
                               text_rects=[{"x": 752, "y": 240, "width": 300, "height": 300}])
    assert blocked != {"width": 300, "x": 752, "y": 240}


def test_enabled_logo_in_render_plan_clears_hook_headline(tmp_path, isolated_config):
    """Dry-run hook headline: the plan's logo overlay avoids the headline."""
    assets = make_assets(tmp_path)
    project = make_project([make_clip()], {"logo": {"enabled": True, "position": "top-right",
                                                    "opacity": 1.0, "safe_zone": True}})
    project["hook"] = "Stop scrolling"
    project["_manifest"] = _fixture_manifest(tmp_path)
    argv = compose.build_render_plan(project, get_preset("shorts"), assets, engine_config.encoder())
    assert str(_fixture_kit(tmp_path) / "logos" / "pcflipper-shield-primary.png") in argv
    graph = _graph_of(argv)
    assert "overlay=x=752:y=240" not in graph
    assert "overlay=x=" in graph


def test_render_plan_logo_dict_resolves_path_and_geometry(tmp_path, isolated_config):
    assets = make_assets(tmp_path)
    logo = tmp_path / "logo.png"
    project = make_project([make_clip()], {"logo": {"position": "bottom-left", "opacity": 0.5,
                                                    "safe_zone": True, "path": str(logo)}})
    argv = compose.build_render_plan(project, get_preset("shorts"), assets, engine_config.encoder())
    assert str(logo) in argv
    assert "overlay=x=28:y=1592" in _graph_of(argv)
    assert "colorchannelmixer=aa=0.5" in _graph_of(argv)
    _assert_every_i_preceded_by_whitelist(argv)
    manifest_project = make_project([make_clip()], {"logo": {"enabled": True, "position": "top-left",
                                                             "opacity": 1.0, "safe_zone": True}})
    manifest_project["_manifest"] = {"kit_path": str(tmp_path), "logos": {"primary": "brand/logo.png"}}
    argv2 = compose.build_render_plan(manifest_project, get_preset("shorts"), assets, engine_config.encoder())
    assert str(tmp_path / "brand" / "logo.png") in argv2
    assert "overlay=x=28:y=240" in _graph_of(argv2)
    assert not any(isinstance(item, str) and item.startswith("{'position'") for item in argv2)
    bare = make_project([make_clip()], {"logo": {"enabled": True, "position": "top-right", "opacity": 0.5, "safe_zone": True}})
    bare["_manifest"] = None
    argv3 = compose.build_render_plan(bare, get_preset("shorts"), assets, engine_config.encoder())
    assert "overlay=x=" not in _graph_of(argv3)
    assert not any("'position'" in item for item in argv3)
    flush = make_project([make_clip()], {"logo": {"position": "top-left", "opacity": 1.0,
                                                  "safe_zone": False, "path": str(logo)}})
    assert "overlay=x=0:y=0" in _graph_of(compose.build_render_plan(
        flush, get_preset("shorts"), assets, engine_config.encoder()))


def test_render_plan_pad_centred_and_audio_48000(tmp_path, isolated_config):
    assets = make_assets(tmp_path)
    argv = compose.build_render_plan(make_project([make_clip()], {"fit": "pad"}),
                                     get_preset("shorts"), assets, engine_config.encoder())
    graph = _graph_of(argv)
    assert "pad=1080:1920:(ow-iw)/2:(oh-ih)/2" in graph
    assert "force_original_aspect_ratio=decrease" in graph
    assert "aresample=48000" in graph
    assert argv[argv.index("-ar") + 1] == "48000"


def test_render_plan_audio_only_renders_with_ffmpeg(tmp_path, isolated_config):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    import hashlib, subprocess
    def lavfi(name, command):
        path = tmp_path / name
        result = subprocess.run(command + [str(path)], capture_output=True, timeout=120)
        assert result.returncode == 0, result.stderr[-400:]
        return path
    video = lavfi("video.mp4", ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=320x240:d=2:r=30",
                                "-f", "lavfi", "-i", "sine=frequency=440:duration=2:sample_rate=48000",
                                "-shortest", "-c:v", "libx264", "-c:a", "aac"])
    voice = lavfi("voice.wav", ["ffmpeg", "-y", "-f", "lavfi",
                                "-i", "sine=frequency=660:duration=2:sample_rate=48000", "-c:a", "pcm_s16le"])
    music = lavfi("music.wav", ["ffmpeg", "-y", "-f", "lavfi",
                                "-i", "sine=frequency=220:duration=2:sample_rate=48000", "-c:a", "pcm_s16le"])
    logo = lavfi("logo.png", ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=white:s=100x100:d=0.1",
                              "-frames:v", "1"])
    def entry(path):
        return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "probe": {"duration": 2.0, "width": 320 if path.suffix == ".mp4" else None,
                          "height": 240 if path.suffix == ".mp4" else None,
                          "audio_codec": "aac", "audio_channels": 2}}
    assets = {"v1": entry(video), "w1": entry(voice), "m1": entry(music)}
    project = make_project([_timed_clip("v", "v1", 0.0, 2.0, 0.0)],
                           {"logo": {"position": "top-right", "opacity": 1.0, "safe_zone": True,
                                     "path": str(logo)}})
    project["tracks"].append({"track_id": "voice", "kind": "voice",
                              "clips": [_timed_clip("vo", "w1", 0.0, 2.0, 0.0)]})
    project["tracks"].append({"track_id": "music", "kind": "music",
                              "clips": [_timed_clip("mu", "m1", 0.0, 2.0, 0.0)]})
    argv = compose.build_render_plan(project, get_preset("shorts"), assets, engine_config.encoder())
    output = tmp_path / "out.mp4"
    argv[-1] = str(output)
    result = subprocess.run(argv, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stderr[-800:]
    probe = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(output)],
                           capture_output=True, text=True, timeout=60)
    assert "Video:" in probe.stderr and "Audio:" in probe.stderr

def test_ass_caption_path_is_single_quoted_with_logo(tmp_path, isolated_config):
    """CutDesk P1 FAT regression: a Windows drive caption path is burned as
    ass='<escaped>' (quoted) even when a logo overlay rides along. Unquoted,
    FFmpeg's filtergraph parser ate one escaping level and split the path at
    the drive colon (Unable to parse "original_size")."""
    assets = make_assets(tmp_path)
    project = make_project([make_clip()], {
        "ass_path": r"E:\Media\work\captions\x.ass",
        "logo_path": str(tmp_path / "logo.png"),
    })
    argv = compose.build_render_plan(
        project, get_preset("shorts"), assets, engine_config.encoder()
    )
    graph = argv[argv.index("-filter_complex") + 1]
    assert r"ass='E\:\\Media\\work\\captions\\x.ass'" in graph
    assert r"ass=E\:" not in graph  # never the unquoted form
    assert "overlay" in graph  # the logo overlay is still in the same graph


def test_quote_filter_path_forms():
    """quote_filter_path wraps the one-level escaped path in single quotes and
    closes/reopens the quoting around an embedded quote."""
    quote = _overlay.quote_filter_path
    assert quote(r"D:\a\x.ass") == r"'D\:\\a\\x.ass'"
    assert quote(r"\\SRV\share\l.png") == r"'\\\\SRV\\share\\l.png'"
    assert quote(r"C:\it's.ass") == "'C\\:\\\\it\\'\\''s.ass'"
    assert compose.quote_filter_path(r"C:\it's.ass") == quote(r"C:\it's.ass")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_quoted_paths_parse_in_real_ffmpeg(tmp_path):
    """Real ffmpeg accepts the quoted ass= and movie= paths, including a
    directory with spaces, a comma, a semicolon and single quotes."""
    import subprocess
    awkward = tmp_path / "it's a dir, x;y"
    awkward.mkdir()
    ass = awkward / "c'aps.ass"
    ass.write_text(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 64\nPlayResY: 64\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize\nStyle: Default,Arial,20\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Text\n"
        "Dialogue: 0,0:00:00.00,0:00:01.00,Default,hi\n",
        encoding="utf-8",
    )
    logo = awkward / "lo'go.png"
    shutil.copy(Path(__file__).parent / "fixtures" / "placeholder-logo.png", logo)
    graph = (
        _overlay.build_overlay_filter(64, 64, str(logo))
        + f"[lv];[lv]ass={_overlay.quote_filter_path(str(ass))}"
    )
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=0.1",
         "-filter_complex", graph, "-f", "null", "-"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
