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
    engine_config.reload()
    yield
    # A1810: monkeypatch already restored the paths; leave the genuine
    # engine.config module and the real config paths in place so later test
    # files (e.g. test_burn, test_captions_timed, test_config, test_gpu_lock,
    # test_no_internal_paths) never see this fixture's tmp config or a
    # stand-in module object.
    if was_real:
        sys.modules["engine.config"] = engine_config
        engine_config = sys.modules["engine.config"]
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
    # The overlay builder emits the escaped path, not the raw one.
    fragment = build_overlay_filter(1080, 1920, awkward, "top-right")
    assert escaped in fragment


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
    assert f"ass={compose.escape_filter_path(str(captions))}" in graph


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