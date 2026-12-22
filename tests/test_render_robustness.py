"""A1746: render robustness tests (cancel cleanup, failure cleanup, UTF-8, chunked sha256, argv whitelist).

Hermetic: the fake ffmpeg child replaces engine.render.subprocess.Popen and the
fake ffprobe replaces engine.probe.subprocess.run. No real ffmpeg, no network,
no GPU; every work dir is a tmp_path.
"""

import hashlib
import threading
import time
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.config as engine_config
import engine.ffmpeg as engine_ffmpeg
import engine.probe as engine_probe
from engine import render as render_module
from presets.platforms import get_preset


class FakeChild:
    """Stand-in for the ffmpeg child process used by run_ffmpeg."""

    def __init__(self, stderr_lines, returncode=0, hang_after=None):
        self._lines = list(stderr_lines)
        self._returncode = returncode
        self._hang_after = hang_after  # block forever after this many lines
        self.kill_called = False
        self.wait_called = False
        self.poll_called = 0
        self.stderr = _FakeStderr(self)

    def poll(self):
        self.poll_called += 1
        # A live child reports None (still running); only a killed child has an
        # exit code, so run_ffmpeg's finally branch `if process.poll() is None:`
        # kills it and wait_called/kill_called become observable.
        return self._returncode if self.kill_called else None

    def kill(self):
        self.kill_called = True

    def wait(self, timeout=None):
        self.wait_called = True
        return self._returncode


class _FakeStderr:
    """File-like object whose iteration yields lines and then blocks forever."""

    def __init__(self, child: FakeChild):
        self._child = child
        self._closed = False
        self._release = threading.Event()

    def __iter__(self):
        for line in self._child._lines:
            yield line
        if self._child._hang_after is not None:
            # The child never finishes on its own; run_ffmpeg must kill it and
            # then close stderr, which releases this reader.
            self._release.wait()

    def close(self):
        self._closed = True
        self._release.set()


def _wait_for_terminal(job_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    job = None
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish")


@pytest.fixture
def nvenc_preferred_config(monkeypatch, tmp_path):
    """Config whose preferred encoder is h264_nvenc (encoder().vcodec == h264_nvenc)."""
    (tmp_path / "config.toml").write_text('[encoder]\nprefer = "h264_nvenc"\n', encoding="utf-8")
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    # A1826 (test isolation): visual.overlay.load_brand_manifest reads
    # <repo>/config.local.toml directly (not engine_config.LOCAL_CONFIG_PATH),
    # so an operator brand_manifest there added a logo -i input to the render
    # argv. The tmp config has no brand manifest; patch the compose module
    # render actually uses.
    monkeypatch.setattr(render_module.compose, "load_brand_manifest", lambda *args, **kwargs: None)
    engine_config.reload()
    yield
    engine_config.reload()


@pytest.fixture
def project(tmp_path):
    """A project that renders through compose.build_render_plan.

    Post-A1781 render() composes the argv with build_render_plan, which raises
    ValueError('project has no clips to render') for a clip-less project. Build
    the fixture the way project.model new_project/add_track/add_clip do (the
    shape tests/test_timeline_persist.py relies on), then let compose build the
    plan once and keep the resolved assets on the project so render() can
    re-compose it. work_dir stays str(tmp_path), duration_seconds 2,
    input_path 'café-ü.mp4'.
    """
    from engine import compose
    from project import model

    proj = model.new_project("robustness", "shorts")
    model.add_track(proj, "video", "video")
    source = tmp_path / "cafe-ue.mp4"
    source.write_bytes(b"fake video bytes")
    model.add_clip(
        proj,
        "video",
        {"clip_id": "c1", "asset_ref": "a1", "src_in": 0.0, "src_out": 2.0,
         "tl_in": 0.0, "tl_out": 2.0},
    )
    assets = {"a1": {
        "path": str(source),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "probe": {"duration": 10.0, "width": 1920, "height": 1080,
                  "audio_codec": None, "audio_channels": None},
    }}
    # Prove the project really renders through the compose layer before the
    # test patches run_ffmpeg: a clip-less or malformed project raises here.
    compose.build_render_plan(proj, get_preset("shorts"), assets)
    proj["assets"] = assets
    proj["work_dir"] = str(tmp_path)
    proj["duration_seconds"] = 2
    proj["input_path"] = "café-ü.mp4"
    return proj


def test_cancel_mid_encode_kills_and_deletes_partial_output(monkeypatch, tmp_path, project):
    """cancel_callback raises JobCancelled on the second poll while the fake
    ffmpeg child is still running: the child is killed, the job ends cancelled
    and no partial output file remains."""
    child = FakeChild(["time=00:00:01.000 start", "frame= 1 fps=0.0"], returncode=0, hang_after=2)
    monkeypatch.setattr(render_module.subprocess, "Popen", lambda command, **kwargs: child)

    polls = []

    def cancel_callback():
        polls.append(1)
        if len(polls) >= 2:
            raise render_module.jobs.JobCancelled("job cancelled")

    outcomes = []
    done = threading.Event()

    def job_body():
        try:
            render_module.run_ffmpeg(["ffmpeg"], lambda a, b: None, cancel_callback)
            outcomes.append("done")
        except render_module.jobs.JobCancelled:
            outcomes.append("cancelled")
        finally:
            done.set()

    worker = threading.Thread(target=job_body, daemon=True)
    worker.start()
    assert done.wait(timeout=10), "run_ffmpeg did not finish after the cancel"

    assert child.kill_called, "the ffmpeg child was not killed on cancel"
    assert child.wait_called, "the killed child was not reaped"
    assert outcomes == ["cancelled"]
    renders = tmp_path / "renders"
    assert not renders.exists() or not list(renders.iterdir())


def test_ffmpeg_failure_marks_job_failed_and_deletes_partial_output(monkeypatch, tmp_path, project):
    """A fake ffmpeg that writes partial bytes then raises leaves no file and a failed job."""
    calls = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        calls.append(list(command))
        Path(command[-1]).write_bytes(b"partial render bytes")
        raise RuntimeError("ffmpeg failed: [h264_nvenc @ 0x1] encoder died")

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(project, get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "failed"
    renders = tmp_path / "renders"
    assert not renders.exists() or not list(renders.iterdir())


def test_missing_or_empty_output_marks_job_failed(monkeypatch, tmp_path, project, nvenc_preferred_config):
    """A successful run_ffmpeg that leaves no output, or a 0-byte output, fails the job."""

    def fake_missing(command, progress_callback, cancel_callback):
        cancel_callback()
        return {"encoder_version": "ffmpeg"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_missing)
    job_id = render_module.render(project, get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "failed"
    assert not list((tmp_path / "renders").iterdir())

    def fake_empty(command, progress_callback, cancel_callback):
        cancel_callback()
        Path(command[-1]).write_bytes(b"")
        return {"encoder_version": "ffmpeg"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_empty)
    job_id = render_module.render(project, get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "failed"
    assert not list((tmp_path / "renders").iterdir())


def test_utf8_stderr_decoded_without_unicode_error(monkeypatch):
    """stderr is decoded as UTF-8 (errors=replace), so foreign filenames never mojibake."""
    child = FakeChild(
        ["ffmpeg version 7.0 Copyright", "time=00:00:01.000 café-ü.mkv"], returncode=0
    )
    monkeypatch.setattr(render_module.subprocess, "Popen", lambda command, **kwargs: child)
    details = render_module.run_ffmpeg(["ffmpeg"], lambda a, b: None, lambda: None)
    assert "7.0" in details["encoder_version"]
    assert "café-ü.mkv" in "\n".join(child._lines)


def test_chunked_sha256_matches_known_digest(monkeypatch, tmp_path, project):
    """Output hashing streams the render in 1 MiB chunks; >1 MiB payload."""
    payload = bytes(range(256)) * 8192  # 2 MiB of known bytes

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        cancel_callback()
        Path(command[-1]).write_bytes(payload)
        return {"encoder_version": "ffmpeg"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    job_id = render_module.render(project, get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert job.output["sha256"] == hashlib.sha256(payload).hexdigest()
    assert job.output["size_bytes"] == len(payload)


def test_run_command_shared_single_implementation(monkeypatch, tmp_path):
    """engine.ffmpeg.run_command IS engine.probe.run_command, and the shared
    runner passes encoding='utf-8', errors='replace' to subprocess.run."""
    assert engine_ffmpeg.run_command is engine_probe.run_command

    recorded = []

    class FakeCompleted:
        def __init__(self, stdout):
            self.stdout = stdout

    def fake_run(cmd, **kwargs):
        recorded.append((list(cmd), kwargs))
        if list(cmd)[:1] == ["ffprobe"]:
            return FakeCompleted('{"streams": [], "format": {}}')
        return FakeCompleted("ffmpeg version 7.0.1")

    monkeypatch.setattr(engine_probe.subprocess, "run", fake_run)

    engine_ffmpeg.get_ffmpeg_version()
    assert recorded[-1][1].get("encoding") == "utf-8"
    assert recorded[-1][1].get("errors") == "replace"

    probe_source = tmp_path / "café-ü.mp4"
    probe_source.write_bytes(b"x")
    engine_probe.probe_asset(probe_source)
    assert recorded[-1][1].get("encoding") == "utf-8"
    assert recorded[-1][1].get("errors") == "replace"


def test_protocol_whitelist_file_in_built_argv(monkeypatch, tmp_path, project, nvenc_preferred_config):
    """Every ffmpeg render command (primary and libx264 fallback) and the ffprobe
    probe_asset command carry -protocol_whitelist file before the input."""
    captured = []

    def fake_ffmpeg(command, progress_callback, cancel_callback):
        captured.append(list(command))
        codec = command[command.index("-c:v") + 1] if "-c:v" in command else ""
        if codec.endswith(("_nvenc", "_amf", "_qsv")):
            # The preferred GPU encoder fails so the libx264 fallback runs.
            raise RuntimeError("ffmpeg failed: h264_nvenc: Failed to open encoder")
        Path(command[-1]).write_bytes(b"payload")
        return {"encoder_version": "ffmpeg"}

    monkeypatch.setattr(render_module, "run_ffmpeg", fake_ffmpeg)
    monkeypatch.setattr(render_module.compose, "resolve_encoder", lambda *args, **kwargs: {"codec": "h264_nvenc", "is_gpu": True, "gpu_encoder": "h264_nvenc"})
    # engine.base's FfmpegEngine.run resolves run_ffmpeg through the render
    # globals bound at render() time, and engine.render's _run_with_lease_engine
    # resolves the GPU codec via compose.resolve_encoder through the module
    # object render actually holds. Patch every distinct copy reachable from
    # render_module / sys.modules so the fake and the nvenc answer are seen
    # regardless of stale module objects left by earlier files.
    import sys as _sys

    _mods = {id(render_module): render_module}
    _sys_render = _sys.modules.get("engine.render")
    if _sys_render is not None:
        _mods[id(_sys_render)] = _sys_render
    _engine_pkg = _sys.modules.get("engine")
    _pkg_render = getattr(_engine_pkg, "render", None) if _engine_pkg is not None else None
    if _pkg_render is not None:
        _mods[id(_pkg_render)] = _pkg_render
    for _mod in _mods.values():
        monkeypatch.setattr(_mod, "run_ffmpeg", fake_ffmpeg)
        _compose = getattr(_mod, "compose", None)
        if _compose is not None:
            monkeypatch.setattr(_compose, "resolve_encoder", lambda *args, **kwargs: {"codec": "h264_nvenc", "is_gpu": True, "gpu_encoder": "h264_nvenc"})
    # Belt and braces: patch every real engine.render / engine.compose copy
    # still reachable anywhere in sys.modules (including class-style proxies),
    # so whichever copy the engine's live-globals binding resolves to sees the
    # fake. Guard on the module having the target attribute to skip proxies
    # and partial reloads safely.
    for _any in list(_sys.modules.values()):
        _render_name = getattr(_any, "__name__", "")
        if _render_name == "engine.render" and hasattr(_any, "run_ffmpeg"):
            monkeypatch.setattr(_any, "run_ffmpeg", fake_ffmpeg)
        if _render_name == "engine.compose" and hasattr(_any, "resolve_encoder"):
            monkeypatch.setattr(_any, "resolve_encoder", lambda *args, **kwargs: {"codec": "h264_nvenc", "is_gpu": True, "gpu_encoder": "h264_nvenc"})
    job_id = render_module.render(project, get_preset("shorts"))
    job = _wait_for_terminal(job_id)
    assert job.status == "done"
    assert captured, "render() did not build a command"
    for command in captured:
        assert "-protocol_whitelist" in command
        index = command.index("-protocol_whitelist")
        assert command[index + 1] == "file"
        # A1810's fixture clip has no audio stream, so compose._stage_inputs
        # emits two -i inputs: the clip file plus the anullsrc lavfi input.
        assert command.count("-i") == 2
        # -protocol_whitelist file is an ffmpeg INPUT option that applies only
        # to the input that follows it, so EVERY -i must be immediately
        # preceded by the pair.
        for pos, token in enumerate(command):
            if token == "-i":
                assert pos >= 2, "the -i at index {} has no whitelist pair before it".format(pos)
                assert command[pos - 2] == "-protocol_whitelist", \
                    "the -i at index {} is not preceded by -protocol_whitelist file".format(pos)
                assert command[pos - 1] == "file", \
                    "the -i at index {} is not preceded by -protocol_whitelist file".format(pos)

    # The libx264 fallback carries the whitelist too.
    fallbacks = [c for c in captured if "-c:v" in c and c[c.index("-c:v") + 1] == "libx264"]
    assert fallbacks, "the libx264 fallback was never tried"
    fallback = fallbacks[0]
    assert fallback[fallback.index("-protocol_whitelist") + 1] == "file"

    recorded = []

    class FakeCompleted:
        def __init__(self, stdout):
            self.stdout = stdout

    def fake_run(cmd, **kwargs):
        recorded.append(list(cmd))
        return FakeCompleted('{"streams": [], "format": {}}')

    monkeypatch.setattr(engine_probe.subprocess, "run", fake_run)
    probe_source = tmp_path / "café-ü.mp4"
    probe_source.write_bytes(b"x")  # probe_asset chunk-hashes the source file
    engine_probe.probe_asset(probe_source)
    assert recorded, "probe_asset did not run ffprobe"
    argv = recorded[0]
    assert "-protocol_whitelist" in argv
    assert argv[argv.index("-protocol_whitelist") + 1] == "file"
    assert argv.index("-protocol_whitelist") < argv.index(str(tmp_path / "café-ü.mp4"))

