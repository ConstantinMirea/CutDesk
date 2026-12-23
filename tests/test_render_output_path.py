"""A2001: a finished render job read back through get_job carries output_path.

The test drives the real product code only: it loads the genuine
``engine.config`` / ``engine.render`` / ``jobqueue.jobs`` modules (restoring
``sys.modules`` afterwards, as tests/test_render.py does), builds two short
input clips with the real ffmpeg binary and lavfi sources inside pytest's
``tmp_path``, submits a real render through ``render_module.render`` and
asserts on the record returned by the real ``get_job``.
"""

import hashlib
import importlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _real_module(name):
    """Import the genuine module even when a previous test file left a
    MagicMock in sys.modules under that name. The sys.modules entry is
    restored afterwards so later test files still see what was installed
    before this import."""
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


def _is_real(module) -> bool:
    """True when the module is the genuine one, not a MagicMock stand-in."""
    import unittest.mock
    return not isinstance(module, unittest.mock.MagicMock)


def _load_from_file(name):
    """Load a real module from its source file, bypassing sys.modules."""
    import importlib.util
    import types
    path = ROOT / (name.replace(".", "/") + ".py")
    if not path.is_file():
        init = ROOT / name.replace(".", "/") / "__init__.py"
        if not init.is_file():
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


def _load_real_fresh(name):
    """Import a real module, leaving it installed in sys.modules.

    Loading engine.config first and then engine.render against it makes
    ``from engine import config`` inside engine.render bind this exact
    instance, so the fixtures below drive the config render actually reads.
    """
    sys.modules.pop(name, None)
    try:
        module = importlib.import_module(name)
    except Exception:
        module = None
    if module is None or not _is_real(module):
        module = _load_from_file(name)
    sys.modules[name] = module
    return module


_PRE_IMPORT_MODULES = dict(sys.modules)
for _stale in [key for key in list(sys.modules) if key == "engine" or key.startswith("engine.")]:
    sys.modules.pop(_stale, None)
engine_config = _load_real_fresh("engine.config")
render_module = _load_real_fresh("engine.render")
if getattr(render_module, "config", None) is not engine_config:
    sys.modules["engine.config"] = engine_config
    sys.modules.pop("engine.render", None)
    render_module = _load_real_fresh("engine.render")
engine_config = render_module.config
_real_jobs = _real_module("jobqueue.jobs")
_presets_platforms = _real_module("presets.platforms")
get_preset = _presets_platforms.get_preset
sys.modules.clear()
sys.modules.update(_PRE_IMPORT_MODULES)


@pytest.fixture(autouse=True)
def _tmp_render_config(monkeypatch, tmp_path):
    """Point engine.config at a tmp config with work dir under tmp_path."""
    real_config_path = engine_config.CONFIG_PATH
    real_local_config_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    # Bind every config consumer render uses to this one instance at test
    # setup time (import-time binding does not survive sys.modules churn by
    # other test files): render, compose and gpu_lock must all read the tmp
    # config this fixture writes and reloads.
    for _owner, _attr in (
        (render_module, "config"),
        (getattr(render_module, "compose", None), "engine_config"),
        (getattr(render_module, "gpu_lock", None), "config"),
    ):
        if _owner is not None and hasattr(_owner, _attr):
            monkeypatch.setattr(_owner, _attr, engine_config)
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    (tmp_path / "config.toml").write_text(
        f"[paths]\nwork_dir = '{tmp_path}'\n",
        encoding="utf-8",
    )
    engine_config.reload()
    yield
    engine_config.CONFIG_PATH = real_config_path
    engine_config.LOCAL_CONFIG_PATH = real_local_config_path
    engine_config.reload()


def _make_clip(tmp_path, filename):
    """Create a 1s 320x240 clip (video + sine audio) with real ffmpeg/lavfi."""
    path = tmp_path / filename
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=1",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-pix_fmt", "yuv420p",
            "-shortest",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return path


def _asset_entry(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest, {
        "path": str(path),
        "sha256": digest,
        "probe": {
            "duration": 1.0,
            "width": 320,
            "height": 240,
            "audio_codec": "aac",
            "audio_channels": 2,
        },
    }


def _wait_for_terminal(job_id):
    deadline = time.monotonic() + 60
    job = None
    while time.monotonic() < deadline:
        job = render_module.jobs.get_job(job_id)
        if job and job.status in {"done", "failed", "cancelled"}:
            return job
        time.sleep(0.05)
    raise AssertionError("render did not finish")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="real ffmpeg binary required")
def test_finished_render_records_absolute_output_path(tmp_path):
    first = _make_clip(tmp_path, "a.mp4")
    second = _make_clip(tmp_path, "b.mp4")
    first_digest, first_asset = _asset_entry(first)
    second_digest, second_asset = _asset_entry(second)

    def _clip(clip_id, digest, tl_in, tl_out):
        return {
            "clip_id": clip_id,
            "asset_ref": digest,
            "src_in": 0.0,
            "src_out": 1.0,
            "tl_in": tl_in,
            "tl_out": tl_out,
        }

    project = {
        "name": "where-is-my-video",
        "duration_seconds": 2,
        "work_dir": str(tmp_path),
        "tracks": [{
            "track_id": "v0",
            "kind": "video",
            "clips": [
                _clip("clip1", first_digest, 0.0, 1.0),
                _clip("clip2", second_digest, 1.0, 2.0),
            ],
        }],
        "assets": {first_digest: first_asset, second_digest: second_asset},
    }
    preset = get_preset("preview")

    job_id = render_module.render(project, preset)
    assert isinstance(job_id, str) and job_id
    job = _wait_for_terminal(job_id)
    assert job.status == "done", job.logs

    record = job.output
    assert "output_path" in record
    assert isinstance(record["output_path"], str)
    output = Path(record["output_path"])
    assert output.is_absolute()
    assert output.is_file()
    assert output.suffix == "." + preset.container
    assert output.parent == (tmp_path / "renders").resolve()
    # Pre-existing keys keep their previous types.
    assert "sha256" in record and isinstance(record["sha256"], str)
    assert "duration_seconds" in record and isinstance(record["duration_seconds"], float)
