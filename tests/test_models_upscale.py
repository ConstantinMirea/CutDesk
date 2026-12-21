"""A1769: upscale job, GPU lease and future stub model slots."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

import engine.models as models
from engine.models import ModelConfigError, get_model, run_upscale


@pytest.fixture(autouse=True)
def _clear_model_cache():
    models._CACHE.clear()
    yield
    models._CACHE.clear()


def _install_fake_plugin(monkeypatch, events):
    class Recorder:
        def upscale(self, src, dst):
            events.append(f"upscale:{Path(src).name}")
            Path(dst).write_bytes(b"upscaled")

    def make(name, device):
        return Recorder()

    module = types.ModuleType("fake_upscaler")
    module.make = make
    monkeypatch.setitem(sys.modules, "fake_upscaler", module)
    return module


def _patch_backend(monkeypatch, events, calls):
    class FakeBackend:
        def acquire(self, timeout=None, cancel_check=None, log=None):
            events.append("acquire")

        def release(self):
            events.append("release")

        def is_unavailable(self):
            return False

    def fake_default_backend(job_id="", launch_host=""):
        calls.append({"job_id": job_id, "launch_host": launch_host})
        return FakeBackend()

    monkeypatch.setattr(models.gpu_lock, "default_backend", fake_default_backend)
    return fake_default_backend


def _upscale_settings(needs_gpu=True, lock="worker", plugin="fake_upscaler:make", name="realesrgan-x4plus"):
    return {
        "upscale": {
            "backend": "torch",
            "name": name,
            "device": "cuda",
            "needs_gpu": needs_gpu,
            "lock": lock,
            "plugin": plugin,
        }
    }


def test_upscale_runs_under_gpu_lease(tmp_path, monkeypatch):
    events, calls = [], []
    _install_fake_plugin(monkeypatch, events)
    _patch_backend(monkeypatch, events, calls)
    clip = tmp_path / "clip.mp4"
    still = tmp_path / "still.png"
    clip.write_bytes(b"clip")
    still.write_bytes(b"still")

    outputs = run_upscale([clip, still], tmp_path / "out", settings=_upscale_settings())

    assert len(outputs) == 2
    assert all(isinstance(path, Path) for path in outputs)
    assert all(path.is_file() for path in outputs)
    assert [path.parent for path in outputs] == [tmp_path / "out", tmp_path / "out"]
    assert events == ["acquire", "upscale:clip.mp4", "upscale:still.png", "release"]
    assert calls == [{"job_id": "upscale", "launch_host": "worker"}]


def test_upscale_role_unconfigured_names_config_key():
    with pytest.raises(ModelConfigError) as exc_info:
        get_model("upscale", settings={})
    assert "[models.upscale]" in str(exc_info.value)
    assert "not configured" in str(exc_info.value)


def test_future_slots_video_gen_and_inpaint_are_stub():
    for role in ("video_gen", "inpaint"):
        with pytest.raises(ModelConfigError) as exc_info:
            get_model(
                role,
                settings={
                    role: {
                        "backend": "torch",
                        "name": "x",
                        "device": "cuda",
                        "needs_gpu": True,
                        "lock": "worker",
                    }
                },
            )
        assert f"[models.{role}]" in str(exc_info.value)
        assert "not configured" in str(exc_info.value)


def test_upscale_without_gpu_needs_no_lease(tmp_path, monkeypatch):
    events, calls = [], []
    _install_fake_plugin(monkeypatch, events)
    _patch_backend(monkeypatch, events, calls)
    still = tmp_path / "still.png"
    still.write_bytes(b"still")

    outputs = run_upscale([still], tmp_path / "out", settings=_upscale_settings(needs_gpu=False))

    assert len(outputs) == 1 and outputs[0].is_file()
    assert calls == []
    assert events == ["upscale:still.png"]


def test_upscale_missing_plugin_names_role_and_plugin(monkeypatch):
    events, calls = [], []
    _patch_backend(monkeypatch, events, calls)
    monkeypatch.delitem(sys.modules, "no_such_upscaler", raising=False)

    with pytest.raises(ModelConfigError) as exc_info:
        get_model("upscale", settings=_upscale_settings(plugin="no_such_upscaler:make"))

    message = str(exc_info.value)
    assert "[models.upscale]" in message
    assert "no_such_upscaler:make" in message
    assert "pip install" in message
    assert calls == []


def test_missing_input_fails_before_lease(tmp_path, monkeypatch):
    events, calls = [], []
    _install_fake_plugin(monkeypatch, events)
    _patch_backend(monkeypatch, events, calls)

    with pytest.raises(FileNotFoundError) as exc_info:
        run_upscale([tmp_path / "missing.mp4"], tmp_path / "out", settings=_upscale_settings())

    assert "missing.mp4" in str(exc_info.value)
    assert calls == []


def test_upscale_writes_one_output_per_input_in_order(tmp_path, monkeypatch):
    events, calls = [], []
    _install_fake_plugin(monkeypatch, events)
    _patch_backend(monkeypatch, events, calls)
    first = tmp_path / "a.png"
    second = tmp_path / "b.png"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    outputs = run_upscale([first, second], tmp_path / "out", settings=_upscale_settings())

    assert [path.name for path in outputs] == ["a_upscaled.png", "b_upscaled.png"]
    assert all(path.is_file() for path in outputs)
