import importlib
import sys
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

models = importlib.import_module("engine.models")
whisper_mod = importlib.import_module("captions.whisper")


@pytest.fixture(autouse=True)
def _clear_cache():
    models._CACHE.clear()
    yield
    models._CACHE.clear()


class FakeWhisperModel:
    instances = []

    def __init__(self, model_name, device=None, compute_type=None, **kwargs):
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        FakeWhisperModel.instances.append(self)

    def transcribe(self, audio_path, word_timestamps=True):
        first = types.SimpleNamespace(words=[types.SimpleNamespace(word="hello", start=1.2, end=1.5)])
        second = types.SimpleNamespace(words=[types.SimpleNamespace(word="world", start=0.1, end=0.8)])
        return iter((first, second)), object()


def _install_faster_whisper(monkeypatch):
    FakeWhisperModel.instances = []
    module = types.ModuleType("faster_whisper")
    module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return module


def test_swap_config_name_swaps_loaded_model(monkeypatch):
    _install_faster_whisper(monkeypatch)
    first = models.get_model("whisper", settings={"backend": "faster-whisper", "name": "tiny", "device": "cpu", "needs_gpu": False, "lock": "worker"})
    second = models.get_model("whisper", settings={"backend": "faster-whisper", "name": "large-v3", "device": "cpu", "needs_gpu": False, "lock": "worker"})
    assert first is not second
    assert first.instance is not second.instance
    assert first.instance.model_name == "tiny"
    assert second.instance.model_name == "large-v3"
    assert len(FakeWhisperModel.instances) == 2


def test_cache_never_serves_one_name_for_another(monkeypatch):
    _install_faster_whisper(monkeypatch)
    tiny = models.get_model("whisper", settings={"backend": "faster-whisper", "name": "tiny", "device": "cpu", "needs_gpu": False, "lock": "worker"})
    large = models.get_model("whisper", settings={"backend": "faster-whisper", "name": "large-v3", "device": "cpu", "needs_gpu": False, "lock": "worker"})
    assert len(FakeWhisperModel.instances) == 2
    again = models.get_model("whisper", settings={"backend": "faster-whisper", "name": "tiny", "device": "cpu", "needs_gpu": False, "lock": "worker"})
    assert again.instance is tiny.instance
    assert len(FakeWhisperModel.instances) == 2
    assert large.instance is not tiny.instance


def test_lock_acquired_only_when_needed(monkeypatch):
    _install_faster_whisper(monkeypatch)
    calls = []

    def recording_default_backend(job_id="", launch_host=""):
        calls.append({"job_id": job_id, "launch_host": launch_host})
        return models.gpu_lock.NullBackend()

    monkeypatch.setattr(models.gpu_lock, "default_backend", recording_default_backend)
    loaded = models.get_model("whisper", settings={"backend": "faster-whisper", "name": "tiny", "device": "cpu", "needs_gpu": True, "lock": "worker"})
    with loaded.lease():
        pass
    assert calls == [{"job_id": "whisper", "launch_host": "worker"}]
    calls.clear()
    loaded_cpu = models.get_model("whisper", settings={"backend": "faster-whisper", "name": "large-v3", "device": "cpu", "needs_gpu": False, "lock": "worker"})
    with loaded_cpu.lease():
        pass
    assert calls == []
    loaded_ollama = models.get_model("whisper", settings={"backend": "faster-whisper", "name": "medium", "device": "cuda", "needs_gpu": True, "lock": "ollama"})
    with loaded_ollama.lease():
        pass
    assert calls == [{"job_id": "whisper", "launch_host": "ollama"}]


def test_unconfigured_role_names_config_key():
    with pytest.raises(models.ModelConfigError) as excinfo:
        models.get_model("vision", settings={})
    assert "[models.vision]" in str(excinfo.value)
    with pytest.raises(models.ModelConfigError) as excinfo:
        models.get_model("video_gen", settings={})
    assert "[models.video_gen]" in str(excinfo.value)
    assert "not configured" in str(excinfo.value)


def test_missing_backend_package_gives_fix_command(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(models.ModelBackendError) as excinfo:
        models.get_model("vision", settings={"backend": "onnx", "name": "qwen-vl", "device": "cpu", "needs_gpu": False, "lock": "worker"})
    assert "onnxruntime" in str(excinfo.value)
    assert "pip install onnxruntime" in str(excinfo.value)


def test_two_roles_same_name_no_collision(monkeypatch):
    _install_faster_whisper(monkeypatch)
    torch_module = types.ModuleType("torch")
    torch_module._load_count = 0
    original = types.SimpleNamespace()
    torch_module.__dict__["_marker"] = "fake-torch"
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    whisper_loaded = models.get_model("whisper", settings={"backend": "faster-whisper", "name": "qwen-vl", "device": "cpu", "needs_gpu": False, "lock": "worker"})
    vision_loaded = models.get_model("vision", settings={"backend": "torch", "name": "qwen-vl", "device": "cpu", "needs_gpu": False, "lock": "worker"})
    assert whisper_loaded.instance is FakeWhisperModel.instances[0]
    assert vision_loaded.instance is torch_module
    assert len(FakeWhisperModel.instances) == 1


def test_lock_waits_and_never_fails(monkeypatch):
    _install_faster_whisper(monkeypatch)
    release_event = threading.Event()

    class BlockingBackend:
        def acquire(self, timeout=None, cancel_check=None, log=None):
            release_event.wait(timeout=5.0)

        def release(self):
            pass

        def is_unavailable(self):
            return False

    monkeypatch.setattr(models.gpu_lock, "default_backend", lambda job_id="", launch_host="": BlockingBackend())

    def releaser():
        time.sleep(0.05)
        release_event.set()

    thread = threading.Thread(target=releaser)
    thread.start()
    try:
        loaded = models.get_model("whisper", settings={"backend": "faster-whisper", "name": "tiny", "device": "cpu", "needs_gpu": True, "lock": "worker"})
        with loaded.lease():
            pass
    finally:
        release_event.set()
        thread.join(timeout=5.0)


def test_whisper_transcribe_uses_registry(monkeypatch):
    _install_faster_whisper(monkeypatch)
    monkeypatch.setattr(whisper_mod, "_check_av_compatibility", lambda: None)
    result = whisper_mod.transcribe("clip.wav", {"model_name": "medium", "device": "cuda"})
    assert len(FakeWhisperModel.instances) == 1
    assert FakeWhisperModel.instances[0].model_name == "medium"
    assert FakeWhisperModel.instances[0].device == "cuda"
    assert result == [
        {"text": "world", "start": 0.1, "end": 0.8, "prob": 1.0},
        {"text": "hello", "start": 1.2, "end": 1.5, "prob": 1.0},
    ]
