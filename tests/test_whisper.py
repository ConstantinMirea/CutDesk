import importlib
import importlib.metadata
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FakeWhisperModel:
    def __init__(self, model_name, device):
        self.model_name = model_name
        self.device = device

    def transcribe(self, audio_path, word_timestamps):
        first = types.SimpleNamespace(words=[types.SimpleNamespace(word="hello", start=1.2, end=1.5)])
        second = types.SimpleNamespace(words=[types.SimpleNamespace(word="world", start=0.1, end=0.8)])
        return iter((first, second)), object()


fake_module = types.ModuleType("faster_whisper")
fake_module.WhisperModel = FakeWhisperModel
sys.modules["faster_whisper"] = fake_module
whisper = importlib.import_module("captions.whisper")


def test_load_whisper_config_reads_model_from_toml(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[whisper]\nmodel = "large-v3"\ndevice = "cuda"\n')
    assert whisper.load_whisper_config(config) == {"model_name": "large-v3", "device": "cuda"}


def test_transcribe_returns_word_level_timestamps(monkeypatch):
    monkeypatch.setattr(whisper, "_check_av_compatibility", lambda: None)
    result = whisper.transcribe("clip.wav", {"model_name": "medium", "device": "cpu", "allow_cpu": True})
    assert result == [
        {"text": "world", "start": 0.1, "end": 0.8, "prob": 1.0},
        {"text": "hello", "start": 1.2, "end": 1.5, "prob": 1.0},
    ]


def test_av_incompatible_raises_named_error(monkeypatch):
    def fake_version(name):
        assert name == "av"
        return "19.1.0"

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    with pytest.raises(RuntimeError) as excinfo:
        whisper._check_av_compatibility()
    message = str(excinfo.value)
    assert "av<19" in message
    assert "19.1.0" in message
    assert "incompatible" in message


def test_export_srt_format(tmp_path):
    destination = tmp_path / "captions.srt"
    whisper.export_srt([{"text": "hello", "start": 1.2, "end": 1.5}], destination)
    assert destination.read_text() == "1\n00:00:01,200 --> 00:00:01,500\nHELLO\n"


def test_export_vtt_format(tmp_path):
    destination = tmp_path / "captions.vtt"
    whisper.export_vtt([{"text": "hello", "start": 1.2, "end": 1.5}], destination)
    assert destination.read_text() == "WEBVTT\n\n1\n00:00:01.200 --> 00:00:01.500\nHELLO\n"
