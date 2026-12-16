from __future__ import annotations

from pathlib import Path
import importlib
import sys
import types


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FakeWord:
    def __init__(self, word: str, start: float, end: float) -> None:
        self.word = word
        self.start = start
        self.end = end


class FakeSegment:
    def __init__(self, words: list[FakeWord]) -> None:
        self.words = words


class FakeWhisperModel:
    def __init__(self, model_name: str, device: str) -> None:
        self.model_name = model_name
        self.device = device

    def transcribe(self, audio_path: str, word_timestamps: bool):
        assert audio_path == "clip.wav"
        assert word_timestamps is True
        return [FakeSegment([FakeWord(" world", 0.5, 0.9), FakeWord("hello", 0.0, 0.4)])], None


sys.modules["faster_whisper"] = types.SimpleNamespace(WhisperModel=FakeWhisperModel)
import captions.whisper as whisper

importlib.reload(whisper)


def test_load_whisper_config_reads_model_from_toml(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[whisper]\nmodel = "large-v3"\ndevice = "cuda"\n', encoding="utf-8")

    assert whisper.load_whisper_config(config) == {"model_name": "large-v3", "device": "cuda"}


def test_transcribe_returns_word_level_timestamps() -> None:
    words = whisper.transcribe("clip.wav", {"model_name": "medium", "device": "cuda"})

    assert words == [
        {"text": "hello", "start": 0.0, "end": 0.4},
        {"text": "world", "start": 0.5, "end": 0.9},
    ]


def test_export_srt_format(tmp_path: Path) -> None:
    target = tmp_path / "captions.srt"
    whisper.export_srt([{"text": "hello", "start": 0.0, "end": 0.4}], target)

    assert target.read_text(encoding="utf-8") == "1\n00:00:00,000 --> 00:00:00,400\nHELLO\n"


def test_export_vtt_format(tmp_path: Path) -> None:
    target = tmp_path / "captions.vtt"
    whisper.export_vtt([{"text": "hello", "start": 0.0, "end": 0.4}], target)

    assert target.read_text(encoding="utf-8") == "WEBVTT\n\n1\n00:00:00.000 --> 00:00:00.400\nHELLO\n"
