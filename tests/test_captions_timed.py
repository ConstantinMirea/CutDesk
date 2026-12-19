"""A1778: timed, branded captions — timed ASS output, async transcription handler,
phrase cue grouping, CUDA→CPU whisper fallback and config-driven whisper settings."""

import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import captions.burn as burn
import captions.whisper as whisper
import cutdesk_mcp.tools_media as tools_media
import engine.config as engine_config
from captions.whisper import group_cues


class FakeWord:
    """A faster-whisper word: .word / .start / .end / .probability."""

    def __init__(self, word, start, end, probability=1.0):
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability


class FakeSegment:
    def __init__(self, words):
        self.words = words


class FakeWhisperModel:
    """Stand-in for faster_whisper.WhisperModel recording the kwargs it got."""

    last_init_kwargs = None

    def __init__(self, model_name, **kwargs):
        self.model_name = model_name
        self.init_kwargs = dict(kwargs)
        type(self).last_init_kwargs = dict(kwargs)

    def transcribe(self, audio_path, word_timestamps=False):
        words = [FakeWord("hello world.", 0.0, 0.5), FakeWord("again.", 2.0, 2.4)]
        return iter((FakeSegment(words),)), object()


def _install_fake_whisper(monkeypatch):
    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    return fake_module


def test_transcribe_falls_back_to_cpu_when_cuda_missing(monkeypatch):
    """A CUDA device request with no CUDA runtime retries on the CPU with int8."""
    _install_fake_whisper(monkeypatch)
    monkeypatch.setattr(whisper, "_cuda_available", lambda: False)
    words = whisper.transcribe("clip.wav", {"model": "base", "device": "cuda", "allow_cpu": True})
    assert FakeWhisperModel.last_init_kwargs == {"device": "cpu", "compute_type": "int8"}
    assert [w["text"] for w in words] == ["hello world.", "again."]
    assert all("prob" in word for word in words)


def test_transcribe_raises_when_cuda_forbidden(monkeypatch):
    """allow_cpu=False turns the missing CUDA runtime into a named RuntimeError."""
    _install_fake_whisper(monkeypatch)
    monkeypatch.setattr(whisper, "_cuda_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA device unavailable for Whisper"):
        whisper.transcribe("clip.wav", {"model": "base", "device": "cuda", "allow_cpu": False})


def test_resolve_whisper_config_reads_engine_config(tmp_path, monkeypatch):
    """Whisper settings come from the unified config; allow_cpu defaults to True."""
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text(
        '[whisper]\nmodel = "medium"\ndevice = "cuda"\ncompute_type = "float16"\n',
        encoding="utf-8")
    engine_config.reload()
    try:
        config = whisper.resolve_whisper_config()
        assert config["model"] == "medium"
        assert config["device"] == "cuda"
        assert config["compute_type"] == "float16"
        assert config["allow_cpu"] is True
        (tmp_path / "config.local.toml").write_text(
            '[whisper]\nallow_cpu = false\n', encoding="utf-8")
        engine_config.reload()
        assert whisper.resolve_whisper_config()["allow_cpu"] is False
    finally:
        engine_config.reload()
        monkeypatch.undo()


def test_write_transcript_creates_json_srt_vtt(tmp_path):
    """write_transcript writes transcripts/<asset_id>.json plus .srt and .vtt siblings."""
    words = [{"text": "hello", "start": 1.2, "end": 1.5, "prob": 1.0},
             {"text": "world", "start": 2.2, "end": 2.5, "prob": 1.0}]
    payload = whisper.write_transcript(tmp_path, "clip-a", words, [])
    json_path = tmp_path / "transcripts" / "clip-a.json"
    srt_path = tmp_path / "transcripts" / "clip-a.srt"
    vtt_path = tmp_path / "transcripts" / "clip-a.vtt"
    assert json_path.is_file() and srt_path.is_file() and vtt_path.is_file()
    stored = json.loads(json_path.read_text(encoding="utf-8"))
    assert stored["asset_id"] == "clip-a"
    assert [word["text"] for word in stored["words"]] == ["hello", "world"]
    assert payload["words"][0]["prob"] == 1.0


def test_group_cues_breaks_on_punctuation_gap_and_max_chars():
    """Punctuation closes a cue; a gap > max_gap or a char overflow opens a new line."""
    words = [
        {"text": "hello", "start": 0.0, "end": 0.4},
        {"text": "world.", "start": 0.5, "end": 0.9},      # punctuation closes the cue
        {"text": "again", "start": 3.0, "end": 3.4},       # gap > 0.6 opens a new cue
        {"text": "please", "start": 3.5, "end": 3.9},
    ]
    cues = group_cues(words, max_chars=10)
    assert len(cues) == 2
    assert cues[0]["text"] == "HELLO WORLD."
    assert cues[0]["start"] == 0.0 and cues[0]["end"] == 0.9
    assert cues[1]["start"] == 3.0
    # The long second cue is split over its max 2 lines.
    assert len(cues[1]["lines"]) == 2


def test_build_ass_writes_timed_branded_script(tmp_path):
    """build_ass emits PlayRes, one Style line and one Dialogue per cue in H:MM:SS.cc."""
    words = [
        {"text": "hello", "start": 0.0, "end": 0.4},
        {"text": "world.", "start": 0.5, "end": 0.9},
        {"text": "again", "start": 3.0, "end": 3.4},
        {"text": "please", "start": 3.5, "end": 3.9},
    ]
    style = {"font": str(tmp_path / "fonts" / "Anton-Regular.ttf"), "fill": "#ffffff",
             "outline_color": "#000000", "outline_width": 7}
    out_path = tmp_path / "captions.ass"
    script = burn.build_ass(words, style, width=1080, height=1920, output_path=out_path)
    assert out_path.read_text(encoding="utf-8") == script
    assert "PlayResX: 1080" in script and "PlayResY: 1920" in script
    assert script.count("Dialogue: 0,") == 2
    assert "0:00:00.00" in script and "0:00:03.00" in script
    # One Style line; MarginV keeps the captions in the h*0.72 safe zone.
    style_lines = [line for line in script.splitlines() if line.startswith("Style: Captions,")]
    assert len(style_lines) == 1
    assert "Anton-Regular" in style_lines[0]
    assert "BorderStyle" in style_lines[0] or ",3," in style_lines[0]
    assert ",538,1" in style_lines[0]  # round(1920 * 0.28) = 538


def test_transcribe_caption_handler_queues_job_instead_of_blocking(monkeypatch, tmp_path):
    """The transcribe_caption handler submits a GPU job; whisper never runs inline."""
    import jobqueue.jobs as jobs_module
    from project import assets

    calls: list[dict] = []

    def _fake_submit(fn, *args, needs_gpu=False, **kwargs):
        calls.append({"fn": fn, "needs_gpu": needs_gpu})
        return "job-42"

    monkeypatch.setattr(jobs_module, "submit", _fake_submit)
    monkeypatch.setattr(assets, "resolve_project_media",
                        lambda project_id, asset_id=None, track_kinds=("voice", "video"),
                        require_audio=False, work_dir=None: str(tmp_path / "clip.wav"))
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text('[whisper]\nmodel = "base"\ndevice = "cpu"\n',
                                          encoding="utf-8")
    engine_config.reload()

    response = tools_media._transcribe_caption({"project_id": "clipproj"})
    assert response["result"]["job_id"] == "job-42"
    assert response["result"]["status"] == "queued"
    assert len(calls) == 1 and calls[0]["needs_gpu"] is True

    # The queued job carries the config-driven model and runs the real chain.
    _install_fake_whisper(monkeypatch)
    import project.store as store_module
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(tmp_path), raising=False)
    result = calls[0]["fn"]()
    assert result["word_count"] == 2
    assert FakeWhisperModel.last_init_kwargs["device"] == "cpu"
    assert (tmp_path / "transcripts" / "clipproj.json").is_file()
