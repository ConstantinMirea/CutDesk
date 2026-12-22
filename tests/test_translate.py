"""A1897: hermetic tests for caption translation and the MCP write tool.

Calls the real ``captions.translate.translate_captions`` and the real
``cutdesk_mcp.tools_speech._translate_captions``; only the provider (and
``jobqueue.jobs`` / ``captions.burn`` / ``subprocess``) is mocked.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import captions.translate as translate_module
import engine.config as engine_config
from captions import transcript as transcript_module
from captions.translate import translate_captions


class FakeProvider:
    def __init__(self, func=None, error=None):
        self.func = func or (lambda text, target_lang, previous="", next="": "FR:" + text)
        self.error = error
        self.calls = []

    def translate(self, text, target_lang, previous="", next=""):
        self.calls.append({"text": text, "target_lang": target_lang,
                           "previous": previous, "next": next})
        if self.error is not None:
            raise self.error
        return self.func(text, target_lang, previous=previous, next=next)

    def translate_batch(self, captions, target_lang):
        self.calls.append({"captions": list(captions), "target_lang": target_lang})
        if self.error is not None:
            raise self.error
        return [self.func(caption, target_lang) for caption in captions]


def _cues_project(cues):
    return {"cues": list(cues)}


@pytest.fixture
def configured(monkeypatch, tmp_path):
    """Isolate engine.config and point translate.provider at ollama."""
    original_config = engine_config.CONFIG_PATH
    original_local = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text(
        '[translate]\nprovider = "ollama"\n', encoding="utf-8")
    engine_config.reload()
    try:
        yield tmp_path
    finally:
        monkeypatch.setattr(engine_config, "CONFIG_PATH", original_config)
        monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", original_local)
        engine_config.reload()


@pytest.fixture
def provider(monkeypatch, configured):
    fake = FakeProvider()
    monkeypatch.setattr(translate_module, "_provider_from_config", lambda: fake)
    return fake


def _project(cues):
    return {"name": "demo", "cues": cues}


def test_translate_captions_keeps_timings(provider):
    project = _project([
        {"text": "Hello world", "start": 0.0, "end": 1.2},
        {"text": "Goodbye", "start": 1.5, "end": 2.5},
    ])
    result = translate_captions(project, "fr")
    assert [(cue["start"], cue["end"]) for cue in result["cues"]] == [(0.0, 1.2), (1.5, 2.5)]
    assert result["cues"][0]["text"] == "FR:Hello world"
    assert result["cues"][1]["text"] == "FR:Goodbye"
    assert result["target_lang"] == "fr"
    assert result["burned"] is False and result["queued"] is False
    # One batch call carries every caption.
    assert len(provider.calls) == 1
    assert provider.calls[0]["captions"] == ["Hello world", "Goodbye"]
    assert provider.calls[0]["target_lang"] == "fr"


def test_glossary_terms_pass_through_untranslated(monkeypatch, configured):
    def _upper(text, target_lang, previous="", next=""):
        return text.upper().replace("PC FLIPPER", "PC FLIPPED").replace(
            "PCFLIPPER.CO.UK", "EXAMPLE.COM")

    monkeypatch.setattr(translate_module, "_provider_from_config",
                        lambda: FakeProvider(func=_upper))
    project = _project([
        {"text": "Welcome to PC Flipper at pcflipper.co.uk", "start": 0.0, "end": 1.0},
    ])
    result = translate_captions(project, "fr")
    assert "PC Flipper" in result["cues"][0]["text"]
    assert "pcflipper.co.uk" in result["cues"][0]["text"]
    assert "PC FLIPPED" not in result["cues"][0]["text"]
    assert "EXAMPLE.COM" not in result["cues"][0]["text"]


def test_srt_and_vtt_output_in_target_language(provider):
    result = translate_captions(_project([
        {"text": "Hello", "start": 0.0, "end": 1.0},
    ]), "fr")
    assert "FR:Hello" in result["srt"] and "fr" in result["srt"]
    assert "FR:Hello" in result["vtt"] and "fr" in result["vtt"]
    assert "WEBVTT" in result["vtt"]


def test_long_translation_rewraps_to_two_lines(monkeypatch, configured):
    long_text = " ".join(["mot"] * 20)
    monkeypatch.setattr(translate_module, "_provider_from_config",
                        lambda: FakeProvider(func=lambda *a, **k: long_text))
    result = translate_captions(_project([
        {"text": "hello", "start": 0.0, "end": 1.0},
    ]), "fr")
    lines = result["cues"][0]["text"].splitlines()
    assert len(lines) <= 2
    assert all(len(line) <= 42 for line in lines)
    assert result["cues"][0]["text"].split() == long_text.split()


def test_not_configured_error_names_config_key(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    engine_config.reload()
    with pytest.raises(ValueError, match="not configured: translate.provider"):
        translate_module._provider_from_config()


def test_unsupported_provider_names_value(monkeypatch, tmp_path):
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text(
        '[translate]\nprovider = "google"\n', encoding="utf-8")
    engine_config.reload()
    with pytest.raises(ValueError, match=r"unsupported provider google; use ollama or argos"):
        translate_module._provider_from_config()


def test_model_unavailable_queues_job(monkeypatch, configured):
    fake = FakeProvider(error=ConnectionError("ollama down"))
    monkeypatch.setattr(translate_module, "_provider_from_config", lambda: fake)
    calls = []
    monkeypatch.setattr("jobqueue.jobs.submit",
                        lambda fn, *args, **kwargs: calls.append((fn, args, kwargs)) or "job-1")
    project = _project([{"text": "Hello", "start": 0.0, "end": 1.0}])
    result = translate_captions(project, "fr")
    assert result["queued"] is True
    assert result["cues"][0]["text"] == "Hello"
    assert len(calls) == 1
    assert len(fake.calls) == 4
    assert result["message"] == "Translation provider unavailable: the captions are not translated yet; a retry was queued."


def test_rtl_ass_alignment(monkeypatch, configured):
    monkeypatch.setattr(translate_module, "_provider_from_config", lambda: FakeProvider())
    result = translate_captions(_project([
        {"text": "Hello", "start": 0.0, "end": 1.0},
    ]), "ar")
    assert r"{\an2}" in result["ass"]
    assert translate_module._ass_alignment("he") == 2
    assert translate_module._ass_alignment("fa") == 2
    assert translate_module._ass_alignment("ur") == 2


def test_burn_calls_burn_pipeline(monkeypatch, configured, tmp_path):
    monkeypatch.setattr(translate_module, "_provider_from_config", lambda: FakeProvider())
    burned = []
    monkeypatch.setattr("captions.burn.build_ass",
                        lambda words, style, **kwargs: burned.append(words) or "ASS")
    monkeypatch.setattr("captions.burn.load_caption_style", lambda: {"font": "f.ttf"})
    project = {"name": "demo", "project_dir": str(tmp_path),
               "cues": [{"text": "Hello", "start": 0.0, "end": 1.0}]}
    result = translate_captions(project, "fr", burn=True)
    assert result["burned"] is True
    assert burned


def test_mcp_tool_dry_run_returns_result_note(monkeypatch, configured):
    from cutdesk_mcp import tools_speech

    project = {"name": "demo", "version": 1}
    transcript = {
        "asset_ref": "a1", "asset_version": 1, "lang": "en", "clips": [],
        "words": [{"id": "w-0001", "text": "Hello", "start": 0.0, "end": 1.0,
                   "probability": 1.0, "sentence_id": "s-001"},
                  {"id": "w-0002", "text": "world", "start": 1.0, "end": 2.0,
                   "probability": 1.0, "sentence_id": "s-001"}],
        "sentences": [{"id": "s-001", "word_ids": ["w-0001", "w-0002"], "text": "Hello world"}],
    }
    monkeypatch.setattr(tools_speech, "_load_project_and_transcript",
                        lambda project_id, tool: (None, None, project, transcript))
    monkeypatch.setattr(translate_module, "_provider_from_config", lambda: FakeProvider())
    outcome = tools_speech._translate_captions(
        {"project_id": "demo", "target_lang": "fr", "dry_run": True})
    assert set(outcome) == {"result", "note"}
    assert outcome["result"]["dry_run"] is True
    assert outcome["result"]["target_lang"] == "fr"
    assert outcome["result"]["cues"]
