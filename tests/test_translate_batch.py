"""A1982: batch translation tests calling the real translate_captions.

Only ``urllib.request.urlopen`` (on ``translate_module.urllib.request``),
``jobqueue.jobs.submit`` and the engine config paths are mocked; the real
``translate_captions``, ``_OllamaProvider`` and ``_provider_from_config``
run throughout.
"""

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import captions.translate as translate_module
import engine.config as engine_config
from captions.translate import translate_captions


def _configure(monkeypatch, tmp_path, timeout_seconds=None):
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    lines = ['[translate]', 'provider = "ollama"', 'model = "test-model"',
             'url = "http://localhost:11434"']
    if timeout_seconds is not None:
        lines.append("timeout_seconds = {}".format(timeout_seconds))
    (tmp_path / "config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    engine_config.reload()


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return json.dumps(self._payload).encode("utf-8")


def _numbered_prompt(prompt):
    return [(int(m.group(1)), m.group(2)) for m in
            (re.match(r"^\s*(\d+)[.)]\s*(.+)$", line) for line in prompt.splitlines()) if m]


def _make_urlopen(attempts, failures=0, fail_exc=None):
    def fake_urlopen(request, timeout=None):
        attempts.append({"request": request, "timeout": timeout})
        if len(attempts) <= failures:
            raise fail_exc or ConnectionError("ollama down")
        prompt = json.loads(request.data.decode("utf-8"))["prompt"]
        response = "\n".join(
            "{}. FR:{}".format(number, caption) for number, caption in _numbered_prompt(prompt))
        return _FakeResponse({"response": response})

    return fake_urlopen


def _prompt_of(call):
    return json.loads(call["request"].data.decode("utf-8"))["prompt"]


def _project(count):
    return {"name": "demo", "cues": [
        {"text": "Caption {}".format(i), "start": float(i), "end": float(i) + 0.5}
        for i in range(1, count + 1)]}


def test_one_request_per_batch_of_40_numbered_captions(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    attempts = []
    monkeypatch.setattr(translate_module.urllib.request, "urlopen", _make_urlopen(attempts))

    result = translate_captions(_project(40), "fr")
    assert len(attempts) == 1
    prompt = _prompt_of(attempts[0])
    assert "1. Caption 1" in prompt
    assert "40. Caption 40" in prompt
    assert result["queued"] is False
    assert result["cues"][0]["text"] == "FR:Caption 1"
    assert result["cues"][39]["text"] == "FR:Caption 40"

    attempts.clear()
    result = translate_captions(_project(41), "fr")
    assert len(attempts) == 2
    assert len(_numbered_prompt(_prompt_of(attempts[0]))) == 40
    second = _numbered_prompt(_prompt_of(attempts[1]))
    assert second == [(1, "Caption 41")]
    assert result["cues"][40]["text"] == "FR:Caption 41"


def test_timeout_seconds_defaults_to_120(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    attempts = []
    monkeypatch.setattr(translate_module.urllib.request, "urlopen", _make_urlopen(attempts))
    translate_captions(_project(1), "fr")
    assert attempts[0]["timeout"] == 120


def test_timeout_seconds_from_config(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path, timeout_seconds=240)
    attempts = []
    monkeypatch.setattr(translate_module.urllib.request, "urlopen", _make_urlopen(attempts))
    translate_captions(_project(1), "fr")
    assert attempts[0]["timeout"] == 240


def test_at_most_three_retries_then_queued_not_translated_message(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    attempts = []
    monkeypatch.setattr(translate_module.urllib.request, "urlopen",
                        _make_urlopen(attempts, failures=100))
    submits = []
    monkeypatch.setattr("jobqueue.jobs.submit",
                        lambda fn, *args, **kwargs: submits.append((fn, args, kwargs)) or "job-1")
    result = translate_captions(_project(1), "fr")
    assert len(attempts) == 4
    assert len(submits) == 1
    assert result["queued"] is True
    assert result["cues"][0]["text"] == "Caption 1"
    assert result["message"] == "Translation provider unavailable: the captions are not translated yet; a retry was queued."


def test_transient_failure_retries_then_succeeds(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path)
    attempts = []
    monkeypatch.setattr(translate_module.urllib.request, "urlopen",
                        _make_urlopen(attempts, failures=2))
    result = translate_captions(_project(2), "fr")
    assert len(attempts) == 3
    assert result["queued"] is False
    assert "message" not in result
    assert [(cue["start"], cue["end"]) for cue in result["cues"]] == [(1.0, 1.5), (2.0, 2.5)]
    assert [cue["text"] for cue in result["cues"]] == ["FR:Caption 1", "FR:Caption 2"]
