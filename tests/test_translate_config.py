"""A1964: offline tests for _OllamaProvider config-driven model and url.

Fully offline: engine.config is pointed at tmp_path TOML files and
urllib.request.urlopen is stubbed in captions.translate, so no network
calls, model downloads or installs happen.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import captions.translate as translate_module
import engine.config as engine_config


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def configured(monkeypatch, tmp_path):
    """Isolate engine.config; write a [translate] table via the fixture factory."""

    def _configure(body):
        monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
        monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
        (tmp_path / "config.toml").write_text(body, encoding="utf-8")
        engine_config.reload()

    yield _configure
    engine_config.reload()


@pytest.fixture
def captured(monkeypatch):
    """Stub urlopen, capturing requests; return the list of captured calls."""
    calls = []

    def _fake_urlopen(request, timeout=None):
        calls.append({"request": request, "timeout": timeout})
        return _FakeResponse({"response": "Bonjour"})

    monkeypatch.setattr("captions.translate.urllib.request.urlopen", _fake_urlopen)
    return calls


def _payload(call):
    return json.loads(call["request"].data.decode("utf-8"))


def test_configured_model_and_url_are_used(configured, captured):
    configured('[translate]\nprovider = "ollama"\nmodel = "qwen4:latest"\nurl = "http://192.168.1.205:11434"\n')
    result = translate_module._OllamaProvider().translate("Hello", "fr")
    assert result == "Bonjour"
    assert len(captured) == 1
    assert _payload(captured[0])["model"] == "qwen4:latest"
    assert captured[0]["request"].full_url == "http://192.168.1.205:11434/api/generate"
    assert captured[0]["timeout"] == 30


def test_custom_url_is_honoured(configured, captured):
    configured('[translate]\nprovider = "ollama"\nmodel = "qwen4:latest"\nurl = "http://ollama.example.test:11434"\n')
    translate_module._OllamaProvider().translate("Hello", "fr")
    assert len(captured) == 1
    assert captured[0]["request"].full_url == "http://ollama.example.test:11434/api/generate"


def test_missing_model_raises_clear_error(configured, captured):
    configured('[translate]\nprovider = "ollama"\nurl = "http://localhost:11434"\n')
    with pytest.raises(ValueError, match="^not configured: translate\\.model$"):
        translate_module._OllamaProvider().translate("Hello", "fr")
    assert captured == []


def test_empty_model_raises_clear_error(configured, captured):
    configured('[translate]\nprovider = "ollama"\nmodel = ""\nurl = "http://localhost:11434"\n')
    with pytest.raises(ValueError, match="^not configured: translate\\.model$"):
        translate_module._OllamaProvider().translate("Hello", "fr")
    assert captured == []
