"""A1942: tests for visual.describe and its MCP tools."""

from __future__ import annotations

import json
from contextlib import contextmanager

import pytest

import visual.describe as describe

ASSET_ID = "a" * 64
MODEL_NAME = "fake-vision:latest"

_FAKE_JSON = json.dumps({
    "objects": ["desk", "laptop"],
    "text": "hello world",
    "people": ["one person at a desk"],
    "framing": "wide shot",
})


@pytest.fixture(autouse=True)
def _clear_describe_cache():
    describe._CACHE.clear()
    yield
    describe._CACHE.clear()


class _FakeLease:
    def __init__(self, events):
        self.events = events

    def __enter__(self):
        self.events.append("lease")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.events.append("release")
        return False


class _FakeClient:
    def __init__(self, events, error=None):
        self.events = events
        self.error = error
        self.calls = []

    def chat(self, **kwargs):
        self.events.append("chat")
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return {"message": {"content": _FAKE_JSON}}


class _FakeLoaded:
    def __init__(self, client, events, name=MODEL_NAME):
        self.role = "vision"
        self.backend = "ollama"
        self.name = name
        self.instance = client
        self.events = events

    def lease(self):
        return _FakeLease(self.events)


def _install_fake_vision(monkeypatch, error=None):
    events = []
    client = _FakeClient(events, error=error)
    loaded = _FakeLoaded(client, events)
    monkeypatch.setattr(
        "engine.config.get_config",
        lambda: {"models": {"vision": {"backend": "ollama", "name": MODEL_NAME}}})
    monkeypatch.setattr(describe.models, "get_model",
                        lambda role, **kwargs: loaded if role == "vision" else None)
    monkeypatch.setattr(describe, "_sample_frame", lambda source, t: b"fake-frame")
    return loaded, client, events


def test_describe_frame_returns_description(monkeypatch):
    _install_fake_vision(monkeypatch)
    result = describe.describe_frame(ASSET_ID, 2.5)
    assert result["objects"] == ["desk", "laptop"]
    assert result["text"] == "hello world"
    assert result["people"] == ["one person at a desk"]
    assert result["framing"] == "wide shot"
    assert result["note"]


def test_describe_frame_acquires_lease_before_ollama_call(monkeypatch):
    _loaded, client, events = _install_fake_vision(monkeypatch)
    describe.describe_frame(ASSET_ID, 1.0)
    assert events.index("lease") < events.index("chat")
    assert len(client.calls) == 1
    assert client.calls[0]["model"] == MODEL_NAME


def test_describe_range_samples_n_frames(monkeypatch):
    _loaded, client, _events = _install_fake_vision(monkeypatch)
    result = describe.describe_range(ASSET_ID, 0.0, 10.0, n_frames=3)
    assert len(client.calls) == 3
    assert len(result["frames"]) == 3
    assert [frame["t"] for frame in result["frames"]] == [0.0, 5.0, 10.0]
    assert result["objects"] == ["desk", "laptop"]
    assert result["framing"] == "wide shot"
    assert result["note"]


def test_second_identical_call_is_served_from_cache(monkeypatch):
    _loaded, client, _events = _install_fake_vision(monkeypatch)
    first = describe.describe_frame(ASSET_ID, 4.0)
    second = describe.describe_frame(ASSET_ID, 4.0)
    assert first == second
    assert len(client.calls) == 1

    describe.describe_range(ASSET_ID, 0.0, 6.0, n_frames=2)
    calls_after_range = len(client.calls)
    describe.describe_range(ASSET_ID, 0.0, 6.0, n_frames=2)
    assert len(client.calls) == calls_after_range


def test_unconfigured_vision_names_config_key(monkeypatch):
    monkeypatch.setattr("engine.config.get_config", lambda: {})
    with pytest.raises(Exception, match=r"\[models\.vision\]"):
        describe.describe_frame(ASSET_ID, 1.0)
    with pytest.raises(Exception, match=r"\[models\.vision\]"):
        describe.describe_range(ASSET_ID, 0.0, 1.0, n_frames=2)


def test_model_not_pulled_names_config_key_and_model(monkeypatch):
    _install_fake_vision(
        monkeypatch,
        error=RuntimeError("model '{}' not found, try pulling it first".format(MODEL_NAME)))
    with pytest.raises(Exception) as excinfo:
        describe.describe_frame(ASSET_ID, 1.0)
    assert "[models.vision]" in str(excinfo.value)
    assert MODEL_NAME in str(excinfo.value)


def test_describe_tools_registered():
    from cutdesk_mcp import tools_intel
    from cutdesk_mcp.tools import _ToolRegistry

    registry = _ToolRegistry()
    tools_intel.register(registry)
    for name, required in (("describe_frame", {"asset_id", "t"}),
                           ("describe_range", {"asset_id", "start", "end"})):
        assert name in registry.tools
        schema, handler = registry.tools[name]
        assert callable(handler)
        assert schema["type"] == "object"
        assert required <= set(schema.get("required", []))
