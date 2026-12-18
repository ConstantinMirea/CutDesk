"""Tests for the unified engine/config.py module."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.config as engine_config


@pytest.fixture(autouse=True)
def _clean_config(monkeypatch, tmp_path):
    """Point CONFIG_PATH/LOCAL_CONFIG_PATH at empty files under tmp_path, drop the
    env overrides, and clear the module cache before and after every test."""
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    # get_config() raises ConfigError when CONFIG_PATH is missing (by design), so the
    # autouse fixture must provide a valid base file before calling reload().
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    engine_config.reload()
    yield
    # Some tests intentionally leave a malformed config.local.toml behind; remove it
    # so the teardown reload() does not raise ConfigError on it. The base config.toml
    # stays valid (empty or minimal), so reload() succeeds.
    (tmp_path / "config.local.toml").unlink(missing_ok=True)
    engine_config.reload()


def _toml_str(value) -> str:
    """Render value as a TOML basic string, escaping backslashes and quotes.

    Windows paths contain backslashes; in a TOML double-quoted (basic) string a
    backslash starts an escape sequence, so "C:\\Users\\..." is invalid TOML and
    tomllib raises. Escaping every backslash keeps the generated file parseable.
    """
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def _write_local(monkeypatch, tmp_path, text: str) -> Path:
    path = tmp_path / "config.local.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", path)
    return path


def _write_base(monkeypatch, tmp_path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(engine_config, "CONFIG_PATH", path)
    return path


def test_local_toml_overrides_config_toml(monkeypatch, tmp_path):
    base = tmp_path / "base"
    local = tmp_path / "local"
    _write_base(monkeypatch, tmp_path, f'[paths]\nwork_dir = {_toml_str(base)}\n')
    _write_local(monkeypatch, tmp_path, f'[paths]\nwork_dir = {_toml_str(local)}\n')
    engine_config.reload()
    assert engine_config.work_dir() == local


def test_env_overrides_files(monkeypatch, tmp_path):
    base = tmp_path / "base"
    local = tmp_path / "local"
    _write_base(monkeypatch, tmp_path, f'[paths]\nwork_dir = {_toml_str(base)}\n')
    _write_local(monkeypatch, tmp_path, f'[paths]\nwork_dir = {_toml_str(local)}\n')
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path / "env"))
    engine_config.reload()
    assert engine_config.work_dir() == tmp_path / "env"
    monkeypatch.setenv("CUTDESK_MCP_TOKEN", "t0k")
    engine_config.reload()
    assert engine_config.server()["token"] == "t0k"


def test_public_default_is_localappdata(monkeypatch, tmp_path):
    _write_base(monkeypatch, tmp_path, '[server]\nport = 8003\n')
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    engine_config.reload()
    assert engine_config.work_dir() == tmp_path / "CutDesk" / "work"
    assert engine_config.output_dir() == engine_config.work_dir() / "renders"


def test_missing_local_toml_ok(monkeypatch, tmp_path):
    base = tmp_path / "base"
    _write_base(monkeypatch, tmp_path, f'[paths]\nwork_dir = {_toml_str(base)}\n')
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "no-such-local.toml")
    engine_config.reload()
    data = engine_config.get_config()
    assert data["paths"]["work_dir"] == str(base)


def test_malformed_local_toml_names_file_and_line(monkeypatch, tmp_path):
    _write_base(monkeypatch, tmp_path, '[server]\nport = 8003\n')
    path = _write_local(monkeypatch, tmp_path, "port = 8001\nbroken = [\n")
    with pytest.raises(engine_config.ConfigError) as excinfo:
        engine_config.reload()
    message = str(excinfo.value)
    assert str(engine_config.LOCAL_CONFIG_PATH) in message or str(path) in message
    assert "line" in message.lower()


def test_e_drive_refused_and_configurable(monkeypatch, tmp_path):
    monkeypatch.setenv("CUTDESK_WORK_DIR", "E:/cutdesk-work")
    engine_config.reload()
    with pytest.raises(engine_config.ConfigError) as excinfo:
        engine_config.work_dir()
    message = str(excinfo.value)
    assert "E:" in message and "allow_e_drive" in message
    # Same path is accepted once [paths] allow_e_drive = true is configured.
    _write_local(monkeypatch, tmp_path, '[paths]\nallow_e_drive = true\n')
    engine_config.reload()
    assert engine_config.work_dir() == Path("E:/cutdesk-work")


def test_unc_path_with_spaces(monkeypatch, tmp_path):
    unc = r"\\server\share\dir with spaces\work"
    monkeypatch.setenv("CUTDESK_WORK_DIR", unc)
    engine_config.reload()
    assert engine_config.work_dir() == Path(unc)
    assert engine_config.output_dir() == Path(unc) / "renders"


def test_encoder_auto_uses_software(monkeypatch, tmp_path):
    _write_base(monkeypatch, tmp_path, '[server]\nport = 8003\n')
    engine_config.reload()
    assert engine_config.encoder()["vcodec"] == "libx264"
    assert engine_config.encoder()["prefer"] == "auto"
    assert engine_config.encoder()["allow_cpu_fallback"] is True
    assert engine_config.encoder()["crf"] == 23
    _write_local(monkeypatch, tmp_path, '[encoder]\nprefer = "h264_nvenc"\n')
    engine_config.reload()
    assert engine_config.encoder()["vcodec"] == "h264_nvenc"


def test_accessor_defaults(monkeypatch, tmp_path):
    _write_base(monkeypatch, tmp_path, '[server]\nport = 8003\nbind = "localhost"\nlan = false\n')
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    engine_config.reload()
    assert engine_config.whisper() == {"model": "base", "device": "cpu", "compute_type": "int8"}
    assert engine_config.gpu()["wait"] is True
    assert engine_config.gpu()["timeout_seconds"] == 3600
    assert engine_config.server() == {"port": 8003, "bind": "localhost", "lan": False, "token": None}
    assert engine_config.media_roots() == [str(engine_config.work_dir())]
    assert engine_config.export_roots() == [str(engine_config.output_dir())]
    assert engine_config.brand_manifest_path() is None