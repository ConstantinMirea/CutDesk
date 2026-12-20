"""A1725: tests for the unified config source (engine/config.py)."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.config as engine_config
from engine.config import ConfigError


def _toml_string(value: str) -> str:
    """Quote a string as a TOML literal string so backslashes stay safe."""
    assert '"' not in value
    return f"'{value}'"


@pytest.fixture(autouse=True)
def _clean_config(monkeypatch, tmp_path):
    """Point the config paths at tmp_path and clear the env overrides."""
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    # get_config() raises ConfigError when the base file is missing, so the
    # fixture writes an empty (valid) base TOML before reloading.
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    engine_config.reload()
    yield
    # The test body may have written a malformed local file; remove it so the
    # teardown reload() does not raise.
    (tmp_path / "config.local.toml").unlink(missing_ok=True)
    engine_config.reload()


def _write_local(text: str) -> None:
    engine_config.LOCAL_CONFIG_PATH.write_text(text, encoding="utf-8")


def _write_base(text: str) -> None:
    engine_config.CONFIG_PATH.write_text(text, encoding="utf-8")


def test_local_toml_overrides_config_toml(monkeypatch, tmp_path):
    _write_base(f"[paths]\nwork_dir = {_toml_string(str(tmp_path / 'base'))}\n")
    _write_local(f"[paths]\nwork_dir = {_toml_string(str(tmp_path / 'local'))}\n")
    engine_config.reload()
    assert engine_config.work_dir() == tmp_path / "local"


def test_env_overrides_files(monkeypatch, tmp_path):
    _write_local(f"[paths]\nwork_dir = {_toml_string(str(tmp_path / 'local'))}\n")
    monkeypatch.setenv("CUTDESK_WORK_DIR", str(tmp_path / "env"))
    engine_config.reload()
    assert engine_config.work_dir() == tmp_path / "env"
    monkeypatch.setenv("CUTDESK_MCP_TOKEN", "t0k")
    engine_config.reload()
    assert engine_config.server()["token"] == "t0k"


def test_public_default_is_localappdata(monkeypatch, tmp_path):
    # The autouse fixture already wrote an empty base config and reloaded;
    # no work_dir in either file.
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    engine_config.reload()
    assert engine_config.work_dir() == tmp_path / "CutDesk" / "work"
    assert engine_config.output_dir() == engine_config.work_dir() / "renders"


def test_missing_local_toml_ok(monkeypatch, tmp_path):
    _write_base("[server]\nport = 8003\n")
    assert not engine_config.LOCAL_CONFIG_PATH.exists()
    engine_config.reload()
    config = engine_config.get_config()
    assert config["server"]["port"] == 8003


def test_malformed_local_toml_names_file_and_line(monkeypatch, tmp_path):
    local = tmp_path / "config.local.toml"
    local.write_text("port = 8001\nbroken = [\n", encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        engine_config.reload()
    message = str(excinfo.value)
    assert str(engine_config.LOCAL_CONFIG_PATH) in message
    assert "line" in message.lower()


def test_e_drive_refused_and_configurable(monkeypatch, tmp_path):
    monkeypatch.setenv("CUTDESK_WORK_DIR", "E:/cutdesk-work")
    engine_config.reload()
    with pytest.raises(ConfigError) as excinfo:
        engine_config.work_dir()
    assert "E:" in str(excinfo.value)
    _write_local("[paths]\nallow_e_drive = true\n")
    engine_config.reload()
    assert engine_config.work_dir() == Path("E:/cutdesk-work")


def test_unc_path_with_spaces(monkeypatch, tmp_path):
    unc = "\\\\server\\share\\dir with spaces\\work"
    monkeypatch.setenv("CUTDESK_WORK_DIR", unc)
    engine_config.reload()
    assert engine_config.work_dir() == Path(unc)
    assert engine_config.output_dir() == Path(unc) / "renders"


def test_encoder_auto_uses_software(monkeypatch, tmp_path):
    # No [encoder] table at all.
    engine_config.reload()
    encoder = engine_config.encoder()
    assert encoder["vcodec"] == "libx264"
    assert encoder["prefer"] == "auto"
    assert encoder["allow_cpu_fallback"] is True
    assert encoder["crf"] == 23
    _write_local('[encoder]\nprefer = "h264_nvenc"\n')
    engine_config.reload()
    assert engine_config.encoder()["vcodec"] == "h264_nvenc"


def test_media_roots_and_output_dir_defaults_empty_config(monkeypatch, tmp_path):
    """A1822: with an empty config media_roots() == [str(work_dir())] and the
    default output_dir() (<work_dir>/renders) sits inside that default root."""
    _write_base("")
    engine_config.reload()
    assert engine_config.media_roots() == [str(engine_config.work_dir())]
    output_dir = engine_config.output_dir()
    assert output_dir == engine_config.work_dir() / "renders"
    assert output_dir.is_relative_to(Path(engine_config.media_roots()[0]))


def test_accessor_defaults(monkeypatch, tmp_path):
    _write_base("[server]\nport = 8003\nbind = 'localhost'\nlan = false\n")
    engine_config.reload()
    assert engine_config.whisper() == {"model": "base", "device": "cpu", "compute_type": "int8"}
    assert engine_config.gpu()["wait"] is True
    assert engine_config.gpu()["timeout_seconds"] == 3600
    assert engine_config.server() == {"port": 8003, "bind": "localhost", "lan": False, "token": None}
    assert engine_config.media_roots() == [str(engine_config.work_dir())]
    assert engine_config.export_roots() == [str(engine_config.output_dir())]
    assert engine_config.brand_manifest_path() is None
