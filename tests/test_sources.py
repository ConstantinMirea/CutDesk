"""A1842: hermetic tests for the MediaBot asset sources (engine/sources.py,
cutdesk_mcp/tools_io.py).

Everything is tmp_path based: an autouse fixture points engine.config's
CONFIG_PATH / LOCAL_CONFIG_PATH at tmp config files with [sources] roots under
tmp_path, reloads the cached config and monkeypatches sources_module._sleep to a
no-op. No ffmpeg, network, GPU or live work dirs are touched.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import engine.config as engine_config
import cutdesk_mcp.tools_io as tools_io_module
from engine import sources as sources_module


def _write(path: Path, data: bytes = b"fake media bytes") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.fixture(autouse=True)
def hermetic_config(tmp_path, monkeypatch):
    """Point the config at tmp config files and neutralise the stability sleep."""
    work = tmp_path / "work"
    media = tmp_path / "sources"
    roots = {name: media / name for name in sources_module.SOURCES}
    for folder in list(roots.values()):
        folder.mkdir(parents=True, exist_ok=True)

    def _toml_literal(value: str) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "[paths]\n"
        "work_dir = " + _toml_literal(str(work)) + "\n"
        "media_roots = [" + _toml_literal(str(media)) + "]\n",
        encoding="utf-8",
    )
    local_path = tmp_path / "config.local.toml"
    lines = ["[sources]"]
    lines += [name + " = " + _toml_literal(str(folder)) for name, folder in roots.items()]
    local_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    original_config_path = engine_config.CONFIG_PATH
    original_local_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", config_path)
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", local_path)
    engine_config.reload()
    monkeypatch.setattr(sources_module, "_sleep", lambda seconds: None)
    yield roots
    monkeypatch.setattr(engine_config, "CONFIG_PATH", original_config_path)
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", original_local_path)
    engine_config.reload()


def _work(hermetic_config) -> Path:
    """The tmp work dir the autouse fixture pointed [paths] work_dir at."""
    return Path(engine_config.get_config()["paths"]["work_dir"])


def test_list_source_assets_reads_sidecar_metadata(hermetic_config):
    clip = _write(hermetic_config["comfyui"] / "clip.mp4")
    _write(clip.with_suffix(".json"),
           json.dumps({"prompt": "a cat on a sofa", "seed": 42, "model": "sdxl"}).encode("utf-8"))

    result = sources_module.list_source_assets("comfyui")

    assert result["source"] == "comfyui"
    assert result["count"] == 1
    assert result["skipped"] == []
    asset = result["assets"][0]
    assert asset["path"] == str(clip)
    assert asset["name"] == "clip.mp4"
    assert asset["prompt"] == "a cat on a sofa"
    assert asset["seed"] == 42
    assert asset["model"] == "sdxl"
    assert asset["sidecar"] == str(clip.with_suffix(".json"))
    assert asset["size"] == clip.stat().st_size
    assert asset["mtime"]


def test_list_source_assets_missing_sidecar_still_lists(hermetic_config):
    _write(hermetic_config["wan"] / "clip.mp4")

    result = sources_module.list_source_assets("wan")

    assert result["count"] == 1
    asset = result["assets"][0]
    assert asset["prompt"] is None
    assert asset["seed"] is None
    assert asset["model"] is None
    assert asset["sidecar"] is None


def test_list_source_assets_filters_by_since(hermetic_config):
    old = _write(hermetic_config["wan"] / "old.mp4")
    new = _write(hermetic_config["wan"] / "new.mp4")
    old_ts = datetime(2026, 12, 17, 0, 0, 0, tzinfo=timezone.utc).timestamp()
    new_ts = datetime(2026, 12, 19, 0, 0, 0, tzinfo=timezone.utc).timestamp()
    os.utime(old, (old_ts, old_ts))
    os.utime(new, (new_ts, new_ts))

    result = sources_module.list_source_assets("wan", since="2026-12-18T00:00:00Z")

    assert result["count"] == 1
    assert [asset["path"] for asset in result["assets"]] == [str(new)]
    assert result["skipped"] == [{"path": str(old), "reason": "before_since"}]


def test_list_source_assets_bad_since_error(hermetic_config):
    with pytest.raises(sources_module.SourcesError) as excinfo:
        sources_module.list_source_assets("wan", since="yesterday")
    assert "ISO-8601" in str(excinfo.value)


def test_list_source_assets_unknown_source_error(hermetic_config):
    with pytest.raises(sources_module.SourcesError) as excinfo:
        sources_module.list_source_assets("nope")
    assert "comfyui, wan, partshot" in str(excinfo.value)


def test_list_source_assets_unconfigured_source_error(tmp_path, monkeypatch):
    media = tmp_path / "sources"
    roots = {name: media / name for name in sources_module.SOURCES}
    for folder in roots.values():
        folder.mkdir(parents=True, exist_ok=True)

    def _toml_literal(value: str) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    config_path = tmp_path / "config.toml"
    config_path.write_text(
        "[paths]\n"
        "work_dir = " + _toml_literal(str(tmp_path / "work")) + "\n"
        "media_roots = [" + _toml_literal(str(media)) + "]\n",
        encoding="utf-8",
    )
    # A local config with no [sources] table at all.
    local_path = tmp_path / "config.local.toml"
    local_path.write_text("[unrelated]\nanswer = 42\n", encoding="utf-8")

    original_config_path = engine_config.CONFIG_PATH
    original_local_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", config_path)
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", local_path)
    engine_config.reload()
    try:
        with pytest.raises(sources_module.SourcesError) as excinfo:
            sources_module.list_source_assets("comfyui")
        message = str(excinfo.value)
        assert "[sources] comfyui" in message
        assert "config.local.toml" in message
    finally:
        monkeypatch.setattr(engine_config, "CONFIG_PATH", original_config_path)
        monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", original_local_path)
        engine_config.reload()


def test_list_source_assets_still_writing_never_appears_in_assets(hermetic_config, monkeypatch):
    clip = _write(hermetic_config["comfyui"] / "clip.mp4")
    sizes = iter([10, 20])
    monkeypatch.setattr(sources_module, "_file_size", lambda path: next(sizes))

    result = sources_module.list_source_assets("comfyui")

    assert result["assets"] == []
    assert result["skipped"] == [{"path": str(clip), "reason": "unstable"}]


def test_import_from_source_registers_assets_with_provenance(hermetic_config, monkeypatch):
    clip = _write(hermetic_config["comfyui"] / "clip.mp4")
    _write(clip.with_suffix(".json"),
           json.dumps({"prompt": "a cat on a sofa", "seed": 42, "model": "sdxl"}).encode("utf-8"))
    calls = []
    monkeypatch.setattr(sources_module, "_register_asset",
                        lambda source, path: calls.append((source, Path(path))) or {"asset_id": "a" * 64})

    result = sources_module.import_from_source("comfyui")

    assert result["count"] == 1
    assert result["imported"][0]["asset_id"] == "a" * 64
    assert calls == [("comfyui", clip.resolve())]
    provenance_file = _work(hermetic_config) / "assets" / "provenance.json"
    assert provenance_file.is_file()
    provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
    record = provenance["a" * 64]
    assert record["source"] == "comfyui"
    assert record["source_path"] == str(clip)
    assert record["prompt"] == "a cat on a sofa"
    assert record["seed"] == 42
    assert record["model"] == "sdxl"
    assert record["imported_at"]
    assert not provenance_file.with_name(provenance_file.name + ".tmp").exists()


def test_import_from_source_unstable_file_raises_and_registers_nothing(hermetic_config, monkeypatch):
    clip = _write(hermetic_config["comfyui"] / "clip.mp4")
    sizes = iter([10, 20])
    monkeypatch.setattr(sources_module, "_file_size", lambda path: next(sizes))
    calls = []
    monkeypatch.setattr(sources_module, "_register_asset",
                        lambda source, path: calls.append((source, Path(path))) or {})

    with pytest.raises(sources_module.SourcesError) as excinfo:
        sources_module.import_from_source("comfyui", path=str(clip))

    assert "still being written" in str(excinfo.value)
    assert calls == []
    assert not (_work(hermetic_config) / "assets" / "provenance.json").exists()


def test_import_from_source_single_path_outside_root_rejected(hermetic_config, monkeypatch):
    elsewhere = _write(Path(hermetic_config["comfyui"].parent.parent) / "elsewhere" / "clip.mp4")
    calls = []
    monkeypatch.setattr(sources_module, "_register_asset",
                        lambda source, path: calls.append((source, Path(path))) or {})

    with pytest.raises(sources_module.SourcesError) as excinfo:
        sources_module.import_from_source("comfyui", path=str(elsewhere))

    assert "outside source root" in str(excinfo.value)
    assert calls == []


def test_import_from_source_single_path_non_media_rejected(hermetic_config, monkeypatch):
    notes = _write(hermetic_config["comfyui"] / "notes.txt")
    calls = []
    monkeypatch.setattr(sources_module, "_register_asset",
                        lambda source, path: calls.append((source, Path(path))) or {})

    with pytest.raises(sources_module.SourcesError) as excinfo:
        sources_module.import_from_source("comfyui", path=str(notes))

    assert "not a media file" in str(excinfo.value)
    assert calls == []


def test_mcp_tools_io_register_and_handlers(hermetic_config, monkeypatch):
    from cutdesk_mcp.tools import _ToolRegistry

    registry = _ToolRegistry()
    tools_io_module.register(registry)

    assert "list_source_assets" in registry.tools
    assert "import_from_source" in registry.tools
    assert "export" in registry.tools

    schema = registry.tools["import_from_source"][0]
    assert "dry_run" in schema["properties"]

    handler = registry.tools["import_from_source"][1]
    dry = handler({"source": "comfyui", "dry_run": True})
    assert dry["result"]["dry_run"] is True
    assert dry["result"]["source"] == "comfyui"

    _write(hermetic_config["comfyui"] / "clip.mp4")
    calls = []
    monkeypatch.setattr(sources_module, "_register_asset",
                        lambda source, path: calls.append((source, Path(path))) or {"asset_id": "a" * 64})
    live = handler({"source": "comfyui", "dry_run": False})
    assert live["result"]["count"] == 1
    assert live["note"] == "Imported 1 asset(s) from source 'comfyui'."
    assert calls == [("comfyui", (hermetic_config["comfyui"] / "clip.mp4").resolve())]