"""A1751: tests for engine/export.py and the mcp.tools_io export tool."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.config as engine_config
import engine.export as export_module
from engine.export import ExportError


def _toml_string(value: str) -> str:
    """Quote a string as a TOML literal string so backslashes stay safe."""
    assert '"' not in value
    return f"'{value}'"


@pytest.fixture(autouse=True)
def _export_config(monkeypatch, tmp_path):
    """Point the config paths at tmp_path and allow only tmp_path/exports."""
    monkeypatch.delenv("CUTDESK_WORK_DIR", raising=False)
    monkeypatch.delenv("CUTDESK_MCP_TOKEN", raising=False)
    saved_cache = engine_config._CONFIG
    exports = tmp_path / "exports"
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text(
        f"[paths]\nexport_roots = [{_toml_string(str(exports))}]\n", encoding="utf-8"
    )
    engine_config.reload()
    yield
    engine_config._CONFIG = saved_cache


def _make_source(tmp_path, data=b"fake video bytes"):
    source = tmp_path / "source.mp4"
    source.write_bytes(data)
    return source


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _part_files(directory):
    return [entry for entry in Path(directory).glob("*.part-*") if entry.is_file()]


def test_export_local_copies_file_and_verifies_sha(tmp_path):
    source = _make_source(tmp_path)
    dest = tmp_path / "exports" / "dest.mp4"
    result = export_module.export(str(source), str(dest), target="local")
    assert dest.read_bytes() == source.read_bytes()
    assert result["sha256"] == _sha256(source)
    assert result["source"] == str(source)
    assert result["dest"] == str(dest)
    assert result["target"] == "local"
    assert result["size_bytes"] == source.stat().st_size
    assert result["render_json"] is None
    assert result["overwritten"] is False
    assert _part_files(dest.parent) == []


def test_export_rejects_dest_outside_export_roots(tmp_path):
    source = _make_source(tmp_path)
    dest = tmp_path / "outside" / "dest.mp4"
    with pytest.raises(ExportError) as excinfo:
        export_module.export(str(source), str(dest), target="local")
    assert "export_roots" in str(excinfo.value)
    assert str(dest) in str(excinfo.value)
    assert not dest.exists()


def test_export_existing_destination_without_overwrite_lists_file(tmp_path):
    source = _make_source(tmp_path, b"new bytes")
    dest = tmp_path / "exports" / "dest.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"old bytes")
    with pytest.raises(ExportError) as excinfo:
        export_module.export(str(source), str(dest), target="local")
    assert str(dest) in str(excinfo.value)
    assert dest.read_bytes() == b"old bytes"


def test_export_overwrite_true_replaces_existing_file(tmp_path):
    source = _make_source(tmp_path, b"new bytes")
    dest = tmp_path / "exports" / "dest.mp4"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"old bytes")
    result = export_module.export(str(source), str(dest), target="local", overwrite=True)
    assert dest.read_bytes() == b"new bytes"
    assert result["overwritten"] is True


def test_export_corrupted_copy_deletes_temp_and_fails(tmp_path, monkeypatch):
    source = _make_source(tmp_path)
    dest = tmp_path / "exports" / "dest.mp4"

    def corrupt_copy(src, dst):
        Path(dst).write_bytes(b"corrupted")

    monkeypatch.setattr(export_module, "_copy_file", corrupt_copy)
    with pytest.raises(ExportError) as excinfo:
        export_module.export(str(source), str(dest), target="local")
    assert "sha256 mismatch" in str(excinfo.value)
    assert not dest.exists()
    assert _part_files(dest.parent) == []


def test_export_share_offline_retries_then_fails_clearly(tmp_path, monkeypatch):
    source = _make_source(tmp_path)
    dest = tmp_path / "exports" / "dest.mp4"
    calls = []

    def offline_copy(src, dst):
        calls.append((src, dst))
        raise OSError("share offline")

    monkeypatch.setattr(export_module, "_copy_file", offline_copy)
    with pytest.raises(ExportError) as excinfo:
        export_module.export(str(source), str(dest), target="share", retries=2, retry_delay=0.0)
    assert len(calls) == 3
    assert "failed after 3 attempt(s)" in str(excinfo.value)
    assert "share offline" in str(excinfo.value)
    assert not dest.exists()
    assert _part_files(dest.parent) == []


def test_export_writes_render_json_sidecar(tmp_path):
    source = _make_source(tmp_path)
    sidecar = source.with_name(source.name + ".render.json")
    sidecar.write_text('{"render": true}', encoding="utf-8")
    dest = tmp_path / "exports" / "dest.mp4"
    result = export_module.export(str(source), str(dest), target="local")
    expected = dest.with_name(dest.name + ".render.json")
    assert expected.read_bytes() == sidecar.read_bytes()
    assert result["render_json"] == str(expected)
    assert _part_files(dest.parent) == []


def test_export_gdrive_missing_folder_fails(tmp_path):
    source = _make_source(tmp_path)
    dest = tmp_path / "exports" / "missing drive folder" / "dest.mp4"
    with pytest.raises(ExportError) as excinfo:
        export_module.export(str(source), str(dest), target="gdrive")
    assert "Google Drive sync folder" in str(excinfo.value)
    assert not dest.exists()


def test_export_gdrive_partial_name_conflict_waits_then_fails(tmp_path):
    source = _make_source(tmp_path)
    folder = tmp_path / "exports"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "dest.mp4"
    conflict = folder / (dest.name + ".part-deadbeef")
    conflict.write_bytes(b"partial")
    with pytest.raises(ExportError) as excinfo:
        export_module.export(str(source), str(dest), target="gdrive", retries=1, retry_delay=0.0)
    assert "partial-name conflict" in str(excinfo.value)
    assert not dest.exists()
    conflict.unlink()
    result = export_module.export(str(source), str(dest), target="gdrive", retries=1, retry_delay=0.0)
    assert dest.read_bytes() == source.read_bytes()
    assert result["dest"] == str(dest)


def test_export_gdrive_folder_with_spaces_succeeds(tmp_path):
    source = tmp_path / "out file.mp4"
    source.write_bytes(b"spaced bytes")
    folder = tmp_path / "exports" / "My Drive exports"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "out file.mp4"
    result = export_module.export(str(source), str(dest), target="gdrive")
    assert dest.read_bytes() == source.read_bytes()
    assert result["target"] == "gdrive"


def test_export_job_id_resolves_output_path_and_unknown_job_fails(tmp_path, monkeypatch):
    source = _make_source(tmp_path)

    def get_job(job_id):
        if job_id == "job-abc123":
            return SimpleNamespace(output={"output_path": str(source)})
        return None

    monkeypatch.setattr(
        export_module, "_load_jobs_module",
        lambda: SimpleNamespace(get_job=get_job),
    )
    dest = tmp_path / "exports" / "dest.mp4"
    result = export_module.export("job-abc123", str(dest), target="local")
    assert dest.read_bytes() == source.read_bytes()
    assert result["source"] == str(source)
    with pytest.raises(ExportError) as excinfo:
        export_module.export("job-missing", str(tmp_path / "exports" / "other.mp4"), target="local")
    assert "job_id" in str(excinfo.value)


def test_export_unknown_target_lists_valid_targets(tmp_path):
    source = _make_source(tmp_path)
    with pytest.raises(ExportError) as excinfo:
        export_module.export(str(source), str(tmp_path / "exports" / "dest.mp4"), target="ftp")
    message = str(excinfo.value)
    assert "ftp" in message
    assert "local" in message and "share" in message and "gdrive" in message


def test_within_roots_accepts_unc_path_with_spaces():
    assert export_module._within_roots(
        r"\\server\share\dir with spaces\out.mp4",
        [r"\\server\share\dir with spaces"],
    ) is True
    assert export_module._within_roots(
        r"C:\temp\out.mp4",
        [r"\\server\share\dir with spaces"],
    ) is False


def test_mcp_tools_io_registers_export_with_dry_run_and_handler(tmp_path):
    import mcp.tools
    import mcp.tools_io

    registry = mcp.tools._ToolRegistry()
    mcp.tools_io.register(registry)
    assert "export" in registry.tools
    schema, handler = registry.tools["export"]
    assert schema["properties"]["dry_run"]["type"] == "boolean"

    source = _make_source(tmp_path)
    dest = tmp_path / "exports" / "dest.mp4"
    dry = handler({"source": str(source), "dest": str(dest), "dry_run": True})
    assert dry["result"]["dry_run"] is True
    assert not dest.exists()

    real = handler({"source": str(source), "dest": str(dest), "dry_run": False})
    assert dest.read_bytes() == source.read_bytes()
    assert real["result"]["dest"] == str(dest)
    assert real["result"]["sha256"] == _sha256(source)
