"""A1751: hermetic tests for engine.export and cutdesk_mcp.tools_io (tmp_path only)."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.config as engine_config
import engine.export as export_module
from engine.export import ExportError, _within_roots, export


@pytest.fixture(autouse=True)
def _isolated_export_config(monkeypatch, tmp_path):
    original_config_path = engine_config.CONFIG_PATH
    original_local_config_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    exports_root = tmp_path / "exports"
    exports_root.mkdir()
    (tmp_path / "config.toml").write_text(
        "[paths]\n"
        f"export_roots = ['{exports_root}']\n",
        encoding="utf-8",
    )
    engine_config.reload()
    try:
        yield tmp_path
    finally:
        engine_config.CONFIG_PATH = original_config_path
        engine_config.LOCAL_CONFIG_PATH = original_local_config_path
        engine_config.reload()


def _source(tmp_path, name="in.mp4", data=b"video-bytes"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_export_local_copies_file_and_verifies_sha(tmp_path):
    source = _source(tmp_path)
    dest = tmp_path / "exports" / "dest.mp4"
    result = export(source, dest)
    assert dest.read_bytes() == b"video-bytes"
    assert result["sha256"] == _sha(source)
    assert result["dest"] == str(dest)
    assert result["overwritten"] is False
    assert not list((tmp_path / "exports").glob("*.part-*"))


def test_export_rejects_dest_outside_export_roots(tmp_path):
    source = _source(tmp_path)
    dest = tmp_path / "outside" / "dest.mp4"
    with pytest.raises(ExportError) as excinfo:
        export(source, dest)
    assert "export_roots" in str(excinfo.value)
    assert str(dest) in str(excinfo.value)
    assert not dest.exists()


def test_export_existing_destination_without_overwrite_lists_file(tmp_path):
    source = _source(tmp_path)
    dest = tmp_path / "exports" / "dest.mp4"
    dest.write_bytes(b"old-bytes")
    with pytest.raises(ExportError) as excinfo:
        export(source, dest)
    assert str(dest) in str(excinfo.value)
    assert dest.read_bytes() == b"old-bytes"


def test_export_overwrite_true_replaces_existing_file(tmp_path):
    source = _source(tmp_path)
    dest = tmp_path / "exports" / "dest.mp4"
    dest.write_bytes(b"old-bytes")
    result = export(source, dest, overwrite=True)
    assert dest.read_bytes() == b"video-bytes"
    assert result["overwritten"] is True


def test_export_corrupted_copy_deletes_temp_and_fails(tmp_path, monkeypatch):
    source = _source(tmp_path)
    dest = tmp_path / "exports" / "dest.mp4"

    def corrupt(src, dst):
        Path(dst).write_bytes(b"corrupted")

    monkeypatch.setattr(export_module, "_copy_file", corrupt)
    with pytest.raises(ExportError) as excinfo:
        export(source, dest)
    assert "sha256 mismatch" in str(excinfo.value)
    assert not dest.exists()
    assert not list((tmp_path / "exports").glob("*.part-*"))


def test_export_share_offline_retries_then_fails_clearly(tmp_path, monkeypatch):
    source = _source(tmp_path)
    dest = tmp_path / "exports" / "dest.mp4"
    calls = []

    def offline(src, dst):
        calls.append((src, dst))
        raise OSError("share offline")

    monkeypatch.setattr(export_module, "_copy_file", offline)
    with pytest.raises(ExportError) as excinfo:
        export(source, dest, target="share", retries=2, retry_delay=0.0)
    assert len(calls) == 3
    assert "failed after 3 attempt(s)" in str(excinfo.value)
    assert "share offline" in str(excinfo.value)
    assert not dest.exists()
    assert not list((tmp_path / "exports").glob("*.part-*"))


def test_export_writes_render_json_sidecar(tmp_path):
    source = _source(tmp_path)
    sidecar = source.with_name(source.name + ".render.json")
    sidecar.write_text('{"preset": "test"}', encoding="utf-8")
    dest = tmp_path / "exports" / "dest.mp4"
    result = export(source, dest)
    expected = dest.with_name(dest.name + ".render.json")
    assert result["render_json"] == str(expected)
    assert expected.read_text(encoding="utf-8") == '{"preset": "test"}'


def test_export_gdrive_missing_folder_fails(tmp_path):
    source = _source(tmp_path)
    dest = tmp_path / "exports" / "no-such-drive" / "dest.mp4"
    with pytest.raises(ExportError) as excinfo:
        export(source, dest, target="gdrive")
    assert "Google Drive sync folder" in str(excinfo.value)
    assert not dest.exists()


def test_export_gdrive_partial_name_conflict_waits_then_fails(tmp_path):
    source = _source(tmp_path)
    folder = tmp_path / "exports" / "drive"
    folder.mkdir()
    dest = folder / "dest.mp4"
    conflict = folder / "dest.mp4.part-deadbeef"
    conflict.write_bytes(b"partial")
    with pytest.raises(ExportError) as excinfo:
        export(source, dest, target="gdrive", retries=1, retry_delay=0.0)
    assert "partial-name conflict" in str(excinfo.value)
    conflict.unlink()
    result = export(source, dest, target="gdrive", retries=1, retry_delay=0.0)
    assert dest.read_bytes() == b"video-bytes"
    assert result["target"] == "gdrive"


def test_export_gdrive_folder_with_spaces_succeeds(tmp_path):
    folder = tmp_path / "exports" / "My Drive exports"
    folder.mkdir()
    source = _source(tmp_path, name="out file.mp4")
    dest = folder / "out file.mp4"
    result = export(source, dest, target="gdrive")
    assert dest.read_bytes() == b"video-bytes"
    assert result["dest"] == str(dest)


def test_export_job_id_resolves_output_path_and_unknown_job_fails(tmp_path, monkeypatch):
    source = _source(tmp_path)

    def get_job(job_id):
        if job_id == "job-abc123":
            return SimpleNamespace(output={"output_path": str(source)})
        return None

    monkeypatch.setattr(
        export_module, "_load_jobs_module", lambda: SimpleNamespace(get_job=get_job)
    )
    dest = tmp_path / "exports" / "from-job.mp4"
    result = export("job-abc123", dest)
    assert dest.read_bytes() == b"video-bytes"
    assert result["source"] == str(source)
    with pytest.raises(ExportError) as excinfo:
        export("job-missing", tmp_path / "exports" / "other.mp4")
    assert "job_id" in str(excinfo.value)


def test_export_unknown_target_lists_valid_targets(tmp_path):
    source = _source(tmp_path)
    with pytest.raises(ExportError) as excinfo:
        export(source, tmp_path / "exports" / "dest.mp4", target="ftp")
    message = str(excinfo.value)
    assert "local" in message and "share" in message and "gdrive" in message


def test_within_roots_accepts_unc_path_with_spaces():
    assert _within_roots(
        r"\\server\share\dir with spaces\out.mp4",
        [r"\\server\share\dir with spaces"],
    )
    assert not _within_roots(r"C:\temp\out.mp4", [r"\\server\share\dir with spaces"])


def test_mcp_tools_io_registers_export_with_dry_run_and_handler(tmp_path):
    import cutdesk_mcp.tools
    import cutdesk_mcp.tools_io

    registry = cutdesk_mcp.tools._ToolRegistry()
    cutdesk_mcp.tools_io.register(registry)
    assert "export" in registry.tools
    schema, handler = registry.tools["export"]
    assert "dry_run" in schema["properties"]
    source = _source(tmp_path)
    dest = tmp_path / "exports" / "mcp-dest.mp4"
    dry = handler({"source": str(source), "dest": str(dest), "dry_run": True})
    assert dry["result"]["dry_run"] is True
    assert not dest.exists()
    real = handler({"source": str(source), "dest": str(dest), "dry_run": False})
    assert dest.read_bytes() == b"video-bytes"
    assert real["result"]["dest"] == str(dest)
