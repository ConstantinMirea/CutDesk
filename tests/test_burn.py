import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.config as engine_config
from captions.burn import (
    PUBLIC_PLACEHOLDER_STYLE,
    build_burn_filter_graph,
    load_caption_style,
    resolve_manifest_path,
)


def test_load_caption_style_from_manifest(tmp_path):
    manifest = tmp_path / "brand.json"
    manifest.write_text('''{"captions": {"suggestion": {"font": "fonts/Anton-Regular.ttf", "uppercase": true, "fill": "#ffffff", "outline_width": 7, "highlight": "#ffd400", "backdrop": {"opacity": 0.6}}}}''')
    style = load_caption_style(manifest)
    assert style["font"] == str(tmp_path / "fonts" / "Anton-Regular.ttf")
    assert style["uppercase"] is True
    assert style["fill"] == "#ffffff"
    assert style["outline_width"] == 7
    assert style["highlight"] == "#ffd400"
    assert style["backdrop"]["opacity"] == 0.6


def test_load_caption_style_placeholder_fallback(tmp_path):
    assert load_caption_style(tmp_path / "missing.json") is PUBLIC_PLACEHOLDER_STYLE


def test_resolve_manifest_path_uses_config_local_toml(tmp_path, _brand_manifest_config):
    (tmp_path / "config.local.toml").write_text('brand_manifest = "brand/brand.json"\n', encoding="utf-8")
    engine_config.reload()
    assert resolve_manifest_path(tmp_path) == tmp_path / "brand" / "brand.json"
    (tmp_path / "config.local.toml").unlink()
    engine_config.reload()
    placeholder = resolve_manifest_path(tmp_path)
    assert placeholder.parts == ("brand-kits", "pc-flipper", "brand.json")
    assert ":" not in str(placeholder) and "//" not in str(placeholder)


def test_build_burn_filter_graph_safe_zone(tmp_path):
    style = {"font": str(tmp_path / "fonts" / "Anton-Regular.ttf"), "uppercase": True, "fill": "#ffffff", "outline_width": 7, "highlight": "#ffd400", "backdrop": {"opacity": 0.6}, "text": "hello world"}
    graph = build_burn_filter_graph(style, width=1080, height=1920)
    escaped_font = style["font"].replace("\\", "\\\\").replace(":", "\\:")
    assert f"fontfile='{escaped_font}'" in graph
    assert "borderw=7" in graph
    assert "text='HELLO WORLD'" in graph
    assert "y=h*0.72" in graph


@pytest.fixture
def _brand_manifest_config(monkeypatch, tmp_path):
    """A1728: isolate the engine.config source in tmp_path and restore the
    module-level cache on teardown so later tests never observe a stale config."""
    original_config_path = engine_config.CONFIG_PATH
    original_local_config_path = engine_config.LOCAL_CONFIG_PATH
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    try:
        yield tmp_path
    finally:
        engine_config.CONFIG_PATH = original_config_path
        engine_config.LOCAL_CONFIG_PATH = original_local_config_path
        engine_config.reload()


def test_resolve_manifest_path_prefers_toml_brand_manifest(tmp_path, _brand_manifest_config):
    (tmp_path / "config.toml").write_text('brand_manifest = "brand/brand.json"\n', encoding="utf-8")
    engine_config.reload()
    assert resolve_manifest_path(tmp_path) == tmp_path / "brand" / "brand.json"


def test_resolve_manifest_path_ignores_config_local_json(tmp_path, _brand_manifest_config):
    # A1778: the legacy config.local.json source is gone; the placeholder wins.
    (tmp_path / "config.local.json").write_text('{"manifest_path": "brand/brand.json"}', encoding="utf-8")
    engine_config.reload()
    placeholder = resolve_manifest_path(tmp_path)
    assert placeholder.parts == ("brand-kits", "pc-flipper", "brand.json")


def test_resolve_manifest_path_placeholder_without_any_config(tmp_path, _brand_manifest_config):
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    engine_config.reload()
    placeholder = resolve_manifest_path(tmp_path)
    assert placeholder.parts == ("brand-kits", "pc-flipper", "brand.json")
