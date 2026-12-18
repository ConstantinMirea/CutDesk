import sys
import warnings

import pytest

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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


def test_resolve_manifest_path_uses_config_local(tmp_path):
    config = tmp_path / "config.local.json"
    config.write_text('{"manifest_path": "brand/brand.json"}', encoding="utf-8")
    assert resolve_manifest_path(tmp_path) == tmp_path / "brand" / "brand.json"
    config.unlink()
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


def test_resolve_manifest_path_prefers_toml_brand_manifest(tmp_path):
    import engine.config

    engine.config.CONFIG_PATH = tmp_path / "config.toml"
    engine.config.LOCAL_CONFIG_PATH = tmp_path / "missing.toml"

    def _restore_cache():
        engine.config.CONFIG_PATH = engine.config.REPO_ROOT / "config.toml"
        engine.config.LOCAL_CONFIG_PATH = engine.config.REPO_ROOT / "config.local.toml"
        engine.config.reload()

    (tmp_path / "config.toml").write_text('brand_manifest = "brand/brand.json"\n', encoding="utf-8")
    engine.config.reload()
    try:
        assert resolve_manifest_path(tmp_path) == tmp_path / "brand" / "brand.json"
    finally:
        _restore_cache()


def test_resolve_manifest_path_local_json_fallback_warns(tmp_path):
    import engine.config

    engine.config.CONFIG_PATH = tmp_path / "config.toml"
    engine.config.LOCAL_CONFIG_PATH = tmp_path / "missing.toml"

    def _restore_cache():
        engine.config.CONFIG_PATH = engine.config.REPO_ROOT / "config.toml"
        engine.config.LOCAL_CONFIG_PATH = engine.config.REPO_ROOT / "config.local.toml"
        engine.config.reload()

    (tmp_path / "config.toml").write_text("[server]\nport = 8003\n", encoding="utf-8")
    (tmp_path / "config.local.json").write_text('{"manifest_path": "legacy/brand.json"}', encoding="utf-8")
    engine.config.reload()
    try:
        with pytest.warns(DeprecationWarning, match="deprecated"):
            assert resolve_manifest_path(tmp_path) == tmp_path / "legacy" / "brand.json"
    finally:
        _restore_cache()


def test_resolve_manifest_path_toml_wins_over_local_json(tmp_path):
    import engine.config

    engine.config.CONFIG_PATH = tmp_path / "config.toml"
    engine.config.LOCAL_CONFIG_PATH = tmp_path / "missing.toml"

    def _restore_cache():
        engine.config.CONFIG_PATH = engine.config.REPO_ROOT / "config.toml"
        engine.config.LOCAL_CONFIG_PATH = engine.config.REPO_ROOT / "config.local.toml"
        engine.config.reload()

    (tmp_path / "config.toml").write_text('brand_manifest = "brand/brand.json"\n', encoding="utf-8")
    (tmp_path / "config.local.json").write_text('{"manifest_path": "legacy/brand.json"}', encoding="utf-8")
    engine.config.reload()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert resolve_manifest_path(tmp_path) == tmp_path / "brand" / "brand.json"
        assert caught == []
    finally:
        _restore_cache()
