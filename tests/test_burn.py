import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine.config as engine_config
from captions.burn import (
    PUBLIC_PLACEHOLDER_STYLE,
    build_ass,
    build_burn_filter_graph,
    load_caption_style,
    resolve_manifest_path,
)
from captions.whisper import group_cues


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


def test_resolve_manifest_path_uses_config_local(tmp_path, _brand_manifest_config):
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


def _dialogues(script):
    return [line for line in script.splitlines() if line.startswith("Dialogue: 0,")]


def test_build_ass_three_back_to_back_clips_never_mix_words():
    words = [
        {"text": "one", "start": 0.0, "end": 0.3, "src_clip_id": "c1"},
        {"text": "two", "start": 0.3, "end": 0.6, "src_clip_id": "c1"},
        {"text": "three", "start": 0.6, "end": 0.9, "src_clip_id": "c2"},
        {"text": "four", "start": 0.9, "end": 1.2, "src_clip_id": "c2"},
        {"text": "five", "start": 1.2, "end": 1.5, "src_clip_id": "c3"},
        {"text": "six", "start": 1.5, "end": 1.8, "src_clip_id": "c3"},
    ]
    dialogues = _dialogues(build_ass(words, {}))
    assert len(dialogues) == 3
    assert "ONE" in dialogues[0] and "TWO" in dialogues[0] and "THREE" not in dialogues[0]
    assert "THREE" in dialogues[1] and "FOUR" in dialogues[1] and "ONE" not in dialogues[1]
    assert "FIVE" in dialogues[2] and "SIX" in dialogues[2] and "FOUR" not in dialogues[2]


def test_build_ass_same_asset_ref_under_two_clip_ids_breaks():
    words = [
        {"text": "first", "start": 0.0, "end": 0.3, "src_asset_ref": "a1", "src_clip_id": "c1"},
        {"text": "second", "start": 0.3, "end": 0.6, "src_asset_ref": "a1", "src_clip_id": "c2"},
    ]
    dialogues = _dialogues(build_ass(words, {}))
    assert len(dialogues) == 2
    assert "FIRST" in dialogues[0] and "SECOND" not in dialogues[0]
    assert "SECOND" in dialogues[1] and "FIRST" not in dialogues[1]


def test_build_ass_legacy_wordset_breaks_on_source_time_jump():
    words = [
        {"text": "alpha", "start": 0.0, "end": 0.4, "src_asset_ref": "a1", "src_start": 5.0, "src_end": 5.4},
        {"text": "beta", "start": 0.5, "end": 0.9, "src_asset_ref": "a1", "src_start": 0.1, "src_end": 0.5},
    ]
    dialogues = _dialogues(build_ass(words, {}))
    assert len(dialogues) == 2
    assert "ALPHA" in dialogues[0] and "BETA" not in dialogues[0]
    assert "BETA" in dialogues[1] and "ALPHA" not in dialogues[1]


def test_build_ass_one_clip_matches_pre_change_grouping():
    words = [
        {"text": "hello", "start": 1.2, "end": 1.5},
        {"text": "world", "start": 1.6, "end": 2.0},
    ]
    script = build_ass(words, {"uppercase": True})
    expected = []
    for cue in group_cues(words, uppercase=True):
        expected.append("Dialogue: 0,0:00:01.20,0:00:02.00,Captions,,0,0,0,,HELLO WORLD")
    assert _dialogues(script) == expected


def test_build_ass_output_path_gets_clip_break(tmp_path):
    words = [
        {"text": "one", "start": 0.0, "end": 0.3, "src_clip_id": "c1"},
        {"text": "two", "start": 0.3, "end": 0.6, "src_clip_id": "c2"},
    ]
    out = tmp_path / "captions.ass"
    script = build_ass(words, {}, output_path=out)
    assert out.read_text(encoding="utf-8") == script
    assert len(_dialogues(out.read_text(encoding="utf-8"))) == 2
