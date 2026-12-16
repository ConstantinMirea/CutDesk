import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from captions.burn import PUBLIC_PLACEHOLDER_STYLE, build_burn_filter_graph, load_caption_style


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


def test_build_burn_filter_graph_safe_zone(tmp_path):
    style = {"font": str(tmp_path / "fonts" / "Anton-Regular.ttf"), "uppercase": True, "fill": "#ffffff", "outline_width": 7, "highlight": "#ffd400", "backdrop": {"opacity": 0.6}, "text": "hello world"}
    graph = build_burn_filter_graph(style, width=1080, height=1920)
    escaped_font = style["font"].replace("\\", "\\\\").replace(":", "\\:")
    assert f"fontfile='{escaped_font}'" in graph
    assert "borderw=7" in graph
    assert "text='HELLO WORLD'" in graph
    assert "y=h*0.72" in graph
