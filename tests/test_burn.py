from __future__ import annotations

from pathlib import Path
import json
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from captions.burn import PUBLIC_PLACEHOLDER_STYLE, build_burn_filter_graph, load_caption_style


def test_load_caption_style_from_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "brand.json"
    suggestion = {
        "font": "fonts/Anton-Regular.ttf",
        "uppercase": True,
        "fill": "#ffffff",
        "outline": {"color": "#000000", "width": 7},
        "highlight": "#ffd400",
        "backdrop": {"color": "#000000", "opacity": 0.6},
    }
    manifest.write_text(json.dumps({"captions": {"suggestion": suggestion}}), encoding="utf-8")

    style = load_caption_style(manifest)

    for key, value in suggestion.items():
        assert style[key] == value
    assert style["fontfile"] == (tmp_path / "fonts" / "Anton-Regular.ttf").as_posix()


def test_load_caption_style_placeholder_fallback(tmp_path: Path) -> None:
    assert load_caption_style(tmp_path / "missing-brand.json") == PUBLIC_PLACEHOLDER_STYLE


def test_build_burn_filter_graph_safe_zone(tmp_path: Path) -> None:
    fontfile = tmp_path / "fonts" / "Anton-Regular.ttf"
    style = {
        "fontfile": fontfile.as_posix(),
        "uppercase": True,
        "fill": "#ffffff",
        "outline": {"color": "#000000", "width": 7},
        "highlight": "#ffd400",
        "backdrop": {"color": "#000000", "opacity": 0.6},
    }

    graph = build_burn_filter_graph(style, width=1080, height=1920)

    escaped_fontfile = fontfile.as_posix().replace(":", "\\:")
    assert f"fontfile='{escaped_fontfile}'" in graph
    assert "borderw=7" in graph
    assert "text='CAPTION'" in graph
    assert "y=h*0.72-text_h" in graph
