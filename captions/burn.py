"""Generate ffmpeg drawtext filters for branded, vertical-video captions."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any


PUBLIC_PLACEHOLDER_STYLE: dict[str, Any] = {
    "font": "fonts/Anton-Regular.ttf",
    "uppercase": True,
    "fill": "#ffffff",
    "outline_width": 7,
    "outline_color": "#000000",
    "highlight": "#ffd400",
    "backdrop": {"color": "#000000", "opacity": 0.60},
    # A1778: no hardcoded caption text - every caption line carries timed
    # transcript text (group_cues cue text / build_ass Dialogue lines).
    "text": "",
}


def resolve_manifest_path(repo_root: Path | None = None) -> Path:
    """Resolve the brand manifest path.

    A1728 source order: the unified config (``engine.config``'s top-level
    ``brand_manifest`` value, relative values resolved against ``repo_root``)
    wins; otherwise the placeholder ``brand-kits/pc-flipper/brand.json`` is
    returned. A1778 removed the ``config.local.json`` fallback entirely.
    """
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    placeholder = Path("brand-kits") / "pc-flipper" / "brand.json"

    from engine import config as engine_config

    brand_manifest = engine_config.brand_manifest_path()
    if brand_manifest is not None:
        value = Path(str(brand_manifest))
        return value if value.is_absolute() else root / value

    # A1778: config.local.json is no longer read; the placeholder is returned.
    return placeholder


def load_caption_style(manifest_path: str | Path | None = None) -> dict[str, Any]:
    """Load the brand caption style without copying private brand assets locally.

    Accepts the brand.json schema keys ``color`` (fill), ``highlight_color``
    (highlight), ``outline`` (string outline colour) and ``backdrop`` (string
    box colour) alongside the existing ``captions.suggestion`` style with
    fill/highlight/outline_width/backdrop dict. A missing or unreadable
    manifest returns ``PUBLIC_PLACEHOLDER_STYLE``.
    """
    path = resolve_manifest_path() if manifest_path is None else Path(manifest_path)
    try:
        with path.open(encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
    except (OSError, ValueError, KeyError, TypeError):
        return PUBLIC_PLACEHOLDER_STYLE

    suggestion = manifest.get("captions", {}).get("suggestion", {}) if isinstance(manifest, dict) else {}
    result = dict(suggestion)

    # Flat brand.json schema keys map onto the style vocabulary.
    if isinstance(manifest.get("color"), str):
        result["fill"] = manifest["color"]
    if isinstance(manifest.get("highlight_color"), str):
        result["highlight"] = manifest["highlight_color"]
    if isinstance(manifest.get("outline"), str):
        result["outline_color"] = manifest["outline"]
    if isinstance(manifest.get("backdrop"), str):
        result["backdrop"] = {"color": manifest["backdrop"], "opacity": 0.60}

    # A1778: the brand fonts folder holds the caption font referenced by
    # ``fonts.display_captions.file`` when the manifest carries that key.
    fonts_table = manifest.get("fonts", {}) if isinstance(manifest, dict) else {}
    if not isinstance(fonts_table, dict):
        fonts_table = {}
    display_entry = fonts_table.get("display_captions")
    display_font = display_entry.get("file") if isinstance(display_entry, dict) else None
    candidate = result.get("font")
    if isinstance(candidate, str) and candidate.strip():
        for entry in fonts_table.values():
            if not isinstance(entry, dict):
                continue
            family = entry.get("family")
            entry_file = entry.get("file")
            if (isinstance(family, str) and isinstance(entry_file, str) and entry_file
                    and family.strip().lower() == candidate.strip().lower()):
                result["font"] = entry_file
                break
    if result.get("font"):
        font = result["font"]
    elif isinstance(display_font, str) and display_font:
        font = display_font
    else:
        font = PUBLIC_PLACEHOLDER_STYLE["font"]
    font_path = Path(str(font))
    result["font"] = str(font_path if font_path.is_absolute() else path.parent / font_path)
    return result


def _escape_drawtext(value: str) -> str:
    return value.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _ass_color(hex_color: Any, default: str = "&H00000000") -> str:
    """Convert #rgb / #rrggbb (or &HAABBGGRR) to an ASS &HAABBGGRR colour."""
    value = str(hex_color).strip()
    if value.upper().startswith("&H"):
        return value.upper()
    if not value.startswith("#") or len(value) not in (4, 7):
        return default
    digits = value.lstrip("#")
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    red, green, blue = digits[0:2], digits[2:4], digits[4:6]
    return "&H00{}{}{}".format(blue, green, red).upper()


def _ass_timestamp(seconds: float) -> str:
    """ASS time H:MM:SS.cc (centiseconds)."""
    total_centiseconds = round(float(seconds) * 100)
    hours, remainder = divmod(total_centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    whole_seconds, centiseconds = divmod(remainder, 100)
    return "{}:{:02}:{:02}.{:02}".format(hours, minutes, whole_seconds, centiseconds)


def build_burn_filter_graph(style: dict[str, Any], width: int = 1080, height: int = 1920) -> str:
    """Build a two-line-max, lower-middle caption graph outside platform UI space."""
    fontfile = _escape_drawtext(str(style.get("font", PUBLIC_PLACEHOLDER_STYLE["font"])))
    fill = style.get("fill", PUBLIC_PLACEHOLDER_STYLE["fill"])
    outline_width = int(style.get("outline_width", 7))
    outline_color = style.get("outline_color", "#000000")
    text = str(style.get("text", PUBLIC_PLACEHOLDER_STYLE["text"]))
    if style.get("uppercase", True):
        text = text.upper()
    escaped_text = _escape_drawtext(text)
    # h*0.72 remains safely above the start of the lower 20% UI exclusion zone.
    y = "h*0.72"
    drawtext = (
        f"drawtext=fontfile='{fontfile}':text='{escaped_text}':fontcolor={fill}:"
        f"bordercolor={outline_color}:borderw={outline_width}:fontsize={max(32, width // 18)}:"
        f"x=(w-text_w)/2:y={y}:line_spacing=8"
    )
    backdrop = style.get("backdrop")
    filters: list[str] = []
    if isinstance(backdrop, dict):
        color = backdrop.get("color", "#000000")
        opacity = float(backdrop.get("opacity", 0.60))
        filters.append(f"drawbox=x=0:y=h*0.66:w=w:h=h*0.14:color={color}@{opacity:.2f}:t=fill")
    if style.get("highlight"):
        # A transparent highlight-colour box preserves the colour in the graph
        # for word-level karaoke overlays without changing the white base cue.
        drawtext += f":box=1:boxcolor={style['highlight']}@0.0"
    filters.append(drawtext)
    return ",".join(filters)


def _font_family(path: Path) -> str:
    """The family name inside a TrueType/OpenType file, or "" when it cannot be read."""
    try:
        data = path.read_bytes()
        tables = struct.unpack_from(">H", data, 4)[0]
        offset = next(struct.unpack_from(">L", data, 12 + 16 * i + 8)[0]
                      for i in range(tables) if data[12 + 16 * i:16 + 16 * i] == b"name")
        count, strings = struct.unpack_from(">HH", data, offset + 2)
        for i in range(count):
            platform, _enc, _lang, name_id, length, start = struct.unpack_from(">6H", data, offset + 6 + 12 * i)
            if name_id == 1:
                raw = data[offset + strings + start:offset + strings + start + length]
                return raw.decode("utf-16-be" if platform in (0, 3) else "latin-1").strip()
    except (OSError, struct.error, StopIteration, UnicodeDecodeError):
        pass
    return ""


def _word_clip_keys(words: list[dict[str, Any]]) -> list[Any]:
    """Return a parallel list of clip identities for *words*.

    ``src_clip_id`` is authoritative when present. Without it, a word whose
    ``src_asset_ref`` changed, or whose ``src_start`` goes backwards
    (``src_start < previous word's src_end``) while timeline ``start``
    advances, starts a new fallback run keyed by ``(src_asset_ref, run)``.
    Words with no clip/source fields at all share one key.
    """
    keys: list[Any] = []
    previous: dict[str, Any] | None = None
    fallback_run = 0
    for word in words or []:
        if not isinstance(word, dict):
            keys.append(("single", None))
            previous = None
            continue
        if word.get("src_clip_id") is not None:
            keys.append(("clip", word.get("src_clip_id")))
        elif (word.get("src_asset_ref") is not None or word.get("src_start") is not None
              or word.get("src_end") is not None):
            changed = False
            if previous is not None:
                if previous.get("src_clip_id") is not None:
                    changed = True
                elif (word.get("src_asset_ref") is not None
                      and previous.get("src_asset_ref") is not None
                      and word.get("src_asset_ref") != previous.get("src_asset_ref")):
                    changed = True
                else:
                    try:
                        src_start = float(word["src_start"])
                        prev_src_end = float(previous["src_end"])
                        start = float(word["start"])
                        prev_start = float(previous["start"])
                    except (KeyError, TypeError, ValueError):
                        pass
                    else:
                        if src_start < prev_src_end and start > prev_start:
                            changed = True
            if changed:
                fallback_run += 1
            keys.append(("fallback", word.get("src_asset_ref"), fallback_run))
        else:
            keys.append(("single", None))
        previous = word
    return keys


def build_ass(words: list[dict[str, Any]], style: dict[str, Any], width: int = 1080,
              height: int = 1920, output_path: str | Path | None = None) -> str:
    """Write a timed ASS subtitle script; every Dialogue line is transcript text.

    The caption block sits in the h*0.72 lower-middle safe zone (MarginV =
    round(height * 0.28)), clear of the bottom 20% UI zone. The brand font is
    resolved from ``style['font']`` and its folder is named in a ``fontsdir``
    comment line; the font name is the family inside the font file ("Anton", not "Anton-Regular": libass does not
    find a font by its file name), or the file stem when the file cannot be read.
    """
    from captions.whisper import group_cues

    style = style or {}
    font_path = Path(str(style.get("font", PUBLIC_PLACEHOLDER_STYLE["font"])))
    font_name = _font_family(font_path) or font_path.stem or PUBLIC_PLACEHOLDER_STYLE["font"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
    fill = style.get("fill", PUBLIC_PLACEHOLDER_STYLE["fill"])
    outline_color = style.get("outline_color", "#000000")
    outline_width = int(style.get("outline_width", 7))
    backdrop = style.get("backdrop")
    if not isinstance(backdrop, dict):
        backdrop = {"color": "#000000", "opacity": 0.60}
    opacity = float(backdrop.get("opacity", 0.60))
    # ASS alpha: fully opaque box is &H00; every step of 255 opacity.
    alpha = max(0, min(255, round((1.0 - opacity) * 255)))
    margin_v = round(height * 0.10) if width > height else round(height * 0.28)

    cues: list[dict[str, Any]] = []
    run: list[dict[str, Any]] = []
    run_key = object()
    for word, key in zip(words or [], _word_clip_keys(words or [])):
        if run and key != run_key:
            cues.extend(group_cues(run, uppercase=bool(style.get("uppercase", True))))
            run = []
        run_key = key
        run.append(word)
    if run:
        cues.extend(group_cues(run, uppercase=bool(style.get("uppercase", True))))
    uppercase = bool(style.get("uppercase", True))

    lines = [
        "[Script Info]",
        "Title: CutDesk captions",
        "ScriptType: v4.00+",
        "PlayResX: {}".format(width),
        "PlayResY: {}".format(height),
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Captions,{},{},{},&H00000000,{},{},0,0,0,0,100,100,0,0,3,{},0,2,"
        "60,60,{},1".format(
            font_name,
            max(32, min(width, height) // 18),
            _ass_color(fill, "&H00FFFFFF"),
            _ass_color(outline_color),
            "&H{}{}".format(
                "{0:02X}".format(alpha),
                _ass_color(str(backdrop.get("color", "#000000")), "&H00000000")[4:],
            ),
            outline_width,
            margin_v,
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        # fontsdir: the brand kit fonts folder holding the caption font.
        "; fontsdir: {}".format(font_path.parent),
    ]

    for cue in cues:
        start = float(cue["start"])
        end = float(cue["end"])
        cue_lines = cue["lines"] if isinstance(cue.get("lines"), list) and cue["lines"] \
            else [cue["text"]]
        # The caption text is the timed transcript text, cased by the style.
        text = "\\N".join(part.upper() if uppercase else part for part in cue_lines)
        lines.append("Dialogue: 0,{},{},Captions,,0,0,0,,{}".format(
            _ass_timestamp(start), _ass_timestamp(end), text))

    script = "\n".join(lines) + "\n"
    if output_path is not None:
        Path(output_path).write_text(script, encoding="utf-8")
    return script


def ass_colour(hex_colour: str) -> str:
    """Convert a ``#rrggbb`` colour to ASS ``&H00BBGGRR`` (uppercase)."""
    digits = str(hex_colour).strip().lstrip("#")
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return "&H00{}{}{}".format(digits[4:6], digits[2:4], digits[0:2]).upper()


def wrap_word_text(text: str, max_chars: int = 24) -> list[str]:
    """Wrap text into lines of at most ``max_chars`` characters.

    Words longer than ``max_chars`` are split into chunks; every character
    is kept, in order. Words are packed onto a line only when they fit.
    """
    if max_chars <= 0:
        return [str(text)]
    chunks: list[str] = []
    for word in str(text).split():
        if len(word) <= max_chars:
            chunks.append(word)
        else:
            chunks.extend(word[i:i + max_chars] for i in range(0, len(word), max_chars))
    lines: list[str] = []
    current = ""
    for chunk in chunks:
        if not current:
            current = chunk
        elif len(current) + 1 + len(chunk) <= max_chars:
            current = "{} {}".format(current, chunk)
        else:
            lines.append(current)
            current = chunk
    if current or not lines:
        lines.append(current)
    return lines


def stabilize_word_durations(words: list[dict[str, Any]], min_seconds: float = 0.30, floor_seconds: float = 0.06) -> list[dict[str, Any]]:
    """Return copies of *words* with short durations raised to a readable floor.

    Zero-duration words keep the 60 ms floor; positive durations shorter than
    ``min_seconds`` extend to ``start + min_seconds`` unless the next word
    starts sooner, in which case they clamp to that next start. Longer words
    and non-dict entries are left unchanged. The input list is not mutated.
    """
    stabilized: list[dict[str, Any]] = []
    for index, word in enumerate(words or []):
        if not isinstance(word, dict):
            stabilized.append(word)  # type: ignore[arg-type]
            continue
        copied = dict(word)
        try:
            start = float(copied["start"])
            end = float(copied["end"])
        except (KeyError, TypeError, ValueError):
            stabilized.append(copied)
            continue
        if end <= start:
            end = start + floor_seconds
        elif end - start < min_seconds:
            target = start + min_seconds
            following = words[index + 1] if index + 1 < len(words) else None
            if isinstance(following, dict):
                try:
                    next_start = float(following["start"])
                except (KeyError, TypeError, ValueError):
                    next_start = None
                if next_start is not None and next_start > start:
                    target = min(target, next_start)
            end = target
        copied["start"] = start
        copied["end"] = end
        stabilized.append(copied)
    return stabilized


def build_karaoke_ass(style: dict[str, Any], words: list[dict[str, Any]], width: int = 1080,
                      height: int = 1920) -> str:
    """Build a complete ASS v4.00+ karaoke script from word timings."""
    style = style or {}
    mode = str(style.get("caption_mode", "karaoke"))
    uppercase = bool(style.get("uppercase", True))
    font_path = Path(str(style.get("font", PUBLIC_PLACEHOLDER_STYLE["font"])))
    font_name = _font_family(font_path) or font_path.stem or PUBLIC_PLACEHOLDER_STYLE["font"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
    fill = style.get("fill", PUBLIC_PLACEHOLDER_STYLE["fill"])
    highlight = style.get("highlight", PUBLIC_PLACEHOLDER_STYLE["highlight"])
    outline_color = style.get("outline_color", "#000000")
    outline_width = int(style.get("outline_width", 7))
    margin_v = round(height * 0.10) if width > height else round(height * 0.20)

    lines = [
        "[Script Info]",
        "Title: CutDesk captions",
        "ScriptType: v4.00+",
        "PlayResX: {}".format(width),
        "PlayResY: {}".format(height),
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Caption,{},{},{},{},{},&H64000000,0,0,0,0,100,100,0,0,3,{},0,2,"
        "60,60,{},1".format(
            font_name,
            max(32, min(width, height) // 18),
            ass_colour(str(fill)),
            ass_colour(str(highlight)),
            ass_colour(str(outline_color)),
            outline_width,
            margin_v,
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        "; fontsdir: {}".format(font_path.parent),
    ]

    # Group consecutive words into cues; a gap over 0.6s or a clip change opens a new cue.
    words = stabilize_word_durations(words or [])
    clip_keys = _word_clip_keys(words)
    cues: list[list[dict[str, Any]]] = []
    previous_end: float | None = None
    previous_clip_key = None
    for word, clip_key in zip(words, clip_keys):
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        start = float(word["start"])
        end = float(word["end"])
        if cues and previous_end is not None and (start - previous_end > 0.6 or clip_key != previous_clip_key):
            cues.append([])
        if not cues:
            cues.append([])
        cue_word = {"text": text, "start": start, "end": end,
                    "src_clip_id": word.get("src_clip_id"), "_clip_key": clip_key}
        if word.get("src_asset_ref") is not None:
            cue_word["src_asset_ref"] = word["src_asset_ref"]
        if word.get("src_start") is not None:
            cue_word["src_start"] = word["src_start"]
        if word.get("src_end") is not None:
            cue_word["src_end"] = word["src_end"]
        cues[-1].append(cue_word)
        previous_end = end
        previous_clip_key = clip_key

    for cue in cues:
        cue_start = float(cue[0]["start"])
        last = cue[-1]
        cue_end = max(float(last["end"]), float(last["start"]) + 0.06)
        if mode == "static":
            joined = " ".join(word["text"].upper() if uppercase else word["text"] for word in cue)
            text = "\\N".join(wrap_word_text(joined, 24))
        else:
            tag_name = "kf" if mode == "word-pop" else "k"
            parts: list[str] = []
            visible = 0
            for word in cue:
                word_text = word["text"].upper() if uppercase else word["text"]
                start = float(word["start"])
                effective_end = float(word["end"])
                cs = max(6, int(round((effective_end - start) * 100)))
                chunks = wrap_word_text(word_text, 24)
                chunk_specs: list[tuple[str, int, bool]] = []
                if len(chunks) == 1:
                    chunk_specs.append((chunks[0], cs, False))
                else:
                    allocated = 0
                    for index, chunk in enumerate(chunks):
                        if index == len(chunks) - 1:
                            chunk_cs = cs - allocated
                        else:
                            chunk_cs = int(round(cs * len(chunk) / len(word_text)))
                            allocated += chunk_cs
                        chunk_specs.append((chunk, chunk_cs, index > 0))
                for chunk, chunk_cs, continuation in chunk_specs:
                    tagged = "{{\\{}{}}}{}".format(tag_name, chunk_cs, chunk)
                    if not parts:
                        parts.append(tagged)
                        visible = len(chunk)
                    elif continuation:
                        parts.append("\\N")
                        parts.append(tagged)
                        visible = len(chunk)
                    elif visible + 1 + len(chunk) <= 24:
                        parts.append(" ")
                        parts.append(tagged)
                        visible += 1 + len(chunk)
                    else:
                        parts.append("\\N")
                        parts.append(tagged)
                        visible = len(chunk)
            text = "".join(parts)
        lines.append("Dialogue: 0,{},{},Caption,,0,0,0,,{}".format(
            _ass_timestamp(cue_start), _ass_timestamp(cue_end), text))

    return "\n".join(lines) + "\n"
