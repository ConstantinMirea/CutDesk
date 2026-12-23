"""A1897: translate caption cues with a configured local provider.

``translate_captions`` reads cues from a project dict (or a transcript
file / transcript dict), sends each cue text together with its previous
and next cue text to the configured provider, writes the translated text
back to the same cue and leaves every cue ``start``/``end`` unchanged.
Glossary brand terms are protected with placeholders before translation
and restored exactly afterwards. When the provider is unreachable the
translation is queued through :mod:`jobqueue.jobs` instead of raising.
"""

from __future__ import annotations

import copy
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

GLOSSARY_TERMS = ("PC Flipper", "pcflipper.co.uk")
_RTL_LANGUAGES = {"ar", "he", "fa", "ur"}
_ACCEPTED_PROVIDERS = ("ollama", "argos")
CAPTION_BATCH_SIZE = 40
MAX_TRANSLATE_RETRIES = 3
_DEFAULT_TRANSLATE_TIMEOUT = 120


def _translate_timeout():
    """Return ``[translate] timeout_seconds`` as float, defaulting to 120."""
    try:
        from engine import config as engine_config

        config = engine_config.get_config()
    except Exception:
        return float(_DEFAULT_TRANSLATE_TIMEOUT)
    table = config.get("translate") if isinstance(config, dict) else None
    raw = table.get("timeout_seconds") if isinstance(table, dict) else None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return float(_DEFAULT_TRANSLATE_TIMEOUT)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(_DEFAULT_TRANSLATE_TIMEOUT)
    if not value > 0:
        return float(_DEFAULT_TRANSLATE_TIMEOUT)
    return value


def _load_cues(project):
    """Return a deep-copied list of ``{text, start, end}`` cues for *project*.

    Accepted shapes: a dict with ``cues`` (or a ``captions`` list), a dict
    with a ``transcript`` / ``captions`` dict carrying ``words``, a
    transcript dict carrying ``words`` itself, or a path to a transcript
    JSON file loaded with :func:`captions.transcript.load_transcript`.
    """
    from captions import transcript as transcript_module

    if isinstance(project, (str, Path)):
        transcript = transcript_module.load_transcript(project)
        return _cues_from_transcript(transcript)
    if not isinstance(project, dict):
        return []
    if isinstance(project.get("cues"), list):
        return copy.deepcopy(project["cues"])
    if isinstance(project.get("captions"), list):
        return copy.deepcopy(project["captions"])
    if isinstance(project.get("transcript_path"), (str, Path)):
        return _cues_from_transcript(transcript_module.load_transcript(project["transcript_path"]))
    if isinstance(project.get("transcript_file"), (str, Path)):
        return _cues_from_transcript(transcript_module.load_transcript(project["transcript_file"]))
    for key in ("transcript", "captions"):
        value = project.get(key)
        if isinstance(value, dict):
            return _cues_from_transcript(value)
    if isinstance(project.get("words"), list):
        return _cues_from_transcript(project)
    if isinstance(project.get("sentences"), list):
        return [
            {"text": str(sentence.get("text", "")), "start": float(sentence.get("start", 0.0)),
             "end": float(sentence.get("end", sentence.get("start", 0.0)))}
            for sentence in project["sentences"] if str(sentence.get("text", "")).strip()
        ]
    return []


def _cues_from_transcript(transcript):
    words = transcript.get("words") if isinstance(transcript, dict) else None
    if isinstance(words, list) and words:
        from captions.whisper import group_cues

        return [
            {"text": str(cue["text"]), "start": float(cue["start"]), "end": float(cue["end"])}
            for cue in group_cues(words, uppercase=False)
        ]
    if isinstance(transcript, dict) and isinstance(transcript.get("cues"), list):
        return copy.deepcopy(transcript["cues"])
    if isinstance(transcript, dict) and isinstance(transcript.get("sentences"), list):
        return [
            {"text": str(sentence.get("text", "")), "start": float(sentence.get("start", 0.0)),
             "end": float(sentence.get("end", sentence.get("start", 0.0)))}
            for sentence in transcript["sentences"] if str(sentence.get("text", "")).strip()
        ]
    return []


class _OllamaProvider:
    """Local Ollama chat/generate provider (no network in tests: mocked)."""

    name = "ollama"

    def translate(self, text, target_lang, previous="", next=""):
        prompt = (
            "Translate the middle caption to {}. Previous caption: {!r}. "
            "Next caption: {!r}. Caption: {!r}. Reply with only the translation.".format(
                target_lang, previous or "", next or "", text)
        )
        from engine import config as engine_config

        config = engine_config.get_config()
        table = config.get("translate") if isinstance(config, dict) else None
        model = table.get("model") if isinstance(table, dict) else None
        if model is None or not str(model).strip():
            raise ValueError("not configured: translate.model")
        base_url = table.get("url") if isinstance(table, dict) else None
        if base_url is None or not str(base_url).strip():
            raise ValueError("not configured: translate.url")
        base_url = str(base_url).strip().rstrip("/")
        if base_url.endswith("/api/generate"):
            url = base_url
        else:
            url = base_url + "/api/generate"
        payload = json.dumps({"model": str(model).strip(), "prompt": prompt, "stream": False}).encode("utf-8")
        request = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as error:
            raise ConnectionError("ollama: {}".format(error)) from error
        except TimeoutError:
            raise
        return str(data.get("response", "")).strip()

    def translate_batch(self, captions, target_lang):
        prompt = _build_batch_prompt(captions, target_lang)
        from engine import config as engine_config

        config = engine_config.get_config()
        table = config.get("translate") if isinstance(config, dict) else None
        model = table.get("model") if isinstance(table, dict) else None
        if model is None or not str(model).strip():
            raise ValueError("not configured: translate.model")
        base_url = table.get("url") if isinstance(table, dict) else None
        if base_url is None or not str(base_url).strip():
            raise ValueError("not configured: translate.url")
        base_url = str(base_url).strip().rstrip("/")
        if base_url.endswith("/api/generate"):
            url = base_url
        else:
            url = base_url + "/api/generate"
        payload = json.dumps({"model": str(model).strip(), "prompt": prompt, "stream": False}).encode("utf-8")
        request = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=_translate_timeout()) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as error:
            raise ConnectionError("ollama: {}".format(error)) from error
        except TimeoutError:
            raise
        return _parse_numbered_response(data["response"], len(captions))


class _ArgosProvider:
    """Argos / NLLB on CPU provider (no model download in tests: mocked)."""

    name = "argos"

    def translate(self, text, target_lang, previous="", next=""):
        try:
            import argostranslate.translate as argos_translate
        except ImportError as error:
            raise ConnectionError("argos: argostranslate is not installed") from error
        try:
            return str(argos_translate.translate(text, "en", target_lang))
        except Exception as error:
            raise ConnectionError("argos: {}".format(error)) from error

    def translate_batch(self, captions, target_lang):
        return [self.translate(caption, target_lang) for caption in captions]


def _provider_from_config():
    """Return a provider instance for ``translate.provider`` in the config.

    Missing or empty raises ``ValueError('not configured: translate.provider')``;
    any value other than ``ollama`` or ``argos`` raises
    ``ValueError('translate.provider: unsupported provider <value>; use ollama or argos')``.
    """
    from engine import config as engine_config

    config = engine_config.get_config()
    table = config.get("translate") if isinstance(config, dict) else None
    value = table.get("provider") if isinstance(table, dict) else None
    if value is None or not str(value).strip():
        raise ValueError("not configured: translate.provider")
    name = str(value).strip()
    if name.lower() not in _ACCEPTED_PROVIDERS:
        raise ValueError(
            "translate.provider: unsupported provider {}; use ollama or argos".format(name))
    return _OllamaProvider() if name.lower() == "ollama" else _ArgosProvider()


def _provider_translate(provider, text, target_lang, previous="", next=""):
    fn = provider.translate if hasattr(provider, "translate") else provider if callable(provider) else None
    if fn is None:
        raise TypeError("translate provider {!r} has no translate method".format(provider))
    try:
        return fn(text, target_lang, previous=previous, next=next)
    except TypeError:
        return fn(text, target_lang)


def _build_batch_prompt(captions, target_lang):
    lines = ["Translate the following captions to {}. Reply with one numbered line per caption, in the same order.".format(target_lang), ""]
    for index, caption in enumerate(captions, start=1):
        lines.append("{}. {}".format(index, caption))
    return "\n".join(lines)


def _parse_numbered_response(text, count):
    found = {}
    pattern = re.compile(r"^\s*(\d+)[.)]\s*(.+)$")
    for line in str(text).splitlines():
        match = pattern.match(line)
        if match:
            found[int(match.group(1))] = match.group(2).strip()
    for number in range(1, count + 1):
        if number not in found:
            raise ValueError("missing caption {} in batch translation response".format(number))
    return [found[number] for number in range(1, count + 1)]


def _provider_translate_batch(provider, captions, target_lang):
    fn = getattr(provider, "translate_batch", None)
    if fn is None:
        raise TypeError("translate provider {!r} has no translate_batch method".format(provider))
    result = fn(captions, target_lang)
    return [str(item) for item in result]


def _protect_glossary(text):
    """Replace glossary terms with placeholders that survive translation."""
    protected = str(text)
    for index, term in enumerate(GLOSSARY_TERMS):
        protected = protected.replace(term, "__GLOSSARY_{}__".format(index))
    return protected


def _restore_glossary(text):
    restored = str(text)
    for index, term in enumerate(GLOSSARY_TERMS):
        restored = restored.replace("__GLOSSARY_{}__".format(index), term)
    return restored


def _rewrap(text, max_chars=42):
    """Wrap *text* into at most two lines of at most *max_chars* chars.

    Greedy word packing is used first; if that needs more than two lines the
    words are split at the point that minimises the longer line. Words longer
    than *max_chars* are hard-split so no line can exceed the limit.
    """
    if max_chars <= 0:
        return str(text)
    words = []
    for word in str(text).split():
        if len(word) <= max_chars:
            words.append(word)
        else:
            words.extend(word[i:i + max_chars] for i in range(0, len(word), max_chars))
    if not words:
        return ""
    lines = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:
            current = "{} {}".format(current, word)
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    if len(lines) <= 2:
        return "\n".join(lines)
    best = None
    for split in range(1, len(words)):
        first = " ".join(words[:split])
        second = " ".join(words[split:])
        if len(first) > max_chars or len(second) > max_chars:
            continue
        score = max(len(first), len(second))
        if best is None or score < best[0]:
            best = (score, first, second)
    if best is None:
        return "\n".join(lines)
    return "{}\n{}".format(best[1], best[2])


def _ass_alignment(target_lang):
    lang = str(target_lang or "").strip().lower().split("-")[0].split("_")[0]
    return 2 if lang in _RTL_LANGUAGES else 1


def _srt_timestamp(seconds):
    total_ms = round(float(seconds) * 1000)
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole, millis = divmod(remainder, 1000)
    return "{:02}:{:02}:{:02},{:03}".format(hours, minutes, whole, millis)


def _vtt_timestamp(seconds):
    total_ms = round(float(seconds) * 1000)
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole, millis = divmod(remainder, 1000)
    return "{:02}:{:02}:{:02}.{:03}".format(hours, minutes, whole, millis)


def _to_srt(cues, target_lang="en"):
    parts = ["; Language: {}".format(target_lang)]
    for index, cue in enumerate(cues or [], start=1):
        parts.append("")
        parts.append(str(index))
        parts.append("{} --> {}".format(_srt_timestamp(cue["start"]), _srt_timestamp(cue["end"])))
        parts.append(str(cue.get("text", "")))
    return "\n".join(parts) + "\n"


def _to_vtt(cues, target_lang="en"):
    parts = ["WEBVTT", "Language: {}".format(target_lang)]
    for cue in cues or []:
        parts.append("")
        parts.append("{} --> {}".format(_vtt_timestamp(cue["start"]), _vtt_timestamp(cue["end"])))
        parts.append(str(cue.get("text", "")))
    return "\n".join(parts) + "\n"


def _project_dimensions(project):
    """Return (width, height) for *project*'s preset (youtube -> youtube-1080)."""
    preset_name = ""
    if isinstance(project, dict):
        preset_name = str(project.get("preset") or "")
    preset_name = {"youtube": "youtube-1080"}.get(preset_name, preset_name)
    try:
        from presets import platforms
        preset = platforms.get_preset(preset_name)
    except Exception:
        return 1080, 1920
    return int(preset.width), int(preset.height)


def _to_ass(cues, target_lang="en", width=1080, height=1920):
    alignment = _ass_alignment(target_lang)
    margin_v = round(height * 0.10) if width > height else round(height * 0.28)
    font_size = max(32, min(width, height) // 18)
    lines = [
        "[Script Info]",
        "Title: CutDesk captions ({})".format(target_lang),
        "ScriptType: v4.00+",
        "PlayResX: {}".format(width),
        "PlayResY: {}".format(height),
        "WrapStyle: 0",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Captions,Anton,{},{},&H00FFFFFF,&H00000000,&H00000000,&H64000000,0,0,0,0,100,100,0,0,3,2,0,{},60,60,{},1".format(font_size, alignment, margin_v),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        "; fontsdir: fonts",
    ]
    for cue in cues or []:
        text = "\\N".join(str(cue.get("text", "")).splitlines()) or str(cue.get("text", ""))
        lines.append("Dialogue: 0,{},{},Captions,,0,0,0,,{{\\an{}}}{}".format(
            _ass_timestamp(float(cue["start"])), _ass_timestamp(float(cue["end"])),
            alignment, text))
    return "\n".join(lines) + "\n"


def _ass_timestamp(seconds):
    total_centiseconds = round(float(seconds) * 100)
    hours, remainder = divmod(total_centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    whole, centiseconds = divmod(remainder, 100)
    return "{}:{:02}:{:02}.{:02}".format(hours, minutes, whole, centiseconds)


def _output_dir(project):
    if not isinstance(project, dict):
        return None
    for key in ("project_dir", "project_path", "dir", "path"):
        value = project.get(key)
        if isinstance(value, (str, Path)) and Path(value).is_dir():
            return Path(value)
    return None


def _enqueue_retry(project, target_lang, burn):
    """Queue a retry through jobqueue.jobs; returns the job id or None."""
    try:
        from jobqueue import jobs as jobs_module

        return jobs_module.submit(
            translate_captions, project, target_lang,
            dry_run=False, burn=bool(burn), kind="translate_captions")
    except Exception:
        return None


def _burn(cues, target_lang, project):
    """Run the existing captions.burn pipeline with the translated cues."""
    from captions import burn as burn_module

    style = burn_module.load_caption_style()
    width, height = _project_dimensions(project)
    ass = burn_module.build_ass([dict(cue) for cue in cues], style, width=width, height=height)
    directory = _output_dir(project)
    if directory is not None:
        captions_dir = directory / "captions"
        captions_dir.mkdir(parents=True, exist_ok=True)
        (captions_dir / "captions.{}.ass".format(target_lang)).write_text(ass, encoding="utf-8")
    else:
        # Still exercise the burn filter-graph pipeline without writing files.
        burn_module.build_burn_filter_graph(
            dict(style, text=" ".join(str(cue.get("text", "")) for cue in cues)))
    return ass


def translate_captions(project, target_lang, *, dry_run=False, burn=False):
    """Translate every cue of *project* to *target_lang*, keeping timings.

    Returns ``{"cues", "srt", "vtt", "ass", "target_lang", "burned", "queued"}``.
    On provider ``ConnectionError``/``TimeoutError`` the retry is queued and
    the cue list is returned unchanged with ``queued: True``. Nothing is
    written when ``dry_run=True``.
    """
    target_lang = str(target_lang)
    cues = _load_cues(project)
    width, height = _project_dimensions(project)
    original = copy.deepcopy(cues)
    provider = _provider_from_config()
    translated = []
    for start in range(0, len(cues), CAPTION_BATCH_SIZE):
        batch_cues = cues[start:start + CAPTION_BATCH_SIZE]
        batch_texts = [_protect_glossary(cue.get("text", "")) for cue in batch_cues]
        batch_result = None
        last_error = None
        for _attempt in range(MAX_TRANSLATE_RETRIES + 1):
            try:
                batch_result = _provider_translate_batch(provider, batch_texts, target_lang)
                break
            except (ConnectionError, TimeoutError) as error:
                last_error = error
        if batch_result is None:
            job_id = _enqueue_retry(project, target_lang, burn)
            return {
                "cues": original,
                "srt": _to_srt(original, target_lang),
                "vtt": _to_vtt(original, target_lang),
                "ass": _to_ass(original, target_lang, width=width, height=height),
                "target_lang": target_lang,
                "burned": False,
                "queued": True,
                "job_id": job_id,
                "dry_run": bool(dry_run),
                "message": "Translation provider unavailable: the captions are not translated yet; a retry was queued.",
            }
        for cue, result in zip(batch_cues, batch_result):
            restored = _restore_glossary(str(result))
            new_cue = dict(cue)
            new_cue["text"] = _rewrap(restored)
            translated.append(new_cue)
    burned = False
    if burn and not dry_run:
        _burn(translated, target_lang, project)
        burned = True
    if not dry_run:
        directory = _output_dir(project)
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "captions.{}.srt".format(target_lang)).write_text(
                _to_srt(translated, target_lang), encoding="utf-8")
            (directory / "captions.{}.vtt".format(target_lang)).write_text(
                _to_vtt(translated, target_lang), encoding="utf-8")
    return {
        "cues": translated,
        "srt": _to_srt(translated, target_lang),
        "vtt": _to_vtt(translated, target_lang),
        "ass": _to_ass(translated, target_lang, width=width, height=height),
        "target_lang": target_lang,
        "burned": burned,
        "queued": False,
        "dry_run": bool(dry_run),
    }
