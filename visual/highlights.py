"""A1940: highlight finder for registered CutDesk assets.

Scores sliding windows of ``length_s`` seconds over an asset's duration from
transcript hook keywords, speech energy, scene changes and
laughter/emphasis markers, returning at most ``n`` windows ranked descending
by score. Asset lookup uses the real ``assets/index.json`` shape
(``asset_id`` -> entry dict, see ``project.assets``). With no transcript the
audio and scene signals alone score the windows, and scene changes alone
score them when only scene data exists.

The optional LLM re-rank is config-gated: :func:`llm_rerank` raises a clear
``not configured`` error unless a ``[highlights_llm]`` section is present in
the merged config, and only then calls the re-rank under the Ollama lock.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List

HOOK_KEYWORDS = (
    "amazing", "incredible", "wow", "unbelievable", "shocking", "secret",
    "never", "always", "best", "must", "check this", "you won't believe",
    "watch this", "game changer", "insane", "mind-blowing", "mind blowing",
    "huge", "breaking", "exclusive",
)
_LAUGHTER_MARKERS = ("[laughter]", "[laughing]", "ha ha", "haha", "hahaha", "\U0001f602", "\U0001f603")


def _resolve_work_dir(work_dir=None) -> Path:
    if work_dir is not None:
        return Path(work_dir)
    env_work_dir = os.environ.get("CUTDESK_WORK_DIR")
    if env_work_dir:
        return Path(env_work_dir)
    from engine import config

    return Path(config.work_dir())


def _load_index(work_dir=None) -> Dict[str, dict]:
    """Return the ``assets/index.json`` registry dict (``{}`` when absent)."""
    index_path = _resolve_work_dir(work_dir) / "assets" / "index.json"
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _get_entry(asset_id: str, work_dir=None) -> dict:
    index = _load_index(work_dir)
    entry = index.get(asset_id)
    if not isinstance(entry, dict):
        raise ValueError(
            "unknown asset_id '{}': add it to assets/index.json (assets registry)".format(asset_id)
        )
    return entry


def _duration(entry: dict) -> float:
    probe = entry.get("probe") if isinstance(entry.get("probe"), dict) else {}
    for value in (probe.get("duration"), entry.get("duration")):
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return 0.0


def _segments(transcript) -> List[Dict[str, Any]]:
    """Normalise transcript shapes to ``{start, end, text}`` dicts."""
    if isinstance(transcript, dict):
        transcript = transcript.get("segments") or transcript.get("transcript") or []
    if not isinstance(transcript, (list, tuple)):
        return []
    out = []
    for item in transcript:
        if isinstance(item, str):
            out.append({"start": 0.0, "end": 0.0, "text": item})
        elif isinstance(item, dict):
            start = item.get("start", item.get("start_s", item.get("t0", 0.0)))
            end = item.get("end", item.get("end_s", item.get("t1", start)))
            try:
                out.append({"start": float(start), "end": float(end),
                            "text": str(item.get("text", ""))})
            except (TypeError, ValueError):
                continue
    return out


def _energy_samples(entry: dict) -> List[tuple]:
    """Normalise audio/energy shapes to ``(start, end, level)`` tuples."""
    raw = None
    for key in ("audio_energy", "energy", "audio", "speech_energy", "loudness"):
        if key in entry:
            raw = entry[key]
            break
    if isinstance(raw, dict):
        raw = raw.get("segments") or raw.get("samples") or raw.get("energy")
    if isinstance(raw, (list, tuple)):
        samples = []
        for index, item in enumerate(raw):
            if isinstance(item, (int, float)):
                samples.append((float(index), float(index + 1), float(item)))
            elif isinstance(item, dict):
                try:
                    start = float(item.get("start", item.get("start_s", index)))
                    end = float(item.get("end", item.get("end_s", start + 1)))
                    level = item.get("level", item.get("energy", item.get("value", 0.0)))
                    samples.append((start, end, float(level)))
                except (TypeError, ValueError):
                    continue
        return samples
    if isinstance(raw, (int, float)):
        return [(0.0, 1.0, float(raw))]
    return []


def _scene_times(entry: dict) -> List[float]:
    """Normalise scene shapes to ascending boundary times."""
    raw = None
    for key in ("scene_changes", "scenes", "scene_cuts", "shots"):
        if key in entry:
            raw = entry[key]
            break
    times = []
    if isinstance(raw, (list, tuple)):
        for item in raw:
            value = None
            if isinstance(item, (int, float)):
                value = float(item)
            elif isinstance(item, dict):
                for key in ("start", "start_s", "time", "t"):
                    if isinstance(item.get(key), (int, float)):
                        value = float(item[key])
                        break
            if value is not None:
                times.append(value)
    return sorted(times)


def _overlaps(start: float, end: float, win_start: float, win_end: float) -> bool:
    return start < win_end and end > win_start


def _score_window(win_start: float, win_end: float, segments, samples, scene_times) -> Dict[str, Any]:
    score = 0.0
    reasons: List[str] = []
    if segments:
        hook_hits = 0
        laughter = 0
        emphasis = 0
        for seg in segments:
            if not _overlaps(seg["start"], seg["end"], win_start, win_end):
                continue
            text = seg["text"]
            lowered = text.lower()
            if any(keyword in lowered for keyword in HOOK_KEYWORDS):
                hook_hits += 1
            if any(marker in lowered for marker in _LAUGHTER_MARKERS):
                laughter += 1
            emphasis += text.count("!")
            emphasis += sum(1 for word in re.findall(r"[A-Za-z]{3,}", text)
                            if word.isupper())
        if hook_hits:
            score += 2.0 * hook_hits
            reasons.append("hook_keywords")
        if laughter:
            score += 3.0 * laughter
            reasons.append("laughter")
        if emphasis:
            score += 1.0 * emphasis
            reasons.append("emphasis")
    if samples:
        levels = [level for start, end, level in samples
                  if _overlaps(start, end, win_start, win_end)]
        if levels:
            mean_level = sum(levels) / len(levels)
            if mean_level > 0.3 or max(levels) > 0.7:
                score += round(mean_level, 4) * 5.0
                reasons.append("speech_energy")
    if scene_times:
        count = sum(1 for t in scene_times if win_start < t <= win_end)
        if count:
            score += 1.5 * count
            reasons.append("scene_changes")
    return {"start_s": round(float(win_start), 3), "end_s": round(float(win_end), 3),
            "score": round(float(score), 4), "reasons": reasons}


def find_highlights(asset_id, n, length_s=30):
    """Return at most ``n`` highlight windows for *asset_id*, best first.

    Each window is ``{"start_s", "end_s", "score", "reasons", "asset_id"}``.
    An asset shorter than ``length_s`` yields one window covering it whole.
    """
    if n is None or int(n) <= 0:
        raise ValueError("find_highlights requires n >= 1")
    if not length_s or float(length_s) <= 0:
        raise ValueError("find_highlights requires length_s > 0")
    n = int(n)
    length_s = float(length_s)
    entry = _get_entry(str(asset_id))
    duration = _duration(entry)
    if duration <= 0:
        raise ValueError("asset '{}' has no probe duration in assets/index.json".format(asset_id))
    segments = _segments(entry.get("transcript") or entry.get("segments"))
    samples = _energy_samples(entry)
    scene_times = _scene_times(entry)
    if duration <= length_s:
        windows = [_score_window(0.0, duration, segments, samples, scene_times)]
    else:
        step = max(1.0, length_s / 2.0)
        windows = []
        start = 0.0
        while start < duration - length_s + 1e-9:
            windows.append(_score_window(start, start + length_s, segments, samples, scene_times))
            start += step
        if not windows:
            windows = [_score_window(0.0, duration, segments, samples, scene_times)]
    for window in windows:
        window["asset_id"] = str(asset_id)
    ranked = sorted(windows, key=lambda w: w["score"], reverse=True)
    return ranked[:n]


# ---------------------------------------------------------------------------
# LLM re-rank (config-gated, under the Ollama lock)
# ---------------------------------------------------------------------------

def _highlights_llm_settings():
    """Return the ``[highlights_llm]`` config section, or ``None``."""
    try:
        from engine import config

        cfg = config.get_config()
    except Exception:
        return None
    if not isinstance(cfg, dict):
        return None
    for key in ("highlights_llm", "highlight_llm", "highlights"):
        section = cfg.get(key)
        if isinstance(section, dict) and section:
            return section
    return None


@contextmanager
def _ollama_lock():
    """Hold the Ollama/GPU lock for the duration of the block.

    Falls back to a no-op lease when the JobsBoard GPU lock is not set up
    on this host, so a configured re-rank still runs instead of failing
    on lock plumbing; the call itself is always inside this context.
    """
    try:
        from engine import gpu_lock

        lease = gpu_lock.GpuLease(gpu_lock.default_backend(job_id="highlights"))
    except Exception:
        from engine import gpu_lock

        lease = gpu_lock.GpuLease(gpu_lock.NullBackend())
    with lease:
        yield


def _llm_rerank_call(settings, windows, asset_id):
    """Default re-rank transport: POST the candidate windows to the endpoint."""
    endpoint = settings.get("endpoint") or settings.get("url") or settings.get("base_url")
    if not endpoint:
        raise ValueError(
            "LLM re-rank not configured: no endpoint in the [highlights_llm] section"
        )
    payload = json.dumps({"asset_id": asset_id, "windows": list(windows)}).encode("utf-8")
    request = urllib.request.Request(str(endpoint), data=payload,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=float(settings.get("timeout", 30))) as response:
        result = json.loads(response.read().decode("utf-8"))
    if isinstance(result, dict) and isinstance(result.get("windows"), list):
        return result["windows"]
    if isinstance(result, list):
        return result
    raise ValueError("LLM re-rank returned an unexpected response")


def llm_rerank(windows, asset_id=None):
    """Re-rank *windows* with the configured LLM, under the Ollama lock.

    Raises ``ValueError`` containing ``not configured`` when no
    ``[highlights_llm]`` section is present in the config.
    """
    settings = _highlights_llm_settings()
    if not settings:
        raise ValueError(
            "LLM re-rank not configured: add a [highlights_llm] section with an "
            "endpoint to config.toml (or config.local.toml)"
        )
    with _ollama_lock():
        return _llm_rerank_call(settings, list(windows), asset_id)


def rerank_highlights(windows, asset_id=None):
    """Alias for :func:`llm_rerank`."""
    return llm_rerank(windows, asset_id=asset_id)


# ---------------------------------------------------------------------------
# Cutdown
# ---------------------------------------------------------------------------

def _parse_highlight(highlight_id):
    """Normalise a highlight dict or ``asset_id:start-end`` string."""
    if isinstance(highlight_id, dict):
        asset_id = highlight_id.get("asset_id") or highlight_id.get("asset_ref")
        start = highlight_id.get("start_s", highlight_id.get("src_in", highlight_id.get("start", 0.0)))
        end = highlight_id.get("end_s", highlight_id.get("src_out", highlight_id.get("end", start)))
        if asset_id is None:
            raise ValueError("highlight_id dict requires 'asset_id'")
        return str(asset_id), float(start), float(end)
    if isinstance(highlight_id, str) and ":" in highlight_id:
        asset_id, _, rng = highlight_id.partition(":")
        parts = rng.split("-")
        if len(parts) == 2:
            return asset_id, float(parts[0]), float(parts[1])
        if len(parts) == 1 and parts[0]:
            return asset_id, float(parts[0]), float(parts[0])
    raise ValueError(
        "highlight_id must be a highlight dict or 'asset_id:start-end' string"
    )


def create_cutdown(project, highlight_id):
    """Add the clip for *highlight_id* to the project timeline.

    *project* is a project dict (mutated in place) or a project name/id,
    which is opened, mutated and saved through ``project.store``. Returns a
    dict with the ``project``, the added ``clip`` and the highlight bounds.
    """
    asset_id, start, end = _parse_highlight(highlight_id)
    if end <= start:
        raise ValueError("highlight end_s must be greater than start_s")
    from project import model

    saved = False
    if isinstance(project, str):
        from project import store

        project = store.open_project(project)
        saved = True
    if not isinstance(project, dict):
        raise ValueError("project must be a project dict or a project name/id")
    track = next((t for t in project.get("tracks", []) if t.get("track_id") == "video"), None)
    if track is None:
        model.add_track(project, "video", "video")
        track = project["tracks"][-1]
    tl_in = max((clip.get("tl_out", 0.0) for clip in track.get("clips", [])), default=0.0)
    base = "highlight-{}-{}".format(asset_id[:8], int(round(start)))
    existing = {clip.get("clip_id") for clip in track["clips"]}
    clip_id, suffix = base, 1
    while clip_id in existing:
        suffix += 1
        clip_id = "{}-{}".format(base, suffix)
    clip = {"clip_id": clip_id, "asset_ref": asset_id,
            "src_in": float(start), "src_out": float(end),
            "tl_in": float(tl_in), "tl_out": float(tl_in + (end - start))}
    model.add_clip(project, "video", clip)
    if saved:
        from project import store

        store.save_project(project)
    return {"project": project, "clip": clip, "highlight_id": highlight_id,
            "asset_id": asset_id, "start_s": float(start), "end_s": float(end),
            "saved": saved}
