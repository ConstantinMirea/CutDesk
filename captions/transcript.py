"""A1758: word-level transcript model, edit_by_transcript and filler words.

The transcript is a JSON-safe dict built from captions.whisper words plus a
clip snapshot. Words get stable ids (``w-0001`` ... in start order) and
sentence ids (``s-001`` ...). ``map_word_to_timeline`` converts a word's
source seconds to timeline seconds through the video-track clip that holds
it, ``edit_by_transcript`` turns delete requests into ripple_delete ops and
applies them to a deep copy of the project, and ``find_fillers`` /
``remove_fillers`` spot filler words for the same edit path.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from timeline.edits import split_clip_fades


class TranscriptStaleError(ValueError):
    """The transcript snapshot no longer matches the project clips."""


FILLER_WORDS = {"en": ("um", "uh", "like", "you know", "sort of")}

_SENTENCE_END = (".", "!", "?")
_WORD_ID_RE = re.compile(r"^w-\d+$")
_SENTENCE_ID_RE = re.compile(r"^s-\d+$")


def _normalise(text: Any) -> str:
    return re.sub(r"[^\w\s]", "", str(text).lower()).strip()


def build_transcript(asset_ref, asset_version, words, clips, lang="en"):
    """Build a transcript dict from whisper-shape words and a clip snapshot.

    *words* are ``[{"text", "start", "end"}]`` in source seconds with an
    optional ``"probability"`` (default 1.0). *clips* is the snapshot
    ``[{"clip_id", "src_in", "src_out", "asset_version"}]``.
    """
    ordered = sorted(words or [], key=lambda word: float(word["start"]))
    built_words = []
    sentences = []
    current_sentence = None
    prev_word = None
    for index, word in enumerate(ordered, start=1):
        text = str(word["text"])
        word_id = "w-{:04d}".format(index)
        if current_sentence is None:
            fresh = True
        else:
            gap = float(word["start"]) - float(prev_word["end"])
            fresh = prev_word["text"].strip().endswith(_SENTENCE_END) or gap >= 0.8
        if fresh:
            current_sentence = {
                "id": "s-{:03d}".format(len(sentences) + 1),
                "word_ids": [],
                "text": "",
            }
            sentences.append(current_sentence)
        built = {
            "id": word_id,
            "text": text,
            "start": float(word["start"]),
            "end": float(word["end"]),
            "probability": float(word.get("probability", 1.0)),
            "sentence_id": current_sentence["id"],
        }
        if word.get("src_start") is not None:
            built["src_start"] = float(word["src_start"])
        if word.get("src_end") is not None:
            built["src_end"] = float(word["src_end"])
        if word.get("src_asset_ref") is not None:
            built["src_asset_ref"] = word["src_asset_ref"]
        if word.get("src_clip_id") is not None:
            built["src_clip_id"] = word["src_clip_id"]
        if "speaker" in word:
            built["speaker"] = word["speaker"]
        built_words.append(built)
        current_sentence["word_ids"].append(word_id)
        prev_word = built
    for sentence in sentences:
        by_id = {word["id"]: word for word in built_words}
        sentence["text"] = " ".join(by_id[wid]["text"] for wid in sentence["word_ids"])
    snapshot = [
        {
            "clip_id": clip["clip_id"],
            "src_in": float(clip["src_in"]),
            "src_out": float(clip["src_out"]),
            "asset_ref": clip.get("asset_ref"),
            "asset_version": clip.get("asset_version"),
        }
        for clip in clips or []
    ]
    return {
        "asset_ref": asset_ref,
        "asset_version": asset_version,
        "lang": lang,
        "clips": snapshot,
        "words": built_words,
        "sentences": sentences,
    }


def canonical_transcript_path(project_dir) -> Path:
    """Return the one canonical transcript path: ``<project_dir>/transcript.json``."""
    return Path(project_dir) / "transcript.json"


def write_project_transcript(project_dir, asset_ref, asset_version, words, clips):
    """Build and write the canonical transcript for *project_dir*; return its path.

    The payload is the :func:`build_transcript` shape (``w-0001`` word ids,
    sentences and the clips snapshot) written with :func:`save_transcript` at
    :func:`canonical_transcript_path`, so a second call overwrites the same
    file. Returns the stored file path as a string.
    """
    transcript = build_transcript(asset_ref, asset_version, words, clips)
    target = canonical_transcript_path(project_dir)
    save_transcript(transcript, target)
    return str(target)


def save_transcript(transcript, path) -> None:
    """Write *transcript* as JSON at *path* (creating parent folders)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")


def load_transcript(path):
    """Read a transcript dict written by :func:`save_transcript`."""
    with Path(path).open(encoding="utf-8") as transcript_file:
        return json.load(transcript_file)


def _video_tracks(project):
    return [
        track for track in project.get("tracks", [])
        if str(track.get("kind", "")).lower() == "video"
    ]


def _video_clips(project):
    for track in _video_tracks(project):
        yield from track.get("clips", [])


def _find_word(transcript, word_id):
    for word in transcript.get("words", []):
        if word["id"] == word_id:
            return word
    return None


def _clip_matches(word, clip):
    """True when *clip* holds *word*: source-file match plus src range."""
    ref = word.get("src_asset_ref")
    if ref is not None and clip.get("asset_ref") is not None and str(clip.get("asset_ref")) != str(ref):
        return False
    src = word.get("src_start", word["start"])
    return clip["src_in"] <= float(src) < clip["src_out"]


def map_word_to_timeline(transcript, word_id, project):
    """Return ``{"start", "end"}`` timeline seconds for *word_id*.

    When the word carries source times (``src_start``/``src_end``) those are
    mapped through the video-track clip whose ``[src_in, src_out)`` holds
    the source start (divided by the clip ``speed`` when present); a word
    already carrying timeline times with no source times is returned as-is
    (single-file transcripts). Legacy words fall back to their ``start``/``end``
    as source seconds.
    """
    word = _find_word(transcript, word_id)
    if word is None:
        raise ValueError("Unknown word id '{}'; pass a word id from the transcript (w-0001, w-0002, ...)".format(word_id))
    if "src_start" not in word and "src_asset_ref" not in word:
        # Already-timeline word with no source provenance: keep it as-is.
        # (Words built from source seconds without src_* keys are the legacy
        # single-file case handled below via the clip search.)
        if not transcript.get("clips"):
            return {"start": round(float(word["start"]), 3), "end": round(float(word["end"]), 3)}
    for clip in _video_clips(project):
        if not _clip_matches(word, clip):
            continue
        speed = float(clip.get("speed") or 1.0) or 1.0
        src_start = float(word.get("src_start", word["start"]))
        src_end = float(word.get("src_end", word["end"]))
        timeline_time = clip["tl_in"] + (src_start - clip["src_in"]) / speed
        clip_end = clip["tl_in"] + (clip["src_out"] - clip["src_in"]) / speed
        end_time = min(clip["tl_in"] + (src_end - clip["src_in"]) / speed, clip_end)
        return {"start": round(timeline_time, 3), "end": round(end_time, 3)}
    raise ValueError("Word '{}' is outside every video clip; re-transcribe or fix the clip ranges".format(word_id))


def _clip_for_word(project, word):
    for clip in _video_clips(project):
        if _clip_matches(word, clip):
            return clip
    return None


def check_transcript_fresh(project, transcript) -> None:
    """Raise TranscriptStaleError unless the snapshot still matches *project*."""
    by_id = {clip["clip_id"]: clip for clip in _video_clips(project)}
    for entry in transcript.get("clips", []):
        clip = by_id.get(entry["clip_id"])
        if clip is None:
            raise TranscriptStaleError(
                "transcript is stale: clip '{}' is missing from the project; re-transcribe "
                "(run transcribe_caption again)".format(entry["clip_id"]))
        if float(clip["src_in"]) != float(entry["src_in"]) or float(clip["src_out"]) != float(entry["src_out"]):
            raise TranscriptStaleError(
                "transcript is stale: clip '{}' src_in/src_out changed since transcription; "
                "re-transcribe (run transcribe_caption again)".format(entry["clip_id"]))
        if entry.get("asset_ref") is not None and clip.get("asset_ref") is not None \
                and str(entry["asset_ref"]) != str(clip["asset_ref"]):
            raise TranscriptStaleError(
                "transcript is stale: clip '{}' asset_ref changed since transcription; "
                "re-transcribe (run transcribe_caption again)".format(entry["clip_id"]))
    asset_versions = project.get("asset_versions")
    if isinstance(asset_versions, dict):
        asset_ref = transcript.get("asset_ref")
        if asset_ref in asset_versions and asset_versions[asset_ref] != transcript.get("asset_version"):
            raise TranscriptStaleError(
                "transcript is stale: asset version for '{}' changed since transcription; "
                "re-transcribe (run transcribe_caption again)".format(asset_ref))


def _resolve_delete(transcript, delete):
    words = transcript.get("words", [])
    by_id = {word["id"]: word for word in words}
    deleted_ids = []
    for item in delete or []:
        if item is None:
            continue
        if isinstance(item, str) and _WORD_ID_RE.match(item):
            if item not in by_id:
                raise ValueError("Unknown word id '{}'; pass a word id from the transcript (w-0001, w-0002, ...)".format(item))
            if item not in deleted_ids:
                deleted_ids.append(item)
            continue
        if isinstance(item, str) and _SENTENCE_ID_RE.match(item):
            sentence = next((s for s in transcript.get("sentences", []) if s["id"] == item), None)
            if sentence is None:
                raise ValueError("Unknown sentence id '{}'; pass a sentence id from the transcript (s-001, s-002, ...)".format(item))
            for wid in sentence["word_ids"]:
                if wid not in deleted_ids:
                    deleted_ids.append(wid)
            continue
        normalised = _normalise(item)
        haystack = [_normalise(word["text"]) for word in words]
        joined = " ".join(haystack)
        match = None
        start = 0
        while start < len(words):
            candidate = " ".join(haystack[start:])
            if candidate == normalised or candidate.startswith(normalised + " "):
                match = start
                break
            start += 1
        if match is None or not normalised:
            raise ValueError(
                "Unknown delete item '{}'; pass a word id (w-0001), a sentence id (s-001) or a text span "
                "matching the transcript text".format(item))
        count = len(normalised.split())
        for wid in [w["id"] for w in words[match:match + count]]:
            if wid not in deleted_ids:
                deleted_ids.append(wid)
    return deleted_ids


def _merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _apply_ripple_delete(project, op):
    duration = op["end"] - op["start"]
    for track in project.get("tracks", []):
        clips = track.get("clips", [])
        new_clips = []
        for clip in clips:
            if clip["clip_id"] != op["clip_id"]:
                new_clips.append(clip)
                continue
            speed = float(clip.get("speed") or 1.0) or 1.0
            cut_in = max(op["start"], clip["tl_in"])
            cut_out = min(op["end"], clip["tl_out"])
            if cut_out <= cut_in:
                new_clips.append(clip)
            elif cut_in <= clip["tl_in"] and cut_out >= clip["tl_out"]:
                # The op covers the whole clip: the clip disappears (used by
                # the delete-all-words case, which must leave 0 clips).
                continue
            elif cut_out >= clip["tl_out"]:
                if clip["tl_in"] < cut_in:
                    head = dict(clip)
                    head["tl_out"] = cut_in
                    head["src_out"] = head["src_in"] + (cut_in - clip["tl_in"]) * speed
                    new_clips.append(head)
            elif cut_in <= clip["tl_in"]:
                # Head-of-clip delete: only the tail survives, as <clip_id>-r1.
                tail = dict(clip)
                tail["clip_id"] = "{}-r1".format(clip["clip_id"])
                tail["src_in"] = clip["src_in"] + (cut_out - clip["tl_in"]) * speed
                tail["tl_in"] = cut_out
                new_clips.append(tail)
            else:
                head = dict(clip)
                head["tl_out"] = cut_in
                head["src_out"] = head["src_in"] + (cut_in - clip["tl_in"]) * speed
                new_clips.append(head)
                tail = dict(clip)
                tail["clip_id"] = "{}-r1".format(clip["clip_id"])
                tail["src_in"] = clip["src_in"] + (cut_out - clip["tl_in"]) * speed
                tail["tl_in"] = cut_out
                split_clip_fades(head, tail)
                new_clips.append(tail)
        track["clips"] = new_clips
    for track in project.get("tracks", []):
        for clip in track.get("clips", []):
            if clip["tl_in"] >= op["end"]:
                clip["tl_in"] -= duration
                clip["tl_out"] -= duration


def regenerate_captions(project, transcript, deleted_ids=None):
    """Kept words with ``{"text", "start", "end"}`` on the edited timeline.

    Words already carrying timeline times (``src_start`` present) are kept
    as-is; legacy source-seconds words are mapped through the clip.
    """
    captions = []
    deleted = set(deleted_ids or ())
    for word in transcript.get("words", []):
        if word["id"] in deleted:
            continue
        if "src_start" in word:
            captions.append({"text": word["text"], "start": float(word["start"]), "end": float(word["end"])})
            continue
        try:
            mapped = map_word_to_timeline(transcript, word["id"], project)
        except ValueError:
            continue
        captions.append({"text": word["text"], "start": mapped["start"], "end": mapped["end"]})
    return captions


def edit_by_transcript(project, transcript, delete, dry_run=False, pad=0.04, crossfade=0.01):
    """Delete words/sentences/spans by transcript id, returning ripple ops.

    ``delete`` accepts an iterable of items; ``None`` (missing delete list)
    deletes nothing and is a valid no-op edit, every other item must resolve
    to a known word id, sentence id or text span.
    """
    check_transcript_fresh(project, transcript)
    deleted_ids = _resolve_delete(transcript, delete)
    deleted_set = set(deleted_ids)
    work = copy.deepcopy(project)
    by_id = {word["id"]: word for word in transcript.get("words", [])}
    per_clip = {}
    for word_id in deleted_ids:
        word = by_id[word_id]
        clip = _clip_for_word(work, word)
        if clip is None:
            raise ValueError("Word '{}' is outside every video clip; re-transcribe or fix the clip ranges".format(word_id))
        mapped = map_word_to_timeline(transcript, word_id, work)
        start = max(mapped["start"] - pad, clip["tl_in"])
        end = min(mapped["end"] + pad, clip["tl_out"])
        per_clip.setdefault(clip["clip_id"], []).append((start, end))
    ops = []
    for clip_id in sorted(per_clip, key=lambda cid: min(start for start, _ in per_clip[cid])):
        for start, end in _merge_intervals(per_clip[clip_id]):
            ops.append({
                "op": "ripple_delete",
                "track": "video",
                "clip_id": clip_id,
                "start": round(start, 3),
                "end": round(end, 3),
                "padding": pad,
                "crossfade": crossfade,
            })
    ops.sort(key=lambda op: (op["start"], op["end"], op["clip_id"]))
    drift = {}
    for op in ops:
        shift = drift.get(op["clip_id"], 0.0)
        _apply_ripple_delete(work, dict(op, start=round(op["start"] - shift, 3),
                                         end=round(op["end"] - shift, 3)))
        drift[op["clip_id"]] = drift.get(op["clip_id"], 0.0) + (op["end"] - op["start"])
    all_word_ids = {word["id"] for word in transcript.get("words", [])}
    if all_word_ids and all_word_ids <= deleted_set:
        # Deleting every word is allowed: the video track ends up empty.
        for track in work.get("tracks", []):
            if str(track.get("kind", "")).lower() == "video":
                track["clips"] = []
    # Keep transcript word order (not deletion order) for the text summaries.
    kept = [word for word in transcript.get("words", []) if word["id"] not in deleted_set]
    deleted_id_set = set(deleted_ids)
    removed = [word for word in transcript.get("words", []) if word["id"] in deleted_id_set]
    captions_words = regenerate_captions(work, transcript, deleted_ids=deleted_set)
    return {
        "ops": ops,
        "project": work,
        "kept_text": " ".join(word["text"] for word in kept),
        "removed_text": " ".join(word["text"] for word in removed),
        "captions": {"words": captions_words},
        "dry_run": bool(dry_run),
    }


def find_fillers(transcript, lang="en", fillers=None, min_probability=0.6):
    """Return ``{"filler_ids", "matches"}`` for filler words in *transcript*.

    Single-word fillers match one normalised word; multi-word fillers match
    contiguous words in the same sentence. Candidates whose word probability
    is below *min_probability* are dropped. *fillers* replaces the default
    list for this call.
    """
    if fillers is None:
        fillers = FILLER_WORDS.get(lang, ())
    normalised_fillers = []
    for filler in fillers:
        parts = _normalise(filler).split()
        if parts:
            normalised_fillers.append(parts)
    words = transcript.get("words", [])
    by_sentence = {}
    for word in words:
        by_sentence.setdefault(word["sentence_id"], []).append(word)
    filler_ids = []
    matches = []
    for filler_parts in normalised_fillers:
        if len(filler_parts) == 1:
            for word in words:
                if _normalise(word["text"]) != filler_parts[0]:
                    continue
                if float(word.get("probability", 1.0)) < min_probability:
                    continue
                if word["id"] not in filler_ids:
                    filler_ids.append(word["id"])
                    matches.append({"id": word["id"], "text": word["text"],
                                    "reason": "filler word"})
            continue
        for sentence_words in by_sentence.values():
            texts = [_normalise(word["text"]) for word in sentence_words]
            for start in range(len(sentence_words) - len(filler_parts) + 1):
                if texts[start:start + len(filler_parts)] != filler_parts:
                    continue
                if any(float(w.get("probability", 1.0)) < min_probability
                       for w in sentence_words[start:start + len(filler_parts)]):
                    continue
                for word in sentence_words[start:start + len(filler_parts)]:
                    if word["id"] not in filler_ids:
                        filler_ids.append(word["id"])
                        matches.append({"id": word["id"], "text": word["text"],
                                        "reason": "filler phrase"})
    order = {word["id"]: index for index, word in enumerate(words)}
    filler_ids.sort(key=lambda wid: order[wid])
    matches.sort(key=lambda match: order[match["id"]])
    return {"filler_ids": filler_ids, "matches": matches}


def remove_fillers(transcript, lang="en", fillers=None, min_probability=0.6):
    """Thin wrapper over :func:`find_fillers` shaped for ``edit_by_transcript``."""
    found = find_fillers(transcript, lang=lang, fillers=fillers,
                         min_probability=min_probability)
    return {"delete": list(found["filler_ids"]),
            "filler_ids": list(found["filler_ids"]),
            "matches": list(found["matches"])}
