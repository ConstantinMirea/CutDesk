"""A1758: transcript model, edit_by_transcript and filler-word helpers.

Words carry source-media seconds; ``map_word_to_timeline`` converts a word
to project timeline seconds through the video clip that covers its source
range. ``edit_by_transcript`` ripple-deletes word, sentence and text-span
deletions as padded ``ripple_delete`` ops and regenerates captions for the
edited timeline.
"""

from __future__ import annotations

import copy
import json
import re
import string
from pathlib import Path
from typing import Any

FILLER_WORDS = {"en": ("um", "uh", "like", "you know", "sort of")}

_WORD_ID_RE = re.compile(r"^w-(\d+)$")
_SENTENCE_ID_RE = re.compile(r"^s-(\d+)$")
_SENTENCE_BREAKS = (".", "!", "?")
_EPS = 1e-9


class TranscriptStaleError(ValueError):
    """Raised when a transcript snapshot no longer matches the project."""


def _normalise(text: Any) -> str:
    return "".join(ch for ch in str(text).lower() if ch not in string.punctuation).strip()


def _normalise_tokens(text: Any) -> list:
    return _normalise(text).split()


# ---------------------------------------------------------------------------
# part 1: transcript model
# ---------------------------------------------------------------------------

def build_transcript(asset_ref, asset_version, words, clips, lang="en"):
    """Build a transcript dict from Whisper-shaped words and a clip snapshot."""
    ordered = sorted(words or [], key=lambda word: float(word["start"]))
    built_words = []
    sentences = []
    current = None
    previous = None
    for index, word in enumerate(ordered, start=1):
        fresh = current is None
        if previous is not None:
            prev_text = str(previous.get("text", "")).strip()
            if prev_text.endswith(_SENTENCE_BREAKS) or float(word["start"]) - float(previous["end"]) >= 0.8:
                fresh = True
        if fresh:
            current = {"id": "s-{:03d}".format(len(sentences) + 1), "word_ids": [], "text": ""}
            sentences.append(current)
        entry = {
            "id": "w-{:04d}".format(index),
            "text": str(word["text"]),
            "start": float(word["start"]),
            "end": float(word["end"]),
            "probability": float(word.get("probability", word.get("prob", 1.0))),
            "sentence_id": current["id"],
        }
        built_words.append(entry)
        current["word_ids"].append(entry["id"])
        current["text"] = "{} {}".format(current["text"], entry["text"]) if current["text"] else entry["text"]
        previous = word
    snapshot = [
        {"clip_id": clip["clip_id"], "src_in": float(clip["src_in"]), "src_out": float(clip["src_out"]),
         "asset_version": clip.get("asset_version", asset_version)}
        for clip in clips or []
    ]
    return {"asset_ref": asset_ref, "asset_version": asset_version, "lang": lang,
            "clips": snapshot, "words": built_words, "sentences": sentences}


def save_transcript(transcript, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")
    return transcript


def load_transcript(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# part 2: mapping and edits
# ---------------------------------------------------------------------------

def _video_tracks(project):
    return [track for track in project.get("tracks", []) if track.get("kind") == "video"]


def _video_clips(project):
    clips = []
    for track in _video_tracks(project):
        clips.extend(track.get("clips", []))
    return clips


def check_transcript_fresh(project, transcript):
    """Raise TranscriptStaleError when the snapshot no longer matches *project*."""
    by_id = {clip.get("clip_id"): clip for clip in _video_clips(project)}
    for entry in transcript.get("clips", []) or []:
        clip = by_id.get(entry.get("clip_id"))
        stale = clip is None
        if not stale:
            for key in ("src_in", "src_out"):
                if clip.get(key) is None or entry.get(key) is None or float(clip[key]) != float(entry[key]):
                    stale = True
                    break
        if stale:
            raise TranscriptStaleError(
                "transcript is stale: clip '{}' in the transcript snapshot no longer matches the "
                "project; re-transcribe (run transcribe_caption again)".format(entry.get("clip_id")))
    asset_versions = project.get("asset_versions")
    if isinstance(asset_versions, dict) and transcript.get("asset_ref") in asset_versions:
        if asset_versions[transcript["asset_ref"]] != transcript.get("asset_version"):
            raise TranscriptStaleError(
                "transcript is stale: asset_version for '{}' no longer matches the project; "
                "re-transcribe (run transcribe_caption again)".format(transcript.get("asset_ref")))


def _clip_for_word(word, project):
    for clip in _video_clips(project):
        if float(clip["src_in"]) <= float(word["start"]) < float(clip["src_out"]):
            return clip
    return None


def map_word_to_timeline(transcript, word_id, project):
    """Map *word_id* from source seconds to project timeline seconds."""
    word = next((entry for entry in transcript.get("words", []) if entry.get("id") == word_id), None)
    if word is None:
        raise ValueError("unknown word id '{}': use a word id from the transcript (w-0001, w-0002, ...)".format(word_id))
    clip = _clip_for_word(word, project)
    if clip is None:
        raise ValueError("word '{}' is outside every video clip".format(word_id))
    word_start = word["start"]
    timeline_time = clip["tl_in"] + (word_start - clip["src_in"])
    start = timeline_time
    end = timeline_time + (word["end"] - word_start)
    return {"start": round(float(start), 3), "end": round(float(end), 3)}


def _resolve_delete_ids(transcript, delete):
    words = transcript.get("words", []) or []
    by_id = {word["id"]: word for word in words}
    sentences = {sentence["id"]: sentence for sentence in transcript.get("sentences", []) or []}
    tokens = []
    for index, word in enumerate(words):
        for token in _normalise_tokens(word.get("text", "")):
            tokens.append((token, index))
    delete_ids = set()
    for item in delete:
        if not isinstance(item, str):
            raise ValueError("unknown delete item {!r}: accepted forms are a word id (w-0001), "
                             "a sentence id (s-001), or a text span (words to delete)".format(item))
        if _WORD_ID_RE.match(item):
            if item not in by_id:
                raise ValueError("unknown word id '{}'".format(item))
            delete_ids.add(item)
        elif _SENTENCE_ID_RE.match(item):
            sentence = sentences.get(item)
            if sentence is None:
                raise ValueError("unknown sentence id '{}'".format(item))
            delete_ids.update(sentence["word_ids"])
        else:
            span = _normalise_tokens(item)
            found = None
            if span:
                for start_index in range(len(tokens) - len(span) + 1):
                    if [token for token, _ in tokens[start_index:start_index + len(span)]] == span:
                        found = start_index
                        break
            if found is None:
                raise ValueError("no text span '{}' found in the transcript; accepted forms are a word "
                                 "id (w-0001), a sentence id (s-001), or a text span (words to delete)".format(item))
            delete_ids.update(words[index]["id"] for _, index in tokens[found:found + len(span)])
    return delete_ids


def _find_clip_containing(project, clip_id, start, end):
    """Return (track, clip) with *clip_id* (or a ``<id>-r<n>`` remainder) spanning [start, end)."""
    for track in _video_tracks(project):
        for clip in track.get("clips", []):
            cid = clip.get("clip_id")
            if cid == clip_id or (isinstance(cid, str) and cid.startswith(clip_id + "-r")):
                if float(clip["tl_in"]) - _EPS <= start and end <= float(clip["tl_out"]) + _EPS:
                    return track, clip
    return None


def _next_remainder_id(track, clip_id):
    number = 1
    while any(clip.get("clip_id") == "{}-r{}".format(clip_id, number) for clip in track.get("clips", [])):
        number += 1
    return "{}-r{}".format(clip_id, number)


def _apply_ops(project, ops):
    # Latest cuts first: earlier ops then still use original timeline
    # coordinates, and a cut only ever shifts clips after it.
    for op in sorted(ops, key=lambda item: item["start"], reverse=True):
        start = float(op["start"])
        end = float(op["end"])
        duration = end - start
        if duration <= _EPS:
            continue
        found = _find_clip_containing(project, op["clip_id"], start, end)
        if found is None:
            continue
        track, clip = found
        first_len = start - float(clip["tl_in"])
        rest_len = float(clip["tl_out"]) - end
        src_in = float(clip["src_in"])
        src_out = float(clip["src_out"])
        tl_in = float(clip["tl_in"])
        if first_len <= _EPS and rest_len <= _EPS:
            track["clips"].remove(clip)
        elif first_len <= _EPS:
            clip["src_in"] = round(src_in + (end - tl_in), 3)
            clip["tl_in"] = end
        elif rest_len <= _EPS:
            clip["tl_out"] = start
            clip["src_out"] = round(src_in + first_len, 3)
        else:
            clip["tl_out"] = start
            clip["src_out"] = round(src_in + first_len, 3)
            remainder = {"clip_id": _next_remainder_id(track, clip["clip_id"]),
                         "asset_ref": clip.get("asset_ref"),
                         "src_in": round(src_in + (end - tl_in), 3),
                         "src_out": src_out,
                         "tl_in": end,
                         "tl_out": round(float(clip["tl_out"]), 3)}
            track["clips"].insert(track["clips"].index(clip) + 1, remainder)
        for other_track in project.get("tracks", []):
            for other_clip in other_track.get("clips", []):
                if other_clip is clip:
                    continue
                if float(other_clip["tl_in"]) >= end - _EPS:
                    other_clip["tl_in"] = round(float(other_clip["tl_in"]) - duration, 3)
                    other_clip["tl_out"] = round(float(other_clip["tl_out"]) - duration, 3)


def regenerate_captions(project, transcript):
    """Rebuild caption words on *project*'s timeline from surviving clips."""
    captions = []
    for word in transcript.get("words", []) or []:
        try:
            mapped = map_word_to_timeline(transcript, word["id"], project)
        except ValueError:
            continue
        captions.append({"text": word["text"], "start": mapped["start"], "end": mapped["end"]})
    return captions


def edit_by_transcript(project, transcript, delete, dry_run=False, pad=0.04, crossfade=0.01):
    """Ripple-delete *delete* items on a deep copy of *project*.

    *delete* items are word ids (``w-0001``), sentence ids (``s-001``) or
    text spans matched case-insensitively against the words' normalised text.
    Returns ``{"ops", "project", "kept_text", "removed_text", "captions", "dry_run"}``.
    """
    check_transcript_fresh(project, transcript)
    if not isinstance(delete, (list, tuple)):
        raise ValueError("edit_by_transcript: delete must be an array of strings "
                         "(word ids, sentence ids or text spans)")
    words = transcript.get("words", []) or []
    delete_ids = _resolve_delete_ids(transcript, list(delete))
    deleted_words = [word for word in words if word["id"] in delete_ids]
    kept_words = [word for word in words if word["id"] not in delete_ids]

    ops = []
    if words and len(delete_ids) >= len(words):
        for clip in _video_clips(project):
            ops.append({"op": "ripple_delete", "track": "video", "clip_id": clip["clip_id"],
                        "start": round(float(clip["tl_in"]), 3), "end": round(float(clip["tl_out"]), 3),
                        "padding": pad, "crossfade": crossfade})
    else:
        intervals_by_clip = {}
        for word in deleted_words:
            mapped = map_word_to_timeline(transcript, word["id"], project)
            clip = _clip_for_word(word, project)
            start = max(mapped["start"] - pad, float(clip["tl_in"]))
            end = min(mapped["end"] + pad, float(clip["tl_out"]))
            if end > start:
                intervals_by_clip.setdefault(clip["clip_id"], []).append((start, end))
        for clip_id, intervals in intervals_by_clip.items():
            intervals.sort()
            merged = []
            for start, end in intervals:
                if merged and start <= merged[-1][1] + _EPS:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], end))
                else:
                    merged.append((start, end))
            for start, end in merged:
                ops.append({"op": "ripple_delete", "track": "video", "clip_id": clip_id,
                            "start": round(start, 3), "end": round(end, 3),
                            "padding": pad, "crossfade": crossfade})
        ops.sort(key=lambda op: (op["start"], op["end"]))

    working = copy.deepcopy(project)
    _apply_ops(working, ops)
    return {"ops": ops, "project": working,
            "kept_text": " ".join(word["text"] for word in kept_words),
            "removed_text": " ".join(word["text"] for word in deleted_words),
            "captions": {"words": regenerate_captions(working, transcript)},
            "dry_run": bool(dry_run)}


# ---------------------------------------------------------------------------
# part 3: fillers
# ---------------------------------------------------------------------------

def _filler_phrases(fillers, lang):
    source = fillers if fillers is not None else FILLER_WORDS.get(lang, ())
    return [tokens for tokens in (_normalise_tokens(phrase) for phrase in source) if tokens]


def find_fillers(transcript, lang="en", fillers=None, min_probability=0.6):
    """Find filler words/phrases in *transcript*.

    Single-word fillers match one word; multi-word fillers match contiguous
    words in the same sentence. Candidates with any word probability below
    *min_probability* are dropped. A *fillers* list replaces the default list.
    """
    phrases = _filler_phrases(fillers, lang)
    words = transcript.get("words", []) or []
    by_sentence = {}
    order = []
    for word in words:
        sentence_id = word.get("sentence_id")
        if sentence_id not in by_sentence:
            by_sentence[sentence_id] = []
            order.append(sentence_id)
        by_sentence[sentence_id].append(word)

    filler_ids = []
    matches = []
    seen = set()
    for sentence_id in order:
        sent_words = by_sentence[sentence_id]
        flat = []
        for index, word in enumerate(sent_words):
            for token in _normalise_tokens(word.get("text", "")):
                flat.append((token, index))
        for phrase in phrases:
            for start_index in range(len(flat) - len(phrase) + 1):
                if [token for token, _ in flat[start_index:start_index + len(phrase)]] != phrase:
                    continue
                involved = []
                for _, index in flat[start_index:start_index + len(phrase)]:
                    if index not in involved:
                        involved.append(index)
                if any(float(sent_words[index].get("probability", 1.0)) < min_probability
                       for index in involved):
                    continue
                ids = [sent_words[index]["id"] for index in involved]
                key = (tuple(ids), tuple(phrase))
                if key in seen:
                    continue
                seen.add(key)
                for word_id in ids:
                    if word_id not in filler_ids:
                        filler_ids.append(word_id)
                matches.append({"id": ids[0], "text": " ".join(phrase), "reason": "filler"})
    index_by_id = {word["id"]: position for position, word in enumerate(words)}
    filler_ids.sort(key=lambda word_id: index_by_id.get(word_id, 0))
    return {"filler_ids": filler_ids, "matches": matches}


def remove_fillers(transcript, lang="en", fillers=None, min_probability=0.6):
    """Return the filler word ids as a delete list for edit_by_transcript."""
    found = find_fillers(transcript, lang=lang, fillers=fillers, min_probability=min_probability)
    return {"delete": list(found["filler_ids"]), "filler_ids": found["filler_ids"],
            "matches": found["matches"]}
