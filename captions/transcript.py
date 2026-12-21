"""Word-level transcript model and edit-by-transcript for CutDesk.

Builds a stable, JSON-safe transcript from whisper word timings, maps words
from source time onto the project timeline, applies ripple deletes from
word, sentence or text-span selections, regenerates captions after an edit,
and finds filler words.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
import string

#: Configurable default filler lists per language.
FILLER_WORDS = {"en": ("um", "uh", "like", "you know", "sort of")}

_SENTENCE_ENDINGS = (".", "!", "?")
_WORD_ID_RE = re.compile(r"^w-(\d+)$")
_SENTENCE_ID_RE = re.compile(r"^s-(\d+)$")


class TranscriptStaleError(ValueError):
    """The transcript snapshot no longer matches the project; re-transcribe."""


def _normalise_word(text: str) -> str:
    return str(text).strip().lower().strip(string.punctuation).strip().lower()


def build_transcript(asset_ref, asset_version, words, clips, lang="en"):
    """Build a transcript dict from whisper word timings and a clip snapshot.

    ``words`` is the whisper shape ``[{"text", "start", "end"}]`` in source
    seconds plus an optional ``"probability"`` (default 1.0). Words are
    ordered by start; ids are stable ``"w-0001"``, ``"w-0002"``, ... A new
    sentence starts when the previous word text ends with ``.``, ``!`` or
    ``?`` or the gap to the next word is >= 0.8 s. ``clips`` is the snapshot
    ``[{"clip_id", "src_in", "src_out", "asset_version"}]``.
    """
    ordered = sorted(words or [], key=lambda word: float(word["start"]))
    out_words = []
    sentences = []
    current_sentence = None
    prev_word = None
    for index, word in enumerate(ordered, start=1):
        start_new = False
        if current_sentence is None:
            start_new = True
        elif prev_word is not None and str(prev_word["text"]).strip().endswith(_SENTENCE_ENDINGS):
            start_new = True
        elif prev_word is not None and float(word["start"]) - float(prev_word["end"]) >= 0.8:
            start_new = True
        if start_new:
            current_sentence = {"id": "s-{:03d}".format(len(sentences) + 1), "word_ids": [], "text": ""}
            sentences.append(current_sentence)
        word_id = "w-{:04d}".format(index)
        entry = {
            "id": word_id,
            "text": str(word["text"]),
            "start": float(word["start"]),
            "end": float(word["end"]),
            "probability": float(word.get("probability", 1.0)),
            "sentence_id": current_sentence["id"],
        }
        out_words.append(entry)
        current_sentence["word_ids"].append(word_id)
        if current_sentence["text"]:
            current_sentence["text"] += " " + entry["text"]
        else:
            current_sentence["text"] = entry["text"]
        prev_word = word
    return {
        "asset_ref": asset_ref,
        "asset_version": asset_version,
        "lang": lang,
        "clips": copy.deepcopy(list(clips or [])),
        "words": out_words,
        "sentences": sentences,
    }


def save_transcript(transcript, path) -> None:
    """Write a transcript dict as JSON at *path*."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")


def load_transcript(path) -> dict:
    """Read a transcript dict written by :func:`save_transcript`."""
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _video_tracks(project):
    return [track for track in project.get("tracks", []) if track.get("kind") == "video"]


def _find_word(transcript, word_id):
    for word in transcript.get("words", []):
        if word["id"] == word_id:
            return word
    return None


def map_word_to_timeline(transcript, word_id, project):
    """Map a transcript word from source time onto the project timeline.

    Returns ``{"start", "end"}`` in timeline seconds. A word outside every
    video-track clip raises ``ValueError``.
    """
    word = _find_word(transcript, word_id)
    if word is None:
        raise ValueError("Unknown word id '{}'; pass a word id from the transcript".format(word_id))
    for track in _video_tracks(project):
        for clip in track.get("clips", []):
            if clip["src_in"] <= word["start"] < clip["src_out"]:
                word_start = word["start"]
                timeline_time = clip["tl_in"] + (word_start - clip["src_in"])
                return {"start": round(timeline_time, 3),
                        "end": round(timeline_time + (word["end"] - word_start), 3)}
    raise ValueError("Word '{}' is outside every video clip".format(word_id))


def check_transcript_fresh(project, transcript) -> None:
    """Raise TranscriptStaleError when the transcript snapshot is out of date."""
    by_id = {}
    for track in _video_tracks(project):
        for clip in track.get("clips", []):
            by_id[clip["clip_id"]] = clip
    for entry in transcript.get("clips", []) or []:
        clip = by_id.get(entry.get("clip_id"))
        if clip is None:
            raise TranscriptStaleError(
                "transcript is stale: clip '{}' is missing from the project; "
                "re-transcribe (run transcribe_caption again)".format(entry.get("clip_id")))
        if (clip.get("src_in") != entry.get("src_in")
                or clip.get("src_out") != entry.get("src_out")):
            raise TranscriptStaleError(
                "transcript is stale: clip '{}' changed (src_in/src_out); "
                "re-transcribe (run transcribe_caption again)".format(entry.get("clip_id")))
    asset_versions = project.get("asset_versions")
    if isinstance(asset_versions, dict) and asset_versions:
        for asset_ref, sha256 in asset_versions.items():
            if sha256 != transcript.get("asset_version"):
                raise TranscriptStaleError(
                    "transcript is stale: asset '{}' version changed; "
                    "re-transcribe (run transcribe_caption again)".format(asset_ref))


def _resolve_delete(transcript, delete):
    """Resolve delete items to an ordered list of word ids."""
    words = list(transcript.get("words", []))
    by_id = {word["id"]: word for word in words}
    sentences = {sentence["id"]: sentence for sentence in transcript.get("sentences", [])}
    normalised = [_normalise_word(word["text"]) for word in words]
    joined = " ".join(normalised)
    resolved = []
    for item in delete or []:
        word_match = _WORD_ID_RE.match(str(item).strip())
        if word_match:
            if item not in by_id:
                raise ValueError(
                    "Unknown word id '{}'; pass a word id from the transcript "
                    "(w-<digits>), a sentence id (s-<digits>) or a text span".format(item))
            resolved.append(item)
            continue
        sentence_match = _SENTENCE_ID_RE.match(str(item).strip())
        if sentence_match:
            sentence = sentences.get(item)
            if sentence is None:
                raise ValueError(
                    "Unknown sentence id '{}'; pass a sentence id from the transcript "
                    "(s-<digits>), a word id (w-<digits>) or a text span".format(item))
            resolved.extend(sentence["word_ids"])
            continue
        span = " ".join(_normalise_word(part) for part in str(item).split()).strip()
        if span and span in joined:
            start = joined.index(span)
            end = start + len(span)
            window = []
            pos = 0
            for word, token in zip(words, normalised):
                token_start = pos
                token_end = pos + len(token)
                if token_start >= start and token_end <= end:
                    window.append(word["id"])
                pos = token_end + 1
            if window:
                resolved.extend(window)
                continue
        raise ValueError(
            "Unrecognised delete item '{}'; accepted forms are a word id "
            "(w-<digits>), a sentence id (s-<digits>) or a text span".format(item))
    seen = set()
    ordered = []
    for word_id in resolved:
        if word_id not in seen:
            seen.add(word_id)
            ordered.append(word_id)
    return ordered


def _clip_for_word(project, word):
    for track in _video_tracks(project):
        for clip in track.get("clips", []):
            if clip["src_in"] <= word["start"] < clip["src_out"]:
                return clip
    return None


def _build_ops(project, transcript, delete_ids, pad, crossfade):
    """Build merged ripple_delete ops for the deleted word ids."""
    intervals = {}
    for word_id in delete_ids:
        word = _find_word(transcript, word_id)
        if word is None:
            raise ValueError("Unknown word id '{}'; pass a word id from the transcript".format(word_id))
        clip = _clip_for_word(project, word)
        if clip is None:
            raise ValueError("Word '{}' is outside every video clip".format(word_id))
        mapped = map_word_to_timeline(transcript, word_id, project)
        start = max(mapped["start"] - pad, clip["tl_in"])
        end = min(mapped["end"] + pad, clip["tl_out"])
        intervals.setdefault(clip["clip_id"], []).append((start, end))
    ops = []
    for clip_id, spans in intervals.items():
        spans.sort()
        merged = []
        for start, end in spans:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        for start, end in merged:
            ops.append({"op": "ripple_delete", "track": "video", "clip_id": clip_id,
                        "start": round(start, 3), "end": round(end, 3),
                        "padding": pad, "crossfade": crossfade})
    ops.sort(key=lambda op: (op["start"], op["end"], op["clip_id"]))
    return ops


def _apply_ops(project, ops):
    """Apply ripple_delete ops in timeline order, closing each gap."""
    for op in ops:
        _apply_op(project, op)


def _apply_op(project, op):
    start = op["start"]
    end = op["end"]
    duration = end - start
    if duration <= 0:
        return
    target = None
    for track in _video_tracks(project):
        for clip in track.get("clips", []):
            if clip["clip_id"] == op["clip_id"] and clip["tl_in"] <= start < clip["tl_out"]:
                target = clip
                break
        if target is not None:
            break
    if target is None:
        return
    offset_in_clip = start - target["tl_in"]
    source_offset = offset_in_clip
    remainder = None
    if end < target["tl_out"]:
        remainder = {
            "clip_id": "{}-r1".format(target["clip_id"]),
            "asset_ref": target["asset_ref"],
            "src_in": target["src_in"] + source_offset + duration,
            "src_out": target["src_out"],
            "tl_in": end,
            "tl_out": target["tl_out"],
        }
    target["src_out"] = target["src_in"] + source_offset
    target["tl_out"] = target["tl_in"] + source_offset
    for track in project.get("tracks", []):
        for clip in track.get("clips", []):
            if clip is target:
                continue
            if clip["tl_in"] >= end:
                clip["tl_in"] -= duration
                clip["tl_out"] -= duration
            elif clip is remainder:
                continue
    if remainder is not None:
        remainder["tl_in"] = target["tl_out"]
        remainder["tl_out"] = target["tl_out"] + (remainder["src_out"] - remainder["src_in"])
        for track in _video_tracks(project):
            if target in track.get("clips", []):
                index = track["clips"].index(target)
                track["clips"].insert(index + 1, remainder)
                break
    else:
        if target["tl_in"] == target["tl_out"]:
            for track in _video_tracks(project):
                if target in track.get("clips", []):
                    track["clips"].remove(target)
                    break


def regenerate_captions(project, transcript):
    """Regenerate caption words on the edited timeline for the kept words.

    Each kept word is mapped with the same source-to-timeline rule on the
    edited project; words no longer covered by any clip are skipped.
    """
    captions = []
    for word in transcript.get("words", []):
        try:
            mapped = map_word_to_timeline(transcript, word["id"], project)
        except ValueError:
            continue
        captions.append({"text": word["text"], "start": mapped["start"], "end": mapped["end"]})
    return captions


def edit_by_transcript(project, transcript, delete, dry_run=False, pad=0.04, crossfade=0.01):
    """Ripple-delete words, sentences or text spans from a project copy.

    Returns ``{"ops", "project", "kept_text", "removed_text", "captions",
    "dry_run"}``. The input project is never mutated.
    """
    check_transcript_fresh(project, transcript)
    delete_ids = _resolve_delete(transcript, delete)
    by_id = {word["id"]: word for word in transcript.get("words", [])}
    deleted_set = set(delete_ids)
    kept = [word for word in transcript.get("words", []) if word["id"] not in deleted_set]
    removed = [word for word in transcript.get("words", []) if word["id"] in deleted_set]
    kept_text = " ".join(word["text"] for word in kept)
    removed_text = " ".join(word["text"] for word in removed)
    work = copy.deepcopy(project)
    all_words = len(transcript.get("words", [])) > 0 and len(deleted_set) >= len(transcript.get("words", []))
    if all_words:
        ops = []
        for track in _video_tracks(project):
            for clip in track.get("clips", []):
                ops.append({"op": "ripple_delete", "track": "video", "clip_id": clip["clip_id"],
                            "start": round(clip["tl_in"], 3), "end": round(clip["tl_out"], 3),
                            "padding": pad, "crossfade": crossfade})
        ops.sort(key=lambda op: (op["start"], op["end"], op["clip_id"]))
        for track in _video_tracks(work):
            track["clips"] = []
        result_project = work
    else:
        ops = _build_ops(work, transcript, delete_ids, pad, crossfade)
        if not dry_run:
            _apply_ops(work, ops)
        result_project = work
    if all_words:
        captions = []
    elif dry_run:
        captions = regenerate_captions(result_project, transcript)
    else:
        kept_only = {"words": [word for word in transcript.get("words", [])
                               if word["id"] not in deleted_set]}
        captions = regenerate_captions(result_project, kept_only)
    return {"ops": ops, "project": result_project, "kept_text": kept_text,
            "removed_text": removed_text, "captions": {"words": captions},
            "dry_run": bool(dry_run)}


def find_fillers(transcript, lang="en", fillers=None, min_probability=0.6):
    """Find filler words and multi-word filler phrases in a transcript.

    Single-word fillers match one normalised word; multi-word fillers match
    contiguous words in the same sentence. Candidates with a word
    probability below *min_probability* are dropped.
    """
    if fillers is None:
        fillers = FILLER_WORDS.get(lang, ())
    normalised_fillers = [" ".join(_normalise_word(part) for part in str(filler).split())
                          for filler in fillers]
    words = list(transcript.get("words", []))
    if not words:
        return {"filler_ids": [], "matches": []}
    sentence_bounds = {}
    for sentence in transcript.get("sentences", []):
        for index, word_id in enumerate(sentence["word_ids"]):
            sentence_bounds[word_id] = (sentence["id"], index, len(sentence["word_ids"]))
    filler_ids = []
    matches = []
    seen = set()
    for index, word in enumerate(words):
        tokens = [_normalise_word(part) for part in str(word["text"]).split()]
        for filler in normalised_fillers:
            if " " not in filler:
                if tokens != [filler]:
                    continue
                if float(word.get("probability", 1.0)) < min_probability:
                    continue
                if word["id"] not in seen:
                    seen.add(word["id"])
                    filler_ids.append(word["id"])
                matches.append({"id": word["id"], "text": word["text"],
                                "reason": "filler word '{}'".format(filler)})
            else:
                parts = filler.split()
                if len(parts) < 2 or index + len(parts) > len(words):
                    continue
                window = words[index:index + len(parts)]
                if [ _normalise_word(part) for part in
                     " ".join(str(w["text"]) for w in window).split() ] != parts:
                    continue
                if any(sentence_bounds.get(w["id"], (None,))[0] != sentence_bounds.get(word["id"], (None,))[0]
                       for w in window):
                    continue
                if any(float(w.get("probability", 1.0)) < min_probability for w in window):
                    continue
                for w in window:
                    if w["id"] not in seen:
                        seen.add(w["id"])
                        filler_ids.append(w["id"])
                matches.append({"id": word["id"],
                                "text": " ".join(w["text"] for w in window),
                                "reason": "filler phrase '{}'".format(filler)})
    return {"filler_ids": filler_ids, "matches": matches}


def remove_fillers(transcript, lang="en", fillers=None, min_probability=0.6):
    """Return a delete list for the fillers found in *transcript*."""
    found = find_fillers(transcript, lang=lang, fillers=fillers,
                         min_probability=min_probability)
    return {"delete": list(found["filler_ids"]), "filler_ids": found["filler_ids"],
            "matches": found["matches"]}
