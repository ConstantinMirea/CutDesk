"""A1758: transcript model, timeline mapping, ripple edits and filler words.

build_transcript turns word-level Whisper output (source seconds) into a
stable, JSON-safe transcript dict; map_word_to_timeline converts a word's
source time to project timeline time through its containing video clip;
edit_by_transcript ripple-deletes words, sentences or text spans (with
padding and a crossfade) and regenerates captions on the edited timeline;
find_fillers / remove_fillers detect configurable filler words, honouring
a minimum word probability.
"""

from __future__ import annotations

import copy
import json
import re
import string
from pathlib import Path


class TranscriptStaleError(ValueError):
    """Raised when a transcript snapshot no longer matches the project."""


#: Configurable default filler list per language.
FILLER_WORDS = {"en": ("um", "uh", "like", "you know", "sort of")}

_SENTENCE_ENDINGS = (".", "!", "?")
_GAP_SPLIT = 0.8
_PUNCTUATION = set(string.punctuation)
_WORD_ID_RE = re.compile(r"^w-\d+$")
_SENTENCE_ID_RE = re.compile(r"^s-\d+$")


def _normalise_tokens(text) -> list[str]:
    """Lowercase, strip punctuation and split *text* into tokens."""
    cleaned = "".join(ch for ch in str(text).lower() if ch not in _PUNCTUATION)
    return cleaned.split()


def _video_tracks(project: dict) -> list[dict]:
    tracks = project.get("tracks", [])
    video = [track for track in tracks if track.get("kind") == "video"]
    return video if video else list(tracks)


def _video_clips(project: dict) -> list[dict]:
    return [clip for track in _video_tracks(project) for clip in track.get("clips", [])]


def _clip_for_word(project: dict, word_start: float) -> dict | None:
    for clip in _video_clips(project):
        if float(clip["src_in"]) <= float(word_start) < float(clip["src_out"]):
            return clip
    return None


def build_transcript(asset_ref, asset_version, words, clips, lang="en"):
    """Build the transcript dict from Whisper-shaped words and clip snapshots."""
    ordered = sorted(words or [], key=lambda word: float(word["start"]))
    built_words = []
    sentences = []
    current = None
    previous = None
    for index, word in enumerate(ordered, start=1):
        if current is None or previous is not None and (
            str(previous["text"]).rstrip().endswith(_SENTENCE_ENDINGS)
            or float(word["start"]) - float(previous["end"]) >= _GAP_SPLIT
        ):
            current = {"id": "s-{:03d}".format(len(sentences) + 1), "word_ids": [], "text": ""}
            sentences.append(current)
        built = {
            "id": "w-{:04d}".format(index),
            "text": str(word["text"]),
            "start": float(word["start"]),
            "end": float(word["end"]),
            "probability": float(word.get("probability", word.get("prob", 1.0))),
            "sentence_id": current["id"],
        }
        built_words.append(built)
        current["word_ids"].append(built["id"])
        previous = word
    by_id = {word["id"]: word for word in built_words}
    for sentence in sentences:
        sentence["text"] = " ".join(by_id[word_id]["text"] for word_id in sentence["word_ids"])
    snapshot = [
        {
            "clip_id": clip["clip_id"],
            "src_in": float(clip["src_in"]),
            "src_out": float(clip["src_out"]),
            "asset_version": clip.get("asset_version", asset_version),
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


def save_transcript(transcript, path) -> dict:
    """Write *transcript* as JSON at *path*."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")
    return transcript


def load_transcript(path) -> dict:
    """Read a transcript dict previously written by save_transcript."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_transcript_fresh(project: dict, transcript: dict) -> bool:
    """Raise TranscriptStaleError if the transcript snapshot drifted from *project*."""
    by_id = {clip["clip_id"]: clip for clip in _video_clips(project)}
    for snapshot in transcript.get("clips", []):
        clip = by_id.get(snapshot["clip_id"])
        if (
            clip is None
            or float(clip["src_in"]) != float(snapshot["src_in"])
            or float(clip["src_out"]) != float(snapshot["src_out"])
        ):
            raise TranscriptStaleError(
                "transcript is stale: clip '{}' in the transcript snapshot no longer matches "
                "the project; re-transcribe (run transcribe_caption again)".format(snapshot["clip_id"])
            )
    asset_versions = project.get("asset_versions")
    if isinstance(asset_versions, dict) and transcript.get("asset_ref") in asset_versions:
        if asset_versions[transcript["asset_ref"]] != transcript.get("asset_version"):
            raise TranscriptStaleError(
                "transcript is stale: asset_version for '{}' changed since transcription; "
                "re-transcribe (run transcribe_caption again)".format(transcript["asset_ref"])
            )
        for snapshot in transcript.get("clips", []):
            if snapshot.get("asset_version") not in (None, asset_versions[transcript["asset_ref"]]):
                raise TranscriptStaleError(
                    "transcript is stale: asset_version for clip '{}' changed since transcription; "
                    "re-transcribe (run transcribe_caption again)".format(snapshot["clip_id"])
                )
    return True


def map_word_to_timeline(transcript: dict, word_id: str, project: dict) -> dict:
    """Return the timeline ``{"start", "end"}`` for *word_id* in *project*."""
    word = next((entry for entry in transcript.get("words", []) if entry["id"] == word_id), None)
    if word is None:
        raise ValueError("Unknown word id '{}': no such word in the transcript".format(word_id))
    for clip in _video_clips(project):
        if float(clip["src_in"]) <= float(word["start"]) < float(clip["src_out"]):
            word_start = float(word["start"])
            timeline_time = clip["tl_in"] + (word_start - clip["src_in"])
            return {"start": round(timeline_time, 3), "end": round(timeline_time + (float(word["end"]) - word_start), 3)}
    raise ValueError(
        "Word '{}' is outside every video clip; check that the transcript covers the "
        "project's video clips".format(word_id)
    )


def _resolve_delete(transcript: dict, delete) -> list[str]:
    """Resolve delete items (word ids, sentence ids, text spans) to word ids."""
    words = transcript.get("words", [])
    by_id = {word["id"]: word for word in words}
    sentences = {sentence["id"]: sentence for sentence in transcript.get("sentences", [])}
    deleted: list[str] = []

    def add(word_id: str) -> None:
        if word_id not in deleted:
            deleted.append(word_id)

    for item in delete or []:
        if isinstance(item, str) and _WORD_ID_RE.match(item):
            if item not in by_id:
                raise ValueError(
                    "Unknown word id '{}': pass a word id present in the transcript".format(item)
                )
            add(item)
        elif isinstance(item, str) and _SENTENCE_ID_RE.match(item):
            sentence = sentences.get(item)
            if sentence is None:
                raise ValueError(
                    "Unknown sentence id '{}': pass a sentence id present in the transcript".format(item)
                )
            for word_id in sentence["word_ids"]:
                add(word_id)
        else:
            tokens = _normalise_tokens(item)
            stream: list[tuple[int, str]] = []
            for index, word in enumerate(words):
                for token in _normalise_tokens(word["text"]):
                    stream.append((index, token))
            matched = None
            if tokens:
                for start in range(len(stream) - len(tokens) + 1):
                    if [token for _, token in stream[start:start + len(tokens)]] == tokens:
                        matched = sorted({index for index, _ in stream[start:start + len(tokens)]})
                        break
            if matched is None:
                raise ValueError(
                    "Unknown delete item '{}': accepted forms are a word id like 'w-0001', "
                    "a sentence id like 's-001', or a text span matching the transcript words".format(item)
                )
            for index in matched:
                add(words[index]["id"])
    return deleted


def _build_ops(project: dict, transcript: dict, deleted_ids, pad: float, crossfade: float) -> list[dict]:
    """Padded, clip-clamped, merged ripple_delete ops for *deleted_ids*."""
    spans: dict[str, list[list[float]]] = {}
    for word_id in deleted_ids:
        word = next(entry for entry in transcript["words"] if entry["id"] == word_id)
        clip = _clip_for_word(project, float(word["start"]))
        if clip is None:
            raise ValueError(
                "Word '{}' is outside every video clip; check that the transcript covers the "
                "project's video clips".format(word_id)
            )
        mapped = map_word_to_timeline(transcript, word_id, project)
        start = max(float(clip["tl_in"]), mapped["start"] - pad)
        end = min(float(clip["tl_out"]), mapped["end"] + pad)
        if end > start:
            spans.setdefault(clip["clip_id"], []).append([start, end])
    ops = []
    for clip_id, clip_spans in spans.items():
        clip_spans.sort()
        merged: list[list[float]] = []
        for start, end in clip_spans:
            if merged and start <= merged[-1][1] + 1e-9:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        for start, end in merged:
            ops.append({
                "op": "ripple_delete",
                "track": "video",
                "clip_id": clip_id,
                "start": round(start, 3),
                "end": round(end, 3),
                "padding": pad,
                "crossfade": crossfade,
            })
    ops.sort(key=lambda op: (op["start"], op["clip_id"]))
    return ops


def _apply_op(project: dict, op: dict) -> None:
    """Apply one ripple_delete op, then shift later clips earlier on every track."""
    target = None
    for track in _video_tracks(project):
        for index, clip in enumerate(track.get("clips", [])):
            if clip["clip_id"] == op["clip_id"]:
                target = (track, index, clip)
                break
        if target is not None:
            break
    if target is None:
        return
    track, index, clip = target
    duration = op["end"] - op["start"]
    tl_in, tl_out = float(clip["tl_in"]), float(clip["tl_out"])
    src_in, src_out = float(clip["src_in"]), float(clip["src_out"])
    start, end = float(op["start"]), float(op["end"])
    has_head = start > tl_in
    has_tail = end < tl_out
    if not has_head and not has_tail:
        track["clips"].pop(index)
    elif has_head and has_tail:
        clip["tl_out"] = start
        clip["src_out"] = src_in + (start - tl_in)
        remainder = dict(clip)
        remainder.update({
            "clip_id": "{}-r1".format(clip["clip_id"]),
            "src_in": src_in + (end - tl_in),
            "src_out": src_out,
            "tl_in": start,
            "tl_out": tl_out - duration,
        })
        track["clips"].insert(index + 1, remainder)
    elif has_head:
        clip["tl_out"] = start
        clip["src_out"] = src_in + (start - tl_in)
    else:
        clip["src_in"] = src_in + (end - tl_in)
        clip["tl_out"] = tl_out - duration
    for any_track in project.get("tracks", []):
        for any_clip in any_track.get("clips", []):
            if float(any_clip["tl_in"]) >= end:
                any_clip["tl_in"] = round(float(any_clip["tl_in"]) - duration, 3)
                any_clip["tl_out"] = round(float(any_clip["tl_out"]) - duration, 3)


def _apply_ops(project: dict, ops) -> dict:
    """Apply ops latest-first so earlier ops still see original coordinates."""
    for op in sorted(ops, key=lambda entry: entry["start"], reverse=True):
        _apply_op(project, op)
    return project


def regenerate_captions(project: dict, transcript: dict) -> list[dict]:
    """Kept transcript words remapped onto the (edited) *project* timeline."""
    captions = []
    for word in transcript.get("words", []):
        try:
            mapped = map_word_to_timeline(transcript, word["id"], project)
        except ValueError:
            continue
        captions.append({
            "text": word["text"],
            "start": round(mapped["start"], 3),
            "end": round(mapped["end"], 3),
        })
    return captions


def edit_by_transcript(project: dict, transcript: dict, delete, dry_run=False, pad=0.04, crossfade=0.01) -> dict:
    """Ripple-delete words, sentences or text spans from a deep copy of *project*."""
    check_transcript_fresh(project, transcript)
    words = transcript.get("words", [])
    order = {word["id"]: index for index, word in enumerate(words)}
    deleted_ids = _resolve_delete(transcript, delete)
    deleted_ids.sort(key=lambda word_id: order[word_id])
    deleted_set = set(deleted_ids)
    if words and deleted_set == {word["id"] for word in words}:
        ops = [
            {
                "op": "ripple_delete",
                "track": "video",
                "clip_id": clip["clip_id"],
                "start": round(float(clip["tl_in"]), 3),
                "end": round(float(clip["tl_out"]), 3),
                "padding": pad,
                "crossfade": crossfade,
            }
            for clip in _video_clips(project)
        ]
    else:
        ops = _build_ops(project, transcript, deleted_ids, pad, crossfade)
    edited = copy.deepcopy(project)
    _apply_ops(edited, ops)
    return {
        "ops": ops,
        "project": edited,
        "kept_text": " ".join(word["text"] for word in words if word["id"] not in deleted_set),
        "removed_text": " ".join(word["text"] for word in words if word["id"] in deleted_set),
        "captions": {"words": regenerate_captions(edited, transcript)},
        "dry_run": bool(dry_run),
    }


def find_fillers(transcript: dict, lang="en", fillers=None, min_probability=0.6) -> dict:
    """Find filler words/phrases; low-probability candidates are dropped."""
    if fillers is None:
        filler_list = FILLER_WORDS.get(lang, ())
    else:
        filler_list = tuple(fillers)
    phrases = []
    for entry in filler_list:
        tokens = _normalise_tokens(entry)
        if tokens:
            phrases.append(tokens)
    words = transcript.get("words", [])
    word_tokens = [_normalise_tokens(word["text"]) for word in words]
    stream: list[tuple[int, str]] = []
    for index, tokens in enumerate(word_tokens):
        for token in tokens:
            stream.append((index, token))
    covered: set[int] = set()
    matches: list[dict] = []
    for tokens in sorted((phrase for phrase in phrases if len(phrase) > 1), key=len, reverse=True):
        for start in range(len(stream) - len(tokens) + 1):
            if [token for _, token in stream[start:start + len(tokens)]] != tokens:
                continue
            indexes = sorted({index for index, _ in stream[start:start + len(tokens)]})
            if any(index in covered for index in indexes):
                continue
            if len({words[index].get("sentence_id") for index in indexes}) > 1:
                continue
            if any(float(words[index].get("probability", 1.0)) < min_probability for index in indexes):
                continue
            covered.update(indexes)
            matches.append({
                "id": words[indexes[0]]["id"],
                "text": " ".join(words[index]["text"] for index in indexes),
                "reason": "filler phrase",
            })
    for tokens in [phrase for phrase in phrases if len(phrase) == 1]:
        for index, tokens_of_word in enumerate(word_tokens):
            if index in covered or tokens_of_word != tokens:
                continue
            if float(words[index].get("probability", 1.0)) < min_probability:
                continue
            covered.add(index)
            matches.append({"id": words[index]["id"], "text": words[index]["text"], "reason": "filler word"})
    order = {word["id"]: index for index, word in enumerate(words)}
    matches.sort(key=lambda match: order[match["id"]])
    return {
        "filler_ids": [word["id"] for index, word in enumerate(words) if index in covered],
        "matches": matches,
    }


def remove_fillers(transcript: dict, lang="en", fillers=None, min_probability=0.6) -> dict:
    """Return the filler word ids as a delete list plus the find_fillers detail."""
    found = find_fillers(transcript, lang=lang, fillers=fillers, min_probability=min_probability)
    return {"delete": list(found["filler_ids"]), "filler_ids": found["filler_ids"], "matches": found["matches"]}
