"""Word-level transcripts, transcript edits and filler-word detection.

build_transcript turns whisper word timings (source seconds) into a stable,
JSON-safe transcript; edit_by_transcript ripples deletions of words, sentences
or text spans through a project; find_fillers / remove_fillers locate filler
words and phrases. No network, ffmpeg or GPU use lives here.
"""

from __future__ import annotations

import copy
import json
import re
import string
from pathlib import Path

#: Default filler phrases per language; a caller-supplied list replaces this.
FILLER_WORDS = {"en": ("um", "uh", "like", "you know", "sort of")}

_SENTENCE_ENDINGS = (".", "!", "?")
_WORD_ID_RE = re.compile(r"^w-\d+$")
_SENTENCE_ID_RE = re.compile(r"^s-\d+$")


class TranscriptStaleError(ValueError):
    """The transcript snapshot no longer matches the project clips/assets."""


def _normalise_word(text):
    return str(text or "").lower().strip().strip(string.punctuation).strip()


def _normalise_tokens(text):
    cleaned = str(text or "").lower()
    cleaned = "".join(ch for ch in cleaned if ch not in string.punctuation)
    return cleaned.split()


def _video_tracks(project):
    return [track for track in project.get("tracks", []) if track.get("kind") == "video"]


def _video_clips(project):
    clips = []
    for track in _video_tracks(project):
        clips.extend(track.get("clips", []))
    return clips


def build_transcript(asset_ref, asset_version, words, clips, lang="en"):
    ordered = sorted(words or [], key=lambda word: float(word["start"]))
    built_words = []
    sentences = []
    current_sentence = None
    previous = None
    for index, word in enumerate(ordered, start=1):
        new_sentence = previous is None
        if not new_sentence:
            prev_text = str(previous["text"]).strip()
            gap = float(word["start"]) - float(previous["end"])
            new_sentence = prev_text.endswith(_SENTENCE_ENDINGS) or gap >= 0.8
        if new_sentence:
            current_sentence = {
                "id": "s-{:03d}".format(len(sentences) + 1),
                "word_ids": [],
                "text": "",
            }
            sentences.append(current_sentence)
        built = {
            "id": "w-{:04d}".format(index),
            "text": str(word["text"]),
            "start": float(word["start"]),
            "end": float(word["end"]),
            "probability": float(word.get("probability", 1.0)),
            "sentence_id": current_sentence["id"],
        }
        built_words.append(built)
        current_sentence["word_ids"].append(built["id"])
        previous = word
    for sentence in sentences:
        sentence["text"] = " ".join(
            next(w["text"] for w in built_words if w["id"] == word_id)
            for word_id in sentence["word_ids"]
        )
    snapshot = []
    for clip in clips or []:
        snapshot.append({
            "clip_id": clip["clip_id"],
            "src_in": float(clip["src_in"]),
            "src_out": float(clip["src_out"]),
            "asset_version": clip.get("asset_version", asset_version),
        })
    return {
        "asset_ref": asset_ref,
        "asset_version": asset_version,
        "lang": lang,
        "clips": snapshot,
        "words": built_words,
        "sentences": sentences,
    }


def save_transcript(transcript, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf-8")
    return transcript


def load_transcript(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _find_word(transcript, word_id):
    for word in transcript.get("words", []):
        if word.get("id") == word_id:
            return word
    raise ValueError("unknown word id '{}'; pass a word id such as w-0001 from the transcript".format(word_id))


def _find_video_clip(word, project):
    for clip in _video_clips(project):
        if float(clip["src_in"]) <= float(word["start"]) < float(clip["src_out"]):
            return clip
    return None


def map_word_to_timeline(transcript, word_id, project):
    word = _find_word(transcript, word_id)
    clip = _find_video_clip(word, project)
    if clip is None:
        raise ValueError(
            "word '{}' is outside every video clip; re-transcribe or add a video clip covering its source time".format(word_id)
        )
    word_start = word["start"]
    timeline_time = clip["tl_in"] + (word_start - clip["src_in"])
    return {"start": timeline_time, "end": timeline_time + (word["end"] - word_start)}


def check_transcript_fresh(project, transcript):
    by_id = {clip["clip_id"]: clip for clip in _video_clips(project)}
    for entry in transcript.get("clips", []):
        clip = by_id.get(entry.get("clip_id"))
        if clip is None:
            raise TranscriptStaleError(
                "transcript is stale: clip '{}' is missing from the project; re-transcribe (run transcribe_caption again)".format(entry.get("clip_id"))
            )
        if float(clip["src_in"]) != float(entry["src_in"]) or float(clip["src_out"]) != float(entry["src_out"]):
            raise TranscriptStaleError(
                "transcript is stale: clip '{}' src_in/src_out changed (transcript {}-{}, project {}-{}); re-transcribe (run transcribe_caption again)".format(
                    entry["clip_id"], entry["src_in"], entry["src_out"], clip["src_in"], clip["src_out"]
                )
            )
    asset_versions = project.get("asset_versions")
    if isinstance(asset_versions, dict) and asset_versions:
        asset_ref = transcript.get("asset_ref")
        if asset_ref in asset_versions:
            if asset_versions[asset_ref] != transcript.get("asset_version"):
                raise TranscriptStaleError(
                    "transcript is stale: asset_version for '{}' changed; re-transcribe (run transcribe_caption again)".format(asset_ref)
                )
        elif transcript.get("asset_version") not in asset_versions.values():
            raise TranscriptStaleError(
                "transcript is stale: asset_version changed; re-transcribe (run transcribe_caption again)"
            )
    return True


def _resolve_delete_items(transcript, delete):
    words = list(transcript.get("words", []))
    by_id = {word["id"]: word for word in words}
    sentences = {sentence["id"]: sentence for sentence in transcript.get("sentences", [])}
    token_lists = [_normalise_tokens(word["text"]) for word in words]
    # Flat token stream, each token remembering its word index.
    flat = []
    for word_index, tokens in enumerate(token_lists):
        for token in tokens:
            flat.append((token, word_index))
    deleted_ids = []
    for item in delete or []:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                "delete item {!r} is not a valid form; pass a word id (w-0001), a sentence id (s-001) or a text span".format(item)
            )
        if _WORD_ID_RE.match(item):
            if item not in by_id:
                raise ValueError("unknown word id '{}'; pass a word id such as w-0001 from the transcript".format(item))
            deleted_ids.append(item)
        elif _SENTENCE_ID_RE.match(item):
            if item not in sentences:
                raise ValueError("unknown sentence id '{}'; pass a sentence id such as s-001 from the transcript".format(item))
            deleted_ids.extend(sentences[item]["word_ids"])
        else:
            wanted = _normalise_tokens(item)
            if not wanted:
                raise ValueError(
                    "delete item '{}' does not match any transcript text; pass a word id (w-0001), a sentence id (s-001) or a text span".format(item)
                )
            found = None
            for start in range(len(flat) - len(wanted) + 1):
                if [token for token, _ in flat[start:start + len(wanted)]] == wanted:
                    found = flat[start:start + len(wanted)]
                    break
            if found is None:
                raise ValueError(
                    "delete item '{}' does not match any transcript text; pass a word id (w-0001), a sentence id (s-001) or a text span".format(item)
                )
            for _, word_index in found:
                deleted_ids.append(words[word_index]["id"])
    ordered = [word["id"] for word in words if word["id"] in set(deleted_ids)]
    return ordered


def _apply_ops(project, ops):
    ops_by_clip = {}
    for op in ops:
        ops_by_clip.setdefault(op["clip_id"], []).append((float(op["start"]), float(op["end"])))

    def _shift_before(tl_in):
        return sum(round(float(op["end"]) - float(op["start"]), 3)
                   for op in ops if float(tl_in) >= float(op["end"]))

    for track in project.get("tracks", []):
        rebuilt = []
        for clip in track.get("clips", []):
            if track.get("kind") != "video":
                shift = _shift_before(float(clip["tl_in"]))
                if shift:
                    clip = dict(clip)
                    clip["tl_in"] = round(float(clip["tl_in"]) - shift, 3)
                    clip["tl_out"] = round(float(clip["tl_out"]) - shift, 3)
                rebuilt.append(clip)
                continue
            intervals = sorted(ops_by_clip.get(clip["clip_id"], []))
            if not intervals:
                shift = _shift_before(float(clip["tl_in"]))
                if shift:
                    clip = dict(clip)
                    clip["tl_in"] = round(float(clip["tl_in"]) - shift, 3)
                    clip["tl_out"] = round(float(clip["tl_out"]) - shift, 3)
                rebuilt.append(clip)
                continue
            cursor_src = float(clip["src_in"])
            cursor_tl = float(clip["tl_in"])
            # Prior clips' deletions already closed a gap before this clip.
            shift = _shift_before(float(clip["tl_in"]))
            piece_index = 0
            for start, end in intervals:
                start = max(start, float(clip["tl_in"]))
                end = min(end, float(clip["tl_out"]))
                if start > cursor_tl:
                    duration = round(start - cursor_tl, 3)
                    new_clip = dict(clip)
                    if piece_index:
                        new_clip["clip_id"] = "{}-r{}".format(clip["clip_id"], piece_index)
                    new_clip["src_in"] = round(cursor_src, 3)
                    new_clip["src_out"] = round(cursor_src + duration, 3)
                    new_clip["tl_in"] = round(cursor_tl - shift, 3)
                    new_clip["tl_out"] = round(new_clip["tl_in"] + duration, 3)
                    rebuilt.append(new_clip)
                    piece_index += 1
                cursor_src = round(float(clip["src_in"]) + (end - float(clip["tl_in"])), 3)
                shift = round(shift + (end - start), 3)
                cursor_tl = round(end, 3)
            if cursor_tl < float(clip["tl_out"]):
                duration = round(float(clip["tl_out"]) - cursor_tl, 3)
                new_clip = dict(clip)
                if piece_index:
                    new_clip["clip_id"] = "{}-r{}".format(clip["clip_id"], piece_index)
                new_clip["src_in"] = round(cursor_src, 3)
                new_clip["src_out"] = round(cursor_src + duration, 3)
                new_clip["tl_in"] = round(cursor_tl - shift, 3)
                new_clip["tl_out"] = round(new_clip["tl_in"] + duration, 3)
                rebuilt.append(new_clip)
        track["clips"] = rebuilt
    return project


def edit_by_transcript(project, transcript, delete, dry_run=False, pad=0.04, crossfade=0.01):
    check_transcript_fresh(project, transcript)
    deleted_ids = _resolve_delete_items(transcript, delete)
    by_id = {word["id"]: word for word in transcript.get("words", [])}
    working = copy.deepcopy(project)
    intervals_by_clip = {}
    for word_id in deleted_ids:
        word = by_id[word_id]
        clip = _find_video_clip(word, working)
        if clip is None:
            raise ValueError(
                "word '{}' is outside every video clip; re-transcribe or add a video clip covering its source time".format(word_id)
            )
        mapped = map_word_to_timeline(transcript, word_id, working)
        start = max(float(clip["tl_in"]), round(float(mapped["start"]) - pad, 3))
        end = min(float(clip["tl_out"]), round(float(mapped["end"]) + pad, 3))
        intervals_by_clip.setdefault(clip["clip_id"], []).append((start, end))
    ops = []
    for clip_id, intervals in intervals_by_clip.items():
        intervals.sort()
        merged = []
        for start, end in intervals:
            if merged and start <= merged[-1][1] + 1e-9:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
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
    ops.sort(key=lambda op: (op["start"], op["end"], op["clip_id"]))
    if deleted_ids and len(deleted_ids) == len(transcript.get("words", [])):
        # Every word is gone: the ops cover the padded word ranges only, but
        # deleting all words must empty the video track (spec step 3). Widen
        # each clip's op range to its whole timeline span, merging overlaps
        # on the same clip, so _apply_ops removes every piece.
        full_by_clip = {}
        for clip in _video_clips(working):
            full_by_clip[clip["clip_id"]] = (float(clip["tl_in"]), float(clip["tl_out"]))
        ops = [
            {
                "op": "ripple_delete",
                "track": "video",
                "clip_id": clip_id,
                "start": round(start, 3),
                "end": round(end, 3),
                "padding": pad,
                "crossfade": crossfade,
            }
            for clip_id, (start, end) in sorted(
                full_by_clip.items(), key=lambda item: item[1][0]
            )
        ]
    edited = _apply_ops(working, ops)
    deleted_set = set(deleted_ids)
    kept_words = [word for word in transcript.get("words", []) if word["id"] not in deleted_set]
    removed_words = [word for word in transcript.get("words", []) if word["id"] in deleted_set]
    return {
        "ops": ops,
        "project": edited,
        "kept_text": " ".join(word["text"] for word in kept_words),
        "removed_text": " ".join(word["text"] for word in removed_words),
        "captions": {"words": regenerate_captions(edited, transcript)},
        "dry_run": bool(dry_run),
    }


def regenerate_captions(project_after, transcript):
    captions = []
    for word in transcript.get("words", []):
        try:
            mapped = map_word_to_timeline(transcript, word["id"], project_after)
        except ValueError:
            continue
        captions.append({
            "text": word["text"],
            "start": round(float(mapped["start"]), 3),
            "end": round(float(mapped["end"]), 3),
        })
    return captions


def find_fillers(transcript, lang="en", fillers=None, min_probability=0.6):
    if fillers is None:
        fillers = FILLER_WORDS.get(lang, ())
    phrases = []
    for filler in fillers:
        tokens = _normalise_tokens(filler)
        if tokens:
            phrases.append((tokens, str(filler)))
    phrases.sort(key=lambda pair: -len(pair[0]))
    words = list(transcript.get("words", []))
    normalised = [_normalise_tokens(word["text"]) for word in words]
    filler_ids = []
    matches = []
    index = 0
    while index < len(words):
        matched = None
        for tokens, raw in phrases:
            length = len(tokens)
            if index + length > len(words):
                continue
            if any(words[index + offset]["sentence_id"] != words[index]["sentence_id"] for offset in range(length)):
                continue
            flat = []
            for offset in range(length):
                flat.extend(normalised[index + offset])
            if flat != tokens:
                continue
            if any(float(words[index + offset].get("probability", 1.0)) < min_probability for offset in range(length)):
                continue
            matched = (length, raw)
            break
        if matched is None:
            index += 1
            continue
        length, raw = matched
        ids = [words[index + offset]["id"] for offset in range(length)]
        filler_ids.extend(ids)
        matches.append({
            "id": ids[0],
            "text": " ".join(words[index + offset]["text"] for offset in range(length)),
            "reason": "filler phrase" if length > 1 else "filler word",
        })
        index += length
    return {"filler_ids": filler_ids, "matches": matches}


def remove_fillers(transcript, lang="en", fillers=None, min_probability=0.6):
    found = find_fillers(transcript, lang=lang, fillers=fillers, min_probability=min_probability)
    return {"delete": list(found["filler_ids"]), "filler_ids": list(found["filler_ids"]), "matches": found["matches"]}
