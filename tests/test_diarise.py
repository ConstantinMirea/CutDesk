"""A1910: tests for captions/diarise.py and build_transcript speaker copy."""

import copy
import json

import pytest
from unittest import mock

import captions.diarise as diarise_module
from captions.diarise import (
    DiariseNotConfigured,
    SPEAKER_COLOURS,
    active_speaker,
    diarise,
    label_transcript,
    speaker_colour,
)
from captions.transcript import build_transcript


def _registry(tmp_path, asset_id="asset-1", duration=2.0):
    """Write a real-shape registry: {asset_id: entry} at <tmp>/assets/index.json."""
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF")
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "index.json").write_text(
        json.dumps(
            {
                asset_id: {
                    "path": str(audio),
                    "probe": {
                        "sha256": asset_id,
                        "duration": duration,
                        "audio_channels": 2,
                        "audio_codec": "pcm_s16le",
                    },
                    "imported_at": "2026-01-01T00:00:00+00:00",
                    "imported_by": "test",
                }
            }
        ),
        encoding="utf-8",
    )
    return str(tmp_path)


def _diarise_with_backend(tmp_path, segments, **kwargs):
    """Call diarise() with only the backend loader mocked."""
    work_dir = _registry(tmp_path)
    with mock.patch.object(
        diarise_module, "_load_backend", return_value=list(segments)
    ):
        return diarise("asset-1", work_dir=work_dir, **kwargs)


def test_diarise_not_configured_names_config_key(tmp_path):
    work_dir = _registry(tmp_path)
    # No backend mocked and no speechbrain installed: the real loader's
    # import check must raise DiariseNotConfigured naming diarise.backend.
    with pytest.raises(DiariseNotConfigured, match="diarise\\.backend"):
        diarise("asset-1", work_dir=work_dir)


def test_diarise_unknown_backend_rejected(tmp_path):
    work_dir = _registry(tmp_path)
    with mock.patch.object(
        diarise_module.config, "get_config", return_value={"diarise": {"backend": "bogus"}}
    ):
        with pytest.raises(ValueError, match="diarise.backend"):
            diarise("asset-1", work_dir=work_dir)


def test_diarise_one_speaker(tmp_path):
    result = _diarise_with_backend(
        tmp_path,
        [{"start": 0.0, "end": 2.0, "speaker": "S1"}],
        num_speakers=1,
    )
    assert result["asset_id"] == "asset-1"
    assert result["num_speakers"] == 1
    assert result["config_key"] == "diarise.backend"
    assert result["segments"] == [{"start": 0.0, "end": 2.0, "speaker": "S1"}]

    transcript = {"words": [{"start": 0.0, "end": 0.5}, {"start": 1.0, "end": 1.5}]}
    labelled = label_transcript(transcript, result["segments"])
    assert [word["speaker"] for word in labelled["words"]] == ["S1", "S1"]


def test_diarise_forces_one_speaker_over_backend_segments(tmp_path):
    # num_speakers=1 forces a single S1 segment over the whole duration.
    result = _diarise_with_backend(
        tmp_path,
        [
            {"start": 0.0, "end": 1.0, "speaker": "S1"},
            {"start": 1.0, "end": 2.0, "speaker": "S2"},
        ],
        num_speakers=1,
    )
    assert result["num_speakers"] == 1
    assert result["segments"] == [{"start": 0.0, "end": 2.0, "speaker": "S1"}]


def test_largest_overlap_boundary_word():
    segments = [
        {"start": 0.0, "end": 1.0, "speaker": "S1"},
        {"start": 1.0, "end": 2.0, "speaker": "S2"},
    ]
    # Word 0.9-1.3 crosses the boundary at 1.0: S1 covers 0.1s, S2 0.3s.
    transcript = {"words": [{"text": "cross", "start": 0.9, "end": 1.3}]}
    labelled = label_transcript(transcript, segments)
    assert labelled["words"][0]["speaker"] == "S2"
    # NOT the segment that starts at/before the word start.
    assert labelled["words"][0]["speaker"] != "S1"


def test_word_outside_every_segment_gets_none():
    segments = [{"start": 0.0, "end": 1.0, "speaker": "S1"}]
    labelled = label_transcript({"words": [{"start": 5.0, "end": 5.5}]}, segments)
    assert labelled["words"][0]["speaker"] is None


def test_overlapping_segments_resolve_by_overlap():
    # Both segments fully cover the word; equal overlap -> later segment.
    segments = [
        {"start": 0.0, "end": 2.0, "speaker": "S1"},
        {"start": 0.0, "end": 2.0, "speaker": "S2"},
    ]
    labelled = label_transcript({"words": [{"start": 0.5, "end": 1.0}]}, segments)
    assert labelled["words"][0]["speaker"] == "S2"

    # S2 covers the word more (0.9s vs 0.4s) -> S2.
    segments = [
        {"start": 0.0, "end": 0.9, "speaker": "S1"},
        {"start": 0.2, "end": 2.0, "speaker": "S2"},
    ]
    labelled = label_transcript({"words": [{"start": 0.5, "end": 1.4}]}, segments)
    assert labelled["words"][0]["speaker"] == "S2"

    # S1 covers the word more -> S1 even though S2 is later.
    labelled = label_transcript(
        {"words": [{"start": 0.5, "end": 1.4}]},
        [
            {"start": 0.0, "end": 2.0, "speaker": "S1"},
            {"start": 1.0, "end": 2.0, "speaker": "S2"},
        ],
    )
    assert labelled["words"][0]["speaker"] == "S1"


def test_label_transcript_does_not_mutate_input():
    transcript = {"words": [{"start": 0.0, "end": 0.5}]}
    original = copy.deepcopy(transcript)
    label_transcript(transcript, [{"start": 0.0, "end": 1.0, "speaker": "S1"}])
    assert transcript == original


def test_active_speaker_hint_and_gap():
    words = [
        {"start": 0.0, "end": 1.0, "speaker": "S1"},
        {"start": 2.0, "end": 3.0, "speaker": "S2"},
    ]
    assert active_speaker(words, 0.5) == "S1"
    assert active_speaker(words, 2.5) == "S2"
    assert active_speaker(words, 1.5) is None  # gap
    assert active_speaker(words, 1.0) is None  # [start, end) excludes end
    assert active_speaker({"words": words}, 0.5) == "S1"


def test_speaker_colours_distinct():
    assert len(SPEAKER_COLOURS) >= 6
    assert len(set(SPEAKER_COLOURS.values())) == len(SPEAKER_COLOURS)
    for key, value in SPEAKER_COLOURS.items():
        assert key.startswith("S") and value.startswith("#")
    assert speaker_colour("S1") == SPEAKER_COLOURS["S1"]
    assert speaker_colour(None) == "#FFFFFF"
    assert speaker_colour("S99") == "#FFFFFF"
    assert speaker_colour("unknown") == "#FFFFFF"


def test_build_transcript_keeps_speaker():
    words = [
        {"text": "Hello", "start": 0.0, "end": 0.5, "speaker": "S2"},
        {"text": "world", "start": 0.6, "end": 1.0},
    ]
    built = build_transcript("ref", "v1", words, [])
    assert built["words"][0]["speaker"] == "S2"
    assert "speaker" not in built["words"][1]
