"""A2036: multi-clip transcription must land words on the timeline."""

import copy
import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WORDS = {
    "/src/a.mp4": [
        {"text": "hello", "start": 0.0, "end": 0.4},
        {"text": "world", "start": 5.2, "end": 5.8},
        {"text": "crossing", "start": 9.5, "end": 10.5},
        {"text": "later", "start": 7.0, "end": 7.4},
    ],
    "/src/b.mp4": [
        {"text": "bravo", "start": 2.0, "end": 2.4},
        {"text": "bravoend", "start": 5.8, "end": 6.5},
    ],
    "/src/c.mp4": [
        {"text": "charlie", "start": 0.5, "end": 0.9},
        {"text": "late", "start": 3.2, "end": 3.6},
    ],
}


def _project():
    return {
        "name": "demo", "preset": "youtube", "version": 1, "tracks": [
            {"track_id": "v0", "kind": "video", "clips": [
                {"clip_id": "c1", "asset_ref": "a", "src_in": 0.0, "src_out": 10.0, "tl_in": 0.0, "tl_out": 10.0},
                {"clip_id": "c2", "asset_ref": "b", "src_in": 2.0, "src_out": 6.0, "tl_in": 10.0, "tl_out": 14.0},
                {"clip_id": "c3", "asset_ref": "a", "src_in": 5.0, "src_out": 9.0, "tl_in": 14.0, "tl_out": 16.0, "speed": 2.0},
                {"clip_id": "c4", "asset_ref": "c", "src_in": 0.0, "src_out": 3.0, "tl_in": 16.0, "tl_out": 19.0},
            ]},
        ],
    }


@pytest.fixture()
def run_handler(tmp_path):
    import captions.transcript as real_transcript

    whisper = mock.MagicMock(name="captions.whisper")
    whisper.resolve_whisper_config.return_value = {"device": "cpu"}
    whisper.transcribe.side_effect = lambda path, config: copy.deepcopy(WORDS[str(path)])
    whisper.export_srt.side_effect = lambda *a, **k: None
    whisper.export_vtt.side_effect = lambda *a, **k: None
    burn = mock.MagicMock(name="captions.burn")
    burn.load_caption_style.return_value = {"font": "fonts/Anton-Regular.ttf"}
    burn.stabilize_word_durations.side_effect = lambda words: copy.deepcopy(list(words))
    assets = mock.MagicMock(name="project.assets")
    assets.resolve_project_media_all.return_value = [
        {"asset_ref": "a", "path": "/src/a.mp4"},
        {"asset_ref": "b", "path": "/src/b.mp4"},
        {"asset_ref": "c", "path": "/src/c.mp4"},
    ]
    assets.resolve_project_media.return_value = "/src/a.mp4"
    store = mock.MagicMock(name="project.store")
    store.open_project.return_value = _project()
    jobs = mock.MagicMock(name="jobqueue.jobs")
    captured = {}

    def _submit(fn, *args, **kwargs):
        captured["fn"] = fn
        return "job-1"

    jobs.submit.side_effect = _submit
    captions_parent = mock.MagicMock(name="captions")
    captions_parent.whisper = whisper
    captions_parent.burn = burn
    captions_parent.transcript = real_transcript
    jobqueue_parent = mock.MagicMock(name="jobqueue")
    jobqueue_parent.jobs = jobs
    project_parent = mock.MagicMock(name="project")
    project_parent.store = store
    project_parent.assets = assets
    mocks = {
        "captions": captions_parent, "captions.whisper": whisper,
        "captions.burn": burn, "captions.transcript": real_transcript,
        "jobqueue": jobqueue_parent, "jobqueue.jobs": jobs,
        "project": project_parent, "project.store": store,
        "project.assets": assets,
    }
    with mock.patch.dict(sys.modules, mocks):
        import cutdesk_mcp.tools_media as tools_media
        result = tools_media._transcribe_caption(
            {"project_id": "demo", "project_dir": str(tmp_path)})
        assert result["result"]["status"] == "queued"
        outcome = captured["fn"]()
    return outcome, tmp_path, whisper, burn


def test_multiclip_transcribes_each_file_once_and_maps_timeline(run_handler):
    outcome, tmp_path, whisper, _burn = run_handler
    assert whisper.transcribe.call_count == 3
    assert sorted(str(c.args[0]) for c in whisper.transcribe.call_args_list) == [
        "/src/a.mp4", "/src/b.mp4", "/src/c.mp4"]
    words = outcome["words"]
    assert [(w["text"], w["start"], w["end"]) for w in words] == [
        ("hello", 0.0, 0.4), ("world", 5.2, 5.8), ("later", 7.0, 7.4),
        ("crossing", 9.5, 10.0), ("bravo", 10.0, 10.4), ("bravoend", 13.8, 14.0),
        ("world", 14.1, 14.4), ("later", 15.0, 15.2), ("charlie", 16.5, 16.9)]
    assert [w["start"] for w in words] == sorted(w["start"] for w in words)
    stored = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    assert [w["id"] for w in stored["words"]] == ["w-{:04d}".format(i) for i in range(1, 10)]
    assert [(w["text"], w["start"], w["end"]) for w in stored["words"]] == [
        (w["text"], w["start"], w["end"]) for w in words]
    assert len(stored["clips"]) == 4
    assert {c["clip_id"] for c in stored["clips"]} == {"c1", "c2", "c3", "c4"}


def test_multiclip_words_carry_source_fields(run_handler):
    _outcome, tmp_path, _whisper, _burn = run_handler
    stored = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    by_text = {}
    for word in stored["words"]:
        by_text.setdefault(word["text"], []).append(word)
    assert by_text["hello"][0]["src_start"] == 0.0
    assert by_text["hello"][0]["src_end"] == 0.4
    assert by_text["hello"][0]["src_asset_ref"] == "a"
    # The speed-2 reuse of file a: timeline divided by 2, source kept raw.
    world_speed = [w for w in by_text["world"] if w["start"] > 10][0]
    assert world_speed["src_start"] == 5.2 and world_speed["src_end"] == 5.8
    assert world_speed["src_asset_ref"] == "a"
    assert by_text["bravoend"][0]["end"] == 14.0  # cut at clip end
    assert by_text["bravoend"][0]["src_end"] == 6.5


def test_multiclip_words_carry_clip_id(run_handler):
    _outcome, tmp_path, _whisper, _burn = run_handler
    stored = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    by_text = {}
    for word in stored["words"]:
        by_text.setdefault(word["text"], []).append(word)
    assert by_text["hello"][0]["src_clip_id"] == "c1"
    world_c1 = [w for w in by_text["world"] if w["src_start"] == 5.2 and w["start"] == 5.2][0]
    assert world_c1["src_clip_id"] == "c1"
    later_c1 = [w for w in by_text["later"] if w["src_start"] == 7.0 and w["start"] == 7.0][0]
    assert later_c1["src_clip_id"] == "c1"
    assert by_text["crossing"][0]["src_clip_id"] == "c1"
    assert by_text["bravo"][0]["src_clip_id"] == "c2"
    assert by_text["bravoend"][0]["src_clip_id"] == "c2"
    world_c3 = [w for w in by_text["world"] if w["start"] == 14.1][0]
    assert world_c3["src_start"] == 5.2
    assert world_c3["src_clip_id"] == "c3"
    later_c3 = [w for w in by_text["later"] if w["start"] == 15.0][0]
    assert later_c3["src_clip_id"] == "c3"
    assert by_text["charlie"][0]["src_clip_id"] == "c4"
    # The same asset_ref "a" is reused under two clip ids, so the clip id,
    # not the source, is what distinguishes the c1 and c3 words.
    assert world_c1["src_asset_ref"] == "a" and world_c3["src_asset_ref"] == "a"
    assert later_c1["src_asset_ref"] == "a" and later_c3["src_asset_ref"] == "a"


def test_multiclip_build_ass_never_mixes_clips(run_handler):
    from captions.burn import build_ass

    _outcome, tmp_path, _whisper, _burn = run_handler
    stored = json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8"))
    dialogues = [line for line in build_ass(stored["words"], {"uppercase": True}).splitlines()
                 if line.startswith("Dialogue: 0,")]
    # Eight cues: the c3 "world"/"later" pair sits exactly 0.6s apart, so
    # group_cues keeps them in one cue; every other word is gap- or
    # clip-separated from its neighbour.
    assert len(dialogues) == 8
    crossing_cue = [line for line in dialogues if line.startswith("Dialogue: 0,0:00:09.50,0:00:10.00,")]
    assert len(crossing_cue) == 1
    assert "CROSSING" in crossing_cue[0] and "BRAVO" not in crossing_cue[0]
    bravo_cue = [line for line in dialogues if line.startswith("Dialogue: 0,0:00:10.00,0:00:10.40,")]
    assert len(bravo_cue) == 1
    assert "BRAVO" in bravo_cue[0] and "CROSSING" not in bravo_cue[0]
    # Unique per-clip markers never share a Dialogue line across clips.
    for first, second in (("CROSSING", "BRAVO"), ("CROSSING", "BRAVOEND"),
                          ("CROSSING", "CHARLIE"), ("BRAVO", "CHARLIE"),
                          ("BRAVOEND", "CHARLIE")):
        assert not any(first in line and second in line for line in dialogues)
    bravoend_cues = [line for line in dialogues if "BRAVOEND" in line]
    assert len(bravoend_cues) == 1
    assert bravoend_cues[0].startswith("Dialogue: 0,0:00:13.80,0:00:14.00,")


def test_edit_by_transcript_cuts_source_clip(run_handler):
    from captions.transcript import edit_by_transcript, load_transcript

    _outcome, tmp_path, _whisper, _burn = run_handler
    transcript = load_transcript(tmp_path / "transcript.json")
    # w-0005 is "bravo", held by clip c2 (file b, src 2..6).
    result = edit_by_transcript(_project(), transcript, ["w-0005"], dry_run=True)
    assert result["ops"]
    assert all(op["clip_id"] == "c2" for op in result["ops"])
    assert result["removed_text"] == "bravo"


def test_one_clip_matches_single_file_times(tmp_path, monkeypatch):
    from captions import transcript as transcript_module
    from captions.burn import build_ass
    from captions.transcript import build_transcript

    project = {"name": "one", "preset": "shorts", "tracks": [
        {"track_id": "v0", "kind": "video", "clips": [
            {"clip_id": "c1", "asset_ref": "a", "src_in": 0.0, "src_out": 10.0,
             "tl_in": 0.0, "tl_out": 10.0}]}]}
    snapshot = [{"clip_id": "c1", "src_in": 0.0, "src_out": 10.0, "asset_ref": "a", "asset_version": "v"}]
    built = build_transcript("a", "v", WORDS["/src/a.mp4"][:2], snapshot)
    assert [(w["text"], w["start"], w["end"]) for w in built["words"]] == [
        ("hello", 0.0, 0.4), ("world", 5.2, 5.8)]
    assert build_ass(WORDS["/src/a.mp4"][:2], {"font": "fonts/Anton-Regular.ttf"}).startswith("[Script Info]")


def test_wide_project_dimensions():
    from captions.burn import build_ass, build_karaoke_ass
    from captions.translate import _project_dimensions, _to_ass

    assert _project_dimensions({"preset": "youtube"}) == (1920, 1080)
    words = [{"text": "hello", "start": 0.0, "end": 0.4}]
    style = {"font": "fonts/Anton-Regular.ttf", "uppercase": True, "fill": "#ffffff",
             "highlight": "#ffd400", "outline_width": 7, "outline_color": "#000000"}
    ass = build_ass(words, style, width=1920, height=1080)
    assert "PlayResX: 1920" in ass and "PlayResY: 1080" in ass
    style_line = [line for line in ass.splitlines() if line.startswith("Style:")][0]
    assert "Anton-Regular,60," in style_line
    assert ",108,1" in ass  # margin_v = round(1080 * 0.10)
    assert "; fontsdir:" in ass
    karaoke = build_karaoke_ass(style, words, width=1920, height=1080)
    assert "PlayResX: 1920" in karaoke and "PlayResY: 1080" in karaoke
    assert ",108,1" in karaoke
    assert "; fontsdir:" in karaoke
    translated = _to_ass([{"text": "hola", "start": 0.0, "end": 0.4}], "es", width=1920, height=1080)
    assert "PlayResX: 1920" in translated and "PlayResY: 1080" in translated
    assert "; fontsdir:" in translated
