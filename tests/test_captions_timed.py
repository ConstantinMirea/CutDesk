"""A1778 P1-9: timed, branded captions — phrase cues, timed ASS, async GPU
transcription, CUDA→CPU whisper fallback and config-driven whisper settings.

Every test here drives the real functions in captions/whisper.py,
captions/burn.py and cutdesk_mcp/tools_media.py; only the model, the queue
submit and the media resolution are mocked.
"""

import json
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import captions.burn as burn
import captions.whisper as whisper
import cutdesk_mcp.tools_media as tools_media
import engine.config as engine_config
import jobqueue.jobs as jobs_module
import project.assets as assets
import project.store as store_module
from captions.whisper import group_cues

CUDA_MISSING = 'CUDA device unavailable for Whisper; set [whisper] device = "cpu"'
LONG_WORDS = ["colourful", "afternoon", "conversation", "together", "friendship"]


class FakeWord:
    """A faster-whisper word: .word / .start / .end / .probability."""

    def __init__(self, word, start, end, probability=1.0):
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability


class FakeSegment:
    def __init__(self, words):
        self.words = words


class FakeWhisperModel:
    """Stand-in for faster_whisper.WhisperModel recording the kwargs it got."""

    last_init_kwargs = None
    last_model_name = None
    last_audio_path = None

    def __init__(self, model_name, **kwargs):
        type(self).last_model_name = model_name
        type(self).last_init_kwargs = dict(kwargs)
        self.model_name = model_name
        self.init_kwargs = dict(kwargs)

    def transcribe(self, audio_path, word_timestamps=False):
        type(self).last_audio_path = str(audio_path)
        words = [FakeWord("hello world.", 0.0, 0.5), FakeWord("again.", 2.0, 2.4)]
        return iter((FakeSegment(words),)), object()


def _install_fake_whisper(monkeypatch):
    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    monkeypatch.setattr(whisper, "_check_av_compatibility", lambda: None)
    return fake_module


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path, monkeypatch):
    """Keep engine.config (and the store work dir) inside tmp_path for every test.

    engine.config raises ConfigError("Missing config file") when its CONFIG_PATH
    does not exist, so a valid base config.toml is written before the reload and
    the module-level cache is restored afterwards so later tests never observe a
    stale config or a leaked E:/work directory.
    """
    monkeypatch.setattr(engine_config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(engine_config, "LOCAL_CONFIG_PATH", tmp_path / "config.local.toml")
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    original_work_dir = store_module.DEFAULT_WORK_DIR
    monkeypatch.setattr(store_module, "DEFAULT_WORK_DIR", str(tmp_path), raising=False)
    engine_config.reload()
    try:
        yield tmp_path
    finally:
        (tmp_path / "config.local.toml").unlink(missing_ok=True)
        engine_config.CONFIG_PATH = REPO_ROOT / "config.toml"
        engine_config.LOCAL_CONFIG_PATH = REPO_ROOT / "config.local.toml"
        store_module.DEFAULT_WORK_DIR = original_work_dir
        engine_config.reload()


def test_transcribe_caption_submits_async_gpu_job(tmp_path, monkeypatch):
    """The handler queues one GPU job and never runs whisper inline."""
    calls: list[dict] = []
    FakeWhisperModel.last_audio_path = None
    FakeWhisperModel.last_init_kwargs = None
    FakeWhisperModel.last_model_name = None

    def _fake_submit(fn, *args, needs_gpu=False, **kwargs):
        calls.append({"fn": fn, "needs_gpu": needs_gpu, "args": args})
        return "job-42"

    monkeypatch.setattr(jobs_module, "submit", _fake_submit)
    monkeypatch.setattr(assets, "resolve_project_media",
                        lambda project_id, asset_id=None, track_kinds=("voice", "video"),
                        require_audio=False, work_dir=None: str(tmp_path / "clip.wav"))
    # A spy on the model proves the handler body itself stays non-blocking.
    _install_fake_whisper(monkeypatch)
    engine_config.CONFIG_PATH.write_text('[whisper]\nmodel = "base"\ndevice = "cpu"\n',
                                         encoding="utf-8")
    engine_config.reload()

    response = tools_media._transcribe_caption({"project_id": "clipproj"})

    assert response["result"]["job_id"] == "job-42"
    assert response["result"]["status"] == "queued"
    assert FakeWhisperModel.last_audio_path is None      # whisper did not run yet
    assert len(calls) == 1 and calls[0]["needs_gpu"] is False

    # The queued job carries the config-driven settings and runs the real chain.
    result = calls[0]["fn"]()
    assert result["word_count"] == 2
    assert FakeWhisperModel.last_init_kwargs["device"] == "cpu"
    assert FakeWhisperModel.last_model_name == "base"
    assert FakeWhisperModel.last_audio_path == str(tmp_path / "clip.wav")
    project_dir = store_module._project_dir("clipproj", None)
    assert (project_dir / "transcript.json").is_file()
    assert (project_dir / "transcripts" / "clipproj.srt").is_file()
    assert (project_dir / "transcripts" / "clipproj.vtt").is_file()


def test_cuda_missing_falls_back_to_cpu(monkeypatch):
    """A CUDA request with no CUDA runtime retries on the CPU with int8."""
    _install_fake_whisper(monkeypatch)
    monkeypatch.setattr(whisper, "_cuda_available", lambda: False)
    words = whisper.transcribe("clip.wav", {"model": "base", "device": "cuda",
                                            "compute_type": "float16",
                                            "allow_cpu": True})
    assert FakeWhisperModel.last_init_kwargs == {"device": "cpu", "compute_type": "int8"}
    assert FakeWhisperModel.last_model_name == "base"
    assert [word["text"] for word in words] == ["hello world.", "again."]
    assert all("prob" in word for word in words)


def test_cuda_missing_without_allow_cpu_raises(monkeypatch):
    """allow_cpu=False turns the missing CUDA runtime into a named fix-it error."""
    _install_fake_whisper(monkeypatch)
    monkeypatch.setattr(whisper, "_cuda_available", lambda: False)
    with pytest.raises(RuntimeError) as excinfo:
        whisper.transcribe("clip.wav", {"model": "base", "device": "cuda",
                                        "allow_cpu": False})
    assert CUDA_MISSING in str(excinfo.value)
    assert 'allow_cpu = true' in str(excinfo.value)


def test_group_cues_breaks_on_gap_and_punctuation():
    """Punctuation closes a cue; a gap > 0.6 s opens a new one; long cues take 2 lines."""
    words = [
        {"text": "hello", "start": 0.0, "end": 0.4},
        {"text": "world.", "start": 0.5, "end": 0.9},   # punctuation closes the cue
        {"text": "again", "start": 3.0, "end": 3.4},    # gap > 0.6 opens a new cue
        {"text": "please", "start": 3.5, "end": 3.9},
    ]
    cues = group_cues(words, max_chars=10)
    assert len(cues) == 2
    assert cues[0]["text"] == "HELLO WORLD."
    assert cues[0]["start"] == 0.0 and cues[0]["end"] == 0.9
    assert cues[0]["lines"] == ["hello", "world."]      # max 32 -> split at max_chars
    assert cues[1]["start"] == 3.0 and cues[1]["end"] == 3.9
    assert len(cues[1]["lines"]) == 2                   # max 2 lines per cue

    # The default style keeps every line within ~32 characters.
    default_cues = group_cues([{"text": word, "start": float(index),
                                "end": float(index) + 0.4}
                               for index, word in enumerate(LONG_WORDS)])
    assert default_cues, "words group into cues"
    assert all(len(line) <= 32 for cue in default_cues for line in cue["lines"])


def test_write_transcript_json(tmp_path):
    """transcripts/<asset_id>.json holds words with prob plus segments; .srt and .vtt sit next to it."""
    words = [{"text": "hello", "start": 1.2, "end": 1.5, "prob": 0.9},
             {"text": "world", "start": 2.2, "end": 2.5, "prob": 0.8}]
    segments = [{"start": 1.2, "end": 2.5, "text": "hello world"}]
    payload = whisper.write_transcript(tmp_path, "clip-a", words, segments)

    json_path = tmp_path / "transcripts" / "clip-a.json"
    srt_path = tmp_path / "transcripts" / "clip-a.srt"
    vtt_path = tmp_path / "transcripts" / "clip-a.vtt"
    assert json_path.is_file() and srt_path.is_file() and vtt_path.is_file()

    stored = json.loads(json_path.read_text(encoding="utf-8"))
    assert stored["asset_id"] == "clip-a"
    assert [word["text"] for word in stored["words"]] == ["hello", "world"]
    assert stored["words"][0] == {"text": "hello", "start": 1.2, "end": 1.5, "prob": 0.9}
    assert stored["segments"] == segments
    assert payload["words"][0]["prob"] == 0.9
    assert srt_path.read_text(encoding="utf-8").startswith("1\n")
    assert vtt_path.read_text(encoding="utf-8").startswith("WEBVTT\n\n")


def test_build_ass_timed_cues(tmp_path):
    """build_ass writes PlayRes, one Style line, a fontsdir line and timed Dialogue cues."""
    words = [
        {"text": "hello", "start": 1.2, "end": 1.5},
        {"text": "world", "start": 1.6, "end": 2.0},
    ]
    style = {"font": str(tmp_path / "fonts" / "Anton-Regular.ttf"), "fill": "#ffffff",
             "outline_color": "#000000", "outline_width": 7,
             "backdrop": {"color": "#000000", "opacity": 0.60}}
    out_path = tmp_path / "captions.ass"
    script = burn.build_ass(words, style, width=1080, height=1920, output_path=out_path)

    assert out_path.read_text(encoding="utf-8") == script
    assert "PlayResX: 1080" in script and "PlayResY: 1920" in script
    assert "Anton-Regular" in script                     # Fontname = the font file stem
    assert "0:00:01.20" in script and "0:00:02.00" in script
    assert "text='CAPTION'" not in script                # no hardcoded caption literal
    assert "CAPTION" not in script                       # ...nor anywhere in the script
    # The two words are one phrase cue: one Dialogue line, 1.20 -> 2.00.
    assert script.count("Dialogue: 0,") == 1
    assert "Dialogue: 0,0:00:01.20,0:00:02.00," in script
    assert all("HELLO" in line and "WORLD" in line for line in script.splitlines()
               if line.startswith("Dialogue: 0,"))
    assert "fontsdir" in script and str(tmp_path / "fonts") in script

    style_lines = [line for line in script.splitlines() if line.startswith("Style: Captions,")]
    assert len(style_lines) == 1
    assert ",3," in style_lines[0]                       # BorderStyle = 3 (border box)
    assert ",538,1" in style_lines[0]                     # MarginV = round(1920 * 0.28)
    assert "&H00FFFFFF" in style_lines[0]                 # PrimaryColour from fill


def test_brand_schema_keys(tmp_path):
    """brand.json flat keys map onto the style vocabulary; a bad manifest gives the placeholder."""
    manifest = tmp_path / "brand.json"
    manifest.write_text(json.dumps({
        "color": "#ff0000",
        "highlight_color": "#00ff00",
        "outline": "#123456",
        "backdrop": "#010203",
        "fonts": {"display_captions": {"file": "fonts/Anton-Regular.ttf"}},
    }), encoding="utf-8")

    style = burn.load_caption_style(manifest)
    assert style["fill"] == "#ff0000"
    assert style["highlight"] == "#00ff00"
    assert style["outline_color"] == "#123456"
    assert style["backdrop"] == {"color": "#010203", "opacity": 0.60}
    assert style["font"] == str(tmp_path / "fonts" / "Anton-Regular.ttf")

    # A missing or unreadable manifest still returns the same placeholder object.
    assert burn.load_caption_style(tmp_path / "missing.json") is burn.PUBLIC_PLACEHOLDER_STYLE


def test_resolve_whisper_config_reads_engine_config(tmp_path):
    """Whisper settings come from the unified config; allow_cpu defaults to True."""
    config = whisper.resolve_whisper_config()
    assert config["model"] == "base"                      # config.toml [whisper] model
    assert config["allow_cpu"] is True
    engine_config.LOCAL_CONFIG_PATH.write_text(
        '[whisper]\nmodel = "medium"\ndevice = "cuda"\ncompute_type = "float16"\n'
        'allow_cpu = false\n', encoding="utf-8")
    engine_config.reload()
    resolved = whisper.resolve_whisper_config()
    assert resolved["model"] == "medium"
    assert resolved["device"] == "cuda"
    assert resolved["compute_type"] == "float16"
    assert resolved["allow_cpu"] is False


def test_build_ass_translated_words_still_break_on_clip_change(tmp_path):
    words = [
        {"text": "bonjour", "start": 0.0, "end": 0.3, "src_clip_id": "c1"},
        {"text": "monde", "start": 0.3, "end": 0.6, "src_clip_id": "c1"},
        {"text": "au", "start": 0.6, "end": 0.9, "src_clip_id": "c2"},
        {"text": "revoir", "start": 0.9, "end": 1.2, "src_clip_id": "c2"},
    ]
    dialogues = [line for line in burn.build_ass(words, {}).splitlines()
                 if line.startswith("Dialogue: 0,")]
    assert len(dialogues) == 2
    assert "BONJOUR" in dialogues[0] and "MONDE" in dialogues[0] and "AU" not in dialogues[0]
    assert "AU" in dialogues[1] and "REVOIR" in dialogues[1] and "BONJOUR" not in dialogues[1]