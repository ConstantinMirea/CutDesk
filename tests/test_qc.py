"""A1935: tests for visual.qc ffmpeg quality checks."""

import subprocess

import pytest

from visual.qc import (
    CHECKS,
    _best_lag,
    _default_extract_envelope,
    check_audio_dropout,
    check_av_drift,
    check_black,
    check_clipping,
    check_frozen,
    check_garbled_text,
    check_lip_sync,
    qc,
)


def _aperiodic_envelope(n=40):
    # Deterministic aperiodic sequence (hash-like, unique autocorrelation peak).
    return [((i * 2654435761) % 1000) / 1000.0 + ((i * i) % 7) * 0.05 for i in range(n)]


def _mouth_shifted_by_5(speech):
    return [0.0] * 5 + speech[:-5]


class _FakeRegistry:
    def __init__(self):
        self.tools = {}

    def add(self, name, description, schema, handler, write=False):
        self.tools[name] = {"description": description, "schema": schema, "handler": handler, "write": write}


def test_garbled_text_detected():
    result = check_garbled_text("x.mp4", ocr=lambda path: "h3ll0 w0rld @@@", judge=lambda text: True)
    assert result["name"] == "check_garbled_text"
    assert result["passed"] is False
    assert "skipped" not in result or not result.get("skipped")


def test_garbled_text_passes_when_judge_says_fine():
    result = check_garbled_text("x.mp4", ocr=lambda path: "Hello world", judge=lambda text: False)
    assert result["passed"] is True


def test_garbled_text_skips_no_on_screen_text():
    for empty in ("", "   "):
        result = check_garbled_text("x.mp4", ocr=lambda path, e=empty: e, judge=lambda text: True)
        assert result["skipped"] is True
        assert result["detail"] == "no on-screen text"


def test_garbled_text_skips_not_configured():
    for ocr, judge in ((None, lambda t: True), (lambda p: "text", None), (None, None)):
        result = check_garbled_text("x.mp4", ocr=ocr, judge=judge)
        assert result["skipped"] is True
        assert result["detail"].startswith("not configured:")


def test_lip_sync_200ms_lag():
    speech = _aperiodic_envelope()
    mouth = _mouth_shifted_by_5(speech)
    result = check_lip_sync("x.mp4", detect_faces=lambda path: [{"mouth_box": (0, 0, 4, 4)}], extract_envelope=lambda *a, **k: (speech, mouth))
    assert result["name"] == "check_lip_sync"
    assert abs(result["offset_ms"] - 200) <= 40
    assert result["confidence"] > 0


def test_best_lag_sign_and_tie_break():
    speech = _aperiodic_envelope()
    assert _best_lag(speech, _mouth_shifted_by_5(speech)) == 5
    # Exact tie: all-equal envelopes give the same score at every lag -> lag 0.
    assert _best_lag([1.0] * 8, [1.0] * 8) == 0


def test_default_extract_envelope_real_signal(tmp_path):
    # The real ffmpeg lavfi fixture is exercised through _av (testsrc2 + sine)
    # even though _default_extract_envelope itself consumes decoded frames;
    # frames/speech_samples below mirror what ffmpeg decoding would yield.
    src = _av(tmp_path, "env.mp4", "testsrc2=size=64x64:rate=25:duration=2", 2)
    assert src.exists()
    # Synthetic frames varying inside mouth_box, speech samples varying.
    frames = []
    for i in range(11):
        frames.append([[(i * i * 29 + c * 11) % 256 for c in range(8)] for _ in range(8)])
    speech_samples = [float(((i * 37) % 90) - 45) for i in range(800)]
    speech_env, mouth_env = _default_extract_envelope(str(src), frames, (0, 0, 8, 8), speech_samples, 1000)
    assert len(speech_env) >= 2 and len(mouth_env) >= 2
    assert len(set(speech_env)) > 1
    assert len(set(mouth_env)) > 1
    assert any(v != 0.0 for v in speech_env)
    assert any(v != 0.0 for v in mouth_env)


def test_qc_tool_registered_read_only():
    from cutdesk_mcp import tools_intel
    registry = _FakeRegistry()
    tools_intel.register(registry)
    assert "qc" in registry.tools
    entry = registry.tools["qc"]
    assert entry["write"] is False
    assert entry["schema"].get("required", []) == []
    assert set(entry["schema"]["properties"]) == {"output", "project"}



def _make(cmd, tmp_path, name):
    out = tmp_path / name
    argv = list(cmd) + [str(out)]
    proc = subprocess.run(
        argv, check=False, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    assert proc.returncode == 0, "ffmpeg failed: {}\n{}".format(argv, proc.stderr)
    return out


def _audio_sine(tmp_path, name, volume):
    return _make(
        ["ffmpeg", "-hide_banner", "-y", "-nostats", "-f", "lavfi",
         "-i", "sine=frequency=440:sample_rate=44100:duration=1",
         "-af", "volume={}".format(volume), "-t", "1", "-c:a", "pcm_s16le"],
        tmp_path, name)


def _av(tmp_path, name, video_source, video_duration, audio_volume="0.5"):
    return _make(
        ["ffmpeg", "-hide_banner", "-y", "-nostats",
         "-f", "lavfi", "-i", video_source,
         "-f", "lavfi",
         "-i", "sine=frequency=440:sample_rate=44100:duration={}".format(video_duration),
         "-filter_complex", "[1:a]volume={}[a]".format(audio_volume),
         "-map", "0:v", "-map", "[a]", "-t", str(video_duration)],
        tmp_path, name)


@pytest.fixture(scope="module")
def clean_fixture(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qc-clean")
    return _av(tmp, "clean.mp4",
               "testsrc2=size=128x128:rate=25:duration=2", 2)


@pytest.fixture(scope="module")
def clean_audio(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qc-clean-audio")
    return _audio_sine(tmp, "clean.wav", 0.5)


@pytest.fixture(scope="module")
def clipped_audio(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qc-clipped")
    return _audio_sine(tmp, "clipped.wav", 8)


@pytest.fixture(scope="module")
def black_fixture(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qc-black")
    return _av(tmp, "black.mp4", "color=c=black:size=128x128:rate=25:duration=1", 1)


@pytest.fixture(scope="module")
def frozen_fixture(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qc-frozen")
    return _av(tmp, "frozen.mp4", "color=c=red:size=128x128:rate=25:duration=2", 2)


@pytest.fixture(scope="module")
def dropout_fixture(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("qc-dropout")
    # Volume filters live inside filter_complex; no -af combined with it.
    return _make(
        ["ffmpeg", "-hide_banner", "-y", "-nostats",
         "-f", "lavfi",
         "-i", "sine=frequency=440:sample_rate=44100:duration=1",
         "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=44100",
         "-filter_complex",
         "[0:a]volume=0.5[loud];[1:a]atrim=0:1.5,volume=0[silent];"
         "[loud][silent]concat=n=2:v=0:a=1[a]",
         "-map", "[a]", "-c:a", "pcm_s16le"],
        tmp, "dropout.wav")


def test_checks_contains_exactly_five_ffmpeg_checks():
    assert CHECKS == [
        "check_black", "check_frozen", "check_audio_dropout",
        "check_av_drift", "check_clipping",
    ]


def test_qc_basic_loudness_missing_fails(monkeypatch):
    import engine.preview as preview
    import engine.ffmpeg as ffmpeg_mod
    # No black_start, no silence_start, no "I: ... LUFS" line.
    monkeypatch.setattr(ffmpeg_mod, "run_command", lambda *args, **kwargs: "Duration: 00:00:01.00, start: 0.000000\n")
    # preview bound its own ffmpeg module object; patch through it too.
    monkeypatch.setattr(preview.ffmpeg, "run_command", lambda *args, **kwargs: "Duration: 00:00:01.00, start: 0.000000\n")
    result = preview.qc_basic("x.mp4")
    loudness = [item for item in result["items"] if item["check"] == "loudness"]
    assert len(loudness) == 1
    assert loudness[0]["status"] == "fail"
    assert loudness[0]["detail"] == "no integrated loudness reported"
    assert result["overall"] == "fail"


def test_qc_overall_on_clean_fixture(clean_fixture):
    result = qc(clean_fixture)
    assert result["passed"] is True
    assert result["overall"] is True
    assert list(result["checks"].keys()) == CHECKS
    for name in CHECKS:
        assert result["checks"][name]["passed"] is True, result["checks"][name]


def test_check_clipping_fails_on_saturated_sine(clipped_audio):
    assert check_clipping(clipped_audio)["passed"] is False


def test_check_clipping_passes_on_clean_sine(clean_audio):
    assert check_clipping(clean_audio)["passed"] is True


def test_check_black_detects_prefixed_pair(black_fixture):
    assert check_black(black_fixture)["passed"] is False


def test_check_black_passes_on_clean_fixture(clean_fixture):
    assert check_black(clean_fixture)["passed"] is True


def test_check_frozen_detects_prefixed_pair(frozen_fixture):
    assert check_frozen(frozen_fixture)["passed"] is False


def test_check_frozen_passes_on_clean_fixture(clean_fixture):
    assert check_frozen(clean_fixture)["passed"] is True


def test_check_audio_dropout_fails_on_dropout_fixture(dropout_fixture):
    assert check_audio_dropout(dropout_fixture)["passed"] is False


def test_check_audio_dropout_passes_on_continuous_audio(clean_audio):
    assert check_audio_dropout(clean_audio)["passed"] is True


def test_check_av_drift_passes_when_streams_align(clean_fixture):
    assert check_av_drift(clean_fixture)["passed"] is True
