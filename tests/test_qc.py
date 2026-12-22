"""A1935: tests for visual.qc ffmpeg quality checks."""

import subprocess

import pytest

from visual.qc import (
    CHECKS,
    check_audio_dropout,
    check_av_drift,
    check_black,
    check_clipping,
    check_frozen,
    qc,
)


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
