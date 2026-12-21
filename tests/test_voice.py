"""A1757: tests for the voice chain - denoise, presence EQ, compression, de-ess.

Hermetic: temp files only under tmp_path, lavfi-generated media for the real
ffmpeg check, no network, no GPU, no real project data, and real calls to
audio.voice, audio.duck and cutdesk_mcp.tools_audio.
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio import duck as duck_module
from audio import voice as voice_module
from audio.voice import STAGE_ORDER, VOICE_PRESETS, store_voice_chain, voice_chain
from project.model import add_track, new_project, validate_project


def test_chain_order_highpass_afftdn_eq_compressor():
    built = voice_chain("voice", "podcast")
    assert built["chain"] == ["highpass", "afftdn", "equalizer", "acompressor", "deesser"]
    assert built["filter"] == (
        "[0:a]highpass=f=80,afftdn,equalizer=f=3000:t=q:w=1:g=3,"
        "acompressor=threshold=-18dB:ratio=3:attack=5:release=80,deesser[voice]"
    )


def test_presets_and_deesser_toggle():
    reel = voice_chain("voice", "reel")
    assert reel["chain"][-1] == "deesser"
    light = voice_chain("voice", "light")
    assert light["chain"] == ["highpass", "afftdn", "equalizer", "acompressor"]
    assert VOICE_PRESETS["podcast"]["presence_gain_db"] == 3.0
    assert VOICE_PRESETS["reel"]["presence_gain_db"] == 4.0
    assert VOICE_PRESETS["light"]["presence_gain_db"] == 2.0
    try:
        voice_chain("voice", "bogus")
    except ValueError as exc:
        assert "unknown voice preset 'bogus'" in str(exc)
    else:
        raise AssertionError("voice_chain('voice', 'bogus') did not raise ValueError")
    assert STAGE_ORDER == ("highpass", "afftdn", "arnndn", "equalizer",
                           "acompressor", "deesser")


def test_arnndn_used_only_when_model_exists(tmp_path):
    model_path = tmp_path / "rnnoise.rnnn"
    model_path.write_bytes(b"RNNN")
    built = voice_chain("voice", "podcast", arnndn_model=str(model_path))
    assert built["chain"] == ["highpass", "afftdn", "arnndn", "equalizer",
                              "acompressor", "deesser"]
    assert "arnndn=m=" in built["filter"]
    assert not built["warnings"]

    absent = voice_chain("voice", "podcast", arnndn_model=str(tmp_path / "absent.rnnn"))
    assert "arnndn" not in absent["chain"]
    assert any("falling back to afftdn" in w for w in absent["warnings"])
    assert "falling back to afftdn" in absent["note"]

    none_model = voice_chain("voice", "podcast", arnndn_model=None)
    assert "arnndn" not in none_model["chain"]
    assert not none_model["warnings"]
    assert "falling back to afftdn" not in none_model["note"]


def test_music_track_warns():
    built = voice_chain("music", "podcast")
    assert any("voice chain applied to 'music' track" in w for w in built["warnings"])
    assert built["chain"]


def test_store_voice_chain_in_render_settings():
    project = new_project("demo", "shorts")
    add_track(project, "t1", "audio")
    stored = store_voice_chain(project, "voice", "reel")
    validate_project(project)
    assert project["render_settings"]["voice_chain"]["preset"] == "reel"
    assert project["render_settings"]["voice_chain"]["stages"] == [
        "highpass", "afftdn", "equalizer", "acompressor", "deesser"]
    assert stored == project["render_settings"]["voice_chain"]


def test_voice_chain_before_duck_order():
    built = voice_chain("voice", "podcast")
    assert built["output_label"] == "[voice]"
    # The voice chain's [voice] output label is the voice label that
    # build_duck_filter takes, so the chain runs before the sidechaincompress
    # duck stage. At BASE build_duck_filter emits
    # "[voice]asplit[v1][vsc];[1:a][vsc]sidechaincompress=...", so the duck
    # stage starts right where the voice chain's [voice] label ends.
    ducked = duck_module.build_duck_filter(built["output_label"], "[1:a]")
    combined = built["filter"] + ";" + ducked
    assert combined.index("highpass=f=80") < combined.index("sidechaincompress=")
    assert "[voice]asplit" in combined


def test_tool_registry_and_handler():
    import cutdesk_mcp.tools
    import cutdesk_mcp.tools_audio

    registry = cutdesk_mcp.tools._ToolRegistry()
    cutdesk_mcp.tools_audio.register(registry)
    schema, handler = registry.tools["voice_chain"]
    assert schema["description"]
    assert isinstance(schema["properties"]["dry_run"].get("default", False), bool)
    assert schema["required"] == ["project_id"]
    assert schema["properties"]["track"]["default"] == "voice"
    assert schema["properties"]["preset"]["default"] == "podcast"

    dry = handler({"project_id": "p1", "preset": "podcast", "dry_run": True})
    assert dry["result"]["dry_run"] is True
    assert dry["note"]

    live = handler({"project_id": "p1", "track": "music", "preset": "light"})
    assert live["result"]["chain"] == ["highpass", "afftdn", "equalizer", "acompressor"]
    assert live["note"]

    try:
        handler({"project_id": "p1", "preset": "bogus"})
    except ValueError as exc:
        assert "unknown voice preset 'bogus'" in str(exc)
    else:
        raise AssertionError("handler with preset 'bogus' did not raise ValueError")


def test_ffmpeg_accepts_voice_chain_filter(tmp_path):
    built = voice_chain("voice", "podcast")
    out_path = tmp_path / "voice.raw"
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1:sample_rate=48000",
            "-filter_complex", built["filter"],
            "-map", "[voice]", "-ac", "1", "-ar", "48000", "-f", "s16le", str(out_path),
        ],
        capture_output=True, timeout=60,
    )
    assert result.returncode == 0
    assert out_path.stat().st_size > 0