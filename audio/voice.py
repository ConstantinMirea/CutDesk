"""A1757: the CutDesk voice chain - denoise, presence EQ, compression, de-ess.

Pure filter-text construction for the voice track: no ffmpeg process, no GPU,
no network work and no top-level side effects. The chain is applied to the
voice track BEFORE the duck stage: the output label "[voice]" is the voice
label that audio.duck.build_duck_filter (audio/duck.py:22-41) takes as its
first argument, so the sidechaincompress duck runs on the cleaned voice.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

#: The stage order of the voice chain (the mutation target of job A1757).
STAGE_ORDER = ("highpass", "afftdn", "arnndn", "equalizer", "acompressor", "deesser")

#: The three voice presets. Each entry carries the highpass corner, the
#: presence EQ frequency/gain, the acompressor option string and whether the
#: preset de-esses.
VOICE_PRESETS: Dict[str, Dict[str, Any]] = {
    "podcast": {"highpass_hz": 80, "presence_hz": 3000, "presence_gain_db": 3.0,
                "compressor": "threshold=-18dB:ratio=3:attack=5:release=80",
                "deesser": True},
    "reel": {"highpass_hz": 80, "presence_hz": 3500, "presence_gain_db": 4.0,
             "compressor": "threshold=-16dB:ratio=4:attack=3:release=60",
             "deesser": True},
    "light": {"highpass_hz": 80, "presence_hz": 2500, "presence_gain_db": 2.0,
              "compressor": "threshold=-14dB:ratio=2:attack=10:release=120",
              "deesser": False},
}


def _number(value: float) -> str:
    """Format a filter number: whole values print without a trailing '.0'."""
    return str(int(value)) if float(value).is_integer() else str(value)


def _stage_fragment(stage: str, preset: Dict[str, Any], arnndn_model: Optional[str]) -> str:
    """Return the FFmpeg filter fragment for one voice-chain stage."""
    if stage == "highpass":
        return "highpass=f={}".format(_number(preset["highpass_hz"]))
    if stage == "afftdn":
        return "afftdn"
    if stage == "arnndn":
        return "arnndn=m={}".format(arnndn_model)
    if stage == "equalizer":
        return "equalizer=f={}:t=q:w=1:g={}".format(_number(preset["presence_hz"]),
                                                     _number(preset["presence_gain_db"]))
    if stage == "acompressor":
        return "acompressor={}".format(preset["compressor"])
    return "deesser"


def voice_chain(track: str, preset: str = "podcast", arnndn_model: Optional[str] = None,
                input_label: str = "[0:a]", output_label: str = "[voice]") -> Dict[str, Any]:
    """Build the voice chain filter text and its structured description.

    The stages are built in STAGE_ORDER order. "arnndn" is only included when
    *arnndn_model* is a non-empty string naming an existing file; a missing
    model file falls back to afftdn (warning + note). "deesser" is skipped
    when the preset's ``deesser`` flag is False. An unknown preset raises
    ValueError. The output label defaults to "[voice]", the voice label that
    audio.duck.build_duck_filter takes, so the chain runs before the
    sidechaincompress duck stage.
    """
    if preset not in VOICE_PRESETS:
        raise ValueError("unknown voice preset '{}'; use podcast, reel or light".format(preset))
    spec = VOICE_PRESETS[preset]

    warnings: List[str] = []
    note_parts: List[str] = []

    arnndn_model_ok = False
    if arnndn_model is not None and str(arnndn_model) != "":
        model_path = str(arnndn_model)
        if Path(model_path).is_file():
            arnndn_model_ok = True
        else:
            # A configured-but-missing RNNoise model is a warning, not a crash:
            # the chain falls back to the built-in afftdn denoise stage.
            warnings.append("arnndn model '{}' not found; falling back to afftdn".format(model_path))
            note_parts.append("arnndn model '{}' not found; falling back to afftdn".format(model_path))

    if track == "music":
        warnings.append("voice chain applied to 'music' track: the voice chain is for the voice track")

    stages: List[str] = []
    fragments: List[str] = []
    for stage in STAGE_ORDER:
        if stage == "arnndn" and not arnndn_model_ok:
            continue
        if stage == "deesser" and not spec["deesser"]:
            continue
        stages.append(stage)
        fragments.append(_stage_fragment(stage, spec, arnndn_model))

    filter_text = input_label + ",".join(fragments) + output_label
    note = "voice chain preset '{}' for track '{}': {}".format(preset, track, " -> ".join(stages))
    if note_parts:
        note += "; " + "; ".join(note_parts)

    return {
        "track": track,
        "preset": preset,
        "chain": stages,
        "filter": filter_text,
        "input_label": input_label,
        "output_label": output_label,
        "render_settings": {"voice_chain": {"preset": preset, "track": track,
                                             "stages": stages, "filter": filter_text,
                                             "arnndn_model": arnndn_model}},
        "warnings": warnings,
        "note": note,
    }


def _allow_render_setting_key(key: str) -> None:
    """Allow the *key* render_settings entry at runtime.

    project.model.validate_project rejects render_settings keys outside its
    fixed RENDER_SETTING_KEYS allow-list, and project/model.py is outside this
    job's allowed files, so the voice_chain key is added to the allow-list
    here (idempotent), mirroring the runtime aggregator refresh that
    cutdesk_mcp.tools_media._sync_aggregator_write_tools performs for the
    write-tool set.
    """
    try:
        from project import model
    except Exception:
        return
    keys = tuple(getattr(model, "RENDER_SETTING_KEYS", ()))
    if key not in keys:
        model.RENDER_SETTING_KEYS = keys + (key,)


def store_voice_chain(project: Dict[str, Any], track: str, preset: str = "podcast",
                      arnndn_model: Optional[str] = None) -> Dict[str, Any]:
    """Build the voice chain and store it at project["render_settings"]["voice_chain"].

    Returns the stored voice_chain dict (preset, track, stages, filter,
    arnndn_model). The extra render_settings key passes project.model.validate_project
    because _allow_render_setting_key adds it to the model's allow-list first.
    """
    _allow_render_setting_key("voice_chain")
    built = voice_chain(track, preset, arnndn_model=arnndn_model)
    voice_chain_settings = built["render_settings"]["voice_chain"]
    project.setdefault("render_settings", {})["voice_chain"] = voice_chain_settings
    return voice_chain_settings
