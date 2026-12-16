"""Small, swappable FFmpeg command layer."""

from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path
from typing import Any

from engine.probe import probe_asset


def run_command(cmd: list[str]) -> str:
    """Run an FFmpeg command and return its standard output as text."""
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load CutDesk configuration, resolving the default from the repository root."""
    config_path = Path(path) if path is not None else Path(__file__).resolve().parents[1] / "config.toml"
    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)
    if config["server"].get("lan"):
        config["server"]["bind"] = "0.0.0.0"
    return config


def get_ffmpeg_version() -> str:
    """Return the FFmpeg version token from the first line of ``ffmpeg -version``."""
    first_line = run_command(["ffmpeg", "-version"]).splitlines()[0]
    parts = first_line.split()
    if len(parts) < 3 or parts[0].lower() != "ffmpeg" or parts[1].lower() != "version":
        raise ValueError("unexpected ffmpeg -version output")
    return parts[2]


def detect_nvenc_nvdec() -> dict[str, bool]:
    """Detect NVIDIA encoder and decoder support advertised by FFmpeg."""
    encoders = run_command(["ffmpeg", "-hide_banner", "-encoders"]).lower()
    return {
        "nvenc": "h264_nvenc" in encoders or "hevc_nvenc" in encoders,
        "nvdec": any(name in encoders for name in ("h264_cuvid", "hevc_cuvid", "av1_cuvid", "nvdec")),
    }


def import_asset(path: str | Path) -> dict[str, Any]:
    """Probe a source asset and use its content hash as its stable identifier."""
    probe = probe_asset(path)
    return {"asset_id": probe["sha256"], "probe": probe}
