"""A1725: one config source for every module; no hardcoded internal paths.

Merge priority is config.toml < config.local.toml < env (CUTDESK_WORK_DIR,
CUTDESK_MCP_TOKEN). The merged dict is cached in a module global and served
until reload() clears it. Python 3.12 stdlib only (tomllib); no new deps.
"""

from __future__ import annotations

import os
from pathlib import Path
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.toml"
LOCAL_CONFIG_PATH = REPO_ROOT / "config.local.toml"


class ConfigError(ValueError):
    """Raised for a missing base config, a malformed file or a refused path."""


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge override over base: tables merged key by key, other values replaced."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _read_toml(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as err:
        message = str(err)
        if "line" not in message.lower():
            # tomllib reports "Invalid value (at end of document)" without a
            # position for some inputs (e.g. an unterminated array); append the
            # offending line so the error always carries line information.
            message = f"{message} (line {text.count(chr(10)) + 1})"
        raise ConfigError(f"Malformed {path}: {message}") from err


def get_config() -> dict:
    """Return the merged config dict (config.toml < local < env), cached."""
    global _CONFIG
    if _CONFIG is not None:
        return _CONFIG
    if not CONFIG_PATH.is_file():
        raise ConfigError(f"Missing config file: {CONFIG_PATH}")
    result = _read_toml(CONFIG_PATH)
    if LOCAL_CONFIG_PATH.is_file():
        result = _deep_merge(result, _read_toml(LOCAL_CONFIG_PATH))
    env_work_dir = os.environ.get("CUTDESK_WORK_DIR")
    if env_work_dir:
        result = _deep_merge(result, {"paths": {"work_dir": env_work_dir}})
    env_token = os.environ.get("CUTDESK_MCP_TOKEN")
    if env_token:
        result = _deep_merge(result, {"auth": {"token": env_token}})
    _CONFIG = result
    return result


def reload() -> dict:
    """Clear the cache and return a freshly merged config."""
    global _CONFIG
    _CONFIG = None
    return get_config()


_CONFIG: dict | None = None


def work_dir() -> Path:
    """Configured work directory; an E: path is refused unless allow_e_drive."""
    env_work_dir = os.environ.get("CUTDESK_WORK_DIR")
    raw = env_work_dir if env_work_dir else get_config().get("paths", {}).get("work_dir")
    if raw:
        path = Path(os.path.expandvars(str(raw))).expanduser()
    else:
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            path = Path(local_app_data) / "CutDesk" / "work"
        else:
            path = Path.home() / "CutDesk" / "work"
    resolved = path.resolve()
    if resolved.drive.upper() == "E:":
        paths = get_config().get("paths", {})
        if not bool(paths.get("allow_e_drive", False)):
            raise ConfigError(
                f"Refused work dir {path} on drive E: "
                "set [paths] allow_e_drive = true in config.local.toml to allow it"
            )
    return path


def output_dir() -> Path:
    """Configured output directory, else <work_dir>/renders."""
    raw = get_config().get("paths", {}).get("output_dir")
    if raw:
        return Path(os.path.expandvars(str(raw))).expanduser()
    return work_dir() / "renders"


def brand_manifest_path() -> Path | None:
    """Top-level brand_manifest as a Path, else None."""
    value = get_config().get("brand_manifest")
    return Path(str(value)) if value else None


def whisper() -> dict:
    """Whisper settings with defaults."""
    table = get_config().get("whisper", {})
    return {
        "model": table.get("model", "base"),
        "device": table.get("device", "cpu"),
        "compute_type": table.get("compute_type", "int8"),
    }


def gpu() -> dict:
    """GPU scheduling settings with defaults."""
    table = get_config().get("gpu", {})
    return {
        "lock_required": bool(table.get("lock_required", True)),
        "wait": bool(table.get("wait", True)),
        "timeout_seconds": table.get("timeout_seconds", 3600),
        "lock_dir": table.get("lock_dir", ""),
    }


def default_lock_dir() -> Path:
    """Per-user default GPU lock directory when no [gpu] table is configured.

    Windows: LOCALAPPDATA\\CutDesk\\locks. Elsewhere: XDG_CACHE_HOME/CutDesk/locks,
    else ~/.cache/CutDesk/locks. A CUTDESK_LOCK_DIR environment override lets
    tests and single-host setups pin the folder without a [gpu] table.
    """
    override = os.environ.get("CUTDESK_LOCK_DIR")
    if override:
        return Path(os.path.expandvars(str(override))).expanduser()
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "CutDesk" / "locks"
        return Path.home() / "AppData" / "Local" / "CutDesk" / "locks"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "CutDesk" / "locks"
    return Path.home() / ".cache" / "CutDesk" / "locks"


def stems() -> dict:
    """Stem separation settings with defaults."""
    table = get_config().get("stems", {})
    return {
        "model": table.get("model", "htdemucs"),
        "device": table.get("device", "cpu"),
    }


def encoder() -> dict:
    """Encoder settings; vcodec follows prefer/allow_cpu_fallback rules."""
    table = get_config().get("encoder", {})
    prefer = table.get("prefer", "auto")
    allow_cpu_fallback = bool(table.get("allow_cpu_fallback", True))
    if prefer != "auto":
        vcodec = prefer
    elif allow_cpu_fallback:
        vcodec = "libx264"
    else:
        vcodec = table.get("vcodec", "h264_nvenc")
    return {
        "prefer": prefer,
        "allow_cpu_fallback": allow_cpu_fallback,
        "crf": table.get("crf", 23),
        "preset": table.get("preset", "medium"),
        "vcodec": vcodec,
    }


# Renders go to output_dir(); the default output_dir() sits inside the
# default media root [work_dir]. The render output guard allows output_dir()
# and its subfolders and refuses any output inside any other media root or
# equal to an input file.
def media_roots() -> list[str]:
    """[paths] media_roots, else the work dir."""
    raw = get_config().get("paths", {}).get("media_roots")
    if raw:
        return [str(item) for item in raw]
    return [str(work_dir())]


def export_roots() -> list[str]:
    """[paths] export_roots, else the output dir."""
    raw = get_config().get("paths", {}).get("export_roots")
    if raw:
        return [str(item) for item in raw]
    return [str(output_dir())]


def server() -> dict:
    """Server settings; token from CUTDESK_MCP_TOKEN, else [auth] token."""
    table = get_config().get("server", {})
    token = os.environ.get("CUTDESK_MCP_TOKEN")
    if not token:
        token = get_config().get("auth", {}).get("token")
    return {
        "port": table.get("port", 8003),
        "bind": table.get("bind", "localhost"),
        "lan": bool(table.get("lan", False)),
        "token": token,
    }
