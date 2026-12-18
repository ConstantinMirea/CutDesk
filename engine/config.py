"""Unified configuration for CutDesk: one source for every module.

Precedence: config.toml < config.local.toml < environment (CUTDESK_WORK_DIR,
CUTDESK_MCP_TOKEN). Parsed TOML is cached in a module global until reload().
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.toml"
LOCAL_CONFIG_PATH = REPO_ROOT / "config.local.toml"

_cache: dict | None = None


class ConfigError(ValueError):
    """Raised when a required config file is missing or malformed."""


def _read_toml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"Missing config file: {path}")
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as err:
        raise ConfigError(f"Malformed {path}: {err}") from err


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge override over base: tables merge key by key, other values replace."""
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def get_config() -> dict:
    """Return the merged config dict (config.toml, then config.local.toml, then env)."""
    global _cache
    if _cache is not None:
        return _cache
    result = _read_toml(CONFIG_PATH)
    if LOCAL_CONFIG_PATH.is_file():
        result = _deep_merge(result, _read_toml(LOCAL_CONFIG_PATH))
    env_work_dir = os.environ.get("CUTDESK_WORK_DIR")
    if env_work_dir:
        paths = dict(result.get("paths", {}))
        paths["work_dir"] = env_work_dir
        result["paths"] = paths
    env_token = os.environ.get("CUTDESK_MCP_TOKEN")
    if env_token:
        auth = dict(result.get("auth", {}))
        auth["token"] = env_token
        result["auth"] = auth
    _cache = result
    return _cache


def reload() -> dict:
    """Clear the cached config and return a freshly read one."""
    global _cache
    _cache = None
    return get_config()


def _expand(value) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser()


def _refuse_e_drive(path: Path) -> None:
    if path.drive.rstrip(":").upper() != "E":
        return
    if not get_config().get("paths", {}).get("allow_e_drive", False):
        raise ConfigError(
            f"Refusing work dir {path} on drive E: "
            "set [paths] allow_e_drive = true to allow it"
        )


def work_dir() -> Path:
    """Resolved work directory: env CUTDESK_WORK_DIR, then [paths] work_dir, else a public default."""
    data = get_config()
    value = os.environ.get("CUTDESK_WORK_DIR") or data.get("paths", {}).get("work_dir")
    if value:
        path = _expand(value)
        _refuse_e_drive(path)
        return path
    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        path = Path(local_appdata) / "CutDesk" / "work"
    else:
        path = Path.home() / "CutDesk" / "work"
    return path


def output_dir() -> Path:
    """[paths] output_dir, else work_dir() / "renders"."""
    value = get_config().get("paths", {}).get("output_dir")
    if value:
        return _expand(value)
    return work_dir() / "renders"


def brand_manifest_path() -> Path | None:
    """Top-level brand_manifest value as a Path, else None."""
    value = get_config().get("brand_manifest")
    if value:
        return _expand(value)
    return None


def whisper() -> dict:
    table = get_config().get("whisper", {})
    return {
        "model": table.get("model", "base"),
        "device": table.get("device", "cpu"),
        "compute_type": table.get("compute_type", "int8"),
    }


def gpu() -> dict:
    table = get_config().get("gpu", {})
    return {
        "lock_required": table.get("lock_required", True),
        "wait": table.get("wait", True),
        "timeout_seconds": table.get("timeout_seconds", 3600),
        "lock_dir": table.get("lock_dir", ""),
    }


def encoder() -> dict:
    table = get_config().get("encoder", {})
    prefer = str(table.get("prefer", "auto"))
    allow_cpu_fallback = bool(table.get("allow_cpu_fallback", True))
    if prefer != "auto":
        vcodec = prefer
    elif allow_cpu_fallback:
        vcodec = "libx264"
    else:
        vcodec = str(table.get("vcodec", "h264_nvenc"))
    return {
        "prefer": prefer,
        "allow_cpu_fallback": allow_cpu_fallback,
        "crf": table.get("crf", 23),
        "preset": table.get("preset", "medium"),
        "vcodec": vcodec,
    }


def media_roots() -> list[str]:
    value = get_config().get("paths", {}).get("media_roots")
    if value is not None:
        return [str(item) for item in value]
    return [str(work_dir())]


def export_roots() -> list[str]:
    value = get_config().get("paths", {}).get("export_roots")
    if value is not None:
        return [str(item) for item in value]
    return [str(output_dir())]


def server() -> dict:
    table = get_config().get("server", {})
    token = os.environ.get("CUTDESK_MCP_TOKEN") or get_config().get("auth", {}).get("token") or None
    return {
        "port": table.get("port", 8003),
        "bind": table.get("bind", "localhost"),
        "lan": bool(table.get("lan", False)),
        "token": token,
    }