"""A1686: minimal FastAPI HTTP front for the CutDesk agent-facing tool registry.

Auth: the bearer token comes only from the env var ``CUTDESK_MCP_TOKEN`` or the
gitignored ``config.local.toml`` ``[auth]`` token; never from the committed
``config.toml``. The server refuses to start when no token is configured.

Server config lives in the committed ``config.toml`` ``[server]`` table:
``port = 8003`` and ``bind = 'localhost'`` (default) or ``'lan'`` -> 0.0.0.0.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp.tools import TOOLS, WRITE_TOOLS, error_message

try:  # FastAPI and uvicorn are required at runtime, not for the registry itself.
    from fastapi import Depends, FastAPI, HTTPException, Request
except ImportError:  # pragma: no cover - only hit without the fastapi dependency
    FastAPI = None  # type: ignore[assignment]

DEFAULT_PORT = 8003
DEFAULT_BIND = "localhost"
LAN_HOST = "0.0.0.0"
ENV_VAR_NAME = "CUTDESK_MCP_TOKEN"
CONFIG_LOCAL = REPO_ROOT / "config.local.toml"
CONFIG_MAIN = REPO_ROOT / "config.toml"


def _read_toml(path: Path) -> dict:
    """Parse a small TOML file, returning {} when it is missing."""
    if not path.is_file():
        return {}
    try:
        import tomllib

        with path.open("rb") as handle:
            return tomllib.load(handle)
    except Exception:
        return {}


def get_bearer_token() -> str:
    """Return the configured bearer token, or refuse with a clear error.

    The token is only accepted from the env var ``CUTDESK_MCP_TOKEN`` or the
    gitignored ``config.local.toml`` ``[auth]`` token; the committed
    ``config.toml`` is never consulted.
    """
    bearer = os.environ.get(ENV_VAR_NAME)
    if bearer:
        return bearer
    local = _read_toml(CONFIG_LOCAL)
    auth = local.get("auth")
    bearer = auth.get("token") if isinstance(auth, dict) else None
    if bearer:
        return bearer
    raise RuntimeError(
        "no bearer token configured: set the environment variable "
        f"{ENV_VAR_NAME} or add [auth] token = \"...\" to the gitignored "
        "config.local.toml; the committed config.toml is never used"
    )


def get_server_config() -> dict:
    """Return {port, host} from the committed config.toml [server] table."""
    config = _read_toml(CONFIG_MAIN)
    server = config.get("server") or {}
    port = int(server.get("port", DEFAULT_PORT))
    bind = server.get("bind", DEFAULT_BIND)
    host = LAN_HOST if str(bind).lower() == "lan" else str(bind)
    return {"port": port, "host": host}


def create_app() -> Any:
    """Build the FastAPI app; raises when no bearer token is configured."""
    if FastAPI is None:  # pragma: no cover - only hit without the fastapi dependency
        raise RuntimeError("fastapi is required to run the CutDesk MCP server")
    token = get_bearer_token()  # refuses startup when unconfigured
    server_config = get_server_config()
    app = FastAPI(title="CutDesk MCP")

    def require_auth(request: Request) -> None:
        header = request.headers.get("authorization", "")
        supplied = header[7:] if header.startswith("Bearer ") else ""
        if supplied != token:
            raise HTTPException(status_code=401, detail="invalid or missing bearer token")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/tools/{name}", dependencies=[Depends(require_auth)])
    def call_tool(name: str, payload: dict) -> Any:
        entry = TOOLS.get(name)
        if entry is None:
            known = ", ".join(sorted(TOOLS))
            raise HTTPException(
                status_code=404,
                detail=f"unknown tool '{name}'; available tools: {known}",
            )
        _schema, handler = entry
        if name in WRITE_TOOLS and "dry_run" not in payload:
            payload = dict(payload)
            payload["dry_run"] = False
        try:
            return handler(payload)
        except HTTPException:
            raise
        except Exception as exc:  # errors name what to fix
            raise HTTPException(status_code=400, detail=error_message(exc)) from exc

    app.state.server_config = server_config
    return app


app = None  # populated by __main__ only; importing this module never binds a port


def main() -> None:
    global app
    app = create_app()
    import uvicorn

    config = app.state.server_config
    uvicorn.run(app, host=config["host"], port=config["port"])


if __name__ == "__main__":
    main()