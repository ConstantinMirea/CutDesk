"""A1686: minimal FastAPI MCP server exposing the CutDesk Phase 1 tools.

Auth: the bearer token is read from the environment variable
CUTDESK_MCP_TOKEN or the ``[auth] token`` value in the gitignored
config.local.toml -- never from config.toml, never committed. Building the
app with no token configured raises a RuntimeError naming both sources.

Config: config.toml ``[server] port = 8003``, ``bind = 'localhost'``
default, ``bind = 'lan'`` switches to 0.0.0.0 (the localhost default plus
the LAN switch for phone access).

Routes: POST /tools/{name} carries the tool arguments (plus dry_run where
the tool is a write); GET /health needs no token (monitoring).
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from mcp import tools as tool_registry

REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_local_auth_token() -> str | None:
    """Read the bearer token from the gitignored config.local.toml, if any."""
    path = REPO_ROOT / "config.local.toml"
    if not path.is_file():
        return None
    import tomllib

    with path.open("rb") as config_file:
        data = tomllib.load(config_file)
    token = (data.get("auth") or {}).get("token")
    return str(token) if token else None


def resolve_token() -> str:
    """Return the configured bearer token, refusing to start without one."""
    token = os.environ.get("CUTDESK_MCP_TOKEN", "").strip()
    if not token:
        token = _read_local_auth_token()
    if not token:
        raise RuntimeError(
            "No bearer token configured: set the CUTDESK_MCP_TOKEN environment "
            "variable or add an [auth] token entry to the gitignored "
            "config.local.toml; the server refuses to start without a token."
        )
    return token


def load_server_config(config_path: Path | None = None) -> dict:
    """Read [server] from the committed config.toml with safe defaults."""
    config: dict = {"port": 8003, "bind": "localhost"}
    path = config_path if config_path is not None else REPO_ROOT / "config.toml"
    if path.is_file():
        import tomllib

        with path.open("rb") as config_file:
            data = tomllib.load(config_file)
        server = data.get("server") or {}
        if "port" in server:
            config["port"] = int(server["port"])
        if "bind" in server:
            config["bind"] = str(server["bind"])
    return config


def bind_host(bind: str) -> str:
    """Map the [server] bind value to a uvicorn host."""
    if str(bind).lower() == "lan":
        return "0.0.0.0"
    return "127.0.0.1"


class ToolError(Exception):
    """A tool call failed; the message names what to fix."""


def _error_body(message: str) -> dict:
    return {"error": message}


def create_app() -> FastAPI:
    """Build the FastAPI app; raises RuntimeError when no token is set."""
    token = resolve_token()
    config = load_server_config()
    app = FastAPI(title="CutDesk MCP (Phase 1)")
    app.state.token = token
    app.state.server_config = config

    async def require_token(request: Request) -> None:
        header = request.headers.get("authorization", "")
        supplied = header[7:].strip() if header[:7].lower() == "bearer " else ""
        if not supplied or supplied != token:
            raise HTTPException(status_code=401, detail="missing or wrong bearer token")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.post("/tools/{name}")
    async def call_tool(name: str, request: Request):
        from fastapi.responses import JSONResponse

        await require_token(request)
        try:
            arguments = await request.json()
        except Exception:
            arguments = {}
        if not isinstance(arguments, dict):
            return JSONResponse(_error_body("send a JSON object of tool arguments in the request body"))
        entry = tool_registry.TOOLS.get(name)
        if entry is None:
            return JSONResponse(_error_body(f"unknown tool '{name}': call POST /tools/<name> with a tool from mcp.tools.TOOLS"))
        _schema, handler = entry
        try:
            return tool_registry._run(handler, arguments)
        except tool_registry.MissingArgument as missing:
            return JSONResponse(_error_body(str(missing)), status_code=400)
        except HTTPException:
            raise
        except Exception as failure:  # noqa: BLE001 - name what to fix
            return JSONResponse(
                _error_body(
                    f"tool '{name}' failed: {failure}; check the request arguments "
                    f"(schema: {entry[0]['properties']}) and retry the same POST /tools/{name} call"
                ),
                status_code=400,
            )

    return app


def main() -> None:
    """Run uvicorn on the configured port and bind."""
    config = load_server_config()
    host = bind_host(config["bind"])
    port = int(config["port"])
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    main()