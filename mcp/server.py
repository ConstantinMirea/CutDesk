"""A1686: FastAPI MCP server exposing the CutDesk Phase 1 tools over HTTP.

Auth: the bearer token is read from the environment variable
CUTDESK_MCP_TOKEN or the ``[auth] token`` value in the gitignored
config.local.toml; it is never read from config.toml and never committed.
With no token configured the server refuses to start with a clear error
naming both sources. ``POST /tools/{name}`` requires
``Authorization: Bearer <token>`` (401 on missing or wrong token) and takes
the tool arguments as a JSON body; ``GET /health`` needs no token.

A1738: ``POST /mcp`` is the real MCP streamable HTTP endpoint: hand-rolled
JSON-RPC 2.0 (mcp/transport.py), same bearer auth before any parse, Origin
check against http://localhost:8003 / http://127.0.0.1:8003 plus the
column-separated CUTDESK_MCP_ALLOWED_ORIGINS env var, MAX_BODY_BYTES size
guard, and ``Mcp-Session-Id`` echoed or issued on initialize. ``GET /mcp``
is 405.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, Tuple

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from mcp import tools as tools_module
from mcp import transport as transport_module

# Allow ``python mcp/server.py`` to find the sibling mcp.tools module.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

REPO_ROOT = _REPO_ROOT
CONFIG_LOCAL = REPO_ROOT / "config.local.toml"
CONFIG_TOML = REPO_ROOT / "config.toml"

_AUTH_ENV_VAR = "CUTDESK_MCP_TOKEN"
_NO_TOKEN_ERROR = (
    "No MCP bearer token is configured: set the environment variable "
    "CUTDESK_MCP_TOKEN or add an [auth] token to the gitignored "
    "config.local.toml; the token is never read from config.toml."
)


def _read_local_token() -> str | None:
    """Return the [auth] token from the gitignored config.local.toml, if any."""
    if not CONFIG_LOCAL.is_file():
        return None
    try:
        import tomllib
    except ImportError:  # Python < 3.11 fallback
        import toml as tomllib  # type: ignore[no-redef]
    with CONFIG_LOCAL.open("rb") as config_file:
        auth = tomllib.load(config_file).get("auth", {})
    token = auth.get("token")
    return str(token) if token else None


def load_token() -> str:
    """Resolve the bearer token from the two approved sources or refuse."""
    token = os.environ.get(_AUTH_ENV_VAR)
    if not token:
        token = _read_local_token()
    if not token:
        raise RuntimeError(_NO_TOKEN_ERROR)
    return str(token)


def _read_server_config() -> Tuple[str, int]:
    """Return (host, port) for [server] in config.toml."""
    import tomllib

    host = "127.0.0.1"
    port = 8003
    if CONFIG_TOML.is_file():
        with CONFIG_TOML.open("rb") as config_file:
            server = tomllib.load(config_file).get("server", {})
        port = int(server.get("port", port))
        bind = str(server.get("bind", "localhost"))
        if bind == "lan":
            host = "0.0.0.0"
        elif bind in ("localhost", "127.0.0.1"):
            host = "127.0.0.1"
        else:
            host = bind
    return host, port


def create_app() -> FastAPI:
    """Build the authenticated MCP app; raises if no token is configured."""
    token = load_token()
    app = FastAPI(title="CutDesk MCP server", version="1.0")

    def require_auth(request: Request) -> None:
        header = request.headers.get("authorization", "")
        scheme, _, provided = header.partition(" ")
        if scheme.lower() != "bearer" or provided.strip() != token:
            raise HTTPException(
                status_code=401,
                detail="Missing or wrong bearer token: send Authorization: Bearer <token> "
                       "with the CUTDESK_MCP_TOKEN (or config.local.toml [auth] token).",
            )

    @app.post("/tools/{name}")
    async def run_tool(name: str, request: Request) -> JSONResponse:
        require_auth(request)
        try:
            args = await request.json()
        except Exception:
            args = {}
        if not isinstance(args, dict):
            args = {}
        entry = tools_module.TOOLS.get(name)
        if entry is None:
            available = sorted(tools_module.TOOLS)
            return JSONResponse(
                status_code=400,
                content={"error": "Unknown tool '{}'; known tools are {}".format(name, available)},
            )
        schema, handler = entry
        is_write = "dry_run" in schema.get("properties", {})
        if is_write and "dry_run" not in args:
            args = dict(args)
            args["dry_run"] = False
        try:
            return JSONResponse(status_code=200, content=handler(args))
        except ValueError as error:
            return JSONResponse(status_code=400, content={"error": str(error)})
        except (FileNotFoundError, KeyError) as error:
            return JSONResponse(
                status_code=404,
                content={"error": "{}; check the path or id and retry".format(error)},
            )
        except Exception as error:  # core-layer failure: say what to fix
            return JSONResponse(
                status_code=500,
                content={"error": "Tool '{}' failed: {}; check the arguments and retry".format(name, error)},
            )

    def _check_mcp_origin(request: Request) -> None:
        """Origin guard for POST /mcp: localhost:8003 origins plus the env allowlist."""
        origin = request.headers.get("origin")
        if origin is None:
            return  # no Origin header passes
        allowed = {"http://localhost:8003", "http://127.0.0.1:8003"}
        env_origins = os.environ.get("CUTDESK_MCP_ALLOWED_ORIGINS", "")
        allowed.update(part.strip() for part in env_origins.split(",") if part.strip())
        if origin not in allowed:
            raise HTTPException(status_code=403, detail=None)

    @app.post("/mcp")
    async def mcp_endpoint(request: Request) -> Response:
        # (a) auth first: a missing or wrong bearer is 401 before any parse.
        require_auth(request)
        # (b) Origin check.
        try:
            _check_mcp_origin(request)
        except HTTPException:
            origin = request.headers.get("origin", "")
            return JSONResponse(
                status_code=403,
                content={
                    "error": "Origin '{}' is not allowed; call from "
                             "http://localhost:8003 or add it to "
                             "CUTDESK_MCP_ALLOWED_ORIGINS".format(origin)
                },
            )
        # (c) body size guard.
        body = await request.body()
        if len(body) > transport_module.MAX_BODY_BYTES:
            return JSONResponse(
                status_code=413,
                content={
                    "error": "Request body is {} bytes; the limit is {}; send a "
                             "smaller payload".format(len(body), transport_module.MAX_BODY_BYTES)
                },
            )
        # (d) JSON parse: a parse failure is HTTP 200 + JSON-RPC PARSE_ERROR.
        raw = body.decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except Exception:
            response = JSONResponse(
                status_code=200,
                content=transport_module.error_response(
                    transport_module.PARSE_ERROR,
                    "Parse error: the body is not valid JSON",
                    None,
                ),
            )
            return _mcp_session_headers(request, None, response)
        # (e) dispatch the JSON-RPC payload.
        result = transport_module.dispatch_payload(payload, tools_module.TOOLS, app.version)
        if result is None:
            # Notification only: HTTP 202 with an empty body. The session
            # header rules still apply (a caller-supplied Mcp-Session-Id is
            # echoed, an initialize in a batch gets a fresh one).
            response = Response(status_code=202)
            return _mcp_session_headers(request, payload, response)
        response = JSONResponse(status_code=200, content=result)
        return _mcp_session_headers(request, payload, response)

    def _mcp_session_headers(request: Request, payload: Any, response: Response) -> Response:
        """Echo a caller Mcp-Session-Id; issue a fresh one on initialize."""
        provided = request.headers.get("mcp-session-id")
        if provided:
            response.headers["Mcp-Session-Id"] = provided
            return response
        wants_session = False
        if isinstance(payload, dict):
            wants_session = payload.get("method") == "initialize"
        elif isinstance(payload, list):
            wants_session = any(
                isinstance(item, dict) and item.get("method") == "initialize"
                for item in payload
            )
        if wants_session:
            response.headers["Mcp-Session-Id"] = uuid.uuid4().hex
        return response

    @app.get("/mcp")
    async def mcp_get_not_allowed(request: Request) -> JSONResponse:
        require_auth(request)
        return JSONResponse(
            status_code=405,
            content={"error": "GET /mcp is not supported; send JSON-RPC with POST /mcp"},
        )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": app.version,
            "tool_count": len(tools_module.TOOLS),
        }

    return app


app = create_app()


def main() -> None:
    """Run uvicorn on the configured port and bind."""
    import uvicorn

    host, port = _read_server_config()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
