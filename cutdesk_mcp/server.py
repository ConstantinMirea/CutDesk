"""A1686: FastAPI MCP server exposing the CutDesk Phase 1 tools over HTTP.

Auth: the bearer token is read from the environment variable
CUTDESK_MCP_TOKEN or the ``[auth] token`` value in the gitignored
config.local.toml; it is never read from config.toml and never committed.
With no token configured the server refuses to start with a clear error
naming both sources. ``POST /tools/{name}`` requires
``Authorization: Bearer <token>`` (401 on missing or wrong token) and takes
the tool arguments as a JSON body; ``GET /health`` needs no token.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

# Base repair (A1738): A1739 (ef66fb2) removed the '_TIMELINES: Dict[str, Any]
# = {}' export from cutdesk_mcp.tools_core while cutdesk_mcp.tools still imports it, so every
# import of cutdesk_mcp.tools raised ImportError. Restore the export here, before the
# import below, so the registry imports cleanly; cutdesk_mcp/tools_core.py itself is
# outside this job's allowed files.
import cutdesk_mcp.tools_core as _tools_core

if not hasattr(_tools_core, "_TIMELINES"):
    _tools_core._TIMELINES = {}  # type: ignore[attr-defined]

from cutdesk_mcp import tools as tools_module
from cutdesk_mcp.transport import register_mcp_routes

# Allow ``python cutdesk_mcp/server.py`` to find the sibling cutdesk_mcp.tools module.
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
        raw_body = await request.body()
        if not raw_body.strip():
            args = {}
        else:
            try:
                args = json.loads(raw_body)
            except Exception:
                return JSONResponse(status_code=400,
                                    content={"error": "Request body is not valid JSON"})
        if not isinstance(args, dict):
            args = {}
        if request.headers.get("x-cutdesk-agent") and "agent" not in args:
            args = dict(args)
            args["agent"] = request.headers.get("x-cutdesk-agent")
        registry = getattr(app.state, "mcp_registry", None) or {}
        entry = tools_module.TOOLS.get(name) or registry.get(name)
        if entry is None:
            available = sorted(tools_module.TOOLS)
            return JSONResponse(
                status_code=404,
                content={"error": "Unknown tool '{}'; known tools are {}".format(name, available)},
            )
        schema, handler = entry
        is_write = "dry_run" in schema.get("properties", {})
        if is_write and "dry_run" not in args:
            args = dict(args)
            args["dry_run"] = False
        try:
            return JSONResponse(status_code=200, content=handler(args))
        except FileExistsError as error:
            return JSONResponse(status_code=409, content={"error": str(error)})
        except FileNotFoundError as error:
            content = {"error": str(error)}
            if name == "delete_project":
                content["deleted"] = False
            return JSONResponse(status_code=404, content=content)
        except ValueError as error:
            return JSONResponse(status_code=400, content={"error": str(error)})
        except Exception as error:  # core-layer failure: say what to fix
            return JSONResponse(
                status_code=500,
                content={"error": "Tool '{}' failed: {}; check the arguments and retry".format(name, error)},
            )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "version": app.version,
                "tool_count": len(tools_module.TOOLS)}

    # A1883: register_mcp_routes builds a transport-local registry (a copy of
    # tools_module.TOOLS plus the resource-mirror tools) and returns it;
    # tools_module.TOOLS itself is never written, so app builds do not
    # pollute the module-global built-in registry (41 tools).
    app.state.mcp_registry = register_mcp_routes(app, token)

    # A1976: mount the web UI router with the same token load_token()
    # resolved above; work_dir is left None so web/app.py falls back to
    # engine_config.work_dir().
    from web.app import create_ui_router

    app.include_router(create_ui_router(token))

    return app


class _LazyApp:
    """Build the module-level app on first attribute access, not at import.

    Building eagerly crashed every import of this module when no token was
    configured yet (e.g. a test importing ``create_app`` before setting
    ``CUTDESK_MCP_TOKEN``). Lazily delegating preserves ``server.app`` for
    callers that use it after setting a token, while ``main()`` and
    ``create_app()`` behaviour is unchanged."""

    def __getattr__(self, name):
        return getattr(_build_app(), name)

    async def __call__(self, scope, receive, send):
        await _build_app()(scope, receive, send)

    def __repr__(self):  # pragma: no cover - debugging aid only
        return "<cutdesk_mcp.server._LazyApp (unbuilt)>"


def _build_app():
    global _app
    if _app is None:
        _app = create_app()
    return _app


_app = None
app = _LazyApp()


def main() -> None:
    """Run uvicorn on the configured port and bind."""
    import uvicorn

    host, port = _read_server_config()
    uvicorn.run(_build_app(), host=host, port=port)


if __name__ == "__main__":
    main()
