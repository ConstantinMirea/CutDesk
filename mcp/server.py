"""Small authenticated HTTP façade for the CutDesk agent tools."""
from __future__ import annotations

import hmac
import os
from pathlib import Path
import tomllib
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from mcp.tools import TOOLS


ROOT = Path(__file__).resolve().parents[1]


def _local_config() -> dict[str, Any]:
    path = ROOT / "config.local.toml"
    if not path.is_file():
        return {}
    with path.open("rb") as handle:
        return tomllib.load(handle)


def _token() -> str:
    token = os.environ.get("CUTDESK_MCP_TOKEN") or _local_config().get("auth", {}).get("token")
    if not token:
        raise RuntimeError("Configure CUTDESK_MCP_TOKEN or config.local.toml [auth] token before starting the MCP server.")
    return str(token)


def _server_config() -> tuple[str, int]:
    config_path = ROOT / "config.toml"
    config: dict[str, Any] = {}
    if config_path.is_file():
        with config_path.open("rb") as handle:
            config = tomllib.load(handle)
    server = config.get("server", {})
    bind = server.get("bind", "localhost")
    return ("0.0.0.0" if bind == "lan" else "127.0.0.1", int(server.get("port", 8003)))


def create_app() -> FastAPI:
    expected_token = _token()
    application = FastAPI(title="CutDesk MCP")

    def require_token(request: Request) -> None:
        authorization = request.headers.get("Authorization", "")
        scheme, _, supplied = authorization.partition(" ")
        if scheme.lower() != "bearer" or not supplied or not hmac.compare_digest(supplied, expected_token):
            raise HTTPException(status_code=401, detail="Use Authorization: Bearer <CUTDESK_MCP_TOKEN>.")

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/tools/{name}", dependencies=[Depends(require_token)])
    async def call_tool(name: str, request: Request) -> dict[str, Any]:
        tool = TOOLS.get(name)
        if tool is None:
            raise HTTPException(status_code=404, detail=f"Unknown tool {name}; use a registered tool name.")
        try:
            body = {} if not await request.body() else await request.json()
            if not isinstance(body, dict):
                raise ValueError("Send a JSON object containing the tool arguments.")
            return tool[1](body)
        except HTTPException:
            raise
        except Exception as error:
            return JSONResponse(status_code=400, content={"error": f"{error} What to fix: check the arguments or run the prerequisite tool first."})

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host, port = _server_config()
    uvicorn.run(app, host=host, port=port)
