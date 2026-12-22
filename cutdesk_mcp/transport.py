"""A1738: real MCP streamable-HTTP transport at /mcp (hand-rolled JSON-RPC 2.0).

No PyPI ``mcp`` SDK and no new dependency: the JSON-RPC 2.0 wire protocol is
implemented here, following the streamable-HTTP pattern used by
memory.pcflipper.uk/mcp. ``POST /mcp`` carries one JSON-RPC request (or batch)
per body and answers with a JSON-RPC response (200), a 202 for a pure
notification stream, 401 for a missing/wrong bearer, 403 for a rejected Origin,
413 when the body exceeds the size limit and 405 for ``GET /mcp``. Auth runs
before any JSON-RPC parsing, so an unauthenticated caller never reaches the
parser. ``Mcp-Session-Id`` is negotiated on ``initialize`` and echoed on every
response that carries it (including the 202 notification response).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from cutdesk_mcp import tools as tools_module
import cutdesk_mcp.resources
import cutdesk_mcp.versions as versions

#: JSON-RPC error code for an unavailable or unknown resource.
RESOURCE_ERROR = -32002

#: Protocol version this transport negotiates; anything else is downgraded to.
PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "cutdesk"
SERVER_VERSION = "1.0"

#: JSON-RPC 2.0 error codes used by this transport.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

#: POST /mcp request bodies larger than this (bytes) are rejected with 413.
MAX_BODY_BYTES = 1 * 1024 * 1024


def _error_obj(code: int, message: str, request_id: Any = None) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _tools_list_result(registry=None, schema_version="v1") -> Dict[str, Any]:
    """MCP tools/list result; every entry carries a non-empty object schema.

    Defaults to the module-global built-in registry; a transport-local
    registry (builtins + plugin/mirror tools) is passed by the app.
    """
    if registry is None:
        registry = tools_module.TOOLS
    tools = []
    for name, (schema, handler) in registry.items():
        entry_schema = dict(schema)
        entry_schema.setdefault("type", "object")
        tools.append({"name": name, "description": entry_schema.get("description", ""),
                      "inputSchema": entry_schema})
    return versions.adapt_tools_list({"tools": tools}, schema_version)


def _tools_call_params(message: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
    params = message.get("params")
    if not isinstance(params, dict):
        params = {}
    name = params.get("name")
    if not isinstance(name, str) or not name:
        return None, {}
    arguments = params.get("arguments")
    if not isinstance(arguments, dict):
        arguments = {}
    return name, arguments


def _handle_request(message: Dict[str, Any], sessions: Dict[str, Any],
                    registry=None, schema_version="v1") -> Optional[Dict[str, Any]]:
    """Answer one JSON-RPC request; returns None for a notification.

    ``registry`` is the transport-local served registry (builtins +
    plugin/mirror tools); defaults to the module-global built-in registry.
    """
    if registry is None:
        registry = tools_module.TOOLS
    request_id = message.get("id")
    method = message.get("method")
    if not isinstance(method, str):
        return _error_obj(INVALID_REQUEST, "request requires a string 'method'", request_id)

    if method == "initialize":
        import secrets

        sessions["session_id"] = secrets.token_hex(16)
        return {"jsonrpc": "2.0", "id": request_id,
                "result": {"protocolVersion": PROTOCOL_VERSION,
                           "capabilities": {"tools": {"listChanged": False}},
                           "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION}}}

    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}

    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": request_id,
                "result": {"resources": cutdesk_mcp.resources.list_resources()}}

    if method == "resources/read":
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            return _error_obj(INVALID_PARAMS, "resources/read requires params.uri", request_id)
        try:
            payload = cutdesk_mcp.resources.read_resource(uri)
        except ValueError as error:
            return _error_obj(RESOURCE_ERROR, str(error), request_id)
        return {"jsonrpc": "2.0", "id": request_id,
                "result": {"contents": [{"uri": uri, "mimeType": "application/json",
                                          "text": json.dumps(payload, sort_keys=True)}]}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": _tools_list_result(registry, schema_version)}

    if method == "tools/call":
        name, arguments = _tools_call_params(message)
        entry = registry.get(name) if name else None
        if entry is None:
            return _error_obj(METHOD_NOT_FOUND,
                              "unknown tool '{}'; known tools are {}".format(
                                  name, sorted(registry)), request_id)
        schema, handler = entry
        is_write = "dry_run" in schema.get("properties", {})
        if is_write and "dry_run" not in arguments:
            arguments = dict(arguments)
            arguments["dry_run"] = False
        try:
            result = handler(arguments)
        except FileExistsError as error:
            return {"jsonrpc": "2.0", "id": request_id,
                    "result": {"content": [{"type": "text", "text": str(error)}], "isError": True}}
        except FileNotFoundError as error:
            return {"jsonrpc": "2.0", "id": request_id,
                    "result": {"content": [{"type": "text", "text": str(error)}], "isError": True}}
        except ValueError as error:
            return {"jsonrpc": "2.0", "id": request_id,
                    "result": {"content": [{"type": "text", "text": str(error)}], "isError": True}}
        except Exception as error:  # core-layer failure: say what to fix
            return {"jsonrpc": "2.0", "id": request_id,
                    "result": {"content": [{"type": "text",
                                            "text": "tool '{}' failed: {}; check the arguments and retry".format(name, error)}],
                               "isError": True}}
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    if method.startswith("notifications/"):
        return None  # notification: no response body, HTTP 202

    return _error_obj(METHOD_NOT_FOUND, "unknown method '{}'".format(method), request_id)


def _build_transport_registry() -> Dict[str, Any]:
    """Transport-local registry: copy of TOOLS plus the resource mirror tools.

    Never writes to ``tools_module.TOOLS`` (A1883): the served registry
    lives on the transport/app instance so app builds do not pollute the
    module-global built-in registry (41 tools) used by gen_mcp_reference.
    """
    local = dict(tools_module.TOOLS)
    _existing_registry = getattr(tools_module, "_ToolRegistry", None)
    try:
        _registry = _existing_registry()
        for _name, (_schema, _handler) in local.items():
            _registry.tools[_name] = (_schema, _handler)
        cutdesk_mcp.resources.register(_registry)
        local.update(_registry.tools)
    except Exception:
        pass
    return local


def register_mcp_routes(app: FastAPI, token: str,
                         registry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Attach the streamable-HTTP /mcp routes (POST 200/202/401/403/413/405, GET 405).

    Builds (or accepts) a transport-local registry seeded from a copy of
    ``tools_module.TOOLS`` and returns it; also stored as
    ``app.state.mcp_registry``. The module-global registry is untouched.
    """
    if registry is None:
        registry = _build_transport_registry()
    else:
        registry = dict(registry)
    app.state.mcp_registry = registry
    sessions: Dict[str, Any] = {"session_id": None}

    def _authorized(request: Request) -> bool:
        header = request.headers.get("authorization", "")
        scheme, _, provided = header.partition(" ")
        return scheme.lower() == "bearer" and provided.strip() == token

    def _origin_ok(request: Request) -> bool:
        origin = request.headers.get("origin")
        if not origin:
            return True  # non-browser clients send no Origin header
        return origin in ("http://localhost", "http://127.0.0.1",
                          "https://localhost", "https://127.0.0.1")

    def _session_headers() -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if sessions["session_id"]:
            headers["Mcp-Session-Id"] = sessions["session_id"]
        return headers

    async def _read_body(request: Request) -> Optional[bytes]:
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            return None
        return body

    @app.post("/mcp")
    async def mcp_post(request: Request) -> Response:
        # Auth runs before any JSON-RPC parsing: 401 for a missing/wrong bearer.
        if not _authorized(request):
            return JSONResponse(
                status_code=401,
                content={"error": "Missing or wrong bearer token: send Authorization: Bearer <token> "
                                 "with the CUTDESK_MCP_TOKEN (or config.local.toml [auth] token)."},
            )
        if not _origin_ok(request):
            return JSONResponse(status_code=403,
                                content={"error": "Origin '{}' is not allowed".format(request.headers.get("origin"))})
        try:
            schema_version = versions.select_schema_version(
                request.query_params.get("schema"),
                request.headers.get("X-CutDesk-Schema"))
        except versions.UnknownSchemaVersion as error:
            return JSONResponse(status_code=400, content={"error": str(error)})
        body = await _read_body(request)
        if body is None:
            return JSONResponse(status_code=413,
                                content={"error": "request body exceeds the {} byte limit".format(MAX_BODY_BYTES)})
        try:
            payload = json.loads(body.decode("utf-8")) if body.strip() else None
        except (ValueError, UnicodeDecodeError):
            # Malformed JSON: parse error as a 200 JSON-RPC response.
            return JSONResponse(status_code=200,
                                content=_error_obj(PARSE_ERROR, "parse error: body is not valid JSON"))
        if payload is None:
            return JSONResponse(status_code=200,
                                content=_error_obj(INVALID_REQUEST, "empty request body"))

        messages: List[Any]
        if isinstance(payload, list):
            messages = payload
        else:
            messages = [payload]

        responses: List[Any] = []
        for message in messages:
            if not isinstance(message, dict):
                responses.append(_error_obj(INVALID_REQUEST, "batch entry must be a JSON-RPC object"))
                continue
            answer = _handle_request(message, sessions, registry, schema_version)
            if answer is not None:
                responses.append(answer)

        headers = _session_headers()
        if not responses:
            # Notification-only stream: 202; still echo the session header.
            return Response(status_code=202, headers=headers)
        if len(responses) == 1 and not isinstance(payload, list):
            return JSONResponse(status_code=200, content=responses[0], headers=headers)
        return JSONResponse(status_code=200, content=responses, headers=headers)

    @app.get("/mcp")
    async def mcp_get(request: Request) -> Response:
        # Auth before anything else: 401 on a missing/wrong bearer, 405 otherwise.
        if not _authorized(request):
            return JSONResponse(
                status_code=401,
                content={"error": "Missing or wrong bearer token: send Authorization: Bearer <token> "
                                 "with the CUTDESK_MCP_TOKEN (or config.local.toml [auth] token)."},
            )
        return JSONResponse(status_code=405,
                            content={"error": "GET /mcp is not supported; use POST /mcp (streamable HTTP)"})

    return registry

