"""A1738: hand-rolled JSON-RPC 2.0 transport for the MCP streamable HTTP endpoint.

No PyPI ``mcp`` SDK is imported (it would clash with this local ``mcp``
package): ``dispatch_message`` maps a single JSON-RPC request object to the
MCP methods ``initialize``, ``notifications/initialized``, ``ping``,
``tools/list`` and ``tools/call``; ``dispatch_payload`` additionally accepts
a JSON array as a batch. Notifications (messages without an ``id``) produce
no response, so ``POST /mcp`` answers them with HTTP 202 and an empty body.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

JSONRPC_VERSION = "2.0"
PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26")
MAX_BODY_BYTES = 1048576
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602


def error_response(code: int, message: str, request_id: Any = None) -> Dict[str, Any]:
    """Build a JSON-RPC 2.0 error object with the standard framing."""
    return {
        "jsonrpc": JSONRPC_VERSION,
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def _result_response(request_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def _is_write_tool(schema: Dict[str, Any]) -> bool:
    return "dry_run" in schema.get("properties", {})


def _tool_description(name: str, schema: Dict[str, Any]) -> str:
    description = schema.get("description")
    if description:
        return str(description)
    if _is_write_tool(schema):
        return "CutDesk tool '{}' (write tool: pass dry_run: true to validate)".format(name)
    return "CutDesk tool '{}'".format(name)


def _initialize_result(params: Dict[str, Any], server_version: str) -> Dict[str, Any]:
    requested = params.get("protocolVersion")
    negotiated = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
    return {
        "protocolVersion": negotiated,
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": "cutdesk", "version": server_version},
    }


def _tools_list_result(tools_registry: Dict[str, Tuple[Dict[str, Any], Any]]) -> Dict[str, Any]:
    entries = []
    for name in sorted(tools_registry):
        schema, _handler = tools_registry[name]
        entries.append({
            "name": name,
            "description": _tool_description(name, schema),
            "inputSchema": schema,
        })
    return {"tools": entries}


def _tools_call_result(
    params: Dict[str, Any],
    tools_registry: Dict[str, Tuple[Dict[str, Any], Any]],
    request_id: Any,
) -> Dict[str, Any]:
    name = params.get("name")
    arguments = params.get("arguments")
    if not isinstance(arguments, dict):
        arguments = {}
    entry = tools_registry.get(name) if isinstance(name, str) else None
    if entry is None:
        return error_response(
            INVALID_PARAMS,
            "Unknown tool '{}'; known tools are {}".format(name, sorted(tools_registry)),
            request_id,
        )
    schema, handler = entry
    if _is_write_tool(schema) and "dry_run" not in arguments:
        arguments = dict(arguments)
        arguments["dry_run"] = False
    try:
        outcome = handler(arguments)
    except Exception as error:  # tool-level failure: HTTP stays 200, isError True
        return _result_response(request_id, {
            "content": [{"type": "text", "text": "{}; check the arguments and retry".format(error)}],
            "isError": True,
        })
    if isinstance(outcome, dict) and "result" in outcome:
        structured = outcome["result"]
        note = str(outcome.get("note", ""))
    else:
        structured = outcome
        note = ""
    compact = json.dumps(structured, separators=(",", ":"))
    text = note + " " + compact if note else compact
    return _result_response(request_id, {
        "content": [{"type": "text", "text": text}],
        "structuredContent": structured,
        "isError": False,
    })


def dispatch_message(
    message: Any,
    tools_registry: Dict[str, Tuple[Dict[str, Any], Any]],
    server_version: str,
) -> Any:
    """Handle one JSON-RPC object; return the response dict or None for a notification."""
    if not isinstance(message, dict) or "method" not in message:
        request_id = message.get("id") if isinstance(message, dict) else None
        return error_response(
            INVALID_REQUEST,
            "Invalid Request: a JSON-RPC message must be an object with a 'method' member",
            request_id,
        )
    method = message.get("method")
    request_id = message.get("id")
    has_id = "id" in message
    if not isinstance(method, str):
        return error_response(INVALID_REQUEST, "Invalid Request: 'method' must be a string", request_id)
    if method.startswith("notifications/") and has_id:
        return error_response(
            INVALID_REQUEST,
            "Notification '{}' must not carry an id".format(method),
            request_id,
        )
    params = message.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return error_response(INVALID_REQUEST, "Invalid Request: 'params' must be an object", request_id)

    if method == "initialize":
        return _result_response(request_id, _initialize_result(params, server_version))
    if method == "notifications/initialized":
        return None  # notification: POST /mcp answers HTTP 202 with an empty body
    if method == "ping":
        return _result_response(request_id, {})
    if method == "tools/list":
        return _result_response(request_id, _tools_list_result(tools_registry))
    if method == "tools/call":
        return _tools_call_result(params, tools_registry, request_id)
    return error_response(METHOD_NOT_FOUND, "Method not found: {}".format(method), request_id)


def dispatch_payload(
    payload: Any,
    tools_registry: Dict[str, Tuple[Dict[str, Any], Any]],
    server_version: str,
) -> Any:
    """Handle a parsed JSON payload: an object, a batch array, or anything else."""
    if isinstance(payload, list):
        responses = [
            response
            for response in (dispatch_message(item, tools_registry, server_version) for item in payload)
            if response is not None
        ]
        return responses if responses else None
    if isinstance(payload, dict):
        return dispatch_message(payload, tools_registry, server_version)
    return error_response(
        INVALID_REQUEST,
        "Invalid Request: the payload must be a JSON object or an array of objects",
        None,
    )