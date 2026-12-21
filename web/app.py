"""CutDesk web UI shell: session auth, project list and job queue view.

The caller (the later wiring job) passes the bearer token, so this module
never reads config.local.toml and never imports cutdesk_mcp.server.
Sessions are server-side, in a dict attached to the router; the browser
only ever holds an HttpOnly session cookie plus the CSRF token returned
by login.
"""

from __future__ import annotations

import hmac
import secrets
import time
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from jobqueue import jobs
from project import store

COOKIE_NAME = "cutdesk_session"
WRONG_TOKEN_ERROR = (
    "Wrong token. Check CUTDESK_MCP_TOKEN or the [auth] token in "
    "config.local.toml and try again."
)
NOT_LOGGED_IN_ERROR = "Not logged in or session expired: log in again."
CSRF_ERROR = "Missing or wrong CSRF token: send X-CSRF-Token from the login response."
_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


def _unauthorized() -> JSONResponse:
    return JSONResponse(status_code=401, content={"error": NOT_LOGGED_IN_ERROR})


def create_ui_router(token: str, work_dir=None, session_ttl_seconds: int = 3600, clock=None) -> APIRouter:
    """Build the ``/ui`` router with its own in-memory session store."""
    if clock is None:
        clock = time.time
    router = APIRouter(prefix="/ui")
    sessions: dict[str, dict] = {}
    router.sessions = sessions  # type: ignore[attr-defined]

    def require_session(request: Request):
        session_id = request.cookies.get(COOKIE_NAME)
        if not session_id:
            return _unauthorized()
        session = sessions.get(session_id)
        if session is None:
            return _unauthorized()
        if session["expires_at"] <= clock():
            del sessions[session_id]
            return _unauthorized()
        return session

    @router.get("/")
    def index():
        return FileResponse(_STATIC_INDEX, media_type="text/html")

    @router.get("/index.html")
    def index_html():
        return FileResponse(_STATIC_INDEX, media_type="text/html")

    @router.post("/api/login")
    async def login(request: Request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        provided = body.get("token") if isinstance(body, dict) else None
        if not isinstance(provided, str) or not provided or not hmac.compare_digest(provided, token):
            return JSONResponse(status_code=401, content={"error": WRONG_TOKEN_ERROR})
        session_id = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(32)
        sessions[session_id] = {"csrf": csrf, "expires_at": clock() + session_ttl_seconds}
        response = JSONResponse(status_code=200, content={"ok": True, "csrf_token": csrf})
        response.set_cookie(
            COOKIE_NAME,
            session_id,
            httponly=True,
            samesite="strict",
            path="/ui",
            max_age=session_ttl_seconds,
        )
        return response

    @router.get("/api/projects")
    def projects(session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        return {"projects": store.list_projects(work_dir)}

    @router.get("/api/jobs")
    def job_queue(session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        return {
            "jobs": [
                {
                    "job_id": job.job_id,
                    "status": job.status,
                    "progress": job.progress,
                    "eta_seconds": job.eta_seconds,
                    "needs_gpu": job.needs_gpu,
                }
                for job in jobs.list_jobs()
            ]
        }

    @router.post("/api/logout")
    def logout(request: Request, session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        provided_csrf = request.headers.get("X-CSRF-Token", "")
        if not provided_csrf or not hmac.compare_digest(provided_csrf, session["csrf"]):
            return JSONResponse(status_code=403, content={"error": CSRF_ERROR})
        session_id = request.cookies.get(COOKIE_NAME)
        if session_id in sessions:
            del sessions[session_id]
        response = JSONResponse(status_code=200, content={"ok": True})
        response.delete_cookie(COOKIE_NAME, path="/ui", httponly=True, samesite="strict")
        return response

    return router


def create_ui_app(token: str, work_dir=None, session_ttl_seconds: int = 3600, clock=None) -> FastAPI:
    """Build a FastAPI app mounting only the ``/ui`` router."""
    app = FastAPI(title="CutDesk UI", version="1.0")
    app.include_router(
        create_ui_router(token, work_dir=work_dir, session_ttl_seconds=session_ttl_seconds, clock=clock)
    )
    return app
