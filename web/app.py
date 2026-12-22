"""CutDesk web UI shell: session auth, project list and job queue view.

The caller (the later wiring job) passes the bearer token, so this module
never reads config.local.toml and never imports cutdesk_mcp.server.
Sessions are server-side, in a dict attached to the router; the browser
only ever holds an HttpOnly session cookie plus the CSRF token returned
by login.
"""

from __future__ import annotations

import hmac
import mimetypes
import secrets
import time
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from engine import config as engine_config
from jobqueue import jobs
from project import store
from timeline.edits import TimelineProject

COOKIE_NAME = "cutdesk_session"
WRONG_TOKEN_ERROR = (
    "Wrong token. Check CUTDESK_MCP_TOKEN or the [auth] token in "
    "config.local.toml and try again."
)
NOT_LOGGED_IN_ERROR = "Not logged in or session expired: log in again."
CSRF_ERROR = "Missing or wrong CSRF token: send X-CSRF-Token from the login response."
_STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
_STATIC_TIMELINE = Path(__file__).resolve().parent / "static" / "timeline.js"
MEDIA_FORBIDDEN_ERROR = "Path is outside the allowed media roots."
MEDIA_NOT_FOUND_ERROR = "Media file not found."
RANGE_ERROR = "Unsatisfiable or invalid Range header."


def _allowed_media_roots(work_dir=None):
    roots = []
    seen = set()
    if work_dir is not None:
        candidates = [Path(work_dir)]
    else:
        candidates = [Path(engine_config.work_dir())]
    try:
        candidates.extend(Path(p) for p in engine_config.export_roots())
    except Exception:
        pass
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except Exception:
            continue
        if str(resolved) not in seen:
            seen.add(str(resolved))
            roots.append(resolved)
    return roots


def _parse_range(header, size):
    if not isinstance(header, str) or not header or size <= 0:
        return None
    if "," in header:
        return None
    if not header.startswith("bytes="):
        return None
    spec = header[len("bytes="):].strip()
    if not spec or "-" not in spec:
        return None
    start_s, _, end_s = spec.partition("-")
    start_s = start_s.strip()
    end_s = end_s.strip()
    try:
        if start_s == "":
            if not end_s.isdigit():
                return None
            suffix = int(end_s)
            if suffix <= 0:
                return None
            if suffix >= size:
                return (0, size - 1)
            return (size - suffix, size - 1)
        if not start_s.isdigit():
            return None
        start = int(start_s)
        if start >= size:
            return None
        if end_s == "":
            return (start, size - 1)
        if not end_s.isdigit():
            return None
        end = int(end_s)
        if end < start:
            return None
        if end >= size:
            end = size - 1
        return (start, end)
    except ValueError:
        return None


def _media_file_response(file_path, range_header=None):
    path = Path(file_path)
    size = path.stat().st_size
    media_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    if range_header is None or range_header == "":
        if size == 0:
            return Response(content=b"", status_code=200, media_type=media_type, headers={"Accept-Ranges": "bytes", "Content-Length": "0"})
        return FileResponse(path, media_type=media_type, headers={"Accept-Ranges": "bytes", "Content-Length": str(size)})
    parsed = _parse_range(range_header, size)
    if parsed is None:
        response = JSONResponse(status_code=416, content={"error": RANGE_ERROR})
        response.headers["Content-Range"] = "bytes */{}".format(size)
        return response
    start, end = parsed
    data = path.read_bytes()[start:end + 1]
    return Response(content=data, status_code=206, media_type=media_type, headers={"Accept-Ranges": "bytes", "Content-Length": str(end - start + 1), "Content-Range": "bytes {}-{}/{}".format(start, end, size)})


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

    @router.get("/timeline.js")
    def timeline_js():
        return FileResponse(_STATIC_TIMELINE, media_type="application/javascript")

    @router.get("/media")
    def media(request: Request, path: str = "", session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        if not path:
            return JSONResponse(status_code=404, content={"error": MEDIA_NOT_FOUND_ERROR})
        candidate = Path(path)
        if not candidate.is_absolute():
            base = Path(work_dir) if work_dir is not None else Path(engine_config.work_dir())
            candidate = base / candidate
        resolved = candidate.resolve()
        allowed = False
        for root in _allowed_media_roots(work_dir):
            try:
                if resolved == root or root in resolved.parents:
                    allowed = True
                    break
            except Exception:
                continue
        if not allowed:
            return JSONResponse(status_code=403, content={"error": MEDIA_FORBIDDEN_ERROR})
        if not resolved.is_file():
            return JSONResponse(status_code=404, content={"error": MEDIA_NOT_FOUND_ERROR})
        return _media_file_response(resolved, request.headers.get("Range"))

    @router.get("/api/timeline")
    def timeline_api(request: Request, project: str = "", t: str = "0", session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        try:
            t_value = float(t)
        except (TypeError, ValueError):
            return JSONResponse(status_code=400, content={"error": "Invalid t: must be a number."})
        if t_value < 0:
            return JSONResponse(status_code=400, content={"error": "Invalid t: must not be negative."})
        if not project:
            return JSONResponse(status_code=404, content={"error": "Project not found."})
        try:
            loaded = store.open_project(project, work_dir)
        except Exception:
            return JSONResponse(status_code=404, content={"error": "Project not found."})
        snapshot = TimelineProject.from_project(loaded).get_timeline()
        clips = []
        for track in snapshot.get("edl", {}).get("tracks", []):
            for clip in track.get("clips", []):
                try:
                    at = float(clip["at"]); in_point = float(clip["in_point"]); out_point = float(clip["out_point"])
                except (KeyError, TypeError, ValueError):
                    continue
                end = at + (out_point - in_point)
                if at <= t_value < end:
                    clips.append({"track_id": track.get("id"), "clip_id": clip.get("id"), "asset_id": clip.get("asset_id"), "at": at, "in_point": in_point, "out_point": out_point})
        return {"timeline": snapshot, "playhead": {"t": float(t_value), "clips": clips}}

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
