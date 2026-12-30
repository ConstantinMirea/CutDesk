"""CutDesk web UI shell: session auth, project list and job queue view.

The caller (the later wiring job) passes the bearer token, so this module
never reads config.local.toml and never imports cutdesk_mcp.server.
Sessions are server-side, in a dict attached to the router; the browser
only ever holds an HttpOnly session cookie plus the CSRF token returned
by login.
"""

from __future__ import annotations

import hmac
import json
import mimetypes
import secrets
import time
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from engine import config as engine_config
from jobqueue import jobs
from project import approvals as approvals_module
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
_STATIC_COMPARE = Path(__file__).resolve().parent / "static" / "compare.js"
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

    @router.get("/compare.js")
    def compare_js():
        return FileResponse(_STATIC_COMPARE, media_type="application/javascript")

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

    def _version_duration(project_dir, version_id):
        try:
            version_int = int(str(version_id).lstrip("vV"))
        except (TypeError, ValueError):
            version_int = None
        candidates = []
        if version_int is not None:
            candidates.append(project_dir / "v{}.json".format(version_int))
        candidates.append(project_dir / "current.json")
        for candidate in candidates:
            try:
                with candidate.open(encoding="utf-8") as handle:
                    data = json.load(handle)
            except Exception:
                continue
            if "duration_seconds" in data:
                try:
                    return float(data["duration_seconds"])
                except (TypeError, ValueError):
                    pass
            ends = [clip.get("tl_out", 0) for track in data.get("tracks", []) for clip in track.get("clips", [])] + [overlay.get("out", 0) for overlay in data.get("overlays", [])]
            try:
                return float(max(ends, default=0.0))
            except (TypeError, ValueError):
                return 0.0
        return 0.0

    @router.get("/api/compare")
    def compare(request: Request, project: str = "", left: str = "", right: str = "", session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        if left and left == right:
            return JSONResponse(status_code=400, content={"error": "left and right must be different versions."})
        if not project:
            return JSONResponse(status_code=404, content={"error": "Project not found."})
        try:
            loaded = store.open_project(project, work_dir)
        except Exception:
            return JSONResponse(status_code=404, content={"error": "Project not found."})
        base = Path(work_dir) if work_dir is not None else Path(engine_config.work_dir())
        project_dir = base / "projects" / project
        base_dir = base.resolve()
        def resolve_side(version_id):
            version_dir = base_dir / "projects" / project
            # History versions live in history.json (project/history.py):
            # current version and snapshots map labels to version numbers.
            try:
                with (version_dir / "history.json").open(encoding="utf-8") as handle:
                    history_state = json.load(handle)
            except Exception:
                history_state = {}
            if isinstance(history_state, dict) and isinstance(history_state.get("snapshots"), dict) and version_id in history_state["snapshots"]:
                pass
            render_path = None
            source = "preview"
            for candidate in sorted((version_dir / "renders").glob("*{}*".format(version_id)) if (version_dir / "renders").is_dir() else [], key=lambda p: p.name):
                if candidate.is_file():
                    render_path = str(candidate)
                    source = "render"
                    break
            if render_path is None:
                renders_dir = base_dir / "renders"
                if renders_dir.is_dir():
                    for candidate in sorted(renders_dir.glob("*{}*".format(version_id)), key=lambda p: p.name):
                        if candidate.is_file():
                            render_path = str(candidate)
                            source = "render"
                            break
            if render_path is None:
                def _enqueue_preview(version_id=version_id, project_name=project):
                    try:
                        previews = base_dir / "previews"
                        previews.mkdir(parents=True, exist_ok=True)
                    except Exception:
                        pass
                    return {"preview": version_id, "project": project_name}
                try:
                    jobs.submit(_enqueue_preview, needs_gpu=False, kind="preview")
                except Exception:
                    pass
                source = "preview"
                render_path = None
            return {"version_id": version_id, "render_path": render_path, "duration_seconds": _version_duration(project_dir, version_id), "source": source}
        sides = [resolve_side(left), resolve_side(right)]
        return {"left": sides[0], "right": sides[1]}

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

    @router.post("/api/projects/{project_id}/overlays")
    async def create_overlay(request: Request, project_id: str, session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        provided_csrf = request.headers.get("X-CSRF-Token", "")
        if not provided_csrf or not hmac.compare_digest(provided_csrf, session["csrf"]):
            return JSONResponse(status_code=403, content={"error": CSRF_ERROR})
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "Request body is not valid JSON."})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "Overlay payload must be a JSON object."})
        from cutdesk_mcp.tools_visual import _persist_timed_overlay, _resolve_png_asset, _validate_timed_overlay

        payload = dict(body)
        payload["project_id"] = project_id
        try:
            spec = _validate_timed_overlay(payload)
        except ValueError as error:
            return JSONResponse(status_code=400, content={"error": str(error)})
        if spec["kind"] == "png":
            try:
                _resolve_png_asset(spec["asset_ref"], work_dir)
            except ValueError as error:
                return JSONResponse(status_code=400, content={"error": str(error)})
        try:
            project = store.open_project(project_id, work_dir)
        except Exception:
            return JSONResponse(status_code=404, content={"error": "Project not found."})
        try:
            overlay = _persist_timed_overlay(project, spec, work_dir)
        except ValueError as error:
            return JSONResponse(status_code=400, content={"error": str(error)})
        store.save_project(project, work_dir)
        result = dict(overlay)
        result.update({"project_id": project_id, "kind": spec["kind"], "start": spec["start"], "end": spec["end"]})
        if spec["kind"] == "text":
            result["text"] = spec["text"]
        return JSONResponse(status_code=201, content=result)

    @router.get("/api/approvals")
    def approvals_list(session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        return {"approvals": approvals_module.list_approvals(work_dir)}

    @router.get("/api/approvals/{approval_id}")
    def approvals_detail(request: Request, approval_id: str, session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        project_dir = approvals_module.find_approval_project_dir(approval_id, work_dir)
        if project_dir is None:
            return JSONResponse(status_code=404, content={"error": "Approval not found."})
        try:
            return approvals_module.get_approval(project_dir, approval_id)
        except Exception:
            return JSONResponse(status_code=404, content={"error": "Approval not found."})

    @router.post("/api/approvals/{approval_id}/approve")
    async def approvals_approve(request: Request, approval_id: str, session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        provided_csrf = request.headers.get("X-CSRF-Token", "")
        if not provided_csrf or not hmac.compare_digest(provided_csrf, session["csrf"]):
            return JSONResponse(status_code=403, content={"error": CSRF_ERROR})
        try:
            body = await request.json()
        except Exception:
            body = {}
        comment = body.get("comment", "") if isinstance(body, dict) and isinstance(body.get("comment", ""), str) else ""
        project_dir = approvals_module.find_approval_project_dir(approval_id, work_dir)
        if project_dir is None:
            return JSONResponse(status_code=404, content={"error": "Approval not found."})
        try:
            return approvals_module.decide_approval(project_dir, approval_id, "approved", comment)
        except KeyError:
            return JSONResponse(status_code=404, content={"error": "Approval not found."})

    @router.post("/api/approvals/{approval_id}/reject")
    async def approvals_reject(request: Request, approval_id: str, session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        provided_csrf = request.headers.get("X-CSRF-Token", "")
        if not provided_csrf or not hmac.compare_digest(provided_csrf, session["csrf"]):
            return JSONResponse(status_code=403, content={"error": CSRF_ERROR})
        try:
            body = await request.json()
        except Exception:
            body = {}
        comment = body.get("comment", "") if isinstance(body, dict) and isinstance(body.get("comment", ""), str) else ""
        project_dir = approvals_module.find_approval_project_dir(approval_id, work_dir)
        if project_dir is None:
            return JSONResponse(status_code=404, content={"error": "Approval not found."})
        try:
            return approvals_module.decide_approval(project_dir, approval_id, "rejected", comment)
        except KeyError:
            return JSONResponse(status_code=404, content={"error": "Approval not found."})

    @router.get("/approvals/{approval_id}")
    def approval_page(request: Request, approval_id: str, session=Depends(require_session)):
        if isinstance(session, JSONResponse):
            return session
        project_dir = approvals_module.find_approval_project_dir(approval_id, work_dir)
        if project_dir is None:
            return JSONResponse(status_code=404, content={"error": "Approval not found."})
        try:
            record = approvals_module.get_approval(project_dir, approval_id)
        except Exception:
            return JSONResponse(status_code=404, content={"error": "Approval not found."})
        import html as _html
        escaped_id = _html.escape(approval_id, quote=True)
        message = _html.escape(str(record.get("message", "")))
        csrf = _html.escape(session.get("csrf", ""), quote=True)
        page = (
            "<!DOCTYPE html><html><head><title>Approval {}</title></head><body>"
            "<h1>Approval {}</h1><p>{}</p>"
            '<input id="approval-comment" type="text" />'
            '<button id="approve-{}" type="button" onclick="decide(\'approve\')">Approve</button>'
            '<button id="reject-{}" type="button" onclick="decide(\'reject\')">Reject</button>'
            "<script>"
            "const CSRF = '{}';"
            "async function decide(action) {{ "
            "const comment = document.getElementById('approval-comment').value; "
            "await fetch('/ui/api/approvals/{}/' + action, {{method: 'POST', headers: {{'Content-Type': 'application/json', 'X-CSRF-Token': CSRF}}, body: JSON.stringify({{comment}}) }}); "
            "}}"
            "</script></body></html>".format(escaped_id, escaped_id, message, escaped_id, escaped_id, csrf, escaped_id)
        )
        return Response(content=page, media_type="text/html")

    return router


def create_ui_app(token: str, work_dir=None, session_ttl_seconds: int = 3600, clock=None) -> FastAPI:
    """Build a FastAPI app mounting only the ``/ui`` router."""
    app = FastAPI(title="CutDesk UI", version="1.0")
    app.include_router(
        create_ui_router(token, work_dir=work_dir, session_ttl_seconds=session_ttl_seconds, clock=clock)
    )
    return app
