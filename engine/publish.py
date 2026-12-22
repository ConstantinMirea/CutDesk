"""A1914: publish a finished job to an external portal (Reelzy 8b).

``publish()`` is the single gate for outbound portal submissions:

* ``dry_run=True`` (the default) makes no network call and only reports what
  would be submitted;
* a live publish (``dry_run=False``) requires a stored approval record
  for the ``job_id`` with status ``approved``
  (``project.approvals.has_approved_approval``) and ``reelzy.base_url``
  from config; the caller can never pass ``approved``,
  ``require_approval`` or ``base_url``;
* the Reelzy token is read read-only through the existing config loader
  (:func:`engine.config.get_config`, key ``reelzy.api_token``); a missing
  token raises ``ValueError('reelzy.api_token not configured')``;
* the request is one JSON POST to the config ``base_url`` + ``/publish``
  with the Bearer token header; HTTP 4xx fails immediately with the response body
  message, HTTP 5xx and connection errors are retried up to 3 attempts total
  and then raised as ``RuntimeError``.

The returned dict keeps the publish ``url``; no changelog store function fits
a job-keyed publish (the existing changelog store is project-directory
keyed), so the URL is kept only in the returned dict note.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from engine.config import get_config

#: Path appended to *base_url* for the publish POST.
PUBLISH_PATH = "/publish"

#: Total request attempts (first try plus retries) on 5xx/connection errors.
MAX_ATTEMPTS = 3

#: Per-request timeout in seconds.
TIMEOUT_SECONDS = 30


def _reelzy_token() -> str:
    """Read the Reelzy API token read-only through the existing config loader."""
    table = get_config()
    reelzy = table.get("reelzy")
    token = reelzy.get("api_token") if isinstance(reelzy, dict) else None
    if not token:
        raise ValueError("reelzy.api_token not configured")
    return str(token)


def _error_message_from_body(body: str) -> str:
    """Best-effort: the 'message' field of a JSON error body, else the raw text."""
    try:
        data = json.loads(body)
    except ValueError:
        return body.strip()
    if isinstance(data, dict) and data.get("message"):
        return str(data["message"])
    return body.strip()


def _post_publish(url: str, token: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """One JSON POST with the retry policy from the job spec.

    HTTP 4xx raises ``RuntimeError`` immediately carrying the response body
    message; HTTP 5xx responses and connection errors are retried up to
    ``MAX_ATTEMPTS`` attempts total, then a ``RuntimeError`` carrying the last
    HTTP status or error message is raised.
    """
    body = json.dumps(payload).encode("utf-8")
    last_error = "unknown error"
    for _attempt in range(MAX_ATTEMPTS):
        request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": "Bearer " + token,
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                raw = response.read().decode("utf-8", "replace")
                data = json.loads(raw) if raw.strip() else {}
                return data if isinstance(data, dict) else {"response": data}
        except urllib.error.HTTPError as err:
            try:
                raw = err.read().decode("utf-8", "replace")
            except Exception:  # pragma: no cover - defensive read of the error body
                raw = ""
            if 400 <= err.code < 500:
                raise RuntimeError(
                    "publish rejected by portal (HTTP {}): {}".format(
                        err.code, _error_message_from_body(raw)
                    )
                ) from None
            last_error = "HTTP {}".format(err.code)
        except urllib.error.URLError as err:
            last_error = str(getattr(err, "reason", None) or err)
    raise RuntimeError("publish failed after {} attempts: {}".format(MAX_ATTEMPTS, last_error))


def publish(
    job_id: Any,
    target: str = "reelzy",
    metadata: Optional[Dict[str, Any]] = None,
    dry_run: bool = True,
    work_dir=None,
) -> Dict[str, Any]:
    """Submit *job_id* to the *target* portal, or report what would happen.

    Live publish requires a stored approved approval for *job_id* and
    ``reelzy.base_url`` in config; ``dry_run`` defaults to True.
    """
    job_id = str(job_id)
    if dry_run:
        return {
            "dry_run": True,
            "job_id": job_id,
            "target": target,
            "note": "publish of '{}' would be submitted to '{}'".format(job_id, target),
        }
    from project import approvals as approvals_module

    if not approvals_module.has_approved_approval(str(job_id), work_dir=work_dir):
        raise ValueError("publish requires an approved approval for job '{}'".format(job_id))
    config = get_config()
    reelzy_config = config.get("reelzy") if isinstance(config, dict) else None
    base_url = reelzy_config.get("base_url") if isinstance(reelzy_config, dict) else None
    if not base_url:
        raise ValueError("reelzy.base_url not configured")
    token = _reelzy_token()
    url = str(base_url).rstrip("/") + PUBLISH_PATH
    payload = {"job_id": job_id, "target": target, "metadata": metadata or {}}
    response = _post_publish(url, token, payload)
    published_url = response.get("url")
    return {
        "url": published_url,
        "job_id": job_id,
        "target": target,
        "note": "Published '{}' to '{}' at '{}'".format(job_id, target, published_url),
    }