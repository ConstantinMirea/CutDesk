"""Webhook delivery for CutDesk job completions (stdlib only)."""

from __future__ import annotations

import hashlib
import hmac
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import time


class WebhookError(ValueError):
    """Raised when a callback URL is not allowed."""


def settings() -> dict:
    from engine import config

    table = config.get_config().get("webhooks", {}) or {}
    return {
        "secret": table.get("secret", ""),
        "allowed_hosts": list(table.get("allowed_hosts", []) or []),
        "timeout_seconds": table.get("timeout_seconds", 5.0),
        "retries": table.get("retries", 3),
        "backoff_seconds": table.get("backoff_seconds", 0.5),
    }


def validate_callback_url(url, allowed_hosts=None) -> str:
    if allowed_hosts is None:
        allowed_hosts = settings()["allowed_hosts"]
    allowed = {str(host).lower() for host in (allowed_hosts or [])}
    parsed = urlsplit(url or "")
    host = parsed.hostname or ""
    if parsed.scheme not in {"http", "https"} or not host or host.lower() not in allowed:
        raise WebhookError("callback host not allowed: " + host)
    return url


def sign_body(secret: str, body: bytes) -> str:
    return hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def build_payload(job) -> dict:
    return {
        "job_id": job.job_id,
        "status": job.status,
        "output": job.output,
        "delivery_id": f"{job.job_id}:{job.status}",
    }


def deliver(callback_url, payload, *, secret=None, allowed_hosts=None, timeout=None, retries=None, backoff=None, log=None) -> bool:
    current = settings()
    if secret is None:
        secret = current["secret"]
    if allowed_hosts is None:
        allowed_hosts = current["allowed_hosts"]
    if timeout is None:
        timeout = current["timeout_seconds"]
    if retries is None:
        retries = current["retries"]
    if backoff is None:
        backoff = current["backoff_seconds"]
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json", "X-CutDesk-Signature": "sha256=" + sign_body(secret, body), "X-CutDesk-Delivery-Id": payload["delivery_id"]}
    error = None
    for attempt in range(retries + 1):
        try:
            request = Request(callback_url, data=body, headers=headers, method="POST")
            with urlopen(request, timeout=timeout) as response:
                status = response.status
            if 200 <= status < 300:
                if log is not None:
                    log("webhook delivered " + payload["delivery_id"])
                return True
            error = f"HTTP {status}"
        except HTTPError as exc:
            error = f"HTTP {exc.code}"
        except (URLError, TimeoutError, OSError) as exc:
            error = str(exc)
        except Exception as exc:  # deliver never raises
            error = str(exc)
        if attempt < retries:
            time.sleep(backoff * 2 ** attempt)
    if log is not None:
        try:
            log("webhook failed " + payload["delivery_id"] + ": " + str(error))
        except Exception:
            pass
    return False
