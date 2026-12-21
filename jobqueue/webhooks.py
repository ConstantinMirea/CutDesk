"""Webhook delivery for terminal CutDesk jobs (stdlib only)."""

from __future__ import annotations

import hashlib
import hmac
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import time

from engine import config


class WebhookError(ValueError):
    """Raised when a callback URL is not allowed."""


def settings() -> dict:
    try:
        table = config.get_config().get("webhooks", {}) or {}
    except Exception:
        table = {}
    return {
        "secret": table.get("secret", ""),
        "allowed_hosts": table.get("allowed_hosts", []),
        "timeout_seconds": table.get("timeout_seconds", 5.0),
        "retries": table.get("retries", 3),
        "backoff_seconds": table.get("backoff_seconds", 0.5),
    }


def validate_callback_url(url, allowed_hosts=None) -> str:
    if allowed_hosts is None:
        allowed_hosts = settings().get("allowed_hosts", [])
    allowed = {str(host).lower() for host in (allowed_hosts or [])}
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if parsed.scheme not in {"http", "https"} or host.lower() not in allowed:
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
    try:
        cfg = settings()
        if secret is None:
            secret = cfg.get("secret", "")
        if allowed_hosts is None:
            allowed_hosts = cfg.get("allowed_hosts", [])
        if timeout is None:
            timeout = cfg.get("timeout_seconds", 5.0)
        if retries is None:
            retries = cfg.get("retries", 3)
        if backoff is None:
            backoff = cfg.get("backoff_seconds", 0.5)
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        delivery_id = payload["delivery_id"]
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                headers = {"Content-Type": "application/json", "X-CutDesk-Signature": "sha256=" + sign_body(secret, body), "X-CutDesk-Delivery-Id": payload["delivery_id"]}
                request = Request(callback_url, data=body, headers=headers, method="POST")
                try:
                    with urlopen(request, timeout=timeout) as response:
                        status = response.status
                        response.read()
                except HTTPError as err:
                    status = err.code
                    try:
                        err.read()
                    except Exception:
                        pass
                if 200 <= status <= 299:
                    if log is not None:
                        log(f"webhook delivered {delivery_id}")
                    return True
                last_error = RuntimeError(f"HTTP {status}")
            except (URLError, TimeoutError, OSError) as err:
                last_error = err
            if attempt < retries:
                time.sleep(backoff * 2 ** attempt)
        if log is not None:
            log(f"webhook failed {delivery_id}: {last_error}")
        return False
    except Exception as err:  # deliver never raises
        if log is not None:
            try:
                log(f"webhook failed {payload.get('delivery_id', '')}: {err}")
            except Exception:
                pass
        return False
