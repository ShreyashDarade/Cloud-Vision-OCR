"""Wraps every request: an id, a log line, metrics and security headers."""

import time
import uuid
from collections.abc import Awaitable, Callable

import structlog
from fastapi import FastAPI, Request, Response
from prometheus_client import Counter, Histogram

from app.api.error_handlers import error_answer
from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger("http")
REQUESTS = Counter("foliotext_requests_total", "Requests", ["method", "route", "status"])
DURATION = Histogram("foliotext_request_seconds", "Time to answer", ["route"])


def install(app: FastAPI) -> None:
    app.middleware("http")(around_each_request)


async def around_each_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    structlog.contextvars.clear_contextvars()
    request_id = uuid.uuid4().hex[:16]
    structlog.contextvars.bind_contextvars(request_id=request_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("request_failed")
        response = error_answer(500, "server_error", "Something went wrong on our side.")
    _record(request, response, time.perf_counter() - started)
    _secure(response, request_id)
    return response


def _record(request: Request, response: Response, seconds: float) -> None:
    # The pattern, not the address, so logs hold no ids and metrics stay small.
    route = getattr(request.scope.get("route"), "path", "unknown")
    REQUESTS.labels(request.method, route, response.status_code).inc()
    DURATION.labels(route).observe(seconds)
    log.info(
        "request",
        method=request.method,
        route=route,
        status=response.status_code,
        ms=round(seconds * 1000),
    )


def _secure(response: Response, request_id: str) -> None:
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers.setdefault(
        "Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; sandbox"
    )
    response.headers.setdefault("Cache-Control", "no-store")
    if get_settings().public_url.startswith("https://"):
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
