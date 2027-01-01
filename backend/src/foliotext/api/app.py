"""Puts the API together: routes, error answers, security headers and request ids."""

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, start_http_server
from starlette.exceptions import HTTPException

from foliotext.core.config import get_settings
from foliotext.core.database import database_is_ready
from foliotext.core.exceptions import AppError
from foliotext.core.logging import get_logger, set_up_logging
from foliotext.modules.accounts.routes import account, auth, public
from foliotext.modules.accounts.service import prepare_setup_code
from foliotext.modules.api_keys.routes import router as api_key_routes
from foliotext.modules.documents.routes import router as document_routes
from foliotext.modules.engines.routes import catalogue
from foliotext.modules.exports.routes import router as export_routes
from foliotext.modules.recognition.routes import router as run_routes

log = get_logger("http")
REQUESTS = Counter("foliotext_requests_total", "Requests", ["method", "route", "status"])
DURATION = Histogram("foliotext_request_seconds", "Time to answer", ["route"])


def _error(
    status: int,
    code: str,
    message: str,
    *,
    retry_after: int | None = None,
    fields: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = structlog.contextvars.get_contextvars().get("request_id")
    content: dict[str, object] = {"code": code, "message": message, "request_id": request_id}
    if fields:
        content["fields"] = fields
    headers = {"Retry-After": str(retry_after)} if retry_after else None
    return JSONResponse({"error": content}, status_code=status, headers=headers)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    if settings.metrics_port:
        start_http_server(settings.metrics_port, addr="127.0.0.1")
    if database_is_ready() and (code := prepare_setup_code()):
        # Printed, not logged: log collectors must not receive it.
        print(
            f"\n  Create the first account: {settings.public_url}/sign-up\n  Setup code: {code}\n",
            flush=True,
        )
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    set_up_logging(settings.log_level, settings.log_format)
    app = FastAPI(
        title="Foliotext API",
        version="2.0.0",
        lifespan=_lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/v1/openapi.json",
    )

    @app.middleware("http")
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
            response = _error(500, "server_error", "Something went wrong on our side.")
        seconds = time.perf_counter() - started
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
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers.setdefault(
            "Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'; sandbox"
        )
        response.headers.setdefault("Cache-Control", "no-store")
        if settings.public_url.startswith("https://"):
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response

    @app.exception_handler(AppError)
    async def known_error(_request: Request, error: AppError) -> JSONResponse:
        return _error(error.status, error.code, error.message, retry_after=error.retry_after)

    @app.exception_handler(RequestValidationError)
    async def wrong_input(_request: Request, error: RequestValidationError) -> JSONResponse:
        fields = {
            ".".join(str(part) for part in problem["loc"][1:]) or "body": problem[
                "msg"
            ].removeprefix("Value error, ")
            for problem in error.errors()
        }
        return _error(422, "invalid_input", "Some of the details are not right.", fields=fields)

    @app.exception_handler(HTTPException)
    async def framework_error(_request: Request, error: HTTPException) -> JSONResponse:
        messages = {404: "This address does not exist.", 405: "This address does not accept that."}
        return _error(
            error.status_code,
            "not_found" if error.status_code == 404 else "request_refused",
            messages.get(error.status_code, str(error.detail)),
        )

    @app.get("/health/live", include_in_schema=False)
    def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready", include_in_schema=False)
    def ready() -> JSONResponse:
        good = database_is_ready()
        return JSONResponse(
            {"status": "ok" if good else "not_ready", "database": good},
            status_code=200 if good else 503,
        )

    api = APIRouter(prefix="/api/v1")
    for router in (
        public,
        auth,
        account,
        api_key_routes,
        catalogue,
        document_routes,
        run_routes,
        export_routes,
    ):
        api.include_router(router)
    app.include_router(api)
    return app
