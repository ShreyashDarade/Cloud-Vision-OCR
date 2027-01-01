"""The API program: puts the parts together. Started with `foliotext api`."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from prometheus_client import start_http_server

from app.api import error_handlers, health, middleware
from app.api.router import api_router
from app.core.config import get_settings
from app.core.database import database_is_ready
from app.core.logging import set_up_logging
from app.modules.accounts.service import prepare_setup_code


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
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
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/v1/openapi.json",
    )
    middleware.install(app)
    error_handlers.install(app)
    app.include_router(health.router)
    app.include_router(api_router)
    return app
