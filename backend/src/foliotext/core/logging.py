"""Structured logs. Personal content is dropped even when a caller passes it by mistake."""

import logging
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

PRIVATE_FIELDS = {
    "authorization",
    "body",
    "cookie",
    "credential",
    "email",
    "file_name",
    "filename",
    "key",
    "name",
    "password",
    "secret",
    "text",
    "token",
    "url",
}


def drop_private_fields(
    _logger: Any, _method: str, event: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    for field in PRIVATE_FIELDS & event.keys():
        event[field] = "[removed]"
    return event


def set_up_logging(level: str, style: str) -> None:
    logging.basicConfig(stream=sys.stdout, level=level, format="%(message)s", force=True)
    for noisy in ("httpx", "httpcore", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if style == "json"
        else structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            drop_private_fields,
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level)),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(part: str) -> Any:
    return structlog.get_logger(part=part)
