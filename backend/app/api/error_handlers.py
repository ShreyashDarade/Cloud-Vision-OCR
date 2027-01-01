"""Every error leaves in one shape: code, message, request id and, for forms, the fields."""

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.core.exceptions import AppError
from app.core.logging import get_logger
from app.modules.billing.provider import BillingProblem

log = get_logger("http")

FRAMEWORK_MESSAGES = {
    404: "This address does not exist.",
    405: "This address does not accept that.",
}


def error_answer(
    status: int,
    code: str,
    message: str,
    *,
    retry_after: int | None = None,
    fields: dict[str, str] | None = None,
) -> JSONResponse:
    content: dict[str, object] = {
        "code": code,
        "message": message,
        "request_id": structlog.contextvars.get_contextvars().get("request_id"),
    }
    if fields:
        content["fields"] = fields
    headers = {"Retry-After": str(retry_after)} if retry_after else None
    return JSONResponse({"error": content}, status_code=status, headers=headers)


async def _known_error(_request: Request, error: AppError) -> JSONResponse:
    return error_answer(error.status, error.code, error.message, retry_after=error.retry_after)


async def _payment_problem(_request: Request, problem: BillingProblem) -> JSONResponse:
    # The reason is for the operator. People get a sentence they can act on.
    log.warning("payment_problem", reason=str(problem))
    message = "The payment service did not accept this. Nothing was charged. Try again later."
    return error_answer(502, "payment_problem", message)


async def _wrong_input(_request: Request, error: RequestValidationError) -> JSONResponse:
    fields = {}
    for problem in error.errors():
        name = ".".join(str(part) for part in problem["loc"][1:]) or "body"
        fields[name] = problem["msg"].removeprefix("Value error, ")
    return error_answer(422, "invalid_input", "Some of the details are not right.", fields=fields)


async def _framework_error(_request: Request, error: HTTPException) -> JSONResponse:
    code = "not_found" if error.status_code == 404 else "request_refused"
    message = FRAMEWORK_MESSAGES.get(error.status_code, str(error.detail))
    return error_answer(error.status_code, code, message)


def install(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _known_error)  # type: ignore[arg-type]
    app.add_exception_handler(BillingProblem, _payment_problem)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, _wrong_input)  # type: ignore[arg-type]
    app.add_exception_handler(HTTPException, _framework_error)  # type: ignore[arg-type]
