"""Checks for the system that runs the containers."""

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.database import database_is_ready

router = APIRouter(include_in_schema=False)


@router.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready")
def ready() -> JSONResponse:
    good = database_is_ready()
    return JSONResponse(
        {"status": "ok" if good else "not_ready", "database": good},
        status_code=200 if good else 503,
    )
