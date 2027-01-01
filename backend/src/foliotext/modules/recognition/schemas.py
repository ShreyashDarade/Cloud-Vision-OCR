import re
import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field

from foliotext.modules.engines.contract import Line, Table


def _languages(values: list[str]) -> list[str]:
    cleaned = [value.strip() for value in values if value.strip()]
    if any(not re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*", value) for value in cleaned):
        raise ValueError("Use language codes such as en, hi or zh-Hans.")
    return cleaned


class RunOptions(BaseModel):
    """What a person can change for one reading. "auto" leaves it to Foliotext."""

    languages: Annotated[list[str], AfterValidator(_languages)] = Field(
        default_factory=list, max_length=8
    )
    dpi: int | None = Field(default=None, ge=72, le=600)
    use_file_text: Literal["auto", "never"] = "auto"
    turn: Literal["auto", "0", "90", "180", "270"] = "auto"
    straighten: Literal["auto", "on", "off"] = "auto"
    flatten: Literal["auto", "on", "off"] = "auto"
    clean_up: Literal["auto", "on", "off"] = "auto"
    model: str | None = Field(default=None, max_length=200)


class NewRun(BaseModel):
    engine: str = Field(default="automatic", max_length=60)
    connection_id: uuid.UUID | None = None
    options: RunOptions = Field(default_factory=RunOptions)


class RunView(BaseModel, from_attributes=True):
    id: uuid.UUID
    document_id: uuid.UUID
    engine_id: str
    engine_name: str = ""
    engine_version: str | None
    options: dict[str, Any]
    status: str
    problem_code: str | None
    problem_message: str | None
    created_at: datetime
    finished_at: datetime | None
    pages_done: int = 0


class PageResultView(BaseModel, from_attributes=True):
    number: int
    text: str
    confidence: float | None
    language: str | None
    source: str
    corrections: list[dict[str, Any]]
    dpi: int | None
    flags: list[str]
    milliseconds: int
    problem_code: str | None
    problem_message: str | None
    lines: list[Line] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    markdown: str | None = None
