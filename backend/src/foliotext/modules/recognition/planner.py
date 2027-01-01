"""Starts readings and chooses an engine when the person left the choice to Foliotext."""

import uuid
from datetime import datetime

from sqlalchemy.orm import Session

from foliotext.core import job_queue as jobs
from foliotext.core.config import get_settings
from foliotext.core.database import now
from foliotext.core.exceptions import Conflict, Invalid, TooMany
from foliotext.modules.accounts.models import User
from foliotext.modules.documents.models import Document
from foliotext.modules.engines import service as engines
from foliotext.modules.engines.contract import EngineFailure
from foliotext.modules.engines.runtime import RAPIDOCR_SCRIPTS, SCRIPT_LANGUAGES
from foliotext.modules.recognition import repository
from foliotext.modules.recognition.models import Run
from foliotext.modules.recognition.schemas import NewRun

AUTOMATIC = "automatic"
# Languages RapidOCR's built-in model reads. Others go to Tesseract.
RAPIDOCR_LANGUAGES = {
    "zh",
    "zh-hans",
    "zh-hant",
    "en",
    "fr",
    "de",
    "es",
    "it",
    "pt",
    "nl",
    "sv",
    "no",
    "da",
    "fi",
    "pl",
    "cs",
    "ro",
    "hu",
    "tr",
    "id",
    "vi",
}


def month_start() -> datetime:
    return now().replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def pages_left(session: Session, user_id: uuid.UUID) -> int | None:
    limit = get_settings().monthly_pages_per_account
    if limit is None:
        return None
    return max(limit - repository.pages_used(session, user_id, month_start()), 0)


def start_run(
    session: Session,
    user: User,
    document: Document,
    new: NewRun,
    *,
    allowed: frozenset[uuid.UUID] | None,
) -> Run:
    engine = new.engine
    if engine == AUTOMATIC and user.default_engine in engines.ready_ids(session, user.id):
        engine = user.default_engine or AUTOMATIC
    if engine != AUTOMATIC:
        found = engines.find(engine)
        if found.runs_on == "instance" and engine not in engines.enabled_ids(session, user.id):
            raise Conflict("engine_not_enabled", f"Enable {found.name} on the Engines page first.")
    if allowed is not None and new.connection_id and new.connection_id not in allowed:
        raise Invalid("connection_not_allowed", "This API key may not use that connection.")
    if pages_left(session, user.id) == 0:
        raise TooMany("page_limit", "You have used all your pages for this month.")
    run = Run(
        user_id=user.id,
        document_id=document.id,
        engine_id=engine,
        connection_id=new.connection_id,
        options=new.options.model_dump(mode="json"),
    )
    session.add(run)
    session.flush()
    return run


def read_again(
    session: Session,
    user: User,
    document: Document,
    new: NewRun,
    allowed: frozenset[uuid.UUID] | None,
) -> Run:
    if document.status != "ready":
        raise Conflict("document_not_ready", "Wait until this document has been inspected.")
    run = start_run(session, user, document, new, allowed=allowed)
    jobs.enqueue(session, "read_document", {"run_id": str(run.id)}, user_id=user.id)
    return run


def choose_engine(ready: list[str], languages: list[str], script: str, kinds: set[str]) -> str:
    """Only from engines this person enabled. Never anything that sends pages elsewhere."""
    if not ready:
        raise EngineFailure(
            "no_engine", "These pages need an engine. Enable a free one on the Engines page."
        )
    wanted = {language.lower() for language in languages}
    other_script = bool(wanted - RAPIDOCR_LANGUAGES) or (
        not wanted and script not in RAPIDOCR_SCRIPTS and script in SCRIPT_LANGUAGES
    )
    order = ["tesseract", "rapidocr"] if other_script else ["rapidocr", "tesseract"]
    if "photographed" in kinds and not other_script:
        order = ["rapidocr", "tesseract"]
    return next((engine for engine in order if engine in ready), ready[0])


def fail_open_runs(session: Session, document_id: uuid.UUID, code: str, message: str) -> None:
    for run in repository.open_runs(session, document_id):
        run.status, run.finished_at = "failed", now()
        run.problem_code, run.problem_message = code, message[:300]
