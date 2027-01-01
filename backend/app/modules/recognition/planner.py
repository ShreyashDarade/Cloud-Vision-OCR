"""Starts readings and chooses an engine when the person left the choice to Foliotext."""

import uuid
from datetime import datetime

from sqlalchemy.orm import Session

from app.core import job_queue as jobs
from app.core.database import now
from app.core.exceptions import Conflict, Invalid, NotAllowed, TooMany
from app.modules.accounts.models import User
from app.modules.billing import service as billing
from app.modules.connections import service as connections
from app.modules.connections.models import Connection
from app.modules.documents.models import Document
from app.modules.engines import service as engines
from app.modules.engines.contract import EngineFailure
from app.modules.engines.languages import SCRIPT_LANGUAGES
from app.modules.recognition import repository
from app.modules.recognition.models import Run
from app.modules.recognition.schemas import NewRun

AUTOMATIC = "automatic"
# What RapidOCR's built-in model reads. Everything else goes to Tesseract.
RAPIDOCR_SCRIPTS = {"", "Latin", "Han"}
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
    limit = billing.monthly_limit(session, user_id)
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
        _check_choice(session, user, engine, new, allowed)
    elif new.connection_id:
        raise Invalid("engine_needed", "Name the engine to use with this connection.")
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


def _check_choice(
    session: Session, user: User, engine_id: str, new: NewRun, allowed: frozenset[uuid.UUID] | None
) -> None:
    engine = engines.find(engine_id)
    if not engine.needs_connection:
        if new.connection_id:
            raise Invalid("connection_not_needed", f"{engine.name} does not use a connection.")
        if engine_id not in engines.enabled_ids(session, user.id):
            raise Conflict("engine_not_enabled", f"Enable {engine.name} on the Engines page first.")
        return
    if new.connection_id is None:
        raise Invalid("connection_needed", f"Choose which {engine.name} connection to use.")
    connection = connections.find(session, user.id, new.connection_id)
    if connection.provider != engine_id:
        raise Invalid("connection_wrong", f"That connection is not for {engine.name}.")
    if allowed is not None and connection.id not in allowed:
        raise NotAllowed("connection_not_allowed", "This API key may not use that connection.")
    if connection.status != "working":
        raise Conflict("connection_not_working", f"Your {engine.name} connection is not working.")
    if engine.needs_model and not new.options.model:
        raise Invalid("model_needed", f"Choose a {engine.model_label.lower()}.")


def reading_job(session: Session, run: Run) -> str:
    """Only the caller process takes jobs that need somebody's key or computer."""
    if run.connection_id is None:
        return "read_document"
    connection = session.get(Connection, run.connection_id)
    return "read_with_computer" if connection and connection.connector_id else "read_with_provider"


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
    jobs.enqueue(session, reading_job(session, run), {"run_id": str(run.id)}, user_id=user.id)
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
