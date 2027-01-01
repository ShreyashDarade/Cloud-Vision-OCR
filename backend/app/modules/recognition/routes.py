import json
import uuid

from fastapi import APIRouter, Query
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.dependencies import Confirmed
from app.core.database import now, transaction
from app.core.exceptions import Conflict, NotFound
from app.core.storage import get_storage, in_pieces
from app.modules.billing.service import monthly_limit
from app.modules.documents import repository as documents
from app.modules.engines.settings import all_engines
from app.modules.recognition import planner, repository
from app.modules.recognition.models import Run
from app.modules.recognition.quality import compare
from app.modules.recognition.schemas import NewRun, PageResultView, RunView

router = APIRouter(tags=["Readings"])
OTHER_NAMES = {"automatic": "Automatic", "file_text": "The file's own text"}


def run_view(run: Run, done: int) -> RunView:
    view = RunView.model_validate(run)
    engine = all_engines().get(run.engine_id)
    view.engine_name = engine.name if engine else OTHER_NAMES.get(run.engine_id, run.engine_id)
    view.pages_done = done
    return view


def find_run(session: Session, user_id: uuid.UUID, run_id: uuid.UUID) -> Run:
    run = repository.get_run(session, user_id, run_id)
    if run is None:
        raise NotFound("reading")
    return run


@router.post("/documents/{document_id}/runs", status_code=202)
def read_again(document_id: uuid.UUID, new: NewRun, who: Confirmed) -> RunView:
    """Read the same document again with another engine or other options."""
    with transaction() as session:
        document = documents.get(session, who.user.id, document_id, lock=True)
        if document is None:
            raise NotFound("document")
        run = planner.read_again(session, who.user, document, new, who.allowed_connections)
        return run_view(run, 0)


@router.get("/runs/{run_id}")
def get_run(run_id: uuid.UUID, who: Confirmed) -> RunView:
    with transaction() as session:
        run = find_run(session, who.user.id, run_id)
        return run_view(run, repository.pages_done(session, [run.id]).get(run.id, 0))


@router.post("/runs/{run_id}/cancel", status_code=204)
def cancel_run(run_id: uuid.UUID, who: Confirmed) -> None:
    with transaction() as session:
        run = find_run(session, who.user.id, run_id)
        session.refresh(run, with_for_update=True)
        if run.status not in ("waiting", "reading"):
            raise Conflict("run_finished", "This reading has already finished.")
        run.status, run.finished_at = "cancelled", now()


def page_view(session: Session, run: Run, number: int) -> PageResultView:
    result = repository.result(session, run.id, number)
    if result is None:
        raise NotFound("page")
    view = PageResultView.model_validate(result)
    if result.source != "problem":
        with get_storage().open(run.layout_key(number)) as file:
            layout = json.loads(file.read())
        view = PageResultView.model_validate({**view.model_dump(), **layout})
    return view


@router.get("/runs/{run_id}/pages/{number}")
def get_page(run_id: uuid.UUID, number: int, who: Confirmed) -> PageResultView:
    with transaction() as session:
        return page_view(session, find_run(session, who.user.id, run_id), number)


@router.get("/runs/{run_id}/pages/{number}/image", response_class=Response)
def get_page_image(run_id: uuid.UUID, number: int, who: Confirmed) -> StreamingResponse:
    """The picture that positions refer to: corrected if the page was corrected."""
    with transaction() as session:
        run = find_run(session, who.user.id, run_id)
        document = documents.get(session, who.user.id, run.document_id)
    assert document  # noqa: S101
    return picture(
        [run.layout_key(number).replace(".json", ".jpg"), f"{document.folder}/pages/{number}.jpg"]
    )


def picture(keys: list[str]) -> StreamingResponse:
    storage = get_storage()
    for key in keys:
        try:
            file = storage.open(key)
        except FileNotFoundError:
            continue
        headers = {
            "Cache-Control": "private, max-age=3600",
            "Content-Length": str(storage.size(key)),
        }
        return StreamingResponse(in_pieces(file), media_type="image/jpeg", headers=headers)
    raise NotFound("page image")


class Comparison(BaseModel):
    first: RunView
    second: RunView
    only_first: float
    only_second: float
    numbers_only_first: list[str]
    numbers_only_second: list[str]


@router.get("/runs/{run_id}/pages/{number}/compare")
def compare_page(
    run_id: uuid.UUID, number: int, who: Confirmed, other: uuid.UUID = Query(alias="with")
) -> Comparison:
    """Where two readings of a page disagree. Neither is assumed to be right."""
    with transaction() as session:
        first, second = (
            find_run(session, who.user.id, run_id),
            find_run(session, who.user.id, other),
        )
        if first.document_id != second.document_id:
            raise Conflict("other_document", "These readings are of different documents.")
        left, right = (repository.result(session, run.id, number) for run in (first, second))
        if left is None or right is None:
            raise NotFound("page")
        return Comparison.model_validate(
            {
                "first": run_view(first, 0),
                "second": run_view(second, 0),
                **compare(left.text, right.text),
            }
        )


class Usage(BaseModel):
    since: str
    pages: int
    limit: int | None
    by_engine: dict[str, int]
    stored_bytes: int


@router.get("/usage")
def get_usage(who: Confirmed) -> Usage:
    with transaction() as session:
        since = planner.month_start()
        engines = repository.usage_by_engine(session, who.user.id, since)
        return Usage(
            since=since.isoformat(),
            pages=sum(engines.values()),
            limit=monthly_limit(session, who.user.id),
            by_engine=engines,
            stored_bytes=documents.bytes_stored(session, who.user.id),
        )
