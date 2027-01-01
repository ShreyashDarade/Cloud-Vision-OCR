import json
import uuid
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, File, Form, Header, Query, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.api.dependencies import Confirmed
from app.core.database import transaction
from app.core.exceptions import Invalid, NotFound
from app.core.storage import get_storage, in_pieces
from app.modules.documents import repository, service
from app.modules.documents.models import Document
from app.modules.documents.schemas import (
    DocumentDetail,
    DocumentList,
    DocumentView,
    FromLink,
    PageView,
    SearchHit,
)
from app.modules.recognition import repository as runs
from app.modules.recognition.routes import picture, run_view
from app.modules.recognition.schemas import NewRun

router = APIRouter(tags=["Documents"])


def _views(session: Session, rows: list[Document]) -> list[DocumentView]:
    latest = runs.latest_runs(session, [row.id for row in rows])
    done = runs.pages_done(session, [run.id for run in latest.values()])
    views = []
    for row in rows:
        view = DocumentView.model_validate(row)
        if run := latest.get(row.id):
            view.latest_run = run_view(run, done.get(run.id, 0))
        views.append(view)
    return views


@router.post("/documents", status_code=202)
def upload_documents(
    who: Confirmed,
    files: Annotated[list[UploadFile], File()],
    run: Annotated[str, Form(description="JSON: engine, connection_id and options")] = "{}",
    idempotency_key: Annotated[str | None, Header()] = None,
) -> DocumentList:
    """Upload one or more files. Reading starts at once and continues in the background."""
    try:
        new_run = NewRun.model_validate(json.loads(run))
    except (ValidationError, ValueError):
        raise Invalid("invalid_options", "The reading options are not valid.") from None
    rows = service.upload(
        who.user,
        [service.Upload(file.filename or "document", file.file) for file in files],
        new_run,
        allowed=who.allowed_connections,
        idempotency_key=idempotency_key,
    )
    with transaction() as session:
        return DocumentList(documents=_views(session, rows), next=None)


@router.post("/documents/from-link", status_code=202)
def import_from_link(new: FromLink, who: Confirmed) -> DocumentView:
    row = service.import_link(who.user, new.link, new.run, allowed=who.allowed_connections)
    with transaction() as session:
        return _views(session, [row])[0]


@router.get("/documents")
def list_documents(
    who: Confirmed,
    before: uuid.UUID | None = None,
    batch_id: uuid.UUID | None = None,
    status: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
) -> DocumentList:
    with transaction() as session:
        rows = repository.listed(
            session, who.user.id, before=before, batch_id=batch_id, status=status, limit=limit + 1
        )
        more = len(rows) > limit
        rows = rows[:limit]
        return DocumentList(documents=_views(session, rows), next=rows[-1].id if more else None)


@router.get("/search")
def search(
    who: Confirmed,
    query: Annotated[str, Query(min_length=1, max_length=200)],
    limit: Annotated[int, Query(ge=1, le=100)] = 40,
) -> list[SearchHit]:
    """Matches in excerpts are marked with the characters U+0002 and U+0003."""
    with transaction() as session:
        return [
            SearchHit.model_validate(row) for row in runs.search(session, who.user.id, query, limit)
        ]


@router.get("/documents/{document_id}")
def get_document(document_id: uuid.UUID, who: Confirmed) -> DocumentDetail:
    row = service.get(who.user.id, document_id)
    with transaction() as session:
        found = runs.runs_of(session, row.id)
        done = runs.pages_done(session, [run.id for run in found])
        return DocumentDetail(
            **_views(session, [row])[0].model_dump(),
            pages=[PageView.model_validate(page) for page in repository.pages(session, row.id)],
            runs=[run_view(run, done.get(run.id, 0)) for run in found],
        )


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: uuid.UUID, who: Confirmed) -> None:
    service.delete(who.user.id, document_id)


def attachment(name: str) -> dict[str, str]:
    """A download name in any language, with nothing that could break the header."""
    safe = set(".-_ ")
    plain = "".join(x if (x.isascii() and x.isalnum()) or x in safe else "_" for x in name)
    return {
        "Content-Disposition": (
            f"attachment; filename=\"{plain}\"; filename*=UTF-8''{quote(name, safe='')}"
        )
    }


@router.get("/documents/{document_id}/original", response_class=Response)
def download_original(document_id: uuid.UUID, who: Confirmed) -> StreamingResponse:
    row = service.get(who.user.id, document_id)
    try:
        file = get_storage().open(f"{row.folder}/original")
    except FileNotFoundError:
        raise NotFound("file") from None
    headers = attachment(row.file_name) | {"Content-Length": str(row.size_bytes)}
    return StreamingResponse(
        in_pieces(file), media_type="application/octet-stream", headers=headers
    )


@router.get("/documents/{document_id}/pages/{number}/image", response_class=Response)
def get_page_picture(document_id: uuid.UUID, number: int, who: Confirmed) -> StreamingResponse:
    return picture([f"{service.get(who.user.id, document_id).folder}/pages/{number}.jpg"])
