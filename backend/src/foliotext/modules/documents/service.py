"""The rules for documents: what is accepted, kept, found and deleted."""

import hashlib
import uuid
from dataclasses import dataclass
from datetime import timedelta
from typing import BinaryIO

from sqlalchemy.orm import Session

from foliotext.core import job_queue as jobs
from foliotext.core.config import get_settings
from foliotext.core.database import new_id, now, transaction
from foliotext.core.exceptions import Invalid, NotFound, TooLarge, TooMany
from foliotext.core.storage import get_storage
from foliotext.core.work_folder import work_folder
from foliotext.modules.accounts.models import User
from foliotext.modules.documents import repository
from foliotext.modules.documents.file_types import FIRST_BYTES, media_type_of
from foliotext.modules.documents.link_import import check_link, fetch
from foliotext.modules.documents.models import Document
from foliotext.modules.recognition import planner
from foliotext.modules.recognition.schemas import NewRun


@dataclass
class Upload:
    file_name: str
    content: BinaryIO


def clean_name(name: str) -> str:
    """Keep the person's own name for the file, without paths or control characters."""
    # Browsers send a quotation mark as %22 and line breaks as %0D and %0A.
    for sent, meant in (("%22", '"'), ("%0D", " "), ("%0A", " ")):
        name = name.replace(sent, meant)
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(letter for letter in name if letter.isprintable()).strip()
    if len(name) > 200:
        stem, dot, ending = name.rpartition(".")
        name = f"{stem[:180]}{dot}{ending[:15]}" if dot else name[:200]
    return name or "document"


def _measure(content: BinaryIO) -> tuple[int, bytes, str]:
    """Size, fingerprint and type, read once from the spooled upload."""
    most = get_settings().max_file_bytes
    digest, size = hashlib.sha256(), 0
    content.seek(0)
    start = content.read(FIRST_BYTES)
    content.seek(0)
    while part := content.read(1024 * 1024):
        size += len(part)
        if size > most:
            raise TooLarge("file_too_large", f"Files can be up to {get_settings().max_file_mb} MB.")
        digest.update(part)
    content.seek(0)
    return size, digest.digest(), media_type_of(start)


def _check_space(session: Session, user: User, adding: int) -> None:
    limit = get_settings().storage_mb_per_account
    if limit and repository.bytes_stored(session, user.id) + adding > limit * 1024 * 1024:
        raise TooMany(
            "storage_full", f"Your {limit} MB of storage is full. Delete some documents first."
        )


def _delete_after(user: User):  # type: ignore[no-untyped-def]
    return now() + timedelta(days=user.auto_delete_days) if user.auto_delete_days else None


def upload(
    user: User,
    uploads: list[Upload],
    new_run: NewRun,
    *,
    allowed: frozenset[uuid.UUID] | None,
    idempotency_key: str | None,
) -> list[Document]:
    settings = get_settings()
    if not uploads:
        raise Invalid("no_files", "Choose at least one file.")
    if len(uploads) > settings.max_files_per_upload:
        raise TooMany(
            "too_many_files", f"Upload up to {settings.max_files_per_upload} files at a time."
        )
    if idempotency_key:
        with transaction() as session:
            if earlier := repository.by_idempotency_key(session, user.id, idempotency_key[:100]):
                return earlier

    measured = []
    for item in uploads:
        try:
            measured.append((item, *_measure(item.content)))
        except (Invalid, TooLarge) as problem:
            problem.message = f"{clean_name(item.file_name)}: {problem.message}"
            raise
    batch, documents, stored = new_id(), [], []
    storage = get_storage()
    try:
        with transaction() as session:
            _check_space(session, user, sum(size for _, size, _, _ in measured))
            for item, size, digest, media_type in measured:
                document = Document(
                    id=new_id(),
                    user_id=user.id,
                    batch_id=batch,
                    file_name=clean_name(item.file_name),
                    content_hash=digest,
                    media_type=media_type,
                    size_bytes=size,
                    status="waiting",
                    delete_after=_delete_after(user),
                    idempotency_key=idempotency_key[:100] if idempotency_key else None,
                )
                session.add(document)
                session.flush()
                stored.append(document.folder)
                storage.put_stream(f"{document.folder}/original", item.content)
                planner.start_run(session, user, document, new_run, allowed=allowed)
                jobs.enqueue(
                    session, "inspect_document", {"document_id": str(document.id)}, user_id=user.id
                )
                documents.append(document)
    except BaseException:
        for folder in stored:
            storage.delete_prefix(folder)
        raise
    return documents


def import_link(
    user: User, link: str, new_run: NewRun, *, allowed: frozenset[uuid.UUID] | None
) -> Document:
    link = check_link(link)
    with transaction() as session:
        _check_space(session, user, 1)
        document = Document(
            id=new_id(),
            user_id=user.id,
            batch_id=new_id(),
            file_name="document",
            source_link=link,
            status="fetching",
            delete_after=_delete_after(user),
        )
        session.add(document)
        session.flush()
        planner.start_run(session, user, document, new_run, allowed=allowed)
        jobs.enqueue(session, "fetch_link", {"document_id": str(document.id)}, user_id=user.id)
        return document


def fetch_link(payload: dict[str, str]) -> None:
    """Worker job: fetch the file behind a link, then hand it to the inspector."""
    with transaction() as session:
        document = session.get(Document, uuid.UUID(payload["document_id"]))
    if document is None or document.status != "fetching" or not document.source_link:
        return
    settings = get_settings()
    with work_folder() as folder:
        target = folder / "file"
        try:
            fetched = fetch(document.source_link, target, settings.max_file_bytes)
            with target.open("rb") as content:
                size, digest, media_type = _measure(content)
        except (Invalid, TooLarge) as problem:
            fail(document.id, problem.code, problem.message)
            return
        get_storage().put(f"{document.folder}/original", target)
    with transaction() as session:
        row = session.get(Document, document.id, with_for_update=True)
        if row is None:
            get_storage().delete_prefix(document.folder)
            return
        row.file_name, row.size_bytes = clean_name(fetched.file_name), size
        row.content_hash, row.media_type, row.status = digest, media_type, "waiting"
        jobs.enqueue(session, "inspect_document", {"document_id": str(row.id)}, user_id=row.user_id)


def fail(document_id: uuid.UUID, code: str, message: str) -> None:
    with transaction() as session:
        document = session.get(Document, document_id, with_for_update=True)
        if document is not None:
            document.status = "failed"
            document.problem_code, document.problem_message = code, message[:300]
            planner.fail_open_runs(session, document_id, code, message)


def get(user_id: uuid.UUID, document_id: uuid.UUID) -> Document:
    with transaction() as session:
        document = repository.get(session, user_id, document_id)
    if document is None:
        raise NotFound("document")
    return document


def delete(user_id: uuid.UUID, document_id: uuid.UUID) -> None:
    with transaction() as session:
        document = repository.get(session, user_id, document_id, lock=True)
        if document is None:
            raise NotFound("document")
        _delete(session, document)


def _delete(session: Session, document: Document) -> None:
    jobs.enqueue(session, "delete_files", {"prefix": document.folder})
    session.delete(document)


def delete_due() -> None:
    with transaction() as session:
        for document in repository.due_for_deletion(session):
            _delete(session, document)
