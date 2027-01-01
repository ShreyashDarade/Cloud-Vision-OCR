import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from foliotext.modules.recognition.schemas import NewRun, RunView


class FromLink(BaseModel):
    link: str = Field(min_length=9, max_length=2000)
    run: NewRun = Field(default_factory=NewRun)


class PageView(BaseModel, from_attributes=True):
    number: int
    kind: str
    reason: str
    source_dpi: float | None
    width_pt: float
    height_pt: float
    hidden_text: bool


class DocumentView(BaseModel, from_attributes=True):
    id: uuid.UUID
    batch_id: uuid.UUID
    file_name: str
    media_type: str | None
    size_bytes: int | None
    page_count: int | None
    status: str
    problem_code: str | None
    problem_message: str | None
    created_at: datetime
    delete_after: datetime | None
    latest_run: RunView | None = None


class DocumentDetail(DocumentView):
    pages: list[PageView]
    runs: list[RunView]


class DocumentList(BaseModel):
    documents: list[DocumentView]
    next: uuid.UUID | None


class SearchHit(BaseModel):
    document_id: uuid.UUID
    file_name: str
    run_id: uuid.UUID
    page: int
    excerpt: str
