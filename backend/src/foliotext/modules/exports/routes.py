import json
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Query
from fastapi.responses import Response

from foliotext.api.dependencies import Confirmed
from foliotext.core.database import transaction
from foliotext.core.exceptions import Conflict
from foliotext.core.storage import get_storage
from foliotext.modules.documents import repository as documents
from foliotext.modules.documents.models import Document
from foliotext.modules.documents.routes import attachment
from foliotext.modules.engines.contract import Box, Line, Table
from foliotext.modules.exports import formats
from foliotext.modules.exports.searchable_pdf import SearchablePdf
from foliotext.modules.recognition import repository as runs
from foliotext.modules.recognition.models import Run
from foliotext.modules.recognition.routes import find_run

router = APIRouter(tags=["Exports"])
TYPES = {
    "txt": "text/plain; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
    "json": "application/json",
    "hocr": "application/xhtml+xml; charset=utf-8",
    "pdf": "application/pdf",
}
ENDINGS = {"hocr": "hocr.html"}


@router.get("/runs/{run_id}/export", response_class=Response)
def export(
    run_id: uuid.UUID,
    who: Confirmed,
    format: Annotated[Literal["txt", "md", "json", "hocr", "pdf"], Query()] = "txt",
) -> Response:
    with transaction() as session:
        run = find_run(session, who.user.id, run_id)
        if run.status not in ("ready", "partly_ready"):
            raise Conflict("not_ready", "This reading has not finished.")
        document = documents.get(session, who.user.id, run.document_id)
        assert document  # noqa: S101
        results = runs.results(session, run.id)
        kinds = {page.number: page for page in documents.pages(session, document.id)}
    pages = []
    for result in results:
        layout = {"lines": [], "tables": [], "markdown": None}
        if result.source != "problem":
            with get_storage().open(run.layout_key(result.number)) as file:
                layout = json.loads(file.read())
        page = kinds[result.number]
        pages.append(
            formats.PageExport(
                result=result,
                lines=[Line.model_validate(line) for line in layout["lines"] or []],
                tables=[Table.model_validate(table) for table in layout["tables"] or []],
                markdown=layout["markdown"],
                width_pt=page.width_pt,
                height_pt=page.height_pt,
                kind=page.kind,
            )
        )
    content: str | bytes
    if format == "txt":
        content = formats.plain_text(pages)
    elif format == "md":
        content = formats.markdown(document, pages)
    elif format == "json":
        content = formats.as_json(document, run, pages)
    elif format == "hocr":
        content = formats.hocr(document, run, pages)
    else:
        content = _pdf(document, run, pages)
    stem = document.file_name.rsplit(".", 1)[0] or "document"
    return Response(
        content,
        media_type=TYPES[format],
        headers=attachment(f"{stem}.{ENDINGS.get(format, format)}"),
    )


def _pdf(document: Document, run: Run, pages: list[formats.PageExport]) -> bytes:
    pdf = SearchablePdf(document.file_name)
    storage = get_storage()
    for page in pages:
        number = page.result.number
        corrected = run.layout_key(number).replace(".json", ".jpg")
        try:
            with storage.open(corrected) as file:
                picture = file.read()
        except FileNotFoundError:
            with storage.open(f"{document.folder}/pages/{number}.jpg") as file:
                picture = file.read()
        width, height = _page_size(picture, page)
        pdf.add_page(picture, width, height, _placed(page))
    return pdf.finish()


def _page_size(picture: bytes, page: formats.PageExport) -> tuple[float, float]:
    """A turned or flattened page has a new shape. Keep its longer side the same length."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(picture)) as image:
        wide, high = image.size
    longest = max(page.width_pt, page.height_pt)
    return wide / max(wide, high) * longest, high / max(wide, high) * longest


def _placed(page: formats.PageExport) -> list[tuple[str, Box]]:
    """Every word where the engine found it, whole lines where it gave no words."""
    placed: list[tuple[str, Box]] = []
    for line in page.lines:
        words = [(word.text, word.box) for word in line.words if word.box]
        if words:
            placed += words
        elif line.box:
            placed.append((line.text, line.box))
    if not placed and page.result.text.strip():
        rows = [row for row in page.result.text.splitlines() if row.strip()]
        step = 0.9 / len(rows)
        placed = [
            (row, Box(x0=0.05, y0=0.05 + index * step, x1=0.95, y1=0.05 + (index + 0.8) * step))
            for index, row in enumerate(rows)
        ]
    return placed
