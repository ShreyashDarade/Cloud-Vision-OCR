"""Turns a finished reading into files people can use elsewhere."""

import html
import json
from dataclasses import dataclass
from typing import Any

from foliotext.modules.documents.models import Document
from foliotext.modules.engines.contract import Box, Line, Table
from foliotext.modules.recognition.models import PageResult, Run


@dataclass
class PageExport:
    result: PageResult
    lines: list[Line]
    tables: list[Table]
    markdown: str | None
    width_pt: float
    height_pt: float
    kind: str


def plain_text(pages: list[PageExport]) -> str:
    return "\n\f".join(page.result.text for page in pages) + "\n"


def markdown(document: Document, pages: list[PageExport]) -> str:
    parts = []
    for page in pages:
        body = page.markdown or _as_markdown(page.result.text)
        parts.append(f"<!-- page {page.result.number} -->\n\n{body}")
    return "\n\n".join(parts) + "\n"


def _as_markdown(text: str) -> str:
    """Plain text that stays plain: nothing in it may turn into formatting or a link."""
    escaped = "".join(f"\\{letter}" if letter in "\\`*_[]<>#|~" else letter for letter in text)
    return escaped.replace("\n", "  \n")


def as_json(document: Document, run: Run, pages: list[PageExport]) -> str:
    content: dict[str, Any] = {
        "document": {
            "id": str(document.id),
            "file_name": document.file_name,
            "pages": document.page_count,
        },
        "engine": {"id": run.engine_id, "version": run.engine_version},
        "positions": "0 to 1 from the top left of the page",
        "pages": [
            {
                "number": page.result.number,
                "kind": page.kind,
                "source": page.result.source,
                "text": page.result.text,
                "confidence": page.result.confidence,
                "flags": page.result.flags,
                "dpi": page.result.dpi,
                "problem": page.result.problem_message,
                "lines": [line.model_dump(mode="json") for line in page.lines],
                "tables": [table.model_dump(mode="json") for table in page.tables],
            }
            for page in pages
        ],
    }
    return json.dumps(content, ensure_ascii=False, indent=2)


def hocr(document: Document, run: Run, pages: list[PageExport]) -> str:
    """The open format for text with positions. Sizes are in pixels at 300 DPI."""
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN" '
        '"http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">',
        '<html xmlns="http://www.w3.org/1999/xhtml"><head>',
        f"<title>{html.escape(document.file_name)}</title>",
        '<meta http-equiv="Content-Type" content="text/html;charset=utf-8"/>',
        f'<meta name="ocr-system" content="Foliotext {html.escape(run.engine_id, quote=True)}"/>',
        '<meta name="ocr-capabilities" content="ocr_page ocr_line ocrx_word"/>',
        "</head><body>",
    ]
    for page in pages:
        number = page.result.number
        width, height = round(page.width_pt / 72 * 300), round(page.height_pt / 72 * 300)

        def place(box: Box | None, width: int = width, height: int = height) -> str:
            if box is None:
                return f"bbox 0 0 {width} {height}"
            edges = (box.x0 * width, box.y0 * height, box.x1 * width, box.y1 * height)
            return "bbox " + " ".join(str(max(round(edge), 0)) for edge in edges)

        out.append(
            f'<div class="ocr_page" id="page_{number}" title="{place(None)}; ppageno {number - 1}">'
        )
        for line_number, line in enumerate(page.lines, 1):
            out.append(
                f'<span class="ocr_line" id="line_{number}_{line_number}" title="{place(line.box)}">'  # noqa: E501
            )
            for word_number, word in enumerate(line.words, 1):
                score = (
                    f"; x_wconf {round(word.confidence * 100)}"
                    if word.confidence is not None
                    else ""
                )
                out.append(
                    f'<span class="ocrx_word" id="word_{number}_{line_number}_{word_number}" '
                    f'title="{place(word.box)}{score}">{html.escape(word.text)}</span>'
                )
            if not line.words:
                out.append(html.escape(line.text))
            out.append("</span><br/>")
        out.append("</div>")
    return "\n".join([*out, "</body></html>"])
