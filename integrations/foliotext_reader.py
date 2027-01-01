"""Read documents with a Foliotext server from Python, LangChain, LlamaIndex or Haystack.

One file on purpose: install it with pip, or copy it into your project. It needs only httpx. The
three frameworks are imported when you use them.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

FINISHED = {"ready", "partly_ready", "failed", "cancelled"}


class FoliotextError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Page:
    """One page that was read. `details` has lines, tables and positions."""

    number: int
    text: str
    confidence: float | None
    metadata: dict[str, Any]
    details: dict[str, Any] = field(repr=False, default_factory=dict)


class Foliotext:
    """
    reader = Foliotext("https://your-server", key="ft_...")
    for page in reader.read("contract.pdf"):
        print(page.number, page.text)
    """

    def __init__(
        self,
        address: str,
        key: str,
        *,
        engine: str = "automatic",
        connection_id: str | None = None,
        longest_wait: float = 1800,
        **options: Any,
    ) -> None:
        """`options` are the reading options of the API, such as languages=["en"] or dpi=300."""
        self.run = {"engine": engine, "connection_id": connection_id, "options": options}
        self.longest_wait = longest_wait
        self.client = httpx.Client(
            base_url=f"{address.rstrip('/')}/api/v1",
            headers={"Authorization": f"Bearer {key}"},
            timeout=120,
        )

    def _ask(self, method: str, path: str, **given: Any) -> Any:
        for attempt in range(5):
            answer = self.client.request(method, path, **given)
            if answer.status_code != 429 or attempt == 4:
                break
            time.sleep(min(float(answer.headers.get("Retry-After", 2)), 60))
        if answer.is_success:
            return answer.json()
        try:
            error = answer.json()["error"]
        except (ValueError, KeyError, TypeError):
            raise FoliotextError("no_answer", f"Error {answer.status_code}") from None
        raise FoliotextError(error["code"], error["message"])

    def read(self, file: str | Path) -> list[Page]:
        """Upload a file, wait, and give back its pages. Pages that failed are left out."""
        path = Path(file)
        with path.open("rb") as content:
            sent = self._ask(
                "POST",
                "/documents",
                files={"files": (path.name, content)},
                data={"run": json.dumps(self.run)},
                # A repeated request after a lost answer does not upload the file twice.
                headers={"Idempotency-Key": str(uuid.uuid4())},
            )
        if not sent["documents"]:
            problem = (sent.get("refused") or [{}])[0]
            raise FoliotextError(problem.get("code", "refused"), problem.get("message", "Refused"))
        document = self._wait(sent["documents"][0]["id"])
        result = self._ask("GET", f"/runs/{document['latest_run']['id']}/export?format=json")
        about = {"source": str(path), "document_id": document["id"]}
        return [
            Page(
                number=page["number"],
                text=page["text"],
                confidence=page["confidence"],
                metadata={
                    **about,
                    "page": page["number"],
                    "engine": result["engine"]["id"],
                    "confidence": page["confidence"],
                    "flags": ", ".join(page["flags"]),
                },
                details=page,
            )
            for page in result["pages"]
            if not page["problem"]
        ]

    def _wait(self, document_id: str) -> dict[str, Any]:
        until, pause = time.monotonic() + self.longest_wait, 0.5
        while time.monotonic() < until:
            document = self._ask("GET", f"/documents/{document_id}")
            run = document.get("latest_run") or {}
            if document["status"] == "failed":
                raise FoliotextError(document["problem_code"], document["problem_message"])
            if run.get("status") in ("failed", "cancelled"):
                raise FoliotextError(
                    run.get("problem_code") or "cancelled",
                    run.get("problem_message") or "The reading was cancelled.",
                )
            if run.get("status") in FINISHED:
                return dict(document)
            time.sleep(pause)
            pause = min(pause * 1.5, 5)
        raise FoliotextError("too_slow", "The document was not ready in time.")


def langchain_loader(reader: Foliotext, *files: str | Path) -> Any:
    """A LangChain loader: langchain_loader(reader, "contract.pdf").load()"""
    from langchain_core.document_loaders import BaseLoader
    from langchain_core.documents import Document

    class FoliotextLoader(BaseLoader):
        def lazy_load(self) -> Iterator[Document]:
            for file in files:
                for page in reader.read(file):
                    yield Document(page_content=page.text, metadata=page.metadata)

    return FoliotextLoader()


def llamaindex_reader(reader: Foliotext) -> Any:
    """A LlamaIndex reader, alone or as SimpleDirectoryReader(file_extractor={".pdf": ...})."""
    from llama_index.core.readers.base import BaseReader
    from llama_index.core.schema import Document

    class FoliotextReader(BaseReader):
        def load_data(self, file: str | Path, extra_info: dict[str, Any] | None = None) -> Any:
            return [
                Document(text=page.text, metadata={**(extra_info or {}), **page.metadata})
                for page in reader.read(file)
            ]

    return FoliotextReader()


def haystack_converter(reader: Foliotext) -> Any:
    """A Haystack component with the input `sources` and the output `documents`."""
    from haystack import Document, component

    @component
    class FoliotextConverter:
        @component.output_types(documents=list[Document])
        def run(self, sources: list[str | Path]) -> dict[str, list[Document]]:
            return {
                "documents": [
                    Document(content=page.text, meta=page.metadata)
                    for source in sources
                    for page in reader.read(source)
                ]
            }

    return FoliotextConverter()
