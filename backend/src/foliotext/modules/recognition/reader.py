"""Worker jobs: inspect a document, then read it page by page.

Every page is saved on its own, so a stopped worker continues where it left off.
"""

import json
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy.exc import IntegrityError

from foliotext.core import job_queue as jobs
from foliotext.core.config import get_settings
from foliotext.core.database import now, transaction
from foliotext.core.logging import get_logger
from foliotext.core.sandbox import Sandbox, SandboxFailed, SandboxRefused, python_sandbox
from foliotext.core.storage import get_storage
from foliotext.core.work_folder import work_folder
from foliotext.modules.documents import repository as documents
from foliotext.modules.documents.models import Document, Page
from foliotext.modules.documents.service import fail
from foliotext.modules.engines import service as engines
from foliotext.modules.engines.contract import Box, EngineFailure, Line, PageReading
from foliotext.modules.engines.registry import ENGINES
from foliotext.modules.engines.runtime import SCRIPT_LANGUAGES, RunningEngine, running
from foliotext.modules.inspection.classify import classify
from foliotext.modules.inspection.contract import PageInspection, PageSigns
from foliotext.modules.inspection.resolution import plan_render
from foliotext.modules.recognition import planner, repository
from foliotext.modules.recognition.models import PageResult, Run, UsageEntry
from foliotext.modules.recognition.quality import find_flags, remove_invisible
from foliotext.modules.recognition.schemas import RunOptions

log = get_logger("reader")
PREVIEW_SIDE = 1800
# On real pages, right answers scored 5.6 and up, wrong ones 1.5 and down.
SURE_OF_DIRECTION = 3.0
# Right scripts scored 6.9 and up. A receipt in German scored 2.2 for Cyrillic.
SURE_OF_SCRIPT = 5.0
NEEDS_NO_ENGINE = {"blank", "digital"}


@contextmanager
def _opened(document: Document, folder: Path) -> Iterator[tuple[Sandbox, int]]:
    get_storage().fetch(f"{document.folder}/original", folder / "original")
    with python_sandbox("pages", folder=folder) as sandbox:
        count = sandbox.call(
            "open",
            path=str(folder / "original"),
            media_type=document.media_type,
            most_pixels=get_settings().max_page_megapixels * 1_000_000,
        )["pages"]
        yield sandbox, count


# Inspecting


def inspect_document(payload: dict[str, str]) -> None:
    document_id = uuid.UUID(payload["document_id"])
    with transaction() as session:
        document = session.get(Document, document_id, with_for_update=True)
        if document is None or document.status not in ("waiting", "inspecting"):
            return
        document.status = "inspecting"
        finished = {page.number for page in documents.pages(session, document_id)}
    storage, most = get_storage(), get_settings().max_pages_per_file
    with work_folder() as folder:
        try:
            with _opened(document, folder) as (sandbox, count):
                if count > most:
                    fail(
                        document_id,
                        "too_many_pages",
                        f"This file has {count} pages. The most is {most}.",
                    )
                    return
                with transaction() as session:
                    session.get_one(Document, document_id).page_count = count
                for index in range(count):
                    if index + 1 not in finished:
                        _inspect_page(document, sandbox, folder, index, storage)
        except SandboxRefused as refused:
            fail(document_id, refused.code, refused.message)
            return
        except SandboxFailed as failed:
            fail(document_id, "cannot_inspect", f"Opening this file {failed}.")
            return
    with transaction() as session:
        row = session.get(Document, document_id, with_for_update=True)
        if row is None:
            storage.delete_prefix(document.folder)
            return
        row.status = "ready"
        for run in repository.open_runs(session, document_id):
            jobs.enqueue(session, "read_document", {"run_id": str(run.id)}, user_id=row.user_id)


def _inspect_page(
    document: Document, sandbox: Sandbox, folder: Path, index: int, storage: Any
) -> None:
    preview = folder / "preview.jpg"
    signs = sandbox.call("inspect", index=index, preview=str(preview), preview_side=PREVIEW_SIDE)
    page = classify(PageSigns.model_validate(signs))
    number = index + 1
    storage.put(f"{document.folder}/pages/{number}.jpg", preview)
    storage.put_bytes(f"{document.folder}/pages/{number}.json", page.model_dump_json().encode())
    with transaction() as session:
        session.add(
            Page(
                user_id=document.user_id,
                document_id=document.id,
                number=number,
                kind=page.kind,
                reason=page.reason,
                source_dpi=page.signs.source_dpi,
                width_pt=page.signs.width_pt,
                height_pt=page.signs.height_pt,
                hidden_text=bool(_hidden_text(page)),
            )
        )


def _hidden_text(page: PageInspection) -> str:
    """Text in the file that a person looking at the page cannot see."""
    hidden = [line.text for line in page.signs.hidden_lines]
    if page.kind != "scanned_ocr" and page.signs.earlier_ocr:
        hidden.append(page.signs.earlier_ocr)
    # A stray symbol from a decorative font is not a message.
    return "\n".join(text for text in hidden if sum(map(str.isalnum, text)) >= 3)


# Reading


def read_document(payload: dict[str, str]) -> None:
    run_id = uuid.UUID(payload["run_id"])
    with transaction() as session:
        run = session.get(Run, run_id, with_for_update=True)
        if run is None or run.status not in ("waiting", "reading"):
            return
        document = session.get_one(Document, run.document_id)
        pages = documents.pages(session, document.id)
        finished = {result.number for result in repository.results(session, run.id)}
        ready = engines.ready_ids(session, run.user_id)
        run.status = "reading"
    reading = _Reading(run, document, pages, finished, ready)
    try:
        reading.go()
    except EngineFailure as failure:
        _finish(run_id, problem=(failure.code, failure.message))
    except SandboxRefused as refused:
        _finish(run_id, problem=(refused.code, refused.message))
    except SandboxFailed as failed:
        _finish(run_id, problem=("cannot_open", f"Opening this file {failed}."))
    else:
        _finish(run_id)


def _finish(run_id: uuid.UUID, problem: tuple[str, str] | None = None) -> None:
    with transaction() as session:
        run = session.get(Run, run_id, with_for_update=True)
        if run is None or run.status == "cancelled":
            return
        results = repository.results(session, run_id)
        good = sum(1 for result in results if result.source != "problem")
        if problem:
            run.problem_code, run.problem_message = problem[0], problem[1][:300]
        if good and (problem or good < len(results)):
            run.status = "partly_ready"
        else:
            run.status = "ready" if good else "failed"
            if not good and not problem and results:
                run.problem_code, run.problem_message = (
                    results[0].problem_code,
                    results[0].problem_message,
                )
        run.finished_at = now()
        log.info("run_finished", run=str(run_id), status=run.status, pages=len(results))


def give_up_reading(payload: dict[str, str]) -> None:
    _finish(uuid.UUID(payload["run_id"]), ("gave_up", "Reading kept failing, so it was stopped."))


def give_up_inspecting(payload: dict[str, str]) -> None:
    fail(uuid.UUID(payload["document_id"]), "gave_up", "Opening this file kept failing.")


class _Reading:
    def __init__(
        self, run: Run, document: Document, pages: list[Page], finished: set[int], ready: list[str]
    ) -> None:
        self.run, self.document, self.pages = run, document, pages
        self.finished, self.ready = finished, ready
        self.options = RunOptions.model_validate(run.options)
        self.storage = get_storage()
        self.languages = self.options.languages
        self.directions: dict[int, dict[str, Any] | None] = {}

    def go(self) -> None:
        waiting = [page for page in self.pages if page.number not in self.finished]
        need_engine = [page for page in waiting if self._needs_engine(page)]
        with work_folder() as folder:
            if not need_engine:
                if self.run.engine_id == planner.AUTOMATIC:
                    self._set_engine("file_text", None)
                for page in waiting:
                    self._read_without_engine(page)
                return
            self._check_limit(len(need_engine))
            with _opened(self.document, folder) as (sandbox, _):
                engine_id = self.run.engine_id
                if engine_id == planner.AUTOMATIC:
                    script = self._look_at_script(sandbox, folder, need_engine)
                    kinds = {page.kind for page in need_engine}
                    engine_id = planner.choose_engine(self.ready, self.languages, script, kinds)
                    if not self.languages and script in SCRIPT_LANGUAGES:
                        self.languages = SCRIPT_LANGUAGES[script]
                elif engine_id not in self.ready:
                    raise EngineFailure(
                        "engine_not_ready",
                        f"{ENGINES[engine_id].name} is not ready. Check the Engines page.",
                    )
                with running(engine_id, folder) as engine:
                    self._set_engine(engine_id, engine.version)
                    if self._reuse():
                        return
                    for page in waiting:
                        if self._cancelled():
                            return
                        if self._needs_engine(page):
                            self._read_with_engine(page, sandbox, engine, folder)
                        else:
                            self._read_without_engine(page)

    def _needs_engine(self, page: Page) -> bool:
        if page.kind == "digital" and self.options.use_file_text == "never":
            return True
        return page.kind not in NEEDS_NO_ENGINE

    def _check_limit(self, needed: int) -> None:
        with transaction() as session:
            left = planner.pages_left(session, self.run.user_id)
        if left is not None and needed > left:
            raise EngineFailure(
                "page_limit",
                f"This document needs {needed} pages and you have {left} left this month.",
            )

    def _set_engine(self, engine_id: str, version: str | None) -> None:
        with transaction() as session:
            row = session.get_one(Run, self.run.id, with_for_update=True)
            row.engine_id, row.engine_version = engine_id, version
        self.run.engine_id, self.run.engine_version = engine_id, version

    def _cancelled(self) -> bool:
        with transaction() as session:
            row = session.get(Run, self.run.id)
            return row is None or row.status == "cancelled"

    def _inspection(self, page: Page) -> PageInspection:
        with self.storage.open(f"{self.document.folder}/pages/{page.number}.json") as file:
            return PageInspection.model_validate_json(file.read())

    def _look_at_script(self, sandbox: Sandbox, folder: Path, pages: list[Page]) -> str:
        """Tesseract can name the script and direction, when this person enabled it."""
        if "tesseract" not in self.ready:
            return ""
        scripts = []
        with running("tesseract", folder) as engine:
            if not engine.finds_direction:
                return ""
            for page in pages[:3]:
                found = self._direction(page, sandbox, engine, folder)
                if found and found["script_sure"] >= SURE_OF_SCRIPT:
                    scripts.append(found["script"])
        return max(set(scripts), key=scripts.count) if scripts else ""

    def _direction(
        self, page: Page, sandbox: Sandbox, engine: RunningEngine, folder: Path
    ) -> dict[str, Any] | None:
        if page.number not in self.directions:
            target = folder / "direction.png"
            sandbox.call(
                "prepare",
                index=page.number - 1,
                target=str(target),
                dpi=200,
                quarter_turns=0,
                straighten=False,
                flatten=False,
                clean=False,
                most_bytes=None,
            )
            self.directions[page.number] = engine.direction(target)
        return self.directions[page.number]

    # One page

    def _read_without_engine(self, page: Page) -> None:
        inspection, started = self._inspection(page), time.perf_counter()
        if page.kind == "blank":
            self._save(page, PageReading(text=""), source="blank", flags=[])
            return
        lines = inspection.signs.lines
        reading = PageReading(text="\n".join(line.text for line in lines), lines=lines)
        self._save(
            page, reading, source="file_text", flags=self._hidden_flag(inspection), started=started
        )

    def _read_with_engine(
        self, page: Page, sandbox: Sandbox, engine: RunningEngine, folder: Path
    ) -> None:
        started = time.perf_counter()
        try:
            inspection = self._inspection(page)
            rules = ENGINES[engine.engine_id].input
            plan = plan_render(inspection, rules, asked=self.options.dpi)
            image = folder / "page.png"
            use_regions = page.kind == "mixed" and self.options.use_file_text == "auto"
            if use_regions:
                reading, done = self._read_images(
                    inspection, page, sandbox, engine, image, plan.dpi
                )
            else:
                prepared = sandbox.call(
                    "prepare",
                    index=page.number - 1,
                    target=str(image),
                    dpi=plan.dpi,
                    quarter_turns=self._turns(page, sandbox, engine, folder),
                    straighten=self._wants("straighten", page.kind not in ("digital", "outlined")),
                    flatten=self._wants("flatten", page.kind == "photographed"),
                    clean=self._wants(
                        "clean_up", rules.clean_up and page.kind not in ("digital", "outlined")
                    ),
                    most_bytes=rules.most_bytes,
                )
                done = prepared["corrections"]
                reading = engine.read(image, self.languages, plan.dpi)
                if done:
                    self._keep_picture(page, image)
            self._save(
                page,
                reading,
                source="both" if use_regions else "engine",
                dpi=plan.dpi,
                corrections=[*done, {"name": "resolution", "reason": plan.reason}],
                flags=self._hidden_flag(inspection),
                started=started,
            )
        except EngineFailure as failure:
            if failure.code == "language_missing":
                raise
            self._save_problem(page, failure.code, failure.message, started)
            if failure.code == "engine_stopped":
                raise
        except SandboxRefused as refused:
            self._save_problem(page, refused.code, refused.message, started)

    def _wants(self, name: str, automatic: bool) -> bool:
        asked = getattr(self.options, name)
        return automatic if asked == "auto" else asked == "on"

    def _turns(self, page: Page, sandbox: Sandbox, engine: RunningEngine, folder: Path) -> int:
        if self.options.turn != "auto":
            return int(self.options.turn) // 90
        if page.kind in ("digital", "mixed"):
            return 0
        found = self.directions.get(page.number)
        if found is None and engine.finds_direction:
            found = self._direction(page, sandbox, engine, folder)
        if found is None and "tesseract" in self.ready and page.number not in self.directions:
            direction_folder = folder / "direction"
            direction_folder.mkdir(exist_ok=True)
            with running("tesseract", folder) as helper:
                if helper.finds_direction:
                    found = self._direction(page, sandbox, helper, folder)
        return int(found["quarter_turns"]) if found and found["sure"] >= SURE_OF_DIRECTION else 0

    def _read_images(
        self,
        inspection: PageInspection,
        page: Page,
        sandbox: Sandbox,
        engine: RunningEngine,
        image: Path,
        dpi: int,
    ) -> tuple[PageReading, list[dict[str, Any]]]:
        """Keep the file's own text and read only the pictures, then put both in order."""
        lines = list(inspection.signs.lines)
        scores = []
        for region in inspection.signs.image_regions:
            if region.area < 0.01:
                continue
            sandbox.call(
                "prepare",
                index=page.number - 1,
                target=str(image),
                dpi=dpi,
                quarter_turns=0,
                straighten=False,
                flatten=False,
                clean=False,
                most_bytes=None,
                region=[region.x0, region.y0, region.x1, region.y1],
            )
            found = engine.read(image, self.languages, dpi)
            # Text drawn over a picture is already in the file.
            new = [
                line
                for line in (_moved(line, region) for line in found.lines)
                if not any(
                    line.box and own.box and line.box.overlap(own.box) > 0.5 for own in lines
                )
            ]
            lines += new
            scores += [line.confidence for line in new if line.confidence is not None]
        lines.sort(key=lambda line: (round(line.box.y0, 2), line.box.x0) if line.box else (0, 0))
        confidence = sum(scores) / len(scores) if scores else None
        return PageReading(
            text="\n".join(line.text for line in lines), lines=lines, confidence=confidence
        ), []

    def _hidden_flag(self, inspection: PageInspection) -> list[str]:
        return ["hidden_text"] if _hidden_text(inspection) else []

    def _keep_picture(self, page: Page, image: Path) -> None:
        """Positions belong to the corrected picture, so that is the one to show."""
        from PIL import Image

        with Image.open(image) as opened:
            opened.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE))
            smaller = image.with_suffix(".view.jpg")
            opened.convert("RGB").save(smaller, "JPEG", quality=82)
        self.storage.put(self.run.layout_key(page.number).replace(".json", ".jpg"), smaller)

    # Saving

    def _save(
        self,
        page: Page,
        reading: PageReading,
        *,
        source: str,
        flags: list[str],
        dpi: int | None = None,
        corrections: list[dict[str, Any]] | None = None,
        started: float | None = None,
    ) -> None:
        text, removed = remove_invisible(reading.text)
        reading.text = text
        if removed:
            flags = [*flags, "invisible_characters"]
        if source != "blank":
            flags = [*flags, *reading.flags, *find_flags(text, reading.confidence)]
        layout = reading.model_dump(mode="json", include={"lines", "tables", "markdown"})
        self.storage.put_bytes(self.run.layout_key(page.number), json.dumps(layout).encode())
        self._store(
            PageResult(
                user_id=self.run.user_id,
                run_id=self.run.id,
                page_id=page.id,
                number=page.number,
                text=text.replace("\x00", ""),
                confidence=reading.confidence,
                language=reading.language,
                source=source,
                corrections=corrections or [],
                dpi=dpi,
                flags=flags,
                provider_usage=reading.usage,
                milliseconds=_since(started),
            ),
            counted=source in ("engine", "both"),
        )

    def _save_problem(self, page: Page, code: str, message: str, started: float) -> None:
        self._store(
            PageResult(
                user_id=self.run.user_id,
                run_id=self.run.id,
                page_id=page.id,
                number=page.number,
                text="",
                source="problem",
                problem_code=code,
                problem_message=message[:300],
                milliseconds=_since(started),
            ),
            counted=False,
        )

    def _store(self, result: PageResult, *, counted: bool) -> None:
        try:
            with transaction() as session:
                session.add(result)
                if counted:
                    session.add(
                        UsageEntry(
                            user_id=self.run.user_id,
                            run_id=self.run.id,
                            page_number=result.number,
                            engine_id=self.run.engine_id,
                            connection_id=self.run.connection_id,
                        )
                    )
        except IntegrityError:
            # Another worker finished this page first, or the document was deleted.
            log.info("page_already_done", run=str(self.run.id), page=result.number)

    def _reuse(self) -> bool:
        """The same file, engine and options were read before, so copy that instead."""
        if self.finished:
            return False
        with transaction() as session:
            earlier = repository.reusable_run(session, self.run, self.document)
            if earlier is None:
                return False
            results = repository.results(session, earlier.id)
        by_number = {page.number: page for page in self.pages}
        if set(by_number) != {result.number for result in results}:
            return False
        for old in results:
            for ending in (".json", ".jpg"):
                key = earlier.layout_key(old.number).replace(".json", ending)
                try:
                    with self.storage.open(key) as file:
                        self.storage.put_bytes(
                            self.run.layout_key(old.number).replace(".json", ending), file.read()
                        )
                except FileNotFoundError:
                    if ending == ".json":
                        return False
            self._store(
                PageResult(
                    user_id=self.run.user_id,
                    run_id=self.run.id,
                    page_id=by_number[old.number].id,
                    number=old.number,
                    text=old.text,
                    confidence=old.confidence,
                    language=old.language,
                    source=old.source,
                    corrections=old.corrections,
                    dpi=old.dpi,
                    flags=[*[flag for flag in old.flags if flag != "reused"], "reused"],
                    provider_usage={},
                    milliseconds=0,
                ),
                counted=False,
            )
        return True


def _moved(line: Line, region: Box) -> Line:
    """From positions inside a cut-out to positions on the page."""
    width, height = region.x1 - region.x0, region.y1 - region.y0

    def move(box: Box | None) -> Box | None:
        if box is None:
            return None
        return Box(
            x0=region.x0 + box.x0 * width,
            y0=region.y0 + box.y0 * height,
            x1=region.x0 + box.x1 * width,
            y1=region.y0 + box.y1 * height,
        )

    words = [word.model_copy(update={"box": move(word.box)}) for word in line.words]
    return line.model_copy(update={"box": move(line.box), "words": words})


def _since(started: float | None) -> int:
    return round((time.perf_counter() - started) * 1000) if started else 0
