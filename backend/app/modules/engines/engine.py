"""The engine. One way in, whatever does the reading.

    with open_engine("rapidocr", folder) as engine:
        reading = engine.read(image, languages=["en"], dpi=200)

What to run and how to understand its answer come from backend/config/engines.
"""

import os
import re
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from app.core.config import get_settings
from app.core.sandbox import (
    Sandbox,
    SandboxFailed,
    SandboxRefused,
    has_strong_isolation,
    python_sandbox,
)
from app.modules.engines.answers import AnswerReader, pick
from app.modules.engines.contract import EngineFailure, PageReading
from app.modules.engines.languages import tesseract_names
from app.modules.engines.settings import EngineSettings, LibraryRun, ProgramRun, all_engines
from app.modules.engines.web import WebEngine

LIBRARY_HOST = Path(__file__).parents[2] / "sandbox" / "library_host.py"


def library_folder(engine_id: str) -> Path:
    return get_settings().engines_folder / engine_id


def library_python(engine_id: str) -> Path:
    parts = ("Scripts", "python.exe") if sys.platform == "win32" else ("bin", "python")
    return library_folder(engine_id).joinpath(*parts)


def find_program(run: ProgramRun) -> str | None:
    """From the operator's setting, the system path, or the usual places."""
    chosen = get_settings().tesseract_command or shutil.which(run.command)
    for place in run.usual_places:
        path = Path(place.format(**{"PROGRAMFILES": "C:/Program Files", **os.environ}))
        if not chosen and path.exists():
            chosen = str(path)
    return chosen


PASSING_PROBLEM = re.compile(
    r"timed? ?out|too busy|overload|exhaust|try again|unavailable", re.IGNORECASE
)


class PageReader(Protocol):
    """Anything that answers a page over a network: a provider, or a paired computer."""

    def read(self, image: bytes, media_type: str, model: str | None, languages: list[str]) -> Any:
        """The service's own answer, before its parts are picked out."""


class Engine:
    """An engine that is loaded and ready, for as long as one document needs it."""

    def __init__(self, settings: EngineSettings, version: str | None) -> None:
        self.settings = settings
        self.version = version
        self.model: str | None = None
        self.sandbox: Sandbox | None = None
        self.web: PageReader | None = None
        self.languages: list[str] = []
        self.finds_direction = False

    def read(
        self, image: Path, languages: list[str], dpi: int, media_type: str = "image/png"
    ) -> PageReading:
        with Image.open(image) as opened:
            width, height = opened.size
        if self.web:
            answer = self.web.read(image.read_bytes(), media_type, self.model, languages)
        else:
            answer = self._read_here(image, languages, dpi)
        if "problem" in self.settings.answer:
            self._check_for_problem(pick(answer, self.settings.answer["problem"]))
        reading = AnswerReader(self.settings.answer, width, height).read(answer)
        reading.flags += self._warnings(answer, reading)
        return reading

    def _check_for_problem(self, problem: Any) -> None:
        """Some services report a failure inside an answer that otherwise looks successful."""
        if not problem:
            return
        if PASSING_PROBLEM.search(str(problem)):
            raise EngineFailure(
                "provider_slow",
                f"{self.settings.name} was too busy to finish this page.",
                temporary=True,
            )
        raise EngineFailure("provider_refused", f"{self.settings.name} could not read this page.")

    def _read_here(self, image: Path, languages: list[str], dpi: int) -> Any:
        assert self.sandbox  # noqa: S101
        if self.settings.run.program:
            languages = tesseract_names(languages, self.languages)
        try:
            return self.sandbox.call("read", image=str(image), languages=languages, dpi=dpi)
        except SandboxRefused as refused:
            raise EngineFailure(refused.code, refused.message) from None
        except SandboxFailed as failed:
            raise EngineFailure("engine_stopped", f"The engine {failed} on this page.") from None

    def _warnings(self, answer: Any, reading: PageReading) -> list[str]:
        flags = []
        rules = self.settings.answer
        if "stopped" in rules:
            reason = pick(answer, rules["stopped"])
            if reason and reason not in rules["finished_when"]:
                flags.append("cut_off")
        if self.settings.family == "vision_model":
            flags.append("read_by_ai")
        return flags

    def direction(self, image: Path) -> dict[str, Any] | None:
        """Which way up a page is and its script. Only Tesseract can say."""
        if not (self.sandbox and self.finds_direction):
            return None
        try:
            found: dict[str, Any] | None = self.sandbox.call("direction", image=str(image))
        except (SandboxFailed, SandboxRefused):
            return None
        return found


@contextmanager
def open_engine(
    engine_id: str,
    folder: Path,
    *,
    languages: list[str] | None = None,
    secret: dict[str, str] | None = None,
    model: str | None = None,
    allow_private: bool = False,
) -> Iterator[Engine]:
    settings = all_engines()[engine_id]
    if settings.run.web:
        with WebEngine(settings, secret or {}, allow_private=allow_private) as web:
            engine = Engine(settings, model)
            engine.web, engine.model = web, model
            yield engine
        return
    run = settings.run.library or settings.run.program
    assert run  # noqa: S101
    if isinstance(run, LibraryRun):
        sandbox, start = _library(settings, run, folder, languages or [])
    else:
        sandbox, start = _program(run, folder), {}
    with sandbox:
        try:
            facts = sandbox.call("start", seconds=600, **start)
        except (SandboxFailed, SandboxRefused):
            raise EngineFailure("engine_stopped", "The engine could not start.") from None
        engine = Engine(settings, str(facts["version"]))
        engine.sandbox = sandbox
        engine.languages = facts.get("languages", [])
        engine.finds_direction = bool(facts.get("finds_direction"))
        yield engine


def _library(
    settings: EngineSettings, run: LibraryRun, folder: Path, languages: list[str]
) -> tuple[Sandbox, dict[str, Any]]:
    if settings.needs.runs_code_from_models and not has_strong_isolation():
        raise EngineFailure(
            "needs_isolation", f"{settings.name} runs only on a Linux server with full isolation."
        )
    python = library_python(settings.id)
    if not python.exists():
        raise EngineFailure("engine_missing", "This engine is not installed.")
    models = library_folder(settings.id) / "models"
    models.mkdir(parents=True, exist_ok=True)
    homes = (
        "HF_HOME",
        "XDG_CACHE_HOME",
        "ONNXTR_CACHE_DIR",
        "PADDLE_PDX_CACHE_HOME",
        "EASYOCR_MODULE_PATH",
    )
    sandbox = Sandbox(
        [str(python), "-I", str(LIBRARY_HOST)],
        folder=folder,
        readable=[library_folder(settings.id)],
        memory_mb=settings.needs.memory_mb,
        environment={name: str(models) for name in homes},
    )
    return sandbox, {
        "create": run.create,
        "read": run.read,
        "version_of": run.version_of,
        "languages": languages,
    }


def _program(run: ProgramRun, folder: Path) -> Sandbox:
    program = find_program(run)
    if program is None:
        raise EngineFailure("engine_missing", f"The {run.command} program is not installed.")
    environment = {"TESSERACT_PROGRAM": program}
    if prefix := os.environ.get("TESSDATA_PREFIX"):
        environment["TESSDATA_PREFIX"] = prefix
    return python_sandbox(run.command, folder=folder, environment=environment)
