"""Starts an engine in its own sandbox and turns its answers into a PageReading."""

import os
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from foliotext.core.config import REPOSITORY_ROOT, get_settings
from foliotext.core.sandbox import Sandbox, SandboxFailed, SandboxRefused, python_sandbox
from foliotext.modules.engines.contract import EngineFailure, Line, PageReading

RUNTIMES = REPOSITORY_ROOT / "engine-runtimes"
# Which runtime environment each engine uses. Tesseract is a program, not an environment.
ENVIRONMENTS = {"rapidocr": "onnx"}

# ISO 639 codes people type, and the names Tesseract gives its language files.
TESSERACT_NAMES = {
    "ar": "ara",
    "bn": "ben",
    "cs": "ces",
    "da": "dan",
    "de": "deu",
    "el": "ell",
    "en": "eng",
    "es": "spa",
    "fa": "fas",
    "fi": "fin",
    "fr": "fra",
    "gu": "guj",
    "he": "heb",
    "hi": "hin",
    "hu": "hun",
    "id": "ind",
    "it": "ita",
    "ja": "jpn",
    "kn": "kan",
    "ko": "kor",
    "ml": "mal",
    "mr": "mar",
    "ne": "nep",
    "nl": "nld",
    "no": "nor",
    "or": "ori",
    "pa": "pan",
    "pl": "pol",
    "pt": "por",
    "ro": "ron",
    "ru": "rus",
    "sa": "san",
    "sv": "swe",
    "ta": "tam",
    "te": "tel",
    "th": "tha",
    "tr": "tur",
    "uk": "ukr",
    "ur": "urd",
    "vi": "vie",
    "zh": "chi_sim",
    "zh-hans": "chi_sim",
    "zh-hant": "chi_tra",
}
# The script Tesseract reports, and the languages to try when the person named none.
SCRIPT_LANGUAGES = {
    "Arabic": ["ar"],
    "Bengali": ["bn"],
    "Cyrillic": ["ru"],
    "Devanagari": ["hi"],
    "Greek": ["el"],
    "Gujarati": ["gu"],
    "Gurmukhi": ["pa"],
    "Han": ["zh"],
    "Hangul": ["ko"],
    "Hebrew": ["he"],
    "Japanese": ["ja"],
    "Kannada": ["kn"],
    "Latin": ["en"],
    "Malayalam": ["ml"],
    "Oriya": ["or"],
    "Tamil": ["ta"],
    "Telugu": ["te"],
    "Thai": ["th"],
}
RAPIDOCR_SCRIPTS = {"", "Latin", "Han"}


def environment_folder(name: str) -> Path:
    return get_settings().engines_folder / name


def environment_python(name: str) -> Path:
    parts = ("Scripts", "python.exe") if sys.platform == "win32" else ("bin", "python")
    return environment_folder(name).joinpath(*parts)


def tesseract_program() -> str | None:
    usual = Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Tesseract-OCR/tesseract.exe"
    return (
        get_settings().tesseract_command
        or shutil.which("tesseract")
        or (str(usual) if usual.exists() else None)
    )


class RunningEngine:
    def __init__(self, engine_id: str, sandbox: Sandbox, facts: dict[str, Any]) -> None:
        self.engine_id = engine_id
        self.version = str(facts["version"])
        self.languages: list[str] = facts.get("languages", [])
        self.finds_direction = bool(facts.get("finds_direction"))
        self._sandbox = sandbox

    def direction(self, image: Path) -> dict[str, Any] | None:
        try:
            found: dict[str, Any] | None = self._sandbox.call("direction", image=str(image))
        except (SandboxFailed, SandboxRefused):
            return None
        return found

    def read(self, image: Path, languages: list[str], dpi: int) -> PageReading:
        names = self._tesseract_languages(languages) if self.engine_id == "tesseract" else languages
        try:
            answer = self._sandbox.call("read", image=str(image), languages=names, dpi=dpi)
        except SandboxRefused as refused:
            raise EngineFailure(refused.code, refused.message) from None
        except SandboxFailed as failed:
            raise EngineFailure("engine_stopped", f"The engine {failed} on this page.") from None
        return reading_from(answer)

    def _tesseract_languages(self, wanted: list[str]) -> list[str]:
        names = [
            TESSERACT_NAMES.get(code.lower(), code.lower().replace("-", "_")) for code in wanted
        ]
        missing = [
            code for code, name in zip(wanted, names, strict=True) if name not in self.languages
        ]
        if missing:
            raise EngineFailure(
                "language_missing",
                f"Tesseract has no language file here for {', '.join(missing)}.",
            )
        return names or ["eng"]


def reading_from(answer: dict[str, Any]) -> PageReading:
    lines = [Line.model_validate(line) for line in answer["lines"]]
    text, previous = [], None
    for line, raw in zip(lines, answer["lines"], strict=True):
        paragraph = raw.get("paragraph")
        if previous is not None and paragraph != previous:
            text.append("")
        text.append(line.text)
        previous = paragraph
    scores = [(line.confidence, len(line.text)) for line in lines if line.confidence is not None]
    letters = sum(length for _, length in scores)
    confidence = sum(score * length for score, length in scores) / letters if letters else None
    return PageReading(text="\n".join(text), lines=lines, confidence=confidence)


@contextmanager
def running(engine_id: str, folder: Path) -> Iterator[RunningEngine]:
    """The engine, loaded and ready, for as long as one document needs it."""
    if engine_id == "tesseract":
        program = tesseract_program()
        if program is None:
            raise EngineFailure("engine_missing", "The Tesseract program is not installed.")
        environment = {"TESSERACT_PROGRAM": program}
        if prefix := os.environ.get("TESSDATA_PREFIX"):
            environment["TESSDATA_PREFIX"] = prefix
        sandbox = python_sandbox("tesseract", folder=folder, environment=environment)
    else:
        name = ENVIRONMENTS[engine_id]
        python = environment_python(name)
        if not python.exists():
            raise EngineFailure("engine_missing", "This engine is not installed.")
        sandbox = Sandbox(
            [str(python), "-I", str(RUNTIMES / name / "runtime.py")],
            folder=folder,
            readable=[environment_folder(name), RUNTIMES / name],
        )
    with sandbox:
        try:
            facts = sandbox.call("start", seconds=180, engine=engine_id)
        except (SandboxFailed, SandboxRefused):
            raise EngineFailure("engine_stopped", "The engine could not start.") from None
        yield RunningEngine(engine_id, sandbox, facts)
