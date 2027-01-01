"""Every engine Foliotext knows, and the proof that each one has really worked."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from foliotext.modules.engines.catalogue.rapidocr import RAPIDOCR
from foliotext.modules.engines.catalogue.tesseract import TESSERACT
from foliotext.modules.engines.contract import EngineDescriptor

EVIDENCE_FOLDER = Path(__file__).parent / "evidence"
ENGINES: dict[str, EngineDescriptor] = {engine.id: engine for engine in (RAPIDOCR, TESSERACT)}


class Evidence(BaseModel):
    """One real, successful run. An engine without one is never offered."""

    engine_id: str
    engine_version: str
    ran_on: str
    sample: str
    sample_source: str
    seconds: float
    request: dict[str, Any]
    response: dict[str, Any]
    text_start: str


@lru_cache
def evidence_for(engine_id: str) -> Evidence | None:
    path = EVIDENCE_FOLDER / f"{engine_id}.json"
    if engine_id not in ENGINES or not path.exists():
        return None
    return Evidence.model_validate(json.loads(path.read_text(encoding="utf-8")))


def offered() -> list[EngineDescriptor]:
    return [engine for engine in ENGINES.values() if evidence_for(engine.id)]
