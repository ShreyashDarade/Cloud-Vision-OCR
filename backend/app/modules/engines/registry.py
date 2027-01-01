"""Which engines may be offered: only those with the record of a real run."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.core.config import get_settings
from app.modules.engines.settings import EngineSettings, all_engines

EVIDENCE_FOLDER = Path(__file__).parent / "evidence"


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
    if engine_id not in all_engines() or not path.exists():
        return None
    return Evidence.model_validate(json.loads(path.read_text(encoding="utf-8")))


def allowed_here(engine: EngineSettings) -> bool:
    """A public server would be giving these models to others, which their licences restrict or
    say nothing about. On a private server they are for its own people."""
    licence = engine.licence.kind if engine.licence else "open"
    return get_settings().mode == "private" or licence in ("open", "attribution")


def offered() -> list[EngineSettings]:
    return [e for e in all_engines().values() if evidence_for(e.id) and allowed_here(e)]
