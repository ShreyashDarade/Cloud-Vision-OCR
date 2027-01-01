"""Records the proof that an engine works: one real run on a real page."""

import json
import time
from datetime import date
from pathlib import Path

from app.core.sandbox import python_sandbox
from app.core.work_folder import work_folder
from app.modules.engines.engine import open_engine
from app.modules.engines.registry import EVIDENCE_FOLDER, Evidence
from app.modules.engines.service import install_if_missing
from app.modules.engines.settings import all_engines


def record_evidence(
    engine_id: str,
    sample: Path,
    source: str,
    languages: list[str],
    *,
    secret: dict[str, str] | None = None,
    model: str | None = None,
) -> Evidence:
    settings = all_engines()[engine_id]
    install_if_missing(engine_id)
    with work_folder() as folder:
        picture = folder / "page.png"
        with python_sandbox("pages", folder=folder, readable=[sample.parent]) as pages:
            kind = "application/pdf" if sample.suffix == ".pdf" else "image/jpeg"
            pages.call("open", path=str(sample.resolve()), media_type=kind, most_pixels=75_000_000)
            dpi = settings.input.dpi
            if settings.input.longest_side:
                dpi = min(dpi, round(settings.input.longest_side / 11.7))
            made = pages.call(
                "prepare",
                index=0,
                target=str(picture),
                dpi=dpi,
                quarter_turns=0,
                straighten=True,
                flatten=False,
                clean=settings.input.clean_up,
                most_bytes=settings.input.most_bytes,
            )
        with open_engine(
            engine_id, folder, languages=languages, secret=secret, model=model, allow_private=True
        ) as engine:
            started = time.perf_counter()
            reading = engine.read(picture, languages, dpi, made["media_type"])
            seconds = time.perf_counter() - started
            version = engine.version or "provider"
    if len(reading.text.strip()) < 20:
        raise ValueError("the engine found almost no text, so this is not proof")
    evidence = Evidence(
        engine_id=engine_id,
        engine_version=version,
        ran_on=date.today().isoformat(),
        sample=sample.name,
        sample_source=source,
        seconds=round(seconds, 1),
        request=_request(engine_id, languages, dpi, model),
        response=_response(reading),
        text_start=reading.text[:600],
    )
    EVIDENCE_FOLDER.mkdir(exist_ok=True)
    content = json.dumps(evidence.model_dump(mode="json"), ensure_ascii=False, indent=2)
    (EVIDENCE_FOLDER / f"{engine_id}.json").write_text(
        content + "\n", encoding="utf-8", newline="\n"
    )
    return evidence


def _request(
    engine_id: str, languages: list[str], dpi: int, model: str | None
) -> dict[str, object]:
    """The request with its placeholders still in it, so no key or page can end up in the record."""
    web = all_engines()[engine_id].run.web
    if web is None:
        return {"image": "page.png", "languages": languages, "dpi": dpi}
    return {"address": web.address, "model": model, **web.request}


def _response(reading) -> dict[str, object]:  # type: ignore[no-untyped-def]
    first = reading.lines[0].model_dump(mode="json") if reading.lines else None
    if first:
        first["words"] = first["words"][:2]
    return {
        "first_line": first,
        "lines": len(reading.lines),
        "tables": len(reading.tables),
        "confidence": reading.confidence,
        "flags": reading.flags,
        "usage": reading.usage,
    }
