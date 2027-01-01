"""Records the proof that an engine works: one real run on a real document."""

import json
import time
from datetime import date
from pathlib import Path

from foliotext.core.sandbox import python_sandbox
from foliotext.core.work_folder import work_folder
from foliotext.modules.engines.registry import ENGINES, EVIDENCE_FOLDER, Evidence
from foliotext.modules.engines.runtime import running


def record_evidence(engine_id: str, sample: Path, source: str, languages: list[str]) -> Evidence:
    engine = ENGINES[engine_id]
    with work_folder() as folder:
        picture = folder / "page.png"
        with python_sandbox("pages", folder=folder, readable=[sample.parent]) as pages:
            pages.call(
                "open",
                path=str(sample.resolve()),
                most_pixels=75_000_000,
                media_type="application/pdf" if sample.suffix == ".pdf" else "image/jpeg",
            )
            pages.call(
                "prepare",
                index=0,
                target=str(picture),
                dpi=engine.input.dpi,
                quarter_turns=0,
                straighten=True,
                flatten=False,
                clean=engine.input.clean_up,
                most_bytes=None,
            )
        with running(engine_id, folder) as running_engine:
            started = time.perf_counter()
            reading = running_engine.read(picture, languages, engine.input.dpi)
            seconds = time.perf_counter() - started
            version = running_engine.version
    if len(reading.text.strip()) < 20:
        raise ValueError("the engine found almost no text, so this is not proof")
    first = reading.lines[0].model_dump(mode="json") if reading.lines else {}
    evidence = Evidence(
        engine_id=engine_id,
        engine_version=version,
        ran_on=date.today().isoformat(),
        sample=sample.name,
        sample_source=source,
        seconds=round(seconds, 1),
        request={
            "operation": "read",
            "details": {"image": "page.png", "languages": languages, "dpi": engine.input.dpi},
        },
        response={
            "lines": [{**first, "words": first.get("words", [])[:2]}],
            "lines_in_total": len(reading.lines),
        },
        text_start=reading.text[:600],
    )
    EVIDENCE_FOLDER.mkdir(exist_ok=True)
    (EVIDENCE_FOLDER / f"{engine_id}.json").write_text(
        json.dumps(evidence.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return evidence
