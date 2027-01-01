from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.api.dependencies import Confirmed, SignedIn
from app.core.database import transaction
from app.modules.engines import service
from app.modules.engines.registry import Evidence, evidence_for, offered
from app.modules.engines.settings import (
    Abilities,
    CredentialField,
    DataHandling,
    EngineSettings,
    Licence,
    Needs,
    Terms,
)

router = APIRouter(prefix="/engines", tags=["Engines"])


class EngineStatus(BaseModel):
    id: str
    name: str
    status: Literal["not_enabled", "waiting", "installing", "ready", "failed", "not_connected"]
    version: str | None = None
    step: str | None = None
    problem_message: str | None = None


class EnableEngine(BaseModel):
    licence_version: str = Field(max_length=80)


class EngineView(BaseModel):
    """What people see. How an engine is called stays on the server."""

    id: str
    name: str
    maker: str
    summary: str
    group: Literal["free", "paid", "own"]
    family: str
    licence: Licence | None
    terms: Terms | None
    agreement: str
    needs: Needs
    abilities: Abilities
    data: DataHandling
    price: str | None
    limits: list[str]
    links: dict[str, str]
    needs_connection: bool
    needs_model: bool
    model_label: str
    suggested_models: list[str]
    credentials: list[CredentialField]


def view(engine: EngineSettings) -> EngineView:
    return EngineView.model_validate(engine, from_attributes=True)


class EngineWithEvidence(BaseModel):
    engine: EngineView
    evidence: Evidence


@router.get("")
def list_engines() -> list[EngineView]:
    """Engines that have passed a real run. Anyone can read this, signed in or not."""
    return [view(engine) for engine in offered()]


@router.get("/mine")
def my_engines(who: Confirmed) -> list[EngineStatus]:
    with transaction() as session:
        mine = service.enabled_ids(session, who.user.id)
        installs = service.installs(session)
    found = []
    for engine in offered():
        install = installs.get(engine.id)
        status = "not_connected" if engine.needs_connection else "not_enabled"
        if engine.id in mine and install:
            status = install.status if install.status != "removing" else "not_enabled"
        shown = install if engine.id in mine else None
        found.append(
            EngineStatus(
                id=engine.id,
                name=engine.name,
                status=status,  # type: ignore[arg-type]
                version=shown.version if shown else None,
                step=shown.step if shown else None,
                problem_message=shown.problem_message if shown else None,
            )
        )
    return found


@router.get("/{engine_id}")
def get_engine(engine_id: str) -> EngineWithEvidence:
    engine = service.find(engine_id)
    evidence = evidence_for(engine_id)
    assert evidence  # noqa: S101
    return EngineWithEvidence(engine=view(engine), evidence=evidence)


@router.post("/{engine_id}/install", status_code=202)
def enable_engine(engine_id: str, accept: EnableEngine, who: SignedIn) -> None:
    service.enable(who.user, engine_id, accept.licence_version)


@router.delete("/{engine_id}/install", status_code=204)
def disable_engine(engine_id: str, who: SignedIn) -> None:
    service.disable(who.user, engine_id)
