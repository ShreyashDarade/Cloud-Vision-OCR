"""Two audiences: the owner on the website, and the paired computer with its own token."""

import asyncio
import base64
import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, StringConstraints

from app.api.dependencies import From, SignedIn, visitor
from app.core.database import transaction
from app.core.exceptions import NotSignedIn
from app.modules.accounts.schemas import Name, Secret
from app.modules.connectors import service
from app.modules.connectors.models import Connector

website = APIRouter(prefix="/connectors", tags=["connectors"])
computer = APIRouter(prefix="/connector", tags=["connector"], include_in_schema=False)

LONGEST_WAIT = 20
ModelName = Annotated[str, StringConstraints(min_length=1, max_length=200)]
Version = Annotated[str, StringConstraints(pattern=r"^[0-9a-z.+-]{1,20}$")]


class NewCode(BaseModel):
    current_password: Secret


class Code(BaseModel):
    code: str
    minutes: int


class ConnectorView(BaseModel, from_attributes=True):
    id: uuid.UUID
    name: str
    version: str
    online: bool
    last_seen_at: datetime | None
    created_at: datetime


@website.get("")
def list_connectors(who: SignedIn) -> list[ConnectorView]:
    with transaction() as session:
        return [
            ConnectorView(
                id=row.id,
                name=row.name,
                version=row.version,
                online=service.is_online(row),
                last_seen_at=row.last_seen_at,
                created_at=row.created_at,
            )
            for row in service.listed(session, who.user.id)
        ]


@website.post("/codes", status_code=201)
def create_code(new: NewCode, who: SignedIn) -> Code:
    """A code to type into the connector on your computer."""
    code = service.make_code(who.user, new.current_password)
    return Code(code=code, minutes=int(service.CODE_LASTS.total_seconds() // 60))


@website.delete("/{connector_id}", status_code=204)
def remove_connector(connector_id: uuid.UUID, who: SignedIn) -> None:
    service.remove(who.user.id, connector_id)


# The computer


class Pairing(BaseModel):
    code: str = Field(max_length=40)
    name: Name
    version: Version


class Paired(BaseModel):
    token: str


class Hello(BaseModel):
    version: Version
    engines: dict[str, Annotated[list[ModelName], Field(max_length=200)]] = Field(max_length=10)


class PageToRead(BaseModel):
    id: uuid.UUID
    engine_id: str
    model: str
    media_type: str
    image: str


class PageAnswer(BaseModel):
    answer: dict[str, Any] | None = None
    problem: str | None = Field(default=None, pattern=r"^[a-z_]{1,40}$")


def paired(request: Request) -> Connector:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token.startswith("fc_"):
        raise NotSignedIn()
    return service.find_by_token(token.strip(), visitor(request))


Paired_ = Annotated[Connector, Depends(paired)]


@computer.post("/pair", status_code=201)
def pair(new: Pairing, who: From) -> Paired:
    return Paired(token=service.pair(new.code, new.name, new.version, who)[1])


@computer.post("/hello", status_code=204)
def hello(new: Hello, me: Paired_) -> None:
    service.say_hello(me.id, new.version, new.engines)


@computer.get("/next", response_model=None)
async def next_page(me: Paired_, request: Request) -> PageToRead | Response:
    """Waits a little for a page, so the computer does not have to keep asking."""
    for _ in range(LONGEST_WAIT):
        page = await run_in_threadpool(service.next_page, me.id)
        if page is not None:
            return PageToRead(
                id=page.id,
                engine_id=page.engine_id,
                model=page.model,
                media_type=page.media_type,
                image=base64.b64encode(page.image).decode(),
            )
        await asyncio.sleep(1)
        if await request.is_disconnected():
            break
    return Response(status_code=204)


@computer.post("/pages/{page_id}", status_code=204)
def answer(page_id: uuid.UUID, given: PageAnswer, me: Paired_) -> None:
    service.save_answer(me.id, page_id, given.answer, given.problem)
