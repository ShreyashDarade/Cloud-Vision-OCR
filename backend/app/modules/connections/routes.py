import uuid
from datetime import datetime

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.api.dependencies import SignedIn
from app.core.database import transaction
from app.modules.accounts.schemas import Name, Secret
from app.modules.connections import service
from app.modules.connections.models import Connection
from app.modules.engines.settings import all_engines

router = APIRouter(prefix="/connections", tags=["Connections"])


class NewConnection(BaseModel):
    engine_id: str = Field(max_length=60)
    label: Name
    credentials: dict[str, str] = Field(max_length=10)
    current_password: Secret


class ChangeConnection(BaseModel):
    label: Name | None = None
    monthly_page_cap: int | None = Field(default=None, ge=1, le=10_000_000)


class ModelView(BaseModel):
    id: str
    name: str


class ConnectionView(BaseModel, from_attributes=True):
    id: uuid.UUID
    engine_id: str
    engine_name: str
    label: str
    last_four: str
    status: str
    status_reason: str | None
    checked_at: datetime | None
    monthly_page_cap: int | None
    models: list[ModelView]
    connector_id: uuid.UUID | None
    created_at: datetime


def view(row: Connection) -> ConnectionView:
    engine = all_engines().get(row.provider)
    return ConnectionView(
        id=row.id,
        engine_id=row.provider,
        engine_name=engine.name if engine else row.provider,
        label=row.label,
        last_four=row.last_four,
        status=row.status,
        status_reason=row.status_reason,
        checked_at=row.checked_at,
        monthly_page_cap=row.monthly_page_cap,
        models=[ModelView.model_validate(model) for model in row.models or []],
        connector_id=row.connector_id,
        created_at=row.created_at,
    )


@router.get("")
def list_connections(who: SignedIn) -> list[ConnectionView]:
    with transaction() as session:
        return [view(row) for row in service.listed(session, who.user.id)]


@router.post("", status_code=201)
def create_connection(new: NewConnection, who: SignedIn) -> ConnectionView:
    """The credentials are sealed at once. No answer ever contains them again."""
    return view(
        service.create(who.user, new.engine_id, new.label, new.credentials, new.current_password)
    )


class FromOpenRouter(BaseModel):
    """What OpenRouter's page sent back, with the secret half that stayed in the browser."""

    code: str = Field(min_length=1, max_length=500)
    verifier: str = Field(pattern=r"^[A-Za-z0-9._~-]{43,128}$")
    current_password: Secret


@router.post("/openrouter", status_code=201)
def connect_openrouter(given: FromOpenRouter, who: SignedIn) -> ConnectionView:
    """Connect without copying a key. The new key never passes through the browser."""
    return view(
        service.connect_openrouter(who.user, given.code, given.verifier, given.current_password)
    )


@router.patch("/{connection_id}")
def change_connection(
    connection_id: uuid.UUID, changes: ChangeConnection, who: SignedIn
) -> ConnectionView:
    return view(service.change(who.user, connection_id, changes.model_dump(exclude_unset=True)))


@router.post("/{connection_id}/check", status_code=202)
def check_connection(connection_id: uuid.UUID, who: SignedIn) -> None:
    service.check_again(who.user, connection_id)


@router.delete("/{connection_id}", status_code=204)
def remove_connection(connection_id: uuid.UUID, who: SignedIn) -> None:
    service.remove(who.user, connection_id)
