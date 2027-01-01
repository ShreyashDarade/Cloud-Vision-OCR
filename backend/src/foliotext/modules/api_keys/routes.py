import uuid
from datetime import datetime

from fastapi import APIRouter
from pydantic import BaseModel, Field

from foliotext.api.dependencies import SignedIn
from foliotext.modules.accounts.schemas import Name, Secret
from foliotext.modules.api_keys import service

router = APIRouter(prefix="/api-keys", tags=["API keys"])


class NewKey(BaseModel):
    name: Name
    current_password: Secret
    connection_ids: list[uuid.UUID] = Field(default_factory=list, max_length=50)


class KeyView(BaseModel, from_attributes=True):
    id: uuid.UUID
    name: str
    prefix: str
    connection_ids: list[uuid.UUID]
    created_at: datetime
    last_used_at: datetime | None


class CreatedKey(KeyView):
    key: str


@router.get("")
def list_keys(who: SignedIn) -> list[KeyView]:
    return [KeyView.model_validate(key) for key in service.list_keys(who.user.id)]


@router.post("", status_code=201)
def create_key(new: NewKey, who: SignedIn) -> CreatedKey:
    """The key is shown in this answer only. Foliotext keeps a fingerprint of it."""
    key, secret = service.create_key(who.user, new.name, new.current_password, new.connection_ids)
    return CreatedKey(**KeyView.model_validate(key).model_dump(), key=secret)


@router.delete("/{key_id}", status_code=204)
def revoke_key(key_id: uuid.UUID, who: SignedIn) -> None:
    service.revoke_key(who.user.id, key_id)
