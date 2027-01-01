import secrets
import uuid
from datetime import timedelta

from foliotext.core.database import now, transaction
from foliotext.core.exceptions import Conflict, NotAllowed, NotFound, NotSignedIn
from foliotext.core.rate_limiter import count_attempt
from foliotext.modules.accounts import service as accounts
from foliotext.modules.accounts.models import User
from foliotext.modules.accounts.passwords import fingerprint
from foliotext.modules.accounts.service import Visitor
from foliotext.modules.api_keys import repository
from foliotext.modules.api_keys.models import ApiKey

MAX_KEYS = 20


def create_key(
    user: User, name: str, password: str, connection_ids: list[uuid.UUID]
) -> tuple[ApiKey, str]:
    if user.email_confirmed_at is None:
        raise NotAllowed("email_not_confirmed", "Confirm your email address first.")
    accounts.require_password(user, password)
    secret = f"ft_{secrets.token_urlsafe(32)}"
    with transaction() as session:
        if repository.count_active(session, user.id) >= MAX_KEYS:
            raise Conflict(
                "too_many_keys", f"You can have {MAX_KEYS} active keys. Revoke one first."
            )
        key = ApiKey(
            user_id=user.id,
            name=name,
            prefix=secret[:9],
            key_hash=fingerprint(secret),
            connection_ids=connection_ids,
        )
        session.add(key)
        accounts.record(session, user.id, "api_key_created")
        accounts.request_mail(session, user.id, "api_key_created")
        session.flush()
        return key, secret


def list_keys(user_id: uuid.UUID) -> list[ApiKey]:
    with transaction() as session:
        return repository.active_keys(session, user_id)


def revoke_key(user_id: uuid.UUID, key_id: uuid.UUID) -> None:
    with transaction() as session:
        key = repository.active_key(session, user_id, key_id)
        if key is None:
            raise NotFound("API key")
        key.revoked_at = now()
        accounts.record(session, user_id, "api_key_revoked")


def find_key(secret: str, visitor: Visitor) -> tuple[User, list[uuid.UUID]]:
    with transaction() as session:
        row = repository.owner_of(session, fingerprint(secret))
        if row is not None:
            user, key = row
            if key.last_used_at is None or key.last_used_at < now() - timedelta(minutes=1):
                key.last_used_at = now()
            return user, list(key.connection_ids)
    count_attempt("wrong_key", visitor.ip, limit=30, window=timedelta(minutes=15))
    raise NotSignedIn("This API key is not valid.")
