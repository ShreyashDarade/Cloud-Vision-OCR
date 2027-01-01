"""Accounts people connect at other services.

The API seals a key and never reads it back. Checking and using it happens in the caller process.
"""

import json
import re
import socket
import uuid
from datetime import timedelta
from typing import Any
from urllib.parse import urlsplit

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core import job_queue as jobs
from app.core.config import get_settings
from app.core.database import new_id, now, transaction
from app.core.exceptions import Conflict, Invalid, NotAllowed, NotFound
from app.core.rate_limiter import count_attempt
from app.core.safe_network import is_allowed
from app.modules.accounts import service as accounts
from app.modules.accounts.models import User
from app.modules.connections import vault
from app.modules.connections.models import Connection, ConnectionEvent
from app.modules.engines import service as engines
from app.modules.engines.contract import EngineFailure
from app.modules.engines.settings import EngineSettings, all_engines
from app.modules.engines.web import WebEngine, address_of, google_account

MOST_CONNECTIONS = 50
OPENROUTER_KEYS = "https://openrouter.ai/api/v1/auth/keys"


def _clean(engine: EngineSettings, given: dict[str, str]) -> dict[str, str]:
    """Only the fields this engine asks for, each checked against its rule."""
    secret = {}
    for field in engine.credentials:
        value = given.get(field.name, "").strip()
        if not value:
            if field.required:
                raise Invalid("field_missing", f"Fill in: {field.label}.")
            continue
        if field.address_ending:
            value = _first_part(value, field.address_ending)
        if field.choices and value not in field.choices:
            raise Invalid("field_wrong", f"Choose one of the listed values for {field.label}.")
        if field.pattern and not re.fullmatch(field.pattern, value):
            raise Invalid("field_wrong", f"{field.label} does not look right.")
        if field.kind == "json":
            try:
                value = json.dumps(google_account(value))
                value = json.dumps({"type": "service_account", **json.loads(value)})
            except EngineFailure as failure:
                raise Invalid("field_wrong", failure.message) from None
        elif any(ord(letter) < 33 or ord(letter) > 126 for letter in value):
            raise Invalid("field_wrong", f"{field.label} contains characters that cannot be right.")
        secret[field.name] = value
    return secret


def _first_part(value: str, ending: str) -> str:
    """The name inside a pasted address. Anything else is returned as it is, for the pattern."""
    host = urlsplit(value if "//" in value else f"//{value}").hostname or ""
    return host.removesuffix(ending) if host.endswith(ending) else value


def _check_address(user: User, engine: EngineSettings, address: str) -> None:
    parts = urlsplit(address)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.query:
        raise Invalid("address_wrong", "Use a full address such as https://models.example.com/v1.")
    private = get_settings().mode == "private"
    try:
        found = {str(info[4][0]) for info in socket.getaddrinfo(parts.hostname, None)}
    except OSError:
        raise Invalid("address_wrong", "That address does not exist.") from None
    if all(is_allowed(address, allow_private=False) for address in found):
        if parts.scheme != "https":
            raise Invalid("address_wrong", "Use https for a server on the internet.")
        return
    if not private:
        raise Invalid("address_wrong", "Use the address of a server on the internet.")
    if user.role != "owner":
        raise NotAllowed("owner_only", "Only the owner can connect a server on this network.")
    if not all(is_allowed(address, allow_private=True) for address in found):
        raise Invalid("address_wrong", "That address cannot be used.")


def create(
    user: User, engine_id: str, label: str, given: dict[str, str], password: str
) -> Connection:
    if user.email_confirmed_at is None:
        raise NotAllowed("email_not_confirmed", "Confirm your email address first.")
    engine = engines.find(engine_id)
    if not engine.needs_connection:
        raise Invalid("not_connectable", f"{engine.name} runs here and needs no account.")
    if engine.keys_only_on_private_servers and get_settings().mode == "public":
        raise NotAllowed(
            "key_not_allowed_here",
            f"Keys for {engine.name} can only be kept on a private server, or used on your own "
            "computer.",
        )
    accounts.require_password(user, password)
    secret = _clean(engine, given)
    address = address_of(engine, secret)
    if engine.own_server:
        _check_address(user, engine, address)
    shown = next(
        (secret[f.name] for f in reversed(engine.credentials) if f.secret and f.name in secret), ""
    )
    connection = Connection(
        id=new_id(),
        user_id=user.id,
        provider=engine.id,
        label=label,
        address=address,
        sign_in_method=(engine.run.web.sign_in if engine.run.web else None) or "key",
        last_four=shown[-4:] if len(shown) >= 12 and not shown.startswith("{") else "",
        status="checking",
    )
    with transaction() as session:
        if len(listed(session, user.id)) >= MOST_CONNECTIONS:
            raise Conflict("too_many_connections", f"You can have {MOST_CONNECTIONS} connections.")
        vault.seal_into(session, connection, secret)
        session.add(connection)
        session.flush()
        session.add(ConnectionEvent(user_id=user.id, connection_id=connection.id, action="created"))
        jobs.enqueue(
            session, "check_connection", {"connection_id": str(connection.id)}, user_id=user.id
        )
        accounts.record(session, user.id, "connection_created")
        accounts.request_mail(session, user.id, "connection_created")
    return connection


def connect_openrouter(user: User, code: str, verifier: str, password: str) -> Connection:
    # Checked first, so a wrong password does not use up the code.
    accounts.require_password(user, password)
    asked = {"code": code, "code_verifier": verifier, "code_challenge_method": "S256"}
    try:
        answer = httpx.post(OPENROUTER_KEYS, json=asked, timeout=30)
        key = str(answer.json()["key"]) if answer.status_code == 200 else ""
    except (httpx.HTTPError, ValueError, KeyError):
        key = ""
    if not key:
        raise Invalid("sign_in_expired", "OpenRouter did not accept this sign-in. Start it again.")
    return create(user, "openrouter", "OpenRouter", {"api_key": key}, password)


def listed(session: Session, user_id: uuid.UUID) -> list[Connection]:
    return list(
        session.scalars(
            select(Connection).where(Connection.user_id == user_id).order_by(Connection.created_at)
        )
    )


def find(session: Session, user_id: uuid.UUID, connection_id: uuid.UUID) -> Connection:
    row = session.scalars(
        select(Connection).where(Connection.id == connection_id, Connection.user_id == user_id)
    ).first()
    if row is None:
        raise NotFound("connection")
    return row


def change(user: User, connection_id: uuid.UUID, changes: dict[str, Any]) -> Connection:
    with transaction() as session:
        row = find(session, user.id, connection_id)
        if changes.get("label"):
            row.label = changes["label"]
        if "monthly_page_cap" in changes:
            row.monthly_page_cap = changes["monthly_page_cap"]
        return row


def check_again(user: User, connection_id: uuid.UUID) -> None:
    count_attempt("check_connection", str(user.id), limit=20, window=timedelta(hours=1))
    with transaction() as session:
        row = find(session, user.id, connection_id)
        if row.connector_id:
            raise Conflict("on_a_computer", "This engine is checked by the computer it runs on.")
        row.status, row.status_reason = "checking", None
        jobs.enqueue(session, "check_connection", {"connection_id": str(row.id)}, user_id=user.id)


def remove(user: User, connection_id: uuid.UUID) -> None:
    with transaction() as session:
        row = find(session, user.id, connection_id)
        if row.connector_id:
            raise Conflict("on_a_computer", "Remove this engine on the computer it runs on.")
        session.add(ConnectionEvent(user_id=user.id, connection_id=row.id, action="removed"))
        session.delete(row)


# In the caller process


def may_use(connection: Connection, owner: User) -> tuple[bool, str]:
    """Checked at every use, so changing the server's mode takes effect at once."""
    engine = all_engines().get(connection.provider)
    if engine is None:
        return False, "This engine is no longer offered."
    if engine.keys_only_on_private_servers and get_settings().mode == "public":
        return False, "Keys for this service cannot be used on a public server."
    if connection.status == "turned_off":
        return False, connection.status_reason or "This connection is turned off."
    return True, ""


def may_reach_private(owner: User) -> bool:
    """Only the owner of a private server may use model servers on its own network."""
    return owner.role == "owner" and get_settings().mode == "private"


def mark(connection_id: uuid.UUID, status: str, reason: str | None = None) -> None:
    with transaction() as session:
        row = session.get(Connection, connection_id, with_for_update=True)
        if row is not None:
            row.status, row.status_reason, row.checked_at = status, reason, now()


def check_connection(payload: dict[str, str]) -> None:
    connection_id = uuid.UUID(payload["connection_id"])
    with transaction() as session:
        row = session.get(Connection, connection_id)
        owner = session.get(User, row.user_id) if row else None
    if row is None or owner is None:
        return
    allowed, reason = may_use(row, owner)
    if not allowed:
        mark(row.id, "turned_off", reason)
        return
    engine = all_engines()[row.provider]
    try:
        with transaction() as session:
            secret = vault.open_connection(session, row, job_id=None)
        with WebEngine(engine, secret, allow_private=may_reach_private(owner)) as web:
            web.check()
            models = web.models()
    except EngineFailure as failure:
        mark(row.id, "refused", failure.message)
        return
    with transaction() as session:
        found = session.get(Connection, connection_id, with_for_update=True)
        if found is not None:
            found.models = models
    mark(row.id, "working")


def give_up_checking(payload: dict[str, str]) -> None:
    mark(uuid.UUID(payload["connection_id"]), "refused", "Checking this connection kept failing.")
