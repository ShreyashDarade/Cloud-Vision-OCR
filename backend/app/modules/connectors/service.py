"""Paired computers: how they are added, what they offer and how they get pages."""

import secrets
import uuid
from datetime import timedelta
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.database import new_id, now, transaction
from app.core.exceptions import Conflict, Invalid, NotAllowed, NotFound, NotSignedIn
from app.core.rate_limiter import count_attempt
from app.modules.accounts import service as accounts
from app.modules.accounts.models import User
from app.modules.accounts.passwords import fingerprint
from app.modules.accounts.service import Visitor
from app.modules.connections import vault
from app.modules.connections.models import Connection
from app.modules.connectors.models import Connector, ConnectorPage, PairingCode
from app.modules.engines.settings import all_engines

MOST_CONNECTORS = 10
CODE_LASTS = timedelta(minutes=10)
ONLINE_FOR = timedelta(seconds=75)
# No 0, O, 1, I or L, which are easy to mistake for each other.
LETTERS = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"


def _code_hash(code: str) -> bytes:
    return fingerprint("pair:" + "".join(filter(str.isalnum, code)).upper())


def is_online(connector: Connector) -> bool:
    return connector.last_seen_at is not None and connector.last_seen_at > now() - ONLINE_FOR


def make_code(user: User, password: str) -> str:
    """Made on the website and typed on the computer. Never the other way round, so nobody can be
    talked into approving a stranger's computer."""
    if user.email_confirmed_at is None:
        raise NotAllowed("email_not_confirmed", "Confirm your email address first.")
    accounts.require_password(user, password)
    letters = "".join(secrets.choice(LETTERS) for _ in range(10))
    with transaction() as session:
        if len(listed(session, user.id)) >= MOST_CONNECTORS:
            raise Conflict("too_many_connectors", f"You can connect {MOST_CONNECTORS} computers.")
        session.execute(delete(PairingCode).where(PairingCode.user_id == user.id))
        session.add(
            PairingCode(
                code_hash=_code_hash(letters), user_id=user.id, expires_at=now() + CODE_LASTS
            )
        )
    return f"{letters[:5]}-{letters[5:]}"


def pair(code: str, name: str, version: str, visitor: Visitor) -> tuple[Connector, str]:
    count_attempt("pair_connector", visitor.ip, limit=10, window=timedelta(minutes=15))
    token = f"fc_{secrets.token_urlsafe(32)}"
    with transaction() as session:
        found = session.scalars(
            delete(PairingCode)
            .where(PairingCode.code_hash == _code_hash(code), PairingCode.expires_at > now())
            .returning(PairingCode)
        ).first()
        if found is None:
            raise Invalid("code_wrong", "This code is not right or has expired. Make a new one.")
        connector = Connector(
            user_id=found.user_id, name=name, version=version, token_hash=fingerprint(token)
        )
        session.add(connector)
        accounts.record(session, found.user_id, "connector_paired")
        accounts.request_mail(session, found.user_id, "connector_paired")
        session.flush()
    return connector, token


def find_by_token(token: str, visitor: Visitor) -> Connector:
    with transaction() as session:
        row = session.scalars(
            select(Connector).where(Connector.token_hash == fingerprint(token))
        ).first()
        if row is not None:
            return row
    count_attempt("wrong_key", visitor.ip, limit=30, window=timedelta(minutes=15))
    raise NotSignedIn("This computer is no longer connected. Pair it again.")


def listed(session: Session, user_id: uuid.UUID) -> list[Connector]:
    return list(
        session.scalars(
            select(Connector).where(Connector.user_id == user_id).order_by(Connector.created_at)
        )
    )


def delete_old() -> None:
    with transaction() as session:
        session.execute(delete(PairingCode).where(PairingCode.expires_at < now()))
        session.execute(
            delete(ConnectorPage).where(ConnectorPage.created_at < now() - timedelta(days=1))
        )


def remove(user_id: uuid.UUID, connector_id: uuid.UUID) -> None:
    """Its engines and waiting pages go with it, and its token stops working at once."""
    with transaction() as session:
        row = session.get(Connector, connector_id)
        if row is None or row.user_id != user_id:
            raise NotFound("computer")
        session.delete(row)
        accounts.record(session, user_id, "connector_removed")


# What the computer asks


def say_hello(connector_id: uuid.UUID, version: str, offers: dict[str, list[str]]) -> None:
    """The computer says it is there and which engines and models it allows."""
    engines = all_engines()
    wanted = {key: models for key, models in offers.items() if _can_offer(key)}
    with transaction() as session:
        connector = session.get(Connector, connector_id, with_for_update=True)
        if connector is None:
            raise NotSignedIn("This computer is no longer connected. Pair it again.")
        connector.last_seen_at, connector.version = now(), version
        rows = session.scalars(select(Connection).where(Connection.connector_id == connector_id))
        known = {row.provider: row for row in rows}
        for key, row in known.items():
            if key not in wanted:
                session.delete(row)
        for key, models in wanted.items():
            found = known.get(key) or _new_connection(session, connector, key, engines[key].name)
            found.models = [{"id": model, "name": model} for model in models]
            found.status, found.status_reason, found.checked_at = "working", None, now()


def _can_offer(engine_id: str) -> bool:
    engine = all_engines().get(engine_id)
    return engine is not None and engine.own_server


def _new_connection(
    session: Session, connector: Connector, engine_id: str, engine_name: str
) -> Connection:
    row = Connection(
        id=new_id(),
        user_id=connector.user_id,
        connector_id=connector.id,
        provider=engine_id,
        label=f"{engine_name} on {connector.name}"[:100],
        address=f"connector:{connector.id}",
        sign_in_method="connector",
        last_four="",
        status="working",
    )
    # There is no secret to keep: the address and any key stay on that computer.
    vault.seal_into(session, row, {})
    session.add(row)
    return row


def next_page(connector_id: uuid.UUID) -> ConnectorPage | None:
    with transaction() as session:
        connector = session.get(Connector, connector_id)
        if connector is None:
            raise NotSignedIn("This computer is no longer connected. Pair it again.")
        if connector.last_seen_at is None or connector.last_seen_at < now() - timedelta(seconds=15):
            connector.last_seen_at = now()
        page = session.scalars(
            select(ConnectorPage)
            .where(ConnectorPage.connector_id == connector_id, ConnectorPage.taken_at.is_(None))
            .order_by(ConnectorPage.created_at)
            .limit(1)
            .with_for_update(skip_locked=True)
        ).first()
        if page is not None:
            page.taken_at = now()
        return page


def save_answer(
    connector_id: uuid.UUID, page_id: uuid.UUID, answer: dict[str, Any] | None, problem: str | None
) -> None:
    with transaction() as session:
        page = session.get(ConnectorPage, page_id, with_for_update=True)
        if page is None or page.connector_id != connector_id or page.answered_at is not None:
            raise NotFound("page")
        page.answer, page.problem, page.answered_at = answer, problem, now()
