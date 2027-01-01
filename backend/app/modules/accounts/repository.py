"""Every database query about accounts."""

import uuid
from datetime import datetime

from sqlalchemy import CursorResult, delete, func, select, update
from sqlalchemy.orm import Session

from app.core.database import now
from app.modules.accounts.models import (
    EmailToken,
    InstanceValue,
    Invitation,
    SecurityEvent,
    SignInSession,
    User,
)


def email_key(email: str) -> str:
    return email.strip().casefold()


# Accounts


def any_account(session: Session) -> bool:
    return session.scalar(select(User.id).limit(1)) is not None


def user_by_email(session: Session, email: str) -> User | None:
    return session.scalars(select(User).where(User.email_key == email_key(email))).first()


def set_password(session: Session, user_id: uuid.UUID, password_hash: str) -> None:
    session.execute(update(User).where(User.id == user_id).values(password_hash=password_hash))


def count_owners(session: Session) -> int:
    return session.scalar(select(func.count()).where(User.role == "owner")) or 0


def count_other_users(session: Session, user_id: uuid.UUID) -> int:
    return session.scalar(select(func.count()).where(User.id != user_id)) or 0


def users(session: Session) -> list[User]:
    return list(session.scalars(select(User).order_by(User.created_at)))


def delete_user(session: Session, user_id: uuid.UUID) -> None:
    session.execute(delete(User).where(User.id == user_id))


def add_event(session: Session, user_id: uuid.UUID, kind: str, ip: str | None) -> None:
    session.add(SecurityEvent(user_id=user_id, kind=kind, ip=ip))


# Sign-in sessions


def active_session(
    session: Session, token_hash: bytes, seen_after: datetime
) -> tuple[User, SignInSession] | None:
    row = session.execute(
        select(User, SignInSession)
        .join(SignInSession, SignInSession.user_id == User.id)
        .where(
            SignInSession.token_hash == token_hash,
            SignInSession.expires_at > now(),
            SignInSession.last_seen_at > seen_after,
        )
    ).first()
    return (row[0], row[1]) if row else None


def sessions_of(session: Session, user_id: uuid.UUID) -> list[SignInSession]:
    return list(
        session.scalars(
            select(SignInSession)
            .where(SignInSession.user_id == user_id, SignInSession.expires_at > now())
            .order_by(SignInSession.last_seen_at.desc())
        )
    )


def delete_session(session: Session, user_id: uuid.UUID, session_id: uuid.UUID) -> bool:
    result: CursorResult[tuple[()]] = session.execute(  # type: ignore[assignment]
        delete(SignInSession).where(
            SignInSession.id == session_id, SignInSession.user_id == user_id
        )
    )
    return result.rowcount > 0


def delete_sessions(session: Session, user_id: uuid.UUID, keep: uuid.UUID | None = None) -> None:
    statement = delete(SignInSession).where(SignInSession.user_id == user_id)
    if keep is not None:
        statement = statement.where(SignInSession.id != keep)
    session.execute(statement)


def delete_expired(session: Session, tokens_before: datetime) -> None:
    session.execute(delete(SignInSession).where(SignInSession.expires_at < now()))
    session.execute(delete(EmailToken).where(EmailToken.expires_at < tokens_before))


# Links sent by email


def retire_tokens(session: Session, user_id: uuid.UUID, purpose: str) -> None:
    session.execute(
        update(EmailToken)
        .where(
            EmailToken.user_id == user_id,
            EmailToken.purpose == purpose,
            EmailToken.used_at.is_(None),
        )
        .values(used_at=now())
    )


def lock_token(session: Session, token_hash: bytes, purposes: list[str]) -> EmailToken | None:
    return session.scalars(
        select(EmailToken)
        .where(EmailToken.token_hash == token_hash, EmailToken.purpose.in_(purposes))
        .with_for_update()
    ).first()


# Invitations and the setup code


def lock_invitation(session: Session, token_hash: bytes) -> Invitation | None:
    return session.scalars(
        select(Invitation).where(Invitation.token_hash == token_hash).with_for_update()
    ).first()


def invitations(session: Session) -> list[Invitation]:
    return list(session.scalars(select(Invitation).order_by(Invitation.created_at.desc())))


def delete_invitation(session: Session, invitation_id: uuid.UUID) -> None:
    session.execute(delete(Invitation).where(Invitation.id == invitation_id))


def lock_instance_value(session: Session, name: str) -> InstanceValue | None:
    return session.get(InstanceValue, name, with_for_update=True)


def delete_instance_value(session: Session, name: str) -> None:
    session.execute(delete(InstanceValue).where(InstanceValue.name == name))
