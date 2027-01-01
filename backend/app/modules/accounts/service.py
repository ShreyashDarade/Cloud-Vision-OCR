"""The rules for accounts. Routes call these; nothing here knows about HTTP."""

import secrets
import uuid
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import delete
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core import job_queue as jobs
from app.core.config import get_settings
from app.core.database import now, transaction
from app.core.exceptions import Conflict, Invalid, NotAllowed, NotFound, NotSignedIn
from app.core.rate_limiter import clear_attempts, count_attempt
from app.modules.accounts import repository
from app.modules.accounts.models import (
    EmailToken,
    InstanceValue,
    Invitation,
    SignInSession,
    User,
)
from app.modules.accounts.passwords import (
    check_new_password,
    fingerprint,
    hash_password,
    needs_new_hash,
    new_token,
    password_matches,
)
from app.modules.accounts.repository import email_key
from app.modules.api_keys import repository as api_key_repository
from app.modules.billing import service as billing
from app.modules.connectors.models import Connector

SESSION_IDLE = timedelta(days=7)
SESSION_TOTAL = timedelta(days=30)
TOKEN_LIFE = {
    "confirm": timedelta(hours=24),
    "email": timedelta(hours=24),
    "reset": timedelta(minutes=30),
}
INVITATION_LIFE = timedelta(days=7)
SETUP_CODE = "setup_code"


@dataclass(frozen=True)
class Visitor:
    ip: str
    device: str


def record(session: Session, user_id: uuid.UUID, kind: str, visitor: Visitor | None = None) -> None:
    repository.add_event(session, user_id, kind, visitor.ip if visitor else None)


def request_mail(session: Session, user_id: uuid.UUID, purpose: str, **details: str) -> None:
    """The worker makes the link when it sends, so no usable link waits in the queue."""
    jobs.enqueue(session, "mail", {"user_id": str(user_id), "purpose": purpose, **details})


# Setting up a private instance


def prepare_setup_code() -> str | None:
    """Return a new one-time code while the instance has no accounts."""
    with transaction() as session:
        repository.delete_instance_value(session, SETUP_CODE)
        if get_settings().mode != "private" or repository.any_account(session):
            return None
        code = "-".join(secrets.token_hex(2) for _ in range(4))
        session.add(InstanceValue(name=SETUP_CODE, value=fingerprint(code).hex()))
        return code


def sign_up_kind() -> str:
    if get_settings().mode == "public":
        return "open"
    with transaction() as session:
        return "invitation" if repository.any_account(session) else "setup"


# Sign up, confirm, sign in


def sign_up(
    *,
    name: str,
    email: str,
    password: str,
    password_again: str,
    setup_code: str | None,
    invitation: str | None,
    visitor: Visitor,
) -> str | None:
    """Return a session token when the person is signed in straight away."""
    count_attempt("sign_up_ip", visitor.ip, limit=20, window=timedelta(hours=1))
    check_new_password(password, password_again, email=email)
    password_hash = hash_password(password)
    user = User(email=email, email_key=email_key(email), name=name, password_hash=password_hash)
    if get_settings().mode == "public":
        _sign_up_in_public(user)
        return None
    try:
        with transaction() as session:
            if repository.any_account(session):
                _use_invitation(session, invitation, email)
            else:
                _use_setup_code(session, setup_code)
                user.role = "owner"
            user.email_confirmed_at = now()
            session.add(user)
            session.flush()
            record(session, user.id, "signed_up", visitor)
            return _start_session(session, user.id, visitor)
    except IntegrityError:
        raise Conflict(
            "email_in_use", "An account with this email address already exists."
        ) from None


def _sign_up_in_public(user: User) -> None:
    """Answer the same way whether or not the address already has an account."""
    try:
        with transaction() as session:
            session.add(user)
            session.flush()
            request_mail(session, user.id, "confirm")
    except IntegrityError:
        with transaction() as session:
            existing = repository.user_by_email(session, user.email)
            if existing is None:
                return
            purpose = "already_registered" if existing.email_confirmed_at else "confirm"
            request_mail(session, existing.id, purpose)


def _use_setup_code(session: Session, code: str | None) -> None:
    stored = repository.lock_instance_value(session, SETUP_CODE)
    given = fingerprint((code or "").strip().lower()).hex()
    if stored is None or not secrets.compare_digest(stored.value, given):
        raise Invalid(
            "setup_code_wrong", "That setup code is not right. It is printed when Foliotext starts."
        )
    session.delete(stored)


def _use_invitation(session: Session, token: str | None, email: str) -> None:
    invitation = repository.lock_invitation(session, fingerprint(token or ""))
    if invitation is None or invitation.used_at or invitation.expires_at < now():
        raise NotAllowed("invitation_needed", "You need a valid invitation to join this instance.")
    if invitation.email and email_key(invitation.email) != email_key(email):
        raise NotAllowed("invitation_other_email", "This invitation is for a different address.")
    invitation.used_at = now()


def issue_link_token(
    session: Session, user_id: uuid.UUID, purpose: str, new_email: str | None = None
) -> str:
    """Make a single-use token. Earlier links for the same purpose stop working."""
    repository.retire_tokens(session, user_id, purpose)
    token = new_token()
    session.add(
        EmailToken(
            user_id=user_id,
            purpose=purpose,
            token_hash=fingerprint(token),
            new_email=new_email,
            expires_at=now() + TOKEN_LIFE[purpose],
        )
    )
    return token


def _use_link_token(session: Session, token: str, purposes: list[str]) -> EmailToken:
    row = repository.lock_token(session, fingerprint(token), purposes)
    if row is None or row.used_at or row.expires_at < now():
        raise Invalid(
            "link_expired", "This link has expired or was already used. Ask for a new one."
        )
    row.used_at = now()
    return row


def confirm_email(token: str, visitor: Visitor) -> None:
    try:
        with transaction() as session:
            row = _use_link_token(session, token, ["confirm", "email"])
            user = session.get_one(User, row.user_id)
            if row.purpose == "email" and row.new_email:
                request_mail(session, user.id, "email_changed", old_email=user.email)
                user.email = row.new_email
                user.email_key = email_key(row.new_email)
            user.email_confirmed_at = now()
            record(session, user.id, "email_confirmed", visitor)
    except IntegrityError:
        raise Conflict("email_in_use", "Another account already uses this address.") from None


def resend_confirmation(user: User) -> None:
    count_attempt("confirm_mail", str(user.id), limit=5, window=timedelta(hours=1))
    if user.email_confirmed_at is None:
        with transaction() as session:
            request_mail(session, user.id, "confirm")


def sign_in(email: str, password: str, visitor: Visitor) -> str:
    key = email_key(email)
    count_attempt("sign_in_ip", visitor.ip, limit=50, window=timedelta(minutes=15))
    count_attempt("sign_in_email", key, limit=10, window=timedelta(minutes=15))
    with transaction() as session:
        user = repository.user_by_email(session, email)
    if not password_matches(user.password_hash if user else None, password) or user is None:
        raise NotSignedIn("The email address or password is not right.")
    clear_attempts("sign_in_email", key)
    with transaction() as session:
        if needs_new_hash(user.password_hash):
            repository.set_password(session, user.id, hash_password(password))
        record(session, user.id, "signed_in", visitor)
        return _start_session(session, user.id, visitor)


def _start_session(session: Session, user_id: uuid.UUID, visitor: Visitor) -> str:
    token = new_token()
    session.add(
        SignInSession(
            user_id=user_id,
            token_hash=fingerprint(token),
            last_seen_at=now(),
            expires_at=now() + SESSION_TOTAL,
            device=visitor.device[:120],
            ip=visitor.ip,
        )
    )
    return token


def find_session(token: str) -> tuple[User, SignInSession] | None:
    current = now()
    with transaction() as session:
        row = repository.active_session(session, fingerprint(token), current - SESSION_IDLE)
        if row is None:
            return None
        user, found = row
        if found.last_seen_at < current - timedelta(minutes=5):
            found.last_seen_at = current
        return user, found


# Passwords and addresses


def forgot_password(email: str, visitor: Visitor) -> None:
    count_attempt("forgot_ip", visitor.ip, limit=20, window=timedelta(hours=1))
    count_attempt("forgot_email", email_key(email), limit=5, window=timedelta(hours=1))
    with transaction() as session:
        user = repository.user_by_email(session, email)
        if user is not None:
            request_mail(session, user.id, "reset")


def reset_password(token: str, password: str, again: str, visitor: Visitor) -> None:
    count_attempt("reset_ip", visitor.ip, limit=20, window=timedelta(hours=1))
    with transaction() as session:
        row = _use_link_token(session, token, ["reset"])
        user = session.get_one(User, row.user_id)
        check_new_password(password, again, email=user.email)
        user.password_hash = hash_password(password)
        user.email_confirmed_at = user.email_confirmed_at or now()
        # Whoever caused the reset must not keep a way in.
        repository.delete_sessions(session, user.id)
        api_key_repository.revoke_all(session, user.id)
        session.execute(delete(Connector).where(Connector.user_id == user.id))
        record(session, user.id, "password_reset", visitor)
        request_mail(session, user.id, "password_changed")


def require_password(user: User, password: str) -> None:
    count_attempt("password_check", str(user.id), limit=10, window=timedelta(minutes=15))
    if not password_matches(user.password_hash, password):
        raise NotAllowed("password_wrong", "Your current password is not right.")
    clear_attempts("password_check", str(user.id))


def change_password(
    user: User, current: str, password: str, again: str, session_id: uuid.UUID, visitor: Visitor
) -> None:
    require_password(user, current)
    check_new_password(password, again, email=user.email)
    with transaction() as session:
        repository.set_password(session, user.id, hash_password(password))
        repository.delete_sessions(session, user.id, keep=session_id)
        record(session, user.id, "password_changed", visitor)
        request_mail(session, user.id, "password_changed")


def change_email(user: User, current: str, email: str) -> None:
    require_password(user, current)
    count_attempt("change_email", str(user.id), limit=5, window=timedelta(hours=1))
    with transaction() as session:
        request_mail(session, user.id, "email", new_email=email)


def delete_account(user: User, password: str) -> None:
    require_password(user, password)
    with transaction() as session:
        owners = repository.count_owners(session)
        others = repository.count_other_users(session, user.id)
        if user.role == "owner" and owners == 1 and others and get_settings().mode == "private":
            raise Conflict("last_owner", "You are the only owner. Remove the other accounts first.")
        _erase(session, user.id)


def _erase(session: Session, user_id: uuid.UUID) -> None:
    # The files go in a job, so a slow disk cannot leave a half-deleted account.
    jobs.enqueue(session, "delete_files", {"prefix": f"accounts/{user_id}"})
    jobs.delete_jobs_of(session, user_id)
    billing.forget_account(session, user_id)
    repository.delete_user(session, user_id)


# Members of a private instance


def list_members(user: User) -> list[User]:
    require_owner(user)
    with transaction() as session:
        return repository.users(session)


def remove_member(user: User, member_id: uuid.UUID, password: str) -> None:
    require_owner(user)
    require_password(user, password)
    if member_id == user.id:
        raise Conflict("own_account", "Delete your own account under Your account.")
    with transaction() as session:
        if session.get(User, member_id) is None:
            raise NotFound("account")
        _erase(session, member_id)


# Sessions and invitations


def list_sessions(user_id: uuid.UUID) -> list[SignInSession]:
    with transaction() as session:
        return repository.sessions_of(session, user_id)


def end_session(user_id: uuid.UUID, session_id: uuid.UUID) -> None:
    with transaction() as session:
        if not repository.delete_session(session, user_id, session_id):
            raise NotFound("session")


def end_all_sessions(user_id: uuid.UUID) -> None:
    with transaction() as session:
        repository.delete_sessions(session, user_id)


def require_owner(user: User) -> None:
    if user.role != "owner" or get_settings().mode != "private":
        raise NotFound()


def invite(user: User, email: str | None) -> tuple[Invitation, str]:
    require_owner(user)
    token = new_token()
    with transaction() as session:
        invitation = Invitation(
            created_by=user.id,
            email=email,
            token_hash=fingerprint(token),
            expires_at=now() + INVITATION_LIFE,
        )
        session.add(invitation)
        session.flush()
        return invitation, f"{get_settings().public_url}/join#{token}"


def list_invitations(user: User) -> list[Invitation]:
    require_owner(user)
    with transaction() as session:
        return repository.invitations(session)


def withdraw_invitation(user: User, invitation_id: uuid.UUID) -> None:
    require_owner(user)
    with transaction() as session:
        repository.delete_invitation(session, invitation_id)
