"""Password rules and hashing, plus the random tokens used in links and cookies."""

import hashlib
import secrets

import httpx
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from foliotext.core.config import get_settings
from foliotext.core.exceptions import Invalid
from foliotext.core.logging import get_logger

log = get_logger("passwords")
_hasher = PasswordHasher()
# Checked when an address is unknown, so both answers take the same time.
_UNKNOWN_ACCOUNT_HASH = _hasher.hash(secrets.token_urlsafe(32))


def check_new_password(password: str, again: str, *, email: str) -> None:
    if password != again:
        raise Invalid("passwords_differ", "The two passwords are not the same.")
    if not 12 <= len(password) <= 128:
        raise Invalid("password_length", "Use between 12 and 128 characters.")
    if password.casefold() == email.casefold():
        raise Invalid("password_is_email", "Your password cannot be your email address.")
    if get_settings().check_breached_passwords and _was_breached(password):
        raise Invalid(
            "password_breached",
            "This password has appeared in a known data breach. Please choose another.",
        )


def _was_breached(password: str) -> bool:
    """Only the first five characters of the hash leave this machine."""
    digest = hashlib.sha1(password.encode(), usedforsecurity=False).hexdigest().upper()
    try:
        answer = httpx.get(
            f"https://api.pwnedpasswords.com/range/{digest[:5]}",
            headers={"Add-Padding": "true", "User-Agent": "foliotext"},
            timeout=3,
        )
        answer.raise_for_status()
    except httpx.HTTPError:
        log.warning("breach_check_unavailable")
        return False
    for line in answer.text.splitlines():
        suffix, _, count = line.partition(":")
        if suffix == digest[5:]:
            return count.strip() != "0"
    return False


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def password_matches(stored: str | None, password: str) -> bool:
    try:
        matches = _hasher.verify(stored or _UNKNOWN_ACCOUNT_HASH, password)
    except (VerificationError, InvalidHashError):
        return False
    return matches and stored is not None


def needs_new_hash(stored: str) -> bool:
    return _hasher.check_needs_rehash(stored)


def new_token() -> str:
    return secrets.token_urlsafe(32)


def fingerprint(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()
