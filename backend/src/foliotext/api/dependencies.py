"""Who is asking, and whether the request really comes from our own website."""

import ipaddress
import uuid
from dataclasses import dataclass
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Depends, Request, Response

from foliotext.core.config import get_settings
from foliotext.core.exceptions import NotAllowed, NotSignedIn
from foliotext.modules.accounts import service as accounts
from foliotext.modules.accounts.models import User
from foliotext.modules.accounts.service import Visitor
from foliotext.modules.api_keys import service as api_keys

COOKIE = "__Host-foliotext"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


@dataclass(frozen=True)
class Principal:
    user: User
    session_id: uuid.UUID | None = None
    # None means a signed-in person, who may use every connection they own.
    allowed_connections: frozenset[uuid.UUID] | None = None


def visitor(request: Request) -> Visitor:
    address = request.client.host if request.client else "0.0.0.0"  # noqa: S104
    hops = get_settings().trusted_proxy_count
    forwarded = [part.strip() for part in request.headers.get("x-forwarded-for", "").split(",")]
    if hops and len(forwarded) >= hops:
        address = forwarded[-hops]
    try:
        address = str(ipaddress.ip_address(address))
    except ValueError:
        address = "0.0.0.0"  # noqa: S104
    return Visitor(ip=address, device=_device(request.headers.get("user-agent", "")))


def _device(agent: str) -> str:
    browsers = [
        ("Edg/", "Edge"),
        ("Firefox/", "Firefox"),
        ("Chrome/", "Chrome"),
        ("Safari/", "Safari"),
    ]
    systems = [
        ("Android", "Android"),
        ("iPhone", "iPhone"),
        ("iPad", "iPad"),
        ("Windows", "Windows"),
        ("Mac OS", "Mac"),
        ("Linux", "Linux"),
    ]
    browser = next((name for mark, name in browsers if mark in agent), "Unknown browser")
    system = next((name for mark, name in systems if mark in agent), "unknown system")
    return f"{browser} on {system}"


def check_origin(request: Request) -> None:
    """A browser always sends Origin on a change. Anything but our own website is refused."""
    if request.method in SAFE_METHODS:
        return
    ours = urlsplit(get_settings().public_url)
    given = urlsplit(request.headers.get("origin", ""))
    if (given.scheme, given.netloc) != (ours.scheme, ours.netloc):
        raise NotAllowed("other_website", "This request did not come from the Foliotext website.")


def set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        COOKIE,
        token,
        max_age=int(accounts.SESSION_TOTAL.total_seconds()),
        httponly=True,
        secure=True,
        samesite="lax",
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(COOKIE, httponly=True, secure=True, samesite="lax", path="/")


def signed_in(request: Request) -> Principal:
    """A person using the website. API keys are not enough here."""
    token = request.cookies.get(COOKIE)
    found = accounts.find_session(token) if token else None
    if found is None:
        raise NotSignedIn()
    check_origin(request)
    return Principal(user=found[0], session_id=found[1].id)


def signed_in_or_key(request: Request) -> Principal:
    scheme, _, key = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and key:
        user, connections = api_keys.find_key(key.strip(), visitor(request))
        return Principal(user=user, allowed_connections=frozenset(connections))
    return signed_in(request)


def confirmed(principal: Annotated[Principal, Depends(signed_in_or_key)]) -> Principal:
    if principal.user.email_confirmed_at is None:
        raise NotAllowed("email_not_confirmed", "Confirm your email address first.")
    return principal


SignedIn = Annotated[Principal, Depends(signed_in)]
Confirmed = Annotated[Principal, Depends(confirmed)]
From = Annotated[Visitor, Depends(visitor)]
