"""Fetches a file from a link a person gave, without letting the link reach our own network."""

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

import httpcore
import httpx

from app.core.exceptions import AppError, Invalid
from app.core.safe_network import CheckedNetwork

MOST_REDIRECTS = 3
SECONDS = 30


@dataclass(frozen=True)
class Fetched:
    file_name: str
    size: int


def check_link(link: str) -> str:
    parts = urlsplit(link.strip())
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise Invalid("link_not_https", "Use a full link that starts with https://.")
    if (parts.port or 443) != 443:
        raise Invalid("link_not_public", "This link does not lead to a public website.")
    return link.strip()


def fetch(link: str, target: Path, most_bytes: int) -> Fetched:
    transport = httpx.HTTPTransport(trust_env=False)
    transport._pool = httpcore.ConnectionPool(
        ssl_context=httpx.create_ssl_context(), network_backend=CheckedNetwork()
    )
    try:
        with httpx.Client(transport=transport, timeout=SECONDS, follow_redirects=False) as client:
            for _ in range(MOST_REDIRECTS + 1):
                link = check_link(link)
                with client.stream("GET", link, headers={"User-Agent": "Foliotext"}) as answer:
                    if answer.is_redirect:
                        link = urljoin(link, answer.headers.get("location", ""))
                        continue
                    if answer.status_code != 200:
                        raise Invalid(
                            "link_refused", f"The website answered with {answer.status_code}."
                        )
                    size = 0
                    with target.open("wb") as file:
                        for part in answer.iter_bytes():
                            size += len(part)
                            if size > most_bytes:
                                raise Invalid("file_too_large", _too_large(most_bytes))
                            file.write(part)
                    return Fetched(
                        unquote(urlsplit(link).path.rsplit("/", 1)[-1]) or "document", size
                    )
    except AppError:
        raise
    except (httpx.HTTPError, httpcore.NetworkError, httpcore.TimeoutException, httpx.InvalidURL):
        raise Invalid("link_unreachable", "That website could not be reached.") from None
    raise Invalid("link_refused", "This link redirects too many times.")


def _too_large(most_bytes: int) -> str:
    return f"Files can be up to {most_bytes // (1024 * 1024)} MB."
