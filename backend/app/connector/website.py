"""Calls the Foliotext website. Calls only ever go out; nothing can call in."""

from typing import Any
from urllib.parse import urlsplit

import httpx

VERSION = "1.0"


class Unpaired(Exception):
    """The website no longer knows this computer."""


def check_address(address: str) -> str:
    parts = urlsplit(address.strip())
    here = parts.hostname in ("localhost", "127.0.0.1", "::1")
    if not parts.hostname or parts.scheme not in ("http", "https"):
        raise ValueError("Use the full address of your Foliotext website, starting with https://.")
    if parts.scheme != "https" and not here:
        raise ValueError("The website must use https, so nobody can read your pages on the way.")
    return f"{parts.scheme}://{parts.netloc}"


class Website:
    def __init__(self, address: str, token: str | None = None) -> None:
        self.client = httpx.Client(
            base_url=f"{address}/api/v1/connector",
            headers={"Authorization": f"Bearer {token}"} if token else {},
            timeout=60,
        )

    def _send(self, method: str, path: str, body: Any = None) -> httpx.Response:
        answer = self.client.request(method, path, json=body)
        if answer.status_code == 401:
            raise Unpaired
        answer.raise_for_status()
        return answer

    def pair(self, code: str, name: str) -> str:
        answer = self.client.post("/pair", json={"code": code, "name": name, "version": VERSION})
        if answer.status_code == 201:
            return str(answer.json()["token"])
        try:
            raise ValueError(answer.json()["error"]["message"])
        except (KeyError, TypeError, httpx.DecodingError):
            raise ValueError(f"The website answered with error {answer.status_code}.") from None

    def hello(self, engines: dict[str, list[str]]) -> None:
        self._send("POST", "/hello", {"version": VERSION, "engines": engines})

    def next_page(self) -> dict[str, str] | None:
        answer = self._send("GET", "/next")
        return None if answer.status_code == 204 else dict(answer.json())

    def answer(self, page_id: str, answer: Any, problem: str | None) -> None:
        self._send("POST", f"/pages/{page_id}", {"answer": answer, "problem": problem})
