"""foliotext connect: pair this computer, allow a model server, read pages."""

import base64
import platform
import threading
import time
from typing import Any

import click
import httpx

from app.connector import settings
from app.connector.settings import AllowedServer, ConnectorSettings
from app.connector.website import Unpaired, Website, check_address
from app.modules.engines.contract import EngineFailure
from app.modules.engines.settings import EngineSettings, all_engines
from app.modules.engines.web import WebEngine

# What the website is told. Nothing about this computer is in it.
PROBLEMS = {
    "provider_unreachable": "server_down",
    "provider_down": "server_down",
    "provider_slow": "too_slow",
}


def _own_servers() -> dict[str, EngineSettings]:
    return {key: engine for key, engine in all_engines().items() if engine.own_server}


def _paired() -> ConnectorSettings:
    current = settings.load()
    if current is None:
        raise click.ClickException("Pair this computer first: foliotext connect pair")
    return current


@click.group()
def connect() -> None:
    """Let a Foliotext website read pages with models on this computer."""


@connect.command()
@click.argument("website")
@click.argument("code")
@click.option("--name", default=platform.node, show_default="this computer's name")
def pair(website: str, code: str, name: str) -> None:
    """Connect to WEBSITE. Get CODE there: My engines, Connect a computer."""
    before = settings.load()
    try:
        address = check_address(website)
        token = Website(address).pair(code, name)
    except ValueError as error:
        raise click.ClickException(str(error)) from None
    except httpx.HTTPError:
        raise click.ClickException("The website could not be reached.") from None
    servers = before.servers if before else {}
    settings.save(ConnectorSettings(website=address, name=name, token=token, servers=servers))
    click.echo(f"{name} is connected to {address}.")
    if not servers:
        click.echo("Next, allow a model server: foliotext connect allow ollama")


@connect.command()
@click.argument("server", type=click.Choice(sorted(_own_servers())))
@click.option("--address", help="Where the model server listens.")
@click.option("--model", "chosen", multiple=True, help="Allow only this model. Repeat for more.")
@click.option("--key", is_flag=True, help="Ask for the server's own key.")
def allow(server: str, address: str | None, chosen: tuple[str, ...], key: bool) -> None:
    """Let the website use the models of SERVER."""
    current, engine = _paired(), _own_servers()[server]
    given = {"address": address or str(engine.credentials[0].placeholder)}
    if key:
        given["api_key"] = click.prompt("The model server's key", hide_input=True)
    try:
        with WebEngine(engine, given, allow_private=True) as web:
            found = [model["id"] for model in web.models()]
    except EngineFailure as failure:
        raise click.ClickException(f"{given['address']}: {failure.message}") from None
    if missing := [model for model in chosen if model not in found]:
        raise click.ClickException(f"Not on that server: {', '.join(missing)}")
    if not found:
        raise click.ClickException("That server has no models yet.")
    current.servers[server] = AllowedServer(credentials=given, models=list(chosen) or found)
    settings.save(current)
    click.echo(f"Allowed: {', '.join(current.servers[server].models)}")


@connect.command()
@click.argument("server")
def forbid(server: str) -> None:
    """Stop the website from using SERVER."""
    current = _paired()
    current.servers.pop(server, None)
    settings.save(current)
    click.echo(f"{server} is not allowed.")


@connect.command()
def status() -> None:
    """Show the website and what it may use."""
    current = _paired()
    click.echo(f"{current.name} is connected to {current.website}.")
    for key, server in current.servers.items():
        click.echo(f"{key} at {server.credentials['address']}: {', '.join(server.models)}")


@connect.command()
def forget() -> None:
    """Delete what this computer knows about the website."""
    settings.forget()
    click.echo("Done. Remove this computer on the website too, under My engines.")


@connect.command()
def run() -> None:
    """Read pages until you stop it with Ctrl+C."""
    current = _paired()
    if not current.servers:
        raise click.ClickException("Allow a model server first: foliotext connect allow ollama")
    offers = {key: server.models for key, server in current.servers.items()}
    site, stopped, wait = Website(current.website, current.token), threading.Event(), 2
    try:
        site.hello(offers)
        threading.Thread(
            target=_keep_in_touch, args=(current, offers, stopped), daemon=True
        ).start()
        click.echo(f"Waiting for pages from {current.website}. Press Ctrl+C to stop.")
        while not stopped.is_set():
            try:
                if page := site.next_page():
                    _read(site, current, page)
                wait = 2
            except httpx.HTTPError:
                click.echo(f"The website is not answering. Trying again in {wait} seconds.")
                time.sleep(wait)
                wait = min(wait * 2, 60)
    except KeyboardInterrupt:
        stopped.set()
        click.echo("Stopped.")
    except httpx.HTTPError:
        raise click.ClickException("The website could not be reached.") from None
    except Unpaired:
        settings.forget()
        raise click.ClickException("This computer was removed on the website.") from None


def _keep_in_touch(
    current: ConnectorSettings, offers: dict[str, list[str]], stopped: threading.Event
) -> None:
    """Reading a page can take minutes, and the website should not think we left."""
    site = Website(current.website, current.token)
    while not stopped.wait(25):
        try:
            site.hello(offers)
        except (httpx.HTTPError, Unpaired):
            continue


def _read(site: Website, current: ConnectorSettings, page: dict[str, str]) -> None:
    started, model = time.perf_counter(), page["model"]
    answer: Any = None
    problem: str | None = None
    server = current.servers.get(page["engine_id"])
    if server is None or model not in server.models:
        problem = "not_allowed"
    else:
        try:
            engine = _own_servers()[page["engine_id"]]
            with WebEngine(engine, server.credentials, allow_private=True) as web:
                answer = web.read(base64.b64decode(page["image"]), page["media_type"], model, [])
        except EngineFailure as failure:
            problem = PROBLEMS.get(failure.code, "server_refused")
    click.echo(f"{model}: {problem or 'page read'} in {time.perf_counter() - started:.0f} s")
    try:
        site.answer(page["id"], answer, problem)
    except httpx.HTTPStatusError:
        click.echo("That page is no longer needed.")
