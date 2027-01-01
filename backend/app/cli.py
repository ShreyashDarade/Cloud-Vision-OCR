"""The foliotext command."""

import json
import subprocess
import sys
import time
from pathlib import Path

import click

from app.connector.commands import connect
from app.core.config import SettingsProblem, get_settings


@click.group()
def cli() -> None:
    """Read any document with any OCR engine."""
    try:
        get_settings()
    except SettingsProblem as problem:
        raise click.ClickException(f"Foliotext cannot start.\n{problem}") from None


@cli.command()
@click.option("--undo", type=click.IntRange(1, 50), help="Undo this many changes instead.")
def migrate(undo: int | None) -> None:
    """Create or update the database tables with Liquibase."""
    from app.core.migrations import MigrationProblem, run_liquibase

    try:
        if undo:
            run_liquibase("rollback-count", f"--count={undo}")
        else:
            run_liquibase("update")
    except MigrationProblem as problem:
        raise click.ClickException(str(problem)) from None
    click.echo("The last changes were undone." if undo else "The database is up to date.")


@cli.command("lock-engine")
@click.argument("engine_id")
def lock_engine(engine_id: str) -> None:
    """Write the exact versions and fingerprints of an engine's packages."""
    from app.modules.engines.service import lock_library

    lock_library(engine_id)
    click.echo(f"{engine_id} is locked.")


@cli.command("prove-engine")
@click.argument("engine_id")
@click.argument("sample", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--source", required=True, help="Where the sample comes from, with its licence.")
@click.option("--language", "-l", multiple=True, default=["en"])
@click.option("--model", help="The model to use, for engines that have several.")
@click.option(
    "--secret-file",
    type=click.Path(exists=True, path_type=Path),
    help="A JSON file with the credentials.",
)
def prove_engine(
    engine_id: str,
    sample: Path,
    source: str,
    language: tuple[str, ...],
    model: str | None,
    secret_file: Path | None,
) -> None:
    """Run an installed engine on a real page and keep the result as evidence."""
    from app.modules.engines.prove import record_evidence

    evidence = record_evidence(
        engine_id,
        sample,
        source,
        list(language),
        model=model,
        secret=json.loads(secret_file.read_text("utf-8")) if secret_file else None,
    )
    click.echo(f"{engine_id} {evidence.engine_version} read the page in {evidence.seconds} s.")
    click.echo(evidence.text_start)


@cli.group()
def vault() -> None:
    """Keys that protect stored credentials."""


@vault.command("ensure")
def vault_ensure() -> None:
    """Create the vault key if this server has none yet."""
    from app.core.database import transaction
    from app.modules.connections.vault import active_key, create_key

    with transaction() as session:
        exists = active_key(session) is not None
    if not exists:
        click.echo(f"Vault key {create_key()} was created.")


@vault.command("new-key")
def vault_new_key() -> None:
    """Create the vault key, or replace it and re-seal every stored credential."""
    from app.modules.connections.vault import create_key, move_to_active_key

    key_id = create_key()
    moved = move_to_active_key()
    click.echo(f"Vault key {key_id} is active. {moved} stored credentials were re-sealed.")


@cli.command("payments")
def payments() -> None:
    """Set up Paddle with your key and plans, and list what is left for you to do."""
    from app.modules.billing.plans import is_on
    from app.modules.billing.provider import BillingProblem
    from app.modules.billing.service import provider, set_up

    if not is_on():
        raise click.ClickException("Payments are off. Set FOLIOTEXT_PADDLE_API_KEY to use them.")
    try:
        left = set_up()
    except BillingProblem as problem:
        raise click.ClickException(str(problem)) from None
    click.echo(f"Paddle ({provider().environment}) is set up.")
    for step in left:
        click.echo(f"Still to do: {step}")


@cli.command()
def api() -> None:
    """Run the API."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        log_level="warning",
        access_log=False,
        server_header=False,
        proxy_headers=False,
    )


@cli.command()
def worker() -> None:
    """Run the worker that reads documents and sends email."""
    from app.worker.main import run_worker

    run_worker()


@cli.command()
def caller() -> None:
    """Run the only part that can open stored keys. It talks to outside providers."""
    from app.worker.main import run_caller

    run_caller()


@cli.command()
def start() -> None:
    """Run every part of the backend together, for one machine."""
    from app.core.database import database_is_ready, transaction
    from app.modules.connections.vault import active_key, create_key

    if database_is_ready():
        with transaction() as session:
            sealed = active_key(session) is not None
        if not sealed:
            create_key()
    parts = {
        name: subprocess.Popen([sys.executable, "-m", "app.cli", name])
        for name in ("api", "worker", "caller")
    }
    try:
        while True:
            for name, process in parts.items():
                if process.poll() is not None:
                    raise click.ClickException(f"The {name} stopped. See the messages above.")
            time.sleep(0.5)
    except KeyboardInterrupt:
        click.echo("Stopping.")
    finally:
        for process in parts.values():
            process.terminate()
        for process in parts.values():
            process.wait(timeout=30)


cli.add_command(connect)

if __name__ == "__main__":
    cli()
