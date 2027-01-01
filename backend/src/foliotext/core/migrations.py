"""Runs Liquibase, which owns every table."""

import os
import shutil
import subprocess
from pathlib import Path

from sqlalchemy.engine import make_url

from foliotext.core.config import REPOSITORY_ROOT, get_settings

CHANGELOG_FOLDER = REPOSITORY_ROOT / "backend" / "database" / "changelog"


class MigrationProblem(Exception):
    """Liquibase is missing or refused a change."""


def _liquibase() -> str:
    settings = get_settings()
    name = "liquibase.bat" if os.name == "nt" else "liquibase"
    bundled = settings.data_folder / "tools" / "liquibase" / name
    found = settings.liquibase_command or shutil.which("liquibase")
    if found:
        return found
    if bundled.exists():
        return str(bundled)
    raise MigrationProblem(
        "Liquibase was not found. Install it, or set FOLIOTEXT_LIQUIBASE_COMMAND to its path."
    )


def run_liquibase(*arguments: str) -> None:
    url = make_url(get_settings().database_url)
    address = f"jdbc:postgresql://{url.host or 'localhost'}:{url.port or 5432}/{url.database}"
    # The password travels in the environment, so it never appears in a process list.
    environment = os.environ | {
        "LIQUIBASE_COMMAND_URL": address,
        "LIQUIBASE_COMMAND_USERNAME": url.username or "",
        "LIQUIBASE_COMMAND_PASSWORD": url.password or "",
        "LIQUIBASE_COMMAND_CHANGELOG_FILE": "db.changelog-master.yaml",
        "LIQUIBASE_SEARCH_PATH": str(CHANGELOG_FOLDER),
        "LIQUIBASE_ANALYTICS_ENABLED": "false",
        "LIQUIBASE_SHOW_BANNER": "false",
    }
    result = subprocess.run(
        [_liquibase(), *arguments],
        env=environment,
        cwd=Path(CHANGELOG_FOLDER),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        lines = [line for line in (result.stderr or result.stdout).splitlines() if line.strip()]
        raise MigrationProblem("Liquibase stopped:\n" + "\n".join(lines[-12:]))
