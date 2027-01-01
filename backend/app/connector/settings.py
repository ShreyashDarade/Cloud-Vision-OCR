"""What this computer allows. Only its owner can change it here; the website cannot."""

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

from app.core.config import default_data_folder
from app.core.protected_file import read_protected, write_protected


class AllowedServer(BaseModel):
    """A model server, and the models on it that the website may ask for."""

    credentials: dict[str, str]
    models: list[str]


class ConnectorSettings(BaseModel):
    website: str
    name: str
    token: str
    servers: dict[str, AllowedServer] = Field(default_factory=dict)


def _file() -> Path:
    chosen = os.environ.get("FOLIOTEXT_CONNECTOR_FOLDER")
    return (Path(chosen) if chosen else default_data_folder() / "connector") / "settings.locked"


def load() -> ConnectorSettings | None:
    try:
        return ConnectorSettings.model_validate(json.loads(read_protected(_file())))
    except FileNotFoundError:
        return None


def save(settings: ConnectorSettings) -> None:
    """Holds the token and any server key, so the whole file is locked to this account."""
    new = _file().with_suffix(".new")
    new.unlink(missing_ok=True)
    write_protected(new, settings.model_dump_json().encode())
    new.replace(_file())


def forget() -> None:
    _file().unlink(missing_ok=True)
