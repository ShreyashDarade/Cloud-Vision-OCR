"""Reads the engine settings in backend/config/engines and checks every entry."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import REPOSITORY_ROOT

CONFIG_FOLDER = REPOSITORY_ROOT / "backend" / "config"
GROUPS: dict[str, dict[str, Any]] = {
    "free": {"group": "free", "family": "neural"},
    "models": {"group": "paid", "family": "vision_model"},
    "local": {"group": "own", "family": "vision_model"},
    "cloud": {"group": "paid", "family": "cloud_ocr"},
}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Licence(Strict):
    kind: Literal["open", "attribution", "non_commercial", "restricted", "undeclared"]
    code: str
    models: str | None = None
    url: str
    note: str | None = None

    @property
    def version(self) -> str:
        """What a person agreed to. A change here asks everyone again."""
        return f"{self.kind}/{self.code}/{self.models or '-'}"[:80]


class Terms(Strict):
    url: str
    note: str | None = None


class Needs(Strict):
    memory_mb: int | None = None
    download_mb: int | None = None
    program: str | None = None
    graphics_card: bool = False
    runs_code_from_models: bool = False


class Abilities(Strict):
    positions: Literal["word", "line", "block", "none"]
    confidence: bool
    tables: bool = False
    handwriting: Literal["yes", "limited", "no", "unknown"] = "unknown"
    languages: str

    @model_validator(mode="before")
    @classmethod
    def yes_and_no(cls, values: Any) -> Any:
        # YAML reads a bare yes or no as true or false.
        if isinstance(values, dict) and isinstance(values.get("handwriting"), bool):
            values = {**values, "handwriting": "yes" if values["handwriting"] else "no"}
        return values


class InputRules(Strict):
    """How a page should be prepared for this engine."""

    dpi: int = 300
    longest_side: int | None = None
    most_pixels: int | None = None
    most_bytes: int | None = None
    clean_up: bool = False


class DataHandling(Strict):
    kept: str
    training: str


class CredentialField(Strict):
    name: str
    label: str
    secret: bool = True
    required: bool = True
    kind: Literal["text", "json"] = "text"
    help: str | None = None
    placeholder: str | None = None
    pattern: str | None = None
    # People often paste a whole web address where only its first part is needed.
    address_ending: str | None = None
    choices: list[str] | None = None


class LibraryRun(Strict):
    """A Python package, called in its own process."""

    packages: list[str]
    leave_out: list[str] = Field(default_factory=list)
    version_of: str
    uses_torch: bool = False
    # It keeps locks or notes next to its models, and does not start without them.
    writes_beside_models: bool = False
    create: dict[str, Any]
    read: dict[str, Any]


class ProgramRun(Strict):
    command: str
    usual_places: list[str] = Field(default_factory=list)


class WebRun(Strict):
    """An address that takes a page and returns an answer."""

    address: str
    headers: dict[str, str] = Field(default_factory=dict)
    sign_in: Literal["google_service_account", "amazon", "basic"] | None = None
    service: str | None = None
    scope: str | None = None
    upload: dict[str, Any] | None = None
    request: dict[str, Any]
    check: dict[str, Any] | None = None
    models: dict[str, Any] | None = None
    wait_for: dict[str, Any] | None = None


class Run(Strict):
    library: LibraryRun | None = None
    program: ProgramRun | None = None
    web: WebRun | None = None

    @model_validator(mode="after")
    def exactly_one(self) -> "Run":
        if sum(way is not None for way in (self.library, self.program, self.web)) != 1:
            raise ValueError("an engine runs in exactly one way: library, program or web")
        return self


class EngineSettings(Strict):
    id: str
    group: Literal["free", "paid", "own"]
    family: Literal["classical", "neural", "vision_model", "cloud_ocr", "framework"]
    name: str
    maker: str
    summary: str
    licence: Licence | None = None
    terms: Terms | None = None
    needs: Needs = Field(default_factory=Needs)
    abilities: Abilities
    input: InputRules = Field(default_factory=InputRules)
    data: DataHandling = DataHandling(kept="Nothing outside your document.", training="Never.")
    price: str | None = None
    limits: list[str] = Field(default_factory=list)
    links: dict[str, str] = Field(default_factory=dict)
    credentials: list[CredentialField] = Field(default_factory=list)
    model_label: str = "Model"
    suggested_models: list[str] = Field(default_factory=list)
    own_server: bool = False
    keys_only_on_private_servers: bool = False
    seconds: int = 180
    run: Run
    answer: dict[str, Any]

    @property
    def needs_connection(self) -> bool:
        return self.run.web is not None

    @property
    def needs_model(self) -> bool:
        return self.run.web is not None and self.run.web.models is not None

    @property
    def agreement(self) -> str:
        return self.licence.version if self.licence else "provider terms"

    @property
    def lock_file(self) -> Path:
        return CONFIG_FOLDER / "locks" / f"{self.id}.txt"


class BadEngineSettings(Exception):
    """An entry in the settings is wrong. The message names it."""


@lru_cache
def all_engines() -> dict[str, EngineSettings]:
    engines: dict[str, EngineSettings] = {}
    for name, defaults in GROUPS.items():
        content = yaml.safe_load((CONFIG_FOLDER / "engines" / f"{name}.yaml").read_text("utf-8"))
        for engine_id, entry in content.items():
            if engine_id.startswith("_"):
                continue
            try:
                engines[engine_id] = EngineSettings(**{"id": engine_id, **defaults, **entry})
            except ValueError as problem:
                raise BadEngineSettings(f"{name}.yaml, {engine_id}: {problem}") from None
    return engines
